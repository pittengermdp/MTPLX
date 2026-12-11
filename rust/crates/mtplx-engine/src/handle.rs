//! The engine's owner thread and the handle other threads talk to it through.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use mtplx_mlx::mlx_rs;

use crate::{
    Engine, Error, GenerateOptions, Generation, Result, Sampler, SamplingParams, load_tokenizer,
};

/// What the engine reports while it serves a request.
#[derive(Debug, Clone)]
pub enum Event {
    /// A new token id.
    Token(i64),
    /// The generation finished.
    Done(Generation),
    /// The generation failed; the message says why.
    Failed(String),
}

/// One generation request.
pub struct Request {
    /// The prompt's token ids.
    pub prompt: Vec<i64>,
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// Stop ids; `None` for the pack's defaults.
    pub stop_ids: Option<BTreeSet<i64>>,
    /// How to choose each token.
    pub sampling: SamplingParams,
    /// Receives the events of this request, on the engine thread. Returning
    /// `false` (the listener went away) cancels the generation.
    pub sink: Box<dyn FnMut(Event) -> bool + Send>,
}

/// Where the engine thread is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "detail")]
pub enum EngineState {
    /// Loading the model.
    Loading,
    /// Waiting for a request.
    Ready,
    /// Generating.
    Busy,
    /// The model failed to load; requests are refused.
    Failed(String),
    /// The thread has exited.
    Stopped,
}

/// A snapshot of the engine for status endpoints and the app window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatus {
    /// Where the engine thread is.
    #[serde(flatten)]
    pub state: EngineState,
    /// The pack directory.
    pub pack: String,
    /// Seconds the model took to load, once loaded.
    #[serde(default)]
    pub load_seconds: Option<f64>,
    /// Requests finished since start.
    #[serde(default)]
    pub requests_served: u64,
    /// Tokens generated since start.
    #[serde(default)]
    pub tokens_generated: u64,
    /// Prompt tokens of the request in flight or the last one.
    #[serde(default)]
    pub last_prompt_tokens: Option<usize>,
    /// Decode tokens per second of the last finished request.
    #[serde(default)]
    pub last_decode_tokens_per_second: Option<f64>,
    /// Prompt tokens per second of the last finished request's prefill.
    #[serde(default)]
    pub last_prefill_tokens_per_second: Option<f64>,
    /// Tokens generated so far by the request in flight.
    #[serde(default)]
    pub active_generated_tokens: Option<usize>,
    /// Requests waiting behind the one in flight.
    #[serde(default)]
    pub queued_requests: usize,
    /// The most tokens a context may hold.
    #[serde(default)]
    pub context_limit: Option<usize>,
    /// Bytes MLX holds in arrays now.
    #[serde(default)]
    pub mlx_active_bytes: Option<usize>,
    /// The most bytes MLX has held since start.
    #[serde(default)]
    pub mlx_peak_bytes: Option<usize>,
}

enum Job {
    Generate(Request),
}

/// The handle to the engine thread. Dropping every clone ends the thread once
/// its current request finishes.
#[derive(Clone)]
pub struct EngineHandle {
    jobs: Sender<Job>,
    status: Arc<RwLock<EngineStatus>>,
    tokenizer: Arc<Tokenizer>,
    thread: Arc<Option<JoinHandle<()>>>,
}

impl EngineHandle {
    /// Load the tokenizer here and start the engine thread, which loads the
    /// model. The handle is usable at once; requests wait for the load.
    ///
    /// # Errors
    ///
    /// Fails when the tokenizer cannot be loaded or the thread cannot start.
    pub fn spawn(pack: PathBuf) -> Result<Self> {
        let tokenizer = Arc::new(load_tokenizer(&pack)?);
        let status = Arc::new(RwLock::new(EngineStatus {
            state: EngineState::Loading,
            pack: pack.display().to_string(),
            load_seconds: None,
            requests_served: 0,
            tokens_generated: 0,
            last_prompt_tokens: None,
            last_decode_tokens_per_second: None,
            last_prefill_tokens_per_second: None,
            active_generated_tokens: None,
            queued_requests: 0,
            context_limit: None,
            mlx_active_bytes: None,
            mlx_peak_bytes: None,
        }));
        let (jobs, receiver) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("mtplx-engine".into())
            .spawn({
                let status = Arc::clone(&status);
                let tokenizer = Arc::clone(&tokenizer);
                move || run(&pack, tokenizer, &status, &receiver)
            })
            .map_err(|e| Error::Request(format!("starting the engine thread: {e}")))?;
        Ok(Self {
            jobs,
            status,
            tokenizer,
            thread: Arc::new(Some(thread)),
        })
    }

    /// Queue a request. Its events go to `request.sink`.
    ///
    /// # Errors
    ///
    /// Fails when the engine thread has exited.
    pub fn submit(&self, request: Request) -> Result<()> {
        update(&self.status, |s| s.queued_requests += 1);
        self.jobs.send(Job::Generate(request)).map_err(|_| {
            update(&self.status, |s| {
                s.queued_requests = s.queued_requests.saturating_sub(1);
            });
            Error::Stopped
        })
    }

    /// A snapshot of the engine's status.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let mut status = match self.status.read() {
            Ok(status) => status.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        status.mlx_active_bytes = mlx_rs::memory::active_memory().ok();
        status.mlx_peak_bytes = mlx_rs::memory::peak_memory().ok();
        status
    }

    /// The pack's tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// Whether the engine thread is still running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.thread
            .as_ref()
            .as_ref()
            .is_some_and(|t| !t.is_finished())
    }
}

fn update(status: &RwLock<EngineStatus>, change: impl FnOnce(&mut EngineStatus)) {
    match status.write() {
        Ok(mut guard) => change(&mut guard),
        Err(poisoned) => change(&mut poisoned.into_inner()),
    }
}

fn run(
    pack: &std::path::Path,
    tokenizer: Arc<Tokenizer>,
    status: &RwLock<EngineStatus>,
    jobs: &Receiver<Job>,
) {
    let started = Instant::now();
    let engine = match Engine::load_with(pack, tokenizer) {
        Ok(engine) => engine,
        Err(error) => {
            let message = error.to_string();
            update(status, |s| s.state = EngineState::Failed(message.clone()));
            for job in jobs {
                let Job::Generate(mut request) = job;
                update(status, |s| {
                    s.queued_requests = s.queued_requests.saturating_sub(1);
                });
                (request.sink)(Event::Failed(format!(
                    "the model failed to load: {message}"
                )));
            }
            return;
        }
    };
    update(status, |s| {
        s.state = EngineState::Ready;
        s.load_seconds = Some(started.elapsed().as_secs_f64());
        s.context_limit = Some(engine.context_limit());
    });
    for job in jobs {
        let Job::Generate(request) = job;
        serve(&engine, status, request);
    }
    update(status, |s| s.state = EngineState::Stopped);
}

fn serve(engine: &Engine, status: &RwLock<EngineStatus>, mut request: Request) {
    update(status, |s| {
        s.state = EngineState::Busy;
        s.queued_requests = s.queued_requests.saturating_sub(1);
        s.last_prompt_tokens = Some(request.prompt.len());
        s.active_generated_tokens = Some(0);
    });
    let stop_ids = request
        .stop_ids
        .take()
        .unwrap_or_else(|| engine.stop_ids().clone());
    let options = GenerateOptions {
        max_tokens: request.max_tokens,
        stop_ids: &stop_ids,
        trace: false,
    };
    let mut sampler = Sampler::new(request.sampling);
    let sink = &mut request.sink;
    let mut generated = 0usize;
    let result = engine.generate(
        &request.prompt,
        &options,
        &mut sampler,
        &mut |token| {
            generated += 1;
            update(status, |s| s.active_generated_tokens = Some(generated));
            sink(Event::Token(token))
        },
        &mut |_, _| {},
    );
    match result {
        Ok(generation) => {
            let count = generation.tokens.len();
            let per_second = |n: usize, seconds: f64| {
                (n > 0 && seconds > 0.0)
                    .then(|| u32::try_from(n).map_or(f64::from(u32::MAX), f64::from) / seconds)
            };
            let decode = per_second(count.saturating_sub(1), generation.decode_seconds);
            let prefill = per_second(request.prompt.len(), generation.prefill_seconds);
            update(status, |s| {
                s.state = EngineState::Ready;
                s.requests_served += 1;
                s.tokens_generated += u64::try_from(count).unwrap_or(u64::MAX);
                s.last_decode_tokens_per_second = decode;
                s.last_prefill_tokens_per_second = prefill;
                s.active_generated_tokens = None;
            });
            sink(Event::Done(generation));
        }
        Err(error) => {
            update(status, |s| {
                s.state = EngineState::Ready;
                s.active_generated_tokens = None;
            });
            sink(Event::Failed(error.to_string()));
        }
    }
}
