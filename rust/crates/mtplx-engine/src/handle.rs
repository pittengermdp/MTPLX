//! The engine's owner thread and the handle other threads talk to it through.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::{Engine, Error, Generation, Result, load_tokenizer};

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
        self.jobs
            .send(Job::Generate(request))
            .map_err(|_| Error::Stopped)
    }

    /// A snapshot of the engine's status.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        match self.status.read() {
            Ok(status) => status.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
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
        s.last_prompt_tokens = Some(request.prompt.len());
    });
    let stop_ids = request
        .stop_ids
        .take()
        .unwrap_or_else(|| engine.stop_ids().clone());
    let sink = &mut request.sink;
    let result = engine.generate_greedy(
        &request.prompt,
        request.max_tokens,
        &stop_ids,
        false,
        &mut |token| sink(Event::Token(token)),
    );
    match result {
        Ok(generation) => {
            let count = generation.tokens.len();
            let rate = (count > 1 && generation.decode_seconds > 0.0).then(|| {
                let steps = u32::try_from(count - 1).map_or(f64::from(u32::MAX), f64::from);
                steps / generation.decode_seconds
            });
            update(status, |s| {
                s.state = EngineState::Ready;
                s.requests_served += 1;
                s.tokens_generated += u64::try_from(count).unwrap_or(u64::MAX);
                s.last_decode_tokens_per_second = rate;
            });
            sink(Event::Done(generation));
        }
        Err(error) => {
            update(status, |s| s.state = EngineState::Ready);
            sink(Event::Failed(error.to_string()));
        }
    }
}
