//! What serves generation requests: the engine, or a scripted stand-in.
//!
//! The routes talk to a [`Backend`], the engine handle's own interface
//! (`submit`, `status`, `tokenizer`) over the engine's own [`Request`] and
//! [`EngineStatus`]. [`EngineHandle`] is the real one; [`FakeBackend`] answers
//! from scripts keyed by prompt ids, so the HTTP contract can be tested
//! without a model.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use mtplx_engine::{
    EngineHandle, EngineStatus, Event, FinishReason, FirstLogprobs, Generation, Request,
    SessionOutcome,
};
use serde_json::json;
use tokenizers::Tokenizer;

/// The engine interface the server uses.
pub trait Backend: Send + Sync {
    /// Queue `request`; its events go to its sink.
    ///
    /// # Errors
    ///
    /// Fails when the backend can take no more requests (the engine thread
    /// has exited).
    fn submit(&self, request: Request) -> mtplx_engine::Result<()>;

    /// A snapshot of the backend's status.
    fn status(&self) -> EngineStatus;

    /// The pack's tokenizer.
    fn tokenizer(&self) -> &Arc<Tokenizer>;
}

impl Backend for EngineHandle {
    fn submit(&self, request: Request) -> mtplx_engine::Result<()> {
        Self::submit(self, request)
    }

    fn status(&self) -> EngineStatus {
        Self::status(self)
    }

    fn tokenizer(&self) -> &Arc<Tokenizer> {
        Self::tokenizer(self)
    }
}

/// What the fake backend generates for one prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Script {
    /// The ids to emit, the stop token included when the script ends on one.
    pub tokens: Vec<i64>,
    /// Why it ends when the request's budget is not reached first.
    pub finish: FinishReason,
    /// Reported prefill seconds.
    pub prefill_seconds: f64,
    /// Reported decode seconds.
    pub decode_seconds: f64,
    /// The first token's logprobs, reported to a request that asks for them.
    pub first_logprobs: Option<FirstLogprobs>,
    /// What the session bank did, reported to a request that names a
    /// session.
    pub session: Option<SessionOutcome>,
}

impl Script {
    /// `tokens`, ending as `finish`, with fixed timings (0.1 s of prefill,
    /// 0.2 s of decode).
    #[must_use]
    pub const fn new(tokens: Vec<i64>, finish: FinishReason) -> Self {
        Self {
            tokens,
            finish,
            prefill_seconds: 0.1,
            decode_seconds: 0.2,
            first_logprobs: None,
            session: None,
        }
    }
}

/// A backend that answers from scripts: each prompt's ids name the tokens it
/// generates. A prompt without a script gets the fallback, or fails with a
/// message naming its length, so a request the server encoded differently
/// from the recording shows up as that failure.
pub struct FakeBackend {
    tokenizer: Arc<Tokenizer>,
    status: EngineStatus,
    scripts: Mutex<HashMap<Vec<i64>, Script>>,
    fallback: Mutex<Option<Script>>,
    prompts: Mutex<Vec<Vec<i64>>>,
}

impl FakeBackend {
    /// A fake for the pack at `pack`, using `tokenizer`, ready and empty.
    ///
    /// # Panics
    ///
    /// Never: the status is a fixed, valid `EngineStatus`.
    #[must_use]
    pub fn new(tokenizer: Arc<Tokenizer>, pack: &Path) -> Self {
        let status = serde_json::from_value(json!({
            "state": "ready",
            "pack": pack.display().to_string(),
            "context_limit": 262_144,
        }))
        .expect("a ready status with defaults parses");
        Self {
            tokenizer,
            status,
            scripts: Mutex::new(HashMap::new()),
            fallback: Mutex::new(None),
            prompts: Mutex::new(Vec::new()),
        }
    }

    /// Answer `prompt` with `script`.
    pub fn script(&self, prompt: Vec<i64>, script: Script) {
        lock(&self.scripts).insert(prompt, script);
    }

    /// Answer every prompt without a script with `script`.
    pub fn fallback(&self, script: Script) {
        *lock(&self.fallback) = Some(script);
    }

    /// The prompts submitted so far, in order.
    #[must_use]
    pub fn prompts(&self) -> Vec<Vec<i64>> {
        lock(&self.prompts).clone()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Backend for FakeBackend {
    fn submit(&self, request: Request) -> mtplx_engine::Result<()> {
        lock(&self.prompts).push(request.prompt.clone());
        let script = lock(&self.scripts)
            .get(&request.prompt)
            .cloned()
            .or_else(|| lock(&self.fallback).clone());
        std::thread::spawn(move || play(request, script));
        Ok(())
    }

    fn status(&self) -> EngineStatus {
        self.status.clone()
    }

    fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }
}

/// Feed `script` to `request`'s sink, as the engine would: one event per
/// token, then `Done`; a cancelled request or a sink that went away ends it.
fn play(mut request: Request, script: Option<Script>) {
    let Some(script) = script else {
        (request.sink)(Event::Failed(format!(
            "the fake backend has no script for this {}-token prompt",
            request.prompt.len()
        )));
        return;
    };
    let mut tokens = Vec::new();
    let mut finish = script.finish;
    for &token in &script.tokens {
        if tokens.len() == request.max_tokens {
            finish = FinishReason::Length;
            break;
        }
        if (request.cancelled)() || !(request.sink)(Event::Token(token)) {
            finish = FinishReason::Cancelled;
            break;
        }
        tokens.push(token);
    }
    (request.sink)(Event::Done(Generation {
        tokens,
        finish_reason: finish,
        prefill_seconds: script.prefill_seconds,
        decode_seconds: script.decode_seconds,
        trace: Vec::new(),
        speculation: None,
        first_token_logprobs: request
            .logprobs_top_k
            .and(script.first_logprobs)
            .map(Box::new),
        session: request
            .session
            .is_some()
            .then_some(script.session)
            .flatten()
            .map(Box::new),
    }));
}
