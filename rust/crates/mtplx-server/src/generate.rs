//! Submitting a prompt to the backend and receiving its events: what the
//! chat, completions, Responses and Messages routes share.

use mtplx_api::ApiError;
use mtplx_engine::{Event, FinishReason, Generation, Priority, Request, SamplingParams};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{AppState, Delta, DeltaDecoder, TextEnd};

/// One generation to run.
pub struct Job {
    /// The prompt's ids.
    pub prompt: Vec<i64>,
    /// The most tokens to generate.
    pub max_tokens: usize,
    /// How to sample.
    pub sampling: SamplingParams,
    /// The scheduler priority.
    pub priority: Priority,
}

/// A submitted generation's events. Dropping it, or [`Run::cancel`],
/// cancels the generation before the engine's next step.
pub struct Run {
    receiver: mpsc::UnboundedReceiver<Event>,
}

impl Run {
    /// The next event; `None` once the engine has dropped the request.
    pub async fn next(&mut self) -> Option<Event> {
        self.receiver.recv().await
    }

    /// Stop the generation (a stop string was found).
    pub fn cancel(&mut self) {
        self.receiver.close();
    }
}

/// Submit `job`.
///
/// # Errors
///
/// A 503 when the backend refuses it (the engine has stopped).
pub fn submit(state: &AppState, job: Job) -> Result<Run, ApiError> {
    let (events, receiver) = mpsc::unbounded_channel();
    // The route drops its receiver when the client goes away, which the
    // engine sees here before its next step.
    let probe = events.clone();
    state
        .backend
        .submit(Request {
            prompt: job.prompt,
            max_tokens: job.max_tokens,
            stop_ids: None,
            sampling: job.sampling,
            priority: job.priority,
            sink: Box::new(move |event| events.send(event).is_ok()),
            cancelled: Box::new(move || probe.is_closed()),
        })
        .map_err(|error| ApiError::http(503, error.to_string()).with_kind("server_error"))?;
    Ok(Run { receiver })
}

/// How a generation ended, for a route's closing frame or body.
pub struct Ended {
    /// The `OpenAI` finish reason.
    pub reason: &'static str,
    /// It ended at a stop string, which the route found, not the engine.
    pub stop_string: bool,
    /// Seconds to the first token.
    pub prefill_seconds: f64,
    /// Seconds after the first token.
    pub decode_seconds: f64,
    /// Drafted tokens, for a speculative generation.
    pub drafted: usize,
    /// Accepted drafted tokens.
    pub accepted: usize,
    /// `mtplx_stats`.
    pub stats: Value,
}

impl Ended {
    fn stop_string() -> Self {
        Self {
            reason: "stop",
            stop_string: true,
            prefill_seconds: 0.0,
            decode_seconds: 0.0,
            drafted: 0,
            accepted: 0,
            stats: json!({"server": "mtplx-rs", "finish_reason": "stop", "stop_string": true}),
        }
    }

    fn from_generation(generation: &Generation) -> Self {
        let reason = match generation.finish_reason {
            FinishReason::Length => "length",
            FinishReason::Stop | FinishReason::Cancelled => "stop",
        };
        let count = |n: u64| usize::try_from(n).unwrap_or(usize::MAX);
        let (drafted, accepted) = generation.speculation.as_ref().map_or((0, 0), |s| {
            (count(s.drafted_tokens), count(s.accepted_drafts))
        });
        Self {
            reason,
            stop_string: false,
            prefill_seconds: generation.prefill_seconds,
            decode_seconds: generation.decode_seconds,
            drafted,
            accepted,
            stats: json!({
                "server": "mtplx-rs",
                "finish_reason": reason,
                "speculation": generation.speculation,
            }),
        }
    }
}

/// What one engine event turned into.
pub enum Step {
    /// Text the decoder released.
    Deltas(Vec<Delta>),
    /// The last text and how the generation ended.
    Finished(Vec<Delta>, Ended),
    /// The engine failed the request.
    Failed(String),
}

/// Carries one generation's events through its decoder.
pub struct Relay {
    run: Run,
    decoder: DeltaDecoder,
    ids: Vec<i64>,
}

impl Relay {
    /// A relay for `run`, decoded by `decoder`.
    #[must_use]
    pub const fn new(run: Run, decoder: DeltaDecoder) -> Self {
        Self {
            run,
            decoder,
            ids: Vec::new(),
        }
    }

    /// The next step. A stop string cancels the generation.
    pub async fn next(&mut self) -> Step {
        match self.run.next().await {
            Some(Event::Token(id)) => {
                self.ids.push(id);
                let (deltas, end) = self.decoder.push(id);
                if end == TextEnd::StopString {
                    self.run.cancel();
                    Step::Finished(deltas, Ended::stop_string())
                } else {
                    Step::Deltas(deltas)
                }
            }
            Some(Event::Done(generation)) => {
                Step::Finished(self.decoder.finish(), Ended::from_generation(&generation))
            }
            Some(Event::Failed(message)) => Step::Failed(message),
            None => Step::Failed("the engine dropped the request".into()),
        }
    }

    /// The tokens generated so far, stop tokens included (Python counts
    /// them).
    #[must_use]
    pub const fn completion_tokens(&self) -> usize {
        self.ids.len()
    }

    /// The decoder.
    #[must_use]
    pub const fn decoder(&self) -> &DeltaDecoder {
        &self.decoder
    }

    /// The generated text without its stop tokens, special tokens kept
    /// unless `skip_special`.
    #[must_use]
    pub fn text(&self, skip_special: bool) -> String {
        let ids: Vec<u32> = self
            .ids
            .iter()
            .filter(|id| !self.decoder.is_stop_id(**id))
            .filter_map(|&id| u32::try_from(id).ok())
            .collect();
        self.decoder
            .tokenizer()
            .decode(&ids, skip_special)
            .unwrap_or_default()
    }
}

/// `value` as the engine's `f32`.
fn single(value: f64) -> f32 {
    // Shortest round trip, then the nearest f32: exact for any value a
    // client writes with seven significant digits or fewer.
    value.to_string().parse().unwrap_or(f32::NAN)
}

/// The sampling of a request: the pack's defaults, overridden by the
/// request's `temperature`, `top_p`, `top_k` and `seed`.
///
/// # Errors
///
/// A 400 for a `top_p` outside (0, 1].
pub fn sampling(
    state: &AppState,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    seed: Option<i64>,
) -> Result<SamplingParams, ApiError> {
    let mut sampling = state.defaults;
    if let Some(t) = temperature {
        sampling.temperature = single(t);
    }
    if let Some(p) = top_p {
        if !(p > 0.0 && p <= 1.0) {
            return Err(ApiError::bad_request("top_p must be in (0, 1]"));
        }
        sampling.top_p = single(p);
    }
    if let Some(k) = top_k {
        sampling.top_k = usize::try_from(k).unwrap_or(0);
    }
    sampling.seed = seed.and_then(|s| u64::try_from(s).ok());
    Ok(sampling)
}

/// How many tokens a request may generate: what it asked for, within the
/// room the context leaves after the prompt.
///
/// # Errors
///
/// A 400 when the prompt does not fit the context or the request asks for
/// no tokens.
pub fn token_budget(
    state: &AppState,
    prompt_tokens: usize,
    requested: Option<i64>,
) -> Result<usize, ApiError> {
    let limit = state.backend.status().context_limit.unwrap_or(usize::MAX);
    if prompt_tokens > limit {
        return Err(ApiError::bad_request(format!(
            "the prompt has {prompt_tokens} tokens; this server serves contexts up to {limit}"
        )));
    }
    let room = limit.saturating_add(1).saturating_sub(prompt_tokens);
    let budget = match requested {
        None => room,
        Some(n) => usize::try_from(n).unwrap_or(0).min(room),
    };
    if budget == 0 {
        return Err(ApiError::bad_request("max_tokens must be at least 1"));
    }
    Ok(budget)
}
