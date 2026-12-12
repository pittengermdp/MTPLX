//! Submitting a prompt to the backend and receiving its events: what the
//! chat, completions, Responses and Messages routes share.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mtplx_api::ApiError;
use mtplx_api::chat::{Timings, Usage};
use mtplx_api::encode::Totals;
use mtplx_engine::{Event, FinishReason, Generation, Priority, Request, SamplingParams};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{AppState, Delta, DeltaDecoder, Part, TextEnd};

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

/// Submit `job`; setting `cancel` stops it before the engine's next step,
/// which then finishes it as cancelled.
///
/// # Errors
///
/// A 503 when the backend refuses it (the engine has stopped).
pub fn submit_with(state: &AppState, job: Job, cancel: Arc<AtomicBool>) -> Result<Run, ApiError> {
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
            cancelled: Box::new(move || probe.is_closed() || cancel.load(Ordering::Relaxed)),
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

/// The closing `usage`, `mtplx_stats` and `timings` of a chat or
/// completions answer. Python's stop-string path reports neither the cache
/// nor the reasoning count, and zero times.
#[must_use]
pub fn totals(
    prompt_tokens: usize,
    ended: &Ended,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
) -> Totals {
    let timed = |seconds: f64| if ended.stop_string { 0.0 } else { seconds };
    let usage = Usage {
        prompt_tokens,
        completion_tokens,
        cached_tokens: (!ended.stop_string).then_some(0),
        reasoning_tokens: reasoning_tokens.filter(|_| !ended.stop_string),
    };
    let timings = Timings {
        prompt_n: prompt_tokens,
        predicted_n: completion_tokens,
        prompt_seconds: timed(ended.prefill_seconds),
        decode_seconds: timed(ended.decode_seconds),
        draft_n: ended.drafted,
        draft_n_accepted: ended.accepted,
    };
    Totals {
        usage: usage.to_openai(),
        stats: ended.stats.clone(),
        timings: timings.to_json(),
    }
}

/// The 501 for a logprobs request: the engine does not return logprobs
/// yet, and a missing `logprobs` field must never pass for an answer.
#[must_use]
pub fn logprobs_unserved() -> ApiError {
    ApiError::http(
        501,
        "logprobs are not served by the MTPLX Rust port yet; omit logprobs and top_logprobs",
    )
}

/// What one engine event turned into.
pub enum Step {
    /// Text the decoder released.
    Deltas(Vec<Delta>),
    /// The last text and how the generation ended.
    Finished(Vec<Delta>, Ended),
    /// The engine failed the request.
    Failed(String),
    /// A `<tool_call>` block closed: its text, markup included.
    ToolBlock(String),
}

/// The ids that open and close a tool-call block, when the relay cuts them
/// out of the text.
struct ToolBlocks {
    open: u32,
    close: u32,
    /// The ids of the block being generated, from its open tag.
    current: Option<Vec<u32>>,
}

/// Carries one generation's events through its decoder.
pub struct Relay {
    run: Run,
    decoder: DeltaDecoder,
    ids: Vec<i64>,
    tool_blocks: Option<ToolBlocks>,
}

impl Relay {
    /// A relay for `run`, decoded by `decoder`.
    #[must_use]
    pub const fn new(run: Run, decoder: DeltaDecoder) -> Self {
        Self {
            run,
            decoder,
            ids: Vec::new(),
            tool_blocks: None,
        }
    }

    /// Cut `<tool_call>` blocks out of the text: each comes back whole as a
    /// [`Step::ToolBlock`] when it closes. A tokenizer without the two tags
    /// leaves the text as it is.
    #[must_use]
    pub fn with_tool_blocks(mut self) -> Self {
        let tokenizer = self.decoder.tokenizer();
        if let (Some(open), Some(close)) = (
            tokenizer.token_to_id("<tool_call>"),
            tokenizer.token_to_id("</tool_call>"),
        ) {
            self.tool_blocks = Some(ToolBlocks {
                open,
                close,
                current: None,
            });
        }
        self
    }

    /// A tool-call block's ids, or the id that opens one, as a step.
    fn tool_step(&mut self, id: i64) -> Option<Step> {
        let blocks = self.tool_blocks.as_mut()?;
        let id = u32::try_from(id).ok()?;
        if let Some(current) = blocks.current.as_mut() {
            current.push(id);
            if id != blocks.close {
                return Some(Step::Deltas(Vec::new()));
            }
            let ids = blocks.current.take().unwrap_or_default();
            let text = self
                .decoder
                .tokenizer()
                .decode(&ids, false)
                .unwrap_or_default();
            return Some(Step::ToolBlock(text));
        }
        if id == blocks.open {
            blocks.current = Some(vec![id]);
            // The decoder sees the open tag: it ends a thought, and as a
            // special token it adds no text.
            let (deltas, _) = self.decoder.push(i64::from(id));
            return Some(Step::Deltas(deltas));
        }
        None
    }

    /// The next step. A stop string cancels the generation.
    pub async fn next(&mut self) -> Step {
        match self.run.next().await {
            Some(Event::Token(id)) => {
                self.ids.push(id);
                if let Some(step) = self.tool_step(id) {
                    return step;
                }
                let (deltas, end) = self.decoder.push(id);
                if end == TextEnd::StopString {
                    self.run.cancel();
                    Step::Finished(deltas, Ended::stop_string())
                } else {
                    Step::Deltas(deltas)
                }
            }
            Some(Event::Done(generation)) => {
                let mut deltas = self.decoder.finish();
                // A block the generation never closed stays content.
                if let Some(ids) = self.tool_blocks.as_mut().and_then(|b| b.current.take()) {
                    let text = self
                        .decoder
                        .tokenizer()
                        .decode(&ids, false)
                        .unwrap_or_default();
                    deltas.push(Delta {
                        part: Part::Content,
                        text,
                    });
                }
                Step::Finished(deltas, Ended::from_generation(&generation))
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
