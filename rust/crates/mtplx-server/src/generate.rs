//! Submitting a prompt to the backend and receiving its events: what the
//! chat, completions, Responses and Messages routes share.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mtplx_api::ApiError;
use mtplx_api::chat::{Timings, Usage};
use mtplx_api::encode::Totals;
use mtplx_engine::memory_plan::MemoryPlan;
use mtplx_engine::{
    Event, FinishReason, FirstLogprobs, Generation, Priority, Request, SamplingParams, SessionKey,
    TokenPolicy,
};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::banking::Banking;
use crate::guard::Guard;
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
    /// The alternatives to report with the first token's logprob, for a
    /// request that asked for logprobs.
    pub logprobs_top_k: Option<usize>,
    /// The session the bank runs it in; `None` leaves the bank alone.
    pub session: Option<SessionKey>,
    /// Score the prompt instead of generating, with this many alternatives
    /// at each position (`/v1/completions` echo with logprobs).
    pub score_top_k: Option<usize>,
    /// The sampling policy the engine asks before each position (the
    /// thinking guard).
    pub policy: Option<Box<dyn TokenPolicy>>,
    /// An image request's preprocessed images, in pad order (`None`: text).
    pub vision: Option<Arc<mtplx_vision::VisionInput>>,
}

/// A submitted generation's events. Dropping it, or [`Run::cancel`],
/// cancels the generation before the engine's next step.
pub struct Run {
    receiver: mpsc::UnboundedReceiver<Event>,
    /// Set on a stop string the route found: the engine ends the
    /// generation at its next step and still sends its last event.
    stop: Arc<AtomicBool>,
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

    /// End the generation at the engine's next step, keeping its last
    /// event (which carries what the session bank did).
    fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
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
    let stop = Arc::new(AtomicBool::new(false));
    let stopping = Arc::clone(&stop);
    state
        .backend
        .submit(Request {
            prompt: job.prompt,
            max_tokens: job.max_tokens,
            stop_ids: None,
            sampling: job.sampling,
            priority: job.priority,
            logprobs_top_k: job.logprobs_top_k,
            session: job.session,
            policy: job.policy,
            score_top_k: job.score_top_k,
            sink: Box::new(move |event| events.send(event).is_ok()),
            cancelled: Box::new(move || {
                probe.is_closed()
                    || cancel.load(Ordering::Relaxed)
                    || stopping.load(Ordering::Relaxed)
            }),
            pressure_abort: Some(state.pressure.abort_flag()),
            vision: job.vision,
        })
        .map_err(|error| ApiError::http(503, error.to_string()).with_kind("server_error"))?;
    Ok(Run { receiver, stop })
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
    /// The first token's logprobs, for a request that asked for them.
    pub first_logprobs: Option<FirstLogprobs>,
    /// Prompt tokens the session bank restored, once it reported.
    pub cached_tokens: Option<usize>,
    /// The thinking guard's summary, for a request that ran under one.
    pub thinking_guard: Option<Map<String, Value>>,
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
            first_logprobs: None,
            cached_tokens: None,
            thinking_guard: None,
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
            first_logprobs: generation.first_token_logprobs.as_deref().cloned(),
            cached_tokens: None,
            thinking_guard: None,
        }
    }
}

/// What a relay needs to report the session bank's part in its generation
/// and remember the turn.
pub(crate) struct BankRelay {
    pub(crate) banking: Banking,
    pub(crate) prompt: Vec<i64>,
    pub(crate) state: Arc<AppState>,
}

impl BankRelay {
    /// Record what the bank did for `generation` into `ended`: its
    /// `mtplx_stats` fields and the restored prompt tokens. A turn that
    /// ended at a stop or its budget commits.
    fn settle(&self, generation: &Generation, ended: &mut Ended) {
        let committed = matches!(
            generation.finish_reason,
            FinishReason::Stop | FinishReason::Length
        )
        .then_some((self.prompt.as_slice(), generation.tokens.as_slice()));
        let finished = self.banking.finish(
            &self.state.sessions,
            generation.session.as_deref(),
            committed,
        );
        ended.cached_tokens = finished.cached_tokens;
        if let (Some(Value::Object(fields)), Value::Object(stats)) =
            (finished.stats, &mut ended.stats)
        {
            stats.extend(fields);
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
    // The bank's restored tokens, when it reported; else none on Python's
    // stop-string path and zero otherwise.
    let cached_tokens = ended
        .cached_tokens
        .map(|cached| cached.min(prompt_tokens))
        .or((!ended.stop_string).then_some(0));
    let usage = Usage {
        prompt_tokens,
        completion_tokens,
        cached_tokens,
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

/// Add a request's own `mtplx_stats` keys to the engine's; a key the
/// engine reported keeps the engine's value.
pub fn merge_stats(stats: &mut Value, extra: &Map<String, Value>) {
    if let Value::Object(fields) = stats {
        for (key, value) in extra {
            fields.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }
}

/// What one engine event turned into.
pub enum Step {
    /// Text the decoder released.
    Deltas(Vec<Delta>),
    /// The last text and how the generation ended (boxed: it is the large
    /// one, and comes once).
    Finished(Vec<Delta>, Box<Ended>),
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
    bank: Option<BankRelay>,
    guard: Option<Guard>,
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
            bank: None,
            guard: None,
        }
    }

    /// Report `guard`'s summary when the generation ends.
    #[must_use]
    pub(crate) fn with_guard(mut self, guard: Option<Guard>) -> Self {
        self.guard = guard;
        self
    }

    /// Report the session bank's part in the generation, and remember the
    /// turn, as `bank` says.
    #[must_use]
    pub(crate) fn with_bank(mut self, bank: Option<BankRelay>) -> Self {
        self.bank = bank;
        self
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
                    let mut ended = Ended::stop_string();
                    ended.thinking_guard = self.guard.as_ref().map(|guard| guard.finish(&self.ids));
                    if let Some(bank) = self.bank.take() {
                        // The engine ends the generation at its next step;
                        // its last event carries what the bank did.
                        self.run.stop();
                        while let Some(event) = self.run.next().await {
                            match event {
                                Event::Token(_) => {}
                                Event::Done(generation) => {
                                    bank.settle(&generation, &mut ended);
                                    break;
                                }
                                Event::Failed(_) => break,
                            }
                        }
                    } else {
                        self.run.cancel();
                    }
                    Step::Finished(deltas, Box::new(ended))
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
                let mut ended = Ended::from_generation(&generation);
                ended.thinking_guard = self
                    .guard
                    .as_ref()
                    .map(|guard| guard.finish(&generation.tokens));
                if let Some(bank) = self.bank.take() {
                    bank.settle(&generation, &mut ended);
                }
                Step::Finished(deltas, Box::new(ended))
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

/// The sampling of a request: the pack's defaults, overridden by the live
/// settings, then by the request's `temperature`, `top_p`, `top_k` and
/// `seed`.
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
    let live = state.live_settings();
    if let Some(t) = live.temperature {
        sampling.temperature = single(t);
    }
    if let Some(p) = live.top_p {
        sampling.top_p = single(p);
    }
    if let Some(k) = live.top_k {
        sampling.top_k = usize::try_from(k).unwrap_or(0);
    }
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

/// The served context window, once a prompt of `prompt_tokens` fits it.
///
/// # Errors
///
/// Python's `_reject_prompt_over_context`: a 400 when the prompt fills or
/// overflows the served window, or a 507 when the window was overcommitted
/// past the machine plan's fit and this prompt does not fit in memory.
pub fn context_fits(state: &AppState, prompt_tokens: usize) -> Result<usize, ApiError> {
    let status = state.backend.status();
    let plan = status.memory_plan.as_ref();
    let limit = status
        .context_limit
        .or_else(|| {
            plan.filter(|plan| plan.available && plan.context_window_resolved > 0)
                .and_then(|plan| usize::try_from(plan.context_window_resolved).ok())
        })
        .unwrap_or(usize::MAX);
    let prompt = u64::try_from(prompt_tokens).unwrap_or(u64::MAX);
    let window = u64::try_from(limit).unwrap_or(u64::MAX);
    if prompt >= window {
        let message = format!(
            "This model's maximum context length is {window} tokens, but the prompt alone \
             has {prompt} tokens, leaving no room to generate. {}",
            context_window_advice(plan, window)
        );
        let mut detail = Map::new();
        detail.insert("message".to_owned(), json!(message));
        detail.insert("code".to_owned(), json!("context_length_exceeded"));
        return Err(ApiError::http(400, message)
            .with_code("context_length_exceeded")
            .with_detail(detail));
    }
    if state.allow_swap() {
        return Ok(limit);
    }
    if let Some(plan) =
        plan.filter(|plan| plan.context_overcommitted && plan.context_window_fit > 0)
        && prompt >= plan.context_window_fit
    {
        let fit = plan.context_window_fit;
        let resolved = if plan.context_window_resolved > 0 {
            plan.context_window_resolved
        } else {
            window
        };
        let message = format!(
            "--context-window {resolved} exceeds this machine's memory-plan fit of {fit} \
             tokens, and this prompt ({prompt} tokens) does not fit in memory. Prompts below \
             the fit still serve; reduce the prompt, serve at or below --context-window \
             {fit}, or use q8 KV quantization."
        );
        let mut detail = Map::new();
        detail.insert("message".to_owned(), json!(message));
        detail.insert("code".to_owned(), json!("insufficient_memory"));
        return Err(ApiError::http(507, message)
            .with_code("insufficient_memory")
            .with_detail(detail));
    }
    Ok(limit)
}

/// Python's `_context_window_advice`: what the user can do about a prompt
/// past the served window.
fn context_window_advice(plan: Option<&MemoryPlan>, context_window: u64) -> String {
    let fit = plan.map_or(0, |plan| plan.context_window_fit);
    if fit == 0 {
        return "Reduce the prompt or serve with a larger --context-window.".to_owned();
    }
    if context_window < fit {
        return format!(
            "Reduce the prompt or serve with a larger --context-window (this Mac's memory \
             fits {fit} tokens)."
        );
    }
    if plan.is_some_and(|plan| plan.context_machine_bound && !plan.context_overcommitted) {
        return "This Mac's memory sets the window: shorten or compact the conversation."
            .to_owned();
    }
    "Reduce the prompt.".to_owned()
}

/// How many tokens a request may generate: what it asked for, within the
/// room the context leaves after the prompt and the live
/// `max_response_tokens` cap (Python caps every request with it).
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
    let limit = context_fits(state, prompt_tokens)?;
    let room = limit.saturating_add(1).saturating_sub(prompt_tokens);
    let mut budget = match requested {
        None => room,
        Some(n) => usize::try_from(n).unwrap_or(0).min(room),
    };
    if let Some(cap) = state.live_settings().max_response_tokens
        && cap > 0
    {
        budget = budget.min(usize::try_from(cap).unwrap_or(usize::MAX));
    }
    if budget == 0 {
        return Err(ApiError::bad_request("max_tokens must be at least 1"));
    }
    Ok(budget)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use mtplx_api::settings::validate_update;
    use mtplx_engine::memory_plan::MemoryPlan;
    use serde_json::{Map, Value, json};

    use super::{context_fits, context_window_advice, sampling, token_budget};
    use crate::{AppState, FakeBackend};

    /// A server state over the fake backend, or `None` without the pack.
    fn state() -> Option<Arc<AppState>> {
        let pack: PathBuf = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            PathBuf::from,
        );
        if mtplx_pack::tokenizer_json_path(&pack).is_err() {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return None;
        }
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the tokenizer loads"));
        let backend = Arc::new(FakeBackend::new(tokenizer, &pack));
        Some(AppState::with_backend(&pack, None, backend).expect("the state builds"))
    }

    fn update(state: &AppState, payload: &Value) {
        let payload: &Map<String, Value> = payload.as_object().expect("an object");
        let updates = validate_update(payload).expect("the update validates");
        let _ = state.update_settings(&updates);
    }

    fn plan(fit: u64, resolved: u64, overcommitted: bool, machine_bound: bool) -> MemoryPlan {
        MemoryPlan {
            available: true,
            context_window_fit: fit,
            context_window_resolved: resolved,
            context_overcommitted: overcommitted,
            context_machine_bound: machine_bound,
            ..MemoryPlan::default()
        }
    }

    fn state_with(
        context_limit: usize,
        memory_plan: Option<MemoryPlan>,
        allow_swap: bool,
    ) -> Option<Arc<AppState>> {
        let pack: PathBuf = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            PathBuf::from,
        );
        if mtplx_pack::tokenizer_json_path(&pack).is_err() {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return None;
        }
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the tokenizer loads"));
        let mut backend = FakeBackend::new(tokenizer, &pack).with_context_limit(context_limit);
        if let Some(plan) = memory_plan {
            backend = backend.with_memory_plan(plan);
        }
        let backend = Arc::new(backend);
        if allow_swap {
            Some(
                AppState::with_backend_allow_swap(&pack, None, backend, true)
                    .expect("the state builds"),
            )
        } else {
            Some(AppState::with_backend(&pack, None, backend).expect("the state builds"))
        }
    }

    #[test]
    fn a_full_context_is_refused_with_pythons_400() {
        let Some(state) = state_with(16, None, false) else {
            return;
        };
        let error = context_fits(&state, 16).expect_err("the prompt fills the window");
        assert_eq!(error.status, 400);
        assert_eq!(error.code.as_deref(), Some("context_length_exceeded"));
        assert_eq!(error.kind(), "invalid_request_error");
        assert_eq!(
            error.message,
            "This model's maximum context length is 16 tokens, but the prompt alone has 16 \
             tokens, leaving no room to generate. Reduce the prompt or serve with a larger \
             --context-window."
        );
        let detail = error.detail.as_deref().expect("a structured detail");
        assert_eq!(detail["message"], error.message);
        assert_eq!(detail["code"], "context_length_exceeded");
        assert_eq!(context_fits(&state, 15).expect("one token left"), 16);
    }

    #[test]
    fn an_overcommitted_plan_refuses_a_prompt_past_the_fit_with_507() {
        let Some(state) = state_with(16, Some(plan(8, 16, true, false)), false) else {
            return;
        };
        let error = context_fits(&state, 8).expect_err("the prompt reaches the fit");
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert_eq!(error.kind(), "server_error");
        assert_eq!(
            error.message,
            "--context-window 16 exceeds this machine's memory-plan fit of 8 tokens, and this \
             prompt (8 tokens) does not fit in memory. Prompts below the fit still serve; \
             reduce the prompt, serve at or below --context-window 8, or use q8 KV quantization."
        );
        let detail = error.detail.as_deref().expect("a structured detail");
        assert_eq!(detail["message"], error.message);
        assert_eq!(detail["code"], "insufficient_memory");
        assert_eq!(context_fits(&state, 7).expect("below the fit"), 16);
    }

    #[test]
    fn allow_swap_skips_the_plan_refusal_but_not_the_window() {
        let Some(state) = state_with(16, Some(plan(8, 16, true, false)), true) else {
            return;
        };
        assert_eq!(context_fits(&state, 12).expect("admitted past the fit"), 16);
        let error = context_fits(&state, 16).expect_err("the window still refuses");
        assert_eq!(error.status, 400);
        assert_eq!(error.code.as_deref(), Some("context_length_exceeded"));
    }

    #[test]
    fn context_advice_matches_pythons_cases() {
        assert_eq!(
            context_window_advice(None, 16),
            "Reduce the prompt or serve with a larger --context-window."
        );
        assert_eq!(
            context_window_advice(Some(&plan(32, 16, false, false)), 16),
            "Reduce the prompt or serve with a larger --context-window (this Mac's memory fits \
             32 tokens)."
        );
        assert_eq!(
            context_window_advice(Some(&plan(16, 16, false, true)), 16),
            "This Mac's memory sets the window: shorten or compact the conversation."
        );
        assert_eq!(
            context_window_advice(Some(&plan(8, 16, true, false)), 16),
            "Reduce the prompt."
        );
        assert_eq!(
            context_window_advice(Some(&plan(8, 16, false, false)), 16),
            "Reduce the prompt."
        );
    }

    #[test]
    fn live_settings_are_defaults_the_request_overrides() {
        let Some(state) = state() else { return };
        update(&state, &json!({"temperature": 0.3, "top_k": 7}));
        let live = sampling(&state, None, None, None, None).expect("sampling");
        assert!((live.temperature - 0.3).abs() < 1e-6);
        assert_eq!(live.top_k, 7);
        let asked = sampling(&state, Some(0.9), None, Some(3), None).expect("sampling");
        assert!((asked.temperature - 0.9).abs() < 1e-6);
        assert_eq!(asked.top_k, 3);
    }

    #[test]
    fn thinking_and_effort_follow_the_live_settings() {
        let Some(state) = state() else { return };
        let prompt = |body: &Value| {
            crate::chat::prompt_tokens(&state, &axum::http::HeaderMap::new(), body, &[])
                .expect("encodes")
        };
        let plain = json!({"messages": [{"role": "user", "content": "Hi"}]});
        let off =
            json!({"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": false});
        let on = json!({"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true});
        let thinking = prompt(&plain);
        assert_ne!(thinking, prompt(&off));
        update(&state, &json!({"reasoning": "off"}));
        assert_eq!(prompt(&plain), prompt(&off));
        assert_eq!(prompt(&on), thinking);
    }

    #[test]
    fn the_live_response_cap_bounds_every_request() {
        let Some(state) = state() else { return };
        assert_eq!(token_budget(&state, 10, Some(100)).expect("budget"), 100);
        update(&state, &json!({"max_response_tokens": 5}));
        assert_eq!(token_budget(&state, 10, Some(100)).expect("budget"), 5);
        assert_eq!(token_budget(&state, 10, None).expect("budget"), 5);
        assert_eq!(token_budget(&state, 10, Some(3)).expect("budget"), 3);
    }
}
