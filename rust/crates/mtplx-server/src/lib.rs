//! The OpenAI-compatible HTTP API of the MTPLX Rust port.
//!
//! `GET /health`, `GET /v1/models` and `POST /v1/chat/completions`
//! (streaming server-sent events, or one JSON body). Requests are encoded
//! with the pack's Qwen4 chat encoder and served concurrently by the engine
//! thread's scheduler, at the priority `X-MTPLX-Priority` or
//! `metadata.priority` names. A client that goes away cancels its request.
//! With the session bank on, a request resumes from an earlier turn's state
//! when its prompt continues one, and reports what the bank did in
//! `mtplx_stats` as the Python server does.

mod banking;
mod decode;
pub mod session;

pub use decode::{Delta, DeltaDecoder, Part, TextEnd};

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use mtplx_engine::{
    BankOptions, EngineConfig, EngineHandle, EngineState, Event, FinishReason, Generation,
    Priority, Request, SamplingParams,
};
use mtplx_pack::{ChatEncoder, ChatOptions};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::Instrument as _;

/// Errors of the server crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The engine failed to start.
    #[error(transparent)]
    Engine(#[from] mtplx_engine::Error),
    /// The pack's text assets failed to load.
    #[error(transparent)]
    Pack(#[from] mtplx_pack::Error),
    /// The listener failed.
    #[error("{0}")]
    Io(#[from] std::io::Error),
}

/// What the server shares between requests.
pub struct AppState {
    engine: EngineHandle,
    encoder: ChatEncoder,
    model_id: String,
    stop_ids: BTreeSet<i64>,
    defaults: SamplingParams,
    started: Instant,
    /// Whether the engine keeps a session bank.
    banked: bool,
    sessions: Mutex<banking::Sessions>,
}

impl AppState {
    /// Start the engine for the pack at `pack` (the model loads on the engine
    /// thread; requests wait for it) and build the encoder.
    ///
    /// # Errors
    ///
    /// Fails when the tokenizer or the encoder cannot be loaded.
    pub fn start(
        pack: &Path,
        model_id: Option<String>,
        config: EngineConfig,
    ) -> Result<Arc<Self>, Error> {
        Self::start_banked(pack, model_id, config, BankOptions::default())
    }

    /// [`AppState::start`], with the session bank `bank` describes.
    ///
    /// # Errors
    ///
    /// As [`AppState::start`].
    pub fn start_banked(
        pack: &Path,
        model_id: Option<String>,
        config: EngineConfig,
        bank: BankOptions,
    ) -> Result<Arc<Self>, Error> {
        let banked = bank.enabled;
        let engine = EngineHandle::spawn_banked(pack.to_path_buf(), config, bank)?;
        let tokenizer = Arc::clone(engine.tokenizer());
        let stop_ids = mtplx_engine::default_stop_ids(pack, &tokenizer)?;
        let encoder = ChatEncoder::new(pack, tokenizer)?;
        let model_id = model_id.unwrap_or_else(|| {
            pack.file_name()
                .map_or_else(|| "mtplx".to_owned(), |n| n.to_string_lossy().into_owned())
        });
        Ok(Arc::new(Self {
            engine,
            encoder,
            model_id,
            stop_ids,
            defaults: generation_defaults(pack),
            started: Instant::now(),
            banked,
            sessions: Mutex::new(banking::Sessions::default()),
        }))
    }

    /// The engine.
    #[must_use]
    pub fn engine(&self) -> &EngineHandle {
        &self.engine
    }
}

/// The pack's sampling defaults from `generation_config.json`: its
/// temperature, top-p and top-k when it samples, else greedy.
fn generation_defaults(pack: &Path) -> SamplingParams {
    let path: PathBuf = pack.join("generation_config.json");
    let Some(config) = std::fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return SamplingParams::greedy();
    };
    if config.get("do_sample").and_then(Value::as_bool) != Some(true) {
        return SamplingParams::greedy();
    }
    let float = |key: &str, default: f32| {
        config
            .get(key)
            .and_then(Value::as_f64)
            .map_or(default, |v| v.to_string().parse().unwrap_or(default))
    };
    SamplingParams {
        temperature: float("temperature", 1.0),
        top_p: float("top_p", 1.0),
        top_k: config
            .get("top_k")
            .and_then(Value::as_u64)
            .and_then(|k| usize::try_from(k).ok())
            .unwrap_or(0),
        seed: None,
    }
}

/// The routes.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .with_state(state)
}

/// Serve on `listener` until `shutdown` resolves.
///
/// # Errors
///
/// Fails when the listener fails.
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), Error> {
    axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let engine = state.engine.status();
    let status = match engine.state {
        EngineState::Loading => "loading",
        EngineState::Ready | EngineState::Busy => "ok",
        EngineState::Failed(_) | EngineState::Stopped => "error",
    };
    Json(json!({
        "status": status,
        "server": "mtplx-rs",
        "version": env!("CARGO_PKG_VERSION"),
        "model": state.model_id,
        "uptime_seconds": state.started.elapsed().as_secs_f64(),
        "engine": engine,
    }))
}

async fn models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": unix_now(),
            "owned_by": "mtplx",
        }],
    }))
}

/// A `stop` field: one string or several.
#[derive(Deserialize)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Value>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    metadata: Option<Value>,
    #[serde(default)]
    user: Option<Value>,
    #[serde(default)]
    chat_id: Option<Value>,
    #[serde(default)]
    conversation_id: Option<Value>,
}

fn bad_request(message: impl Into<String>) -> Response {
    let body = json!({"error": {"message": message.into(), "type": "invalid_request_error", "code": null}});
    (StatusCode::BAD_REQUEST, Json(body)).into_response()
}

/// What a request resolved to before it reaches the engine.
struct Prepared {
    prompt: Vec<i64>,
    max_tokens: usize,
    sampling: SamplingParams,
    stop_strings: Vec<String>,
    thinking_open: bool,
}

fn prepare(state: &AppState, request: ChatRequest) -> Result<Prepared, Response> {
    if request.n.is_some_and(|n| n != 1) {
        return Err(bad_request("only n = 1 is supported"));
    }
    if request.tools.as_ref().is_some_and(|t| !t.is_empty()) {
        return Err(bad_request(
            "tool calling is not supported by the Rust port yet",
        ));
    }
    let kwargs = request.chat_template_kwargs.unwrap_or(Value::Null);
    let effort = request
        .reasoning_effort
        .or_else(|| {
            request
                .reasoning
                .as_ref()
                .and_then(|r| r.get("effort"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .or_else(|| {
            kwargs
                .get("reasoning_effort")
                .and_then(Value::as_str)
                .map(str::to_owned)
        });
    let options = ChatOptions {
        reasoning_effort: effort,
        enable_thinking: kwargs.get("enable_thinking").and_then(Value::as_bool),
        ..ChatOptions::default()
    };
    let encoded = state
        .encoder
        .encode(&request.messages, &options)
        .map_err(|e| bad_request(e.to_string()))?;
    let prompt: Vec<i64> = encoded.token_ids.iter().map(|&id| i64::from(id)).collect();
    let limit = state.engine.status().context_limit.unwrap_or(usize::MAX);
    if prompt.len() > limit {
        return Err(bad_request(format!(
            "the prompt has {} tokens; this server serves contexts up to {limit}",
            prompt.len()
        )));
    }
    let room = limit.saturating_add(1).saturating_sub(prompt.len());
    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .map_or(room, |m| m.min(room));
    if max_tokens == 0 {
        return Err(bad_request("max_tokens must be at least 1"));
    }
    let mut sampling = state.defaults;
    if let Some(t) = request.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = request.top_p {
        if !(p > 0.0 && p <= 1.0) {
            return Err(bad_request("top_p must be in (0, 1]"));
        }
        sampling.top_p = p;
    }
    if let Some(k) = request.top_k {
        sampling.top_k = usize::try_from(k).unwrap_or(0);
    }
    sampling.seed = request.seed;
    let stop_strings = match request.stop {
        None => Vec::new(),
        Some(StopField::One(s)) => vec![s],
        Some(StopField::Many(v)) => v,
    };
    Ok(Prepared {
        prompt,
        max_tokens,
        sampling,
        stop_strings,
        thinking_open: encoded.thinking_open,
    })
}

fn completion_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    format!("chatcmpl-{nanos:x}")
}

fn finish_name(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        FinishReason::Stop | FinishReason::Cancelled => "stop",
    }
}

/// The request's priority, read as Python reads it: the `X-MTPLX-Priority`
/// header when it is set, else `metadata.priority`; a value neither names
/// is normal priority.
fn request_priority(headers: &HeaderMap, metadata: Option<&Value>) -> Priority {
    let header = headers
        .get("x-mtplx-priority")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let named = header.or_else(|| match metadata?.get("priority")? {
        Value::String(word) if !word.trim().is_empty() => Some(word.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    });
    named
        .as_deref()
        .and_then(Priority::parse)
        .unwrap_or_default()
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<ChatRequest>,
) -> Response {
    let stream = request.stream;
    let priority = request_priority(&headers, request.metadata.as_ref());
    let asked = state.banked.then(|| {
        (
            request.messages.clone(),
            request.metadata.clone(),
            [
                request.user.clone(),
                request.chat_id.clone(),
                request.conversation_id.clone(),
            ],
            request.max_completion_tokens.or(request.max_tokens),
        )
    });
    let span = tracing::debug_span!("http.prepare", stream);
    let prepared = match span.in_scope(|| prepare(&state, request)) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };
    let banking = asked.map(
        |(messages, metadata, [user, chat_id, conversation_id], max)| {
            banking::plan(
                &state.sessions,
                &banking::Asked {
                    headers: &headers,
                    metadata: metadata.as_ref(),
                    body: session::BodyIds {
                        user: user.as_ref(),
                        chat_id: chat_id.as_ref(),
                        conversation_id: conversation_id.as_ref(),
                    },
                    messages: &messages,
                    max_tokens: max,
                },
                &prepared.prompt,
            )
        },
    );
    let (events, receiver) = mpsc::unbounded_channel();
    let decoder = DeltaDecoder::new(
        Arc::clone(state.encoder.tokenizer()),
        prepared.thinking_open,
        state.stop_ids.clone(),
        prepared.stop_strings,
    );
    let prompt_tokens = prepared.prompt.len();
    // The relay drops its receiver when the client goes away, which the
    // engine sees here before its next step; a stop string sets `stop`.
    let probe = events.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let stopping = Arc::clone(&stop);
    let session = banking.as_ref().and_then(|banking| banking.key.clone());
    let bank = banking.map(|banking| BankRelay {
        banking,
        prompt: prepared.prompt.clone(),
        state: Arc::clone(&state),
    });
    let submitted = state.engine.submit(Request {
        prompt: prepared.prompt,
        max_tokens: prepared.max_tokens,
        stop_ids: None,
        sampling: prepared.sampling,
        priority,
        sink: Box::new(move |event| events.send(event).is_ok()),
        cancelled: Box::new(move || probe.is_closed() || stopping.load(Ordering::Relaxed)),
        session,
    });
    if let Err(error) = submitted {
        let body =
            json!({"error": {"message": error.to_string(), "type": "server_error", "code": null}});
        return (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
    }
    let relay = Relay {
        id: completion_id(),
        created: unix_now(),
        model: state.model_id.clone(),
        prompt_tokens,
        completion_tokens: 0,
        decoder,
        receiver,
        stop,
        bank,
        stats: None,
        cached_tokens: None,
    };
    if stream {
        relay.stream()
    } else {
        let span = tracing::debug_span!("http.collect", prompt_tokens);
        relay.collect().instrument(span).await
    }
}

/// Carries one request's engine events to its response.
struct Relay {
    id: String,
    created: u64,
    model: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    decoder: DeltaDecoder,
    receiver: mpsc::UnboundedReceiver<Event>,
    /// Set on a stop string: the engine ends the generation at its next step.
    stop: Arc<AtomicBool>,
    bank: Option<BankRelay>,
    /// The session bank's `mtplx_stats` fields, once the generation ended.
    stats: Option<Value>,
    /// Prompt tokens restored from the bank, once the generation ended.
    cached_tokens: Option<usize>,
}

/// What the relay needs to report the bank's part and remember the turn.
struct BankRelay {
    banking: banking::Banking,
    prompt: Vec<i64>,
    state: Arc<AppState>,
}

/// What one engine event turns into.
enum Step {
    Deltas(Vec<Delta>),
    Finished(Vec<Delta>, &'static str),
    Failed(String),
}

impl Relay {
    async fn next(&mut self) -> Step {
        match self.receiver.recv().await {
            Some(Event::Token(id)) => {
                self.completion_tokens += 1;
                let (deltas, end) = self.decoder.push(id);
                if end == TextEnd::StopString {
                    // The engine ends the generation at its next step; its
                    // last event carries what the bank did.
                    self.stop.store(true, Ordering::Relaxed);
                    while let Some(event) = self.receiver.recv().await {
                        match event {
                            Event::Token(_) => {}
                            Event::Done(generation) => {
                                self.settle(&generation);
                                break;
                            }
                            Event::Failed(_) => break,
                        }
                    }
                    self.receiver.close();
                    Step::Finished(deltas, "stop")
                } else {
                    Step::Deltas(deltas)
                }
            }
            Some(Event::Done(generation)) => {
                self.settle(&generation);
                Step::Finished(self.decoder.finish(), finish_name(generation.finish_reason))
            }
            Some(Event::Failed(message)) => Step::Failed(message),
            None => Step::Failed("the engine dropped the request".into()),
        }
    }

    /// Record what the bank did for `generation`; a turn that ended with a
    /// stop or its budget commits.
    fn settle(&mut self, generation: &Generation) {
        let Some(bank) = &self.bank else {
            return;
        };
        let committed = matches!(
            generation.finish_reason,
            FinishReason::Stop | FinishReason::Length
        )
        .then_some((bank.prompt.as_slice(), generation.tokens.as_slice()));
        let finished = bank.banking.finish(
            &bank.state.sessions,
            generation.session.as_deref(),
            committed,
        );
        self.stats = finished.stats;
        self.cached_tokens = finished.cached_tokens;
    }

    fn usage(&self) -> Value {
        let mut usage = json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        });
        if let Some(cached) = self.cached_tokens {
            usage["prompt_tokens_details"] =
                json!({"cached_tokens": cached.min(self.prompt_tokens)});
        }
        usage
    }

    fn chunk(&self, delta: &Value, finish: Option<&str>) -> Value {
        let mut chunk = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        });
        if finish.is_some() {
            chunk["usage"] = self.usage();
            if let Some(stats) = &self.stats {
                chunk["mtplx_stats"] = stats.clone();
            }
        }
        chunk
    }

    fn delta_json(delta: &Delta) -> Value {
        match delta.part {
            Part::Reasoning => json!({"reasoning_content": delta.text}),
            Part::Content => json!({"content": delta.text}),
        }
    }

    fn stream(mut self) -> Response {
        let (frames, body) = mpsc::channel::<Result<SseEvent, Infallible>>(64);
        let span = tracing::debug_span!(
            "http.stream",
            id = %self.id,
            prompt_tokens = self.prompt_tokens
        );
        let relay = async move {
            let send = |value: &Value| {
                let frames = frames.clone();
                let event = SseEvent::default().data(value.to_string());
                async move { frames.send(Ok(event)).await.is_ok() }
            };
            let first = self.chunk(&json!({"role": "assistant", "content": ""}), None);
            if !send(&first).await {
                return;
            }
            loop {
                // A client that goes away ends the relay, and with it the
                // receiver, at once: during a prefill no event would come
                // to find out with.
                let step = tokio::select! {
                    () = frames.closed() => return,
                    step = self.next() => step,
                };
                let (deltas, finish, error) = match step {
                    Step::Deltas(deltas) => (deltas, None, None),
                    Step::Finished(deltas, reason) => (deltas, Some(reason), None),
                    Step::Failed(message) => (Vec::new(), None, Some(message)),
                };
                for delta in &deltas {
                    if !send(&self.chunk(&Self::delta_json(delta), None)).await {
                        return;
                    }
                }
                if let Some(message) = error {
                    send(&json!({"error": {"message": message, "type": "server_error"}})).await;
                    break;
                }
                if let Some(reason) = finish {
                    send(&self.chunk(&json!({}), Some(reason))).await;
                    break;
                }
            }
            let _ = frames.send(Ok(SseEvent::default().data("[DONE]"))).await;
        };
        tokio::spawn(relay.instrument(span));
        Sse::new(ReceiverStream::new(body))
            .keep_alive(KeepAlive::default())
            .into_response()
    }

    async fn collect(mut self) -> Response {
        let mut reasoning = String::new();
        let mut content = String::new();
        let finish = loop {
            let (deltas, finish) = match self.next().await {
                Step::Deltas(deltas) => (deltas, None),
                Step::Finished(deltas, reason) => (deltas, Some(reason)),
                Step::Failed(message) => {
                    let body = json!({"error": {"message": message, "type": "server_error", "code": null}});
                    return (StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response();
                }
            };
            for delta in deltas {
                match delta.part {
                    Part::Reasoning => reasoning.push_str(&delta.text),
                    Part::Content => content.push_str(&delta.text),
                }
            }
            if let Some(reason) = finish {
                break reason;
            }
        };
        let mut message = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            message["reasoning_content"] = Value::String(reasoning);
        }
        let mut body = json!({
            "id": self.id,
            "object": "chat.completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": self.usage(),
        });
        if let Some(stats) = &self.stats {
            body["mtplx_stats"] = stats.clone();
        }
        Json(body).into_response()
    }
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderMap, HeaderValue};
    use mtplx_engine::Priority;
    use serde_json::json;

    use super::request_priority;

    fn header(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("x-mtplx-priority", HeaderValue::from_str(value).unwrap());
        headers
    }

    #[test]
    fn the_header_names_the_priority_and_wins_over_metadata() {
        let metadata = json!({"priority": "low"});
        assert_eq!(
            request_priority(&header("High"), Some(&metadata)),
            Priority::Foreground
        );
        assert_eq!(
            request_priority(&header(" batch "), None),
            Priority::Background
        );
    }

    #[test]
    fn metadata_names_it_without_the_header() {
        let empty = HeaderMap::new();
        assert_eq!(
            request_priority(&empty, Some(&json!({"priority": "interactive"}))),
            Priority::Foreground
        );
        assert_eq!(
            request_priority(&empty, Some(&json!({"priority": -1}))),
            Priority::Background
        );
        // An empty header is no header.
        assert_eq!(
            request_priority(&header(""), Some(&json!({"priority": 1}))),
            Priority::Foreground
        );
    }

    #[test]
    fn anything_else_is_normal() {
        let empty = HeaderMap::new();
        assert_eq!(request_priority(&empty, None), Priority::Normal);
        assert_eq!(request_priority(&header("asap"), None), Priority::Normal);
        assert_eq!(
            request_priority(&empty, Some(&json!({"priority": true}))),
            Priority::Normal
        );
    }
}
