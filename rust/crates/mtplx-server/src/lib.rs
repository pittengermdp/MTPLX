//! The OpenAI-compatible HTTP API of the MTPLX Rust port.
//!
//! `GET /health`, `GET /v1/models` and `POST /v1/chat/completions`
//! (streaming server-sent events, or one JSON body). Requests are encoded
//! with the pack's Qwen4 chat encoder and served concurrently by the engine
//! thread's scheduler, at the priority `X-MTPLX-Priority` or
//! `metadata.priority` names. A client that goes away cancels its request.

pub mod backend;
mod chat;
mod completions;
mod decode;
mod generate;
mod http;
mod messages;
mod responses;
mod retrieval;

pub use backend::{Backend, FakeBackend, Script};
pub use decode::{Delta, DeltaDecoder, Part, TextEnd};

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::HeaderMap;
use axum::routing::{get, post};
use axum::{Json, Router};
use mtplx_engine::{EngineConfig, EngineHandle, EngineState, Priority, SamplingParams};
use mtplx_pack::ChatEncoder;
use serde_json::{Value, json};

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
    backend: Arc<dyn Backend>,
    encoder: ChatEncoder,
    model_id: String,
    stop_ids: BTreeSet<i64>,
    defaults: SamplingParams,
    started: Instant,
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
        let engine = EngineHandle::spawn_with(pack.to_path_buf(), config)?;
        Self::with_backend(pack, model_id, Arc::new(engine))
    }

    /// Serve the pack at `pack` from `backend` (the engine, or a
    /// [`FakeBackend`] in tests): the encoder, stop ids and sampling
    /// defaults come from the pack, the tokenizer from the backend.
    ///
    /// # Errors
    ///
    /// Fails when the pack's stop ids or chat encoder cannot be loaded.
    pub fn with_backend(
        pack: &Path,
        model_id: Option<String>,
        backend: Arc<dyn Backend>,
    ) -> Result<Arc<Self>, Error> {
        let tokenizer = Arc::clone(backend.tokenizer());
        let stop_ids = mtplx_engine::default_stop_ids(pack, &tokenizer)?;
        let encoder = ChatEncoder::new(pack, tokenizer)?;
        let model_id = model_id.unwrap_or_else(|| {
            pack.file_name()
                .map_or_else(|| "mtplx".to_owned(), |n| n.to_string_lossy().into_owned())
        });
        Ok(Arc::new(Self {
            backend,
            encoder,
            model_id,
            stop_ids,
            defaults: generation_defaults(pack),
            started: Instant::now(),
        }))
    }

    /// The backend serving the requests.
    #[must_use]
    pub fn backend(&self) -> &dyn Backend {
        self.backend.as_ref()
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
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/v1/responses", post(responses::responses))
        .route("/v1/messages", post(messages::messages))
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        .route("/v1/embeddings", post(retrieval::embeddings))
        .route("/v1/rerank", post(retrieval::rerank))
        .fallback(http::not_found)
        .method_not_allowed_fallback(http::method_not_allowed)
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
    let engine = state.backend.status();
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

/// The request's priority, read as Python reads it: the `X-MTPLX-Priority`
/// header when it is set, else `metadata.priority`; a value neither names
/// is normal priority.
pub(crate) fn request_priority(headers: &HeaderMap, metadata: Option<&Value>) -> Priority {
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
