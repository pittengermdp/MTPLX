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

// The AIME persistence row is one large `json!` object; its macro expansion
// needs more than the default recursion budget in debug and release builds.
#![recursion_limit = "512"]

pub mod admin;
mod admission;
mod agent_policy;
pub mod aime;
pub mod backend;
mod banking;
mod chat;
mod chat_ui;
pub mod client_controls;
mod completions;
mod dashboard;
mod decode;
mod diagnostics;
mod docs;
mod failure;
mod gate;
mod generate;
mod guard;
mod http;
mod info;
mod logprobs;
mod memory_footprint;
mod memory_guard;
mod messages;
mod models;
pub mod origin;
mod responses;
mod retrieval;
pub mod security;
pub mod session;
mod settings_view;
pub mod telemetry_file;
pub mod thermal;
mod vision;

pub use admin::{AdminFuture, NoSessionBank, SessionAdmin};
pub use backend::{Backend, FakeBackend, Script, Steered};
pub use decode::{Delta, DeltaDecoder, Part, TextEnd};
pub use guard::GuardEnv;
pub use security::SecurityConfig;

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Instant;

use axum::Router;
use axum::http::HeaderMap;
use axum::routing::{MethodFilter, get, on, post};
use mtplx_api::settings::LiveSettings;
use mtplx_engine::{BankOptions, EngineConfig, EngineHandle, Priority, SamplingParams};
use mtplx_pack::ChatEncoder;
use serde_json::{Map, Value};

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
    telemetry: info::Telemetry,
    /// The live settings `POST /v1/mtplx/settings` writes.
    settings: Mutex<LiveSettings>,
    /// What the session admin routes read: no bank until one is set.
    admin: RwLock<Arc<dyn SessionAdmin>>,
    /// The gate every request passes: the origin policy, the API key and
    /// the rate limiter, and the browser sign-in's tickets.
    gate: RwLock<Arc<gate::Gate>>,
    /// Whether the engine keeps a session bank.
    banked: bool,
    /// Whether `--allow-swap` / `MTPLX_ALLOW_SWAP` was on at startup.
    allow_swap: bool,
    sessions: Mutex<banking::Sessions>,
    /// The environment the client-controls gate reads.
    controls_env: client_controls::ControlsEnv,
    /// What the settings record reads from the pack.
    pack_facts: settings_view::PackFacts,
    /// What the thinking guard's resolution reads: the operator budget and
    /// the environment.
    guard_settings: RwLock<guard::GuardSettings>,
    /// The guard's markers and bridge, encoded once.
    guard_encodings: guard::Encodings,
    /// The fan state the thermal routes and `/health` read.
    fans: RwLock<Arc<thermal::Fans>>,
    /// The pack's image contract; `None` for a text-only pack.
    vision: Option<vision::Vision>,
    /// The launch's tool prompt mode: `hybrid`, `native` or `compact`.
    tool_prompt_mode: RwLock<String>,
    /// The memory-pressure guard's readings, actions and health.
    pressure: memory_guard::PressureState,
    /// The AIME 2026 run registry, its persistence directory and the base
    /// URL its runner calls (set by [`serve`] to the listener's address).
    aime: aime::AimeManager,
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

    /// [`AppState::start`], with the session bank `bank` describes; with
    /// one on, the session admin routes answer from it.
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
        let state = Self::build(pack, model_id, Arc::new(engine), banked)?;
        if banked {
            state.set_session_admin(Arc::new(admin::BankAdmin::new(&state)));
        }
        Ok(state)
    }

    /// Serve the pack at `pack` from `backend` (the engine, or a
    /// [`FakeBackend`] in tests), without a session bank: the encoder, stop
    /// ids and sampling defaults come from the pack, the tokenizer from the
    /// backend.
    ///
    /// # Errors
    ///
    /// Fails when the pack's stop ids or chat encoder cannot be loaded.
    pub fn with_backend(
        pack: &Path,
        model_id: Option<String>,
        backend: Arc<dyn Backend>,
    ) -> Result<Arc<Self>, Error> {
        Self::build(pack, model_id, backend, false)
    }

    /// [`AppState::with_backend`], for a backend that keeps a session bank: the
    /// session admin routes answer from its [`Backend::bank`].
    ///
    /// # Errors
    ///
    /// As [`AppState::with_backend`].
    pub fn with_banked_backend(
        pack: &Path,
        model_id: Option<String>,
        backend: Arc<dyn Backend>,
    ) -> Result<Arc<Self>, Error> {
        let state = Self::build(pack, model_id, backend, true)?;
        state.set_session_admin(Arc::new(admin::BankAdmin::new(&state)));
        Ok(state)
    }

    /// [`AppState::with_backend`], for a backend that keeps a session bank
    /// when `banked`.
    fn build(
        pack: &Path,
        model_id: Option<String>,
        backend: Arc<dyn Backend>,
        banked: bool,
    ) -> Result<Arc<Self>, Error> {
        let allow_swap = mtplx_engine::memory_plan::allow_swap_from_env();
        Self::build_with(pack, model_id, backend, banked, allow_swap)
    }

    /// [`AppState::build`] with the startup `--allow-swap` state already
    /// resolved, so tests can set it without mutating the process
    /// environment.
    fn build_with(
        pack: &Path,
        model_id: Option<String>,
        backend: Arc<dyn Backend>,
        banked: bool,
        allow_swap: bool,
    ) -> Result<Arc<Self>, Error> {
        let tokenizer = Arc::clone(backend.tokenizer());
        let stop_ids = mtplx_engine::default_stop_ids(pack, &tokenizer)?;
        let encoder = ChatEncoder::new(pack, tokenizer)?;
        let model_id = model_id.unwrap_or_else(|| {
            pack.file_name()
                .map_or_else(|| "mtplx".to_owned(), |n| n.to_string_lossy().into_owned())
        });
        let fans = thermal::Fans::from_env();
        fans.watch_backend(Arc::clone(&backend));
        Ok(Arc::new(Self {
            backend,
            encoder,
            model_id,
            stop_ids,
            defaults: generation_defaults(pack),
            started: Instant::now(),
            telemetry: info::Telemetry::new(pack),
            settings: Mutex::new(LiveSettings::default()),
            admin: RwLock::new(Arc::new(NoSessionBank)),
            gate: RwLock::new(Arc::new(gate::Gate::new(SecurityConfig::default()))),
            banked,
            allow_swap,
            sessions: Mutex::new(banking::Sessions::default()),
            controls_env: client_controls::ControlsEnv::from_env(),
            pack_facts: settings_view::PackFacts::read(pack),
            guard_settings: RwLock::new(guard::GuardSettings::default()),
            guard_encodings: guard::Encodings::default(),
            fans: RwLock::new(Arc::new(fans)),
            vision: vision::Vision::for_pack(pack),
            tool_prompt_mode: RwLock::new(
                std::env::var("MTPLX_TOOL_PROMPT_MODE")
                    .ok()
                    .map(|mode| mode.trim().to_ascii_lowercase())
                    .filter(|mode| matches!(mode.as_str(), "hybrid" | "native" | "compact"))
                    .unwrap_or_else(|| "hybrid".to_owned()),
            ),
            pressure: memory_guard::PressureState::new(),
            aime: aime::AimeManager::new(),
        }))
    }

    /// Whether `--allow-swap` / `MTPLX_ALLOW_SWAP` was on when the server
    /// started. The flag is read once at startup and does not change while
    /// the process serves.
    #[must_use]
    pub fn allow_swap(&self) -> bool {
        self.allow_swap
    }

    /// [`AppState::with_backend`] with an explicit startup `allow_swap`
    /// state, for tests that cannot depend on the process environment.
    #[cfg(test)]
    pub(crate) fn with_backend_allow_swap(
        pack: &Path,
        model_id: Option<String>,
        backend: Arc<dyn Backend>,
        allow_swap: bool,
    ) -> Result<Arc<Self>, Error> {
        Self::build_with(pack, model_id, backend, false, allow_swap)
    }

    /// Set the tool prompt mode the settings report, from
    /// `--tool-prompt-mode`. Python accepts `hybrid`, `native` and `compact`;
    /// the Qwen4 clean-room encoder renders the native XML tools in every
    /// mode, which is what the live service's Qwen4 requests actually send.
    pub fn set_tool_prompt_mode(&self, mode: &str) {
        *self
            .tool_prompt_mode
            .write()
            .unwrap_or_else(PoisonError::into_inner) = mode.trim().to_ascii_lowercase();
    }

    /// The tool prompt mode the launch selected.
    #[must_use]
    pub fn tool_prompt_mode(&self) -> String {
        self.tool_prompt_mode
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The operator's thinking budget for agent requests
    /// (`--agent-thinking-budget`): `off` (the default), `auto` (by the
    /// resolved effort) or a number of tokens.
    pub fn set_agent_thinking_budget(&self, budget: &str) {
        budget.clone_into(
            &mut self
                .guard_settings
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .agent_thinking_budget,
        );
    }

    /// Read the thinking guard's variables (`MTPLX_THINKING_*`) from `env`
    /// instead of the process environment.
    pub fn set_guard_env(&self, env: GuardEnv) {
        self.guard_settings
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .env = env;
    }

    /// What the thinking guard's resolution reads now.
    pub(crate) fn guard_settings(&self) -> guard::GuardSettings {
        self.guard_settings
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Answer the session admin routes, and the snapshot's session fields,
    /// from `admin` (the session bank, once it runs) instead of the empty
    /// answers of a server without one.
    pub fn set_session_admin(&self, admin: Arc<dyn SessionAdmin>) {
        *self.admin.write().unwrap_or_else(PoisonError::into_inner) = admin;
    }

    /// The security policy the gate enforces, swapped the way
    /// [`Self::set_session_admin`] swaps the session admin: a deployment
    /// sets its API key, rate limit and CORS origins once at startup, and
    /// tests swap it per case. The rate limiter and the ticket store are
    /// new with the policy.
    pub fn set_security(&self, config: SecurityConfig) {
        *self.gate.write().unwrap_or_else(PoisonError::into_inner) =
            Arc::new(gate::Gate::new(config));
    }

    /// The gate, taken out of the lock so an answer can wait.
    pub(crate) fn gate(&self) -> Arc<gate::Gate> {
        Arc::clone(&self.gate.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// Read and command the fans through `fans` instead of the fan state
    /// the process environment gives (tests point it at a sandbox).
    pub fn set_fans(&self, fans: thermal::Fans) {
        fans.watch_backend(Arc::clone(&self.backend));
        *self.fans.write().unwrap_or_else(PoisonError::into_inner) = Arc::new(fans);
    }

    /// Start Python's `--enable-thermal-poll` loop: read the fans every
    /// second for the snapshot and the metrics stream. Call it inside the
    /// runtime; it runs until the runtime ends.
    pub fn start_thermal_poll(self: &Arc<Self>) {
        tokio::spawn(thermal::poll_fans(Arc::clone(self)));
    }

    /// The fan state, taken out of the lock.
    pub(crate) fn fans(&self) -> Arc<thermal::Fans> {
        Arc::clone(&self.fans.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// The session admin, taken out of the lock so an answer can wait.
    pub(crate) fn session_admin(&self) -> Arc<dyn SessionAdmin> {
        Arc::clone(&self.admin.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// The AIME run registry.
    pub(crate) fn aime(&self) -> &aime::AimeManager {
        &self.aime
    }

    /// The live settings as they stand.
    pub(crate) fn live_settings(&self) -> LiveSettings {
        self.settings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The `managed_client_controls` policy in force: the live setting,
    /// else `MTPLX_MANAGED_CLIENT_CONTROLS`, else `auto`.
    pub(crate) fn managed_client_controls(&self) -> String {
        client_controls::managed_client_controls(
            self.live_settings().managed_client_controls.as_deref(),
            self.controls_env.managed_client_controls.as_deref(),
        )
    }

    /// Who owns a request's sampler and thinking controls.
    pub(crate) fn request_controls(
        &self,
        headers: &HeaderMap,
        metadata: Option<&Value>,
    ) -> client_controls::RequestControls {
        client_controls::RequestControls::resolve(
            headers,
            metadata,
            self.live_settings().managed_client_controls.as_deref(),
            &self.controls_env,
        )
    }

    /// Store a validated settings update; Python's `applied` object.
    pub fn update_settings(&self, updates: &[(String, Value)]) -> Map<String, Value> {
        self.settings
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .apply(updates)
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
        .route("/", get(chat_ui::page).head(chat_ui::head))
        .route("/openapi.json", get(docs::openapi))
        .route("/docs", get(docs::docs))
        .route("/docs/oauth2-redirect", get(docs::oauth2_redirect))
        .route("/redoc", get(docs::redoc))
        .route(
            "/docs/",
            get(|| async { axum::response::Redirect::temporary("/docs") }),
        )
        .route(
            "/redoc/",
            get(|| async { axum::response::Redirect::temporary("/redoc") }),
        )
        .route("/dashboard", get(dashboard::root))
        .route("/dashboard/", get(dashboard::page))
        .route("/dashboard/{*path}", get(dashboard::file))
        .route("/health", get(info::health))
        .route("/v1/models", get(models::list))
        .route("/api/v1/models", get(models::api_list))
        .route("/v1", get(info::root))
        .route("/metrics", get(info::metrics))
        .route("/v1/mtplx/app/capabilities", get(info::capabilities))
        .route("/v1/mtplx/snapshot", get(info::snapshot_route))
        .route("/v1/mtplx/telemetry", get(info::telemetry))
        .route("/v1/mtplx/telemetry.bin", get(info::telemetry))
        .route("/v1/mtplx/metrics/stream", get(info::metrics_stream))
        .route("/v1/mtplx/prefill_history", get(info::prefill_history))
        .route("/v1/mtplx/flight", get(info::flight))
        .route("/v1/mtplx/thermal/status", get(thermal::status))
        .route("/mtplx/thermal/status", get(thermal::status))
        .route("/v1/mtplx/thermal/fan_mode", post(thermal::fan_mode))
        .route("/mtplx/thermal/fan_mode", post(thermal::fan_mode))
        .route("/v1/mtplx/cancel/{request_id}", post(info::cancel))
        .route("/v1/mtplx/benchmarks/aime/start", post(aime::start))
        .route("/v1/mtplx/benchmarks/aime/active", get(aime::active))
        .route("/v1/mtplx/benchmarks/aime/history", get(aime::history))
        .route("/v1/mtplx/benchmarks/aime/{run_id}", get(aime::snapshot))
        .route(
            "/v1/mtplx/benchmarks/aime/{run_id}/pause",
            post(aime::pause),
        )
        .route(
            "/v1/mtplx/benchmarks/aime/{run_id}/resume",
            post(aime::resume),
        )
        .route("/v1/mtplx/benchmarks/aime/{run_id}/skip", post(aime::skip))
        .route(
            "/v1/mtplx/benchmarks/aime/{run_id}/cancel",
            post(aime::cancel),
        )
        .route(
            "/v1/mtplx/benchmarks/aime/{run_id}/stream",
            get(aime::stream),
        )
        .route(
            "/v1/mtplx/settings",
            get(info::settings_get).post(info::settings_post),
        )
        .route(
            "/mtplx/settings",
            get(info::settings_get).post(info::settings_post),
        )
        .route(
            security::BROWSER_AUTH_PATH,
            on(MethodFilter::GET, gate::browser_auth_get).post(gate::browser_auth_post),
        )
        .route(
            security::BROWSER_AUTH_TICKET_PATH,
            post(gate::browser_auth_ticket),
        )
        .route("/admin/sessions", get(info::admin_sessions))
        .route(
            "/admin/sessions/{session_id}/clear",
            post(info::admin_session_clear),
        )
        .route("/admin/cache/clear", post(info::admin_cache_clear))
        .route("/admin/cache/ssd", get(info::admin_ssd_cache))
        .route("/admin/cache/ssd/archive", post(info::admin_ssd_archive))
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::completions))
        .route("/v1/responses", post(responses::responses))
        .route("/v1/messages", post(messages::messages))
        .route("/v1/messages/count_tokens", post(messages::count_tokens))
        .route("/v1/embeddings", post(retrieval::embeddings))
        .route("/v1/rerank", post(retrieval::rerank))
        .fallback(http::not_found)
        .method_not_allowed_fallback(http::method_not_allowed)
        // The last layer runs first: the origin policy is outermost, so a
        // foreign origin is refused before it spends a key check or a
        // rate-limit slot, and a preflight is answered before the key gate
        // would 401 it. Both wrap the fallbacks too. The smart fan lease is
        // innermost, as Python adds its middleware first, so a refused request
        // never boosts the fans.
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            thermal::smart_fan_arrival,
        ))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            gate::auth_rate_limit,
        ))
        .layer(axum::middleware::from_fn_with_state(
            Arc::clone(&state),
            gate::origin_policy,
        ))
        .with_state(state)
}

/// Serve on `listener` until `shutdown` resolves. Every request carries
/// the peer's address as a `ConnectInfo` extension, the rate limiter's
/// bucket.
///
/// # Errors
///
/// Fails when the listener fails.
pub async fn serve(
    listener: tokio::net::TcpListener,
    state: Arc<AppState>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), Error> {
    let fans = state.fans();
    // The AIME runner calls this server's own `/v1/chat/completions`; record
    // the listener's reachable loopback URL before requests can start runs.
    if let Ok(address) = listener.local_addr() {
        let host = match address.ip() {
            std::net::IpAddr::V4(ip) if ip.is_unspecified() => "127.0.0.1".to_owned(),
            std::net::IpAddr::V6(ip) if ip.is_unspecified() => "[::1]".to_owned(),
            std::net::IpAddr::V6(ip) => format!("[{ip}]"),
            std::net::IpAddr::V4(ip) => ip.to_string(),
        };
        state
            .aime()
            .set_base_url(format!("http://{host}:{}", address.port()));
    }
    // Python's lifespan: the thermal-pressure sampler and the Overdrive
    // governor start before the first request and stop after the last; the
    // governor gives back what it changed.
    let starting = Arc::clone(&fans);
    let _ = tokio::task::spawn_blocking(move || {
        let _ = mtplx_thermal::thermal_pressure::start_process_sampler();
        starting.start_overdrive();
    })
    .await;
    let pressure_guard = memory_guard::memory_pressure_guard_enabled().then(|| {
        let (stop, stopped) = tokio::sync::watch::channel(false);
        let guarded = Arc::clone(&state);
        (stop, tokio::spawn(memory_guard::run(guarded, stopped)))
    });
    let served = axum::serve(
        listener,
        router(Arc::clone(&state)).into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown)
    .await;
    if let Some((stop, task)) = pressure_guard {
        let _ = stop.send(true);
        let _ = task.await;
    }
    // Stop the smart fan worker so no boost starts after the last request;
    // the exit cleanups give boosted fans back.
    let _ = tokio::task::spawn_blocking(move || {
        mtplx_thermal::thermal_pressure::process_sampler().stop(1.0);
        fans.stop_overdrive("server_shutdown");
        fans.shutdown_smart();
    })
    .await;
    // Stop any AIME run still streaming its own chat requests.
    state.aime().shutdown();
    served?;
    Ok(())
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
