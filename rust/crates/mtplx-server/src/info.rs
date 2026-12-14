//! The info, admin and telemetry routes the app, the dashboard and the CLI
//! read: `/health`, `/v1/models`, `/v1`, `/metrics`, `/v1/mtplx/*` and
//! `/admin/*`. Their shapes follow the Python server's where a client reads
//! a field (`side-session-notes/.../phase6-info-route-client-fields.md`);
//! what the Rust port does not run (fan control, the SSD cache, the session
//! bank's internals) answers in the same shape, empty or unavailable.
//!
//! [`Telemetry`] keeps what the routes report: the requests in flight, each
//! finished request's row, the prefill history and lifetime totals. A
//! [`Ticket`] registers a request while it runs and records its row.

use std::collections::{BTreeMap, VecDeque};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, header};
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use mtplx_api::compute_mode::{self, ProfileIdentity};
use mtplx_api::settings::{LiveSettings, MUTABLE_KEYS, RESTART_REQUIRED_KEYS, validate_update};
use mtplx_api::sse::SseFrame;
use mtplx_engine::{EngineState, EngineStatus};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::generate::Ended;
use crate::http::{self, error_response, event_stream, json_body};

/// Finished-request rows kept for `/metrics` and the snapshot.
const RECENT_ROWS: usize = 32;
/// Prefill samples kept for `/v1/mtplx/prefill_history`.
const PREFILL_CAPACITY: usize = 100;
/// The rolling decode-rate window, in seconds.
const ROLLING_WINDOW_S: f64 = 300.0;
/// Characters of the prompt an in-flight row previews.
const PREVIEW_CHARS: usize = 120;

/// Seconds since the Unix epoch.
pub(crate) fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// `sysctl -n <name>`, trimmed.
fn sysctl(name: &str) -> Option<String> {
    let output = Command::new("/usr/sbin/sysctl")
        .args(["-n", name])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!text.is_empty()).then_some(text)
}

/// The machine, as `/health` and the snapshot report it.
fn machine() -> Value {
    json!({
        "chip": sysctl("machdep.cpu.brand_string"),
        "machine_model": sysctl("hw.model"),
        "unified_memory_bytes": sysctl("hw.memsize").and_then(|m| m.parse::<u64>().ok()),
    })
}

/// `count` as an `f64` (counts past `u32::MAX` saturate).
fn float(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

fn rate(count: usize, seconds: f64) -> Option<f64> {
    (seconds > 0.0).then(|| float(count) / seconds)
}

/// A request while it runs.
struct InFlight {
    started_s: f64,
    started: Instant,
    endpoint: &'static str,
    prompt_tokens: usize,
    preview: String,
    cancel: Arc<AtomicBool>,
    generated: Arc<AtomicUsize>,
}

impl InFlight {
    fn row(&self, id: &str, model: &str) -> Value {
        let generated = self.generated.load(Ordering::Relaxed);
        let age = self.started.elapsed().as_secs_f64();
        json!({
            "request_id": id,
            "session_id": null,
            "model": model,
            "endpoint": self.endpoint,
            "started_s": self.started_s,
            "age_s": age,
            "prompt_preview": self.preview,
            "prompt_tokens": self.prompt_tokens,
            "cancelled": self.cancel.load(Ordering::Relaxed),
            "last_progress": {
                "completion_tokens": generated,
                "generated_tokens": generated,
                "decode_elapsed_s": age,
                "decode_tok_s": rate(generated, age),
            },
        })
    }
}

#[derive(Default)]
struct Lifetime {
    prompt_tokens: usize,
    completion_tokens: usize,
    requests: usize,
    cancelled: usize,
}

#[derive(Default)]
struct Inner {
    in_flight: BTreeMap<String, InFlight>,
    recent: VecDeque<Value>,
    prefill: VecDeque<Value>,
    rolling: VecDeque<(f64, f64)>,
    sticky_max: f64,
    lifetime: Lifetime,
}

/// What the info routes report about the requests the server ran.
pub(crate) struct Telemetry {
    started_s: f64,
    model_path: String,
    /// Python's `execution_profile_digest` for this load.
    profile_digest: String,
    /// Where the pack's n-gram table lives: `ssd` (the memory-mapped
    /// `ngram-table.safetensors`), or `off` for a pack without one.
    ngram_table: &'static str,
    machine: Value,
    inner: Mutex<Inner>,
}

impl Telemetry {
    /// Telemetry for the pack at `pack`, from now.
    pub(crate) fn new(pack: &std::path::Path) -> Self {
        let model_path = pack.display().to_string();
        let profile_digest = compute_mode::profile_digest(&ProfileIdentity {
            model_path: &model_path,
            // Python's Qwen4 runtime has no backend id, so its digest binds "".
            backend_id: "",
            compute_mode: compute_mode::SERVED,
            paged_kv_quantization: "off",
            precision: "quality",
            attention_quant: "exact",
        });
        Self {
            started_s: unix_seconds(),
            model_path,
            profile_digest,
            ngram_table: if pack.join("ngram-table.safetensors").is_file() {
                "ssd"
            } else {
                "off"
            },
            machine: machine(),
            inner: Mutex::new(Inner::default()),
        }
    }

    /// Ask the request `id` to stop. `None` when it is not running.
    fn cancel(&self, id: &str) -> Option<bool> {
        let inner = lock(&self.inner);
        let request = inner.in_flight.get(id)?;
        Some(!request.cancel.swap(true, Ordering::Relaxed))
    }

    fn active(&self) -> usize {
        lock(&self.inner).in_flight.len()
    }
}

/// One request registered with [`Telemetry`] while it runs; dropping it
/// takes the request off the in-flight list.
pub(crate) struct Ticket {
    state: Arc<AppState>,
    id: String,
    cancel: Arc<AtomicBool>,
    generated: Arc<AtomicUsize>,
    started: Instant,
    endpoint: &'static str,
    prompt_tokens: usize,
}

impl Ticket {
    /// Register request `id` from `endpoint`, with its prompt's token count
    /// and text preview.
    pub(crate) fn open(
        state: &Arc<AppState>,
        id: &str,
        endpoint: &'static str,
        prompt_tokens: usize,
        preview: &str,
    ) -> Self {
        let cancel = Arc::new(AtomicBool::new(false));
        let generated = Arc::new(AtomicUsize::new(0));
        let started = Instant::now();
        lock(&state.telemetry.inner).in_flight.insert(
            id.to_owned(),
            InFlight {
                started_s: unix_seconds(),
                started,
                endpoint,
                prompt_tokens,
                preview: preview.chars().take(PREVIEW_CHARS).collect(),
                cancel: Arc::clone(&cancel),
                generated: Arc::clone(&generated),
            },
        );
        Self {
            state: Arc::clone(state),
            id: id.to_owned(),
            cancel,
            generated,
            started,
            endpoint,
            prompt_tokens,
        }
    }

    /// The flag `/v1/mtplx/cancel/{id}` sets; the engine reads it before
    /// each step.
    pub(crate) fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    /// Tokens generated so far.
    pub(crate) fn progress(&self, generated: usize) {
        self.generated.store(generated, Ordering::Relaxed);
    }

    /// Record the finished request's row.
    pub(crate) fn finish(&self, ended: &Ended, completion_tokens: usize, reason: &str) {
        let now = unix_seconds();
        let elapsed = self.started.elapsed().as_secs_f64();
        let prompt = self.prompt_tokens;
        let cancelled = self.cancel.load(Ordering::Relaxed);
        let prefill_tok_s = rate(prompt, ended.prefill_seconds);
        let decode_tok_s = rate(completion_tokens, ended.decode_seconds);
        let row = json!({
            "request_id": self.id,
            "endpoint": self.endpoint,
            "session_id": null,
            "model": self.state.model_id,
            "prompt_tokens": prompt,
            "cached_tokens": 0,
            "new_prefill_tokens": prompt,
            "cache_source": null,
            "session_cache_hit": false,
            "cache_miss_reason": null,
            "completion_tokens": completion_tokens,
            "generated_tokens": completion_tokens,
            "prompt_eval_time_s": ended.prefill_seconds,
            "prefill_tok_s": prefill_tok_s,
            "prefill_compute_tok_s": prefill_tok_s,
            "ttft_s": ended.prefill_seconds,
            "decode_elapsed_s": ended.decode_seconds,
            "decode_tok_s": decode_tok_s,
            "request_elapsed_s": elapsed,
            "request_tok_s": rate(completion_tokens, elapsed),
            "drafted_tokens": ended.drafted,
            "accepted_drafts": ended.accepted,
            "finish_reason": reason,
            "request_cancelled": cancelled,
            "completed_at_s": now,
            "context_len": prompt + completion_tokens,
            "warmup": false,
        });
        let prefill = json!({
            "t": now,
            "session_id": null,
            "prompt_tokens": prompt,
            "cached_tokens": 0,
            "new_prefill_tokens": prompt,
            "prompt_eval_time_s": ended.prefill_seconds,
            "prefill_tok_s": prefill_tok_s,
            "prefill_compute_tok_s": prefill_tok_s,
            "prefill_wall_tok_s": null,
            "ttft_s": ended.prefill_seconds,
            "session_cache_hit": false,
            "cache_miss_reason": null,
            "context_len": prompt + completion_tokens,
            "model_id": self.state.model_id,
        });
        let mut inner = lock(&self.state.telemetry.inner);
        inner.lifetime.requests += 1;
        inner.lifetime.prompt_tokens += prompt;
        inner.lifetime.completion_tokens += completion_tokens;
        inner.lifetime.cancelled += usize::from(cancelled);
        push_capped(&mut inner.recent, row, RECENT_ROWS);
        push_capped(&mut inner.prefill, prefill, PREFILL_CAPACITY);
        if let Some(tok_s) = decode_tok_s {
            inner.rolling.push_back((now, tok_s));
            inner.sticky_max = inner.sticky_max.max(tok_s);
        }
        while inner
            .rolling
            .front()
            .is_some_and(|(t, _)| now - t > ROLLING_WINDOW_S)
        {
            inner.rolling.pop_front();
        }
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        lock(&self.state.telemetry.inner).in_flight.remove(&self.id);
    }
}

fn push_capped(queue: &mut VecDeque<Value>, value: Value, capacity: usize) {
    if queue.len() == capacity {
        queue.pop_front();
    }
    queue.push_back(value);
}

/// The text a chat body's last message carries, for an in-flight preview.
pub(crate) fn chat_preview(body: &Value) -> String {
    let Some(content) = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|m| m.last())
        .and_then(|m| m.get("content"))
    else {
        return String::new();
    };
    match content {
        Value::String(text) => text.chars().take(PREVIEW_CHARS).collect(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<String>()
            .chars()
            .take(PREVIEW_CHARS)
            .collect(),
        _ => String::new(),
    }
}

fn generation_mode(state: &AppState) -> &'static str {
    let status = state.backend.status();
    if status.mtp_depth.is_some() {
        "mtp"
    } else if status.block_width.is_some() {
        "block-drafter"
    } else {
        "ar"
    }
}

/// The settings record the snapshot carries: the live values, else the
/// server's defaults.
fn settings(state: &AppState) -> Value {
    let status = state.backend.status();
    let live = state.live_settings();
    json!({
        "generation_mode": live.generation_mode.as_deref().unwrap_or(generation_mode(state)),
        "depth": live.depth.map_or(json!(status.mtp_depth), |d| json!(d)),
        "temperature": live.temperature.map_or(json!(wide(state.defaults.temperature)), |t| json!(t)),
        "top_p": live.top_p.map_or(json!(wide(state.defaults.top_p)), |p| json!(p)),
        "top_k": live.top_k.map_or(json!(state.defaults.top_k), |k| json!(k)),
        "max_response_tokens": live.max_response_tokens,
        "enable_thinking": live.enable_thinking.unwrap_or(true),
        "reasoning_parser": live.reasoning_parser.as_deref().unwrap_or("qwen4"),
        "reasoning_effort": live.reasoning_effort.as_deref().unwrap_or(mtplx_pack::DEFAULT_EFFORT),
        "managed_client_controls": live.managed_client_controls.as_deref().unwrap_or("client"),
    })
}

/// An `f32` sampling value as the `f64` its shortest text names, so 0.95
/// reads 0.95 and not 0.949999988079071.
fn wide(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// The effort the live settings resolve to on Qwen4's ladder.
fn resolved_effort(live: &LiveSettings) -> &'static str {
    let effort = live
        .reasoning_effort
        .as_deref()
        .unwrap_or(mtplx_pack::DEFAULT_EFFORT);
    mtplx_pack::resolve_effort(Some(effort), live.enable_thinking)
        .map_or(mtplx_pack::DEFAULT_EFFORT, |resolved| resolved.level)
}

/// `GET /v1/mtplx/settings`'s body (Python's `_server_settings_payload`):
/// the keys the clients read, each the live value or the server's default.
fn settings_body(state: &AppState) -> Map<String, Value> {
    let status = state.backend.status();
    let live = state.live_settings();
    let defaults = state.defaults;
    let body = json!({
        "ok": true,
        "reasoning": live.reasoning.as_deref().unwrap_or("auto"),
        "enable_thinking": live.enable_thinking.unwrap_or(true),
        "reasoning_parser": live.reasoning_parser.as_deref().unwrap_or("qwen4"),
        "generation_mode": live.generation_mode.as_deref().unwrap_or(generation_mode(state)),
        "depth": live.depth.map_or_else(|| json!(status.mtp_depth.unwrap_or(1)), |d| json!(d)),
        "model": state.model_id,
        "depth_max": status.mtp_depth.unwrap_or(1),
        "adaptive_policy": live.adaptive_policy.as_deref().unwrap_or("none"),
        "adaptive_depth_supported": false,
        "backend_id": "qwen3_next",
        "architecture_id": "qwen3-next-mtp",
        "model_family": "qwen4_moe",
        "support_level": "rust_port",
        "reasoning_policy": {
            "supported": true,
            "parser": "qwen4",
            "display_name": "Qwen4 compact think tags",
            "modes": ["auto", "on", "off"],
            "default_mode": "auto",
            "default": "auto",
            "history_policy": "preserve_when_enabled",
            "effort_levels": ["xhigh", "high", "low", "off"],
            "default_effort": mtplx_pack::DEFAULT_EFFORT,
        },
        "sampling_defaults": {
            "temperature": wide(defaults.temperature),
            "top_p": wide(defaults.top_p),
            "top_k": defaults.top_k,
            "family_default_reason": "the pack's generation_config.json",
        },
        "temperature": live.temperature.map_or(json!(wide(defaults.temperature)), |t| json!(t)),
        "top_p": live.top_p.map_or(json!(wide(defaults.top_p)), |p| json!(p)),
        "top_k": live.top_k.map_or(json!(defaults.top_k), |k| json!(k)),
        "presence_penalty": live.presence_penalty.unwrap_or(0.0),
        "frequency_penalty": live.frequency_penalty.unwrap_or(0.0),
        "max_response_tokens": live.max_response_tokens,
        "stream_interval": live.stream_interval.unwrap_or(1),
        "api_key_required": false,
        "api_key_source": "none",
        "reasoning_effort": live.reasoning_effort.as_deref().unwrap_or(mtplx_pack::DEFAULT_EFFORT),
        "resolved_reasoning_effort": resolved_effort(&live),
        "managed_client_controls": live.managed_client_controls.as_deref().unwrap_or("auto"),
        "draft_temperature": live.draft_temperature,
        "draft_top_p": live.draft_top_p,
        "draft_top_k": live.draft_top_k,
        "prefill_chunk_tokens": live.prefill_chunk_tokens,
        "prefill_chunk_tokens_default": 2048,
        "restart_required_settings": ["model", "backend_id", "context_window"],
        "compute_mode": compute_mode::SERVED.wire_name(),
        "compute_mode_immutable": true,
        "profile_digest": state.telemetry.profile_digest,
    });
    match body {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

/// The engine-dependent refusals Python makes after coercion
/// (`_mtplx_apply_settings_payload`). The Rust engine keeps the draft mode
/// and depth `serve` started with, so a change to either is refused as
/// Python refuses one to a fixed installed depth (409).
fn engine_refusal(state: &AppState, updates: &[(String, Value)]) -> Option<ApiError> {
    let installed = state.backend.status().mtp_depth;
    let running = generation_mode(state);
    for (key, value) in updates {
        match (key.as_str(), value.as_str()) {
            ("generation_mode", Some("mtp")) if installed.is_none() => {
                return Some(ApiError::bad_request(
                    "generation_mode 'mtp' requires a runtime loaded with MTP",
                ));
            }
            ("generation_mode", Some(mode)) if mode != running => {
                return Some(ApiError::http(
                    409,
                    format!(
                        "the Rust engine keeps the generation mode serve started with ({running}); restart serve to change it"
                    ),
                ));
            }
            ("adaptive_policy", Some(policy)) if policy != "none" => {
                return Some(ApiError::bad_request(
                    "qwen3_next owns its draft policy; adaptive_policy must be 'none' for the loaded model",
                ));
            }
            ("depth", _) => {
                if let (Some(depth), Some(asked)) = (installed, value.as_i64())
                    && usize::try_from(asked).ok() != Some(depth)
                {
                    return Some(ApiError::http(
                        409,
                        format!("mtp has a fixed installed depth of {depth}"),
                    ));
                }
            }
            _ => {}
        }
    }
    None
}

/// `GET /v1/mtplx/settings` (and `/mtplx/settings`).
pub(crate) async fn settings_get(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(Value::Object(settings_body(&state)))
}

/// `POST /v1/mtplx/settings` (and `/mtplx/settings`): validate a partial
/// update as Python does, store it, and answer the settings with `applied`
/// when anything was. The checks Python makes against its backend (the draft
/// range, the MTP batch lane) have nothing to check in the Rust engine yet.
pub(crate) async fn settings_post(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let updates = match json_body(&body).and_then(|body| {
        let Value::Object(mut payload) = body else {
            return Err(ApiError::validation(
                "Input should be a valid dictionary or object to extract fields from",
                Some("body".into()),
            ));
        };
        // A client echoing the block-drafter mode back changes nothing
        // while that mode runs (Python skips it the same way).
        let echoes_block_drafter = payload
            .get("generation_mode")
            .and_then(Value::as_str)
            .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("block-drafter"));
        if echoes_block_drafter && generation_mode(&state) == "block-drafter" {
            payload.remove("generation_mode");
        }
        let updates = validate_update(&payload)?;
        engine_refusal(&state, &updates).map_or(Ok(updates), Err)
    }) {
        Ok(updates) => updates,
        Err(error) => return error_response(&error),
    };
    let applied = state.update_settings(&updates);
    let mut answer = settings_body(&state);
    if !applied.is_empty() {
        answer.insert("applied".into(), Value::Object(applied));
    }
    Json(Value::Object(answer)).into_response()
}

fn profile(state: &AppState) -> Value {
    json!({
        "name": "rust",
        "runtime_profile": "mtplx-rs",
        "summary": "The MTPLX Rust port's engine.",
        "model_id": state.model_id,
        "resolved_reasoning_effort": mtplx_pack::DEFAULT_EFFORT,
        "sampler": {
            "temperature": wide(state.defaults.temperature),
            "top_p": wide(state.defaults.top_p),
            "top_k": state.defaults.top_k,
        },
    })
}

fn memory(state: &AppState) -> Value {
    let status = state.backend.status();
    json!({
        "ok": status.mlx_active_bytes.is_some(),
        "active_memory_bytes": status.mlx_active_bytes,
        "peak_memory_bytes": status.mlx_peak_bytes,
        "error": status.mlx_active_bytes.is_none().then_some("the engine reports no memory figures yet"),
    })
}

/// `GET /health`.
pub(crate) async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    let engine = state.backend.status();
    let status = match engine.state {
        EngineState::Loading => "loading",
        EngineState::Ready | EngineState::Busy => "ok",
        EngineState::Failed(_) | EngineState::Stopped => "error",
    };
    let telemetry = &state.telemetry;
    let window = engine.context_limit.unwrap_or(0);
    let mut body = Map::new();
    body.insert("ok".into(), json!(status != "error"));
    body.insert("status".into(), json!(status));
    body.insert("server".into(), json!("mtplx-rs"));
    body.insert("version".into(), json!(env!("CARGO_PKG_VERSION")));
    body.insert("model".into(), json!(state.model_id));
    body.insert("model_path".into(), json!(telemetry.model_path));
    body.insert("generation_mode".into(), json!(generation_mode(&state)));
    body.insert("load_mtp".into(), json!(engine.mtp_depth.is_some()));
    body.insert("mtp_enabled".into(), json!(engine.mtp_depth.is_some()));
    body.insert("depth".into(), json!(engine.mtp_depth.unwrap_or(0)));
    body.insert("profile".into(), profile(&state));
    body.insert("context_window".into(), json!(window));
    body.insert("active_requests".into(), json!(telemetry.active()));
    body.insert("reasoning_parser".into(), json!("qwen4"));
    body.insert(
        "execution_window".into(),
        json!({"tokens": window, "basis": "engine_context_limit"}),
    );
    body.insert("max_response_tokens".into(), Value::Null);
    body.insert("vision".into(), json!({"enabled": false, "formats": []}));
    body.insert("anthropic_tool_search".into(), json!(true));
    body.insert("enable_thinking".into(), json!(true));
    let fans = state.fans();
    body.insert("fan_mode".into(), json!(fans.mode().as_str()));
    body.insert("fan_boost_active".into(), json!(fans.boost_active()));
    for key in ["chip", "machine_model", "unified_memory_bytes"] {
        body.insert(key.into(), telemetry.machine[key].clone());
    }
    body.insert(
        "startup".into(),
        json!({
            "launch_id": null,
            "pid": std::process::id(),
            "started_at": telemetry.started_s,
            "model_id": state.model_id,
            "model_path": telemetry.model_path,
            "api_key_required": false,
        }),
    );
    body.insert("thermal".into(), fans.health_payload());
    body.insert(
        "thermal_pressure".into(),
        mtplx_thermal::thermal_pressure::process_sampler().health_payload(),
    );
    body.insert("overdrive".into(), fans.overdrive_health());
    body.insert(
        "uptime_seconds".into(),
        json!(state.started.elapsed().as_secs_f64()),
    );
    body.insert("warmup".into(), warmup_receipt(&engine));
    body.insert("metal_memory_caps".into(), memory_caps_receipt(&engine));
    body.insert(
        "compute_mode".into(),
        json!(compute_mode::SERVED.wire_name()),
    );
    body.insert("profile_digest".into(), json!(telemetry.profile_digest));
    body.insert("smode_runtime".into(), smode_runtime(&state));
    body.insert("smode_pipelines_built".into(), json!(0));
    body.insert("engine".into(), json!(engine));
    Json(Value::Object(body))
}

/// Python's `/health` `smode_runtime`: the served compute mode (lossless),
/// the speculation lane the engine loaded (`off` in AR), exact attention, no
/// KV quantization, and where the n-gram table lives.
fn smode_runtime(state: &AppState) -> Value {
    let speculation = match generation_mode(state) {
        "ar" => "off",
        lane => lane,
    };
    compute_mode::smode_runtime(
        compute_mode::SERVED,
        Some(speculation),
        Some("exact"),
        "off",
        state.telemetry.ngram_table,
    )
}

/// Python's `/health` `warmup`: the startup warm-up's receipt. A report means
/// the engine ran one; `ran` is whether it finished, and only a finished one
/// has `completion_tokens`. Python's `tok_s` is the generation's decode rate,
/// which the engine does not report, so it is left out. With no report a
/// running engine skipped the warm-up (no token budget); a loading, failed
/// or stopped one has no answer yet, so `null`.
fn warmup_receipt(engine: &EngineStatus) -> Value {
    let Some(report) = &engine.warmup else {
        return match engine.state {
            EngineState::Ready | EngineState::Busy => json!({
                "enabled": false,
                "ran": false,
                "tokens": 0,
                "elapsed_s": 0.0,
                "error": null,
            }),
            EngineState::Loading | EngineState::Failed(_) | EngineState::Stopped => Value::Null,
        };
    };
    let mut receipt = json!({
        "enabled": true,
        "ran": report.error.is_none(),
        "tokens": report.tokens,
        "elapsed_s": report.seconds,
        "error": report.error,
    });
    if report.error.is_none() {
        receipt["completion_tokens"] = json!(report.completion_tokens);
    }
    receipt
}

/// Python's `/health` `metal_memory_caps`: the Metal memory caps the engine
/// applied before the load, in Python's keys. Optional keys appear only when
/// set, as in Python's receipt, and an unapplied one says why under
/// `reason`. Before the engine has applied any it is Python's own fallback,
/// `{"applied": false, "reason": "unavailable"}`.
fn memory_caps_receipt(engine: &EngineStatus) -> Value {
    let Some(caps) = &engine.memory_caps else {
        return json!({"applied": false, "reason": "unavailable"});
    };
    let mut receipt = json!({
        "applied": caps.applied,
        "total_ram_bytes": caps.total_ram_bytes,
        "memory_limit_bytes": caps.memory_limit_bytes,
        "memory_limit_source": caps.memory_limit_source,
        "wired_limit_bytes": caps.wired_limit_bytes,
    });
    if let Some(requested) = caps.wired_limit_requested_bytes {
        receipt["wired_limit_requested_bytes"] = json!(requested);
    }
    if let Some(system) = caps.system_wired_limit_bytes {
        receipt["system_wired_limit_bytes"] = json!(system);
    }
    if let Some(error) = &caps.error {
        let key = if caps.applied { "error" } else { "reason" };
        receipt[key] = json!(error);
    }
    receipt
}

/// `GET /v1/models`.
pub(crate) async fn models(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": state.model_id,
            "object": "model",
            "created": mtplx_api::ids::unix_now(),
            "owned_by": "mtplx",
        }],
    }))
}

/// `GET /v1`: where to point an `OpenAI` client.
pub(crate) async fn root(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Json<Value> {
    let host = headers
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or("127.0.0.1");
    let origin = format!("http://{host}");
    let base = format!("{origin}/v1");
    Json(json!({
        "ok": true,
        "name": "MTPLX OpenAI-compatible API (Rust port)",
        "model": state.model_id,
        "message": "Do not use this as a browser chat page. Paste this URL into an OpenAI-compatible client as its API base URL.",
        "mtplx_api_base_url": base,
        "openwebui": {
            "where": "Open WebUI -> Settings -> Connections -> OpenAI-compatible connection",
            "base_url": base,
            "api_key": "leave blank for localhost",
            "model": state.model_id,
        },
        "endpoints": {
            "models": format!("{base}/models"),
            "chat_completions": format!("{base}/chat/completions"),
            "responses": format!("{base}/responses"),
            "messages": format!("{base}/messages"),
            "health": format!("{origin}/health"),
        },
    }))
}

/// `GET /v1/mtplx/app/capabilities`.
pub(crate) async fn capabilities(State(state): State<Arc<AppState>>) -> Json<Value> {
    let ssd = state
        .backend
        .status()
        .session_bank
        .is_some_and(|bank| bank.ssd.is_some());
    Json(json!({
        "ok": true,
        "name": "MTPLX App Backend",
        "api_version": 1,
        "endpoints": {
            "health": "/health",
            "metrics": "/metrics",
            "sessions": "/admin/sessions",
            "session_clear": "/admin/sessions/{session_id}/clear",
            "cache_clear": "/admin/cache/clear",
            "ssd_cache": "/admin/cache/ssd",
            "ssd_cache_archive": "/admin/cache/ssd/archive",
            "snapshot": "/v1/mtplx/snapshot",
            "metrics_stream": "/v1/mtplx/metrics/stream",
            "prefill_history": "/v1/mtplx/prefill_history",
            "flight": "/v1/mtplx/flight",
            "settings": "/v1/mtplx/settings",
            "cancel": "/v1/mtplx/cancel/{request_id}",
            "app_capabilities": "/v1/mtplx/app/capabilities",
        },
        "mutable_settings": MUTABLE_KEYS,
        "restart_required_settings": RESTART_REQUIRED_KEYS,
        "snapshot_interval": {
            "default_ms": 200,
            "min_ms": 100,
            "max_ms": 5000,
            "idle_min_ms": 1000,
            "native_default_ms": 500,
            "performance_lock_ms": 1000,
        },
        "features": {
            "sse_metrics": true,
            "request_cancel": true,
            "cache_clear": true,
            "session_clear": true,
            "prefill_history": true,
            "settings_mutation": true,
            "thermal_polling": true,
            "ssd_session_cache": ssd,
            "ssd_cache_archive": ssd,
            "structured_tool_parser": true,
            // The Rust engine serves lossless only: no S-Mode to switch to.
            "s_mode_toggle": false,
            "compute_mode_immutable": true,
        },
        "scheduler": state.backend.status().scheduler,
    }))
}

fn rolling(inner: &Inner) -> Value {
    let rates: Vec<f64> = inner.rolling.iter().map(|(_, r)| *r).collect();
    let mut sorted = rates.clone();
    sorted.sort_by(f64::total_cmp);
    // The nearest-rank percentile, in whole percent.
    let pick = |percent: usize| {
        sorted
            .get((sorted.len().saturating_sub(1) * percent + 50) / 100)
            .copied()
    };
    let mean = (!rates.is_empty()).then(|| rates.iter().sum::<f64>() / float(rates.len()));
    let history: Vec<Value> = inner
        .rolling
        .iter()
        .map(|(t, r)| json!({"t": t, "tok_s": r, "session_id": null}))
        .collect();
    json!({
        "window_s": ROLLING_WINDOW_S,
        "count": rates.len(),
        "min": sorted.first(),
        "max": sorted.last(),
        "mean": mean,
        "p50": pick(50),
        "p95": pick(95),
        "history": history,
        "live_history": [],
        "sticky_all_time_max": inner.sticky_max,
    })
}

/// The dashboard snapshot (`/v1/mtplx/snapshot` and the stream's
/// `snapshot` event). Its `sessions` is the admin route's answer without
/// `last_prefix_diagnostic`, and `session_bank` that answer's bank, both
/// built from the report the bank last published (the stream polls this
/// several times a second, so it never waits on the engine thread).
async fn snapshot(state: &AppState) -> Value {
    let mut sessions = state.session_admin().snapshot_sessions().await;
    let session_bank = sessions["session_bank"].clone();
    if let Some(object) = sessions.as_object_mut() {
        object.remove("last_prefix_diagnostic");
    }
    let telemetry = &state.telemetry;
    let window = state.backend.status().context_limit.unwrap_or(0);
    let uptime = state.started.elapsed().as_secs_f64();
    let inner = lock(&telemetry.inner);
    let in_flight: Vec<Value> = inner
        .in_flight
        .iter()
        .map(|(id, request)| request.row(id, &state.model_id))
        .collect();
    let lifetime = &inner.lifetime;
    json!({
        "ts": unix_seconds(),
        "uptime_s": uptime,
        "model_id": state.model_id,
        "profile": profile(state),
        "resolved_reasoning_effort": mtplx_pack::DEFAULT_EFFORT,
        "context_window": window,
        "active_requests": in_flight.len(),
        "in_flight": in_flight,
        "latest": inner.recent.back(),
        "recent": inner.recent,
        "rolling": rolling(&inner),
        "lifetime": {
            "started_at_s": telemetry.started_s,
            "uptime_s": uptime,
            "prompt_tokens_total": lifetime.prompt_tokens,
            "completion_tokens_total": lifetime.completion_tokens,
            "cached_tokens_total": 0,
            "tokens_total": lifetime.prompt_tokens + lifetime.completion_tokens,
            "requests_total": lifetime.requests,
            "cancelled_total": lifetime.cancelled,
        },
        "sessions": sessions,
        "session_bank": session_bank,
        "mem": memory(state),
        "settings": settings(state),
        "machine": telemetry.machine,
        "thermal": state
            .fans()
            .last_sample()
            .map_or(Value::Null, |sample| sample["thermal"].clone()),
        "scheduler": state.backend.status().scheduler,
    })
}

/// `GET /v1/mtplx/snapshot`.
pub(crate) async fn snapshot_route(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(snapshot(&state).await)
}

/// `GET /metrics`.
pub(crate) async fn metrics(State(state): State<Arc<AppState>>) -> Json<Value> {
    let inner = lock(&state.telemetry.inner);
    Json(json!({
        "latest": inner.recent.back(),
        "recent": inner.recent,
        "native_engine_active": true,
        "native_engine_version": env!("CARGO_PKG_VERSION"),
        "served_backends": ["mtplx-rs"],
    }))
}

/// `GET /v1/mtplx/prefill_history`.
pub(crate) async fn prefill_history(State(state): State<Arc<AppState>>) -> Json<Value> {
    let inner = lock(&state.telemetry.inner);
    Json(json!({"capacity": PREFILL_CAPACITY, "history": inner.prefill}))
}

/// `GET /v1/mtplx/flight`: the requests running now and the last ones.
pub(crate) async fn flight(State(state): State<Arc<AppState>>) -> Json<Value> {
    let inner = lock(&state.telemetry.inner);
    let active: Vec<Value> = inner
        .in_flight
        .iter()
        .map(|(id, request)| {
            let generated = request.generated.load(Ordering::Relaxed);
            let elapsed = request.started.elapsed().as_secs_f64();
            json!({
                "rid": id,
                "session_id": null,
                "phase": if generated == 0 { "prefill" } else { "decode" },
                "elapsed_s": elapsed,
                "gen_tokens": generated,
                "tps_now": rate(generated, elapsed),
            })
        })
        .collect();
    Json(json!({
        "enabled": true,
        "file": null,
        "text_mode": "off",
        "lines_written": 0,
        "active": active,
        "recent": inner.recent,
        "scheduler": state.backend.status().scheduler,
    }))
}

/// `POST /v1/mtplx/cancel/{request_id}`.
pub(crate) async fn cancel(
    State(state): State<Arc<AppState>>,
    Path(request_id): Path<String>,
) -> Json<Value> {
    let cancelled = state.telemetry.cancel(&request_id);
    Json(json!({
        "ok": cancelled.is_some(),
        "request_id": request_id,
        "cancelled": cancelled.unwrap_or(false),
        "active_requests": state.telemetry.active(),
    }))
}

/// `GET /admin/sessions`.
pub(crate) async fn admin_sessions(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.session_admin().sessions().await)
}

/// `POST /admin/sessions/{session_id}/clear`.
pub(crate) async fn admin_session_clear(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<String>,
) -> Json<Value> {
    Json(state.session_admin().clear_session(session_id).await)
}

/// `POST /admin/cache/clear`.
pub(crate) async fn admin_cache_clear(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.session_admin().clear_cache().await)
}

/// `GET /admin/cache/ssd`.
pub(crate) async fn admin_ssd_cache(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.session_admin().ssd_stats().await)
}

/// `POST /admin/cache/ssd/archive`: the archive's answer, and the RAM
/// cache is left as it was.
pub(crate) async fn admin_ssd_archive(State(state): State<Arc<AppState>>) -> Json<Value> {
    let mut archived = state.session_admin().ssd_archive().await;
    if let Some(object) = archived.as_object_mut() {
        object.insert("ram_cache_unchanged".into(), Value::Bool(true));
    }
    Json(archived)
}

/// `GET /v1/mtplx/metrics/stream`: a `snapshot` event now and every
/// `snapshot_interval_ms` (or `interval_ms`), clamped to the capabilities'
/// range.
pub(crate) async fn metrics_stream(
    State(state): State<Arc<AppState>>,
    Query(query): Query<BTreeMap<String, String>>,
) -> Response {
    let interval_ms = query
        .get("snapshot_interval_ms")
        .or_else(|| query.get("interval_ms"))
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(200)
        .clamp(100, 5000);
    let (frames, response) = event_stream();
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(interval_ms));
        // Fan polls (`--enable-thermal-poll`) go out as `thermal` events as
        // they arrive, as Python's dashboard bus sends them.
        let mut samples = Some(state.fans().subscribe_samples());
        if let Some(samples) = samples.as_mut() {
            samples.mark_unchanged();
        }
        loop {
            let frame = tokio::select! {
                _ = ticker.tick() => SseFrame::named("snapshot", &snapshot(&state).await),
                changed = async {
                    match samples.as_mut() {
                        Some(samples) => samples.changed().await.is_ok(),
                        None => std::future::pending().await,
                    }
                } => {
                    let sample = if changed {
                        samples.as_mut().and_then(|samples| samples.borrow_and_update().clone())
                    } else {
                        samples = None;
                        None
                    };
                    let Some(sample) = sample else { continue };
                    SseFrame::named(
                        "thermal",
                        &json!({
                            "kind": "thermal",
                            "thermal": sample["thermal"],
                            "when_s": sample["when_s"],
                        }),
                    )
                }
            };
            if !http::send(&frames, &frame).await {
                return;
            }
        }
    });
    response
}

#[cfg(test)]
mod tests {
    use mtplx_engine::EngineStatus;
    use serde_json::{Value, json};

    use super::{memory_caps_receipt, warmup_receipt};

    fn status(extra: &Value) -> EngineStatus {
        let mut body = json!({"state": "ready", "pack": "/packs/q"});
        if let (Some(body), Some(extra)) = (body.as_object_mut(), extra.as_object()) {
            body.extend(extra.clone());
        }
        serde_json::from_value(body).expect("a status with defaults parses")
    }

    #[test]
    fn a_finished_warmup_reads_as_pythons_receipt() {
        let engine = status(&json!({"warmup": {
            "tokens": 16, "completion_tokens": 16, "seconds": 2.5, "error": null,
        }}));
        assert_eq!(
            warmup_receipt(&engine),
            json!({"enabled": true, "ran": true, "tokens": 16, "elapsed_s": 2.5,
                   "error": null, "completion_tokens": 16})
        );
    }

    #[test]
    fn a_failed_warmup_says_why_and_did_not_run() {
        let engine = status(&json!({"warmup": {
            "tokens": 16, "completion_tokens": 0, "seconds": 0.25, "error": "out of memory",
        }}));
        assert_eq!(
            warmup_receipt(&engine),
            json!({"enabled": true, "ran": false, "tokens": 16, "elapsed_s": 0.25,
                   "error": "out of memory"})
        );
    }

    #[test]
    fn no_warmup_is_disabled_when_running_and_unknown_while_loading() {
        assert_eq!(
            warmup_receipt(&status(&json!({}))),
            json!({"enabled": false, "ran": false, "tokens": 0, "elapsed_s": 0.0, "error": null})
        );
        assert_eq!(
            warmup_receipt(&status(&json!({"state": "loading"}))),
            Value::Null
        );
    }

    #[test]
    fn applied_caps_carry_pythons_keys_and_only_the_set_optional_ones() {
        let engine = status(&json!({"memory_caps": {
            "applied": true,
            "total_ram_bytes": 137_438_953_472_u64,
            "memory_limit_bytes": 96_636_764_160_u64,
            "memory_limit_source": "default",
            "wired_limit_bytes": 82_463_372_083_u64,
            "wired_limit_requested_bytes": null,
            "system_wired_limit_bytes": null,
            "error": null,
        }}));
        assert_eq!(
            memory_caps_receipt(&engine),
            json!({"applied": true, "total_ram_bytes": 137_438_953_472_u64,
                   "memory_limit_bytes": 96_636_764_160_u64, "memory_limit_source": "default",
                   "wired_limit_bytes": 82_463_372_083_u64})
        );
    }

    #[test]
    fn a_lowered_wired_limit_and_unapplied_caps_say_so() {
        let lowered = status(&json!({"memory_caps": {
            "applied": true, "total_ram_bytes": 100, "memory_limit_bytes": 80,
            "memory_limit_source": "env", "wired_limit_bytes": 60,
            "wired_limit_requested_bytes": 70, "system_wired_limit_bytes": 60, "error": null,
        }}));
        let receipt = memory_caps_receipt(&lowered);
        assert_eq!(receipt["wired_limit_requested_bytes"], 70);
        assert_eq!(receipt["system_wired_limit_bytes"], 60);
        let unapplied = status(&json!({"memory_caps": {
            "applied": false, "total_ram_bytes": 0, "memory_limit_bytes": 0,
            "memory_limit_source": "default", "wired_limit_bytes": 0,
            "wired_limit_requested_bytes": null, "system_wired_limit_bytes": null,
            "error": "ram_unknown",
        }}));
        let receipt = memory_caps_receipt(&unapplied);
        assert_eq!(receipt["applied"], false);
        assert_eq!(receipt["reason"], "ram_unknown");
        assert!(receipt.get("error").is_none());
        assert_eq!(
            memory_caps_receipt(&status(&json!({}))),
            json!({"applied": false, "reason": "unavailable"})
        );
    }

    /// A server over the fake backend with sandboxed fans, or `None`
    /// without the pack.
    fn fan_state() -> Option<std::sync::Arc<crate::AppState>> {
        let pack = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                std::path::Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            std::path::PathBuf::from,
        );
        if mtplx_pack::tokenizer_json_path(&pack).is_err() {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return None;
        }
        let tokenizer =
            std::sync::Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the tokenizer loads"));
        let backend = std::sync::Arc::new(crate::FakeBackend::new(tokenizer, &pack));
        let state = crate::AppState::with_backend(&pack, None, backend).expect("the state builds");
        state.set_fans(crate::thermal::Fans::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        }));
        Some(state)
    }

    #[tokio::test]
    async fn fan_polls_reach_the_snapshot_and_the_metrics_stream() {
        let Some(state) = fan_state() else { return };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port");
        let base = format!("http://{}", listener.local_addr().expect("an address"));
        let fans = state.fans();
        tokio::spawn(crate::serve(listener, state, std::future::pending()));
        let client = reqwest::Client::new();
        let snapshot = |client: reqwest::Client| {
            let url = format!("{base}/v1/mtplx/snapshot");
            async move {
                let body: Value = client
                    .get(url)
                    .send()
                    .await
                    .expect("a snapshot")
                    .json()
                    .await
                    .expect("JSON");
                body["thermal"].clone()
            }
        };
        assert_eq!(snapshot(client.clone()).await, Value::Null, "no poll yet");

        let mut stream = client
            .get(format!("{base}/v1/mtplx/metrics/stream?interval_ms=5000"))
            .send()
            .await
            .expect("the stream");
        let mut text = String::new();
        while !text.contains("event: snapshot") {
            let chunk = stream.chunk().await.expect("a frame").expect("more frames");
            text.push_str(&String::from_utf8_lossy(&chunk));
        }
        let reading = json!({"ok": true, "fans": [{"id": 0, "rpm": 2317}]});
        fans.record_sample(&reading);
        let mut text = String::new();
        let frame = tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                let chunk = stream.chunk().await.expect("a frame").expect("more frames");
                text.push_str(&String::from_utf8_lossy(&chunk));
                if let Some(start) = text.find("event: thermal\n")
                    && let Some(end) = text[start..].find("\n\n")
                {
                    return text[start..start + end].to_owned();
                }
            }
        })
        .await
        .expect("a thermal event before the next snapshot");
        let data = frame
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .expect("a data line");
        let event: Value = serde_json::from_str(data).expect("JSON data");
        assert_eq!(event["kind"], "thermal");
        assert_eq!(event["thermal"], reading);
        assert!(event["when_s"].as_f64().is_some_and(|when| when > 0.0));
        assert_eq!(snapshot(client).await, reading);
    }
}
