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
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use mtplx_api::compute_mode::{self, ProfileIdentity};
use mtplx_api::settings::{MUTABLE_KEYS, RESTART_REQUIRED_KEYS, validate_update};
use mtplx_api::sse::SseFrame;
use mtplx_api::thinking_budget::ClientBudget;
use mtplx_engine::{DraftMode, EngineState, EngineStatus};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::diagnostics;
use crate::generate::Ended;
use crate::guard::Resolved;
use crate::http::{self, error_response, event_stream, json_body};

mod native;
pub(crate) use native::telemetry;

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

/// The context window the server serves: the engine's final limit once it
/// reports ready, else the initial limit it loads with (the explicit
/// `MTPLX_CONTEXT_LIMIT` window, or the pack's maximum, else the default).
/// The startup memory plan selects the final window for a non-explicit
/// setting, so the loaded limit and the reported window agree once ready.
pub(crate) fn context_window(state: &AppState) -> usize {
    if let Some(limit) = state.backend.status().context_limit {
        return limit;
    }
    let setting = std::env::var("MTPLX_CONTEXT_LIMIT").ok();
    let model_max = state.pack_facts.max_position_embeddings.unwrap_or(0);
    mtplx_engine::context_limit_from(setting.as_deref(), model_max)
        .unwrap_or(mtplx_engine::DEFAULT_CONTEXT_LIMIT)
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
    cached_tokens: usize,
    completion_tokens: usize,
    requests: usize,
    cancelled: usize,
    /// Speculative verify rounds over finished requests, from each row's
    /// `speculation.verify_calls`. The port's native counters are zero, so
    /// this is the real total the round receipts report.
    verify_rounds: u64,
    /// Speculative draft rounds: every verify round is preceded by one draft
    /// proposal round, so this is the same measured count.
    draft_rounds: u64,
}

#[derive(Default)]
struct Inner {
    in_flight: BTreeMap<String, InFlight>,
    recent: VecDeque<Value>,
    prefill: VecDeque<Value>,
    rolling: VecDeque<(f64, f64)>,
    sticky_max: f64,
    sticky_max_when_s: f64,
    all_time_min: Option<f64>,
    last_request_started_at: Option<f64>,
    last_request_at: Option<f64>,
    lifetime: Lifetime,
}

/// What the info routes report about the requests the server ran.
pub(crate) struct Telemetry {
    started_s: f64,
    model_path: String,
    /// Geometry from the pack's config, read once at startup.
    model: mtplx_telemetry::ModelTelemetry,
    /// Python's `execution_profile_digest` for this load.
    pub(crate) profile_digest: String,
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
            model: native::model_telemetry(pack),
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

    pub(crate) fn active(&self) -> usize {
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
    /// The thinking cap the client sent, for the recent row.
    thinking_budget: Option<ClientBudget>,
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
        let now = unix_seconds();
        {
            let mut inner = lock(&state.telemetry.inner);
            inner.last_request_started_at = Some(now);
            inner.in_flight.insert(
                id.to_owned(),
                InFlight {
                    started_s: now,
                    started,
                    endpoint,
                    prompt_tokens,
                    preview: preview.chars().take(PREVIEW_CHARS).collect(),
                    cancel: Arc::clone(&cancel),
                    generated: Arc::clone(&generated),
                },
            );
        }
        Self {
            state: Arc::clone(state),
            id: id.to_owned(),
            cancel,
            generated,
            started,
            endpoint,
            prompt_tokens,
            thinking_budget: None,
        }
    }

    /// Record `client`, the thinking cap the request sent, in its row.
    pub(crate) fn with_thinking_budget(mut self, client: Option<ClientBudget>) -> Self {
        self.thinking_budget = client;
        self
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
        let cached_tokens = ended
            .stats
            .get("cached_tokens")
            .and_then(Value::as_u64)
            .map_or(0, |value| usize::try_from(value).unwrap_or(usize::MAX));
        let new_prefill_tokens = ended
            .stats
            .get("new_prefill_tokens")
            .and_then(Value::as_u64)
            .map_or(prompt, |value| usize::try_from(value).unwrap_or(usize::MAX));
        let session_cache_hit = ended
            .stats
            .get("session_cache_hit")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let cache_source = ended
            .stats
            .get("cache_source")
            .cloned()
            .unwrap_or(Value::Null);
        let cache_miss_reason = ended
            .stats
            .get("cache_miss_reason")
            .cloned()
            .unwrap_or(Value::Null);
        let session_id = ended
            .stats
            .get("session_id")
            .cloned()
            .unwrap_or(Value::Null);
        // Every speculative verify round follows one draft proposal round;
        // the engine's `verify_calls` is the per-request round count.
        let speculative_rounds = ended
            .stats
            .get("speculation")
            .and_then(|speculation| speculation.get("verify_calls"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let mut row = json!({
            "request_id": self.id,
            "endpoint": self.endpoint,
            "session_id": session_id,
            "model": self.state.model_id,
            "prompt_tokens": prompt,
            "cached_tokens": cached_tokens,
            "new_prefill_tokens": new_prefill_tokens,
            "cache_source": cache_source,
            "session_cache_hit": session_cache_hit,
            "cache_miss_reason": cache_miss_reason,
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
        if let Value::Object(fields) = &mut row {
            fields.extend(Resolved::row_keys(
                self.thinking_budget,
                ended.thinking_guard.clone(),
            ));
            // A finished generation carries its speculation detail and the
            // session bank's diagnosis. Keep all of it on the metrics row so
            // the JSON routes and native telemetry report the same internals.
            if let Value::Object(extra) = &ended.stats {
                fields.extend(extra.clone());
            }
        }
        let prefill = json!({
            "t": now,
            "session_id": row.get("session_id").cloned().unwrap_or(Value::Null),
            "prompt_tokens": prompt,
            "cached_tokens": cached_tokens,
            "new_prefill_tokens": new_prefill_tokens,
            "prompt_eval_time_s": ended.prefill_seconds,
            "prefill_tok_s": prefill_tok_s,
            "prefill_compute_tok_s": prefill_tok_s,
            "prefill_wall_tok_s": null,
            "ttft_s": ended.prefill_seconds,
            "session_cache_hit": session_cache_hit,
            "cache_source": row.get("cache_source").cloned().unwrap_or(Value::Null),
            "cache_miss_reason": cache_miss_reason,
            "context_len": prompt + completion_tokens,
            "model_id": self.state.model_id,
        });
        let mut inner = lock(&self.state.telemetry.inner);
        inner.last_request_at = Some(now);
        inner.lifetime.requests += 1;
        inner.lifetime.prompt_tokens += prompt;
        inner.lifetime.cached_tokens += cached_tokens;
        inner.lifetime.completion_tokens += completion_tokens;
        inner.lifetime.cancelled += usize::from(cancelled);
        inner.lifetime.verify_rounds += speculative_rounds;
        inner.lifetime.draft_rounds += speculative_rounds;
        push_capped(&mut inner.recent, row, RECENT_ROWS);
        push_capped(&mut inner.prefill, prefill, PREFILL_CAPACITY);
        if let Some(tok_s) = decode_tok_s {
            inner.rolling.push_back((now, tok_s));
            if tok_s > inner.sticky_max {
                inner.sticky_max = tok_s;
                inner.sticky_max_when_s = now;
            }
            inner.all_time_min = Some(inner.all_time_min.map_or(tok_s, |min| min.min(tok_s)));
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

pub(crate) fn generation_mode(state: &AppState) -> &'static str {
    let status = state.backend.status();
    if let Some(mode) = status.generation_mode.as_deref() {
        return match mode {
            "mtp" => "mtp",
            "block-drafter" => "block-drafter",
            _ => "ar",
        };
    }
    if status.block_width.is_some() && status.mtp_depth.is_none() {
        "block-drafter"
    } else if status.mtp_depth.is_some() {
        "mtp"
    } else {
        "ar"
    }
}

/// An `f32` sampling value as the `f64` its shortest text names, so 0.95
/// reads 0.95 and not 0.949999988079071.
pub(crate) fn wide(value: f32) -> f64 {
    value.to_string().parse().unwrap_or(f64::from(value))
}

/// The engine-dependent refusals Python makes after coercion
/// (`_mtplx_apply_settings_payload`). The Rust engine keeps the draft mode
/// and depth `serve` started with, so a change to either is refused as
/// Python refuses one to a fixed installed depth (409).
fn engine_update(
    state: &AppState,
    updates: &[(String, Value)],
) -> Result<Option<(DraftMode, usize)>, ApiError> {
    let status = state.backend.status();
    let live = state.live_settings();
    let mut mode = generation_mode(state).to_owned();
    let mut depth = live
        .depth
        .unwrap_or_else(|| i64::try_from(status.mtp_depth.unwrap_or(2)).unwrap_or(2));
    let mut change = false;
    for (key, value) in updates {
        match key.as_str() {
            "generation_mode" => {
                let Some(requested) = value.as_str() else {
                    return Err(ApiError::validation(
                        "generation_mode must be a string",
                        Some("generation_mode".into()),
                    ));
                };
                let normalized = requested.trim().to_ascii_lowercase().replace('_', "-");
                match normalized.as_str() {
                    "ar" => {}
                    "mtp" => {
                        if status.mtp_depth.is_none() {
                            return Err(ApiError::bad_request(
                                "generation_mode 'mtp' requires a runtime loaded with MTP",
                            ));
                        }
                    }
                    "block-drafter" => {
                        if status.block_width.is_none() {
                            return Err(ApiError::bad_request(
                                "generation_mode 'block-drafter' requires a runtime loaded with the block drafter",
                            ));
                        }
                    }
                    other => {
                        return Err(ApiError::bad_request(format!(
                            "unknown generation_mode {other:?}; expected ar, mtp or block-drafter"
                        )));
                    }
                }
                // Python's generation mode only names the request policy:
                // with the block drafter loaded and speculation on auto, a
                // posted `mtp` still runs block-drafter, and only `ar` turns
                // speculation off. `Auto` keeps that preference.
                mode = if normalized == "ar" {
                    "ar".into()
                } else if status.block_width.is_some() {
                    "block-drafter".into()
                } else {
                    "mtp".into()
                };
                change = true;
            }
            "depth" => {
                let Some(asked) = value.as_i64() else {
                    return Err(ApiError::validation(
                        "depth must be an integer",
                        Some("depth".into()),
                    ));
                };
                if !(1..=5).contains(&asked) {
                    return Err(ApiError::bad_request(
                        "depth must be between 1 and 5 for the loaded model",
                    ));
                }
                depth = asked;
                change = true;
            }
            "adaptive_policy" => {
                if value.as_str() != Some("none") {
                    return Err(ApiError::bad_request(
                        "qwen3_next owns its draft policy; adaptive_policy must be 'none' for the loaded model",
                    ));
                }
            }
            _ => {}
        }
    }
    if !change {
        return Ok(None);
    }
    let mode = match mode.as_str() {
        "mtp" => DraftMode::Mtp,
        "block-drafter" => DraftMode::BlockDrafter,
        _ => DraftMode::Ar,
    };
    Ok(Some((mode, usize::try_from(depth).unwrap_or(2))))
}

/// `GET /v1/mtplx/settings` (and `/mtplx/settings`).
pub(crate) async fn settings_get(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(Value::Object(crate::settings_view::body(&state)))
}

/// `POST /v1/mtplx/settings` (and `/mtplx/settings`): validate a partial
/// update as Python does, store it, and answer the settings with `applied`
/// when anything was. The checks Python makes against its backend (the draft
/// range, the MTP batch lane) have nothing to check in the Rust engine yet.
pub(crate) async fn settings_post(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let (updates, engine_change) = match json_body(&body).and_then(|body| {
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
        let engine_change = engine_update(&state, &updates)?;
        Ok((updates, engine_change))
    }) {
        Ok((updates, engine_change)) => (updates, engine_change),
        Err(error) => return error_response(&error),
    };
    if let Some((mode, depth)) = engine_change
        && let Err(error) = state.backend.configure(mode, depth)
    {
        return error_response(&ApiError::bad_request(error.to_string()));
    }
    let applied = state.update_settings(&updates);
    let mut answer = crate::settings_view::body(&state);
    if !applied.is_empty() {
        answer.insert("applied".into(), Value::Object(applied));
    }
    Json(Value::Object(answer)).into_response()
}

fn profile(state: &AppState) -> Value {
    let name = diagnostics::profile_name();
    let (runtime_profile, summary) = if name.eq_ignore_ascii_case("turbo") {
        (
            "native_mtp_turbo",
            "The Rust port's turbo lanes: the production-speed kernels with the port's exact PLE and verify lanes.",
        )
    } else {
        ("mtplx-rs", "The MTPLX Rust port's engine.")
    };
    let live = state.live_settings();
    let engine = state.backend.status();
    // Python's `profile.draft_lm_head` names the draft-only layout the flags
    // selected. The full receipt is published at the top level by the
    // draft-parity work (`draft_head_health_fields`).
    let draft_lm_head = engine
        .draft_lm_head
        .as_ref()
        .map_or(Value::Null, |receipt| {
            json!({
                "bits": receipt.draft_only.bits,
                "group_size": receipt.draft_only.group_size,
                "mode": receipt.draft_only.mode,
            })
        });
    let lookup = |key: &str| std::env::var(key).ok();
    let (_, env) = diagnostics::profile_env(&name, &lookup);
    let caveats = diagnostics::profile_caveats(&name);
    json!({
        "name": name,
        "runtime_profile": runtime_profile,
        "summary": summary,
        "model_id": state.model_id,
        "resolved_reasoning_effort": live
            .reasoning_effort
            .as_deref()
            .unwrap_or(mtplx_pack::DEFAULT_EFFORT),
        "sampler": {
            "temperature": live.temperature.unwrap_or_else(|| wide(state.defaults.temperature)),
            "top_p": live.top_p.unwrap_or_else(|| wide(state.defaults.top_p)),
            "top_k": live
                .top_k
                .unwrap_or_else(|| i64::try_from(state.defaults.top_k).unwrap_or(i64::MAX)),
        },
        "env": env,
        "qa_only": false,
        "caveats": caveats,
        "draft_sampler": Value::Null,
        "draft_lm_head": draft_lm_head,
    })
}

/// The round counters `/health`, `/metrics` and the snapshot publish: the
/// scheduler's prefill chunks and the speculative verify/draft rounds over
/// finished requests. Native rounds are structurally zero on the port.
fn round_counters(state: &AppState, engine: &EngineStatus) -> diagnostics::Counters {
    let (verify_rounds, draft_rounds) = {
        let inner = lock(&state.telemetry.inner);
        (inner.lifetime.verify_rounds, inner.lifetime.draft_rounds)
    };
    diagnostics::Counters {
        prefill_total_steps: engine.scheduler.prefill_chunks,
        verify_total_rounds: verify_rounds,
        draft_total_rounds: draft_rounds,
    }
}

/// Add the native-engine, runtime-receipt and round fields shared by
/// `/health`, `/metrics` and the snapshot.
fn append_runtime_diagnostics(
    state: &AppState,
    body: &mut Map<String, Value>,
    engine: &EngineStatus,
    counters: &diagnostics::Counters,
    smode: &Value,
) {
    for (key, value) in diagnostics::native_engine_fields(diagnostics::NATIVE_ENGINE_REASON) {
        body.insert(key, value);
    }
    for (key, value) in diagnostics::round_fields(counters) {
        body.insert(key, value);
    }
    // Python's receipt takes `metal_memory_caps.memory_limit_bytes`; fall back
    // to the plan's usable bytes when the caps are absent.
    let admitted_bytes = engine
        .memory_caps
        .as_ref()
        .map_or(0, |caps| caps.memory_limit_bytes);
    let admitted_bytes = if admitted_bytes > 0 {
        admitted_bytes
    } else {
        body.get("memory_plan")
            .and_then(|plan| plan.get("usable_bytes"))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    let (cached_tokens, prompt_tokens) = {
        let inner = lock(&state.telemetry.inner);
        (inner.lifetime.cached_tokens, inner.lifetime.prompt_tokens)
    };
    let receipt = diagnostics::runtime_receipt(&diagnostics::RuntimeReceipt {
        engine_version: env!("CARGO_PKG_VERSION"),
        compute_mode: compute_mode::SERVED.wire_name(),
        chip_tier: None,
        profile_digest: &state.telemetry.profile_digest,
        smode_runtime: smode,
        served_backends: &["mtplx-rs"],
        counters,
        admitted_bytes,
        actual_peak_bytes: engine
            .mlx_peak_bytes
            .map_or(0, |bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
        prefix_matched_tokens: u64::try_from(cached_tokens).unwrap_or(u64::MAX),
        prefix_restored_tokens: u64::try_from(cached_tokens).unwrap_or(u64::MAX),
        prefix_recomputed_tokens: u64::try_from(prompt_tokens.saturating_sub(cached_tokens))
            .unwrap_or(u64::MAX),
    });
    body.insert("runtime_receipt".into(), receipt);
    body.insert("served_backends".into(), json!(["mtplx-rs"]));
}

/// Add the diagnostics receipts derived from environment switches, paged-KV
/// status and the session bank's cold tier. Shared by `/health` and snapshot.
fn append_static_diagnostics(body: &mut Map<String, Value>) {
    let lookup = |name: &str| std::env::var(name).ok();
    let (profile_env, _) = diagnostics::profile_env(&diagnostics::profile_name(), &lookup);
    body.insert("profile_env".into(), profile_env);
    for (key, value) in diagnostics::aime_health_fields(&lookup) {
        body.insert(key, value);
    }
    for (key, value) in diagnostics::vllm_paged_fields() {
        body.insert(key, value);
    }
    let ngram_bytes = body
        .get("memory_plan")
        .and_then(|plan| plan.get("ngram_table_streamed_bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    body.insert(
        "ngram_prewarm".into(),
        diagnostics::ngram_prewarm(ngram_bytes),
    );
    let ssd = body
        .get("session_bank")
        .and_then(|bank| bank.get("cold_tier"))
        .cloned()
        .unwrap_or_else(|| json!({"enabled": false}));
    body.insert("ssd_session_cache".into(), ssd);
    body.insert("lossless".into(), json!(true));
    body.insert("draft_sampler".into(), Value::Null);
}

fn memory(state: &AppState) -> Value {
    let status = state.backend.status();
    let plan = memory_plan_typed(state);
    let weights = if plan.available {
        plan.model_weights_bytes
    } else {
        0
    };
    let bank_bytes = status.session_bank.as_ref().map_or(0, |bank| bank.bytes);
    let attribution = crate::memory_footprint::memory_attribution(
        status
            .mlx_active_bytes
            .map(|bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
        status
            .mlx_cache_bytes
            .map(|bytes| u64::try_from(bytes).unwrap_or(u64::MAX)),
        weights,
        bank_bytes,
        mtplx_thermal::os_memory::phys_footprint_bytes(None),
    );
    let mut body = Map::new();
    body.insert("ok".into(), json!(status.mlx_active_bytes.is_some()));
    body.insert("active_memory_bytes".into(), json!(status.mlx_active_bytes));
    body.insert("cache_memory_bytes".into(), json!(status.mlx_cache_bytes));
    body.insert("peak_memory_bytes".into(), json!(status.mlx_peak_bytes));
    if status.mlx_active_bytes.is_none() {
        body.insert(
            "error".into(),
            json!("the engine reports no memory figures yet"),
        );
    }
    if let Some(fields) = attribution.as_object() {
        for (key, value) in fields {
            body.insert(key.clone(), value.clone());
        }
    }
    Value::Object(body)
}

/// The machine-aware plan, exposed in Python's `MemoryPlan.to_dict` shape.
fn memory_plan(state: &AppState) -> Value {
    serde_json::to_value(memory_plan_typed(state)).unwrap_or(Value::Null)
}

/// The typed plan used by `/health`, the snapshot and native telemetry.
pub(crate) fn memory_plan_typed(state: &AppState) -> mtplx_engine::memory_plan::MemoryPlan {
    use mtplx_engine::memory_plan::{PackPlanOptions, plan_pack, sparse_prefill_enabled};

    let status = state.backend.status();
    if let Some(plan) = status.memory_plan.clone() {
        return plan;
    }
    let caps = status.memory_caps.as_ref();
    let total_ram_bytes = caps
        .map(|caps| caps.total_ram_bytes)
        .filter(|bytes| *bytes > 0)
        .or_else(|| {
            state
                .telemetry
                .machine
                .get("unified_memory_bytes")
                .and_then(Value::as_u64)
        });
    // Python passes requested_context only when the operator explicitly
    // requested the window or --allow-swap is on; otherwise the plan
    // resolves the default from the fit. The engine's startup plan uses the
    // same rule and carries the same budget.
    let requested_context = (status.context_explicit || state.allow_swap())
        .then(|| u64::try_from(context_window(state)).unwrap_or(u64::MAX));
    let options = PackPlanOptions {
        total_ram_bytes,
        memory_budget_bytes: status.memory_budget_bytes,
        usable_bytes_override: caps
            .map(|caps| caps.memory_limit_bytes)
            .filter(|bytes| *bytes > 0),
        usable_bytes_explicit: caps.is_some_and(|caps| caps.memory_limit_source == "env"),
        requested_context,
        block_drafter_weight_bytes: status.block_drafter_resident_bytes,
        sparse_prefill: sparse_prefill_enabled(),
        wired_limit_bytes: None,
    };
    plan_pack(std::path::Path::new(&status.pack), &options)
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
    let window = context_window(&state);
    let live = state.live_settings();
    let (last_started, last_completed, completed, cancelled) = {
        let inner = lock(&telemetry.inner);
        (
            inner.last_request_started_at.unwrap_or(0.0),
            inner.last_request_at.unwrap_or(0.0),
            inner.lifetime.requests,
            inner.lifetime.cancelled,
        )
    };
    let gate = state.gate();
    let security = gate.config();
    let key_required = security.api_key.is_some();
    let mut body = Map::new();
    body.insert("ok".into(), json!(status != "error"));
    body.insert("status".into(), json!(status));
    body.insert("server".into(), json!("mtplx-rs"));
    body.insert("version".into(), json!(env!("CARGO_PKG_VERSION")));
    body.insert("model".into(), json!(state.model_id));
    body.insert("model_path".into(), json!(telemetry.model_path));
    body.insert("generation_mode".into(), json!(generation_mode(&state)));
    let mut modes = vec!["ar"];
    if engine.mtp_depth.is_some() {
        modes.push("mtp");
    }
    if engine.block_width.is_some() {
        modes.push("block-drafter");
    }
    body.insert("available_generation_modes".into(), json!(modes));
    body.insert("load_mtp".into(), json!(engine.mtp_depth.is_some()));
    body.insert("mtp_enabled".into(), json!(engine.mtp_depth.is_some()));
    body.insert("depth".into(), json!(engine.mtp_depth.unwrap_or(0)));
    // `depth` is the MTP head's, which is 0 on a block-drafter server, so an arm
    // that drafted at all could not be told from one that did not.
    body.insert("block_width".into(), json!(engine.block_width.unwrap_or(0)));
    // Published because a capped width is invisible in the request stream: an arm measured as
    // "block_width 6" that silently narrowed to 4 on long prompts would otherwise be read as a
    // regression in the trunk rather than as the policy it is.
    body.insert(
        "adaptive_block_width".into(),
        json!(engine.adaptive_block_width),
    );
    // A gate that measures sampled speculation has to know the server is on it;
    // without this a forgotten flag reads as a slow lane rather than an
    // unmeasured one.
    body.insert(
        "sampled_speculation".into(),
        json!(engine.sampled_speculation),
    );
    body.insert("draft_temperature".into(), json!(engine.draft_temperature));
    body.insert("profile".into(), profile(&state));
    let runtime_mode =
        if std::env::var("MTPLX_RS_PROFILE").is_ok_and(|name| name.eq_ignore_ascii_case("turbo")) {
            "turbo MTP"
        } else {
            "mtplx-rs"
        };
    body.insert("runtime_mode".into(), json!(runtime_mode));
    body.insert("context_window".into(), json!(window));
    body.insert("active_requests".into(), json!(telemetry.active()));
    body.insert("foreground_active".into(), json!(telemetry.active()));
    body.insert(
        "dashboard_active_requests".into(),
        json!(telemetry.active()),
    );
    body.insert("requests_completed".into(), json!(completed));
    body.insert("requests_cancelled".into(), json!(cancelled));
    body.insert("last_request_started_at".into(), json!(last_started));
    body.insert("last_request_at".into(), json!(last_completed));
    body.insert(
        "idle_seconds".into(),
        json!((last_completed > 0.0).then(|| (unix_seconds() - last_completed).max(0.0))),
    );
    body.insert("load_time_s".into(), json!(engine.load_seconds));
    // Python publishes the draft head's receipt at the top level of /health,
    // beside `load_time_s`: what the draft head was requantized from, what
    // FRSPEC table was installed, its identity and the MTP head formats.
    for (key, value) in engine.draft_head_health_fields() {
        body.insert(key, value);
    }
    body.insert(
        "reasoning".into(),
        json!(live.reasoning.as_deref().unwrap_or("auto")),
    );
    body.insert("preserve_thinking".into(), json!("auto"));
    body.insert("preserve_thinking_effective".into(), json!(true));
    body.insert("reasoning_history_mode".into(), json!("preserve"));
    body.insert(
        "reasoning_parser".into(),
        json!(live.reasoning_parser.as_deref().unwrap_or("qwen4")),
    );
    body.insert(
        "reasoning_effort".into(),
        json!(
            live.reasoning_effort
                .as_deref()
                .unwrap_or(mtplx_pack::DEFAULT_EFFORT)
        ),
    );
    body.insert(
        "execution_window".into(),
        json!({"tokens": window, "basis": "engine_context_limit"}),
    );
    body.insert(
        "max_response_tokens".into(),
        json!(live.max_response_tokens),
    );
    body.insert("api_key_required".into(), json!(key_required));
    body.insert("api_key_source".into(), json!(security.api_key_source));
    body.insert(
        "rate_limit_per_minute".into(),
        json!(security.rate_limit_per_minute),
    );
    body.insert(
        "stream_interval".into(),
        json!(live.stream_interval.unwrap_or(1)),
    );
    // Python lists the same formats whether or not the pack has a tower.
    body.insert(
        "vision".into(),
        json!({"enabled": state.vision.is_some(), "formats": ["png", "jpeg", "webp"]}),
    );
    body.insert("anthropic_tool_search".into(), json!(true));
    body.insert(
        "enable_thinking".into(),
        json!(live.enable_thinking.unwrap_or(true)),
    );
    let fans = state.fans();
    body.insert("fan_mode".into(), json!(fans.mode().as_str()));
    body.insert("fan_boost_active".into(), json!(fans.boost_active()));
    let thermal_health = fans.health_payload();
    // Python flattens the smart-fan status onto the top level of `/health`
    // beside the fan mode; the dashboard fan panel reads those fields.
    for (key, value) in diagnostics::smart_fan_fields(&thermal_health) {
        body.insert(key, value);
    }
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
            "api_key_required": key_required,
            "api_key_source": security.api_key_source,
            "model_controls": crate::settings_view::model_controls(&state),
        }),
    );
    body.insert("thermal".into(), thermal_health);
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
    body.insert("memory_plan".into(), memory_plan(&state));
    body.insert("allow_swap".into(), json!(state.allow_swap()));
    let bank = engine.bank_report.as_ref().map_or_else(
        || {
            let report = mtplx_engine::BankReport {
                stats: engine.session_bank.clone().unwrap_or_default(),
                ..mtplx_engine::BankReport::default()
            };
            crate::admin::session_bank(&report, None)
        },
        |report| crate::admin::session_bank(report, None),
    );
    body.insert("session_bank".into(), bank);
    state.pressure.write_health_fields(&mut body);
    body.insert(
        "compute_mode".into(),
        json!(compute_mode::SERVED.wire_name()),
    );
    body.insert("paged_kv_quantization".into(), json!("off"));
    body.insert("profile_digest".into(), json!(telemetry.profile_digest));
    let smode = smode_runtime(&state);
    body.insert("smode_runtime".into(), smode.clone());
    body.insert("smode_pipelines_built".into(), json!(0));
    body.insert("engine".into(), json!(engine));
    // Diagnostics parity with Python's `/health`: native-engine/runtime
    // receipts, round counters, the profile environment, n-gram prewarm,
    // paged-KV fields, AIME isolation flags, the SSD tier and the flattened
    // smart-fan fields. The native-engine values are explicitly inactive and
    // zero; nothing here invents a native dispatch.
    let counters = round_counters(&state, &engine);
    append_runtime_diagnostics(&state, &mut body, &engine, &counters, &smode);
    append_static_diagnostics(&mut body);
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
pub(crate) fn memory_caps_receipt(engine: &EngineStatus) -> Value {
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

/// `GET /v1`: where to point an `OpenAI` client.
pub(crate) async fn root(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Json<Value> {
    let origin = crate::chat_ui::request_origin(&headers);
    let base = format!("{origin}/v1");
    let api_key = if state.gate().config().api_key.is_some() {
        "use the API key you started MTPLX with"
    } else {
        "leave blank for localhost"
    };
    Json(json!({
        "ok": true,
        "name": "MTPLX OpenAI-compatible API (Rust port)",
        "model": state.model_id,
        "message": "Do not use this as a browser chat page. Paste this URL into an OpenAI-compatible client as its API base URL.",
        "mtplx_api_base_url": base,
        "openwebui": {
            "where": "Open WebUI -> Settings -> Connections -> OpenAI-compatible connection",
            "base_url": base,
            "api_key": api_key,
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
            "telemetry": "/v1/mtplx/telemetry",
            "prefill_history": "/v1/mtplx/prefill_history",
            "flight": "/v1/mtplx/flight",
            "settings": "/v1/mtplx/settings",
            "cancel": "/v1/mtplx/cancel/{request_id}",
            "dashboard": "/dashboard/",
            "app_capabilities": "/v1/mtplx/app/capabilities",
            // The AIME 2026 benchmark surface Python exposes; the Rust port
            // serves these routes in-process (no per-question worker process).
            "aime_start": "/v1/mtplx/benchmarks/aime/start",
            "aime_active": "/v1/mtplx/benchmarks/aime/active",
            "aime_history": "/v1/mtplx/benchmarks/aime/history",
            "aime_run": "/v1/mtplx/benchmarks/aime/{run_id}",
            "aime_pause": "/v1/mtplx/benchmarks/aime/{run_id}/pause",
            "aime_resume": "/v1/mtplx/benchmarks/aime/{run_id}/resume",
            "aime_skip": "/v1/mtplx/benchmarks/aime/{run_id}/skip",
            "aime_cancel": "/v1/mtplx/benchmarks/aime/{run_id}/cancel",
            "aime_stream": "/v1/mtplx/benchmarks/aime/{run_id}/stream",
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
            "ssd_session_cache": ssd,
            "ram_session_cache_controls": true,
            "paged_kv_quantization": false,
            "ssd_cache_archive": ssd,
            "session_clear": true,
            "prefill_history": true,
            "settings_mutation": true,
            "thermal_polling": true,
            "dashboard_static_bundle": true,
            "scheduler_telemetry": true,
            "batching_policy": false,
            "cooperative_scheduler_core": true,
            "ar_batching_core": true,
            "ar_batching_live": true,
            "concurrent_mtp_ar_fallback": true,
            "mtp_cohorts_experimental": false,
            "mtp_cohorts_default_enabled": false,
            "startup_ownership": false,
            "strict_max_fan_startup": true,
            "thermal_actual_ramp_verification": true,
            "structured_tool_parser": true,
            "parse_tools_at_completion": true,
            "early_tool_cancel_default": false,
            "hidden_generation_repair_default": false,
            // The Rust engine serves lossless only: no S-Mode to switch to.
            "s_mode_toggle": false,
            "compute_mode_immutable": true,
            "runtime_receipt_c6": false,
            "native_telemetry": true,
            "aime_benchmarks": true,
            // The runner serves in-process; per-question worker process
            // isolation and parent-runtime release are not implemented.
            "aime_process_isolation": false,
            "aime_visible_submission": true,
            // No C6 native engine, replay stack or startup n-gram prewarm.
            "native_engine": false,
            "ngram_prewarm": false,
            "runtime_receipt_fields": true,
        },
        // What the diagnostics receipts can and cannot say. `runtime_receipt_c6`
        // stays false: the port publishes the receipt shape with its real
        // scheduler/speculation totals and zero native fields.
        "diagnostics": {
            "aime_benchmarks": true,
            "aime_process_isolation": false,
            "native_engine": false,
            "runtime_receipt": "partial",
            "runtime_receipt_fields": [
                "native_engine",
                "runtime_receipt",
                "round_counters",
                "profile_env",
                "ngram_prewarm",
                "draft_head",
                "vllm_paged",
                "smart_fan",
                "ssd_session_cache",
            ],
            "prefill_verify_round_counters": "scheduler_and_speculation_totals",
            "profile_env": "rust_switches_only",
            "ngram_prewarm": "lazy_mmap_only",
            "paged_kv": "unimplemented",
            "smart_fan_flattened": true,
            "ssd_session_cache_top_level": true,
        },
        "openai_bridge": {
            "mode": "structured_tool_bridge",
            "preserve_reasoning_content": true,
            "preserve_tool_results": true,
            // The port's bridge reads Qwen XML tool-call blocks only.
            "parse_order": ["qwen_xml"],
            "malformed_tool_markup": "content_with_telemetry",
            "early_tool_cancel_default": false,
            "hidden_generation_repair_default": false,
            "legacy_bridge_default": false,
        },
        "scheduler": {
            // Modes the port accepts and its lane scheduler serves; the
            // experimental cohort chassis is not implemented.
            "modes": ["serial", "cooperative", "ar_batch", "mtp_batch"],
            "presets": ["solo", "latency", "agent", "throughput"],
            "v1_done_path": "path_a_solo_mtp_plus_cooperative_ar",
            "default_ux": "coding_agents",
            "default_policy": "solo_mtp_oracle",
            "solo_mtp_protected": true,
            "batched_mtp_required_for_v1": false,
        },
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
        "max_per_session": {},
        "sticky_all_time_max": inner.sticky_max,
        "sticky_all_time_max_when_s": inner.sticky_max_when_s,
        "sticky_all_time_max_session_id": null,
        "all_time_min": inner.all_time_min,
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
    let engine = state.backend.status();
    let command_buffer = engine
        .memory_caps
        .as_ref()
        .and_then(|caps| caps.command_buffer.as_ref())
        .map_or_else(
            || json!({"value_mb": null, "source": "unset"}),
            |rule| serde_json::to_value(rule).unwrap_or(Value::Null),
        );
    let window = context_window(state);
    let uptime = state.started.elapsed().as_secs_f64();
    let inner = lock(&telemetry.inner);
    let in_flight: Vec<Value> = inner
        .in_flight
        .iter()
        .map(|(id, request)| request.row(id, &state.model_id))
        .collect();
    let lifetime = &inner.lifetime;
    let prefill_samples = inner.prefill.len();
    let mut prefill_tokens = 0_u64;
    let mut prefill_time = 0.0_f64;
    let mut prefill_peak: Option<f64> = None;
    for row in &inner.prefill {
        prefill_tokens += row
            .get("new_prefill_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        prefill_time += row
            .get("prompt_eval_time_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if let Some(rate) = row.get("prefill_tok_s").and_then(Value::as_f64) {
            prefill_peak = Some(prefill_peak.map_or(rate, |peak| peak.max(rate)));
        }
    }
    let prefill_rates = json!({
        "tokens": prefill_tokens,
        "compute_time_s": prefill_time,
        "peak_tok_s": prefill_peak,
        "samples": prefill_samples,
        "capacity": PREFILL_CAPACITY,
    });
    let retrieval_max_resident = std::env::var("MTPLX_RS_RETRIEVAL_MAX_RESIDENT")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(2);
    let retrieval = json!({
        "enabled": false,
        "max_resident": retrieval_max_resident,
        "idle_timeout_s": 0.0,
        "resident": [],
        "resident_bytes": 0,
        "models": [],
    });
    let thermal_sample = state.fans().last_sample();
    let thermal_when_s = thermal_sample
        .as_ref()
        .and_then(|sample| sample.get("when_s"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let thermal = thermal_sample.map_or(Value::Null, |sample| sample["thermal"].clone());
    let mut body = json!({
        "ts": unix_seconds(),
        "uptime_s": uptime,
        "model_id": state.model_id,
        "profile": profile(state),
        "resolved_reasoning_effort": mtplx_pack::DEFAULT_EFFORT,
        "context_window": window,
        "mlx_command_buffer_mb": command_buffer,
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
            "cached_tokens_total": lifetime.cached_tokens,
            "tokens_total": lifetime.prompt_tokens + lifetime.completion_tokens,
            "requests_total": lifetime.requests,
            "cancelled_total": lifetime.cancelled,
            "prefill_reads_total": 0,
            "prefill_read_tokens_total": 0,
            "prefill_read_seconds_total": 0.0,
            "prefill_read_peak_tok_s": 0.0,
            "prefill_throttled_reads_total": 0,
        },
        "prefill_rates": prefill_rates,
        "retrieval": retrieval,
        "sessions": sessions,
        "session_bank": session_bank,
        "mem": memory(state),
        "memory_plan": memory_plan(state),
        "allow_swap": state.allow_swap(),
        "settings": crate::settings_view::current(state),
        "machine": telemetry.machine,
        "thermal": thermal,
        "thermal_when_s": thermal_when_s,
        "scheduler": engine.scheduler,
    });
    // Release the telemetry guard before the diagnostics builders read the
    // lifetime counters again.
    drop(inner);
    if let Some(object) = body.as_object_mut() {
        state.pressure.write_fields(object);
        let smode = smode_runtime(state);
        let counters = round_counters(state, &engine);
        append_runtime_diagnostics(state, object, &engine, &counters, &smode);
        object.insert("smode_runtime".into(), smode);
        append_static_diagnostics(object);
        for (key, value) in engine.draft_head_health_fields() {
            object.insert(key, value);
        }
    }
    body
}

/// The native snapshot behind [`telemetry`] and the local telemetry file.
pub(crate) fn native_snapshot(state: &AppState) -> mtplx_telemetry::TelemetrySnapshot {
    native::snapshot(state)
}

/// `GET /v1/mtplx/snapshot`.
pub(crate) async fn snapshot_route(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(snapshot(&state).await)
}

/// `GET /metrics`.
pub(crate) async fn metrics(State(state): State<Arc<AppState>>) -> Json<Value> {
    let engine = state.backend.status();
    let smode = smode_runtime(&state);
    let counters = round_counters(&state, &engine);
    let (latest, recent) = {
        let inner = lock(&state.telemetry.inner);
        (inner.recent.back().cloned(), inner.recent.clone())
    };
    let mut body = json!({
        "latest": latest,
        "recent": recent,
        "compute_mode": compute_mode::SERVED.wire_name(),
        "profile_digest": state.telemetry.profile_digest,
        "smode_runtime": smode,
        "smode_pipelines_built": 0,
        "pipelines_created_while_serving": 0,
        "energy_source": Value::Null,
        "energy_joules": Value::Null,
        "active_v3_routes": [],
    });
    if let Some(object) = body.as_object_mut() {
        // Native-engine/runtime receipts, round counters, decline counters
        // and `served_backends`, the same fields the health route publishes.
        append_runtime_diagnostics(&state, object, &engine, &counters, &smode);
    }
    Json(body)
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
    use std::sync::Arc;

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

    /// The Qwen4 pack the info routes' tests build a fake server for, or
    /// `None` without it.
    fn pack_dir() -> Option<std::path::PathBuf> {
        let pack = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                std::path::Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            std::path::PathBuf::from,
        );
        mtplx_pack::tokenizer_json_path(&pack)
            .is_ok()
            .then_some(pack)
    }

    fn sandbox_fans(state: &crate::AppState) {
        state.set_fans(crate::thermal::Fans::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        }));
    }

    /// A server over the fake backend with sandboxed fans, or `None`
    /// without the pack.
    fn fan_state() -> Option<Arc<crate::AppState>> {
        let Some(pack) = pack_dir() else {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return None;
        };
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the tokenizer loads"));
        let backend = Arc::new(crate::FakeBackend::new(tokenizer, &pack));
        let state = crate::AppState::with_backend(&pack, None, backend).expect("the state builds");
        sandbox_fans(&state);
        Some(state)
    }

    /// A backend whose status is the test's, delegating requests to the fake.
    struct FixedStatus {
        inner: crate::FakeBackend,
        status: EngineStatus,
    }

    impl crate::Backend for FixedStatus {
        fn submit(&self, request: mtplx_engine::Request) -> mtplx_engine::Result<()> {
            crate::Backend::submit(&self.inner, request)
        }

        fn status(&self) -> EngineStatus {
            self.status.clone()
        }

        fn tokenizer(&self) -> &Arc<tokenizers::Tokenizer> {
            crate::Backend::tokenizer(&self.inner)
        }
    }

    /// A server over `status` with sandboxed fans and the startup
    /// `allow_swap` state set explicitly.
    fn status_state(
        pack: &std::path::Path,
        status: EngineStatus,
        allow_swap: bool,
    ) -> Arc<crate::AppState> {
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(pack).expect("the tokenizer loads"));
        let backend = Arc::new(FixedStatus {
            inner: crate::FakeBackend::new(Arc::clone(&tokenizer), pack),
            status,
        });
        let state = crate::AppState::with_backend_allow_swap(
            pack,
            None,
            backend as Arc<dyn crate::Backend>,
            allow_swap,
        )
        .expect("the state builds");
        sandbox_fans(&state);
        state
    }

    #[test]
    fn the_health_memory_plan_reports_the_pack_and_window() {
        let Some(state) = fan_state() else { return };
        let plan = super::memory_plan_typed(&state);
        assert!(plan.available, "{:?}", plan.unavailable_reason);
        // The fake backend's status predates context_explicit, so its fixed
        // window reads as the requested one: the plan and the reported
        // context window agree on 262,144.
        assert_eq!(
            plan.context_window_resolved,
            u64::try_from(super::context_window(&state)).unwrap_or(u64::MAX)
        );
        assert!(plan.total_ram_bytes > 0);
        assert!(plan.model_weights_bytes > 0);
        assert!(plan.kv_bytes_per_token >= 20_480);
        assert!(plan.bank_idle_max_bytes >= 1 << 30);
        assert!(plan.notes.iter().all(|note| !note.is_empty()));
    }

    #[tokio::test]
    async fn health_and_snapshot_report_the_engine_plan_window_and_allow_swap() {
        let Some(pack) = pack_dir() else { return };
        let gib = 1_u64 << 30;
        let total_ram = 137_438_953_472_u64;
        let limit = 96_636_764_160_u64;
        let budget = 48 * gib;
        let window = 262_144_u64;
        let drafter = 421_022_208_u64;
        let mut status: EngineStatus = serde_json::from_value(json!({
            "state": "ready",
            "pack": pack.display().to_string(),
            "context_limit": window,
            "context_explicit": true,
            "allow_swap": true,
            "memory_budget_bytes": budget,
            "block_drafter_resident_bytes": drafter,
            "memory_caps": {
                "applied": true,
                "total_ram_bytes": total_ram,
                "memory_limit_bytes": limit,
                "memory_limit_source": "default",
                "wired_limit_bytes": 82_463_372_083_u64,
                "wired_limit_requested_bytes": null,
                "system_wired_limit_bytes": null,
                "error": null,
            },
        }))
        .expect("a status with caps parses");
        let options = mtplx_engine::memory_plan::PackPlanOptions {
            total_ram_bytes: Some(total_ram),
            memory_budget_bytes: Some(budget),
            usable_bytes_override: Some(limit),
            usable_bytes_explicit: false,
            requested_context: Some(window),
            block_drafter_weight_bytes: Some(drafter),
            sparse_prefill: mtplx_engine::memory_plan::sparse_prefill_enabled(),
            wired_limit_bytes: None,
        };
        let stored = mtplx_engine::memory_plan::plan_pack(&pack, &options);
        assert!(stored.available, "{:?}", stored.unavailable_reason);
        assert_eq!(stored.memory_budget_bytes, Some(budget));
        assert_eq!(stored.usable_bytes, 38_654_705_664);
        assert_eq!(stored.context_window_resolved, window);
        assert!(stored.context_machine_bound);
        assert_eq!(
            stored.context_overcommitted,
            window > stored.context_window_fit
        );
        status.memory_plan = Some(stored.clone());

        let state = status_state(&pack, status.clone(), true);
        let health = super::health(axum::extract::State(Arc::clone(&state)))
            .await
            .0;
        assert_eq!(health["context_window"], json!(window));
        assert_eq!(health["allow_swap"], json!(true));
        assert_eq!(
            health["memory_plan"],
            serde_json::to_value(&stored).expect("plan JSON")
        );
        let snapshot = super::snapshot(&state).await;
        assert_eq!(snapshot["context_window"], json!(window));
        assert_eq!(snapshot["allow_swap"], json!(true));
        assert_eq!(
            snapshot["memory_plan"],
            serde_json::to_value(&stored).expect("plan JSON")
        );

        // Recomputing from the same status fields (no stored plan) matches
        // the engine's stored final plan.
        let mut unplanned = status.clone();
        unplanned.memory_plan = None;
        let recomputed = super::memory_plan_typed(&status_state(&pack, unplanned, true));
        assert_eq!(recomputed, stored);

        // Without an explicit window or --allow-swap, the same fields
        // recompute the fit-shaped default plan, and health/snapshot report
        // it with allow_swap off.
        let fit = mtplx_engine::memory_plan::plan_pack(
            &pack,
            &mtplx_engine::memory_plan::PackPlanOptions {
                requested_context: None,
                ..options.clone()
            },
        );
        assert_eq!(fit.context_window_resolved, fit.context_window_fit);

        // --allow-swap without an explicit window keeps the model maximum:
        // the server's recomputed plan requests it and reports the
        // overcommit honestly.
        let model_max = serde_json::from_str::<Value>(
            &std::fs::read_to_string(pack.join("config.json")).expect("the pack config"),
        )
        .ok()
        .and_then(|config| {
            config
                .pointer("/text_config/max_position_embeddings")
                .or_else(|| config.get("max_position_embeddings"))
                .and_then(Value::as_u64)
        });
        if let Some(model_max) = model_max {
            let swap_plan = mtplx_engine::memory_plan::plan_pack(
                &pack,
                &mtplx_engine::memory_plan::PackPlanOptions {
                    requested_context: Some(model_max),
                    ..options
                },
            );
            assert_eq!(swap_plan.context_window_resolved, model_max);
            assert_eq!(
                swap_plan.context_overcommitted,
                model_max > swap_plan.context_window_fit
            );
            let mut swap_status = status.clone();
            swap_status.context_limit = Some(usize::try_from(model_max).unwrap_or(usize::MAX));
            swap_status.context_explicit = false;
            swap_status.allow_swap = true;
            swap_status.memory_plan = None;
            let swap_state = status_state(&pack, swap_status, true);
            let health = super::health(axum::extract::State(Arc::clone(&swap_state)))
                .await
                .0;
            assert_eq!(health["context_window"], json!(model_max));
            assert_eq!(health["allow_swap"], json!(true));
            assert_eq!(
                health["memory_plan"],
                serde_json::to_value(&swap_plan).expect("swap plan JSON")
            );
            let snapshot = super::snapshot(&swap_state).await;
            assert_eq!(snapshot["context_window"], json!(model_max));
            assert_eq!(snapshot["allow_swap"], json!(true));
            assert_eq!(
                snapshot["memory_plan"],
                serde_json::to_value(&swap_plan).expect("swap plan JSON")
            );
            assert_eq!(super::memory_plan_typed(&swap_state), swap_plan);
        }

        let mut default_status = status;
        default_status.context_limit =
            Some(usize::try_from(fit.context_window_resolved).unwrap_or(usize::MAX));
        default_status.context_explicit = false;
        default_status.allow_swap = false;
        default_status.memory_plan = None;
        let default_state = status_state(&pack, default_status, false);
        let health = super::health(axum::extract::State(Arc::clone(&default_state)))
            .await
            .0;
        assert_eq!(health["context_window"], json!(fit.context_window_resolved));
        assert_eq!(health["allow_swap"], json!(false));
        assert_eq!(
            health["memory_plan"],
            serde_json::to_value(&fit).expect("fit JSON")
        );
        let snapshot = super::snapshot(&default_state).await;
        assert_eq!(
            snapshot["context_window"],
            json!(fit.context_window_resolved)
        );
        assert_eq!(snapshot["allow_swap"], json!(false));
        assert_eq!(
            snapshot["memory_plan"],
            serde_json::to_value(&fit).expect("fit JSON")
        );
        assert_eq!(super::memory_plan_typed(&default_state), fit);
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

    #[tokio::test]
    async fn the_native_telemetry_route_serves_a_decodable_frame() {
        let Some(state) = fan_state() else { return };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port");
        let base = format!("http://{}", listener.local_addr().expect("an address"));
        tokio::spawn(crate::serve(listener, state, std::future::pending()));
        let response = reqwest::get(format!("{base}/v1/mtplx/telemetry"))
            .await
            .expect("the telemetry route");
        assert_eq!(
            response
                .headers()
                .get("content-type")
                .and_then(|value| value.to_str().ok()),
            Some(mtplx_telemetry::CONTENT_TYPE)
        );
        assert_eq!(
            response
                .headers()
                .get(mtplx_telemetry::VERSION_HEADER)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u16>().ok()),
            Some(mtplx_telemetry::SCHEMA_VERSION)
        );
        let bytes = response.bytes().await.expect("a binary body");
        let snapshot = mtplx_telemetry::decode(&bytes).expect("a native snapshot");
        assert_eq!(snapshot.schema_version, mtplx_telemetry::SCHEMA_VERSION);
        assert_eq!(snapshot.server.implementation, "mtplx-rs");
        assert!(!snapshot.server.model_path.is_empty());
        assert_eq!(snapshot.engine.phase, mtplx_telemetry::EnginePhase::Ready);
        assert!(
            snapshot
                .server
                .available_generation_modes
                .iter()
                .any(|mode| mode == "ar")
        );
        assert!(snapshot.model.hidden_size.is_some());
        assert!(snapshot.model.layers.is_some());
        assert!(snapshot.profile.sampler.top_k >= 0);
        assert!(!snapshot.settings.is_empty());
        assert!(snapshot.memory_plan.is_some());
    }

    #[test]
    fn static_diagnostics_publish_the_ports_truthful_receipts() {
        let mut body = json!({
            "memory_plan": {
                "usable_bytes": 96_636_764_160_u64,
                "ngram_table_streamed_bytes": 12_800_287_096_u64,
            },
            "session_bank": {
                "cold_tier": {"enabled": true, "entries": 3},
            },
        });
        let object = body.as_object_mut().expect("a body object");
        super::append_static_diagnostics(object);

        // profile_env keeps Python's five-key shape for the switches the port
        // actually reads. MTPLX_FRSPEC_VOCAB has a profile-independent default.
        let entry = &body["profile_env"]["MTPLX_FRSPEC_VOCAB"];
        assert_eq!(entry["expected"], "builtin:qwen38-code-64k");
        assert_eq!(entry["observed"], "builtin:qwen38-code-64k");
        assert_eq!(entry["override_allowed"], true);
        assert_eq!(entry["overridden"], false);
        assert_eq!(entry["ok"], true);
        assert!(body["profile_env"]["MTPLX_RS_PROFILE"].is_object());
        assert!(body["profile_env"].as_object().is_some_and(|env| env.len() > 10));

        assert_eq!(body["ngram_prewarm"]["enabled"], false);
        assert_eq!(body["ngram_prewarm"]["mode"], "lazy_mmap");
        assert_eq!(body["ngram_prewarm"]["table_bytes"], 12_800_287_096_u64);
        assert_eq!(body["ngram_prewarm"]["warmed_bytes"], 0);
        assert_eq!(body["vllm_metal_paged_attn"], Value::Null);
        assert_eq!(body["vllm_metal_paged_kv_quant"], "off");
        assert_eq!(body["paged_kv_quantization_detail"]["mode"], "off");
        assert_eq!(
            body["paged_kv_quantization_detail"]["implemented"],
            false
        );
        assert_eq!(body["ssd_session_cache"]["enabled"], true);
        assert_eq!(body["ssd_session_cache"]["entries"], 3);
        assert_eq!(body["lossless"], true);
        assert_eq!(body["draft_sampler"], Value::Null);
        assert_eq!(body["parent_runtime_released_for_aime"], false);
        assert!(
            body["aime_process_isolation"].is_null()
                || body["aime_process_isolation"].is_string()
        );
    }

    #[tokio::test]
    async fn health_metrics_and_snapshot_publish_diagnostics_parity() {
        let Some(state) = fan_state() else { return };
        let health = super::health(axum::extract::State(Arc::clone(&state)))
            .await
            .0;
        // No C6 native engine: the receipt says inactive and zero, never true.
        assert_eq!(health["native_engine_active"], false);
        assert_eq!(health["native_engine"]["mode"], "off");
        assert_eq!(health["native_engine"]["replay"], false);
        assert_eq!(health["native_engine_version"], Value::Null);
        assert_eq!(health["native_engine_api"], Value::Null);
        assert!(
            health["native_engine_reason"]
                .as_str()
                .is_some_and(|reason| reason.contains("no C6 native engine"))
        );
        assert_eq!(health["served_backends"], json!(["mtplx-rs"]));
        assert_eq!(health["runtime_receipt"]["abi_version"], 1);
        assert_eq!(health["runtime_receipt"]["engine_active"], false);
        assert_eq!(health["runtime_receipt"]["engine_implementation"], "mtplx-rs");
        assert_eq!(health["runtime_receipt"]["served_backends"], json!(["mtplx-rs"]));
        assert_eq!(health["runtime_receipt"]["verify_native_rounds"], 0);
        assert_eq!(health["runtime_receipt"]["prefill_native_steps"], 0);
        assert_eq!(health["prefill_native_steps"], 0);
        assert_eq!(health["verify_native_rounds"], 0);
        assert_eq!(health["draft_native_rounds"], 0);
        assert_eq!(health["decline_counters"], json!({}));
        assert_eq!(health["top_decline_reason"], Value::Null);
        assert!(health["verify_total_rounds"].is_number());
        assert!(health["prefill_total_steps"].is_number());
        assert!(health["runtime_receipt"].get("native_site_dispatches").is_some());
        assert_eq!(health["runtime_receipt"]["native_site_dispatches"], json!({}));

        // Diagnostics receipts added for Python parity.
        assert!(health["profile_env"].is_object());
        assert!(health["profile"]["env"].is_object());
        assert!(health["profile"]["caveats"].is_array());
        assert_eq!(health["profile"]["qa_only"], false);
        assert!(health["profile"].get("draft_lm_head").is_some());
        assert!(health["profile"].get("draft_sampler").is_some());
        assert!(health.get("draft_lm_head").is_some());
        assert!(health.get("draft_head_identity").is_some());
        assert_eq!(health["ngram_prewarm"]["enabled"], false);
        assert_eq!(health["vllm_metal_paged_attn"], Value::Null);
        assert_eq!(health["vllm_metal_paged_kv_quant"], "off");
        assert_eq!(health["paged_kv_quantization_detail"]["mode"], "off");
        assert_eq!(health["parent_runtime_released_for_aime"], false);
        assert!(
            health["aime_process_isolation"].is_null()
                || health["aime_process_isolation"].is_string()
        );
        assert_eq!(health["ssd_session_cache"], health["session_bank"]["cold_tier"]);
        assert_eq!(health["lossless"], true);
        for key in [
            "smart_fan_active_count",
            "smart_fan_last_transition_at",
            "smart_fan_last_error",
            "smart_fan_target_verified",
            "smart_fan_actual_ramp_verified",
            "smart_fan_ramp_latency_s",
            "smart_fan_actual_ramp_latency_s",
        ] {
            assert!(health.get(key).is_some(), "health lacks {key}");
            assert_eq!(health[key], health["thermal"]["smart"][key.trim_start_matches("smart_fan_")]);
        }

        let metrics = super::metrics(axum::extract::State(Arc::clone(&state)))
            .await
            .0;
        assert_eq!(metrics["native_engine_active"], false);
        assert_eq!(metrics["runtime_receipt"]["engine_active"], false);
        assert_eq!(metrics["served_backends"], json!(["mtplx-rs"]));
        assert_eq!(metrics["compute_mode"], "lossless");
        assert!(metrics["profile_digest"].is_string());
        assert!(metrics["verify_total_rounds"].is_number());
        assert!(metrics["prefill_total_steps"].is_number());
        assert_eq!(metrics["verify_native_rounds"], 0);
        assert_eq!(metrics["decline_counters"], json!({}));
        assert_eq!(metrics["top_decline_reason"], Value::Null);
        assert!(metrics["smode_runtime"].is_object());
        assert_eq!(metrics["active_v3_routes"], json!([]));
        assert!(metrics.get("latest").is_some());
        assert!(metrics.get("recent").is_some());

        let snapshot = super::snapshot(&state).await;
        assert_eq!(snapshot["native_engine_active"], false);
        assert_eq!(snapshot["runtime_receipt"]["engine_active"], false);
        assert_eq!(snapshot["served_backends"], json!(["mtplx-rs"]));
        assert!(snapshot["profile_env"].is_object());
        assert!(snapshot["profile"]["env"].is_object());
        assert_eq!(snapshot["ngram_prewarm"]["enabled"], false);
        assert_eq!(snapshot["vllm_metal_paged_kv_quant"], "off");
        assert!(snapshot.get("draft_lm_head").is_some());
        assert!(snapshot["smode_runtime"].is_object());
        assert!(snapshot["ssd_session_cache"].is_object());

        let capabilities = super::capabilities(axum::extract::State(Arc::clone(&state)))
            .await
            .0;
        assert_eq!(capabilities["features"]["aime_benchmarks"], true);
        assert_eq!(capabilities["features"]["aime_process_isolation"], false);
        assert_eq!(capabilities["features"]["aime_visible_submission"], true);
        assert_eq!(capabilities["features"]["native_engine"], false);
        assert_eq!(capabilities["features"]["runtime_receipt_fields"], true);
        assert_eq!(capabilities["features"]["runtime_receipt_c6"], false);
        assert_eq!(
            capabilities["endpoints"]["aime_start"],
            "/v1/mtplx/benchmarks/aime/start"
        );
        assert_eq!(
            capabilities["endpoints"]["aime_stream"],
            "/v1/mtplx/benchmarks/aime/{run_id}/stream"
        );
        assert_eq!(capabilities["diagnostics"]["runtime_receipt"], "partial");
        assert_eq!(capabilities["diagnostics"]["paged_kv"], "unimplemented");
    }

    #[tokio::test]
    async fn aime_routes_are_registered_and_validate_requests() {
        let Some(state) = fan_state() else { return };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port");
        let base = format!("http://{}", listener.local_addr().expect("an address"));
        tokio::spawn(crate::serve(listener, state, std::future::pending()));
        let client = reqwest::Client::new();

        let active: Value = client
            .get(format!("{base}/v1/mtplx/benchmarks/aime/active"))
            .send()
            .await
            .expect("the active route")
            .json()
            .await
            .expect("JSON");
        assert_eq!(active, json!({"active_run_id": null}));
        let history: Value = client
            .get(format!("{base}/v1/mtplx/benchmarks/aime/history"))
            .send()
            .await
            .expect("the history route")
            .json()
            .await
            .expect("JSON");
        assert!(history["runs"].is_array());

        let missing = client
            .get(format!("{base}/v1/mtplx/benchmarks/aime/nope"))
            .send()
            .await
            .expect("the snapshot route");
        assert_eq!(missing.status(), 404);
        let missing: Value = missing.json().await.expect("JSON");
        assert!(
            missing["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("unknown run_id nope"))
        );
        let missing_stream = client
            .get(format!("{base}/v1/mtplx/benchmarks/aime/nope/stream"))
            .send()
            .await
            .expect("the stream route");
        assert_eq!(missing_stream.status(), 404);
        for action in ["pause", "resume", "skip", "cancel"] {
            let response = client
                .post(format!("{base}/v1/mtplx/benchmarks/aime/nope/{action}"))
                .send()
                .await
                .expect("the action route");
            assert_eq!(response.status(), 404, "{action}");
        }

        let start = |body: Value| {
            let client = client.clone();
            let url = format!("{base}/v1/mtplx/benchmarks/aime/start");
            async move {
                client
                    .post(url)
                    .json(&body)
                    .send()
                    .await
                    .expect("the start route")
            }
        };
        let bad_year = start(json!({"year": 2025})).await;
        assert_eq!(bad_year.status(), 400);
        let bad_year: Value = bad_year.json().await.expect("JSON");
        assert_eq!(
            bad_year["error"]["message"],
            "only AIME 2026 is shipped (got year=2025)"
        );
        let bad_limit = start(json!({"question_limit": 0})).await;
        assert_eq!(bad_limit.status(), 400);
        let bad_limit: Value = bad_limit.json().await.expect("JSON");
        assert_eq!(
            bad_limit["error"]["message"],
            "question_limit must be between 1 and 30"
        );
        let isolation = start(json!({"question_process_isolation": "per_question"})).await;
        assert_eq!(isolation.status(), 400);
        let isolation: Value = isolation.json().await.expect("JSON");
        assert!(
            isolation["error"]["message"]
                .as_str()
                .is_some_and(|message| message.contains("process isolation is not implemented"))
        );
    }
}
