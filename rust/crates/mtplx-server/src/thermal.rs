//! Fan control: `GET /v1/mtplx/thermal/status`, `POST
//! /v1/mtplx/thermal/fan_mode`, the health report's `thermal` object, Smart
//! mode's request leases and the optional fan poll, the port of Python's
//! routes over the `mtplx-thermal` crate.
//!
//! `max` and `default` command the fans and prove the change, as Python's
//! `set_thermal_profile_verified("performance")` and
//! `restore_thermal_profile_verified()` do, after detaching the smart
//! controller so none of its writes lands after theirs. `smart` hands the
//! fans to the [`SmartFanController`]: every generation request holds a
//! lease from its arrival until its response body is sent, and the
//! controller boosts the fans while leases are held. `overdrive` needs the
//! Overdrive governor, which is not ported: it answers `verified: false`
//! without touching the fans.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, Method};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use mtplx_thermal::{
    ActivityProbe, Config, Profile, RestoreOptions, SmartFanController, SmartFanOptions, Thermal,
    VerifyOptions, py_float,
};
use serde_json::{Map, Value, json};
use tokio::sync::watch;

use crate::AppState;
use crate::backend::Backend;
use crate::http::{error_response, json_body};

/// What `overdrive` answers: Python's message when it has no governor.
pub const OVERDRIVE_UNAVAILABLE: &str = "Overdrive governor is unavailable.";

/// The routes whose requests hold a smart fan lease from their arrival
/// (Python's `_SMART_FAN_ARRIVAL_PATHS`).
const ARRIVAL_PATHS: [&str; 4] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
];

/// Python's `FOREGROUND_STALL_DEADLINE_DEFAULT_S`: how long the engine's
/// progress may stand still before held work stops counting as activity.
const STALL_DEADLINE_DEFAULT_S: f64 = 180.0;

/// How recently a request must have started or finished to count as
/// activity.
const RECENT_REQUEST_S: f64 = 30.0;

/// How often the optional fan poll reads the fans (Python's
/// `_thermal_poll_loop` interval).
pub const THERMAL_POLL_INTERVAL: Duration = Duration::from_secs(1);

/// The server's fan modes (Python's `FAN_MODE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanMode {
    /// Apple's automatic fan curve.
    Default,
    /// Request-scoped boosts by the smart fan controller.
    Smart,
    /// Every fan pinned at its maximum.
    Max,
    /// Max fans plus the power governor (not ported).
    Overdrive,
}

impl FanMode {
    /// The wire name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Smart => "smart",
            Self::Max => "max",
            Self::Overdrive => "overdrive",
        }
    }

    /// Python's `_normalize_server_fan_mode`: trimmed, lowercased, with its
    /// aliases. `None` where Python raises.
    #[must_use]
    pub fn normalize(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "" | "default" | "auto" | "apple" | "apple-default" | "system" => Some(Self::Default),
            "smart" | "request" | "request-scoped" => Some(Self::Smart),
            "max" | "maximum" | "performance" | "sustained-max" => Some(Self::Max),
            "overdrive" | "od" => Some(Self::Overdrive),
            _ => None,
        }
    }

    /// Whether the mode pins the fans at Max.
    const fn pins(self) -> bool {
        matches!(self, Self::Max | Self::Overdrive)
    }
}

/// What the launcher left in the environment about a Max it verified before
/// the server started (`MTPLX_MAX_*`), read once.
#[derive(Debug, Clone, Default)]
struct LaunchReceipt {
    verified: Option<Map<String, Value>>,
    actual_ramp_verified: bool,
    max_requested: bool,
    verified_at: Option<String>,
}

/// Python truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|raw| raw != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// `value[key]` by Python truthiness.
fn truthy_at(value: &Value, key: &str) -> bool {
    value.get(key).is_some_and(truthy)
}

/// Python's `_smart_fan_boost_active`: whether Smart mode has a verified
/// boost. A quiet lease at level 0 stays on Apple's curve and is no boost.
#[must_use]
pub fn smart_boost_active(mode: FanMode, smart: &Value) -> bool {
    if mode != FanMode::Smart {
        return false;
    }
    if truthy_at(smart, "commanded_max") {
        return true;
    }
    match smart.get("current_level") {
        Some(level) if !level.is_null() => {
            let active = smart.get("active").is_none_or(truthy);
            level.as_f64().is_some_and(|level| level > 0.0) && active
        }
        _ => truthy_at(smart, "active"),
    }
}

/// The mode and the smart lease fence, under one lock (Python's
/// `_fan_mode_lock`, `fan_mode` and `_smart_fan_fenced`).
#[derive(Debug, Clone, Copy)]
struct ModeState {
    mode: FanMode,
    smart_fenced: bool,
}

/// How far the engine has got: its stall watch and the last request.
struct Activity {
    backend: RwLock<Option<Arc<dyn Backend>>>,
    last_request: Mutex<Option<Instant>>,
    stall: Mutex<Option<(u64, Instant)>>,
    stall_deadline_s: f64,
}

impl Activity {
    fn new(stall_deadline_s: f64) -> Self {
        Self {
            backend: RwLock::new(None),
            last_request: Mutex::new(None),
            stall: Mutex::new(None),
            stall_deadline_s,
        }
    }

    fn touch(&self) {
        *self
            .last_request
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(Instant::now());
    }

    /// Python's `_smart_fan_activity_probe`: busy while the engine holds or
    /// queues work and its progress moved within the stall deadline, or
    /// while a request started or finished in the last 30 s. Work whose
    /// progress has stood still past the deadline reads as idle, so a
    /// wedged request cannot pin the fans forever.
    fn busy(&self) -> bool {
        let backend = self
            .backend
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(backend) = backend {
            let status = backend.status();
            if status.active_requests + status.queued_requests > 0 {
                let heartbeat = status.scheduler.prefill_chunks
                    + status.scheduler.decode_rounds
                    + status.scheduler.admitted;
                return !self.stalled(heartbeat);
            }
            *self.stall.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
        self.last_request
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some_and(|at| at.elapsed().as_secs_f64() < RECENT_REQUEST_S)
    }

    /// Whether `heartbeat` has stood still for the stall deadline (never,
    /// with a deadline of 0).
    fn stalled(&self, heartbeat: u64) -> bool {
        if self.stall_deadline_s <= 0.0 {
            return false;
        }
        let now = Instant::now();
        let mut stall = self.stall.lock().unwrap_or_else(PoisonError::into_inner);
        match *stall {
            Some((value, since)) if value == heartbeat => {
                now.duration_since(since).as_secs_f64() >= self.stall_deadline_s
            }
            _ => {
                *stall = Some((heartbeat, now));
                false
            }
        }
    }
}

/// A smart fan lease, ended when dropped (Python's
/// `_end_smart_fan_request`).
pub(crate) struct SmartLease {
    fans: Arc<Fans>,
    id: String,
}

impl Drop for SmartLease {
    fn drop(&mut self) {
        self.fans.smart.end_request(&self.id, false);
    }
}

/// One generation request from its arrival until its response body is
/// done: its start and its end count as recent activity (Python's
/// `last_request_started_at` and `last_request_at`), and it holds its smart
/// lease, if it took one, until then.
struct Arrival {
    activity: Arc<Activity>,
    _lease: Option<SmartLease>,
}

impl Drop for Arrival {
    fn drop(&mut self) {
        self.activity.touch();
    }
}

/// A fresh lease id: `prefix-` and 32 hex digits, as Python's uuid4 hex.
fn lease_id(prefix: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    let count = NEXT.fetch_add(1, Ordering::Relaxed);
    format!(
        "{prefix}-{:016x}{count:016x}",
        u64::from(nanos) ^ u64::from(std::process::id()) << 32
    )
}

/// The fan state the routes share: the thermal controller, the smart
/// controller, the current mode and lease fence, the lock one mode change
/// holds from its first command to its last check, and the latest fan poll.
pub struct Fans {
    thermal: Arc<Thermal>,
    smart: SmartFanController,
    state: Mutex<ModeState>,
    transition: Mutex<()>,
    launch: LaunchReceipt,
    activity: Arc<Activity>,
    samples: watch::Sender<Option<Value>>,
}

impl Fans {
    /// Fans read through `lookup`, the environment: the thermal config, the
    /// starting mode (`MTPLX_FAN_MODE`, else `default`), the launcher's Max
    /// receipt and the stall deadline (`MTPLX_FOREGROUND_STALL_DEADLINE_S`).
    #[must_use]
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let mode = lookup("MTPLX_FAN_MODE")
            .and_then(|raw| FanMode::normalize(&raw))
            .unwrap_or(FanMode::Default);
        let verified = lookup("MTPLX_MAX_VERIFIED_JSON")
            .filter(|raw| !raw.is_empty())
            .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
            .and_then(|value| match value {
                Value::Object(map) => Some(map),
                _ => None,
            });
        let launch = LaunchReceipt {
            verified,
            actual_ramp_verified: lookup("MTPLX_MAX_ACTUAL_RAMP_VERIFIED").as_deref() == Some("1"),
            max_requested: lookup("MTPLX_MAX_REQUESTED").as_deref() == Some("1"),
            verified_at: lookup("MTPLX_MAX_VERIFIED_AT"),
        };
        let stall_deadline_s = lookup("MTPLX_FOREGROUND_STALL_DEADLINE_S")
            .filter(|raw| !raw.trim().is_empty())
            .and_then(|raw| py_float(&raw))
            .map_or(STALL_DEADLINE_DEFAULT_S, |seconds| seconds.max(0.0));
        let thermal = Arc::new(Thermal::new(Config::from_lookup(&lookup)));
        let activity = Arc::new(Activity::new(stall_deadline_s));
        let probe_activity = Arc::clone(&activity);
        let probe: ActivityProbe = Arc::new(move || probe_activity.busy());
        let smart = SmartFanController::new(
            Arc::clone(&thermal),
            SmartFanOptions {
                log: Some(Arc::new(|line: &str| tracing::info!("{line}"))),
                activity_probe: Some(probe),
                ..SmartFanOptions::default()
            },
        );
        Self {
            thermal,
            smart,
            state: Mutex::new(ModeState {
                mode,
                smart_fenced: false,
            }),
            transition: Mutex::new(()),
            launch,
            activity,
            samples: watch::Sender::new(None),
        }
    }

    /// Fans read from the process environment.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// Let the smart controller's activity probe read `backend`'s progress.
    pub(crate) fn watch_backend(&self, backend: Arc<dyn Backend>) {
        *self
            .activity
            .backend
            .write()
            .unwrap_or_else(PoisonError::into_inner) = Some(backend);
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ModeState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The current fan mode.
    #[must_use]
    pub fn mode(&self) -> FanMode {
        self.lock_state().mode
    }

    /// Python's `_smart_fan_status`: the controller's status.
    #[must_use]
    pub fn smart_status(&self) -> Value {
        self.smart.status()
    }

    /// Whether the fans are boosted: pinned by the mode, or by a verified
    /// smart boost (the health report's `fan_boost_active`).
    #[must_use]
    pub fn boost_active(&self) -> bool {
        let mode = self.mode();
        mode.pins() || smart_boost_active(mode, &self.smart_status())
    }

    /// Python's `_begin_smart_fan_request`: a lease when the mode is smart
    /// and no mode change has fenced new leases off.
    pub(crate) fn begin_lease(self: &Arc<Self>, id: String) -> Option<SmartLease> {
        let state = self.lock_state();
        if state.smart_fenced || state.mode != FanMode::Smart {
            return None;
        }
        self.smart.begin_request(&id);
        Some(SmartLease {
            fans: Arc::clone(self),
            id,
        })
    }

    /// Stop the smart controller's worker (at server shutdown; the max
    /// lifecycle's exit cleanup gives boosted fans back).
    pub fn shutdown_smart(&self) {
        self.smart.shutdown();
    }

    /// The latest fan poll, `{"thermal": summary, "when_s": seconds}`, or
    /// `None` before the first.
    #[must_use]
    pub fn last_sample(&self) -> Option<Value> {
        self.samples.borrow().clone()
    }

    /// Wake on each new fan poll.
    #[must_use]
    pub fn subscribe_samples(&self) -> watch::Receiver<Option<Value>> {
        self.samples.subscribe()
    }

    /// Record one fan poll (Python's `dashboard.last_thermal`).
    pub(crate) fn record_sample(&self, summary: &Value) {
        let when_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |elapsed| elapsed.as_secs_f64());
        self.samples
            .send_replace(Some(json!({"thermal": summary, "when_s": when_s})));
    }

    /// The health report's `thermal` object (`_thermal_health_payload`).
    #[must_use]
    pub fn health_payload(&self) -> Value {
        let mode = self.mode();
        let smart = self.smart_status();
        let verified = self.launch.verified.as_ref();
        let fan_summary = verified
            .and_then(|map| map.get("after"))
            .filter(|after| after.is_object())
            .cloned()
            .unwrap_or(Value::Null);
        json!({
            "max_requested": mode.pins()
                || smart_boost_active(mode, &smart)
                || self.launch.max_requested,
            "max_verified": mode.pins()
                && verified.is_none_or(|map| map.get("ok").is_none_or(truthy)),
            "actual_ramp_verified": self.launch.actual_ramp_verified,
            "smart": smart,
            "fan_summary": fan_summary,
            "verified_at": self.launch.verified_at,
            "verified": verified,
        })
    }

    /// The status route's answer.
    fn status_body(&self) -> Value {
        let detection = self.thermal.detect();
        let status = self.thermal.thermal_status();
        let summary = self.thermal.fan_summary();
        let ok = truthy_at(&status, "ok") || truthy_at(&detection, "available");
        json!({
            "ok": ok,
            "detection": detection,
            "current_mode": self.mode().as_str(),
            "smart": self.smart_status(),
            "thermal_status": status,
            "fan_summary": summary,
        })
    }

    /// Fence off new smart leases (or open the fence again).
    fn fence(&self, fenced: bool) {
        self.lock_state().smart_fenced = fenced;
    }

    /// Publish `mode` and set the fence, in one step.
    fn publish(&self, mode: Option<FanMode>, fenced: bool) {
        let mut state = self.lock_state();
        if let Some(mode) = mode {
            state.mode = mode;
        }
        state.smart_fenced = fenced;
    }

    /// Detach the smart controller before a mode takes the fans; when an
    /// in-flight write would not drain, restore in the background and
    /// answer Python's refusal instead of a contradicting write.
    fn detach_smart(&self, profile: &str, mode: FanMode) -> Option<Value> {
        if self.smart.detach() {
            return None;
        }
        let _ = self.smart.restore_now(false);
        Some(json!({
            "ok": false,
            "profile": profile,
            "message": format!(
                "timed out draining in-flight smart fan hardware operation; refusing to \
                 switch to {} fan mode",
                mode.as_str()
            ),
        }))
    }

    /// `max`: detach the smart controller, then pin the fans and verify.
    fn change_to_max(&self, request: &FanModeRequest) -> Value {
        // The fence closes before the detach and opens only once the mode is
        // published, so no new lease can start a boost in between.
        self.fence(true);
        let result = self
            .detach_smart("performance", request.mode)
            .unwrap_or_else(|| {
                let mut options = VerifyOptions {
                    require_actual_ramp: request.require_actual_ramp,
                    ..VerifyOptions::default()
                };
                if let Some(timeout) = request.timeout_s {
                    options.actual_ramp_timeout = Duration::from_secs_f64(timeout);
                }
                self.thermal
                    .set_thermal_profile_verified(Profile::Performance, &options, None)
            });
        let ok = truthy_at(&result, "ok");
        self.publish(ok.then_some(request.mode), false);
        result
    }

    /// `smart`: from a pinned mode, give the fans back to Apple's curve
    /// first; otherwise hand them to the controller, restoring any boost it
    /// still holds.
    fn change_to_smart(&self, previous: FanMode) -> Value {
        if previous.pins() {
            self.fence(true);
            let restore = self
                .thermal
                .restore_thermal_profile_verified(&RestoreOptions::default(), None);
            if truthy_at(&restore, "ok") {
                self.publish(Some(FanMode::Smart), false);
                return json!({
                    "ok": true,
                    "profile": "smart",
                    "message": "smart fan mode enabled",
                    "restore": restore,
                    "smart": self.smart_status(),
                });
            }
            self.fence(false);
            let message = restore
                .get("message")
                .filter(|message| truthy(message))
                .map_or_else(
                    || "failed to restore fans to auto before enabling smart mode".to_owned(),
                    |message| {
                        message
                            .as_str()
                            .map_or_else(|| message.to_string(), str::to_owned)
                    },
                );
            return json!({
                "ok": false,
                "profile": "smart",
                "message": message,
                "restore": restore,
            });
        }
        self.publish(Some(FanMode::Smart), false);
        let smart = self.smart.restore_now(false);
        json!({
            "ok": true,
            "profile": "smart",
            "message": "smart fan mode enabled",
            "smart": smart,
        })
    }

    /// `default`: detach the smart controller, then restore and verify.
    fn change_to_default(&self) -> Value {
        self.fence(true);
        let result = self
            .detach_smart("silent", FanMode::Default)
            .unwrap_or_else(|| {
                self.thermal
                    .restore_thermal_profile_verified(&RestoreOptions::default(), None)
            });
        let ok = truthy_at(&result, "ok");
        self.publish(ok.then_some(FanMode::Default), false);
        result
    }

    /// One mode change, Python's route body with no Overdrive governor.
    fn change(&self, request: &FanModeRequest) -> Value {
        let _transition = self
            .transition
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let previous = self.mode();
        let result = match request.mode {
            FanMode::Max => self.change_to_max(request),
            FanMode::Smart => self.change_to_smart(previous),
            FanMode::Default => self.change_to_default(),
            FanMode::Overdrive => json!({
                "ok": false,
                "profile": previous.as_str(),
                "overdrive_mode": "off",
                "overdrive_started": false,
                "message": OVERDRIVE_UNAVAILABLE,
            }),
        };
        let ok = truthy_at(&result, "ok");
        json!({
            "verified": ok,
            "current_mode": if ok { Value::from(request.mode.as_str()) } else { Value::Null },
            "result": result,
            "smart": self.smart_status(),
            "fan_summary": self.thermal.fan_summary(),
        })
    }
}

/// A checked `FanModeRequest` body.
#[derive(Debug, Clone, PartialEq)]
struct FanModeRequest {
    mode: FanMode,
    require_actual_ramp: bool,
    timeout_s: Option<f64>,
}

/// Pydantic's lax boolean.
fn lax_bool(value: &Value) -> Result<bool, &'static str> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::Number(number) => match number.as_f64() {
            Some(raw) if raw.abs() < f64::EPSILON => Ok(false),
            Some(raw) if (raw - 1.0).abs() < f64::EPSILON => Ok(true),
            _ => Err("Input should be a valid boolean, unable to interpret input"),
        },
        Value::String(text) => match text.to_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(true),
            _ => Err("Input should be a valid boolean, unable to interpret input"),
        },
        _ => Err("Input should be a valid boolean"),
    }
}

/// Pydantic's lax float within `0..=120`.
fn timeout_seconds(value: &Value) -> Result<Option<f64>, &'static str> {
    let seconds = match value {
        Value::Null => return Ok(None),
        Value::Number(number) => number.as_f64().ok_or("Input should be a valid number")?,
        Value::String(text) => text
            .trim()
            .parse::<f64>()
            .map_err(|_| "Input should be a valid number, unable to parse string as a number")?,
        _ => return Err("Input should be a valid number"),
    };
    if seconds.is_nan() || seconds < 0.0 {
        return Err("Input should be greater than or equal to 0");
    }
    if seconds > 120.0 {
        return Err("Input should be less than or equal to 120");
    }
    Ok(Some(seconds))
}

/// Check the body as Python's `FanModeRequest` model does, first problem
/// first.
fn parse_request(body: &[u8]) -> Result<FanModeRequest, ApiError> {
    let body = json_body(body)?;
    let field = |name: &str| body.get(name).cloned();
    let mode = match field("mode") {
        None => {
            return Err(ApiError::validation(
                "Field required",
                Some("body.mode".into()),
            ));
        }
        Some(Value::String(text)) => match text.as_str() {
            "default" | "auto" => FanMode::Default,
            "smart" => FanMode::Smart,
            "max" => FanMode::Max,
            "overdrive" => FanMode::Overdrive,
            _ => {
                return Err(ApiError::validation(
                    "String should match pattern '^(default|smart|max|overdrive|auto)$'",
                    Some("body.mode".into()),
                ));
            }
        },
        Some(_) => {
            return Err(ApiError::validation(
                "Input should be a valid string",
                Some("body.mode".into()),
            ));
        }
    };
    let require_actual_ramp = match field("require_actual_ramp") {
        None => false,
        Some(value) => lax_bool(&value).map_err(|message| {
            ApiError::validation(message, Some("body.require_actual_ramp".into()))
        })?,
    };
    let timeout_s = match field("timeout_s") {
        None => None,
        Some(value) => timeout_seconds(&value)
            .map_err(|message| ApiError::validation(message, Some("body.timeout_s".into())))?,
    };
    Ok(FanModeRequest {
        mode,
        require_actual_ramp,
        timeout_s,
    })
}

/// A panic in a blocking fan call, as Python's `except` branches word it.
fn panic_text(error: &tokio::task::JoinError) -> String {
    format!("RuntimeError: {error}")
}

/// `GET /v1/mtplx/thermal/status`.
pub(crate) async fn status(State(state): State<Arc<AppState>>) -> Json<Value> {
    let fans = state.fans();
    match tokio::task::spawn_blocking(move || fans.status_body()).await {
        Ok(body) => Json(body),
        Err(error) => Json(json!({
            "ok": false,
            "detection": null,
            "current_mode": null,
            "fan_summary": null,
            "error": panic_text(&error),
        })),
    }
}

/// `POST /v1/mtplx/thermal/fan_mode`.
pub(crate) async fn fan_mode(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    let request = match parse_request(&body) {
        Ok(request) => request,
        Err(error) => return error_response(&error),
    };
    let fans = state.fans();
    let summary_fans = Arc::clone(&fans);
    match tokio::task::spawn_blocking(move || fans.change(&request)).await {
        Ok(body) => Json(body).into_response(),
        Err(error) => {
            let summary = tokio::task::spawn_blocking(move || summary_fans.thermal.fan_summary())
                .await
                .unwrap_or(Value::Null);
            Json(json!({
                "verified": false,
                "current_mode": null,
                "error": panic_text(&error),
                "fan_summary": summary,
            }))
            .into_response()
        }
    }
}

/// Whether a request is a generation request: a POST to one of the
/// generation routes.
fn generation_request(method: &Method, path: &str) -> bool {
    method == Method::POST && ARRIVAL_PATHS.contains(&path)
}

/// Whether a request calls itself background work, which takes no smart
/// lease: `x-openwebui-task`, or an `x-mtplx-request-kind` of `title` or
/// `background`.
fn background_request(headers: &HeaderMap) -> bool {
    headers.iter().any(|(name, value)| {
        name == "x-openwebui-task"
            || (name == "x-mtplx-request-kind"
                && matches!(
                    value
                        .as_bytes()
                        .trim_ascii()
                        .to_ascii_lowercase()
                        .as_slice(),
                    b"title" | b"background"
                ))
    })
}

/// A response body stream that holds its request's [`Arrival`] until it is
/// dropped, which is once the body has been sent or the client went away.
struct Held<S> {
    inner: S,
    _arrival: Arrival,
}

impl<S: tokio_stream::Stream + Unpin> tokio_stream::Stream for Held<S> {
    type Item = S::Item;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::pin::Pin::new(&mut self.inner).poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

/// Python's `_SmartFanArrivalMiddleware`: lease the fans the moment a
/// generation request arrives (before its body is read, its prompt encoded
/// or it waits for a lane, the prefill lead-in users hear on quiet fans)
/// and release the lease once the response, stream included, has been
/// sent. Taking the lease does not block.
pub(crate) async fn smart_fan_arrival(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Response {
    hold_arrival(state.fans(), request, next).await
}

/// [`smart_fan_arrival`] over `fans`.
async fn hold_arrival(fans: Arc<Fans>, request: Request, next: Next) -> Response {
    if !generation_request(request.method(), request.uri().path()) {
        return next.run(request).await;
    }
    fans.activity.touch();
    let lease = if background_request(request.headers()) {
        None
    } else {
        fans.begin_lease(lease_id("http-arrival"))
    };
    let arrival = Arrival {
        activity: Arc::clone(&fans.activity),
        _lease: lease,
    };
    let response = next.run(request).await;
    let (parts, body) = response.into_parts();
    let stream = Held {
        inner: body.into_data_stream(),
        _arrival: arrival,
    };
    Response::from_parts(parts, Body::from_stream(stream))
}

/// Python's `_thermal_poll_loop` (`--enable-thermal-poll`): read the fans,
/// publish the reading to the snapshot and the metrics stream, wait a
/// second, again.
pub async fn poll_fans(state: Arc<AppState>) {
    loop {
        let fans = state.fans();
        let reader = Arc::clone(&fans);
        let summary = tokio::task::spawn_blocking(move || reader.thermal.fan_summary())
            .await
            .unwrap_or_else(|_| json!({"ok": false, "fans": [], "error": "fan_summary_failed"}));
        fans.record_sample(&summary);
        tokio::time::sleep(THERMAL_POLL_INTERVAL).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_normalize_as_python() {
        for (raw, mode) in [
            ("", Some(FanMode::Default)),
            (" Auto ", Some(FanMode::Default)),
            ("apple-default", Some(FanMode::Default)),
            ("request-scoped", Some(FanMode::Smart)),
            ("PERFORMANCE", Some(FanMode::Max)),
            ("od", Some(FanMode::Overdrive)),
            ("turbo", None),
        ] {
            assert_eq!(FanMode::normalize(raw), mode, "{raw:?}");
        }
    }

    #[test]
    fn requests_validate_as_pydantic() {
        let parse = |text: &str| parse_request(text.as_bytes());
        assert_eq!(
            parse(r#"{"mode":"auto","require_actual_ramp":"yes","timeout_s":"7.5"}"#)
                .expect("a valid body"),
            FanModeRequest {
                mode: FanMode::Default,
                require_actual_ramp: true,
                timeout_s: Some(7.5),
            }
        );
        let message = |text: &str| {
            let error = parse(text).expect_err("an invalid body");
            (
                error.message.clone(),
                error.param.clone().unwrap_or_default(),
            )
        };
        assert_eq!(message("{}"), ("Field required".into(), "body.mode".into()));
        assert_eq!(
            message(r#"{"mode":3}"#),
            ("Input should be a valid string".into(), "body.mode".into())
        );
        assert_eq!(
            message(r#"{"mode":"max","require_actual_ramp":"maybe"}"#).1,
            "body.require_actual_ramp"
        );
        assert_eq!(
            message(r#"{"mode":"max","timeout_s":121}"#),
            (
                "Input should be less than or equal to 120".into(),
                "body.timeout_s".into()
            )
        );
        assert_eq!(
            message(r#"{"mode":"max","timeout_s":-1}"#).0,
            "Input should be greater than or equal to 0"
        );
    }

    #[test]
    fn health_reports_the_launch_receipt() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |key: &str| {
                pairs
                    .iter()
                    .find(|(name, _)| *name == key)
                    .map(|(_, value)| (*value).to_owned())
            }
        };
        let idle = Fans::from_lookup(env(&[("HOME", "/nonexistent"), ("PATH", "")]));
        assert_eq!(
            idle.health_payload(),
            json!({
                "max_requested": false,
                "max_verified": false,
                "actual_ramp_verified": false,
                "smart": idle.smart_status(),
                "fan_summary": null,
                "verified_at": null,
                "verified": null,
            })
        );
        let pinned = Fans::from_lookup(env(&[
            ("HOME", "/nonexistent"),
            ("PATH", ""),
            ("MTPLX_FAN_MODE", "max"),
            (
                "MTPLX_MAX_VERIFIED_JSON",
                r#"{"ok":true,"after":{"ok":true,"fans":[]}}"#,
            ),
            ("MTPLX_MAX_ACTUAL_RAMP_VERIFIED", "1"),
            ("MTPLX_MAX_VERIFIED_AT", "2026-12-13T00:00:00Z"),
        ]));
        let health = pinned.health_payload();
        assert_eq!(health["max_requested"], true);
        assert_eq!(health["max_verified"], true);
        assert_eq!(health["actual_ramp_verified"], true);
        assert_eq!(health["fan_summary"], json!({"ok": true, "fans": []}));
        assert_eq!(health["verified_at"], "2026-12-13T00:00:00Z");
    }

    fn sandbox() -> Fans {
        Fans::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            "MTPLX_DESKTOP_MAC" => Some("0".to_owned()),
            _ => None,
        })
    }

    fn request(mode: FanMode) -> FanModeRequest {
        FanModeRequest {
            mode,
            require_actual_ramp: false,
            timeout_s: None,
        }
    }

    #[test]
    fn overdrive_leaves_the_fans_alone() {
        let fans = sandbox();
        let answer = fans.change(&request(FanMode::Overdrive));
        assert_eq!(answer["verified"], false);
        assert_eq!(answer["current_mode"], Value::Null);
        assert_eq!(answer["result"]["message"], OVERDRIVE_UNAVAILABLE);
        assert_eq!(fans.mode(), FanMode::Default);
    }

    #[test]
    fn smart_takes_leases_only_while_it_is_the_mode() {
        let fans = Arc::new(sandbox());
        assert!(fans.begin_lease("r0".into()).is_none(), "default mode");
        let answer = fans.change(&request(FanMode::Smart));
        assert_eq!(answer["verified"], true);
        assert_eq!(answer["current_mode"], "smart");
        assert_eq!(answer["result"]["message"], "smart fan mode enabled");
        assert_eq!(answer["smart"]["profile_kind"], "laptop");
        let lease = fans.begin_lease("r1".into()).expect("a smart lease");
        assert_eq!(fans.smart_status()["active_requests"], json!(["r1"]));
        drop(lease);
        assert_eq!(fans.smart_status()["active_count"], 0);
        fans.fence(true);
        assert!(fans.begin_lease("r2".into()).is_none(), "fenced");
        fans.fence(false);
        // Leaving smart detaches the controller; with live control
        // forbidden the restore is refused and the mode stays smart.
        let answer = fans.change(&request(FanMode::Default));
        assert_eq!(answer["verified"], false);
        assert_eq!(fans.mode(), FanMode::Smart);
        assert!(!fans.lock_state().smart_fenced, "the fence opens again");
        fans.shutdown_smart();
    }

    #[test]
    fn a_boost_counts_only_in_smart_mode_and_above_level_zero() {
        let boosted = json!({"active": true, "current_level": 2, "commanded_max": false});
        assert!(smart_boost_active(FanMode::Smart, &boosted));
        assert!(!smart_boost_active(FanMode::Default, &boosted));
        let quiet = json!({"active": true, "current_level": 0, "commanded_max": false});
        assert!(!smart_boost_active(FanMode::Smart, &quiet));
        let max = json!({"active": false, "current_level": 0, "commanded_max": true});
        assert!(smart_boost_active(FanMode::Smart, &max));
        assert!(smart_boost_active(FanMode::Smart, &json!({"active": true})));
    }

    #[test]
    fn arrival_leases_skip_other_routes_and_background_jobs() {
        assert!(generation_request(&Method::POST, "/v1/messages"));
        assert!(!generation_request(&Method::GET, "/v1/messages"));
        assert!(!generation_request(&Method::POST, "/v1/embeddings"));
        let mut headers = HeaderMap::new();
        assert!(!background_request(&headers));
        headers.insert("x-mtplx-request-kind", " Title ".parse().expect("a header"));
        assert!(background_request(&headers));
        headers.insert("x-mtplx-request-kind", "chat".parse().expect("a header"));
        assert!(!background_request(&headers));
        headers.insert("x-openwebui-task", "".parse().expect("a header"));
        assert!(background_request(&headers));
    }

    #[tokio::test]
    async fn a_lease_lasts_until_the_response_body_is_sent() {
        type Chunks = tokio::sync::mpsc::Receiver<Result<&'static str, std::io::Error>>;
        let fans = Arc::new(sandbox());
        fans.change(&request(FanMode::Smart));
        let (chunks, receiver) = tokio::sync::mpsc::channel(1);
        let receiver: Arc<Mutex<Option<Chunks>>> = Arc::new(Mutex::new(Some(receiver)));
        let layer_fans = Arc::clone(&fans);
        let app = axum::Router::new()
            .route(
                "/v1/messages",
                axum::routing::post(move || {
                    let receiver = receiver.lock().expect("the receiver").take();
                    async move {
                        Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(
                            receiver.expect("one request"),
                        ))
                    }
                }),
            )
            .layer(axum::middleware::from_fn(move |request, next| {
                hold_arrival(Arc::clone(&layer_fans), request, next)
            }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a port");
        let address = listener.local_addr().expect("an address");
        tokio::spawn(async move { axum::serve(listener, app).await });
        let active = || fans.smart_status()["active_count"].clone();

        let mut response = reqwest::Client::new()
            .post(format!("http://{address}/v1/messages"))
            .send()
            .await
            .expect("the response head");
        assert_eq!(active(), 1, "leased from the arrival");
        chunks.send(Ok("hello")).await.expect("a chunk");
        let chunk = response.chunk().await.expect("a chunk");
        assert_eq!(chunk.as_deref(), Some(&b"hello"[..]));
        assert_eq!(active(), 1, "still leased while the body streams");
        drop(chunks);
        assert_eq!(response.chunk().await.expect("the end"), None);
        let deadline = Instant::now() + Duration::from_secs(5);
        while active() != 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(active(), 0, "released once the body was sent");
        assert!(fans.activity.busy(), "the request counts as recent");
        tokio::task::spawn_blocking(move || fans.shutdown_smart())
            .await
            .expect("the worker stops");
    }

    #[test]
    fn stalled_work_stops_counting_as_activity() {
        let activity = Activity::new(0.05);
        assert!(!activity.stalled(7));
        assert!(!activity.stalled(7), "inside the deadline");
        std::thread::sleep(Duration::from_millis(80));
        assert!(activity.stalled(7));
        assert!(!activity.stalled(8), "progress resets the watch");
        assert!(
            !Activity::new(0.0).stalled(1),
            "a deadline of 0 never stalls"
        );
        assert!(!activity.busy(), "no backend and no request yet");
        activity.touch();
        assert!(activity.busy(), "a request just arrived");
    }
}
