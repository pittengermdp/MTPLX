//! Fan control: `GET /v1/mtplx/thermal/status`, `POST
//! /v1/mtplx/thermal/fan_mode` and the health report's `thermal` object, the
//! port of Python's routes over the `mtplx-thermal` crate.
//!
//! `max` and `default` command the fans and prove the change, as Python's
//! `set_thermal_profile_verified("performance")` and
//! `restore_thermal_profile_verified()` do. Python's `smart` mode needs its
//! `SmartFanController` and `overdrive` its Overdrive governor; neither is
//! ported, so both answer `verified: false` without touching the fans.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use mtplx_thermal::{Config, Profile, RestoreOptions, Thermal, VerifyOptions};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::http::{error_response, json_body};

/// What `smart` answers until the smart fan controller is ported.
pub const SMART_NOT_PORTED: &str = "Smart fan mode is not served by the MTPLX Rust server yet \
     (its SmartFanController is not ported); use max or default, or the Python server.";

/// What `overdrive` answers: Python's message when it has no governor.
pub const OVERDRIVE_UNAVAILABLE: &str = "Overdrive governor is unavailable.";

/// The server's fan modes (Python's `FAN_MODE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanMode {
    /// Apple's automatic fan curve.
    Default,
    /// Request-scoped boosts (not ported).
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

/// The fan state the routes share: the thermal controller, the current mode,
/// and the lock one mode change holds from its first command to its last
/// check.
pub struct Fans {
    thermal: Thermal,
    mode: Mutex<FanMode>,
    transition: Mutex<()>,
    launch: LaunchReceipt,
}

impl Fans {
    /// Fans read through `lookup`, the environment: the thermal config, the
    /// starting mode (`MTPLX_FAN_MODE`, else `default`) and the launcher's
    /// Max receipt.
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
        Self {
            thermal: Thermal::new(Config::from_lookup(&lookup)),
            mode: Mutex::new(mode),
            transition: Mutex::new(()),
            launch,
        }
    }

    /// Fans read from the process environment.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    /// The current fan mode.
    #[must_use]
    pub fn mode(&self) -> FanMode {
        *self.mode.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_mode(&self, mode: FanMode) {
        *self.mode.lock().unwrap_or_else(PoisonError::into_inner) = mode;
    }

    /// Python's `_smart_fan_status` with no controller.
    fn smart_status() -> Value {
        json!({"active": false, "active_count": 0, "commanded_max": false})
    }

    /// The health report's `thermal` object (`_thermal_health_payload`).
    #[must_use]
    pub fn health_payload(&self) -> Value {
        let mode = self.mode();
        let pinned = matches!(mode, FanMode::Max | FanMode::Overdrive);
        let verified = self.launch.verified.as_ref();
        let fan_summary = verified
            .and_then(|map| map.get("after"))
            .filter(|after| after.is_object())
            .cloned()
            .unwrap_or(Value::Null);
        json!({
            "max_requested": pinned || self.launch.max_requested,
            "max_verified": pinned
                && verified.is_none_or(|map| map.get("ok").is_none_or(truthy)),
            "actual_ramp_verified": self.launch.actual_ramp_verified,
            "smart": Self::smart_status(),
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
        let ok =
            status.get("ok").is_some_and(truthy) || detection.get("available").is_some_and(truthy);
        json!({
            "ok": ok,
            "detection": detection,
            "current_mode": self.mode().as_str(),
            "smart": Self::smart_status(),
            "thermal_status": status,
            "fan_summary": summary,
        })
    }

    /// One mode change, Python's route body with no smart controller and no
    /// Overdrive governor.
    fn change(&self, request: &FanModeRequest) -> Value {
        let _transition = self
            .transition
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let previous = self.mode();
        let result = match request.mode {
            FanMode::Max => {
                let mut options = VerifyOptions {
                    require_actual_ramp: request.require_actual_ramp,
                    ..VerifyOptions::default()
                };
                if let Some(timeout) = request.timeout_s {
                    options.actual_ramp_timeout = Duration::from_secs_f64(timeout);
                }
                self.thermal
                    .set_thermal_profile_verified(Profile::Performance, &options, None)
            }
            FanMode::Default => self
                .thermal
                .restore_thermal_profile_verified(&RestoreOptions::default(), None),
            FanMode::Overdrive => json!({
                "ok": false,
                "profile": previous.as_str(),
                "overdrive_mode": "off",
                "overdrive_started": false,
                "message": OVERDRIVE_UNAVAILABLE,
            }),
            FanMode::Smart => json!({
                "ok": false,
                "profile": "smart",
                "message": SMART_NOT_PORTED,
            }),
        };
        let ok = result.get("ok").is_some_and(truthy);
        if ok {
            self.set_mode(request.mode);
        }
        json!({
            "verified": ok,
            "current_mode": if ok { Value::from(request.mode.as_str()) } else { Value::Null },
            "result": result,
            "smart": Self::smart_status(),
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
                "smart": {"active": false, "active_count": 0, "commanded_max": false},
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

    #[test]
    fn smart_and_overdrive_leave_the_fans_alone() {
        let fans = Fans::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        });
        for mode in [FanMode::Smart, FanMode::Overdrive] {
            let answer = fans.change(&FanModeRequest {
                mode,
                require_actual_ramp: false,
                timeout_s: None,
            });
            assert_eq!(answer["verified"], false);
            assert_eq!(answer["current_mode"], Value::Null);
            assert_eq!(answer["result"]["ok"], false);
            assert_eq!(fans.mode(), FanMode::Default);
        }
    }
}
