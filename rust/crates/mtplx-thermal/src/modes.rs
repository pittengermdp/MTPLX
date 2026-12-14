//! The server's fan modes and the switch between them: Python's
//! `_normalize_server_fan_mode`, the body of `POST
//! /v1/mtplx/thermal/fan_mode`, and the fence that keeps new smart fan
//! leases out while a switch is under way (`_smart_fan_fenced`).
//!
//! `max` and `default` detach the smart controller before they command the
//! fans, so none of its writes lands after theirs, and refuse the switch
//! when an in-flight write will not drain. `smart` from a pinned mode gives
//! the fans back to Apple's curve, verified, before the controller takes
//! them. `overdrive` needs the Overdrive governor, which is not ported: it
//! answers [`OVERDRIVE_UNAVAILABLE`] without touching the fans.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::{Value, json};

use crate::smart::SmartFanController;
use crate::{Profile, RestoreOptions, Thermal, VerifyOptions, py_str, py_truthy};

/// What `overdrive` answers: Python's message when it has no governor.
pub const OVERDRIVE_UNAVAILABLE: &str = "Overdrive governor is unavailable.";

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
    #[must_use]
    pub const fn pins(self) -> bool {
        matches!(self, Self::Max | Self::Overdrive)
    }
}

/// One requested switch: the route's checked body.
#[derive(Debug, Clone, PartialEq)]
pub struct FanModeChange {
    /// The mode to switch to.
    pub mode: FanMode,
    /// For `max`: also prove the fans' actual speed rose.
    pub require_actual_ramp: bool,
    /// For `max`: how long to wait for that rise, in seconds.
    pub timeout_s: Option<f64>,
}

/// Python's `_smart_fan_boost_active`: whether Smart mode has a verified
/// boost. A quiet lease at level 0 stays on Apple's curve and is no boost.
#[must_use]
pub fn smart_boost_active(mode: FanMode, smart: &Value) -> bool {
    if mode != FanMode::Smart {
        return false;
    }
    if smart.get("commanded_max").is_some_and(py_truthy) {
        return true;
    }
    match smart.get("current_level") {
        Some(level) if !level.is_null() => {
            let active = smart.get("active").is_none_or(py_truthy);
            level.as_f64().is_some_and(|level| level.trunc() > 0.0) && active
        }
        _ => smart.get("active").is_some_and(py_truthy),
    }
}

/// The mode and the smart lease fence, under one lock (Python's
/// `_fan_mode_lock`, `fan_mode` and `_smart_fan_fenced`).
#[derive(Debug, Clone, Copy)]
struct ModeState {
    mode: FanMode,
    smart_fenced: bool,
}

/// A smart fan lease, ended when dropped (Python's
/// `_end_smart_fan_request`).
pub struct SmartLease {
    modes: Arc<FanModes>,
    id: String,
}

impl SmartLease {
    /// The lease id.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }
}

impl Drop for SmartLease {
    fn drop(&mut self) {
        self.modes.smart.end_request(&self.id, false);
    }
}

/// The fan mode, the smart controller that serves Smart mode, and the lock
/// one switch holds from its first command to its last check.
pub struct FanModes {
    thermal: Arc<Thermal>,
    smart: SmartFanController,
    state: Mutex<ModeState>,
    transition: Mutex<()>,
}

impl FanModes {
    /// Fans in `mode`, with `smart` to serve Smart mode.
    #[must_use]
    pub fn new(thermal: Arc<Thermal>, smart: SmartFanController, mode: FanMode) -> Self {
        Self {
            thermal,
            smart,
            state: Mutex::new(ModeState {
                mode,
                smart_fenced: false,
            }),
            transition: Mutex::new(()),
        }
    }

    /// The thermal controller the switches command.
    #[must_use]
    pub const fn thermal(&self) -> &Arc<Thermal> {
        &self.thermal
    }

    /// The smart fan controller.
    #[must_use]
    pub const fn smart(&self) -> &SmartFanController {
        &self.smart
    }

    fn lock_state(&self) -> MutexGuard<'_, ModeState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The current fan mode.
    #[must_use]
    pub fn mode(&self) -> FanMode {
        self.lock_state().mode
    }

    /// Whether a switch has fenced new smart leases off.
    #[must_use]
    pub fn smart_fenced(&self) -> bool {
        self.lock_state().smart_fenced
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
    /// and no switch has fenced new leases off.
    #[must_use]
    pub fn begin_lease(self: &Arc<Self>, id: &str) -> Option<SmartLease> {
        let state = self.lock_state();
        if state.smart_fenced || state.mode != FanMode::Smart {
            return None;
        }
        self.smart.begin_request(id);
        Some(SmartLease {
            modes: Arc::clone(self),
            id: id.to_owned(),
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
    fn change_to_max(&self, request: &FanModeChange) -> Value {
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
        let ok = result.get("ok").is_some_and(py_truthy);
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
            if restore.get("ok").is_some_and(py_truthy) {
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
                .filter(|message| py_truthy(message))
                .map_or_else(
                    || "failed to restore fans to auto before enabling smart mode".to_owned(),
                    py_str,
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
        let ok = result.get("ok").is_some_and(py_truthy);
        self.publish(ok.then_some(FanMode::Default), false);
        result
    }

    /// One switch, Python's route body with no Overdrive governor: the
    /// route's answer, `{verified, current_mode, result, smart,
    /// fan_summary}`.
    pub fn change(&self, request: &FanModeChange) -> Value {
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
        let ok = result.get("ok").is_some_and(py_truthy);
        json!({
            "verified": ok,
            "current_mode": if ok { Value::from(request.mode.as_str()) } else { Value::Null },
            "result": result,
            "smart": self.smart_status(),
            "fan_summary": self.thermal.fan_summary(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, SmartFanOptions};

    fn sandbox(mode: FanMode) -> Arc<FanModes> {
        let config = Config::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        });
        let thermal = Arc::new(Thermal::new(config));
        let smart = SmartFanController::new(
            Arc::clone(&thermal),
            SmartFanOptions {
                desktop: Some(false),
                ..SmartFanOptions::default()
            },
        );
        Arc::new(FanModes::new(thermal, smart, mode))
    }

    fn change(mode: FanMode) -> FanModeChange {
        FanModeChange {
            mode,
            require_actual_ramp: false,
            timeout_s: None,
        }
    }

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
    fn overdrive_leaves_the_fans_alone() {
        let modes = sandbox(FanMode::Default);
        let answer = modes.change(&change(FanMode::Overdrive));
        assert_eq!(answer["verified"], false);
        assert_eq!(answer["current_mode"], Value::Null);
        assert_eq!(answer["result"]["message"], OVERDRIVE_UNAVAILABLE);
        assert_eq!(modes.mode(), FanMode::Default);
        modes.smart().shutdown();
    }

    #[test]
    fn smart_takes_leases_only_while_it_is_the_mode_and_unfenced() {
        let modes = sandbox(FanMode::Default);
        assert!(modes.begin_lease("r0").is_none(), "default mode");
        let answer = modes.change(&change(FanMode::Smart));
        assert_eq!(answer["verified"], true);
        assert_eq!(answer["current_mode"], "smart");
        assert_eq!(answer["result"]["message"], "smart fan mode enabled");
        assert_eq!(answer["smart"]["profile_kind"], "laptop");
        let lease = modes.begin_lease("r1").expect("a smart lease");
        assert_eq!(lease.id(), "r1");
        assert_eq!(modes.smart_status()["active_requests"], json!(["r1"]));
        drop(lease);
        assert_eq!(modes.smart_status()["active_count"], 0);
        modes.fence(true);
        assert!(modes.begin_lease("r2").is_none(), "fenced");
        modes.fence(false);
        // Leaving smart detaches the controller; with live control
        // forbidden the restore is refused and the mode stays smart.
        let answer = modes.change(&change(FanMode::Default));
        assert_eq!(answer["verified"], false);
        assert_eq!(modes.mode(), FanMode::Smart);
        assert!(!modes.smart_fenced(), "the fence opens again");
        modes.smart().shutdown();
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
        assert!(!smart_boost_active(
            FanMode::Smart,
            &json!({"current_level": 0.5})
        ));
    }
}
