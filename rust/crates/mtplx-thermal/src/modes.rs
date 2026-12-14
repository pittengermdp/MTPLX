//! The server's fan modes and the switch between them: Python's
//! `_normalize_server_fan_mode`, the body of `POST
//! /v1/mtplx/thermal/fan_mode`, and the fence that keeps new smart fan
//! leases out while a switch is under way (`_smart_fan_fenced`).
//!
//! `max` and `default` detach the smart controller before they command the
//! fans, so none of its writes lands after theirs, and refuse the switch
//! when an in-flight write will not drain. `smart` from a pinned mode gives
//! the fans back to Apple's curve, verified, before the controller takes
//! them. `overdrive` pins the fans like `max`, then starts a new Overdrive
//! governor in `max` and hands over from the old one, or falls back and
//! says why. While a governor holds the fans (`_overdrive_owns_fans`) the
//! switch answers for it: Max pins and unpins a balanced governor's fans,
//! and every other switch away is refused, with smart leases fenced off.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use serde_json::{Value, json};

use crate::overdrive::{OverdriveGovernor, OverdriveMode};
use crate::smart::SmartFanController;
use crate::{Profile, RestoreOptions, Thermal, VerifyOptions, py_repr, py_str, py_truthy};

/// What `overdrive` answers: Python's message when it has no governor.
pub const OVERDRIVE_UNAVAILABLE: &str = "Overdrive governor is unavailable.";

/// Builds a governor in a mode, with or without max fans pinned, over the
/// server's readers (Python's `OverdriveGovernor(mode=..., pin_max_fans=...,
/// gpu_power_reader=..., package_power_reader=...,
/// manage_battery_powermode=True, log=...)`).
pub type GovernorFactory = Arc<dyn Fn(OverdriveMode, bool) -> Arc<OverdriveGovernor> + Send + Sync>;

/// The server's fan modes (Python's `FAN_MODE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FanMode {
    /// Apple's automatic fan curve.
    Default,
    /// Request-scoped boosts by the smart fan controller.
    Smart,
    /// Every fan pinned at its maximum.
    Max,
    /// Max fans plus the Overdrive governor in `max`.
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
/// `_fan_mode_lock`, `fan_mode`, `_smart_fan_fenced` and `overdrive_mode`).
#[derive(Debug, Clone, Copy)]
struct ModeState {
    mode: FanMode,
    smart_fenced: bool,
    overdrive_mode: OverdriveMode,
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
        let _ = self.modes.smart.end_request(&self.id, false);
    }
}

/// The fan mode, the smart controller that serves Smart mode, and the lock
/// one switch holds from its first command to its last check.
pub struct FanModes {
    thermal: Arc<Thermal>,
    smart: SmartFanController,
    state: Mutex<ModeState>,
    transition: Mutex<()>,
    overdrive: Mutex<Option<Arc<OverdriveGovernor>>>,
    make_governor: Mutex<Option<GovernorFactory>>,
}

impl FanModes {
    /// Fans in `mode`, with `smart` to serve Smart mode and no Overdrive
    /// governor (`overdrive` then answers [`OVERDRIVE_UNAVAILABLE`]).
    #[must_use]
    pub fn new(thermal: Arc<Thermal>, smart: SmartFanController, mode: FanMode) -> Self {
        Self {
            thermal,
            smart,
            state: Mutex::new(ModeState {
                mode,
                smart_fenced: false,
                overdrive_mode: OverdriveMode::Off,
            }),
            transition: Mutex::new(()),
            overdrive: Mutex::new(None),
            make_governor: Mutex::new(None),
        }
    }

    /// As [`FanModes::new`], with the server's Overdrive `governor` and
    /// the factory that builds its replacements. Smart leases start fenced
    /// off when the governor holds the fans.
    #[must_use]
    pub fn with_overdrive(
        thermal: Arc<Thermal>,
        smart: SmartFanController,
        mode: FanMode,
        governor: Arc<OverdriveGovernor>,
        make_governor: GovernorFactory,
    ) -> Self {
        Self {
            thermal,
            smart,
            state: Mutex::new(ModeState {
                mode,
                smart_fenced: governor.owns_fans(),
                overdrive_mode: governor.mode(),
            }),
            transition: Mutex::new(()),
            overdrive: Mutex::new(Some(governor)),
            make_governor: Mutex::new(Some(make_governor)),
        }
    }

    /// Give the fans their Overdrive `governor` and the factory for its
    /// replacements (the server does at startup), as
    /// [`FanModes::with_overdrive`] does.
    pub fn install_overdrive(
        &self,
        governor: Arc<OverdriveGovernor>,
        make_governor: GovernorFactory,
    ) {
        let owns = governor.owns_fans();
        let mode = governor.mode();
        *self
            .overdrive
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(governor);
        *self
            .make_governor
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(make_governor);
        let mut state = self.lock_state();
        state.overdrive_mode = mode;
        state.smart_fenced = state.smart_fenced || owns;
    }

    /// The Overdrive governor, if the fans have one.
    #[must_use]
    pub fn overdrive(&self) -> Option<Arc<OverdriveGovernor>> {
        self.overdrive
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// The Overdrive mode the switches last published.
    #[must_use]
    pub fn overdrive_mode(&self) -> OverdriveMode {
        self.lock_state().overdrive_mode
    }

    /// Python's `_overdrive_owns_fans`: a governor not `off`, on a
    /// supported Mac.
    #[must_use]
    pub fn overdrive_owns_fans(&self) -> bool {
        self.overdrive()
            .is_some_and(|governor| governor.owns_fans())
    }

    /// Start the Overdrive governor (the server's startup), and fence smart
    /// leases off when it then holds the fans.
    pub fn start_overdrive(&self) {
        if let Some(governor) = self.overdrive() {
            governor.start();
        }
        if self.overdrive_owns_fans() {
            self.fence(true);
        }
    }

    /// The `/health` `overdrive` object: the governor's, or Python's
    /// passive one when the fans have none.
    #[must_use]
    pub fn overdrive_health(&self) -> Value {
        self.overdrive().map_or_else(
            || crate::overdrive::passive_health_payload(&self.thermal, self.overdrive_mode()),
            |governor| governor.health_payload(true),
        )
    }

    /// Stop the Overdrive governor (the server's shutdown).
    pub fn stop_overdrive(&self, reason: &str) {
        if let Some(governor) = self.overdrive() {
            governor.stop(reason, None);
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
        let _ = self.smart.begin_request(id);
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

    /// `max` and `overdrive`: detach the smart controller, then pin the
    /// fans and verify; `overdrive` then starts its governor.
    fn change_to_pinned(&self, request: &FanModeChange, previous: FanMode) -> Value {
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
        let result = if ok && request.mode == FanMode::Overdrive {
            self.activate_overdrive(result, previous)
        } else {
            result
        };
        let ok = result.get("ok").is_some_and(py_truthy);
        let owns = self.overdrive_owns_fans();
        let mut state = self.lock_state();
        if ok {
            state.mode = request.mode;
            if request.mode == FanMode::Max && !owns {
                state.overdrive_mode = OverdriveMode::Off;
            }
        }
        state.smart_fenced = owns;
        result
    }

    /// Python's `set_mode`-less hand-over: a new governor in `max` with max
    /// fans pinned replaces the old one once it starts; otherwise it is
    /// stopped, the fans go back to where they were, and the answer says
    /// why.
    fn activate_overdrive(&self, mut result: Value, previous: FanMode) -> Value {
        let make = self
            .make_governor
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let (Some(prev_gov), Some(make)) = (self.overdrive(), make) else {
            if !previous.pins() {
                let _ = self
                    .thermal
                    .restore_thermal_profile_verified(&RestoreOptions::default(), None);
            }
            return json!({
                "ok": false,
                "profile": previous.as_str(),
                "overdrive_mode": OverdriveMode::Off.as_str(),
                "overdrive_started": false,
                "message": OVERDRIVE_UNAVAILABLE,
            });
        };
        let prev_od_mode = prev_gov.mode();
        let new_gov = make(OverdriveMode::Max, true);
        let started = new_gov.start();
        let new_mode = new_gov.mode();
        let prev_owned = prev_od_mode != OverdriveMode::Off && prev_gov.supported();
        let prev_pin = prev_gov.pin_max_fans();
        if started && new_mode == OverdriveMode::Max {
            prev_gov.stop("mode_change", Some(true));
            *self
                .overdrive
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(new_gov);
            self.lock_state().overdrive_mode = new_mode;
            if let Value::Object(map) = &mut result {
                map.insert("overdrive_mode".to_owned(), json!(new_mode.as_str()));
                map.insert("overdrive_started".to_owned(), json!(true));
            }
            return result;
        }
        new_gov.stop("activation_failed", Some(previous.pins() || prev_pin));
        if prev_owned {
            if !prev_pin {
                prev_gov.set_pin_max_fans(false);
            }
        } else if !previous.pins() {
            let _ = self
                .thermal
                .restore_thermal_profile_verified(&RestoreOptions::default(), None);
        }
        let why = new_gov
            .reason()
            .filter(|reason| !reason.is_empty())
            .unwrap_or_else(|| {
                format!(
                    "governor stayed in mode {}",
                    py_repr(&json!(new_mode.as_str()))
                )
            });
        json!({
            "ok": false,
            "profile": previous.as_str(),
            "overdrive_mode": prev_od_mode.as_str(),
            "overdrive_started": false,
            "message": format!("Overdrive governor failed to activate: {why}"),
        })
    }

    /// Python's answers while a governor holds the fans: `None` when the
    /// switch goes on (`overdrive` over a balanced governor, or no
    /// governor holding).
    fn overdrive_owned_answer(&self, request: &FanModeChange, previous: FanMode) -> Option<Value> {
        let governor = self.overdrive().filter(|governor| governor.owns_fans())?;
        self.fence(true);
        let gov_mode = governor.mode();
        let summary = || self.thermal.fan_summary();
        if gov_mode == OverdriveMode::Max && request.mode == FanMode::Overdrive {
            let mut state = self.lock_state();
            state.mode = FanMode::Overdrive;
            state.overdrive_mode = OverdriveMode::Max;
            drop(state);
            return Some(json!({
                "verified": true,
                "ok": true,
                "profile": FanMode::Overdrive.as_str(),
                "current_mode": FanMode::Overdrive.as_str(),
                "overdrive_mode": OverdriveMode::Max.as_str(),
                "message": "Overdrive fan mode already active via Overdrive governor.",
                "fan_summary": summary(),
            }));
        }
        if gov_mode == OverdriveMode::Balanced && request.mode == FanMode::Max {
            let ok = governor.set_pin_max_fans(true);
            if ok {
                self.lock_state().mode = request.mode;
            }
            return Some(json!({
                "verified": ok,
                "ok": ok,
                "profile": if ok { "performance" } else { previous.as_str() },
                "current_mode": if ok { request.mode } else { previous }.as_str(),
                "message": if ok {
                    "Max fans pinned via Overdrive governor."
                } else {
                    "Overdrive governor failed to apply max fan speed."
                },
                "fan_summary": summary(),
            }));
        }
        if gov_mode == OverdriveMode::Balanced
            && matches!(request.mode, FanMode::Default | FanMode::Smart)
            && governor.pin_max_fans()
        {
            let ok = governor.set_pin_max_fans(false);
            if ok {
                self.lock_state().mode = request.mode;
            }
            let shown = if ok { request.mode } else { previous }.as_str();
            return Some(json!({
                "verified": ok,
                "ok": ok,
                "profile": shown,
                "current_mode": shown,
                "message": if ok {
                    "Released max fan pin back to Balanced Overdrive fan curve."
                } else {
                    "Overdrive governor failed to release max fan pin."
                },
                "fan_summary": summary(),
            }));
        }
        if request.mode != FanMode::Overdrive {
            return Some(json!({
                "verified": false,
                "ok": false,
                "current_mode": previous.as_str(),
                "message": "Overdrive governor owns fan control while active; \
                            SmartFanController fan writes are fenced.",
                "fan_summary": summary(),
            }));
        }
        None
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

    /// One switch, Python's route body: the route's answer, `{verified,
    /// current_mode, result, smart, fan_summary}`, or a flat answer while
    /// an Overdrive governor holds the fans.
    pub fn change(&self, request: &FanModeChange) -> Value {
        let _transition = self
            .transition
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let previous = self.mode();
        if let Some(answer) = self.overdrive_owned_answer(request, previous) {
            return answer;
        }
        let result = match request.mode {
            FanMode::Max | FanMode::Overdrive => self.change_to_pinned(request, previous),
            FanMode::Smart => self.change_to_smart(previous),
            FanMode::Default => self.change_to_default(),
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
    fn overdrive_stays_put_when_max_is_refused() {
        let modes = sandbox(FanMode::Default);
        let answer = modes.change(&change(FanMode::Overdrive));
        assert_eq!(answer["verified"], false);
        assert_eq!(answer["current_mode"], Value::Null);
        assert!(
            answer["result"].get("overdrive_started").is_none(),
            "{answer}"
        );
        assert_eq!(modes.mode(), FanMode::Default);
        assert_eq!(modes.overdrive_mode(), OverdriveMode::Off);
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
