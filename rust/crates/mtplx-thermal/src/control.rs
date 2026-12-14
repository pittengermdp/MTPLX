//! Commanding a fan profile: the port of `mtplx/thermal.py`'s
//! `PROFILE_LABELS`, `_profile_command_candidates`, the fan-row checks
//! (`_fan_max_capacity` to `_summary_indicates_auto`), `wait_for_auto_fans`,
//! `has_external_fan_lock` and `set_thermal_profile`.
//!
//! `set_thermal_profile` tries the daemon socket first, then `sudo -n
//! thermalforge max|auto`, then `thermalforge max|auto`. It trusts a command's
//! answer; `verified` is where the fans are read before and after.

use std::fs::{File, TryLockError};
use std::ops::ControlFlow;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::audit::{
    AuditEntry, append_control_log, attempt_rc, audit_suppressed, command_uses_sudo, hw_op_fenced,
    int_f64, trunc_i64,
};
use crate::probe::{forbidden_receipt, run_probe};
use crate::status::int_or_none;
use crate::{Thermal, py_str, py_truthy, socket};

/// The fraction of a fan's maximum its target (or actual speed) must reach to
/// count as Max.
pub const FAN_RAMP_TARGET_FRACTION: f64 = 0.85;

/// The rpm that counts as Max when a fan reports no maximum.
pub const FAN_RAMP_FALLBACK_THRESHOLD_RPM: i64 = 4000;

/// How long a restore may take to show in the fan rows before the answer
/// that promised it is disbelieved.
pub const FAN_RESTORE_VERIFY_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a daemon command waits.
const SOCKET_TIMEOUT: Duration = Duration::from_secs(3);

/// How long a CLI fan command may run.
const CLI_TIMEOUT: Duration = Duration::from_secs(15);

/// The fan modes that mean Apple's automatic curve.
const AUTO_FAN_MODES: [&str; 4] = ["auto", "automatic", "default", "system"];

/// The message a failed switch ends with.
const SWITCH_FAILED: &str = "Thermal tool was detected, but MTPLX could not switch profiles \
     through its daemon socket or CLI. Check `mtplx max --status`.";

/// A fan profile (Python's `PROFILE_LABELS` keys).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Every fan at its maximum (the name Python's server uses).
    Performance,
    /// Every fan at its maximum.
    Max,
    /// Apple's automatic curve.
    Silent,
}

impl Profile {
    /// The profile named exactly `performance`, `max` or `silent`.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "performance" => Some(Self::Performance),
            "max" => Some(Self::Max),
            "silent" => Some(Self::Silent),
            _ => None,
        }
    }

    /// The profile's name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Max => "max",
            Self::Silent => "silent",
        }
    }

    /// Python's `PROFILE_LABELS` value.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Performance => "Performance",
            Self::Max => "Max",
            Self::Silent => "Silent",
        }
    }

    /// Whether the profile pins the fans (`performance` or `max`).
    #[must_use]
    pub const fn is_max(self) -> bool {
        matches!(self, Self::Performance | Self::Max)
    }
}

/// `value[key]`, or `null`.
fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&Value::Null)
}

/// `int(limit * fraction)`.
fn fraction_of(limit: i64, fraction: f64) -> i64 {
    trunc_i64(int_f64(limit) * fraction)
}

/// A fan row's mode: `str(mode).strip().lower()`, empty when it is missing
/// or falsy.
fn fan_mode(fan: &Value) -> String {
    let mode = field(fan, "mode");
    if py_truthy(mode) {
        py_str(mode).trim().to_lowercase()
    } else {
        String::new()
    }
}

/// The fan's hardware maximum: `max_capacity_rpm` when truthy, else the raw
/// row's `max_rpm`.
#[must_use]
pub fn fan_max_capacity(fan: &Value) -> Option<i64> {
    let capacity = field(fan, "max_capacity_rpm");
    let raw = if py_truthy(capacity) {
        capacity
    } else {
        field(field(fan, "raw"), "max_rpm")
    };
    int_or_none(raw)
}

/// Whether the fan's target is at Max: 85% of its maximum, or 4000 rpm when
/// it reports none.
#[must_use]
pub fn fan_target_is_ramped(fan: &Value) -> bool {
    let Some(target) = int_or_none(field(fan, "target_rpm")) else {
        return false;
    };
    match fan_max_capacity(fan) {
        Some(max) if max > 0 => target >= fraction_of(max, FAN_RAMP_TARGET_FRACTION),
        _ => target >= FAN_RAMP_FALLBACK_THRESHOLD_RPM,
    }
}

/// Whether the fan's actual speed reached `fraction` of its maximum, else of
/// its target, else 4000 rpm.
#[must_use]
pub fn fan_actual_is_ramped(fan: &Value, fraction: f64) -> bool {
    let Some(actual) = int_or_none(field(fan, "actual_rpm")) else {
        return false;
    };
    if let Some(max) = fan_max_capacity(fan).filter(|max| *max > 0) {
        return actual >= fraction_of(max, fraction);
    }
    if let Some(target) = int_or_none(field(fan, "target_rpm")).filter(|target| *target > 0) {
        return actual >= fraction_of(target, fraction);
    }
    actual >= FAN_RAMP_FALLBACK_THRESHOLD_RPM
}

/// The summary's fan rows when it is ok, else `None`.
#[must_use]
pub fn ok_fans(summary: &Value) -> Option<Vec<Value>> {
    if !py_truthy(field(summary, "ok")) {
        return None;
    }
    Some(match field(summary, "fans") {
        Value::Array(fans) => fans.clone(),
        _ => Vec::new(),
    })
}

/// Whether one fan row proves a Max target, not auto or a low manual speed.
#[must_use]
pub fn fan_indicates_max(fan: &Value) -> bool {
    let mode = fan_mode(fan);
    if AUTO_FAN_MODES.contains(&mode.as_str()) {
        return false;
    }
    if mode == "max" {
        return int_or_none(field(fan, "target_rpm")).is_none() || fan_target_is_ramped(fan);
    }
    fan_target_is_ramped(fan)
}

/// Whether every fan row proves a Max target (the target, not the actual
/// speed: the daemon sets the target at once, the fans take ~15 s).
#[must_use]
pub fn summary_indicates_max(summary: &Value) -> bool {
    ok_fans(summary).is_some_and(|fans| !fans.is_empty() && fans.iter().all(fan_indicates_max))
}

/// Whether every fan's actual speed reached `fraction` of its maximum.
#[must_use]
pub fn summary_indicates_actual_ramp(summary: &Value, fraction: f64) -> bool {
    ok_fans(summary).is_some_and(|fans| {
        !fans.is_empty() && fans.iter().all(|fan| fan_actual_is_ramped(fan, fraction))
    })
}

/// `low-high RPM`, one value when they agree, `unavailable` without either.
#[must_use]
pub fn rpm_range(min: &Value, max: &Value) -> String {
    match (int_or_none(min), int_or_none(max)) {
        (None, None) => "unavailable".to_owned(),
        (None, Some(high)) => format!("{high} RPM"),
        (Some(low), None) => format!("{low} RPM"),
        (Some(low), Some(high)) if low == high => format!("{low} RPM"),
        (Some(low), Some(high)) => format!("{low}-{high} RPM"),
    }
}

/// Whether every fan row is back on the automatic curve. A reported mode
/// decides; the target counts (below 4000 rpm) only when a tool reports no
/// mode.
#[must_use]
pub fn summary_indicates_auto(summary: &Value) -> bool {
    let Some(fans) = ok_fans(summary).filter(|fans| !fans.is_empty()) else {
        return false;
    };
    fans.iter().all(|fan| {
        let mode = fan_mode(fan);
        if !mode.is_empty() {
            return AUTO_FAN_MODES.contains(&mode.as_str());
        }
        int_or_none(field(fan, "target_rpm"))
            .is_some_and(|target| target < FAN_RAMP_FALLBACK_THRESHOLD_RPM)
    })
}

/// Python's `_profile_command_candidates`: `sudo -n` before the plain CLI for
/// `ThermalForge`, TG Pro's three spellings, else nothing.
#[must_use]
pub fn profile_command_candidates(tool: &Value, profile: Profile) -> Vec<Vec<String>> {
    let path = field(tool, "path");
    let path = if py_truthy(path) {
        py_str(path).trim().to_owned()
    } else {
        String::new()
    };
    if path.is_empty() {
        return Vec::new();
    }
    let owned = |parts: &[&str]| parts.iter().map(|part| (*part).to_owned()).collect();
    match py_str(field(tool, "kind")).as_str() {
        "thermalforge" => {
            let verb = if profile.is_max() { "max" } else { "auto" };
            vec![owned(&["sudo", "-n", &path, verb]), owned(&[&path, verb])]
        }
        "tgpro" => {
            let label = profile.label();
            vec![
                owned(&[&path, "profile", label]),
                owned(&[&path, "set-profile", label]),
                owned(&[&path, "--profile", label]),
            ]
        }
        _ => Vec::new(),
    }
}

/// An object built from `pairs`, in order.
fn object(pairs: Vec<(&str, Value)>) -> Value {
    Value::Object(
        pairs
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect::<Map<String, Value>>(),
    )
}

/// The answer a fenced (detached) change gives.
fn cancelled(profile: Profile, detection: &Value, attempts: &[Value], message: &str) -> Value {
    object(vec![
        ("ok", json!(false)),
        ("cancelled", json!(true)),
        ("profile", json!(profile.as_str())),
        ("dry_run", json!(false)),
        ("detection", detection.clone()),
        ("attempts", Value::Array(attempts.to_vec())),
        ("message", json!(message)),
    ])
}

/// The answer an accepted change gives.
fn accepted(profile: Profile, detection: &Value, command: Value, attempts: &[Value]) -> Value {
    object(vec![
        ("ok", json!(true)),
        ("profile", json!(profile.as_str())),
        ("dry_run", json!(false)),
        ("detection", detection.clone()),
        ("command", command),
        ("attempts", Value::Array(attempts.to_vec())),
    ])
}

/// `max` for a Max profile, else `auto`: the verb, the audit action and the
/// daemon command.
const fn profile_verb(profile: Profile) -> &'static str {
    if profile.is_max() { "max" } else { "auto" }
}

/// Python's `is_live_thermalforge_forbidden` branch: the refusal a live
/// change gives under `MTPLX_THERMALFORGE_FORBID_LIVE`.
fn forbidden_change(profile: Profile) -> Value {
    forbidden_receipt(
        [
            ("profile".to_owned(), json!(profile.as_str())),
            ("dry_run".to_owned(), json!(false)),
            ("detection".to_owned(), Value::Null),
            ("attempts".to_owned(), json!([])),
        ]
        .into_iter()
        .collect(),
    )
}

/// Python's `has_external_fan_lock` branch: a restore that keeps the fans at
/// Max for the lock's holder.
fn preserved_for_external_lock() -> Value {
    object(vec![
        ("ok", json!(true)),
        ("preserved", json!(true)),
        ("external_fan_lock", json!(true)),
        ("profile", json!("performance")),
        ("dry_run", json!(false)),
        ("detection", Value::Null),
        ("attempts", json!([])),
        (
            "message",
            json!("external thermalforge-max.lock held; fans kept at max"),
        ),
    ])
}

/// Python's `if not selected` branch: no fan tool, so the detection's
/// instructions are the message.
fn no_tool_selected(profile: Profile, dry_run: bool, detection: Value) -> Value {
    let message = field(&detection, "instructions").clone();
    object(vec![
        ("ok", json!(false)),
        ("profile", json!(profile.as_str())),
        ("dry_run", json!(dry_run)),
        ("detection", detection),
        ("attempts", json!([])),
        ("message", message),
    ])
}

/// Python's `if dry_run` branch: the first CLI candidate, else the daemon
/// socket command for `ThermalForge`, else `None`.
fn dry_run_answer(
    profile: Profile,
    detection: Value,
    commands: &[Vec<String>],
    thermalforge: bool,
) -> Value {
    let command = match commands.first() {
        Some(command) => json!(command),
        None if thermalforge => json!([socket::DAEMON_COMMAND_LABEL, profile_verb(profile)]),
        None => Value::Null,
    };
    object(vec![
        ("ok", json!(true)),
        ("profile", json!(profile.as_str())),
        ("dry_run", json!(true)),
        ("detection", detection),
        ("command", command),
        ("attempts", json!([])),
    ])
}

/// Python's closing return: neither the daemon nor any CLI candidate
/// accepted the change.
fn switch_failed(profile: Profile, detection: Value, attempts: Vec<Value>) -> Value {
    object(vec![
        ("ok", json!(false)),
        ("profile", json!(profile.as_str())),
        ("dry_run", json!(false)),
        ("detection", detection),
        ("attempts", Value::Array(attempts)),
        ("message", json!(SWITCH_FAILED)),
    ])
}

impl Thermal {
    /// Poll the fan rows until every one reports the automatic curve, or
    /// `timeout` passes (or a detach fences hardware work). A daemon `ok` is
    /// a promise; only the rows say the restore happened.
    #[must_use]
    pub fn wait_for_auto_fans(&self, timeout: Duration, poll: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if hw_op_fenced() {
                return false;
            }
            if summary_indicates_auto(&self.fan_summary()) {
                return true;
            }
            if Instant::now() >= deadline || hw_op_fenced() {
                return false;
            }
            thread::sleep(poll.max(Duration::from_millis(50)));
        }
    }

    /// Whether another process holds the external fan lock
    /// (`~/.mtplx/locks/thermalforge-max.lock`), so a restore must keep the
    /// fans at Max.
    #[must_use]
    pub fn has_external_fan_lock(&self) -> bool {
        if self.config.ignore_external_fan_lock {
            return false;
        }
        let path = self.config.fan_lock_path();
        if !path.is_file() {
            return false;
        }
        let Ok(file) = File::open(&path) else {
            return false;
        };
        match file.try_lock() {
            Ok(()) => {
                let _ = file.unlock();
                false
            }
            Err(TryLockError::WouldBlock) => true,
            Err(TryLockError::Error(_)) => false,
        }
    }

    /// Record a mutation in the audit log unless a caller suppressed nested
    /// records.
    fn audit(&self, action: &str, use_sudo: bool, rc: Option<i64>, mode_after: Option<&str>) {
        if audit_suppressed() {
            return;
        }
        let _ = append_control_log(
            &self.config,
            &AuditEntry {
                caller: "thermal.set_thermal_profile",
                action,
                use_sudo,
                rc,
                rpm_before: None,
                rpm_after: None,
                temp_c: None,
                mode_after,
                extra: None,
            },
        );
    }

    /// Python's `set_thermal_profile`: command `profile` through the daemon
    /// socket, then the CLI candidates, and report the first that answers
    /// ok. A dry run reports the command it would send.
    #[must_use]
    pub fn set_thermal_profile(&self, profile: Profile, dry_run: bool) -> Value {
        if !dry_run && self.config.forbid_live {
            return forbidden_change(profile);
        }
        if !dry_run && !profile.is_max() && self.has_external_fan_lock() {
            return preserved_for_external_lock();
        }
        let detection = self.resolve_live_detection(self.detect());
        let selected = field(&detection, "selected").clone();
        if !py_truthy(&selected) {
            return no_tool_selected(profile, dry_run, detection);
        }
        let commands = profile_command_candidates(&selected, profile);
        let thermalforge = py_str(field(&selected, "kind")) == "thermalforge";
        if dry_run {
            return dry_run_answer(profile, detection, &commands, thermalforge);
        }
        let mut attempts: Vec<Value> = Vec::new();
        if hw_op_fenced() {
            return cancelled(
                profile,
                &detection,
                &attempts,
                "thermal profile change cancelled after detach",
            );
        }
        if let ControlFlow::Break(answer) =
            self.try_daemon_profile(profile, &detection, thermalforge, &mut attempts)
        {
            return answer;
        }
        if let ControlFlow::Break(answer) =
            self.try_cli_profile(profile, &detection, &commands, &mut attempts)
        {
            return answer;
        }
        if let Some(last) = attempts.last()
            && !audit_suppressed()
            && !(last.is_object() && py_truthy(field(last, "forbidden")))
        {
            self.audit(
                profile_verb(profile),
                command_uses_sudo(field(last, "command")),
                attempt_rc(Some(last), false),
                None,
            );
        }
        switch_failed(profile, detection, attempts)
    }

    /// Python's daemon socket step, `ThermalForge` only: `max` is accepted
    /// unless the daemon speaks the legacy protocol; `auto` only once the fan
    /// rows show the automatic curve. Every answer joins `attempts`.
    fn try_daemon_profile(
        &self,
        profile: Profile,
        detection: &Value,
        thermalforge: bool,
        attempts: &mut Vec<Value>,
    ) -> ControlFlow<Value> {
        if profile.is_max()
            && thermalforge
            && let Some(ramp) = socket::send(&self.config, "max", SOCKET_TIMEOUT)
        {
            attempts.push(ramp.clone());
            if py_truthy(field(&ramp, "ok")) && field(&ramp, "protocol") != "legacy" {
                self.audit("max", false, Some(0), Some("manual"));
                return ControlFlow::Break(accepted(
                    profile,
                    detection,
                    field(&ramp, "command").clone(),
                    attempts,
                ));
            }
        }
        if profile == Profile::Silent
            && thermalforge
            && let Some(reset) = socket::send(&self.config, "auto", SOCKET_TIMEOUT)
        {
            let ok = py_truthy(field(&reset, "ok"));
            let command = field(&reset, "command").clone();
            attempts.push(reset);
            if ok {
                if hw_op_fenced() {
                    return ControlFlow::Break(cancelled(
                        profile,
                        detection,
                        attempts,
                        "thermal profile verification cancelled after detach",
                    ));
                }
                let verified =
                    self.wait_for_auto_fans(FAN_RESTORE_VERIFY_TIMEOUT, Duration::from_millis(500));
                if let Some(Value::Object(last)) = attempts.last_mut() {
                    last.insert("verified".to_owned(), json!(verified));
                }
                if verified {
                    self.audit("auto", false, Some(0), Some("auto"));
                    return ControlFlow::Break(accepted(profile, detection, command, attempts));
                }
            }
        }
        ControlFlow::Continue(())
    }

    /// Python's CLI retry loop: each candidate command in turn, the first that
    /// answers ok audited and accepted. Every answer joins `attempts`.
    fn try_cli_profile(
        &self,
        profile: Profile,
        detection: &Value,
        commands: &[Vec<String>],
        attempts: &mut Vec<Value>,
    ) -> ControlFlow<Value> {
        for command in commands {
            if hw_op_fenced() {
                return ControlFlow::Break(cancelled(
                    profile,
                    detection,
                    attempts,
                    "thermal profile retry cancelled after detach",
                ));
            }
            let result = run_probe(&self.config, command, CLI_TIMEOUT);
            let ok = py_truthy(field(&result, "ok"));
            attempts.push(result);
            if ok {
                let command_value = json!(command);
                self.audit(
                    profile_verb(profile),
                    command_uses_sudo(&command_value),
                    attempt_rc(attempts.last(), true),
                    Some(if profile.is_max() { "manual" } else { "auto" }),
                );
                return ControlFlow::Break(accepted(profile, detection, command_value, attempts));
            }
        }
        ControlFlow::Continue(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::Config;

    #[test]
    fn rpm_ranges_read_as_python_writes_them() {
        assert_eq!(rpm_range(&Value::Null, &Value::Null), "unavailable");
        assert_eq!(rpm_range(&Value::Null, &json!(5349)), "5349 RPM");
        assert_eq!(rpm_range(&json!(2400), &json!(2400)), "2400 RPM");
        assert_eq!(rpm_range(&json!(2380), &json!(2400)), "2380-2400 RPM");
    }

    #[test]
    fn a_fan_shows_max_only_with_a_ramped_target() {
        let fan = |mode: &str, target: Value| json!({"mode": mode, "target_rpm": target, "max_capacity_rpm": 5349});
        assert!(fan_indicates_max(&fan("manual", json!(5349))));
        assert!(!fan_indicates_max(&fan("manual", json!(2500))));
        assert!(!fan_indicates_max(&fan("auto", json!(5349))));
        assert!(fan_indicates_max(&fan("max", Value::Null)));
    }

    #[test]
    fn auto_needs_every_fan_back_on_the_curve() {
        let summary = |fans: Value| json!({"ok": true, "fans": fans});
        assert!(summary_indicates_auto(&summary(json!([
            {"mode": "auto", "target_rpm": 5349},
            {"mode": "System"},
        ]))));
        assert!(!summary_indicates_auto(&summary(
            json!([{"mode": "manual", "target_rpm": 2500}])
        )));
        assert!(summary_indicates_auto(&summary(
            json!([{"target_rpm": 3000}])
        )));
        assert!(!summary_indicates_auto(&json!({"ok": false, "fans": []})));
    }

    #[test]
    fn the_external_lock_is_held_only_while_another_holder_has_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = dir.path().join("thermalforge-max.lock");
        let lock_text = lock.to_string_lossy().into_owned();
        let thermal_with = |ignore: &str| {
            let env: HashMap<&str, String> = HashMap::from([
                ("HOME", dir.path().to_string_lossy().into_owned()),
                ("MTPLX_FAN_LOCK_PATH", lock_text.clone()),
                ("MTPLX_IGNORE_EXTERNAL_FAN_LOCK", ignore.to_owned()),
            ]);
            Thermal::new(Config::from_lookup(|key| env.get(key).cloned()))
        };
        let thermal = thermal_with("");
        assert!(!thermal.has_external_fan_lock());
        std::fs::write(&lock, b"").expect("lock file");
        let holder = File::open(&lock).expect("open the lock");
        holder.try_lock().expect("take the lock");
        assert!(thermal.has_external_fan_lock());
        assert!(!thermal_with("1").has_external_fan_lock());
        holder.unlock().expect("release the lock");
        assert!(!thermal.has_external_fan_lock());
    }
}
