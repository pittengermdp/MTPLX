//! Fan changes that are proven, not trusted: the port of `mtplx/thermal.py`'s
//! `set_thermal_profile_verified` and `restore_thermal_profile_verified`.
//!
//! A command's exit status or a daemon `ok` is a promise. These functions read
//! the fans before and after: Max is reported only when every fan's target is
//! ramped (and, when asked, its actual speed), and a restore only when every
//! fan is back on the automatic curve.

use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::audit::{
    AuditEntry, append_control_log, attempt_rc, command_uses_sudo, hw_op_fenced, int_f64,
    summary_rpm_and_mode, suppress_nested_audit,
};
use crate::control::{
    FAN_RAMP_TARGET_FRACTION, Profile, rpm_range, summary_indicates_actual_ramp,
    summary_indicates_auto, summary_indicates_max,
};
use crate::probe::forbidden_receipt;
use crate::{Thermal, py_str, py_truthy};

/// How a verified Max waits and what it accepts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyOptions {
    /// The wait after the command before the fans are read.
    pub settle: Duration,
    /// Whether the actual speed (not only the target) must reach Max.
    pub require_actual_ramp: bool,
    /// How long the actual speed may take.
    pub actual_ramp_timeout: Duration,
    /// How often the fans are read while waiting.
    pub actual_ramp_poll: Duration,
    /// The fraction of each fan's maximum the actual speed must reach.
    pub actual_ramp_fraction: f64,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        Self {
            settle: Duration::from_secs(1),
            require_actual_ramp: false,
            actual_ramp_timeout: Duration::from_secs(20),
            actual_ramp_poll: Duration::from_secs(1),
            actual_ramp_fraction: FAN_RAMP_TARGET_FRACTION,
        }
    }
}

/// How a verified restore waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestoreOptions {
    /// How long the fans may take to report the automatic curve.
    pub settle_timeout: Duration,
    /// How often the fans are read while waiting.
    pub poll: Duration,
}

impl Default for RestoreOptions {
    fn default() -> Self {
        Self {
            settle_timeout: Duration::from_secs(12),
            poll: Duration::from_secs(1),
        }
    }
}

/// What a verified Max asks the user to do when the command was refused.
const NOT_ACCEPTED_ACTION: &str = "Do not run `sudo mtplx tune`; it changes the MTPLX user/cache \
     context. Run `mtplx max --grant-sudo` once, or open \
     /Applications/ThermalForge.app once and enable 'Launch at Login', \
     or run `sudo thermalforge install` to (re)install the daemon. \
     Then re-run `mtplx tune` as your normal user.";

/// What it asks when the fans never showed a Max target.
const NOT_MAX_ACTION: &str = "open /Applications/ThermalForge.app once (this wakes the \
     menu-bar app and confirms the daemon is talking), then re-run.";

/// What it asks when the actual speed never caught up.
const NO_RAMP_ACTION: &str = "run `mtplx max --status --json` and check ThermalForge fan \
     actual_rpm readings; MTPLX will not claim Max until the \
     hardware ramp is visible.";

/// The message a forbidden or unreachable restore keeps when an external lock
/// pins the fans.
const LOCK_HELD: &str = "external thermalforge-max.lock held; fans kept at max";

/// `value[key]`, or `null`.
fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&Value::Null)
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

/// `fields` as the map `forbidden_receipt` takes.
fn fields(pairs: Vec<(&str, Value)>) -> Map<String, Value> {
    pairs
        .into_iter()
        .map(|(key, value)| (key.to_owned(), value))
        .collect()
}

/// The command a profile change used (its `command`, else the last
/// attempt's), whether it ran under `sudo`, and its return code.
fn command_receipt(set_result: &Value) -> (bool, Option<i64>) {
    let last = match field(set_result, "attempts") {
        Value::Array(attempts) => attempts.last(),
        _ => None,
    };
    let command = field(set_result, "command");
    let command = if py_truthy(command) {
        command
    } else {
        last.filter(|attempt| attempt.is_object())
            .map_or(&Value::Null, |attempt| field(attempt, "command"))
    };
    let ok = py_truthy(field(set_result, "ok"));
    (command_uses_sudo(command), attempt_rc(last, ok))
}

/// One fan's state for a failure message: `fan<index>: target=<t> mode=<m>`.
fn fan_state(fan: &Value) -> String {
    let index = field(fan, "raw")
        .get("index")
        .map_or_else(|| "?".to_owned(), py_str);
    format!(
        "fan{index}: target={} mode={}",
        py_str(field(fan, "target_rpm")),
        py_str(field(fan, "mode"))
    )
}

/// The audit caller of a verified change.
const VERIFIED_CALLER: &str = "thermal.set_thermal_profile_verified";

/// Python's `_rpm_range` of the target and of the actual speeds.
fn target_and_actual_ranges(after: &Value) -> (String, String) {
    (
        rpm_range(
            field(after, "target_min_rpm"),
            field(after, "target_max_rpm"),
        ),
        rpm_range(
            field(after, "actual_min_rpm"),
            field(after, "actual_max_rpm"),
        ),
    )
}

/// Python's `is_live_thermalforge_forbidden` branch: the refusal, wrapping
/// the refusal `set_thermal_profile` would give.
fn forbidden_verified(profile: Profile) -> Value {
    let blocked = forbidden_receipt(fields(vec![
        ("profile", json!(profile.as_str())),
        ("dry_run", json!(false)),
        ("attempts", json!([])),
    ]));
    forbidden_receipt(fields(vec![
        ("baseline", Value::Null),
        ("after", Value::Null),
        ("profile", json!(profile.as_str())),
        ("set_result", blocked),
    ]))
}

/// Python's `if not detection.get("available")` branch: no fan controller.
fn no_fan_controller(profile: Profile, detection: &Value) -> Value {
    let instructions = field(detection, "instructions");
    let message = if py_truthy(instructions) {
        instructions.clone()
    } else {
        json!("no fan controller installed")
    };
    object(vec![
        ("ok", json!(false)),
        ("baseline", Value::Null),
        ("after", Value::Null),
        ("profile", json!(profile.as_str())),
        ("set_result", json!({"ok": false, "detection": detection})),
        ("message", message),
        (
            "actionable",
            json!("run `mtplx max --install` to auto-install ThermalForge"),
        ),
    ])
}

/// The locals Python's `set_thermal_profile_verified` carries from the
/// command to its answer.
struct VerifiedChange<'a> {
    /// The profile commanded.
    profile: Profile,
    /// The caller's log, one line per diagnostic step.
    log: Option<&'a dyn Fn(&str)>,
    /// The fan tool's kind, as the messages name it.
    tool_kind: String,
    /// The audit action: `auto` for `silent`, else `max`.
    action: &'static str,
    /// The fans before the command.
    baseline: Value,
    /// The baseline's rpm, for the audit line.
    rpm_before: Option<i64>,
    /// `set_thermal_profile`'s answer.
    set_result: Value,
    /// Whether that command ran under `sudo`, and its return code.
    receipt: (bool, Option<i64>),
}

impl VerifiedChange<'_> {
    /// Python's `_emit`: one line to the caller's log, if any.
    fn emit(&self, line: &str) {
        if let Some(log) = self.log {
            log(line);
        }
    }

    /// Python's answer dict: `ok`, `baseline`, `after`, `profile`,
    /// `set_result` and `message`, then `actionable` when there is one.
    fn answer(self, ok: bool, after: Value, message: String, actionable: Option<&str>) -> Value {
        let mut pairs = vec![
            ("ok", json!(ok)),
            ("baseline", self.baseline),
            ("after", after),
            ("profile", json!(self.profile.as_str())),
            ("set_result", self.set_result),
            ("message", Value::String(message)),
        ];
        if let Some(actionable) = actionable {
            pairs.push(("actionable", json!(actionable)));
        }
        object(pairs)
    }
}

impl Thermal {
    /// One audit line for a verified change.
    fn audit_verified(
        &self,
        caller: &str,
        action: &str,
        (use_sudo, rc): (bool, Option<i64>),
        rpm_before: Option<i64>,
        rpm_after: Option<i64>,
        mode_after: Option<&str>,
    ) {
        let _ = append_control_log(
            &self.config,
            &AuditEntry {
                caller,
                action,
                use_sudo,
                rc,
                rpm_before: rpm_before.map(int_f64),
                rpm_after: rpm_after.map(int_f64),
                temp_c: None,
                mode_after,
                extra: None,
            },
        );
    }

    /// Python's `set_thermal_profile_verified`: command `profile` and prove
    /// it. `silent` is not verified (fans may ease off slowly).
    #[must_use]
    pub fn set_thermal_profile_verified(
        &self,
        profile: Profile,
        opts: &VerifyOptions,
        log: Option<&dyn Fn(&str)>,
    ) -> Value {
        if self.config.forbid_live {
            return forbidden_verified(profile);
        }
        let detection = self.resolve_live_detection(self.detect());
        if !py_truthy(field(&detection, "available")) {
            return no_fan_controller(profile, &detection);
        }
        let change = self.command_verified_change(profile, &detection, log);
        if !py_truthy(field(&change.set_result, "ok")) {
            return self.command_refused(change);
        }

        if profile == Profile::Silent {
            return self.silent_restored(change);
        }

        if !opts.settle.is_zero() {
            change.emit(&format!(
                "[max] waiting {:.1}s for the daemon to update target RPM...",
                opts.settle.as_secs_f64()
            ));
            thread::sleep(opts.settle);
        }
        let after = self.fan_summary();
        if !summary_indicates_max(&after) {
            return self.not_commanding_max(change, after);
        }

        if opts.require_actual_ramp {
            return self.await_actual_ramp(change, opts, after);
        }

        self.commanded_max(change, after)
    }

    /// Python's steps from the tool line to the command: log the tool and the
    /// baseline fans, then run `set_thermal_profile` with its own audit lines
    /// suppressed.
    fn command_verified_change<'a>(
        &self,
        profile: Profile,
        detection: &Value,
        log: Option<&'a dyn Fn(&str)>,
    ) -> VerifiedChange<'a> {
        let emit = |line: &str| {
            if let Some(log) = log {
                log(line);
            }
        };
        let selected = field(detection, "selected");
        let tool_kind = py_str(field(selected, "kind"));
        let tool_path = ["path", "socket_path"]
            .iter()
            .map(|key| field(selected, key))
            .find(|value| py_truthy(value))
            .map_or_else(|| "<daemon-socket>".to_owned(), py_str);
        emit(&format!("[max] fan tool: {tool_kind} ({tool_path})"));

        let baseline = self.fan_summary();
        if py_truthy(field(&baseline, "ok")) {
            emit(&format!(
                "[max] baseline fans: min {} RPM, max {} RPM",
                py_str(field(&baseline, "min_rpm")),
                py_str(field(&baseline, "max_rpm"))
            ));
        } else {
            emit("[max] baseline fans: no reading (daemon may be inactive)");
        }
        let action = if profile == Profile::Silent {
            "auto"
        } else {
            "max"
        };
        let (rpm_before, _) = summary_rpm_and_mode(Some(&baseline));
        emit(&format!("[max] running `{tool_kind} {action}`..."));
        let set_result = suppress_nested_audit(|| self.set_thermal_profile(profile, false));
        let receipt = command_receipt(&set_result);
        VerifiedChange {
            profile,
            log,
            tool_kind,
            action,
            baseline,
            rpm_before,
            set_result,
            receipt,
        }
    }

    /// The audit line of a change whose fans now read `after`.
    fn audit_change(&self, change: &VerifiedChange<'_>, after: &Value) {
        let (rpm_after, mode_after) = summary_rpm_and_mode(Some(after));
        self.audit_verified(
            VERIFIED_CALLER,
            change.action,
            change.receipt,
            change.rpm_before,
            rpm_after,
            mode_after.as_deref(),
        );
    }

    /// Python's `if not set_result.get("ok")` branch: the command was
    /// refused, audited unless it was forbidden or cancelled.
    fn command_refused(&self, change: VerifiedChange<'_>) -> Value {
        let set_result = &change.set_result;
        if !py_truthy(field(set_result, "forbidden")) && !py_truthy(field(set_result, "cancelled"))
        {
            self.audit_verified(
                VERIFIED_CALLER,
                change.action,
                change.receipt,
                change.rpm_before,
                None,
                None,
            );
        }
        let stderr = match field(set_result, "attempts") {
            Value::Array(attempts) if !attempts.is_empty() => attempts
                .last()
                .and_then(|last| last.get("stderr"))
                .map_or_else(String::new, py_str),
            _ => String::new(),
        };
        let message = format!(
            "`{}` did not accept the command. stderr: {stderr}",
            change.tool_kind
        );
        change.answer(false, Value::Null, message, Some(NOT_ACCEPTED_ACTION))
    }

    /// Python's `if profile == "silent"` branch: the fans are read and
    /// audited, not verified (they may ease off slowly).
    fn silent_restored(&self, change: VerifiedChange<'_>) -> Value {
        let after = self.fan_summary();
        self.audit_change(&change, &after);
        change.answer(true, after, "fan profile restored".to_owned(), None)
    }

    /// Python's `if not _summary_indicates_max(after)` branch: the failure
    /// names every fan's target and mode.
    fn not_commanding_max(&self, change: VerifiedChange<'_>, after: Value) -> Value {
        self.audit_change(&change, &after);
        let state = match field(&after, "fans") {
            Value::Array(fans) if !fans.is_empty() => {
                fans.iter().map(fan_state).collect::<Vec<_>>().join(", ")
            }
            _ => "no fan readings".to_owned(),
        };
        let message = format!(
            "`{} {}` was accepted but the fan daemon is not commanding max. State: {state}",
            change.tool_kind,
            change.profile.as_str()
        );
        change.answer(false, after, message, Some(NOT_MAX_ACTION))
    }

    /// Python's `if require_actual_ramp` branch: poll until every fan's
    /// actual speed reaches the fraction, or the timeout passes.
    fn await_actual_ramp(
        &self,
        change: VerifiedChange<'_>,
        opts: &VerifyOptions,
        mut after: Value,
    ) -> Value {
        let (target_label, _) = target_and_actual_ranges(&after);
        change.emit(&format!(
            "[max] target accepted: {target_label}; waiting for actual fans to ramp..."
        ));
        let deadline = Instant::now() + opts.actual_ramp_timeout;
        while !summary_indicates_actual_ramp(&after, opts.actual_ramp_fraction) {
            if Instant::now() >= deadline {
                break;
            }
            thread::sleep(opts.actual_ramp_poll.max(Duration::from_millis(100)));
            after = self.fan_summary();
        }
        self.audit_change(&change, &after);
        let (target_label, actual_label) = target_and_actual_ranges(&after);
        if !summary_indicates_actual_ramp(&after, opts.actual_ramp_fraction) {
            let message = format!(
                "`{} {}` was accepted and target is {target_label}, \
                 but actual fan RPM did not ramp before timeout. Actual: {actual_label}",
                change.tool_kind,
                change.profile.as_str()
            );
            return change.answer(false, after, message, Some(NO_RAMP_ACTION));
        }
        change.emit(&format!(
            "[max] fans ramped: actual {actual_label}; target {target_label}"
        ));
        change.answer(
            true,
            after,
            format!("fans ramped to max (actual {actual_label}; target {target_label})"),
            None,
        )
    }

    /// Python's closing step: every fan's target is Max; the actual speed
    /// catches up over ~15 s.
    fn commanded_max(&self, change: VerifiedChange<'_>, after: Value) -> Value {
        self.audit_change(&change, &after);
        let (target_label, actual_label) = target_and_actual_ranges(&after);
        change.emit(&format!(
            "[max] fans commanded: target {target_label} (actual will catch up over ~15s); \
             current actual {actual_label}"
        ));
        change.answer(
            true,
            after,
            format!("fans commanded to max ({target_label} target)"),
            None,
        )
    }

    /// Python's `restore_thermal_profile_verified`: give the fans back to
    /// Apple's curve and report it only once every fan shows the automatic
    /// curve (an external fan lock keeps them at Max instead).
    #[must_use]
    pub fn restore_thermal_profile_verified(
        &self,
        opts: &RestoreOptions,
        log: Option<&dyn Fn(&str)>,
    ) -> Value {
        let emit = |line: &str| {
            if let Some(log) = log {
                log(line);
            }
        };
        if self.config.forbid_live {
            return forbidden_receipt(fields(vec![
                ("profile", json!("silent")),
                ("set_result", Value::Null),
                ("after", Value::Null),
            ]));
        }
        if self.has_external_fan_lock() {
            emit("[max] external thermalforge-max.lock held; skipping reset to auto.");
            return object(vec![
                ("ok", json!(true)),
                ("preserved", json!(true)),
                ("external_fan_lock", json!(true)),
                ("profile", json!("performance")),
                ("set_result", Value::Null),
                ("after", Value::Null),
                ("message", json!(LOCK_HELD)),
            ]);
        }
        let cancelled = |set_result: Value| {
            object(vec![
                ("ok", json!(false)),
                ("cancelled", json!(true)),
                ("profile", json!("silent")),
                ("set_result", set_result),
                ("after", Value::Null),
                ("message", json!("fan restore cancelled after detach")),
            ])
        };
        if hw_op_fenced() {
            return cancelled(Value::Null);
        }
        emit("[max] restoring fans to Apple auto curve...");
        let set_result = suppress_nested_audit(|| self.set_thermal_profile(Profile::Silent, false));
        if hw_op_fenced() {
            return cancelled(set_result);
        }
        let set_ok = py_truthy(field(&set_result, "ok"));
        let deadline = Instant::now() + opts.settle_timeout;
        let mut after = self.fan_summary();
        while set_ok && !summary_indicates_auto(&after) {
            if Instant::now() >= deadline || hw_op_fenced() {
                break;
            }
            thread::sleep(opts.poll.max(Duration::from_millis(100)));
            after = self.fan_summary();
        }
        let ok = set_ok && summary_indicates_auto(&after);
        let receipt = command_receipt(&set_result);
        let (rpm_after, mode_after) = summary_rpm_and_mode(Some(&after));
        if !py_truthy(field(&set_result, "forbidden"))
            && !py_truthy(field(&set_result, "cancelled"))
        {
            self.audit_verified(
                "thermal.restore_thermal_profile_verified",
                "auto",
                receipt,
                None,
                rpm_after,
                if ok {
                    Some("auto")
                } else {
                    mode_after.as_deref()
                },
            );
        }
        let message = if ok {
            "fan profile restored"
        } else {
            "fan restore was attempted but not verified"
        };
        if ok {
            emit("[max] fans restored: mode=auto");
        } else {
            emit(&format!("[max] WARNING: {message}"));
        }
        object(vec![
            ("ok", json!(ok)),
            ("profile", json!("silent")),
            ("set_result", set_result),
            ("after", after),
            ("message", json!(message)),
        ])
    }
}
