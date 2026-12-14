//! Intermediate fan speeds: the port of `mtplx/thermal.py`'s
//! `_clamped_fan_target_rpm`, `_verify_rpm_target`, `wait_for_rpm_target` and
//! `set_fan_rpm`.
//!
//! `set_fan_rpm` tries the daemon socket `set <rpm>`, then `sudo -n
//! thermalforge set <rpm>`, then `thermalforge set <rpm>`, and verifies each
//! accepted write against every fan's clamped target. When a write was
//! accepted but never verified, it rolls the fans back to Apple's curve, so
//! they are never left pinned in manual mode.

use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::audit::{
    AuditEntry, append_control_log, attempt_rc, command_uses_sudo, hw_op_fenced, int_f64, trunc_i64,
};
use crate::control::{FAN_RESTORE_VERIFY_TIMEOUT, fan_max_capacity, ok_fans};
use crate::probe::{forbidden_receipt, run_probe};
use crate::status::int_or_none;
use crate::verified::RestoreOptions;
use crate::{Thermal, py_str, py_truthy, socket};

/// How long an rpm write may take to show in the fan rows.
pub const FAN_RPM_VERIFY_TIMEOUT: Duration = Duration::from_millis(1500);

/// How often the fan rows are read while verifying a write.
pub const FAN_RPM_VERIFY_POLL: Duration = Duration::from_millis(150);

/// The lowest rpm a write asks for.
pub const MIN_TARGET_RPM: i64 = 1000;

/// How long a CLI write may run.
const CLI_TIMEOUT: Duration = Duration::from_secs(15);

/// How long a daemon write waits.
const SOCKET_TIMEOUT: Duration = Duration::from_secs(3);

/// The fan modes that mean Apple's automatic curve.
const AUTO_FAN_MODES: [&str; 4] = ["auto", "automatic", "default", "system"];

/// How an rpm write runs and verifies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RpmOptions {
    /// Report the command without sending it.
    pub dry_run: bool,
    /// How long a write may take to show in the fan rows.
    pub verify_timeout: Duration,
    /// How often the rows are read meanwhile.
    pub verify_poll: Duration,
}

impl Default for RpmOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            verify_timeout: FAN_RPM_VERIFY_TIMEOUT,
            verify_poll: FAN_RPM_VERIFY_POLL,
        }
    }
}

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

/// The setpoint a fan ends at once `ThermalForge` clamps `target_rpm` to its
/// hardware envelope.
#[must_use]
pub fn clamped_fan_target_rpm(fan: &Value, target_rpm: i64) -> i64 {
    let mut expected = target_rpm;
    let min_capacity = field(fan, "min_capacity_rpm");
    let low = if py_truthy(min_capacity) {
        int_or_none(min_capacity)
    } else {
        int_or_none(field(field(fan, "raw"), "min_rpm"))
    };
    if let Some(low) = low.filter(|low| *low > 0) {
        expected = expected.max(low);
    }
    if let Some(high) = fan_max_capacity(fan).filter(|high| *high > 0) {
        expected = expected.min(high);
    }
    expected
}

/// Whether every fan reports a manual mode at its clamped target, within
/// 12% (at least 250 rpm).
#[must_use]
pub fn verify_rpm_target(summary: &Value, target_rpm: i64) -> bool {
    let Some(fans) = ok_fans(summary).filter(|fans| !fans.is_empty()) else {
        return false;
    };
    fans.iter().all(|fan| {
        let mode = field(fan, "mode");
        let mode = if py_truthy(mode) {
            py_str(mode).trim().to_lowercase()
        } else {
            String::new()
        };
        if AUTO_FAN_MODES.contains(&mode.as_str()) {
            return false;
        }
        let Some(target) = int_or_none(field(fan, "target_rpm")) else {
            return false;
        };
        let expected = clamped_fan_target_rpm(fan, target_rpm);
        let tolerance = 250.max(trunc_i64(0.12 * int_f64(expected)));
        (target - expected).abs() <= tolerance
    })
}

impl Thermal {
    /// Poll the fan rows until every fan shows `target_rpm` in manual mode,
    /// or `timeout` passes (or a detach fences hardware work).
    #[must_use]
    pub fn wait_for_rpm_target(&self, target_rpm: i64, timeout: Duration, poll: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if hw_op_fenced() {
                return false;
            }
            if verify_rpm_target(&self.fan_summary(), target_rpm) {
                return true;
            }
            let now = Instant::now();
            if now >= deadline || hw_op_fenced() {
                return false;
            }
            thread::sleep(poll.max(Duration::from_millis(50)).min(deadline - now));
        }
    }

    /// One `set_fan_rpm` audit line.
    fn audit_rpm(
        &self,
        action: &str,
        use_sudo: bool,
        rc: Option<i64>,
        rpm_after: Option<i64>,
        mode_after: Option<&str>,
    ) {
        let _ = append_control_log(
            &self.config,
            &AuditEntry {
                caller: "thermal.set_fan_rpm",
                action,
                use_sudo,
                rc,
                rpm_before: None,
                rpm_after: rpm_after.map(int_f64),
                temp_c: None,
                mode_after,
                extra: None,
            },
        );
    }

    /// Python's `set_fan_rpm`: pin every fan at `rpm` (at least 1000) and
    /// verify it, rolling back to Apple's curve when a write was accepted
    /// but never verified.
    #[must_use]
    #[expect(
        clippy::too_many_lines,
        reason = "Python's set_fan_rpm, branch for branch"
    )]
    pub fn set_fan_rpm(&self, rpm: i64, opts: &RpmOptions) -> Value {
        let target_rpm = MIN_TARGET_RPM.max(rpm);
        if !opts.dry_run && self.config.forbid_live {
            return forbidden_receipt(
                [
                    ("rpm", json!(target_rpm)),
                    ("dry_run", json!(false)),
                    ("hw_mutated", json!(false)),
                    ("restore", Value::Null),
                    ("restore_verified", json!(true)),
                    ("detection", Value::Null),
                    ("attempts", json!([])),
                ]
                .into_iter()
                .map(|(key, value)| (key.to_owned(), value))
                .collect(),
            );
        }
        if !opts.dry_run && self.has_external_fan_lock() {
            return object(vec![
                ("ok", json!(true)),
                ("preserved", json!(true)),
                ("external_fan_lock", json!(true)),
                ("rpm", json!(target_rpm)),
                ("dry_run", json!(false)),
                ("hw_mutated", json!(false)),
                ("restore", Value::Null),
                ("restore_verified", json!(true)),
                ("detection", Value::Null),
                ("attempts", json!([])),
                (
                    "message",
                    json!("external thermalforge-max.lock held; fans kept at max"),
                ),
            ]);
        }
        let detection = self.resolve_live_detection(self.detect());
        let selected = field(&detection, "selected").clone();
        if !py_truthy(&selected) || py_str(field(&selected, "kind")) != "thermalforge" {
            return object(vec![
                ("ok", json!(false)),
                ("unsupported_controller", json!(true)),
                ("rpm", json!(target_rpm)),
                ("dry_run", json!(opts.dry_run)),
                ("hw_mutated", json!(false)),
                ("restore", Value::Null),
                ("restore_verified", json!(true)),
                ("detection", detection),
                ("attempts", json!([])),
                (
                    "message",
                    json!("ThermalForge is required to set intermediate fan RPM."),
                ),
            ]);
        }
        let path_value = field(&selected, "path");
        let path = if py_truthy(path_value) {
            py_str(path_value).trim().to_owned()
        } else {
            String::new()
        };
        let rpm_text = target_rpm.to_string();
        let commands: Vec<Vec<String>> = if path.is_empty() {
            Vec::new()
        } else {
            vec![
                vec![
                    "sudo".to_owned(),
                    "-n".to_owned(),
                    path.clone(),
                    "set".to_owned(),
                    rpm_text.clone(),
                ],
                vec![path, "set".to_owned(), rpm_text],
            ]
        };
        if opts.dry_run {
            let command = commands.first().map_or_else(
                || json!([socket::DAEMON_COMMAND_LABEL, format!("set {target_rpm}")]),
                |command| json!(command),
            );
            return object(vec![
                ("ok", json!(true)),
                ("rpm", json!(target_rpm)),
                ("dry_run", json!(true)),
                ("hw_mutated", json!(false)),
                ("restore", Value::Null),
                ("restore_verified", json!(true)),
                ("detection", detection),
                ("command", command),
                ("attempts", json!([])),
            ]);
        }
        let cancelled = |mutated: bool, attempts: &[Value], message: &str| {
            object(vec![
                ("ok", json!(false)),
                ("cancelled", json!(true)),
                ("rpm", json!(target_rpm)),
                ("dry_run", json!(false)),
                ("hw_mutated", json!(mutated)),
                ("restore", Value::Null),
                ("restore_verified", json!(false)),
                ("detection", detection.clone()),
                ("attempts", Value::Array(attempts.to_vec())),
                ("message", json!(message)),
            ])
        };
        let verified_answer = |command: Value, attempts: &[Value]| {
            object(vec![
                ("ok", json!(true)),
                ("rpm", json!(target_rpm)),
                ("dry_run", json!(false)),
                ("hw_mutated", json!(true)),
                ("restore", Value::Null),
                ("restore_verified", json!(false)),
                ("detection", detection.clone()),
                ("command", command),
                ("attempts", Value::Array(attempts.to_vec())),
            ])
        };
        let action = format!("set:{target_rpm}");
        let mut attempts: Vec<Value> = Vec::new();
        let mut wrote_manual = false;
        if hw_op_fenced() {
            return cancelled(false, &attempts, "fan RPM write cancelled after detach");
        }
        if let Some(sock_res) =
            socket::send(&self.config, &format!("set {target_rpm}"), SOCKET_TIMEOUT)
        {
            let ok = py_truthy(field(&sock_res, "ok"));
            let command = field(&sock_res, "command").clone();
            attempts.push(sock_res);
            if ok {
                wrote_manual = true;
                if hw_op_fenced() {
                    return cancelled(
                        wrote_manual,
                        &attempts,
                        "fan RPM verification cancelled after detach",
                    );
                }
                let verified =
                    self.wait_for_rpm_target(target_rpm, opts.verify_timeout, opts.verify_poll);
                if let Some(Value::Object(last)) = attempts.last_mut() {
                    last.insert("verified".to_owned(), json!(verified));
                }
                if verified {
                    self.audit_rpm(&action, false, Some(0), Some(target_rpm), Some("manual"));
                    return verified_answer(command, &attempts);
                }
            }
        }
        for command in &commands {
            if hw_op_fenced() {
                return cancelled(
                    wrote_manual,
                    &attempts,
                    "fan RPM retry cancelled after detach",
                );
            }
            let result = run_probe(&self.config, command, CLI_TIMEOUT);
            let ok = py_truthy(field(&result, "ok"));
            attempts.push(result);
            if ok {
                wrote_manual = true;
                if hw_op_fenced() {
                    return cancelled(
                        wrote_manual,
                        &attempts,
                        "fan RPM verification cancelled after detach",
                    );
                }
                let verified =
                    self.wait_for_rpm_target(target_rpm, opts.verify_timeout, opts.verify_poll);
                if let Some(Value::Object(last)) = attempts.last_mut() {
                    last.insert("verified".to_owned(), json!(verified));
                }
                if verified {
                    let command_value = json!(command);
                    self.audit_rpm(
                        &action,
                        command_uses_sudo(&command_value),
                        attempt_rc(attempts.last(), true),
                        Some(target_rpm),
                        Some("manual"),
                    );
                    return verified_answer(command_value, &attempts);
                }
            }
        }
        let mut restore = Value::Null;
        let mut restore_verified = !wrote_manual;
        if wrote_manual {
            if hw_op_fenced() {
                return cancelled(
                    wrote_manual,
                    &attempts,
                    "fan RPM fallback auto restore cancelled after detach",
                );
            }
            let settle_timeout = FAN_RESTORE_VERIFY_TIMEOUT
                .min(Duration::from_millis(500).max(opts.verify_timeout * 2));
            restore = self.restore_thermal_profile_verified(
                &RestoreOptions {
                    settle_timeout,
                    poll: Duration::from_millis(100).max(opts.verify_poll),
                },
                None,
            );
            restore_verified = py_truthy(field(&restore, "ok"));
        }
        if let Some(last) = attempts.last() {
            let command = if last.is_object() {
                field(last, "command")
            } else {
                &Value::Null
            };
            self.audit_rpm(
                &action,
                command_uses_sudo(command),
                attempt_rc(Some(last), false),
                None,
                (wrote_manual && restore_verified).then_some("auto"),
            );
        }
        object(vec![
            ("ok", json!(false)),
            ("rpm", json!(target_rpm)),
            ("dry_run", json!(false)),
            ("hw_mutated", json!(wrote_manual)),
            ("restore", restore),
            ("restore_verified", json!(restore_verified)),
            ("detection", detection),
            ("attempts", Value::Array(attempts)),
            (
                "message",
                json!(format!(
                    "ThermalForge could not set fan speed to {target_rpm} RPM."
                )),
            ),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_clamp_to_the_fan_envelope() {
        let fan = json!({"raw": {"min_rpm": 1350}, "max_capacity_rpm": 5349});
        assert_eq!(clamped_fan_target_rpm(&fan, 1000), 1350);
        assert_eq!(clamped_fan_target_rpm(&fan, 9000), 5349);
        assert_eq!(clamped_fan_target_rpm(&fan, 3000), 3000);
    }

    #[test]
    fn a_target_verifies_only_on_manual_fans_near_it() {
        let summary = |modes: [&str; 2], target: i64| {
            json!({"ok": true, "fans": [
                {"mode": modes[0], "target_rpm": target, "raw": {"min_rpm": 1350}},
                {"mode": modes[1], "target_rpm": target, "raw": {"min_rpm": 1350}},
            ]})
        };
        assert!(verify_rpm_target(
            &summary(["manual", "manual"], 3100),
            3100
        ));
        assert!(!verify_rpm_target(&summary(["manual", "auto"], 3100), 3100));
        assert!(!verify_rpm_target(
            &summary(["manual", "manual"], 1000),
            1000
        ));
    }
}
