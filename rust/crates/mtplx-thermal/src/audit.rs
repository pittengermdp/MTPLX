//! The JSONL fan audit log, the UTC timestamp, the two thread-local flags and
//! the summary helpers: Python's `append_thermal_control_log`,
//! `_suppress_nested_thermal_audit`, `_thermal_audit_suppressed`, `_hw_fence`,
//! `_hw_op_fenced`, `_command_uses_sudo`, `_attempt_rc` and
//! `_summary_rpm_and_mode`.
//!
//! Rounding follows Python's `round`: ties go to the even neighbour, which is
//! `f64::round_ties_even`.

use std::cell::{Cell, RefCell};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Map, Number, Value};

use crate::Config;
use crate::probe::base_name;

/// One audit record's fields, as Python's `append_thermal_control_log` takes
/// them.
#[derive(Debug, Clone)]
pub struct AuditEntry<'a> {
    /// Who asked for the mutation.
    pub caller: &'a str,
    /// What the mutation did.
    pub action: &'a str,
    /// Whether the command ran under `sudo`.
    pub use_sudo: bool,
    /// The probe's return code, if the probe reported one.
    pub rc: Option<i64>,
    /// Fan rpm before the mutation.
    pub rpm_before: Option<f64>,
    /// Fan rpm after the mutation.
    pub rpm_after: Option<f64>,
    /// Temperature in degrees Celsius after the mutation.
    pub temp_c: Option<f64>,
    /// The fan mode after the mutation, if any.
    pub mode_after: Option<&'a str>,
    /// Extra record keys, added when their key is not already present.
    pub extra: Option<&'a Map<String, Value>>,
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 to
/// `(year, month, day)`.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146_096]
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// `YYYY-MM-DDTHH:MM:SSZ` for `unix_secs` in UTC, as Python's
/// `time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())`.
#[must_use]
pub fn utc_timestamp(unix_secs: u64) -> String {
    let (year, month, day) = civil_from_days((unix_secs / 86_400).cast_signed());
    let seconds_of_day = unix_secs % 86_400;
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        seconds_of_day / 3_600,
        (seconds_of_day % 3_600) / 60,
        seconds_of_day % 60
    )
}

/// Python's `append_thermal_control_log`: append one single-line JSONL
/// record for a real fan-control mutation, and report whether it was written.
///
/// Skips writing when `MTPLX_THERMALFORGE_FORBID_LIVE` is set unless the log
/// path was redirected.
#[must_use]
pub fn append_control_log(config: &Config, entry: &AuditEntry<'_>) -> bool {
    let (path, redirected) = config.control_log_path();
    if config.forbid_live && !redirected {
        return false;
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs());
    let mut record = Map::new();
    record.insert("ts_utc".to_string(), Value::String(utc_timestamp(now)));
    record.insert(
        "caller".to_string(),
        Value::String(entry.caller.to_string()),
    );
    record.insert(
        "action".to_string(),
        Value::String(entry.action.to_string()),
    );
    record.insert("use_sudo".to_string(), Value::Bool(entry.use_sudo));
    record.insert(
        "rc".to_string(),
        entry
            .rc
            .map_or(Value::Null, |rc| Value::Number(Number::from(rc))),
    );
    record.insert("rpm_before".to_string(), clean_rpm(entry.rpm_before));
    record.insert("rpm_after".to_string(), clean_rpm(entry.rpm_after));
    record.insert("temp_c".to_string(), clean_temp(entry.temp_c));
    record.insert(
        "mode_after".to_string(),
        entry
            .mode_after
            .map_or(Value::Null, |mode| Value::String(mode.to_string())),
    );
    if let Some(extra) = entry.extra {
        for (key, value) in extra {
            if !record.contains_key(key) {
                record.insert(key.clone(), value.clone());
            }
        }
    }
    write_record(&path, &record)
}

/// Python's `int(round(value))` for a finite `value`: ties to even. A value
/// past `i64` saturates, where Python's integer would grow.
#[expect(
    clippy::cast_possible_truncation,
    reason = "rpm values are far inside i64; `as` saturates past it"
)]
pub(crate) fn round_i64(value: f64) -> i64 {
    value.round_ties_even() as i64
}

/// Python's `float(n)` of an integer: the nearest `f64`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Python's float() rounds a large integer the same way"
)]
pub(crate) fn int_f64(value: i64) -> f64 {
    value as f64
}

/// Python's `int(round(float(rpm)))` for a finite value, else `null`.
fn clean_rpm(rpm: Option<f64>) -> Value {
    rpm.filter(|value| value.is_finite())
        .map_or(Value::Null, |value| {
            Value::Number(Number::from(round_i64(value)))
        })
}

/// Python's `round(float(temp_c), 2)` for a finite value, else `null`.
fn clean_temp(temp_c: Option<f64>) -> Value {
    temp_c
        .filter(|value| value.is_finite())
        .and_then(|value| Number::from_f64((value * 100.0).round_ties_even() / 100.0))
        .map_or(Value::Null, Value::Number)
}

/// Create the parent directories and append the compact record plus a
/// newline; any I/O error is `false`.
fn write_record(path: &Path, record: &Map<String, Value>) -> bool {
    let Ok(line) = serde_json::to_string(record) else {
        return false;
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && std::fs::create_dir_all(parent).is_err()
    {
        return false;
    }
    let Ok(mut file) = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
    else {
        return false;
    };
    file.write_all(line.as_bytes()).is_ok() && file.write_all(b"\n").is_ok()
}

thread_local! {
    static AUDIT_DEPTH: Cell<u32> = const { Cell::new(0) };
    static FENCE: RefCell<Option<FencePredicate>> = const { RefCell::new(None) };
}

/// Run `f` with nested thermal audit suppressed, as Python's
/// `_suppress_nested_thermal_audit`: the depth counter goes back even when
/// `f` panics.
pub fn suppress_nested_audit<R>(f: impl FnOnce() -> R) -> R {
    struct DepthGuard;
    impl Drop for DepthGuard {
        fn drop(&mut self) {
            AUDIT_DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
        }
    }
    AUDIT_DEPTH.with(|depth| depth.set(depth.get().saturating_add(1)));
    let _guard = DepthGuard;
    f()
}

/// Whether nested thermal audit is suppressed on this thread, as Python's
/// `_thermal_audit_suppressed`.
#[must_use]
pub fn audit_suppressed() -> bool {
    AUDIT_DEPTH.with(|depth| depth.get() > 0)
}

/// A predicate telling whether hardware operations on this thread are fenced.
pub type FencePredicate = Arc<dyn Fn() -> bool + Send + Sync>;

/// Run `f` with `predicate` installed as this thread's hardware-op fence, as
/// Python's `_hw_fence`: the previous predicate is restored afterwards, even
/// when `f` panics.
pub fn with_hw_fence<R>(predicate: FencePredicate, f: impl FnOnce() -> R) -> R {
    struct RestoreGuard(Option<FencePredicate>);
    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            let previous = self.0.take();
            FENCE.with(|cell| *cell.borrow_mut() = previous);
        }
    }
    let previous = FENCE.with(|cell| cell.replace(Some(predicate)));
    let _restore = RestoreGuard(previous);
    f()
}

/// Whether a hardware operation on this thread is fenced, as Python's
/// `_hw_op_fenced`.
#[must_use]
pub fn hw_op_fenced() -> bool {
    FENCE.with(|cell| cell.borrow().as_ref().is_some_and(|predicate| predicate()))
}

/// Python's `_command_uses_sudo`: a non-empty array whose first item's file
/// name is `sudo`.
#[must_use]
pub fn command_uses_sudo(command: &Value) -> bool {
    command
        .as_array()
        .and_then(|items| items.first())
        .and_then(Value::as_str)
        .is_some_and(|head| base_name(head) == "sudo")
}

/// Python truthiness of a JSON value: `true`, non-zero numbers, non-empty
/// strings, arrays and objects are truthy.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|raw| raw != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

/// Python's `_attempt_rc`: an object's integer `returncode` (JSON booleans do
/// not count); else when the object has key `ok`, `Some(0)` when `ok` is
/// truthy and `Some(1)` otherwise; else `Some(0)` when `fallback_ok`, else
/// `None`.
#[must_use]
pub fn attempt_rc(attempt: Option<&Value>, fallback_ok: bool) -> Option<i64> {
    let Some(Value::Object(map)) = attempt else {
        return if fallback_ok { Some(0) } else { None };
    };
    if let Some(code) = map.get("returncode").and_then(Value::as_i64) {
        return Some(code);
    }
    if map.contains_key("ok") {
        return Some(i64::from(!map.get("ok").is_some_and(truthy)));
    }
    if fallback_ok { Some(0) } else { None }
}

/// A fan's `actual_rpm`: a finite number that is not a JSON boolean, rounded
/// with `round_ties_even` as Python's `int(round(float(ac)))`.
fn finite_rpm(raw: &Value) -> Option<i64> {
    if raw.is_boolean() {
        return None;
    }
    let value = raw.as_f64()?;
    if !value.is_finite() {
        return None;
    }
    Some(round_i64(value))
}

/// The mean of the fans' rounded rpm values, or the summary's first valid
/// `actual_max_rpm`/`max_rpm`, rounded with `round_ties_even`.
fn summary_rpm(map: &Map<String, Value>, actuals: &[i64]) -> Option<i64> {
    if !actuals.is_empty() {
        let total = int_f64(actuals.iter().sum::<i64>());
        let count = int_f64(i64::try_from(actuals.len()).unwrap_or(i64::MAX));
        return Some(round_i64(total / count));
    }
    for key in ["actual_max_rpm", "max_rpm"] {
        if let Some(raw) = map.get(key)
            && !raw.is_boolean()
            && let Some(value) = raw.as_f64()
        {
            return Some(round_i64(value));
        }
    }
    None
}

/// `manual` when any fan mode is outside Python's auto-mode set, else `auto`.
fn summary_mode(modes: &[String]) -> Option<String> {
    const AUTO_MODES: [&str; 4] = ["auto", "automatic", "default", "system"];
    if modes.is_empty() {
        return None;
    }
    if modes
        .iter()
        .any(|mode| !AUTO_MODES.contains(&mode.as_str()))
    {
        Some("manual".to_string())
    } else {
        Some("auto".to_string())
    }
}

/// Python's `_summary_rpm_and_mode`: the mean fan rpm and the overall fan
/// mode of a status summary.
#[must_use]
pub fn summary_rpm_and_mode(summary: Option<&Value>) -> (Option<i64>, Option<String>) {
    let Some(Value::Object(map)) = summary else {
        return (None, None);
    };
    if !map.get("ok").is_some_and(truthy) {
        return (None, None);
    }
    let mut actuals: Vec<i64> = Vec::new();
    let mut modes: Vec<String> = Vec::new();
    if let Some(Value::Array(fans)) = map.get("fans") {
        for fan in fans {
            let Value::Object(fan_map) = fan else {
                continue;
            };
            if let Some(raw) = fan_map.get("actual_rpm")
                && let Some(rpm) = finite_rpm(raw)
            {
                actuals.push(rpm);
            }
            if let Some(Value::String(mode)) = fan_map.get("mode") {
                let mode = mode.trim().to_lowercase();
                if !mode.is_empty() {
                    modes.push(mode);
                }
            }
        }
    }
    (summary_rpm(map, &actuals), summary_mode(&modes))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use serde_json::{Map, Value, json};

    use super::{
        AuditEntry, FencePredicate, append_control_log, attempt_rc, audit_suppressed,
        command_uses_sudo, hw_op_fenced, summary_rpm_and_mode, suppress_nested_audit,
        utc_timestamp, with_hw_fence,
    };
    use crate::Config;

    fn config_from(entries: &[(&str, &str)]) -> Config {
        let map: HashMap<String, String> = entries
            .iter()
            .map(|(key, value)| ((*key).to_string(), (*value).to_string()))
            .collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    fn entry<'a>(caller: &'a str, action: &'a str) -> AuditEntry<'a> {
        AuditEntry {
            caller,
            action,
            use_sudo: false,
            rc: None,
            rpm_before: None,
            rpm_after: None,
            temp_c: None,
            mode_after: None,
            extra: None,
        }
    }

    #[test]
    fn utc_timestamp_matches_python_gmtime() {
        assert_eq!(utc_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_timestamp(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_timestamp(1_765_670_399), "2025-12-13T23:59:59Z");
        assert_eq!(utc_timestamp(4_102_444_800), "2100-01-01T00:00:00Z");
    }

    #[test]
    fn control_log_writes_one_compact_ordered_line() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = dir.path().join("nested").join("thermal-control.log");
        let config = config_from(&[("MTPLX_THERMAL_CONTROL_LOG", log.to_str().expect("utf-8"))]);
        let mut extra = Map::new();
        extra.insert("profile".to_string(), json!("max"));
        // An extra key already in the record is skipped, not overwritten.
        extra.insert("caller".to_string(), json!("other"));
        let audit = AuditEntry {
            caller: "api",
            action: "max",
            use_sudo: true,
            rc: Some(3),
            rpm_before: Some(2400.5),
            rpm_after: Some(2401.5),
            temp_c: Some(71.456),
            mode_after: Some("max"),
            extra: Some(&extra),
        };
        assert!(append_control_log(&config, &audit));
        let text = std::fs::read_to_string(&log).expect("read log");
        assert!(text.ends_with('\n'));
        assert_eq!(text.lines().count(), 1);
        let record: Value = serde_json::from_str(text.trim_end()).expect("parse record");
        let record = record.as_object().expect("object");
        let keys: Vec<&str> = record.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            vec![
                "ts_utc",
                "caller",
                "action",
                "use_sudo",
                "rc",
                "rpm_before",
                "rpm_after",
                "temp_c",
                "mode_after",
                "profile",
            ]
        );
        assert_eq!(record["caller"], json!("api"));
        assert_eq!(record["use_sudo"], json!(true));
        assert_eq!(record["rc"], json!(3));
        // Python's round is banker's rounding: 2400.5 -> 2400, 2401.5 -> 2402.
        assert_eq!(record["rpm_before"], json!(2400));
        assert_eq!(record["rpm_after"], json!(2402));
        assert_eq!(record["temp_c"], json!(71.46));
        assert_eq!(record["profile"], json!("max"));
    }

    #[test]
    fn forbid_live_skips_the_unredirected_log_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        std::fs::create_dir(&home).expect("mkdir home");
        let home_str = home.to_str().expect("utf-8");
        let audit = entry("api", "max");
        let config = config_from(&[("HOME", home_str), ("MTPLX_THERMALFORGE_FORBID_LIVE", "1")]);
        assert!(!append_control_log(&config, &audit));
        assert!(
            !home
                .join(".mtplx")
                .join("logs")
                .join("thermal-control.log")
                .exists()
        );
        let redirected = config_from(&[
            ("HOME", home_str),
            ("MTPLX_THERMALFORGE_FORBID_LIVE", "1"),
            ("MTPLX_THERMAL_CONTROL_LOG", "~/audit.jsonl"),
        ]);
        assert!(append_control_log(&redirected, &audit));
        assert!(home.join("audit.jsonl").exists());
    }

    #[test]
    fn hw_fence_nesting_restores_the_outer_predicate() {
        assert!(!hw_op_fenced());
        let always: FencePredicate = Arc::new(|| true);
        let never: FencePredicate = Arc::new(|| false);
        with_hw_fence(Arc::clone(&always), || {
            assert!(hw_op_fenced());
            with_hw_fence(Arc::clone(&never), || {
                assert!(!hw_op_fenced());
            });
            assert!(hw_op_fenced());
        });
        assert!(!hw_op_fenced());
    }

    #[test]
    fn nested_audit_suppression_counts_depth() {
        assert!(!audit_suppressed());
        suppress_nested_audit(|| {
            assert!(audit_suppressed());
            suppress_nested_audit(|| {
                assert!(audit_suppressed());
            });
            assert!(audit_suppressed());
        });
        assert!(!audit_suppressed());
    }

    #[test]
    fn command_uses_sudo_reads_the_first_item() {
        assert!(command_uses_sudo(&json!(["/usr/bin/sudo", "-n", "x"])));
        assert!(command_uses_sudo(&json!(["sudo"])));
        assert!(!command_uses_sudo(&json!(["thermalforge", "max"])));
        assert!(!command_uses_sudo(&json!([])));
        assert!(!command_uses_sudo(&json!("sudo")));
    }

    #[test]
    fn attempt_rc_follows_python() {
        assert_eq!(attempt_rc(Some(&json!({"returncode": 3})), false), Some(3));
        // A JSON boolean is not an integer returncode.
        assert_eq!(attempt_rc(Some(&json!({"returncode": true})), false), None);
        assert_eq!(attempt_rc(Some(&json!({"ok": true})), false), Some(0));
        assert_eq!(attempt_rc(Some(&json!({"ok": false})), false), Some(1));
        assert_eq!(attempt_rc(Some(&json!({"ok": "yes"})), false), Some(0));
        assert_eq!(attempt_rc(Some(&json!({"other": 1})), true), Some(0));
        assert_eq!(attempt_rc(Some(&json!({"other": 1})), false), None);
        assert_eq!(attempt_rc(None, true), Some(0));
        assert_eq!(attempt_rc(None, false), None);
    }

    #[test]
    fn summary_rpm_and_mode_averages_and_detects_manual() {
        let summary = json!({
            "ok": true,
            "fans": [
                {"actual_rpm": 2315, "mode": "auto"},
                {"actual_rpm": 2290, "mode": "auto"},
            ],
        });
        // Python: int(round((2315 + 2290) / 2)) is 2302 — round is banker's
        // rounding, so the tie 2302.5 goes to the even neighbour.
        assert_eq!(
            summary_rpm_and_mode(Some(&summary)),
            (Some(2302), Some("auto".to_string()))
        );
        let manual = json!({
            "ok": true,
            "fans": [
                {"actual_rpm": 2315, "mode": "auto"},
                {"actual_rpm": 2290, "mode": "manual"},
            ],
        });
        assert_eq!(
            summary_rpm_and_mode(Some(&manual)).1.as_deref(),
            Some("manual")
        );
        assert_eq!(summary_rpm_and_mode(None), (None, None));
        assert_eq!(
            summary_rpm_and_mode(Some(&json!({"ok": false, "fans": []}))),
            (None, None)
        );
        let no_fans = json!({"ok": true, "actual_max_rpm": 3900.4});
        assert_eq!(summary_rpm_and_mode(Some(&no_fans)), (Some(3900), None));
    }
}
