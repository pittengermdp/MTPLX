//! Status reading: Python's `_int_or_none`, `_status_command_candidates`,
//! `thermal_status`, `fan_summary` and `soc_temperature_c`.
//!
//! Programs run only through [`run_probe`] and the daemon only through
//! [`socket`], so a `Config`'s search path and socket paths decide
//! everything these functions see.

use std::time::Duration;

use serde_json::{Map, Value, json};

use crate::{Thermal, py_str, py_truthy, run_probe, socket};

/// The timeout every status probe and socket send gets, as Python's
/// `_run_probe` and `_daemon_socket_send` defaults.
const STATUS_TIMEOUT: Duration = Duration::from_secs(3);

/// Python's `float(value)`: `None` for null, 1.0 or 0.0 for a bool, the
/// number for a JSON number, a trimmed string parsed as a float, and `None`
/// for anything else (an array, an object, an unparsable string). A
/// non-finite string such as `"nan"` parses; the caller's range check drops
/// it.
fn float_of(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse().ok(),
        Value::Null | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python's `float(value)` where it matters: the parsing behind
/// [`int_or_none`], without a range check; `None` only for what Python's
/// `float` rejects.
#[must_use]
pub fn float_or_none(value: &Value) -> Option<f64> {
    float_of(value)
}

/// Python's `int(float(value))`, truncated toward zero: `None` for null, 1
/// or 0 for a bool, the truncated number for a number, a trimmed string
/// parsed as a number, and `None` for anything else. A non-finite float
/// (Python's `OverflowError` or `ValueError`) and a value too large for an
/// `i64` both give `None`.
#[must_use]
pub fn int_or_none(value: &Value) -> Option<i64> {
    let parsed = float_of(value)?;
    if !parsed.is_finite() {
        return None;
    }
    let truncated = parsed.trunc();
    // An integral float's `Display` is its exact digits, so `parse` is the
    // conversion: it fails exactly when `i64` cannot hold the value, and
    // `-0` parses as the 0 Python's `int` gives.
    truncated.to_string().parse().ok()
}

/// Python's `_status_command_candidates`: no commands when the tool's `path`
/// is missing, null or blank; `[[path, "status"]]` for `thermalforge`, else
/// the four TG Pro commands in Python's order.
#[must_use]
pub fn status_command_candidates(tool: &Value) -> Vec<Vec<String>> {
    let path = tool
        .get("path")
        .filter(|value| py_truthy(value))
        .map_or_else(String::new, py_str);
    let path = path.trim();
    if path.is_empty() {
        return Vec::new();
    }
    let kind = tool.get("kind").map_or_else(String::new, py_str);
    if kind == "thermalforge" {
        return vec![vec![path.to_owned(), "status".to_owned()]];
    }
    vec![
        vec![path.to_owned(), "status".to_owned(), "--json".to_owned()],
        vec![path.to_owned(), "status".to_owned()],
        vec![path.to_owned(), "sensors".to_owned(), "--json".to_owned()],
        vec![path.to_owned(), "sensors".to_owned()],
    ]
}

/// The attempt dict Python's `thermal_status` builds from a daemon socket
/// answer, and whether that attempt is ok: the reply ok, its protocol
/// `framed_v1` and a status JSON text. `status_json` comes from the payload's
/// `statusJSON`, else the `response` when the reply is ok and the response,
/// left-trimmed, starts with `{`.
fn socket_status_attempt(sock_res: &Value) -> (Value, bool) {
    let payload = sock_res.get("payload").filter(|value| value.is_object());
    let status_json = payload
        .and_then(|map| map.get("statusJSON"))
        .filter(|value| !value.is_null());
    let reply_ok = sock_res.get("ok").is_some_and(py_truthy);
    let response = sock_res
        .get("response")
        .filter(|value| py_truthy(value))
        .map_or_else(String::new, py_str);
    let status_json: Option<Value> = match status_json {
        Some(text) => Some(text.clone()),
        None if reply_ok && response.trim_start().starts_with('{') => {
            Some(Value::String(response.clone()))
        }
        None => None,
    };
    let sock_ok = reply_ok
        && sock_res.get("protocol").and_then(Value::as_str) == Some("framed_v1")
        && status_json.is_some();
    let mut attempt = Map::new();
    attempt.insert(
        "command".to_owned(),
        sock_res.get("command").cloned().unwrap_or(Value::Null),
    );
    attempt.insert("returncode".to_owned(), json!(i64::from(!sock_ok)));
    attempt.insert(
        "stdout".to_owned(),
        Value::String(status_json.map_or_else(String::new, |text| py_str(&text))),
    );
    attempt.insert(
        "stderr".to_owned(),
        Value::String(if sock_ok {
            String::new()
        } else {
            response.clone()
        }),
    );
    attempt.insert("ok".to_owned(), Value::Bool(sock_ok));
    attempt.insert(
        "protocol".to_owned(),
        sock_res.get("protocol").cloned().unwrap_or(Value::Null),
    );
    attempt.insert(
        "socket_path".to_owned(),
        sock_res.get("socket_path").cloned().unwrap_or(Value::Null),
    );
    (Value::Object(attempt), sock_ok)
}

/// The smallest value of `values`, `None` when it is empty.
fn min_or_none(values: &[i64]) -> Option<i64> {
    values.iter().min().copied()
}

/// The largest value of `values`, `None` when it is empty.
fn max_or_none(values: &[i64]) -> Option<i64> {
    values.iter().max().copied()
}

/// The status `stdout` text of an ok `thermal_status`, else `""`: Python's
/// `status.get("status", {}).get("stdout") or ""`.
fn status_stdout(status: &Value) -> String {
    status
        .get("status")
        .and_then(|inner| inner.get("stdout"))
        .filter(|value| py_truthy(value))
        .map_or_else(String::new, py_str)
}

/// The `{"ok": false, "celsius": null, "sensor": null}` every `soc_temperature_c`
/// bail-out returns.
fn no_temperature() -> Value {
    json!({"ok": false, "celsius": null, "sensor": null})
}

impl Thermal {
    /// Python's `thermal_status`: the resolved detection's selected tool, the
    /// daemon socket first for `thermalforge` (its attempt ok only when the
    /// reply is ok, its protocol `framed_v1` and a status JSON text exists),
    /// then every [`status_command_candidates`] probe. The `status` is the
    /// first ok attempt, `None` when there is none.
    #[must_use]
    pub fn thermal_status(&self) -> Value {
        let detection = self.resolve_live_detection(self.detect());
        let selected = detection.get("selected").cloned().filter(py_truthy);
        let Some(selected) = selected else {
            return json!({"ok": false, "detection": detection, "status": null});
        };
        let mut attempts: Vec<Value> = Vec::new();
        if selected.get("kind").and_then(Value::as_str) == Some("thermalforge")
            && let Some(sock_res) = socket::send(&self.config, "status", STATUS_TIMEOUT)
        {
            let (sock_attempt, sock_ok) = socket_status_attempt(&sock_res);
            attempts.push(sock_attempt.clone());
            if sock_ok {
                return json!({
                    "ok": true,
                    "detection": detection,
                    "status": sock_attempt,
                    "attempts": attempts,
                });
            }
        }
        for command in status_command_candidates(&selected) {
            attempts.push(run_probe(&self.config, &command, STATUS_TIMEOUT));
        }
        let first_ok = attempts
            .iter()
            .find(|attempt| py_truthy(attempt.get("ok").unwrap_or(&Value::Null)));
        json!({
            "ok": first_ok.is_some(),
            "detection": detection,
            "status": first_ok.cloned().unwrap_or(Value::Null),
            "attempts": attempts,
        })
    }

    /// Python's `fan_summary`: the best-effort fan-RPM summary of an ok
    /// [`Thermal::thermal_status`]'s `stdout` JSON. `ok` is true when at least
    /// one fan reading was parsed; every fan keeps its `rpm`, `target_rpm`,
    /// `actual_rpm`, `max_capacity_rpm`, `mode` and the raw entry.
    #[must_use]
    pub fn fan_summary(&self) -> Value {
        let status = self.thermal_status();
        if !py_truthy(status.get("ok").unwrap_or(&Value::Null)) {
            return json!({
                "ok": false,
                "min_rpm": null,
                "max_rpm": null,
                "fans": [],
                "raw": status,
            });
        }
        let raw_stdout = status_stdout(&status);
        let parsed = serde_json::from_str(&raw_stdout).ok();
        let mut rpms: Vec<i64> = Vec::new();
        let mut actual_rpms: Vec<i64> = Vec::new();
        let mut target_rpms: Vec<i64> = Vec::new();
        let mut capacity_rpms: Vec<i64> = Vec::new();
        let mut fans: Vec<Value> = Vec::new();
        // Python's `parsed.get("fans") or parsed.get("Fans") or []`, then a
        // dict's values, iterated only when what is left is a list.
        let candidates = parsed
            .as_ref()
            .and_then(|value: &Value| value.get("fans"))
            .filter(|item| py_truthy(item))
            .or_else(|| {
                parsed
                    .as_ref()
                    .and_then(|value: &Value| value.get("Fans"))
                    .filter(|item| py_truthy(item))
            });
        let entries: Vec<&Value> = match candidates {
            Some(Value::Object(map)) => map.values().collect(),
            Some(Value::Array(items)) => items.iter().collect(),
            _ => Vec::new(),
        };
        for entry in entries {
            // Only object entries count.
            let Some(fields) = entry.as_object() else {
                continue;
            };
            let actual_int = fields.get("actual_rpm").and_then(int_or_none);
            let target_int = fields.get("target_rpm").and_then(int_or_none);
            let capacity_int = fields.get("max_rpm").and_then(int_or_none);
            // The first of `rpm`, `RPM`, `speed` that is present and not null;
            // `speed` is used even when null, giving `None`.
            let pick = |key: &str| fields.get(key).filter(|value| !value.is_null());
            let fallback_int = pick("rpm")
                .or_else(|| pick("RPM"))
                .or_else(|| fields.get("speed"))
                .and_then(int_or_none);
            let rpm_int = actual_int.or(target_int).or(fallback_int);
            if let Some(rpm) = rpm_int {
                rpms.push(rpm);
            }
            if let Some(actual) = actual_int {
                actual_rpms.push(actual);
            }
            if let Some(target) = target_int {
                target_rpms.push(target);
            }
            if let Some(capacity) = capacity_int {
                capacity_rpms.push(capacity);
            }
            fans.push(json!({
                "rpm": rpm_int,
                "target_rpm": target_int,
                "actual_rpm": actual_int,
                "max_capacity_rpm": capacity_int,
                "mode": fields.get("mode").cloned().unwrap_or(Value::Null),
                "raw": entry,
            }));
        }
        json!({
            "ok": !rpms.is_empty(),
            "min_rpm": min_or_none(&rpms),
            "max_rpm": max_or_none(&rpms),
            "actual_min_rpm": min_or_none(&actual_rpms),
            "actual_max_rpm": max_or_none(&actual_rpms),
            "target_min_rpm": min_or_none(&target_rpms),
            "target_max_rpm": max_or_none(&target_rpms),
            "capacity_min_rpm": min_or_none(&capacity_rpms),
            "capacity_max_rpm": max_or_none(&capacity_rpms),
            "fans": fans,
            "raw": status,
        })
    }

    /// Python's `soc_temperature_c`: the best-effort `SoC` die temperature from
    /// an ok [`Thermal::thermal_status`]'s `stdout` JSON. The pinned sensor
    /// (`Config::soak_sensor`) wins when it reads; else the hottest `TC`
    /// sensor, else the hottest plausible one, first key winning ties.
    /// `ok` is false whenever no usable die reading exists.
    #[must_use]
    pub fn soc_temperature_c(&self) -> Value {
        let status = self.thermal_status();
        if !py_truthy(status.get("ok").unwrap_or(&Value::Null)) {
            return no_temperature();
        }
        let raw_stdout = status_stdout(&status);
        let parsed = serde_json::from_str(&raw_stdout).ok();
        let temps = parsed
            .as_ref()
            .and_then(|value: &Value| value.get("temperatures"))
            .filter(|value| value.is_object());
        let Some(Value::Object(temps)) = temps else {
            return no_temperature();
        };
        let mut readings: Vec<(String, f64)> = Vec::new();
        for (key, value) in temps {
            let Some(celsius) = float_or_none(value) else {
                continue;
            };
            // Discard sentinel / absent-sensor values (0, negatives, SMC junk).
            if (1.0..=130.0).contains(&celsius) {
                readings.push((key.clone(), celsius));
            }
        }
        if readings.is_empty() {
            return no_temperature();
        }
        if let Some(pinned) = &self.config.soak_sensor {
            return match readings.iter().find(|(key, _)| key == pinned) {
                Some((key, celsius)) => json!({
                    "ok": true,
                    "celsius": *celsius,
                    "sensor": key.clone(),
                }),
                None => no_temperature(),
            };
        }
        // The hottest `TC` (CPU cluster/die) sensor, else the hottest plausible
        // one of any name; the first key with the highest value wins ties.
        let cpu: Vec<&(String, f64)> = readings
            .iter()
            .filter(|(key, _)| key.to_uppercase().starts_with("TC"))
            .collect();
        let pool: Vec<&(String, f64)> = if cpu.is_empty() {
            readings.iter().collect()
        } else {
            cpu
        };
        let mut best: Option<&(String, f64)> = None;
        for entry in pool {
            let better = best.is_none_or(|(_, current)| entry.1 > *current);
            if better {
                best = Some(entry);
            }
        }
        match best {
            Some((sensor, celsius)) => json!({
                "ok": true,
                "celsius": *celsius,
                "sensor": sensor.clone(),
            }),
            None => no_temperature(),
        }
    }
}
