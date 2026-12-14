//! The pieces of a benchmark run envelope, as `mtplx/kpi/runtime_kpis.py`
//! computes them: the decode-trace summary (tok/s over the first and last 64
//! and 10 tokens, the late verify time), the runtime metrics, the strict
//! gates, the quality failures and acceptance smells, and the console summary
//! `bench run` prints.
//!
//! Rows and summaries are JSON objects, read with Python's `dict.get`,
//! `or` and `float()` semantics.

use std::fs;
use std::path::Path;

use mtplx_api::request::truthy;
use serde_json::{Map, Value, json};

use crate::pytext;

/// `value.get(key)` on an object; `None` for anything else.
fn get<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.as_object()?.get(key)
}

/// `float(value)` for a JSON value: numbers, booleans and numeric strings.
fn py_float(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::String(text) => pytext::parse_float(text),
        _ => None,
    }
}

/// `float(row.get(key) or 0.0)`.
fn float_or_zero(row: &Value, key: &str) -> f64 {
    get(row, key)
        .filter(|value| truthy(value))
        .and_then(py_float)
        .unwrap_or(0.0)
}

/// `int(row.get(key) or 0)`: floats truncate toward zero.
fn int_or_zero(row: &Value, key: &str) -> i64 {
    let value = get(row, key).filter(|value| truthy(value));
    match value {
        Some(Value::Number(number)) => number
            .as_i64()
            .or_else(|| number.as_f64().map(truncate))
            .unwrap_or(0),
        Some(Value::Bool(flag)) => i64::from(*flag),
        Some(Value::String(text)) => pytext::parse_int(text).unwrap_or(0),
        _ => 0,
    }
}

/// `int(value)` of a float: truncated toward zero; 0 for NaN, infinities
/// and values past `i64` (where Python raises or keeps a big integer).
fn truncate(value: f64) -> i64 {
    format!("{:.0}", value.trunc()).parse().unwrap_or(0)
}

/// A count as a float.
fn count_f64(count: usize) -> f64 {
    u32::try_from(count).map_or(f64::from(u32::MAX), f64::from)
}

/// An integer as a float, rounded once as `float(n)` rounds it.
fn int_f64(value: i64) -> f64 {
    let high = i32::try_from(value >> 32).unwrap_or(0);
    let low = u32::try_from(value & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

/// A float as a JSON value; `null` for `None`.
fn float_value(value: Option<f64>) -> Value {
    value.map_or(Value::Null, Value::from)
}

/// `a or b`: `a` when it is truthy, else `b`.
fn or_else(a: Option<&Value>, b: Value) -> Value {
    a.filter(|value| truthy(value)).cloned().unwrap_or(b)
}

/// `_token_window_rate(rows, size=size, reverse=reverse)`: tokens per second
/// over the first (or last) `size` tokens of the trace buckets, taking a
/// fraction of the bucket that crosses the window's edge.
#[must_use]
pub fn token_window_rate(rows: &[Value], size: usize, reverse: bool) -> Option<f64> {
    let size = count_f64(size);
    let mut tokens = 0.0;
    let mut elapsed = 0.0;
    let ordered: Box<dyn Iterator<Item = &Value>> = if reverse {
        Box::new(rows.iter().rev())
    } else {
        Box::new(rows.iter())
    };
    for row in ordered {
        let delta_tokens = float_or_zero(row, "generated_tokens_delta");
        if delta_tokens <= 0.0 {
            continue;
        }
        let delta_elapsed = float_or_zero(row, "elapsed_s");
        let take = (size - tokens).min(delta_tokens);
        tokens += take;
        elapsed += delta_elapsed * (take / delta_tokens);
        if tokens >= size {
            break;
        }
    }
    (tokens > 0.0 && elapsed > 0.0).then(|| tokens / elapsed)
}

/// `_late_verify_ms(rows, size=size)`: the verify time per call over the
/// last `size` tokens, weighted by tokens, from buckets that report it.
#[must_use]
pub fn late_verify_ms(rows: &[Value], size: usize) -> Option<f64> {
    let size = count_f64(size);
    let mut tokens = 0.0;
    let mut weighted_ms = 0.0;
    for row in rows.iter().rev() {
        let delta_tokens = float_or_zero(row, "generated_tokens_delta");
        if delta_tokens <= 0.0 {
            continue;
        }
        let Some(verify_ms) = get(row, "verify_ms_per_call_delta").filter(|v| !v.is_null()) else {
            continue;
        };
        let take = (size - tokens).min(delta_tokens);
        tokens += take;
        weighted_ms += py_float(verify_ms).unwrap_or(0.0) * take;
        if tokens >= size {
            break;
        }
    }
    (tokens > 0.0).then(|| weighted_ms / tokens)
}

/// `a / b` when both are truthy, as `(a / b) if b and a else None`.
fn ratio(numerator: Option<f64>, denominator: Option<f64>) -> Option<f64> {
    match (numerator, denominator) {
        (Some(a), Some(b)) if a != 0.0 && b != 0.0 => Some(a / b),
        _ => None,
    }
}

/// `summarize_decode_trace(path)` on the trace's rows already read: the
/// `decode_trace_bucket` events only.
#[must_use]
pub fn summarize_trace_rows(path: &str, all_rows: &[Value]) -> Value {
    let rows: Vec<&Value> = all_rows
        .iter()
        .filter(|row| get(row, "event").and_then(Value::as_str) == Some("decode_trace_bucket"))
        .collect();
    let positive: Vec<Value> = rows
        .iter()
        .filter(|row| float_or_zero(row, "generated_tokens_delta") > 0.0)
        .map(|row| (*row).clone())
        .collect();
    let first64 = token_window_rate(&positive, 64, false);
    let last64 = token_window_rate(&positive, 64, true);
    let first10 = token_window_rate(&positive, 10, false);
    let last10 = token_window_rate(&positive, 10, true);
    let generated = rows
        .iter()
        .map(|row| float_or_zero(row, "generated_tokens_total"))
        .fold(0.0_f64, f64::max);
    let cache_gib_last = rows
        .last()
        .and_then(|row| get(row, "mlx_memory"))
        .filter(|memory| memory.is_object())
        .map(|memory| float_or_zero(memory, "cache_memory_bytes") / f64::from(1u32 << 30));
    json!({
        "path": path,
        "available": !rows.is_empty(),
        "buckets": rows.len(),
        "positive_buckets": positive.len(),
        "generated_tokens": truncate(generated),
        "first64_tok_s": float_value(first64),
        "last64_tok_s": float_value(last64),
        "last64_over_first64": float_value(ratio(last64, first64)),
        "first10_tok_s": float_value(first10),
        "last10_tok_s": float_value(last10),
        "last10_over_first10": float_value(ratio(last10, first10)),
        "late_verify_ms": float_value(late_verify_ms(&positive, 10)),
        "cache_gib_last": float_value(cache_gib_last),
    })
}

/// `summarize_decode_trace(path)`: `{"path": null, "available": false}`
/// without a path; a missing file has no rows.
///
/// # Errors
/// When the file cannot be read or a line is not JSON.
pub fn summarize_decode_trace(path: Option<&Path>) -> Result<Value, String> {
    let Some(path) = path else {
        return Ok(json!({"path": null, "available": false}));
    };
    let mut rows = Vec::new();
    if path.exists() {
        let text =
            fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
        for line in text.lines().filter(|line| !pytext::strip(line).is_empty()) {
            rows.push(
                serde_json::from_str(line)
                    .map_err(|error| format!("{}: {error}", path.display()))?,
            );
        }
    }
    Ok(summarize_trace_rows(&path.display().to_string(), &rows))
}

/// `summary.get(key) or sum(row.get(key) or 0 for row in rows)` as a float.
fn float_total(summary: &Value, rows: &[Value], key: &str) -> f64 {
    match get(summary, key).filter(|value| truthy(value)) {
        Some(own) => py_float(own).unwrap_or(0.0),
        None => rows.iter().map(|row| float_or_zero(row, key)).sum(),
    }
}

/// The same as an integer.
fn int_total(summary: &Value, rows: &[Value], key: &str) -> i64 {
    if get(summary, key).is_some_and(truthy) {
        int_or_zero(summary, key)
    } else {
        rows.iter().map(|row| int_or_zero(row, key)).sum()
    }
}

/// `_runtime_metrics(summary, rows)`: totals from the run summary, or summed
/// over the rows when the summary has none.
#[must_use]
pub fn runtime_metrics(summary: &Value, rows: &[Value]) -> Value {
    let generated = int_total(summary, rows, "generated_tokens");
    let elapsed = float_total(summary, rows, "elapsed_s");
    let verify_calls = int_total(summary, rows, "verify_calls");
    let verify_s = float_total(summary, rows, "verify_time_s");
    let passthrough = |key: &str| get(summary, key).cloned().unwrap_or(Value::Null);
    let tok_s = (elapsed > 0.0).then(|| int_f64(generated) / elapsed);
    let per_call = (verify_calls != 0).then(|| 1000.0 * verify_s / int_f64(verify_calls));
    json!({
        "generated_tokens": generated,
        "elapsed_s": elapsed,
        "tok_s": float_value(tok_s),
        "mean_tok_s": passthrough("mean_tok_s"),
        "verify_calls": verify_calls,
        "verify_ms_per_call": float_value(per_call),
        "verify_time_s": verify_s,
        "draft_time_s": float_total(summary, rows, "draft_time_s"),
        "accept_time_s": float_total(summary, rows, "accept_time_s"),
        "target_forward_time_s": passthrough("target_forward_time_s"),
        "peak_memory_bytes": passthrough("peak_memory_bytes"),
        "accepted_by_depth": passthrough("accepted_by_depth"),
        "drafted_by_depth": passthrough("drafted_by_depth"),
        "mean_accept_probability_by_depth": passthrough("mean_accept_probability_by_depth"),
        "acceptance_by_depth": passthrough("acceptance_by_depth"),
        "correction_tokens": passthrough("correction_tokens"),
        "bonus_tokens": passthrough("bonus_tokens"),
    })
}

/// What `_strict_gates` is asked to check.
#[derive(Clone, Copy, Debug, Default)]
pub struct GateFlags {
    /// `--strict-cold`: the cold 55 tok/s floor (also on for the
    /// `cold-long-code-192` suite).
    pub strict_cold: bool,
    /// `--strict`: the sustained product gates.
    pub strict_product: bool,
    /// Whether the run was fan-controlled.
    pub fan_controlled: bool,
}

/// `float(x) >= floor` for a present value.
fn at_least(value: Option<&Value>, floor: f64) -> bool {
    value
        .filter(|v| !v.is_null())
        .and_then(py_float)
        .is_some_and(|v| v >= floor)
}

/// `_strict_gates(runtime, suite=..., ...)`.
#[must_use]
pub fn strict_gates(
    runtime: &Value,
    suite: &str,
    flags: GateFlags,
    telemetry: &Value,
    trace: &Value,
) -> Map<String, Value> {
    let tok_s = get(runtime, "tok_s");
    let mut gates = Map::new();
    if flags.strict_cold || suite == "cold-long-code-192" {
        gates.insert("cold_tok_s_ge_55".into(), at_least(tok_s, 55.0).into());
    }
    if flags.strict_product {
        let late_verify = get(trace, "late_verify_ms")
            .filter(|v| !v.is_null())
            .and_then(py_float);
        gates.insert("flappy_tok_s_ge_50".into(), at_least(tok_s, 50.0).into());
        gates.insert(
            "last64_over_first64_ge_0_90".into(),
            at_least(get(trace, "last64_over_first64"), 0.90).into(),
        );
        gates.insert(
            "last10_over_first10_ge_0_85".into(),
            at_least(get(trace, "last10_over_first10"), 0.85).into(),
        );
        gates.insert(
            "late_verify_le_75ms".into(),
            late_verify.is_some_and(|ms| ms <= 75.0).into(),
        );
        let unavailable = get(telemetry, "telemetry_unavailable").is_some_and(truthy);
        gates.insert("telemetry_available".into(), (!unavailable).into());
        gates.insert("no_fan_control".into(), (!flags.fan_controlled).into());
    }
    gates
}

/// `_quality_failures(rows)`: every validation that did not pass.
#[must_use]
pub fn quality_failures(rows: &[Value]) -> Vec<Value> {
    let mut failures = Vec::new();
    for row in rows {
        let validations = get(row, "validations").and_then(Value::as_array);
        for validation in validations.into_iter().flatten() {
            if get(validation, "passed").is_some_and(truthy) {
                continue;
            }
            failures.push(json!({
                "prompt_id": get(row, "prompt_id").cloned().unwrap_or(Value::Null),
                "validation": get(validation, "name").cloned().unwrap_or(Value::Null),
                "detail": get(validation, "detail").cloned().unwrap_or_else(|| json!("")),
            }));
        }
    }
    failures
}

/// `_acceptance_smells(summary)`: depths whose mean accept probability is
/// under the 0.4 floor.
#[must_use]
pub fn acceptance_smells(summary: &Value) -> Vec<Value> {
    const FLOOR: f64 = 0.4;
    let values = get(summary, "mean_accept_probability_by_depth").and_then(Value::as_array);
    values
        .into_iter()
        .flatten()
        .enumerate()
        .filter_map(|(index, value)| {
            let value = py_float(value).filter(|_| !value.is_null())?;
            (value < FLOOR).then(
                || json!({"depth_index": index, "mean_accept_probability": value, "floor": FLOOR}),
            )
        })
        .collect()
}

/// `_bench_run_console_summary(envelope)`: what `bench run` prints.
#[must_use]
pub fn console_summary(envelope: &Value) -> Value {
    let empty = Value::Object(Map::new());
    let section = |key: &str| {
        get(envelope, key)
            .filter(|value| truthy(value))
            .unwrap_or(&empty)
    };
    let runtime = section("runtime");
    let trace = section("decode_trace");
    let quality = section("quality");
    let smoke = get(section("correctness"), "exactness_smoke")
        .filter(|value| truthy(value))
        .unwrap_or(&empty);
    let field = |object: &Value, key: &str| get(object, key).cloned().unwrap_or(Value::Null);
    json!({
        "run_id": field(envelope, "run_id"),
        "harness": or_else(get(envelope, "harness"), json!("depth-sweep")),
        "runtime_profile": field(envelope, "runtime_profile"),
        "tok_s": or_else(get(runtime, "tok_s"), field(runtime, "mean_tok_s")),
        "generated_tokens": or_else(get(runtime, "generated_tokens"), field(trace, "generated_tokens")),
        "first64_tok_s": field(trace, "first64_tok_s"),
        "last64_tok_s": field(trace, "last64_tok_s"),
        "last64_over_first64": field(trace, "last64_over_first64"),
        "last10_over_first10": field(trace, "last10_over_first10"),
        "late_verify_ms": or_else(get(trace, "late_verify_ms"), field(runtime, "late_verify_ms")),
        "quality_passed": field(quality, "passed"),
        "quality_failures": or_else(get(quality, "failures"), json!([])),
        "exactness_smoke_passed": field(smoke, "passed"),
        "strict_passed": field(envelope, "strict_passed"),
        "artifacts": or_else(get(envelope, "artifacts"), json!({})),
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::Value;

    use super::{
        GateFlags, acceptance_smells, console_summary, quality_failures, runtime_metrics,
        strict_gates, summarize_decode_trace,
    };

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/envelope.json"))
            .expect("envelope fixture is JSON")
    }

    /// A recorded `json.dumps(..., sort_keys=True)` line, read back.
    fn recorded(value: &Value) -> Value {
        serde_json::from_str(value.as_str().expect("a recorded JSON line")).expect("JSON")
    }

    fn rows(value: &Value) -> Vec<Value> {
        value.as_array().cloned().unwrap_or_default()
    }

    #[test]
    fn decode_trace_summaries_match_python() {
        for (index, case) in fixture()["traces"].as_array().unwrap().iter().enumerate() {
            let mut expected = recorded(&case["summary"]);
            let got = if case["rows"].is_null() {
                summarize_decode_trace(None).unwrap()
            } else {
                let path = std::env::temp_dir().join(format!(
                    "mtplx-bench-trace-{}-{index}.jsonl",
                    std::process::id()
                ));
                let text = rows(&case["rows"])
                    .iter()
                    .fold(String::new(), |text, row| text + &row.to_string() + "\n");
                fs::write(&path, text).unwrap();
                let mut got = summarize_decode_trace(Some(&path)).unwrap();
                let _ = fs::remove_file(&path);
                got["path"] = "{path}".into();
                expected["path"] = "{path}".into();
                got
            };
            assert_eq!(got, expected, "trace case {index}");
        }
    }

    #[test]
    fn runtime_metrics_match_python() {
        for case in fixture()["runtime"].as_array().unwrap() {
            let got = runtime_metrics(&case["summary"], &rows(&case["rows"]));
            assert_eq!(got, recorded(&case["runtime"]), "{case}");
        }
    }

    #[test]
    fn strict_gates_match_python() {
        for case in fixture()["strict_gates"].as_array().unwrap() {
            let flags = GateFlags {
                strict_cold: case["strict_cold"].as_bool().unwrap(),
                strict_product: case["strict_product"].as_bool().unwrap(),
                fan_controlled: case["fan_controlled"].as_bool().unwrap(),
            };
            let gates = strict_gates(
                &case["runtime"],
                case["suite"].as_str().unwrap(),
                flags,
                &case["telemetry"],
                &case["trace"],
            );
            assert_eq!(Value::Object(gates), recorded(&case["gates"]), "{case}");
        }
    }

    #[test]
    fn quality_failures_and_smells_match_python() {
        let fixture = fixture();
        let case = &fixture["quality_failures"];
        assert_eq!(
            Value::Array(quality_failures(&rows(&case["rows"]))),
            recorded(&case["failures"])
        );
        for case in fixture["acceptance_smells"].as_array().unwrap() {
            assert_eq!(
                Value::Array(acceptance_smells(&case["summary"])),
                recorded(&case["smells"]),
                "{case}"
            );
        }
    }

    #[test]
    fn console_summaries_match_python() {
        for case in fixture()["console_summary"].as_array().unwrap() {
            assert_eq!(
                console_summary(&case["envelope"]),
                recorded(&case["summary"]),
                "{case}"
            );
        }
    }
}
