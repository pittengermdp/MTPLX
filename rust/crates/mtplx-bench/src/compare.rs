//! `mtplx bench compare --before A --after B`: two run envelopes (or two
//! `bench nightly` reports) compared row by row, as
//! `_cmd_bench_compare_envelopes` compares them.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use mtplx_api::pyjson::py_str;
use mtplx_api::request::truthy;
use serde_json::{Map, Value, json};

use crate::{jsoncheck, pyjson, pytext};

/// `EXIT_STRICT_GATE`: the exit status when a gate fails.
pub const EXIT_STRICT_GATE: u8 = 5;

/// The flags of `bench compare` in envelope mode.
#[derive(Clone, Debug)]
pub struct CompareArgs {
    /// `--before`.
    pub before: Option<String>,
    /// `--after`.
    pub after: Option<String>,
    /// `--output`: where to write the report as well.
    pub output: Option<String>,
    /// `--strict`: the sustained-speed gates on `flappy`, `10k` and `6k` rows.
    pub strict: bool,
    /// `--strict-cold`: the cold-speed gates on `cold` rows.
    pub strict_cold: bool,
    /// `--strict-exactness`: a gate on every row's exactness smoke.
    pub strict_exactness: bool,
    /// `--cold-regression-tolerance-pct`, 2.0 by default.
    pub cold_regression_tolerance_pct: f64,
}

impl Default for CompareArgs {
    fn default() -> Self {
        Self {
            before: None,
            after: None,
            output: None,
            strict: false,
            strict_cold: false,
            strict_exactness: false,
            cold_regression_tolerance_pct: 2.0,
        }
    }
}

/// What `bench compare` printed and the status it exits with.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// The report, which `_print` writes with `pyjson::pretty`.
    pub report: Value,
    /// 0 when every row passed, else `EXIT_STRICT_GATE`.
    pub exit: u8,
}

/// `_load_benchmark_json(path)`.
fn load(path: &str) -> Result<Map<String, Value>, String> {
    let text = fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    let value: Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(error) => {
            let message = jsoncheck::check(&text)
                .err()
                .unwrap_or_else(|| error.to_string());
            return Err(format!("{path}: {message}"));
        }
    };
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(format!("expected JSON object in {path}")),
    }
}

/// `_envelope_rows(payload)`: a `bench nightly` report's (or any payload
/// with `tasks`) envelopes by task label, else the payload itself under its
/// suite, its run id or `envelope`.
#[must_use]
pub fn envelope_rows(payload: &Map<String, Value>) -> BTreeMap<String, Map<String, Value>> {
    let mut rows = BTreeMap::new();
    if payload.get("action").and_then(Value::as_str) == Some("bench nightly")
        || payload.contains_key("tasks")
    {
        let tasks = payload.get("tasks").and_then(Value::as_array);
        for task in tasks.into_iter().flatten() {
            let Some(task_map) = task.as_object() else {
                continue;
            };
            let label = first_truthy(task_map, &["label", "suite"])
                .map_or_else(|| "unknown".to_owned(), py_str);
            let envelope = task_map
                .get("envelope")
                .filter(|v| truthy(v))
                .unwrap_or(task);
            if let Value::Object(envelope) = envelope {
                rows.insert(label, envelope.clone());
            }
        }
        return rows;
    }
    let label =
        first_truthy(payload, &["suite", "run_id"]).map_or_else(|| "envelope".to_owned(), py_str);
    rows.insert(label, payload.clone());
    rows
}

/// `a.get(k1) or a.get(k2) or ...`: the first of the keys whose value is truthy.
fn first_truthy<'a>(map: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter()
        .filter_map(|key| map.get(*key))
        .find(|value| truthy(value))
}

/// `_metric_float(row, *path)`: the value at `path` through nested objects,
/// as Python's `float()` reads it, or `None`.
#[must_use]
pub fn metric_float(row: &Map<String, Value>, path: &[&str]) -> Option<f64> {
    let (first, rest) = path.split_first()?;
    let mut value = row.get(*first)?;
    for key in rest {
        value = value.as_object()?.get(*key)?;
    }
    match value {
        Value::Number(number) => number.as_f64(),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::String(text) => pytext::parse_float(text),
        _ => None,
    }
}

/// `bool((row.get(section) or {}).get(key, True))`, one level deeper when
/// `inner` is given.
fn passed_or_true(row: &Map<String, Value>, section: &str, inner: Option<&str>) -> bool {
    let mut object = row.get(section);
    if let Some(inner) = inner {
        object = object
            .filter(|v| truthy(v))
            .and_then(Value::as_object)
            .and_then(|map| map.get(inner));
    }
    match object.filter(|v| truthy(v)).and_then(Value::as_object) {
        Some(map) => map.get("passed").is_none_or(truthy),
        None => true,
    }
}

fn float_value(value: Option<f64>) -> Value {
    value.map_or(Value::Null, Value::from)
}

/// One row of the comparison, and whether its gates passed.
fn compare_row(
    label: &str,
    left: &Map<String, Value>,
    right: &Map<String, Value>,
    args: &CompareArgs,
) -> (Value, bool) {
    let before_tok_s = metric_float(left, &["runtime", "tok_s"]);
    let after_tok_s = metric_float(right, &["runtime", "tok_s"]);
    let before_ratio = metric_float(left, &["decode_trace", "last64_over_first64"]);
    let after_ratio = metric_float(right, &["decode_trace", "last64_over_first64"]);
    let tok_s_delta = before_tok_s.zip(after_tok_s).map(|(b, a)| a - b);
    // `if before_tok_s`: zero is false, NaN is true.
    let tok_s_delta_pct = tok_s_delta
        .zip(before_tok_s.filter(|b| *b != 0.0))
        .map(|(delta, before)| (delta / before) * 100.0);
    let exactness_after = passed_or_true(right, "correctness", Some("exactness_smoke"));
    let mut gates = Map::new();
    gates.insert(
        "quality_after".into(),
        passed_or_true(right, "quality", None).into(),
    );
    gates.insert("exactness_after".into(), exactness_after.into());
    if args.strict_cold && label.contains("cold") {
        gates.insert(
            "cold_floor_ge_59".into(),
            after_tok_s.is_some_and(|t| t >= 59.0).into(),
        );
        gates.insert(
            "cold_regression_within_tolerance".into(),
            tok_s_delta_pct
                .is_some_and(|pct| pct >= -args.cold_regression_tolerance_pct)
                .into(),
        );
    }
    if args.strict && (label.contains("flappy") || label.contains("10k") || label.contains("6k")) {
        gates.insert(
            "sustained_tok_s_ge_45".into(),
            after_tok_s.is_some_and(|t| t >= 45.0).into(),
        );
        gates.insert(
            "decay_ratio_ge_0_85".into(),
            after_ratio.is_some_and(|r| r >= 0.85).into(),
        );
    }
    if args.strict_exactness {
        gates.insert("strict_exactness_after".into(), exactness_after.into());
    }
    let passed = gates.values().all(|gate| gate.as_bool() == Some(true));
    let row = json!({
        "label": label,
        "before_tok_s": float_value(before_tok_s),
        "after_tok_s": float_value(after_tok_s),
        "tok_s_delta": float_value(tok_s_delta),
        "tok_s_delta_pct": float_value(tok_s_delta_pct),
        "before_last64_over_first64": float_value(before_ratio),
        "after_last64_over_first64": float_value(after_ratio),
        "gates": gates,
        "passed": passed,
    });
    (row, passed)
}

/// `_cmd_bench_compare_envelopes(args)`, writing `--output` when given.
///
/// # Errors
/// The message Python's `SystemExit` (or a failed read) would print, for
/// exit status 1: a missing `--before`/`--after`, a file that is not a JSON
/// object, or no label the two have in common.
pub fn compare_envelopes(args: &CompareArgs) -> Result<Outcome, String> {
    let (Some(before_path), Some(after_path)) = (&args.before, &args.after) else {
        return Err("bench compare envelope mode requires --before and --after".to_owned());
    };
    let before_rows = envelope_rows(&load(before_path)?);
    let after_rows = envelope_rows(&load(after_path)?);
    let labels: Vec<&String> = before_rows
        .keys()
        .filter(|label| after_rows.contains_key(*label))
        .collect();
    if labels.is_empty() {
        return Err("no matching benchmark labels between --before and --after".to_owned());
    }
    let mut comparisons = Vec::with_capacity(labels.len());
    let mut all_passed = true;
    for label in labels {
        let (row, passed) = compare_row(label, &before_rows[label], &after_rows[label], args);
        comparisons.push(row);
        all_passed &= passed;
    }
    let report = json!({
        "action": "bench compare envelopes",
        "before": before_path,
        "after": after_path,
        "strict": args.strict,
        "strict_cold": args.strict_cold,
        "strict_exactness": args.strict_exactness,
        "comparisons": comparisons,
        "passed": all_passed,
    });
    if let Some(output) = &args.output {
        write_json(Path::new(output), &report)?;
    }
    Ok(Outcome {
        report,
        exit: if all_passed { 0 } else { EXIT_STRICT_GATE },
    })
}

/// `write_json(path, value)`: the parent folders, then
/// `json.dumps(value, indent=2, sort_keys=True)` and a newline.
///
/// # Errors
/// When the folder or the file cannot be written.
pub fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
    }
    fs::write(path, pyjson::pretty(value) + "\n")
        .map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use serde_json::Value;

    use super::{CompareArgs, compare_envelopes};
    use crate::pyjson;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mtplx-bench-compare-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("scratch folder");
        dir
    }

    /// Each recorded case run as Python ran it: the same files, flags,
    /// printed report, `--output` file, error message and exit status.
    #[test]
    fn every_recorded_comparison_matches_python() {
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/fixtures/python/compare.json"))
                .expect("compare fixture is JSON");
        let cases = fixture["cases"].as_array().expect("cases");
        assert!(!cases.is_empty());
        for case in cases {
            let name = case["name"].as_str().expect("name");
            let dir = scratch(name);
            let dir_text = dir.to_str().expect("UTF-8 temp path");
            let before = dir.join("before.json");
            fs::write(&before, case["before"].to_string()).expect("before.json");
            let after = (!case["after"].is_null()).then(|| {
                let path = dir.join("after.json");
                fs::write(&path, case["after"].to_string()).expect("after.json");
                path
            });
            let output = case["output"]
                .as_bool()
                .unwrap_or(false)
                .then(|| dir.join("report.json"));
            let args = CompareArgs {
                before: Some(before.to_string_lossy().into_owned()),
                after: after.map(|p| p.to_string_lossy().into_owned()),
                output: output.as_ref().map(|p| p.to_string_lossy().into_owned()),
                strict: case["strict"].as_bool().unwrap_or(false),
                strict_cold: case["strict_cold"].as_bool().unwrap_or(false),
                strict_exactness: case["strict_exactness"].as_bool().unwrap_or(false),
                cold_regression_tolerance_pct: case["tolerance"].as_f64().unwrap_or(2.0),
            };
            let (stdout, stderr, exit) = match compare_envelopes(&args) {
                Ok(outcome) => (
                    pyjson::pretty(&outcome.report) + "\n",
                    String::new(),
                    outcome.exit,
                ),
                Err(message) => (String::new(), message, 1),
            };
            let unplace = |text: &str| text.replace(dir_text, "{dir}");
            assert_eq!(
                u64::from(exit),
                case["exit"].as_u64().unwrap(),
                "exit of {name}"
            );
            assert_eq!(
                unplace(&stdout),
                case["stdout"].as_str().unwrap(),
                "stdout of {name}"
            );
            assert_eq!(
                unplace(&stderr),
                case["stderr"].as_str().unwrap_or(""),
                "stderr of {name}"
            );
            if let Some(output) = output {
                let written = fs::read_to_string(output).expect("--output written");
                assert_eq!(
                    unplace(&written),
                    case["output_file"].as_str().unwrap(),
                    "output of {name}"
                );
            }
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
