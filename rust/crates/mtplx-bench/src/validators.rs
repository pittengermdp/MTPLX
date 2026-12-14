//! Benchmark output validators: `mtplx/benchmarks/validators/basic.py`.
//!
//! `mtplx bench` checks every generated output with these: JSON payloads,
//! Python syntax, balanced delimiters, tool-call markers and degenerate
//! loops, the validator sets each benchmark category picks, and the quality
//! summary that counts a budget-truncated run as inconclusive rather than a
//! failure.
//!
//! The answers the Python original gives were recorded into
//! `tests/fixtures/python/` and replayed by the contract tests at the bottom
//! of this file.

use std::collections::HashMap;

use mtplx_api::pyjson::str_or_empty;
use mtplx_api::request::{py_repr, truthy};
use ruff_python_parser::parse_module;
use serde_json::{Map, Value};

use crate::jsoncheck::check;
use crate::pytext::{self, strip};

/// One validator's answer: the validator's name, whether the text passed,
/// and a detail — `""` when it passed, otherwise Python's own reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidationResult {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

impl ValidationResult {
    /// `{"name": ..., "passed": ..., "detail": ...}` in that key order.
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("name".to_owned(), Value::String(self.name.to_owned()));
        map.insert("passed".to_owned(), Value::Bool(self.passed));
        map.insert("detail".to_owned(), Value::String(self.detail.clone()));
        Value::Object(map)
    }
}

#[must_use]
fn passed(name: &'static str) -> ValidationResult {
    ValidationResult {
        name,
        passed: true,
        detail: String::new(),
    }
}

#[must_use]
fn failed(name: &'static str, detail: impl Into<String>) -> ValidationResult {
    ValidationResult {
        name,
        passed: false,
        detail: detail.into(),
    }
}

/// The validators whose failures can come from a run cut short by the token
/// budget rather than from a bad output: [`summarize_benchmark_quality`]
/// counts their failures as inconclusive when the row hit the budget.
pub const TRUNCATION_SENSITIVE_VALIDATORS: [&str; 3] =
    ["balanced_delimiters", "json", "python_syntax"];

/// `validate_json_text`: `json.loads` of the whole text, with `CPython`'s
/// error message as the detail of a failure.
#[must_use]
pub fn validate_json_text(text: &str) -> ValidationResult {
    match check(text) {
        Ok(()) => passed("json"),
        Err(detail) => failed("json", detail),
    }
}

/// `validate_python_syntax`: `CPython`'s `ast.parse`, through Ruff's parser.
///
/// Ruff's message wording and line numbers differ from `CPython`'s, so the
/// contract tests pin the passed/failed answer exactly and this detail's
/// `MESSAGE (<unknown>, line N)` shape, plus the null-byte case `CPython`
/// answers before parsing.
#[must_use]
pub fn validate_python_syntax(text: &str) -> ValidationResult {
    if text.contains('\0') {
        return failed(
            "python_syntax",
            "source code string cannot contain null bytes",
        );
    }
    match parse_module(text) {
        Ok(_) => passed("python_syntax"),
        Err(err) => {
            let offset = usize::try_from(u32::from(err.location.start())).unwrap_or(text.len());
            let line = 1 + text.get(..offset).unwrap_or(text).matches('\n').count();
            failed(
                "python_syntax",
                format!("{} (<unknown>, line {line})", err.error),
            )
        }
    }
}

/// `validate_balanced_delimiters`: catch obvious code-shape collapse without
/// pretending to judge quality.
#[must_use]
pub fn validate_balanced_delimiters(text: &str) -> ValidationResult {
    let mut stack: Vec<char> = Vec::new();
    let mut in_string: Option<char> = None;
    let mut escaped = false;

    for (index, c) in text.chars().enumerate() {
        if let Some(quote) = in_string {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == quote {
                in_string = None;
            }
            continue;
        }
        if c == '\'' || c == '"' {
            in_string = Some(c);
            continue;
        }
        match c {
            '(' | '[' | '{' => stack.push(c),
            ')' | ']' | '}' => {
                let opener = match c {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if stack.last() != Some(&opener) {
                    return failed(
                        "balanced_delimiters",
                        format!("unexpected '{c}' at character {index}"),
                    );
                }
                stack.pop();
            }
            _ => {}
        }
    }

    if in_string.is_some() {
        return failed("balanced_delimiters", "unterminated string");
    }
    if !stack.is_empty() {
        // The last (at most) 8 openers, oldest first: `''.join(stack[-8:])`.
        let start = stack.len().saturating_sub(8);
        let open: String = stack[start..].iter().collect();
        return failed(
            "balanced_delimiters",
            format!("unclosed delimiter(s): {open}"),
        );
    }
    passed("balanced_delimiters")
}

/// `validate_contains_tool_call_shape`: the text mentions a tool call or a
/// function somewhere.
#[must_use]
pub fn validate_contains_tool_call_shape(text: &str) -> ValidationResult {
    let lowered = text.to_lowercase();
    if lowered.contains("tool_call") || lowered.contains("function") {
        passed("tool_call_shape")
    } else {
        failed("tool_call_shape", "missing tool/function marker")
    }
}

/// The n-gram window size and repeat ceiling of
/// [`validate_no_degenerate_loop`].
const NGRAM_SIZE: usize = 8;
const MAX_NGRAM_REPEATS: usize = 3;

/// `validate_no_degenerate_loop`: catch pathological repeated-output loops
/// without judging normal quality. Fewer than 32 tokens pass; otherwise the
/// most repeated 8-gram decides, ties going to the window that occurs first.
#[must_use]
pub fn validate_no_degenerate_loop(text: &str) -> ValidationResult {
    let lowered = text.to_lowercase();
    let tokens: Vec<&str> = pytext::split(&lowered).collect();
    if tokens.len() < NGRAM_SIZE * (MAX_NGRAM_REPEATS + 1) {
        return passed("no_degenerate_loop");
    }
    let mut counts: HashMap<&[&str], usize> = HashMap::new();
    for window in tokens.windows(NGRAM_SIZE) {
        *counts.entry(window).or_default() += 1;
    }
    // Python's `Counter.most_common(1)` breaks a tie by insertion order, so
    // walk the windows again in text order and replace only on a strictly
    // greater count: the window that occurs first wins.
    let mut best: &[&str] = &[];
    let mut best_count = 0;
    for window in tokens.windows(NGRAM_SIZE) {
        let count = counts[window];
        if count > best_count {
            best_count = count;
            best = window;
        }
    }
    if best_count <= MAX_NGRAM_REPEATS {
        return passed("no_degenerate_loop");
    }
    failed(
        "no_degenerate_loop",
        format!(
            "repeated {NGRAM_SIZE}-gram {best_count} times: {}",
            py_repr(&best.join(" "))
        ),
    )
}

/// `validate_benchmark_output`: the standard validator set for one benchmark
/// prompt row, in Python's order — the degenerate-loop check always, then
/// the JSON, delimiter and syntax checks the category and prompt id select.
#[must_use]
pub fn validate_benchmark_output(
    text: &str,
    category: &str,
    prompt_id: &str,
) -> Vec<ValidationResult> {
    let category_l = category.to_lowercase();
    let prompt_l = prompt_id.to_lowercase();
    let mut results = vec![validate_no_degenerate_loop(text)];
    if category_l == "json_tool" {
        results.push(validate_json_text(strip(text)));
    }
    if category_l.contains("coding") || prompt_l.contains("code") || prompt_l.contains("python") {
        results.push(validate_balanced_delimiters(text));
    }
    if category_l == "cold_coding"
        || prompt_l.contains("python_modules")
        || prompt_l.contains("full_python")
    {
        results.push(validate_python_syntax(text));
    }
    results
}

/// `summarize_benchmark_quality`: summarize benchmark quality without
/// mistaking budget truncation for collapse. A row that is not a JSON object
/// is skipped (Python raises on those; skipping is this port's choice), and
/// a row's `validations` that is truthy but not a JSON array skips the row.
#[must_use]
pub fn summarize_benchmark_quality(rows: &[Value]) -> Value {
    let mut failures: Vec<Value> = Vec::new();
    let mut inconclusive: Vec<Value> = Vec::new();
    let mut validations_total = 0usize;
    let mut validations_passed = 0usize;

    for (row_index, row) in rows.iter().enumerate() {
        let Some(row) = row.as_object() else {
            continue;
        };
        let hit = row.get("hit_token_budget").is_some_and(truthy)
            || row.get("finish_reason").and_then(Value::as_str) == Some("length");
        // `row.get("validations") or []`, then the array check.
        let validations: &[Value] = match row.get("validations") {
            Some(value) if truthy(value) => match value.as_array() {
                Some(array) => array,
                None => continue,
            },
            _ => &[],
        };
        for validation in validations {
            let Some(validation) = validation.as_object() else {
                continue;
            };
            validations_total += 1;
            if validation.get("passed").is_some_and(truthy) {
                validations_passed += 1;
                continue;
            }
            let name = str_or_empty(validation.get("name"));
            let mut item = Map::new();
            item.insert("row_index".to_owned(), Value::from(row_index));
            item.insert("name".to_owned(), Value::String(name.clone()));
            item.insert(
                "detail".to_owned(),
                Value::String(str_or_empty(validation.get("detail"))),
            );
            let item = Value::Object(item);
            if hit && TRUNCATION_SENSITIVE_VALIDATORS.contains(&name.as_str()) {
                inconclusive.push(item);
            } else {
                failures.push(item);
            }
        }
    }

    let quality_passed = if validations_total > 0 {
        Value::Bool(failures.is_empty())
    } else if rows.is_empty() {
        Value::Null
    } else {
        Value::Bool(true)
    };
    let mut summary = Map::new();
    summary.insert("quality_passed".to_owned(), quality_passed);
    summary.insert(
        "validations_total".to_owned(),
        Value::from(validations_total),
    );
    summary.insert(
        "validations_passed".to_owned(),
        Value::from(validations_passed),
    );
    summary.insert(
        "quality_failure_validations".to_owned(),
        Value::Array(failures),
    );
    summary.insert(
        "quality_inconclusive_validations".to_owned(),
        Value::Array(inconclusive),
    );
    Value::Object(summary)
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::{
        TRUNCATION_SENSITIVE_VALIDATORS, ValidationResult, summarize_benchmark_quality,
        validate_balanced_delimiters, validate_benchmark_output, validate_contains_tool_call_shape,
        validate_no_degenerate_loop, validate_python_syntax,
    };

    #[must_use]
    fn validators_fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/validators.json"))
            .expect("the fixture parses")
    }

    #[test]
    fn simple_validators_match_python() {
        let fixture = validators_fixture();
        for (key, validate) in [
            (
                "no_degenerate_loop",
                validate_no_degenerate_loop as fn(&str) -> ValidationResult,
            ),
            (
                "balanced_delimiters",
                validate_balanced_delimiters as fn(&str) -> ValidationResult,
            ),
            (
                "tool_call_shape",
                validate_contains_tool_call_shape as fn(&str) -> ValidationResult,
            ),
        ] {
            for case in fixture[key].as_array().expect("cases is an array") {
                let text = case["text"].as_str().expect("text is a string");
                let got = validate(text);
                assert_eq!(
                    got.name,
                    case["name"].as_str().expect("name is a string"),
                    "text {text:?}"
                );
                assert_eq!(
                    got.passed,
                    case["passed"].as_bool().expect("passed is a bool"),
                    "text {text:?}"
                );
                assert_eq!(
                    got.detail,
                    case["detail"].as_str().expect("detail is a string"),
                    "text {text:?}"
                );
            }
        }
    }

    #[test]
    fn python_syntax_matches_python() {
        let fixture = validators_fixture();
        for case in fixture["python_syntax"]
            .as_array()
            .expect("cases is an array")
        {
            let text = case["text"].as_str().expect("text is a string");
            let passed = case["passed"].as_bool().expect("passed is a bool");
            let got = validate_python_syntax(text);
            assert_eq!(got.passed, passed, "text {text:?}");
            if passed {
                assert_eq!(got.detail, "", "text {text:?}");
            } else if text.contains('\0') {
                assert_eq!(
                    got.detail, "source code string cannot contain null bytes",
                    "text {text:?}"
                );
            } else {
                // Ruff's message differs from CPython's, so check the shape:
                // `MESSAGE (<unknown>, line N)` with an integer `N >= 1` and a
                // non-empty message.
                let (message, line) = got
                    .detail
                    .rsplit_once(" (<unknown>, line ")
                    .unwrap_or_else(|| panic!("text {text:?}: detail {:?}", got.detail));
                let line: usize = line
                    .strip_suffix(')')
                    .and_then(|digits| digits.parse().ok())
                    .unwrap_or_else(|| panic!("text {text:?}: suffix {line:?}"));
                assert!(line >= 1, "text {text:?}: line {line}");
                assert!(!message.is_empty(), "text {text:?}");
            }
        }
    }

    #[test]
    fn benchmark_output_matches_python() {
        let fixture = validators_fixture();
        for case in fixture["benchmark_output"]
            .as_array()
            .expect("cases is an array")
        {
            let text = case["text"].as_str().expect("text is a string");
            let category = case["category"].as_str().expect("category is a string");
            let prompt_id = case["prompt_id"].as_str().expect("prompt_id is a string");
            let expected = case["results"].as_array().expect("results is an array");
            let got = validate_benchmark_output(text, category, prompt_id);
            assert_eq!(got.len(), expected.len(), "{category:?} {prompt_id:?}");
            for (got, expected) in got.iter().zip(expected) {
                assert_eq!(
                    got.name,
                    expected["name"].as_str().expect("name is a string")
                );
                assert_eq!(
                    got.passed,
                    expected["passed"].as_bool().expect("passed is a bool")
                );
                // Ruff's wording and line differ from CPython's, so the
                // python_syntax detail is checked by shape in
                // `python_syntax_matches_python` instead.
                if got.name != "python_syntax" {
                    assert_eq!(
                        got.detail,
                        expected["detail"].as_str().expect("detail is a string"),
                        "{category:?} {prompt_id:?} {}",
                        got.name
                    );
                }
            }
        }
    }

    #[test]
    fn truncation_sensitive_matches_python() {
        let fixture = validators_fixture();
        let mut expected: Vec<&str> = fixture["truncation_sensitive"]
            .as_array()
            .expect("names is an array")
            .iter()
            .map(|name| name.as_str().expect("name is a string"))
            .collect();
        expected.sort_unstable();
        let mut got = TRUNCATION_SENSITIVE_VALIDATORS.to_vec();
        got.sort_unstable();
        assert_eq!(got, expected);
    }

    #[test]
    fn quality_summary_matches_python() {
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/fixtures/python/quality.json"))
                .expect("the fixture parses");
        for case in fixture["cases"].as_array().expect("cases is an array") {
            let rows = case["rows"].as_array().expect("rows is an array");
            let expected: Value =
                serde_json::from_str(case["summary"].as_str().expect("summary is text"))
                    .expect("the summary is JSON");
            assert_eq!(summarize_benchmark_quality(rows), expected);
        }
    }
}
