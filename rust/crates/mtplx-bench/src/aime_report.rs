//! `mtplx bench aime` (`_cmd_bench_aime`, `mtplx/commands/public.py`) run
//! from this process: check the server, run the questions with
//! [`crate::aime_run`], and print what Python prints while a run goes and
//! when it ends: a line per finished question, a grid of marks ten
//! questions to a row, and the headline.

use std::fmt::Write as _;
use std::future::Future;
use std::path::PathBuf;
use std::time::Duration;

use serde_json::Value;

use crate::aime_run::{self, Options, Runner, State};
use crate::{http, pyjson};

/// `_AUTH_REQUIRED_MESSAGE`.
pub const AUTH_REQUIRED: &str = "Authentication required — pass --api-key or --api-key-file";

/// `str(value)` of a JSON value, as Python prints it.
fn py_str(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_owned(),
        Some(Value::Bool(true)) => "True".to_owned(),
        Some(Value::Bool(false)) => "False".to_owned(),
        Some(Value::Number(number)) => pyjson::number(number),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    }
}

/// The value as Python's `isinstance(value, (int, float))` sees it.
fn as_number(value: Option<&Value>) -> Option<f64> {
    match value? {
        Value::Number(number) => number.as_f64(),
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// `int(value or 0)` for the values an event carries.
fn int_or_zero(value: Option<&Value>) -> i64 {
    match value {
        Some(Value::Number(number)) => number.as_i64().unwrap_or_else(|| {
            number
                .as_f64()
                .and_then(|x| format!("{:.0}", x.trunc()).parse().ok())
                .unwrap_or(0)
        }),
        Some(Value::Bool(true)) => 1,
        Some(Value::String(text)) => crate::pytext::parse_int(text).unwrap_or(0),
        _ => 0,
    }
}

fn truthy_str(value: Option<&Value>) -> Option<String> {
    value
        .filter(|v| mtplx_api::request::truthy(v))
        .map(|v| py_str(Some(v)))
}

/// `_format_aime_question_line`: `Q 3  correct    answer=17    12.3s    34.0 tok/s`.
#[must_use]
pub fn question_line(event: &Value) -> String {
    let idx = int_or_zero(event.get("idx"));
    let status = truthy_str(event.get("status")).unwrap_or_else(|| "?".to_owned());
    let extracted = event.get("extracted").filter(|v| !v.is_null());
    let expected = event.get("expected").filter(|v| !v.is_null());
    let tokens = int_or_zero(event.get("reasoning_token_count"))
        + int_or_zero(event.get("answer_token_count"));
    let mut parts = vec![format!("Q{idx:>2}"), format!("{status:<9}")];
    parts.push(format!(
        "answer={}",
        extracted.map_or_else(|| "—".to_owned(), |v| py_str(Some(v)))
    ));
    if status != "correct"
        && let Some(expected) = expected
    {
        parts.push(format!("expected={}", py_str(Some(expected))));
    }
    if let Some(duration_ms) = as_number(event.get("duration_ms"))
        && duration_ms > 0.0
    {
        let seconds = duration_ms / 1000.0;
        parts.push(format!("{seconds:6.1}s"));
        if tokens != 0 {
            let rate = f64::from(i32::try_from(tokens).unwrap_or(i32::MAX)) / seconds;
            parts.push(format!("{rate:6.1} tok/s"));
        }
    }
    parts.join("  ")
}

/// `_format_aime_grid`: `✓` correct, `·` skipped, `✗` anything else, ten to
/// a row, a blank for a question the list skips.
#[must_use]
pub fn grid(per_question: &[Value]) -> Vec<String> {
    let mut marks: std::collections::BTreeMap<i64, &str> = std::collections::BTreeMap::new();
    for row in per_question {
        let idx = int_or_zero(row.get("idx"));
        let status = truthy_str(row.get("status")).unwrap_or_default();
        let mark = match status.as_str() {
            "correct" => "✓",
            "skipped" => "·",
            _ => "✗",
        };
        marks.insert(idx, mark);
    }
    let Some(&highest) = marks.keys().next_back() else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    let mut start = 1;
    while start <= highest {
        let end = (start + 9).min(highest);
        let cells: Vec<&str> = (start..=end)
            .map(|i| marks.get(&i).copied().unwrap_or(" "))
            .collect();
        lines.push(format!("  Q{start:>2}-{end:<2}  {}", cells.join(" ")));
        start += 10;
    }
    lines
}

/// `_print_aime_summary`, as the text it prints: a blank line, the grid, a
/// blank line, the headline and the model.
#[must_use]
pub fn summary_text(summary: &Value) -> String {
    let mut out = String::from("\n");
    let per_question = summary
        .get("per_question")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    for line in grid(per_question) {
        out.push_str(&line);
        out.push('\n');
    }
    out.push('\n');
    let state = truthy_str(summary.get("state")).unwrap_or_else(|| "done".to_owned());
    let mut headline = format!(
        "AIME {state}: {}/{}",
        py_str(summary.get("score")),
        py_str(summary.get("total"))
    );
    if let Some(accuracy) = as_number(summary.get("accuracy")) {
        let _ = write!(headline, "  ({:.1}%)", accuracy * 100.0);
    }
    if let Some(duration_ms) = as_number(summary.get("duration_ms"))
        && duration_ms > 0.0
    {
        let _ = write!(headline, "  in {:.1} min", duration_ms / 60000.0);
    }
    out.push_str(&headline);
    out.push('\n');
    if let Some(model) = truthy_str(summary.get("model")) {
        let _ = writeln!(out, "model: {model}");
    }
    out
}

/// The line `mtplx bench aime` prints when a question starts.
#[must_use]
pub fn started_line(event: &Value) -> String {
    let idx = int_or_zero(event.get("idx"));
    let attempt = match event.get("attempt") {
        Some(v) if mtplx_api::request::truthy(v) => int_or_zero(Some(v)),
        _ => 1,
    };
    let suffix = if attempt > 1 {
        format!(" (attempt {attempt})")
    } else {
        String::new()
    };
    format!("Q{idx:>2} running{suffix}...")
}

/// `GET /health` when it answers ok; otherwise why not, written to `out`.
async fn healthy(
    client: &reqwest::Client,
    base: &str,
    api_key: Option<&str>,
    out: &mut impl FnMut(&str),
) -> Option<Value> {
    let url = format!("{base}/health");
    let mut request = client.get(&url);
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    }
    let health = http::fetch_json(request, &url).await;
    if health.get("ok").is_some_and(mtplx_api::request::truthy) {
        return Some(health);
    }
    let auth = health.get("auth_required") == Some(&Value::Bool(true))
        || matches!(
            health.get("status").and_then(Value::as_i64),
            Some(401 | 403)
        );
    if auth {
        out(&format!("{AUTH_REQUIRED}\n"));
    } else {
        out(&format!("No MTPLX server is responding on {base}.\n"));
        out("Start one with the MTPLX app or: mtplx-rs serve --pack <pack>\n");
    }
    None
}

/// What `bench aime` was asked for.
pub struct Request {
    /// The server, without a trailing slash.
    pub base: String,
    pub api_key: Option<String>,
    /// Run the first [`aime_run::QUICK_QUESTIONS`] questions only.
    pub quick: bool,
    /// Also print the summary as JSON.
    pub json: bool,
    /// Where the run's file goes.
    pub persist_dir: PathBuf,
}

/// `_cmd_bench_aime`: the server's health, then the run, its progress and
/// summary written to `out` as Python prints them; the exit status (0 when
/// the run ends or is cancelled, 1 when it cannot start or fails).
pub async fn bench_aime(
    request: Request,
    cancel: impl Future<Output = ()>,
    out: &mut impl FnMut(&str),
) -> u8 {
    let base = request.base.clone();
    let client = match http::client(Duration::from_secs(3)) {
        Ok(client) => client,
        Err(message) => {
            out(&format!("error: {message}\n"));
            return 1;
        }
    };
    let Some(health) = healthy(&client, &base, request.api_key.as_deref(), out).await else {
        return 1;
    };
    out(&format!(
        "MTPLX AIME benchmark  ·  {base}  ·  model {}\n",
        py_str(health.get("model"))
    ));
    let model = match health.get("model").and_then(Value::as_str) {
        Some(model) if !model.is_empty() => model.to_owned(),
        _ => match http::first_model(&client, &base, request.api_key.as_deref()).await {
            Ok(model) => model,
            Err(message) => {
                out(&format!("error: {message}\n"));
                return 1;
            }
        },
    };
    let mut problems = match aime_run::dataset() {
        Ok(problems) => problems,
        Err(message) => {
            out(&format!("error: {message}\n"));
            return 1;
        }
    };
    if request.quick {
        problems.truncate(aime_run::QUICK_QUESTIONS);
    }
    let run_id = aime_run::new_run_id(chrono::Utc::now());
    let options = Options {
        base,
        api_key: request.api_key.clone(),
        model,
        run_id: run_id.clone(),
        persist_dir: request.persist_dir.clone(),
        problems,
        // Python's production runner makes the rescue pass; the CLI does.
        visible_submission: true,
    };
    let mut runner = match Runner::new(options) {
        Ok(runner) => runner,
        Err(message) => {
            out(&format!("error: could not start the AIME run: {message}\n"));
            return 1;
        }
    };
    out(&format!(
        "run {run_id}  ·  {} questions  ·  Ctrl-C cancels\n",
        runner.total()
    ));
    let mut done = None;
    let mut failure = None;
    let state = runner
        .run(
            cancel,
            &mut |event: &Value| match event.get("event").and_then(Value::as_str) {
                Some("question_started") => out(&format!("{}\n", started_line(event))),
                Some("question_done") => out(&format!("{}\n", question_line(event))),
                Some("run_done") => done = Some(event.clone()),
                Some("error") => failure = Some(event.clone()),
                _ => {}
            },
        )
        .await;
    let summary = match (state, done, failure) {
        (State::Done, Some(summary), _) => summary,
        (State::Error, _, Some(event)) => {
            let message = event
                .get("message")
                .filter(|m| mtplx_api::request::truthy(m))
                .map_or_else(|| py_str(Some(&event)), |m| py_str(Some(m)));
            out(&format!("error: {message}\n"));
            return 1;
        }
        _ => runner.snapshot(),
    };
    out(&summary_text(&summary));
    if request.json {
        out(&format!("{}\n", pyjson::pretty(&summary)));
    }
    0
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::{grid, question_line, started_line, summary_text};

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/aime_format.json"))
            .expect("aime_format fixture is JSON")
    }

    #[test]
    fn question_lines_match_python() {
        let fixture = fixture();
        for case in fixture["question_lines"].as_array().expect("cases") {
            assert_eq!(question_line(&case["event"]), case["line"], "{case}");
        }
    }

    #[test]
    fn grids_match_python() {
        let fixture = fixture();
        for case in fixture["grids"].as_array().expect("cases") {
            let rows = case["per_question"].as_array().expect("rows");
            let lines: Vec<Value> = grid(rows).into_iter().map(Value::String).collect();
            assert_eq!(&Value::Array(lines), &case["lines"], "{case}");
        }
    }

    #[test]
    fn summaries_match_python() {
        let fixture = fixture();
        for case in fixture["summaries"].as_array().expect("cases") {
            assert_eq!(summary_text(&case["summary"]), case["stdout"], "{case}");
        }
    }

    #[test]
    fn started_lines() {
        let event = serde_json::json!({"idx": 3, "attempt": 1});
        assert_eq!(started_line(&event), "Q 3 running...");
        let event = serde_json::json!({"idx": 12, "attempt": 2});
        assert_eq!(started_line(&event), "Q12 running (attempt 2)...");
    }
}
