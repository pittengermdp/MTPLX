//! The AIME 2026 runner, client side: `AIMERunner`
//! (`mtplx/benchmarks/runners/aime.py`) driving a running server's
//! `/v1/chat/completions` one question at a time, as the Python server runs
//! it for `mtplx bench aime`.
//!
//! Each question streams with thinking on; the stream stops at the first
//! stable visible answer (`candidate_answer=N` or `\boxed{N}`), cancels the
//! request on the server and grades. Rows and the closing summary line go to
//! `~/.mtplx/benchmarks/aime/<run_id>.jsonl` in Python's shape and key order.
//!
//! The rescue pass Python adds after a reasoning-only or capped answer is
//! the visible submission: a second request (`-submit1`) that forces a
//! visible answer, graded on top of the first pass. Cap recovery and answer
//! verification only run with thinking off or an explicit policy, which this
//! runner never sets, so their rows stay recorded as absent, as Python
//! records them when they are off.

use std::fs::OpenOptions;
use std::future::Future;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Duration;

use chrono::{DateTime, SubsecRound as _, Utc};
use serde_json::{Map, Value, json};

use crate::aime::{self, GradeStatus};
use crate::{declared, pyjson, pytext};

/// The only year the dataset ships.
pub const YEAR: i64 = 2026;
/// `mtplx/benchmarks/prompts/aime_2026.jsonl`, built in.
pub const DATASET: &str = include_str!("../../../../mtplx/benchmarks/prompts/aime_2026.jsonl");
/// The questions `--quick` runs (the server's `question_limit` of 5).
pub const QUICK_QUESTIONS: usize = 5;

/// `SYSTEM_PROMPT`: the solver prompt with thinking on.
pub const SYSTEM_PROMPT: &str = concat!(
    "You are solving AIME problems. The runner scores only visible content ",
    "after </think>; it never scores hidden reasoning. Close the reasoning ",
    "block with </think> and present your solution in visible content. Do ",
    "not put candidate_answer or a boxed final answer inside hidden ",
    "reasoning. End visible content with exactly two lines: ",
    "candidate_answer=N and \\boxed{N}, where N is the requested integer. ",
    "Do not repeat these instructions."
);
/// `USER_PROMPT_SUFFIX`.
pub const USER_PROMPT_SUFFIX: &str = concat!(
    "\n\nClose hidden reasoning with </think> and present your solution in ",
    "visible content. End with exactly candidate_answer=N and \\boxed{N}."
);
/// `FAST_SYSTEM_PROMPT`: the solver prompt with thinking off.
pub const FAST_SYSTEM_PROMPT: &str = concat!(
    "You are solving AIME problems. Hidden reasoning is disabled: write ",
    "your solution directly in visible content. End with exactly two lines: ",
    "candidate_answer=N and \\boxed{N}, where N is the requested integer. ",
    "Do not repeat these instructions."
);
/// `FAST_USER_PROMPT_SUFFIX`.
pub const FAST_USER_PROMPT_SUFFIX: &str = concat!(
    "\n\nWhen the requested integer N is determined, end with exactly ",
    "candidate_answer=N and \\boxed{N}."
);
/// `VISIBLE_SUBMISSION_SYSTEM_PROMPT`: the prompt of the rescue pass a
/// reasoning-only first pass gets.
pub const VISIBLE_SUBMISSION_SYSTEM_PROMPT: &str = concat!(
    "You are continuing a reasoning-enabled AIME attempt for a live local ",
    "benchmark. You are not given the official answer key. The previous ",
    "assistant response produced hidden scratch but did not submit visible ",
    "answer content. Keep reasoning enabled. Continue naturally from the prior ",
    "scratch if it is useful, correct it if it is wrong, and submit the ",
    "answer visibly as candidate_answer=N and \\boxed{N}. The runner scores ",
    "only visible content from this pass, never hidden reasoning."
);

/// `PROGRESS_TRACE_MILESTONES`.
const MILESTONES: [(&str, i64); 5] = [
    ("first_token", 1),
    ("first_32", 32),
    ("first_64", 64),
    ("first_128", 128),
    ("first_256", 256),
];
/// The progress fields a milestone sample keeps.
const PROGRESS_FIELDS: [&str; 9] = [
    "decode_tok_s",
    "display_decode_tok_s",
    "request_tok_s",
    "decode_elapsed_s",
    "request_elapsed_s",
    "dashboard_progress_decision_time_s",
    "dashboard_progress_registry_update_time_s",
    "dashboard_progress_rolling_update_time_s",
    "dashboard_progress_bus_publish_time_s",
];
/// How often, and how far apart, the final metrics of an early-stopped
/// request are looked for in `/metrics`.
const METRICS_TRIES: usize = 50;
const METRICS_PAUSE: Duration = Duration::from_millis(200);
/// The limit on the cancel and metrics requests.
const SIDE_TIMEOUT: Duration = Duration::from_secs(2);

/// One problem of the dataset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    pub id: String,
    pub set: String,
    pub year: i64,
    pub index: i64,
    pub problem: String,
    pub answer: i64,
    pub source: String,
}

/// `load_dataset`: the problems of a JSONL text, which must hold 30.
///
/// # Errors
/// A line that is not JSON or lacks a field, or a count other than 30.
pub fn load_dataset(text: &str) -> Result<Vec<Problem>, String> {
    let mut problems = Vec::new();
    for (number, raw) in text.split('\n').enumerate() {
        let raw = pytext::strip(raw);
        if raw.is_empty() {
            continue;
        }
        let line = number + 1;
        let object: Value = serde_json::from_str(raw)
            .map_err(|error| format!("aime_2026.jsonl:{line} invalid JSON: {error}"))?;
        let text_of = |key: &str| -> Result<String, String> {
            object
                .get(key)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("aime_2026.jsonl:{line}: no text {key:?}"))
        };
        let int_of = |key: &str| -> Result<i64, String> {
            object
                .get(key)
                .and_then(Value::as_i64)
                .ok_or_else(|| format!("aime_2026.jsonl:{line}: no integer {key:?}"))
        };
        problems.push(Problem {
            id: text_of("id")?,
            set: text_of("set")?,
            year: int_of("year")?,
            index: int_of("index")?,
            problem: text_of("problem")?,
            answer: int_of("answer")?,
            source: object
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        });
    }
    if problems.len() != 30 {
        return Err(format!("expected 30 problems, got {}", problems.len()));
    }
    Ok(problems)
}

/// The built-in dataset.
///
/// # Errors
/// Never for the shipped file; see [`load_dataset`].
pub fn dataset() -> Result<Vec<Problem>, String> {
    load_dataset(DATASET)
}

/// `aime_prompt_messages`: the system and user messages of a question.
#[must_use]
pub fn prompt_messages(problem: &Problem, thinking: bool) -> Value {
    let (system, suffix) = if thinking {
        (SYSTEM_PROMPT, USER_PROMPT_SUFFIX)
    } else {
        (FAST_SYSTEM_PROMPT, FAST_USER_PROMPT_SUFFIX)
    };
    json!([
        {"role": "system", "content": system},
        {"role": "user", "content": format!("{}{suffix}", problem.problem)},
    ])
}

/// `aime_visible_submission_messages`: the rescue pass's messages. The full
/// prior scratch goes in as untrusted working notes; whatever visible content
/// the first pass left behind goes in as well, and the pass has to end with
/// the submission lines.
#[must_use]
pub fn visible_submission_messages(problem: &Problem, reasoning: &str, answer: &str) -> Value {
    let visible_section = if answer.is_empty() {
        String::new()
    } else {
        format!("\n\nPrevious visible content, untrusted:\n{answer}")
    };
    json!([
        {"role": "system", "content": VISIBLE_SUBMISSION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": format!(
                "{}\n\nPrevious hidden scratch, untrusted:\n{reasoning}{visible_section}\n\nSubmit the requested AIME integer visibly now. Do not use the official answer key. Do not restart the solution. Do not enumerate cases again. If the scratch is reliable, submit from it; if it is incomplete, finish only the missing arithmetic. Keep reasoning enabled and end with exactly candidate_answer=N and \\boxed{{N}}.",
                problem.problem
            ),
        },
    ])
}

/// `_new_run_id`: `aime-2026-20261214T150000Z-abc123`.
#[must_use]
pub fn new_run_id(now: DateTime<Utc>) -> String {
    let short = uuid::Uuid::new_v4().simple().to_string();
    format!(
        "aime-{YEAR}-{}-{}",
        now.format("%Y%m%dT%H%M%SZ"),
        &short[..6]
    )
}

/// `_iso`: `2026-12-14T14:52:47.411508Z`, without the fraction when it is
/// zero, as `isoformat` writes it.
#[must_use]
pub fn iso(at: DateTime<Utc>) -> String {
    let micros = at.timestamp_subsec_micros();
    let whole = at.format("%Y-%m-%dT%H:%M:%S");
    if micros == 0 {
        format!("{whole}Z")
    } else {
        format!("{whole}.{micros:06}Z")
    }
}

/// `chatcmpl-{run_id}-q{idx}-a{attempt}`.
#[must_use]
pub fn request_id(run_id: &str, idx: usize, attempt: i64) -> String {
    format!("chatcmpl-{run_id}-q{idx}-a{attempt}")
}

/// `~/.mtplx/benchmarks/aime`.
#[must_use]
pub fn default_persist_dir() -> PathBuf {
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join(".mtplx/benchmarks/aime")
}

/// The time now, to the microsecond Python keeps.
fn now() -> DateTime<Utc> {
    Utc::now().trunc_subsecs(6)
}

/// `int(round((end - start) * 1000.0))`, rounding half to even.
fn millis_between(start: DateTime<Utc>, end: DateTime<Utc>) -> i64 {
    let micros = (end - start).num_microseconds().unwrap_or(i64::MAX);
    let (whole, rest) = (micros.div_euclid(1000), micros.rem_euclid(1000));
    if rest > 500 || (rest == 500 && whole % 2 != 0) {
        whole + 1
    } else {
        whole
    }
}

/// A count as a JSON-sized integer.
fn count(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// The last `n` characters of `text`, as `text[-n:]`.
fn tail(text: &str, n: usize) -> String {
    let skip = text.chars().count().saturating_sub(n);
    text.chars().skip(skip).collect()
}

/// `int(value)` for what a stats or usage field may hold; `None` where
/// Python raises `TypeError` or `ValueError`.
fn int_value(value: &Value) -> Option<i64> {
    match value {
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::Number(number) => number.as_i64().or_else(|| {
            number
                .as_f64()
                .filter(|x| x.is_finite())
                .and_then(|x| format!("{:.0}", x.trunc()).parse().ok())
        }),
        Value::String(text) => pytext::parse_int(text),
        _ => None,
    }
}

/// `_int_stat`: the first of `keys` that reads as an integer, in the stats
/// and then in the usage, floored at zero.
fn int_stat(stats: &Map<String, Value>, usage: &Map<String, Value>, keys: &[&str]) -> Option<i64> {
    for source in [stats, usage] {
        for key in keys {
            let Some(value) = source.get(*key) else {
                continue;
            };
            if value.is_null() || value.is_object() {
                continue;
            }
            if let Some(n) = int_value(value) {
                return Some(n.max(0));
            }
        }
    }
    None
}

/// `_nested_int_stat`: `source[outer][inner]` of the first source where
/// `outer` is an object, a missing or falsy value counting as 0.
fn nested_int_stat(
    stats: &Map<String, Value>,
    usage: &Map<String, Value>,
    outer: &str,
    inner: &str,
) -> Option<i64> {
    for source in [stats, usage] {
        let Some(object) = source.get(outer).and_then(Value::as_object) else {
            continue;
        };
        match object.get(inner) {
            Some(value) if mtplx_api::request::truthy(value) => {
                if let Some(n) = int_value(value) {
                    return Some(n.max(0));
                }
            }
            _ => return Some(0),
        }
    }
    None
}

/// `_stream_text_token_estimate`: the words of the text.
fn token_estimate(text: &str) -> i64 {
    count(pytext::split(text).count())
}

/// `_question_metrics_need_backfill`.
fn needs_backfill(stats: &Map<String, Value>) -> bool {
    stats.is_empty()
        || !stats.contains_key("completion_tokens")
        || !stats.contains_key("request_temperature")
        || !stats.contains_key("effective_temperature")
}

/// How the run ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Idle,
    Running,
    Done,
    Cancelled,
    Error,
}

impl State {
    /// `RunState.value`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Done => "done",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }
}

/// `AIMEVisibleSubmission`: the second pass's evidence, kept as the row
/// reads it. Its mode is always `visible_submission`.
#[derive(Default)]
struct Submission {
    request_id: String,
    final_answer: Option<i64>,
    commit_source: Option<&'static str>,
    reasoning: String,
    answer: String,
    usage: Map<String, Value>,
    stats: Map<String, Value>,
    duration_ms: i64,
}

/// One question's outcome, as `QuestionResult` keeps it.
#[derive(Default)]
struct Question {
    started_at: Option<DateTime<Utc>>,
    ended_at: Option<DateTime<Utc>>,
    extracted: Option<i64>,
    status: Option<GradeStatus>,
    reasoning_tokens: i64,
    answer_tokens: i64,
    reasoning: String,
    answer: String,
    reasoning_events: i64,
    answer_events: i64,
    reasoning_chars: i64,
    answer_chars: i64,
    progress_events: i64,
    milestones: Map<String, Value>,
    /// `reasoning_finalizer_handoff` and its trigger: set when the rescue
    /// pass starts, kept when the pass fails.
    finalizer_handoff: bool,
    finalizer_trigger_source: Option<&'static str>,
    finalizer_trigger_completion_tokens: Option<i64>,
    /// The rescue pass's evidence, when it ran.
    submission: Option<Submission>,
    error: Option<String>,
    attempts: i64,
}

impl Question {
    fn duration_ms(&self) -> Option<i64> {
        Some(millis_between(self.started_at?, self.ended_at?))
    }

    fn status_value(&self) -> Value {
        self.status.map_or(Value::Null, |s| json!(s.as_str()))
    }

    /// Ready for a new attempt.
    fn reset(&mut self) {
        let attempts = self.attempts;
        *self = Self {
            attempts,
            ..Self::default()
        };
    }

    /// `_observe_stream_progress`: count the progress event and keep the
    /// first sample past each milestone.
    fn observe_progress(&mut self, progress: &Map<String, Value>) {
        self.progress_events += 1;
        let tokens = progress
            .get("completion_tokens")
            .filter(|v| mtplx_api::request::truthy(v))
            .and_then(int_value)
            .unwrap_or(0)
            .max(0);
        for (name, threshold) in MILESTONES {
            if tokens < threshold || self.milestones.contains_key(name) {
                continue;
            }
            let mut sample = Map::new();
            sample.insert("completion_tokens".into(), json!(tokens));
            for field in PROGRESS_FIELDS {
                let number = match progress.get(field) {
                    Some(Value::Number(n)) => n.as_f64(),
                    Some(Value::Bool(flag)) => Some(if *flag { 1.0 } else { 0.0 }),
                    _ => None,
                };
                if let Some(x) = number.filter(|x| *x >= 0.0)
                    && let Some(n) = serde_json::Number::from_f64(x)
                {
                    sample.insert(field.into(), Value::Number(n));
                }
            }
            self.milestones.insert(name.into(), Value::Object(sample));
        }
    }

    /// `_populate_result_token_counts`.
    fn count_tokens(&mut self, usage: &Map<String, Value>, stats: &Map<String, Value>) {
        let mut reasoning = int_stat(stats, usage, &["reasoning_tokens"]).or_else(|| {
            nested_int_stat(
                stats,
                usage,
                "completion_tokens_details",
                "reasoning_tokens",
            )
        });
        let mut answer = int_stat(stats, usage, &["answer_tokens"]);
        if reasoning.is_none() && !self.reasoning.is_empty() {
            reasoning = Some(token_estimate(&self.reasoning));
        }
        if answer.is_none() && !self.answer.is_empty() {
            answer = Some(token_estimate(&self.answer));
        }
        self.reasoning_tokens = reasoning.unwrap_or(0);
        self.answer_tokens = answer.unwrap_or(0);
    }

    /// The rescue pass's answer, graded on top of the first pass: the texts
    /// and the token counts merge, and the answer the pass ended with becomes
    /// the question's. Returns the commit source naming the pass that
    /// answered.
    fn absorb_submission(&mut self, submission: Submission) -> String {
        self.reasoning.push_str(&submission.reasoning);
        self.answer.push_str(&submission.answer);
        self.reasoning_tokens += submission_reasoning_tokens(&submission.usage, &submission.stats);
        self.answer_tokens += submission_answer_tokens(&submission.usage, &submission.stats);
        let source = match submission.final_answer {
            Some(answer) => {
                self.extracted = Some(answer);
                match submission.commit_source {
                    Some(source) => format!("visible_submission_{source}"),
                    None => "visible_submission_answer".to_owned(),
                }
            }
            None => "visible_submission_no_answer".to_owned(),
        };
        self.submission = Some(submission);
        source
    }
}

/// What a question's stream has given so far.
#[derive(Default)]
struct Live {
    usage: Map<String, Value>,
    stats: Map<String, Value>,
    commit: Option<(i64, &'static str)>,
    /// The request is open: a cancel now keeps what came as a row.
    streaming: bool,
}

impl Live {
    /// Take in one chunk; true when it completes a visible answer.
    fn absorb(&mut self, chunk: &Map<String, Value>, question: &mut Question) -> bool {
        if let Some(progress) = chunk.get("mtplx_progress").and_then(Value::as_object) {
            question.observe_progress(progress);
        }
        self.take_usage(chunk);
        let choices = chunk.get("choices").and_then(Value::as_array);
        for choice in choices.into_iter().flatten() {
            let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                continue;
            };
            let text_of = |key: &str| {
                delta
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
            };
            if let Some(text) = text_of("reasoning_content") {
                question.reasoning.push_str(text);
                question.reasoning_events += 1;
                question.reasoning_chars += count(text.chars().count());
            }
            if let Some(text) = text_of("content") {
                question.answer.push_str(text);
                question.answer_events += 1;
                question.answer_chars += count(text.chars().count());
                if let Some(commit) = aime::stream_commit(&question.answer) {
                    self.commit = Some(commit);
                    return true;
                }
            }
        }
        false
    }

    /// A chunk's `usage` and `mtplx_stats`, when it has them.
    fn take_usage(&mut self, chunk: &Map<String, Value>) {
        let truthy = |key: &str| {
            chunk
                .get(key)
                .filter(|v| mtplx_api::request::truthy(v))
                .map(|v| v.as_object().cloned().unwrap_or_default())
        };
        if let Some(usage) = truthy("usage") {
            self.usage = usage;
        }
        if let Some(stats) = truthy("mtplx_stats") {
            self.stats = stats;
        }
    }
}

/// The `data:` payload of one SSE line, when it carries a chunk.
fn chunk_of(raw: &[u8]) -> Option<Map<String, Value>> {
    let line = String::from_utf8_lossy(raw);
    let line = line.trim_end_matches(['\n', '\r']);
    let data = pytext::strip(line.strip_prefix("data:")?);
    if data.is_empty() || data == "[DONE]" {
        return None;
    }
    match serde_json::from_str(data) {
        Ok(Value::Object(chunk)) => Some(chunk),
        _ => None,
    }
}

/// The text httpx gives for a request that never got an answer.
fn send_error(error: &reqwest::Error) -> String {
    if error.is_connect() {
        "All connection attempts failed".to_owned()
    } else {
        error.to_string()
    }
}

/// What a run needs to know.
pub struct Options {
    /// The server, without a trailing slash.
    pub base: String,
    pub api_key: Option<String>,
    /// The model to name in requests and rows.
    pub model: String,
    pub run_id: String,
    /// Where `<run_id>.jsonl` goes.
    pub persist_dir: PathBuf,
    pub problems: Vec<Problem>,
    /// `_visible_submission_enabled`: make the rescue pass Python's
    /// production runner makes when a question ends in reasoning with no
    /// visible answer. The recorded scenarios ran with it off.
    pub visible_submission: bool,
}

/// What a question ended in.
enum Step {
    Next,
    Cancelled,
}

/// A run of the benchmark against one server.
pub struct Runner {
    options: Options,
    client: reqwest::Client,
    path: PathBuf,
    questions: Vec<Question>,
    state: State,
    started_at: Option<DateTime<Utc>>,
    ended_at: Option<DateTime<Utc>>,
    /// Python's `current_idx`, `_current_attempt` and `_current_request_id`:
    /// the question the runner is on and the id of its request. Python sets
    /// them when a question starts and resets them in `_on_done`, which runs
    /// after the cancel route has already answered with a snapshot — the
    /// summary `bench aime` prints and `--json` dumps for a cancelled run —
    /// so the port keeps the last question's values once the run ends.
    current_idx: i64,
    current_attempt: i64,
    current_request_id: Option<String>,
}

impl Runner {
    /// A runner, its directory made.
    ///
    /// # Errors
    /// No problems, or a directory or client that cannot be made.
    pub fn new(options: Options) -> Result<Self, String> {
        if options.problems.is_empty() {
            return Err("problems must be non-empty".to_owned());
        }
        std::fs::create_dir_all(&options.persist_dir)
            .map_err(|error| format!("{}: {error}", options.persist_dir.display()))?;
        let client = reqwest::Client::builder()
            .build()
            .map_err(|error| format!("building the HTTP client: {error}"))?;
        let path = options
            .persist_dir
            .join(format!("{}.jsonl", options.run_id));
        let questions = options
            .problems
            .iter()
            .map(|_| Question::default())
            .collect();
        Ok(Self {
            options,
            client,
            path,
            questions,
            state: State::Idle,
            started_at: None,
            ended_at: None,
            current_idx: 0,
            current_attempt: 0,
            current_request_id: None,
        })
    }

    /// The questions in the run.
    #[must_use]
    pub fn total(&self) -> usize {
        self.questions.len()
    }

    /// The run's JSONL file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// How the run stands.
    #[must_use]
    pub fn state(&self) -> State {
        self.state
    }

    fn score(&self) -> i64 {
        count(
            self.questions
                .iter()
                .filter(|q| q.status == Some(GradeStatus::Correct))
                .count(),
        )
    }

    fn accuracy(&self) -> Value {
        let completed = self.questions.iter().filter(|q| q.status.is_some()).count();
        if completed == 0 {
            return Value::Null;
        }
        let ratio = |n: i64| f64::from(i32::try_from(n).unwrap_or(i32::MAX));
        json!(ratio(self.score()) / ratio(count(completed)))
    }

    fn elapsed_ms(&self) -> Value {
        self.started_at.map_or(Value::Null, |start| {
            json!(millis_between(start, self.ended_at.unwrap_or_else(now)))
        })
    }

    /// `_prompt_provenance`: the prompts of a thinking run.
    fn prompts() -> Value {
        json!({
            "enable_thinking": true,
            "system": SYSTEM_PROMPT,
            "user_suffix": USER_PROMPT_SUFFIX,
        })
    }

    /// `_rescue_policy_payload`: no pass may change an answer.
    fn rescue_policy() -> Value {
        json!({
            "answer_verification": "off",
            "answer_verification_attempts": 2,
            "cap_recovery": "off",
            "active": false,
            "gemma_non_thinking_exception": false,
        })
    }

    /// `snapshot()`: the run as `GET .../{run_id}` shows it: its state, its
    /// questions and the request it is on, `current_request_id` included.
    #[must_use]
    pub fn snapshot(&self) -> Value {
        let epoch = |at: Option<DateTime<Utc>>| {
            at.map_or(Value::Null, |at| {
                let micros = at.timestamp_micros();
                let seconds = micros.div_euclid(1_000_000);
                let fraction = micros.rem_euclid(1_000_000);
                serde_json::from_str(&format!("{seconds}.{fraction:06}")).unwrap_or(Value::Null)
            })
        };
        let per_question: Vec<Value> = self
            .questions
            .iter()
            .zip(&self.options.problems)
            .enumerate()
            .map(|(i, (q, problem))| {
                json!({
                    "idx": i + 1,
                    "id": problem.id,
                    "set": problem.set,
                    "expected": problem.answer,
                    "extracted": q.extracted,
                    "status": q.status_value(),
                    "attempts": q.attempts,
                    "duration_ms": q.duration_ms(),
                    "reasoning_token_count": q.reasoning_tokens,
                    "answer_token_count": q.answer_tokens,
                    "answer_verification_resolution": null,
                })
            })
            .collect();
        json!({
            "run_id": self.options.run_id,
            "year": YEAR,
            "state": self.state.as_str(),
            "model": self.options.model,
            "total": self.total(),
            "score": self.score(),
            "accuracy": self.accuracy(),
            "current_idx": self.current_idx,
            "current_attempt": self.current_attempt,
            "current_request_id": self
                .current_request_id
                .as_ref()
                .map_or(Value::Null, |id| json!(id)),
            "started_at": epoch(self.started_at),
            "ended_at": epoch(self.ended_at),
            "elapsed_ms": self.elapsed_ms(),
            "paused": false,
            "decode_profile": null,
            "mtp_enabled": null,
            "depth": null,
            "answer_verification": "off",
            "prompts": Self::prompts(),
            "rescue_policy": Self::rescue_policy(),
            "per_question": per_question,
        })
    }

    fn run_done_payload(&self) -> Value {
        let per_question: Vec<Value> = self
            .questions
            .iter()
            .zip(&self.options.problems)
            .enumerate()
            .map(|(i, (q, problem))| {
                json!({
                    "idx": i + 1,
                    "id": problem.id,
                    "status": q.status_value(),
                    "duration_ms": q.duration_ms(),
                })
            })
            .collect();
        json!({
            "event": "run_done",
            "run_id": self.options.run_id,
            "state": self.state.as_str(),
            "score": self.score(),
            "total": self.total(),
            "accuracy": self.accuracy(),
            "duration_ms": self.elapsed_ms(),
            "model": self.options.model,
            "prompts": Self::prompts(),
            "rescue_policy": Self::rescue_policy(),
            "per_question": per_question,
        })
    }

    fn run_cancelled_payload(&self) -> Value {
        let completed = self.questions.iter().filter(|q| q.status.is_some()).count();
        json!({
            "event": "run_cancelled",
            "run_id": self.options.run_id,
            "state": self.state.as_str(),
            "score": self.score(),
            "completed": completed,
            "total": self.total(),
            "duration_ms": self.elapsed_ms(),
            "model": self.options.model,
        })
    }

    /// Run every question, telling `on_event` what Python's runner pushes
    /// (`run_started`, `question_started`, the rescue pass's
    /// `visible_submission_started` and `visible_submission_done` when it
    /// runs, `question_done`, then `run_done`, `run_cancelled` or `error`),
    /// until the questions end or `cancel` resolves. The summary line closes
    /// the file however it ends.
    pub async fn run(
        &mut self,
        cancel: impl Future<Output = ()>,
        on_event: &mut impl FnMut(&Value),
    ) -> State {
        self.started_at = Some(now());
        self.state = State::Running;
        on_event(&json!({
            "event": "run_started",
            "run_id": self.options.run_id,
            "total": self.total(),
            "model": self.options.model,
            "started_at": self.started_at.map(iso),
            "answer_verification": "off",
        }));
        let mut cancel = std::pin::pin!(cancel);
        let mut failure = None;
        let mut cancelled = false;
        for idx in 1..=self.total() {
            match self.question(idx, &mut cancel, on_event).await {
                Ok(Step::Next) => {}
                Ok(Step::Cancelled) => {
                    cancelled = true;
                    break;
                }
                Err(message) => {
                    failure = Some(message);
                    break;
                }
            }
        }
        self.ended_at = Some(now());
        if cancelled {
            self.state = State::Cancelled;
            on_event(&self.run_cancelled_payload());
        } else if let Some(message) = failure {
            self.state = State::Error;
            on_event(&json!({
                "event": "error",
                "run_id": self.options.run_id,
                "message": message,
                "recoverable": false,
            }));
        } else {
            self.state = State::Done;
            on_event(&self.run_done_payload());
        }
        self.persist_summary();
        self.state
    }

    /// `_run_one_question`, for the first attempt at question `idx`.
    async fn question(
        &mut self,
        idx: usize,
        cancel: &mut std::pin::Pin<&mut impl Future<Output = ()>>,
        on_event: &mut impl FnMut(&Value),
    ) -> Result<Step, String> {
        let problem = self.options.problems[idx - 1].clone();
        let question = &mut self.questions[idx - 1];
        question.attempts += 1;
        let attempt = question.attempts;
        question.reset();
        question.started_at = Some(now());
        let request_id = request_id(&self.options.run_id, idx, attempt);
        self.current_idx = count(idx);
        self.current_attempt = attempt;
        self.current_request_id = Some(request_id.clone());
        on_event(&json!({
            "event": "question_started",
            "run_id": self.options.run_id,
            "idx": idx,
            "attempt": attempt,
            "request_id": request_id,
            "id": problem.id,
            "set": problem.set,
            "year": problem.year,
            "problem": problem.problem,
        }));
        let mut live = Live::default();
        let finished = {
            let work = Self::stream_and_backfill(
                &self.client,
                &self.options,
                &problem,
                (idx, attempt, &request_id),
                &mut self.questions[idx - 1],
                &mut live,
            );
            tokio::select! {
                biased;
                () = cancel.as_mut() => None,
                result = work => Some(result),
            }
        };
        let Some(result) = finished else {
            cancel_request(&self.client, &self.options, &request_id).await;
            if live.streaming {
                self.stop_cancelled(idx, attempt, &request_id, live).await;
            }
            return Ok(Step::Cancelled);
        };
        let stats = result?;
        let mut commit_source = self.count_and_extract(idx, &live.usage, &stats, live.commit);
        // The rescue pass for a first pass that left no visible answer.
        let step = self
            .rescue(
                (idx, attempt, &request_id),
                &live.usage,
                &stats,
                &mut commit_source,
                cancel,
                on_event,
            )
            .await?;
        if let Step::Cancelled = step {
            return Ok(Step::Cancelled);
        }
        let question = &mut self.questions[idx - 1];
        question.ended_at = Some(now());
        question.status = Some(aime::grade(question.extracted, problem.answer));
        on_event(&json!({
            "event": "question_done",
            "run_id": self.options.run_id,
            "idx": idx,
            "attempt": attempt,
            "request_id": request_id,
            "id": problem.id,
            "extracted": question.extracted,
            "expected": problem.answer,
            "status": question.status_value(),
            "duration_ms": question.duration_ms(),
            "reasoning_token_count": question.reasoning_tokens,
            "answer_token_count": question.answer_tokens,
            "commit_source": commit_source,
        }));
        self.persist_question(
            idx,
            attempt,
            &request_id,
            &live.usage,
            &stats,
            commit_source.as_deref(),
        );
        Ok(Step::Next)
    }

    /// The first pass's grading: the tokens its stream and the metrics
    /// counted, and the answer its visible text ends with, if any. Returns
    /// the commit source naming the stream that committed, if any.
    fn count_and_extract(
        &mut self,
        idx: usize,
        usage: &Map<String, Value>,
        stats: &Map<String, Value>,
        commit: Option<(i64, &'static str)>,
    ) -> Option<String> {
        let question = &mut self.questions[idx - 1];
        question.count_tokens(usage, stats);
        match declared::final_visible_answer(&question.answer) {
            None => {
                question.extracted = commit.map(|(value, _)| value);
                commit.map(|(_, source)| format!("visible_stream_{source}"))
            }
            Some((value, source)) => {
                question.extracted = Some(value);
                Some(commit.map_or_else(
                    || source.to_owned(),
                    |(_, stream)| format!("visible_stream_{stream}"),
                ))
            }
        }
    }

    /// `_should_run_visible_submission` and the pass it runs: a first pass
    /// that left no visible answer gets the rescue request, and its answer is
    /// graded on top. The handoff fields are set before the request; a failed
    /// pass keeps the first pass and the row's error names the failure; a
    /// cancelled rescue keeps it ungraded and ends the run. Does nothing when
    /// the flag is off or the first pass already answered.
    async fn rescue(
        &mut self,
        (idx, attempt, request_id): (usize, i64, &str),
        usage: &Map<String, Value>,
        stats: &Map<String, Value>,
        commit_source: &mut Option<String>,
        cancel: &mut std::pin::Pin<&mut impl Future<Output = ()>>,
        on_event: &mut impl FnMut(&Value),
    ) -> Result<Step, String> {
        let question = &mut self.questions[idx - 1];
        if !self.options.visible_submission
            || question.extracted.is_some()
            || question.reasoning.trim().is_empty()
        {
            return Ok(Step::Next);
        }
        question.finalizer_handoff = true;
        question.finalizer_trigger_source = Some("reasoning_only_no_visible_answer");
        question.finalizer_trigger_completion_tokens =
            int_stat(stats, usage, &["completion_tokens", "answer_tokens"]);
        let problem = &self.options.problems[idx - 1];
        let rescue = visible_submission(
            &self.client,
            &self.options,
            problem,
            (idx, attempt, request_id),
            question,
            on_event,
        );
        let outcome = {
            tokio::select! {
                biased;
                () = cancel.as_mut() => None,
                result = rescue => Some(result),
            }
        };
        let Some(outcome) = outcome else {
            // Cancelled mid-rescue: Python keeps the first pass, ungraded,
            // with the run ending cancelled.
            question.ended_at = Some(now());
            question.status = None;
            question.error = Some("cancelled".to_owned());
            self.persist_question(
                idx,
                attempt,
                request_id,
                usage,
                stats,
                commit_source.as_deref(),
            );
            return Ok(Step::Cancelled);
        };
        match outcome {
            Ok(submission) => {
                *commit_source = Some(question.absorb_submission(submission));
            }
            Err(message) => {
                question.error = Some(format!("visible_submission_failed: {message}"));
            }
        }
        Ok(Step::Next)
    }

    /// The question's stream, then its final metrics when the stream did not
    /// carry them.
    async fn stream_and_backfill(
        client: &reqwest::Client,
        options: &Options,
        problem: &Problem,
        (idx, attempt, request_id): (usize, i64, &str),
        question: &mut Question,
        live: &mut Live,
    ) -> Result<Map<String, Value>, String> {
        live.streaming = true;
        stream(
            client,
            options,
            problem,
            (idx, attempt, request_id),
            question,
            live,
        )
        .await?;
        live.streaming = false;
        Ok(backfill(client, options, request_id, live.stats.clone()).await)
    }

    /// `_persist_controlled_question_stop` for a run cancelled mid-stream:
    /// what came is kept, ungraded.
    async fn stop_cancelled(&mut self, idx: usize, attempt: i64, request_id: &str, live: Live) {
        let stats = backfill(&self.client, &self.options, request_id, live.stats.clone()).await;
        let question = &mut self.questions[idx - 1];
        question.ended_at = Some(now());
        question.extracted = None;
        question.status = None;
        question.error = Some("cancelled".to_owned());
        question.count_tokens(&live.usage, &stats);
        self.persist_question(idx, attempt, request_id, &live.usage, &stats, None);
    }

    /// `_persist_question`: the row, appended to the run's file.
    fn persist_question(
        &self,
        idx: usize,
        attempt: i64,
        request_id: &str,
        usage: &Map<String, Value>,
        stats: &Map<String, Value>,
        commit_source: Option<&str>,
    ) {
        let question = &self.questions[idx - 1];
        let problem = &self.options.problems[idx - 1];
        let row = Row {
            run_id: &self.options.run_id,
            model: &self.options.model,
            request_id,
            attempt,
            idx,
            problem,
            question,
            commit_source,
        }
        .value(usage, stats);
        self.append(&row, "row");
    }

    /// `_persist_summary`.
    fn persist_summary(&self) {
        let summary = json!({
            "summary": {
                "run_id": self.options.run_id,
                "state": self.state.as_str(),
                "score": self.score(),
                "total": self.total(),
                "accuracy": self.accuracy(),
                "duration_ms": self.elapsed_ms(),
                "model": self.options.model,
                "ended_at": self.ended_at.map(iso),
                "prompts": Self::prompts(),
                "rescue_policy": Self::rescue_policy(),
            }
        });
        self.append(&summary, "summary");
    }

    fn append(&self, value: &Value, what: &str) {
        let written = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .and_then(|mut file| writeln!(file, "{}", pyjson::line_raw(value)));
        if let Err(error) = written {
            eprintln!("warning: failed to persist AIME {what}: {error}");
        }
    }
}

/// `default_chat_stream_factory` and the loop over its chunks: stream the
/// question until it ends or a stable visible answer arrives, then cancel
/// the request on the server.
async fn stream(
    client: &reqwest::Client,
    options: &Options,
    problem: &Problem,
    (idx, attempt, request_id): (usize, i64, &str),
    question: &mut Question,
    live: &mut Live,
) -> Result<(), String> {
    let payload = json!({
        "model": options.model,
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": prompt_messages(problem, true),
        "enable_thinking": true,
        "metadata": {
            "client": "aime",
            "benchmark": format!("aime_{YEAR}"),
            "run_id": options.run_id,
            "question_idx": idx,
            "attempt": attempt,
            "cache_mode": "bypass",
            "aime_visible_working": false,
            "mtplx_request_id": request_id,
            "enable_thinking": true,
        },
    });
    let mut request = client
        .post(format!("{}/v1/chat/completions", options.base))
        .header("Accept", "text/event-stream")
        .header("x-mtplx-client", "aime")
        .header("x-mtplx-cache-mode", "bypass")
        .header("x-mtplx-request-id", request_id);
    if let Some(key) = &options.api_key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut response = request
        .json(&payload)
        .send()
        .await
        .map_err(|error| send_error(&error))?;
    let status = response.status().as_u16();
    if status >= 400 {
        let body = response.bytes().await.unwrap_or_default();
        let text: String = String::from_utf8_lossy(&body).chars().take(500).collect();
        return Err(format!("chat completion failed {status}: {text}"));
    }
    let mut buffer: Vec<u8> = Vec::new();
    loop {
        let piece = response.chunk().await.map_err(|error| error.to_string())?;
        let done = piece.is_none();
        if let Some(piece) = piece {
            buffer.extend_from_slice(&piece);
        } else if !buffer.is_empty() {
            buffer.push(b'\n');
        }
        while let Some(end) = buffer.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = buffer.drain(..=end).collect();
            let Some(chunk) = chunk_of(&raw) else {
                continue;
            };
            if live.absorb(&chunk, question) {
                cancel_request(client, options, request_id).await;
                return Ok(());
            }
        }
        if done {
            return Ok(());
        }
    }
}

/// `default_visible_submission_factory`: the rescue request a reasoning-only
/// first pass gets. It streams to its end — no early commit, no cancel — and
/// the answer it ends with is graded on top of the first pass.
async fn visible_submission(
    client: &reqwest::Client,
    options: &Options,
    problem: &Problem,
    (idx, attempt, request_id): (usize, i64, &str),
    question: &Question,
    on_event: &mut impl FnMut(&Value),
) -> Result<Submission, String> {
    let submission_request_id = format!("{request_id}-submit1");
    let payload = json!({
        "model": options.model,
        "stream": true,
        "stream_options": {"include_usage": true},
        "messages": visible_submission_messages(problem, &question.reasoning, &question.answer),
        "enable_thinking": true,
        "metadata": {
            "client": "aime",
            "phase": "visible_submission",
            "benchmark": format!("aime_{YEAR}"),
            "run_id": options.run_id,
            "question_idx": idx,
            "attempt": attempt,
            "cache_mode": "bypass",
            "primary_request_id": request_id,
            "mtplx_request_id": submission_request_id.clone(),
            "enable_thinking": true,
        },
    });
    on_event(&json!({
        "event": "visible_submission_started",
        "run_id": options.run_id,
        "idx": idx,
        "attempt": attempt,
        "request_id": submission_request_id,
        "primary_request_id": request_id,
    }));
    let started = now();
    let mut submission = Submission {
        request_id: submission_request_id.clone(),
        ..Submission::default()
    };
    submission_pass(
        client,
        options,
        &payload,
        &submission_request_id,
        &mut submission,
    )
    .await?;
    // The pass's own metrics when its stream carried none.
    if submission.stats.is_empty() {
        submission.stats = metrics_row(client, options, &submission.request_id)
            .await
            .unwrap_or_default();
    }
    if let Some((answer, source)) = declared::final_visible_answer(&submission.answer) {
        submission.final_answer = Some(answer);
        submission.commit_source = Some(source);
    }
    submission.duration_ms = millis_between(started, now());
    on_event(&json!({
        "event": "visible_submission_done",
        "run_id": options.run_id,
        "idx": idx,
        "attempt": attempt,
        "request_id": submission.request_id,
        "extracted": submission.final_answer,
        "commit_source": submission.commit_source,
        "duration_ms": submission.duration_ms,
    }));
    Ok(submission)
}

/// The rescue request itself: sent and streamed to its end, without the
/// early commit and the cancel of the first pass. A status of 400 or more is
/// the pass's failure, carrying the server's first 500 characters.
async fn submission_pass(
    client: &reqwest::Client,
    options: &Options,
    payload: &Value,
    request_id: &str,
    submission: &mut Submission,
) -> Result<(), String> {
    let mut request = client
        .post(format!("{}/v1/chat/completions", options.base))
        .header("Accept", "text/event-stream")
        .header("x-mtplx-client", "aime")
        .header("x-mtplx-cache-mode", "bypass")
        .header("x-mtplx-request-id", request_id);
    if let Some(key) = &options.api_key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let mut response = request
        .json(payload)
        .send()
        .await
        .map_err(|error| send_error(&error))?;
    let status = response.status().as_u16();
    if status >= 400 {
        let body = response.bytes().await.unwrap_or_default();
        let text: String = String::from_utf8_lossy(&body).chars().take(500).collect();
        return Err(format!("visible submission failed {status}: {text}"));
    }
    let mut buffer: Vec<u8> = Vec::new();
    loop {
        let piece = response.chunk().await.map_err(|error| error.to_string())?;
        let done = piece.is_none();
        if let Some(piece) = piece {
            buffer.extend_from_slice(&piece);
        } else if !buffer.is_empty() {
            buffer.push(b'\n');
        }
        while let Some(end) = buffer.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = buffer.drain(..=end).collect();
            let Some(chunk) = chunk_of(&raw) else {
                continue;
            };
            absorb_rescue_chunk(&chunk, submission);
        }
        if done {
            return Ok(());
        }
    }
}

/// One chunk of the rescue stream: the deltas it carries and its usage and
/// stats. No commit and no progress — the pass streams to its end.
fn absorb_rescue_chunk(chunk: &Map<String, Value>, submission: &mut Submission) {
    if let Some(choices) = chunk.get("choices").and_then(Value::as_array) {
        for choice in choices {
            let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                continue;
            };
            let text_of = |key: &str| {
                delta
                    .get(key)
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
            };
            if let Some(text) = text_of("reasoning_content") {
                submission.reasoning.push_str(text);
            }
            if let Some(text) = text_of("content") {
                submission.answer.push_str(text);
            }
        }
    }
    let truthy = |key: &str| {
        chunk
            .get(key)
            .filter(|v| mtplx_api::request::truthy(v))
            .map(|v| v.as_object().cloned().unwrap_or_default())
    };
    if let Some(usage) = truthy("usage") {
        submission.usage = usage;
    }
    if let Some(stats) = truthy("mtplx_stats") {
        submission.stats = stats;
    }
}

/// A value of the submission's usage or stats as the runner's `or` chain
/// keeps it: present, truthy and an integer.
fn truthy_int(value: Option<&Value>) -> Option<i64> {
    let value = value?;
    if !mtplx_api::request::truthy(value) {
        return None;
    }
    int_value(value)
}

/// `source[outer][inner]`, as a value.
fn nested_value<'v>(source: &'v Map<String, Value>, outer: &str, inner: &str) -> Option<&'v Value> {
    source
        .get(outer)
        .and_then(Value::as_object)
        .and_then(|object| object.get(inner))
}

/// The submission's reasoning tokens, as the runner adds them to the first
/// pass's count: the first truthy of the usage, its details, the stats and
/// the stats' details, else 0.
fn submission_reasoning_tokens(usage: &Map<String, Value>, stats: &Map<String, Value>) -> i64 {
    [
        truthy_int(usage.get("reasoning_tokens")),
        truthy_int(nested_value(
            usage,
            "completion_tokens_details",
            "reasoning_tokens",
        )),
        truthy_int(stats.get("reasoning_tokens")),
        truthy_int(nested_value(
            stats,
            "completion_tokens_details",
            "reasoning_tokens",
        )),
    ]
    .into_iter()
    .flatten()
    .next()
    .unwrap_or(0)
}

/// The submission's answer tokens: the first truthy of the usage's and the
/// stats' `answer_tokens`, then their `completion_tokens`, else 0.
fn submission_answer_tokens(usage: &Map<String, Value>, stats: &Map<String, Value>) -> i64 {
    [
        truthy_int(usage.get("answer_tokens")),
        truthy_int(stats.get("answer_tokens")),
        truthy_int(usage.get("completion_tokens")),
        truthy_int(stats.get("completion_tokens")),
    ]
    .into_iter()
    .flatten()
    .next()
    .unwrap_or(0)
}

/// `default_chat_cancel_factory`: ask the server to stop the request; best
/// effort.
async fn cancel_request(client: &reqwest::Client, options: &Options, request_id: &str) {
    let mut request = client
        .post(format!("{}/v1/mtplx/cancel/{request_id}", options.base))
        .timeout(SIDE_TIMEOUT);
    if let Some(key) = &options.api_key {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    if let Err(error) = request.send().await {
        eprintln!("warning: failed to cancel AIME chat request {request_id}: {error}");
    }
}

/// `_backfill_question_metrics`: the stats merged with the request's row in
/// `/metrics` when the stream did not carry them all.
async fn backfill(
    client: &reqwest::Client,
    options: &Options,
    request_id: &str,
    stats: Map<String, Value>,
) -> Map<String, Value> {
    if !needs_backfill(&stats) {
        return stats;
    }
    match metrics_row(client, options, request_id).await {
        Some(found) if !found.is_empty() => {
            let mut merged = stats;
            merged.extend(found);
            merged
        }
        _ => stats,
    }
}

/// `default_chat_metrics_factory`: the request's row in `/metrics` (its
/// `recent` list, then `latest`), looked for 50 times 0.2 s apart; `None`
/// when the server fails to answer.
async fn metrics_row(
    client: &reqwest::Client,
    options: &Options,
    request_id: &str,
) -> Option<Map<String, Value>> {
    let url = format!("{}/metrics", options.base);
    for _ in 0..METRICS_TRIES {
        let mut request = client.get(&url).timeout(SIDE_TIMEOUT);
        if let Some(key) = &options.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let response = request.send().await.ok()?;
        if !response.status().is_success() {
            return None;
        }
        let body: Value = response.json().await.ok()?;
        let mut candidates: Vec<&Map<String, Value>> = Vec::new();
        if let Some(recent) = body.get("recent").and_then(Value::as_array) {
            candidates.extend(recent.iter().filter_map(Value::as_object));
        }
        if let Some(latest) = body.get("latest").and_then(Value::as_object) {
            candidates.push(latest);
        }
        if let Some(found) = candidates
            .iter()
            .rev()
            .find(|item| item.get("request_id").and_then(Value::as_str) == Some(request_id))
        {
            return Some((*found).clone());
        }
        tokio::time::sleep(METRICS_PAUSE).await;
    }
    Some(Map::new())
}

/// A row of the run's file, as `_persist_question` builds it.
struct Row<'a> {
    run_id: &'a str,
    model: &'a str,
    request_id: &'a str,
    attempt: i64,
    idx: usize,
    problem: &'a Problem,
    question: &'a Question,
    commit_source: Option<&'a str>,
}

/// Stats fields a row copies as they are, in three runs between the fields
/// it computes.
const STATS_BEFORE_HIT: [&str; 5] = [
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "new_prefill_tokens",
    "session_id",
];
const STATS_SPEED: [&str; 4] = [
    "session_restore_mode",
    "decode_tps_p50",
    "decode_tok_s",
    "request_tok_s",
];
const STATS_SLIDING: [&str; 8] = [
    "sliding_decode_tok_s_first_32",
    "sliding_decode_tok_s_first_64",
    "sliding_decode_tok_s_first_128",
    "sliding_decode_tok_s_first_256",
    "sliding_decode_tok_s_last_32",
    "sliding_decode_tok_s_last_64",
    "sliding_decode_tok_s_last_128",
    "sliding_decode_tok_s_last_256",
];
const STATS_REQUEST: [&str; 32] = [
    "request_effective_mtp_depth",
    "accepted_by_depth",
    "drafted_by_depth",
    "mean_accept_probability_by_depth",
    "verify_calls",
    "verify_time_s",
    "verify_target_distribution_time_s",
    "target_forward_time_s",
    "draft_time_s",
    "active_memory_bytes",
    "cache_memory_bytes",
    "dashboard_progress_published_events",
    "dashboard_progress_throttled_events",
    "dashboard_progress_last_completion_tokens",
    "dashboard_progress_decision_time_s",
    "dashboard_progress_registry_update_time_s",
    "dashboard_progress_rolling_update_time_s",
    "dashboard_progress_bus_publish_time_s",
    "request_enable_thinking",
    "request_temperature",
    "request_top_p",
    "request_top_k",
    "effective_temperature",
    "effective_top_p",
    "effective_top_k",
    "mlx_cache_cleanup",
    "aime_question_boundary_cleanup",
    "aime_question_runtime_cleanup",
    "request_message_count",
    "request_message_roles",
    "request_message_chars",
    "request_client_hint",
];
const STATS_CAPS: [&str; 8] = [
    "request_reasoning_parser",
    "request_max_tokens",
    "server_max_response_tokens",
    "effective_max_tokens",
    "decode_lease_tokens",
    "uncapped_response_requested",
    "server_cap_applied",
    "context_cap_applied",
];
/// The fields both rescue passes carry, `visible_submission_*` and
/// `cap_recovery_*` alike; cap recovery adds [`RECOVERY_EXTRA`]. Cap recovery
/// never runs here, so only the visible submission's are ever filled.
const PASS_FIELDS: [&str; 24] = [
    "mode",
    "request_id",
    "extracted",
    "commit_source",
    "duration_ms",
    "prompt_tokens",
    "completion_tokens",
    "decode_tok_s",
    "request_tok_s",
    "display_decode_tok_s",
    "request_enable_thinking",
    "request_reasoning_parser",
    "request_temperature",
    "request_top_p",
    "request_top_k",
    "effective_temperature",
    "effective_top_p",
    "effective_top_k",
    "mlx_cache_cleanup",
    "request_max_tokens",
    "effective_max_tokens",
    "decode_lease_tokens",
    "server_cap_applied",
    "context_cap_applied",
];
const RECOVERY_EXTRA: [&str; 4] = [
    "accepted_by_depth",
    "drafted_by_depth",
    "mean_accept_probability_by_depth",
    "verify_target_distribution_time_s",
];

impl Row<'_> {
    /// The row, its 163 keys in Python's order.
    fn value(&self, usage: &Map<String, Value>, stats: &Map<String, Value>) -> Value {
        let merged = if stats.is_empty() { usage } else { stats };
        let stat = |keys: &[&str]| -> Value {
            for key in keys {
                if let Some(value) = merged.get(*key).or_else(|| usage.get(*key)) {
                    return value.clone();
                }
            }
            Value::Null
        };
        let mut row = self.head();
        let copy = |row: &mut Map<String, Value>, keys: &[&str]| {
            for key in keys {
                row.insert((*key).to_owned(), stat(&[*key]));
            }
        };
        let bypass = stat(&["request_session_bank_bypass"]);
        let bypassed = bypass == Value::Bool(true);
        let mut miss = stat(&["cache_miss_reason"]);
        if miss.is_null() && bypassed {
            miss = json!("request_cache_bypass");
        }
        let mut hit = stat(&["session_cache_hit"]);
        if hit.is_null() && bypassed {
            hit = json!(false);
        }
        copy(&mut row, &STATS_BEFORE_HIT);
        row.insert("session_cache_hit".into(), hit);
        row.insert("cache_source".into(), stat(&["cache_source"]));
        row.insert("cache_miss_reason".into(), miss);
        copy(&mut row, &STATS_SPEED);
        row.insert(
            "display_decode_tok_s".into(),
            stat(&["display_decode_tok_s", "server_tok_s", "tok_s"]),
        );
        copy(&mut row, &STATS_SLIDING);
        self.stream_fields(&mut row);
        copy(&mut row, &STATS_REQUEST);
        row.insert("request_session_bank_bypass".into(), bypass);
        copy(&mut row, &STATS_CAPS);
        row.insert("commit_source".into(), json!(self.commit_source));
        self.pass_fields(&mut row);
        Value::Object(row)
    }

    /// The fields before the stats: who, what and how long.
    fn head(&self) -> Map<String, Value> {
        let q = self.question;
        let p = self.problem;
        let fields = json!({
            "run_id": self.run_id,
            "year": YEAR,
            "model": self.model,
            "decode_profile": null,
            "mtp_enabled": null,
            "depth": null,
            "request_id": self.request_id,
            "attempt": self.attempt,
            "idx": self.idx,
            "id": p.id,
            "set": p.set,
            "expected": p.answer,
            "extracted": q.extracted,
            "status": q.status_value(),
            "started_at": q.started_at.map(iso),
            "ended_at": q.ended_at.map(iso),
            "duration_ms": q.duration_ms(),
            "reasoning_token_count": q.reasoning_tokens,
            "answer_token_count": q.answer_tokens,
            "total_token_count": q.reasoning_tokens + q.answer_tokens,
        });
        match fields {
            Value::Object(map) => map,
            _ => Map::new(),
        }
    }

    /// What the stream itself counted.
    fn stream_fields(&self, row: &mut Map<String, Value>) {
        let q = self.question;
        let fields = [
            ("stream_reasoning_events", json!(q.reasoning_events)),
            ("stream_answer_events", json!(q.answer_events)),
            ("stream_reasoning_chars", json!(q.reasoning_chars)),
            ("stream_answer_chars", json!(q.answer_chars)),
            ("stream_progress_events", json!(q.progress_events)),
            (
                "stream_progress_milestones",
                Value::Object(q.milestones.clone()),
            ),
            ("reasoning_finalizer_handoff", json!(q.finalizer_handoff)),
            // `reasoning_finalizer_trigger_answer` is never set: the handoff
            // is triggered by the missing answer, not by one.
            ("reasoning_finalizer_trigger_answer", Value::Null),
            (
                "reasoning_finalizer_trigger_source",
                json!(q.finalizer_trigger_source),
            ),
            (
                "reasoning_finalizer_trigger_completion_tokens",
                json!(q.finalizer_trigger_completion_tokens),
            ),
            ("reasoning_finalizer_grace_tokens", json!(0)),
        ];
        for (key, value) in fields {
            row.insert(key.to_owned(), value);
        }
    }

    /// The rescue passes: the visible submission when it ran, cap recovery
    /// and answer verification never (the run's policy keeps them off), then
    /// the texts and the error.
    fn pass_fields(&self, row: &mut Map<String, Value>) {
        let submission = self.question.submission.as_ref();
        let submission_stat = |keys: &[&str]| -> Value {
            let Some(submission) = submission else {
                return Value::Null;
            };
            for key in keys {
                if let Some(value) = submission.stats.get(*key) {
                    return value.clone();
                }
                if let Some(value) = submission.usage.get(*key) {
                    return value.clone();
                }
            }
            Value::Null
        };
        for field in PASS_FIELDS {
            let value = match submission {
                Some(submission) => match field {
                    "mode" => json!("visible_submission"),
                    "request_id" => json!(submission.request_id),
                    "extracted" => json!(submission.final_answer),
                    "commit_source" => json!(submission.commit_source),
                    "duration_ms" => json!(submission.duration_ms),
                    "display_decode_tok_s" => {
                        submission_stat(&["display_decode_tok_s", "server_tok_s", "tok_s"])
                    }
                    "request_enable_thinking" => {
                        let value = submission_stat(&["request_enable_thinking"]);
                        if value.is_null() { json!(true) } else { value }
                    }
                    _ => submission_stat(&[field]),
                },
                None => Value::Null,
            };
            row.insert(format!("visible_submission_{field}"), value);
        }
        row.insert(
            "visible_submission_stats".into(),
            submission.map_or_else(|| json!({}), |s| Value::Object(s.stats.clone())),
        );
        row.insert(
            "visible_submission_answer_text_tail_500".into(),
            submission.map_or_else(|| json!(""), |s| json!(tail(&s.answer, 500))),
        );
        for field in PASS_FIELDS.iter().chain(&RECOVERY_EXTRA) {
            row.insert(format!("cap_recovery_{field}"), Value::Null);
        }
        row.insert("cap_recovery_stats".into(), json!({}));
        row.insert("cap_recovery_answer_text_tail_500".into(), json!(""));
        let verification = [
            ("mode", json!("off")),
            ("proposed_answer", Value::Null),
            ("final_answer", Value::Null),
            ("answers", json!([])),
            ("request_ids", json!([])),
            ("resolution", Value::Null),
            ("duration_ms", Value::Null),
            ("agreement", Value::Null),
            ("stats", json!([])),
            ("text_tail_500", json!("")),
        ];
        for (field, value) in verification {
            row.insert(format!("answer_verification_{field}"), value);
        }
        let q = self.question;
        row.insert(
            "reasoning_text_tail_500".into(),
            json!(tail(&q.reasoning, 500)),
        );
        row.insert("answer_text_tail_500".into(), json!(tail(&q.answer, 500)));
        row.insert("error".into(), json!(q.error));
    }
}

#[cfg(test)]
mod tests {
    use chrono::{TimeZone as _, Utc};
    use serde_json::{Map, Value, json};

    use super::{
        Question, dataset, int_stat, iso, millis_between, nested_int_stat, new_run_id,
        prompt_messages, request_id, visible_submission_messages,
    };

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/aime_runner.json"))
            .expect("aime_runner fixture is JSON")
    }

    #[test]
    fn the_dataset_and_prompts_match_python() {
        let fixture = fixture();
        let problems = dataset().expect("the shipped dataset loads");
        let expected = fixture["dataset"].as_array().expect("dataset");
        assert_eq!(problems.len(), expected.len());
        for (problem, row) in problems.iter().zip(expected) {
            assert_eq!(row["id"], json!(problem.id));
            assert_eq!(row["set"], json!(problem.set));
            assert_eq!(row["year"], json!(problem.year));
            assert_eq!(row["index"], json!(problem.index));
            assert_eq!(row["answer"], json!(problem.answer));
            assert_eq!(row["source"], json!(problem.source));
            let head: String = problem.problem.chars().take(40).collect();
            assert_eq!(row["problem_sha_prefix"], json!(head));
        }
        assert_eq!(
            prompt_messages(&problems[0], true),
            fixture["prompts"]["thinking"]
        );
        assert_eq!(
            prompt_messages(&problems[0], false),
            fixture["prompts"]["fast"]
        );
    }

    #[test]
    fn the_visible_submission_messages_match_python() {
        let problems = dataset().expect("the shipped dataset loads");
        let problem = &problems[0];
        let messages = visible_submission_messages(problem, "I could not finish.", "");
        assert_eq!(messages[0]["role"], json!("system"));
        assert_eq!(
            messages[0]["content"],
            json!(
                "You are continuing a reasoning-enabled AIME attempt for a live local benchmark. You are not given the official answer key. The previous assistant response produced hidden scratch but did not submit visible answer content. Keep reasoning enabled. Continue naturally from the prior scratch if it is useful, correct it if it is wrong, and submit the answer visibly as candidate_answer=N and \\boxed{N}. The runner scores only visible content from this pass, never hidden reasoning."
            )
        );
        assert_eq!(messages[1]["role"], json!("user"));
        assert_eq!(
            messages[1]["content"],
            json!(format!(
                "{}\n\nPrevious hidden scratch, untrusted:\nI could not finish.\n\nSubmit the requested AIME integer visibly now. Do not use the official answer key. Do not restart the solution. Do not enumerate cases again. If the scratch is reliable, submit from it; if it is incomplete, finish only the missing arithmetic. Keep reasoning enabled and end with exactly candidate_answer=N and \\boxed{{N}}.",
                problem.problem
            ))
        );
        // The visible content the first pass left behind goes in as well.
        let messages = visible_submission_messages(problem, "Hmm.", "So the total is \\boxed{12");
        let content = messages[1]["content"].as_str().expect("content");
        assert!(
            content.contains(
                "Hmm.\n\nPrevious visible content, untrusted:\nSo the total is \\boxed{12\n\nSubmit"
            ),
            "{content}"
        );
    }

    #[test]
    fn run_ids_and_times_read_as_python_writes_them() {
        let at = Utc
            .with_ymd_and_hms(2026, 12, 14, 15, 0, 0)
            .single()
            .expect("a time");
        let id = new_run_id(at);
        assert!(id.starts_with("aime-2026-20261214T150000Z-"), "{id}");
        assert_eq!(id.len(), "aime-2026-20261214T150000Z-abc123".len());
        assert_eq!(iso(at), "2026-12-14T15:00:00Z");
        let later = at + chrono::Duration::microseconds(411_508);
        assert_eq!(iso(later), "2026-12-14T15:00:00.411508Z");
        assert_eq!(
            millis_between(at, at + chrono::Duration::microseconds(2500)),
            2
        );
        assert_eq!(
            millis_between(at, at + chrono::Duration::microseconds(3500)),
            4
        );
        assert_eq!(
            millis_between(at, at + chrono::Duration::microseconds(3499)),
            3
        );
    }

    /// `request_id_for`: the id the runner stamps on every question request,
    /// as the recorded Python calls carry it.
    #[test]
    fn request_ids_read_as_python_writes_them() {
        assert_eq!(
            request_id("aime-2026-20261214T150000Z-abc123", 1, 1),
            "chatcmpl-aime-2026-20261214T150000Z-abc123-q1-a1"
        );
        assert_eq!(
            request_id("aime-2026-20261214T150000Z-abc123", 30, 2),
            "chatcmpl-aime-2026-20261214T150000Z-abc123-q30-a2"
        );
    }

    fn map(value: &Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn token_counts_read_stats_then_usage_then_the_text() {
        let stats = map(&json!({"reasoning_tokens": "12", "answer_tokens": {"x": 1}}));
        let usage = map(
            &json!({"answer_tokens": 7.9, "completion_tokens_details": {"reasoning_tokens": 3}}),
        );
        assert_eq!(int_stat(&stats, &usage, &["reasoning_tokens"]), Some(12));
        assert_eq!(int_stat(&stats, &usage, &["answer_tokens"]), Some(7));
        assert_eq!(
            nested_int_stat(
                &stats,
                &usage,
                "completion_tokens_details",
                "reasoning_tokens"
            ),
            Some(3)
        );
        let empty = Map::new();
        let details = map(&json!({"completion_tokens_details": {"reasoning_tokens": null}}));
        assert_eq!(
            nested_int_stat(
                &details,
                &empty,
                "completion_tokens_details",
                "reasoning_tokens"
            ),
            Some(0)
        );
        let mut question = Question {
            reasoning: "two words".into(),
            answer: "one\u{2003}two three".into(),
            ..Question::default()
        };
        question.count_tokens(&empty, &empty);
        assert_eq!((question.reasoning_tokens, question.answer_tokens), (2, 3));
    }

    #[test]
    fn progress_keeps_the_first_sample_past_each_milestone() {
        let mut question = Question::default();
        question.observe_progress(&map(
            &json!({"completion_tokens": 40, "decode_tok_s": 61, "request_tok_s": -1}),
        ));
        question.observe_progress(&map(
            &json!({"completion_tokens": 50.7, "decode_tok_s": 70.5}),
        ));
        question.observe_progress(&map(&json!({"completion_tokens": "64"})));
        assert_eq!(question.progress_events, 3);
        assert_eq!(
            Value::Object(question.milestones),
            json!({
                "first_token": {"completion_tokens": 40, "decode_tok_s": 61.0},
                "first_32": {"completion_tokens": 40, "decode_tok_s": 61.0},
                "first_64": {"completion_tokens": 64},
            })
        );
    }
}
