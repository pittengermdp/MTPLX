//! The server-side AIME 2026 benchmark routes.
//!
//! Python's `mtplx.server.openai` exposes `/v1/mtplx/benchmarks/aime/*` and
//! runs `mtplx/benchmarks/runners/aime.py` in-process. The Rust port serves
//! the same route surface with a functional run state machine:
//!
//! * one active run at a time (`409 {"error": "run_in_progress"}`),
//! * questions stream against this server's own `/v1/chat/completions`,
//!   grading visible content only and stopping at the first stable submission,
//! * a rescue visible-submission pass for a thinking run that ends with
//!   reasoning only,
//! * pause, resume, skip and cancel, with the same state/event names as
//!   Python,
//! * JSONL rows and a closing summary under `~/.mtplx/benchmarks/aime/` in
//!   Python's shape, and `/history` reading them back,
//! * a named SSE stream with a 256-event replay tail and 15-second keep-alive.
//!
//! Deliberate port differences, all reported rather than silently ignored:
//!
//! * **No per-question process isolation.** Python can start a worker server
//!   per question and release the parent runtime. The Rust port runs the
//!   question loop in-process against its own HTTP server; a request for
//!   `question_process_isolation` is refused with a 400 instead of being
//!   ignored, and the parent runtime is never released. AIME questions are
//!   long, so run them when the machine is otherwise idle.
//! * `answer_verification` and `cap_recovery` are accepted only as `off`;
//!   the other Python modes are refused with a 400.
//! * The server-side runner has no metrics backfill for an early-committed
//!   stream: the row's usage fields come from the stream itself, and token
//!   counts fall back to the non-whitespace word estimate when a stream was
//!   cancelled before its final usage frame.
//!
//! No run holds a lock while its HTTP request is in flight. A cancelled or
//! paused run aborts its stream and asks `/v1/mtplx/cancel/{id}` to stop the
//! engine's work; the parent server stays responsive to other requests.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::convert::Infallible;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Path as UrlPath, Query, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use regex::Regex;
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, watch};
use tokio_stream::wrappers::ReceiverStream;

use crate::AppState;
use crate::http::{error_response, json_body};

/// The only AIME year shipped.
const YEAR: i64 = 2026;
/// `mtplx/benchmarks/prompts/aime_2026.jsonl`, built in.
const DATASET: &str = include_str!("../../../../mtplx/benchmarks/prompts/aime_2026.jsonl");
/// Finished runs stay in the registry this long for reconnect/replay.
const RETENTION: Duration = Duration::from_secs(300);
/// Events kept for SSE reconnect replay.
const TAIL_BUFFER_EVENTS: usize = 256;
/// The SSE keep-alive interval while a run is quiet.
const KEEP_ALIVE: Duration = Duration::from_secs(15);
/// The limit on best-effort cancel requests.
const SIDE_TIMEOUT: Duration = Duration::from_secs(2);

/// `SYSTEM_PROMPT`: the solver prompt with thinking on.
const SYSTEM_PROMPT: &str = concat!(
    "You are solving AIME problems. The runner scores only visible content ",
    "after </think>; it never scores hidden reasoning. Close the reasoning ",
    "block with </think> and present your solution in visible content. Do ",
    "not put candidate_answer or a boxed final answer inside hidden ",
    "reasoning. End visible content with exactly two lines: ",
    "candidate_answer=N and \\boxed{N}, where N is the requested integer. ",
    "Do not repeat these instructions."
);
/// `USER_PROMPT_SUFFIX`.
const USER_PROMPT_SUFFIX: &str = concat!(
    "\n\nClose hidden reasoning with </think> and present your solution in ",
    "visible content. End with exactly candidate_answer=N and \\boxed{N}."
);
/// `FAST_SYSTEM_PROMPT`: the solver prompt with thinking off.
const FAST_SYSTEM_PROMPT: &str = concat!(
    "You are solving AIME problems. Hidden reasoning is disabled: write ",
    "your solution directly in visible content. End with exactly two lines: ",
    "candidate_answer=N and \\boxed{N}, where N is the requested integer. ",
    "Do not repeat these instructions."
);
/// `FAST_USER_PROMPT_SUFFIX`.
const FAST_USER_PROMPT_SUFFIX: &str = concat!(
    "\n\nWhen the requested integer N is determined, end with exactly ",
    "candidate_answer=N and \\boxed{N}."
);
/// `VISIBLE_SUBMISSION_SYSTEM_PROMPT`: the rescue pass's prompt.
const VISIBLE_SUBMISSION_SYSTEM_PROMPT: &str = concat!(
    "You are continuing a reasoning-enabled AIME attempt for a live local ",
    "benchmark. You are not given the official answer key. The previous ",
    "assistant response produced hidden scratch but did not submit visible ",
    "answer content. Keep reasoning enabled. Continue naturally from the prior ",
    "scratch if it is useful, correct it if it is wrong, and submit the ",
    "answer visibly as candidate_answer=N and \\boxed{N}. The runner scores ",
    "only visible content from this pass, never hidden reasoning."
);

// --- Visible-answer extraction (Python's aime.py validators) ---------------

/// `_BOXED_RE` and `_BOXED_SUBMISSION_RE`.
fn boxed_pattern() -> &'static Regex {
    static BOXED: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    BOXED.get_or_init(|| {
        Regex::new(r"(?i)\\boxed\s*\{\s*\\?,?\s*(-?\d{1,4})\s*\\?,?\s*\}")
            .expect("the boxed regex compiles")
    })
}

/// `_FALLBACK_RE`.
fn fallback_pattern() -> &'static Regex {
    static FALLBACK: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    FALLBACK.get_or_init(|| {
        Regex::new(
            r"(?i)(?:final\s+answer\s+is|the\s+answer\s+is|answer\s+is|answer\s*[:=])\s*\$?\s*(-?\d{1,4})",
        )
        .expect("the fallback regex compiles")
    })
}

/// `_CANDIDATE_ANSWER_RE`.
fn candidate_pattern() -> &'static Regex {
    static CANDIDATE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    CANDIDATE.get_or_init(|| {
        Regex::new(r"(?i)\bcandidate_answer\b\s*[:=]\s*(-?\d{1,4})\b")
            .expect("the candidate regex compiles")
    })
}

/// `_STREAM_STABLE_ANSWER_BOUNDARY_RE`, anchored as `re.match` is.
fn stable_boundary_pattern() -> &'static Regex {
    static BOUNDARY: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    BOUNDARY.get_or_init(|| {
        Regex::new(r"(?i)^\s*(?:[$}]|[.,;:)\]\n\r]|</think>|\\boxed\b)")
            .expect("the boundary regex compiles")
    })
}

/// `_DECLARED_ANSWER_RE`.
fn declared_pattern() -> &'static Regex {
    static DECLARED: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    DECLARED.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\bfinal\s+answer\b\s*(?:is|=|:)\s*|\b(?:the\s+)?answer\b\s*(?:is|=|:)\s*)(?:\\boxed\s*\{\s*)?(-?\d{1,4})\b",
        )
        .expect("the declared-answer regex compiles")
    })
}

/// `_VARIABLE_SUM_ANSWER_RE`.
fn variable_sum_pattern() -> &'static Regex {
    static PATTERN: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:m\s*\+\s*n|p\s*\+\s*q)\s*=\s*\$?\s*(?:-?\d{1,4}\s*\+\s*)+-?\d{1,4}\s*=\s*(-?\d{1,4})\b",
        )
        .expect("the variable-sum regex compiles")
    })
}

/// `_TOTAL_COUNT_ARITHMETIC_ANSWER_RE`.
fn total_count_pattern() -> &'static Regex {
    static PATTERN: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(
            r"(?im)^\s*(?:the\s+)?total\s+count\s*(?:is|=|:)\s*\$?\s*(?:-?\d{1,4}\s*\+\s*)+-?\d{1,4}\s*=\s*(-?\d{1,4})\s*(?:\$|\.)",
        )
        .expect("the total-count regex compiles")
    })
}

/// `_TOTAL_NUMBER_ANSWER_RE`.
fn total_number_pattern() -> &'static Regex {
    static PATTERN: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    PATTERN.get_or_init(|| {
        Regex::new(
            r"(?im)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?(?:final\s+)?total\s+number\s+of\s+[^.\n]{1,120}?\s+(?:is|=|:)\s*\$?\s*(-?\d{1,4})\s*(?:\$|\.)\s*$",
        )
        .expect("the total-number regex compiles")
    })
}

/// The `_STREAM_STABLE_ANSWER_TRAILING_CHARS` set.
const STABLE_TRAILING: &str = ".$},;:)]\n\r";
/// `_FALLBACK_TAIL_CHARS`.
const FALLBACK_TAIL_CHARS: usize = 400;

/// Whether a marker ending at byte `end` is visibly complete. Character
/// indexes in Python are byte boundaries in UTF-8 here because the markers
/// are ASCII and the regex reports byte offsets.
fn stable_at(text: &str, end: usize) -> bool {
    if end == 0 || end > text.len() || !text.is_char_boundary(end) {
        return false;
    }
    if text[..end]
        .chars()
        .next_back()
        .is_some_and(|last| STABLE_TRAILING.contains(last))
    {
        return true;
    }
    stable_boundary_pattern().is_match(&text[end..])
}

/// The last match group 1 of `pattern` in `text` as an integer.
fn last_group(pattern: &Regex, text: &str, stable: bool) -> Option<i64> {
    if text.is_empty() {
        return None;
    }
    let mut latest: Option<i64> = None;
    for captures in pattern.captures_iter(text) {
        let Some(whole) = captures.get(0) else {
            continue;
        };
        if stable && !stable_at(text, whole.end()) {
            continue;
        }
        if let Some(group) = captures.get(1) {
            latest = group.as_str().trim().parse::<i64>().ok();
        }
    }
    latest
}

/// `_extract_final_visible_answer`'s `\boxed{N}` submission check.
fn extract_boxed_submission(text: &str, stable: bool) -> Option<i64> {
    last_group(boxed_pattern(), text, stable)
}

/// `_extract_final_visible_answer`'s `candidate_answer` check.
fn extract_candidate_answer(text: &str, stable: bool) -> Option<i64> {
    last_group(candidate_pattern(), text, stable)
}

/// `_extract_final_visible_answer`'s declared-answer fallbacks.
fn extract_declared_answer(text: &str, stable: bool) -> Option<i64> {
    if text.is_empty() {
        return None;
    }
    let mut latest: Option<(usize, i64)> = None;
    for pattern in [
        declared_pattern(),
        variable_sum_pattern(),
        total_count_pattern(),
        total_number_pattern(),
    ] {
        for captures in pattern.captures_iter(text) {
            let Some(whole) = captures.get(0) else {
                continue;
            };
            if stable && !stable_at(text, whole.end()) {
                continue;
            }
            let Some(value) = captures
                .get(1)
                .and_then(|group| group.as_str().trim().parse::<i64>().ok())
            else {
                continue;
            };
            if latest.is_none_or(|(start, _)| whole.start() > start) {
                latest = Some((whole.start(), value));
            }
        }
    }
    latest.map(|(_, value)| value)
}

/// The last `max_chars` characters of `text`.
fn tail(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_owned();
    }
    text.chars().skip(count - max_chars).collect()
}

/// `extract_boxed(text)`: the last `\boxed{N}`, else a prose answer marker in
/// the final 400 characters.
fn extract_boxed(text: &str) -> Option<i64> {
    if text.is_empty() {
        return None;
    }
    if let Some(answer) = last_group(boxed_pattern(), text, false) {
        return Some(answer);
    }
    last_group(fallback_pattern(), &tail(text, FALLBACK_TAIL_CHARS), false)
}

/// `_extract_final_visible_answer`: boxed submission, candidate marker,
/// declared final answer, then the validator's prose fallback.
fn final_visible_answer(text: &str) -> Option<(i64, &'static str)> {
    if let Some(answer) = extract_boxed_submission(text, false) {
        return Some((answer, "answer_boxed"));
    }
    if let Some(answer) = extract_candidate_answer(text, false) {
        return Some((answer, "answer_candidate_answer"));
    }
    if let Some(answer) = extract_declared_answer(text, false) {
        return Some((answer, "answer_declared_final"));
    }
    extract_boxed(text).map(|answer| (answer, "answer_validator_fallback_final"))
}

/// `_extract_stream_commit`: the first stable visible answer while streaming.
fn stream_commit(text: &str) -> Option<(i64, &'static str)> {
    if let Some(answer) = extract_candidate_answer(text, true) {
        return Some((answer, "candidate_answer"));
    }
    extract_boxed_submission(text, true).map(|answer| (answer, "boxed"))
}

/// The AIME grade of an extracted answer.
fn grade(extracted: Option<i64>, expected: i64) -> &'static str {
    match extracted {
        None => "abstain",
        Some(answer) if answer == expected => "correct",
        Some(_) => "wrong",
    }
}

// --- Dataset and formatting ------------------------------------------------

/// One problem of the built-in dataset.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Problem {
    id: String,
    set: String,
    year: i64,
    index: i64,
    problem: String,
    answer: i64,
    source: String,
}

/// `load_dataset`: the problems of the JSONL dataset, which must hold 30.
fn load_dataset(text: &str) -> Result<Vec<Problem>, String> {
    let mut problems = Vec::new();
    for (number, raw) in text.split('\n').enumerate() {
        let raw = raw.trim();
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

/// The dataset, loaded at startup validation time.
fn dataset() -> Result<Vec<Problem>, String> {
    load_dataset(DATASET)
}

/// Seconds since the Unix epoch.
fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// The civil date of days since the Unix epoch (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { year + 1 } else { year }, month, day)
}

/// Year, month, day, hour, minute, second in UTC for Unix seconds.
fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    (
        year,
        month,
        day,
        (rem / 3600) as u32,
        ((rem % 3600) / 60) as u32,
        (rem % 60) as u32,
    )
}

/// Python's `_iso`: `2026-12-29T17:24:00.123456Z`, without the fraction when
/// it is zero.
fn iso_unix(ts: f64) -> String {
    let micros_total = (ts * 1_000_000.0).round() as i64;
    let secs = micros_total.div_euclid(1_000_000);
    let micros = micros_total.rem_euclid(1_000_000);
    let (year, month, day, hour, minute, second) = civil_from_unix(secs);
    let fraction = if micros == 0 {
        String::new()
    } else {
        format!(".{micros:06}")
    };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}{fraction}Z")
}

/// The UTC stamp of a run id: `20261229T172400Z`.
fn stamp_unix(secs: i64) -> String {
    let (year, month, day, hour, minute, second) = civil_from_unix(secs);
    format!("{year:04}{month:02}{day:02}T{hour:02}{minute:02}{second:02}Z")
}

/// `_new_run_id`: `aime-2026-20261229T172400Z-abc123`.
fn new_run_id() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() as i64);
    let mut bytes = [0_u8; 3];
    let suffix = if getrandom::fill(&mut bytes).is_ok() {
        format!("{:02x}{:02x}{:02x}", bytes[0], bytes[1], bytes[2])
    } else {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| u64::from(elapsed.subsec_nanos()));
        let mixed =
            nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("{:06x}", mixed & 0xFF_FFFF)
    };
    format!("aime-{YEAR}-{}-{suffix}", stamp_unix(secs))
}

/// The Python-compatible AIME persistence directory.
fn default_persist_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".mtplx")
        .join("benchmarks")
        .join("aime")
}

fn request_id_for(run_id: &str, idx: usize, attempt: i64) -> String {
    format!("chatcmpl-{run_id}-q{idx}-a{attempt}")
}

fn duration_ms(started_at: f64, ended_at: f64) -> i64 {
    ((ended_at - started_at) * 1000.0).round() as i64
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// --- Request body and validation ------------------------------------------

/// Python's `_AIMEStartBody` with `extra="ignore"`.
#[derive(Clone, Debug)]
pub(crate) struct StartBody {
    year: i64,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    max_tokens: Option<i64>,
    enable_thinking: Option<bool>,
    answer_verification: Option<String>,
    answer_verification_attempts: Option<i64>,
    cap_recovery: Option<String>,
    visible_submission_max_tokens: Option<i64>,
    question_process_isolation: Option<String>,
    question_limit: Option<i64>,
}

impl Default for StartBody {
    fn default() -> Self {
        Self {
            year: YEAR,
            temperature: None,
            top_p: None,
            top_k: None,
            max_tokens: None,
            enable_thinking: None,
            answer_verification: None,
            answer_verification_attempts: None,
            cap_recovery: None,
            visible_submission_max_tokens: None,
            question_process_isolation: None,
            question_limit: None,
        }
    }
}

fn wrong_type(key: &str, expected: &str) -> ApiError {
    ApiError::validation(
        format!("Input should be a valid {expected}"),
        Some(format!("body.{key}")),
    )
}

/// Pydantic's lax integer: whole floats and numeric strings are accepted.
fn lax_i64(value: &Value, key: &str) -> Result<i64, ApiError> {
    match value {
        Value::Null => Err(wrong_type(key, "integer")),
        Value::Bool(flag) => Ok(i64::from(*flag)),
        Value::Number(number) => number
            .as_i64()
            .or_else(|| {
                number
                    .as_f64()
                    .filter(|raw| raw.is_finite() && raw.fract() == 0.0)
                    .map(|raw| raw as i64)
            })
            .ok_or_else(|| wrong_type(key, "integer")),
        Value::String(text) => text
            .trim()
            .parse::<i64>()
            .or_else(|_| {
                text.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|raw| raw.is_finite() && raw.fract() == 0.0)
                    .map(|raw| raw as i64)
                    .ok_or(())
            })
            .map_err(|()| wrong_type(key, "integer")),
        _ => Err(wrong_type(key, "integer")),
    }
}

/// Pydantic's lax float: numeric strings are accepted.
fn lax_f64(value: &Value, key: &str) -> Result<f64, ApiError> {
    match value {
        Value::Null => Err(wrong_type(key, "number")),
        Value::Bool(flag) => Ok(if *flag { 1.0 } else { 0.0 }),
        Value::Number(number) => number
            .as_f64()
            .filter(|raw| raw.is_finite())
            .ok_or_else(|| wrong_type(key, "number")),
        Value::String(text) => text
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|raw| raw.is_finite())
            .ok_or_else(|| wrong_type(key, "number")),
        _ => Err(wrong_type(key, "number")),
    }
}

/// Pydantic's lax boolean.
fn lax_bool(value: &Value, key: &str) -> Result<bool, ApiError> {
    match value {
        Value::Null => Err(wrong_type(key, "boolean")),
        Value::Bool(flag) => Ok(*flag),
        Value::Number(number) => match number.as_f64() {
            Some(raw) if raw.abs() < f64::EPSILON => Ok(false),
            Some(raw) if (raw - 1.0).abs() < f64::EPSILON => Ok(true),
            _ => Err(wrong_type(key, "boolean")),
        },
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(true),
            _ => Err(wrong_type(key, "boolean")),
        },
        _ => Err(wrong_type(key, "boolean")),
    }
}

fn optional_string(value: &Value, key: &str) -> Result<Option<String>, ApiError> {
    match value {
        Value::Null => Ok(None),
        Value::String(text) => Ok(Some(text.clone())),
        _ => Err(wrong_type(key, "string")),
    }
}

impl StartBody {
    /// Parse a start body. An empty body or JSON `null` is Python's default
    /// body; any other non-object is a 422 validation error.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, ApiError> {
        if bytes.iter().all(|byte| byte.is_ascii_whitespace()) {
            return Ok(Self::default());
        }
        let value = json_body(bytes)?;
        if value.is_null() {
            return Ok(Self::default());
        }
        let Value::Object(object) = value else {
            return Err(ApiError::validation(
                "Input should be a valid dictionary or object to extract fields from",
                Some("body".into()),
            ));
        };
        let mut body = Self::default();
        if let Some(value) = object.get("year") {
            body.year = lax_i64(value, "year")?;
        }
        if let Some(value) = object.get("temperature") {
            body.temperature = match value {
                Value::Null => None,
                _ => Some(lax_f64(value, "temperature")?),
            };
        }
        if let Some(value) = object.get("top_p") {
            body.top_p = match value {
                Value::Null => None,
                _ => Some(lax_f64(value, "top_p")?),
            };
        }
        if let Some(value) = object.get("top_k") {
            body.top_k = match value {
                Value::Null => None,
                _ => Some(lax_i64(value, "top_k")?),
            };
        }
        if let Some(value) = object.get("max_tokens") {
            body.max_tokens = match value {
                Value::Null => None,
                _ => Some(lax_i64(value, "max_tokens")?),
            };
        }
        if let Some(value) = object.get("enable_thinking") {
            body.enable_thinking = match value {
                Value::Null => None,
                _ => Some(lax_bool(value, "enable_thinking")?),
            };
        }
        if let Some(value) = object.get("answer_verification") {
            body.answer_verification = optional_string(value, "answer_verification")?;
        }
        if let Some(value) = object.get("answer_verification_attempts") {
            body.answer_verification_attempts = match value {
                Value::Null => None,
                _ => Some(lax_i64(value, "answer_verification_attempts")?),
            };
        }
        if let Some(value) = object.get("cap_recovery") {
            body.cap_recovery = optional_string(value, "cap_recovery")?;
        }
        if let Some(value) = object.get("visible_submission_max_tokens") {
            body.visible_submission_max_tokens = match value {
                Value::Null => None,
                _ => Some(lax_i64(value, "visible_submission_max_tokens")?),
            };
        }
        if let Some(value) = object.get("question_process_isolation") {
            body.question_process_isolation = optional_string(value, "question_process_isolation")?;
        }
        if let Some(value) = object.get("question_limit") {
            body.question_limit = match value {
                Value::Null => None,
                _ => Some(lax_i64(value, "question_limit")?),
            };
        }
        Ok(body)
    }

    fn validate(&self) -> Result<(), ApiError> {
        if self.year != YEAR {
            return Err(ApiError::bad_request(format!(
                "only AIME 2026 is shipped (got year={})",
                self.year
            )));
        }
        if let Some(limit) = self.question_limit
            && !(1..=30).contains(&limit)
        {
            return Err(ApiError::bad_request(
                "question_limit must be between 1 and 30",
            ));
        }
        Ok(())
    }
}

/// `_normalize_answer_verification_mode`.
fn normalize_answer_verification(raw: Option<&str>) -> Result<&'static str, ApiError> {
    let normalized = raw
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");
    match normalized.as_str() {
        "" | "off" | "none" | "false" | "0" => Ok("off"),
        "true" | "1" | "on" | "fast_majority" | "majority" | "independent" | "self_consistency" => {
            Ok("fast_majority")
        }
        _ => Err(ApiError::bad_request(format!(
            "unknown AIME answer verification mode: {raw:?}"
        ))),
    }
}

/// `_normalize_cap_recovery_mode`.
fn normalize_cap_recovery(raw: Option<&str>) -> Result<&'static str, ApiError> {
    let normalized = raw
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_");
    match normalized.as_str() {
        "" | "off" | "none" | "false" | "0" => Ok("off"),
        "true"
        | "1"
        | "on"
        | "fresh"
        | "fresh_retry"
        | "independent"
        | "independent_retry"
        | "independent_finalizer" => Ok("fresh_finalizer"),
        "visible" | "finalizer" | "visible_retry" => Ok("visible_finalizer"),
        "thinking" | "retry" | "gemma_thinking" => Ok("thinking_retry"),
        _ => Err(ApiError::bad_request(format!(
            "unknown AIME cap recovery mode: {raw:?}"
        ))),
    }
}

/// Whether Python would select per-question process isolation for this body
/// or environment.
fn isolation_requested(raw: Option<&str>, lookup: &dyn Fn(&str) -> Option<String>) -> bool {
    let value = raw
        .map(str::to_owned)
        .or_else(|| lookup("MTPLX_AIME_PROCESS_ISOLATION"))
        .unwrap_or_else(|| "off".to_owned());
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on" | "per-question" | "per_question"
    )
}

/// The environment lookup the AIME routes use.
fn env_lookup(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The server context a run starts with.
pub(crate) struct StartRequest {
    /// The validated request body.
    pub body: StartBody,
    /// The server's model id.
    pub model_id: String,
    /// This server's base URL.
    pub base_url: String,
    /// The server's API key, when it requires one.
    pub api_key: Option<String>,
    /// The decode profile the run records.
    pub decode_profile: Option<String>,
    /// Whether MTP is loaded.
    pub mtp_enabled: Option<bool>,
    /// The loaded MTP depth.
    pub depth: Option<i64>,
    /// The server's thinking default when the body omits it.
    pub enable_thinking_default: bool,
}

/// Why a start request failed.
#[derive(Debug)]
pub(crate) enum StartFailure {
    /// A 400/422 answer.
    Api(ApiError),
    /// A 409 with the active run id.
    Conflict(String),
}

impl From<ApiError> for StartFailure {
    fn from(error: ApiError) -> Self {
        Self::Api(error)
    }
}

// --- Run state -------------------------------------------------------------

/// Python's `RunState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunState {
    Running,
    Paused,
    Done,
    Cancelled,
    Error,
}

impl RunState {
    fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Done => "done",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }

    fn is_terminal(self) -> bool {
        matches!(self, Self::Done | Self::Cancelled | Self::Error)
    }
}

/// One question's slot in the run snapshot.
#[derive(Clone, Debug)]
struct QuestionSlot {
    extracted: Option<i64>,
    status: Option<&'static str>,
    attempts: i64,
    duration_ms: Option<i64>,
    reasoning_token_count: i64,
    answer_token_count: i64,
    error: Option<String>,
}

impl Default for QuestionSlot {
    fn default() -> Self {
        Self {
            extracted: None,
            status: None,
            attempts: 0,
            duration_ms: None,
            reasoning_token_count: 0,
            answer_token_count: 0,
            error: None,
        }
    }
}

/// The question the runner is on, for snapshots and events.
#[derive(Clone, Debug, Default)]
struct Current {
    idx: usize,
    attempt: i64,
    request_id: Option<String>,
}

/// A rescue pass's result.
#[derive(Clone, Debug, Default)]
struct Submission {
    request_id: String,
    reasoning: String,
    answer: String,
    usage: Map<String, Value>,
    stats: Map<String, Value>,
    final_answer: Option<i64>,
    commit_source: Option<String>,
    duration_ms: Option<i64>,
}

/// The working state of one question attempt.
#[derive(Default)]
struct Working {
    reasoning: String,
    answer: String,
    reasoning_events: u64,
    answer_events: u64,
    reasoning_chars: u64,
    answer_chars: u64,
    progress_events: u64,
    usage: Map<String, Value>,
    stats: Map<String, Value>,
    started_at: f64,
    ended_at: Option<f64>,
    stream_commit: Option<(i64, &'static str)>,
    commit_source: Option<String>,
    extracted: Option<i64>,
    error: Option<String>,
    submission: Option<Submission>,
    handoff: bool,
    handoff_trigger_completion_tokens: Option<i64>,
    primary_reasoning_tokens: i64,
    primary_answer_tokens: i64,
}

/// The control signals a stream loop watches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Control {
    Pause,
    Skip,
    Cancel,
}

/// How a question attempt ended.
enum Step {
    Next,
    Paused,
    Cancelled,
}

/// How a stream ended.
enum StreamOutcome {
    Completed,
    Paused,
    Skipped,
    Cancelled,
    Error(String),
}

/// How a rescue pass ended.
enum SubmissionOutcome {
    Done(Submission),
    Paused,
    Skipped,
    Cancelled,
    Failed(String),
}

/// Recent events for replay and live SSE subscribers.
#[derive(Default)]
struct Events {
    ring: VecDeque<Value>,
    subscribers: BTreeMap<u64, mpsc::UnboundedSender<Value>>,
}

/// One AIME run.
struct Run {
    run_id: String,
    year: i64,
    model_id: String,
    base_url: String,
    api_key: Option<String>,
    decode_profile: Option<String>,
    mtp_enabled: Option<bool>,
    depth: Option<i64>,
    enable_thinking: bool,
    answer_verification: String,
    answer_verification_attempts: i64,
    cap_recovery: String,
    visible_submission_max_tokens: i64,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    max_tokens: Option<i64>,
    problems: Vec<Problem>,
    persist_path: PathBuf,
    client: reqwest::Client,
    state: Mutex<RunState>,
    results: Mutex<Vec<QuestionSlot>>,
    current: Mutex<Current>,
    started_at: f64,
    ended_at: Mutex<Option<f64>>,
    finished_at: Mutex<Option<Instant>>,
    paused: AtomicBool,
    pause_announced: AtomicBool,
    skip_idx: Mutex<Option<usize>>,
    cancelled: AtomicBool,
    control: watch::Sender<u64>,
    events: Mutex<Events>,
    next_subscriber: AtomicU64,
}

impl Run {
    fn new(options: RunOptions) -> Result<Arc<Self>, String> {
        let client = reqwest::Client::builder()
            .build()
            .map_err(|error| format!("building the HTTP client: {error}"))?;
        let total = options.problems.len();
        Ok(Arc::new(Self {
            run_id: options.run_id,
            year: options.year,
            model_id: options.model_id,
            base_url: options.base_url,
            api_key: options.api_key,
            decode_profile: options.decode_profile,
            mtp_enabled: options.mtp_enabled,
            depth: options.depth,
            enable_thinking: options.enable_thinking,
            answer_verification: options.answer_verification,
            answer_verification_attempts: options.answer_verification_attempts,
            cap_recovery: options.cap_recovery,
            visible_submission_max_tokens: options.visible_submission_max_tokens,
            temperature: options.temperature,
            top_p: options.top_p,
            top_k: options.top_k,
            max_tokens: options.max_tokens,
            problems: options.problems,
            persist_path: options.persist_path,
            client,
            state: Mutex::new(RunState::Running),
            results: Mutex::new(vec![QuestionSlot::default(); total]),
            current: Mutex::new(Current::default()),
            started_at: unix_now(),
            ended_at: Mutex::new(None),
            finished_at: Mutex::new(None),
            paused: AtomicBool::new(false),
            pause_announced: AtomicBool::new(false),
            skip_idx: Mutex::new(None),
            cancelled: AtomicBool::new(false),
            control: watch::channel(0_u64).0,
            events: Mutex::new(Events::default()),
            next_subscriber: AtomicU64::new(0),
        }))
    }

    fn total(&self) -> usize {
        self.problems.len()
    }

    fn state(&self) -> RunState {
        *lock(&self.state)
    }

    fn is_terminal(&self) -> bool {
        self.state().is_terminal()
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    fn bump(&self) {
        let next = self.control.borrow().wrapping_add(1);
        self.control.send_replace(next);
    }

    fn push(&self, event: Value) {
        let mut events = lock(&self.events);
        events.ring.push_back(event.clone());
        while events.ring.len() > TAIL_BUFFER_EVENTS {
            events.ring.pop_front();
        }
        let mut stale = Vec::new();
        for (id, sender) in &events.subscribers {
            if sender.send(event.clone()).is_err() {
                stale.push(*id);
            }
        }
        for id in stale {
            events.subscribers.remove(&id);
        }
    }

    fn emit_started(&self) {
        self.push(json!({
            "event": "run_started",
            "run_id": self.run_id,
            "total": self.total(),
            "model": self.model_id,
            "started_at": iso_unix(self.started_at),
            "answer_verification": self.answer_verification,
        }));
    }

    fn prompts(&self) -> Value {
        let (system, suffix) = if self.enable_thinking {
            (SYSTEM_PROMPT, USER_PROMPT_SUFFIX)
        } else {
            (FAST_SYSTEM_PROMPT, FAST_USER_PROMPT_SUFFIX)
        };
        json!({
            "enable_thinking": self.enable_thinking,
            "system": system,
            "user_suffix": suffix,
        })
    }

    fn rescue_policy(&self) -> Value {
        let active = self.answer_verification != "off" || self.cap_recovery != "off";
        json!({
            "answer_verification": self.answer_verification,
            "answer_verification_attempts": self.answer_verification_attempts,
            "cap_recovery": self.cap_recovery,
            "active": active,
            "gemma_non_thinking_exception": bool::from(active && !self.enable_thinking),
        })
    }

    fn score(&self) -> i64 {
        lock(&self.results)
            .iter()
            .filter(|slot| slot.status == Some("correct"))
            .count() as i64
    }

    fn accuracy(&self) -> Value {
        let results = lock(&self.results);
        let completed = results.iter().filter(|slot| slot.status.is_some()).count();
        if completed == 0 {
            return Value::Null;
        }
        let correct = results
            .iter()
            .filter(|slot| slot.status == Some("correct"))
            .count();
        json!(correct as f64 / completed as f64)
    }

    fn elapsed_ms(&self) -> Value {
        let end = lock(&self.ended_at).unwrap_or_else(unix_now);
        json!(duration_ms(self.started_at, end))
    }

    fn snapshot(&self) -> Value {
        let state = self.state();
        let results = lock(&self.results);
        let current = lock(&self.current);
        let ended_at = *lock(&self.ended_at);
        let per_question: Vec<Value> = results
            .iter()
            .zip(&self.problems)
            .enumerate()
            .map(|(i, (slot, problem))| {
                json!({
                    "idx": i + 1,
                    "id": problem.id,
                    "set": problem.set,
                    "expected": problem.answer,
                    "extracted": slot.extracted,
                    "status": slot.status,
                    "attempts": slot.attempts,
                    "duration_ms": slot.duration_ms,
                    "reasoning_token_count": slot.reasoning_token_count,
                    "answer_token_count": slot.answer_token_count,
                    "answer_verification_resolution": Value::Null,
                })
            })
            .collect();
        json!({
            "run_id": self.run_id,
            "year": self.year,
            "state": state.as_str(),
            "model": self.model_id,
            "total": self.total(),
            "score": self.score_locked(&results),
            "accuracy": self.accuracy_locked(&results),
            "current_idx": current.idx,
            "current_attempt": current.attempt,
            "current_request_id": current.request_id,
            "started_at": self.started_at,
            "ended_at": ended_at,
            "elapsed_ms": self.elapsed_ms(),
            "paused": self.is_paused(),
            "decode_profile": self.decode_profile,
            "mtp_enabled": self.mtp_enabled,
            "depth": self.depth,
            "answer_verification": self.answer_verification,
            "prompts": self.prompts(),
            "rescue_policy": self.rescue_policy(),
            "per_question": per_question,
        })
    }

    fn score_locked(&self, results: &[QuestionSlot]) -> i64 {
        results
            .iter()
            .filter(|slot| slot.status == Some("correct"))
            .count() as i64
    }

    fn accuracy_locked(&self, results: &[QuestionSlot]) -> Value {
        let completed = results.iter().filter(|slot| slot.status.is_some()).count();
        if completed == 0 {
            return Value::Null;
        }
        let correct = results
            .iter()
            .filter(|slot| slot.status == Some("correct"))
            .count();
        json!(correct as f64 / completed as f64)
    }

    fn run_done_payload(&self) -> Value {
        let per_question: Vec<Value> = self
            .problems
            .iter()
            .zip(lock(&self.results).iter())
            .enumerate()
            .map(|(i, (problem, slot))| {
                json!({
                    "idx": i + 1,
                    "id": problem.id,
                    "status": slot.status,
                    "duration_ms": slot.duration_ms,
                })
            })
            .collect();
        json!({
            "event": "run_done",
            "run_id": self.run_id,
            "state": self.state().as_str(),
            "score": self.score(),
            "total": self.total(),
            "accuracy": self.accuracy(),
            "duration_ms": self.elapsed_ms(),
            "model": self.model_id,
            "prompts": self.prompts(),
            "rescue_policy": self.rescue_policy(),
            "per_question": per_question,
        })
    }

    fn run_cancelled_payload(&self) -> Value {
        let completed = lock(&self.results)
            .iter()
            .filter(|slot| slot.status.is_some())
            .count();
        json!({
            "event": "run_cancelled",
            "run_id": self.run_id,
            "state": self.state().as_str(),
            "score": self.score(),
            "completed": completed,
            "total": self.total(),
            "duration_ms": self.elapsed_ms(),
            "model": self.model_id,
        })
    }

    /// Put the run in a terminal state, clear the active controls and the
    /// in-flight question pointer, and wake control waiters.
    fn finish(&self, state: RunState) {
        {
            let mut current = lock(&self.state);
            if current.is_terminal() {
                return;
            }
            *current = state;
        }
        *lock(&self.ended_at) = Some(unix_now());
        *lock(&self.finished_at) = Some(Instant::now());
        self.paused.store(false, Ordering::SeqCst);
        self.pause_announced.store(false, Ordering::SeqCst);
        {
            let mut current = lock(&self.current);
            current.idx = 0;
            current.attempt = 0;
            current.request_id = None;
        }
        self.bump();
    }

    fn enter_paused(&self) {
        {
            let mut state = lock(&self.state);
            if state.is_terminal() {
                return;
            }
            if self.is_paused() {
                *state = RunState::Paused;
            }
        }
        if !self.pause_announced.swap(true, Ordering::SeqCst) {
            let current = lock(&self.current).clone();
            self.push(json!({
                "event": "run_paused",
                "run_id": self.run_id,
                "idx": current.idx,
                "attempt": current.attempt,
                "request_id": current.request_id,
            }));
        }
        self.bump();
    }

    fn mark_running_if_paused(&self) {
        let mut state = lock(&self.state);
        if *state == RunState::Paused {
            *state = RunState::Running;
        }
    }

    async fn pause(&self) {
        if self.is_terminal() {
            return;
        }
        self.paused.store(true, Ordering::SeqCst);
        let current_idx = lock(&self.current).idx;
        if current_idx == 0 && self.state() == RunState::Running {
            self.enter_paused();
        }
        self.bump();
    }

    async fn resume(&self) {
        if self.is_terminal() {
            return;
        }
        if self.paused.swap(false, Ordering::SeqCst) {
            self.pause_announced.store(false, Ordering::SeqCst);
            self.push(json!({"event": "run_resumed", "run_id": self.run_id}));
        }
        self.mark_running_if_paused();
        self.bump();
    }

    async fn skip_current(&self) {
        if self.is_terminal() {
            return;
        }
        let current_idx = lock(&self.current).idx;
        if current_idx == 0 || current_idx > self.total() {
            return;
        }
        if lock(&self.results)
            .get(current_idx - 1)
            .is_some_and(|slot| slot.status.is_some())
        {
            return;
        }
        *lock(&self.skip_idx) = Some(current_idx);
        self.bump();
    }

    async fn cancel(&self) {
        if self.is_terminal() {
            return;
        }
        self.cancelled.store(true, Ordering::SeqCst);
        self.paused.store(false, Ordering::SeqCst);
        self.pause_announced.store(false, Ordering::SeqCst);
        self.bump();
    }

    /// Wait while paused; `Err` means the run was cancelled while waiting.
    async fn wait_while_paused(&self) -> Result<(), ()> {
        if !self.is_paused() {
            return Ok(());
        }
        self.enter_paused();
        let mut control = self.control.subscribe();
        loop {
            if self.is_cancelled() {
                return Err(());
            }
            if !self.is_paused() {
                self.mark_running_if_paused();
                return Ok(());
            }
            if control.changed().await.is_err() {
                return Err(());
            }
        }
    }

    /// Watch for a control signal for question `idx`.
    async fn next_control(&self, idx: usize) -> Control {
        let mut control = self.control.subscribe();
        loop {
            if self.is_cancelled() {
                return Control::Cancel;
            }
            if *lock(&self.skip_idx) == Some(idx) {
                return Control::Skip;
            }
            if self.is_paused() {
                return Control::Pause;
            }
            if control.changed().await.is_err() {
                return Control::Cancel;
            }
        }
    }

    fn reset_question_for_pause(&self, idx: usize) {
        let mut results = lock(&self.results);
        if let Some(slot) = results.get_mut(idx - 1) {
            slot.extracted = None;
            slot.status = None;
            slot.duration_ms = None;
            slot.reasoning_token_count = 0;
            slot.answer_token_count = 0;
            slot.error = None;
        }
    }

    async fn request_cancel(&self, request_id: &str) {
        // Best effort: a failed cancel leaves the stream drop to release the
        // connection, as Python's `_cancel_active_request` warning does.
        let url = format!(
            "{}/v1/mtplx/cancel/{request_id}",
            self.base_url.trim_end_matches('/')
        );
        let mut request = self.client.post(url).timeout(SIDE_TIMEOUT);
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let _ = request.send().await;
    }

    // --- HTTP streaming ---------------------------------------------------

    fn post_request(&self, payload: &Value, request_id: &str) -> reqwest::RequestBuilder {
        let url = format!(
            "{}/v1/chat/completions",
            self.base_url.trim_end_matches('/')
        );
        let mut request = self
            .client
            .post(url)
            .header("Accept", "text/event-stream")
            .header("x-mtplx-client", "aime")
            .header("x-mtplx-cache-mode", "bypass")
            .header("x-mtplx-request-id", request_id);
        if let Some(key) = &self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        request.json(payload)
    }

    async fn send_chat(
        &self,
        payload: &Value,
        request_id: &str,
    ) -> Result<reqwest::Response, String> {
        let response = self
            .post_request(payload, request_id)
            .send()
            .await
            .map_err(|error| {
                if error.is_connect() {
                    "All connection attempts failed".to_owned()
                } else {
                    error.to_string()
                }
            })?;
        let status = response.status().as_u16();
        if status >= 400 {
            let body = response.bytes().await.unwrap_or_default();
            let text: String = String::from_utf8_lossy(&body).chars().take(500).collect();
            return Err(format!("chat completion failed {status}: {text}"));
        }
        Ok(response)
    }

    fn absorb_primary_line(
        &self,
        raw: &[u8],
        idx: usize,
        attempt: i64,
        request_id: &str,
        work: &mut Working,
    ) -> bool {
        let text = String::from_utf8_lossy(raw);
        let line = text.trim_end_matches(['\r', '\n']);
        let Some(data) = line.strip_prefix("data:") else {
            return false;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return false;
        }
        let Ok(Value::Object(chunk)) = serde_json::from_str::<Value>(data) else {
            return false;
        };
        self.absorb_primary_chunk(&chunk, idx, attempt, request_id, work)
    }

    fn absorb_primary_chunk(
        &self,
        chunk: &Map<String, Value>,
        idx: usize,
        attempt: i64,
        request_id: &str,
        work: &mut Working,
    ) -> bool {
        if let Some(progress) = chunk.get("mtplx_progress").and_then(Value::as_object) {
            work.progress_events += 1;
            let mut payload = progress.clone();
            payload
                .entry("request_id".to_owned())
                .or_insert_with(|| json!(request_id));
            self.push(json!({
                "event": "question_progress",
                "run_id": self.run_id,
                "idx": idx,
                "attempt": attempt,
                "request_id": request_id,
                "progress": Value::Object(payload),
            }));
        }
        if let Some(usage) = chunk
            .get("usage")
            .filter(|value| is_truthy(value))
            .and_then(Value::as_object)
        {
            work.usage = usage.clone();
        }
        if let Some(stats) = chunk
            .get("mtplx_stats")
            .filter(|value| is_truthy(value))
            .and_then(Value::as_object)
        {
            work.stats = stats.clone();
        }
        let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
            return false;
        };
        for choice in choices {
            let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                continue;
            };
            if let Some(text) = delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                work.reasoning.push_str(text);
                work.reasoning_events += 1;
                work.reasoning_chars += text.chars().count() as u64;
                self.push(json!({
                    "event": "reasoning_delta",
                    "run_id": self.run_id,
                    "idx": idx,
                    "attempt": attempt,
                    "request_id": request_id,
                    "text": text,
                }));
            }
            if let Some(text) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                work.answer.push_str(text);
                work.answer_events += 1;
                work.answer_chars += text.chars().count() as u64;
                self.push(json!({
                    "event": "answer_delta",
                    "run_id": self.run_id,
                    "idx": idx,
                    "attempt": attempt,
                    "request_id": request_id,
                    "text": text,
                }));
                if let Some((answer, source)) = stream_commit(&work.answer) {
                    work.stream_commit = Some((answer, source));
                    return true;
                }
            }
        }
        false
    }

    fn absorb_submission_line(
        &self,
        raw: &[u8],
        idx: usize,
        attempt: i64,
        request_id: &str,
        submission: &mut Submission,
    ) {
        let text = String::from_utf8_lossy(raw);
        let line = text.trim_end_matches(['\r', '\n']);
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        let Ok(Value::Object(chunk)) = serde_json::from_str::<Value>(data) else {
            return;
        };
        if let Some(usage) = chunk
            .get("usage")
            .filter(|value| is_truthy(value))
            .and_then(Value::as_object)
        {
            submission.usage = usage.clone();
        }
        if let Some(stats) = chunk
            .get("mtplx_stats")
            .filter(|value| is_truthy(value))
            .and_then(Value::as_object)
        {
            submission.stats = stats.clone();
        }
        let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
            return;
        };
        for choice in choices {
            let Some(delta) = choice.get("delta").and_then(Value::as_object) else {
                continue;
            };
            if let Some(text) = delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                submission.reasoning.push_str(text);
                self.push(json!({
                    "event": "reasoning_delta",
                    "run_id": self.run_id,
                    "idx": idx,
                    "attempt": attempt,
                    "request_id": request_id,
                    "text": text,
                }));
            }
            if let Some(text) = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
            {
                submission.answer.push_str(text);
                self.push(json!({
                    "event": "answer_delta",
                    "run_id": self.run_id,
                    "idx": idx,
                    "attempt": attempt,
                    "request_id": request_id,
                    "text": text,
                }));
            }
        }
    }

    async fn stream_primary(
        &self,
        idx: usize,
        attempt: i64,
        request_id: &str,
        payload: &Value,
        work: &mut Working,
    ) -> StreamOutcome {
        let mut response = match self.send_chat(payload, request_id).await {
            Ok(response) => response,
            Err(message) => return StreamOutcome::Error(message),
        };
        let mut buffer: Vec<u8> = Vec::new();
        loop {
            let control = self.next_control(idx);
            tokio::pin!(control);
            tokio::select! {
                biased;
                signal = &mut control => {
                    self.request_cancel(request_id).await;
                    return match signal {
                        Control::Pause => StreamOutcome::Paused,
                        Control::Skip => StreamOutcome::Skipped,
                        Control::Cancel => StreamOutcome::Cancelled,
                    };
                }
                chunk = response.chunk() => {
                    match chunk {
                        Err(error) => return StreamOutcome::Error(error.to_string()),
                        Ok(None) => {
                            if !buffer.is_empty() {
                                buffer.push(b'\n');
                                let mut commit = false;
                                while let Some(end) = buffer.iter().position(|&byte| byte == b'\n') {
                                    let raw: Vec<u8> = buffer.drain(..=end).collect();
                                    if self.absorb_primary_line(&raw, idx, attempt, request_id, work) {
                                        commit = true;
                                        break;
                                    }
                                }
                                if commit {
                                    self.request_cancel(request_id).await;
                                    return StreamOutcome::Completed;
                                }
                            }
                            return StreamOutcome::Completed;
                        }
                        Ok(Some(piece)) => {
                            buffer.extend_from_slice(&piece);
                            let mut commit = false;
                            while let Some(end) = buffer.iter().position(|&byte| byte == b'\n') {
                                let raw: Vec<u8> = buffer.drain(..=end).collect();
                                if self.absorb_primary_line(&raw, idx, attempt, request_id, work) {
                                    commit = true;
                                    break;
                                }
                            }
                            if commit {
                                self.request_cancel(request_id).await;
                                return StreamOutcome::Completed;
                            }
                        }
                    }
                }
            }
        }
    }

    async fn stream_submission(
        &self,
        idx: usize,
        attempt: i64,
        payload: &Value,
        submission: &mut Submission,
    ) -> SubmissionOutcome {
        let request_id = submission.request_id.clone();
        let mut response = match self.send_chat(payload, &request_id).await {
            Ok(response) => response,
            Err(message) => return SubmissionOutcome::Failed(message),
        };
        let mut buffer: Vec<u8> = Vec::new();
        loop {
            let control = self.next_control(idx);
            tokio::pin!(control);
            tokio::select! {
                biased;
                signal = &mut control => {
                    self.request_cancel(&request_id).await;
                    return match signal {
                        Control::Pause => SubmissionOutcome::Paused,
                        Control::Skip => SubmissionOutcome::Skipped,
                        Control::Cancel => SubmissionOutcome::Cancelled,
                    };
                }
                chunk = response.chunk() => {
                    match chunk {
                        Err(error) => return SubmissionOutcome::Failed(error.to_string()),
                        Ok(None) => {
                            if !buffer.is_empty() {
                                buffer.push(b'\n');
                                while let Some(end) = buffer.iter().position(|&byte| byte == b'\n') {
                                    let raw: Vec<u8> = buffer.drain(..=end).collect();
                                    self.absorb_submission_line(&raw, idx, attempt, &request_id, submission);
                                }
                            }
                            break;
                        }
                        Ok(Some(piece)) => {
                            buffer.extend_from_slice(&piece);
                            while let Some(end) = buffer.iter().position(|&byte| byte == b'\n') {
                                let raw: Vec<u8> = buffer.drain(..=end).collect();
                                self.absorb_submission_line(&raw, idx, attempt, &request_id, submission);
                            }
                        }
                    }
                }
            }
        }
        if let Some((answer, source)) = final_visible_answer(&submission.answer) {
            submission.final_answer = Some(answer);
            submission.commit_source = Some(source.to_owned());
        }
        SubmissionOutcome::Done(std::mem::take(submission))
    }

    // --- Chat payloads ----------------------------------------------------

    fn chat_payload(
        &self,
        problem: &Problem,
        idx: usize,
        attempt: i64,
        request_id: &str,
        submission: Option<(&str, &str, &str)>,
    ) -> Value {
        let (messages, metadata, max_tokens) = match submission {
            None => (
                if self.enable_thinking {
                    json!([
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": format!("{}{USER_PROMPT_SUFFIX}", problem.problem)},
                    ])
                } else {
                    json!([
                        {"role": "system", "content": FAST_SYSTEM_PROMPT},
                        {"role": "user", "content": format!("{}{FAST_USER_PROMPT_SUFFIX}", problem.problem)},
                    ])
                },
                json!({
                    "client": "aime",
                    "benchmark": format!("aime_{YEAR}"),
                    "run_id": self.run_id,
                    "question_idx": idx,
                    "attempt": attempt,
                    "cache_mode": "bypass",
                    "aime_visible_working": false,
                    "mtplx_request_id": request_id,
                    "enable_thinking": self.enable_thinking,
                }),
                self.max_tokens,
            ),
            Some((primary_request_id, reasoning, answer)) => {
                let prior_visible = if answer.is_empty() {
                    String::new()
                } else {
                    format!("\n\nPrevious visible content, untrusted:\n{answer}")
                };
                let content = format!(
                    "{}\n\nPrevious hidden scratch, untrusted:\n{reasoning}{prior_visible}\n\nSubmit the requested AIME integer visibly now. Do not use the official answer key. Do not restart the solution. Do not enumerate cases again. If the scratch is reliable, submit from it; if it is incomplete, finish only the missing arithmetic. Keep reasoning enabled and end with exactly candidate_answer=N and \\boxed{{N}}.",
                    problem.problem
                );
                (
                    json!([
                        {"role": "system", "content": VISIBLE_SUBMISSION_SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ]),
                    json!({
                        "client": "aime",
                        "phase": "visible_submission",
                        "benchmark": format!("aime_{YEAR}"),
                        "run_id": self.run_id,
                        "question_idx": idx,
                        "attempt": attempt,
                        "cache_mode": "bypass",
                        "primary_request_id": primary_request_id,
                        "mtplx_request_id": request_id,
                        "enable_thinking": self.enable_thinking,
                    }),
                    self.max_tokens.or_else(|| {
                        (self.visible_submission_max_tokens > 0)
                            .then_some(self.visible_submission_max_tokens)
                    }),
                )
            }
        };
        let mut payload = json!({
            "model": self.model_id,
            "stream": true,
            "stream_options": {"include_usage": true},
            "messages": messages,
            "enable_thinking": self.enable_thinking,
            "metadata": metadata,
        });
        if let Some(temperature) = self.temperature {
            payload["temperature"] = json!(temperature);
        }
        if let Some(top_p) = self.top_p {
            payload["top_p"] = json!(top_p);
        }
        if let Some(top_k) = self.top_k {
            payload["top_k"] = json!(top_k);
        }
        if let Some(max_tokens) = max_tokens {
            payload["max_tokens"] = json!(max_tokens);
        }
        payload
    }

    // --- Question execution ----------------------------------------------

    async fn run_question(self: &Arc<Self>, idx: usize) -> Result<Step, String> {
        let problem = self.problems[idx - 1].clone();
        let (attempt, request_id) = {
            let mut results = lock(&self.results);
            let slot = &mut results[idx - 1];
            slot.extracted = None;
            slot.status = None;
            slot.duration_ms = None;
            slot.reasoning_token_count = 0;
            slot.answer_token_count = 0;
            slot.error = None;
            slot.attempts += 1;
            (
                slot.attempts,
                request_id_for(&self.run_id, idx, slot.attempts),
            )
        };
        {
            let mut current = lock(&self.current);
            current.idx = idx;
            current.attempt = attempt;
            current.request_id = Some(request_id.clone());
        }
        // Python clears the skip event when a question starts, so a skip
        // requested while the run was paused does not leak into the retry.
        *lock(&self.skip_idx) = None;
        self.push(json!({
            "event": "question_started",
            "run_id": self.run_id,
            "idx": idx,
            "attempt": attempt,
            "request_id": request_id,
            "id": problem.id,
            "set": problem.set,
            "year": problem.year,
            "problem": problem.problem,
        }));
        let mut work = Working {
            started_at: unix_now(),
            ..Working::default()
        };
        let payload = self.chat_payload(&problem, idx, attempt, &request_id, None);
        match self
            .stream_primary(idx, attempt, &request_id, &payload, &mut work)
            .await
        {
            StreamOutcome::Completed => {}
            StreamOutcome::Paused => {
                self.reset_question_for_pause(idx);
                self.enter_paused();
                return Ok(Step::Paused);
            }
            StreamOutcome::Skipped => {
                self.record_controlled(
                    idx,
                    &problem,
                    attempt,
                    &request_id,
                    &mut work,
                    Some("abstain"),
                    "skipped_by_user",
                    Some("user_skip"),
                    true,
                );
                return Ok(Step::Next);
            }
            StreamOutcome::Cancelled => {
                self.record_controlled(
                    idx,
                    &problem,
                    attempt,
                    &request_id,
                    &mut work,
                    None,
                    "cancelled",
                    None,
                    false,
                );
                return Ok(Step::Cancelled);
            }
            StreamOutcome::Error(message) => return Err(message),
        }

        // Primary extraction: the last visible marker wins, and a stream
        // commit records which marker committed while streaming.
        match final_visible_answer(&work.answer) {
            None => {
                if let Some((answer, source)) = work.stream_commit {
                    work.extracted = Some(answer);
                    work.commit_source = Some(format!("visible_stream_{source}"));
                }
            }
            Some((answer, source)) => {
                work.extracted = Some(answer);
                work.commit_source = Some(match work.stream_commit {
                    Some((_, stream_source)) => format!("visible_stream_{stream_source}"),
                    None => source.to_owned(),
                });
            }
        }
        let (primary_reasoning_tokens, primary_answer_tokens) =
            token_counts(&work.reasoning, &work.answer, &work.usage, &work.stats);
        work.primary_reasoning_tokens = primary_reasoning_tokens;
        work.primary_answer_tokens = primary_answer_tokens;

        // The rescue visible-submission pass: a thinking run that ended with
        // reasoning only and no visible answer gets one more request.
        if self.enable_thinking && work.extracted.is_none() && !work.reasoning.trim().is_empty() {
            work.handoff = true;
            work.handoff_trigger_completion_tokens = int_stat(
                &work.stats,
                &work.usage,
                &["completion_tokens", "answer_tokens"],
            );
            let submission_request_id = format!("{request_id}-submit1");
            let started = unix_now();
            let payload = self.chat_payload(
                &problem,
                idx,
                attempt,
                &submission_request_id,
                Some((&request_id, &work.reasoning, &work.answer)),
            );
            self.push(json!({
                "event": "visible_submission_started",
                "run_id": self.run_id,
                "idx": idx,
                "attempt": attempt,
                "request_id": submission_request_id,
                "primary_request_id": request_id,
            }));
            let mut submission = Submission {
                request_id: submission_request_id.clone(),
                ..Submission::default()
            };
            match self
                .stream_submission(idx, attempt, &payload, &mut submission)
                .await
            {
                SubmissionOutcome::Done(mut submission) => {
                    submission.duration_ms = Some(duration_ms(started, unix_now()));
                    self.push(json!({
                        "event": "visible_submission_done",
                        "run_id": self.run_id,
                        "idx": idx,
                        "attempt": attempt,
                        "request_id": submission.request_id,
                        "extracted": submission.final_answer,
                        "commit_source": submission.commit_source,
                        "duration_ms": submission.duration_ms,
                    }));
                    work.reasoning.push_str(&submission.reasoning);
                    work.answer.push_str(&submission.answer);
                    if let Some(answer) = submission.final_answer {
                        work.extracted = Some(answer);
                        work.commit_source = Some(match &submission.commit_source {
                            Some(source) => format!("visible_submission_{source}"),
                            None => "visible_submission_answer".to_owned(),
                        });
                    } else {
                        work.commit_source = Some("visible_submission_no_answer".to_owned());
                    }
                    work.submission = Some(submission);
                }
                SubmissionOutcome::Paused => {
                    self.reset_question_for_pause(idx);
                    self.enter_paused();
                    return Ok(Step::Paused);
                }
                SubmissionOutcome::Skipped => {
                    self.record_controlled(
                        idx,
                        &problem,
                        attempt,
                        &request_id,
                        &mut work,
                        Some("abstain"),
                        "skipped_by_user",
                        Some("user_skip"),
                        true,
                    );
                    return Ok(Step::Next);
                }
                SubmissionOutcome::Cancelled => {
                    let commit_source = work.commit_source.clone();
                    self.record_controlled(
                        idx,
                        &problem,
                        attempt,
                        &request_id,
                        &mut work,
                        None,
                        "cancelled",
                        commit_source.as_deref(),
                        false,
                    );
                    return Ok(Step::Cancelled);
                }
                SubmissionOutcome::Failed(message) => {
                    work.error = Some(format!("visible_submission_failed: {message}"));
                }
            }
        }

        work.ended_at = Some(unix_now());
        let duration = duration_ms(work.started_at, work.ended_at.unwrap_or_else(unix_now));
        let (reasoning_tokens, answer_tokens) = if let Some(submission) = &work.submission {
            let (sub_reasoning, sub_answer) = submission_token_counts(submission);
            (
                work.primary_reasoning_tokens + sub_reasoning,
                work.primary_answer_tokens + sub_answer,
            )
        } else {
            (work.primary_reasoning_tokens, work.primary_answer_tokens)
        };
        let status = grade(work.extracted, problem.answer);
        {
            let mut results = lock(&self.results);
            let slot = &mut results[idx - 1];
            slot.extracted = work.extracted;
            slot.status = Some(status);
            slot.duration_ms = Some(duration);
            slot.reasoning_token_count = reasoning_tokens;
            slot.answer_token_count = answer_tokens;
            slot.error = work.error.clone();
        }
        self.push(json!({
            "event": "question_done",
            "run_id": self.run_id,
            "idx": idx,
            "attempt": attempt,
            "request_id": request_id,
            "id": problem.id,
            "extracted": work.extracted,
            "expected": problem.answer,
            "status": status,
            "duration_ms": duration,
            "reasoning_token_count": reasoning_tokens,
            "answer_token_count": answer_tokens,
            "commit_source": work.commit_source.clone(),
        }));
        self.persist_row(
            idx,
            &problem,
            attempt,
            &request_id,
            &work,
            Some(status),
            work.commit_source.as_deref(),
            duration,
            reasoning_tokens,
            answer_tokens,
        );
        Ok(Step::Next)
    }

    /// Persist a skip or cancel stop and mirror it in the snapshot.
    fn record_controlled(
        &self,
        idx: usize,
        problem: &Problem,
        attempt: i64,
        request_id: &str,
        work: &mut Working,
        status: Option<&'static str>,
        error: &str,
        commit_source: Option<&str>,
        emit_done: bool,
    ) {
        let ended_at = unix_now();
        work.ended_at = Some(ended_at);
        let duration = duration_ms(work.started_at, ended_at);
        let (reasoning_tokens, answer_tokens) =
            token_counts(&work.reasoning, &work.answer, &work.usage, &work.stats);
        work.extracted = None;
        work.error = Some(error.to_owned());
        {
            let mut results = lock(&self.results);
            let slot = &mut results[idx - 1];
            slot.extracted = None;
            slot.status = status;
            slot.duration_ms = Some(duration);
            slot.reasoning_token_count = reasoning_tokens;
            slot.answer_token_count = answer_tokens;
            slot.error = Some(error.to_owned());
        }
        if emit_done {
            self.push(json!({
                "event": "question_done",
                "run_id": self.run_id,
                "idx": idx,
                "attempt": attempt,
                "request_id": request_id,
                "id": problem.id,
                "extracted": Value::Null,
                "expected": problem.answer,
                "status": status,
                "duration_ms": duration,
                "reasoning_token_count": reasoning_tokens,
                "answer_token_count": answer_tokens,
                "commit_source": commit_source,
            }));
        }
        self.persist_row(
            idx,
            problem,
            attempt,
            request_id,
            work,
            status,
            commit_source,
            duration,
            reasoning_tokens,
            answer_tokens,
        );
    }

    // --- Persistence ------------------------------------------------------

    fn append_line(&self, value: &Value) {
        if let Some(parent) = self.persist_path.parent()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            tracing::warn!(path = %parent.display(), %error, "AIME persistence directory");
            return;
        }
        let mut line = value.to_string();
        line.push('\n');
        match OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.persist_path)
        {
            Ok(mut file) => {
                if let Err(error) = file.write_all(line.as_bytes()) {
                    tracing::warn!(path = %self.persist_path.display(), %error, "AIME row write failed");
                }
            }
            Err(error) => {
                tracing::warn!(path = %self.persist_path.display(), %error, "AIME row open failed");
            }
        }
    }

    fn persist_row(
        &self,
        idx: usize,
        problem: &Problem,
        attempt: i64,
        request_id: &str,
        work: &Working,
        status: Option<&'static str>,
        commit_source: Option<&str>,
        duration: i64,
        reasoning_tokens: i64,
        answer_tokens: i64,
    ) {
        let merged = if work.stats.is_empty() {
            &work.usage
        } else {
            &work.stats
        };
        let stat = |keys: &[&str]| -> Value {
            for key in keys {
                if let Some(value) = merged.get(*key) {
                    return value.clone();
                }
                if let Some(value) = work.usage.get(*key) {
                    return value.clone();
                }
            }
            Value::Null
        };
        let stat_any = |keys: &[&str]| -> Value {
            for key in keys {
                let value = stat(&[*key]);
                if !value.is_null() {
                    return value;
                }
            }
            Value::Null
        };
        let bypass = stat(&["request_session_bank_bypass"]);
        let bypassed = bypass == Value::Bool(true);
        let mut cache_miss = stat(&["cache_miss_reason"]);
        if cache_miss.is_null() && bypassed {
            cache_miss = json!("request_cache_bypass");
        }
        let mut cache_hit = stat(&["session_cache_hit"]);
        if cache_hit.is_null() && bypassed {
            cache_hit = json!(false);
        }
        let submission = work.submission.as_ref();
        let sub_stat = |keys: &[&str]| -> Value {
            let Some(submission) = submission else {
                return Value::Null;
            };
            let merged = if submission.stats.is_empty() {
                &submission.usage
            } else {
                &submission.stats
            };
            for key in keys {
                if let Some(value) = merged.get(*key) {
                    return value.clone();
                }
                if let Some(value) = submission.usage.get(*key) {
                    return value.clone();
                }
            }
            Value::Null
        };
        let sub_scalar = |keys: &[&str]| -> Value {
            for key in keys {
                let value = sub_stat(&[*key]);
                if !value.is_null() {
                    return value;
                }
            }
            Value::Null
        };
        let empty = Map::new();
        let sub_stats = submission.map_or_else(
            || Value::Object(empty.clone()),
            |submission| Value::Object(submission.stats.clone()),
        );
        let row = json!({
            "run_id": self.run_id,
            "year": self.year,
            "model": self.model_id,
            "decode_profile": self.decode_profile,
            "mtp_enabled": self.mtp_enabled,
            "depth": self.depth,
            "request_id": request_id,
            "attempt": attempt,
            "idx": idx,
            "id": problem.id,
            "set": problem.set,
            "expected": problem.answer,
            "extracted": work.extracted,
            "status": status,
            "started_at": iso_unix(work.started_at),
            "ended_at": work.ended_at.map(iso_unix),
            "duration_ms": duration,
            "reasoning_token_count": reasoning_tokens,
            "answer_token_count": answer_tokens,
            "total_token_count": reasoning_tokens + answer_tokens,
            "prompt_tokens": stat(&["prompt_tokens"]),
            "completion_tokens": stat(&["completion_tokens"]),
            "cached_tokens": stat(&["cached_tokens"]),
            "new_prefill_tokens": stat(&["new_prefill_tokens"]),
            "session_id": stat(&["session_id"]),
            "session_cache_hit": cache_hit,
            "cache_source": stat(&["cache_source"]),
            "cache_miss_reason": cache_miss,
            "session_restore_mode": stat(&["session_restore_mode"]),
            "decode_tps_p50": stat(&["decode_tps_p50"]),
            "decode_tok_s": stat(&["decode_tok_s"]),
            "request_tok_s": stat(&["request_tok_s"]),
            "display_decode_tok_s": stat_any(&["display_decode_tok_s", "server_tok_s", "tok_s"]),
            "stream_reasoning_events": work.reasoning_events,
            "stream_answer_events": work.answer_events,
            "stream_reasoning_chars": work.reasoning_chars,
            "stream_answer_chars": work.answer_chars,
            "stream_progress_events": work.progress_events,
            "stream_progress_milestones": {},
            "reasoning_finalizer_handoff": work.handoff,
            "reasoning_finalizer_trigger_answer": Value::Null,
            "reasoning_finalizer_trigger_source": if work.handoff { json!("reasoning_only_no_visible_answer") } else { Value::Null },
            "reasoning_finalizer_trigger_completion_tokens": work.handoff_trigger_completion_tokens,
            "reasoning_finalizer_grace_tokens": 0,
            "request_session_bank_bypass": bypass,
            "request_enable_thinking": stat(&["request_enable_thinking"]),
            "request_temperature": stat(&["request_temperature"]),
            "request_top_p": stat(&["request_top_p"]),
            "request_top_k": stat(&["request_top_k"]),
            "effective_temperature": stat(&["effective_temperature"]),
            "effective_top_p": stat(&["effective_top_p"]),
            "effective_top_k": stat(&["effective_top_k"]),
            "request_reasoning_parser": stat(&["request_reasoning_parser"]),
            "request_max_tokens": stat(&["request_max_tokens"]),
            "server_max_response_tokens": stat(&["server_max_response_tokens"]),
            "effective_max_tokens": stat(&["effective_max_tokens"]),
            "decode_lease_tokens": stat(&["decode_lease_tokens"]),
            "uncapped_response_requested": stat(&["uncapped_response_requested"]),
            "server_cap_applied": stat(&["server_cap_applied"]),
            "context_cap_applied": stat(&["context_cap_applied"]),
            "commit_source": commit_source,
            "visible_submission_mode": if submission.is_some() { json!("visible_submission") } else { Value::Null },
            "visible_submission_request_id": submission.map_or(Value::Null, |submission| json!(submission.request_id)),
            "visible_submission_extracted": submission.map_or(Value::Null, |submission| json!(submission.final_answer)),
            "visible_submission_commit_source": submission.map_or(Value::Null, |submission| json!(submission.commit_source)),
            "visible_submission_duration_ms": submission.and_then(|submission| submission.duration_ms).map_or(Value::Null, |value| json!(value)),
            "visible_submission_prompt_tokens": sub_stat(&["prompt_tokens"]),
            "visible_submission_completion_tokens": sub_stat(&["completion_tokens"]),
            "visible_submission_decode_tok_s": sub_stat(&["decode_tok_s"]),
            "visible_submission_request_tok_s": sub_stat(&["request_tok_s"]),
            "visible_submission_display_decode_tok_s": sub_scalar(&["display_decode_tok_s", "server_tok_s", "tok_s"]),
            "visible_submission_request_enable_thinking": if submission.is_some() { let value = sub_stat(&["request_enable_thinking"]); if value.is_null() { json!(true) } else { value } } else { Value::Null },
            "visible_submission_request_reasoning_parser": sub_stat(&["request_reasoning_parser"]),
            "visible_submission_request_temperature": sub_stat(&["request_temperature"]),
            "visible_submission_request_top_p": sub_stat(&["request_top_p"]),
            "visible_submission_request_top_k": sub_stat(&["request_top_k"]),
            "visible_submission_effective_temperature": sub_stat(&["effective_temperature"]),
            "visible_submission_effective_top_p": sub_stat(&["effective_top_p"]),
            "visible_submission_effective_top_k": sub_stat(&["effective_top_k"]),
            "visible_submission_mlx_cache_cleanup": sub_stat(&["mlx_cache_cleanup"]),
            "visible_submission_request_max_tokens": sub_stat(&["request_max_tokens"]),
            "visible_submission_effective_max_tokens": sub_stat(&["effective_max_tokens"]),
            "visible_submission_decode_lease_tokens": sub_stat(&["decode_lease_tokens"]),
            "visible_submission_server_cap_applied": sub_stat(&["server_cap_applied"]),
            "visible_submission_context_cap_applied": sub_stat(&["context_cap_applied"]),
            "visible_submission_stats": sub_stats,
            "visible_submission_answer_text_tail_500": submission.map_or_else(|| json!(""), |submission| json!(tail(&submission.answer, 500))),
            "cap_recovery_mode": Value::Null,
            "cap_recovery_extracted": Value::Null,
            "cap_recovery_stats": {},
            "cap_recovery_answer_text_tail_500": "",
            "answer_verification_mode": "off",
            "answer_verification_proposed_answer": Value::Null,
            "answer_verification_final_answer": Value::Null,
            "answer_verification_answers": [],
            "answer_verification_request_ids": [],
            "answer_verification_resolution": Value::Null,
            "answer_verification_duration_ms": Value::Null,
            "answer_verification_agreement": Value::Null,
            "answer_verification_stats": [],
            "answer_verification_text_tail_500": "",
            "reasoning_text_tail_500": tail(&work.reasoning, 500),
            "answer_text_tail_500": tail(&work.answer, 500),
            "error": work.error,
        });
        self.append_line(&row);
    }

    fn persist_summary(&self) {
        let summary = json!({
            "summary": {
                "run_id": self.run_id,
                "state": self.state().as_str(),
                "score": self.score(),
                "total": self.total(),
                "accuracy": self.accuracy(),
                "duration_ms": self.elapsed_ms(),
                "model": self.model_id,
                "ended_at": lock(&self.ended_at).map(iso_unix),
                "prompts": self.prompts(),
                "rescue_policy": self.rescue_policy(),
            }
        });
        self.append_line(&summary);
    }

    // --- Subscriptions ----------------------------------------------------

    fn subscribe(&self) -> (u64, mpsc::UnboundedReceiver<Value>, Vec<Value>) {
        let id = self.next_subscriber.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = mpsc::unbounded_channel();
        let mut events = lock(&self.events);
        events.subscribers.insert(id, sender);
        (id, receiver, events.ring.iter().cloned().collect())
    }

    fn unsubscribe(&self, id: u64) {
        lock(&self.events).subscribers.remove(&id);
    }

    // --- Outer run loop ---------------------------------------------------

    async fn execute(self: Arc<Self>) {
        let mut cancelled = false;
        let mut failure: Option<String> = None;
        let mut idx = 1_usize;
        while idx <= self.total() {
            if self.is_cancelled() {
                cancelled = true;
                break;
            }
            if self.wait_while_paused().await.is_err() {
                cancelled = true;
                break;
            }
            if self.is_cancelled() {
                cancelled = true;
                break;
            }
            match self.run_question(idx).await {
                Ok(Step::Next) => idx += 1,
                Ok(Step::Paused) => {}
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
        if let Some(message) = failure {
            self.finish(RunState::Error);
            self.push(json!({
                "event": "error",
                "run_id": self.run_id,
                "message": message,
                "recoverable": false,
            }));
        } else if cancelled {
            self.finish(RunState::Cancelled);
            self.push(self.run_cancelled_payload());
        } else {
            self.finish(RunState::Done);
            self.push(self.run_done_payload());
        }
        self.persist_summary();
    }
}

/// What [`Run::new`] needs.
struct RunOptions {
    run_id: String,
    year: i64,
    model_id: String,
    base_url: String,
    api_key: Option<String>,
    decode_profile: Option<String>,
    mtp_enabled: Option<bool>,
    depth: Option<i64>,
    enable_thinking: bool,
    answer_verification: String,
    answer_verification_attempts: i64,
    cap_recovery: String,
    visible_submission_max_tokens: i64,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i64>,
    max_tokens: Option<i64>,
    problems: Vec<Problem>,
    persist_path: PathBuf,
}

// --- Token accounting ------------------------------------------------------

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|raw| raw != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn int_value(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_f64().map(|raw| raw.trunc() as i64)),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        Value::Bool(flag) => Some(i64::from(*flag)),
        _ => None,
    }
}

fn int_stat(stats: &Map<String, Value>, usage: &Map<String, Value>, keys: &[&str]) -> Option<i64> {
    for source in [stats, usage] {
        for key in keys {
            let value = source.get(*key);
            if value.is_some_and(Value::is_object) {
                continue;
            }
            if let Some(value) = value.and_then(int_value) {
                return Some(value.max(0));
            }
        }
    }
    None
}

fn nested_int_stat(
    stats: &Map<String, Value>,
    usage: &Map<String, Value>,
    outer: &str,
    inner: &str,
) -> Option<i64> {
    for source in [stats, usage] {
        let Some(value) = source.get(outer).and_then(Value::as_object) else {
            continue;
        };
        if let Some(value) = value.get(inner).and_then(int_value) {
            return Some(value.max(0));
        }
    }
    None
}

/// Python's `_stream_text_token_estimate`: non-whitespace runs.
fn text_token_estimate(text: &str) -> i64 {
    if text.is_empty() {
        return 0;
    }
    text.split_whitespace().count() as i64
}

/// `_populate_result_token_counts`: usage/stats first, a word estimate when
/// a cancelled stream never delivered final usage.
fn token_counts(
    reasoning: &str,
    answer: &str,
    usage: &Map<String, Value>,
    stats: &Map<String, Value>,
) -> (i64, i64) {
    let mut reasoning_tokens = int_stat(stats, usage, &["reasoning_tokens"]);
    if reasoning_tokens.is_none() {
        reasoning_tokens = nested_int_stat(
            stats,
            usage,
            "completion_tokens_details",
            "reasoning_tokens",
        );
    }
    let mut answer_tokens = int_stat(stats, usage, &["answer_tokens"]);
    if reasoning_tokens.is_none() && !reasoning.is_empty() {
        reasoning_tokens = Some(text_token_estimate(reasoning));
    }
    if answer_tokens.is_none() && !answer.is_empty() {
        answer_tokens = Some(text_token_estimate(answer));
    }
    (reasoning_tokens.unwrap_or(0), answer_tokens.unwrap_or(0))
}

/// The tokens a rescue pass adds to the row.
fn submission_token_counts(submission: &Submission) -> (i64, i64) {
    let usage = &submission.usage;
    let stats = &submission.stats;
    let truthy_int =
        |value: Option<&Value>| value.filter(|value| is_truthy(value)).and_then(int_value);
    let nested = |source: &Map<String, Value>, outer: &str, inner: &str| {
        source
            .get(outer)
            .and_then(Value::as_object)
            .and_then(|object| object.get(inner))
            .filter(|value| is_truthy(value))
            .and_then(int_value)
    };
    let reasoning = [
        truthy_int(usage.get("reasoning_tokens")),
        nested(usage, "completion_tokens_details", "reasoning_tokens"),
        truthy_int(stats.get("reasoning_tokens")),
        nested(stats, "completion_tokens_details", "reasoning_tokens"),
    ]
    .into_iter()
    .flatten()
    .next()
    .unwrap_or(0);
    let answer = [
        truthy_int(usage.get("answer_tokens")),
        truthy_int(stats.get("answer_tokens")),
        truthy_int(usage.get("completion_tokens")),
        truthy_int(stats.get("completion_tokens")),
    ]
    .into_iter()
    .flatten()
    .next()
    .unwrap_or(0);
    (reasoning.max(0), answer.max(0))
}

// --- Manager ---------------------------------------------------------------

/// The AIME run registry and persistence directory.
pub(crate) struct AimeManager {
    persist_dir: PathBuf,
    base_url: RwLock<String>,
    runs: Mutex<HashMap<String, Arc<Run>>>,
}

impl AimeManager {
    /// A manager over the Python-compatible default persistence directory.
    pub(crate) fn new() -> Self {
        Self::with_persist_dir(default_persist_dir())
    }

    /// A manager over `persist_dir`, for tests and explicit deployments.
    pub(crate) fn with_persist_dir(persist_dir: PathBuf) -> Self {
        let base_url = std::env::var("MTPLX_RS_BASE_URL")
            .ok()
            .filter(|url| !url.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:8000".to_owned());
        Self {
            persist_dir,
            base_url: RwLock::new(base_url),
            runs: Mutex::new(HashMap::new()),
        }
    }

    /// The base URL the runner calls; `serve` sets this to the listener's
    /// address.
    pub(crate) fn set_base_url(&self, base_url: String) {
        *self
            .base_url
            .write()
            .unwrap_or_else(PoisonError::into_inner) = base_url;
    }

    /// The base URL the runner calls.
    pub(crate) fn base_url(&self) -> String {
        self.base_url
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn gc_finished(&self) {
        let now = Instant::now();
        let mut runs = lock(&self.runs);
        runs.retain(|_, run| {
            !run.is_terminal()
                || lock(&run.finished_at)
                    .is_none_or(|finished| now.duration_since(finished) <= RETENTION)
        });
    }

    fn active_run_id(&self) -> Option<String> {
        self.gc_finished();
        let runs = lock(&self.runs);
        runs.values()
            .find(|run| matches!(run.state(), RunState::Running | RunState::Paused))
            .map(|run| run.run_id.clone())
    }

    fn get(&self, run_id: &str) -> Option<Arc<Run>> {
        lock(&self.runs).get(run_id).cloned()
    }

    fn unknown(run_id: &str) -> ApiError {
        ApiError::http(404, format!("unknown run_id {run_id}"))
    }

    /// `GET .../active`.
    pub(crate) fn active(&self) -> Value {
        json!({"active_run_id": self.active_run_id()})
    }

    /// `GET .../history`.
    pub(crate) fn history(&self, limit: i64) -> Value {
        let directory = &self.persist_dir;
        if !directory.is_dir() {
            return json!({"runs": []});
        }
        let capped = limit.clamp(1, 50);
        let mut files: Vec<(PathBuf, SystemTime)> = std::fs::read_dir(directory)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .filter(|path| {
                        path.is_file()
                            && path
                                .extension()
                                .is_some_and(|extension| extension == "jsonl")
                    })
                    .filter_map(|path| {
                        let modified = std::fs::metadata(&path).ok()?.modified().ok()?;
                        Some((path, modified))
                    })
                    .collect()
            })
            .unwrap_or_default();
        files.sort_by(|left, right| right.1.cmp(&left.1));
        let mut runs = Vec::new();
        for (path, _) in files.into_iter().take(capped as usize) {
            let Ok(contents) = std::fs::read_to_string(&path) else {
                continue;
            };
            let mut last_summary: Option<Value> = None;
            for raw in contents.lines() {
                let raw = raw.trim();
                if raw.is_empty() {
                    continue;
                }
                let Ok(Value::Object(object)) = serde_json::from_str::<Value>(raw) else {
                    continue;
                };
                if let Some(summary) = object.get("summary") {
                    last_summary = Some(summary.clone());
                }
            }
            let Some(summary) = last_summary else {
                continue;
            };
            let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
                continue;
            };
            let mut row = Map::new();
            row.insert("run_id".into(), json!(stem));
            row.insert("path".into(), json!(path.display().to_string()));
            if let Value::Object(fields) = summary {
                for (key, value) in fields {
                    row.insert(key, value);
                }
            }
            runs.push(Value::Object(row));
        }
        json!({"runs": runs})
    }

    /// Start a run, or refuse when another is running or paused.
    pub(crate) async fn start(&self, request: StartRequest) -> Result<Value, StartFailure> {
        let body = request.body;
        body.validate()?;
        if isolation_requested(body.question_process_isolation.as_deref(), &env_lookup) {
            return Err(StartFailure::Api(ApiError::bad_request(
                "question process isolation is not implemented in the Rust port; the AIME runner executes in-process against this server and never releases the parent runtime",
            )));
        }
        let enable_thinking = body
            .enable_thinking
            .unwrap_or(request.enable_thinking_default);
        let default_verification = if !enable_thinking
            && (request.model_id.to_ascii_lowercase().contains("gemma4")
                || request.model_id.to_ascii_lowercase().contains("gemma-4"))
        {
            "fast_majority"
        } else {
            "off"
        };
        let verification = normalize_answer_verification(
            body.answer_verification
                .as_deref()
                .or(Some(default_verification)),
        )?;
        if verification != "off" {
            return Err(StartFailure::Api(ApiError::bad_request(format!(
                "answer verification mode {verification} is not implemented in the Rust port (answer_verification must be off)"
            ))));
        }
        let default_recovery = if !enable_thinking
            && (request.model_id.to_ascii_lowercase().contains("gemma4")
                || request.model_id.to_ascii_lowercase().contains("gemma-4"))
        {
            "fresh_finalizer"
        } else {
            "off"
        };
        let recovery =
            normalize_cap_recovery(body.cap_recovery.as_deref().or(Some(default_recovery)))?;
        if recovery != "off" {
            return Err(StartFailure::Api(ApiError::bad_request(format!(
                "cap recovery mode {recovery} is not implemented in the Rust port (cap_recovery must be off)"
            ))));
        }
        let verification_attempts = body
            .answer_verification_attempts
            .map_or(2, |attempts| attempts.clamp(1, 2));
        let mut problems =
            dataset().map_err(|message| StartFailure::Api(ApiError::server(message)))?;
        if let Some(limit) = body.question_limit {
            problems.truncate(usize::try_from(limit).unwrap_or(usize::MAX));
        }
        let total = problems.len();
        let run_id = new_run_id();
        let persist_path = self.persist_dir.join(format!("{run_id}.jsonl"));
        let run = Run::new(RunOptions {
            run_id: run_id.clone(),
            year: YEAR,
            model_id: request.model_id.clone(),
            base_url: request.base_url,
            api_key: request.api_key,
            decode_profile: request.decode_profile,
            mtp_enabled: request.mtp_enabled,
            depth: request.depth,
            enable_thinking,
            answer_verification: verification.to_owned(),
            answer_verification_attempts: verification_attempts,
            cap_recovery: recovery.to_owned(),
            visible_submission_max_tokens: body.visible_submission_max_tokens.unwrap_or(0),
            temperature: body.temperature,
            top_p: body.top_p,
            top_k: body.top_k,
            max_tokens: body.max_tokens,
            problems,
            persist_path,
        })
        .map_err(|message| StartFailure::Api(ApiError::server(message)))?;
        {
            let mut runs = lock(&self.runs);
            if let Some(active) = runs
                .values()
                .find(|run| matches!(run.state(), RunState::Running | RunState::Paused))
            {
                return Err(StartFailure::Conflict(active.run_id.clone()));
            }
            if let Some(parent) = self.persist_dir.parent()
                && let Err(error) = std::fs::create_dir_all(parent)
            {
                return Err(StartFailure::Api(ApiError::server(format!(
                    "cannot create AIME directory {}: {error}",
                    self.persist_dir.display()
                ))));
            }
            if let Err(error) = std::fs::create_dir_all(&self.persist_dir) {
                return Err(StartFailure::Api(ApiError::server(format!(
                    "cannot create AIME directory {}: {error}",
                    self.persist_dir.display()
                ))));
            }
            runs.insert(run_id.clone(), Arc::clone(&run));
        }
        run.emit_started();
        let task = Arc::clone(&run);
        tokio::spawn(async move {
            task.execute().await;
        });
        let started_at = run.started_at;
        Ok(json!({
            "run_id": run_id,
            "total": total,
            "model": run.model_id,
            "year": YEAR,
            "started_at": started_at,
            "state": run.state().as_str(),
            "parent_runtime_release": Value::Null,
        }))
    }

    /// `POST .../{run_id}/pause`.
    pub(crate) async fn pause(&self, run_id: &str) -> Result<Value, ApiError> {
        let run = self.get(run_id).ok_or_else(|| Self::unknown(run_id))?;
        run.pause().await;
        Ok(run.snapshot())
    }

    /// `POST .../{run_id}/resume`.
    pub(crate) async fn resume(&self, run_id: &str) -> Result<Value, ApiError> {
        let run = self.get(run_id).ok_or_else(|| Self::unknown(run_id))?;
        run.resume().await;
        Ok(run.snapshot())
    }

    /// `POST .../{run_id}/skip`.
    pub(crate) async fn skip(&self, run_id: &str) -> Result<Value, ApiError> {
        let run = self.get(run_id).ok_or_else(|| Self::unknown(run_id))?;
        run.skip_current().await;
        Ok(run.snapshot())
    }

    /// `POST .../{run_id}/cancel`.
    pub(crate) async fn cancel(&self, run_id: &str) -> Result<Value, ApiError> {
        let run = self.get(run_id).ok_or_else(|| Self::unknown(run_id))?;
        run.cancel().await;
        Ok(run.snapshot())
    }

    /// `GET .../{run_id}`.
    pub(crate) fn snapshot(&self, run_id: &str) -> Result<Value, ApiError> {
        let run = self.get(run_id).ok_or_else(|| Self::unknown(run_id))?;
        Ok(run.snapshot())
    }

    /// Cancel every running run (server shutdown).
    pub(crate) fn shutdown(&self) {
        let runs: Vec<Arc<Run>> = lock(&self.runs).values().cloned().collect();
        for run in runs {
            if !run.is_terminal() {
                run.cancelled.store(true, Ordering::SeqCst);
                run.bump();
            }
        }
    }
}

impl Default for AimeManager {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AimeManager {
    fn drop(&mut self) {
        let runs: Vec<Arc<Run>> = lock(&self.runs).values().cloned().collect();
        for run in runs {
            if !run.is_terminal() {
                run.cancelled.store(true, Ordering::SeqCst);
                run.bump();
            }
        }
    }
}

// --- Route handlers --------------------------------------------------------

fn unknown_run(run_id: &str) -> Response {
    error_response(&AimeManager::unknown(run_id))
}

/// `POST /v1/mtplx/benchmarks/aime/start`.
pub(crate) async fn start(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let parsed = match StartBody::parse(&body) {
        Ok(parsed) => parsed,
        Err(error) => return error_response(&error),
    };
    let manager = state.aime();
    let status = state.backend.status();
    let request = StartRequest {
        body: parsed,
        model_id: state.model_id.clone(),
        base_url: manager.base_url(),
        api_key: state.gate().config().api_key.clone(),
        decode_profile: Some(crate::diagnostics::profile_name()),
        mtp_enabled: Some(status.mtp_depth.is_some()),
        depth: status
            .mtp_depth
            .map(|depth| i64::try_from(depth).unwrap_or(i64::MAX)),
        enable_thinking_default: state.live_settings().enable_thinking.unwrap_or(true),
    };
    match manager.start(request).await {
        Ok(payload) => Json(payload).into_response(),
        Err(StartFailure::Conflict(active_run_id)) => (
            StatusCode::CONFLICT,
            Json(json!({
                "error": "run_in_progress",
                "active_run_id": active_run_id,
            })),
        )
            .into_response(),
        Err(StartFailure::Api(error)) => error_response(&error),
    }
}

/// `GET /v1/mtplx/benchmarks/aime/active`.
pub(crate) async fn active(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(state.aime().active())
}

/// `GET /v1/mtplx/benchmarks/aime/history`.
pub(crate) async fn history(
    State(state): State<Arc<AppState>>,
    Query(query): Query<BTreeMap<String, String>>,
) -> Response {
    let limit = match query.get("limit") {
        None => 5,
        Some(raw) => match raw.trim().parse::<i64>() {
            Ok(value) => value,
            Err(_) => {
                return error_response(&ApiError::validation(
                    "Input should be a valid integer, unable to parse string as an integer",
                    Some("query.limit".into()),
                ));
            }
        },
    };
    Json(state.aime().history(limit)).into_response()
}

/// `GET /v1/mtplx/benchmarks/aime/{run_id}`.
pub(crate) async fn snapshot(
    State(state): State<Arc<AppState>>,
    UrlPath(run_id): UrlPath<String>,
) -> Response {
    match state.aime().snapshot(&run_id) {
        Ok(payload) => Json(payload).into_response(),
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/mtplx/benchmarks/aime/{run_id}/pause`.
pub(crate) async fn pause(
    State(state): State<Arc<AppState>>,
    UrlPath(run_id): UrlPath<String>,
) -> Response {
    match state.aime().pause(&run_id).await {
        Ok(payload) => Json(payload).into_response(),
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/mtplx/benchmarks/aime/{run_id}/resume`.
pub(crate) async fn resume(
    State(state): State<Arc<AppState>>,
    UrlPath(run_id): UrlPath<String>,
) -> Response {
    match state.aime().resume(&run_id).await {
        Ok(payload) => Json(payload).into_response(),
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/mtplx/benchmarks/aime/{run_id}/skip`.
pub(crate) async fn skip(
    State(state): State<Arc<AppState>>,
    UrlPath(run_id): UrlPath<String>,
) -> Response {
    match state.aime().skip(&run_id).await {
        Ok(payload) => Json(payload).into_response(),
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/mtplx/benchmarks/aime/{run_id}/cancel`.
pub(crate) async fn cancel(
    State(state): State<Arc<AppState>>,
    UrlPath(run_id): UrlPath<String>,
) -> Response {
    match state.aime().cancel(&run_id).await {
        Ok(payload) => Json(payload).into_response(),
        Err(error) => error_response(&error),
    }
}

fn terminal_event(event: &Value) -> bool {
    matches!(
        event.get("event").and_then(Value::as_str),
        Some("run_done" | "run_cancelled" | "error")
    )
}

async fn send_frame(frames: &mpsc::Sender<Result<String, Infallible>>, event: &Value) -> bool {
    let name = event
        .get("event")
        .and_then(Value::as_str)
        .unwrap_or("message");
    let frame = format!("event: {name}\ndata: {event}\n\n");
    frames.send(Ok(frame)).await.is_ok()
}

/// `GET /v1/mtplx/benchmarks/aime/{run_id}/stream`.
pub(crate) async fn stream(
    State(state): State<Arc<AppState>>,
    UrlPath(run_id): UrlPath<String>,
) -> Response {
    let Some(run) = state.aime().get(&run_id) else {
        return unknown_run(&run_id);
    };
    let (subscriber, receiver, replay) = run.subscribe();
    let (frames, outgoing) = mpsc::channel::<Result<String, Infallible>>(64);
    let streamed = Arc::clone(&run);
    tokio::spawn(async move {
        let mut saw_terminal = false;
        for event in replay {
            if !send_frame(&frames, &event).await {
                streamed.unsubscribe(subscriber);
                return;
            }
            if terminal_event(&event) {
                saw_terminal = true;
            }
        }
        if !saw_terminal {
            let mut receiver = receiver;
            loop {
                tokio::select! {
                    maybe = receiver.recv() => {
                        let Some(event) = maybe else { break };
                        if !send_frame(&frames, &event).await {
                            break;
                        }
                        if terminal_event(&event) {
                            break;
                        }
                    }
                    () = tokio::time::sleep(KEEP_ALIVE) => {
                        if frames.send(Ok(": keep-alive\n\n".to_owned())).await.is_err() {
                            break;
                        }
                    }
                }
            }
        }
        streamed.unsubscribe(subscriber);
    });
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache, no-transform")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(ReceiverStream::new(outgoing)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    // Keep the header explicit even if the builder's header was rejected.
    if let Ok(value) = HeaderValue::from_str("no-transform") {
        response
            .headers_mut()
            .entry(header::CACHE_CONTROL)
            .or_insert(value);
    }
    response
}

#[cfg(test)]
mod tests {
    // Filled in below: extraction, validation and the state machine against a
    // local SSE chat server.
    use std::path::Path;

    use super::*;

    #[test]
    fn dataset_has_thirty_problems() {
        let problems = dataset().expect("the built-in dataset loads");
        assert_eq!(problems.len(), 30);
        assert_eq!(problems[0].year, 2026);
        assert!(problems.iter().all(|problem| problem.year == 2026));
    }

    #[test]
    fn markers_extract_like_python() {
        assert_eq!(
            final_visible_answer("work\ncandidate_answer=42\n\\boxed{42}"),
            Some((42, "answer_boxed"))
        );
        assert_eq!(
            final_visible_answer("final answer is 7"),
            Some((7, "answer_declared_final"))
        );
        assert_eq!(
            stream_commit("candidate_answer=42\n"),
            Some((42, "candidate_answer"))
        );
        assert_eq!(stream_commit("candidate_answer=42"), None);
        // A trailing space is not a stable boundary in Python either.
        assert_eq!(stream_commit("candidate_answer=42 "), None);
        assert_eq!(
            stream_commit("candidate_answer=42."),
            Some((42, "candidate_answer"))
        );
        assert_eq!(stream_commit("\\boxed{42}"), Some((42, "boxed")));
        assert_eq!(grade(Some(42), 42), "correct");
        assert_eq!(grade(Some(41), 42), "wrong");
        assert_eq!(grade(None, 42), "abstain");
    }

    #[test]
    fn run_id_and_iso_stamps_follow_python() {
        let run_id = new_run_id();
        assert!(run_id.starts_with("aime-2026-"), "{run_id}");
        let stamp = &run_id["aime-2026-".len().."aime-2026-".len() + 16];
        assert!(stamp.ends_with('Z'), "{stamp}");
        assert_eq!(iso_unix(0.0), "1970-01-01T00:00:00Z");
        assert_eq!(iso_unix(0.5), "1970-01-01T00:00:00.500000Z");
        assert_eq!(iso_unix(1_798_551_256.0), "2026-12-29T13:34:16Z");
    }

    #[test]
    fn start_body_validation_matches_python() {
        assert!(
            StartBody::parse(b"")
                .expect("empty body")
                .validate()
                .is_ok()
        );
        assert!(
            StartBody::parse(b"null")
                .expect("null body")
                .validate()
                .is_ok()
        );
        assert!(
            StartBody::parse(b"{}")
                .expect("empty object")
                .validate()
                .is_ok()
        );
        let bad_year = StartBody::parse(b"{\"year\": 2025}").expect("parse");
        assert_eq!(
            bad_year.validate().unwrap_err().message,
            "only AIME 2026 is shipped (got year=2025)"
        );
        let bad_limit = StartBody::parse(b"{\"question_limit\": 0}").expect("parse");
        assert_eq!(
            bad_limit.validate().unwrap_err().message,
            "question_limit must be between 1 and 30"
        );
        let bad_type = StartBody::parse(b"{\"year\": \"soon\"}").unwrap_err();
        assert_eq!(bad_type.status, 422);
        assert_eq!(bad_type.param.as_deref(), Some("body.year"));
        let non_object = StartBody::parse(b"[]").unwrap_err();
        assert_eq!(non_object.status, 422);
        let body = StartBody::parse(
            b"{\"year\": 2026, \"temperature\": 0.2, \"top_k\": \"20\", \"enable_thinking\": false, \"extra\": 1, \"question_limit\": 2}",
        )
        .expect("parse");
        assert_eq!(body.temperature, Some(0.2));
        assert_eq!(body.top_k, Some(20));
        assert_eq!(body.enable_thinking, Some(false));
        assert_eq!(body.question_limit, Some(2));
    }

    #[test]
    fn isolation_and_policy_modes_are_refused_truthfully() {
        assert!(isolation_requested(Some("per_question"), &|_| None));
        assert!(!isolation_requested(Some("off"), &|_| None));
        assert!(isolation_requested(None, &|key| {
            (key == "MTPLX_AIME_PROCESS_ISOLATION").then(|| "1".to_owned())
        }));
        assert_eq!(
            normalize_answer_verification(Some("off")).expect("off"),
            "off"
        );
        assert_eq!(
            normalize_answer_verification(Some("majority")).expect("alias"),
            "fast_majority"
        );
        assert!(normalize_answer_verification(Some("bogus")).is_err());
        assert_eq!(
            normalize_cap_recovery(Some("fresh")).expect("alias"),
            "fresh_finalizer"
        );
        assert!(normalize_cap_recovery(Some("bogus")).is_err());
    }

    // --- State-machine tests against a local mock SSE chat server --------

    struct MockState {
        answers: Vec<i64>,
        slow: bool,
        started: tokio::sync::Notify,
        cancels: AtomicU64,
    }

    async fn mock_chat(State(state): State<Arc<MockState>>, Json(body): Json<Value>) -> Response {
        let meta = body.get("metadata").cloned().unwrap_or(Value::Null);
        let idx = meta
            .get("question_idx")
            .and_then(Value::as_u64)
            .unwrap_or(1) as usize;
        let attempt = meta.get("attempt").and_then(Value::as_u64).unwrap_or(1);
        let expected = state
            .answers
            .get(idx.saturating_sub(1))
            .copied()
            .unwrap_or(0);
        let hang = state.slow && idx == 1 && attempt == 1;
        let (tx, rx) = mpsc::channel::<Result<String, Infallible>>(16);
        let shared = Arc::clone(&state);
        tokio::spawn(async move {
            let reasoning = format!(
                "data: {}\n\n",
                json!({"choices": [{"delta": {"reasoning_content": "working "}}]})
            );
            let _ = tx.send(Ok(reasoning)).await;
            if hang {
                shared.started.notify_one();
                tokio::time::sleep(Duration::from_secs(60)).await;
                return;
            }
            let content = format!("candidate_answer={expected}\n");
            let _ = tx
                .send(Ok(format!(
                    "data: {}\n\n",
                    json!({"choices": [{"delta": {"content": content}}]})
                )))
                .await;
            let _ = tx
                .send(Ok(format!(
                    "data: {}\n\n",
                    json!({
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                        }
                    })
                )))
                .await;
            let _ = tx.send(Ok("data: [DONE]\n\n".to_owned())).await;
        });
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Body::from_stream(ReceiverStream::new(rx)))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
    }

    async fn mock_cancel(
        State(state): State<Arc<MockState>>,
        UrlPath(request_id): UrlPath<String>,
    ) -> Json<Value> {
        state.cancels.fetch_add(1, Ordering::SeqCst);
        Json(json!({
            "ok": true,
            "request_id": request_id,
            "cancelled": true,
            "active_requests": 0,
        }))
    }

    async fn start_mock(slow: bool) -> (String, Arc<MockState>) {
        let problems = dataset().expect("the dataset loads");
        let state = Arc::new(MockState {
            answers: problems.iter().map(|problem| problem.answer).collect(),
            slow,
            started: tokio::sync::Notify::new(),
            cancels: AtomicU64::new(0),
        });
        let app = axum::Router::new()
            .route("/v1/chat/completions", axum::routing::post(mock_chat))
            .route(
                "/v1/mtplx/cancel/{request_id}",
                axum::routing::post(mock_cancel),
            )
            .with_state(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a mock port");
        let base = format!("http://{}", listener.local_addr().expect("an address"));
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (base, state)
    }

    fn start_request(manager: &AimeManager, body: &Value) -> StartRequest {
        let bytes = serde_json::to_vec(body).expect("body serializes");
        let parsed = StartBody::parse(&bytes).expect("the start body parses");
        StartRequest {
            body: parsed,
            model_id: "test-model".to_owned(),
            base_url: manager.base_url(),
            api_key: None,
            decode_profile: Some("turbo".to_owned()),
            mtp_enabled: Some(true),
            depth: Some(2),
            enable_thinking_default: true,
        }
    }

    async fn start_run(manager: &Arc<AimeManager>, body: Value) -> Result<Value, StartFailure> {
        manager.start(start_request(manager, &body)).await
    }

    async fn wait_terminal(manager: &Arc<AimeManager>, run_id: &str) -> Value {
        for _ in 0..400 {
            let snapshot = manager.snapshot(run_id).expect("the run exists");
            if matches!(
                snapshot["state"].as_str(),
                Some("done" | "cancelled" | "error")
            ) {
                return snapshot;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the run did not reach a terminal state");
    }

    async fn wait_state(manager: &Arc<AimeManager>, run_id: &str, state: &str) -> Value {
        for _ in 0..400 {
            let snapshot = manager.snapshot(run_id).expect("the run exists");
            if snapshot["state"].as_str() == Some(state) {
                return snapshot;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the run did not reach state {state}");
    }

    fn read_rows(directory: &Path, run_id: &str) -> Vec<Value> {
        let path = directory.join(format!("{run_id}.jsonl"));
        let text = std::fs::read_to_string(&path).expect("the run's JSONL");
        text.lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str::<Value>(line).expect("a JSONL row"))
            .collect()
    }

    fn event_names(run: &Run) -> Vec<String> {
        lock(&run.events)
            .ring
            .iter()
            .filter_map(|event| event.get("event").and_then(Value::as_str))
            .map(str::to_owned)
            .collect()
    }

    #[tokio::test]
    async fn sse_frames_match_pythons_named_event_wire_shape() {
        let (frames, mut outgoing) = mpsc::channel::<Result<String, Infallible>>(4);
        let event = json!({"event": "run_done", "run_id": "aime-x", "score": 1});
        assert!(send_frame(&frames, &event).await);
        let frame = outgoing.recv().await.expect("a frame").expect("an ok frame");
        assert_eq!(
            frame,
            "event: run_done\ndata: {\"event\":\"run_done\",\"run_id\":\"aime-x\",\"score\":1}\n\n"
        );
        assert!(terminal_event(&event));
        assert!(terminal_event(&json!({"event": "run_cancelled"})));
        assert!(terminal_event(&json!({"event": "error"})));
        assert!(!terminal_event(&json!({"event": "answer_delta"})));
        assert_eq!(
            terminal_event(&json!({"event": "run_paused"})),
            false
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aime_run_completes_grades_persists_and_history_reads_it() {
        let (base, mock) = start_mock(false).await;
        let directory = tempfile::tempdir().expect("a temp dir");
        let manager = Arc::new(AimeManager::with_persist_dir(
            directory.path().to_path_buf(),
        ));
        manager.set_base_url(base);

        let started = start_run(&manager, json!({"question_limit": 2}))
            .await
            .expect("the run starts");
        assert_eq!(started["total"], 2);
        assert_eq!(started["year"], 2026);
        assert_eq!(started["model"], "test-model");
        assert_eq!(started["state"], "running");
        assert_eq!(started["parent_runtime_release"], Value::Null);
        let run_id = started["run_id"].as_str().expect("a run id").to_owned();
        let snapshot = wait_terminal(&manager, &run_id).await;
        assert_eq!(snapshot["state"], "done");
        assert_eq!(snapshot["score"], 2);
        assert_eq!(snapshot["total"], 2);
        assert_eq!(snapshot["accuracy"], 1.0);
        assert_eq!(snapshot["current_idx"], 0);
        assert_eq!(snapshot["current_attempt"], 0);
        assert_eq!(snapshot["current_request_id"], Value::Null);
        assert_eq!(snapshot["per_question"][0]["status"], "correct");
        assert_eq!(snapshot["per_question"][0]["attempts"], 1);
        assert_eq!(snapshot["per_question"][1]["status"], "correct");
        assert_eq!(snapshot["rescue_policy"]["active"], false);
        assert!(snapshot["prompts"]["system"].as_str().is_some());
        assert!(
            mock.cancels.load(Ordering::SeqCst) >= 2,
            "early commits cancel"
        );

        let rows = read_rows(directory.path(), &run_id);
        assert_eq!(rows.len(), 3, "two rows and a summary");
        assert_eq!(rows[0]["run_id"], run_id.as_str());
        assert_eq!(rows[0]["model"], "test-model");
        assert_eq!(rows[0]["status"], "correct");
        assert_eq!(rows[0]["extracted"], mock.answers[0]);
        assert_eq!(rows[0]["commit_source"], "visible_stream_candidate_answer");
        assert_eq!(rows[0]["idx"], 1);
        assert!(rows[0]["reasoning_token_count"].as_i64().unwrap_or(0) > 0);
        assert!(rows[0]["answer_token_count"].as_i64().unwrap_or(0) > 0);
        assert_eq!(rows[1]["idx"], 2);
        assert_eq!(rows[1]["status"], "correct");
        assert_eq!(rows[2]["summary"]["run_id"], run_id.as_str());
        assert_eq!(rows[2]["summary"]["state"], "done");
        assert_eq!(rows[2]["summary"]["score"], 2);
        assert_eq!(rows[2]["summary"]["total"], 2);
        assert_eq!(rows[2]["summary"]["accuracy"], 1.0);

        let history = manager.history(5);
        assert_eq!(history["runs"][0]["run_id"], run_id.as_str());
        assert_eq!(history["runs"][0]["state"], "done");
        assert_eq!(history["runs"][0]["score"], 2);
        assert!(
            history["runs"][0]["path"]
                .as_str()
                .is_some_and(|path| path.ends_with(&format!("{run_id}.jsonl")))
        );
        assert_eq!(manager.active()["active_run_id"], Value::Null);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aime_pause_resume_retries_without_persisting_the_paused_attempt() {
        let (base, mock) = start_mock(true).await;
        let directory = tempfile::tempdir().expect("a temp dir");
        let manager = Arc::new(AimeManager::with_persist_dir(
            directory.path().to_path_buf(),
        ));
        manager.set_base_url(base);
        let started = start_run(&manager, json!({"question_limit": 2}))
            .await
            .expect("the run starts");
        let run_id = started["run_id"].as_str().expect("a run id").to_owned();
        mock.started.notified().await;

        let paused = manager.pause(&run_id).await.expect("pause answers");
        assert_eq!(paused["paused"], true);
        let snapshot = wait_state(&manager, &run_id, "paused").await;
        assert_eq!(snapshot["current_idx"], 1);
        assert_eq!(snapshot["per_question"][0]["attempts"], 1);
        assert_eq!(snapshot["per_question"][0]["status"], Value::Null);
        // A paused attempt leaves no row behind.
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(
            !directory.path().join(format!("{run_id}.jsonl")).exists(),
            "a paused question must not write a row"
        );

        let resumed = manager.resume(&run_id).await.expect("resume answers");
        assert_eq!(resumed["state"], "running");
        let snapshot = wait_terminal(&manager, &run_id).await;
        assert_eq!(snapshot["state"], "done");
        assert_eq!(snapshot["per_question"][0]["attempts"], 2);
        assert_eq!(snapshot["per_question"][0]["status"], "correct");
        assert_eq!(snapshot["per_question"][1]["status"], "correct");
        assert_eq!(snapshot["score"], 2);

        let rows = read_rows(directory.path(), &run_id);
        assert_eq!(rows.len(), 3, "only the completed attempts persist");
        assert_eq!(rows[0]["attempt"], 2);
        assert_eq!(rows[0]["status"], "correct");
        let events = event_names(&manager.get(&run_id).expect("the retained run"));
        assert!(
            events.iter().any(|event| event == "run_paused"),
            "{events:?}"
        );
        assert!(
            events.iter().any(|event| event == "run_resumed"),
            "{events:?}"
        );
        let paused_at = events
            .iter()
            .position(|event| event == "run_paused")
            .expect("a paused event");
        let resumed_at = events
            .iter()
            .position(|event| event == "run_resumed")
            .expect("a resumed event");
        assert!(paused_at < resumed_at, "{events:?}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aime_skip_marks_the_question_abstain_and_continues() {
        let (base, mock) = start_mock(true).await;
        let directory = tempfile::tempdir().expect("a temp dir");
        let manager = Arc::new(AimeManager::with_persist_dir(
            directory.path().to_path_buf(),
        ));
        manager.set_base_url(base);
        let started = start_run(&manager, json!({"question_limit": 2}))
            .await
            .expect("the run starts");
        let run_id = started["run_id"].as_str().expect("a run id").to_owned();
        mock.started.notified().await;

        let _ = manager.skip(&run_id).await.expect("skip answers");
        let snapshot = wait_terminal(&manager, &run_id).await;
        assert_eq!(snapshot["state"], "done");
        assert_eq!(snapshot["score"], 1);
        assert_eq!(snapshot["total"], 2);
        assert_eq!(snapshot["per_question"][0]["status"], "abstain");
        assert_eq!(snapshot["per_question"][0]["extracted"], Value::Null);
        assert_eq!(snapshot["per_question"][1]["status"], "correct");

        let rows = read_rows(directory.path(), &run_id);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0]["status"], "abstain");
        assert_eq!(rows[0]["extracted"], Value::Null);
        assert_eq!(rows[0]["commit_source"], "user_skip");
        assert_eq!(rows[0]["error"], "skipped_by_user");
        assert_eq!(rows[1]["status"], "correct");
        assert_eq!(rows[2]["summary"]["score"], 1);
        assert_eq!(rows[2]["summary"]["state"], "done");
        let events = event_names(&manager.get(&run_id).expect("the retained run"));
        assert!(
            events.iter().any(|event| event == "question_done"),
            "{events:?}"
        );
        assert!(
            events
                .iter()
                .filter(|event| *event == "question_started")
                .count()
                == 2,
            "{events:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aime_cancel_stops_the_run_and_persists_a_cancelled_row() {
        let (base, mock) = start_mock(true).await;
        let directory = tempfile::tempdir().expect("a temp dir");
        let manager = Arc::new(AimeManager::with_persist_dir(
            directory.path().to_path_buf(),
        ));
        manager.set_base_url(base);
        let started = start_run(&manager, json!({"question_limit": 2}))
            .await
            .expect("the run starts");
        let run_id = started["run_id"].as_str().expect("a run id").to_owned();
        mock.started.notified().await;

        let _ = manager.cancel(&run_id).await.expect("cancel answers");
        let snapshot = wait_terminal(&manager, &run_id).await;
        assert_eq!(snapshot["state"], "cancelled");
        assert_eq!(snapshot["current_idx"], 0);
        assert_eq!(snapshot["score"], 0);
        assert_eq!(snapshot["per_question"][0]["status"], Value::Null);
        assert_eq!(snapshot["per_question"][1]["status"], Value::Null);

        let rows = read_rows(directory.path(), &run_id);
        assert_eq!(rows.len(), 2, "the cancelled row and the summary");
        assert_eq!(rows[0]["status"], Value::Null);
        assert_eq!(rows[0]["error"], "cancelled");
        assert_eq!(rows[1]["summary"]["state"], "cancelled");
        assert_eq!(rows[1]["summary"]["score"], 0);
        let run = manager.get(&run_id).expect("the retained run");
        let events = event_names(&run);
        assert!(
            events.iter().any(|event| event == "run_cancelled"),
            "{events:?}"
        );
        assert!(events.iter().all(|event| event != "run_done"), "{events:?}");
        assert_eq!(manager.active()["active_run_id"], Value::Null);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aime_second_start_conflicts_while_a_run_is_active() {
        let (base, mock) = start_mock(true).await;
        let directory = tempfile::tempdir().expect("a temp dir");
        let manager = Arc::new(AimeManager::with_persist_dir(
            directory.path().to_path_buf(),
        ));
        manager.set_base_url(base);
        let started = start_run(&manager, json!({"question_limit": 1}))
            .await
            .expect("the first run starts");
        let run_id = started["run_id"].as_str().expect("a run id").to_owned();
        mock.started.notified().await;
        match start_run(&manager, json!({"question_limit": 1})).await {
            Err(StartFailure::Conflict(active)) => assert_eq!(active, run_id),
            other => panic!("expected a conflict, got {other:?}"),
        }
        let _ = manager.cancel(&run_id).await.expect("cancel answers");
        let snapshot = wait_terminal(&manager, &run_id).await;
        assert_eq!(snapshot["state"], "cancelled");

        // The finished run is retained for replay but is no longer active.
        let next = start_run(&manager, json!({"question_limit": 1}))
            .await
            .expect("a new run starts after the old one ends");
        let next_id = next["run_id"].as_str().expect("a run id").to_owned();
        assert_ne!(next_id, run_id);
        let _ = manager.cancel(&next_id).await.expect("cancel answers");
        let _ = wait_terminal(&manager, &next_id).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn aime_start_refuses_isolation_unsupported_policies_and_bad_limits() {
        let (base, _mock) = start_mock(false).await;
        let directory = tempfile::tempdir().expect("a temp dir");
        let manager = Arc::new(AimeManager::with_persist_dir(
            directory.path().to_path_buf(),
        ));
        manager.set_base_url(base);
        let error_of = |result: Result<Value, StartFailure>| match result {
            Err(StartFailure::Api(error)) => error,
            other => panic!("expected an API error, got {other:?}"),
        };
        let isolation = error_of(
            start_run(
                &manager,
                json!({"question_process_isolation": "per_question"}),
            )
            .await,
        );
        assert_eq!(isolation.status, 400);
        assert!(
            isolation
                .message
                .contains("process isolation is not implemented"),
            "{}",
            isolation.message
        );
        let verification =
            error_of(start_run(&manager, json!({"answer_verification": "majority"})).await);
        assert_eq!(verification.status, 400);
        assert!(verification.message.contains("answer verification mode"));
        let recovery = error_of(start_run(&manager, json!({"cap_recovery": "fresh"})).await);
        assert_eq!(recovery.status, 400);
        assert!(recovery.message.contains("cap recovery mode"));
        let year = error_of(start_run(&manager, json!({"year": 2025})).await);
        assert_eq!(year.message, "only AIME 2026 is shipped (got year=2025)");
        let limit = error_of(start_run(&manager, json!({"question_limit": 31})).await);
        assert_eq!(limit.message, "question_limit must be between 1 and 30");
        assert_eq!(manager.active()["active_run_id"], Value::Null);
        assert_eq!(manager.history(5)["runs"], json!([]));

        let missing = manager.snapshot("missing-run").unwrap_err();
        assert_eq!(missing.status, 404);
        assert!(missing.message.contains("unknown run_id missing-run"));
    }
}
