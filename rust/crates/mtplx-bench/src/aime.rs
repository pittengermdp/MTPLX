//! The AIME grading of `validators/aime.py` (`extract_boxed`, `grade`) and
//! the answer markers the runner reads from a model's visible answer
//! (`runners/aime.py`: `candidate_answer: N`, `\boxed{N}`, and when a
//! streamed answer is complete enough to commit).

use std::sync::LazyLock;

use regex::Regex;

use crate::pytext;

/// `_BOXED_RE` and `_BOXED_SUBMISSION_RE`: `\boxed{N}`, LaTeX thin spaces
/// and blanks allowed around one to four digits.
static BOXED: LazyLock<Regex> =
    LazyLock::new(|| pytext::regex(r"(?i)\\boxed\s*\{\s*\\?,?\s*(-?\d{1,4})\s*\\?,?\s*\}"));

/// `_FALLBACK_RE`: `final answer is N`, `answer: N` and the like.
static FALLBACK: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)(?:final\s+answer\s+is|the\s+answer\s+is|answer\s+is|answer\s*[:=])\s*\$?\s*(-?\d{1,4})",
    )
});

/// `_CANDIDATE_ANSWER_RE`: the `candidate_answer: N` line the solver prompt asks for.
static CANDIDATE: LazyLock<Regex> =
    LazyLock::new(|| pytext::regex(r"(?i)\bcandidate_answer\b\s*[:=]\s*(-?\d{1,4})\b"));

/// `_STREAM_STABLE_ANSWER_BOUNDARY_RE`, anchored as `re.match` anchors it.
static STABLE_BOUNDARY: LazyLock<Regex> =
    LazyLock::new(|| pytext::regex(r"(?i)^\s*(?:[$}]|[.,;:)\]\n\r]|</think>|\\boxed\b)"));

/// `_STREAM_STABLE_ANSWER_TRAILING_CHARS`.
const STABLE_TRAILING: &str = ".$},;:)]\n\r";

/// `_FALLBACK_TAIL_CHARS`: the fallback reads only this many characters at
/// the end of the text.
pub const FALLBACK_TAIL_CHARS: usize = 400;

/// `GradeStatus`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradeStatus {
    Correct,
    Wrong,
    Abstain,
}

impl GradeStatus {
    /// The status as the rows and the summary write it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Correct => "correct",
            Self::Wrong => "wrong",
            Self::Abstain => "abstain",
        }
    }
}

/// `grade(extracted, expected)`: abstain without an answer, correct when
/// equal, wrong otherwise (out-of-range answers included).
#[must_use]
pub fn grade(extracted: Option<i64>, expected: i64) -> GradeStatus {
    match extracted {
        None => GradeStatus::Abstain,
        Some(answer) if answer == expected => GradeStatus::Correct,
        Some(_) => GradeStatus::Wrong,
    }
}

/// The last `max_chars` characters of `text`, `text[-max_chars:]`.
fn tail(text: &str, max_chars: usize) -> &str {
    match max_chars.checked_sub(1) {
        None => "",
        Some(skip) => text
            .char_indices()
            .rev()
            .nth(skip)
            .map_or(text, |(start, _)| &text[start..]),
    }
}

/// The first group of the last match of `pattern` in `text`.
fn last_group<'t>(pattern: &Regex, text: &'t str) -> Option<&'t str> {
    pattern
        .captures_iter(text)
        .last()
        .and_then(|captures| captures.get(1))
        .map(|group| group.as_str())
}

/// `extract_boxed(text)`: the last `\boxed{N}`, else the last
/// `answer is N`-style phrase in the final 400 characters, else `None`.
/// Not clamped to AIME's 0..=999: `grade` marks those wrong.
#[must_use]
pub fn extract_boxed(text: &str) -> Option<i64> {
    if text.is_empty() {
        return None;
    }
    if let Some(answer) = last_group(&BOXED, text).and_then(pytext::parse_int) {
        return Some(answer);
    }
    last_group(&FALLBACK, tail(text, FALLBACK_TAIL_CHARS)).and_then(pytext::parse_int)
}

/// `_has_stable_stream_answer_boundary(text, end)`: whether what follows an
/// answer ending at byte `end` shows the answer is complete (a closing
/// character, the end of the thinking, or a following `\boxed`).
#[must_use]
pub fn has_stable_boundary(text: &str, end: usize) -> bool {
    if end == 0 || end > text.len() {
        return false;
    }
    if text[..end]
        .chars()
        .next_back()
        .is_some_and(|last| STABLE_TRAILING.contains(last))
    {
        return true;
    }
    STABLE_BOUNDARY.is_match(&text[end..])
}

/// The value of the last match of `pattern` (only those followed by a stable
/// boundary when `stable`), as the `extract_*` markers read it: a last match
/// that is not an integer gives `None`, not the one before.
fn last_marker(pattern: &Regex, text: &str, stable: bool) -> Option<i64> {
    if text.is_empty() {
        return None;
    }
    let last = pattern
        .captures_iter(text)
        .filter(|captures| {
            !stable
                || captures
                    .get(0)
                    .is_some_and(|m| has_stable_boundary(text, m.end()))
        })
        .last()?;
    pytext::parse_int(last.get(1)?.as_str())
}

/// `extract_candidate_answer(text, require_stable_boundary=stable)`.
#[must_use]
pub fn extract_candidate_answer(text: &str, stable: bool) -> Option<i64> {
    last_marker(&CANDIDATE, text, stable)
}

/// `extract_boxed_submission(text, require_stable_boundary=stable)`: a
/// visible `\boxed{N}` only, no prose fallback.
#[must_use]
pub fn extract_boxed_submission(text: &str, stable: bool) -> Option<i64> {
    last_marker(&BOXED, text, stable)
}

/// `_extract_stream_commit(text)`: the answer a streamed visible answer
/// commits to, and which marker gave it (`candidate_answer` or `boxed`).
#[must_use]
pub fn stream_commit(text: &str) -> Option<(i64, &'static str)> {
    if let Some(answer) = extract_candidate_answer(text, true) {
        return Some((answer, "candidate_answer"));
    }
    extract_boxed_submission(text, true).map(|answer| (answer, "boxed"))
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::{
        FALLBACK_TAIL_CHARS, GradeStatus, extract_boxed, extract_boxed_submission,
        extract_candidate_answer, grade, stream_commit,
    };

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/aime_grade.json"))
            .expect("aime_grade fixture is JSON")
    }

    fn answer(value: &Value) -> Option<i64> {
        value.as_i64()
    }

    #[test]
    fn every_recorded_extraction_matches_python() {
        let fixture = fixture();
        assert_eq!(fixture["fallback_tail_chars"], FALLBACK_TAIL_CHARS);
        let cases = fixture["cases"].as_array().expect("cases");
        assert!(!cases.is_empty());
        for case in cases {
            let text = case["text"].as_str().expect("text");
            assert_eq!(
                extract_boxed(text),
                answer(&case["extract_boxed"]),
                "extract_boxed {text:?}"
            );
            assert_eq!(
                extract_candidate_answer(text, false),
                answer(&case["candidate"]),
                "candidate {text:?}"
            );
            assert_eq!(
                extract_candidate_answer(text, true),
                answer(&case["candidate_stable"]),
                "candidate_stable {text:?}"
            );
            assert_eq!(
                extract_boxed_submission(text, false),
                answer(&case["boxed_submission"]),
                "boxed_submission {text:?}"
            );
            assert_eq!(
                extract_boxed_submission(text, true),
                answer(&case["boxed_submission_stable"]),
                "boxed_submission_stable {text:?}"
            );
            let commit =
                stream_commit(text).map(|(value, source)| serde_json::json!([value, source]));
            assert_eq!(
                commit.unwrap_or(Value::Null),
                case["stream_commit"],
                "stream_commit {text:?}"
            );
        }
    }

    #[test]
    fn every_recorded_grade_matches_python() {
        let fixture = fixture();
        let grades = fixture["grades"].as_array().expect("grades");
        assert!(!grades.is_empty());
        for case in grades {
            let status = grade(
                answer(&case["extracted"]),
                case["expected"].as_i64().unwrap(),
            );
            assert_eq!(status.as_str(), case["status"], "grade {case}");
        }
        assert_eq!(grade(None, 0), GradeStatus::Abstain);
    }
}
