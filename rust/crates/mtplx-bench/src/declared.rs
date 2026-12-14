//! The AIME runner's declared-answer heuristics (`runners/aime.py`:
//! `extract_declared_answer` with its four declaration patterns and its
//! seven count/divisor/set fallbacks, `_safe_integer_arithmetic`, and
//! `_extract_final_visible_answer`). Every position this module reports is
//! a character index, the way Python's `str` and `re` count, not a byte
//! offset.

use std::sync::LazyLock;

use regex::{Captures, Regex};

use crate::{aime, pytext};

/// `_DECLARED_ANSWER_RE`: `final answer is N`, `answer: N` and the like,
/// with an optional opening `\boxed{`.
static DECLARED_ANSWER: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)(?:\bfinal\s+answer\b\s*(?:is|=|:)\s*|\b(?:the\s+)?answer\b\s*(?:is|=|:)\s*)(?:\\boxed\s*\{\s*)?(-?\d{1,4})\b",
    )
});

/// `_VARIABLE_SUM_ANSWER_RE`: `m + n = a + b = N`.
static VARIABLE_SUM_ANSWER: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)\b(?:m\s*\+\s*n|p\s*\+\s*q)\s*=\s*\$?\s*(?:-?\d{1,4}\s*\+\s*)+-?\d{1,4}\s*=\s*(-?\d{1,4})\b",
    )
});

/// `_TOTAL_COUNT_ARITHMETIC_ANSWER_RE`: a line stating
/// `total count = a + b = N`.
static TOTAL_COUNT_ARITHMETIC_ANSWER: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?im)^\s*(?:the\s+)?total\s+count\s*(?:is|=|:)\s*\$?\s*(?:-?\d{1,4}\s*\+\s*)+-?\d{1,4}\s*=\s*(-?\d{1,4})\s*(?:\$|\.)",
    )
});

/// `_TOTAL_NUMBER_ANSWER_RE`: a line stating `total number of ... is N`.
static TOTAL_NUMBER_ANSWER: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?im)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?(?:final\s+)?total\s+number\s+of\s+[^.\n]{1,120}?\s+(?:is|=|:)\s*\$?\s*(-?\d{1,4})\s*(?:\$|\.)\s*$",
    )
});

/// `_TOTAL_DESIRED_ARITHMETIC_ANSWER_RE`: `total good = 98 - 28 = 70` and
/// the like.
static TOTAL_DESIRED_ARITHMETIC_ANSWER: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?im)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?total\s+(?:good|valid|desired|wanted|acceptable|possible)(?:\s+(?:values|integers|numbers|cases|choices|solutions))?\s*(?:is|=|:)\s*\$?\s*(?P<expr>-?\d{1,4}(?:\s*[+-]\s*-?\d{1,4})+)\s*=\s*(?P<result>-?\d{1,4})\s*(?:\$|\.)\s*$",
    )
});

/// `_DIVISOR_COUNT_SCALAR_RE`: `number of (positive) divisors of X is N`.
static DIVISOR_COUNT_SCALAR: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?im)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?number\s+of\s+(?:positive\s+)?divisors(?:\s+of\s+[^.\n]{1,140})?\s*(?:is|=|:)\s*\$?\s*(?P<result>-?\d{1,4})\s*\$?\.?\s*$",
    )
});

/// `_DIVISOR_COUNT_EXPRESSION_RE`: a divisor count given as an expression,
/// `number of divisors of P (3+1)(2+1) = 12`.
static DIVISOR_COUNT_EXPRESSION: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?im)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?number\s+of\s+(?:positive\s+)?divisors(?:\s+of\s+[^.\n]{1,140})?\s+\$?[^.\n]{1,160}=\s*(?P<result>-?\d{1,4})\s*\$?\.?\s*$",
    )
});

/// `_DIVISOR_FINAL_CONTEXT_RE`: wording that proves a divisor count is the
/// final answer.
static DIVISOR_FINAL_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)(?:\bproduct\s+of\s+all\s+possible\s+positive\s+values\b|\bproduct\s+[A-Z]\s*=|\bproduct\s*=|\ball\s+possible\s+positive\s+values\b|\bpositive\s+values\s+of\s+x\b)",
    )
});

/// `_SET_SIZE_ANSWER_RE`: `size of this set is N`.
static SET_SIZE_ANSWER: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?im)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?size\s+of\s+(?:this|the)\s+set\s*(?:is|=|:)\s*\$?\s*(-?\d{1,4})\s*(?:\$|\.)\s*$",
    )
});

/// `_SET_CARDINALITY_CONTEXT_RE`: wording that the set holds the values,
/// integers or numbers being counted.
static SET_CARDINALITY_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)\b(?:set\s+of\s+(?:values|integers|numbers)|valid\s+(?:values|integers|numbers)|possible\s+(?:values|integers|numbers)|such\s+(?:values|integers|numbers))\b",
    )
});

/// `_COUNT_SUMMARY_HEADER_RE`: `counts are:`, `total count is sum over k.`.
static COUNT_SUMMARY_HEADER: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?(?:final\s+)?(?:(?:counts?|cases?|contributions?)\s+(?:are|is)\s*:|total\s+count\s+is\s+sum\s+over\b[^.\n]{0,160}\.?)\s*$",
    )
});

/// `_COUNT_SUMMARY_ITEM_RE`: one itemized count, `Case 1: 5`.
static COUNT_SUMMARY_ITEM: LazyLock<Regex> =
    LazyLock::new(|| pytext::regex(r"(?i)^\s*[^:\n]{1,80}:\s*\$?\s*-?\d{1,4}\s*\$?\.?\s*$"));

/// `_COUNT_SUMMARY_TOTAL_RE`: the summary's total line, `Sum: 1 + 2 = 3`.
static COUNT_SUMMARY_TOTAL: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)^\s*(?:sum|total)\s*(?:=|:|is)\s*\$?\s*(?:(?:-?\d{1,4}\s*\+\s*)+-?\d{1,4}\s*=\s*)?(-?\d{1,4})\s*\$?\.?\s*$",
    )
});

/// `_SUM_COUNTS_CONTEXT_RE`: `sum the counts`, `add the counts`.
static SUM_COUNTS_CONTEXT: LazyLock<Regex> =
    LazyLock::new(|| pytext::regex(r"(?i)\b(?:sum|add)\s+(?:the\s+)?counts\b"));

/// `_TOTAL_SUM_EXPRESSION_RE`: `Total = 32 + 16 + 8`.
static TOTAL_SUM_EXPRESSION: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)^\s*total(?:\s+(?:sum|count))?\s*(?:=|:|is)\s*\$?\s*(?P<expr>-?\d{1,4}(?:\s*\+\s*-?\d{1,4})+)\s*\$?\.?\s*$",
    )
});

/// `_ARITHMETIC_STEP_RE`: one walkdown step, `32 + 16 = 48.`.
static ARITHMETIC_STEP: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"^\s*\$?\s*(?:-?\d{1,4}\s*\+\s*)+-?\d{1,4}\s*=\s*(?P<result>-?\d{1,4})\s*\$?\.?\s*$",
    )
});

/// `_COUNT_ARITHMETIC_CONFIRM_RE`: `the calculation 5 + 1 = 6 is correct`.
static COUNT_ARITHMETIC_CONFIRM: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)^\s*(?:(?:so|therefore|hence)\s+)?(?:(?:the\s+)?calculation\s+(?:is\s+)?|sum\s+(?:is|gives)\s+)\$?\s*(?P<expr>[0-9+\-()\s]{3,160})=\s*(?P<result>-?\d{1,4})\s*\$?(?:\s+(?:is\s+)?correct)?\.?\s*$",
    )
});

/// `_COUNT_ARITHMETIC_CONTEXT_RE`: count/case/solution wording near a
/// confirmed calculation.
static COUNT_ARITHMETIC_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(r"(?i)\b(?:counts?|cases?|solutions?|total\s+count|sum\s+the\s+counts)\b")
});

/// `_FINAL_COUNT_SCALAR_RE`: `Count = 12.`, `number of valid values is 12`.
static FINAL_COUNT_SCALAR: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?im)^\s*(?:(?:so|therefore|hence)\s+)?(?:the\s+)?(?:final\s+)?(?:count|number\s+of\s+(?:such|valid|possible|desired|wanted|acceptable)\s+(?:values|integers|numbers))\s*(?:is|=|:)\s*\$?\s*(?P<result>-?\d{1,4})\s*\$?\.?\s*$",
    )
});

/// `_FINAL_COUNT_CARDINALITY_CONTEXT_RE`: set/cardinality wording proving a
/// count line is the final answer.
static FINAL_COUNT_CARDINALITY_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)(?:\bthe\s+set\s+of\s+valid\b|\bset\s+of\s+(?:values|integers|numbers)\b|\b(?:valid|possible|such|desired|wanted|acceptable)\s+(?:values|integers|numbers)\b|\bvalid\s+N\b|\bcomposites?\s+minus\s+prime\s+squares?\b|\bprime\s+squares?\b)",
    )
});

/// `_FINAL_COUNT_FINALITY_CONTEXT_RE`: finality wording near a count line.
static FINAL_COUNT_FINALITY_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(
        r"(?i)(?:\bexactly\b|\bcovers\s+all\s+cases\b|\blogic\s+covers\b|\blogic\s+seems\s+solid\b|\bno\s+(?:other|more)\b|\btherefore\b|\bhence\b|\bso\s+the\s+set\b|\bfinal\s+count\b)",
    )
});

/// `_INTERMEDIATE_COUNT_CONTEXT_RE`: per-case wording (`for k = 3`) that
/// rejects a count line as intermediate scratch.
static INTERMEDIATE_COUNT_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    pytext::regex(r"(?i)\b(?:for|case|subcase|when)\s+(?:k|m|n|N|x|this|that|the\s+current)\b")
});

/// The inline `re.match(r"^\s*total\s+sum\b", ...)` of the walkdown helper.
static TOTAL_SUM_LINE: LazyLock<Regex> = LazyLock::new(|| pytext::regex(r"(?i)^\s*total\s+sum\b"));

/// The character class of `_safe_integer_arithmetic`'s `re.fullmatch`
/// check, with Python's `\s`.
static ARITHMETIC_CHARS: LazyLock<Regex> = LazyLock::new(|| pytext::regex(r"^[0-9+\-()\s]+$"));

/// `extract_declared_answer(text, require_stable_boundary=stable)`: the
/// answer the last direct final-answer declaration in `text` gives, from
/// the four declaration patterns and then the seven count/divisor/set
/// fallbacks, each match kept only when `stable` and what follows its end
/// is a stable stream boundary, and the latest start winning. This
/// intentionally does not accept generic `Total = a + b = n` or
/// `Sum = ...` arithmetic: in AIME counting problems those phrases often
/// appear as per-case subtotals long before the final answer. `None` for
/// empty `text`, no declaration, or digits that are not an integer.
#[must_use]
pub fn extract_declared_answer(text: &str, stable: bool) -> Option<i64> {
    if text.is_empty() {
        return None;
    }
    let mut latest: Option<(usize, String, usize)> = None;
    for pattern in [
        &DECLARED_ANSWER,
        &VARIABLE_SUM_ANSWER,
        &TOTAL_COUNT_ARITHMETIC_ANSWER,
        &TOTAL_NUMBER_ANSWER,
    ] {
        for captures in pattern.captures_iter(text) {
            let (start_byte, end_byte) = whole_span(&captures);
            let (start, end) = (char_offset(text, start_byte), char_offset(text, end_byte));
            if stable && !stable_at_char(text, end) {
                continue;
            }
            let Some(digits) = captures.get(1).map(|m| m.as_str().to_owned()) else {
                continue;
            };
            if latest.as_ref().is_none_or(|found| start > found.0) {
                latest = Some((start, digits, end));
            }
        }
    }
    for fallback in [
        count_summary_answer(text),
        count_total_walkdown_answer(text),
        count_arithmetic_confirmation_answer(text),
        total_desired_arithmetic_answer(text),
        divisor_count_answer(text),
        set_cardinality_answer(text),
        final_count_scalar_answer(text),
    ] {
        let Some((start, digits, end)) = fallback else {
            continue;
        };
        if stable && !stable_at_char(text, end) {
            continue;
        }
        if latest.as_ref().is_none_or(|found| start > found.0) {
            latest = Some((start, digits, end));
        }
    }
    latest.and_then(|(_, digits, _)| pytext::parse_int(&digits))
}

/// `_extract_final_visible_answer(text)`: the answer the visible text
/// gives, and which marker gave it: a `\boxed{N}` submission, then the
/// `candidate_answer: N` marker, then a declared final answer, then the
/// validator's prose fallback, else `None`.
#[must_use]
pub fn final_visible_answer(text: &str) -> Option<(i64, &'static str)> {
    if let Some(answer) = aime::extract_boxed_submission(text, false) {
        return Some((answer, "answer_boxed"));
    }
    if let Some(answer) = aime::extract_candidate_answer(text, false) {
        return Some((answer, "answer_candidate_answer"));
    }
    if let Some(answer) = extract_declared_answer(text, false) {
        return Some((answer, "answer_declared_final"));
    }
    aime::extract_boxed(text).map(|answer| (answer, "answer_validator_fallback_final"))
}

/// One token of the arithmetic text: an ASCII digit run, or an operator.
#[derive(Clone, Copy, Debug)]
enum Token<'a> {
    Int(&'a str),
    Add,
    Sub,
    Open,
    Close,
}

/// The tokens of `expression`, which passed the character-class check:
/// digit runs and operator characters. Between tokens only `' '`, `'\t'`
/// and `'\u{c}'` may appear; only `'\u{c}'` may precede the first token
/// (Python's tokenizer reads a space or tab there as an unexpected
/// indent, and a form feed as a page separator it allows); a digit run
/// with a leading zero is invalid unless every digit is zero.
fn tokenize_arithmetic(expression: &str) -> Option<Vec<Token<'_>>> {
    // Every character the class check admits is one byte: digits, the four
    // operators, the three allowed whitespace bytes, or Python whitespace
    // this rejects, so the scan works in bytes.
    let bytes = expression.as_bytes();
    let mut tokens = Vec::new();
    let mut pos = 0;
    while bytes.get(pos) == Some(&0x0c) {
        pos += 1;
    }
    let mut seen_token = false;
    while let Some(&byte) = bytes.get(pos) {
        match byte {
            b' ' | b'\t' | 0x0c => {
                pos += 1;
                if !seen_token {
                    return None;
                }
            }
            b'0'..=b'9' => {
                let start = pos;
                while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
                    pos += 1;
                }
                let run = &expression[start..pos];
                if run.starts_with('0') && !run.chars().all(|d| d == '0') {
                    return None;
                }
                tokens.push(Token::Int(run));
                seen_token = true;
            }
            b'+' => {
                pos += 1;
                tokens.push(Token::Add);
                seen_token = true;
            }
            b'-' => {
                pos += 1;
                tokens.push(Token::Sub);
                seen_token = true;
            }
            b'(' => {
                pos += 1;
                tokens.push(Token::Open);
                seen_token = true;
            }
            b')' => {
                pos += 1;
                tokens.push(Token::Close);
                seen_token = true;
            }
            _ => return None,
        }
    }
    Some(tokens)
}

/// The recursive descent over one token list: `expr` combines `unary`
/// terms with `+` and `-` left to right, `unary` applies leading signs,
/// and `atom` reads a digit run or a parenthesised `expr`.
struct Parser<'a> {
    tokens: &'a [Token<'a>],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<Token<'a>> {
        self.tokens.get(self.pos).copied()
    }

    fn expr(&mut self) -> Option<i128> {
        let mut total = self.unary()?;
        while let Some(token) = self.peek() {
            match token {
                Token::Add => {
                    self.pos += 1;
                    total = total.checked_add(self.unary()?)?;
                }
                Token::Sub => {
                    self.pos += 1;
                    total = total.checked_sub(self.unary()?)?;
                }
                Token::Int(_) | Token::Open | Token::Close => break,
            }
        }
        Some(total)
    }

    fn unary(&mut self) -> Option<i128> {
        match self.peek() {
            Some(Token::Add) => {
                self.pos += 1;
                self.unary()
            }
            Some(Token::Sub) => {
                self.pos += 1;
                self.unary()?.checked_neg()
            }
            _ => self.atom(),
        }
    }

    fn atom(&mut self) -> Option<i128> {
        match self.peek() {
            Some(Token::Int(run)) => {
                self.pos += 1;
                run.parse().ok()
            }
            Some(Token::Open) => {
                self.pos += 1;
                let value = self.expr()?;
                match self.peek() {
                    Some(Token::Close) => self.pos += 1,
                    _ => return None,
                }
                Some(value)
            }
            _ => None,
        }
    }
}

/// `_safe_integer_arithmetic(expression)`: the value of `expression` read
/// as Python integer arithmetic of `+`, `-`, parentheses and decimal
/// literals, or `None` where Python's `ast.parse` would refuse it: the
/// characters must be `0-9`, `+`, `-`, `(`, `)` and whitespace, digits
/// may not carry a leading zero unless all zero, and the grammar is
/// `expr := unary (('+' | '-') unary)*`, `unary := sign unary | INT |
/// '(' expr ')'`. The arithmetic runs in `i128` with checked operations,
/// so a result past `i128` is `None` where Python's big integers would
/// carry on.
#[must_use]
pub fn safe_integer_arithmetic(expression: &str) -> Option<i128> {
    if !ARITHMETIC_CHARS.is_match(expression) {
        return None;
    }
    let tokens = tokenize_arithmetic(expression)?;
    let mut parser = Parser {
        tokens: &tokens,
        pos: 0,
    };
    let value = parser.expr()?;
    (parser.pos == tokens.len()).then_some(value)
}

/// One of the characters Python's `str.splitlines` ends a line at: `\n`,
/// `\r`, `\r\n` (one end), `\v`, `\f`, `U+001C`, `U+001D`, `U+001E`,
/// `U+0085`, `U+2028` and `U+2029`.
fn is_line_end(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{b}'
            | '\u{c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// `text.splitlines()`: the lines Python's `str.splitlines` reads, split
/// on the line ends above. The ends are not part of the lines, a final
/// end does not start an empty line, and `""` gives no lines.
#[must_use]
pub fn splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !is_line_end(c) {
            continue;
        }
        lines.push(&text[start..i]);
        let mut end = i + c.len_utf8();
        if c == '\r' && chars.peek().is_some_and(|&(_, next)| next == '\n') {
            chars.next();
            end += '\n'.len_utf8();
        }
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// Python's `pattern.match(s)`: the match, only when it starts at 0. A
/// leftmost search finds the match Python's anchored `match` finds when
/// there is one; a match that starts later is not Python's match.
fn match_at_start<'t>(pattern: &Regex, text: &'t str) -> Option<Captures<'t>> {
    pattern
        .captures(text)
        .filter(|captures| captures.get(0).is_some_and(|m| m.start() == 0))
}

/// The whole match's byte offsets, `(start, end)`, in the string the
/// pattern ran on. `match_at_start` keeps only matches that have a whole
/// match, so the zero fallback never runs.
fn whole_span(captures: &Captures) -> (usize, usize) {
    captures.get(0).map_or((0, 0), |m| (m.start(), m.end()))
}

/// A regex match's byte offset as a character index in the string it ran
/// on, the index Python's `re` reports.
fn char_offset(text: &str, byte: usize) -> usize {
    text[..byte].chars().count()
}

/// The byte offset of character index `index`, the end of the string past
/// its last character.
fn byte_at(text: &str, index: usize) -> usize {
    text.char_indices()
        .nth(index)
        .map_or(text.len(), |(byte, _)| byte)
}

/// `text[start..end]` in character indices.
fn char_slice(text: &str, start: usize, end: usize) -> &str {
    let start_byte = byte_at(text, start);
    let end_byte = byte_at(text, end);
    &text[start_byte..end_byte]
}

/// The character start of every line of `text`, the way the helpers build
/// `line_starts`: `offset += len(line) + 1` over Python's `splitlines`,
/// with Python's `len` (characters, never bytes) and always one for the
/// end, so a `\r\n` line counts one short the way Python counts it.
fn line_starts(text: &str) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut offset = 0;
    for line in splitlines(text) {
        starts.push(offset);
        offset += line.chars().count() + 1;
    }
    starts
}

/// `"\n".join(lines[max(0, idx - back) : idx + 1])`: the context window
/// ending at, and including, line `idx`.
fn context_window(lines: &[&str], idx: usize, back: usize) -> String {
    lines[idx.saturating_sub(back)..=idx].join("\n")
}

/// Whether a declaration ending at character `end` of `text` is followed
/// by a stable stream boundary. `end` is a character index and
/// [`aime::has_stable_boundary`] reads a byte offset, so convert first.
fn stable_at_char(text: &str, end: usize) -> bool {
    if end == 0 || end > text.chars().count() {
        return false;
    }
    aime::has_stable_boundary(text, byte_at(text, end))
}

/// `_extract_count_summary_answer(text)`: the scalar sum of the latest
/// itemized count summary of at least three items, else `None`. The tuple
/// is Python's `(start, digits, end)`: the character start and end of the
/// total line in `text` and the total's digits.
#[must_use]
pub fn count_summary_answer(text: &str) -> Option<(usize, String, usize)> {
    let lines = splitlines(text);
    let starts = line_starts(text);
    let mut latest: Option<(usize, String, usize)> = None;
    for (start_idx, &line) in lines.iter().enumerate() {
        if match_at_start(&COUNT_SUMMARY_HEADER, line).is_none() {
            continue;
        }
        let mut item_count = 0usize;
        for idx in (start_idx + 1)..lines.len().min(start_idx.saturating_add(32)) {
            let candidate = lines[idx];
            if pytext::strip(candidate).is_empty() {
                continue;
            }
            let Some(total) = match_at_start(&COUNT_SUMMARY_TOTAL, candidate) else {
                if match_at_start(&COUNT_SUMMARY_ITEM, candidate).is_some() {
                    item_count += 1;
                } else if item_count > 0 {
                    break;
                }
                continue;
            };
            if item_count >= 3 {
                let end_byte = whole_span(&total).1;
                let end = starts[idx].checked_add(char_offset(candidate, end_byte));
                if let (Some(digits), Some(end)) =
                    (total.get(1).map(|m| m.as_str().to_owned()), end)
                {
                    latest = Some((starts[idx], digits, end));
                }
            }
            break;
        }
    }
    latest
}

/// The sum of the `+`-separated parts of a total expression, the way the
/// walkdown reads it: `sum(int(part.strip()) for part in expr.split("+"))`,
/// and `None` where any part is not an integer or the sum overflows.
fn sum_expression_parts(expr: &str) -> Option<i128> {
    let mut total: i128 = 0;
    for part in expr.split('+') {
        total = total.checked_add(i128::from(pytext::parse_int(pytext::strip(part))?))?;
    }
    Some(total)
}

/// `_extract_count_total_walkdown_answer(text)`: the count total a
/// cumulative arithmetic walkdown proves (`Total = 32 + 16 + 8 + 4 + 2.`
/// followed by `32 + 16 = 48.` ... `60 + 2 = 62.`), else `None`. The
/// walkdown only counts when a nearby line asks to sum the counts, or
/// when the total line itself says `total sum` and carries at least five
/// terms.
#[must_use]
pub fn count_total_walkdown_answer(text: &str) -> Option<(usize, String, usize)> {
    let lines = splitlines(text);
    let starts = line_starts(text);
    let mut latest: Option<(usize, String, usize)> = None;
    for (idx, &line) in lines.iter().enumerate() {
        let Some(expr_match) = match_at_start(&TOTAL_SUM_EXPRESSION, line) else {
            continue;
        };
        let context = context_window(&lines, idx, 12);
        let total_sum_line = match_at_start(&TOTAL_SUM_LINE, line).is_some();
        let term_count = expr_match
            .name("expr")
            .map_or(0, |m| m.as_str().matches('+').count())
            + 1;
        if !(SUM_COUNTS_CONTEXT.is_match(&context)
            || COUNT_ARITHMETIC_CONTEXT.is_match(&context)
            || (total_sum_line && term_count >= 5))
        {
            continue;
        }
        let Some(expected) = expr_match
            .name("expr")
            .and_then(|m| sum_expression_parts(m.as_str()))
        else {
            continue;
        };
        for step_idx in (idx + 1)..lines.len().min(idx.saturating_add(12)) {
            let step = lines[step_idx];
            if pytext::strip(step).is_empty() {
                continue;
            }
            let Some(step_match) = match_at_start(&ARITHMETIC_STEP, step) else {
                if step_idx > idx + 1 {
                    break;
                }
                continue;
            };
            let Some(result) = step_match
                .name("result")
                .and_then(|m| pytext::parse_int(m.as_str()))
            else {
                continue;
            };
            if i128::from(result) != expected {
                continue;
            }
            let Some(end) =
                starts[step_idx].checked_add(char_offset(step, whole_span(&step_match).1))
            else {
                continue;
            };
            latest = Some((starts[step_idx], result.to_string(), end));
            break;
        }
    }
    latest
}

/// `_extract_count_arithmetic_confirmation_answer(text)`: a count total
/// from a confirmed arithmetic expression near count/case/solution
/// context, else `None`. The expression must evaluate to the stated
/// result; a generic `Sum = ...` line is still ignored.
#[must_use]
pub fn count_arithmetic_confirmation_answer(text: &str) -> Option<(usize, String, usize)> {
    let lines = splitlines(text);
    let starts = line_starts(text);
    let mut latest: Option<(usize, String, usize)> = None;
    for (idx, &line) in lines.iter().enumerate() {
        let Some(confirm) = match_at_start(&COUNT_ARITHMETIC_CONFIRM, line) else {
            continue;
        };
        let context = context_window(&lines, idx, 12);
        if !COUNT_ARITHMETIC_CONTEXT.is_match(&context) {
            continue;
        }
        let Some(value) = confirm
            .name("expr")
            .and_then(|m| safe_integer_arithmetic(m.as_str()))
        else {
            continue;
        };
        let Some(result) = confirm
            .name("result")
            .and_then(|m| pytext::parse_int(m.as_str()))
        else {
            continue;
        };
        if value != i128::from(result) {
            continue;
        }
        let Some(end) = starts[idx].checked_add(char_offset(line, whole_span(&confirm).1)) else {
            continue;
        };
        latest = Some((starts[idx], result.to_string(), end));
    }
    latest
}

/// `_extract_total_desired_arithmetic_answer(text)`: final desired-count
/// arithmetic like `Total good = 98 - 28 = 70`, else `None`. The
/// expression must evaluate to the stated result.
#[must_use]
pub fn total_desired_arithmetic_answer(text: &str) -> Option<(usize, String, usize)> {
    let lines = splitlines(text);
    let starts = line_starts(text);
    let mut latest: Option<(usize, String, usize)> = None;
    for (idx, &line) in lines.iter().enumerate() {
        let Some(found) = match_at_start(&TOTAL_DESIRED_ARITHMETIC_ANSWER, line) else {
            continue;
        };
        let Some(value) = found
            .name("expr")
            .and_then(|m| safe_integer_arithmetic(m.as_str()))
        else {
            continue;
        };
        let Some(result) = found
            .name("result")
            .and_then(|m| pytext::parse_int(m.as_str()))
        else {
            continue;
        };
        if value != i128::from(result) {
            continue;
        }
        let Some(end) = starts[idx].checked_add(char_offset(line, whole_span(&found).1)) else {
            continue;
        };
        latest = Some((starts[idx], result.to_string(), end));
    }
    latest
}

/// `_extract_divisor_count_answer(text)`: the divisor-count answer for
/// product-of-values prompts, else `None`: a scalar or expression divisor
/// count line whose nearby text says the product or the values are the
/// final answer.
#[must_use]
pub fn divisor_count_answer(text: &str) -> Option<(usize, String, usize)> {
    let lines = splitlines(text);
    let starts = line_starts(text);
    let mut latest: Option<(usize, String, usize)> = None;
    for (idx, &line) in lines.iter().enumerate() {
        let Some(found) = match_at_start(&DIVISOR_COUNT_SCALAR, line)
            .or_else(|| match_at_start(&DIVISOR_COUNT_EXPRESSION, line))
        else {
            continue;
        };
        let context = context_window(&lines, idx, 12);
        if !DIVISOR_FINAL_CONTEXT.is_match(&context) {
            continue;
        }
        let Some(result) = found
            .name("result")
            .and_then(|m| pytext::parse_int(m.as_str()))
        else {
            continue;
        };
        let Some(end) = starts[idx].checked_add(char_offset(line, whole_span(&found).1)) else {
            continue;
        };
        latest = Some((starts[idx], result.to_string(), end));
    }
    latest
}

/// `_extract_set_cardinality_answer(text)`: a set-size answer with nearby
/// cardinality context, else `None`. AIME counting problems often end
/// with a set of valid values, but intermediate case work can also mention
/// small sets, so this requires a direct set-size line plus wording that
/// says the set holds the values, integers or numbers being counted.
#[must_use]
pub fn set_cardinality_answer(text: &str) -> Option<(usize, String, usize)> {
    let mut latest: Option<(usize, String, usize)> = None;
    for captures in SET_SIZE_ANSWER.captures_iter(text) {
        let (start_byte, end_byte) = whole_span(&captures);
        let (start, end) = (char_offset(text, start_byte), char_offset(text, end_byte));
        let context = char_slice(text, start.saturating_sub(700), start);
        if !SET_CARDINALITY_CONTEXT.is_match(context) {
            continue;
        }
        let Some(digits) = captures.get(1).map(|m| m.as_str().to_owned()) else {
            continue;
        };
        if latest.as_ref().is_none_or(|found| start > found.0) {
            latest = Some((start, digits, end));
        }
    }
    latest
}

/// `_extract_final_count_scalar_answer(text)`: a final scalar count once
/// nearby text proves it is cardinality, else `None`. The real app can
/// produce the correct AIME answer as a short `Count = N.` after proving
/// the valid set, then keep checking instead of writing the explicit
/// marker, so this requires set/cardinality context and finality language
/// and rejects local per-case count lines.
#[must_use]
pub fn final_count_scalar_answer(text: &str) -> Option<(usize, String, usize)> {
    let lines = splitlines(text);
    let starts = line_starts(text);
    let mut latest: Option<(usize, String, usize)> = None;
    for (idx, &line) in lines.iter().enumerate() {
        let Some(found) = match_at_start(&FINAL_COUNT_SCALAR, line) else {
            continue;
        };
        let broad_context = context_window(&lines, idx, 16);
        let local_context = context_window(&lines, idx, 3);
        if !FINAL_COUNT_CARDINALITY_CONTEXT.is_match(&broad_context) {
            continue;
        }
        if !FINAL_COUNT_FINALITY_CONTEXT.is_match(&broad_context) {
            continue;
        }
        if INTERMEDIATE_COUNT_CONTEXT.is_match(&local_context) {
            continue;
        }
        let Some(digits) = found.name("result").map(|m| m.as_str().to_owned()) else {
            continue;
        };
        let Some(end) = starts[idx].checked_add(char_offset(line, whole_span(&found).1)) else {
            continue;
        };
        latest = Some((starts[idx], digits, end));
    }
    latest
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::{
        count_arithmetic_confirmation_answer, count_summary_answer, count_total_walkdown_answer,
        divisor_count_answer, extract_declared_answer, final_count_scalar_answer,
        final_visible_answer, safe_integer_arithmetic, set_cardinality_answer, splitlines,
        total_desired_arithmetic_answer,
    };

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/aime_declared.json"))
            .expect("aime_declared fixture is JSON")
    }

    fn cases(fixture: &Value) -> &[Value] {
        fixture["cases"].as_array().expect("cases")
    }

    fn helper_value(result: Option<(usize, String, usize)>) -> Value {
        result.map_or(Value::Null, |(start, digits, end)| {
            serde_json::json!([start, digits, end])
        })
    }

    #[test]
    fn splitlines_matches_python() {
        let fixture = fixture();
        let recorded = fixture["splitlines"].as_array().expect("splitlines");
        assert!(!recorded.is_empty());
        for case in recorded {
            let text = case["text"].as_str().expect("text");
            let lines = case["lines"]
                .as_array()
                .expect("lines")
                .iter()
                .map(|line| line.as_str().expect("line"))
                .collect::<Vec<_>>();
            assert_eq!(splitlines(text), lines, "splitlines {text:?}");
        }
        assert_eq!(splitlines(""), Vec::<&str>::new());
        assert_eq!(splitlines("\n"), [""]);
    }

    #[test]
    fn arithmetic_matches_python() {
        let fixture = fixture();
        let recorded = fixture["arithmetic"].as_array().expect("arithmetic");
        assert!(!recorded.is_empty());
        for case in recorded {
            let text = case["text"].as_str().expect("text");
            let expected = match &case["value"] {
                Value::Null => None,
                value => Some(value.as_i64().expect("recorded value within i64")),
            };
            assert_eq!(
                safe_integer_arithmetic(text),
                expected.map(i128::from),
                "safe_integer_arithmetic {text:?}"
            );
        }
    }

    #[test]
    fn helpers_match_python() {
        let fixture = fixture();
        let recorded = cases(&fixture);
        assert!(!recorded.is_empty());
        for case in recorded {
            let text = case["text"].as_str().expect("text");
            let helpers = &case["helpers"];
            let checks = [
                ("count_summary_answer", count_summary_answer(text)),
                (
                    "count_total_walkdown_answer",
                    count_total_walkdown_answer(text),
                ),
                (
                    "count_arithmetic_confirmation_answer",
                    count_arithmetic_confirmation_answer(text),
                ),
                (
                    "total_desired_arithmetic_answer",
                    total_desired_arithmetic_answer(text),
                ),
                ("divisor_count_answer", divisor_count_answer(text)),
                ("set_cardinality_answer", set_cardinality_answer(text)),
                ("final_count_scalar_answer", final_count_scalar_answer(text)),
            ];
            for (name, result) in checks {
                assert_eq!(helper_value(result), helpers[name], "{name} {text:?}");
            }
        }
    }

    #[test]
    fn declared_matches_python() {
        let fixture = fixture();
        let recorded = cases(&fixture);
        assert!(!recorded.is_empty());
        for case in recorded {
            let text = case["text"].as_str().expect("text");
            assert_eq!(
                extract_declared_answer(text, false),
                case["declared"].as_i64(),
                "declared {text:?}"
            );
            assert_eq!(
                extract_declared_answer(text, true),
                case["declared_stable"].as_i64(),
                "declared_stable {text:?}"
            );
        }
    }

    #[test]
    fn final_visible_matches_python() {
        let fixture = fixture();
        let recorded = cases(&fixture);
        assert!(!recorded.is_empty());
        for case in recorded {
            let text = case["text"].as_str().expect("text");
            let answer = final_visible_answer(text).map_or(Value::Null, |(value, source)| {
                serde_json::json!([value, source])
            });
            assert_eq!(answer, case["final_visible"], "final_visible {text:?}");
        }
    }
}
