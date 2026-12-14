//! `json.loads` as `CPython` 3.14 checks a text: the same acceptance and the same
//! error messages, for the `json` validator.

/// Nesting levels `check` accepts before it cuts a hostile text off instead of
/// overflowing the stack.
const MAX_DEPTH: usize = 1000;

/// `json.loads(text)` as `CPython` 3.14 runs it: `Ok(())` when it would return a
/// value, else `Err(str(exc))`, such as
/// `Expecting value: line 1 column 1 (char 0)`.
///
/// # Errors
/// The message of the error `json.loads` would raise.
pub fn check(text: &str) -> Result<(), String> {
    let mut scanner = Scanner::new(text);
    scanner.scan().map_err(|fail| fail.render(&scanner.chars))
}

/// A failure of the scan: `At` carries a message and a character index into the
/// text, `Bare` a message with no position (only the depth limit uses it).
enum Fail {
    At(&'static str, usize),
    Bare(&'static str),
}

impl Fail {
    /// The text of the error `json.loads` would raise.
    fn render(self, chars: &[char]) -> String {
        match self {
            Self::Bare(msg) => msg.to_string(),
            Self::At(msg, pos) => {
                let line = 1 + chars[..pos].iter().filter(|c| **c == '\n').count();
                let column = match chars[..pos].iter().rposition(|&c| c == '\n') {
                    Some(last_newline) => pos - last_newline,
                    None => pos + 1,
                };
                format!("{msg}: line {line} column {column} (char {pos})")
            }
        }
    }
}

/// The text as characters — every position is a character index into `chars`, a
/// Python `str` index, never a byte offset — plus the nesting depth.
struct Scanner {
    chars: Vec<char>,
    depth: usize,
}

impl Scanner {
    fn new(text: &str) -> Self {
        Self {
            chars: text.chars().collect(),
            depth: 0,
        }
    }

    /// Top level: no BOM, one value, then nothing but whitespace.
    fn scan(&mut self) -> Result<(), Fail> {
        if self.chars.first() == Some(&'\u{feff}') {
            return Err(Fail::At("Unexpected UTF-8 BOM (decode using utf-8-sig)", 0));
        }
        let idx = self.skip_ws(0);
        let after_value = self.value(idx)?;
        let end = self.skip_ws(after_value);
        if end != self.chars.len() {
            return Err(Fail::At("Extra data", end));
        }
        Ok(())
    }

    /// Whitespace between tokens is only `' '`, `'\t'`, `'\n'`, `'\r'`.
    fn skip_ws(&self, mut idx: usize) -> usize {
        while matches!(self.chars.get(idx), Some(' ' | '\t' | '\n' | '\r')) {
            idx += 1;
        }
        idx
    }

    /// The index just past the value starting at `idx`.
    fn value(&mut self, idx: usize) -> Result<usize, Fail> {
        if idx >= self.chars.len() {
            return Err(Fail::At("Expecting value", idx));
        }
        match self.chars[idx] {
            '"' => self.string(idx),
            '{' => self.object(idx),
            '[' => self.array(idx),
            'n' if self.starts_with(idx, "null") => Ok(idx + 4),
            't' if self.starts_with(idx, "true") => Ok(idx + 4),
            'f' if self.starts_with(idx, "false") => Ok(idx + 5),
            'N' if self.starts_with(idx, "NaN") => Ok(idx + 3),
            'I' if self.starts_with(idx, "Infinity") => Ok(idx + 8),
            '-' if self.starts_with(idx + 1, "Infinity") => Ok(idx + 9),
            _ => self.number(idx),
        }
    }

    /// Whether `chars[idx..]` starts with `word`.
    fn starts_with(&self, idx: usize, word: &str) -> bool {
        word.chars()
            .enumerate()
            .all(|(k, c)| self.chars.get(idx + k) == Some(&c))
    }

    /// A number of ASCII digits only: optional `-`, then `0` or `1`-`9` with
    /// digits; `.` only before a digit; `e`/`E` only with a digit after its
    /// optional sign, else the number ends before the `e`.
    fn number(&self, idx: usize) -> Result<usize, Fail> {
        let mut i = idx;
        if self.chars.get(i) == Some(&'-') {
            i += 1;
        }
        match self.chars.get(i) {
            Some('0') => i += 1,
            Some(c) if ('1'..='9').contains(c) => {
                i += 1;
                while self.digit(i) {
                    i += 1;
                }
            }
            _ => return Err(Fail::At("Expecting value", idx)),
        }
        if self.chars.get(i) == Some(&'.') && self.digit(i + 1) {
            i += 2;
            while self.digit(i) {
                i += 1;
            }
        }
        if matches!(self.chars.get(i), Some('e' | 'E')) {
            let mut j = i + 1;
            if matches!(self.chars.get(j), Some('+' | '-')) {
                j += 1;
            }
            if self.digit(j) {
                while self.digit(j) {
                    j += 1;
                }
                i = j;
            }
        }
        Ok(i)
    }

    fn digit(&self, idx: usize) -> bool {
        self.chars.get(idx).is_some_and(char::is_ascii_digit)
    }

    /// The string starting at the quote `q`, through its closing quote.
    fn string(&self, q: usize) -> Result<usize, Fail> {
        let mut i = q + 1;
        loop {
            match self.chars.get(i) {
                None => return Err(Fail::At("Unterminated string starting at", q)),
                Some('"') => return Ok(i + 1),
                Some(&c) if c < '\u{20}' => {
                    return Err(Fail::At("Invalid control character at", i));
                }
                Some('\\') => match self.chars.get(i + 1) {
                    None => return Err(Fail::At("Unterminated string starting at", q)),
                    Some(&'"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't') => {
                        i += 2;
                    }
                    Some(&'u') => {
                        let u = i + 1;
                        // The four hex digits and a character after them must all
                        // exist. Surrogates need no special case: a following
                        // `\uXXXX` is just the next escape, checked by the same
                        // rule, and lone surrogates are accepted.
                        if u + 5 >= self.chars.len()
                            || !self.chars[u + 1..=u + 4]
                                .iter()
                                .all(char::is_ascii_hexdigit)
                        {
                            return Err(Fail::At("Invalid \\uXXXX escape", u));
                        }
                        i = u + 5;
                    }
                    Some(_) => return Err(Fail::At("Invalid \\escape", i)),
                },
                Some(_) => i += 1,
            }
        }
    }

    /// The object at `{` index `o`, through its closing `}`.
    fn object(&mut self, o: usize) -> Result<usize, Fail> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(Fail::Bare(
                "Stack overflow while decoding a JSON object from a unicode string",
            ));
        }
        let scanned = self.object_body(o + 1);
        self.depth -= 1;
        scanned
    }

    fn object_body(&mut self, mut idx: usize) -> Result<usize, Fail> {
        idx = self.skip_ws(idx);
        if self.chars.get(idx) == Some(&'}') {
            return Ok(idx + 1);
        }
        if self.chars.get(idx) != Some(&'"') {
            return Err(Fail::At(
                "Expecting property name enclosed in double quotes",
                idx,
            ));
        }
        loop {
            idx = self.string(idx)?;
            idx = self.skip_ws(idx);
            if self.chars.get(idx) != Some(&':') {
                return Err(Fail::At("Expecting ':' delimiter", idx));
            }
            idx = self.skip_ws(idx + 1);
            idx = self.value(idx)?;
            idx = self.skip_ws(idx);
            if self.chars.get(idx) == Some(&'}') {
                return Ok(idx + 1);
            }
            if self.chars.get(idx) != Some(&',') {
                return Err(Fail::At("Expecting ',' delimiter", idx));
            }
            let comma = idx;
            idx = self.skip_ws(idx + 1);
            if self.chars.get(idx) == Some(&'}') {
                return Err(Fail::At(
                    "Illegal trailing comma before end of object",
                    comma,
                ));
            }
            if self.chars.get(idx) != Some(&'"') {
                return Err(Fail::At(
                    "Expecting property name enclosed in double quotes",
                    idx,
                ));
            }
        }
    }

    /// The array at `[` index `start`, through its closing `]`.
    fn array(&mut self, start: usize) -> Result<usize, Fail> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(Fail::Bare(
                "Stack overflow while decoding a JSON array from a unicode string",
            ));
        }
        let scanned = self.array_body(start + 1);
        self.depth -= 1;
        scanned
    }

    fn array_body(&mut self, mut idx: usize) -> Result<usize, Fail> {
        idx = self.skip_ws(idx);
        if self.chars.get(idx) == Some(&']') {
            return Ok(idx + 1);
        }
        loop {
            idx = self.value(idx)?;
            idx = self.skip_ws(idx);
            if self.chars.get(idx) == Some(&']') {
                return Ok(idx + 1);
            }
            if self.chars.get(idx) != Some(&',') {
                return Err(Fail::At("Expecting ',' delimiter", idx));
            }
            let comma = idx;
            idx = self.skip_ws(idx + 1);
            if self.chars.get(idx) == Some(&']') {
                return Err(Fail::At(
                    "Illegal trailing comma before end of array",
                    comma,
                ));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::check;

    #[test]
    fn every_recorded_case_matches_python() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/python/jsoncheck.json"))
                .expect("the fixture parses");
        for case in fixture["cases"].as_array().expect("cases is an array") {
            let text = case["text"].as_str().expect("text is a string");
            let passed = case["passed"].as_bool().expect("passed is a bool");
            let detail = case["detail"].as_str().expect("detail is a string");
            let got = check(text);
            if passed {
                assert_eq!(got, Ok(()), "text {text:?} should pass");
            } else {
                assert_eq!(got, Err(detail.to_owned()), "text {text:?}");
            }
        }
    }

    #[test]
    fn deep_nesting_is_cut_off_not_a_stack_overflow() {
        assert_eq!(
            check(&"[".repeat(100_000)),
            Err("Stack overflow while decoding a JSON array from a unicode string".to_owned())
        );
        let text = format!("{}1{}", "[".repeat(1000), "]".repeat(1000));
        assert_eq!(check(&text), Ok(()));
    }
}
