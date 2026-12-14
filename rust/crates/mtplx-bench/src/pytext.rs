//! The rules of Python's `str` that the ported code depends on: what
//! `str.isspace` calls whitespace (and so `strip()`, `split()` and `\s` in a
//! `re` pattern), and `int()` of Unicode decimal digits.

use std::sync::LazyLock;

use regex::Regex;

/// `c.isspace()`: Rust's whitespace plus the four separators
/// `U+001C`..=`U+001F`, which Python counts and Unicode's `White_Space` does not.
#[must_use]
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `text.strip()`.
#[must_use]
pub fn strip(text: &str) -> &str {
    text.trim_matches(is_space)
}

/// `text.split()`, which is also `re.findall(r"\S+", text)`.
pub fn split(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_space).filter(|word| !word.is_empty())
}

/// A `regex` from a Python `re` pattern, with `\s` and `\S` widened to
/// Python's whitespace. The patterns ported here use nothing else that the
/// two engines read differently.
///
/// # Panics
/// When the pattern does not compile: the patterns are constants, so a test
/// that touches each one catches it.
#[must_use]
pub fn regex(pattern: &str) -> Regex {
    let mut translated = String::with_capacity(pattern.len() + 16);
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            translated.push(c);
            continue;
        }
        match chars.next() {
            Some('s') => translated.push_str(r"[\s\x1c-\x1f]"),
            Some('S') => translated.push_str(r"[^\s\x1c-\x1f]"),
            Some(next) => {
                translated.push('\\');
                translated.push(next);
            }
            None => translated.push('\\'),
        }
    }
    Regex::new(&translated).unwrap_or_else(|error| panic!("pattern {pattern:?}: {error}"))
}

/// The zero of every run of ten decimal digits (`unicodedata.decimal(c) == 0`)
/// in Python 3.14's Unicode 16.0: every decimal digit is its run's zero plus
/// its value.
const DIGIT_ZEROS: [u32; 76] = [
    0x0030, 0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6,
    0x0D66, 0x0DE6, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80,
    0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0,
    0xFF10, 0x104A0, 0x10D30, 0x10D40, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450,
    0x114D0, 0x11650, 0x116C0, 0x116D0, 0x116DA, 0x11730, 0x118E0, 0x11950, 0x11BF0, 0x11C50,
    0x11D50, 0x11DA0, 0x11F50, 0x16130, 0x16A60, 0x16AC0, 0x16B50, 0x16D70, 0x1CCF0, 0x1D7CE,
    0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1, 0x1E950, 0x1FBF0,
];

/// Decimal digits by the general category, as Python's `\d` reads them.
static DECIMAL_DIGIT: LazyLock<Regex> = LazyLock::new(|| regex(r"^\d$"));

/// `unicodedata.decimal(c)`: the value of a decimal digit in any script.
#[must_use]
pub fn decimal(c: char) -> Option<u32> {
    let code = u32::from(c);
    let run = DIGIT_ZEROS.partition_point(|&zero| zero <= code);
    let zero = DIGIT_ZEROS[run.checked_sub(1)?];
    let value = code - zero;
    let mut buffer = [0u8; 4];
    (value < 10 && DECIMAL_DIGIT.is_match(c.encode_utf8(&mut buffer))).then_some(value)
}

/// `int(text)` for a sign and decimal digits in any script, with Python
/// whitespace around them: `int("-٣٣")` is `-33`. `None` where Python
/// raises, or past `i64`. (Python also reads `_` between digits; no caller
/// passes one.)
#[must_use]
pub fn parse_int(text: &str) -> Option<i64> {
    let text = strip(text);
    let (negative, digits) = match text.chars().next()? {
        '-' => (true, &text[1..]),
        '+' => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() {
        return None;
    }
    let mut value: i64 = 0;
    for c in digits.chars() {
        value = value.checked_mul(10)?.checked_add(i64::from(decimal(c)?))?;
    }
    Some(if negative { -value } else { value })
}

/// `float(text)`: Python whitespace around an optional sign and a decimal
/// number (digits in any script, `_` between digits), `inf`, `infinity` or
/// `nan` in any case. `None` where Python raises `ValueError`.
#[must_use]
pub fn parse_float(text: &str) -> Option<f64> {
    let mut ascii = String::with_capacity(text.len());
    for c in strip(text).chars() {
        match decimal(c) {
            Some(value) => ascii.push(char::from_digit(value, 10)?),
            None if c.is_ascii() => ascii.push(c),
            None => return None,
        }
    }
    if ascii.contains('_') {
        let bytes = ascii.as_bytes();
        let between_digits = bytes.iter().enumerate().all(|(i, &b)| {
            b != b'_'
                || (i > 0
                    && bytes[i - 1].is_ascii_digit()
                    && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        });
        if !between_digits {
            return None;
        }
        ascii.retain(|c| c != '_');
    }
    ascii.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::{decimal, is_space, parse_float, parse_int, regex, split, strip};

    #[test]
    fn whitespace_is_python_whitespace() {
        assert!(is_space('\u{1c}') && is_space('\u{a0}') && is_space('\u{3000}'));
        assert!(!is_space('\u{200b}') && !is_space('x'));
        assert_eq!(strip("\u{1f} a b\n"), "a b");
        assert_eq!(split("a\u{1c}b  c\n").collect::<Vec<_>>(), ["a", "b", "c"]);
    }

    #[test]
    fn python_s_matches_the_separators() {
        assert!(regex(r"^a\sb$").is_match("a\u{1d}b"));
        assert!(!regex(r"^\S$").is_match("\u{1e}"));
        assert!(regex(r"^[x\s]+$").is_match("x\u{1f}x"));
        assert!(regex(r"^\\s$").is_match("\\s"));
    }

    #[test]
    fn int_reads_digits_in_any_script() {
        assert_eq!(parse_int("0042"), Some(42));
        assert_eq!(parse_int("-12"), Some(-12));
        assert_eq!(parse_int("\u{661}\u{662}"), Some(12));
        assert_eq!(parse_int("\u{1d7d9}"), Some(1));
        assert_eq!(parse_int("\u{116da}"), Some(0));
        assert_eq!(parse_int(" 7 "), Some(7));
        assert_eq!(parse_int("-"), None);
        assert_eq!(parse_int("\u{b2}"), None);
        assert_eq!(decimal('9'), Some(9));
        assert_eq!(decimal('a'), None);
    }

    #[test]
    fn float_reads_what_python_float_reads() {
        assert_eq!(parse_float(" 57.5\n"), Some(57.5));
        assert_eq!(parse_float("1_000.5"), Some(1000.5));
        assert_eq!(parse_float("-1e-3"), Some(-0.001));
        assert_eq!(parse_float(".5"), Some(0.5));
        assert_eq!(parse_float("5."), Some(5.0));
        assert_eq!(parse_float("\u{661}.5"), Some(1.5));
        assert_eq!(parse_float("-iNfInItY"), Some(f64::NEG_INFINITY));
        assert!(parse_float("NaN").is_some_and(f64::is_nan));
        for bad in [
            "", "x", "1__0", "_1", "1_", "1_.5", "0x10", "1e", "infinit", "1 2",
        ] {
            assert_eq!(parse_float(bad), None, "{bad:?}");
        }
    }
}
