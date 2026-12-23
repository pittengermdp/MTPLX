//! Python-exact `json.dumps(value, ensure_ascii=False)` text.
//!
//! Two properties matter for prompt bytes and neither is `serde_json`'s default:
//! separators are `", "` and `": "`, and object keys keep their given order
//! (`preserve_order` in the workspace manifest). Floats need a third rule that
//! `serde_json` does not implement, so they are written by [`float`] instead.

use std::io;

use serde::Serialize;
use serde_json::ser::Formatter;

/// `CPython`'s `repr(float)`, which is what `json.dumps` writes for a float.
///
/// `CPython` switches to exponent form when the decimal point lands outside
/// `-3..=16`, always writes a signed exponent of at least two digits, and always
/// leaves a fractional `.0` on an integral fixed-point value. `ryu` supplies the
/// same shortest round-tripping digit sequence `CPython` picks; Rust's own
/// `Display` and `{:e}` do not, differing for ~9% of values and in the last
/// digit of 17-significant-digit ones.
pub fn float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    let negative = x.is_sign_negative();
    let sign = if negative { "-" } else { "" };
    let magnitude = if negative { -x } else { x };
    if magnitude == 0.0 {
        return format!("{sign}0.0");
    }
    let mut buffer = ryu::Buffer::new();
    let rendered = buffer.format(magnitude);
    let (mantissa, exponent) = match rendered.split_once('e') {
        Some(pair) => pair,
        None => (rendered, "0"),
    };
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (integer_part, fraction_part) = match mantissa.split_once('.') {
        Some(pair) => pair,
        None => (mantissa, ""),
    };
    // `decpt` is CPython's name for where the decimal point sits among the
    // significant digits, so 1e-45 has `decpt == -44`. A finite f64 keeps it
    // inside -324..=309, so the widening below never saturates in practice.
    let (digits, decpt) = if integer_part == "0" {
        let without_leading_zeros = fraction_part.trim_start_matches('0');
        let leading =
            i32::try_from(fraction_part.len() - without_leading_zeros.len()).unwrap_or(i32::MAX);
        (
            without_leading_zeros.trim_end_matches('0').to_owned(),
            -leading,
        )
    } else {
        let all = format!("{integer_part}{fraction_part}");
        let point = i32::try_from(integer_part.len()).unwrap_or(i32::MAX);
        (all.trim_end_matches('0').to_owned(), point)
    };
    let digits = if digits.is_empty() {
        "0".to_owned()
    } else {
        digits
    };
    let decpt = decpt + exponent;
    let body = if !(-3..=16).contains(&decpt) {
        let tail = digits.get(1..).unwrap_or("");
        let head = if tail.is_empty() {
            digits.clone()
        } else {
            format!("{}.{tail}", &digits[..1])
        };
        let exp = decpt - 1;
        format!("{head}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if decpt <= 0 {
        let zeros = usize::try_from(-decpt).unwrap_or(0);
        format!("0.{}{digits}", "0".repeat(zeros))
    } else {
        let point = usize::try_from(decpt).unwrap_or(0);
        if point >= digits.len() {
            format!("{}{}.0", digits, "0".repeat(point - digits.len()))
        } else {
            format!("{}.{}", &digits[..point], &digits[point..])
        }
    };
    format!("{sign}{body}")
}

/// The `json.dumps` separators Python uses, and its float spelling.
pub(crate) struct PythonFormatter;

impl Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        writer.write_all(float(value).as_bytes())
    }
}

/// Serialize `value` the way Python's `json.dumps(value, ensure_ascii=False)` does.
#[must_use]
pub fn dumps(value: &serde_json::Value) -> String {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, PythonFormatter);
    // Writing a `Value` into a `Vec` cannot fail.
    if value.serialize(&mut serializer).is_err() {
        return String::new();
    }
    String::from_utf8(out).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::{dumps, float};

    #[test]
    fn matches_python_separators_and_order() {
        let value: serde_json::Value =
            serde_json::from_str(r#"{"b": [1, 2.5, "ü\n"], "a": {"x": null, "y": true}}"#)
                .unwrap_or_default();
        assert_eq!(
            dumps(&value),
            r#"{"b": [1, 2.5, "ü\n"], "a": {"x": null, "y": true}}"#
        );
    }

    /// The rules `serde_json`'s own float writer gets wrong for Python: the signed
    /// two-digit exponent, the `.0` on integral values, and the fixed/exponential
    /// threshold. Every pair here was read off `json.dumps` output.
    #[test]
    fn floats_follow_python_repr() {
        for (value, want) in [
            (1e-7, "1e-07"),
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (3.0, "3.0"),
            (-0.0, "-0.0"),
            (0.5, "0.5"),
            (0.1, "0.1"),
            (1.5e-5, "1.5e-05"),
            (1e30, "1e+30"),
            (1e-45, "1e-45"),
            (100.0, "100.0"),
            (1_234_567_890.123_456, "1234567890.123456"),
            (123_456_789_012_345_678.0, "1.2345678901234568e+17"),
            (2.0 / 3.0, "0.6666666666666666"),
            (f64::MAX, "1.7976931348623157e+308"),
            (f64::from_bits(1), "5e-324"),
            (f64::MIN_POSITIVE, "2.2250738585072014e-308"),
        ] {
            assert_eq!(float(value), want, "float({value})");
        }
    }

    /// The committed table from `rust/tools/parity/chat_template_golden.py`:
    /// `json.dumps` output for a seeded float corpus. Rust's own float printing
    /// disagreed with these on 1,408 of 16,042 values before [`float`] existed.
    #[test]
    fn float_table_matches_python_dumps() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/chat_template/float_repr.json"
        );
        let text = std::fs::read_to_string(path).expect("float fixture");
        let rows: Vec<serde_json::Value> = serde_json::from_str(&text).expect("float fixture json");
        let mut problems = Vec::new();
        for row in &rows {
            let input = row["value"].as_str().unwrap_or_default();
            let want = row["dumps"].as_str().unwrap_or_default();
            // Parsing the literal with `str::parse` keeps the Rust and Python
            // sides on the same double; serde_json's parser is what the request
            // path uses and is covered separately by `float_roundtrip`.
            let value: f64 = input.parse().unwrap_or_else(|e| panic!("{input}: {e}"));
            let got = float(value);
            if got != want {
                problems.push(format!("{input}: want {want}, got {got}"));
            }
        }
        for problem in problems.iter().take(10) {
            eprintln!("{problem}");
        }
        assert!(
            problems.is_empty(),
            "{} of {} float reprs differ from json.dumps",
            problems.len(),
            rows.len()
        );
        assert!(
            rows.len() > 100,
            "float fixture looks truncated: {}",
            rows.len()
        );
    }
}
