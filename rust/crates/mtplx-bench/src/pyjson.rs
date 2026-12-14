//! Python's `json.dumps` as the bench commands call it: `indent=2,
//! sort_keys=True` for the reports `_print` writes, one line with sorted keys
//! for the `BenchmarkRecord` JSONL, one line in insertion order with
//! `ensure_ascii=False` for the AIME rows. Floats are written as Python's
//! `repr` writes them (`1e-05`, `57.0`, `1e+16`), which `serde_json` does not.

use std::fmt::Write as _;

use serde_json::{Map, Number, Value};

/// Python's `repr(x)` of a float, as `json.dumps` writes it: the shortest
/// digits that read back as `x`, in exponent form when the decimal point
/// falls more than 16 places right or 4 places left of the first digit;
/// `NaN`, `Infinity` and `-Infinity` for the others.
#[must_use]
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    // `{:e}` gives the shortest round-trip digits: `-1.2345e-7`, `0e0`.
    let scientific = format!("{x:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .unwrap_or((scientific.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa
        .strip_prefix('-')
        .map_or(("", mantissa), |rest| ("-", rest));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let decpt = exponent + 1;
    if decpt <= -4 || decpt > 16 {
        let (first, rest) = digits.split_at(1);
        let fraction = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        return format!(
            "{sign}{first}{fraction}e{exp_sign}{:02}",
            exponent.unsigned_abs()
        );
    }
    let count = i32::try_from(digits.len()).unwrap_or(i32::MAX);
    // The decimal point's distance from the digits: at most a few hundred.
    let width = |n: i32| usize::try_from(n.unsigned_abs()).unwrap_or(0);
    if decpt <= 0 {
        let zeros = "0".repeat(width(decpt));
        format!("{sign}0.{zeros}{digits}")
    } else if decpt >= count {
        let zeros = "0".repeat(width(decpt - count));
        format!("{sign}{digits}{zeros}.0")
    } else {
        let (whole, fraction) = digits.split_at(width(decpt));
        format!("{sign}{whole}.{fraction}")
    }
}

/// `json.dumps(value, indent=2, sort_keys=True)`: what `_print` writes.
#[must_use]
pub fn pretty(value: &Value) -> String {
    let mut out = String::new();
    Writer {
        indent: Some(2),
        sort_keys: true,
        ensure_ascii: true,
    }
    .value(&mut out, value, 0);
    out
}

/// `json.dumps(value, sort_keys=True)`: one line, `", "` and `": "`.
#[must_use]
pub fn line_sorted(value: &Value) -> String {
    let mut out = String::new();
    Writer {
        indent: None,
        sort_keys: true,
        ensure_ascii: true,
    }
    .value(&mut out, value, 0);
    out
}

/// `json.dumps(value, ensure_ascii=False)`: one line, keys in insertion order,
/// non-ASCII characters as they are.
#[must_use]
pub fn line_raw(value: &Value) -> String {
    let mut out = String::new();
    Writer {
        indent: None,
        sort_keys: false,
        ensure_ascii: false,
    }
    .value(&mut out, value, 0);
    out
}

/// A JSON number as Python writes it: an integer as it is, a float as its
/// `repr`.
#[must_use]
pub fn number(number: &Number) -> String {
    if let Some(n) = number.as_i64() {
        n.to_string()
    } else if let Some(n) = number.as_u64() {
        n.to_string()
    } else {
        float_repr(number.as_f64().unwrap_or(f64::NAN))
    }
}

/// A JSON string literal as `json.dumps` writes it.
#[must_use]
pub fn string(text: &str, ensure_ascii: bool) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    push_string(&mut out, text, ensure_ascii);
    out
}

fn push_string(out: &mut String, text: &str, ensure_ascii: bool) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            // `ensure_ascii` escapes everything outside `' '..='~'`, DEL included.
            c if u32::from(c) < 0x20 || (ensure_ascii && !(' '..='~').contains(&c)) => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    // Writing into a `String` cannot fail.
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct Writer {
    indent: Option<usize>,
    sort_keys: bool,
    ensure_ascii: bool,
}

impl Writer {
    fn value(&self, out: &mut String, value: &Value, level: usize) {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Number(n) => out.push_str(&number(n)),
            Value::String(text) => push_string(out, text, self.ensure_ascii),
            Value::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    self.separator(out, index == 0, level + 1);
                    self.value(out, item, level + 1);
                }
                self.close(out, level);
                out.push(']');
            }
            Value::Object(map) => self.object(out, map, level),
        }
    }

    fn object(&self, out: &mut String, map: &Map<String, Value>, level: usize) {
        if map.is_empty() {
            out.push_str("{}");
            return;
        }
        let mut entries: Vec<(&String, &Value)> = map.iter().collect();
        if self.sort_keys {
            // Python orders `str` keys by code point, the order of their
            // UTF-8 bytes.
            entries.sort_by(|a, b| a.0.cmp(b.0));
        }
        out.push('{');
        for (index, (key, item)) in entries.into_iter().enumerate() {
            self.separator(out, index == 0, level + 1);
            push_string(out, key, self.ensure_ascii);
            out.push_str(": ");
            self.value(out, item, level + 1);
        }
        self.close(out, level);
        out.push('}');
    }

    /// What goes before an item: `", "` on one line; `","` (not before the
    /// first), a newline and the item's indent with `indent`.
    fn separator(&self, out: &mut String, first: bool, level: usize) {
        match self.indent {
            None => {
                if !first {
                    out.push_str(", ");
                }
            }
            Some(width) => {
                if !first {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&" ".repeat(width * level));
            }
        }
    }

    /// What goes before a closing bracket: a newline and the container's
    /// indent with `indent`, nothing on one line.
    fn close(&self, out: &mut String, level: usize) {
        if let Some(width) = self.indent {
            out.push('\n');
            out.push_str(&" ".repeat(width * level));
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::{float_repr, line_raw, line_sorted, pretty};

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/python/pyjson.json"))
            .expect("pyjson fixture is JSON")
    }

    #[test]
    fn every_recorded_float_repr_matches_python() {
        let fixture = fixture();
        let pairs = fixture["float_repr"].as_array().expect("float_repr list");
        assert!(!pairs.is_empty());
        for pair in pairs {
            let x = pair[0].as_f64().expect("a float");
            let expected = pair[1].as_str().expect("its repr");
            assert_eq!(float_repr(x), expected, "repr of {x:?}");
        }
    }

    #[test]
    fn every_recorded_dump_matches_python() {
        let fixture = fixture();
        let cases = fixture["cases"].as_array().expect("cases list");
        assert!(!cases.is_empty());
        for case in cases {
            let value = &case["value"];
            assert_eq!(
                pretty(value),
                case["pretty"].as_str().unwrap(),
                "pretty {value}"
            );
            assert_eq!(
                line_sorted(value),
                case["line_sorted"].as_str().unwrap(),
                "line_sorted {value}"
            );
            assert_eq!(
                line_raw(value),
                case["line_raw"].as_str().unwrap(),
                "line_raw {value}"
            );
        }
    }

    #[test]
    fn non_finite_floats_are_written_as_python_writes_them() {
        assert_eq!(float_repr(f64::NAN), "NaN");
        assert_eq!(float_repr(f64::INFINITY), "Infinity");
        assert_eq!(float_repr(f64::NEG_INFINITY), "-Infinity");
    }
}
