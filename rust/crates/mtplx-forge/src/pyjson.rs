//! Python's `json.dumps`, byte for byte, for the modes the forge writes.
//!
//! The Python forge writes run files and the final `config.json` with
//! `indent=2, sort_keys=True`, the safetensors index with `indent=4`, and the
//! n-gram sidecar header with `separators=(",", ":")`. `serde_json` cannot
//! reproduce those: it prints floats differently (`1e-6` against Python's
//! `1e-06`), has no `ensure_ascii` and no Python indent layout.

use std::fmt::Write as _;

use serde_json::Value;

/// The `json.dumps` options the forge uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dumps {
    /// `indent=`: `None` writes everything on one line.
    pub indent: Option<usize>,
    /// `sort_keys=`.
    pub sort_keys: bool,
    /// The first of `separators=`.
    pub item_separator: &'static str,
    /// The second of `separators=`.
    pub key_separator: &'static str,
    /// `ensure_ascii=`.
    pub ensure_ascii: bool,
}

impl Dumps {
    /// `json.dumps(value)`.
    pub const DEFAULT: Self = Self {
        indent: None,
        sort_keys: false,
        item_separator: ", ",
        key_separator: ": ",
        ensure_ascii: true,
    };

    /// `json.dumps(value, separators=(",", ":"))`.
    pub const COMPACT: Self = Self {
        indent: None,
        sort_keys: false,
        item_separator: ",",
        key_separator: ":",
        ensure_ascii: true,
    };

    /// `json.dumps(value, indent=n)`.
    #[must_use]
    pub const fn indent(n: usize) -> Self {
        Self {
            indent: Some(n),
            sort_keys: false,
            item_separator: ",",
            key_separator: ": ",
            ensure_ascii: true,
        }
    }

    /// The same options with `sort_keys=True`.
    #[must_use]
    pub const fn sorted(self) -> Self {
        Self {
            sort_keys: true,
            ..self
        }
    }

    /// The same options with `ensure_ascii` set.
    #[must_use]
    pub const fn ascii(self, ensure_ascii: bool) -> Self {
        Self {
            ensure_ascii,
            ..self
        }
    }

    /// Serialize `value` as Python's `json.dumps` does with these options.
    #[must_use]
    pub fn dumps(&self, value: &Value) -> String {
        let mut out = String::new();
        self.write(&mut out, value, 0);
        out
    }

    fn write(&self, out: &mut String, value: &Value, depth: usize) {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
            Value::Number(number) => {
                if number.is_f64() {
                    out.push_str(&float_repr(number.as_f64().unwrap_or(f64::NAN)));
                } else {
                    out.push_str(&number.to_string());
                }
            }
            Value::String(text) => self.write_str(out, text),
            Value::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (index, item) in items.iter().enumerate() {
                    self.separate(out, index, depth + 1);
                    self.write(out, item, depth + 1);
                }
                self.close(out, depth);
                out.push(']');
            }
            Value::Object(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                if self.sort_keys {
                    entries.sort_by(|a, b| a.0.cmp(b.0));
                }
                out.push('{');
                for (index, (key, item)) in entries.into_iter().enumerate() {
                    self.separate(out, index, depth + 1);
                    self.write_str(out, key);
                    out.push_str(self.key_separator);
                    self.write(out, item, depth + 1);
                }
                self.close(out, depth);
                out.push('}');
            }
        }
    }

    fn separate(&self, out: &mut String, index: usize, depth: usize) {
        if index > 0 {
            out.push_str(self.item_separator);
        }
        if let Some(width) = self.indent {
            out.push('\n');
            out.push_str(&" ".repeat(width * depth));
        }
    }

    fn close(&self, out: &mut String, depth: usize) {
        if let Some(width) = self.indent {
            out.push('\n');
            out.push_str(&" ".repeat(width * depth));
        }
    }

    fn write_str(&self, out: &mut String, text: &str) {
        out.push('"');
        for ch in text.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{8}' => out.push_str("\\b"),
                '\u{c}' => out.push_str("\\f"),
                c if u32::from(c) < 0x20 || (self.ensure_ascii && u32::from(c) >= 0x7f) => {
                    let mut units = [0u16; 2];
                    for unit in c.encode_utf16(&mut units) {
                        let _ = write!(out, "\\u{unit:04x}");
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }
}

/// Python's `repr(float)`: the shortest round-trip digits, laid out the way
/// Python lays them out (`1e-05`, `0.0001`, `1e+16`, `100.0`).
#[must_use]
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    let scientific = format!("{:e}", x.abs());
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let mut out = String::new();
    if x.is_sign_negative() {
        out.push('-');
    }
    if !(-4..16).contains(&exponent) {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let sign = if exponent < 0 { '-' } else { '+' };
        let _ = write!(out, "e{sign}{:02}", exponent.unsigned_abs());
        return out;
    }
    let decpt = exponent + 1;
    if decpt <= 0 {
        out.push_str("0.");
        out.push_str(&"0".repeat(decpt.unsigned_abs() as usize));
        out.push_str(&digits);
    } else {
        let decpt = decpt.unsigned_abs() as usize;
        if decpt >= digits.len() {
            out.push_str(&digits);
            out.push_str(&"0".repeat(decpt - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..decpt]);
            out.push('.');
            out.push_str(&digits[decpt..]);
        }
    }
    out
}

/// What the Python forge's `atomic_write_json` writes:
/// `json.dumps(value, indent=2, sort_keys=True) + "\n"`.
#[must_use]
pub fn atomic_json_text(value: &Value) -> String {
    let mut text = Dumps::indent(2).sorted().dumps(value);
    text.push('\n');
    text
}

/// Python's `round(x, 2)` for the finite values the forge rounds.
#[must_use]
pub fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

/// Python's `repr()` of a string: single quotes unless the text holds a
/// single quote and no double quote, with Python's escapes.
#[must_use]
pub fn py_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// An unsigned integer as the nearest float, as Python's `float()` rounds
/// it.
#[must_use]
pub fn float(value: u64) -> f64 {
    let high = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    let low = u32::try_from(value & 0xffff_ffff).unwrap_or(u32::MAX);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

/// A float with no fraction as an integer, as Python's `int()` reads it;
/// `None` for a fraction, a non-finite value or one outside `i64`.
#[must_use]
pub fn whole(value: f64) -> Option<i64> {
    if !value.is_finite() || value.fract() != 0.0 || value.abs() >= 9.2e18 {
        return None;
    }
    format!("{value:.0}").parse().ok()
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::{Dumps, atomic_json_text, float_repr};

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/pyjson_cases.json"))
            .expect("fixture parses")
    }

    fn value(fixture: &Value) -> Value {
        serde_json::from_str(fixture["value_json"].as_str().expect("value_json"))
            .expect("value parses")
    }

    fn case(name: &str, dumps: Dumps) {
        let fixture = fixture();
        let expected = fixture["cases"][name].as_str().expect("case");
        assert_eq!(dumps.dumps(&value(&fixture)), expected, "{name}");
    }

    #[test]
    fn indent2_sorted() {
        case("indent2_sorted", Dumps::indent(2).sorted());
    }

    #[test]
    fn indent4_ordered() {
        case("indent4_ordered", Dumps::indent(4));
    }

    #[test]
    fn compact_ordered() {
        case("compact_ordered", Dumps::COMPACT);
    }

    #[test]
    fn default_sorted() {
        case("default_sorted", Dumps::DEFAULT.sorted());
    }

    #[test]
    fn default_no_ascii() {
        case("default_no_ascii", Dumps::DEFAULT.ascii(false));
    }

    #[test]
    fn floats_match_python_repr() {
        let fixture = fixture();
        for pair in fixture["floats"].as_array().expect("floats") {
            let bits: u64 = pair[0].as_str().expect("bits").parse().expect("u64");
            assert_eq!(
                float_repr(f64::from_bits(bits)),
                pair[1].as_str().expect("repr")
            );
        }
        assert_eq!(float_repr(f64::NAN), "NaN");
        assert_eq!(float_repr(f64::NEG_INFINITY), "-Infinity");
    }

    #[test]
    fn atomic_text_is_indent2_sorted_with_newline() {
        let fixture = fixture();
        let expected = format!(
            "{}\n",
            fixture["cases"]["indent2_sorted"].as_str().expect("case")
        );
        assert_eq!(atomic_json_text(&value(&fixture)), expected);
    }
}
