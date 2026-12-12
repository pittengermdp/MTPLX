//! Python's `json.dumps` and `str()` for the texts the bridges write into a
//! prompt: `", "` between items and `": "` after keys, optionally sorted
//! keys and `\uXXXX` escapes for every non-ASCII character.

use std::fmt::Write as _;
use std::io;

use serde::Serialize;
use serde_json::Value;
use serde_json::ser::Formatter;

use crate::request::py_repr;

struct PythonFormatter;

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
}

/// `value` with every object's keys sorted, as `sort_keys=True` writes them.
#[must_use]
pub fn sorted(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_unstable();
            Value::Object(
                keys.into_iter()
                    .map(|key| (key.clone(), sorted(&map[key])))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(sorted).collect()),
        other => other.clone(),
    }
}

/// Every non-ASCII character of `text` as `\uXXXX` (a surrogate pair above
/// U+FFFF), as `ensure_ascii=True` writes them.
#[must_use]
pub fn ascii_escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                // Writing into a `String` cannot fail.
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out
}

/// `json.dumps(value, sort_keys=sort_keys, ensure_ascii=ensure_ascii)`.
#[must_use]
pub fn dumps(value: &Value, sort_keys: bool, ensure_ascii: bool) -> String {
    let owned;
    let value = if sort_keys {
        owned = sorted(value);
        &owned
    } else {
        value
    };
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, PythonFormatter);
    // Writing a `Value` into a `Vec` cannot fail.
    if value.serialize(&mut serializer).is_err() {
        return String::new();
    }
    let text = String::from_utf8(out).unwrap_or_default();
    if ensure_ascii {
        ascii_escaped(&text)
    } else {
        text
    }
}

/// Python's `str()` of a JSON value: a string as it is, `True`/`False`,
/// `None`, numbers as JSON writes them, and containers as their `repr`.
#[must_use]
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_value_repr(other),
    }
}

/// Python's `repr()` of a JSON value.
#[must_use]
pub fn py_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => py_repr(text),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(py_value_repr)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, item)| format!("{}: {}", py_repr(key), py_value_repr(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `str(value or "")`: the empty string for a falsy value, else `str()`.
#[must_use]
pub fn str_or_empty(value: Option<&Value>) -> String {
    match value {
        None => String::new(),
        Some(value) if !crate::request::truthy(value) => String::new(),
        Some(value) => py_str(value),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{dumps, py_str};

    #[test]
    fn writes_as_python_does() {
        let value = json!({"b": [1, "ü"], "a": {"y": true, "x": null}});
        assert_eq!(
            dumps(&value, true, true),
            r#"{"a": {"x": null, "y": true}, "b": [1, "\u00fc"]}"#
        );
        assert_eq!(
            dumps(&value, false, false),
            r#"{"b": [1, "ü"], "a": {"y": true, "x": null}}"#
        );
        assert_eq!(dumps(&json!("😀"), false, true), r#""\ud83d\ude00""#);
        assert_eq!(py_str(&json!({"k": [true, null]})), "{'k': [True, None]}");
    }
}
