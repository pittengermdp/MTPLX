//! Python's `json.dumps(value, sort_keys=True)` byte for byte: keys sorted,
//! non-ASCII escaped as `\uXXXX`, and `, ` / `: ` separators when compact
//! or a two-space indent when pretty.

use std::fmt::Write as _;

use serde_json::Value;

/// `json.dumps(value, sort_keys=True)`: one line, `", "` and `": "`.
#[must_use]
pub fn compact(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, None, 0, &mut out);
    out
}

/// `json.dumps(value, indent=2, sort_keys=True)`.
#[must_use]
pub fn pretty(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, Some(2), 0, &mut out);
    out
}

fn write_value(value: &Value, indent: Option<usize>, level: usize, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => write_string(text, out),
        Value::Array(items) => {
            let rows: Vec<&Value> = items.iter().collect();
            write_container(('[', ']'), &rows, indent, level, out, |item, out| {
                write_value(item, indent, level + 1, out);
            });
        }
        Value::Object(map) => {
            let mut rows: Vec<(&String, &Value)> = map.iter().collect();
            rows.sort_by(|left, right| left.0.cmp(right.0));
            write_container(('{', '}'), &rows, indent, level, out, |(key, item), out| {
                write_string(key, out);
                out.push_str(": ");
                write_value(item, indent, level + 1, out);
            });
        }
    }
}

/// An array or object: `rows` between `brackets`, one per line when
/// `indent` is set, each written by `write_row`.
fn write_container<T: Copy>(
    brackets: (char, char),
    rows: &[T],
    indent: Option<usize>,
    level: usize,
    out: &mut String,
    write_row: impl Fn(T, &mut String),
) {
    out.push(brackets.0);
    if rows.is_empty() {
        out.push(brackets.1);
        return;
    }
    for (index, row) in rows.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        match indent {
            Some(width) => {
                out.push('\n');
                out.push_str(&" ".repeat(width * (level + 1)));
            }
            None if index > 0 => out.push(' '),
            None => {}
        }
        write_row(*row, out);
    }
    if let Some(width) = indent {
        out.push('\n');
        out.push_str(&" ".repeat(width * level));
    }
    out.push(brackets.1);
}

/// A string as Python's `ensure_ascii` writes it: anything outside space
/// to `~` becomes `\uXXXX`, astral characters as surrogate pairs.
fn write_string(text: &str, out: &mut String) {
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
            ' '..='~' => out.push(ch),
            _ => {
                let mut units = [0u16; 2];
                for unit in ch.encode_utf16(&mut units) {
                    // Writing to a String cannot fail.
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn compact_matches_python_separators_and_sorts_keys() {
        let value = json!({"b": [1, 2.5, null], "a": {"z": true, "y": "x"}});
        assert_eq!(
            super::compact(&value),
            r#"{"a": {"y": "x", "z": true}, "b": [1, 2.5, null]}"#
        );
    }

    #[test]
    fn pretty_matches_python_indent_and_empty_containers() {
        let value = json!({"k": [], "a": {}, "n": [1]});
        assert_eq!(
            super::pretty(&value),
            "{\n  \"a\": {},\n  \"k\": [],\n  \"n\": [\n    1\n  ]\n}"
        );
    }

    #[test]
    fn non_ascii_and_controls_are_escaped_like_ensure_ascii() {
        let value = json!("é\u{1F600}\u{7f}\u{1}\"\\\n");
        let expected = [
            "\"",
            "\\u00e9",
            "\\ud83d\\ude00",
            "\\u007f",
            "\\u0001",
            "\\\"",
            "\\\\",
            "\\n\"",
        ];
        assert_eq!(super::compact(&value), expected.concat());
    }
}
