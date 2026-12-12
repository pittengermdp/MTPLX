//! `json.dumps(value, ensure_ascii=False)` as Python writes it: `", "`
//! between items and `": "` after keys, keys in their given order.

use std::io;

use serde::Serialize;
use serde_json::ser::Formatter;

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
    use super::dumps;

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
}
