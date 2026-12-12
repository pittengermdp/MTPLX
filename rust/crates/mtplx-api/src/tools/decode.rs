//! Argument values as the model wrote them: Python's
//! `decode_escaped_tool_text` and `_decode_xml_parameter_value` (exact
//! mode), `omlx_bridge/tool_calling.py:35-53` and `:208-241`.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

/// `_XML_ENTITY_RE`, anchored where Python calls `.match` at a position.
static ENTITY_AT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^&(?:amp|lt|gt|quot|apos|#[0-9]+|#[xX][0-9a-fA-F]+);").expect("a fixed pattern")
});
/// The same entities, for replacing them.
static ENTITY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"&(?:(amp|lt|gt|quot|apos)|#([0-9]+)|#[xX]([0-9a-fA-F]+));")
        .expect("a fixed pattern")
});

/// `html._invalid_charrefs` for 0x80-0x9F: the Windows-1252 reading, or the
/// code point itself where Windows-1252 has none.
const WINDOWS_1252: [char; 32] = [
    '€', '\u{81}', '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', '\u{8d}', 'Ž', '\u{8f}',
    '\u{90}', '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', '\u{9d}', 'ž', 'Ÿ',
];

/// `html._replace_charref` for a numeric reference: `None` when the
/// reference is removed.
fn charref(number: Option<u32>) -> Option<char> {
    let Some(number) = number else {
        // Too long for u32: above U+10FFFF.
        return Some('\u{fffd}');
    };
    match number {
        0 | 0xd800..=0xdfff | 0x11_0000.. => return Some('\u{fffd}'),
        0x0d => return Some('\r'),
        0x80..=0x9f => return WINDOWS_1252.get((number - 0x80) as usize).copied(),
        _ => {}
    }
    let removed = matches!(number, 0x01..=0x08 | 0x0b | 0x0e..=0x1f | 0x7f | 0xfdd0..=0xfdef)
        || number & 0xfffe == 0xfffe;
    if removed {
        None
    } else {
        char::from_u32(number)
    }
}

/// A value the model wrote XML-escaped, decoded; any other value as it is.
/// A value counts as escaped only when it has no raw `<` or `>` and every
/// `&` begins an entity.
#[must_use]
pub fn decode_escaped_tool_text(text: &str) -> String {
    if !text.contains('&') || text.contains('<') || text.contains('>') {
        return text.to_owned();
    }
    if text
        .match_indices('&')
        .any(|(at, _)| !ENTITY_AT.is_match(&text[at..]))
    {
        return text.to_owned();
    }
    ENTITY
        .replace_all(text, |caps: &regex::Captures<'_>| {
            if let Some(name) = caps.get(1) {
                return match name.as_str() {
                    "amp" => "&",
                    "lt" => "<",
                    "gt" => ">",
                    "quot" => "\"",
                    _ => "'",
                }
                .to_owned();
            }
            let number = caps.get(2).map_or_else(
                || {
                    caps.get(3)
                        .and_then(|hex| u32::from_str_radix(hex.as_str(), 16).ok())
                },
                |decimal| decimal.as_str().parse().ok(),
            );
            charref(number).map(String::from).unwrap_or_default()
        })
        .into_owned()
}

/// A `<parameter=k>` value: a string where the schema types it only as
/// `string` or `null` (untrimmed); otherwise trimmed and read as JSON, kept
/// as the untrimmed text when it is not JSON.
#[must_use]
pub fn decode_parameter_value(value: &str, schema: Option<&Map<String, Value>>) -> Value {
    let types: Vec<String> = match schema.and_then(|s| s.get("type")) {
        Some(Value::String(one)) => vec![one.clone()],
        Some(Value::Array(many)) => many
            .iter()
            .map(|item| {
                item.as_str()
                    .map_or_else(|| item.to_string(), str::to_owned)
            })
            .collect(),
        _ => Vec::new(),
    };
    if !types.is_empty() && types.iter().all(|t| t == "string" || t == "null") {
        return Value::String(decode_escaped_tool_text(value));
    }
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Value::String(if types.is_empty() {
            value.to_owned()
        } else {
            String::new()
        });
    }
    serde_json::from_str(&decode_escaped_tool_text(trimmed))
        .unwrap_or_else(|_| Value::String(decode_escaped_tool_text(value)))
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{decode_escaped_tool_text, decode_parameter_value};

    #[test]
    fn escaped_text_decodes_only_when_wholly_escaped() {
        // Measured on Python's decode_escaped_tool_text.
        assert_eq!(decode_escaped_tool_text("pwd &amp;&amp; ls"), "pwd && ls");
        assert_eq!(decode_escaped_tool_text("a &lt; b & c"), "a &lt; b & c");
        assert_eq!(decode_escaped_tool_text("<b>&amp;</b>"), "<b>&amp;</b>");
        assert_eq!(
            decode_escaped_tool_text("&#128;&#0;&#x1;&#55296;&#65;"),
            "€\u{fffd}\u{fffd}A"
        );
        assert_eq!(decode_escaped_tool_text("&quot;&apos;&#x41;"), "\"'A");
        assert_eq!(
            decode_escaped_tool_text("&#65534;x&#99999999999;"),
            "x\u{fffd}"
        );
    }

    #[test]
    fn values_follow_their_schema() {
        let string = json!({"type": "string"});
        let integer = json!({"type": "integer"});
        let schema = |v: &Value| v.as_object().cloned();
        assert_eq!(
            decode_parameter_value(" 50 \n", schema(&string).as_ref()),
            json!(" 50 \n")
        );
        assert_eq!(
            decode_parameter_value(" 50 ", schema(&integer).as_ref()),
            json!(50)
        );
        assert_eq!(
            decode_parameter_value("  ", schema(&integer).as_ref()),
            json!("")
        );
        assert_eq!(decode_parameter_value("  ", None), json!("  "));
        assert_eq!(
            decode_parameter_value("keep me\n", None),
            json!("keep me\n")
        );
        assert_eq!(decode_parameter_value("3", None), json!(3));
        assert_eq!(
            decode_parameter_value("x &amp; y", schema(&integer).as_ref()),
            json!("x & y")
        );
    }
}
