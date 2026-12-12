//! The `<tool_call>` block parser: Python's `_parse_xml_tool_calls` and the
//! payload parsers it tries (`omlx_bridge/tool_calling.py:122-383`).

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};

use super::ToolSpecs;
use super::decode::decode_parameter_value;
use crate::chat::ToolCall;
use crate::request::truthy;

fn compile(pattern: &str) -> Regex {
    Regex::new(pattern).expect("a fixed pattern compiles")
}

static BLOCK: LazyLock<Regex> =
    LazyLock::new(|| compile(r"(?s)<tool_call>\s*(.*?)\s*</tool_call>"));
static WHOLE_BLOCK: LazyLock<Regex> = LazyLock::new(|| compile(r"(?s)<tool_call>.*?</tool_call>"));
static BARE: LazyLock<Regex> =
    LazyLock::new(|| compile(r"(?s)^([A-Za-z_][\w.-]*)\s*(?:\((.*)\)|:\s*(\{.*\})|(\{.*\}))\s*$"));
static FUNCTION_EQ: LazyLock<Regex> =
    LazyLock::new(|| compile(r"(?s)^<function=([^>\s]+)>\s*(.*?)\s*</function>"));
static FUNCTION_NAME: LazyLock<Regex> =
    LazyLock::new(|| compile(r#"(?s)^<function\s+name="([^"]+)">\s*(.*?)\s*</function>"#));
static PARAMETER_EQ: LazyLock<Regex> =
    LazyLock::new(|| compile(r"(?s)<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>"));
static PARAMETER_NAME: LazyLock<Regex> =
    LazyLock::new(|| compile(r#"(?s)<parameter\s+name="([^"]+)">\n?(.*?)\n?</parameter>"#));
static INVOKE: LazyLock<Regex> =
    LazyLock::new(|| compile(r#"(?s)^<invoke\s+name="([^"]+)">\s*(.*?)\s*</invoke>"#));
static INVOKE_PARAMETER: LazyLock<Regex> =
    LazyLock::new(|| compile(r#"(?s)<parameter\s+name="([^"]+)">\s*(.*?)\s*</parameter>"#));
static POOLSIDE_NAME: LazyLock<Regex> = LazyLock::new(|| compile(r"^\s*([A-Za-z_][\w.-]*)"));
static POOLSIDE_PAIR: LazyLock<Regex> = LazyLock::new(|| {
    compile(r"(?s)<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>")
});

/// `_serialize_tool_call_arguments`: an object serialized; a string that
/// parses as an object, that object; anything else `{}`.
fn serialize_arguments(arguments: &Value) -> String {
    let object = match arguments {
        Value::Object(_) => Some(arguments.clone()),
        Value::String(text) => serde_json::from_str::<Value>(text)
            .ok()
            .filter(Value::is_object),
        _ => None,
    };
    object.map_or_else(|| "{}".to_owned(), |o| o.to_string())
}

/// `_tool_call`: a call with the bridge's 8-hex id.
fn tool_call(name: &str, arguments: &Value) -> ToolCall {
    ToolCall {
        id: format!("call_{}", crate::ids::random_hex(8)),
        name: name.to_owned(),
        arguments: serialize_arguments(arguments),
    }
}

/// Python's `str(value)` for a name: the text of a string, else its JSON.
fn name_text(value: &Value) -> String {
    value
        .as_str()
        .map_or_else(|| value.to_string(), str::to_owned)
}

/// The first truthy value among `keys` of `object` (Python's `a or b or c`).
fn first_truthy<'a>(object: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter()
        .filter_map(|key| object.get(*key))
        .find(|value| truthy(value))
}

/// `d.get(k1, d.get(k2, d.get(k3, {})))`: the first key present, even null.
fn first_present<'a>(object: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|key| object.get(*key))
}

/// `_coerce_json_tool_payload`.
fn coerce_json(parsed: &Value) -> Option<ToolCall> {
    let empty = Value::Object(Map::new());
    match parsed {
        Value::Array(items) => items.iter().find_map(coerce_json),
        Value::Object(object) => {
            if let Some(Value::Object(function)) = object.get("function")
                && let Some(name) = first_truthy(function, &["name", "tool", "function"])
            {
                let arguments =
                    first_present(function, &["arguments", "args", "parameters"]).unwrap_or(&empty);
                return Some(tool_call(&name_text(name), arguments));
            }
            let name = first_truthy(object, &["name", "tool", "function", "call"])?;
            let arguments =
                first_present(object, &["arguments", "args", "parameters"]).unwrap_or(&empty);
            Some(tool_call(&name_text(name), arguments))
        }
        _ => None,
    }
}

/// `_parse_bare_tool_payload`: `name(args)`, `name: {..}` or `name {..}`.
fn parse_bare(content: &str) -> Option<ToolCall> {
    let caps = BARE.captures(content.trim())?;
    let name = caps.get(1)?.as_str();
    let raw = (2..=4)
        .filter_map(|group| caps.get(group))
        .map(|m| m.as_str())
        .find(|text| !text.is_empty())
        .unwrap_or("{}");
    let arguments = serde_json::from_str(raw).unwrap_or_else(|_| {
        let mut object = Map::new();
        object.insert("_raw".into(), Value::String(raw.to_owned()));
        Value::Object(object)
    });
    Some(tool_call(name, &arguments))
}

/// A JSON value, else the text as a string.
fn json_or_text(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()))
}

/// What one block's `<function=..>` or `<invoke ..>` parse came to.
enum Block {
    Call(ToolCall),
    /// The block is malformed in a way that drops every call.
    Fatal(String),
    /// The block matched none of the dialects.
    Unrecognized,
}

fn parse_function(content: &str, tools: &ToolSpecs) -> Option<Block> {
    let caps = FUNCTION_EQ
        .captures(content)
        .or_else(|| FUNCTION_NAME.captures(content))?;
    let name = caps.get(1).map_or("", |m| m.as_str());
    let body = caps.get(2).map_or("", |m| m.as_str());
    let mut params = Map::new();
    for pattern in [&*PARAMETER_EQ, &*PARAMETER_NAME] {
        for param in pattern.captures_iter(body) {
            let key = param.get(1).map_or("", |m| m.as_str());
            let value = param.get(2).map_or("", |m| m.as_str());
            params.insert(
                key.to_owned(),
                decode_parameter_value(value, tools.parameter_schema(name, key)),
            );
        }
    }
    if params.is_empty() {
        let body = body.trim();
        if !body.is_empty() {
            let parsed = body
                .starts_with('{')
                .then(|| serde_json::from_str::<Value>(body).ok())
                .flatten();
            match parsed {
                Some(Value::Object(object)) => params = object,
                _ => {
                    return Some(Block::Fatal(format!(
                        "tool '{name}' contains unwrapped parameter text"
                    )));
                }
            }
        }
    }
    Some(Block::Call(tool_call(name, &Value::Object(params))))
}

fn parse_invoke(content: &str) -> Option<Block> {
    let caps = INVOKE.captures(content)?;
    let name = caps.get(1).map_or("", |m| m.as_str());
    let body = caps.get(2).map_or("", |m| m.as_str());
    let mut params = Map::new();
    for param in INVOKE_PARAMETER.captures_iter(body) {
        let key = param.get(1).map_or("", |m| m.as_str());
        let value = param.get(2).map_or("", |m| m.as_str()).trim();
        params.insert(key.to_owned(), json_or_text(value));
    }
    if params.is_empty() && !body.trim().is_empty() {
        return Some(Block::Fatal(format!(
            "tool '{name}' contains unwrapped parameter text"
        )));
    }
    Some(Block::Call(tool_call(name, &Value::Object(params))))
}

/// The Poolside dialect: `name<arg_key>k</arg_key><arg_value>v</arg_value>..`.
fn parse_poolside(content: &str) -> Option<Block> {
    let found = POOLSIDE_NAME.captures(content)?;
    let whole = found.get(0)?;
    let name = found.get(1).map_or("", |m| m.as_str());
    let body = &content[whole.end()..];
    let pairs: Vec<regex::Captures<'_>> = POOLSIDE_PAIR.captures_iter(body).collect();
    if pairs.is_empty() {
        return None;
    }
    let mut params = Map::new();
    let mut residue = String::new();
    let mut cursor = 0;
    let mut valid = true;
    for pair in &pairs {
        let key = pair.get(1).map_or("", |m| m.as_str()).trim();
        if key.is_empty() || params.contains_key(key) {
            valid = false;
            break;
        }
        let value = pair.get(2).map_or("", |m| m.as_str()).trim();
        params.insert(key.to_owned(), json_or_text(value));
        let span = pair.get(0).map_or(cursor..cursor, |m| m.range());
        residue.push_str(&body[cursor..span.start]);
        cursor = span.end;
    }
    residue.push_str(&body[cursor..]);
    if valid && residue.trim().is_empty() {
        return Some(Block::Call(tool_call(name, &Value::Object(params))));
    }
    Some(Block::Fatal(format!(
        "tool '{name}' contains malformed Poolside arguments"
    )))
}

fn parse_block(content: &str, tools: &ToolSpecs) -> Block {
    if let Some(call) = serde_json::from_str::<Value>(content)
        .ok()
        .and_then(|parsed| coerce_json(&parsed))
    {
        return Block::Call(call);
    }
    if let Some(call) = parse_bare(content) {
        return Block::Call(call);
    }
    parse_function(content, tools)
        .or_else(|| parse_invoke(content))
        .or_else(|| parse_poolside(content))
        .unwrap_or(Block::Unrecognized)
}

/// `_parse_xml_tool_calls`: the calls of every `<tool_call>` block, the text
/// with the blocks removed (trimmed), and the reason when no call parsed.
/// A block no dialect reads sets the reason and the parse goes on; a block
/// that is malformed in a known dialect drops every call.
pub fn parse_blocks(text: &str, tools: &ToolSpecs) -> (String, Vec<ToolCall>, Option<String>) {
    let mut calls = Vec::new();
    let mut reason = None;
    for caps in BLOCK.captures_iter(text) {
        let content = caps.get(1).map_or("", |m| m.as_str()).trim();
        match parse_block(content, tools) {
            Block::Call(call) => calls.push(call),
            Block::Fatal(why) => {
                reason = Some(why);
                calls.clear();
                break;
            }
            Block::Unrecognized => reason = Some("unrecognized <tool_call> payload".to_owned()),
        }
    }
    if calls.is_empty() {
        return (text.to_owned(), calls, reason);
    }
    let cleaned = WHOLE_BLOCK.replace_all(text, "");
    (cleaned.trim().to_owned(), calls, None)
}
