//! The Anthropic `/v1/messages` adapter: a Messages request translated into
//! one chat request, as `openai.py:_anthropic_to_chat_request` does it, for
//! `/v1/messages` and `/v1/messages/count_tokens`. The answer side is
//! [`crate::messages_reply`].

use regex::Regex;
use serde_json::{Map, Value, json};

use crate::ApiError;
use crate::ids::random_hex;
use crate::pyjson::{dumps, py_str, str_or_empty};
use crate::request::{float_field, int_field, str_field};

/// Server-side tool types this server cannot run; they are dropped.
const SERVER_SIDE_PREFIXES: [&str; 6] = [
    "web_search_",
    "code_execution_",
    "bash_",
    "text_editor_",
    "computer_",
    TOOL_SEARCH_PREFIX,
];

/// The API's own tool search: declaring it keeps every tool up front.
const TOOL_SEARCH_PREFIX: &str = "tool_search_tool_";

/// The chat request a Messages request becomes.
#[derive(Debug, Clone, PartialEq)]
pub struct Translation {
    /// The chat request body (a JSON object), as the chat route reads it.
    pub chat: Value,
    /// Tools declared with `defer_loading: true` that stay out of the
    /// prompt, sorted.
    pub deferred: Vec<String>,
    /// Deferred tools a `tool_reference` block loaded, in first-reference
    /// order, no repeats.
    pub loaded: Vec<String>,
}

/// Python's `str.splitlines()`.
fn split_lines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let breaks = matches!(
            c,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if !breaks {
            continue;
        }
        lines.push(&text[start..at]);
        start = at + c.len_utf8();
        if c == '\r'
            && let Some(&(next_at, '\n')) = chars.peek()
        {
            chars.next();
            start = next_at + 1;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// `str(block.get(key, ""))`: missing is empty, `None` is `"None"`.
fn get_str(block: &Map<String, Value>, key: &str) -> String {
    block.get(key).map(py_str).unwrap_or_default()
}

/// `_anthropic_content_to_text`.
fn content_to_text(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => items.iter().map(block_to_text).collect(),
        Some(Value::Object(block)) => {
            if block.get("type") == Some(&json!("text")) || block.contains_key("text") {
                get_str(block, "text")
            } else {
                dumps(&Value::Object(block.clone()), true, true)
            }
        }
        Some(other) => py_str(other),
    }
}

fn block_to_text(item: &Value) -> String {
    let Value::Object(block) = item else {
        return py_str(item);
    };
    let kind = str_or_empty(block.get("type"));
    if kind == "text" || block.contains_key("text") {
        get_str(block, "text")
    } else if kind == "thinking" {
        get_str(block, "thinking")
    } else if kind == "tool_use" {
        String::new()
    } else if kind == "tool_result" {
        content_to_text(block.get("content"))
    } else {
        dumps(item, true, true)
    }
}

/// `_anthropic_image_block_to_openai_part`.
fn image_part(block: &Value) -> Option<Value> {
    let block = block.as_object()?;
    if str_or_empty(block.get("type")) != "image" {
        return None;
    }
    let source = block.get("source")?.as_object()?;
    let url = match str_or_empty(source.get("type")).as_str() {
        "base64" => {
            let data = source.get("data")?.as_str().filter(|d| !d.is_empty())?;
            let media = source
                .get("media_type")
                .filter(|v| crate::request::truthy(v))
                .map_or_else(|| "image/png".to_owned(), py_str);
            format!("data:{media};base64,{data}")
        }
        "url" => source
            .get("url")?
            .as_str()
            .filter(|u| !u.is_empty())?
            .to_owned(),
        _ => return None,
    };
    Some(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// `_anthropic_content_blocks`.
fn content_blocks(content: Option<&Value>) -> Vec<Value> {
    match content {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(other) => vec![json!({"type": "text", "text": other})],
    }
}

/// `_anthropic_content_to_chat_content`: text, or chat parts when images
/// are present.
fn content_to_chat(content: Option<&Value>) -> Value {
    let mut parts: Vec<Value> = Vec::new();
    let mut run = String::new();
    let mut saw_image = false;
    for block in content_blocks(content) {
        let Some(part) = image_part(&block) else {
            run.push_str(&block_to_text(&block));
            continue;
        };
        saw_image = true;
        if !run.is_empty() {
            parts.push(json!({"type": "text", "text": std::mem::take(&mut run)}));
        }
        parts.push(part);
    }
    if !saw_image {
        return Value::String(content_to_text(content));
    }
    if !run.is_empty() {
        parts.push(json!({"type": "text", "text": run}));
    }
    Value::Array(parts)
}

/// `_anthropic_filter_system_text`: billing-header lines dropped.
fn filter_system_text(text: &str) -> String {
    split_lines(text)
        .into_iter()
        .filter(|line| {
            !line
                .trim()
                .to_lowercase()
                .starts_with("x-anthropic-billing-header:")
        })
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_owned()
}

/// `_anthropic_system_to_text`.
fn system_to_text(system: Option<&Value>) -> String {
    match system {
        None | Some(Value::Null) => String::new(),
        Some(Value::Array(blocks)) => blocks
            .iter()
            .map(|block| match block {
                Value::Object(_) => filter_system_text(&block_to_text(block)),
                other => filter_system_text(&py_str(other)),
            })
            .filter(|text| !text.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n")
            .trim()
            .to_owned(),
        Some(other) => filter_system_text(&content_to_text(Some(other))),
    }
}

/// `_json_object_string`: a tool call's input as compact JSON.
fn json_object_string(value: Option<&Value>, context: &str) -> Result<String, ApiError> {
    let protocol =
        |text: &str| ApiError::http(422, format!("malformed tool_call: {context} {text}"));
    let parsed = match value {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(text)) => {
            let text = text.trim();
            if text.is_empty() {
                json!({})
            } else {
                serde_json::from_str(text).map_err(|_| protocol("arguments are not valid JSON"))?
            }
        }
        Some(other) => other.clone(),
    };
    if !parsed.is_object() {
        return Err(protocol("arguments must be a JSON object"));
    }
    Ok(parsed.to_string())
}

/// `_anthropic_tool_use_to_openai`.
fn tool_use_to_openai(block: &Map<String, Value>) -> Result<Value, ApiError> {
    let name = str_or_empty(block.get("name")).trim().to_owned();
    if name.is_empty() {
        return Err(ApiError::bad_request("tool_use block is missing a name"));
    }
    let id = block
        .get("id")
        .filter(|v| crate::request::truthy(v))
        .map_or_else(|| format!("call_{}", random_hex(24)), py_str);
    let arguments = json_object_string(block.get("input"), &format!("tool_use '{name}'"))?;
    Ok(json!({
        "id": id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }))
}

/// `_is_anthropic_client_metadata_block`: a text block that is one
/// client tag and nothing else (`<system-reminder>...</system-reminder>`).
fn is_client_metadata(block: &Value) -> bool {
    let Some(block) = block.as_object() else {
        return false;
    };
    if str_or_empty(block.get("type")) != "text" {
        return false;
    }
    let text = str_or_empty(block.get("text"));
    let text = text.trim();
    let open = Regex::new(r"^<([A-Za-z][\w.-]*)>").expect("a valid regex");
    let Some(captures) = open.captures(text) else {
        return false;
    };
    let close = format!("</{}>", &captures[1]);
    text.len() >= captures[0].len() + close.len() && text.ends_with(&close)
}

/// `_fold_metadata_into_tool_message`.
fn fold_into_tool_message(message: &mut Map<String, Value>, blocks: &[Value]) {
    let extra = blocks
        .iter()
        .map(|block| {
            block
                .as_object()
                .map(|b| str_or_empty(b.get("text")).trim().to_owned())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let folded = match message.get("content") {
        Some(Value::Array(parts)) => {
            let mut parts = parts.clone();
            parts.push(json!({"type": "text", "text": format!("\n\n{extra}")}));
            Value::Array(parts)
        }
        content => {
            let base = match content {
                Some(Value::String(text)) => text.clone(),
                None | Some(Value::Null) => String::new(),
                Some(other) => py_str(other),
            };
            Value::String(if base.is_empty() {
                extra
            } else {
                format!("{base}\n\n{extra}")
            })
        }
    };
    message.insert("content".into(), folded);
}

fn chat_message(role: &str, content: Value) -> Map<String, Value> {
    let mut message = Map::new();
    message.insert("role".into(), json!(role));
    message.insert("content".into(), content);
    message
}

/// `_anthropic_message_to_chat_messages`.
fn message_to_chat(
    role: &str,
    content: Option<&Value>,
    fold_client_metadata: bool,
) -> Result<Vec<Map<String, Value>>, ApiError> {
    let role = role.trim().to_lowercase();
    if role == "assistant" {
        let mut text = String::new();
        let mut thinking = String::new();
        let mut calls: Vec<Value> = Vec::new();
        for block in content_blocks(content) {
            match &block {
                Value::Object(object) => match str_or_empty(object.get("type")).as_str() {
                    "tool_use" => calls.push(tool_use_to_openai(object)?),
                    "thinking" => thinking.push_str(&str_or_empty(object.get("thinking"))),
                    _ => text.push_str(&block_to_text(&block)),
                },
                other => text.push_str(&py_str(other)),
            }
        }
        let mut message = chat_message("assistant", Value::String(text));
        if !calls.is_empty() {
            message.insert("tool_calls".into(), Value::Array(calls));
        }
        let thinking = thinking.trim();
        if !thinking.is_empty() {
            message.insert("reasoning_content".into(), json!(thinking));
        }
        return Ok(vec![message]);
    }
    if role != "user" {
        let role = if role.is_empty() { "user" } else { &role };
        return Ok(vec![chat_message(role, content_to_chat(content))]);
    }
    let mut messages: Vec<Map<String, Value>> = Vec::new();
    let mut pending: Vec<Value> = Vec::new();
    for block in content_blocks(content) {
        let is_result = block
            .as_object()
            .is_some_and(|b| str_or_empty(b.get("type")) == "tool_result");
        if !is_result {
            pending.push(block);
            continue;
        }
        if !pending.is_empty() {
            let blocks = Value::Array(std::mem::take(&mut pending));
            messages.push(chat_message("user", content_to_chat(Some(&blocks))));
        }
        let object = block.as_object().expect("a tool_result block is an object");
        let call_id = str_or_empty(object.get("tool_use_id"));
        let call_id = if call_id.is_empty() {
            str_or_empty(object.get("id"))
        } else {
            call_id
        };
        let call_id = call_id.trim().to_owned();
        if call_id.is_empty() {
            return Err(ApiError::bad_request(
                "tool_result block is missing tool_use_id",
            ));
        }
        let mut message = chat_message("tool", content_to_chat(object.get("content")));
        message.insert("tool_call_id".into(), json!(call_id));
        messages.push(message);
    }
    if fold_client_metadata
        && !pending.is_empty()
        && messages.last().is_some_and(|m| m["role"] == "tool")
        && pending.iter().all(is_client_metadata)
    {
        let last = messages.last_mut().expect("a tool message precedes");
        fold_into_tool_message(last, &pending);
        pending.clear();
    }
    if !pending.is_empty() || messages.is_empty() {
        let blocks = Value::Array(pending);
        messages.push(chat_message("user", content_to_chat(Some(&blocks))));
    }
    Ok(messages)
}

fn tool_type(tool: &Map<String, Value>) -> String {
    str_or_empty(tool.get("type")).trim().to_owned()
}

/// `_anthropic_tools_to_openai`: client tools as chat tools; server-side
/// tools dropped.
fn tools_to_openai(tools: &[Value]) -> Result<Option<Vec<Value>>, ApiError> {
    if tools.is_empty() {
        return Ok(None);
    }
    let mut converted = Vec::new();
    for (index, tool) in tools.iter().enumerate() {
        let Some(tool) = tool.as_object() else {
            return Err(ApiError::bad_request(format!(
                "tools[{index}] must be an object"
            )));
        };
        let kind = tool_type(tool);
        if !kind.is_empty() && SERVER_SIDE_PREFIXES.iter().any(|p| kind.starts_with(p)) {
            continue;
        }
        let name = str_or_empty(tool.get("name")).trim().to_owned();
        if name.is_empty() {
            return Err(ApiError::bad_request(format!(
                "tools[{index}] is missing a name"
            )));
        }
        let schema = tool
            .get("input_schema")
            .filter(|v| !v.is_null())
            .or_else(|| tool.get("parameters"));
        let parameters = match schema {
            Some(object @ Value::Object(_)) => object.clone(),
            _ => json!({"type": "object"}),
        };
        converted.push(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": str_or_empty(tool.get("description")),
                "parameters": parameters,
            },
        }));
    }
    Ok((!converted.is_empty()).then_some(converted))
}

/// A request's client tools as the chat path takes them.
struct Tools {
    specs: Option<Vec<Value>>,
    deferred: Vec<String>,
}

impl Tools {
    fn definition(&self, name: &str) -> Option<&Value> {
        self.specs
            .iter()
            .flatten()
            .find(|spec| spec["function"]["name"] == name)
    }
}

/// `_anthropic_tools`.
fn anthropic_tools(tools: &[Value], defer: bool) -> Result<Tools, ApiError> {
    let specs = tools_to_openai(tools)?;
    let names: Vec<String> = specs
        .iter()
        .flatten()
        .filter_map(|spec| spec["function"]["name"].as_str().map(str::to_owned))
        .collect();
    let has_search = tools
        .iter()
        .filter_map(Value::as_object)
        .any(|tool| tool_type(tool).starts_with(TOOL_SEARCH_PREFIX));
    let mut deferred: Vec<String> = Vec::new();
    if !has_search {
        for tool in tools.iter().filter_map(Value::as_object) {
            let name = str_or_empty(tool.get("name")).trim().to_owned();
            if tool.get("defer_loading") == Some(&Value::Bool(true))
                && names.contains(&name)
                && !deferred.contains(&name)
            {
                deferred.push(name);
            }
        }
    }
    if !defer {
        return Ok(Tools {
            specs,
            deferred: Vec::new(),
        });
    }
    if !deferred.is_empty() && names.iter().all(|name| deferred.contains(name)) {
        return Err(ApiError::bad_request(
            "every tool has defer_loading set; at least one must be loaded up front",
        ));
    }
    deferred.sort_unstable();
    Ok(Tools { specs, deferred })
}

/// `_anthropic_loaded_tools_block`: one text block for a run of
/// `tool_reference` blocks.
fn loaded_tools_block(names: &[String], tools: &Tools, inline: bool) -> Value {
    let known: Vec<&String> = names
        .iter()
        .filter(|n| tools.definition(n).is_some())
        .collect();
    let missing: Vec<&str> = names
        .iter()
        .filter(|n| tools.definition(n).is_none())
        .map(String::as_str)
        .collect();
    let mut parts: Vec<String> = Vec::new();
    if !known.is_empty() && !inline {
        parts.push(format!(
            "Loaded: {}",
            known
                .iter()
                .map(|n| n.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    } else if !known.is_empty() {
        let lines: Vec<String> = known
            .iter()
            .filter_map(|n| tools.definition(n))
            .map(|spec| dumps(spec, true, false))
            .collect();
        parts.push(format!(
            "You now have access to the following functions:\n\n<tools>\n{}\n</tools>",
            lines.join("\n")
        ));
    }
    if !missing.is_empty() {
        parts.push(format!(
            "These tools are not available: {}",
            missing.join(", ")
        ));
    }
    json!({"type": "text", "text": parts.join("\n\n")})
}

/// `_anthropic_expand_tool_references`: each run of `tool_reference`
/// blocks, here or inside a tool result, as one text block; the names are
/// appended to `loaded`. `None` when nothing changed.
fn expand_tool_references(
    blocks: &Value,
    tools: &Tools,
    loaded: &mut Vec<String>,
    inline: bool,
) -> Option<Value> {
    let Value::Array(items) = blocks else {
        return None;
    };
    let mut expanded: Vec<Value> = Vec::new();
    let mut run: Vec<String> = Vec::new();
    let mut changed = false;
    let flush = |run: &mut Vec<String>, expanded: &mut Vec<Value>, loaded: &mut Vec<String>| {
        if !run.is_empty() {
            expanded.push(loaded_tools_block(run, tools, inline));
            loaded.append(run);
        }
    };
    for block in items {
        let reference = block
            .as_object()
            .filter(|b| b.get("type") == Some(&json!("tool_reference")))
            .map(|b| str_or_empty(b.get("tool_name")).trim().to_owned())
            .filter(|name| !name.is_empty());
        if let Some(name) = reference {
            run.push(name);
            changed = true;
            continue;
        }
        flush(&mut run, &mut expanded, loaded);
        if let Some(object) = block.as_object()
            && object.get("type") == Some(&json!("tool_result"))
            && let Some(content) = object.get("content")
            && let Some(inner) = expand_tool_references(content, tools, loaded, inline)
        {
            let mut object = object.clone();
            object.insert("content".into(), inner);
            expanded.push(Value::Object(object));
            changed = true;
            continue;
        }
        expanded.push(block.clone());
    }
    flush(&mut run, &mut expanded, loaded);
    changed.then_some(Value::Array(expanded))
}

/// `_anthropic_tool_choice_to_openai`.
fn tool_choice_to_openai(choice: Option<&Value>) -> Result<Option<Value>, ApiError> {
    let mode = |value: &str| match value {
        "auto" | "none" => Some(json!(value)),
        "any" | "required" => Some(json!("required")),
        _ => None,
    };
    match choice {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(
            mode(&text.trim().to_lowercase()).unwrap_or_else(|| json!(text)),
        )),
        Some(Value::Object(object)) => {
            let kind = object
                .get("type")
                .filter(|v| crate::request::truthy(v))
                .or_else(|| object.get("mode"));
            let kind = str_or_empty(kind).trim().to_lowercase();
            if let Some(value) = mode(&kind) {
                return Ok(Some(value));
            }
            if kind == "tool" {
                let name = str_or_empty(object.get("name")).trim().to_owned();
                if name.is_empty() {
                    return Err(ApiError::bad_request(
                        "tool_choice tool must include a name",
                    ));
                }
                return Ok(Some(
                    json!({"type": "function", "function": {"name": name}}),
                ));
            }
            Ok(Some(Value::Object(object.clone())))
        }
        Some(other) => Ok(Some(other.clone())),
    }
}

/// The chat `reasoning_effort`: a flat `reasoning_effort` field, else
/// `output_config.effort` in Anthropic's vocabulary (`high` keeps the
/// server's default).
fn reasoning_effort(body: &Map<String, Value>) -> Option<String> {
    if let Some(effort) = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|e| !e.is_empty())
    {
        return Some(effort.to_owned());
    }
    let effort = body
        .get("output_config")?
        .as_object()?
        .get("effort")?
        .as_str()?;
    let mapped = match effort.trim().to_lowercase().as_str() {
        "low" | "none" => "low",
        "medium" => "medium",
        "xhigh" | "max" => "xhigh",
        _ => return None,
    };
    Some(mapped.to_owned())
}

/// pydantic's checks of the declared fields `to_chat_request` copies.
fn check_types(body: &Map<String, Value>) -> Result<(), ApiError> {
    str_field(body, "model")?;
    int_field(body, "max_tokens")?;
    float_field(body, "temperature")?;
    float_field(body, "top_p")?;
    int_field(body, "top_k")?;
    for key in ["depth", "draft_block_size", "gemma_draft_block_size"] {
        int_field(body, key)?;
    }
    str_field(body, "generation_mode")?;
    if let Some(Value::Array(messages)) = body.get("messages") {
        for (index, message) in messages.iter().enumerate() {
            let Some(message) = message.as_object() else {
                return Err(ApiError::validation(
                    "Input should be a valid dictionary or object to extract fields from",
                    Some(format!("body.messages.{index}")),
                ));
            };
            match message.get("role") {
                Some(Value::String(_)) => {}
                None => {
                    return Err(ApiError::validation(
                        "Field required",
                        Some(format!("body.messages.{index}.role")),
                    ));
                }
                Some(_) => {
                    return Err(ApiError::validation(
                        "Input should be a valid string",
                        Some(format!("body.messages.{index}.role")),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The chat messages: the system text, then each message's translation
/// with its `tool_reference` runs expanded.
fn chat_messages(
    body: &Map<String, Value>,
    tools: &Tools,
    loaded: &mut Vec<String>,
    defer_tools: bool,
    fold_client_metadata: bool,
) -> Result<Vec<Value>, ApiError> {
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    let mut messages: Vec<Value> = Vec::new();
    let system = system_to_text(present("system"));
    if !system.is_empty() {
        messages.push(json!({"role": "system", "content": system}));
    }
    for message in present("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
    {
        let content = message.get("content").cloned().unwrap_or_else(|| json!(""));
        let content =
            expand_tool_references(&content, tools, loaded, defer_tools).unwrap_or(content);
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or_default();
        for chat in message_to_chat(role, Some(&content), fold_client_metadata)? {
            messages.push(Value::Object(chat));
        }
    }
    Ok(messages)
}

/// The chat request a Messages request becomes. `defer_tools`: tools with
/// `defer_loading` stay out of the prompt and a `tool_reference` writes a
/// loaded tool's definition inline; `fold_client_metadata`: a client's
/// one-tag bookkeeping blocks after tool results join the tool response.
///
/// # Errors
///
/// pydantic's 422 for a field of the wrong type, a 400 for a malformed
/// block or tool, and the 422 of a tool call whose input is not an object.
pub fn to_chat_request(
    body: &Map<String, Value>,
    defer_tools: bool,
    fold_client_metadata: bool,
) -> Result<Translation, ApiError> {
    check_types(body)?;
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    let declared: Vec<Value> = present("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let tools = anthropic_tools(&declared, defer_tools)?;
    let mut loaded: Vec<String> = Vec::new();
    let messages = chat_messages(body, &tools, &mut loaded, defer_tools, fold_client_metadata)?;
    let enable_thinking = present("thinking")
        .and_then(Value::as_object)
        .and_then(
            |t| match str_or_empty(t.get("type")).trim().to_lowercase().as_str() {
                "enabled" => Some(true),
                "disabled" => Some(false),
                _ => None,
            },
        );
    let thinking_budget = present("thinking")
        .and_then(Value::as_object)
        .and_then(|t| t.get("budget_tokens"))
        .filter(|v| !v.is_null())
        .cloned();
    let parallel = present("tool_choice")
        .and_then(Value::as_object)
        .and_then(|c| c.get("disable_parallel_tool_use"))
        .filter(|v| !v.is_null())
        .map(|raw| !crate::request::truthy(raw));
    let tool_choice = tool_choice_to_openai(present("tool_choice"))?;

    let mut chat = Map::new();
    let mut put = |key: &str, value: Option<Value>| {
        if let Some(value) = value.filter(|v| !v.is_null()) {
            chat.insert(key.into(), value);
        }
    };
    put("model", present("model").cloned());
    put("messages", Some(Value::Array(messages)));
    put(
        "max_tokens",
        int_field(body, "max_tokens")?.map(|v| json!(v)),
    );
    put(
        "temperature",
        float_field(body, "temperature")?.map(|v| json!(v)),
    );
    put("top_p", float_field(body, "top_p")?.map(|v| json!(v)));
    put("top_k", int_field(body, "top_k")?.map(|v| json!(v)));
    put("tools", tools.specs.clone().map(Value::Array));
    put("tool_choice", tool_choice);
    put("parallel_tool_calls", parallel.map(Value::Bool));
    put("stop", present("stop_sequences").cloned());
    put(
        "metadata",
        present("metadata").filter(|v| v.is_object()).cloned(),
    );
    put("enable_thinking", enable_thinking.map(Value::Bool));
    put("thinking_budget", thinking_budget);
    for key in ["depth", "draft_block_size", "gemma_draft_block_size"] {
        put(key, int_field(body, key)?.map(|v| json!(v)));
    }
    put("generation_mode", present("generation_mode").cloned());
    put("stream", Some(json!(false)));
    put(
        "chat_template_kwargs",
        present("chat_template_kwargs")
            .filter(|v| v.is_object())
            .cloned(),
    );
    put(
        "reasoning_effort",
        reasoning_effort(body).map(Value::String),
    );
    let mut seen: Vec<String> = Vec::new();
    for name in loaded {
        if tools.deferred.contains(&name) && !seen.contains(&name) {
            seen.push(name);
        }
    }
    Ok(Translation {
        chat: Value::Object(chat),
        deferred: tools.deferred,
        loaded: seen,
    })
}

#[cfg(test)]
mod tests {
    use super::{is_client_metadata, split_lines};
    use serde_json::json;

    #[test]
    fn python_line_splitting_and_metadata_tags() {
        assert_eq!(split_lines("a\r\nb\rc\n"), ["a", "b", "c"]);
        assert!(is_client_metadata(
            &json!({"type": "text", "text": " <system-reminder>x</system-reminder>\n"})
        ));
        assert!(!is_client_metadata(
            &json!({"type": "text", "text": "<a>x</b>"})
        ));
    }
}
