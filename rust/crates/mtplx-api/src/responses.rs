//! The `/v1/responses` adapter, as `mtplx/server/responses.py` writes it: a
//! stateless subset of the Responses API translated into one chat request
//! ([`translate`]), the chat answer translated back into a response object
//! ([`payload_from_chat`]), and the chat stream's content and tool calls
//! translated into Responses events ([`ResponsesStream`]).
//!
//! Every refusal is a 400 whose message starts `Responses API: `; a field of
//! the wrong JSON type is pydantic's 422, as `ResponsesRequest` reports it.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::ApiError;
use crate::ids::uuid_hex;
use crate::pyjson::{dumps, py_str, str_or_empty};
use crate::request::{bool_field, float_field, int_field, py_repr, str_field, truthy};

/// The fields `ResponsesRequest` declares; any other key is refused.
const DECLARED: [&str; 29] = [
    "model",
    "input",
    "instructions",
    "max_output_tokens",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop",
    "stream",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "metadata",
    "user",
    "include",
    "stream_options",
    "prompt_cache_key",
    "client_metadata",
    "service_tier",
    "reasoning",
    "text",
    "store",
    "background",
    "previous_response_id",
];

/// Codex's key for how reasoning summaries are delivered; met as sent.
const SUMMARY_DELIVERY_KEY: &str = "reasoning_summary_delivery";

fn unsupported(message: impl AsRef<str>) -> ApiError {
    ApiError::bad_request(format!("Responses API: {}", message.as_ref()))
}

/// A flattened chat function's Responses identity: its namespace and name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceFunction {
    /// The namespace tool's name.
    pub namespace: String,
    /// The nested function's own name.
    pub name: String,
}

/// What the answer needs to name its tool calls as the request declared them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutputContract {
    /// Chat names of custom (freeform) tools: called back as
    /// `custom_tool_call` items.
    pub custom_tool_names: HashSet<String>,
    /// Chat names of namespace functions, with their Responses identity.
    pub namespace_functions: HashMap<String, NamespaceFunction>,
}

impl OutputContract {
    fn identity(&self, chat_name: &str) -> (String, Option<String>) {
        self.namespace_functions.get(chat_name).map_or_else(
            || (chat_name.to_owned(), None),
            |identity| (identity.name.clone(), Some(identity.namespace.clone())),
        )
    }
}

/// A Responses request as the chat route takes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversion {
    /// The chat request body.
    pub chat: Value,
    /// The response object's echo of the request, in Python's key order,
    /// without `parallel_tool_calls`.
    pub fields: Map<String, Value>,
    /// `parallel_tool_calls` (default true).
    pub parallel_tool_calls: bool,
    /// How tool calls are named back.
    pub contract: OutputContract,
    /// Tools an `additional_tools` item declared in place: parsed, but kept
    /// out of the prompt's tool section.
    pub inlined_tool_names: Vec<String>,
    /// `stream`.
    pub stream: bool,
}

fn validation(message: &str, param: String) -> ApiError {
    ApiError::validation(message, Some(param))
}

/// pydantic's checks of the declared fields' types, in declaration order.
fn check_types(body: &Map<String, Value>) -> Result<(), ApiError> {
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    str_field(body, "model")?;
    str_field(body, "instructions")?;
    for key in ["max_output_tokens", "max_tokens", "max_completion_tokens"] {
        int_field(body, key)?;
    }
    float_field(body, "temperature")?;
    float_field(body, "top_p")?;
    int_field(body, "top_k")?;
    float_field(body, "presence_penalty")?;
    float_field(body, "frequency_penalty")?;
    int_field(body, "seed")?;
    if body.get("stream").is_some_and(Value::is_null) {
        return Err(validation(
            "Input should be a valid boolean",
            "body.stream".into(),
        ));
    }
    bool_field(body, "stream")?;
    if let Some(tools) = present("tools") {
        let Some(items) = tools.as_array() else {
            return Err(validation(
                "Input should be a valid list",
                "body.tools".into(),
            ));
        };
        if let Some(index) = items.iter().position(|item| !item.is_object()) {
            return Err(validation(
                "Input should be a valid dictionary",
                format!("body.tools.{index}"),
            ));
        }
    }
    bool_field(body, "parallel_tool_calls")?;
    for key in ["metadata"] {
        if present(key).is_some_and(|v| !v.is_object()) {
            return Err(validation(
                "Input should be a valid dictionary",
                format!("body.{key}"),
            ));
        }
    }
    str_field(body, "user")?;
    if let Some(include) = present("include") {
        let Some(items) = include.as_array() else {
            return Err(validation(
                "Input should be a valid list",
                "body.include".into(),
            ));
        };
        if let Some(index) = items.iter().position(|item| !item.is_string()) {
            return Err(validation(
                "Input should be a valid string",
                format!("body.include.{index}"),
            ));
        }
    }
    for key in ["stream_options"] {
        if present(key).is_some_and(|v| !v.is_object()) {
            return Err(validation(
                "Input should be a valid dictionary",
                format!("body.{key}"),
            ));
        }
    }
    str_field(body, "prompt_cache_key")?;
    if present("client_metadata").is_some_and(|v| !v.is_object()) {
        return Err(validation(
            "Input should be a valid dictionary",
            "body.client_metadata".into(),
        ));
    }
    str_field(body, "service_tier")?;
    for key in ["reasoning", "text"] {
        if present(key).is_some_and(|v| !v.is_object()) {
            return Err(validation(
                "Input should be a valid dictionary",
                format!("body.{key}"),
            ));
        }
    }
    bool_field(body, "store")?;
    bool_field(body, "background")?;
    str_field(body, "previous_response_id")?;
    Ok(())
}

/// `str(value.get(key) or "").strip().lower()`.
fn kind_of(object: &Map<String, Value>, key: &str) -> String {
    str_or_empty(object.get(key)).trim().to_lowercase()
}

/// `str(value.get(key) or "").strip()`.
fn trimmed(object: &Map<String, Value>, key: &str) -> String {
    str_or_empty(object.get(key)).trim().to_owned()
}

/// `repr(text or '<missing>')`.
fn repr_or_missing(text: &str) -> String {
    py_repr(if text.is_empty() { "<missing>" } else { text })
}

/// `_text`: text, or a list of text parts joined.
fn text(value: Option<&Value>, field: &str) -> Result<String, ApiError> {
    match value {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => text_parts(parts, field),
        Some(_) => Err(unsupported(format!(
            "{field} must be text or a list of text parts"
        ))),
    }
}

fn text_parts(parts: &[Value], field: &str) -> Result<String, ApiError> {
    let mut chunks = String::new();
    for (index, part) in parts.iter().enumerate() {
        let Some(part) = part.as_object() else {
            return Err(unsupported(format!("{field}[{index}] must be a text part")));
        };
        let kind = kind_of(part, "type");
        if !matches!(kind.as_str(), "input_text" | "output_text" | "text") {
            return Err(unsupported(format!(
                "{field}[{index}].type={} is not supported; only text content is supported",
                repr_or_missing(&kind)
            )));
        }
        let Some(Value::String(text)) = part.get("text") else {
            return Err(unsupported(format!(
                "{field}[{index}].text must be a string"
            )));
        };
        chunks.push_str(text);
    }
    Ok(chunks)
}

/// Python's base64 decode with `validate=True`: the alphabet only, padding
/// at the end, whole quanta.
fn valid_base64(payload: &str) -> bool {
    let body = payload.trim_end_matches('=');
    payload.len().is_multiple_of(4)
        && payload.len() - body.len() <= 2
        && body
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'/')
}

/// An http(s) URL with a host, a numeric port in range when it has one, and
/// no user name or password (`urlsplit`'s reading).
fn valid_http_url(url: &str) -> bool {
    let Some(rest) = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
    else {
        return false;
    };
    let netloc = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if netloc.contains('@') {
        return false;
    }
    let (host, port) = if let Some(inner) = netloc.strip_prefix('[') {
        let Some((host, after)) = inner.split_once(']') else {
            return false;
        };
        (host, after.strip_prefix(':'))
    } else {
        match netloc.rsplit_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (netloc, None),
        }
    };
    let port_ok = port.is_none_or(|port| {
        port.is_empty()
            || (port.bytes().all(|b| b.is_ascii_digit())
                && port.parse::<u32>().is_ok_and(|p| p <= 65_535))
    });
    !host.is_empty() && port_ok
}

/// `_content_to_chat`: text stays text; `input_image` parts make a list of
/// chat parts with the text runs between them.
fn content_to_chat(value: Option<&Value>, field: &str) -> Result<Value, ApiError> {
    let Some(Value::Array(items)) = value else {
        return text(value, field).map(Value::String);
    };
    let mut parts: Vec<Value> = Vec::new();
    let mut run = String::new();
    let mut saw_image = false;
    let data_header = Regex::new(r"^data:image/[A-Za-z0-9.+-]+;base64$").expect("a valid regex");
    for (index, part) in items.iter().enumerate() {
        let name = format!("{field}[{index}]");
        let Some(object) = part.as_object() else {
            return Err(unsupported(format!(
                "{name} must be a text or input_image part"
            )));
        };
        if kind_of(object, "type") != "input_image" {
            run.push_str(&text_parts(std::slice::from_ref(part), &name)?);
            continue;
        }
        let mut unknown: Vec<&str> = object
            .keys()
            .map(String::as_str)
            .filter(|k| !matches!(*k, "type" | "image_url" | "detail" | "file_id"))
            .collect();
        if !unknown.is_empty() {
            unknown.sort_unstable();
            return Err(unsupported(format!(
                "{name} input_image has unsupported key(s): {}",
                unknown.join(", ")
            )));
        }
        if object.get("file_id").is_some_and(|v| !v.is_null()) {
            return Err(unsupported(format!(
                "{name}.file_id is not supported; use image_url"
            )));
        }
        let url = match object.get("image_url") {
            Some(Value::String(url))
                if !url.is_empty() && !url.chars().any(char::is_whitespace) =>
            {
                url.clone()
            }
            _ => {
                return Err(unsupported(format!(
                    "{name}.image_url must be a non-empty URL string without whitespace"
                )));
            }
        };
        if url.starts_with("data:") {
            let (header, payload) = url.split_once(',').unwrap_or((url.as_str(), ""));
            if !url.contains(',') || !data_header.is_match(header) || payload.is_empty() {
                return Err(unsupported(format!(
                    "{name}.image_url must be a base64 image data URL"
                )));
            }
            if !valid_base64(payload) {
                return Err(unsupported(format!(
                    "{name}.image_url has invalid base64 image data"
                )));
            }
        } else if !valid_http_url(&url) {
            return Err(unsupported(format!(
                "{name}.image_url must be an http(s) URL or base64 image data URL"
            )));
        }
        let detail = object.get("detail").filter(|v| !v.is_null());
        if let Some(detail) = detail
            && !matches!(detail.as_str(), Some("auto" | "low" | "high" | "original"))
        {
            return Err(unsupported(format!(
                "{name}.detail must be auto, low, high, or original"
            )));
        }
        let mut image_url = Map::new();
        image_url.insert("url".into(), Value::String(url));
        if let Some(detail) = detail {
            image_url.insert("detail".into(), detail.clone());
        }
        if !run.is_empty() {
            parts.push(json!({"type": "text", "text": std::mem::take(&mut run)}));
        }
        parts.push(json!({"type": "image_url", "image_url": image_url}));
        saw_image = true;
    }
    if !saw_image {
        return Ok(Value::String(run));
    }
    if !run.is_empty() {
        parts.push(json!({"type": "text", "text": run}));
    }
    Ok(Value::Array(parts))
}

/// `_arguments`: a JSON string as it is, an object as compact JSON.
fn arguments(value: Option<&Value>, field: &str) -> Result<String, ApiError> {
    match value {
        None => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(object @ Value::Object(_)) => Ok(object.to_string()),
        Some(_) => Err(unsupported(format!(
            "{field} must be a JSON string or object"
        ))),
    }
}

fn unknown_keys(object: &Map<String, Value>, allowed: &[&str]) -> Vec<String> {
    let mut unknown: Vec<String> = object
        .keys()
        .filter(|k| !allowed.contains(&k.as_str()))
        .cloned()
        .collect();
    unknown.sort_unstable();
    unknown
}

fn function_chat_tool(
    tool: &Map<String, Value>,
    field: &str,
    chat_name: Option<&str>,
) -> Result<Value, ApiError> {
    let unknown = unknown_keys(
        tool,
        &[
            "type",
            "name",
            "description",
            "parameters",
            "strict",
            "defer_loading",
        ],
    );
    if !unknown.is_empty() {
        return Err(unsupported(format!(
            "{field} function tool has unsupported key(s): {}",
            unknown.join(", ")
        )));
    }
    if tool.get("defer_loading").is_some_and(truthy) {
        return Err(unsupported(format!(
            "{field}.defer_loading=true requires hosted tool_search"
        )));
    }
    let name = trimmed(tool, "name");
    if name.is_empty() {
        return Err(unsupported(format!("{field}.name is required")));
    }
    let parameters = match tool.get("parameters") {
        None => json!({"type": "object", "properties": {}}),
        Some(object @ Value::Object(_)) => object.clone(),
        Some(_) => {
            return Err(unsupported(format!("{field}.parameters must be an object")));
        }
    };
    let mut function = Map::new();
    function.insert("name".into(), json!(chat_name.unwrap_or(&name)));
    function.insert("parameters".into(), parameters);
    if let Some(Value::String(description)) = tool.get("description") {
        function.insert("description".into(), json!(description));
    }
    if let Some(strict) = tool.get("strict") {
        if !strict.is_boolean() {
            return Err(unsupported(format!("{field}.strict must be boolean")));
        }
        function.insert("strict".into(), strict.clone());
    }
    Ok(json!({"type": "function", "function": function}))
}

const FREEFORM: &str = "Return the custom tool's freeform input in the input string.";

fn custom_tool_format(format: Option<&Value>, field: &str) -> Result<String, ApiError> {
    let format = match format {
        None | Some(Value::Null) => return Ok(String::new()),
        Some(Value::Object(format)) => format,
        Some(_) => return Err(unsupported(format!("{field}.format must be an object"))),
    };
    match kind_of(format, "type").as_str() {
        "text" => Ok(String::new()),
        "grammar" => {
            let syntax = format.get("syntax").filter(|v| !v.is_null());
            if let Some(syntax) = syntax
                && syntax.as_str().is_none_or(|s| s.trim().is_empty())
            {
                return Err(unsupported(format!(
                    "{field}.format.syntax must be a non-empty string"
                )));
            }
            if format
                .get("definition")
                .is_some_and(|v| !v.is_null() && !v.is_string())
            {
                return Err(unsupported(format!(
                    "{field}.format.definition must be a string"
                )));
            }
            let label = syntax.and_then(Value::as_str).map_or("", str::trim);
            if label.is_empty() {
                Ok(FREEFORM.to_owned())
            } else {
                Ok(format!(
                    "Return the custom tool's freeform input in the input string (matching the tool's {label} format)."
                ))
            }
        }
        "json_schema" => {
            let schema = format.get("schema").filter(|v| !v.is_null()).or_else(|| {
                format
                    .get("json_schema")
                    .and_then(Value::as_object)
                    .and_then(|inner| inner.get("schema"))
            });
            let Some(schema @ Value::Object(_)) = schema else {
                return Err(unsupported(format!(
                    "{field}.format json_schema requires schema"
                )));
            };
            let compact = crate::pyjson::sorted(schema).to_string();
            Ok(format!(
                "Return the custom tool's JSON input string in the input field matching this schema: {compact}"
            ))
        }
        "json_object" => Ok(
            "Return the custom tool's JSON object input as a string in the input field.".to_owned(),
        ),
        other => Err(unsupported(format!(
            "{field}.format.type={} is not supported",
            repr_or_missing(other)
        ))),
    }
}

fn custom_chat_tool(
    tool: &Map<String, Value>,
    field: &str,
    chat_name: Option<&str>,
) -> Result<Value, ApiError> {
    let unknown = unknown_keys(
        tool,
        &["type", "name", "description", "format", "defer_loading"],
    );
    if !unknown.is_empty() {
        return Err(unsupported(format!(
            "{field} custom tool has unsupported key(s): {}",
            unknown.join(", ")
        )));
    }
    if tool.get("defer_loading").is_some_and(truthy) {
        return Err(unsupported(format!(
            "{field}.defer_loading=true requires hosted tool_search"
        )));
    }
    let name = trimmed(tool, "name");
    if name.is_empty() {
        return Err(unsupported(format!("{field}.name is required")));
    }
    let mut instruction = custom_tool_format(tool.get("format"), field)?;
    if instruction.is_empty() {
        FREEFORM.clone_into(&mut instruction);
    }
    let description = trimmed(tool, "description");
    let description = if description.is_empty() {
        instruction
    } else {
        format!("{description}\n\n{instruction}")
    };
    Ok(json!({
        "type": "function",
        "function": {
            "name": chat_name.unwrap_or(&name),
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": false,
            },
        },
    }))
}

fn name_part(value: &str) -> String {
    let re = Regex::new(r"[^A-Za-z0-9_-]+").expect("a valid regex");
    let replaced = re.replace_all(value, "_");
    let part = replaced.trim_matches('_');
    if part.is_empty() {
        "tool".to_owned()
    } else {
        part.to_owned()
    }
}

fn namespace_chat_name(namespace: &str, name: &str, used: &mut HashSet<String>) -> String {
    let digest = Sha256::digest(format!("{namespace}\0{name}").as_bytes());
    let hex = digest.iter().take(6).fold(String::new(), |mut hex, b| {
        // Writing into a `String` cannot fail.
        let _ = write!(hex, "{b:02x}");
        hex
    });
    let short = |text: String| text.chars().take(18).collect::<String>();
    let base = format!(
        "ns_{}_{}_{hex}",
        short(name_part(namespace)),
        short(name_part(name))
    );
    let mut candidate = base.clone();
    let mut suffix = 2;
    while used.contains(&candidate) {
        candidate = format!("{}_{suffix}", base.chars().take(60).collect::<String>());
        suffix += 1;
    }
    used.insert(candidate.clone());
    candidate
}

/// The chat tools a request's Responses tools become.
#[derive(Default)]
struct Tools {
    chat: Option<Vec<Value>>,
    top_level: HashSet<String>,
    contract: OutputContract,
    flat_names: HashMap<(String, String), String>,
    hosted: Vec<String>,
}

/// A namespace tool's functions, flattened to chat names.
fn convert_namespace(
    tool: &Map<String, Value>,
    field: &str,
    out: &mut Tools,
    converted: &mut Vec<Value>,
    used: &mut HashSet<String>,
) -> Result<(), ApiError> {
    let unknown = unknown_keys(
        tool,
        &["type", "name", "description", "tools", "defer_loading"],
    );
    if !unknown.is_empty() {
        return Err(unsupported(format!(
            "{field} namespace has unsupported key(s): {}",
            unknown.join(", ")
        )));
    }
    if tool.get("defer_loading").is_some_and(truthy) {
        return Err(unsupported(format!(
            "{field}.defer_loading=true requires hosted tool_search"
        )));
    }
    let namespace = trimmed(tool, "name");
    if namespace.is_empty() {
        return Err(unsupported(format!("{field}.name is required")));
    }
    if !tool.get("description").is_some_and(Value::is_string) {
        return Err(unsupported(format!(
            "{field}.description is required for namespace tools"
        )));
    }
    let nested = match tool.get("tools") {
        Some(Value::Array(nested)) if !nested.is_empty() => nested,
        _ => {
            return Err(unsupported(format!(
                "{field}.tools must be a non-empty list"
            )));
        }
    };
    for (nested_index, entry) in nested.iter().enumerate() {
        let nested_field = format!("{field}.tools[{nested_index}]");
        let Some(entry) = entry.as_object() else {
            return Err(unsupported(format!("{nested_field} must be an object")));
        };
        let nested_kind = kind_of(entry, "type");
        if !matches!(nested_kind.as_str(), "function" | "custom") {
            return Err(unsupported(format!(
                "{nested_field}.type={} is not supported; namespace entries must be client-executed function or custom tools",
                repr_or_missing(&nested_kind)
            )));
        }
        let nested_name = trimmed(entry, "name");
        if nested_name.is_empty() {
            return Err(unsupported(format!("{nested_field}.name is required")));
        }
        let pair = (namespace.clone(), nested_name.clone());
        if out.flat_names.contains_key(&pair) {
            return Err(unsupported(format!(
                "{field} repeats namespace function {namespace}.{nested_name}"
            )));
        }
        let flat = namespace_chat_name(&namespace, &nested_name, used);
        if nested_kind == "custom" {
            converted.push(custom_chat_tool(entry, &nested_field, Some(&flat))?);
            out.contract.custom_tool_names.insert(flat.clone());
        } else {
            converted.push(function_chat_tool(entry, &nested_field, Some(&flat))?);
        }
        out.contract.namespace_functions.insert(
            flat.clone(),
            NamespaceFunction {
                namespace: namespace.clone(),
                name: nested_name,
            },
        );
        out.flat_names.insert(pair, flat);
    }
    Ok(())
}

/// `_convert_tools_with_ranges`: the chat tools and, per input tool, its
/// range of chat tools.
fn convert_tools(tools: Option<&[Value]>) -> Result<(Tools, Vec<(usize, usize)>), ApiError> {
    let Some(tools) = tools else {
        return Ok((Tools::default(), Vec::new()));
    };
    let mut declared: HashMap<String, (usize, String)> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (index, tool) in tools.iter().enumerate() {
        let Some(tool) = tool.as_object() else {
            continue;
        };
        let kind = kind_of(tool, "type");
        if !matches!(kind.as_str(), "function" | "custom" | "namespace") {
            continue;
        }
        let name = trimmed(tool, "name");
        if name.is_empty() {
            continue;
        }
        if let Some((previous_index, previous_kind)) = declared.get(&name) {
            return Err(unsupported(format!(
                "tools[{index}].name={} duplicates tools[{previous_index}].name ({kind} vs {previous_kind}); top-level tool names must be unique across function, custom, and namespace tools",
                py_repr(&name)
            )));
        }
        declared.insert(name.clone(), (index, kind));
        order.push(name);
    }
    let mut used: HashSet<String> = declared.keys().cloned().collect();
    let mut out = Tools {
        top_level: declared
            .iter()
            .filter(|(_, (_, kind))| kind != "namespace")
            .map(|(name, _)| name.clone())
            .collect(),
        ..Tools::default()
    };
    let mut converted: Vec<Value> = Vec::new();
    let mut ranges = Vec::new();
    let mut hosted: Vec<String> = Vec::new();
    for (index, tool) in tools.iter().enumerate() {
        let start = converted.len();
        let field = format!("tools[{index}]");
        let Some(tool) = tool.as_object() else {
            return Err(unsupported(format!("{field} must be an object")));
        };
        match kind_of(tool, "type").as_str() {
            "function" => converted.push(function_chat_tool(tool, &field, None)?),
            "custom" => {
                converted.push(custom_chat_tool(tool, &field, None)?);
                out.contract.custom_tool_names.insert(trimmed(tool, "name"));
            }
            "namespace" => convert_namespace(tool, &field, &mut out, &mut converted, &mut used)?,
            "" => return Err(unsupported(format!("{field}.type is required"))),
            other => hosted.push(other.to_owned()),
        }
        ranges.push((start, converted.len()));
    }
    hosted.sort_unstable();
    hosted.dedup();
    out.hosted = hosted;
    out.chat = Some(converted);
    Ok((out, ranges))
}

/// `_additional_tool_groups`: each `additional_tools` input item's tools.
fn additional_tool_groups(input: Option<&Value>) -> Result<Vec<(usize, Vec<Value>)>, ApiError> {
    let Some(Value::Array(items)) = input else {
        return Ok(Vec::new());
    };
    let mut groups = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let Some(item) = item.as_object() else {
            continue;
        };
        if kind_of(item, "type") != "additional_tools" {
            continue;
        }
        let role = item
            .get("role")
            .filter(|v| truthy(v))
            .map_or_else(|| "developer".to_owned(), py_str)
            .trim()
            .to_lowercase();
        if !matches!(role.as_str(), "developer" | "system") {
            return Err(unsupported(format!(
                "input[{index}] additional_tools must have the developer role"
            )));
        }
        match item.get("tools") {
            Some(Value::Array(declared)) if declared.iter().all(Value::is_object) => {
                groups.push((index, declared.clone()));
            }
            _ => {
                return Err(unsupported(format!(
                    "input[{index}].tools must be a list of tool objects"
                )));
            }
        }
    }
    Ok(groups)
}

/// `_extract_reasoning_item_text`: a reasoning item's readable text.
fn reasoning_item_text(item: &Map<String, Value>) -> String {
    for field in ["content", "summary"] {
        match item.get(field) {
            Some(Value::String(text)) => {
                let text = text.trim();
                if !text.is_empty() {
                    return text.to_owned();
                }
            }
            Some(Value::Array(parts)) => {
                let texts: Vec<&str> = parts
                    .iter()
                    .filter_map(|part| match part {
                        Value::String(text) => Some(text.trim()),
                        Value::Object(part) => {
                            part.get("text").and_then(Value::as_str).map(str::trim)
                        }
                        _ => None,
                    })
                    .filter(|text| !text.is_empty())
                    .collect();
                if !texts.is_empty() {
                    return texts.join("\n");
                }
            }
            _ => {}
        }
    }
    String::new()
}

/// `_inline_additional_tools_block`.
fn inline_tools_block(tools: &[Value]) -> String {
    let lines: Vec<String> = tools.iter().map(|tool| dumps(tool, true, false)).collect();
    format!(
        "You now have access to the following functions:\n\n<tools>\n{}\n</tools>",
        lines.join("\n")
    )
}

/// A `function_call` or `custom_tool_call` history item as a chat tool call.
fn history_tool_call(
    item: &Map<String, Value>,
    index: usize,
    kind: &str,
    flat_names: &HashMap<(String, String), String>,
) -> Result<(String, Value), ApiError> {
    let call_id = trimmed(item, "call_id");
    let name = trimmed(item, "name");
    if call_id.is_empty() || name.is_empty() {
        return Err(unsupported(format!(
            "input[{index}] {kind} requires call_id and name"
        )));
    }
    let namespace = trimmed(item, "namespace");
    let chat_name = if namespace.is_empty() {
        name
    } else {
        flat_names
            .get(&(namespace.clone(), name.clone()))
            .cloned()
            .ok_or_else(|| {
                unsupported(format!(
                    "input[{index}] references undeclared namespace function {namespace}.{name}"
                ))
            })?
    };
    let call_arguments = if kind == "custom_tool_call" {
        let input = text(item.get("input"), &format!("input[{index}].input"))?;
        json!({"input": input}).to_string()
    } else {
        arguments(
            Some(item.get("arguments").unwrap_or(&json!(""))),
            &format!("input[{index}].arguments"),
        )?
    };
    let tool_call = json!({
        "id": call_id,
        "type": "function",
        "function": {"name": chat_name, "arguments": call_arguments},
    });
    Ok((call_id, tool_call))
}

/// One response is one assistant turn: a call joins the assistant message
/// before it (with the reasoning that preceded it), else opens one.
fn attach_tool_call(
    messages: &mut Vec<Map<String, Value>>,
    pending: &mut Vec<String>,
    tool_call: Value,
) {
    match messages.last_mut() {
        Some(last) if last.get("role") == Some(&json!("assistant")) => {
            if !pending.is_empty() && !last.get("reasoning_content").is_some_and(truthy) {
                last.insert("reasoning_content".into(), json!(pending.join("\n\n")));
            }
            pending.clear();
            match last.get_mut("tool_calls") {
                Some(Value::Array(calls)) => calls.push(tool_call),
                _ => {
                    last.insert("tool_calls".into(), json!([tool_call]));
                }
            }
        }
        _ => {
            let mut message = Map::new();
            message.insert("role".into(), json!("assistant"));
            message.insert("content".into(), json!(""));
            message.insert("tool_calls".into(), json!([tool_call]));
            if !pending.is_empty() {
                message.insert("reasoning_content".into(), json!(pending.join("\n\n")));
                pending.clear();
            }
            messages.push(message);
        }
    }
}

/// A `message` input item as a chat message (`developer` is `system`).
fn message_item(
    item: &Map<String, Value>,
    index: usize,
    pending: &[String],
) -> Result<Map<String, Value>, ApiError> {
    let mut role = item
        .get("role")
        .filter(|v| truthy(v))
        .map_or_else(|| "user".to_owned(), py_str)
        .trim()
        .to_lowercase();
    if role == "developer" {
        "system".clone_into(&mut role);
    }
    if !matches!(role.as_str(), "system" | "user" | "assistant") {
        return Err(unsupported(format!(
            "input[{index}].role={} is not supported",
            py_repr(&role)
        )));
    }
    let field = format!("input[{index}].content");
    let content = if role == "user" {
        content_to_chat(item.get("content"), &field)?
    } else {
        Value::String(text(item.get("content"), &field)?)
    };
    let mut message = Map::new();
    message.insert("role".into(), json!(role));
    message.insert("content".into(), content);
    if role == "assistant" && !pending.is_empty() {
        message.insert("reasoning_content".into(), json!(pending.join("\n\n")));
    }
    Ok(message)
}

/// `_input_to_chat_messages`.
fn input_to_messages(
    input: Option<&Value>,
    flat_names: &HashMap<(String, String), String>,
    inlined: &HashMap<usize, Vec<Value>>,
) -> Result<Vec<Value>, ApiError> {
    if let Some(Value::String(text)) = input {
        return Ok(vec![json!({"role": "user", "content": text})]);
    }
    let items = match input {
        Some(Value::Array(items)) if !items.is_empty() => items,
        _ => {
            return Err(unsupported(
                "input must be a non-empty text string or item list",
            ));
        }
    };
    let mut messages: Vec<Map<String, Value>> = Vec::new();
    let mut seen_calls: HashSet<String> = HashSet::new();
    let mut pending: Vec<String> = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let Some(item) = item.as_object() else {
            return Err(unsupported(format!("input[{index}] must be an object")));
        };
        let mut kind = kind_of(item, "type");
        if kind.is_empty() {
            "message".clone_into(&mut kind);
        }
        match kind.as_str() {
            "reasoning" => {
                let text = reasoning_item_text(item);
                if !text.is_empty() {
                    pending.push(text);
                }
            }
            "additional_tools" => {
                pending.clear();
                if let Some(tools) = inlined.get(&index).filter(|t| !t.is_empty()) {
                    let mut message = Map::new();
                    message.insert("role".into(), json!("system"));
                    message.insert("content".into(), json!(inline_tools_block(tools)));
                    messages.push(message);
                }
            }
            "function_call" | "custom_tool_call" => {
                let (call_id, tool_call) = history_tool_call(item, index, &kind, flat_names)?;
                attach_tool_call(&mut messages, &mut pending, tool_call);
                seen_calls.insert(call_id);
            }
            "function_call_output" | "custom_tool_call_output" => {
                pending.clear();
                let call_id = trimmed(item, "call_id");
                if call_id.is_empty() {
                    return Err(unsupported(format!(
                        "input[{index}] {kind} requires call_id"
                    )));
                }
                if !seen_calls.contains(&call_id) {
                    return Err(unsupported(
                        "function_call_output continuation requires the matching function_call earlier in this request; previous responses are not stored",
                    ));
                }
                let content =
                    content_to_chat(item.get("output"), &format!("input[{index}].output"))?;
                let mut message = Map::new();
                message.insert("role".into(), json!("tool"));
                message.insert("tool_call_id".into(), json!(call_id));
                message.insert("content".into(), content);
                messages.push(message);
            }
            "message" => {
                messages.push(message_item(item, index, &pending)?);
                pending.clear();
            }
            other => {
                return Err(unsupported(format!(
                    "input[{index}].type={} is not supported",
                    py_repr(other)
                )));
            }
        }
    }
    if messages.is_empty() {
        return Err(unsupported(
            "input must contain at least one supported item",
        ));
    }
    Ok(messages.into_iter().map(Value::Object).collect())
}

/// `_tool_choice_to_chat`.
fn tool_choice_to_chat(choice: Option<&Value>, tools: &Tools) -> Result<Option<Value>, ApiError> {
    let choice = match choice {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(choice)) => {
            if !matches!(choice.as_str(), "auto" | "none" | "required") {
                return Err(unsupported(
                    "tool_choice must be auto, none, required, or a function selector",
                ));
            }
            return Ok(Some(json!(choice)));
        }
        Some(Value::Object(choice)) => choice,
        Some(_) => {
            return Err(unsupported(
                "tool_choice must be a string or function selector",
            ));
        }
    };
    let unknown = unknown_keys(choice, &["type", "name"]);
    if !unknown.is_empty() {
        if unknown.iter().any(|k| k == "namespace") {
            return Err(unsupported(
                "tool_choice cannot qualify a namespace function: the current Responses function-selector schema has only type and name; use auto or required for namespace tools",
            ));
        }
        return Err(unsupported(format!(
            "tool_choice function selector has unsupported key(s): {}",
            unknown.join(", ")
        )));
    }
    let kind = kind_of(choice, "type");
    if !matches!(kind.as_str(), "function" | "custom") {
        return Err(unsupported(format!(
            "tool_choice.type={} is not supported",
            repr_or_missing(&kind)
        )));
    }
    let name = trimmed(choice, "name");
    if name.is_empty() {
        return Err(unsupported("tool_choice function selector requires name"));
    }
    let nested = tools
        .contract
        .namespace_functions
        .values()
        .any(|identity| identity.name == name);
    if !tools.top_level.contains(&name) && nested {
        return Err(unsupported(format!(
            "tool_choice cannot explicitly select namespace function {}: the current Responses selector has no namespace field; use auto or required",
            py_repr(&name)
        )));
    }
    Ok(Some(
        json!({"type": "function", "function": {"name": name}}),
    ))
}

/// `_text_format_to_chat`: the chat `response_format` and the verbosity.
fn text_format_to_chat(text: Option<&Value>) -> Result<(Option<Value>, Option<Value>), ApiError> {
    let text = match text {
        None | Some(Value::Null) => return Ok((None, None)),
        Some(Value::Object(text)) => text,
        Some(_) => return Err(unsupported("text must be an object")),
    };
    let unknown = unknown_keys(text, &["format", "verbosity"]);
    if !unknown.is_empty() {
        return Err(unsupported(format!(
            "text has unsupported key(s): {}",
            unknown.join(", ")
        )));
    }
    let verbosity = text.get("verbosity").filter(|v| !v.is_null()).cloned();
    if let Some(verbosity) = &verbosity
        && !matches!(verbosity.as_str(), Some("low" | "medium" | "high"))
    {
        return Err(unsupported("text.verbosity must be low, medium, or high"));
    }
    let format = match text.get("format") {
        None | Some(Value::Null) => return Ok((None, verbosity)),
        Some(Value::Object(format)) => format,
        Some(_) => return Err(unsupported("text.format must be an object")),
    };
    let response_format = match kind_of(format, "type").as_str() {
        "text" => json!({"type": "text"}),
        "json_object" => json!({"type": "json_object"}),
        "json_schema" => {
            let Some(schema @ Value::Object(_)) = format.get("schema") else {
                return Err(unsupported("text.format json_schema requires schema"));
            };
            let mut wrapper = Map::new();
            wrapper.insert("schema".into(), schema.clone());
            for key in ["name", "description", "strict"] {
                if let Some(value) = format.get(key) {
                    wrapper.insert(key.into(), value.clone());
                }
            }
            json!({"type": "json_schema", "json_schema": wrapper})
        }
        other => {
            return Err(unsupported(format!(
                "text.format.type={} is not supported",
                repr_or_missing(other)
            )));
        }
    };
    Ok((Some(response_format), verbosity))
}

fn check_summary_delivery(options: &Map<String, Value>, field: &str) -> Result<(), ApiError> {
    if options
        .get(SUMMARY_DELIVERY_KEY)
        .is_some_and(|v| !v.is_null() && !v.is_string())
    {
        return Err(unsupported(format!(
            "{field}.{SUMMARY_DELIVERY_KEY} must be a string"
        )));
    }
    Ok(())
}

/// `_reasoning_to_chat`: the chat effort (Python's vocabulary mapped).
fn reasoning_to_chat(reasoning: Option<&Value>) -> Result<Option<String>, ApiError> {
    let reasoning = match reasoning {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Object(reasoning)) => reasoning,
        Some(_) => return Err(unsupported("reasoning must be an object")),
    };
    let unknown = unknown_keys(
        reasoning,
        &["effort", "summary", "context", SUMMARY_DELIVERY_KEY],
    );
    if !unknown.is_empty() {
        return Err(unsupported(format!(
            "reasoning has unsupported key(s): {}",
            unknown.join(", ")
        )));
    }
    check_summary_delivery(reasoning, "reasoning")?;
    for key in ["summary", "context"] {
        if reasoning
            .get(key)
            .is_some_and(|v| !v.is_null() && !v.is_string())
        {
            return Err(unsupported(format!("reasoning.{key} must be a string")));
        }
    }
    let Some(raw) = reasoning.get("effort").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let requested = py_str(raw).trim().to_lowercase();
    match requested.as_str() {
        "off" | "none" => Ok(Some("off".to_owned())),
        "minimal" => Ok(Some("low".to_owned())),
        "max" => Ok(Some("xhigh".to_owned())),
        "auto" | "low" | "medium" | "high" | "xhigh" => Ok(Some(requested)),
        _ => Err(unsupported(
            "reasoning.effort must be one of: auto, off, none, minimal, low, medium, high, xhigh, max",
        )),
    }
}

/// `_validate_stream_options`.
fn check_stream_options(options: Option<&Value>) -> Result<(), ApiError> {
    let options = match options {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Object(options)) => options,
        Some(_) => return Err(unsupported("stream_options must be an object")),
    };
    let unknown = unknown_keys(
        options,
        &["include_usage", "include_obfuscation", SUMMARY_DELIVERY_KEY],
    );
    if !unknown.is_empty() {
        return Err(unsupported(format!(
            "stream_options has unsupported key(s): {}",
            unknown.join(", ")
        )));
    }
    check_summary_delivery(options, "stream_options")?;
    for key in ["include_usage", "include_obfuscation"] {
        if options.get(key).is_some_and(|v| !v.is_boolean()) {
            return Err(unsupported(format!(
                "stream_options.{key} must be a boolean"
            )));
        }
    }
    if options.get("include_obfuscation") == Some(&Value::Bool(true)) {
        return Err(unsupported(
            "stream_options.include_obfuscation=true is not supported: MTPLX does not implement Responses stream padding",
        ));
    }
    Ok(())
}

/// A pydantic `float` field's value as JSON (`0` becomes `0.0`).
fn float_value(body: &Map<String, Value>, key: &str) -> Result<Value, ApiError> {
    Ok(float_field(body, key)?.map_or(Value::Null, |f| json!(f)))
}

fn int_value(body: &Map<String, Value>, key: &str) -> Result<Value, ApiError> {
    Ok(int_field(body, key)?.map_or(Value::Null, |i| json!(i)))
}

/// `response_fields`: the response object's echo of the request.
fn response_fields(
    body: &Map<String, Value>,
    max_output_tokens: Value,
) -> Result<Map<String, Value>, ApiError> {
    let value = |key: &str| body.get(key).cloned().unwrap_or(Value::Null);
    let metadata = body
        .get("metadata")
        .and_then(Value::as_object)
        .map_or(Value::Null, |m| {
            Value::Object(
                m.iter()
                    .map(|(k, v)| (k.clone(), Value::String(py_str(v))))
                    .collect(),
            )
        });
    let tool_choice = body
        .get("tool_choice")
        .filter(|v| truthy(v))
        .cloned()
        .unwrap_or_else(|| json!("auto"));
    let tools = body
        .get("tools")
        .filter(|v| v.is_array())
        .cloned()
        .unwrap_or_else(|| json!([]));
    let mut fields = Map::new();
    fields.insert("instructions".into(), value("instructions"));
    fields.insert("metadata".into(), metadata);
    fields.insert("temperature".into(), float_value(body, "temperature")?);
    fields.insert("tool_choice".into(), tool_choice);
    fields.insert("tools".into(), tools);
    fields.insert("top_p".into(), float_value(body, "top_p")?);
    fields.insert("background".into(), json!(false));
    fields.insert("max_output_tokens".into(), max_output_tokens);
    fields.insert("previous_response_id".into(), Value::Null);
    fields.insert("prompt_cache_key".into(), value("prompt_cache_key"));
    fields.insert("reasoning".into(), value("reasoning"));
    fields.insert("service_tier".into(), value("service_tier"));
    fields.insert("text".into(), value("text"));
    fields.insert("user".into(), value("user"));
    Ok(fields)
}

/// `translate_request`: a Responses request as one chat request.
///
/// # Errors
///
/// pydantic's 422 for a field of the wrong type, else a 400
/// `Responses API: ...` for what the local subset does not support.
pub fn translate(body: &Value) -> Result<Conversion, ApiError> {
    let Value::Object(body) = body else {
        return Err(ApiError::validation(
            "Input should be a valid dictionary or object to extract fields from",
            Some("body".into()),
        ));
    };
    check_types(body)?;
    crate::compute_mode::check_fields(crate::compute_mode::SERVED, body)?;
    let checked = check_request(body)?;
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    let base_tools: Vec<Value> = present("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let groups = additional_tool_groups(present("input"))?;
    let added: Vec<Value> = groups
        .iter()
        .flat_map(|(_, group)| group.iter().cloned())
        .collect();
    let all_tools: Vec<Value>;
    let tool_list: Option<&[Value]> = if added.is_empty() {
        present("tools")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
    } else {
        all_tools = base_tools.iter().chain(&added).cloned().collect();
        Some(&all_tools)
    };
    let (tools, ranges) = convert_tools(tool_list)?;
    let (inlined, inlined_names) = inline_groups(&tools, &ranges, base_tools.len(), &groups);
    let mut messages = input_to_messages(present("input"), &tools.flat_names, &inlined)?;
    if let Some(instructions) = str_field(body, "instructions")? {
        let leads_with_system = messages.first().is_some_and(|m| m["role"] == "system");
        if leads_with_system && !first_item_is_inlined(present("input"), &inlined) {
            let rest = messages[0]
                .get("content")
                .filter(|v| truthy(v))
                .map(py_str)
                .unwrap_or_default();
            messages[0]["content"] = json!(format!("{instructions}\n\n{rest}"));
        } else {
            messages.insert(0, json!({"role": "system", "content": instructions}));
        }
    }
    let (response_format, verbosity) = text_format_to_chat(present("text"))?;
    let effort = reasoning_to_chat(present("reasoning"))?;
    let metadata = chat_metadata(body, &checked, verbosity, effort.as_deref());
    if !tools.hosted.is_empty() {
        return Err(unsupported(format!(
            "hosted tool type(s) unavailable on local MTPLX: {}; client-executed function and namespace tools are supported",
            tools.hosted.join(", ")
        )));
    }
    let tool_choice = tool_choice_to_chat(present("tool_choice"), &tools)?;
    let parallel = bool_field(body, "parallel_tool_calls")?.unwrap_or(true);
    let stream = bool_field(body, "stream")?.unwrap_or(false);
    let max_tokens = checked.max_tokens.map_or(Value::Null, |v| json!(v));
    let chat = chat_body(
        body,
        messages,
        &max_tokens,
        ChatExtras {
            stream,
            tools: tools.chat.clone(),
            tool_choice,
            parallel,
            response_format,
            metadata,
            effort: effort.clone(),
        },
    )?;
    Ok(Conversion {
        chat,
        fields: response_fields(body, max_tokens)?,
        parallel_tool_calls: parallel,
        contract: tools.contract,
        inlined_tool_names: inlined_names,
        stream,
    })
}

/// What the chat body takes beyond the request's own fields.
struct ChatExtras {
    stream: bool,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    parallel: bool,
    response_format: Option<Value>,
    metadata: Map<String, Value>,
    effort: Option<String>,
}

/// The chat request body, its keys in `translate_request`'s order and only
/// those whose value is not `None`.
fn chat_body(
    body: &Map<String, Value>,
    messages: Vec<Value>,
    max_tokens: &Value,
    extras: ChatExtras,
) -> Result<Value, ApiError> {
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    let mut chat = Map::new();
    let mut put = |key: &str, value: Value| {
        if !value.is_null() {
            chat.insert(key.into(), value);
        }
    };
    put("model", present("model").cloned().unwrap_or(Value::Null));
    put("messages", Value::Array(messages));
    put("max_tokens", max_tokens.clone());
    put("temperature", float_value(body, "temperature")?);
    put("top_p", float_value(body, "top_p")?);
    put("top_k", int_value(body, "top_k")?);
    put("presence_penalty", float_value(body, "presence_penalty")?);
    put("frequency_penalty", float_value(body, "frequency_penalty")?);
    put("seed", int_value(body, "seed")?);
    put("stop", present("stop").cloned().unwrap_or(Value::Null));
    put("stream", json!(extras.stream));
    put("tools", extras.tools.map_or(Value::Null, Value::Array));
    put("tool_choice", extras.tool_choice.unwrap_or(Value::Null));
    put("parallel_tool_calls", json!(extras.parallel));
    put(
        "response_format",
        extras.response_format.unwrap_or(Value::Null),
    );
    put(
        "metadata",
        if extras.metadata.is_empty() {
            Value::Null
        } else {
            Value::Object(extras.metadata)
        },
    );
    put("user", present("user").cloned().unwrap_or(Value::Null));
    put(
        "reasoning_effort",
        extras.effort.clone().map_or(Value::Null, Value::String),
    );
    if extras.effort.as_deref() == Some("off") {
        put("enable_thinking", json!(false));
    }
    put("suppress_stats_footer", json!(true));
    Ok(Value::Object(chat))
}

/// What [`check_request`] read.
struct Checked {
    include: Vec<String>,
    prompt_cache_key: Option<String>,
    service_tier: Option<String>,
    max_tokens: Option<i64>,
}

/// `translate_request`'s refusals before the tools and input are read.
fn check_request(body: &Map<String, Value>) -> Result<Checked, ApiError> {
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    let mut extras: Vec<&str> = body
        .keys()
        .map(String::as_str)
        .filter(|k| !DECLARED.contains(k))
        .collect();
    if !extras.is_empty() {
        extras.sort_unstable();
        return Err(unsupported(format!(
            "unsupported field(s): {}",
            extras.join(", ")
        )));
    }
    if bool_field(body, "background")? == Some(true) {
        return Err(unsupported("background=true is not supported"));
    }
    if bool_field(body, "store")? == Some(true) {
        return Err(unsupported(
            "store=true is not supported; MTPLX has no Responses storage",
        ));
    }
    if present("previous_response_id").is_some_and(truthy) {
        return Err(unsupported(
            "previous_response_id is not supported; send the full conversation in input",
        ));
    }
    let include: Vec<String> = present("include")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    let mut bad_include: Vec<&str> = include
        .iter()
        .map(String::as_str)
        .filter(|v| *v != "reasoning.encrypted_content")
        .collect();
    if !bad_include.is_empty() {
        bad_include.sort_unstable();
        bad_include.dedup();
        return Err(unsupported(format!(
            "include has unsupported value(s): {}",
            bad_include.join(", ")
        )));
    }
    check_stream_options(present("stream_options"))?;
    let prompt_cache_key = str_field(body, "prompt_cache_key")?;
    if prompt_cache_key.is_some_and(|key| key.trim().is_empty()) {
        return Err(unsupported("prompt_cache_key must not be empty"));
    }
    let service_tier = str_field(body, "service_tier")?;
    if service_tier.is_some_and(|tier| !matches!(tier, "auto" | "default")) {
        return Err(unsupported(
            "service_tier is only supported as auto or default on this local server",
        ));
    }
    let mut max_values: Vec<i64> = Vec::new();
    for key in ["max_output_tokens", "max_tokens", "max_completion_tokens"] {
        if let Some(value) = int_field(body, key)? {
            max_values.push(value);
        }
    }
    if max_values.iter().any(|v| *v != max_values[0]) {
        return Err(unsupported(
            "max_output_tokens, max_tokens, and max_completion_tokens disagree",
        ));
    }
    Ok(Checked {
        include,
        prompt_cache_key: prompt_cache_key.map(str::to_owned),
        service_tier: service_tier.map(str::to_owned),
        max_tokens: max_values.first().copied(),
    })
}

/// The chat tools each `additional_tools` item declared, by input index, and
/// their names.
fn inline_groups(
    tools: &Tools,
    ranges: &[(usize, usize)],
    base: usize,
    groups: &[(usize, Vec<Value>)],
) -> (HashMap<usize, Vec<Value>>, Vec<String>) {
    let mut inlined: HashMap<usize, Vec<Value>> = HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let Some(chat_tools) = tools.chat.as_ref().filter(|_| !groups.is_empty()) else {
        return (inlined, names);
    };
    let mut cursor = base;
    for (input_index, group) in groups {
        let mut converted: Vec<Value> = Vec::new();
        for _ in group {
            let (start, end) = ranges[cursor];
            cursor += 1;
            converted.extend_from_slice(&chat_tools[start..end]);
        }
        if converted.is_empty() {
            continue;
        }
        for tool in &converted {
            if let Some(name) = tool["function"]["name"].as_str().filter(|n| !n.is_empty())
                && !names.iter().any(|seen| seen == name)
            {
                names.push(name.to_owned());
            }
        }
        inlined.insert(*input_index, converted);
    }
    (inlined, names)
}

/// Whether the first input item after any reasoning is an inlined
/// `additional_tools` item (instructions then get their own system message).
fn first_item_is_inlined(input: Option<&Value>, inlined: &HashMap<usize, Vec<Value>>) -> bool {
    let Some(Value::Array(items)) = input else {
        return false;
    };
    if inlined.is_empty() {
        return false;
    }
    for (index, item) in items.iter().enumerate() {
        let Some(item) = item.as_object() else {
            return false;
        };
        match kind_of(item, "type").as_str() {
            "reasoning" => {}
            "additional_tools" => {
                if inlined.contains_key(&index) {
                    return true;
                }
            }
            _ => return false,
        }
    }
    false
}

/// The chat request's `metadata`: the client's, with the Responses options
/// recorded beside it.
fn chat_metadata(
    body: &Map<String, Value>,
    checked: &Checked,
    verbosity: Option<Value>,
    effort: Option<&str>,
) -> Map<String, Value> {
    let present = |key: &str| body.get(key).filter(|v| !v.is_null());
    let mut metadata: Map<String, Value> = present("metadata")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    for key in [
        "responses_reasoning_effort_requested",
        "responses_reasoning_effort_effective",
        "responses_reasoning_effort_downgraded",
    ] {
        metadata.shift_remove(key);
    }
    if let Some(key) = &checked.prompt_cache_key {
        metadata.entry("session_id").or_insert_with(|| json!(key));
    }
    if let Some(client) = present("client_metadata") {
        metadata.insert("responses_client_metadata".into(), client.clone());
    }
    if !checked.include.is_empty() {
        metadata.insert("responses_include".into(), json!(checked.include));
    }
    if let Some(tier) = &checked.service_tier {
        metadata.insert("responses_service_tier".into(), json!(tier));
    }
    if let Some(verbosity) = verbosity {
        metadata.insert("responses_text_verbosity".into(), verbosity);
    }
    let reasoning = present("reasoning").and_then(Value::as_object);
    for (key, target) in [
        ("summary", "responses_reasoning_summary"),
        ("context", "responses_reasoning_context"),
    ] {
        if let Some(value) = reasoning.and_then(|r| r.get(key)).filter(|v| !v.is_null()) {
            metadata.insert(target.into(), value.clone());
        }
    }
    if let Some(effort) = effort {
        metadata.insert("responses_reasoning_effort_requested".into(), json!(effort));
    }
    if let Some(options) = present("stream_options").filter(|v| truthy(v)) {
        metadata.insert("responses_stream_options".into(), options.clone());
    }
    let controls = [
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "frequency_penalty",
    ]
    .iter()
    .any(|key| present(key).is_some());
    if controls || effort.is_some() {
        metadata.insert("allow_client_controls".into(), json!(true));
    }
    metadata
}

/// `_usage`: a chat `usage` as the Responses `usage`.
#[must_use]
pub fn usage_from_chat(usage: &Value) -> Value {
    let count = |value: Option<&Value>| value.and_then(Value::as_u64).unwrap_or(0);
    let input = count(usage.get("prompt_tokens"));
    let output = count(usage.get("completion_tokens"));
    let cached = count(usage.pointer("/prompt_tokens_details/cached_tokens"));
    let reasoning = count(usage.pointer("/completion_tokens_details/reasoning_tokens")).min(output);
    json!({
        "input_tokens": input,
        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": 0},
        "output_tokens": output,
        "output_tokens_details": {"reasoning_tokens": reasoning},
        "total_tokens": input + output,
    })
}

/// `_custom_input`: a custom tool's freeform input from the chat arguments.
fn custom_input(arguments: &str) -> String {
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(parsed)) if parsed.contains_key("input") => match &parsed["input"] {
            Value::String(text) => text.clone(),
            Value::Null => arguments.to_owned(),
            other => other.to_string(),
        },
        _ => arguments.to_owned(),
    }
}

/// `output_from_chat`: a chat completion's message as response items.
#[must_use]
pub fn output_from_chat(chat: &Value, contract: &OutputContract) -> Vec<Value> {
    let choice = chat.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let status = if choice.get("finish_reason") == Some(&json!("length")) {
        "incomplete"
    } else {
        "completed"
    };
    let mut output = Vec::new();
    if let Some(content) = message.get("content").filter(|v| !v.is_null()) {
        output.push(json!({
            "id": uuid_hex("msg_"),
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": py_str(content),
                "annotations": [],
                "logprobs": [],
            }],
        }));
    }
    for call in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let Some(function) = call.get("function").and_then(Value::as_object) else {
            continue;
        };
        let chat_name = trimmed(function, "name");
        if chat_name.is_empty() {
            continue;
        }
        let (name, namespace) = contract.identity(&chat_name);
        let call_id = call
            .get("id")
            .filter(|v| truthy(v))
            .map_or_else(|| uuid_hex("call_"), py_str);
        let raw_arguments = str_or_empty(function.get("arguments"));
        let mut item = if contract.custom_tool_names.contains(&chat_name) {
            json!({
                "id": uuid_hex("ctc_"),
                "type": "custom_tool_call",
                "call_id": call_id,
                "name": name,
                "input": custom_input(&raw_arguments),
            })
        } else {
            json!({
                "id": uuid_hex("fc_"),
                "type": "function_call",
                "status": status,
                "call_id": call_id,
                "name": name,
                "arguments": raw_arguments,
            })
        };
        if let Some(namespace) = namespace {
            item["namespace"] = json!(namespace);
        }
        output.push(item);
    }
    output
}

fn unix_float() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// `payload_from_chat`: the response object for a chat completion (or the
/// terminal chunk of a chat stream, with `output` the streamed items).
#[must_use]
pub fn payload_from_chat(
    chat: &Value,
    response_id: &str,
    created_at: Option<u64>,
    output: Option<Vec<Value>>,
    conversion: &Conversion,
) -> Value {
    let finish = chat.pointer("/choices/0/finish_reason");
    let status = if finish == Some(&json!("length")) {
        "incomplete"
    } else {
        "completed"
    };
    let created = created_at
        .or_else(|| chat.get("created").and_then(Value::as_u64))
        .unwrap_or_else(crate::ids::unix_now);
    let mut payload = Map::new();
    payload.insert("id".into(), json!(response_id));
    payload.insert("object".into(), json!("response"));
    payload.insert("created_at".into(), json!(created));
    payload.insert("status".into(), json!(status));
    payload.insert("error".into(), Value::Null);
    payload.insert(
        "incomplete_details".into(),
        if status == "incomplete" {
            json!({"reason": "max_output_tokens"})
        } else {
            Value::Null
        },
    );
    payload.insert(
        "model".into(),
        chat.get("model").cloned().unwrap_or(Value::Null),
    );
    payload.insert(
        "output".into(),
        Value::Array(output.unwrap_or_else(|| output_from_chat(chat, &conversion.contract))),
    );
    payload.insert(
        "parallel_tool_calls".into(),
        json!(conversion.parallel_tool_calls),
    );
    payload.insert(
        "usage".into(),
        usage_from_chat(chat.get("usage").unwrap_or(&Value::Null)),
    );
    payload.insert(
        "tool_choice".into(),
        conversion.fields["tool_choice"].clone(),
    );
    payload.insert("tools".into(), conversion.fields["tools"].clone());
    for (key, value) in &conversion.fields {
        payload.insert(key.clone(), value.clone());
    }
    if status == "completed" {
        payload.insert("completed_at".into(), json!(unix_float()));
    }
    Value::Object(payload)
}

/// One Responses stream event: its name and payload.
pub type Event = (&'static str, Value);

struct StreamTool {
    output_index: usize,
    id: String,
    name: String,
    custom: bool,
    raw_arguments: String,
}

/// `stream_from_chat_sse` as a state machine over the chat stream's content
/// and tool calls (reasoning is not sent, as Python does not send it).
pub struct ResponsesStream {
    id: String,
    model: String,
    created: u64,
    conversion: Conversion,
    sequence: u64,
    output: Vec<Value>,
    text_item: Option<usize>,
    text: String,
    tools: Vec<StreamTool>,
}

impl ResponsesStream {
    /// A stream for response `id` of `model`.
    #[must_use]
    pub fn new(id: String, model: String, conversion: Conversion) -> Self {
        Self {
            id,
            model,
            created: crate::ids::unix_now(),
            conversion,
            sequence: 0,
            output: Vec::new(),
            text_item: None,
            text: String::new(),
            tools: Vec::new(),
        }
    }

    fn event(&mut self, out: &mut Vec<Event>, name: &'static str, fields: Value) {
        self.sequence += 1;
        let mut payload = Map::new();
        payload.insert("type".into(), json!(name));
        payload.insert("sequence_number".into(), json!(self.sequence));
        if let Value::Object(fields) = fields {
            payload.extend(fields);
        }
        out.push((name, Value::Object(payload)));
    }

    fn base(&self, status: &str) -> Value {
        let mut response = Map::new();
        response.insert("id".into(), json!(self.id));
        response.insert("object".into(), json!("response"));
        response.insert("created_at".into(), json!(self.created));
        response.insert("status".into(), json!(status));
        response.insert("error".into(), Value::Null);
        response.insert("incomplete_details".into(), Value::Null);
        response.insert("model".into(), json!(self.model));
        response.insert("output".into(), Value::Array(self.output.clone()));
        response.insert(
            "parallel_tool_calls".into(),
            json!(self.conversion.parallel_tool_calls),
        );
        response.insert("usage".into(), Value::Null);
        for (key, value) in &self.conversion.fields {
            response.insert(key.clone(), value.clone());
        }
        Value::Object(response)
    }

    /// `response.created` and `response.in_progress`.
    pub fn start(&mut self, out: &mut Vec<Event>) {
        let created = self.base("in_progress");
        self.event(out, "response.created", json!({"response": created}));
        let progress = self.base("in_progress");
        self.event(out, "response.in_progress", json!({"response": progress}));
    }

    /// A content delta: the message item opens on the first.
    pub fn content(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        let index = if let Some(index) = self.text_item {
            index
        } else {
            let item = json!({
                "id": uuid_hex("msg_"),
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            });
            self.output.push(item.clone());
            let index = self.output.len() - 1;
            self.text_item = Some(index);
            self.event(
                out,
                "response.output_item.added",
                json!({"output_index": index, "item": item}),
            );
            let part = json!({"type": "output_text", "text": "", "annotations": []});
            self.output[index]["content"] = json!([part.clone()]);
            let item_id = self.output[index]["id"].clone();
            self.event(
                out,
                "response.content_part.added",
                json!({"item_id": item_id, "output_index": index, "content_index": 0, "part": part}),
            );
            index
        };
        self.text.push_str(text);
        let item_id = self.output[index]["id"].clone();
        self.event(
            out,
            "response.output_text.delta",
            json!({
                "item_id": item_id,
                "output_index": index,
                "content_index": 0,
                "delta": text,
                "logprobs": [],
            }),
        );
    }

    /// A whole chat tool call: its item, then its arguments.
    pub fn tool_call(
        &mut self,
        call_id: &str,
        chat_name: &str,
        arguments: &str,
        out: &mut Vec<Event>,
    ) {
        let (name, namespace) = self.conversion.contract.identity(chat_name);
        let custom = self
            .conversion
            .contract
            .custom_tool_names
            .contains(chat_name);
        let id = uuid_hex(if custom { "ctc_" } else { "fc_" });
        let call_id = if call_id.is_empty() {
            uuid_hex("call_")
        } else {
            call_id.to_owned()
        };
        let mut item = if custom {
            json!({"id": id, "type": "custom_tool_call", "call_id": call_id, "name": name, "input": ""})
        } else {
            json!({
                "id": id,
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": name,
                "arguments": "",
            })
        };
        if let Some(namespace) = namespace {
            item["namespace"] = json!(namespace);
        }
        let output_index = self.output.len();
        self.output.push(item.clone());
        self.event(
            out,
            "response.output_item.added",
            json!({"output_index": output_index, "item": item}),
        );
        if !custom && !arguments.is_empty() {
            self.output[output_index]["arguments"] = json!(arguments);
            self.event(
                out,
                "response.function_call_arguments.delta",
                json!({"item_id": id, "output_index": output_index, "delta": arguments}),
            );
        }
        self.tools.push(StreamTool {
            output_index,
            id,
            name,
            custom,
            raw_arguments: arguments.to_owned(),
        });
    }

    /// The items' closing events and the terminal response, for a chat
    /// stream that ended with `finish_reason` and `usage`.
    pub fn finish(&mut self, finish_reason: &str, usage: &Value, out: &mut Vec<Event>) {
        let status = if finish_reason == "length" {
            "incomplete"
        } else {
            "completed"
        };
        if let Some(index) = self.text_item {
            let item_id = self.output[index]["id"].clone();
            let text = self.text.clone();
            self.event(
                out,
                "response.output_text.done",
                json!({"item_id": item_id, "output_index": index, "content_index": 0, "text": text, "logprobs": []}),
            );
            let part = json!({"type": "output_text", "text": text, "annotations": []});
            self.output[index]["content"] = json!([part.clone()]);
            self.event(
                out,
                "response.content_part.done",
                json!({"item_id": item_id, "output_index": index, "content_index": 0, "part": part}),
            );
            self.output[index]["status"] = json!(status);
            let item = self.output[index].clone();
            self.event(
                out,
                "response.output_item.done",
                json!({"output_index": index, "item": item}),
            );
        }
        let tools = std::mem::take(&mut self.tools);
        for tool in &tools {
            let index = tool.output_index;
            if tool.custom {
                let input = custom_input(&tool.raw_arguments);
                if !input.is_empty() {
                    self.event(
                        out,
                        "response.custom_tool_call_input.delta",
                        json!({"item_id": tool.id, "output_index": index, "delta": input}),
                    );
                }
                self.output[index]["input"] = json!(input);
                self.event(
                    out,
                    "response.custom_tool_call_input.done",
                    json!({"item_id": tool.id, "output_index": index, "input": input}),
                );
            } else {
                let arguments = self.output[index]["arguments"].clone();
                self.event(
                    out,
                    "response.function_call_arguments.done",
                    json!({"item_id": tool.id, "output_index": index, "name": tool.name, "arguments": arguments}),
                );
                self.output[index]["status"] = json!(status);
            }
            let item = self.output[index].clone();
            self.event(
                out,
                "response.output_item.done",
                json!({"output_index": index, "item": item}),
            );
        }
        self.tools = tools;
        let chat = json!({
            "model": self.model,
            "choices": [{"finish_reason": finish_reason}],
            "usage": usage,
        });
        let response = payload_from_chat(
            &chat,
            &self.id,
            Some(self.created),
            Some(self.output.clone()),
            &self.conversion,
        );
        let terminal = if status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        self.event(out, terminal, json!({"response": response}));
    }

    /// An `error` event and `response.failed`.
    pub fn fail(&mut self, code: &str, message: &str, param: Option<&str>, out: &mut Vec<Event>) {
        self.event(
            out,
            "error",
            json!({"code": code, "message": message, "param": param}),
        );
        let mut failed = self.base("failed");
        failed["error"] = json!({"code": code, "message": message});
        self.event(out, "response.failed", json!({"response": failed}));
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{custom_input, namespace_chat_name, translate, valid_http_url};

    fn error(body: &serde_json::Value) -> String {
        translate(body).expect_err("refused").message
    }

    #[test]
    fn refuses_what_python_refuses() {
        assert_eq!(
            error(&json!({"input": "x", "foo": 1, "bar": 2})),
            "Responses API: unsupported field(s): bar, foo"
        );
        assert_eq!(
            error(&json!({"input": "x", "reasoning": {"effort": "extreme"}})),
            "Responses API: reasoning.effort must be one of: auto, off, none, minimal, low, medium, high, xhigh, max"
        );
        assert_eq!(
            error(&json!({"input": "x", "tools": [{"type": "web_search"}]})),
            "Responses API: hosted tool type(s) unavailable on local MTPLX: web_search; client-executed function and namespace tools are supported"
        );
        assert_eq!(
            error(
                &json!({"input": [{"type": "message", "role": "user", "content": [{"type": "image"}]}]})
            ),
            "Responses API: input[0].content[0][0].type='image' is not supported; only text content is supported"
        );
    }

    #[test]
    fn instructions_and_effort_reach_the_chat_request() {
        let conversion = translate(&json!({
            "instructions": "Be brief.",
            "input": [{"role": "developer", "content": "Rules."}, {"role": "user", "content": "Hi"}],
            "reasoning": {"effort": "minimal"},
            "max_output_tokens": 16,
            "temperature": 0,
        }))
        .expect("translates");
        let chat = &conversion.chat;
        assert_eq!(
            chat["messages"][0],
            json!({"role": "system", "content": "Be brief.\n\nRules."})
        );
        assert_eq!(chat["reasoning_effort"], "low");
        assert_eq!(chat["max_tokens"], 16);
        assert_eq!(chat["metadata"]["allow_client_controls"], true);
        assert_eq!(conversion.fields["temperature"], json!(0.0));
    }

    #[test]
    fn namespace_names_match_python() {
        let mut used = std::collections::HashSet::new();
        // hashlib.sha256(b"mcp__fs\0read file").hexdigest()[:12]
        let name = namespace_chat_name("mcp__fs", "read file", &mut used);
        assert_eq!(name, "ns_mcp__fs_read_file_77864816458b");
        assert_eq!(custom_input(r#"{"input": "patch"}"#), "patch");
        assert_eq!(custom_input("raw"), "raw");
        assert!(valid_http_url("https://example.com:8080/a.png"));
        assert!(!valid_http_url("https://user@example.com/a.png"));
        assert!(!valid_http_url("https://example.com:99999/a.png"));
    }
}
