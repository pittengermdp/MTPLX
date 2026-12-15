//! `encode_qwen4_chat` for text conversations.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;
use std::str::FromStr as _;
use std::sync::Arc;

use regex::Regex;
use serde_json::{Map, Value};
use tokenizers::Tokenizer;

use crate::effort::{Effort, resolve_effort};
use crate::pyjson::dumps;
use crate::reasoning::split_reasoning;
use crate::{Error, Result, tokenizer_json_path};

const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// `QWEN4_CONTROL_TOKENS`.
const CONTROL_TOKENS: [&str; 13] = [
    IM_START,
    IM_END,
    THINK_OPEN,
    THINK_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_CALL_CLOSE,
    "<|vision_start|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_end|>",
    "<|audio_start|>",
    "<|audio_pad|>",
    "<|audio_end|>",
];

/// How to render a conversation.
#[derive(Debug, Clone)]
pub struct ChatOptions {
    /// `reasoning_effort` of the request.
    pub reasoning_effort: Option<String>,
    /// `enable_thinking` of the request.
    pub enable_thinking: Option<bool>,
    /// Tool specs in the chat API form `{"type": "function", "function": {...}}`.
    pub tools: Vec<Value>,
    /// Keep the reasoning of every assistant turn, not only those after the last user turn.
    pub preserve_thinking: bool,
    /// Open an assistant turn at the end.
    pub add_generation_prompt: bool,
    /// Leave the last assistant message open; `None` decides as Python does.
    pub continue_final_message: Option<bool>,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: None,
            enable_thinking: None,
            tools: Vec::new(),
            preserve_thinking: true,
            add_generation_prompt: true,
            continue_final_message: None,
        }
    }
}

/// An encoded conversation.
#[derive(Debug, Clone)]
pub struct EncodedPrompt {
    /// The prompt's token ids.
    pub token_ids: Vec<u32>,
    /// The resolved reasoning effort.
    pub effort: Effort,
    /// Whether the generation prompt leaves a `<think>` block open.
    pub thinking_open: bool,
    /// Each image part's URL (a `data:` or http(s) URL), in the order of
    /// the image pads in `token_ids` (`_qwen4_extract_images_ordered`).
    pub images: Vec<String>,
}

enum Segment {
    Control(&'static str),
    Text(String),
    /// An image part: `<|vision_start|>`, one `<|image_pad|>` and
    /// `<|vision_end|>`, and the image's URL.
    Image(String),
}

/// The image part's URL, as `_qwen4_extract_images_ordered` reads it: the
/// `image_url` key if present, else `image`, either a string or an object
/// with a `url`.
fn image_url(part: &Map<String, Value>) -> Option<String> {
    let raw = if part.contains_key("image_url") {
        part.get("image_url")
    } else {
        part.get("image")
    }?;
    let url = match raw {
        Value::Object(inner) => inner.get("url")?,
        other => other,
    };
    url.as_str().filter(|u| !u.is_empty()).map(str::to_owned)
}

/// The Qwen4 chat encoder of a pack.
pub struct ChatEncoder {
    tokenizer: Arc<Tokenizer>,
    plain: Tokenizer,
    control_ids: HashMap<&'static str, u32>,
    forbidden: HashSet<u32>,
    control_split: Regex,
}

impl ChatEncoder {
    /// Build the encoder for the pack at `pack`, sharing `tokenizer`.
    ///
    /// # Errors
    ///
    /// Fails when the pack's tokenizer file cannot be read, or lacks a control
    /// token the encoder emits.
    pub fn new(pack: &Path, tokenizer: Arc<Tokenizer>) -> Result<Self> {
        let path = tokenizer_json_path(pack)?;
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        let mut state: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Tokenizer(format!("{}: {e}", path.display())))?;
        // `_plain_fast_backend`: no added tokens, no post-processor.
        if let Some(object) = state.as_object_mut() {
            object.insert("added_tokens".into(), Value::Array(Vec::new()));
            object.insert("post_processor".into(), Value::Null);
        }
        let plain = Tokenizer::from_str(&state.to_string())
            .map_err(|e| Error::Tokenizer(format!("plain copy of {}: {e}", path.display())))?;
        let mut control_ids = HashMap::new();
        for token in CONTROL_TOKENS {
            if let Some(id) = tokenizer.token_to_id(token) {
                control_ids.insert(token, id);
            }
        }
        for needed in [
            IM_START,
            IM_END,
            THINK_OPEN,
            THINK_CLOSE,
            TOOL_CALL_OPEN,
            TOOL_CALL_CLOSE,
        ] {
            if !control_ids.contains_key(needed) {
                return Err(Error::Tokenizer(format!(
                    "no control token id for {needed}"
                )));
            }
        }
        let forbidden = control_ids.values().copied().collect();
        let mut by_length = CONTROL_TOKENS.to_vec();
        by_length.sort_by_key(|t| std::cmp::Reverse(t.len()));
        let pattern = by_length
            .iter()
            .map(|t| regex::escape(t))
            .collect::<Vec<_>>()
            .join("|");
        let control_split = Regex::new(&pattern).map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(Self {
            tokenizer,
            plain,
            control_ids,
            forbidden,
            control_split,
        })
    }

    /// The tokenizer the encoder shares.
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// The id of a control token, such as `</think>`.
    #[must_use]
    pub fn control_id(&self, token: &str) -> Option<u32> {
        self.control_ids.get(token).copied()
    }

    /// Encode `messages` (chat API messages) as Python's `encode_qwen4_chat` does.
    ///
    /// # Errors
    ///
    /// Fails for an unknown reasoning effort, a video or audio part (the port
    /// serves images only), an image part without a URL, or when the
    /// tokenizer fails.
    pub fn encode(&self, messages: &[Value], options: &ChatOptions) -> Result<EncodedPrompt> {
        let effort = resolve_effort(options.reasoning_effort.as_deref(), options.enable_thinking)?;
        let ordered = order_tool_results(messages);
        let segments = build_segments(&ordered, &effort, options)?;
        let mut token_ids = Vec::new();
        let mut images = Vec::new();
        let control = |token: &str| {
            self.control_id(token)
                .ok_or_else(|| Error::Tokenizer(format!("no id for {token}")))
        };
        for segment in segments {
            match segment {
                Segment::Control(token) => token_ids.push(control(token)?),
                Segment::Text(text) => token_ids.extend(self.encode_text(&text)?),
                Segment::Image(url) => {
                    for token in ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"] {
                        token_ids.push(control(token)?);
                    }
                    images.push(url);
                }
            }
        }
        let thinking_open = options.add_generation_prompt
            && effort.thinking()
            && !continue_final(&ordered, options);
        Ok(EncodedPrompt {
            token_ids,
            effort,
            thinking_open,
            images,
        })
    }

    fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        self.plain
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| Error::Tokenizer(e.to_string()))
    }

    /// `_encode_text_anti_injection`.
    fn encode_text(&self, text: &str) -> Result<Vec<u32>> {
        let ids = self.encode_plain(text)?;
        if !ids.iter().any(|id| self.forbidden.contains(id)) {
            return Ok(ids);
        }
        let mut parts = Vec::new();
        let mut last = 0;
        for found in self.control_split.find_iter(text) {
            parts.push((&text[last..found.start()], false));
            parts.push((found.as_str(), true));
            last = found.end();
        }
        parts.push((&text[last..], false));
        if parts.len() == 1 {
            let count = text.chars().count();
            if count > 1 {
                let mid = text
                    .char_indices()
                    .nth(count / 2)
                    .map_or(text.len(), |(i, _)| i);
                let mut out = self.encode_plain(&text[..mid])?;
                out.extend(self.encode_plain(&text[mid..])?);
                return Ok(out);
            }
            return Ok(ids);
        }
        let mut out = Vec::new();
        for (part, control) in parts {
            if part.is_empty() {
                continue;
            }
            if control && part.len() > 1 {
                out.extend(self.encode_plain(&part[..1])?);
                out.extend(self.encode_plain(&part[1..])?);
            } else {
                out.extend(self.encode_plain(part)?);
            }
        }
        Ok(out)
    }
}

fn role_of(message: &Value) -> String {
    match message.get("role") {
        Some(Value::String(role)) => role.trim().to_lowercase(),
        Some(Value::Null | Value::Bool(false)) | None => String::new(),
        Some(other) => python_str(other).trim().to_lowercase(),
    }
}

/// `str(value)` for the JSON scalars a message can carry.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => other.to_string(),
    }
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::Bool(true)) => true,
    }
}

/// `order_messages_before_media`, without media: tool results follow the
/// order of the `tool_calls` ids of the assistant turn before them.
fn order_tool_results(messages: &[Value]) -> Vec<Value> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut index = 0;
    while index < messages.len() {
        let message = messages[index].clone();
        index += 1;
        let calls = (role_of(&message) == "assistant" && truthy(message.get("tool_calls")))
            .then(|| message.get("tool_calls").and_then(Value::as_array).cloned())
            .flatten();
        ordered.push(message);
        let Some(calls) = calls else { continue };
        let expected: Vec<String> = calls
            .iter()
            .filter_map(|c| c.get("id").filter(|v| !v.is_null()).map(python_str))
            .collect();
        let mut run = Vec::new();
        while index < messages.len() && role_of(&messages[index]) == "tool" {
            run.push(messages[index].clone());
            index += 1;
        }
        if run.is_empty() || expected.is_empty() {
            ordered.extend(run);
            continue;
        }
        let mut by_id: Vec<(String, Vec<Value>)> = Vec::new();
        let mut unmatched = Vec::new();
        for tool in run {
            let key = tool
                .get("tool_call_id")
                .filter(|v| !v.is_null())
                .map(python_str)
                .unwrap_or_default();
            if !key.is_empty() && expected.contains(&key) {
                match by_id.iter_mut().find(|(k, _)| *k == key) {
                    Some((_, bucket)) => bucket.push(tool),
                    None => by_id.push((key, vec![tool])),
                }
            } else {
                unmatched.push(tool);
            }
        }
        for id in &expected {
            if let Some(at) = by_id.iter().position(|(k, _)| k == id) {
                ordered.extend(by_id.remove(at).1);
            }
        }
        for (_, bucket) in by_id {
            ordered.extend(bucket);
        }
        ordered.extend(unmatched);
    }
    ordered
}

fn continue_final(messages: &[Value], options: &ChatOptions) -> bool {
    options.continue_final_message.unwrap_or_else(|| {
        !options.add_generation_prompt && messages.last().is_some_and(|m| role_of(m) == "assistant")
    })
}

fn media_kind(part: &Map<String, Value>) -> Option<&'static str> {
    let kind = part
        .get("type")
        .map(python_str)
        .unwrap_or_default()
        .trim()
        .to_lowercase();
    let has = |keys: &[&str]| keys.iter().any(|k| part.contains_key(*k));
    if ["image", "image_url", "input_image"].contains(&kind.as_str())
        || has(&["image", "image_url"])
    {
        Some("image")
    } else if ["video", "video_url", "input_video"].contains(&kind.as_str())
        || has(&["video", "video_url"])
    {
        Some("video")
    } else if ["audio", "audio_url", "input_audio"].contains(&kind.as_str())
        || has(&["audio", "audio_url", "input_audio"])
    {
        Some("audio")
    } else {
        None
    }
}

/// `_append_content_segments`: text, and image parts (video and audio are
/// refused: the port's tower serves images only).
fn push_content(segments: &mut Vec<Segment>, content: Option<&Value>) -> Result<()> {
    let push = |segments: &mut Vec<Segment>, text: String| {
        if !text.is_empty() {
            segments.push(Segment::Text(text));
        }
    };
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(text)) => push(segments, text.clone()),
        Some(Value::Array(parts)) => {
            for part in parts {
                match part {
                    Value::String(text) => push(segments, text.clone()),
                    Value::Object(part) => {
                        match media_kind(part) {
                            Some("image") => {
                                let url = image_url(part).ok_or_else(|| {
                                    Error::Request("an image part without a URL".into())
                                })?;
                                segments.push(Segment::Image(url));
                                continue;
                            }
                            Some(kind) => {
                                return Err(Error::Request(format!(
                                    "{kind} input is not supported by the Rust port"
                                )));
                            }
                            None => {}
                        }
                        if let Some(text) = part.get("text").filter(|t| !t.is_null()) {
                            push(segments, python_str(text));
                        }
                    }
                    _ => {}
                }
            }
        }
        Some(Value::Object(_)) => {
            return Err(Error::Request(
                "message content must be a string or a list of parts".into(),
            ));
        }
        Some(other) => push(segments, python_str(other)),
    }
    Ok(())
}

/// `_extract_assistant_reasoning_and_content`.
fn reasoning_and_content(message: &Value) -> (String, Option<Value>) {
    let explicit = match message.get("reasoning_content") {
        None | Some(Value::Null) => message.get("reasoning").filter(|v| !v.is_null()),
        Some(value) => Some(value),
    };
    let content = message.get("content").cloned();
    if let Some(explicit) = explicit {
        let text = python_str(explicit);
        if !text.trim().is_empty() {
            return (text.trim().to_owned(), content);
        }
    }
    if let Some(Value::String(text)) = &content
        && (text.contains(THINK_OPEN) || text.contains(THINK_CLOSE))
    {
        let parts = split_reasoning(text);
        return (parts.reasoning, Some(Value::String(parts.content)));
    }
    (String::new(), content)
}

/// `_normalize_tool_arguments`.
fn tool_arguments(arguments: Option<&Value>) -> Map<String, Value> {
    let single = |key: &str, value: Value| {
        let mut map = Map::new();
        map.insert(key.into(), value);
        map
    };
    match arguments {
        Some(Value::Object(map)) => map.clone(),
        None | Some(Value::Null) => Map::new(),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Map::new();
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(map)) => map,
                Ok(parsed) => single("value", parsed),
                Err(_) => single("raw", Value::String(text.clone())),
            }
        }
        Some(other) => single("value", other.clone()),
    }
}

/// `_normalize_tool_spec`.
fn tool_spec(tool: &Value) -> Value {
    let wrap = |function: Value| serde_json::json!({"type": "function", "function": function});
    match tool {
        Value::Object(map)
            if map.get("type").and_then(Value::as_str) == Some("function")
                && map.contains_key("function") =>
        {
            tool.clone()
        }
        Value::Object(map) if map.contains_key("function") => wrap(map["function"].clone()),
        other => wrap(other.clone()),
    }
}

fn text(s: &str) -> Segment {
    Segment::Text(s.to_owned())
}

/// `_build_qwen4_segments`.
fn build_segments(
    messages: &[Value],
    effort: &Effort,
    options: &ChatOptions,
) -> Result<Vec<Segment>> {
    let mut segs = vec![
        Segment::Control(IM_START),
        text("system\n"),
        Segment::Text(effort.system_directive()),
    ];
    if !options.tools.is_empty() {
        segs.push(text("\n\n"));
        segs.push(text(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        ));
        for tool in &options.tools {
            segs.push(Segment::Text(dumps(&tool_spec(tool))));
            segs.push(text("\n"));
        }
        segs.push(text(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        ));
        segs.push(Segment::Control(TOOL_CALL_OPEN));
        segs.push(text("\n"));
        segs.push(text(
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        ));
        segs.push(Segment::Control(TOOL_CALL_CLOSE));
    }
    segs.push(Segment::Control(IM_END));
    segs.push(text("\n"));

    let last_user = messages.iter().rposition(|m| role_of(m) == "user");
    let continuing = continue_final(messages, options);
    let last_index = messages.len().checked_sub(1);
    for (index, message) in messages.iter().enumerate() {
        let role = role_of(message);
        match role.as_str() {
            "system" | "developer" | "user" => {
                segs.push(Segment::Control(IM_START));
                segs.push(text(if role == "user" { "user\n" } else { "system\n" }));
                push_content(&mut segs, message.get("content"))?;
                segs.push(Segment::Control(IM_END));
                segs.push(text("\n"));
            }
            "tool" => {
                segs.push(Segment::Control(IM_START));
                segs.push(text("tool\n"));
                push_content(&mut segs, message.get("content"))?;
                segs.push(text("\n"));
                segs.push(Segment::Control(IM_END));
                segs.push(text("\n"));
            }
            "assistant" => {
                segs.push(Segment::Control(IM_START));
                segs.push(text("assistant\n"));
                let (reasoning, content) = reasoning_and_content(message);
                let keep = options.preserve_thinking || last_user.is_none_or(|u| index > u);
                let reasoning = if keep {
                    reasoning.trim().to_owned()
                } else {
                    String::new()
                };
                let content = match content {
                    Some(Value::String(s)) => Some(Value::String(s.trim().to_owned())),
                    other => other,
                };
                segs.push(Segment::Control(THINK_OPEN));
                if !reasoning.is_empty() {
                    segs.push(Segment::Text(reasoning));
                }
                segs.push(Segment::Control(THINK_CLOSE));
                push_content(&mut segs, content.as_ref())?;
                if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                    for call in calls.iter().filter(|c| c.is_object()) {
                        push_tool_call(&mut segs, call);
                    }
                }
                if !(Some(index) == last_index && continuing) {
                    segs.push(Segment::Control(IM_END));
                    segs.push(text("\n"));
                }
            }
            _ => {
                segs.push(Segment::Control(IM_START));
                segs.push(Segment::Text(format!("{role}\n")));
                push_content(&mut segs, message.get("content"))?;
                segs.push(Segment::Control(IM_END));
                segs.push(text("\n"));
            }
        }
    }
    if options.add_generation_prompt && !continuing {
        segs.push(Segment::Control(IM_START));
        segs.push(text("assistant\n"));
        segs.push(Segment::Control(THINK_OPEN));
        if !effort.thinking() {
            segs.push(Segment::Control(THINK_CLOSE));
        }
    }
    Ok(segs)
}

/// One `tool_calls` entry of an assistant turn: `_normalize_tool_call` and its rendering.
fn push_tool_call(segs: &mut Vec<Segment>, call: &Value) {
    let (name, arguments) = match call.get("function") {
        Some(function @ Value::Object(_)) => (function.get("name"), function.get("arguments")),
        _ => (call.get("name"), call.get("arguments")),
    };
    let name = if truthy(name) {
        name.map(python_str).unwrap_or_default()
    } else {
        String::new()
    };
    let mut body = format!("<function={name}>\n");
    for (key, value) in tool_arguments(arguments) {
        let rendered = match &value {
            Value::String(s) => s.clone(),
            other => dumps(other),
        };
        // Writing to a `String` cannot fail.
        let _ = write!(body, "<parameter={key}>\n{rendered}\n</parameter>\n");
    }
    body.push_str("</function>\n");
    segs.push(Segment::Control(TOOL_CALL_OPEN));
    segs.push(text("\n"));
    segs.push(Segment::Text(body));
    segs.push(Segment::Control(TOOL_CALL_CLOSE));
}
