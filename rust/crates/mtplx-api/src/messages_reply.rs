//! The Messages API answer, as `openai.py` builds it from the chat route's:
//! the non-stream body (`_anthropic_payload_from_openai`) and the stream
//! (`_anthropic_stream_from_openai_sse`) as a state machine over the chat
//! stream's reasoning, content and tool calls.

use serde_json::{Map, Value, json};

use crate::ids::{random_hex, uuid_hex};
use crate::pyjson::str_or_empty;

/// The signature every thinking block carries.
const SIGNATURE: &str = "mtplx-reasoning";

/// `_anthropic_usage_from_openai_usage`: the prompt total split into the
/// uncached part and the cached prefix (Anthropic's fields are disjoint).
#[must_use]
pub fn usage_from_chat(usage: &Value) -> Value {
    let count = |value: Option<&Value>| value.and_then(Value::as_u64).unwrap_or(0);
    let prompt = count(usage.get("prompt_tokens"));
    let cached = count(usage.pointer("/prompt_tokens_details/cached_tokens")).min(prompt);
    json!({
        "input_tokens": prompt - cached,
        "output_tokens": count(usage.get("completion_tokens")),
        "cache_read_input_tokens": cached,
    })
}

/// `_matched_stop_sequence`: the client stop sequence the generation ended
/// on, from `mtplx_stats`.
#[must_use]
pub fn matched_stop(stats: &Value) -> Option<String> {
    stats
        .get("stop_sequence_matched")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

/// `_anthropic_stop_reason`: a budget cut first, then a stop sequence, then
/// tool use, then a natural end.
#[must_use]
pub fn stop_reason(finish_reason: &str, has_tool_calls: bool, matched: bool) -> &'static str {
    if finish_reason == "length" {
        "max_tokens"
    } else if matched {
        "stop_sequence"
    } else if has_tool_calls || finish_reason == "tool_calls" {
        "tool_use"
    } else {
        "end_turn"
    }
}

/// `_anthropic_tool_input_from_arguments`: the arguments as an object, or
/// `{}`.
#[must_use]
pub fn tool_input(arguments: Option<&Value>) -> Value {
    match arguments {
        Some(object @ Value::Object(_)) => object.clone(),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text.trim()) {
            Ok(object @ Value::Object(_)) => object,
            _ => json!({}),
        },
        _ => json!({}),
    }
}

fn fallback_call_id() -> String {
    format!("call_{}", random_hex(24))
}

/// `_anthropic_payload_from_openai`: the Messages body for a chat
/// completion body.
#[must_use]
pub fn payload_from_chat(chat: &Value) -> Value {
    let choice = chat.pointer("/choices/0").cloned().unwrap_or(Value::Null);
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let text = {
        let content = str_or_empty(message.get("content"));
        if content.is_empty() {
            str_or_empty(choice.get("text"))
        } else {
            content
        }
    };
    let mut content: Vec<Value> = Vec::new();
    if let Some(reasoning) = message
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|r| !r.trim().is_empty())
    {
        content.push(json!({"type": "thinking", "thinking": reasoning, "signature": SIGNATURE}));
    }
    if !text.is_empty() {
        content.push(json!({"type": "text", "text": text}));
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
        let name = str_or_empty(function.get("name")).trim().to_owned();
        if name.is_empty() {
            continue;
        }
        let id = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .map_or_else(fallback_call_id, str::to_owned);
        content.push(json!({
            "type": "tool_use",
            "id": id,
            "name": name,
            "input": tool_input(function.get("arguments")),
        }));
    }
    if content.is_empty() {
        content.push(json!({"type": "text", "text": ""}));
    }
    let stats = chat.get("mtplx_stats").cloned().unwrap_or(Value::Null);
    let matched = matched_stop(&stats);
    let finish = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .filter(|f| !f.is_empty())
        .unwrap_or("stop");
    let has_tool_calls = content.iter().any(|block| block["type"] == "tool_use");
    json!({
        "id": uuid_hex("msg_"),
        "type": "message",
        "role": "assistant",
        "model": chat.get("model").cloned().unwrap_or(Value::Null),
        "content": content,
        "stop_reason": stop_reason(finish, has_tool_calls, matched.is_some()),
        "stop_sequence": matched,
        "usage": usage_from_chat(chat.get("usage").unwrap_or(&Value::Null)),
        "mtplx_stats": stats,
    })
}

/// One Messages stream event: its name and payload.
pub type Event = (&'static str, Value);

/// `_anthropic_stream_from_openai_sse` as a state machine.
pub struct MessagesStream {
    id: String,
    model: String,
    next_index: usize,
    text: Option<usize>,
    thinking: Option<usize>,
    opened_any: bool,
    opened_tool: bool,
    tool_blocks: Vec<usize>,
}

fn block_event(name: &'static str, index: usize, key: &str, value: Value) -> Event {
    let mut payload = Map::new();
    payload.insert("type".into(), json!(name));
    payload.insert("index".into(), json!(index));
    payload.insert(key.into(), value);
    (name, Value::Object(payload))
}

fn block_start(index: usize, block: Value) -> Event {
    block_event("content_block_start", index, "content_block", block)
}

fn block_delta(index: usize, delta: Value) -> Event {
    block_event("content_block_delta", index, "delta", delta)
}

fn block_stop(index: usize) -> Event {
    (
        "content_block_stop",
        json!({"type": "content_block_stop", "index": index}),
    )
}

impl MessagesStream {
    /// A stream for `model`.
    #[must_use]
    pub fn new(model: String) -> Self {
        Self {
            id: uuid_hex("msg_"),
            model,
            next_index: 0,
            text: None,
            thinking: None,
            opened_any: false,
            opened_tool: false,
            tool_blocks: Vec::new(),
        }
    }

    fn open(&mut self) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        self.opened_any = true;
        index
    }

    /// `message_start`, with zero usage.
    pub fn start(&mut self, out: &mut Vec<Event>) {
        out.push((
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": usage_from_chat(&Value::Null),
                },
            }),
        ));
    }

    /// A keep-alive before the first token: an empty thinking delta, in a
    /// thinking block opened for it when no block is open.
    pub fn keep_alive(&mut self, out: &mut Vec<Event>) {
        if self.thinking.is_none() && self.text.is_none() {
            let index = self.open();
            self.thinking = Some(index);
            out.push(block_start(
                index,
                json!({"type": "thinking", "thinking": "", "signature": SIGNATURE}),
            ));
        }
        if let Some(index) = self.thinking {
            out.push(block_delta(
                index,
                json!({"type": "thinking_delta", "thinking": ""}),
            ));
        }
    }

    /// Reasoning text: the text block closes, a thinking block opens.
    pub fn reasoning(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if let Some(index) = self.text.take() {
            out.push(block_stop(index));
        }
        let index = if let Some(index) = self.thinking {
            index
        } else {
            let index = self.open();
            self.thinking = Some(index);
            out.push(block_start(
                index,
                json!({"type": "thinking", "thinking": "", "signature": SIGNATURE}),
            ));
            index
        };
        out.push(block_delta(
            index,
            json!({"type": "thinking_delta", "thinking": text}),
        ));
    }

    /// Answer text: the thinking block closes, a text block opens.
    pub fn content(&mut self, text: &str, out: &mut Vec<Event>) {
        if text.is_empty() {
            return;
        }
        if let Some(index) = self.thinking.take() {
            out.push(block_stop(index));
        }
        let index = if let Some(index) = self.text {
            index
        } else {
            let index = self.open();
            self.text = Some(index);
            out.push(block_start(index, json!({"type": "text", "text": ""})));
            index
        };
        out.push(block_delta(
            index,
            json!({"type": "text_delta", "text": text}),
        ));
    }

    /// A whole tool call: open blocks close, a `tool_use` block opens and
    /// takes the arguments as one JSON delta.
    pub fn tool_call(&mut self, id: &str, name: &str, arguments: &str, out: &mut Vec<Event>) {
        if let Some(index) = self.text.take() {
            out.push(block_stop(index));
        }
        if let Some(index) = self.thinking.take() {
            out.push(block_stop(index));
        }
        let index = self.open();
        self.opened_tool = true;
        self.tool_blocks.push(index);
        let id = if id.is_empty() {
            fallback_call_id()
        } else {
            id.to_owned()
        };
        out.push(block_start(
            index,
            json!({"type": "tool_use", "id": id, "name": name, "input": {}}),
        ));
        if !arguments.is_empty() {
            out.push(block_delta(
                index,
                json!({"type": "input_json_delta", "partial_json": arguments}),
            ));
        }
    }

    /// The closing events of a chat stream that ended with `finish_reason`,
    /// its `usage` and `mtplx_stats`.
    pub fn finish(
        &mut self,
        finish_reason: &str,
        usage: &Value,
        stats: &Value,
        out: &mut Vec<Event>,
    ) {
        let matched = matched_stop(stats);
        let reason = stop_reason(finish_reason, self.opened_tool, matched.is_some());
        if let Some(index) = self.text.take() {
            out.push(block_stop(index));
        }
        if let Some(index) = self.thinking.take() {
            out.push(block_stop(index));
        }
        for index in std::mem::take(&mut self.tool_blocks) {
            out.push(block_stop(index));
        }
        if !self.opened_any {
            let index = self.next_index;
            out.push(block_start(index, json!({"type": "text", "text": ""})));
            out.push(block_stop(index));
        }
        let mut delta = Map::new();
        delta.insert("type".into(), json!("message_delta"));
        delta.insert(
            "delta".into(),
            json!({"stop_reason": reason, "stop_sequence": matched}),
        );
        delta.insert("usage".into(), usage_from_chat(usage));
        if !stats.is_null() {
            delta.insert("mtplx_stats".into(), stats.clone());
        }
        out.push(("message_delta", Value::Object(delta)));
        out.push(("message_stop", json!({"type": "message_stop"})));
    }

    /// An `error` event; the stream ends with it.
    pub fn fail(&mut self, kind: &str, message: &str, out: &mut Vec<Event>) {
        out.push((
            "error",
            json!({"type": "error", "error": {"type": kind, "message": message}}),
        ));
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{MessagesStream, payload_from_chat, usage_from_chat};

    #[test]
    fn usage_splits_the_cached_prefix() {
        let usage = json!({"prompt_tokens": 175, "completion_tokens": 27, "prompt_tokens_details": {"cached_tokens": 175}});
        assert_eq!(
            usage_from_chat(&usage),
            json!({"input_tokens": 0, "output_tokens": 27, "cache_read_input_tokens": 175})
        );
    }

    #[test]
    fn a_tool_call_body_and_stream() {
        let chat = json!({
            "model": "m",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": null,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}],
            }}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        });
        let body = payload_from_chat(&chat);
        assert_eq!(body["stop_reason"], "tool_use");
        assert_eq!(
            body["content"],
            json!([{"type": "tool_use", "id": "call_1", "name": "f", "input": {"a": 1}}])
        );
        let mut stream = MessagesStream::new("m".into());
        let mut out = Vec::new();
        stream.start(&mut out);
        stream.reasoning("hm", &mut out);
        stream.tool_call("call_1", "f", "{\"a\":1}", &mut out);
        stream.finish("tool_calls", &json!({}), &json!(null), &mut out);
        let names: Vec<&str> = out.iter().map(|(name, _)| *name).collect();
        assert_eq!(
            names,
            [
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(out[7].1["delta"]["stop_reason"], "tool_use");
    }
}
