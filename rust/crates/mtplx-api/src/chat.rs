//! The chat pipeline's output: what every text route encodes.
//!
//! The server turns engine tokens into [`ChatEvent`]s (reasoning text, content
//! text, tool calls, and one [`Finish`]); the chat, Responses and Messages
//! encoders turn the same sequence into their bodies. [`Usage`] and
//! [`Timings`] are Python's `_usage_payload` and `_build_timings`
//! (`openai.py:49448`, `:49477`).

use serde_json::{Map, Value, json};

use crate::ApiError;

/// Why a generation ended, as the chat route names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token or stop string (and a cancelled request).
    Stop,
    /// `max_tokens` was reached.
    Length,
    /// The model called tools, and the length limit did not cut it.
    ToolCalls,
}

impl FinishReason {
    /// The wire name: `stop`, `length` or `tool_calls`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }

    /// The reason a wire name names.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "stop" => Some(Self::Stop),
            "length" => Some(Self::Length),
            "tool_calls" => Some(Self::ToolCalls),
            _ => None,
        }
    }
}

/// Token counts of one request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Usage {
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Generated tokens.
    pub completion_tokens: usize,
    /// Prompt tokens served from a cache, when the server knows.
    pub cached_tokens: Option<usize>,
    /// Generated tokens that were reasoning, when the server knows.
    pub reasoning_tokens: Option<usize>,
}

impl Usage {
    /// `_usage_payload`: `prompt_tokens`, `completion_tokens`, `total_tokens`,
    /// and `prompt_tokens_details.cached_tokens` and
    /// `completion_tokens_details.reasoning_tokens` when known (clamped to
    /// their totals).
    #[must_use]
    pub fn to_openai(&self) -> Value {
        let mut usage = json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        });
        if let Some(cached) = self.cached_tokens {
            usage["prompt_tokens_details"] =
                json!({"cached_tokens": cached.min(self.prompt_tokens)});
        }
        if let Some(reasoning) = self.reasoning_tokens {
            usage["completion_tokens_details"] =
                json!({"reasoning_tokens": reasoning.min(self.completion_tokens)});
        }
        usage
    }
}

/// How long the request took, for `timings`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timings {
    /// Prompt tokens.
    pub prompt_n: usize,
    /// Generated tokens.
    pub predicted_n: usize,
    /// Prefill seconds.
    pub prompt_seconds: f64,
    /// Decode seconds.
    pub decode_seconds: f64,
    /// Drafted tokens (speculative decoding).
    pub draft_n: usize,
    /// Accepted drafted tokens.
    pub draft_n_accepted: usize,
}

/// Python's `round(x, 3)` for the finite, non-negative values timings carry.
fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

impl Timings {
    /// `_build_timings`: milliseconds and rates rounded to three decimals.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let rate = |count: usize, seconds: f64| {
            if seconds > 0.0 {
                // Token counts are far below 2^52, so the conversion is exact.
                let count = f64::from(u32::try_from(count).unwrap_or(u32::MAX));
                round3(count / seconds)
            } else {
                0.0
            }
        };
        json!({
            "prompt_n": self.prompt_n,
            "predicted_n": self.predicted_n,
            "prompt_ms": round3(self.prompt_seconds * 1000.0),
            "predicted_ms": round3(self.decode_seconds * 1000.0),
            "prompt_per_second": rate(self.prompt_n, self.prompt_seconds),
            "predicted_per_second": rate(self.predicted_n, self.decode_seconds),
            "draft_n": self.draft_n,
            "draft_n_accepted": self.draft_n_accepted,
        })
    }
}

/// How a generation ended.
#[derive(Debug, Clone, PartialEq)]
pub struct Finish {
    /// The finish reason.
    pub reason: FinishReason,
    /// Token counts.
    pub usage: Usage,
    /// Timings.
    pub timings: Timings,
    /// The stop string that ended the text, when one did.
    pub stop_sequence: Option<String>,
    /// `mtplx_stats`: the server's extension block (an object, or null).
    pub stats: Value,
}

/// One step of a chat completion's output.
#[derive(Debug, Clone, PartialEq)]
pub enum ChatEvent {
    /// The prompt is still prefilling; Python sends a `: keep-alive` comment
    /// (Responses turns it into `response.in_progress`, Messages into an
    /// empty thinking delta).
    KeepAlive,
    /// New reasoning text (`delta.reasoning_content`).
    Reasoning(String),
    /// New answer text (`delta.content`).
    Content(String),
    /// A tool call begins: `delta.tool_calls[{index, id, type, function.name, arguments: ""}]`.
    ToolCallStart {
        /// The call's position among this response's calls.
        index: usize,
        /// `call_<24 hex>`.
        id: String,
        /// The function's name.
        name: String,
    },
    /// More of a tool call's arguments: `delta.tool_calls[{index, function.arguments}]`.
    ToolCallArguments {
        /// The call's position.
        index: usize,
        /// A fragment of the arguments' compact JSON.
        arguments: String,
    },
    /// The generation finished.
    Finish(Finish),
    /// The generation failed.
    Error(ApiError),
}

/// What identifies one chat completion in its bodies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMeta {
    /// `id` (`chatcmpl-…`, `cmpl-…`).
    pub id: String,
    /// `created`, in Unix seconds.
    pub created: u64,
    /// `model`.
    pub model: String,
}

/// One tool call of a finished message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// `call_<24 hex>`.
    pub id: String,
    /// The function's name.
    pub name: String,
    /// The arguments as compact JSON text.
    pub arguments: String,
}

impl ToolCall {
    /// The `tool_calls[]` entry of a chat message.
    #[must_use]
    pub fn to_openai(&self) -> Value {
        json!({
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        })
    }
}

/// A finished assistant message, accumulated from events.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Message {
    /// `reasoning_content`.
    pub reasoning: String,
    /// `content`.
    pub content: String,
    /// `tool_calls`, in index order.
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    /// Fold one event in (`Finish`, `Error` and `KeepAlive` change nothing).
    pub fn push(&mut self, event: &ChatEvent) {
        match event {
            ChatEvent::Reasoning(text) => self.reasoning.push_str(text),
            ChatEvent::Content(text) => self.content.push_str(text),
            ChatEvent::ToolCallStart { index, id, name } => {
                if self.tool_calls.len() <= *index {
                    self.tool_calls.resize_with(index + 1, || ToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: String::new(),
                    });
                }
                let call = &mut self.tool_calls[*index];
                call.id.clone_from(id);
                call.name.clone_from(name);
            }
            ChatEvent::ToolCallArguments { index, arguments } => {
                if let Some(call) = self.tool_calls.get_mut(*index) {
                    call.arguments.push_str(arguments);
                }
            }
            ChatEvent::KeepAlive | ChatEvent::Finish(_) | ChatEvent::Error(_) => {}
        }
    }

    /// The chat `message` object: `role`, `content` (`null` when empty beside
    /// tool calls: `assistant_content or None`), and `reasoning_content` and
    /// `tool_calls` when present.
    #[must_use]
    pub fn to_openai(&self) -> Value {
        let mut message = Map::new();
        message.insert("role".into(), json!("assistant"));
        let content = if self.tool_calls.is_empty() || !self.content.is_empty() {
            json!(self.content)
        } else {
            Value::Null
        };
        message.insert("content".into(), content);
        if !self.reasoning.is_empty() {
            message.insert("reasoning_content".into(), json!(self.reasoning));
        }
        if !self.tool_calls.is_empty() {
            message.insert(
                "tool_calls".into(),
                Value::Array(self.tool_calls.iter().map(ToolCall::to_openai).collect()),
            );
        }
        Value::Object(message)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ChatEvent, FinishReason, Message, Timings, Usage};

    #[test]
    fn usage_matches_usage_payload() {
        let usage = Usage {
            prompt_tokens: 10,
            completion_tokens: 4,
            cached_tokens: Some(12),
            reasoning_tokens: Some(3),
        };
        assert_eq!(
            usage.to_openai(),
            json!({
                "prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 10},
                "completion_tokens_details": {"reasoning_tokens": 3},
            })
        );
        let bare = Usage {
            prompt_tokens: 1,
            completion_tokens: 2,
            ..Usage::default()
        };
        assert_eq!(
            bare.to_openai(),
            json!({"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3})
        );
    }

    #[test]
    fn timings_round_like_python() {
        let timings = Timings {
            prompt_n: 3,
            predicted_n: 7,
            prompt_seconds: 0.123_456_7,
            decode_seconds: 0.0,
            draft_n: 0,
            draft_n_accepted: 0,
        };
        let value = timings.to_json();
        assert_eq!(value["prompt_ms"], json!(123.457));
        assert_eq!(value["predicted_ms"], json!(0.0));
        assert_eq!(value["prompt_per_second"], json!(24.3));
        assert_eq!(value["predicted_per_second"], json!(0.0));
    }

    #[test]
    fn messages_fold_events() {
        let mut message = Message::default();
        for event in [
            ChatEvent::Reasoning("think".into()),
            ChatEvent::Content("hi".into()),
            ChatEvent::ToolCallStart {
                index: 0,
                id: "call_1".into(),
                name: "f".into(),
            },
            ChatEvent::ToolCallArguments {
                index: 0,
                arguments: "{\"a\":1}".into(),
            },
        ] {
            message.push(&event);
        }
        assert_eq!(
            message.to_openai(),
            json!({
                "role": "assistant", "content": "hi", "reasoning_content": "think",
                "tool_calls": [{"id": "call_1", "type": "function",
                                "function": {"name": "f", "arguments": "{\"a\":1}"}}],
            })
        );
        assert_eq!(
            FinishReason::parse("tool_calls"),
            Some(FinishReason::ToolCalls)
        );
    }
}
