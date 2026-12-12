//! The chat and completions bodies and stream chunks, as Python's chat route
//! (`openai.py:61594-61616`, the stream's `first`/`delta_payload_chunk`/`done`
//! at `:57953`, `:59111`, `:61171`) and completions route build them.
//!
//! The keys come in Python's order. `usage`, `timings` and `mtplx_stats` are
//! built by the caller ([`crate::Usage`], [`crate::Timings`]).

use serde_json::{Map, Value, json};

use crate::ChatMeta;

/// The `choices[0]` shared shape: index, then the payload, then the reason.
fn choice(payload_key: &str, payload: Value, finish_reason: Option<&str>) -> Map<String, Value> {
    let mut choice = Map::new();
    choice.insert("index".into(), json!(0));
    choice.insert(payload_key.into(), payload);
    choice.insert("finish_reason".into(), json!(finish_reason));
    choice
}

/// The envelope of every body and chunk: `id`, `object`, `created`, `model`,
/// `choices: [choice]`.
fn envelope(meta: &ChatMeta, object: &str, choice: Map<String, Value>) -> Map<String, Value> {
    let mut body = Map::new();
    body.insert("id".into(), json!(meta.id));
    body.insert("object".into(), json!(object));
    body.insert("created".into(), json!(meta.created));
    body.insert("model".into(), json!(meta.model));
    body.insert("choices".into(), Value::Array(vec![Value::Object(choice)]));
    body
}

/// The closing parts of a finished body or final chunk.
pub struct Totals {
    /// `usage`.
    pub usage: Value,
    /// `mtplx_stats`.
    pub stats: Value,
    /// `timings`.
    pub timings: Value,
}

impl Totals {
    fn append(self, body: &mut Map<String, Value>) {
        body.insert("usage".into(), self.usage);
        body.insert("mtplx_stats".into(), self.stats);
        body.insert("timings".into(), self.timings);
    }
}

/// The non-stream `chat.completion` body. `logprobs`, when given, follows
/// `finish_reason` in the choice.
#[must_use]
pub fn chat_completion(
    meta: &ChatMeta,
    message: Value,
    finish_reason: &str,
    logprobs: Option<Value>,
    totals: Totals,
) -> Value {
    let mut choice = choice("message", message, Some(finish_reason));
    if let Some(logprobs) = logprobs {
        choice.insert("logprobs".into(), logprobs);
    }
    let mut body = envelope(meta, "chat.completion", choice);
    totals.append(&mut body);
    Value::Object(body)
}

/// A `chat.completion.chunk` carrying `delta`, with `finish_reason: null`.
#[must_use]
pub fn chat_chunk(meta: &ChatMeta, delta: Value) -> Value {
    Value::Object(envelope(
        meta,
        "chat.completion.chunk",
        choice("delta", delta, None),
    ))
}

/// The first chunk of a stream: `delta: {"role": "assistant"}`.
#[must_use]
pub fn chat_role_chunk(meta: &ChatMeta) -> Value {
    chat_chunk(meta, json!({"role": "assistant"}))
}

/// The last chunk before `[DONE]`: an empty delta, the finish reason, and the
/// totals.
#[must_use]
pub fn chat_final_chunk(meta: &ChatMeta, finish_reason: &str, totals: Totals) -> Value {
    let mut body = envelope(
        meta,
        "chat.completion.chunk",
        choice("delta", json!({}), Some(finish_reason)),
    );
    totals.append(&mut body);
    Value::Object(body)
}

/// `{"content": text}`.
#[must_use]
pub fn content_delta(text: &str) -> Value {
    json!({"content": text})
}

/// `{"reasoning_content": text}`.
#[must_use]
pub fn reasoning_delta(text: &str) -> Value {
    json!({"reasoning_content": text})
}

/// The delta that opens a streamed tool call: its name, empty arguments, id
/// and type, in Python's key order.
#[must_use]
pub fn tool_call_start_delta(index: usize, id: &str, name: &str) -> Value {
    json!({"tool_calls": [{
        "index": index,
        "function": {"name": name, "arguments": ""},
        "id": id,
        "type": "function",
    }]})
}

/// A fragment of a streamed tool call's arguments.
#[must_use]
pub fn tool_call_arguments_delta(index: usize, arguments: &str) -> Value {
    json!({"tool_calls": [{"index": index, "function": {"arguments": arguments}}]})
}

/// The non-stream `text_completion` body.
#[must_use]
pub fn completion(
    meta: &ChatMeta,
    text: &str,
    finish_reason: &str,
    logprobs: Option<Value>,
    totals: Totals,
) -> Value {
    let mut choice = choice("text", json!(text), Some(finish_reason));
    if let Some(logprobs) = logprobs {
        choice.insert("logprobs".into(), logprobs);
    }
    let mut body = envelope(meta, "text_completion", choice);
    totals.append(&mut body);
    Value::Object(body)
}

/// A streamed `text_completion` chunk with new text.
#[must_use]
pub fn completion_chunk(meta: &ChatMeta, text: &str) -> Value {
    Value::Object(envelope(
        meta,
        "text_completion",
        choice("text", json!(text), None),
    ))
}

/// The last completions chunk: empty text, the finish reason, the totals.
#[must_use]
pub fn completion_final_chunk(meta: &ChatMeta, finish_reason: &str, totals: Totals) -> Value {
    let mut body = envelope(
        meta,
        "text_completion",
        choice("text", json!(""), Some(finish_reason)),
    );
    totals.append(&mut body);
    Value::Object(body)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        Totals, chat_completion, chat_final_chunk, chat_role_chunk, completion_chunk,
        tool_call_start_delta,
    };
    use crate::ChatMeta;

    fn meta() -> ChatMeta {
        ChatMeta {
            id: "chatcmpl-1".into(),
            created: 7,
            model: "m".into(),
        }
    }

    fn totals() -> Totals {
        Totals {
            usage: json!({"prompt_tokens": 1}),
            stats: json!({}),
            timings: json!({}),
        }
    }

    #[test]
    fn bodies_keep_python_key_order() {
        let body = chat_completion(
            &meta(),
            json!({"role": "assistant"}),
            "stop",
            None,
            totals(),
        );
        assert_eq!(
            serde_json::to_string(&body).unwrap(),
            r#"{"id":"chatcmpl-1","object":"chat.completion","created":7,"model":"m","choices":[{"index":0,"message":{"role":"assistant"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1},"mtplx_stats":{},"timings":{}}"#
        );
        assert_eq!(
            serde_json::to_string(&chat_role_chunk(&meta())).unwrap(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":7,"model":"m","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#
        );
        let last = chat_final_chunk(&meta(), "length", totals());
        assert_eq!(last["choices"][0]["delta"], json!({}));
        assert_eq!(last["choices"][0]["finish_reason"], "length");
        assert_eq!(completion_chunk(&meta(), "x")["object"], "text_completion");
        assert_eq!(
            serde_json::to_string(&tool_call_start_delta(0, "call_1", "f")).unwrap(),
            r#"{"tool_calls":[{"index":0,"function":{"name":"f","arguments":""},"id":"call_1","type":"function"}]}"#
        );
    }
}
