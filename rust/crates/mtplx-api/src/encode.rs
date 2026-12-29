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

/// A streamed chat error frame: an empty delta, `finish_reason: "error"`,
/// and the error object at the top level, as Python's chat stream writes it.
#[must_use]
pub fn chat_error_chunk(meta: &ChatMeta, error: &Value) -> Value {
    let mut body = envelope(
        meta,
        "chat.completion.chunk",
        choice("delta", json!({}), Some("error")),
    );
    body.insert("error".to_owned(), error.clone());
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

/// The figures that close a scored prompt's body.
#[derive(Debug, Clone, Copy)]
pub struct ScoringTotals {
    /// The prompt's tokens.
    pub prompt_tokens: usize,
    /// Positions scored: every prompt token but the last.
    pub scored_positions: usize,
    /// Alternatives asked for at each position.
    pub top_k: usize,
    /// Rows per scoring forward.
    pub chunk_rows: usize,
    /// Seconds of the forwards and reductions.
    pub seconds: f64,
}

/// `/v1/completions` prompt scoring's body, as `_prompt_scoring_response`
/// builds it: the echoed `text` with its `logprobs`, finished `length`, the
/// prompt-only `usage` and the scoring `mtplx_stats`; no `timings`.
#[must_use]
pub fn prompt_scoring_body(
    meta: &ChatMeta,
    text: &str,
    logprobs: Value,
    totals: &ScoringTotals,
) -> Value {
    let mut choice = choice("text", json!(text), Some("length"));
    choice.insert("logprobs".into(), logprobs);
    let mut body = envelope(meta, "text_completion", choice);
    let n = totals.prompt_tokens;
    body.insert(
        "usage".into(),
        json!({"prompt_tokens": n, "completion_tokens": 0, "total_tokens": n}),
    );
    body.insert(
        "mtplx_stats".into(),
        json!({
            "mode": "prompt_scoring",
            "prefill_chunk_tokens": totals.chunk_rows,
            "prompt_tokens": n,
            "scored_positions": totals.scored_positions,
            "top_k": totals.top_k,
            "prompt_eval_time_s": totals.seconds,
        }),
    );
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

/// A streamed completions error frame: empty text, `finish_reason: "error"`,
/// and the error object at the top level, as Python's completions stream
/// writes it.
#[must_use]
pub fn completion_error_chunk(meta: &ChatMeta, error: &Value) -> Value {
    let mut body = envelope(
        meta,
        "text_completion",
        choice("text", json!(""), Some("error")),
    );
    body.insert("error".to_owned(), error.clone());
    Value::Object(body)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        ScoringTotals, Totals, chat_completion, chat_error_chunk, chat_final_chunk,
        chat_role_chunk, completion_chunk, completion_error_chunk, prompt_scoring_body,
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

    /// Python's streamed error frames keep the chunk envelope, finish with
    /// `"error"` and carry the error object after the choices.
    #[test]
    fn error_frames_are_chunks_with_the_error_at_the_top() {
        let error = json!({"message": "bad", "type": "server_error", "code": "x", "param": null});
        assert_eq!(
            serde_json::to_string(&chat_error_chunk(&meta(), &error)).unwrap(),
            r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":7,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"error"}],"error":{"message":"bad","type":"server_error","code":"x","param":null}}"#
        );
        assert_eq!(
            serde_json::to_string(&completion_error_chunk(&meta(), &error)).unwrap(),
            r#"{"id":"chatcmpl-1","object":"text_completion","created":7,"model":"m","choices":[{"index":0,"text":"","finish_reason":"error"}],"error":{"message":"bad","type":"server_error","code":"x","param":null}}"#
        );
    }

    /// Python's scoring body, key for key: no `timings`, no
    /// `system_fingerprint`, the prompt-only usage.
    #[test]
    fn a_scored_prompt_answers_in_pythons_key_order() {
        let totals = ScoringTotals {
            prompt_tokens: 3,
            scored_positions: 2,
            top_k: 1,
            chunk_rows: 256,
            seconds: 0.042,
        };
        let body = prompt_scoring_body(&meta(), "a b", json!({"tokens": []}), &totals);
        assert_eq!(
            serde_json::to_string(&body).expect("JSON"),
            r#"{"id":"chatcmpl-1","object":"text_completion","created":7,"model":"m","choices":[{"index":0,"text":"a b","finish_reason":"length","logprobs":{"tokens":[]}}],"usage":{"prompt_tokens":3,"completion_tokens":0,"total_tokens":3},"mtplx_stats":{"mode":"prompt_scoring","prefill_chunk_tokens":256,"prompt_tokens":3,"scored_positions":2,"top_k":1,"prompt_eval_time_s":0.042}}"#
        );
    }
}
