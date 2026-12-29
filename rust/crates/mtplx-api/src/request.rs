//! What the chat route does to a request before it encodes the prompt:
//! reading its fields as `ChatCompletionRequest` declares them
//! (`openai.py:2510`), the early 400s of the route (`:56163-56176`), and the
//! tool-spec normalization.

use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::ApiError;
use crate::compute_mode;
use crate::constrained::{self, ConstraintSpec};

/// The most alternatives a logprobs request may ask for
/// (`MTPLX_PROMPT_LOGPROBS_MAX`'s default).
pub const LOGPROBS_TOP_K_LIMIT: i64 = 128;

/// The most prompt tokens a scoring request may send
/// (`MTPLX_PROMPT_SCORE_MAX_TOKENS`'s default).
pub const PROMPT_SCORE_MAX_TOKENS: i64 = 8192;

/// Python's `_env_int(name, default) or default`: the variable's value as
/// an integer, or `default` when it is unset, blank, not an integer or 0. A
/// negative value stays, as it does in Python.
#[must_use]
pub fn env_limit(raw: Option<&str>, default: i64) -> i64 {
    match raw.and_then(|raw| raw.trim().parse::<i64>().ok()) {
        None | Some(0) => default,
        Some(limit) => limit,
    }
}

/// `_logprobs_top_k_limit`: the top-K cap prompt scoring and first-token
/// logprobs share, read from `MTPLX_PROMPT_LOGPROBS_MAX` on each request as
/// Python reads it.
#[must_use]
pub fn logprobs_top_k_limit() -> i64 {
    env_limit(
        std::env::var("MTPLX_PROMPT_LOGPROBS_MAX").ok().as_deref(),
        LOGPROBS_TOP_K_LIMIT,
    )
}

/// The prompt-scoring length cap, read from `MTPLX_PROMPT_SCORE_MAX_TOKENS`
/// on each request as Python reads it.
#[must_use]
pub fn prompt_score_max_tokens() -> i64 {
    env_limit(
        std::env::var("MTPLX_PROMPT_SCORE_MAX_TOKENS")
            .ok()
            .as_deref(),
        PROMPT_SCORE_MAX_TOKENS,
    )
}

/// `_prompt_scoring_response`'s two 400s, in its order: `top_k` over the
/// shared logprobs cap `top_k_limit`, then a prompt of `prompt_tokens` over
/// `max_positions`.
///
/// # Errors
///
/// The 400 Python answers.
pub fn check_prompt_scoring(
    top_k: usize,
    prompt_tokens: usize,
    top_k_limit: i64,
    max_positions: i64,
) -> Result<(), ApiError> {
    if !i64::try_from(top_k).is_ok_and(|k| k <= top_k_limit) {
        return Err(ApiError::bad_request(format!(
            "logprobs={top_k} exceeds the prompt-scoring limit of {top_k_limit} \
             (MTPLX_PROMPT_LOGPROBS_MAX)"
        )));
    }
    if !i64::try_from(prompt_tokens).is_ok_and(|n| n <= max_positions) {
        return Err(ApiError::bad_request(format!(
            "prompt has {prompt_tokens} tokens; prompt scoring is limited to {max_positions} \
             (MTPLX_PROMPT_SCORE_MAX_TOKENS)"
        )));
    }
    Ok(())
}

/// Python's `repr()` of a string: single quotes, or double quotes when the
/// text holds a single quote and no double quote; backslashes, the quote and
/// control characters escaped.
#[must_use]
pub fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() => {
                let code = u32::from(c);
                let _ = if code < 0x100 {
                    write!(out, "\\x{code:02x}")
                } else if code < 0x1_0000 {
                    write!(out, "\\u{code:04x}")
                } else {
                    write!(out, "\\U{code:08x}")
                };
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's truth value of a JSON value: `false`, `null`, `0`, `""`, `[]`
/// and `{}` are false.
#[must_use]
pub fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `_normalize_stop_sequences`: a string or a list; non-strings and empty
/// strings dropped, duplicates dropped, at most four; anything else is no
/// stop at all.
#[must_use]
pub fn stop_sequences(stop: Option<&Value>) -> Vec<String> {
    let values: Vec<&Value> = match stop {
        Some(Value::String(_)) => stop.into_iter().collect(),
        Some(Value::Array(items)) => items.iter().collect(),
        _ => return Vec::new(),
    };
    let mut out: Vec<String> = Vec::new();
    for value in values {
        if let Some(text) = value.as_str().filter(|t| !t.is_empty())
            && !out.iter().any(|seen| seen == text)
        {
            out.push(text.to_owned());
        }
        if out.len() >= 4 {
            break;
        }
    }
    out
}

/// A body field that must be an integer, as pydantic reads `int | None`:
/// an integer, a boolean, or a float with no fractional part.
///
/// # Errors
///
/// The 422 pydantic reports for anything else.
pub fn int_field(body: &Map<String, Value>, key: &str) -> Result<Option<i64>, ApiError> {
    let invalid = |message: &str| ApiError::validation(message, Some(format!("body.{key}")));
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(i64::from(*b))),
        Some(Value::Number(n)) => {
            if let Some(i) = n.as_i64() {
                return Ok(Some(i));
            }
            let f = n.as_f64().unwrap_or(f64::NAN);
            if f.fract() == 0.0 && f.abs() < 9.0e15 {
                // Integral and well inside i64.
                Ok(Some(format!("{f:.0}").parse().unwrap_or_default()))
            } else {
                Err(invalid(
                    "Input should be a valid integer, got a number with a fractional part",
                ))
            }
        }
        Some(Value::String(text)) => text.trim().parse().map(Some).map_err(|_| {
            invalid("Input should be a valid integer, unable to parse string as an integer")
        }),
        Some(_) => Err(invalid("Input should be a valid integer")),
    }
}

/// A body field read as pydantic reads `float | None`.
///
/// # Errors
///
/// The 422 pydantic reports for a value that is not a number.
pub fn float_field(body: &Map<String, Value>, key: &str) -> Result<Option<f64>, ApiError> {
    let invalid = |message: &str| ApiError::validation(message, Some(format!("body.{key}")));
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(f64::from(u8::from(*b)))),
        Some(Value::Number(n)) => Ok(n.as_f64()),
        Some(Value::String(text)) => text.trim().parse().map(Some).map_err(|_| {
            invalid("Input should be a valid number, unable to parse string as a number")
        }),
        Some(_) => Err(invalid("Input should be a valid number")),
    }
}

/// A body field read as pydantic reads `bool`.
///
/// # Errors
///
/// The 422 pydantic reports for a value that is not a boolean.
pub fn bool_field(body: &Map<String, Value>, key: &str) -> Result<Option<bool>, ApiError> {
    let invalid = || {
        ApiError::validation(
            "Input should be a valid boolean, unable to interpret input",
            Some(format!("body.{key}")),
        )
    };
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(Value::Number(n)) => match n.as_f64() {
            Some(0.0) => Ok(Some(false)),
            Some(1.0) => Ok(Some(true)),
            _ => Err(invalid()),
        },
        Some(Value::String(text)) => match text.trim().to_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Ok(Some(false)),
            "1" | "on" | "t" | "true" | "y" | "yes" => Ok(Some(true)),
            _ => Err(invalid()),
        },
        Some(_) => Err(invalid()),
    }
}

/// A body field read as pydantic reads `str | None`.
///
/// # Errors
///
/// The 422 pydantic reports for a value that is not a string.
pub fn str_field<'a>(body: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, ApiError> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(_) => Err(ApiError::validation(
            "Input should be a valid string",
            Some(format!("body.{key}")),
        )),
    }
}

/// A chat request's fields, read as the chat route reads them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatParams {
    /// `messages` (never empty).
    pub messages: Vec<Value>,
    /// `stream`.
    pub stream: bool,
    /// `max_tokens`, else `max_completion_tokens` (`_request_max_tokens`).
    pub max_tokens: Option<i64>,
    /// `temperature`.
    pub temperature: Option<f64>,
    /// `top_p` (or `topP`).
    pub top_p: Option<f64>,
    /// `top_k` (or `topK`).
    pub top_k: Option<i64>,
    /// `seed`.
    pub seed: Option<i64>,
    /// `presence_penalty`.
    pub presence_penalty: Option<f64>,
    /// `frequency_penalty`.
    pub frequency_penalty: Option<f64>,
    /// The normalized stop strings.
    pub stop: Vec<String>,
    /// `reasoning_effort`, else `chat_template_kwargs.reasoning_effort`, as
    /// sent (`_request_raw_reasoning_effort`).
    pub reasoning_effort: Option<Value>,
    /// `enable_thinking`, else a boolean `chat_template_kwargs.enable_thinking`.
    pub enable_thinking: Option<bool>,
    /// The request's tools as `_normalize_tool_specs` returns them.
    pub tools: Vec<Value>,
    /// `tool_choice`.
    pub tool_choice: Option<Value>,
    /// The `top_logprobs` K of a request that asked for logprobs.
    pub logprobs_top_k: Option<usize>,
    /// `metadata`.
    pub metadata: Option<Value>,
    /// The validated constrained-decoding grammar from `response_format`
    /// (`None` when the field is absent, null or `type: "text"`).
    pub response_format: Option<ConstraintSpec>,
}

/// `body[key]`, else `body[alias]`.
fn aliased<'a>(body: &'a Map<String, Value>, key: &str, alias: &str) -> &'a str {
    if body.get(key).is_some_and(|v| !v.is_null()) || !body.contains_key(alias) {
        // `key`'s own entry (or neither): pydantic reads the field name first.
        key_of(body, key)
    } else {
        key_of(body, alias)
    }
}

fn key_of<'a>(body: &'a Map<String, Value>, key: &str) -> &'a str {
    body.get_key_value(key).map_or("", |(k, _)| k.as_str())
}

impl ChatParams {
    /// Read a chat request body: pydantic's types (422s), then the route's
    /// early checks in Python's order: empty `messages`, then the logprobs
    /// rules (`_chat_first_token_logprobs_top_k`,
    /// `_reject_unservable_first_token_logprobs`), then the tool specs.
    ///
    /// # Errors
    ///
    /// The 422 or 400 Python answers.
    pub fn parse(body: &Value) -> Result<Self, ApiError> {
        let Value::Object(body) = body else {
            return Err(ApiError::validation(
                "Input should be a valid dictionary or object to extract fields from",
                Some("body".into()),
            ));
        };
        let messages = match body.get("messages") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => items.clone(),
            Some(_) => {
                return Err(ApiError::validation(
                    "Input should be a valid list",
                    Some("body.messages".into()),
                ));
            }
        };
        let max_tokens = int_field(body, "max_tokens")?;
        let max_completion_tokens = int_field(body, "max_completion_tokens")?;
        let temperature = float_field(body, "temperature")?;
        let top_p = float_field(body, aliased(body, "top_p", "topP"))?;
        let top_k = int_field(body, aliased(body, "top_k", "topK"))?;
        let presence_penalty = float_field(body, "presence_penalty")?;
        let frequency_penalty = float_field(body, "frequency_penalty")?;
        let seed = int_field(body, "seed")?;
        let enable_thinking = bool_field(body, "enable_thinking")?;
        str_field(body, "reasoning_effort")?;
        let stream = bool_field(body, "stream")?.unwrap_or(false);
        let top_logprobs = int_field(body, "top_logprobs")?;
        let tools = match body.get("tools") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(items)) => items.clone(),
            Some(_) => {
                return Err(ApiError::validation(
                    "Input should be a valid list",
                    Some("body.tools".into()),
                ));
            }
        };
        if messages.is_empty() {
            return Err(ApiError::bad_request("messages must not be empty"));
        }
        compute_mode::check_fields(compute_mode::SERVED, body)?;
        let max_tokens = max_tokens.or(max_completion_tokens);
        let stop = stop_sequences(body.get("stop"));
        let logprobs_top_k = if body.get("logprobs").is_some_and(truthy) {
            let k = top_logprobs.unwrap_or(0);
            reject_unservable_logprobs(k, max_tokens, stream, &stop, "top_logprobs")?;
            Some(usize::try_from(k).unwrap_or_default())
        } else {
            if top_logprobs.is_some_and(|k| k > 0) {
                return Err(ApiError::bad_request("top_logprobs requires logprobs=true"));
            }
            None
        };
        let kwargs = body.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning_effort = body
            .get("reasoning_effort")
            .filter(|v| !v.is_null())
            .or_else(|| {
                kwargs
                    .and_then(|k| k.get("reasoning_effort"))
                    .filter(|v| !v.is_null())
            })
            .cloned();
        let enable_thinking = enable_thinking.or_else(|| {
            kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(Value::as_bool)
        });
        let response_format = constrained::parse_response_format(
            body.get("response_format").filter(|value| !value.is_null()),
        )
        .map_err(|error| ApiError::bad_request(error.message()))?;
        // A constrained request's first token is logprobs'd from the raw row
        // in the engine's one-token lane; this server has no masked logprobs
        // path, so refuse the combination instead of reporting unconstrained
        // logprobs for a constrained token.
        if response_format.is_some() && logprobs_top_k.is_some() {
            return Err(ApiError::bad_request(
                "response_format constrained decoding cannot be combined with logprobs in this server",
            ));
        }
        Ok(Self {
            messages,
            stream,
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            presence_penalty,
            frequency_penalty,
            stop,
            reasoning_effort,
            enable_thinking,
            tools: normalize_tool_specs(&tools)?,
            tool_choice: body.get("tool_choice").filter(|v| !v.is_null()).cloned(),
            logprobs_top_k,
            metadata: body.get("metadata").filter(|v| v.is_object()).cloned(),
            response_format,
        })
    }
}

/// A `/v1/completions` prompt, as `CompletionRequest.prompt` reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prompt {
    /// Text to encode with the tokenizer's special tokens
    /// (`_encode_plain_text`); a list of strings is joined by newlines.
    Text(String),
    /// Token ids, sent as they are.
    Ids(Vec<i64>),
}

/// A completions request's fields, read as the completions route reads
/// them (`CompletionRequest`, `openai.py:2828`).
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionParams {
    /// `prompt` (absent is empty text).
    pub prompt: Prompt,
    /// `stream`.
    pub stream: bool,
    /// `max_tokens`.
    pub max_tokens: Option<i64>,
    /// `temperature`.
    pub temperature: Option<f64>,
    /// `top_p`.
    pub top_p: Option<f64>,
    /// `top_k`.
    pub top_k: Option<i64>,
    /// `seed`.
    pub seed: Option<i64>,
    /// The normalized stop strings.
    pub stop: Vec<String>,
    /// `echo`.
    pub echo: bool,
    /// `logprobs`: the alternatives per token (0 is the sampled token only).
    pub logprobs: Option<i64>,
    /// `metadata`.
    pub metadata: Option<Value>,
    /// The compute-mode fields, checked once the prompt is known not empty.
    pub compute_mode_fields: Map<String, Value>,
}

/// What a completions request asks to be done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionKind {
    /// Generate text.
    Generate,
    /// Generate one token and return its top-`k` logprobs.
    FirstTokenLogprobs(usize),
    /// Score the prompt (`echo` with `logprobs` and `max_tokens` 0).
    PromptScoring(usize),
}

impl CompletionParams {
    /// Read a completions body with pydantic's types.
    ///
    /// # Errors
    ///
    /// The 422 Python answers for a field of the wrong type.
    pub fn parse(body: &Value) -> Result<Self, ApiError> {
        let Value::Object(body) = body else {
            return Err(ApiError::validation(
                "Input should be a valid dictionary or object to extract fields from",
                Some("body".into()),
            ));
        };
        let prompt = match body.get("prompt") {
            None | Some(Value::Null) => Prompt::Text(String::new()),
            Some(Value::String(text)) => Prompt::Text(text.clone()),
            Some(Value::Array(items)) if items.iter().all(|i| i.is_i64() || i.is_u64()) => {
                Prompt::Ids(items.iter().filter_map(Value::as_i64).collect())
            }
            Some(Value::Array(items)) if items.iter().all(Value::is_string) => Prompt::Text(
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join("\n"),
            ),
            Some(_) => {
                return Err(ApiError::validation(
                    "Input should be a valid string",
                    Some("body.prompt.str".into()),
                ));
            }
        };
        Ok(Self {
            prompt,
            max_tokens: int_field(body, "max_tokens")?,
            temperature: float_field(body, "temperature")?,
            top_p: float_field(body, "top_p")?,
            top_k: int_field(body, "top_k")?,
            seed: int_field(body, "seed")?,
            stream: bool_field(body, "stream")?.unwrap_or(false),
            echo: bool_field(body, "echo")?.unwrap_or(false),
            logprobs: int_field(body, "logprobs")?,
            stop: stop_sequences(body.get("stop")),
            metadata: body.get("metadata").filter(|v| v.is_object()).cloned(),
            compute_mode_fields: compute_mode::request_fields(body),
        })
    }

    /// The route's checks once the prompt is encoded, in Python's order:
    /// an empty prompt, the compute mode, then the logprobs rules.
    ///
    /// # Errors
    ///
    /// The 400 Python answers.
    pub fn check(&self, prompt_tokens: usize) -> Result<CompletionKind, ApiError> {
        if prompt_tokens == 0 {
            return Err(ApiError::bad_request("prompt must not be empty"));
        }
        compute_mode::check_fields(compute_mode::SERVED, &self.compute_mode_fields)?;
        let Some(k) = self.logprobs else {
            return Ok(CompletionKind::Generate);
        };
        if k < 0 {
            return Err(ApiError::bad_request(format!(
                "logprobs must be >= 0, got {k}"
            )));
        }
        let top_k = usize::try_from(k).unwrap_or(usize::MAX);
        if self.echo {
            if self.max_tokens.unwrap_or(0) != 0 {
                return Err(ApiError::bad_request(
                    "echo+logprobs is supported as prompt scoring only: set max_tokens to 0 \
                     (decode-time logprobs are not supported yet)",
                ));
            }
            return Ok(CompletionKind::PromptScoring(top_k));
        }
        reject_unservable_logprobs(k, self.max_tokens, self.stream, &self.stop, "logprobs")?;
        Ok(CompletionKind::FirstTokenLogprobs(top_k))
    }
}

/// The 400 for a `reasoning_effort` outside Qwen4's ladder and its aliases,
/// worded as `resolve_qwen4_reasoning_effort` words it: the value as the
/// client sent it, in Python's `repr`.
#[must_use]
pub fn effort_error(raw: &str) -> ApiError {
    ApiError::bad_request(format!(
        "Unsupported Qwen4 reasoning_effort {}; expected one of off, low, high, xhigh \
         (or 'auto'/'medium').",
        py_repr(raw)
    ))
}

/// `_reject_unservable_first_token_logprobs`: logprobs cover the first
/// generated token of a non-stream request with no stop strings.
///
/// # Errors
///
/// A 400 for the first rule `top_k` and the request break.
pub fn reject_unservable_logprobs(
    top_k: i64,
    max_tokens: Option<i64>,
    stream: bool,
    stop: &[String],
    field: &str,
) -> Result<(), ApiError> {
    if top_k < 0 {
        return Err(ApiError::bad_request(format!(
            "{field} must be >= 0, got {top_k}"
        )));
    }
    let limit = logprobs_top_k_limit();
    if top_k > limit {
        return Err(ApiError::bad_request(format!(
            "{field}={top_k} exceeds the logprobs limit of {limit} \
             (MTPLX_PROMPT_LOGPROBS_MAX)"
        )));
    }
    if max_tokens != Some(1) {
        return Err(ApiError::bad_request(
            "logprobs for generated tokens cover the first token only: set max_tokens to 1 \
             (on /v1/completions, echo=true with max_tokens=0 scores the prompt instead)",
        ));
    }
    if stream {
        return Err(ApiError::bad_request(
            "logprobs are not supported with stream=true; omit stream",
        ));
    }
    if !stop.is_empty() {
        return Err(ApiError::bad_request(
            "logprobs cannot be combined with stop sequences; omit stop",
        ));
    }
    Ok(())
}

/// A copy of `value` with every object's keys in sorted order, at any depth;
/// arrays keep their order. Python's `json.loads(json.dumps(v, sort_keys=True))`:
/// both sort by code point, which is the byte order of UTF-8 keys.
#[must_use]
pub fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(object) => {
            let mut keys: Vec<&String> = object.keys().collect();
            keys.sort();
            let sorted: Map<String, Value> = keys
                .into_iter()
                .map(|key| (key.clone(), sort_keys(&object[key])))
                .collect();
            Value::Object(sorted)
        }
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// `_tool_spec_name`: `function.name` when `function` is an object, else
/// `name`; its text, stripped, when not empty.
fn tool_spec_name(tool: &Map<String, Value>) -> Option<String> {
    let name = match tool.get("function") {
        Some(Value::Object(function)) => function.get("name"),
        _ => tool.get("name"),
    };
    let text = match name? {
        Value::Null => return None,
        Value::String(text) => text.trim().to_owned(),
        other => other.to_string().trim().to_owned(),
    };
    (!text.is_empty()).then_some(text)
}

/// `_normalize_tool_specs` (`openai.py:12844`): each tool must be an object
/// with a function name, and comes back with its keys sorted at every depth,
/// so the rendered tool section does not depend on a client's key order. The
/// chat route encodes the prompt from these, not from the request's tools.
///
/// # Errors
///
/// A 400 naming the first tool that is not an object or has no name.
pub fn normalize_tool_specs(tools: &[Value]) -> Result<Vec<Value>, ApiError> {
    tools
        .iter()
        .enumerate()
        .map(|(index, tool)| {
            let Value::Object(object) = tool else {
                return Err(ApiError::bad_request(format!(
                    "tools[{index}] must be an object"
                )));
            };
            if tool_spec_name(object).is_none() {
                return Err(ApiError::bad_request(format!(
                    "tools[{index}] must include a function name"
                )));
            }
            Ok(sort_keys(tool))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        ChatParams, CompletionKind, CompletionParams, Prompt, check_prompt_scoring, env_limit,
        normalize_tool_specs, py_repr, sort_keys, stop_sequences,
    };

    #[test]
    fn keys_sort_at_every_depth_and_arrays_keep_their_order() {
        let tool = json!({
            "type": "function",
            "function": {
                "parameters": {"type": "object", "required": ["b", "a"],
                               "properties": {"z": {"type": "string"}, "a": {"enum": ["y", "x"]}}},
                "name": "f",
            },
        });
        let sorted = sort_keys(&tool);
        assert_eq!(
            serde_json::to_string(&sorted).unwrap(),
            r#"{"function":{"name":"f","parameters":{"properties":{"a":{"enum":["y","x"]},"z":{"type":"string"}},"required":["b","a"],"type":"object"}},"type":"function"}"#
        );
    }

    #[test]
    fn tools_need_an_object_and_a_name() {
        let error = normalize_tool_specs(&[json!({"type": "function"}), json!(1)]).unwrap_err();
        assert_eq!(error.message, "tools[0] must include a function name");
        let error = normalize_tool_specs(&[json!({"name": " f "}), json!("x")]).unwrap_err();
        assert_eq!(error.message, "tools[1] must be an object");
        let blank = normalize_tool_specs(&[json!({"function": {"name": "  "}})]).unwrap_err();
        assert_eq!(blank.message, "tools[0] must include a function name");
        assert_eq!(
            normalize_tool_specs(&[json!({"name": "g", "type": "custom"})]).unwrap(),
            vec![json!({"name": "g", "type": "custom"})]
        );
    }

    #[test]
    fn python_repr_of_strings() {
        assert_eq!(py_repr("huge"), "'huge'");
        assert_eq!(py_repr(" HUGE "), "' HUGE '");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_repr("x\ny\u{1}\\"), "'x\\ny\\x01\\\\'");
    }

    #[test]
    fn stop_sequences_follow_normalize_stop_sequences() {
        assert_eq!(stop_sequences(Some(&json!("x"))), vec!["x"]);
        assert_eq!(
            stop_sequences(Some(&json!(["a", "", 3, "a", "b", "c", "d", "e"]))),
            vec!["a", "b", "c", "d"]
        );
        assert!(stop_sequences(Some(&json!({"a": 1}))).is_empty());
    }

    #[test]
    fn chat_params_check_in_python_order() {
        let err = |body: serde_json::Value| ChatParams::parse(&body).unwrap_err().message;
        assert_eq!(err(json!({"max_tokens": 8})), "messages must not be empty");
        let hi = json!([{"role": "user", "content": "Hi"}]);
        assert_eq!(
            err(json!({"messages": hi, "max_tokens": 1, "top_logprobs": 3})),
            "top_logprobs requires logprobs=true"
        );
        assert_eq!(
            err(json!({"messages": hi, "max_tokens": 1, "logprobs": true, "top_logprobs": 500})),
            "top_logprobs=500 exceeds the logprobs limit of 128 (MTPLX_PROMPT_LOGPROBS_MAX)"
        );
        assert!(
            err(json!({"messages": hi, "max_tokens": 5, "logprobs": true}))
                .starts_with("logprobs for generated tokens")
        );
        assert_eq!(
            err(json!({"messages": hi, "max_tokens": 1, "logprobs": true, "stream": true})),
            "logprobs are not supported with stream=true; omit stream"
        );
        assert_eq!(
            err(json!({"messages": hi, "max_tokens": 1, "logprobs": true, "stop": ["x"]})),
            "logprobs cannot be combined with stop sequences; omit stop"
        );
        let bad = ChatParams::parse(&json!({"messages": hi, "max_tokens": "x"})).unwrap_err();
        assert_eq!(
            (bad.status, bad.param.as_deref()),
            (422, Some("body.max_tokens"))
        );
        let ok = ChatParams::parse(&json!({
            "messages": hi, "max_completion_tokens": 9, "topK": 20, "n": 2,
            "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": false},
            "logprobs": true, "top_logprobs": 2, "max_tokens": 1,
        }))
        .unwrap();
        assert_eq!(ok.max_tokens, Some(1));
        assert_eq!(ok.top_k, Some(20));
        assert_eq!(ok.reasoning_effort, Some(json!("low")));
        assert_eq!(ok.enable_thinking, Some(false));
        assert_eq!(ok.logprobs_top_k, Some(2));
    }

    #[test]
    fn response_format_is_parsed_validated_and_constrained() {
        let hi = json!([{"role": "user", "content": "Hi"}]);
        // text and an absent field constrain nothing.
        let plain = ChatParams::parse(&json!({"messages": hi})).unwrap();
        assert!(plain.response_format.is_none());
        let text = ChatParams::parse(&json!({"messages": hi, "response_format": {"type": "text"}}))
            .unwrap();
        assert!(text.response_format.is_none());

        let object = ChatParams::parse(&json!({
            "messages": hi,
            "response_format": {"type": "json_object"}
        }))
        .unwrap();
        let spec = object.response_format.expect("json_object compiles");
        assert_eq!(spec.source_type().as_str(), "json_object");
        assert!(spec.accepts(r#"{"answer": 42}"#));
        assert!(!spec.accepts("[1, 2]"));

        let schema = ChatParams::parse(&json!({
            "messages": hi,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "integer"}},
                        "required": ["answer"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .unwrap();
        let spec = schema.response_format.expect("json_schema compiles");
        assert_eq!(spec.source_type().as_str(), "json_schema");
        assert_eq!(spec.name(), Some("answer"));
        assert_eq!(spec.strict(), Some(true));
        assert!(spec.accepts(r#"{"answer": 42}"#));
        assert!(!spec.accepts(r#"{"answer": 4.2}"#));

        // The lenient `schema` shape some clients send.
        let lenient = ChatParams::parse(&json!({
            "messages": hi,
            "response_format": {"type": "json_schema", "schema": {"type": "object"}}
        }))
        .unwrap();
        assert!(lenient.response_format.is_some());
    }

    #[test]
    fn unsupported_response_formats_and_schemas_are_clear_400s() {
        let hi = json!([{"role": "user", "content": "Hi"}]);
        let error = ChatParams::parse(&json!({
            "messages": hi,
            "response_format": {"type": "yaml"}
        }))
        .unwrap_err();
        assert_eq!(error.status, 400);
        assert!(
            error
                .message
                .contains("unsupported response_format type 'yaml'")
        );

        let error = ChatParams::parse(&json!({
            "messages": hi,
            "response_format": {"type": "json_schema"}
        }))
        .unwrap_err();
        assert_eq!(error.status, 400);
        assert!(error.message.contains("requires json_schema.schema"));

        let error = ChatParams::parse(&json!({
            "messages": hi,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "x",
                    "schema": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                }
            }
        }))
        .unwrap_err();
        assert_eq!(error.status, 400);
        assert!(error.message.contains("anyOf"));
        assert!(error.message.starts_with("unsupported JSON Schema:"));

        // Constrained first-token logprobs would report the raw row; refused
        // rather than silently unconstrained.
        let error = ChatParams::parse(&json!({
            "messages": hi,
            "max_tokens": 1,
            "logprobs": true,
            "top_logprobs": 2,
            "response_format": {"type": "json_object"}
        }))
        .unwrap_err();
        assert_eq!(error.status, 400);
        assert!(error.message.contains("cannot be combined with logprobs"));
    }

    #[test]
    fn responses_text_format_reaches_chat_constraints() {
        use crate::responses::translate;
        let conversion = translate(&json!({
            "input": "Say hi.",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "greeting",
                    "schema": {
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                        "required": ["text"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .expect("translates");
        let params = ChatParams::parse(&conversion.chat).expect("chat body parses");
        let spec = params
            .response_format
            .expect("text.format maps to response_format");
        assert_eq!(spec.name(), Some("greeting"));
        assert!(spec.accepts(r#"{"text":"hi"}"#));
        assert!(!spec.accepts(r#"{"text":1}"#));

        let conversion = translate(&json!({
            "input": "Say hi.",
            "text": {"format": {"type": "json_object"}}
        }))
        .expect("translates");
        let params = ChatParams::parse(&conversion.chat).expect("chat body parses");
        assert_eq!(
            params
                .response_format
                .expect("mapped")
                .source_type()
                .as_str(),
            "json_object"
        );

        let conversion = translate(&json!({
            "input": "Say hi.",
            "text": {"format": {"type": "text"}}
        }))
        .expect("translates");
        let params = ChatParams::parse(&conversion.chat).expect("chat body parses");
        assert!(params.response_format.is_none());
    }

    #[test]
    fn completion_params_follow_the_completions_route() {
        let parse = |body: serde_json::Value| CompletionParams::parse(&body).unwrap();
        assert_eq!(
            parse(json!({"prompt": ["Roses are red,", "violets are"]})).prompt,
            Prompt::Text("Roses are red,\nviolets are".into())
        );
        assert_eq!(
            parse(json!({"prompt": [1, 2]})).prompt,
            Prompt::Ids(vec![1, 2])
        );
        assert_eq!(parse(json!({})).prompt, Prompt::Text(String::new()));
        let err = |body: serde_json::Value, n: usize| {
            CompletionParams::parse(&body)
                .unwrap()
                .check(n)
                .unwrap_err()
                .message
        };
        assert_eq!(err(json!({"prompt": ""}), 0), "prompt must not be empty");
        assert_eq!(
            err(
                json!({"prompt": "Hello", "max_tokens": 1, "logprobs": -1}),
                1
            ),
            "logprobs must be >= 0, got -1"
        );
        assert!(
            err(
                json!({"prompt": "Hello", "max_tokens": 4, "echo": true, "logprobs": 1}),
                1
            )
            .starts_with("echo+logprobs is supported as prompt scoring only")
        );
        let kind =
            |body: serde_json::Value| CompletionParams::parse(&body).unwrap().check(1).unwrap();
        assert_eq!(
            kind(json!({"max_tokens": 1, "logprobs": 0})),
            CompletionKind::FirstTokenLogprobs(0)
        );
        assert_eq!(
            kind(json!({"max_tokens": 0, "echo": true, "logprobs": 3})),
            CompletionKind::PromptScoring(3)
        );
        assert_eq!(kind(json!({"max_tokens": 9})), CompletionKind::Generate);
        // An absent max_tokens scores, as 0 does (`int(max_tokens or 0)`).
        assert_eq!(
            kind(json!({"echo": true, "logprobs": 0})),
            CompletionKind::PromptScoring(0)
        );
    }

    /// `_env_int(name, default) or default`, and scoring's two 400s in
    /// Python's order and words.
    #[test]
    fn scoring_limits_read_as_python_reads_them() {
        assert_eq!(env_limit(None, 128), 128);
        assert_eq!(env_limit(Some(""), 128), 128);
        assert_eq!(env_limit(Some(" 64 "), 128), 64);
        assert_eq!(env_limit(Some("0"), 128), 128);
        assert_eq!(env_limit(Some("-3"), 128), -3);
        assert_eq!(env_limit(Some("12x"), 128), 128);

        assert!(check_prompt_scoring(128, 8192, 128, 8192).is_ok());
        let message = |top_k, n, limit, max| {
            check_prompt_scoring(top_k, n, limit, max)
                .unwrap_err()
                .message
        };
        assert_eq!(
            message(129, 9000, 128, 8192),
            "logprobs=129 exceeds the prompt-scoring limit of 128 (MTPLX_PROMPT_LOGPROBS_MAX)"
        );
        assert_eq!(
            message(5, 8193, 128, 8192),
            "prompt has 8193 tokens; prompt scoring is limited to 8192 \
             (MTPLX_PROMPT_SCORE_MAX_TOKENS)"
        );
        // A negative limit refuses every request, as Python's does.
        assert!(message(0, 1, -1, 8192).starts_with("logprobs=0 exceeds"));
    }
}
