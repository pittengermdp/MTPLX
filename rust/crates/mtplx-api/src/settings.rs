//! Live server settings: `/v1/mtplx/settings` key classes and coercion.
//!
//! Python validates a partial update in stages: pydantic's lax types for the
//! 18 declared fields of `MTPLXSettingsUpdate` (`openai.py:2790`, a 422 on
//! the first bad type), the key classes of the `DASHBOARD_*_SETTINGS_KEYS`
//! tuples (`openai.py:23765`), and `_coerce_setting` (`openai.py:24532`) per
//! key (a 400). [`validate_update`] runs those stages over a
//! `serde_json::Map` — the workspace enables `preserve_order`, so iteration
//! follows the request's key order — and [`LiveSettings`] is the in-memory
//! record `_mtplx_apply_settings_payload` (`openai.py:24616`) writes to.
//!
//! Backend-dependent checks (a `depth` outside the model's draft range or the
//! MTP batch lane, `adaptive_policy` support, `generation_mode: "mtp"`
//! without MTP) stay in the server, as does the block-drafter echo skip
//! (`openai.py:24670`): the server removes a `generation_mode:
//! "block-drafter"` entry while that mode is active, before it calls
//! [`validate_update`].

use serde_json::{Map, Number, Value, json};

use crate::ApiError;

/// `DASHBOARD_MUTABLE_SETTINGS_KEYS` (`openai.py:23765`): the keys a
/// dashboard POST may change.
pub const MUTABLE_KEYS: [&str; 19] = [
    "managed_client_controls",
    "reasoning",
    "generation_mode",
    "depth",
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "max_response_tokens",
    "stream_interval",
    "enable_thinking",
    "reasoning_parser",
    "reasoning_effort",
    "prefill_chunk_tokens",
    "draft_temperature",
    "draft_top_p",
    "draft_top_k",
    "adaptive_policy",
];

/// `DASHBOARD_READ_ONLY_SETTINGS_KEYS` (`openai.py:23786`): informational
/// keys the settings GET echoes; a POST drops them instead of tripping the
/// unknown-settings 400.
pub const READ_ONLY_KEYS: [&str; 35] = [
    "adaptive_policy_effective",
    "adaptive_policy_reason",
    "api_key_required",
    "api_key_source",
    "architecture_id",
    "backend_id",
    "block_draft_candidates",
    "block_draft_width",
    "chat_template_hash",
    "chat_template_profile",
    "compute_mode_immutable",
    "context_window",
    "context_window_policy",
    "depth_max",
    "draft_control",
    "kv_quant_policy",
    "metal_memory_caps",
    "model_controls",
    "model_family",
    "ok",
    "prefill_chunk_tokens_default",
    "preserve_thinking",
    "preserve_thinking_effective",
    "profile_digest",
    "reasoning_history_mode",
    "reasoning_policy",
    "resolved_reasoning_effort",
    "restart_required_settings",
    "sampling_defaults",
    "support_level",
    "tool_contract_active",
    "tool_contract_policy_version",
    "tool_prompt_mode",
    "tune_policy",
    "adaptive_depth_supported",
];

/// `DASHBOARD_RESTART_REQUIRED_KEYS` (`openai.py:23830`): keys whose change
/// needs a server restart; a POST refuses them with a structured 400.
pub const RESTART_REQUIRED_KEYS: [&str; 28] = [
    "profile",
    "model",
    "host",
    "port",
    "load_mtp",
    "verify_core",
    "verify_strategy",
    "scheduler_mode",
    "batching_preset",
    "max_active_requests",
    "decode_batch_max",
    "batch_wait_ms",
    "experimental_mtp_cohorts",
    "ram_session_cache_policy",
    "ram_session_block_prefix_restore",
    "ram_session_cache_max_entries",
    "ram_session_cache_max_size",
    "ram_session_cache_per_session_max_size",
    "ssd_session_cache",
    "ssd_session_cache_dir",
    "ssd_session_cache_max_size",
    "ssd_session_cache_min_prefix_tokens",
    "paged_kv_quantization",
    "context_window",
    "api_key",
    "compute_mode",
    "s_mode",
    "smode",
];

/// Python's truthiness of a JSON value: `null`, `false`, `0`, `0.0`, `""`,
/// `[]` and `{}` are false, everything else true.
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => !number.as_f64().is_some_and(|f| f == 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(object) => !object.is_empty(),
    }
}

/// Python's `repr()` of a string: single quotes, or double quotes when the
/// text contains `'` and no `"`; inside the quotes `\` doubles, the quote
/// character escapes, and newline, carriage return and tab become `\n`,
/// `\r` and `\t`.
fn string_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr()` of a float: the shortest round-trip digits, fixed
/// notation for decimal exponents `-4..=15`, scientific notation outside it
/// with a signed exponent of at least two digits.
pub(crate) fn py_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value.is_sign_negative() {
            "-inf".to_owned()
        } else {
            "inf".to_owned()
        };
    }
    // `{:e}` prints the shortest round-trip scientific form: "1.5e2", "-3e-7".
    let scientific = format!("{value:e}");
    let Some((mantissa, exponent_text)) = scientific.split_once('e') else {
        return format!("{value}");
    };
    let Ok(exponent) = exponent_text.parse::<i32>() else {
        return format!("{value}");
    };
    if !(-4..16).contains(&exponent) {
        let magnitude = exponent.abs();
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{magnitude:02}");
    }
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if mantissa.starts_with('-') { "-" } else { "" };
    if exponent >= 0 {
        let int_len = usize::try_from(exponent + 1).unwrap_or(usize::MAX);
        if digits.len() > int_len {
            let whole: String = digits.chars().take(int_len).collect();
            let fraction: String = digits.chars().skip(int_len).collect();
            format!("{sign}{whole}.{fraction}")
        } else {
            format!("{sign}{digits}{}.0", "0".repeat(int_len - digits.len()))
        }
    } else {
        let zeros = "0".repeat(usize::try_from(-exponent - 1).unwrap_or(0));
        format!("{sign}0.{zeros}{digits}")
    }
}

/// Python's `str()` of a JSON number: the decimal text, floats as Python's
/// `repr()` writes them.
fn number_repr(number: &Number) -> String {
    if let Some(value) = number.as_i64() {
        return value.to_string();
    }
    if let Some(value) = number.as_u64() {
        return value.to_string();
    }
    match number.as_f64() {
        Some(value) => py_float_repr(value),
        None => number.to_string(),
    }
}

/// Python's `repr()` of a JSON value: strings quoted, `true`/`false`/`null`
/// as `True`/`False`/`None`, arrays and objects with their elements.
pub(crate) fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number_repr(number),
        Value::String(text) => string_repr(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(object) => {
            let parts: Vec<String> = object
                .iter()
                .map(|(key, value)| format!("{}: {}", string_repr(key), py_repr(value)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// Python's `str()` of a JSON value: the text of a string, otherwise its
/// `repr()`.
fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_repr(other),
    }
}

/// pydantic's lax float from a string: trimmed, `_` digit separators
/// removed, parsed as `f64`. Python's `float()` reads `"1e3"` and `"inf"`
/// but no hex literal, so `x` and `p` — Rust's hex-float syntax — fail.
fn parse_float_text(text: &str) -> Option<f64> {
    let cleaned: String = text.trim().chars().filter(|c| *c != '_').collect();
    if cleaned.contains(['x', 'X', 'p', 'P']) {
        return None;
    }
    cleaned.parse::<f64>().ok()
}

/// pydantic's lax int from a string: trimmed, `_` digit separators removed,
/// an `i64`, or a decimal whose fractional part is zero (`"3.0"` is 3).
/// Exponents, hex and other text fail, as pydantic's do.
fn parse_int_text(text: &str) -> Option<Value> {
    let cleaned: String = text.trim().chars().filter(|c| *c != '_').collect();
    if let Ok(value) = cleaned.parse::<i64>() {
        return Some(json!(value));
    }
    let (sign, unsigned) = match cleaned.strip_prefix('-') {
        Some(rest) => ('-', rest),
        None => ('+', cleaned.strip_prefix('+').unwrap_or(cleaned.as_str())),
    };
    if !unsigned.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }
    let (whole, fraction) = match unsigned.split_once('.') {
        Some((whole, fraction)) => (whole, fraction),
        None => (unsigned, ""),
    };
    if !fraction.is_empty() && !fraction.chars().all(|c| c == '0') {
        return None;
    }
    let digits = if whole.is_empty() { "0" } else { whole };
    let signed = format!("{sign}{digits}");
    if let Ok(value) = signed.parse::<i64>() {
        return Some(json!(value));
    }
    if sign == '+'
        && let Ok(value) = unsigned.parse::<u64>()
    {
        return Some(json!(value));
    }
    None
}

/// Python's `int(value)`: a bool 1/0, an integer, a float truncated toward
/// zero, or a trimmed string parsed as `i64`.
fn int_from_value(value: &Value) -> Option<i64> {
    match value {
        Value::Bool(flag) => Some(i64::from(*flag)),
        Value::Number(number) => number.as_i64().or_else(|| {
            let f64 = number.as_f64()?;
            if !f64.is_finite() {
                return None;
            }
            // `int()` truncates toward zero; the display text of an
            // integer-valued float is its exact digits.
            format!("{}", f64.trunc()).parse::<i64>().ok()
        }),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// Python's `float(value)`: a number, a bool 1.0/0.0, or a string through
/// [`parse_float_text`].
fn float_from_value(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::Number(number) => number.as_f64(),
        Value::String(text) => parse_float_text(text),
        _ => None,
    }
}

/// A float as a JSON value. `serde_json` has no non-finite JSON number, so
/// Python's `inf`/`nan` — which its own JSON would write `Infinity` — arrive
/// as null here.
fn f64_value(value: f64) -> Value {
    match Number::from_f64(value) {
        Some(number) => Value::Number(number),
        None => Value::Null,
    }
}

/// The pydantic field kinds of `MTPLXSettingsUpdate` (`openai.py:2790`), in
/// declared order; `managed_client_controls` is not declared there, it rides
/// the request as an extra key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Declared {
    Str,
    Int,
    Float,
    Bool,
    /// `int | str`: a string stays a string, anything else takes the int
    /// rule with the `.int` param.
    Prefill,
}

/// The declared fields in declaration order, the order `model_dump` and the
/// type stage walk them in.
const DECLARED_FIELDS: [(&str, Declared); 18] = [
    ("reasoning", Declared::Str),
    ("generation_mode", Declared::Str),
    ("depth", Declared::Int),
    ("temperature", Declared::Float),
    ("top_p", Declared::Float),
    ("top_k", Declared::Int),
    ("presence_penalty", Declared::Float),
    ("frequency_penalty", Declared::Float),
    ("max_response_tokens", Declared::Int),
    ("stream_interval", Declared::Int),
    ("enable_thinking", Declared::Bool),
    ("reasoning_parser", Declared::Str),
    ("reasoning_effort", Declared::Str),
    ("prefill_chunk_tokens", Declared::Prefill),
    ("draft_temperature", Declared::Float),
    ("draft_top_p", Declared::Float),
    ("draft_top_k", Declared::Int),
    ("adaptive_policy", Declared::Str),
];

fn validation_error(field: &str, message: &str) -> ApiError {
    ApiError::validation(message, Some(format!("body.{field}")))
}

/// pydantic's lax int: an integer stays, a bool 1/0, a float with no
/// fractional part becomes that integer, a string goes through
/// [`parse_int_text`]; `param` locates the field.
fn pydantic_int(param: &str, value: &Value) -> Result<Value, ApiError> {
    let invalid =
        || ApiError::validation("Input should be a valid integer", Some(param.to_owned()));
    let fractional = || {
        ApiError::validation(
            "Input should be a valid integer, got a number with a fractional part",
            Some(param.to_owned()),
        )
    };
    let unparsable = || {
        ApiError::validation(
            "Input should be a valid integer, unable to parse string as an integer",
            Some(param.to_owned()),
        )
    };
    match value {
        Value::Bool(flag) => Ok(json!(i64::from(*flag))),
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                return Ok(json!(value));
            }
            if let Some(value) = number.as_u64() {
                return Ok(json!(value));
            }
            match number.as_f64() {
                Some(f64) if f64.is_finite() && f64.fract() != 0.0 => Err(fractional()),
                Some(f64) if f64.is_finite() => {
                    let text = format!("{f64}");
                    match text.parse::<i64>() {
                        Ok(value) => Ok(json!(value)),
                        Err(_) => match text.parse::<u64>() {
                            Ok(value) => Ok(json!(value)),
                            Err(_) => Err(invalid()),
                        },
                    }
                }
                _ => Err(invalid()),
            }
        }
        Value::String(text) => parse_int_text(text).ok_or_else(unparsable),
        _ => Err(invalid()),
    }
}

/// pydantic's lax float: a number becomes `f64`, a bool 1.0/0.0, a string
/// goes through [`parse_float_text`].
fn pydantic_float(field: &str, value: &Value) -> Result<Value, ApiError> {
    match value {
        Value::Number(number) => Ok(number.as_f64().map_or(Value::Null, f64_value)),
        Value::Bool(flag) => Ok(f64_value(if *flag { 1.0 } else { 0.0 })),
        Value::String(text) => match parse_float_text(text) {
            Some(f64) => Ok(f64_value(f64)),
            None => Err(validation_error(
                field,
                "Input should be a valid number, unable to parse string as a number",
            )),
        },
        _ => Err(validation_error(field, "Input should be a valid number")),
    }
}

const FALSE_WORDS: [&str; 6] = ["0", "off", "f", "false", "n", "no"];
const TRUE_WORDS: [&str; 6] = ["1", "on", "t", "true", "y", "yes"];

/// pydantic's lax bool: a bool stays, an integer 0/1 becomes false/true, a
/// string matches the pydantic word lists lowercased.
fn pydantic_bool(field: &str, value: &Value) -> Result<Value, ApiError> {
    let invalid = || {
        validation_error(
            field,
            "Input should be a valid boolean, unable to interpret input",
        )
    };
    match value {
        Value::Bool(flag) => Ok(Value::Bool(*flag)),
        Value::Number(number) if number.is_i64() || number.is_u64() => match number.as_i64() {
            Some(0) => Ok(json!(false)),
            Some(1) => Ok(json!(true)),
            _ => Err(invalid()),
        },
        Value::String(text) => {
            let word = text.to_lowercase();
            if FALSE_WORDS.contains(&word.as_str()) {
                Ok(json!(false))
            } else if TRUE_WORDS.contains(&word.as_str()) {
                Ok(json!(true))
            } else {
                Err(invalid())
            }
        }
        _ => Err(invalid()),
    }
}

/// The pydantic type stage of one declared field.
fn convert_declared(field: &str, kind: Declared, value: &Value) -> Result<Value, ApiError> {
    match kind {
        Declared::Str => match value {
            Value::String(text) => Ok(Value::String(text.clone())),
            _ => Err(validation_error(field, "Input should be a valid string")),
        },
        Declared::Int => pydantic_int(&format!("body.{field}"), value),
        Declared::Float => pydantic_float(field, value),
        Declared::Bool => pydantic_bool(field, value),
        Declared::Prefill => match value {
            Value::String(text) => Ok(Value::String(text.clone())),
            other => pydantic_int("body.prefill_chunk_tokens.int", other),
        },
    }
}

/// `_normalize_reasoning_mode`'s text (`openai.py:53686`): `str(value or
/// "auto")`, trimmed and lowercased; a falsy value means `auto`.
fn reasoning_mode_text(value: &Value) -> String {
    let text = if py_truthy(value) {
        py_str(value)
    } else {
        "auto".to_owned()
    };
    text.trim().to_lowercase()
}

/// `POST /v1/mtplx/settings`'s validation: pydantic's types for the declared
/// fields, then the read-only drop, the restart-required and unknown-key
/// refusals, and the per-key normalization and coercion — the payload
/// [`LiveSettings::apply`] consumes.
///
/// # Errors
///
/// The first pydantic type failure as a 422 whose `param` locates
/// `body.<field>`, a restart-required or unknown key as a 400 with a
/// structured detail, or a coercion failure as a plain 400.
pub fn validate_update(payload: &Map<String, Value>) -> Result<Vec<(String, Value)>, ApiError> {
    // 1. pydantic's type stage, in declared order, on the present non-null
    //    values.
    let mut entries: Vec<(String, Value)> = Vec::new();
    for (field, kind) in DECLARED_FIELDS {
        let Some(value) = payload.get(field) else {
            continue;
        };
        if value.is_null() {
            continue;
        }
        entries.push((field.to_owned(), convert_declared(field, kind, value)?));
    }
    // 2. The dump `model_dump(exclude_unset=True, exclude_none=True)` gives:
    //    the declared fields first, then the payload's other non-null keys,
    //    unchanged.
    for (key, value) in payload {
        if value.is_null() || DECLARED_FIELDS.iter().any(|(field, _)| *field == key) {
            continue;
        }
        entries.push((key.clone(), value.clone()));
    }
    // 3. Read-only keys drop.
    entries.retain(|(key, _)| !READ_ONLY_KEYS.contains(&key.as_str()));
    // 4. Restart-required keys, sorted.
    let mut restart: Vec<&str> = entries
        .iter()
        .map(|(key, _)| key.as_str())
        .filter(|key| RESTART_REQUIRED_KEYS.contains(key))
        .collect();
    restart.sort_unstable();
    if !restart.is_empty() {
        let message = format!(
            "the following settings require a server restart: {}",
            restart.join(", ")
        );
        let mut detail = Map::new();
        detail.insert("error".into(), json!("restart_required"));
        detail.insert("keys".into(), json!(restart));
        detail.insert("message".into(), json!(message.clone()));
        return Err(ApiError::bad_request(message).with_detail(detail));
    }
    // 5. Keys in none of the three tables, sorted; the message is Python's
    //    `str()` of the detail dict.
    let mut unknown: Vec<&str> = entries
        .iter()
        .map(|(key, _)| key.as_str())
        .filter(|key| !MUTABLE_KEYS.contains(key) && !RESTART_REQUIRED_KEYS.contains(key))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        let mut detail = Map::new();
        detail.insert("error".into(), json!("unknown_settings"));
        detail.insert("keys".into(), json!(unknown));
        detail.insert("supported".into(), json!(MUTABLE_KEYS));
        let message = py_repr(&Value::Object(detail.clone()));
        return Err(ApiError::bad_request(message).with_detail(detail));
    }
    // 6. Reasoning normalizes (its entry keeps the value as sent); every
    //    other key coerces.
    for (key, value) in &mut entries {
        if key == "reasoning" {
            let mode = reasoning_mode_text(value);
            if !matches!(mode.as_str(), "auto" | "on" | "off") {
                return Err(ApiError::bad_request(
                    "reasoning must be one of: auto, on, off",
                ));
            }
            continue;
        }
        let coerced = coerce_setting(key, value).map_err(ApiError::bad_request)?;
        *value = coerced;
    }
    Ok(entries)
}

/// The int-coercion family of `_coerce_setting`.
const INT_NAMES: [&str; 6] = [
    "depth",
    "top_k",
    "max_response_tokens",
    "stream_interval",
    "prefill_chunk_tokens",
    "draft_top_k",
];

/// The int family: `int(value)`, then the per-key range.
fn coerce_int(name: &str, value: &Value) -> Result<Value, String> {
    if value.is_null() {
        return Ok(Value::Null);
    }
    let coerced = int_from_value(value).ok_or_else(|| format!("{name} must be an integer"))?;
    if name == "depth" && !(1..=8).contains(&coerced) {
        return Err("depth must be between 1 and 8".to_owned());
    }
    if name == "prefill_chunk_tokens" && !(128..=32768).contains(&coerced) {
        return Err("prefill_chunk_tokens must be between 128 and 32768".to_owned());
    }
    if name == "draft_top_k" && coerced < 0 {
        return Err("draft_top_k must be non-negative".to_owned());
    }
    Ok(json!(coerced))
}

/// A word-valued setting: trimmed, lowercased, one of `choices`.
fn coerce_word(value: &Value, choices: &[&str], message: &str) -> Result<Value, String> {
    let text = py_str(value);
    let text = text.trim().to_lowercase();
    if choices.contains(&text.as_str()) {
        return Ok(json!(text));
    }
    Err(message.to_owned())
}

/// The sampling floats: `temperature`, `top_p`, `draft_temperature`,
/// `draft_top_p`, with their positivity rules.
fn coerce_sample_float(name: &str, value: &Value) -> Result<Value, String> {
    let coerced = float_from_value(value).ok_or_else(|| format!("{name} must be a number"))?;
    if matches!(name, "top_p" | "draft_top_p") && coerced <= 0.0 {
        return Err(format!("{name} must be positive"));
    }
    if name == "draft_temperature" && coerced < 0.0 {
        return Err("draft_temperature must be non-negative".to_owned());
    }
    Ok(f64_value(coerced))
}

/// `presence_penalty` and `frequency_penalty`, in `-2.0..=2.0`.
fn coerce_penalty(name: &str, value: &Value) -> Result<Value, String> {
    let coerced = float_from_value(value).ok_or_else(|| format!("{name} must be a number"))?;
    if !(-2.0..=2.0).contains(&coerced) {
        return Err(format!("{name} must be between -2 and 2"));
    }
    Ok(f64_value(coerced))
}

/// `enable_thinking`: a bool stays, a string matches the four true words,
/// other values follow Python truthiness.
fn coerce_thinking(value: &Value) -> Value {
    match value {
        Value::Bool(flag) => Value::Bool(*flag),
        Value::String(text) => {
            json!(matches!(
                text.to_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ))
        }
        other => json!(py_truthy(other)),
    }
}

/// `reasoning_parser`: the string, not trimmed, one of the parser names.
fn coerce_parser(value: &Value) -> Result<Value, String> {
    let text = py_str(value);
    if matches!(
        text.as_str(),
        "qwen3" | "qwen4" | "step3p5" | "gemma4" | "poolside_v1" | "lfm2" | "none"
    ) {
        return Ok(json!(text));
    }
    Err(
        "reasoning_parser must be 'qwen3', 'qwen4', 'step3p5', 'gemma4', \
         'poolside_v1', 'lfm2', or 'none'"
            .to_owned(),
    )
}

/// `reasoning_effort`.
fn coerce_effort(value: &Value) -> Result<Value, String> {
    // `normalize_reasoning_effort` (`mtplx/reasoning_effort.py:77`): a
    // falsy value means `auto`; OpenAI's off-ish aliases resolve to the
    // lowest level and `max` to the highest.
    let text = if py_truthy(value) {
        py_str(value)
    } else {
        "auto".to_owned()
    };
    let text = text.trim().to_lowercase();
    let effort = match text.as_str() {
        "minimal" | "none" | "off" | "disable" | "disabled" => "low",
        "max" => "xhigh",
        other => other,
    };
    if matches!(effort, "auto" | "low" | "medium" | "high" | "xhigh") {
        return Ok(json!(effort));
    }
    Err("reasoning_effort must be one of: auto, low, medium, high, xhigh".to_owned())
}

/// `_coerce_setting` (`openai.py:24532`): the per-key minimal coercion, so
/// JSON `"3"` becomes int `3` and `"auto"` unpins the prefill chunk.
///
/// # Errors
///
/// Python's `ValueError` message: `"<name> must be ..."`.
pub fn coerce_setting(name: &str, value: &Value) -> Result<Value, String> {
    if name == "prefill_chunk_tokens" {
        let text = py_str(value);
        let text = text.trim().to_lowercase();
        if text == "0" || text == "auto" {
            // 0 (or "auto") unpins the chunk: requests go back to the served
            // family's own plan.
            return Ok(json!(0));
        }
    }
    if INT_NAMES.contains(&name) {
        return coerce_int(name, value);
    }
    match name {
        "adaptive_policy" => coerce_word(
            value,
            &["none", "streak", "expected_value", "cost", "rounds"],
            "adaptive_policy must be one of none, streak, expected_value, cost, rounds",
        ),
        "generation_mode" => coerce_word(
            value,
            &["mtp", "ar"],
            "generation_mode must be 'mtp' or 'ar'",
        ),
        "managed_client_controls" => coerce_word(
            value,
            &["auto", "app", "client"],
            "managed_client_controls must be auto, app, or client",
        ),
        "temperature" | "top_p" | "draft_temperature" | "draft_top_p" => {
            coerce_sample_float(name, value)
        }
        "presence_penalty" | "frequency_penalty" => coerce_penalty(name, value),
        "enable_thinking" => Ok(coerce_thinking(value)),
        "reasoning_parser" => coerce_parser(value),
        "reasoning_effort" => coerce_effort(value),
        _ => Ok(value.clone()),
    }
}

/// The in-memory live-settings record: one `Option` per mutable key, what
/// `_mtplx_apply_settings_payload` (`openai.py:24616`) writes under the
/// state lock.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LiveSettings {
    /// `managed_client_controls`.
    pub managed_client_controls: Option<String>,
    /// `reasoning`, the normalized mode.
    pub reasoning: Option<String>,
    /// `generation_mode`.
    pub generation_mode: Option<String>,
    /// `depth`.
    pub depth: Option<i64>,
    /// `temperature`.
    pub temperature: Option<f64>,
    /// `top_p`.
    pub top_p: Option<f64>,
    /// `top_k`.
    pub top_k: Option<i64>,
    /// `presence_penalty`.
    pub presence_penalty: Option<f64>,
    /// `frequency_penalty`.
    pub frequency_penalty: Option<f64>,
    /// `max_response_tokens`.
    pub max_response_tokens: Option<i64>,
    /// `stream_interval`.
    pub stream_interval: Option<i64>,
    /// `enable_thinking`.
    pub enable_thinking: Option<bool>,
    /// `reasoning_parser`.
    pub reasoning_parser: Option<String>,
    /// `reasoning_effort`.
    pub reasoning_effort: Option<String>,
    /// `prefill_chunk_tokens`; `None` once unpinned (a `0` update).
    pub prefill_chunk_tokens: Option<i64>,
    /// `draft_temperature`.
    pub draft_temperature: Option<f64>,
    /// `draft_top_p`.
    pub draft_top_p: Option<f64>,
    /// `draft_top_k`.
    pub draft_top_k: Option<i64>,
    /// `adaptive_policy`.
    pub adaptive_policy: Option<String>,
}

/// A JSON value of an optional setting: null when unset.
fn option_value<T: serde::Serialize>(value: Option<&T>) -> Value {
    match value {
        Some(value) => serde_json::to_value(value).unwrap_or(Value::Null),
        None => Value::Null,
    }
}

impl LiveSettings {
    /// Applies [`validate_update`]'s output and returns Python's `applied`
    /// object, in entry order. `reasoning` stores the normalized mode and
    /// sets `enable_thinking` to `mode != "off"`; a `prefill_chunk_tokens`
    /// of 0 unpins the chunk (`None`, and null in `applied`). Keys that are
    /// not mutable are ignored; a value that does not fit its field leaves
    /// the field untouched.
    #[must_use]
    pub fn apply(&mut self, updates: &[(String, Value)]) -> Map<String, Value> {
        let mut applied = Map::new();
        for (key, value) in updates {
            if !MUTABLE_KEYS.contains(&key.as_str()) {
                continue;
            }
            match key.as_str() {
                "reasoning" => {
                    let mode = reasoning_mode_text(value);
                    self.reasoning = Some(mode.clone());
                    self.enable_thinking = Some(mode != "off");
                    applied.insert(key.clone(), Value::String(py_str(value)));
                }
                "prefill_chunk_tokens" => {
                    // Python's `value == 0` on the coerced int.
                    if value.as_f64().is_some_and(|f| f == 0.0) {
                        self.prefill_chunk_tokens = None;
                        applied.insert(key.clone(), Value::Null);
                    } else {
                        if let Some(coerced) = int_from_value(value) {
                            self.prefill_chunk_tokens = Some(coerced);
                        }
                        applied.insert(key.clone(), value.clone());
                    }
                }
                "managed_client_controls"
                | "generation_mode"
                | "reasoning_parser"
                | "reasoning_effort"
                | "adaptive_policy" => {
                    if let Value::String(text) = value {
                        match key.as_str() {
                            "managed_client_controls" => {
                                self.managed_client_controls = Some(text.clone());
                            }
                            "generation_mode" => self.generation_mode = Some(text.clone()),
                            "reasoning_parser" => self.reasoning_parser = Some(text.clone()),
                            "reasoning_effort" => self.reasoning_effort = Some(text.clone()),
                            _ => self.adaptive_policy = Some(text.clone()),
                        }
                    }
                    applied.insert(key.clone(), value.clone());
                }
                "depth" | "top_k" | "max_response_tokens" | "stream_interval" | "draft_top_k" => {
                    if let Some(coerced) = int_from_value(value) {
                        match key.as_str() {
                            "depth" => self.depth = Some(coerced),
                            "top_k" => self.top_k = Some(coerced),
                            "max_response_tokens" => self.max_response_tokens = Some(coerced),
                            "stream_interval" => self.stream_interval = Some(coerced),
                            _ => self.draft_top_k = Some(coerced),
                        }
                    }
                    applied.insert(key.clone(), value.clone());
                }
                "temperature" | "top_p" | "presence_penalty" | "frequency_penalty"
                | "draft_temperature" | "draft_top_p" => {
                    if let Some(coerced) = float_from_value(value) {
                        match key.as_str() {
                            "temperature" => self.temperature = Some(coerced),
                            "top_p" => self.top_p = Some(coerced),
                            "presence_penalty" => self.presence_penalty = Some(coerced),
                            "frequency_penalty" => self.frequency_penalty = Some(coerced),
                            "draft_temperature" => self.draft_temperature = Some(coerced),
                            _ => self.draft_top_p = Some(coerced),
                        }
                    }
                    applied.insert(key.clone(), value.clone());
                }
                "enable_thinking" => {
                    self.enable_thinking =
                        Some(value.as_bool().unwrap_or_else(|| py_truthy(value)));
                    applied.insert(key.clone(), value.clone());
                }
                _ => {}
            }
        }
        applied
    }

    /// The settings record as a JSON object: the 19 mutable keys in
    /// [`MUTABLE_KEYS`] order, each its value or null.
    #[must_use]
    pub fn to_json(&self) -> Map<String, Value> {
        let mut out = Map::new();
        out.insert(
            "managed_client_controls".into(),
            option_value(self.managed_client_controls.as_ref()),
        );
        out.insert("reasoning".into(), option_value(self.reasoning.as_ref()));
        out.insert(
            "generation_mode".into(),
            option_value(self.generation_mode.as_ref()),
        );
        out.insert("depth".into(), option_value(self.depth.as_ref()));
        out.insert(
            "temperature".into(),
            option_value(self.temperature.as_ref()),
        );
        out.insert("top_p".into(), option_value(self.top_p.as_ref()));
        out.insert("top_k".into(), option_value(self.top_k.as_ref()));
        out.insert(
            "presence_penalty".into(),
            option_value(self.presence_penalty.as_ref()),
        );
        out.insert(
            "frequency_penalty".into(),
            option_value(self.frequency_penalty.as_ref()),
        );
        out.insert(
            "max_response_tokens".into(),
            option_value(self.max_response_tokens.as_ref()),
        );
        out.insert(
            "stream_interval".into(),
            option_value(self.stream_interval.as_ref()),
        );
        out.insert(
            "enable_thinking".into(),
            option_value(self.enable_thinking.as_ref()),
        );
        out.insert(
            "reasoning_parser".into(),
            option_value(self.reasoning_parser.as_ref()),
        );
        out.insert(
            "reasoning_effort".into(),
            option_value(self.reasoning_effort.as_ref()),
        );
        out.insert(
            "prefill_chunk_tokens".into(),
            option_value(self.prefill_chunk_tokens.as_ref()),
        );
        out.insert(
            "draft_temperature".into(),
            option_value(self.draft_temperature.as_ref()),
        );
        out.insert(
            "draft_top_p".into(),
            option_value(self.draft_top_p.as_ref()),
        );
        out.insert(
            "draft_top_k".into(),
            option_value(self.draft_top_k.as_ref()),
        );
        out.insert(
            "adaptive_policy".into(),
            option_value(self.adaptive_policy.as_ref()),
        );
        out
    }
}
#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{
        LiveSettings, MUTABLE_KEYS, READ_ONLY_KEYS, RESTART_REQUIRED_KEYS, coerce_setting,
        py_float_repr, py_repr, validate_update,
    };
    use crate::ApiError;

    fn payload(text: &str) -> serde_json::Map<String, Value> {
        serde_json::from_str(text).expect("the test payload is valid JSON")
    }

    fn ok(text: &str) -> Vec<(String, Value)> {
        validate_update(&payload(text)).expect("the payload validates")
    }

    fn error(text: &str) -> ApiError {
        validate_update(&payload(text)).expect_err("the payload is refused")
    }

    #[test]
    fn lax_int_and_float_strings() {
        assert_eq!(ok(r#"{"depth":"3.0"}"#), vec![("depth".into(), json!(3))]);
        assert_eq!(ok(r#"{"depth":"+3"}"#), vec![("depth".into(), json!(3))]);
        // "3_000" passes the type stage and then the depth range refuses it.
        let refused = error(r#"{"depth":"3_000"}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(refused.message, "depth must be between 1 and 8");
        let refused = error(r#"{"depth":"1e3"}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(refused.param.as_deref(), Some("body.depth"));
        assert_eq!(
            refused.message,
            "Input should be a valid integer, unable to parse string as an integer"
        );
        assert_eq!(
            ok(r#"{"temperature":"1e3"}"#),
            vec![("temperature".into(), json!(1000.0))]
        );
    }

    #[test]
    fn int_fields_take_every_lax_form() {
        assert_eq!(ok(r#"{"depth":"3"}"#), vec![("depth".into(), json!(3))]);
        assert_eq!(ok(r#"{"depth":" 3 "}"#), vec![("depth".into(), json!(3))]);
        assert_eq!(ok(r#"{"depth":3.0}"#), vec![("depth".into(), json!(3))]);
        assert_eq!(ok(r#"{"depth":true}"#), vec![("depth".into(), json!(1))]);
    }

    #[test]
    fn fractional_and_wrong_typed_ints_are_422() {
        let refused = error(r#"{"depth":3.5}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(refused.param.as_deref(), Some("body.depth"));
        assert_eq!(
            refused.message,
            "Input should be a valid integer, got a number with a fractional part"
        );
        let refused = error(r#"{"depth":[1]}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(refused.param.as_deref(), Some("body.depth"));
        assert_eq!(refused.message, "Input should be a valid integer");
        // A bare decimal point is not a number, as pydantic's are not.
        let refused = error(r#"{"depth":"."}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(
            refused.message,
            "Input should be a valid integer, unable to parse string as an integer"
        );
    }

    #[test]
    fn temperature_takes_lax_forms() {
        assert_eq!(
            ok(r#"{"temperature":"0.5"}"#),
            vec![("temperature".into(), json!(0.5))]
        );
        assert_eq!(
            ok(r#"{"temperature":1}"#),
            vec![("temperature".into(), json!(1.0))]
        );
        assert!(ok(r#"{"temperature":null}"#).is_empty());
        let refused = error(r#"{"temperature":"x"}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(refused.param.as_deref(), Some("body.temperature"));
        assert_eq!(
            refused.message,
            "Input should be a valid number, unable to parse string as a number"
        );
    }

    #[test]
    fn non_finite_strings_cannot_become_json_numbers() {
        // Python's `float()` reads `"inf"`, but serde_json has no non-finite
        // JSON number, so the value arrives as null and coercion refuses it.
        let refused = error(r#"{"temperature":"inf"}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(refused.message, "temperature must be a number");
    }

    #[test]
    fn enable_thinking_takes_lax_forms() {
        assert_eq!(
            ok(r#"{"enable_thinking":"yes"}"#),
            vec![("enable_thinking".into(), json!(true))]
        );
        assert_eq!(
            ok(r#"{"enable_thinking":"OFF"}"#),
            vec![("enable_thinking".into(), json!(false))]
        );
        assert_eq!(
            ok(r#"{"enable_thinking":1}"#),
            vec![("enable_thinking".into(), json!(true))]
        );
        for text in [r#"{"enable_thinking":"maybe"}"#, r#"{"enable_thinking":2}"#] {
            let refused = error(text);
            assert_eq!(refused.status, 422);
            assert_eq!(refused.param.as_deref(), Some("body.enable_thinking"));
            assert_eq!(
                refused.message,
                "Input should be a valid boolean, unable to interpret input"
            );
        }
    }

    #[test]
    fn string_fields_refuse_numbers() {
        let refused = error(r#"{"reasoning":5}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(refused.param.as_deref(), Some("body.reasoning"));
        assert_eq!(refused.message, "Input should be a valid string");
    }

    #[test]
    fn prefill_chunk_tokens_rules() {
        assert_eq!(
            ok(r#"{"prefill_chunk_tokens":"auto"}"#),
            vec![("prefill_chunk_tokens".into(), json!(0))]
        );
        assert_eq!(
            ok(r#"{"prefill_chunk_tokens":"512"}"#),
            vec![("prefill_chunk_tokens".into(), json!(512))]
        );
        let refused = error(r#"{"prefill_chunk_tokens":100}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(
            refused.message,
            "prefill_chunk_tokens must be between 128 and 32768"
        );
        let refused = error(r#"{"prefill_chunk_tokens":3.5}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(
            refused.param.as_deref(),
            Some("body.prefill_chunk_tokens.int")
        );
        assert_eq!(
            refused.message,
            "Input should be a valid integer, got a number with a fractional part"
        );
    }

    #[test]
    fn hostile_numbers_fail_without_panicking() {
        // Numbers beyond i64/u64 have no serde_json representation, so the
        // wire refuses them instead of overflowing.
        let refused = error(r#"{"depth":"99999999999999999999999999"}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(
            refused.message,
            "Input should be a valid integer, unable to parse string as an integer"
        );
        let refused = error(r#"{"depth":1e308}"#);
        assert_eq!(refused.status, 422);
        assert_eq!(refused.message, "Input should be a valid integer");
    }

    #[test]
    fn null_values_drop_and_declared_order_wins() {
        assert!(ok(r#"{"foo":null,"depth":null}"#).is_empty());
        assert_eq!(
            ok(r#"{"temperature":0.5,"depth":3}"#),
            vec![
                ("depth".into(), json!(3)),
                ("temperature".into(), json!(0.5))
            ]
        );
    }

    #[test]
    fn read_only_keys_drop() {
        assert_eq!(
            ok(r#"{"ok":true,"context_window":4096,"top_k":20}"#),
            vec![("top_k".into(), json!(20))]
        );
    }

    #[test]
    fn restart_required_keys_refuse() {
        let refused = error(r#"{"port":1,"model":"x"}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(
            refused.message,
            "the following settings require a server restart: model, port"
        );
        assert_eq!(
            refused.body()["error"]["detail"],
            json!({
                "error": "restart_required",
                "keys": ["model", "port"],
                "message": "the following settings require a server restart: model, port",
            })
        );
    }

    #[test]
    fn unknown_keys_refuse_with_pythons_dict_message() {
        let refused = error(r#"{"zeta":1,"alpha":2}"#);
        assert_eq!(refused.status, 400);
        let detail = refused.body()["error"]["detail"].clone();
        assert_eq!(detail["error"], json!("unknown_settings"));
        assert_eq!(detail["keys"], json!(["alpha", "zeta"]));
        let supported: Vec<String> = MUTABLE_KEYS.iter().map(|key| format!("'{key}'")).collect();
        assert!(refused.message.starts_with(
            "{'error': 'unknown_settings', 'keys': ['alpha', 'zeta'], 'supported': ['managed_client_controls', 'reasoning', "
        ));
        assert!(
            refused
                .message
                .ends_with(&format!("{}]}}", supported.join(", ")))
        );
        assert_eq!(detail["supported"], json!(MUTABLE_KEYS));
    }

    #[test]
    fn reasoning_normalizes_and_keeps_the_value_as_sent() {
        assert_eq!(
            ok(r#"{"reasoning":" ON "}"#),
            vec![("reasoning".into(), json!(" ON "))]
        );
        let mut settings = LiveSettings::default();
        let applied = settings.apply(&ok(r#"{"reasoning":" ON "}"#));
        assert_eq!(settings.reasoning.as_deref(), Some("on"));
        assert_eq!(settings.enable_thinking, Some(true));
        assert_eq!(Value::Object(applied), json!({"reasoning": " ON "}));
        let applied = settings.apply(&ok(r#"{"reasoning":"off"}"#));
        assert_eq!(Value::Object(applied), json!({"reasoning": "off"}));
        assert_eq!(settings.enable_thinking, Some(false));
        let refused = error(r#"{"reasoning":"maybe"}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(refused.message, "reasoning must be one of: auto, on, off");
    }

    #[test]
    fn coercion_ranges() {
        let refused = error(r#"{"depth":9}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(refused.message, "depth must be between 1 and 8");
        let refused = error(r#"{"top_p":0}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(refused.message, "top_p must be positive");
        let refused = error(r#"{"presence_penalty":2.5}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(refused.message, "presence_penalty must be between -2 and 2");
    }

    #[test]
    fn word_valued_settings() {
        assert_eq!(
            ok(r#"{"reasoning_effort":"max"}"#),
            vec![("reasoning_effort".into(), json!("xhigh"))]
        );
        assert_eq!(
            ok(r#"{"reasoning_effort":"none"}"#),
            vec![("reasoning_effort".into(), json!("low"))]
        );
        assert_eq!(
            ok(r#"{"reasoning_effort":""}"#),
            vec![("reasoning_effort".into(), json!("auto"))]
        );
        let refused = error(r#"{"reasoning_effort":"huge"}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(
            refused.message,
            "reasoning_effort must be one of: auto, low, medium, high, xhigh"
        );
        assert_eq!(
            ok(r#"{"generation_mode":"MTP"}"#),
            vec![("generation_mode".into(), json!("mtp"))]
        );
        let refused = error(r#"{"adaptive_policy":"bogus"}"#);
        assert_eq!(refused.status, 400);
        assert_eq!(
            refused.message,
            "adaptive_policy must be one of none, streak, expected_value, cost, rounds"
        );
        assert_eq!(
            ok(r#"{"managed_client_controls":"App"}"#),
            vec![("managed_client_controls".into(), json!("app"))]
        );
    }

    #[test]
    fn apply_stores_the_record_and_returns_applied() {
        let entries = ok(r#"{"prefill_chunk_tokens":"auto","top_k":"20"}"#);
        assert_eq!(
            entries,
            vec![
                ("top_k".into(), json!(20)),
                ("prefill_chunk_tokens".into(), json!(0))
            ]
        );
        let mut settings = LiveSettings::default();
        let applied = settings.apply(&entries);
        assert_eq!(settings.prefill_chunk_tokens, None);
        assert_eq!(settings.top_k, Some(20));
        assert_eq!(
            Value::Object(applied),
            json!({"top_k": 20, "prefill_chunk_tokens": null})
        );
        // Keys that are not mutable are ignored.
        assert!(settings.apply(&[("model".into(), json!("x"))]).is_empty());
        assert_eq!(settings.top_k, Some(20));
    }

    #[test]
    fn to_json_lists_every_mutable_key() {
        let record = LiveSettings::default();
        let out = record.to_json();
        assert_eq!(out.len(), 19);
        assert!(
            out.keys()
                .map(String::as_str)
                .eq(MUTABLE_KEYS.iter().copied())
        );
        assert!(out.values().all(Value::is_null));
    }

    #[test]
    fn the_tables_match_python() {
        assert_eq!(MUTABLE_KEYS.len(), 19);
        assert_eq!(READ_ONLY_KEYS.len(), 35);
        assert_eq!(RESTART_REQUIRED_KEYS.len(), 28);
        assert!(READ_ONLY_KEYS.contains(&"context_window"));
        assert!(RESTART_REQUIRED_KEYS.contains(&"context_window"));
    }

    #[test]
    fn coerce_matches_python() {
        assert_eq!(coerce_setting("depth", &json!(null)).unwrap(), Value::Null);
        assert_eq!(coerce_setting("depth", &json!("7")).unwrap(), json!(7));
        assert_eq!(coerce_setting("depth", &json!(3.9)).unwrap(), json!(3));
        assert_eq!(
            coerce_setting("depth", &json!(-1)).unwrap_err(),
            "depth must be between 1 and 8"
        );
        assert_eq!(
            coerce_setting("depth", &json!("abc")).unwrap_err(),
            "depth must be an integer"
        );
        assert_eq!(
            coerce_setting("prefill_chunk_tokens", &json!("AUTO")).unwrap(),
            json!(0)
        );
        assert_eq!(
            coerce_setting("draft_top_k", &json!(-1)).unwrap_err(),
            "draft_top_k must be non-negative"
        );
        assert_eq!(coerce_setting("draft_top_k", &json!(0)).unwrap(), json!(0));
        assert_eq!(
            coerce_setting("temperature", &json!("0.5")).unwrap(),
            json!(0.5)
        );
        assert_eq!(
            coerce_setting("top_p", &json!(0)).unwrap_err(),
            "top_p must be positive"
        );
        assert_eq!(
            coerce_setting("draft_temperature", &json!(-0.5)).unwrap_err(),
            "draft_temperature must be non-negative"
        );
        assert_eq!(
            coerce_setting("enable_thinking", &json!("maybe")).unwrap(),
            json!(false)
        );
        assert_eq!(
            coerce_setting("enable_thinking", &json!([])).unwrap(),
            json!(false)
        );
        assert_eq!(
            coerce_setting("enable_thinking", &json!([1])).unwrap(),
            json!(true)
        );
        assert_eq!(
            coerce_setting("reasoning_effort", &json!(null)).unwrap(),
            json!("auto")
        );
        assert_eq!(
            coerce_setting("reasoning_effort", &json!("Max")).unwrap(),
            json!("xhigh")
        );
        assert_eq!(
            coerce_setting("unknown_key", &json!([1])).unwrap(),
            json!([1])
        );
    }

    #[test]
    fn python_repr_quotes_strings() {
        assert_eq!(py_repr(&json!("plain")), "'plain'");
        assert_eq!(py_repr(&json!("it's")), "\"it's\"");
        assert_eq!(py_repr(&json!("say \"hi\"")), "'say \"hi\"'");
        assert_eq!(py_repr(&json!("a\\b")), "'a\\\\b'");
        assert_eq!(py_repr(&json!("a\nb")), "'a\\nb'");
        assert_eq!(py_repr(&json!(true)), "True");
        assert_eq!(py_repr(&json!(null)), "None");
        assert_eq!(py_repr(&json!({"a": 1})), "{'a': 1}");
    }

    #[test]
    fn python_float_repr() {
        assert_eq!(py_float_repr(0.0), "0.0");
        assert_eq!(py_float_repr(-0.0), "-0.0");
        assert_eq!(py_float_repr(1000.0), "1000.0");
        assert_eq!(py_float_repr(0.5), "0.5");
        assert_eq!(py_float_repr(1e15), "1000000000000000.0");
        assert_eq!(py_float_repr(1e16), "1e+16");
        assert_eq!(py_float_repr(0.0001), "0.0001");
        assert_eq!(py_float_repr(0.00001), "1e-05");
        assert_eq!(py_float_repr(123.456), "123.456");
        assert_eq!(py_float_repr(-2.5), "-2.5");
    }
}
