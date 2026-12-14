//! The named recipe table and the recipe checks Python's forge runs on them:
//! `NAMED_RECIPES`, `named_recipe`, `read_recipe`, `_body_dtype` with its host
//! rule, `resolve_body_mode` and `recipe_params`.
//!
//! Recipes are `serde_json::Value` objects; the workspace enables `serde_json`'s
//! `preserve_order`, so insertion order is Python's dict order. JSON numbers
//! are read the way Python's `int()` reads them: an integer value, or a float
//! with no fraction; anything else is a usage error naming the field.

use std::process::Command;

use serde_json::{Map, Value, json};

use crate::pyjson::float_repr;
use crate::{ForgeError, Result};

/// The generic Flash-Next Quality recipe.
pub const QUALITY_RECIPE: &str = "flash-next-optimized-quality";
/// The Qwen4 Quality recipe.
pub const QWEN4_QUALITY_RECIPE: &str = "qwen4-optimized-quality";
/// The runtime's fixed-M4 verify lane pins the production n-gram sidecar to
/// 4-bit / 32-group; other widths load but are refused at the first request.
pub const NGRAM_PRODUCTION_LAYOUT: (i64, i64) = (4, 32);
/// The group sizes `lut4_lm`'s rotated lane serves.
pub const LUT4_SUPPORTED_GROUPS: [i64; 2] = [32, 64];

/// The GDN projection suffixes the speed-gdn recipes override.
const GDN_PROJ_SUFFIXES: [&str; 7] = [
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_qkvz",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_ba",
    "linear_attn.in_proj_b",
    "linear_attn.in_proj_a",
    "linear_attn.out_proj",
];

/// Python's `str()` of a JSON value the way the forge words it.
pub(crate) fn py_str(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Bool(flag)) => {
            if *flag {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Some(Value::Number(number)) => {
            if number.is_i64() || number.is_u64() {
                number.to_string()
            } else {
                float_repr(number.as_f64().unwrap_or(f64::NAN))
            }
        }
        Some(other) => other.to_string(),
    }
}

/// Python's `str(value or default)`: a falsy value reads as `default`.
pub(crate) fn py_str_or(value: Option<&Value>, default: &str) -> String {
    match value {
        Some(value) if py_truthy(Some(value)) => py_str(Some(value)),
        _ => default.to_string(),
    }
}

/// Python's truthiness of a JSON value: null, `false`, `0`, `""`, `[]` and
/// `{}` are false, everything else true.
pub(crate) fn py_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => {
            if let Some(integer) = number.as_i64() {
                integer != 0
            } else if let Some(integer) = number.as_u64() {
                integer != 0
            } else {
                number.as_f64().is_some_and(|float| float != 0.0)
            }
        }
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// Python's `repr()` of a string, for the `{value!r}` slots of the messages.
pub(crate) fn python_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for character in text.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            escaped if escaped == quote => {
                out.push('\\');
                out.push(escaped);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            plain => out.push(plain),
        }
    }
    out.push(quote);
    out
}

/// Read a JSON number the way Python's `int()` reads it: an integer value, or
/// a float with no fraction. Anything else is a usage error naming `field`.
pub(crate) fn py_int(value: &Value, field: &str) -> Result<i64> {
    match value {
        Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                Ok(integer)
            } else if let Some(integer) = number.as_u64() {
                i64::try_from(integer)
                    .map_err(|_| ForgeError::usage(format!("{field} must be an integer")))
            } else {
                let float = number.as_f64().unwrap_or(f64::NAN);
                // Python's `int()` truncates a float toward zero.
                crate::pyjson::whole(float.trunc())
                    .ok_or_else(|| ForgeError::usage(format!("{field} must be an integer")))
            }
        }
        _ => Err(ForgeError::usage(format!("{field} must be an integer"))),
    }
}

/// Python's `int(value or default)`: a falsy value reads as `default`.
pub(crate) fn py_int_or(value: Option<&Value>, default: i64, field: &str) -> Result<i64> {
    match value {
        Some(value) if py_truthy(Some(value)) => py_int(value, field),
        _ => Ok(default),
    }
}

/// The seven `NAMED_RECIPES` entries, in Python's order, each value exactly
/// Python's dict (no `name`).
#[must_use]
pub fn named_recipes() -> Vec<(&'static str, Value)> {
    let overrides_quantize_off = || {
        GDN_PROJ_SUFFIXES
            .iter()
            .map(|suffix| json!({"suffix": suffix, "quantize": false}))
            .collect::<Vec<Value>>()
    };
    let overrides_eight_bit = || {
        GDN_PROJ_SUFFIXES
            .iter()
            .map(|suffix| json!({"suffix": suffix, "bits": 8, "group_size": 64}))
            .collect::<Vec<Value>>()
    };
    vec![
        (
            "flash-next-optimized-speed",
            json!({
                "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
                "ngram": {"bits": 4, "group_size": 32},
                "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": true,
            }),
        ),
        (
            QUALITY_RECIPE,
            json!({
                "body_bits": 8, "body_group_size": 64, "body_mode": "affine",
                "ngram": {"bits": 4, "group_size": 32},
                "qwen4_mtp_bits": 8, "qwen4_qsa_8bit": true,
            }),
        ),
        (
            "qwen4-bare-speed",
            json!({
                "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
                "ngram": {"bits": 4, "group_size": 32},
                "qwen4_mtp_bits": 4, "qwen4_mtp_group_size": 32,
                "qwen4_qsa_8bit": false, "bare_speed": true,
            }),
        ),
        (
            "qwen4-optimized-speed",
            json!({
                "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
                "ngram": {"bits": 4, "group_size": 32},
                "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": true,
            }),
        ),
        (
            "qwen4-optimized-speed-gdn16",
            json!({
                "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
                "ngram": {"bits": 4, "group_size": 32},
                "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": true,
                "module_overrides": overrides_quantize_off(),
            }),
        ),
        (
            "qwen4-optimized-speed-gdn8",
            json!({
                "body_bits": 4, "body_group_size": 32, "body_mode": "hadamard",
                "ngram": {"bits": 4, "group_size": 32},
                "qwen4_mtp_bits": 4, "qwen4_qsa_8bit": true,
                "module_overrides": overrides_eight_bit(),
            }),
        ),
        (
            QWEN4_QUALITY_RECIPE,
            json!({
                "body_bits": 8, "body_group_size": 64, "body_mode": "affine",
                "ngram": {"bits": 4, "group_size": 32},
                "qwen4_mtp_bits": 8, "qwen4_qsa_8bit": true,
            }),
        ),
    ]
}

/// `named_recipe`: the entry under its own `name` key.
#[must_use]
pub fn named_recipe(name: &str) -> Option<Value> {
    let (_, entry) = named_recipes()
        .into_iter()
        .find(|(known, _)| *known == name)?;
    let mut recipe = Map::new();
    recipe.insert("name".to_string(), json!(name));
    if let Some(entries) = entry.as_object() {
        for (key, value) in entries {
            recipe.insert(key.clone(), value.clone());
        }
    }
    Some(Value::Object(recipe))
}

/// Whether `recipe` is one of the two Quality presets.
#[must_use]
pub fn is_quality(recipe: &Value) -> bool {
    recipe
        .get("name")
        .and_then(Value::as_str)
        .is_some_and(|name| name == QUALITY_RECIPE || name == QWEN4_QUALITY_RECIPE)
}

/// The named presets joined the way `_read_recipe` words them.
fn preset_names() -> String {
    named_recipes()
        .into_iter()
        .map(|(name, _)| name)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Python's `json.JSONDecodeError` text for a parse failure, as far as it can
/// be reproduced: the phrase, then `line L column C (char P)`.
fn decode_message(raw: &str, error: &serde_json::Error) -> String {
    let detail = error.to_string();
    let starts = |prefix: &str| detail.starts_with(prefix);
    let phrase = if starts("EOF while parsing a value")
        || starts("expected value")
        || starts("EOF while parsing a list")
        || starts("expected ident")
        || starts("invalid number")
        || starts("number out of range")
    {
        "Expecting value"
    } else if starts("key must be a string") {
        "Expecting property name enclosed in double quotes"
    } else if starts("expected `:`") {
        "Expecting ':' delimiter"
    } else if starts("EOF while parsing an object")
        || starts("expected `,` or `}`")
        || starts("expected `,` or `]`")
    {
        "Expecting ',' delimiter"
    } else if starts("trailing characters") {
        "Extra data"
    } else if starts("EOF while parsing a string") {
        "Unterminated string starting at"
    } else if starts("control character") {
        "Invalid control character at"
    } else if starts("invalid escape") {
        "Invalid \\escape"
    } else if starts("invalid unicode")
        || starts("unexpected end of hex escape")
        || starts("lone leading surrogate in hex escape")
    {
        "Invalid \\uXXXX escape"
    } else {
        "Expecting value"
    };
    let line = error.line().max(1);
    let column = error.column().max(1);
    let position = raw
        .lines()
        .take(line.saturating_sub(1))
        .map(|text| text.chars().count() + 1)
        .sum::<usize>()
        + column.saturating_sub(1);
    format!("{phrase}: line {line} column {column} (char {position})")
}

/// `_read_recipe`: a named preset, else JSON (`""` reads as `{}`).
///
/// # Errors
///
/// Usage errors (code 2) when the text is neither a named preset nor a JSON
/// object.
pub fn read_recipe(raw: &str) -> Result<Value> {
    if named_recipes().into_iter().any(|(name, _)| name == raw) {
        return named_recipe(raw).ok_or_else(|| ForgeError::failed("named recipe vanished"));
    }
    let parsed = serde_json::from_str::<Value>(if raw.is_empty() { "{}" } else { raw }).map_err(
        |error| {
            ForgeError::usage(format!(
                "--recipe must be JSON or a named preset ({}): {}",
                preset_names(),
                decode_message(raw, &error)
            ))
        },
    )?;
    if !parsed.is_object() {
        return Err(ForgeError::usage("--recipe must decode to an object"));
    }
    Ok(parsed)
}

/// The chip number of a `machdep.cpu.brand_string` (`\bM(\d+)\b`, first match).
fn chip_number(brand: &str) -> Option<i64> {
    let characters: Vec<char> = brand.chars().collect();
    let is_word =
        |character: Option<char>| character.is_some_and(|c| c.is_alphanumeric() || c == '_');
    for index in 0..characters.len() {
        if characters[index] != 'M' || is_word(characters.get(index.wrapping_sub(1)).copied()) {
            continue;
        }
        let mut end = index + 1;
        let mut digits = String::new();
        while end < characters.len() && characters[end].is_ascii_digit() {
            digits.push(characters[end]);
            end += 1;
        }
        if digits.is_empty() || is_word(characters.get(end).copied()) {
            continue;
        }
        return Some(digits.parse().unwrap_or(i64::MAX));
    }
    None
}

/// `_host_prefers_fp16`: M1/M2-family GPUs have no native BF16; unknown chips
/// keep bf16. Any failure of the probe reads as no match (bf16).
fn host_prefers_fp16() -> bool {
    let brand = Command::new("/usr/sbin/sysctl")
        .arg("-n")
        .arg("machdep.cpu.brand_string")
        .output()
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_default();
    chip_number(&brand).is_some_and(|number| number <= 2)
}

/// `_body_dtype`: `auto`/`bf16`/`bfloat16`/`fp16`/`float16`/`f16`; `auto`
/// resolves by host chip.
///
/// # Errors
///
/// Usage error (code 2) when `body_dtype` is none of those.
pub fn body_dtype(recipe: &Value) -> Result<String> {
    let raw = py_str_or(recipe.get("body_dtype"), "bf16")
        .trim()
        .to_lowercase();
    let normalized = match raw.as_str() {
        "auto" => "auto",
        "bf16" | "bfloat16" => "bf16",
        "fp16" | "float16" | "f16" => "fp16",
        _ => {
            return Err(ForgeError::usage(format!(
                "recipe body_dtype must be auto, bf16, or fp16, got {}",
                python_repr(&raw)
            )));
        }
    };
    if normalized == "auto" {
        return Ok(if host_prefers_fp16() {
            "fp16".to_string()
        } else {
            "bf16".to_string()
        });
    }
    Ok(normalized.to_string())
}

/// `resolve_body_mode`: `'hadamard'` or `'affine'` for a `qwen4_exp` recipe.
///
/// # Errors
///
/// Usage errors (code 2) when the lane cannot serve the requested mode.
pub fn resolve_body_mode(
    recipe: &Value,
    body_bits: Option<i64>,
    body_group: Option<i64>,
) -> Result<String> {
    let bits = match body_bits {
        Some(bits) => bits,
        None => match recipe.get("body_bits") {
            None | Some(Value::Null) => 4,
            Some(value) => py_int(value, "body_bits")?,
        },
    };
    let group = match body_group {
        Some(group) => group,
        None => py_int_or(
            recipe.get("body_group_size"),
            if bits < 8 { 32 } else { 64 },
            "body_group_size",
        )?,
    };
    let raw = py_str_or(recipe.get("body_mode"), "").trim().to_lowercase();
    if raw.is_empty() || raw == "auto" {
        return Ok(if bits == 4 && LUT4_SUPPORTED_GROUPS.contains(&group) {
            "hadamard"
        } else {
            "affine"
        }
        .to_string());
    }
    if raw == "hadamard" {
        if bits != 4 {
            return Err(ForgeError::usage(format!(
                "qwen4_exp Hadamard rotation (lut4_lm) supports 4-bit only, got {bits}-bit; \
                 use body_mode 'affine' for non-4-bit builds"
            )));
        }
        if !LUT4_SUPPORTED_GROUPS.contains(&group) {
            return Err(ForgeError::usage(format!(
                "qwen4_exp Hadamard rotation (lut4_lm) supports group_size 32 or 64 only, got {group}"
            )));
        }
        return Ok("hadamard".to_string());
    }
    if raw == "affine" {
        return Ok("affine".to_string());
    }
    Err(ForgeError::usage(format!(
        "qwen4_exp lane supports body_mode 'hadamard' or 'affine' only, got {}",
        python_repr(&raw)
    )))
}

/// The resolved widths for the three quantized payloads of a pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecipeParams {
    /// The trunk's quantization width.
    pub body_bits: i64,
    /// The trunk's quantization group.
    pub body_group: i64,
    /// The n-gram table's width.
    pub ngram_bits: i64,
    /// The n-gram table's group.
    pub ngram_group: i64,
    /// The MTP head's width (the trunk's unless pinned).
    pub mtp_bits: i64,
    /// The MTP head's group (the trunk's unless pinned).
    pub mtp_group: i64,
}

/// `recipe_params`: every refusal is a usage error with Python's exact text.
///
/// # Errors
///
/// Usage errors (code 2) when the recipe cannot be built.
pub fn recipe_params(recipe: &Value) -> Result<RecipeParams> {
    let body_bits = match recipe.get("body_bits") {
        None | Some(Value::Null) => 4,
        Some(value) => py_int(value, "body_bits")?,
    };
    let body_group = py_int_or(
        recipe.get("body_group_size"),
        if body_bits < 8 { 32 } else { 64 },
        "body_group_size",
    )?;
    if body_bits <= 0 {
        return Err(ForgeError::usage(
            "qwen4_exp lane requires body_bits > 0 (a bf16 trunk does not fit any Mac)",
        ));
    }
    resolve_body_mode(recipe, Some(body_bits), Some(body_group))?;
    let ngram = recipe.get("ngram").filter(|value| value.is_object());
    let ngram_bits = match ngram.and_then(|ngram| ngram.get("bits")) {
        None | Some(Value::Null) => NGRAM_PRODUCTION_LAYOUT.0,
        Some(value) => py_int(value, "ngram.bits")?,
    };
    let ngram_group = py_int_or(
        ngram.and_then(|ngram| ngram.get("group_size")),
        NGRAM_PRODUCTION_LAYOUT.1,
        "ngram.group_size",
    )?;
    if is_quality(recipe) {
        // The published Quality pack must run the fixed-M4 verify lane, which
        // serves the 4-bit/g32 table only. Refuse here, before any byte of the
        // 360 GB source is read.
        if (ngram_bits, ngram_group) != NGRAM_PRODUCTION_LAYOUT {
            return Err(ForgeError::usage(format!(
                "The Quality pack requires a 4-bit/g32 n-gram table: the fixed-M4 verifier \
                 cannot serve {ngram_bits}-bit/g{ngram_group}. Build refused before conversion."
            )));
        }
        let name = recipe["name"].as_str().unwrap_or_default();
        let expected = named_recipes()
            .into_iter()
            .find(|(known, _)| *known == name)
            .map(|(_, entry)| entry)
            .ok_or_else(|| ForgeError::failed(format!("unknown quality recipe {name}")))?;
        let overridden = expected.as_object().is_some_and(|entries| {
            entries
                .iter()
                .any(|(key, value)| recipe.get(key) != Some(value))
        }) || py_truthy(recipe.get("module_overrides"));
        if overridden {
            return Err(ForgeError::usage(
                "The named Quality recipe cannot be overridden; use its Q8/g64 contract",
            ));
        }
        if body_dtype(recipe)? != "bf16" {
            return Err(ForgeError::usage(
                "The named Quality recipe requires BF16 structural tensors",
            ));
        }
    }
    let mtp_bits = match recipe.get("qwen4_mtp_bits") {
        None | Some(Value::Null) => body_bits,
        Some(value) => py_int(value, "qwen4_mtp_bits")?,
    };
    let mtp_group = py_int_or(
        recipe.get("qwen4_mtp_group_size"),
        body_group,
        "qwen4_mtp_group_size",
    )?;
    Ok(RecipeParams {
        body_bits,
        body_group,
        ngram_bits,
        ngram_group,
        mtp_bits,
        mtp_group,
    })
}
