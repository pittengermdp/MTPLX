//! S-Mode's compute mode: Python's `ComputeMode` (`mtplx/engine/contracts.py`)
//! and what the server does with it (`mtplx/server/openai.py`).
//!
//! A server binds its compute mode at load: lossless, or S-Mode Standard or
//! Extreme. A request may name a mode in `compute_mode`, `s_mode`, `smode`,
//! `shit_mode` or `shitmode`:
//!
//! - a value that does not parse gets a 400 `invalid_compute_mode`;
//! - a mode other than the loaded one gets a 400 `compute_mode_immutable`;
//! - the loaded mode is let through, with a warning on stderr.
//!
//! The Rust engine serves lossless only ([`SERVED`]). `mtplx-rs serve` refuses
//! `--s-mode` and an S-Mode `MTPLX_COMPUTE_MODE`, so every request that asks
//! for S-Mode gets Python's `compute_mode_immutable` answer.

use std::fmt::Write as _;

use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

use crate::ApiError;
use crate::pyjson::ascii_escaped;
use crate::settings::{py_float_repr, py_repr};

/// A load-time compute mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComputeMode {
    /// Exact: the default, and the only mode the Rust engine serves.
    Lossless,
    /// S-Mode Standard (`smode_std`).
    SmodeStandard,
    /// S-Mode Extreme (`smode_extreme`).
    SmodeExtreme,
}

/// The mode the Rust engine serves.
pub const SERVED: ComputeMode = ComputeMode::Lossless;

/// The request fields Python reads a compute mode from, in the order it
/// checks them (a request body's own key order does not matter).
pub const REQUEST_FIELDS: [&str; 5] = ["compute_mode", "s_mode", "smode", "shit_mode", "shitmode"];

/// `ABI_VERSION` in `mtplx/engine/contracts.py`.
pub const ABI_VERSION: u32 = 1;

/// `BANK_SCHEMA_VERSION` in `mtplx/engine/contracts.py`.
pub const BANK_SCHEMA_VERSION: u32 = 3;

impl ComputeMode {
    /// The wire name: `lossless`, `smode_std` or `smode_extreme`.
    #[must_use]
    pub const fn wire_name(self) -> &'static str {
        match self {
            Self::Lossless => "lossless",
            Self::SmodeStandard => "smode_std",
            Self::SmodeExtreme => "smode_extreme",
        }
    }

    /// The mode with the integer value Python's `IntEnum` gives it.
    #[must_use]
    pub const fn from_index(index: i64) -> Option<Self> {
        match index {
            0 => Some(Self::Lossless),
            1 => Some(Self::SmodeStandard),
            2 => Some(Self::SmodeExtreme),
            _ => None,
        }
    }

    /// The mode a name spells (`_NAME_TO_COMPUTE_MODE`), once trimmed,
    /// lowercased and with `-` read as `_`: `off` and `exact` are lossless;
    /// `standard`, `std`, `s_mode`, `smode`, `shit_mode` and `shitmode` are
    /// S-Mode Standard; `extreme` is S-Mode Extreme.
    #[must_use]
    pub fn from_name(text: &str) -> Option<Self> {
        let key = py_strip(text).to_lowercase().replace('-', "_");
        match key.as_str() {
            "lossless" | "off" | "exact" => Some(Self::Lossless),
            "smode_std" | "smode_standard" | "standard" | "std" | "s_mode" | "smode"
            | "shit_mode" | "shitmode" => Some(Self::SmodeStandard),
            "smode_extreme" | "extreme" => Some(Self::SmodeExtreme),
            _ => None,
        }
    }

    /// `_parse_s_mode_flag_value`: `null`, `false` and `""` are lossless,
    /// `true` is S-Mode Standard, an integer is the enum's value and
    /// anything else is a name.
    ///
    /// # Errors
    ///
    /// Python's `ValueError` text: `3 is not a valid ComputeMode` for an
    /// integer out of range, else `unknown ComputeMode: <repr>`. An integer
    /// past `u64` reaches serde as a float and reads as one.
    pub fn from_value(value: &Value) -> Result<Self, String> {
        match value {
            Value::Null | Value::Bool(false) => Ok(Self::Lossless),
            Value::Bool(true) => Ok(Self::SmodeStandard),
            Value::String(text) if text.is_empty() => Ok(Self::Lossless),
            Value::String(text) => Self::from_name(text)
                .ok_or_else(|| format!("unknown ComputeMode: {}", py_repr(value))),
            Value::Number(number) => {
                if let Some(index) = number.as_i64() {
                    return Self::from_index(index)
                        .ok_or_else(|| format!("{index} is not a valid ComputeMode"));
                }
                if let Some(index) = number.as_u64() {
                    return Err(format!("{index} is not a valid ComputeMode"));
                }
                let float = number.as_f64().unwrap_or(f64::NAN);
                Err(format!("unknown ComputeMode: {}", py_float_repr(float)))
            }
            Value::Array(_) | Value::Object(_) => {
                Err(format!("unknown ComputeMode: {}", py_repr(value)))
            }
        }
    }

    /// The mode a server loads (`_resolve_server_compute_mode`): `--s-mode`
    /// when given (the bare flag is Python's `const`, `smode_std`), else
    /// `MTPLX_COMPUTE_MODE` when it is not blank, else lossless.
    ///
    /// # Errors
    ///
    /// As [`ComputeMode::from_value`].
    pub fn resolve(flag: Option<&str>, env: Option<&str>) -> Result<Self, String> {
        match (flag, env) {
            (Some(text), _) => Self::from_value(&Value::String(text.to_owned())),
            (None, Some(text)) if !py_strip(text).is_empty() => {
                Self::from_value(&Value::String(text.to_owned()))
            }
            (None, _) => Ok(Self::Lossless),
        }
    }
}

/// `str.strip()`: Python also counts U+001C..U+001F as whitespace.
fn py_strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// `_reject_per_request_compute_mode_mutation` on a request body: an object's
/// fields as [`check_fields`] checks them; anything else names none.
///
/// # Errors
///
/// As [`check_fields`].
pub fn check_request(loaded: ComputeMode, body: &Value) -> Result<(), ApiError> {
    body.as_object()
        .map_or(Ok(()), |object| check_fields(loaded, object))
}

/// Check each of [`REQUEST_FIELDS`] in `object` against `loaded`, in that
/// order; a `null` field is skipped. A field naming the loaded mode prints
/// Python's warning on stderr and is let through.
///
/// # Errors
///
/// The first field's 400: `invalid_compute_mode` for a value that does not
/// parse, `compute_mode_immutable` for another mode. The warnings of the
/// fields before it are already printed.
pub fn check_fields(loaded: ComputeMode, object: &Map<String, Value>) -> Result<(), ApiError> {
    check_fields_with(loaded, object, &mut |line| eprintln!("{line}"))
}

/// [`check_fields`], handing each warning line to `warn` instead of stderr.
///
/// # Errors
///
/// As [`check_fields`].
pub fn check_fields_with(
    loaded: ComputeMode,
    object: &Map<String, Value>,
    warn: &mut dyn FnMut(String),
) -> Result<(), ApiError> {
    for field in REQUEST_FIELDS {
        let Some(raw) = object.get(field).filter(|raw| !raw.is_null()) else {
            continue;
        };
        let requested = ComputeMode::from_value(raw).map_err(|message| {
            request_error(
                &message,
                json!({
                    "error": "invalid_compute_mode",
                    "code": "invalid_compute_mode",
                    "field": field,
                    "message": message,
                }),
            )
        })?;
        if requested != loaded {
            let message = format!(
                "compute_mode is immutable for the lifetime of this server load \
                 (loaded={loaded}, requested={requested}). Cannot mutate compute mode \
                 per-request on shared weights; restart the server with --s-mode / \
                 --s-mode=extreme (or without --s-mode for lossless).",
                loaded = loaded.wire_name(),
                requested = requested.wire_name(),
            );
            return Err(request_error(
                &message,
                json!({
                    "error": "compute_mode_immutable",
                    "code": "compute_mode_immutable",
                    "field": field,
                    "loaded_compute_mode": loaded.wire_name(),
                    "requested_compute_mode": requested.wire_name(),
                    "message": message,
                }),
            ));
        }
        warn(redundant_warning(field, requested, loaded));
    }
    Ok(())
}

/// The [`REQUEST_FIELDS`] `object` carries, kept for a check that runs later.
#[must_use]
pub fn request_fields(object: &Map<String, Value>) -> Map<String, Value> {
    REQUEST_FIELDS
        .iter()
        .filter_map(|&field| {
            object
                .get(field)
                .map(|value| (field.to_owned(), value.clone()))
        })
        .collect()
}

/// The stderr line for a request field that names the loaded mode.
#[must_use]
pub fn redundant_warning(field: &str, requested: ComputeMode, loaded: ComputeMode) -> String {
    format!(
        "[mtplx] warning: ignoring redundant per-request '{field}={}' \
         (compute_mode is immutable at load: {})",
        requested.wire_name(),
        loaded.wire_name(),
    )
}

/// A 400 whose structured detail carries its code and message, as Python's
/// `HTTPException` handler writes it.
fn request_error(message: &str, detail: Value) -> ApiError {
    let code = detail["code"].as_str().unwrap_or_default().to_owned();
    let detail = match detail {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    ApiError::bad_request(message)
        .with_code(code)
        .with_detail(detail)
}

/// `default_smode_runtime`: the `smode_runtime` block of `/health` and the
/// runtime receipt. Speculation defaults to `mtp` in lossless and `auto` in
/// S-Mode, attention to `exact` and `auto`; an empty KV or n-gram value is
/// `off` and `auto`.
#[must_use]
pub fn smode_runtime(
    mode: ComputeMode,
    speculation_active: Option<&str>,
    attention_quant_active: Option<&str>,
    kv_quant_active: &str,
    ngram_table_active: &str,
) -> Value {
    let lossless = mode == ComputeMode::Lossless;
    let or = |value: &str, default: &'static str| {
        if value.is_empty() {
            default.to_owned()
        } else {
            value.to_owned()
        }
    };
    json!({
        "mode": mode.wire_name(),
        "speculation_active": speculation_active.unwrap_or(if lossless { "mtp" } else { "auto" }),
        "attention_quant_active": attention_quant_active
            .unwrap_or(if lossless { "exact" } else { "auto" }),
        "kv_quant_active": or(kv_quant_active, "off"),
        "ngram_table_active": or(ngram_table_active, "auto"),
    })
}

/// What a server's profile digest binds.
#[derive(Clone, Debug)]
pub struct ProfileIdentity<'a> {
    /// The pack's path.
    pub model_path: &'a str,
    /// The runtime's backend id; Python's Qwen4 runtime has none (`""`).
    pub backend_id: &'a str,
    /// The loaded compute mode.
    pub compute_mode: ComputeMode,
    /// The paged KV quantization; empty is `off`.
    pub paged_kv_quantization: &'a str,
    /// The precision; empty is `quality`.
    pub precision: &'a str,
    /// The attention-quant spelling, read by [`attention_quant_identity`].
    pub attention_quant: &'a str,
}

/// The attention-quant identity the digest records: `exact` (also `off`,
/// `none`, `bf16`, `fp16`), `hc-q8` (`q8`, `int8`), `hc-q4` (`q4`, `int4`),
/// or `hc-q4-g<N>` as written; trimmed, lowercased and with `_` read as `-`.
/// Python falls back to the environment's identity for anything else; the
/// Rust engine's attention is exact, so here it is `exact`. Only ASCII
/// digits count in the group size.
#[must_use]
pub fn attention_quant_identity(raw: &str) -> String {
    let norm = py_strip(raw).to_lowercase().replace('_', "-");
    if let Some(group) = norm.strip_prefix("hc-q4-g")
        && !group.is_empty()
        && group.bytes().all(|b| b.is_ascii_digit())
    {
        return norm;
    }
    match norm.as_str() {
        "hc-q8" | "q8" | "int8" => "hc-q8",
        "hc-q4" | "q4" | "int4" => "hc-q4",
        _ => "exact",
    }
    .to_owned()
}

/// `_compute_server_profile_digest`: the SHA-256 of the identity as compact,
/// key-sorted, ASCII-escaped JSON. An S-Mode load in Python also binds keys
/// that depend on the hardware (`qsa_kv_quant`, `q8_nax_matmul`,
/// `moe_staged_nax`), which this leaves out: the Rust engine loads lossless
/// only.
#[must_use]
pub fn profile_digest(identity: &ProfileIdentity<'_>) -> String {
    let or = |value: &str, default: &str| {
        if value.is_empty() {
            default.to_owned()
        } else {
            value.to_owned()
        }
    };
    // The keys in sorted order: serde_json keeps insertion order here.
    let payload = json!({
        "abi_version": ABI_VERSION,
        "attention_quant": attention_quant_identity(identity.attention_quant),
        "attention_quant_schema": "v2",
        "backend_id": identity.backend_id,
        "bank_schema_version": BANK_SCHEMA_VERSION,
        "compute_mode": identity.compute_mode.wire_name(),
        "model_path": identity.model_path,
        "paged_kv_quantization": or(identity.paged_kv_quantization, "off"),
        "precision": or(identity.precision, "quality"),
    });
    let encoded = ascii_escaped(&payload.to_string());
    Sha256::digest(encoded.as_bytes())
        .iter()
        .fold(String::with_capacity(64), |mut hex, byte| {
            // Writing into a `String` cannot fail.
            let _ = write!(hex, "{byte:02x}");
            hex
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_indices() {
        assert_eq!(
            ComputeMode::from_name(" S-Mode "),
            Some(ComputeMode::SmodeStandard)
        );
        assert_eq!(ComputeMode::from_name("max"), None);
        assert_eq!(ComputeMode::from_index(2), Some(ComputeMode::SmodeExtreme));
        assert_eq!(ComputeMode::from_index(3), None);
        assert_eq!(py_strip("\u{1f} off \u{1c}"), "off");
    }

    #[test]
    fn resolve_follows_flag_then_env() {
        assert_eq!(ComputeMode::resolve(None, None), Ok(ComputeMode::Lossless));
        assert_eq!(
            ComputeMode::resolve(None, Some("  ")),
            Ok(ComputeMode::Lossless)
        );
        assert_eq!(
            ComputeMode::resolve(None, Some("extreme")),
            Ok(ComputeMode::SmodeExtreme)
        );
        assert_eq!(
            ComputeMode::resolve(Some("smode_std"), Some("lossless")),
            Ok(ComputeMode::SmodeStandard)
        );
        assert_eq!(
            ComputeMode::resolve(Some("off"), Some("extreme")),
            Ok(ComputeMode::Lossless)
        );
        assert_eq!(
            ComputeMode::resolve(Some("max"), None),
            Err("unknown ComputeMode: 'max'".to_owned())
        );
    }

    #[test]
    fn huge_integer_reads_as_python_does() {
        let value: Value = serde_json::from_str("18446744073709551615").unwrap_or(Value::Null);
        assert_eq!(
            ComputeMode::from_value(&value),
            Err("18446744073709551615 is not a valid ComputeMode".to_owned())
        );
    }
}
