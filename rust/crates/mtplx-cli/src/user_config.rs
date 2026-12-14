//! The MTPLX user config, `~/.mtplx/config.toml`: a port of `mtplx/config.py`.
//!
//! The Swift app and the Python CLI share this file. It is read with a real
//! TOML parser (`toml_edit`, for parsing only) and written only through the
//! line editor in [`crate::toml_lines`], so a file edited here is byte for
//! byte the file Python would have written.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context as _, Result};
use serde_json::{Map, Value};
use toml_edit::{DocumentMut, Item};

use crate::toml_lines::{
    TomlValue, atomic_write_text, py_float_repr, py_repr_str, py_strip, set_top_level_values,
    statements,
};

/// Python's `CONFIG_VALUE_KEYS`, in its order.
pub const CONFIG_VALUE_KEYS: [&str; 44] = [
    "model",
    "model_dir",
    "model_dirs",
    "profile",
    "thermal_control",
    "paged_kv_quantization",
    "scheduler_mode",
    "batching_preset",
    "mtp_batch_numerics",
    "max_active_requests",
    "decode_batch_max",
    "batch_wait_ms",
    "prefill_chunk_tokens",
    "experimental_mtp_cohorts",
    "ssd_session_cache",
    "ssd_session_cache_dir",
    "ssd_session_cache_max_size",
    "ssd_session_cache_min_prefix_tokens",
    "ram_session_cache_policy",
    "ram_session_cache_max_entries",
    "ram_session_cache_max_size",
    "ram_session_cache_per_session_max_size",
    "ram_session_block_prefix_restore",
    "context_window",
    "allow_swap",
    "reasoning",
    "reasoning_effort",
    "precision",
    "temperature",
    "top_p",
    "top_k",
    "api_key_file",
    "embedding_models",
    "reranker_models",
    "retrieval_max_resident",
    "retrieval_max_tokens",
    "retrieval_idle_timeout",
    "retrieval_trust_remote_code",
    "pi_opens_in",
    "opencode_opens_in",
    "hermes_opens_in",
    "claude_code_opens_in",
    "codex_opens_in",
    "deepseek_harness_opens_in",
];

/// Python's `PROFILE_CHOICES`.
const PROFILE_CHOICES: [&str; 6] = [
    "stable",
    "performance-cold",
    "sustained",
    "turbo",
    "exact",
    "max-diagnostic",
];
/// Python's `DEFAULT_PROFILE_NAME`.
const DEFAULT_PROFILE_NAME: &str = "sustained";
/// Python's `AUTO_PROFILE_ALIAS`.
pub const AUTO_PROFILE_ALIAS: &str = "auto";

/// An error Python raises as `ValueError` and the CLI turns into a one-line
/// `SystemExit` message: print the text, exit 1.
#[derive(Debug)]
pub struct UserError(pub String);

impl fmt::Display for UserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UserError {}

fn user_error(message: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(UserError(message.into()))
}

/// One config value as `load_user_config` yields it.
#[derive(Clone, Debug, PartialEq)]
pub enum ConfigValue {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    /// A Python tuple of strings (`model_dirs`, `embedding_models`, ...).
    List(Vec<String>),
}

impl ConfigValue {
    /// The value as `json.dumps` sees it (a tuple is an array).
    pub fn to_json(&self) -> Value {
        match self {
            Self::Str(text) => Value::String(text.clone()),
            Self::Int(number) => Value::from(*number),
            Self::Float(number) => float_json(*number),
            Self::Bool(flag) => Value::Bool(*flag),
            Self::List(items) => Value::Array(items.iter().cloned().map(Value::String).collect()),
        }
    }

    /// Python's `str(value)`, as `config show` prints it.
    pub fn python_str(&self) -> String {
        match self {
            Self::Str(text) => text.clone(),
            Self::Int(number) => number.to_string(),
            Self::Float(number) => py_float_repr(*number),
            Self::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
            Self::List(items) => {
                let reprs: Vec<String> = items.iter().map(|item| py_repr_str(item)).collect();
                match reprs.as_slice() {
                    [only] => format!("({only},)"),
                    _ => format!("({})", reprs.join(", ")),
                }
            }
        }
    }
}

impl From<&TomlValue> for ConfigValue {
    fn from(value: &TomlValue) -> Self {
        match value {
            TomlValue::Str(text) => Self::Str(text.clone()),
            TomlValue::Bool(flag) => Self::Bool(*flag),
            TomlValue::Int(number) => Self::Int(*number),
            TomlValue::Float(number) => Self::Float(*number),
            TomlValue::StrList(items) => Self::List(items.clone()),
        }
    }
}

fn float_json(number: f64) -> Value {
    serde_json::Number::from_f64(number).map_or(Value::Null, Value::Number)
}

/// `Option<ConfigValue>` as JSON: `None` is `null`.
fn optional_json(value: Option<&ConfigValue>) -> Value {
    value.map_or(Value::Null, ConfigValue::to_json)
}

/// What a key holds, which decides how `load_user_config` coerces it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `str(x) if x else None`.
    Truthy,
    Profile,
    PagedKv,
    Str,
    Int,
    Float,
    Bool,
    Tuple,
}

fn kind_of(key: &str) -> Kind {
    match key {
        "model" | "model_dir" | "thermal_control" => Kind::Truthy,
        "profile" => Kind::Profile,
        "paged_kv_quantization" => Kind::PagedKv,
        "max_active_requests"
        | "decode_batch_max"
        | "prefill_chunk_tokens"
        | "ssd_session_cache_min_prefix_tokens"
        | "ram_session_cache_max_entries"
        | "context_window"
        | "top_k"
        | "retrieval_max_resident"
        | "retrieval_max_tokens" => Kind::Int,
        "batch_wait_ms" | "temperature" | "top_p" | "retrieval_idle_timeout" => Kind::Float,
        "experimental_mtp_cohorts"
        | "ram_session_block_prefix_restore"
        | "allow_swap"
        | "retrieval_trust_remote_code" => Kind::Bool,
        "model_dirs" | "embedding_models" | "reranker_models" => Kind::Tuple,
        _ => Kind::Str,
    }
}

/// Python's `UserConfig`. One slot per key of [`CONFIG_VALUE_KEYS`], in that
/// order: `None` for a key that is not set, an empty list for the three list
/// keys.
#[derive(Clone, Debug, PartialEq)]
pub struct UserConfig {
    pub path: PathBuf,
    pub exists: bool,
    values: Vec<Option<ConfigValue>>,
}

impl UserConfig {
    /// A config with every key at its default.
    fn defaults(path: PathBuf, exists: bool) -> Self {
        let values = CONFIG_VALUE_KEYS
            .iter()
            .map(|key| (kind_of(key) == Kind::Tuple).then(|| ConfigValue::List(Vec::new())))
            .collect();
        Self {
            path,
            exists,
            values,
        }
    }

    /// The value of `key` (`None` for an unset key and for an unknown one).
    pub fn get(&self, key: &str) -> Option<&ConfigValue> {
        let index = CONFIG_VALUE_KEYS.iter().position(|name| *name == key)?;
        self.values[index].as_ref()
    }

    fn set(&mut self, key: &str, value: Option<ConfigValue>) {
        if let Some(index) = CONFIG_VALUE_KEYS.iter().position(|name| *name == key) {
            self.values[index] = value;
        }
    }

    /// Python's `to_dict`: `path`, `exists`, then every key in order.
    pub fn to_dict(&self) -> Map<String, Value> {
        let mut payload = Map::new();
        payload.insert("path".to_owned(), Value::String(path_text(&self.path)));
        payload.insert("exists".to_owned(), Value::Bool(self.exists));
        payload.extend(self.values_dict());
        payload
    }

    /// Python's `_values_dict_from_config`: every key and no more.
    pub fn values_dict(&self) -> Map<String, Value> {
        CONFIG_VALUE_KEYS
            .iter()
            .zip(&self.values)
            .map(|(key, value)| ((*key).to_owned(), optional_json(value.as_ref())))
            .collect()
    }
}

/// Python's `str(Path(text))`: no repeated or trailing `/`, no `.` parts, the
/// POSIX double leading slash kept.
fn normalize_path_text(raw: &str) -> String {
    let leading = raw.chars().take_while(|ch| *ch == '/').count();
    let prefix = match leading {
        0 => "",
        2 => "//",
        _ => "/",
    };
    let body: Vec<&str> = raw
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    let text = format!("{prefix}{}", body.join("/"));
    if text.is_empty() {
        ".".to_owned()
    } else {
        text
    }
}

/// Python's `os.path.expanduser` for `~` and `~/...` (the `HOME` variable;
/// `~user` is left as it is).
fn expand_user(raw: &str) -> String {
    let Some(rest) = raw.strip_prefix('~') else {
        return raw.to_owned();
    };
    if !rest.is_empty() && !rest.starts_with('/') {
        return raw.to_owned();
    }
    let Some(home) = std::env::var_os("HOME") else {
        return raw.to_owned();
    };
    let home = home.to_string_lossy().into_owned();
    let joined = format!("{}{rest}", home.trim_end_matches('/'));
    if joined.is_empty() {
        "/".to_owned()
    } else {
        joined
    }
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Python's `user_config_path`: the explicit path, else `MTPLX_CONFIG`, else
/// `~/.mtplx/config.toml`, with `~` expanded.
pub fn user_config_path(explicit: Option<&Path>) -> PathBuf {
    let explicit = explicit.map(path_text).filter(|text| !text.is_empty());
    let chosen = explicit
        .or_else(|| {
            std::env::var("MTPLX_CONFIG")
                .ok()
                .filter(|text| !text.is_empty())
        })
        .unwrap_or_else(|| "~/.mtplx/config.toml".to_owned());
    PathBuf::from(normalize_path_text(&expand_user(&chosen)))
}

/// A parsed TOML value, as Python's `tomllib` hands it over.
#[derive(Clone, Debug)]
enum Tv {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Array(Vec<Tv>),
    Table(Vec<(String, Tv)>),
    Datetime(String),
}

impl Tv {
    /// Python truthiness.
    fn truthy(&self) -> bool {
        match self {
            Self::Str(text) => !text.is_empty(),
            Self::Int(number) => *number != 0,
            Self::Float(number) => *number != 0.0,
            Self::Bool(flag) => *flag,
            Self::Array(items) => !items.is_empty(),
            Self::Table(items) => !items.is_empty(),
            Self::Datetime(_) => true,
        }
    }

    /// Python's `repr(value)`. A date or time shows its TOML text (Python
    /// shows a `datetime.datetime(...)` call).
    fn repr(&self) -> String {
        match self {
            Self::Str(text) => py_repr_str(text),
            Self::Int(number) => number.to_string(),
            Self::Float(number) => py_float_repr(*number),
            Self::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
            Self::Array(items) => {
                let reprs: Vec<String> = items.iter().map(Self::repr).collect();
                format!("[{}]", reprs.join(", "))
            }
            Self::Table(items) => {
                let reprs: Vec<String> = items
                    .iter()
                    .map(|(key, value)| format!("{}: {}", py_repr_str(key), value.repr()))
                    .collect();
                format!("{{{}}}", reprs.join(", "))
            }
            Self::Datetime(text) => text.clone(),
        }
    }

    /// Python's `str(value)`.
    fn python_str(&self) -> String {
        match self {
            Self::Str(text) | Self::Datetime(text) => text.clone(),
            other => other.repr(),
        }
    }
}

fn item_to_tv(item: &Item) -> Option<Tv> {
    use toml_edit::Value as V;
    match item {
        Item::None => None,
        Item::Value(value) => Some(match value {
            V::String(text) => Tv::Str(text.value().clone()),
            V::Integer(number) => Tv::Int(*number.value()),
            V::Float(number) => Tv::Float(*number.value()),
            V::Boolean(flag) => Tv::Bool(*flag.value()),
            V::Datetime(stamp) => Tv::Datetime(stamp.value().to_string()),
            V::Array(items) => Tv::Array(
                items
                    .iter()
                    .filter_map(|value| item_to_tv(&Item::Value(value.clone())))
                    .collect(),
            ),
            V::InlineTable(table) => Tv::Table(
                table
                    .iter()
                    .filter_map(|(key, value)| {
                        item_to_tv(&Item::Value(value.clone())).map(|tv| (key.to_owned(), tv))
                    })
                    .collect(),
            ),
        }),
        Item::Table(table) => Some(Tv::Table(
            table
                .iter()
                .filter_map(|(key, value)| item_to_tv(value).map(|tv| (key.to_owned(), tv)))
                .collect(),
        )),
        Item::ArrayOfTables(tables) => Some(Tv::Array(
            tables
                .iter()
                .map(|table| {
                    item_to_tv(&Item::Table(table.clone())).unwrap_or(Tv::Table(Vec::new()))
                })
                .collect(),
        )),
    }
}

/// The top-level table of `text`, or the parser's complaint as Python words
/// it: `<message> (at line L, column C)`.
fn parse_toml(text: &str) -> std::result::Result<Vec<(String, Tv)>, String> {
    match text.parse::<DocumentMut>() {
        Ok(document) => Ok(document
            .as_table()
            .iter()
            .filter_map(|(key, item)| item_to_tv(item).map(|tv| (key.to_owned(), tv)))
            .collect()),
        Err(error) => {
            let message = error.message().to_owned();
            Err(match error.span() {
                Some(span) => {
                    let before = &text[..span.start.min(text.len())];
                    let line = before.matches('\n').count() + 1;
                    let column = before
                        .rsplit('\n')
                        .next()
                        .map_or(0, |last| last.chars().count())
                        + 1;
                    format!("{message} (at line {line}, column {column})")
                }
                None => message,
            })
        }
    }
}

/// Python's `_warn_bad_config`: one stderr line, never a trace.
fn warn_bad_config(resolved: &Path, detail: &str, key: Option<&str>) {
    let (subject, remedy) = match key {
        Some(key) => (
            format!("{key} in {}", resolved.display()),
            "fix or remove that line",
        ),
        None => (resolved.display().to_string(), "fix or delete the file"),
    };
    eprintln!(
        "mtplx: ignoring {subject}: {detail}; {remedy}; `mtplx config show` prints the active config"
    );
}

/// Python's `is_auto_profile_name`.
pub fn is_auto_profile_name(name: &str) -> bool {
    py_strip(name).to_lowercase() == AUTO_PROFILE_ALIAS
}

fn profile_alias(name: &str) -> &str {
    match name {
        "default" | "auto" | "sustained-max" | "sustained_max" => "sustained",
        "safe" | "long_response_exact_staged" => "stable",
        "native-mtp-60" | "native_mtp_60" | "native_mtp_60_cold" => "performance-cold",
        "max" => "max-diagnostic",
        other => other,
    }
}

/// Python's `resolve_profile_name`: the canonical profile name for a name or
/// an alias, in any case.
///
/// # Errors
///
/// Python's `unknown MTPLX profile ...` message for a name that is neither.
pub fn resolve_profile_name(name: &str) -> std::result::Result<&'static str, String> {
    let raw = py_strip(if name.is_empty() {
        DEFAULT_PROFILE_NAME
    } else {
        name
    });
    let normalized = raw.to_lowercase();
    let resolved = profile_alias(&normalized);
    PROFILE_CHOICES
        .iter()
        .find(|choice| **choice == resolved)
        .copied()
        .ok_or_else(|| {
            format!(
                "unknown MTPLX profile {}; expected one of: {}",
                py_repr_str(raw),
                PROFILE_CHOICES.join(", ")
            )
        })
}

/// Python's `normalize_paged_kv_quantization` for a present value: `text` is
/// `str(value)`, `shown` its `repr` for the message.
///
/// # Errors
///
/// Python's `unsupported paged KV quantization mode ...` message.
pub fn normalize_paged_kv_quantization(
    text: &str,
    shown: &str,
) -> std::result::Result<&'static str, String> {
    let raw = py_strip(text).to_lowercase().replace('-', "_");
    match raw.as_str() {
        "" | "none" | "false" | "0" | "disabled" | "disable" | "off" => Ok("off"),
        "q8" | "8" | "8bit" | "int8" | "uint8" | "q8_0" => Ok("q8"),
        "q4" | "4" | "4bit" | "int4" | "uint4" | "q4_0" => Ok("q4"),
        _ => Err(format!(
            "unsupported paged KV quantization mode {shown}; expected one of: off, q8, q4"
        )),
    }
}

/// Python's `int(text)` for decimal text: surrounding space, a sign, digits
/// with single underscores between them. Beyond 64 bits it gives up (Python
/// has no limit).
pub fn py_int_parse(text: &str) -> Option<i64> {
    let trimmed = py_strip(text);
    let body = trimmed.strip_prefix(['+', '-']).unwrap_or(trimmed);
    if !underscores_between_digits(body)
        || body.is_empty()
        || !body.chars().all(|ch| ch.is_ascii_digit() || ch == '_')
    {
        return None;
    }
    let digits: String = body.chars().filter(|ch| *ch != '_').collect();
    let value: i64 = digits.parse().ok()?;
    Some(if trimmed.starts_with('-') {
        -value
    } else {
        value
    })
}

/// Whether every `_` in `text` sits between two ASCII digits.
fn underscores_between_digits(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    chars.iter().enumerate().all(|(index, ch)| {
        *ch != '_'
            || (index > 0
                && chars[index - 1].is_ascii_digit()
                && chars.get(index + 1).is_some_and(char::is_ascii_digit))
    })
}

/// Python's `float(text)`: `inf`, `nan`, exponents, and underscores between
/// digits.
pub fn py_float_parse(text: &str) -> Option<f64> {
    let trimmed = py_strip(text);
    if !underscores_between_digits(trimmed) {
        return None;
    }
    let cleaned: String = trimmed.chars().filter(|ch| *ch != '_').collect();
    let looks_numeric = cleaned
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.'));
    if !looks_numeric {
        return None;
    }
    cleaned.parse().ok()
}

fn int_or_none(value: Option<&Tv>) -> std::result::Result<Option<ConfigValue>, String> {
    let fail = |value: &Tv| format!("expected a whole number, got {}", value.repr());
    let Some(value) = value else { return Ok(None) };
    match value {
        Tv::Str(text) if text.is_empty() => Ok(None),
        Tv::Int(number) => Ok(Some(ConfigValue::Int(*number))),
        Tv::Float(number) if number.is_finite() => format!("{:.0}", number.trunc())
            .parse()
            .map(|truncated| Some(ConfigValue::Int(truncated)))
            .map_err(|_| fail(value)),
        Tv::Str(text) => py_int_parse(text)
            .map(|number| Some(ConfigValue::Int(number)))
            .ok_or_else(|| fail(value)),
        _ => Err(fail(value)),
    }
}

fn float_or_none(value: Option<&Tv>) -> std::result::Result<Option<ConfigValue>, String> {
    let Some(value) = value else { return Ok(None) };
    let parsed = match value {
        Tv::Str(text) if text.is_empty() => return Ok(None),
        // Python's `float(int)`: the nearest float, as parsing the digits gives.
        Tv::Int(number) => number.to_string().parse().unwrap_or(f64::NAN),
        Tv::Float(number) => *number,
        Tv::Str(text) => py_float_parse(text)
            .ok_or_else(|| format!("expected a number, got {}", value.repr()))?,
        _ => return Err(format!("expected a number, got {}", value.repr())),
    };
    if !parsed.is_finite() {
        return Err(format!("expected a finite number, got {}", value.repr()));
    }
    Ok(Some(ConfigValue::Float(parsed)))
}

fn bool_or_none(value: Option<&Tv>) -> std::result::Result<Option<ConfigValue>, String> {
    let Some(value) = value else { return Ok(None) };
    if let Tv::Bool(flag) = value {
        return Ok(Some(ConfigValue::Bool(*flag)));
    }
    match py_strip(&value.python_str()).to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(Some(ConfigValue::Bool(true))),
        "0" | "false" | "no" | "off" => Ok(Some(ConfigValue::Bool(false))),
        _ => Err(format!("expected boolean value, got {}", value.repr())),
    }
}

fn str_or_none(value: Option<&Tv>) -> Option<ConfigValue> {
    match value {
        None => None,
        Some(Tv::Str(text)) if text.is_empty() => None,
        Some(other) => Some(ConfigValue::Str(other.python_str())),
    }
}

fn str_tuple(value: Option<&Tv>) -> std::result::Result<Vec<String>, String> {
    match value {
        None => Ok(Vec::new()),
        Some(Tv::Str(text)) if text.is_empty() => Ok(Vec::new()),
        Some(Tv::Str(text)) => Ok(vec![text.clone()]),
        Some(Tv::Array(items)) => Ok(items
            .iter()
            .map(Tv::python_str)
            .filter(|text| !py_strip(text).is_empty())
            .collect()),
        Some(other) => Err(format!(
            "expected a list of model names, got {}",
            other.repr()
        )),
    }
}

fn paged_kv_or_none(value: Option<&Tv>) -> std::result::Result<Option<ConfigValue>, String> {
    let Some(value) = value else { return Ok(None) };
    normalize_paged_kv_quantization(&value.python_str(), &value.repr())
        .map(|mode| Some(ConfigValue::Str(mode.to_owned())))
}

/// The `profile` key: `auto`, a resolved name, or the raw text when it names
/// no profile (a config can outlive profile names).
fn profile_value(value: Option<&Tv>) -> Option<ConfigValue> {
    let raw = value?.python_str();
    let raw = py_strip(&raw).to_owned();
    let profile = if is_auto_profile_name(&raw) {
        AUTO_PROFILE_ALIAS.to_owned()
    } else {
        resolve_profile_name(&raw).map_or(raw, str::to_owned)
    };
    (!profile.is_empty()).then_some(ConfigValue::Str(profile))
}

/// One key's value from the parsed data, or the complaint to warn about.
fn convert(key: &str, value: Option<&Tv>) -> std::result::Result<Option<ConfigValue>, String> {
    match kind_of(key) {
        Kind::Truthy => Ok(value
            .filter(|found| found.truthy())
            .map(|found| ConfigValue::Str(found.python_str()))),
        Kind::Profile => Ok(profile_value(value)),
        Kind::PagedKv => paged_kv_or_none(value),
        Kind::Str => Ok(str_or_none(value)),
        Kind::Int => int_or_none(value),
        Kind::Float => float_or_none(value),
        Kind::Bool => bool_or_none(value),
        Kind::Tuple => str_tuple(value).map(|items| Some(ConfigValue::List(items))),
    }
}

/// A message for bytes that are not UTF-8, in Python's words.
fn utf8_detail(bytes: &[u8], error: std::str::Utf8Error) -> String {
    let at = error.valid_up_to();
    let byte = bytes.get(at).copied().unwrap_or(0);
    let reason = match error.error_len() {
        None => "unexpected end of data",
        Some(_) if (0xc2..=0xf4).contains(&byte) => "invalid continuation byte",
        Some(_) => "invalid start byte",
    };
    format!("'utf-8' codec can't decode byte 0x{byte:02x} in position {at}: {reason}")
}

/// Python's `load_user_config`: a missing or unreadable file is the defaults,
/// and a key with a bad value is its default, each with one stderr line.
/// A key whose value Python would crash on (a `model_dirs` that is not a
/// list) is also a warning and its default here.
pub fn load_user_config(path: &Path) -> UserConfig {
    let resolved = path.to_path_buf();
    if !resolved.exists() {
        return UserConfig::defaults(resolved, false);
    }
    let bytes = match fs::read(&resolved) {
        Ok(bytes) => bytes,
        Err(error) => {
            warn_bad_config(&resolved, &error.to_string(), None);
            return UserConfig::defaults(resolved, false);
        }
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(text) => text,
        Err(error) => {
            warn_bad_config(&resolved, &utf8_detail(&bytes, error), None);
            return UserConfig::defaults(resolved, false);
        }
    };
    let data = match parse_toml(text) {
        Ok(data) => data,
        Err(detail) => {
            warn_bad_config(&resolved, &detail, None);
            return UserConfig::defaults(resolved, false);
        }
    };
    let mut config = UserConfig::defaults(resolved.clone(), true);
    for key in CONFIG_VALUE_KEYS {
        let found = data
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value);
        match convert(key, found) {
            Ok(value) => config.set(key, value),
            Err(detail) => warn_bad_config(&resolved, &detail, Some(key)),
        }
    }
    config
}

/// Python's `validate_config_key`: the trimmed key when it is a known one.
///
/// # Errors
///
/// `<action> key must be one of: ...` for an unknown key.
pub fn validate_config_key(key: &str, action: &str) -> Result<&'static str> {
    let cleaned = py_strip(key);
    CONFIG_VALUE_KEYS
        .iter()
        .find(|name| **name == cleaned)
        .copied()
        .ok_or_else(|| {
            user_error(format!(
                "{action} key must be one of: {}",
                CONFIG_VALUE_KEYS.join(", ")
            ))
        })
}

/// Which side of an edit a TOML check is on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Existing,
    Updated,
}

/// Python's `_validate_toml_text`.
fn validate_toml_text(text: &str, target: &Path, phase: Phase) -> Result<()> {
    if py_strip(text).is_empty() {
        return Ok(());
    }
    match parse_toml(text) {
        Ok(_) => Ok(()),
        Err(detail) if phase == Phase::Existing => Err(user_error(format!(
            "cannot safely edit malformed TOML in {}: {detail}; fix the file manually or run `mtplx config reset --yes`",
            target.display()
        ))),
        Err(detail) => Err(user_error(format!(
            "refusing to write invalid TOML to {}: {detail}",
            target.display()
        ))),
    }
}

/// Python's `Path.read_text(encoding="utf-8")`: universal newlines.
fn read_text(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text = String::from_utf8(bytes)
        .with_context(|| format!("decoding {} as UTF-8", path.display()))?;
    Ok(text.replace("\r\n", "\n").replace('\r', "\n"))
}

fn toml_json(value: Option<&TomlValue>) -> Value {
    match value {
        None => Value::Null,
        Some(TomlValue::StrList(items)) => {
            Value::Array(items.iter().cloned().map(Value::String).collect())
        }
        Some(other) => ConfigValue::from(other).to_json(),
    }
}

/// Python's `set_user_config_values`: validate, edit the file's text through
/// the line editor, check the result parses, write it atomically (unless
/// `dry_run`), and report the config as it then reads.
///
/// # Errors
///
/// A [`UserError`] for an unknown key or malformed TOML (before or after the
/// edit); an I/O error otherwise. The file is left unchanged on error.
pub fn set_user_config_values(
    path: &Path,
    updates: &[(String, Option<TomlValue>)],
    dry_run: bool,
) -> Result<Value> {
    let mut validated: Vec<(String, Option<TomlValue>)> = Vec::new();
    for (raw_key, value) in updates {
        let key = validate_config_key(raw_key, "config set")?.to_owned();
        match validated.iter_mut().find(|(name, _)| *name == key) {
            Some(slot) => slot.1.clone_from(value),
            None => validated.push((key, value.clone())),
        }
    }
    let target = path;
    let exists = target.exists();
    let existing_text = if exists {
        read_text(target)?
    } else {
        "# MTPLX user configuration\n".to_owned()
    };
    if exists {
        validate_toml_text(&existing_text, target, Phase::Existing)?;
    }
    let updated_text = set_top_level_values(&existing_text, &validated);
    validate_toml_text(&updated_text, target, Phase::Updated)?;
    let mut values;
    if dry_run {
        values = load_user_config(target).values_dict();
        for (key, value) in &validated {
            values.insert(key.clone(), toml_json(value.as_ref()));
        }
    } else {
        atomic_write_text(target, &updated_text)
            .with_context(|| format!("writing {}", target.display()))?;
        values = load_user_config(target).values_dict();
    }
    let applied: Map<String, Value> = validated
        .iter()
        .map(|(key, value)| (key.clone(), toml_json(value.as_ref())))
        .collect();
    let mut payload = Map::new();
    payload.insert("path".to_owned(), Value::String(path_text(target)));
    payload.insert("dry_run".to_owned(), Value::Bool(dry_run));
    payload.insert("updated".to_owned(), Value::Object(applied));
    payload.insert("config".to_owned(), Value::Object(values));
    Ok(Value::Object(payload))
}

/// Python's `unset_user_config_key`: remove a top-level key, leaving the rest
/// of the file as it was. A file that does not hold the key is not rewritten.
///
/// # Errors
///
/// A [`UserError`] for an unknown key or a file that is not valid TOML; an
/// I/O error otherwise.
pub fn unset_user_config_key(path: &Path, key: &str, dry_run: bool) -> Result<Value> {
    let validated_key = validate_config_key(key, "config unset")?;
    let target = path;
    let exists = target.exists();
    let existing_text = if exists {
        read_text(target)?
    } else {
        String::new()
    };
    if exists {
        validate_toml_text(&existing_text, target, Phase::Existing)?;
    }
    let existed = statements(&existing_text).iter().any(|statement| {
        statement.table.is_empty() && statement.key.as_deref() == Some(validated_key)
    });
    let updated_text = if exists {
        set_top_level_values(&existing_text, &[(validated_key.to_owned(), None)])
    } else {
        String::new()
    };
    if exists && existed {
        validate_toml_text(&updated_text, target, Phase::Updated)?;
    }
    if !dry_run && exists && existed {
        atomic_write_text(target, &updated_text)
            .with_context(|| format!("writing {}", target.display()))?;
    }
    let mut values = load_user_config(target).values_dict();
    if dry_run {
        let cleared = if kind_of(validated_key) == Kind::Tuple {
            Value::Array(Vec::new())
        } else {
            Value::Null
        };
        values.insert(validated_key.to_owned(), cleared);
    }
    let mut payload = Map::new();
    payload.insert("path".to_owned(), Value::String(path_text(target)));
    payload.insert("dry_run".to_owned(), Value::Bool(dry_run));
    payload.insert(
        "removed".to_owned(),
        Value::String(validated_key.to_owned()),
    );
    payload.insert("existed".to_owned(), Value::Bool(existed));
    payload.insert("config".to_owned(), Value::Object(values));
    Ok(Value::Object(payload))
}

/// Python's `reset_user_config`: delete the file (custom sections included)
/// and report the defaults.
///
/// # Errors
///
/// An I/O error when the file cannot be deleted.
pub fn reset_user_config(path: &Path, dry_run: bool) -> Result<Value> {
    let target = path;
    let existed = target.exists();
    if existed && !dry_run {
        fs::remove_file(target).with_context(|| format!("deleting {}", target.display()))?;
    }
    let values = UserConfig::defaults(target.to_path_buf(), false).values_dict();
    let mut payload = Map::new();
    payload.insert("path".to_owned(), Value::String(path_text(target)));
    payload.insert("dry_run".to_owned(), Value::Bool(dry_run));
    payload.insert("reset".to_owned(), Value::Bool(true));
    payload.insert("existed".to_owned(), Value::Bool(existed));
    payload.insert("config".to_owned(), Value::Object(values));
    Ok(Value::Object(payload))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(text: &str) -> String {
        text.to_owned()
    }

    fn load(text: &str) -> UserConfig {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, text).expect("seed");
        load_user_config(&path)
    }

    #[test]
    fn the_keys_are_pythons_forty_four_in_order() {
        assert_eq!(CONFIG_VALUE_KEYS.len(), 44);
        assert_eq!(CONFIG_VALUE_KEYS[0], "model");
        assert_eq!(CONFIG_VALUE_KEYS[43], "deepseek_harness_opens_in");
    }

    #[test]
    fn path_text_matches_pathlib() {
        assert_eq!(normalize_path_text("/a//b/./c/"), "/a/b/c");
        assert_eq!(normalize_path_text("./a"), "a");
        assert_eq!(normalize_path_text("//a"), "//a");
        assert_eq!(normalize_path_text("///a"), "/a");
        assert_eq!(normalize_path_text(""), ".");
        assert_eq!(normalize_path_text("."), ".");
        assert_eq!(normalize_path_text("a/../b"), "a/../b");
    }

    #[test]
    fn explicit_path_beats_the_environment_and_empty_means_unset() {
        // MTPLX_CONFIG and HOME are process-wide; this test only reads the explicit arm.
        assert_eq!(
            user_config_path(Some(Path::new("/x//y/config.toml"))),
            PathBuf::from("/x/y/config.toml")
        );
    }

    #[test]
    fn python_int_and_float_parsing() {
        assert_eq!(py_int_parse(" 12 "), Some(12));
        assert_eq!(py_int_parse("+7"), Some(7));
        assert_eq!(py_int_parse("-7"), Some(-7));
        assert_eq!(py_int_parse("1_000"), Some(1000));
        assert_eq!(py_int_parse("1__0"), None);
        assert_eq!(py_int_parse("_1"), None);
        assert_eq!(py_int_parse("1_"), None);
        assert_eq!(py_int_parse("1.5"), None);
        assert_eq!(py_int_parse(""), None);
        assert_eq!(py_int_parse("-"), None);
        assert_eq!(py_int_parse("64k"), None);
        assert_eq!(py_int_parse("99999999999999999999"), None);
        assert_eq!(py_float_parse("0.5"), Some(0.5));
        assert_eq!(py_float_parse(" .5 "), Some(0.5));
        assert_eq!(py_float_parse("5."), Some(5.0));
        assert_eq!(py_float_parse("1e-5"), Some(1e-5));
        assert_eq!(py_float_parse("1_0.5"), Some(10.5));
        assert_eq!(py_float_parse("-inf"), Some(f64::NEG_INFINITY));
        assert!(py_float_parse("NaN").is_some_and(f64::is_nan));
        assert!(py_float_parse("Infinity").is_some_and(f64::is_infinite));
        assert_eq!(py_float_parse("1_.5"), None);
        assert_eq!(py_float_parse("warm"), None);
        assert_eq!(py_float_parse("0x10"), None);
        assert_eq!(py_float_parse(""), None);
    }

    #[test]
    fn profile_resolution_matches_python() {
        assert_eq!(resolve_profile_name("Turbo"), Ok("turbo"));
        assert_eq!(resolve_profile_name("safe"), Ok("stable"));
        assert_eq!(resolve_profile_name("max"), Ok("max-diagnostic"));
        assert_eq!(resolve_profile_name("sustained_max"), Ok("sustained"));
        assert_eq!(
            resolve_profile_name("native_mtp_60_cold"),
            Ok("performance-cold")
        );
        assert_eq!(resolve_profile_name(""), Ok("sustained"));
        assert_eq!(
            resolve_profile_name("  "),
            Err(s(
                "unknown MTPLX profile ''; expected one of: stable, performance-cold, sustained, turbo, exact, max-diagnostic"
            ))
        );
        assert!(resolve_profile_name("warp").is_err());
        assert!(is_auto_profile_name(" AUTO "));
        assert!(!is_auto_profile_name("autox"));
    }

    #[test]
    fn paged_kv_modes() {
        let norm = |text: &str| normalize_paged_kv_quantization(text, &py_repr_str(text));
        assert_eq!(norm("8bit"), Ok("q8"));
        assert_eq!(norm(" Q4-0 "), Ok("q4"));
        assert_eq!(norm("none"), Ok("off"));
        assert_eq!(norm(""), Ok("off"));
        assert_eq!(norm("off"), Ok("off"));
        assert!(
            norm("q3").is_err_and(|message| message.contains("'q3'; expected one of: off, q8, q4"))
        );
    }

    #[test]
    fn a_missing_file_is_every_default() {
        let dir = tempfile::tempdir().expect("temp dir");
        let config = load_user_config(&dir.path().join("none.toml"));
        assert!(!config.exists);
        let dict = config.to_dict();
        assert_eq!(dict.len(), 46);
        assert_eq!(dict["model"], Value::Null);
        assert_eq!(dict["model_dirs"], serde_json::json!([]));
        assert_eq!(dict["embedding_models"], serde_json::json!([]));
        assert_eq!(dict["exists"], Value::Bool(false));
    }

    #[test]
    fn values_are_coerced_as_python_coerces_them() {
        let config = load(
            "model = \"m\"\nmodel_dir = \"\"\nprofile = \"SAFE\"\ncontext_window = \"64k\"\n\
             top_k = 3.9\nallow_swap = 1\ntop_p = 3\nreasoning = 5\n\
             embedding_models = [\"a\", \" \", 7]\nreranker_models = \"r\"\n\
             paged_kv_quantization = \"8bit\"\nthermal_control = \"\"\nbatch_wait_ms = \"2.5\"\n\
             retrieval_max_tokens = \"12\"\nexperimental_mtp_cohorts = \"Yes\"\n",
        );
        assert!(config.exists);
        let text = |key: &str| config.get(key).map(ConfigValue::python_str);
        assert_eq!(text("model"), Some(s("m")));
        assert_eq!(text("model_dir"), None);
        assert_eq!(text("profile"), Some(s("stable")));
        assert_eq!(text("context_window"), None);
        assert_eq!(config.get("top_k"), Some(&ConfigValue::Int(3)));
        assert_eq!(config.get("allow_swap"), Some(&ConfigValue::Bool(true)));
        assert_eq!(config.get("top_p"), Some(&ConfigValue::Float(3.0)));
        assert_eq!(text("reasoning"), Some(s("5")));
        assert_eq!(text("embedding_models"), Some(s("('a', '7')")));
        assert_eq!(text("reranker_models"), Some(s("('r',)")));
        assert_eq!(text("paged_kv_quantization"), Some(s("q8")));
        assert_eq!(text("thermal_control"), None);
        assert_eq!(config.get("batch_wait_ms"), Some(&ConfigValue::Float(2.5)));
        assert_eq!(
            config.get("retrieval_max_tokens"),
            Some(&ConfigValue::Int(12))
        );
        assert_eq!(
            config.get("experimental_mtp_cohorts"),
            Some(&ConfigValue::Bool(true))
        );
        assert_eq!(text("model_dirs"), Some(s("()")));
    }

    #[test]
    fn profile_values_keep_unknown_names_and_resolve_auto() {
        assert_eq!(
            load("profile = \"nope\"\n").get("profile"),
            Some(&ConfigValue::Str(s("nope")))
        );
        assert_eq!(
            load("profile = \" Auto \"\n").get("profile"),
            Some(&ConfigValue::Str(s("auto")))
        );
        // An empty profile resolves to the default, as in Python.
        assert_eq!(
            load("profile = \"\"\n").get("profile"),
            Some(&ConfigValue::Str(s("sustained")))
        );
        assert_eq!(
            load("profile = 5\n").get("profile"),
            Some(&ConfigValue::Str(s("5")))
        );
    }

    #[test]
    fn bad_typed_values_degrade_to_their_default() {
        let config = load(
            "context_window = true\ntop_p = inf\nallow_swap = \"maybe\"\nmodel_dirs = 5\n\
             top_k = [1]\nbatch_wait_ms = {a = 1}\npaged_kv_quantization = \"q3\"\n\
             embedding_models = {a = 1}\nprefill_chunk_tokens = nan\n",
        );
        assert!(config.exists);
        for key in [
            "context_window",
            "top_p",
            "allow_swap",
            "top_k",
            "batch_wait_ms",
            "paged_kv_quantization",
            "prefill_chunk_tokens",
        ] {
            assert_eq!(config.get(key), None, "{key}");
        }
        assert_eq!(config.get("model_dirs"), Some(&ConfigValue::List(vec![])));
        assert_eq!(
            config.get("embedding_models"),
            Some(&ConfigValue::List(vec![]))
        );
    }

    #[test]
    fn convert_messages_are_pythons() {
        let msg = |key: &str, value: Tv| convert(key, Some(&value)).expect_err("must fail");
        assert_eq!(
            msg("context_window", Tv::Bool(true)),
            "expected a whole number, got True"
        );
        assert_eq!(
            msg("context_window", Tv::Str(s("64k"))),
            "expected a whole number, got '64k'"
        );
        assert_eq!(
            msg("top_k", Tv::Array(vec![Tv::Int(1), Tv::Str(s("a"))])),
            "expected a whole number, got [1, 'a']"
        );
        assert_eq!(
            msg("top_p", Tv::Bool(false)),
            "expected a number, got False"
        );
        assert_eq!(
            msg("top_p", Tv::Str(s("warm"))),
            "expected a number, got 'warm'"
        );
        assert_eq!(
            msg("top_p", Tv::Float(f64::INFINITY)),
            "expected a finite number, got inf"
        );
        assert_eq!(
            msg("allow_swap", Tv::Str(s("maybe"))),
            "expected boolean value, got 'maybe'"
        );
        assert_eq!(
            msg("allow_swap", Tv::Float(1.0)),
            "expected boolean value, got 1.0"
        );
        assert_eq!(
            msg("model_dirs", Tv::Int(5)),
            "expected a list of model names, got 5"
        );
        assert_eq!(
            msg("model_dirs", Tv::Table(vec![(s("a"), Tv::Int(1))])),
            "expected a list of model names, got {'a': 1}"
        );
        assert_eq!(
            msg("paged_kv_quantization", Tv::Str(s("q3"))),
            "unsupported paged KV quantization mode 'q3'; expected one of: off, q8, q4"
        );
    }

    #[test]
    fn a_malformed_file_is_the_defaults_with_exists_false() {
        let config = load("model = \n");
        assert!(!config.exists);
        assert_eq!(config.get("model"), None);
    }

    #[test]
    fn a_file_that_is_not_utf8_is_the_defaults() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, [0xff, 0xfe]).expect("seed");
        assert!(!load_user_config(&path).exists);
        let start: Vec<u8> = vec![0xff];
        assert_eq!(
            utf8_detail(&start, std::str::from_utf8(&start).expect_err("bad")),
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"
        );
        let cut: Vec<u8> = vec![0x61, 0xe2, 0x82];
        assert_eq!(
            utf8_detail(&cut, std::str::from_utf8(&cut).expect_err("bad")),
            "'utf-8' codec can't decode byte 0xe2 in position 1: unexpected end of data"
        );
    }

    #[test]
    fn parse_errors_name_the_line_and_column() {
        let detail = parse_toml("a = 1\nmodel = \n").expect_err("malformed");
        assert!(detail.ends_with("(at line 2, column 9)"), "{detail}");
    }

    #[test]
    fn validate_key_trims_and_names_the_action() {
        assert_eq!(
            validate_config_key(" model ", "config set").expect("known"),
            "model"
        );
        let error = validate_config_key("nope", "config unset").expect_err("unknown");
        let text = error.to_string();
        assert!(text.starts_with("config unset key must be one of: model, model_dir, model_dirs"));
        assert!(text.ends_with("codex_opens_in, deepseek_harness_opens_in"));
        assert!(error.downcast_ref::<UserError>().is_some());
    }

    #[test]
    fn set_writes_the_edit_and_reports_the_config() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "# c\nmodel = \"old\" # t\n[x]\ny = 1\n").expect("seed");
        let payload = set_user_config_values(
            &path,
            &[
                (s("model"), Some(TomlValue::Str(s("new")))),
                (s("top_k"), Some(TomlValue::Int(4))),
            ],
            false,
        )
        .expect("set");
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "# c\nmodel = \"new\"\ntop_k = 4\n[x]\ny = 1\n"
        );
        assert_eq!(payload["config"]["model"], "new");
        assert_eq!(payload["config"]["top_k"], 4);
        assert_eq!(payload["updated"]["top_k"], 4);
        assert_eq!(payload["dry_run"], false);
    }

    #[test]
    fn set_dry_run_leaves_the_file_and_shows_the_new_value() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "model = \"old\"\n").expect("seed");
        let payload = set_user_config_values(
            &path,
            &[(s("model_dirs"), Some(TomlValue::StrList(vec![s("/a")])))],
            true,
        )
        .expect("set");
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "model = \"old\"\n"
        );
        assert_eq!(payload["config"]["model_dirs"], serde_json::json!(["/a"]));
        assert_eq!(payload["config"]["model"], "old");
    }

    #[test]
    fn set_on_a_missing_file_starts_from_the_header_comment() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("deep/dir/config.toml");
        set_user_config_values(
            &path,
            &[(s("reasoning"), Some(TomlValue::Str(s("on"))))],
            false,
        )
        .expect("set");
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "# MTPLX user configuration\nreasoning = \"on\"\n"
        );
    }

    #[test]
    fn set_reads_files_with_universal_newlines() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "model = \"x\"\r\n# c\rtop_k = 2\r\n").expect("seed");
        set_user_config_values(&path, &[(s("model"), Some(TomlValue::Str(s("m"))))], false)
            .expect("set");
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "model = \"m\"\n# c\ntop_k = 2\n"
        );
    }

    #[test]
    fn set_refuses_malformed_toml_and_leaves_it_alone() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "model = \n").expect("seed");
        let error =
            set_user_config_values(&path, &[(s("model"), Some(TomlValue::Str(s("m"))))], false)
                .expect_err("malformed");
        let text = error.to_string();
        assert!(
            text.starts_with("cannot safely edit malformed TOML in "),
            "{text}"
        );
        assert!(
            text.ends_with("; fix the file manually or run `mtplx config reset --yes`"),
            "{text}"
        );
        assert_eq!(fs::read_to_string(&path).expect("read"), "model = \n");
    }

    #[test]
    fn set_refuses_an_unknown_key() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        let error = set_user_config_values(&path, &[(s("nope"), Some(TomlValue::Int(1)))], false)
            .expect_err("unknown key");
        assert!(
            error
                .to_string()
                .starts_with("config set key must be one of: model,")
        );
        assert!(!path.exists());
    }

    #[test]
    fn set_refuses_to_write_toml_that_does_not_parse() {
        // A non-finite float renders as `NaN`, which is not TOML: the check after the edit refuses it.
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        let error = set_user_config_values(
            &path,
            &[(s("temperature"), Some(TomlValue::Float(f64::NAN)))],
            false,
        )
        .expect_err("invalid");
        assert!(
            error
                .to_string()
                .starts_with("refusing to write invalid TOML to ")
        );
        assert!(!path.exists());
    }

    #[test]
    fn unset_removes_only_a_top_level_key() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "model = \"a\"\n[t]\nmodel = \"b\"\n").expect("seed");
        let payload = unset_user_config_key(&path, "model", false).expect("unset");
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "[t]\nmodel = \"b\"\n"
        );
        assert_eq!(payload["removed"], "model");
        assert_eq!(payload["existed"], true);
        let payload = unset_user_config_key(&path, "model", false).expect("unset again");
        assert_eq!(payload["existed"], false);
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "[t]\nmodel = \"b\"\n"
        );
    }

    #[test]
    fn unset_dry_run_clears_list_keys_to_an_empty_list() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "model_dirs = [\"/a\"]\nmodel = \"m\"\n").expect("seed");
        let payload = unset_user_config_key(&path, "model_dirs", true).expect("unset");
        assert_eq!(payload["config"]["model_dirs"], serde_json::json!([]));
        assert_eq!(payload["dry_run"], true);
        let payload = unset_user_config_key(&path, "model", true).expect("unset");
        assert_eq!(payload["config"]["model"], Value::Null);
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "model_dirs = [\"/a\"]\nmodel = \"m\"\n"
        );
    }

    #[test]
    fn unset_on_a_missing_file_reports_not_existed_and_writes_nothing() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        let payload = unset_user_config_key(&path, "model", false).expect("unset");
        assert_eq!(payload["existed"], false);
        assert!(!path.exists());
    }

    #[test]
    fn unset_refuses_malformed_toml() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "model = \n").expect("seed");
        let error = unset_user_config_key(&path, "model", false).expect_err("malformed");
        assert!(
            error
                .to_string()
                .starts_with("cannot safely edit malformed TOML in ")
        );
    }

    #[test]
    fn reset_deletes_the_file_unless_dry_run() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("config.toml");
        fs::write(&path, "model = \"m\"\n").expect("seed");
        let payload = reset_user_config(&path, true).expect("dry run");
        assert!(path.exists());
        assert_eq!(payload["existed"], true);
        assert_eq!(payload["reset"], true);
        let payload = reset_user_config(&path, false).expect("reset");
        assert!(!path.exists());
        assert_eq!(payload["existed"], true);
        let payload = reset_user_config(&path, false).expect("reset again");
        assert_eq!(payload["existed"], false);
        assert_eq!(payload["config"]["model_dirs"], serde_json::json!([]));
        assert_eq!(payload["config"].as_object().expect("config").len(), 44);
    }
}
