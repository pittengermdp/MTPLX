//! The macOS app's `settings.json`, as `mtplx/app_settings.py` reads and
//! writes it: the part model listing needs (`hidden_models`, `model_order`).
//!
//! The app, Python's CLI and `mtplx-rs` share the file
//! (`~/Library/Application Support/MTPLX/settings.json`, or
//! `MTPLX_APP_SETTINGS_PATH`). Reads are lenient: a missing, unreadable or
//! non-object file reads as `{}`. Writes merge into what is there, keep every
//! other key with its value and position, refuse to replace a file that does
//! not parse as a JSON object, and land atomically (a temporary file in the
//! same directory, `fsync`, rename) in Python's `json.dumps(indent=2,
//! ensure_ascii=False)` layout.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value};

use crate::local::expand_user;

/// The variable that names another `settings.json`.
pub const APP_SETTINGS_PATH_ENV: &str = "MTPLX_APP_SETTINGS_PATH";
const DEFAULT_APP_SETTINGS_PATH: &str = "~/Library/Application Support/MTPLX/settings.json";
/// The keys whose values are model id lists, normalized on write.
const MODEL_ID_LIST_KEYS: [&str; 2] = ["hidden_models", "model_order"];

/// Python's `str.strip()`: Unicode whitespace and the four ASCII information
/// separators (`\x1c`..`\x1f`), which Python also counts as space.
#[must_use]
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// `app_settings_path()`: `MTPLX_APP_SETTINGS_PATH` when set and not empty,
/// else `~/Library/Application Support/MTPLX/settings.json`; `~` expands to
/// `$HOME`.
#[must_use]
pub fn app_settings_path() -> PathBuf {
    match std::env::var_os(APP_SETTINGS_PATH_ENV) {
        Some(value) if !value.is_empty() => expand_user(Path::new(&value)),
        _ => expand_user(Path::new(DEFAULT_APP_SETTINGS_PATH)),
    }
}

/// The settings file's object; `{}` when it is missing, unreadable, not
/// UTF-8, not JSON or not an object.
#[must_use]
pub fn read_app_settings() -> Map<String, Value> {
    read_app_settings_at(&app_settings_path())
}

/// [`read_app_settings`] of the file at `path`.
#[must_use]
pub fn read_app_settings_at(path: &Path) -> Map<String, Value> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Map::new();
    };
    match serde_json::from_str(&text) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// `normalize_model_id_list`: the strings of a list (or the keys of an
/// object, which Python iterates the same way), trimmed, empty ones and
/// repeats dropped, first-seen order kept. Anything else is `[]`.
#[must_use]
pub fn normalize_model_id_list(value: &Value) -> Vec<String> {
    let entries: Vec<&str> = match value {
        Value::Array(items) => items.iter().filter_map(Value::as_str).collect(),
        Value::Object(map) => map.keys().map(String::as_str).collect(),
        _ => Vec::new(),
    };
    let mut result: Vec<String> = Vec::new();
    for entry in entries {
        let cleaned = py_strip(entry);
        if !cleaned.is_empty() && !result.iter().any(|seen| seen == cleaned) {
            result.push(cleaned.to_owned());
        }
    }
    result
}

/// The app's `hidden_models`, normalized (`[]` when absent).
#[must_use]
pub fn read_hidden_models() -> Vec<String> {
    normalized_key(&read_app_settings(), "hidden_models")
}

/// The app's `model_order`, normalized (`[]` when absent).
#[must_use]
pub fn read_model_order() -> Vec<String> {
    normalized_key(&read_app_settings(), "model_order")
}

fn normalized_key(settings: &Map<String, Value>, key: &str) -> Vec<String> {
    settings
        .get(key)
        .map(normalize_model_id_list)
        .unwrap_or_default()
}

/// `update_app_settings`: merges `updates` into the settings file and writes
/// it atomically. `hidden_models` and `model_order` are normalized; every
/// other key, the file's own included, keeps its value, and a key already in
/// the file keeps its place. Returns the merged object.
///
/// # Errors
///
/// [`io::ErrorKind::InvalidData`] when the file exists but cannot be read or
/// is not a JSON object (it is never replaced then), and any error creating
/// the directory or writing, syncing or renaming the temporary file.
pub fn update_app_settings(updates: Map<String, Value>) -> io::Result<Map<String, Value>> {
    update_app_settings_at(&app_settings_path(), updates)
}

/// [`update_app_settings`] of the file at `path`.
///
/// # Errors
///
/// As [`update_app_settings`].
pub fn update_app_settings_at(
    path: &Path,
    updates: Map<String, Value>,
) -> io::Result<Map<String, Value>> {
    let mut merged = if path.exists() {
        let unreadable = |detail: String| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "refusing to overwrite unreadable settings file {}: {detail}",
                    path.display()
                ),
            )
        };
        let text =
            std::fs::read_to_string(path).map_err(|error| unreadable(py_os_error(&error, path)))?;
        match serde_json::from_str(&text) {
            Ok(Value::Object(map)) => map,
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "refusing to overwrite non-object settings file {}",
                        path.display()
                    ),
                ));
            }
            Err(error) => return Err(unreadable(error.to_string())),
        }
    } else {
        Map::new()
    };
    for (key, value) in updates {
        let value = if MODEL_ID_LIST_KEYS.contains(&key.as_str()) {
            Value::from(normalize_model_id_list(&value))
        } else {
            value
        };
        merged.insert(key, value);
    }
    atomic_write_json(path, &merged)?;
    Ok(merged)
}

/// `write_hidden_models`: persists the normalized list and returns it.
///
/// # Errors
///
/// As [`update_app_settings`].
pub fn write_hidden_models(ids: &[String]) -> io::Result<Vec<String>> {
    write_model_id_list("hidden_models", ids)
}

/// `write_model_order`: persists the normalized list and returns it.
///
/// # Errors
///
/// As [`update_app_settings`].
pub fn write_model_order(ids: &[String]) -> io::Result<Vec<String>> {
    write_model_id_list("model_order", ids)
}

fn write_model_id_list(key: &str, ids: &[String]) -> io::Result<Vec<String>> {
    let normalized = normalize_model_id_list(&Value::from(ids.to_vec()));
    let mut updates = Map::new();
    updates.insert(key.to_owned(), Value::from(normalized.clone()));
    update_app_settings(updates)?;
    Ok(normalized)
}

/// `_normalized_id_key`: trimmed, lower case, `\` and `--` as `/`.
fn normalized_id_key(value: &str) -> String {
    py_strip(value)
        .to_lowercase()
        .replace('\\', "/")
        .replace("--", "/")
}

/// The spellings a model answers to, as `settings.json` entries are matched
/// against them: an entry matches when its trimmed lower-case form, or its
/// normalized form, is one of them.
struct IdentifierKeys {
    exact: HashSet<String>,
    normalized: HashSet<String>,
}

impl IdentifierKeys {
    fn new(identifiers: &[String]) -> Self {
        let mut keys = Self {
            exact: HashSet::new(),
            normalized: HashSet::new(),
        };
        for identifier in identifiers {
            let cleaned = py_strip(identifier);
            if !cleaned.is_empty() {
                keys.exact.insert(cleaned.to_lowercase());
                keys.normalized.insert(normalized_id_key(cleaned));
            }
        }
        keys
    }

    fn matches(&self, entry: &str) -> bool {
        self.exact.contains(&py_strip(entry).to_lowercase())
            || self.normalized.contains(&normalized_id_key(entry))
    }

    fn hits(&self, entries: &[String]) -> Vec<String> {
        entries
            .iter()
            .filter(|entry| self.matches(entry))
            .cloned()
            .collect()
    }
}

/// The `hidden_models` and `model_order` entries that [`remove_model_from_settings`]
/// would remove for `identifiers`, without writing anything (a missing or
/// unreadable settings file has none).
#[must_use]
pub fn model_settings_hits(identifiers: &[String]) -> (Vec<String>, Vec<String>) {
    let keys = IdentifierKeys::new(identifiers);
    (
        keys.hits(&read_hidden_models()),
        keys.hits(&read_model_order()),
    )
}

fn nothing_removed() -> Map<String, Value> {
    settings_cleanup(false, Vec::new(), Vec::new())
}

fn settings_cleanup(
    updated: bool,
    removed_from_hidden: Vec<String>,
    removed_from_order: Vec<String>,
) -> Map<String, Value> {
    let mut result = Map::new();
    result.insert("updated".into(), Value::Bool(updated));
    result.insert(
        "removed_from_hidden".into(),
        Value::from(removed_from_hidden),
    );
    result.insert("removed_from_order".into(), Value::from(removed_from_order));
    result
}

/// `remove_model_from_settings`: drops every `hidden_models` and `model_order`
/// entry that names one of `identifiers` (see [`model_settings_hits`]), and
/// reports `updated`, `removed_from_hidden` and `removed_from_order`.
///
/// Nothing is written, and no file is created, when the settings file is
/// missing or unreadable or holds no matching entry.
///
/// # Errors
///
/// As [`update_app_settings`].
pub fn remove_model_from_settings(identifiers: &[String]) -> io::Result<Map<String, Value>> {
    let path = app_settings_path();
    if !path.exists() {
        return Ok(nothing_removed());
    }
    let keys = IdentifierKeys::new(identifiers);
    let settings = read_app_settings_at(&path);
    let old_hidden = normalized_key(&settings, "hidden_models");
    let old_order = normalized_key(&settings, "model_order");
    let removed_hidden = keys.hits(&old_hidden);
    let removed_order = keys.hits(&old_order);
    if removed_hidden.is_empty() && removed_order.is_empty() {
        return Ok(nothing_removed());
    }
    let mut updates = Map::new();
    let kept = |old: &[String]| -> Vec<String> {
        old.iter()
            .filter(|entry| !keys.matches(entry))
            .cloned()
            .collect()
    };
    if !removed_hidden.is_empty() {
        updates.insert("hidden_models".into(), Value::from(kept(&old_hidden)));
    }
    if !removed_order.is_empty() {
        updates.insert("model_order".into(), Value::from(kept(&old_order)));
    }
    update_app_settings_at(&path, updates)?;
    Ok(settings_cleanup(true, removed_hidden, removed_order))
}

/// Python's `str()` of an `OSError` about `path`:
/// `[Errno N] <reason>: '<path>'`, or the error's own text when it carries no
/// OS error number.
pub(crate) fn py_os_error(error: &io::Error, path: &Path) -> String {
    let Some(code) = error.raw_os_error() else {
        return error.to_string();
    };
    let text = error.to_string();
    let reason = text
        .strip_suffix(&format!(" (os error {code})"))
        .unwrap_or(&text);
    format!("[Errno {code}] {reason}: '{}'", path.display())
}

/// `_atomic_write_json`: the merged object in Python's layout, written to a
/// `.<name>.<random>.tmp` file beside `target` (mode 0600, as `mkstemp`
/// makes it, or the mode `target` already has), synced and renamed over
/// `target`. The temporary file is removed when anything fails.
fn atomic_write_json(target: &Path, payload: &Map<String, Value>) -> io::Result<()> {
    let parent = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent)?;
    let existing_mode = std::fs::metadata(target)
        .ok()
        .map(|metadata| metadata.permissions().mode() & 0o777);
    let mut serialized = String::new();
    write_python_json(&mut serialized, &Value::Object(payload.clone()), 0);
    serialized.push('\n');
    let name = target
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned());
    let (tmp_path, file) = create_temp_file(&parent, &name)?;
    let written = finish_temp_file(file, &tmp_path, serialized.as_bytes(), existing_mode)
        .and_then(|()| std::fs::rename(&tmp_path, target));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    written
}

fn finish_temp_file(
    mut file: File,
    tmp_path: &Path,
    bytes: &[u8],
    existing_mode: Option<u32>,
) -> io::Result<()> {
    file.write_all(bytes)?;
    file.flush()?;
    file.sync_all()?;
    drop(file);
    if let Some(mode) = existing_mode {
        // Python ignores a failed chmod here too.
        let _ = std::fs::set_permissions(tmp_path, std::fs::Permissions::from_mode(mode));
    }
    Ok(())
}

/// A new file `.<name>.<random>.tmp` in `dir`, created exclusively with mode
/// 0600 (`tempfile.mkstemp`).
fn create_temp_file(dir: &Path, name: &str) -> io::Result<(PathBuf, File)> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    let mut last_error = None;
    for _ in 0..100 {
        let count = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tag = u64::from(nanos)
            ^ (u64::from(std::process::id()) << 32)
            ^ count.wrapping_mul(0x9e37_79b9);
        let path = dir.join(format!(".{name}.{tag:x}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => last_error = Some(error),
            Err(error) => return Err(error),
        }
    }
    Err(last_error.unwrap_or_else(|| io::Error::other("no free temporary file name")))
}

/// `json.dumps(value, indent=2, ensure_ascii=False)`: keys in the object's own
/// order, two-space indents, `": "` after keys, non-ASCII text as is, and
/// floats as Python's `repr` writes them.
fn write_python_json(out: &mut String, value: &Value, depth: usize) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => {
            if number.is_f64() {
                out.push_str(&python_float_repr(number.as_f64().unwrap_or(f64::NAN)));
            } else {
                out.push_str(&number.to_string());
            }
        }
        Value::String(text) => out.push_str(&Value::String(text.clone()).to_string()),
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                out.push_str(if index == 0 { "\n" } else { ",\n" });
                push_indent(out, depth + 1);
                write_python_json(out, item, depth + 1);
            }
            out.push('\n');
            push_indent(out, depth);
            out.push(']');
        }
        Value::Object(map) if map.is_empty() => out.push_str("{}"),
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                out.push_str(if index == 0 { "\n" } else { ",\n" });
                push_indent(out, depth + 1);
                out.push_str(&Value::String(key.clone()).to_string());
                out.push_str(": ");
                write_python_json(out, item, depth + 1);
            }
            out.push('\n');
            push_indent(out, depth);
            out.push('}');
        }
    }
}

fn push_indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

/// Python's `repr()` of a float, as `json.dumps` writes it: the shortest
/// digits that round-trip, positional from 1e-4 up to 1e16, else
/// `d.ddde+XX`; `NaN` and `Infinity` as Python spells them.
pub(crate) fn python_float_repr(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_owned();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0"
        } else {
            "0.0"
        }
        .to_owned();
    }
    // Rust's `{:e}` is the shortest round-trip form too: `-1.2345e-5`.
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let mut out = String::new();
    if value.is_sign_negative() {
        out.push('-');
    }
    if (-4..16).contains(&exponent) {
        if let Ok(whole) = usize::try_from(exponent + 1)
            && whole > 0
        {
            if digits.len() <= whole {
                out.push_str(&digits);
                out.push_str(&"0".repeat(whole - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..whole]);
                out.push('.');
                out.push_str(&digits[whole..]);
            }
        } else {
            out.push_str("0.");
            out.push_str(&"0".repeat(usize::try_from(-exponent - 1).unwrap_or(0)));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let sign = if exponent < 0 { '-' } else { '+' };
        let _ = write!(out, "e{sign}{:02}", exponent.unsigned_abs());
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::{
        normalize_model_id_list, python_float_repr, read_app_settings_at, update_app_settings_at,
    };

    /// A temporary directory, removed when the guard drops.
    struct TempDir(std::path::PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_dir(name: &str) -> TempDir {
        let path = std::env::temp_dir().join(format!(
            "mtplx-app-settings-test-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create the temporary directory");
        TempDir(path)
    }

    fn updates(key: &str, value: Value) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert(key.to_owned(), value);
        map
    }

    #[test]
    fn model_id_lists_normalize_as_python_does() {
        assert_eq!(
            normalize_model_id_list(&json!(["  a ", "a", 7, "", "b", null, "\u{1f}c\u{1c}"])),
            ["a", "b", "c"]
        );
        assert_eq!(
            normalize_model_id_list(&json!({"x": 1, " y ": 2})),
            ["x", "y"]
        );
        assert!(normalize_model_id_list(&json!("abc")).is_empty());
        assert!(normalize_model_id_list(&json!(3)).is_empty());
        assert!(normalize_model_id_list(&Value::Null).is_empty());
    }

    #[test]
    fn floats_print_as_python_repr() {
        let cases = [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.5, "1.5"),
            (787_654_321.5, "787654321.5"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (-2.5e-7, "-2.5e-07"),
            (1e300, "1e+300"),
            (0.1 + 0.2, "0.30000000000000004"),
            (123_456.789, "123456.789"),
        ];
        for (value, expected) in cases {
            assert_eq!(python_float_repr(value), expected, "{value:e}");
        }
        assert_eq!(python_float_repr(f64::INFINITY), "Infinity");
        assert_eq!(python_float_repr(f64::NAN), "NaN");
    }

    #[test]
    fn a_write_keeps_other_keys_in_place_and_refuses_bad_files() {
        let dir = temp_dir("merge");
        let path = dir.0.join("nested").join("settings.json");
        let merged = update_app_settings_at(&path, updates("model_order", json!(["b", " b", "a"])))
            .expect("create the file");
        assert_eq!(merged["model_order"], json!(["b", "a"]));
        assert_eq!(
            std::fs::read_to_string(&path).expect("read it back"),
            "{\n  \"model_order\": [\n    \"b\",\n    \"a\"\n  ]\n}\n"
        );
        std::fs::write(
            &path,
            r#"{"z": {"k": [], "j": {}}, "hidden_models": "x", "w": "café", "n": 1.0}"#,
        )
        .expect("write a settings file");
        update_app_settings_at(&path, updates("hidden_models", json!(["m"]))).expect("merge");
        assert_eq!(
            std::fs::read_to_string(&path).expect("read it back"),
            "{\n  \"z\": {\n    \"k\": [],\n    \"j\": {}\n  },\n  \"hidden_models\": [\n    \"m\"\n  ],\n  \"w\": \"café\",\n  \"n\": 1.0\n}\n"
        );
        assert_eq!(read_app_settings_at(&path)["w"], "café");
        std::fs::write(&path, "[1]").expect("write a list");
        let error = update_app_settings_at(&path, updates("model_order", json!([])))
            .expect_err("a list is not replaced");
        assert_eq!(
            error.to_string(),
            format!(
                "refusing to overwrite non-object settings file {}",
                path.display()
            )
        );
        assert_eq!(std::fs::read_to_string(&path).expect("unchanged"), "[1]");
        std::fs::write(&path, "{").expect("write broken JSON");
        let error = update_app_settings_at(&path, updates("model_order", json!([])))
            .expect_err("broken JSON is not replaced");
        assert!(
            error.to_string().starts_with(&format!(
                "refusing to overwrite unreadable settings file {}: ",
                path.display()
            )),
            "{error}"
        );
        assert!(read_app_settings_at(&path).is_empty());
        assert!(read_app_settings_at(&dir.0.join("missing.json")).is_empty());
    }
}
