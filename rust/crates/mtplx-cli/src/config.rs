//! `mtplx-rs config show|set|unset|reset`: read and edit the MTPLX user
//! config (`~/.mtplx/config.toml`), as Python's `mtplx config` does
//! (`cmd_config_public`). The file is the one the Swift app and the Python
//! CLI share; the line editor in [`crate::toml_lines`] keeps its comments,
//! other sections and unknown keys, so an edit here is byte for byte the edit
//! `mtplx config` makes.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::{self, BufRead as _, IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use anyhow::{Result, anyhow};
use serde_json::{Value, json};

use crate::toml_lines::{TomlValue, py_float_repr, py_repr_str, py_strip};
use crate::user_config::{
    AUTO_PROFILE_ALIAS, CONFIG_VALUE_KEYS, ConfigValue, UserError, is_auto_profile_name,
    load_user_config, normalize_paged_kv_quantization, py_float_parse, py_int_parse,
    reset_user_config, resolve_profile_name, set_user_config_values, unset_user_config_key,
    user_config_path, validate_config_key,
};

/// Show or edit the MTPLX user config.
#[derive(clap::Args)]
pub struct ConfigArgs {
    #[command(subcommand)]
    action: ConfigAction,
}

#[derive(clap::Subcommand)]
enum ConfigAction {
    /// Show current MTPLX user config.
    Show(ShowArgs),
    /// Set a MTPLX user config key.
    Set(SetArgs),
    /// Remove a MTPLX user config key.
    Unset(UnsetArgs),
    /// Delete the MTPLX user config file (including custom sections) to restore defaults.
    Reset(ResetArgs),
}

#[derive(clap::Args)]
struct ShowArgs {
    /// The config file (default: `MTPLX_CONFIG`, else `~/.mtplx/config.toml`).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Print the config as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct SetArgs {
    /// The config key.
    key: String,
    /// The value.
    #[arg(allow_negative_numbers = true)]
    value: String,
    /// The config file (default: `MTPLX_CONFIG`, else `~/.mtplx/config.toml`).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Show the change without writing the file.
    #[arg(long)]
    dry_run: bool,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct UnsetArgs {
    /// The config key.
    key: String,
    /// The config file (default: `MTPLX_CONFIG`, else `~/.mtplx/config.toml`).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Show the change without writing the file.
    #[arg(long)]
    dry_run: bool,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ResetArgs {
    /// The config file (default: `MTPLX_CONFIG`, else `~/.mtplx/config.toml`).
    #[arg(long)]
    config: Option<PathBuf>,
    /// Confirm deleting the config file without prompting.
    #[arg(long)]
    yes: bool,
    /// Show the change without deleting the file.
    #[arg(long)]
    dry_run: bool,
    /// Print the result as JSON.
    #[arg(long)]
    json: bool,
}

/// Run a `config` subcommand. Python's `SystemExit("message")` is the message
/// on stderr and exit 1; `reset` without `--yes` off a terminal is exit 2.
///
/// # Errors
///
/// An I/O failure reading or writing the config file.
pub fn config_run(args: &ConfigArgs) -> Result<ExitCode> {
    let outcome = match &args.action {
        ConfigAction::Show(show) => Ok(show_run(show)),
        ConfigAction::Set(set) => set_run(set),
        ConfigAction::Unset(unset) => unset_run(unset),
        ConfigAction::Reset(reset) => reset_run(reset),
    };
    match outcome {
        Ok(code) => Ok(code),
        Err(error) => match error.downcast_ref::<UserError>() {
            Some(message) => {
                eprintln!("{message}");
                Ok(ExitCode::from(1))
            }
            None => Err(error),
        },
    }
}

fn show_run(args: &ShowArgs) -> ExitCode {
    let path = user_config_path(args.config.as_deref());
    let config = load_user_config(&path);
    if args.json {
        println!("{}", python_json(&Value::Object(config.to_dict()), Some(2)));
    } else {
        println!("path: {}", config.path.display());
        println!("exists: {}", if config.exists { "True" } else { "False" });
        for key in CONFIG_VALUE_KEYS {
            let shown = config
                .get(key)
                .map_or_else(|| "None".to_owned(), ConfigValue::python_str);
            println!("{key}: {shown}");
        }
    }
    ExitCode::SUCCESS
}

fn unset_run(args: &UnsetArgs) -> Result<ExitCode> {
    let path = user_config_path(args.config.as_deref());
    let key = py_strip(&args.key).to_owned();
    let payload = unset_user_config_key(&path, &key, args.dry_run)?;
    if args.json {
        println!("{}", python_json(&payload, Some(2)));
    } else if args.dry_run {
        println!("Would unset {key} in {}", path.display());
    } else if payload
        .get("removed")
        .and_then(Value::as_str)
        .is_some_and(|removed| !removed.is_empty())
    {
        // Python tests `payload.get("removed")`, which is the key whether or not
        // the file held it, so its "was not set in" line is never printed.
        println!("Removed {key} from {}", path.display());
    } else {
        println!("{key} was not set in {}", path.display());
    }
    Ok(ExitCode::SUCCESS)
}

/// Whether a typed answer to the reset prompt means yes.
fn accepts(answer: &str) -> bool {
    matches!(py_strip(answer).to_lowercase().as_str(), "y" | "yes")
}

fn reset_run(args: &ResetArgs) -> Result<ExitCode> {
    let path = user_config_path(args.config.as_deref());
    if !args.dry_run && !args.yes {
        if !(io::stdin().is_terminal() && io::stdout().is_terminal()) {
            let message = format!(
                "Refusing to delete {} without --yes in non-interactive mode. Pass --yes to confirm.",
                path.display()
            );
            if args.json {
                let payload = json!({
                    "ok": false,
                    "error": "confirmation_required",
                    "config_path": path.display().to_string(),
                    "message": message,
                });
                println!("{}", python_json(&payload, Some(2)));
            } else {
                eprintln!("{message}");
            }
            return Ok(ExitCode::from(2));
        }
        print!(
            "Delete {} (including any custom sections) and restore defaults? [y/N] ",
            path.display()
        );
        io::stdout().flush()?;
        let mut answer = String::new();
        if io::stdin().lock().read_line(&mut answer)? == 0 {
            return Err(anyhow!("EOF when reading a line"));
        }
        if !accepts(&answer) {
            if args.json {
                let payload = json!({
                    "ok": false,
                    "aborted": true,
                    "config_path": path.display().to_string(),
                });
                println!("{}", python_json(&payload, Some(2)));
            } else {
                println!("Aborted; config unchanged.");
            }
            return Ok(ExitCode::from(1));
        }
    }
    let payload = reset_user_config(&path, args.dry_run)?;
    if args.json {
        println!("{}", python_json(&payload, Some(2)));
    } else if args.dry_run {
        println!("Would delete {} to restore defaults", path.display());
    } else if payload.get("existed").and_then(Value::as_bool) == Some(true) {
        println!("Reset {} (deleted config file)", path.display());
    } else {
        println!("Config file already absent: {}", path.display());
    }
    Ok(ExitCode::SUCCESS)
}

fn set_run(args: &SetArgs) -> Result<ExitCode> {
    let path = user_config_path(args.config.as_deref());
    // Python checks the key here with its own message, before any value work.
    let key = py_strip(&args.key).to_owned();
    if !CONFIG_VALUE_KEYS.contains(&key.as_str()) {
        return Err(anyhow::Error::new(UserError(format!(
            "config set key must be one of: {}",
            CONFIG_VALUE_KEYS.join(", ")
        ))));
    }
    let key = validate_config_key(&key, "config set")?;
    let value = coerce_set_value(key, py_strip(&args.value))
        .map_err(|message| anyhow::Error::new(UserError(message)))?;
    let payload = set_user_config_values(
        &path,
        &[(key.to_owned(), Some(value.clone()))],
        args.dry_run,
    )?;
    if args.json {
        println!("{}", python_json(&payload, Some(2)));
    } else {
        let verb = if args.dry_run { "Would set" } else { "Set" };
        println!(
            "{verb} {key} = {} in {}",
            python_json(&toml_json(&value), None),
            path.display()
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn toml_json(value: &TomlValue) -> Value {
    match value {
        TomlValue::StrList(items) => {
            Value::Array(items.iter().cloned().map(Value::String).collect())
        }
        other => ConfigValue::from(other).to_json(),
    }
}

/// The value `config set KEY RAW` writes, or the one-line message Python
/// exits with. `raw` is the argument, trimmed.
fn coerce_set_value(key: &str, raw: &str) -> std::result::Result<TomlValue, String> {
    let text = raw.to_owned();
    match key {
        "model_dirs" => parse_model_dirs(raw),
        "profile" => parse_profile(raw),
        "thermal_control" => one_of(
            raw,
            &["auto", "none"],
            "thermal_control must be auto or none",
        ),
        "paged_kv_quantization" => normalize_paged_kv_quantization(raw, &py_repr_str(raw))
            .map(|mode| TomlValue::Str(mode.to_owned())),
        "scheduler_mode" => {
            let modes = [
                "serial",
                "cooperative",
                "ar_batch",
                "mtp_batch",
                "mtp_cohort_experimental",
                "hyper",
            ];
            one_of(
                raw,
                &modes,
                &format!("scheduler_mode must be one of: {}", modes.join(", ")),
            )
        }
        "batching_preset" => one_of(
            raw,
            &["solo", "latency", "agent", "throughput"],
            "batching_preset must be solo, latency, agent, or throughput",
        ),
        "ssd_session_cache" => one_of(
            raw,
            &["off", "on", "write-only"],
            "ssd_session_cache must be off, on, or write-only",
        ),
        "ram_session_cache_policy" => one_of(
            raw,
            &["target-default", "minimal", "bounded"],
            "ram_session_cache_policy must be target-default, minimal, or bounded",
        ),
        "reasoning" => one_of(
            raw,
            &["auto", "on", "off"],
            "reasoning must be auto, on, or off",
        ),
        "precision" => one_of(
            raw,
            &["quality", "balanced", "speed"],
            "precision must be quality, balanced, or speed",
        ),
        "reasoning_effort" => {
            let efforts = ["auto", "low", "medium", "high", "xhigh"];
            one_of(
                raw,
                &efforts,
                &format!("reasoning_effort must be {}", efforts.join(", ")),
            )
        }
        "max_active_requests"
        | "decode_batch_max"
        | "prefill_chunk_tokens"
        | "ssd_session_cache_min_prefix_tokens"
        | "ram_session_cache_max_entries"
        | "context_window"
        | "top_k"
        | "retrieval_max_resident" => parse_int(key, raw, 1),
        "retrieval_max_tokens" => parse_int(key, raw, 0),
        "batch_wait_ms" | "temperature" | "top_p" | "retrieval_idle_timeout" => {
            parse_float(key, raw)
        }
        "allow_swap"
        | "experimental_mtp_cohorts"
        | "ram_session_block_prefix_restore"
        | "retrieval_trust_remote_code" => parse_bool(key, raw),
        _ => match client_id(key) {
            Some(client) => validate_choice(client, raw).map(TomlValue::Str),
            None => Ok(TomlValue::Str(text)),
        },
    }
}

/// A string key limited to `allowed`; `message` is what Python says otherwise.
fn one_of(raw: &str, allowed: &[&str], message: &str) -> std::result::Result<TomlValue, String> {
    if allowed.contains(&raw) {
        Ok(TomlValue::Str(raw.to_owned()))
    } else {
        Err(message.to_owned())
    }
}

const MODEL_DIRS_MESSAGE: &str = "model_dirs must be a JSON array of directory paths";

fn parse_model_dirs(raw: &str) -> std::result::Result<TomlValue, String> {
    let parsed: Value = serde_json::from_str(raw).map_err(|_| MODEL_DIRS_MESSAGE.to_owned())?;
    let Value::Array(items) = parsed else {
        return Err(MODEL_DIRS_MESSAGE.to_owned());
    };
    let mut dirs = Vec::new();
    for item in &items {
        match item.as_str().map(py_strip) {
            Some(dir) if !dir.is_empty() => dirs.push(dir.to_owned()),
            _ => return Err(MODEL_DIRS_MESSAGE.to_owned()),
        }
    }
    Ok(TomlValue::StrList(dirs))
}

fn parse_profile(raw: &str) -> std::result::Result<TomlValue, String> {
    if is_auto_profile_name(raw) {
        return Ok(TomlValue::Str(AUTO_PROFILE_ALIAS.to_owned()));
    }
    resolve_profile_name(&py_strip(raw).to_lowercase()).map(|name| TomlValue::Str(name.to_owned()))
}

fn parse_int(key: &str, raw: &str, minimum: i64) -> std::result::Result<TomlValue, String> {
    let number = py_int_parse(raw)
        .ok_or_else(|| format!("{key} must be a whole number, got {}", py_repr_str(raw)))?;
    if number < minimum {
        return Err(format!("{key} must be >= {minimum}"));
    }
    Ok(TomlValue::Int(number))
}

fn parse_float(key: &str, raw: &str) -> std::result::Result<TomlValue, String> {
    let number = py_float_parse(raw)
        .ok_or_else(|| format!("{key} must be a number, got {}", py_repr_str(raw)))?;
    if !number.is_finite() {
        return Err(format!("{key} must be a finite number"));
    }
    if key == "retrieval_idle_timeout" && number < 0.0 {
        return Err("retrieval_idle_timeout must be >= 0".to_owned());
    }
    Ok(TomlValue::Float(number))
}

/// Python's `_parse_config_bool`.
fn parse_bool(key: &str, raw: &str) -> std::result::Result<TomlValue, String> {
    match py_strip(raw).to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(TomlValue::Bool(true)),
        "0" | "false" | "no" | "off" => Ok(TomlValue::Bool(false)),
        _ => Err(format!("{key} must be true or false")),
    }
}

/// Where each agent client opens (`mtplx/client_opening.py`): the config key,
/// and the apps it can open as besides a terminal.
const CLIENTS: [(&str, &[&str]); 6] = [
    ("pi_opens_in", &[]),
    ("opencode_opens_in", &["app"]),
    ("hermes_opens_in", &["app"]),
    ("claude_code_opens_in", &["mtplx-app"]),
    ("codex_opens_in", &["mtplx-app"]),
    ("deepseek_harness_opens_in", &["app"]),
];

fn client_id(key: &str) -> Option<usize> {
    CLIENTS
        .iter()
        .position(|(config_key, _)| *config_key == key)
}

/// A terminal app: any installed app that runs a `.command` script.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TerminalApp {
    bundle_id: String,
    name: String,
}

impl TerminalApp {
    /// A choice names a terminal by bundle id or app name, any case.
    fn matches(&self, choice: &str) -> bool {
        let wanted = py_strip(choice).to_lowercase();
        wanted == self.bundle_id.to_lowercase() || wanted == self.name.to_lowercase()
    }
}

const APPLE_TERMINAL_BUNDLE_ID: &str = "com.apple.Terminal";

/// Python's `terminal_from_info`: the terminal an app bundle's `Info.plist`
/// describes, or `None` when the app does not run shell scripts.
fn terminal_from_info(info: &Value, bundle: &Path) -> Option<TerminalApp> {
    let text = |key: &str| {
        info.get(key)
            .and_then(Value::as_str)
            .filter(|found| !found.is_empty())
            .map(str::to_owned)
    };
    let bundle_id = text("CFBundleIdentifier")?;
    let runs_scripts = info
        .get("CFBundleDocumentTypes")?
        .as_array()?
        .iter()
        .any(|kind| {
            kind.get("CFBundleTypeRole").and_then(Value::as_str) == Some("Shell")
                && kind
                    .get("LSItemContentTypes")
                    .and_then(Value::as_array)
                    .is_some_and(|types| {
                        types.iter().filter_map(Value::as_str).any(|content| {
                            content == "com.apple.terminal.shell-script"
                                || content == "public.unix-executable"
                        })
                    })
        });
    if !runs_scripts {
        return None;
    }
    let name = text("CFBundleDisplayName")
        .or_else(|| text("CFBundleName"))
        .or_else(|| {
            bundle
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
        })?;
    Some(TerminalApp { bundle_id, name })
}

/// Python's `terminal_from_bundle`. The plist is read with `plutil` (which
/// reads XML and binary property lists); a bundle it cannot convert to JSON is
/// skipped.
fn terminal_from_bundle(bundle: &Path) -> Option<TerminalApp> {
    let output = Command::new("/usr/bin/plutil")
        .args(["-convert", "json", "-o", "-"])
        .arg(bundle.join("Contents").join("Info.plist"))
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let info: Value = serde_json::from_slice(&output.stdout).ok()?;
    if !info.is_object() {
        return None;
    }
    terminal_from_info(&info, bundle)
}

/// Python's `sorted_terminals`: Terminal first, the rest by name, one entry
/// per bundle id (the first seen wins).
fn sorted_terminals(found: Vec<TerminalApp>) -> Vec<TerminalApp> {
    let mut seen = BTreeSet::new();
    let mut unique: Vec<TerminalApp> = found
        .into_iter()
        .filter(|terminal| seen.insert(terminal.bundle_id.clone()))
        .collect();
    unique.sort_by_key(|terminal| {
        (
            terminal.bundle_id != APPLE_TERMINAL_BUNDLE_ID,
            terminal.name.to_lowercase(),
        )
    });
    unique
}

/// Python's `installed_terminals`: every installed app that runs a
/// `.command` script, from the system, `/Applications` and `~/Applications`.
fn installed_terminals() -> Vec<TerminalApp> {
    let mut roots: Vec<PathBuf> = vec![
        PathBuf::from("/System/Applications/Utilities"),
        PathBuf::from("/Applications"),
        PathBuf::from("/Applications/Utilities"),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        roots.push(PathBuf::from(home).join("Applications"));
    }
    let mut found = Vec::new();
    for root in roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut bundles: Vec<PathBuf> = entries
            .filter_map(std::result::Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "app"))
            .collect();
        bundles.sort();
        found.extend(
            bundles
                .iter()
                .filter_map(|bundle| terminal_from_bundle(bundle)),
        );
    }
    sorted_terminals(found)
}

/// Python's `client_opening.validate_choice`: `terminal`, one of the client's
/// apps, or an installed terminal's name.
fn validate_choice(client: usize, value: &str) -> std::result::Result<String, String> {
    validate_choice_with(client, value, installed_terminals)
}

fn validate_choice_with(
    client: usize,
    value: &str,
    terminals: impl FnOnce() -> Vec<TerminalApp>,
) -> std::result::Result<String, String> {
    let (config_key, surfaces) = CLIENTS[client];
    let wanted = py_strip(value);
    if wanted == "terminal" || surfaces.contains(&wanted) {
        return Ok(wanted.to_owned());
    }
    let terminals = terminals();
    if let Some(chosen) = terminals.iter().find(|terminal| terminal.matches(wanted)) {
        return Ok(chosen.name.clone());
    }
    let mut options: Vec<String> = Vec::new();
    for option in surfaces
        .iter()
        .map(|surface| (*surface).to_owned())
        .chain(terminals.iter().map(|terminal| terminal.name.clone()))
    {
        if !options.contains(&option) {
            options.push(option);
        }
    }
    if options.is_empty() {
        options.push("terminal".to_owned());
    }
    Err(format!(
        "{config_key} must be one of: {}",
        options.join(", ")
    ))
}

/// Python's `json.dumps(value, indent=indent, sort_keys=True)` with its
/// default `ensure_ascii`: `indent` of `None` is the one-line form with
/// `", "` and `": "` separators.
fn python_json(value: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    write_json(value, indent, 0, &mut out);
    out
}

fn write_json_string(text: &str, out: &mut String) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(ch),
            _ => {
                let mut units = [0_u16; 2];
                for unit in ch.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

fn write_json(value: &Value, indent: Option<usize>, level: usize, out: &mut String) {
    let newline = |out: &mut String, depth: usize| {
        if let Some(width) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(width * depth));
        }
    };
    let separator = if indent.is_some() { "," } else { ", " };
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => match number.as_f64() {
            Some(float) if number.is_f64() => out.push_str(&py_float_repr(float)),
            _ => out.push_str(&number.to_string()),
        },
        Value::String(text) => write_json_string(text, out),
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(separator);
                }
                newline(out, level + 1);
                write_json(item, indent, level + 1, out);
            }
            newline(out, level);
            out.push(']');
        }
        Value::Object(map) if map.is_empty() => out.push_str("{}"),
        Value::Object(map) => {
            out.push('{');
            let sorted: std::collections::BTreeMap<&String, &Value> = map.iter().collect();
            for (index, (key, item)) in sorted.into_iter().enumerate() {
                if index > 0 {
                    out.push_str(separator);
                }
                newline(out, level + 1);
                write_json_string(key, out);
                out.push_str(": ");
                write_json(item, indent, level + 1, out);
            }
            newline(out, level);
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn coerce(key: &str, raw: &str) -> std::result::Result<TomlValue, String> {
        coerce_set_value(key, raw)
    }

    fn text(value: &str) -> TomlValue {
        TomlValue::Str(value.to_owned())
    }

    #[test]
    fn python_json_matches_dumps() {
        let value =
            json!({"b": [1, 2.5, "é😀\n"], "a": {}, "c": [], "d": null, "e": true, "f": 1e-5});
        assert_eq!(
            python_json(&value, Some(2)),
            "{\n  \"a\": {},\n  \"b\": [\n    1,\n    2.5,\n    \"\\u00e9\\ud83d\\ude00\\n\"\n  ],\n  \"c\": [],\n  \"d\": null,\n  \"e\": true,\n  \"f\": 1e-05\n}"
        );
        assert_eq!(python_json(&json!(["a", "b"]), None), "[\"a\", \"b\"]");
        assert_eq!(python_json(&json!("x\u{7f}"), None), "\"x\\u007f\"");
        assert_eq!(python_json(&json!(100.0), None), "100.0");
        assert_eq!(python_json(&json!([]), None), "[]");
    }

    #[test]
    fn strings_keys_are_free_text() {
        assert_eq!(coerce("model", "org/Model"), Ok(text("org/Model")));
        assert_eq!(coerce("api_key_file", ""), Ok(text("")));
    }

    #[test]
    fn model_dirs_must_be_a_json_array_of_paths() {
        assert_eq!(
            coerce("model_dirs", "[\"/x\", \" /y \"]"),
            Ok(TomlValue::StrList(vec!["/x".to_owned(), "/y".to_owned()]))
        );
        assert_eq!(coerce("model_dirs", "[]"), Ok(TomlValue::StrList(vec![])));
        for bad in [
            "/x",
            "{\"a\": 1}",
            "[1]",
            "[\"\"]",
            "[\"  \"]",
            "[\"/x\"] tail",
            "\"/x\"",
        ] {
            assert_eq!(
                coerce("model_dirs", bad),
                Err(MODEL_DIRS_MESSAGE.to_owned()),
                "{bad}"
            );
        }
    }

    #[test]
    fn profile_names_resolve_and_auto_stays_auto() {
        assert_eq!(coerce("profile", "Turbo"), Ok(text("turbo")));
        assert_eq!(coerce("profile", "safe"), Ok(text("stable")));
        assert_eq!(coerce("profile", "AUTO"), Ok(text("auto")));
        assert_eq!(coerce("profile", ""), Ok(text("sustained")));
        assert_eq!(
            coerce("profile", "warp"),
            Err("unknown MTPLX profile 'warp'; expected one of: stable, performance-cold, sustained, turbo, exact, max-diagnostic".to_owned())
        );
    }

    #[test]
    fn enumerated_keys_name_their_choices() {
        assert_eq!(coerce("thermal_control", "none"), Ok(text("none")));
        assert_eq!(
            coerce("thermal_control", "hot"),
            Err("thermal_control must be auto or none".to_owned())
        );
        assert_eq!(coerce("scheduler_mode", "mtp_batch"), Ok(text("mtp_batch")));
        assert_eq!(
            coerce("scheduler_mode", "fast"),
            Err("scheduler_mode must be one of: serial, cooperative, ar_batch, mtp_batch, mtp_cohort_experimental, hyper".to_owned())
        );
        assert_eq!(
            coerce("batching_preset", "x"),
            Err("batching_preset must be solo, latency, agent, or throughput".to_owned())
        );
        assert_eq!(
            coerce("ssd_session_cache", "maybe"),
            Err("ssd_session_cache must be off, on, or write-only".to_owned())
        );
        assert_eq!(
            coerce("ram_session_cache_policy", "huge"),
            Err("ram_session_cache_policy must be target-default, minimal, or bounded".to_owned())
        );
        assert_eq!(
            coerce("reasoning", "maybe"),
            Err("reasoning must be auto, on, or off".to_owned())
        );
        assert_eq!(
            coerce("precision", "fine"),
            Err("precision must be quality, balanced, or speed".to_owned())
        );
        assert_eq!(coerce("reasoning_effort", "xhigh"), Ok(text("xhigh")));
        assert_eq!(
            coerce("reasoning_effort", "max"),
            Err("reasoning_effort must be auto, low, medium, high, xhigh".to_owned())
        );
        // The match is exact: no case folding for these keys.
        assert!(coerce("reasoning", "ON").is_err());
    }

    #[test]
    fn paged_kv_is_normalized() {
        assert_eq!(coerce("paged_kv_quantization", "8bit"), Ok(text("q8")));
        assert_eq!(
            coerce("paged_kv_quantization", "q3"),
            Err(
                "unsupported paged KV quantization mode 'q3'; expected one of: off, q8, q4"
                    .to_owned()
            )
        );
    }

    #[test]
    fn whole_numbers_have_a_floor() {
        assert_eq!(coerce("max_active_requests", "8"), Ok(TomlValue::Int(8)));
        assert_eq!(coerce("context_window", "1_000"), Ok(TomlValue::Int(1000)));
        assert_eq!(coerce("top_k", "0"), Err("top_k must be >= 1".to_owned()));
        assert_eq!(coerce("retrieval_max_tokens", "0"), Ok(TomlValue::Int(0)));
        assert_eq!(
            coerce("retrieval_max_tokens", "-5"),
            Err("retrieval_max_tokens must be >= 0".to_owned())
        );
        assert_eq!(
            coerce("context_window", "64k"),
            Err("context_window must be a whole number, got '64k'".to_owned())
        );
        assert_eq!(
            coerce("context_window", "1.5"),
            Err("context_window must be a whole number, got '1.5'".to_owned())
        );
    }

    #[test]
    fn floats_are_finite_and_the_timeout_is_not_negative() {
        assert_eq!(coerce("temperature", "0.25"), Ok(TomlValue::Float(0.25)));
        assert_eq!(coerce("batch_wait_ms", "100"), Ok(TomlValue::Float(100.0)));
        assert_eq!(
            coerce("top_p", "warm"),
            Err("top_p must be a number, got 'warm'".to_owned())
        );
        assert_eq!(
            coerce("temperature", "nan"),
            Err("temperature must be a finite number".to_owned())
        );
        assert_eq!(
            coerce("temperature", "-inf"),
            Err("temperature must be a finite number".to_owned())
        );
        assert_eq!(coerce("temperature", "-1"), Ok(TomlValue::Float(-1.0)));
        assert_eq!(
            coerce("retrieval_idle_timeout", "-1"),
            Err("retrieval_idle_timeout must be >= 0".to_owned())
        );
        assert_eq!(
            coerce("retrieval_idle_timeout", "-0.0"),
            Ok(TomlValue::Float(-0.0))
        );
    }

    #[test]
    fn bools_take_python_spellings() {
        for yes in ["1", "true", "YES", " On "] {
            assert_eq!(
                coerce("allow_swap", yes),
                Ok(TomlValue::Bool(true)),
                "{yes}"
            );
        }
        for no in ["0", "False", "no", "OFF"] {
            assert_eq!(
                coerce("retrieval_trust_remote_code", no),
                Ok(TomlValue::Bool(false)),
                "{no}"
            );
        }
        assert_eq!(
            coerce("experimental_mtp_cohorts", "maybe"),
            Err("experimental_mtp_cohorts must be true or false".to_owned())
        );
    }

    fn terminal(bundle_id: &str, name: &str) -> TerminalApp {
        TerminalApp {
            bundle_id: bundle_id.to_owned(),
            name: name.to_owned(),
        }
    }

    #[test]
    fn client_choices_take_terminal_and_the_clients_apps_without_scanning() {
        let never = || -> Vec<TerminalApp> { unreachable!("no scan for terminal or an app") };
        let pi = client_id("pi_opens_in").expect("pi");
        let codex = client_id("codex_opens_in").expect("codex");
        let opencode = client_id("opencode_opens_in").expect("opencode");
        assert_eq!(
            validate_choice_with(pi, " terminal ", never),
            Ok("terminal".to_owned())
        );
        assert_eq!(
            validate_choice_with(codex, "mtplx-app", never),
            Ok("mtplx-app".to_owned())
        );
        assert_eq!(
            validate_choice_with(opencode, "app", never),
            Ok("app".to_owned())
        );
    }

    #[test]
    fn client_choices_match_installed_terminals_by_name_or_bundle_id() {
        let found = || {
            vec![
                terminal("com.apple.Terminal", "Terminal"),
                terminal("com.mitchellh.ghostty", "Ghostty"),
            ]
        };
        let pi = client_id("pi_opens_in").expect("pi");
        assert_eq!(
            validate_choice_with(pi, "ghostty", found),
            Ok("Ghostty".to_owned())
        );
        assert_eq!(
            validate_choice_with(pi, "COM.MITCHELLH.GHOSTTY", found),
            Ok("Ghostty".to_owned())
        );
        assert_eq!(
            validate_choice_with(pi, "kitty", found),
            Err("pi_opens_in must be one of: Terminal, Ghostty".to_owned())
        );
        let opencode = client_id("opencode_opens_in").expect("opencode");
        assert_eq!(
            validate_choice_with(opencode, "kitty", found),
            Err("opencode_opens_in must be one of: app, Terminal, Ghostty".to_owned())
        );
        assert_eq!(
            validate_choice_with(pi, "kitty", Vec::new),
            Err("pi_opens_in must be one of: terminal".to_owned())
        );
    }

    #[test]
    fn terminals_are_recognised_from_their_info_plist() {
        let bundle = Path::new("/Applications/Ghost.app");
        let shell = json!({
            "CFBundleIdentifier": "com.example.ghost",
            "CFBundleName": "Ghost",
            "CFBundleDocumentTypes": [
                {"CFBundleTypeRole": "Editor", "LSItemContentTypes": ["public.text"]},
                {"CFBundleTypeRole": "Shell", "LSItemContentTypes": ["public.unix-executable"]}
            ]
        });
        assert_eq!(
            terminal_from_info(&shell, bundle),
            Some(terminal("com.example.ghost", "Ghost"))
        );
        let mut named = shell.clone();
        named["CFBundleDisplayName"] = json!("Ghost Display");
        assert_eq!(
            terminal_from_info(&named, bundle),
            Some(terminal("com.example.ghost", "Ghost Display"))
        );
        let mut unnamed = shell.clone();
        unnamed
            .as_object_mut()
            .expect("object")
            .remove("CFBundleName");
        assert_eq!(
            terminal_from_info(&unnamed, bundle),
            Some(terminal("com.example.ghost", "Ghost"))
        );
        let editor = json!({
            "CFBundleIdentifier": "com.example.edit",
            "CFBundleDocumentTypes": [{"CFBundleTypeRole": "Editor", "LSItemContentTypes": ["com.apple.terminal.shell-script"]}]
        });
        assert_eq!(terminal_from_info(&editor, bundle), None);
        assert_eq!(
            terminal_from_info(&json!({"CFBundleDocumentTypes": []}), bundle),
            None
        );
        assert_eq!(
            terminal_from_info(&json!({"CFBundleIdentifier": "x"}), bundle),
            None
        );
    }

    #[test]
    fn terminals_sort_with_terminal_first_and_one_per_bundle_id() {
        let sorted = sorted_terminals(vec![
            terminal("com.z", "zed"),
            terminal("com.apple.Terminal", "Terminal"),
            terminal("com.a", "Alpha"),
            terminal("com.a", "Alpha Again"),
        ]);
        let names: Vec<&str> = sorted
            .iter()
            .map(|terminal| terminal.name.as_str())
            .collect();
        assert_eq!(names, ["Terminal", "Alpha", "zed"]);
    }

    #[test]
    fn only_y_and_yes_confirm_a_reset() {
        for yes in ["y", "Y\n", " yes ", "YES"] {
            assert!(accepts(yes), "{yes:?}");
        }
        for no in ["", "n", "no", "yep", "\n"] {
            assert!(!accepts(no), "{no:?}");
        }
    }
}
