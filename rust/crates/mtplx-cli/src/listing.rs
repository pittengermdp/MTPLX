//! `mtplx-rs list` and `mtplx-rs models`: the cached-model library from the
//! command line, as `mtplx list` and `mtplx models` print it.
//!
//! ```text
//! mtplx-rs list [-a] [--json]              every cached pack, custom order and
//! mtplx-rs models [list] [-a] [--json]     hidden models applied
//! mtplx-rs models hide MODEL               hide one from the list and the app
//! mtplx-rs models unhide MODEL             show it again
//! mtplx-rs models reorder MODEL...         show these first, in this order
//! mtplx-rs models reorder --reset          back to the default order
//! mtplx-rs models delete|rm MODEL          delete one cached pack (see `remove`)
//! mtplx-rs models --check [--json]         cached packs against their
//!                                          published revisions (network)
//! mtplx-rs models --update [REPO...]       update installed packs (staged,
//!   [--installed-path DIR]                 verified, swapped in whole)
//!   [--repair-file REL_PATH]...            downloading these files again
//!   [--json | --progress-json]
//! mtplx-rs models --install-drafter REPO_OR_DIR [--dry-run]
//!   [--json | --progress-json]             the optional drafter only
//! ```
//!
//! Hidden models and the order live in the app's `settings.json`
//! (`MTPLX_APP_SETTINGS_PATH`), shared with the macOS app. Output, exit
//! codes and JSON match Python's (`mtplx/commands/public.py`).

use std::ffi::OsString;
use std::io;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use crate::models::repair::Refusal;
use crate::remove::{self, RemoveArgs};
use anyhow::Result;
use mtplx_api::pyjson::{ascii_escaped, sorted};
use mtplx_api::request::py_repr;
use mtplx_models::app_settings::{
    app_settings_path, read_hidden_models, read_model_order, write_hidden_models, write_model_order,
};
use mtplx_models::library::{
    CachedModel, ModelIdentity, SelectorError, arrange_models_with_settings, folders_report,
    list_cached_models, model_library_roots, resolve_model_selector,
};
use serde_json::{Map, Value, json};

mod check;
mod install_drafter;
mod update;

#[derive(clap::Args)]
pub struct ListArgs {
    /// The download folder; defaults to `MTPLX_MODEL_DIR`, else
    /// `~/.mtplx/models`. Given, the Hugging Face cache is not searched.
    #[arg(long, alias = "cache-dir")]
    model_dir: Option<OsString>,
    /// Another folder to search for packs, read only (repeatable).
    #[arg(long = "model-search-dir", value_name = "DIR")]
    model_search_dir: Vec<OsString>,
    /// Include hidden models in the listing.
    #[arg(short = 'a', long)]
    all: bool,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
pub struct ModelsArgs {
    #[command(subcommand)]
    action: Option<ModelsAction>,
    #[command(flatten)]
    list: ListArgs,
    /// Compare cached packs against published revisions (network).
    #[arg(long)]
    check: bool,
    /// Update installed packs to their published revision: every pack in
    /// the download root that needs it, or these REPOs.
    #[arg(long, num_args = 0.., value_name = "REPO")]
    update: Option<Vec<String>>,
    /// Install only the optional S-Mode drafter into a cached pack (a repo
    /// id or a local model folder), without re-downloading the trunk.
    #[arg(long, value_name = "REPO_OR_DIR")]
    install_drafter: Option<String>,
    /// With --install-drafter: preview the install plan without
    /// downloading.
    #[arg(long)]
    dry_run: bool,
    /// With --update or --install-drafter: emit pull-style JSON progress
    /// events (one per line).
    #[arg(long)]
    progress_json: bool,
    /// With one --update REPO: update this exact installed pack folder.
    #[arg(long, value_name = "DIR")]
    installed_path: Option<PathBuf>,
    /// With one --update REPO: force a fresh re-download and atomic
    /// replacement of a pack-relative file even when revisions match
    /// (repeatable).
    #[arg(long = "repair-file", value_name = "REL_PATH")]
    repair_files: Vec<String>,
    /// The Hub `--check`, `--update` and `--install-drafter` ask:
    /// `HF_ENDPOINT`, else the public Hub (as Python's Hub client).
    #[arg(long, env = "HF_ENDPOINT", default_value = "https://huggingface.co")]
    endpoint: String,
}

/// What `--update` and `--install-drafter` read beyond the folders.
#[derive(Clone, Copy)]
struct ActionFlags<'a> {
    /// The Hub's base URL, without a trailing `/`.
    endpoint: &'a str,
    progress_json: bool,
    dry_run: bool,
    installed_path: Option<&'a Path>,
    /// The files `--update` downloads again.
    repair_files: &'a [String],
}

#[derive(clap::Subcommand)]
enum ModelsAction {
    /// List the cached models (custom order and hidden models applied).
    List(ModelsListArgs),
    /// Hide a model from the default list and the app's model menu.
    Hide(SelectorArgs),
    /// Show a hidden model again.
    Unhide(SelectorArgs),
    /// Show these models first, in this order (or `--reset` the order).
    Reorder(ReorderArgs),
    /// Delete one cached model pack from the primary model root.
    #[command(alias = "rm")]
    Delete(RemoveArgs),
}

/// The folder and output flags every `models` subcommand takes; given
/// there, they override the ones before the subcommand.
#[derive(clap::Args)]
struct SharedArgs {
    /// The download folder (overrides `models --model-dir`).
    #[arg(long, alias = "cache-dir")]
    model_dir: Option<OsString>,
    /// Another folder to search for packs, read only (repeatable; replaces
    /// the ones given before the subcommand).
    #[arg(long = "model-search-dir", value_name = "DIR")]
    model_search_dir: Vec<OsString>,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
}

#[derive(clap::Args)]
struct ModelsListArgs {
    /// Include hidden models in the listing.
    #[arg(short = 'a', long)]
    all: bool,
    #[command(flatten)]
    shared: SharedArgs,
}

#[derive(clap::Args)]
struct SelectorArgs {
    /// A model id, Hugging Face repo id, slug or cached folder name.
    model: String,
    #[command(flatten)]
    shared: SharedArgs,
}

#[derive(clap::Args)]
struct ReorderArgs {
    /// Model ids, slugs or cached folder names, shown first in this order.
    #[arg(value_name = "MODEL")]
    models: Vec<String>,
    /// Clear the custom order.
    #[arg(long)]
    reset: bool,
    #[command(flatten)]
    shared: SharedArgs,
}

/// The flags in effect once a subcommand's override the top-level ones.
struct Options {
    cache_dir: Option<PathBuf>,
    search_dirs: Vec<PathBuf>,
    all: bool,
    json: bool,
}

impl Options {
    fn new(top: &ListArgs, shared: Option<&SharedArgs>, all: bool) -> Self {
        let cache_dir = shared
            .and_then(|shared| shared.model_dir.as_ref())
            .or(top.model_dir.as_ref())
            .map(PathBuf::from);
        let search_dirs = match shared {
            Some(shared) if !shared.model_search_dir.is_empty() => &shared.model_search_dir,
            _ => &top.model_search_dir,
        };
        Self {
            cache_dir,
            search_dirs: search_dirs.iter().map(PathBuf::from).collect(),
            all: top.all || all,
            json: top.json || shared.is_some_and(|shared| shared.json),
        }
    }

    /// The rows Python's `_load_cached_model_rows` gives.
    fn rows(&self) -> Vec<Map<String, Value>> {
        list_cached_models(self.cache_dir.as_deref(), &self.search_dirs)
            .iter()
            .map(CachedModel::to_dict)
            .collect()
    }
}

/// `mtplx-rs list`: every cached pack, as `mtplx list` prints it.
///
/// # Errors
///
/// Writing to stdout failed (a closed pipe).
pub fn list_run(args: &ListArgs) -> Result<ExitCode> {
    let code = list(&Options::new(args, None, false))?;
    Ok(code)
}

/// `mtplx-rs models`: list (the default), hide, unhide or reorder.
///
/// # Errors
///
/// Writing to stdout failed. A model that cannot be found or settings that
/// cannot be written are printed and set the exit code instead.
pub fn models_run(args: &ModelsArgs) -> Result<ExitCode> {
    let top = &args.list;
    // Python's `cmd_list_public` takes the subcommands that act first, then
    // `--install-drafter`, `--update` (which `--repair-file` needs) and
    // `--check`, in that order: only a listing (no subcommand, or `list`)
    // becomes one of them.
    let listing = match &args.action {
        None => Some(Options::new(top, None, false)),
        Some(ModelsAction::List(sub)) => Some(Options::new(top, Some(&sub.shared), false)),
        Some(_) => None,
    };
    if let Some(options) = listing {
        let flags = ActionFlags {
            endpoint: args.endpoint.trim_end_matches('/'),
            progress_json: args.progress_json,
            dry_run: args.dry_run,
            installed_path: args.installed_path.as_deref(),
            repair_files: &args.repair_files,
        };
        if let Some(target) = &args.install_drafter {
            return install_drafter::run(&options, target, &flags);
        }
        if let Some(targets) = &args.update {
            return update::run(&options, targets, &flags);
        }
        if !args.repair_files.is_empty() {
            let refusal = Refusal {
                message: "--repair-file requires --update REPO",
                event_detail: false,
            };
            return Ok(refusal.report(options.json, args.progress_json));
        }
        if args.check {
            return check::run(&options, &args.endpoint);
        }
    }
    let code = match &args.action {
        None => list(&Options::new(top, None, false)),
        Some(ModelsAction::List(sub)) => list(&Options::new(top, Some(&sub.shared), sub.all)),
        Some(ModelsAction::Hide(sub)) => {
            hide(&Options::new(top, Some(&sub.shared), false), &sub.model)
        }
        Some(ModelsAction::Unhide(sub)) => {
            unhide(&Options::new(top, Some(&sub.shared), false), &sub.model)
        }
        Some(ModelsAction::Reorder(sub)) => reorder(
            &Options::new(top, Some(&sub.shared), false),
            &sub.models,
            sub.reset,
        ),
        Some(ModelsAction::Delete(sub)) => {
            let options = Options::new(top, None, false);
            let merged = sub.merged_over(options.cache_dir, options.search_dirs, options.json);
            return remove::delete_cached_model(&merged, "mtplx models delete");
        }
    }?;
    Ok(code)
}

/// `println!` that returns a failed write (a closed pipe) instead of
/// panicking.
macro_rules! say {
    ($($arg:tt)*) => {
        writeln!(std::io::stdout().lock(), $($arg)*)
    };
}
pub(crate) use say;

/// `_print`: `json.dumps(value, indent=2, sort_keys=True)` on stdout.
pub(crate) fn print_json(value: &Value) -> io::Result<()> {
    let text = serde_json::to_string_pretty(&sorted(value)).unwrap_or_default();
    say!("{}", ascii_escaped(&text))
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn is_hidden(row: &Map<String, Value>) -> bool {
    row.get("hidden") == Some(&Value::Bool(true))
}

fn text_of(row: &Map<String, Value>, key: &str) -> String {
    match row.get(key) {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) | None => "None".to_owned(),
        Some(other) => other.to_string(),
    }
}

/// `cmd_list_public` without an action: the rows in the settings' order,
/// hidden ones left out unless `--all`.
fn list(options: &Options) -> io::Result<ExitCode> {
    let cache_dir = options.cache_dir.as_deref();
    let roots = model_library_roots(cache_dir, &options.search_dirs);
    let rows = options.rows();
    let folders = folders_report(cache_dir, &options.search_dirs);
    let hidden_models = read_hidden_models();
    let model_order = read_model_order();
    let arranged = arrange_models_with_settings(rows, &hidden_models, &model_order);
    let hidden_count = arranged.iter().filter(|row| is_hidden(row)).count();
    let displayed: Vec<Map<String, Value>> = if options.all {
        arranged
    } else {
        arranged.into_iter().filter(|row| !is_hidden(row)).collect()
    };
    let cache_text = roots
        .first()
        .map(|root| path_text(root))
        .unwrap_or_default();
    if options.json {
        print_json(&json!({
            "cache_dir": cache_text,
            "model_roots": roots.iter().map(|root| path_text(root)).collect::<Vec<_>>(),
            "model_folders": folders,
            "models": displayed,
            "hidden_count": hidden_count,
            "hidden_models": hidden_models,
            "model_order": model_order,
            "showing_all": options.all,
        }))?;
        return Ok(ExitCode::SUCCESS);
    }
    say!("MTPLX models")?;
    say!("cache: {cache_text}")?;
    for folder in &folders {
        if folder.get("available") != Some(&Value::Bool(true)) {
            say!("{}", folder_line(folder).trim())?;
        }
    }
    if displayed.is_empty() {
        if hidden_count > 0 && !options.all {
            say!("no visible cached models")?;
        } else {
            say!("no cached models")?;
        }
    }
    for row in &displayed {
        print_row(row)?;
    }
    if hidden_count > 0 && !options.all {
        say!("{hidden_count} hidden \u{2014} pass --all to show")?;
    }
    Ok(ExitCode::SUCCESS)
}

/// One listed row: `- repo  (id)  size  contract=…  [hidden]` and its path.
fn print_row(row: &Map<String, Value>) -> io::Result<()> {
    let repo_id = text_of(row, "repo_id");
    let id = row.get("id").and_then(Value::as_str).unwrap_or("");
    let id_suffix = if !id.is_empty() && id != repo_id {
        format!("  ({id})")
    } else {
        String::new()
    };
    let contract = row.get("has_runtime_contract") == Some(&Value::Bool(true));
    let hidden_tag = if is_hidden(row) { "  [hidden]" } else { "" };
    say!(
        "- {repo_id}{id_suffix}  {}  contract={contract}{hidden_tag}",
        format_bytes(row.get("size_bytes"))
    )?;
    say!("  {}", text_of(row, "path"))
}

/// `_format_bytes`: whole bytes below 1000, else KB, MB, GB or TB (powers
/// of 1000) with one decimal.
pub(crate) fn format_bytes(size_bytes: Option<&Value>) -> String {
    let Some(number) = size_bytes.filter(|value| value.is_number()) else {
        return "unknown size".to_owned();
    };
    let mut size: f64 = number.to_string().parse().unwrap_or(0.0);
    for unit in ["B", "KB", "MB", "GB", "TB"] {
        if size.abs() < 1000.0 || unit == "TB" {
            if unit == "B" {
                return format!("{} B", size.trunc());
            }
            return format!("{size:.1} {unit}");
        }
        size /= 1000.0;
    }
    format!("{size:.1} TB")
}

/// `_folder_line`: a folder's role, its path (`~` for the home folder) and
/// its state.
fn folder_line(row: &Value) -> String {
    let role_key = row.get("role").and_then(Value::as_str).unwrap_or("");
    let role = match role_key {
        "downloads" => "downloads",
        "huggingface_cache" => "hf cache ",
        _ => "search   ",
    };
    let state = if row.get("available") == Some(&Value::Bool(true)) {
        let packs = row.get("packs").and_then(Value::as_u64).unwrap_or(0);
        let mut state = format!("{packs} pack{}", if packs == 1 { "" } else { "s" });
        if role_key == "huggingface_cache" {
            state.push_str(", read-only");
        }
        state
    } else {
        let reason = row.get("reason").and_then(Value::as_str).unwrap_or("None");
        let mut state = match reason {
            "not_connected" => "not connected",
            "not_a_folder" => "not a folder",
            other => other,
        }
        .to_owned();
        if reason == "not_connected" {
            state.push_str("; its packs show again when the drive is plugged in");
        }
        state
    };
    let path = row.get("path").and_then(Value::as_str).unwrap_or("None");
    format!("  {role}  {}  ({state})", pretty_path(path))
}

/// `pretty_path`: a path under `$HOME` with the home folder as `~`; other
/// text unchanged.
fn pretty_path(text: &str) -> String {
    if !["/", "~", "./", "../"]
        .iter()
        .any(|prefix| text.starts_with(prefix))
    {
        return text.to_owned();
    }
    let Some(home) = std::env::var_os("HOME").map(PathBuf::from) else {
        return text.to_owned();
    };
    let path = match Path::new(text).strip_prefix("~") {
        Ok(rest) => home.join(rest),
        Err(_) => PathBuf::from(text),
    };
    match path.strip_prefix(&home) {
        Ok(rest) if rest.as_os_str().is_empty() => "~".to_owned(),
        Ok(rest) => format!("~/{}", rest.display()),
        Err(_) => text.to_owned(),
    }
}

/// `shlex.quote`.
fn shell_quote(text: &str) -> String {
    if text.is_empty() {
        return "''".to_owned();
    }
    let safe = text
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c));
    if safe {
        text.to_owned()
    } else {
        format!("'{}'", text.replace('\'', "'\"'\"'"))
    }
}

/// The error object `_resolve_model_selector` returns.
pub(crate) fn selector_error_payload(error: &SelectorError) -> Map<String, Value> {
    let (code, model, detail, suggestions) = match error {
        SelectorError::Empty { model } => (
            "invalid_model",
            model.clone(),
            "model identifier must not be empty".to_owned(),
            Vec::new(),
        ),
        SelectorError::Ambiguous { model, candidates } => (
            "ambiguous_model",
            model.clone(),
            format!(
                "model selector {} matches multiple models: {}",
                py_repr(model),
                candidates.join(", ")
            ),
            candidates.clone(),
        ),
        SelectorError::NotFound {
            model,
            suggestions,
            close,
        } => {
            let mut detail = format!("model not found: {}", py_repr(model));
            match suggestions.first() {
                Some(first) if *close => {
                    detail = format!("{detail}; did you mean {}?", py_repr(first));
                }
                Some(_) => detail = format!("{detail}; available: {}", suggestions.join(", ")),
                None => {}
            }
            (
                "model_not_found",
                model.clone(),
                detail,
                suggestions.clone(),
            )
        }
    };
    let mut payload = Map::new();
    payload.insert("error".into(), Value::from(code));
    payload.insert("model".into(), Value::from(model));
    payload.insert("detail".into(), Value::from(detail));
    payload.insert("suggestions".into(), Value::from(suggestions));
    payload
}

/// A selector named no single model: the error (with `action`) as JSON on
/// stdout, else its detail on stderr; exit 1.
fn selector_failed(action: &str, error: &SelectorError, as_json: bool) -> io::Result<ExitCode> {
    let mut payload = selector_error_payload(error);
    if as_json {
        payload.insert("action".into(), Value::from(action));
        print_json(&Value::Object(payload))?;
    } else {
        let detail = payload.get("detail").and_then(Value::as_str).unwrap_or("");
        eprintln!("mtplx models {action}: {detail}");
    }
    Ok(ExitCode::from(1))
}

/// `settings.json` could not be written: `settings_write_failed`; exit 1.
fn write_failed(
    action: &str,
    error: &io::Error,
    model: Option<&str>,
    as_json: bool,
) -> io::Result<ExitCode> {
    if as_json {
        let mut payload = json!({
            "action": action,
            "error": "settings_write_failed",
            "detail": error.to_string(),
        });
        if let (Some(model), Value::Object(map)) = (model, &mut payload) {
            map.insert("model".into(), Value::from(model));
        }
        print_json(&payload)?;
    } else {
        eprintln!("mtplx models {action}: {error}");
    }
    Ok(ExitCode::from(1))
}

fn settings_path_text() -> String {
    path_text(&app_settings_path())
}

/// `_cmd_models_hide`: add the model's id to `hidden_models` unless a token
/// there already names it.
fn hide(options: &Options, model: &str) -> io::Result<ExitCode> {
    let rows = options.rows();
    let identity: ModelIdentity = match resolve_model_selector(model, &rows, true, &[]) {
        Ok(identity) => identity,
        Err(error) => return selector_failed("hide", &error, options.json),
    };
    let current = read_hidden_models();
    let already_hidden = current.iter().any(|token| identity.matches_token(token));
    let updated = if already_hidden {
        current
    } else {
        let mut ids = current;
        ids.push(identity.id.clone());
        match write_hidden_models(&ids) {
            Ok(updated) => updated,
            Err(error) => return write_failed("hide", &error, Some(&identity.id), options.json),
        }
    };
    if options.json {
        print_json(&json!({
            "action": "hide",
            "id": identity.id,
            "name": identity.name,
            "hidden": true,
            "already_hidden": already_hidden,
            "installed": identity.installed,
            "hidden_models": updated,
            "settings_path": settings_path_text(),
        }))?;
    } else if already_hidden {
        say!("Already hidden: {}", identity.id)?;
    } else {
        say!(
            "Hidden {} ({}). Run `mtplx models unhide {}` to show it again.",
            identity.id,
            identity.name,
            shell_quote(&identity.id)
        )?;
    }
    Ok(ExitCode::SUCCESS)
}

/// `_cmd_models_unhide`: drop every `hidden_models` token that names the
/// model (a stale token names itself).
fn unhide(options: &Options, model: &str) -> io::Result<ExitCode> {
    let rows = options.rows();
    let current = read_hidden_models();
    let identity = match resolve_model_selector(model, &rows, true, &current) {
        Ok(identity) => identity,
        Err(error) => return selector_failed("unhide", &error, options.json),
    };
    let remaining: Vec<String> = current
        .iter()
        .filter(|token| !identity.matches_token(token))
        .cloned()
        .collect();
    let was_hidden = remaining.len() != current.len();
    let updated = if was_hidden {
        match write_hidden_models(&remaining) {
            Ok(updated) => updated,
            Err(error) => return write_failed("unhide", &error, Some(&identity.id), options.json),
        }
    } else {
        current
    };
    if options.json {
        print_json(&json!({
            "action": "unhide",
            "id": identity.id,
            "name": identity.name,
            "hidden": false,
            "was_hidden": was_hidden,
            "hidden_models": updated,
            "settings_path": settings_path_text(),
        }))?;
    } else if was_hidden {
        say!("Unhid {}.", identity.id)?;
    } else {
        say!("Not hidden: {}", identity.id)?;
    }
    Ok(ExitCode::SUCCESS)
}

/// `_cmd_models_reorder`: write the models' ids as `model_order`, or clear
/// it with `--reset`.
fn reorder(options: &Options, refs: &[String], reset: bool) -> io::Result<ExitCode> {
    let invalid = match (reset, refs.is_empty()) {
        (true, false) => Some("--reset cannot be combined with model names"),
        (false, true) => Some("pass one or more model ids, or --reset to clear custom order"),
        _ => None,
    };
    if let Some(message) = invalid {
        if options.json {
            print_json(
                &json!({"action": "reorder", "error": "invalid_arguments", "detail": message}),
            )?;
        } else {
            eprintln!("mtplx models reorder: {message}");
        }
        return Ok(ExitCode::from(2));
    }
    let mut ordered: Vec<String> = Vec::new();
    if !reset {
        let rows = options.rows();
        for reference in refs {
            match resolve_model_selector(reference, &rows, true, &[]) {
                Ok(identity) if !ordered.contains(&identity.id) => ordered.push(identity.id),
                Ok(_) => {}
                Err(error) => return selector_failed("reorder", &error, options.json),
            }
        }
    }
    let written = match write_model_order(&ordered) {
        Ok(written) => written,
        Err(error) => return write_failed("reorder", &error, None, options.json),
    };
    if options.json {
        print_json(&json!({
            "action": "reorder",
            "reset": reset,
            "model_order": written,
            "settings_path": settings_path_text(),
        }))?;
    } else if reset {
        say!("Cleared custom model order.")?;
    } else {
        say!("Updated model order:")?;
        for (index, model_id) in written.iter().enumerate() {
            say!("  {}. {model_id}", index + 1)?;
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{folder_line, format_bytes, shell_quote};

    #[test]
    fn bytes_format_as_python_does() {
        assert_eq!(format_bytes(Some(&json!(0))), "0 B");
        assert_eq!(format_bytes(Some(&json!(999))), "999 B");
        assert_eq!(format_bytes(Some(&json!(1000))), "1.0 KB");
        assert_eq!(format_bytes(Some(&json!(1_250_000))), "1.2 MB");
        assert_eq!(format_bytes(Some(&json!(19_123_456_789_u64))), "19.1 GB");
        assert_eq!(
            format_bytes(Some(&json!(5_000_000_000_000_000_u64))),
            "5000.0 TB"
        );
        assert_eq!(format_bytes(None), "unknown size");
    }

    #[test]
    fn shell_quoting_matches_shlex() {
        assert_eq!(shell_quote("Owner/Complete"), "Owner/Complete");
        assert_eq!(shell_quote(""), "''");
        assert_eq!(shell_quote("a b"), "'a b'");
        assert_eq!(shell_quote("it's"), "'it'\"'\"'s'");
    }

    #[test]
    fn folder_lines_name_the_role_and_state() {
        let row =
            json!({"role": "search", "available": false, "reason": "missing", "path": "/nowhere"});
        assert_eq!(folder_line(&row), "  search     /nowhere  (missing)");
        let row = json!({"role": "downloads", "available": false, "reason": "not_connected", "path": "/Volumes/X/m"});
        assert_eq!(
            folder_line(&row),
            "  downloads  /Volumes/X/m  (not connected; its packs show again when the drive is plugged in)"
        );
    }
}
