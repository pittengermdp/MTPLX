//! `mtplx-rs models --check`: Python's `_cmd_models_check`
//! (`mtplx/commands/public.py`) — every cached pack against its published
//! revision, from the models manifest (`MTPLX_MODELS_MANIFEST_URL`) and,
//! for packs it does not name, the Hub (`--endpoint`, else `HF_ENDPOINT`).
//! Text or `--json`, always exit 0: a network failure is "no update
//! information", not an error.

use std::io;
use std::io::Write as _;
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use mtplx_models::library::model_library_roots;
use mtplx_models::pull::env_token;
use mtplx_models::updates::{
    CheckOptions, ModelUpdateStatus, PYTHON_ENGINE_VERSION, STATE_ENGINE_UPDATE_REQUIRED,
    STATE_REPAIR_NEEDED, STATE_UPDATE_AVAILABLE, check_model_updates, fetch_models_manifest,
};
use serde_json::{Value, json};

use super::{Options, format_bytes, path_text, print_json, say};

/// The first `count` characters of `text` (Python's `text[:count]`).
fn head(text: &str, count: usize) -> String {
    text.chars().take(count).collect()
}

/// Run the check with the folders `options` name, asking `endpoint`.
///
/// # Errors
///
/// The async runtime would not start, or stdout could not be written.
pub(super) fn run(options: &Options, endpoint: &str) -> Result<ExitCode> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?;
    let token = env_token();
    let check = CheckOptions {
        cache_dir: options.cache_dir.as_deref(),
        search_dirs: &options.search_dirs,
        endpoint: endpoint.trim_end_matches('/'),
        token: token.as_deref(),
    };
    let rows = runtime.block_on(async {
        let manifest = fetch_models_manifest(None).await;
        check_model_updates(&check, manifest.as_ref()).await
    });
    let roots = model_library_roots(options.cache_dir.as_deref(), &options.search_dirs);
    let cache_dir = roots
        .first()
        .map(|root| path_text(root))
        .unwrap_or_default();
    if options.json {
        print_json(&payload(&cache_dir, &roots, &rows))?;
    } else {
        print_text(&cache_dir, &rows)?;
    }
    Ok(ExitCode::SUCCESS)
}

fn count(rows: &[ModelUpdateStatus], state: &str, primary_only: bool) -> usize {
    rows.iter()
        .filter(|row| row.state == state && (row.is_primary || !primary_only))
        .count()
}

/// `_cmd_models_check`'s `--json` payload.
fn payload(cache_dir: &str, roots: &[std::path::PathBuf], rows: &[ModelUpdateStatus]) -> Value {
    json!({
        "cache_dir": cache_dir,
        "model_roots": roots.iter().map(|root| path_text(root)).collect::<Vec<_>>(),
        "engine_version": PYTHON_ENGINE_VERSION,
        "updates_available": count(rows, STATE_UPDATE_AVAILABLE, false),
        "automatic_updates_available": count(rows, STATE_UPDATE_AVAILABLE, true),
        "repairs_needed": count(rows, STATE_REPAIR_NEEDED, false),
        "automatic_repairs_needed": count(rows, STATE_REPAIR_NEEDED, true),
        "models": rows.iter().map(|row| Value::Object(row.to_dict())).collect::<Vec<_>>(),
    })
}

/// `_cmd_models_check`'s text: a line per pack, its notes, and what to do.
fn print_text(cache_dir: &str, rows: &[ModelUpdateStatus]) -> io::Result<()> {
    say!("MTPLX model updates")?;
    say!("cache: {cache_dir}")?;
    if rows.is_empty() {
        return say!("no tracked models (pull a model to start update tracking)");
    }
    for row in rows {
        print_row(row)?;
    }
    let writable_stale = count(rows, STATE_UPDATE_AVAILABLE, true);
    let writable_repairs = count(rows, STATE_REPAIR_NEEDED, true);
    if writable_stale > 0 || writable_repairs > 0 {
        let mut parts = Vec::new();
        if writable_stale > 0 {
            parts.push(format!("updates available: {writable_stale}"));
        }
        if writable_repairs > 0 {
            parts.push(format!("repairs needed: {writable_repairs}"));
        }
        say!("{}; run: mtplx models --update", parts.join("; "))
    } else if count(rows, STATE_UPDATE_AVAILABLE, false) > 0
        || count(rows, STATE_REPAIR_NEEDED, false) > 0
    {
        say!(
            "updates/repairs exist only in read-only search roots; select one explicitly with \
             --cache-dir to update it"
        )
    } else {
        say!("all tracked packs are current")
    }
}

/// One pack: `- repo  state  local -> remote  (bytes)`, then its repair
/// files, note, engine requirement and optional drafter.
fn print_row(row: &ModelUpdateStatus) -> io::Result<()> {
    let local = head(row.local_revision.as_deref().unwrap_or("untracked"), 10);
    let remote = head(row.remote_revision.as_deref().unwrap_or("unknown"), 10);
    let size_note = row
        .update_bytes
        .filter(|bytes| *bytes != 0)
        .map(|bytes| format!("  ({})", format_bytes(Some(&Value::from(bytes)))))
        .unwrap_or_default();
    say!(
        "- {}  {}  {local} -> {remote}{size_note}",
        row.repo_id,
        row.state
    )?;
    if row.state == STATE_REPAIR_NEEDED && !row.changed_files.is_empty() {
        say!("  repair files: {}", row.changed_files.join(", "))?;
    }
    if let Some(note) = row.note.as_deref().filter(|note| !note.is_empty()) {
        say!("  {note}")?;
    }
    if row.state == STATE_ENGINE_UPDATE_REQUIRED
        && let Some(min) = row
            .min_engine_version
            .as_deref()
            .filter(|min| !min.is_empty())
    {
        say!("  requires MTPLX >= {min}")?;
    }
    let Some(drafter) = row
        .optional_drafter
        .as_ref()
        .filter(|drafter| drafter.repo_id.is_some())
    else {
        return Ok(());
    };
    let kind = &drafter.kind;
    let command = &drafter.install_command;
    if drafter.installed {
        say!("  optional drafter ({kind}): installed")
    } else if drafter.config_only {
        say!("  optional drafter ({kind}): missing weights; run: {command}")
    } else {
        let size_note = drafter
            .approx_bytes
            .filter(|bytes| *bytes != 0)
            .map(|bytes| format!(" ({})", format_bytes(Some(&Value::from(bytes)))))
            .unwrap_or_default();
        say!("  optional drafter ({kind}): available{size_note}; run: {command}")
    }
}

#[cfg(test)]
mod tests {
    use super::head;

    #[test]
    fn heads_count_characters() {
        assert_eq!(head("aaaaaaaaaaaaaaaa", 10), "aaaaaaaaaa");
        assert_eq!(head("untracked", 10), "untracked");
        assert_eq!(head("é€", 1), "é");
    }
}
