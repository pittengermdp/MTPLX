//! `mtplx-rs models --update [REPO...]`: Python's `_cmd_models_update`
//! (`mtplx/commands/public.py:7749-7902`) — the named packs, or every pack
//! in the download root the check finds stale or in need of repair, synced
//! to its published revision by `mtplx_models::updates::update_cached_model`
//! (staged, verified, swapped in whole).
//!
//! `--progress-json` streams the pull events (each with the repository's
//! running `downloaded_bytes`), then a `result` or `failed` event per pack;
//! `--json` prints `{"updated": [...]}` at the end; text prints a line per
//! pack. Exit 0, 1 when any pack failed, 2 for `--installed-path` or
//! `--repair-file` without exactly one pack or for a bad `--repair-file`
//! path, 130 when interrupted.

use std::collections::{HashMap, HashSet};
use std::io;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use mtplx_models::pull::env_token;
use mtplx_models::pyjson;
use mtplx_models::resolve::repo_id_from_ref;
use mtplx_models::updates::{
    CheckOptions, STATE_REPAIR_NEEDED, STATE_UPDATE_AVAILABLE, UpdateFailure, UpdateRequest,
    check_model_updates, fetch_models_manifest, update_cached_model, update_destination,
    update_target_revision,
};
use serde_json::{Map, Value, json};

use super::{ActionFlags, Options, print_json, say};
use crate::models::events::{cancelled_event, cancelled_fields, sanitize};
use crate::models::repair::{self, Refusal};

/// Python's exit code for an interrupted update.
const CANCELLED_EXIT: u8 = 130;
/// The exit code for `--installed-path` without exactly one pack.
const INVALID_REQUEST_EXIT: u8 = 2;
const NOTHING_TO_UPDATE: &str = "no updates are available in the writable primary root";
const ONE_PACK_ONLY: &str = "--installed-path requires exactly one --update REPO";
const ONE_PACK_TO_REPAIR: &str = "--repair-file requires exactly one --update REPO";

/// How the run reports, and what it has done so far.
struct Run {
    progress: bool,
    json: bool,
    /// Each repository's bytes downloaded so far (`downloaded_bytes`).
    downloaded: HashMap<String, i64>,
    /// The pack being updated, as printed.
    current: Option<String>,
    /// One row per pack done: its result or its failure.
    results: Vec<Value>,
    failed: bool,
}

impl Run {
    /// One `--progress-json` line (`emit_progress_json`): an event that
    /// names a repository carries its running `downloaded_bytes`.
    fn line(&mut self, mut event: Value) {
        if let Some(repo) = event
            .get("repo_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
        {
            let mut downloaded = self.downloaded.get(&repo).copied().unwrap_or(0);
            if event.get("event").and_then(Value::as_str) == Some("progress") {
                downloaded += event
                    .get("delta_bytes")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .max(0);
                self.downloaded.insert(repo, downloaded);
            }
            event["downloaded_bytes"] = json!(downloaded);
        }
        // A closed pipe is the reader's business; the update goes on.
        let _ = say!("{}", pyjson::compact(&event));
    }

    /// Text mode: neither `--progress-json` nor `--json`.
    fn text(&self) -> bool {
        !self.progress && !self.json
    }
}

/// The normalized `--repair-file` names, or why the request is refused: a
/// path that names no file inside the pack, or not exactly one of `targets`.
fn files_to_repair(given: &[String], targets: &[String]) -> Result<Vec<String>, String> {
    let files = repair::normalize(given)?;
    let packs: HashSet<&String> = targets.iter().collect();
    if !files.is_empty() && packs.len() != 1 {
        return Err(ONE_PACK_TO_REPAIR.to_owned());
    }
    Ok(files)
}

/// Run the update with the folders `options` name.
///
/// # Errors
///
/// The async runtime would not start, or stdout could not be written.
pub(super) fn run(
    options: &Options,
    targets: &[String],
    flags: &ActionFlags<'_>,
) -> Result<ExitCode> {
    let repair_files = match files_to_repair(flags.repair_files, targets) {
        Ok(files) => files,
        Err(message) => {
            let refusal = Refusal {
                message: &message,
                event_detail: false,
            };
            return Ok(refusal.report(options.json, flags.progress_json));
        }
    };
    let flags = &ActionFlags {
        repair_files: &repair_files,
        ..*flags
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?;
    let mut state = Run {
        progress: flags.progress_json,
        json: options.json,
        downloaded: HashMap::new(),
        current: None,
        results: Vec::new(),
        failed: false,
    };
    let finished = runtime.block_on(async {
        tokio::select! {
            code = update_all(options, targets, flags, &mut state) => Some(code),
            _ = tokio::signal::ctrl_c() => None,
        }
    });
    if let Some(code) = finished {
        return Ok(code?);
    }
    cancelled(&mut state)?;
    Ok(ExitCode::from(CANCELLED_EXIT))
}

/// Python's `KeyboardInterrupt` output for the pack being updated.
fn cancelled(state: &mut Run) -> io::Result<()> {
    let Some(model) = state.current.clone() else {
        return Ok(());
    };
    if state.progress {
        state.line(cancelled_event(&model));
        Ok(())
    } else if state.json {
        let mut document = cancelled_fields();
        document.insert("error".to_owned(), json!("cancelled"));
        document.insert("model".to_owned(), json!(model));
        document.insert("updated".to_owned(), Value::Array(state.results.clone()));
        print_json(&Value::Object(document))
    } else {
        say!("update cancelled")
    }
}

async fn update_all(
    options: &Options,
    targets: &[String],
    flags: &ActionFlags<'_>,
    state: &mut Run,
) -> io::Result<ExitCode> {
    let manifest = fetch_models_manifest(None).await;
    let tasks = if targets.is_empty() {
        let tasks = stale_packs(options, flags, manifest.as_ref()).await;
        if tasks.is_empty() {
            if state.progress {
                state.line(json!({"event": "result", "updated": []}));
            } else if state.json {
                print_json(&json!({"updated": [], "message": NOTHING_TO_UPDATE}))?;
            } else {
                say!("{NOTHING_TO_UPDATE}")?;
            }
            return Ok(ExitCode::SUCCESS);
        }
        tasks
    } else {
        named_packs(targets, flags.installed_path)
    };
    if flags.installed_path.is_some() && tasks.len() != 1 {
        if state.progress {
            state.line(
                json!({"event": "failed", "error": "invalid_request", "message": ONE_PACK_ONLY}),
            );
        } else {
            eprintln!("error: {ONE_PACK_ONLY}");
        }
        return Ok(ExitCode::from(INVALID_REQUEST_EXIT));
    }
    for (repo, destination) in &tasks {
        update_task(
            options,
            flags,
            repo,
            destination.as_deref(),
            manifest.as_ref(),
            state,
        )
        .await?;
    }
    if state.json && !state.progress {
        print_json(&json!({"updated": state.results}))?;
    }
    Ok(if state.failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    })
}

/// The named repositories, each once in the order given; `--installed-path`
/// goes with the only one.
fn named_packs(targets: &[String], installed: Option<&Path>) -> Vec<(String, Option<PathBuf>)> {
    let mut repos: Vec<&String> = Vec::new();
    for target in targets {
        if !repos.contains(&target) {
            repos.push(target);
        }
    }
    let only = repos.len() == 1;
    repos
        .into_iter()
        .map(|repo| {
            let installed = installed.filter(|_| only).map(Path::to_path_buf);
            (repo.clone(), installed)
        })
        .collect()
}

/// The packs of the download root the check finds stale or in need of
/// repair, each with its folder.
async fn stale_packs(
    options: &Options,
    flags: &ActionFlags<'_>,
    manifest: Option<&Map<String, Value>>,
) -> Vec<(String, Option<PathBuf>)> {
    let token = env_token();
    let check = CheckOptions {
        cache_dir: options.cache_dir.as_deref(),
        search_dirs: &options.search_dirs,
        endpoint: flags.endpoint,
        token: token.as_deref(),
    };
    check_model_updates(&check, manifest)
        .await
        .into_iter()
        .filter(|row| {
            row.is_primary && [STATE_UPDATE_AVAILABLE, STATE_REPAIR_NEEDED].contains(&row.state)
        })
        .map(|row| (row.repo_id, Some(row.path)))
        .collect()
}

/// Update one pack and report it.
async fn update_task(
    options: &Options,
    flags: &ActionFlags<'_>,
    repo: &str,
    installed: Option<&Path>,
    manifest: Option<&Map<String, Value>>,
    state: &mut Run,
) -> io::Result<()> {
    let clean_repo = sanitize(repo);
    state.current = Some(clean_repo.clone());
    if state.progress {
        state.line(json!({"event": "resolving", "repo_id": clean_repo}));
    } else if !state.json {
        say!("updating {clean_repo}")?;
    }
    let progress = state.progress;
    let outcome = update_one(options, flags, repo, installed, manifest, &mut |event| {
        if progress {
            state.line(event);
        }
    })
    .await;
    match outcome {
        Err(failure) => report_failure(state, &clean_repo, &failure),
        Ok(result) => {
            let number = |key: &str| result.get(key).and_then(Value::as_i64).unwrap_or(0);
            let row = json!({
                "repo_id": result.get("repo_id").cloned().unwrap_or_else(|| json!(repo)),
                "path": result.get("path").cloned().unwrap_or(Value::Null),
                "resolved_sha": result.get("resolved_sha").cloned().unwrap_or(Value::Null),
                "delta_bytes": (number("size_bytes") - number("started_size_bytes")).max(0),
            });
            state.results.push(row.clone());
            if state.progress {
                let mut event = row;
                event["event"] = json!("result");
                state.line(event);
            } else if state.text() {
                let sha = result
                    .get("resolved_sha")
                    .and_then(Value::as_str)
                    .filter(|sha| !sha.is_empty())
                    .unwrap_or("unknown");
                say!(
                    "updated {repo} -> {}",
                    sha.chars().take(10).collect::<String>()
                )?;
            }
            Ok(())
        }
    }
}

/// `update_cached_model(repo, destination_path=installed, manifest=...)`:
/// the manifest's revision, the pack to replace, then the update.
async fn update_one(
    options: &Options,
    flags: &ActionFlags<'_>,
    repo: &str,
    installed: Option<&Path>,
    manifest: Option<&Map<String, Value>>,
    progress: &mut (impl FnMut(Value) + Send),
) -> Result<Map<String, Value>, UpdateFailure> {
    let repo_id = repo_id_from_ref(repo).unwrap_or_else(|| repo.to_owned());
    let revision = update_target_revision(&repo_id, manifest)?;
    let destination = update_destination(&repo_id, options.cache_dir.as_deref(), installed)?;
    let token = env_token();
    let request = UpdateRequest {
        repo_id: &repo_id,
        destination: &destination,
        endpoint: flags.endpoint,
        token: token.as_deref(),
        revision: revision.as_deref(),
        repair_files: flags.repair_files,
    };
    update_cached_model(&request, progress).await
}

/// A failed pack: its row, and its `failed` event or error line.
fn report_failure(state: &mut Run, clean_repo: &str, failure: &UpdateFailure) -> io::Result<()> {
    state.failed = true;
    let detail = sanitize(&failure.message);
    let file = failure.file.as_deref().map(sanitize);
    state.results.push(json!({
        "repo_id": clean_repo,
        "error": detail,
        "phase": failure.phase,
        "file": file,
        "elapsed_since_last_bytes_s": Value::Null,
        "http_status": failure.http_status,
        "cancel_origin": Value::Null,
    }));
    if state.progress {
        state.line(json!({
            "event": "failed",
            "error": "update_failed",
            "model": clean_repo,
            "message": detail,
            "detail": detail,
            "phase": failure.phase,
            "file": file,
            "elapsed_since_last_bytes_s": Value::Null,
            "http_status": failure.http_status,
            "cancel_origin": Value::Null,
        }));
    } else if state.text() {
        say!("error: update failed for {clean_repo}: {detail}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::named_packs;

    #[test]
    fn named_packs_are_unique_and_take_the_installed_path_alone() {
        let targets = ["A/B".to_owned(), "A/B".to_owned()];
        let tasks = named_packs(&targets, Some(Path::new("/x/A--B")));
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].1.as_deref(), Some(Path::new("/x/A--B")));
        let targets = ["A/B".to_owned(), "C/D".to_owned()];
        assert!(
            named_packs(&targets, Some(Path::new("/x")))
                .iter()
                .all(|task| task.1.is_none())
        );
    }
}
