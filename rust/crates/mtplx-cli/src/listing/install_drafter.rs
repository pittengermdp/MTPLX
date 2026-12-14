//! `mtplx-rs models --install-drafter REPO_OR_DIR [--dry-run]`: Python's
//! `_cmd_models_install_drafter` (`mtplx/commands/public.py:7641-7748`) —
//! only the optional S-Mode drafter of a cached pack, fetched into its
//! folder inside the pack (staged and swapped in whole); the trunk is never
//! downloaded again.
//!
//! `--progress-json` streams `resolving`, the drafter's pull events and a
//! `result` (or `failed`); `--json` prints the result (or the error);
//! `--dry-run` prints the plan and fetches nothing. Exit 0, 1 on failure,
//! 130 when interrupted.

use std::io;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use mtplx_models::drafter::resolve_drafter_target_pack;
use mtplx_models::library::model_library_roots;
use mtplx_models::pyjson;
use mtplx_models::updates::UpdateFailure;
use serde_json::{Map, Value, json};

use super::{ActionFlags, Options, format_bytes, print_json, say};
use crate::models::drafter::install_optional_drafter;
use crate::models::events::{cancelled_fields, sanitize};

/// Python's exit code for an interrupted install.
const CANCELLED_EXIT: u8 = 130;

/// One `--progress-json` line.
fn line(event: &Value) {
    // A closed pipe is the reader's business; the install goes on.
    let _ = say!("{}", pyjson::compact(event));
}

/// Install (or plan) the drafter of the pack `target` names.
///
/// # Errors
///
/// The async runtime would not start, or stdout could not be written.
pub(super) fn run(options: &Options, target: &str, flags: &ActionFlags<'_>) -> Result<ExitCode> {
    let clean_target = sanitize(target);
    let progress = flags.progress_json;
    if progress && !flags.dry_run {
        line(&json!({"event": "resolving", "target": clean_target}));
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?;
    let roots = model_library_roots(options.cache_dir.as_deref(), &options.search_dirs);
    let finished = runtime.block_on(async {
        tokio::select! {
            outcome = install(target, &roots, flags) => Some(outcome),
            _ = tokio::signal::ctrl_c() => None,
        }
    });
    let code = match finished {
        None => {
            cancelled(options, flags, &clean_target)?;
            ExitCode::from(CANCELLED_EXIT)
        }
        Some(Err(failure)) => {
            failed(options, flags, &clean_target, &failure)?;
            ExitCode::FAILURE
        }
        Some(Ok(result)) => {
            succeeded(options, flags, result)?;
            ExitCode::SUCCESS
        }
    };
    Ok(code)
}

async fn install(
    target: &str,
    roots: &[PathBuf],
    flags: &ActionFlags<'_>,
) -> Result<Map<String, Value>, UpdateFailure> {
    let (pack, repo_id) =
        resolve_drafter_target_pack(target, roots).map_err(|message| UpdateFailure {
            message,
            phase: "download",
            file: None,
            http_status: None,
        })?;
    // The events stream only with `--progress-json`; Python's text mode
    // draws a progress bar from them, which this does not.
    let progress = flags.progress_json;
    install_optional_drafter(
        &pack,
        target,
        repo_id.as_deref(),
        flags.endpoint,
        flags.dry_run,
        &mut |event| {
            if progress {
                line(&event);
            }
        },
    )
    .await
}

fn cancelled(options: &Options, flags: &ActionFlags<'_>, clean_target: &str) -> io::Result<()> {
    let mut payload = cancelled_fields();
    payload.insert("target".to_owned(), json!(clean_target));
    if flags.progress_json {
        payload.insert("event".to_owned(), json!("cancelled"));
        line(&Value::Object(payload));
        Ok(())
    } else if options.json {
        payload.insert("error".to_owned(), json!("cancelled"));
        payload.insert("detail".to_owned(), json!("drafter download cancelled"));
        print_json(&Value::Object(payload))
    } else {
        eprintln!("drafter download cancelled");
        Ok(())
    }
}

fn failed(
    options: &Options,
    flags: &ActionFlags<'_>,
    clean_target: &str,
    failure: &UpdateFailure,
) -> io::Result<()> {
    let detail = sanitize(&failure.message);
    let mut payload = json!({
        "error": "install_drafter_failed",
        "target": clean_target,
        "detail": detail,
        "phase": failure.phase,
        "file": failure.file.as_deref().map(sanitize),
        "elapsed_since_last_bytes_s": Value::Null,
        "http_status": failure.http_status,
        "cancel_origin": Value::Null,
    });
    if flags.progress_json {
        payload["event"] = json!("failed");
        payload["message"] = json!(detail);
        line(&payload);
        Ok(())
    } else if options.json {
        print_json(&payload)
    } else {
        eprintln!("error: failed to install drafter for {clean_target}: {detail}");
        Ok(())
    }
}

fn succeeded(
    options: &Options,
    flags: &ActionFlags<'_>,
    mut result: Map<String, Value>,
) -> io::Result<()> {
    if flags.progress_json {
        result.insert("event".to_owned(), json!("result"));
        line(&Value::Object(result));
        return Ok(());
    }
    if options.json {
        return print_json(&Value::Object(result));
    }
    let text = |key: &str| match result.get(key) {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) | None => "None".to_owned(),
        Some(other) => other.to_string(),
    };
    if flags.dry_run {
        say!("MTPLX optional drafter install (dry run)")?;
        say!("model: {}", text("model_path"))?;
        say!("kind: {}", text("kind"))?;
        say!("drafter repo: {}", text("drafter_repo_id"))?;
        say!("destination: {}", text("destination"))?;
        if result
            .get("approx_bytes")
            .and_then(Value::as_u64)
            .is_some_and(|bytes| bytes > 0)
        {
            say!("approx size: {}", format_bytes(result.get("approx_bytes")))?;
        }
        let installed = result.get("already_installed") == Some(&Value::Bool(true));
        say!("already installed: {installed}")?;
        return say!("trunk re-download: false (delta drafter only)");
    }
    say!(
        "Installed optional {} drafter ({})",
        text("kind"),
        text("drafter_repo_id")
    )?;
    say!("destination: {}", text("destination"))?;
    if result.get("size_bytes").is_some_and(|size| !size.is_null()) {
        say!("size: {}", format_bytes(result.get("size_bytes")))?;
    }
    Ok(())
}
