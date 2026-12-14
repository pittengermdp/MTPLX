//! `mtplx-rs pull --json` and `--progress-json`: Python's `cmd_pull_public`
//! with its machine-readable outputs.
//!
//! `--progress-json` prints one compact JSON object per line on stdout
//! (`resolving`, the transfer's events, then `result`, or `failed` /
//! `cancelled`); `--json` prints one pretty document: the result, or the
//! error payload. Neither writes anything to stderr. With both flags,
//! `--progress-json` wins, as in Python.

use std::io::Write as _;
use std::path::Path;
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use mtplx_models::local::model_root;
use mtplx_models::pull::{PullFailure, PullOptions, pull_to};
use mtplx_models::pyjson;
use mtplx_models::resolve::repo_id_from_ref;
use serde_json::Value;

use super::events::{self, Events, Failure, Transfer};
use super::report::{PullFacts, pull_result};
use super::{PullArgs, drafter};

/// Python's exit code for an interrupted pull.
const CANCELLED_EXIT: u8 = 130;

/// How the run reports: lines as it goes, or one document at the end.
#[derive(Clone, Copy)]
struct Output {
    progress: bool,
}

impl Output {
    /// A line of `--progress-json`; nothing in `--json` mode.
    fn line(self, value: &Value) {
        if self.progress {
            let mut stdout = std::io::stdout().lock();
            // A closed pipe is the reader's business; the pull goes on.
            let _ = writeln!(stdout, "{}", pyjson::compact(value));
            let _ = stdout.flush();
        }
    }

    /// The end of the run: `event` as a line, or `document` in `--json`.
    fn finish(self, event: &Value, document: &Value) {
        if self.progress {
            self.line(event);
        } else {
            println!("{}", pyjson::pretty(document));
        }
    }
}

/// Run the pull and report it in the structured mode `args` asks for.
pub fn run(args: &PullArgs) -> Result<ExitCode> {
    let out = Output {
        progress: args.progress_json,
    };
    let model = args.model.trim();
    let clean_model = events::sanitize(model);
    let repo = repo_id_from_ref(model);
    out.line(&serde_json::json!({
        "event": "resolving",
        "repo_id": events::sanitize(repo.as_deref().unwrap_or(model)),
    }));
    let Some(repo) = repo else {
        let failure = Failure {
            detail: events::sanitize(&format!(
                "pull requires a Hugging Face repo id or URL, got: {model}"
            )),
            phase: "download".to_owned(),
            file: None,
            http_status: None,
        };
        out.finish(
            &failure.event(&clean_model),
            &failure.document(&clean_model),
        );
        return Ok(ExitCode::FAILURE);
    };
    let root = model_root(args.model_dir.as_deref());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?;
    let finished = runtime.block_on(async {
        tokio::select! {
            result = fetch(args, &repo, &root, out) => Some(result),
            _ = tokio::signal::ctrl_c() => None,
        }
    });
    Ok(match finished {
        None => {
            out.finish(
                &events::cancelled_event(&clean_model),
                &events::cancelled_document(&clean_model),
            );
            ExitCode::from(CANCELLED_EXIT)
        }
        Some(Err(failure)) => {
            let failure = Failure {
                detail: events::failure_detail(
                    &repo,
                    failure.http_status(),
                    &failure.error.to_string(),
                ),
                http_status: failure.http_status(),
                phase: failure.phase.to_owned(),
                file: failure.file.as_deref().map(events::sanitize),
            };
            out.finish(
                &failure.event(&clean_model),
                &failure.document(&clean_model),
            );
            ExitCode::FAILURE
        }
        Some(Ok(result)) => {
            let mut event = result.clone();
            if let Some(map) = event.as_object_mut() {
                map.insert("event".to_owned(), Value::String("result".to_owned()));
            }
            out.finish(&event, &result);
            ExitCode::SUCCESS
        }
    })
}

/// The pull, then the drafter; the result payload Python's `pull_model`
/// returns, with `optional_drafter` when a fetch was attempted.
async fn fetch(
    args: &PullArgs,
    repo: &str,
    root: &Path,
    out: Output,
) -> std::result::Result<Value, PullFailure> {
    let dest = root.join(mtplx_models::local::safe_model_name(repo));
    let options = PullOptions {
        endpoint: args.endpoint.trim_end_matches('/').to_owned(),
        revision: args.revision.clone(),
        ..PullOptions::default()
    };
    let mut stream = Events::new(Transfer::Pack, repo, &dest);
    let summary = pull_to(repo, &dest, &options, |progress| {
        for event in stream.on_progress(progress) {
            out.line(&event);
        }
    })
    .await?;
    let mut result = pull_result(&PullFacts {
        repo_id: repo,
        dest: &dest,
        root,
        revision: &args.revision,
        resolved_sha: summary.resolved_sha.as_deref(),
        reused: stream.reused(),
        started_bytes: summary.present_bytes,
        model_bytes: summary.total_bytes,
    });
    if !args.no_drafter {
        let request = drafter::Request {
            pack: &dest,
            repo_id: repo,
            endpoint: &options.endpoint,
            notes: false,
        };
        let fetched = drafter::auto_fetch(&request, &mut |event| out.line(&event)).await;
        if let (Some(fetched), Some(map)) = (fetched, result.as_object_mut()) {
            map.insert("optional_drafter".to_owned(), fetched);
        }
    }
    Ok(result)
}
