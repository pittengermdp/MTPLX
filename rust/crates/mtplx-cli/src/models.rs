//! `mtplx-rs pull`: the model store from the command line (`list` and
//! `models` are in `listing`).
//!
//! ```text
//! mtplx-rs pull qwen4-35b-quality          a catalog name, a repository
//! mtplx-rs pull Owner/Repo                 or a Hub URL; resumes a broken
//!                                          pull and verifies every file
//! mtplx-rs pull Owner/Repo --repair-file REL_PATH
//!                                          downloads that file again and
//!                                          replaces it
//! ```

use std::io::{IsTerminal as _, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context as _, Result, anyhow};
use mtplx_models::local::{model_root, safe_model_name};
use mtplx_models::pull::{Progress, PullOptions, pull_to};
use mtplx_models::resolve::repo_id_from_ref;

pub(crate) mod drafter;
pub(crate) mod events;
pub(crate) mod repair;
mod report;
mod structured;

#[derive(clap::Args)]
pub struct PullArgs {
    /// A catalog name or alias, a repository (`Owner/Repo`) or a Hub URL.
    model: String,
    /// The model root; defaults to `MTPLX_MODEL_DIR`, else `~/.mtplx/models`.
    /// Python's `--cache-dir` is the same flag.
    #[arg(long, alias = "cache-dir")]
    model_dir: Option<PathBuf>,
    /// The revision to pull: a branch, tag or commit.
    #[arg(long, default_value = "main")]
    revision: String,
    /// The Hub's base URL: `HF_ENDPOINT`, else the public Hub (as Python's
    /// Hub client).
    #[arg(long, env = "HF_ENDPOINT", default_value = "https://huggingface.co")]
    endpoint: String,
    /// Skip automatic best-effort download of the optional block drafter.
    #[arg(long)]
    no_drafter: bool,
    /// Force a fresh re-download and atomic replacement of a pack-relative
    /// file while reusing untouched valid files (repeatable).
    #[arg(long = "repair-file", value_name = "REL_PATH")]
    repair_files: Vec<String>,
    /// Emit machine-readable JSON.
    #[arg(long)]
    json: bool,
    /// Emit newline-delimited JSON progress events.
    #[arg(long)]
    progress_json: bool,
}

/// Bytes as GiB (or MiB below one GiB) with one decimal.
fn size(bytes: u64) -> String {
    const MIB: u64 = 1 << 20;
    if bytes >= 1 << 30 {
        let tenths = bytes * 10 / (1 << 30);
        format!("{}.{} GiB", tenths / 10, tenths % 10)
    } else {
        let tenths = bytes * 10 / MIB;
        format!("{}.{} MiB", tenths / 10, tenths % 10)
    }
}

/// `done` of `total` as a whole percentage.
fn percent(done: u64, total: u64) -> u64 {
    (done.saturating_mul(100))
        .checked_div(total)
        .unwrap_or(100)
        .min(100)
}

/// Pull `args.model`: with `--json` or `--progress-json` Python's
/// machine-readable output and exit codes, otherwise progress on stderr
/// and the pack's path on stdout. A `--repair-file` that names no file
/// inside the pack is refused first, with exit 2.
pub fn pull_run(args: &PullArgs) -> Result<ExitCode> {
    let repair_files = match repair::normalize(&args.repair_files) {
        Ok(files) => files,
        Err(message) => {
            let refusal = repair::Refusal {
                message: &message,
                event_detail: true,
            };
            return Ok(refusal.report(args.json, args.progress_json));
        }
    };
    if args.json || args.progress_json {
        return structured::run(args, &repair_files);
    }
    pull_human(args, &repair_files)?;
    Ok(ExitCode::SUCCESS)
}

/// Where and what `args` pull, with the normalized `repair_files`.
fn pull_options(args: &PullArgs, repair_files: &[String]) -> PullOptions {
    PullOptions {
        endpoint: args.endpoint.trim_end_matches('/').to_owned(),
        revision: args.revision.clone(),
        repair_files: repair_files.to_vec(),
        ..PullOptions::default()
    }
}

fn pull_human(args: &PullArgs, repair_files: &[String]) -> Result<()> {
    let model = args.model.trim();
    let repo = repo_id_from_ref(model)
        .ok_or_else(|| anyhow!("pull requires a Hugging Face repo id or URL, got: {model}"))?;
    let root = model_root(args.model_dir.as_deref());
    let options = pull_options(args, repair_files);
    let live = std::io::stderr().is_terminal();
    let report = move |progress: Progress| match progress {
        Progress::Planned {
            files,
            total_bytes,
            present_bytes,
        } => eprintln!(
            "{files} files, {} ({} already here)",
            size(total_bytes),
            size(present_bytes)
        ),
        Progress::File { path, done, total } => {
            let pct = percent(done, total);
            if live {
                eprint!(
                    "\r\x1b[2K  {path}  {} / {}  {pct}%",
                    size(done),
                    size(total)
                );
                if done >= total {
                    eprintln!();
                }
                let _ = std::io::stderr().flush();
            } else if done >= total {
                eprintln!("  {path}  {}", size(total));
            }
        }
        Progress::Done { downloaded_bytes } => {
            eprintln!("downloaded {}", size(downloaded_bytes));
        }
        // Python's human progress says nothing for either.
        Progress::Retrying { .. } | Progress::Verifying => {}
    };
    eprintln!("pulling {repo} into {}", root.display());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("starting the async runtime")?;
    let dest = root.join(safe_model_name(&repo));
    runtime
        .block_on(pull_to(&repo, &dest, &options, report))
        .map_err(|failure| failure.error)
        .with_context(|| format!("pulling {repo}"))?;
    if !args.no_drafter {
        let request = drafter::Request {
            pack: &dest,
            repo_id: &repo,
            endpoint: &options.endpoint,
            notes: true,
        };
        runtime.block_on(drafter::auto_fetch(&request, &mut |_| {}));
    }
    println!("{}", dest.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{percent, size};

    #[test]
    fn sizes_and_percentages() {
        assert_eq!(size(3 << 30), "3.0 GiB");
        assert_eq!(size(5 << 20), "5.0 MiB");
        assert_eq!(percent(1, 4), 25);
        assert_eq!(percent(0, 0), 100);
    }
}
