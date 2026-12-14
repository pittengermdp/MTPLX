//! `mtplx-rs pull` and `mtplx-rs list`: the model store from the command
//! line.
//!
//! ```text
//! mtplx-rs pull qwen4-35b-quality          a catalog name, a repository
//! mtplx-rs pull Owner/Repo                 or a Hub URL; resumes a broken
//! mtplx-rs list [--json]                   pull and verifies every file
//! ```

use std::io::{IsTerminal as _, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context as _, Result, anyhow};
use mtplx_models::local::{list_packs, model_root, safe_model_name};
use mtplx_models::pull::{Progress, PullOptions, pull_to};
use mtplx_models::resolve::repo_id_from_ref;
use serde_json::json;

mod drafter;
mod events;
mod pyjson;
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
    /// The Hub's base URL.
    #[arg(long, default_value = "https://huggingface.co")]
    endpoint: String,
    /// Skip automatic best-effort download of the optional block drafter.
    #[arg(long)]
    no_drafter: bool,
    /// Emit machine-readable JSON.
    #[arg(long)]
    json: bool,
    /// Emit newline-delimited JSON progress events.
    #[arg(long)]
    progress_json: bool,
}

#[derive(clap::Args)]
pub struct ListArgs {
    /// The model root; defaults to `MTPLX_MODEL_DIR`, else `~/.mtplx/models`.
    #[arg(long)]
    model_dir: Option<PathBuf>,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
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
/// and the pack's path on stdout.
pub fn pull_run(args: &PullArgs) -> Result<ExitCode> {
    if args.json || args.progress_json {
        return structured::run(args);
    }
    pull_human(args)?;
    Ok(ExitCode::SUCCESS)
}

fn pull_human(args: &PullArgs) -> Result<()> {
    let repo = repo_id_from_ref(&args.model)
        .ok_or_else(|| anyhow!("{:?} names no Hugging Face repository", args.model))?;
    let root = model_root(args.model_dir.as_deref());
    let options = PullOptions {
        endpoint: args.endpoint.trim_end_matches('/').to_owned(),
        revision: args.revision.clone(),
        ..PullOptions::default()
    };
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

pub fn list_run(args: &ListArgs) -> Result<()> {
    let root = model_root(args.model_dir.as_deref());
    let packs = list_packs(&root).with_context(|| format!("listing {}", root.display()))?;
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"root": root, "packs": packs}))?
        );
        return Ok(());
    }
    if packs.is_empty() {
        println!(
            "No packs under {}. Pull one with: mtplx-rs pull <model>",
            root.display()
        );
        return Ok(());
    }
    println!("{}", root.display());
    let width = packs.iter().map(|p| p.name.len()).max().unwrap_or(4).max(4);
    println!(
        "  {:<width$}  {:>10}  {:<8}  CATALOG",
        "NAME", "SIZE", "STATE"
    );
    for pack in &packs {
        println!(
            "  {:<width$}  {:>10}  {:<8}  {}",
            pack.name,
            size(pack.size_bytes),
            if pack.complete { "complete" } else { "partial" },
            pack.display_name.as_deref().unwrap_or("–")
        );
    }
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
