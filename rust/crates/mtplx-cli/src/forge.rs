//! `mtplx-rs forge`: the file-only Forge commands and the Optimized-Quality
//! build with streaming verification (`mtplx-forge`). Output and exit codes
//! follow `mtplx forge`: JSON or text on stdout, the error alone on stderr.

use std::io::Write as _;
use std::process::ExitCode;

use mtplx_forge::commands::{self, BuildArgs, Outcome};

#[derive(clap::Args)]
pub struct ForgeArgs {
    #[command(subcommand)]
    action: Action,
}

#[derive(clap::Subcommand)]
enum Action {
    /// Say whether a local checkpoint can be forged, and how.
    Probe {
        /// A local checkpoint directory (Hugging Face sources are not
        /// ported: use `mtplx forge probe`).
        source: String,
        /// Print the whole probe as JSON.
        #[arg(long)]
        json: bool,
    },
    /// Plan (`--dry-run`) or build an Optimized-Quality pack from a BF16
    /// checkpoint, audited on disk (`--verification streaming`).
    Build(Box<BuildFlags>),
    /// Print a pack's `mtplx_runtime.json`.
    Inspect {
        /// The pack directory.
        path: String,
        /// Print JSON (the same document either way).
        #[arg(long)]
        json: bool,
    },
    /// Check a pack's files: the checksums it records and every shard's
    /// header and extents. Loaded-model verification is not ported.
    Verify {
        /// The pack directory.
        path: String,
        /// Print JSON (the same document either way).
        #[arg(long)]
        json: bool,
        /// Stamp the pack after loaded-model rows (refused: not ported).
        #[arg(long)]
        stamp: bool,
    },
    /// Ask an in-flight build to stop at its next check.
    Cancel {
        /// The build's `--run-id`.
        run_id: String,
    },
    /// List the named recipes `--recipe` accepts.
    Recipes {
        /// Print the recipes as JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(clap::Args)]
struct BuildFlags {
    /// The source checkpoint directory.
    #[arg(long)]
    repo: String,
    /// Progress output root (required unless --dry-run).
    #[arg(long)]
    out: Option<String>,
    /// Run id under --out (required unless --dry-run).
    #[arg(long)]
    run_id: Option<String>,
    /// Recipe JSON or a named preset (`mtplx-rs forge recipes`).
    #[arg(long, default_value = "{}")]
    recipe: String,
    /// Body quantization mode: auto, hadamard or affine.
    #[arg(long, value_parser = ["auto", "hadamard", "affine"])]
    body_mode: Option<String>,
    /// `streaming` audits the pack on disk; `full-load` (the default) loads
    /// the model, which is not ported.
    #[arg(long, default_value = "full-load", value_parser = ["full-load", "streaming"])]
    verification: String,
    /// The pack's directory name under the model root (required unless
    /// --dry-run).
    #[arg(long)]
    branded_name: Option<String>,
    /// Where the pack is written (default: `$MTPLX_FORGE_MODEL_ROOT`,
    /// `$MTPLX_MODEL_DIR`, `~/Documents/MTPLX/models` if it exists, else
    /// `~/.mtplx/models`).
    #[arg(long)]
    model_root: Option<String>,
    /// Re-verify an existing pack (refused: loads the model).
    #[arg(long)]
    verify_existing: Option<String>,
    /// Dtype of the unquantized tensors: auto, bf16 or fp16 (only bf16 builds).
    #[arg(long, value_parser = ["auto", "bf16", "fp16"])]
    dtype: Option<String>,
    /// Allow recipes that requantize the MTP head.
    #[arg(long)]
    allow_degraded_mtp: bool,
    /// Print the plan and write nothing.
    #[arg(long)]
    dry_run: bool,
    /// Print JSON.
    #[arg(long)]
    json: bool,
}

/// Print `outcome` and return its exit code; print an error alone on stderr.
fn finish(result: mtplx_forge::Result<Outcome>) -> ExitCode {
    match result {
        Ok(outcome) => {
            let mut stdout = std::io::stdout().lock();
            let _ = stdout.write_all(outcome.stdout.as_bytes());
            let _ = stdout.flush();
            ExitCode::from(u8::try_from(outcome.code).unwrap_or(1))
        }
        Err(error) => {
            eprintln!("{}", error.message);
            ExitCode::from(u8::try_from(error.code).unwrap_or(1))
        }
    }
}

pub fn run(args: ForgeArgs) -> ExitCode {
    finish(match args.action {
        Action::Probe { source, json } => Ok(commands::probe(&source, json)),
        Action::Build(flags) => commands::build(&BuildArgs {
            repo: flags.repo,
            recipe: Some(flags.recipe),
            dtype: flags.dtype,
            body_mode: flags.body_mode,
            allow_degraded_mtp: flags.allow_degraded_mtp,
            verification: Some(flags.verification),
            branded_name: flags.branded_name,
            out: flags.out,
            run_id: flags.run_id,
            dry_run: flags.dry_run,
            json: flags.json,
            model_root: flags.model_root,
            verify_existing: flags.verify_existing,
            cancel_dir: None,
        }),
        Action::Inspect { path, json } => commands::inspect(&path, json),
        Action::Verify { path, stamp, .. } => commands::verify(&path, stamp),
        Action::Cancel { run_id } => commands::cancel(&run_id, None),
        Action::Recipes { json } => Ok(commands::recipes(json)),
    })
}
