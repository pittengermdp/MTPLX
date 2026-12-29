//! Operational importer for Python's SSD session-bank store.
//!
//! Reads the Python store read-only (`manifest.sqlite` + `entries/` +
//! `blobs/`), validates formats, lengths and digests, converts compatible
//! entries into Rust's tensor layout and writes them into a Rust store
//! (default `~/.mtplx/rust-session-bank`). The Python store is never
//! modified; see `crates/mtplx-bank/PYTHON_SSD_MIGRATION.md`.

use std::path::PathBuf;
use std::process::ExitCode;

use mtplx_bank::StoreConfig;
use mtplx_bank::python::{
    PythonEntryOutcome, PythonImportOptions, PythonStore, default_python_store_dir, import_store,
};
use mtplx_bank::spans::RanPlan;

const GIB: u64 = 1 << 30;

fn usage() -> &'static str {
    "mtplx-python-import --model <PACK> [options]\n\
     \n\
     Reads Python's ~/.mtplx/session-bank (read-only) and imports compatible\n\
     entries into Rust's ~/.mtplx/rust-session-bank.\n\
     \n\
     Options:\n\
       --from DIR                 Python store (default ~/.mtplx/session-bank)\n\
       --to DIR                   Rust store (default ~/.mtplx/rust-session-bank)\n\
       --model PATH               required: the pack path recorded by Python and used by Rust\n\
       --template NAME            Rust identity template (default qwen4-chat)\n\
       --policy-fingerprint FP    accept only this exact Python policy fingerprint\n\
       --trunk-fingerprint FP     accept only this Python trunk fingerprint\n\
       --template-hash HASH       accept only this template hash\n\
       --hidden-variant NAME      accept only this hidden variant (e.g. post_norm)\n\
       --draft-head ID            accept only this draft-head identity\n\
       --mtp-history-policy NAME  accept only this MTP history policy (e.g. committed)\n\
       --mtp-enabled true|false   accept only rows with this mtp_enabled value\n\
       --require-capability CAP   require a capability flag (repeatable; e.g. ar_insert)\n\
       --min-prefix N             skip prompts shorter than N (default 512)\n\
       --max-prefix N             skip prompts longer than N\n\
       --prefill-chunk N          prefill plan recorded for checkpoints (default 2048)\n\
       --layers N                 expected model layer count (default inferred)\n\
       --indexer-ratio N          QSA compression ratio (default 4; 0 disables check)\n\
       --ring-layers N            expected drafter ring layer count\n\
       --require-ring             skip entries without a drafter ring\n\
       --allow-windowed-head      import windowed MTP heads without the head\n\
       --verify-digests           hash every blob during a dry run (import always hashes what it reads)\n\
       --dry-run                  validate and report; write nothing\n\
       --limit N                  process at most N manifest rows (newest first)\n\
       --only ID[,ID...]          process only these manifest entry ids\n\
       --max-bytes SIZE           Rust store cap (e.g. 200G; default store auto cap)\n\
       --floor-bytes SIZE         free disk the Rust store keeps (default 10G)\n\
       --ram-bytes SIZE           memory used for the Rust store's auto cap (default 64G)\n\
       -h, --help                 show this help\n"
}

fn parse_size(text: &str) -> Result<u64, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty size".into());
    }
    let upper = trimmed.to_ascii_uppercase();
    let (number, multiplier) = match upper
        .strip_suffix("TIB")
        .or_else(|| upper.strip_suffix('T'))
    {
        Some(number) => (number, 1u64 << 40),
        None => match upper
            .strip_suffix("GIB")
            .or_else(|| upper.strip_suffix('G'))
        {
            Some(number) => (number, GIB),
            None => match upper
                .strip_suffix("MIB")
                .or_else(|| upper.strip_suffix('M'))
            {
                Some(number) => (number, 1u64 << 20),
                None => match upper
                    .strip_suffix("KIB")
                    .or_else(|| upper.strip_suffix('K'))
                {
                    Some(number) => (number, 1u64 << 10),
                    None => (upper.as_str(), 1),
                },
            },
        },
    };
    let value: f64 = number
        .trim()
        .parse()
        .map_err(|_| format!("{text:?} is not a size"))?;
    let bytes = value * multiplier as f64;
    if !bytes.is_finite() || bytes < 0.0 || bytes > u64::MAX as f64 {
        return Err(format!("{text:?} is out of range"));
    }
    Ok(bytes as u64)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(message) => {
            eprintln!("mtplx-python-import: {message}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let mut args = std::env::args().skip(1);
    let mut source: Option<PathBuf> = None;
    let mut target: Option<PathBuf> = None;
    let mut model: Option<String> = None;
    let mut options = PythonImportOptions::default();
    let mut dry_run = false;
    let mut limit: Option<usize> = None;
    let mut only: Vec<String> = Vec::new();
    let mut max_bytes: Option<u64> = None;
    let mut floor_bytes = 10 * GIB;
    let mut ram_bytes = 64 * GIB;
    let mut verify_digests = false;
    let mut capabilities = Vec::new();
    while let Some(arg) = args.next() {
        let mut value = |name: &str| -> Result<String, String> {
            args.next().ok_or_else(|| format!("{name} needs a value"))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{}", usage());
                return Ok(ExitCode::SUCCESS);
            }
            "--from" => source = Some(PathBuf::from(value("--from")?)),
            "--to" => target = Some(PathBuf::from(value("--to")?)),
            "--model" => model = Some(value("--model")?),
            "--template" => {
                options
                    .target_identity
                    .insert("template".into(), value("--template")?);
            }
            "--policy-fingerprint" => {
                options.acceptance.policy_fingerprint = Some(value("--policy-fingerprint")?)
            }
            "--trunk-fingerprint" => {
                options.acceptance.trunk_fingerprint = Some(value("--trunk-fingerprint")?)
            }
            "--template-hash" => options.acceptance.template_hash = Some(value("--template-hash")?),
            "--hidden-variant" => {
                options.acceptance.hidden_variant = Some(value("--hidden-variant")?)
            }
            "--draft-head" => options.acceptance.draft_head_identity = Some(value("--draft-head")?),
            "--mtp-history-policy" => {
                options.acceptance.mtp_history_policy = Some(value("--mtp-history-policy")?)
            }
            "--mtp-enabled" => {
                let raw = value("--mtp-enabled")?;
                options.acceptance.mtp_enabled = Some(match raw.as_str() {
                    "true" | "1" | "yes" | "on" => true,
                    "false" | "0" | "no" | "off" => false,
                    _ => return Err(format!("--mtp-enabled: {raw:?} is not true/false")),
                });
            }
            "--require-capability" => capabilities.push(value("--require-capability")?),
            "--min-prefix" => {
                options.min_prefix_tokens = value("--min-prefix")?
                    .parse()
                    .map_err(|_| "--min-prefix is not a number".to_string())?;
            }
            "--max-prefix" => {
                options.max_prefix_tokens = Some(
                    value("--max-prefix")?
                        .parse()
                        .map_err(|_| "--max-prefix is not a number".to_string())?,
                );
            }
            "--prefill-chunk" => {
                let chunk: usize = value("--prefill-chunk")?
                    .parse()
                    .map_err(|_| "--prefill-chunk is not a number".to_string())?;
                options.prefill_plan = RanPlan {
                    chunk,
                    merged: false,
                };
                if options.prefill_plan == RanPlan::default() {
                    // explicit default: leave plans empty (ran_at defaults to it)
                }
            }
            "--layers" => {
                options.layers = Some(
                    value("--layers")?
                        .parse()
                        .map_err(|_| "--layers is not a number".to_string())?,
                );
            }
            "--indexer-ratio" => {
                options.indexer_ratio = value("--indexer-ratio")?
                    .parse()
                    .map_err(|_| "--indexer-ratio is not a number".to_string())?;
            }
            "--ring-layers" => {
                options.ring_layers = Some(
                    value("--ring-layers")?
                        .parse()
                        .map_err(|_| "--ring-layers is not a number".to_string())?,
                );
            }
            "--require-ring" => options.require_ring = true,
            "--allow-windowed-head" => options.allow_windowed_head = true,
            "--verify-digests" => verify_digests = true,
            "--dry-run" => dry_run = true,
            "--limit" => {
                limit = Some(
                    value("--limit")?
                        .parse()
                        .map_err(|_| "--limit is not a number".to_string())?,
                );
            }
            "--only" => {
                only.extend(
                    value("--only")?
                        .split(',')
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                        .map(str::to_owned),
                );
            }
            "--max-bytes" => max_bytes = Some(parse_size(&value("--max-bytes")?)?),
            "--floor-bytes" => floor_bytes = parse_size(&value("--floor-bytes")?)?,
            "--ram-bytes" => ram_bytes = parse_size(&value("--ram-bytes")?)?,
            other => return Err(format!("unknown argument {other:?} (try --help)")),
        }
    }
    options.acceptance.capabilities_required = capabilities;
    options.verify_blob_digests = verify_digests;
    options.limit = limit;
    options.only_entries = only;
    let model = model.ok_or("--model is required")?;
    if options.acceptance.model_path.is_none() {
        options.acceptance.model_path = Some(model.clone());
    }
    options.target_model = model;
    if options.acceptance.policy_fingerprint.is_none()
        && options.acceptance.trunk_fingerprint.is_none()
    {
        eprintln!(
            "warning: no --policy-fingerprint or --trunk-fingerprint; importing rows from every \
             Python policy into Rust's coarse `template` identity (see PYTHON_SSD_MIGRATION.md)"
        );
    }
    let source = match source {
        Some(path) => path,
        None => default_python_store_dir().ok_or("no HOME for the Python store; pass --from")?,
    };
    let target = match target {
        Some(path) => path,
        None => StoreConfig::default_dir().ok_or("no HOME for the Rust store; pass --to")?,
    };
    let source_store = PythonStore::open(&source)
        .map_err(|error| format!("opening {}: {error}", source.display()))?;
    println!(
        "Python store: {} ({} entries, format {})",
        source.display(),
        source_store.len().map_err(|error| error.to_string())?,
        mtplx_bank::python::PYTHON_FORMAT_VERSION
    );
    if dry_run {
        let report = source_store
            .validate_all(&options)
            .map_err(|error| error.to_string())?;
        print_report(&report);
        return Ok(exit_for(&report));
    }
    let config = StoreConfig {
        dir: target.clone(),
        max_bytes,
        floor_bytes,
        ram_bytes,
    };
    let (mut store, reconcile) = mtplx_bank::Store::open(config, now_seconds())
        .map_err(|error| format!("opening Rust store {}: {error}", target.display()))?;
    if reconcile.archived.is_some() || reconcile.dropped_rows > 0 {
        println!(
            "Rust store reconcile: archived {:?}, dropped rows {}, removed blobs {}, temps {}",
            reconcile.archived,
            reconcile.dropped_rows,
            reconcile.removed_blobs,
            reconcile.removed_temps
        );
    }
    let report =
        import_store(&source_store, &mut store, &options).map_err(|error| error.to_string())?;
    print_report(&report);
    Ok(exit_for(&report))
}

fn note_suffix(notes: &[String]) -> String {
    if notes.is_empty() {
        String::new()
    } else {
        format!(" [{}]", notes.join("; "))
    }
}

fn print_report(report: &mtplx_bank::PythonImportReport) {
    for entry in &report.entries {
        match &entry.outcome {
            PythonEntryOutcome::Imported {
                rust_id,
                new_bytes,
                reused_bytes,
                evicted,
            } => println!(
                "imported {} -> {} (prefix {}, new {}, reused {}, evicted {}){}",
                entry.entry_id,
                rust_id,
                entry.prefix_len,
                new_bytes,
                reused_bytes,
                evicted.len(),
                note_suffix(&entry.notes)
            ),
            PythonEntryOutcome::AlreadyStored { rust_id } => {
                println!("already stored {} -> {}", entry.entry_id, rust_id)
            }
            PythonEntryOutcome::Validated => {
                println!(
                    "valid {} (prefix {}, {} bytes){}",
                    entry.entry_id,
                    entry.prefix_len,
                    entry.nbytes,
                    note_suffix(&entry.notes)
                )
            }
            PythonEntryOutcome::Skipped { reason } => {
                println!(
                    "skipped {} (prefix {}): {}",
                    entry.entry_id, entry.prefix_len, reason
                )
            }
            PythonEntryOutcome::Invalid { reason } => {
                println!(
                    "INVALID {} (prefix {}): {}",
                    entry.entry_id, entry.prefix_len, reason
                )
            }
        }
    }
    println!("{}", report.summary());
}

fn exit_for(report: &mtplx_bank::PythonImportReport) -> ExitCode {
    if report.invalid > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}

fn now_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}
