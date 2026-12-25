//! Parity against `rust/tools/parity/reference.py`.
//!
//! `parity` decodes the prompt ids a Python reference file recorded (so the
//! model is checked apart from the chat-template encoder) and writes its
//! results in the reference's layout, with the same optional top-5 trace and
//! per-forward layer dumps. `compare` lines the two files up case by case.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use clap::Args;
use mtplx_engine::{Engine, FinishReason, GenerateOptions, SpecStats, TopLogits};
use mtplx_mlx::mlx_rs::Array;
use serde::{Deserialize, Serialize};

use crate::strip_terminal_stop;

#[derive(Args)]
pub struct ParityArgs {
    /// The model pack directory.
    #[arg(long)]
    pack: PathBuf,
    /// The Python reference file (`reference.py --out`).
    #[arg(long)]
    reference: PathBuf,
    /// Where to write the Rust results.
    #[arg(long)]
    out: PathBuf,
    /// Most tokens to generate per case.
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Record the top-5 logits of each step.
    #[arg(long)]
    trace: bool,
    /// Write per-forward layer dumps of `--dump-case` here.
    #[arg(long, requires = "dump_case")]
    dump_dir: Option<PathBuf>,
    /// The case to dump.
    #[arg(long)]
    dump_case: Option<String>,
    /// Forwards to dump.
    #[arg(long, default_value_t = 4)]
    dump_forwards: usize,
    /// Only these cases (repeatable); default every case the reference decoded.
    #[arg(long = "case")]
    cases: Vec<String>,
    /// Decode with MTP drafts of up to this many tokens a round (0: one
    /// token at a time). With `--trace`, each token's top 5 come from the
    /// verify row that produced it. With dumps, the trunk's forwards (prefill
    /// and verify) are dumped; the head's are not.
    #[arg(long, default_value_t = 0)]
    mtp_depth: usize,
    /// Decode with block-drafter rounds that verify this many rows (0: off).
    /// Traces as `--mtp-depth` does. Not with `--mtp-depth` or dumps.
    #[arg(long, default_value_t = 0, conflicts_with_all = ["dump_dir", "mtp_depth"])]
    block_width: usize,
}

#[derive(Args)]
pub struct CompareArgs {
    /// The Python reference file.
    #[arg(long)]
    reference: PathBuf,
    /// The Rust results file.
    #[arg(long)]
    candidate: PathBuf,
    /// Also write the report as JSON here.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

/// One case of a results file, Python's or Rust's.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CaseResult {
    name: String,
    prompt_ids: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    output_ids: Option<Vec<i64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    trace: Option<Vec<TopLogits>>,
    /// The speculation statistics of a speculative decode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    speculation: Option<serde_json::Value>,
}

/// A results file.
#[derive(Debug, Serialize, Deserialize)]
struct Document {
    #[serde(default)]
    environment: BTreeMap<String, String>,
    #[serde(default)]
    installed: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stop_token_ids: Option<Vec<i64>>,
    results: Vec<CaseResult>,
}

fn read_document(path: &Path) -> Result<Document> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

/// A case's name and prompt ids.
pub(crate) struct Prompt {
    pub(crate) name: String,
    pub(crate) ids: Vec<i64>,
}

/// The prompts of a results file (only the cases named in `only`, unless it
/// is empty) and the stop ids the file decoded with, if it says.
pub(crate) fn read_prompts(
    path: &Path,
    only: &[String],
) -> Result<(Vec<Prompt>, Option<Vec<i64>>)> {
    let document = read_document(path)?;
    let prompts: Vec<Prompt> = document
        .results
        .into_iter()
        .filter(|case| only.is_empty() || only.contains(&case.name))
        .map(|case| Prompt {
            name: case.name,
            ids: case.prompt_ids,
        })
        .collect();
    if let Some(missing) = only
        .iter()
        .find(|name| !prompts.iter().any(|prompt| &prompt.name == *name))
    {
        bail!("{} has no case {missing}", path.display());
    }
    Ok((prompts, document.stop_token_ids))
}

/// Saves the observed arrays of each forward, as the Python recorder does.
struct Dumper {
    dir: PathBuf,
    max_forwards: usize,
    index: usize,
    current: Option<Vec<(String, Array)>>,
    error: Option<anyhow::Error>,
}

impl Dumper {
    fn observe(&mut self, name: &str, array: &Array) {
        if name == "input_ids" {
            self.flush();
            if self.index < self.max_forwards {
                self.current = Some(Vec::new());
            }
        }
        if let Some(current) = &mut self.current {
            let array = if name == "logits" {
                // The reference keeps the last row as `logits`, `[vocab]`, and
                // every row of a multi-row forward (a verify) as `logits_rows`.
                let vocab = array.shape()[array.ndim() - 1];
                match array.reshape(&[-1, vocab]).and_then(|rows| {
                    let count = rows.shape()[0];
                    if count > 1 {
                        current.push(("logits_rows".to_owned(), rows.clone()));
                    }
                    rows.take_axis(Array::from_int(count - 1), 0)
                }) {
                    Ok(row) => row,
                    Err(error) => {
                        self.error.get_or_insert(error.into());
                        return;
                    }
                }
            } else {
                array.clone()
            };
            current.push((name.to_owned(), array));
        }
    }

    fn flush(&mut self) {
        let Some(current) = self.current.take() else {
            return;
        };
        let path = self
            .dir
            .join(format!("forward_{:03}.safetensors", self.index));
        let saved =
            Array::save_safetensors(current.iter().map(|(k, v)| (k.as_str(), v)), None, &path);
        if let Err(error) = saved {
            self.error
                .get_or_insert_with(|| anyhow::anyhow!("{}: {error}", path.display()));
        }
        self.index += 1;
    }
}

/// Load the pack, with the drafter `args` asks for.
fn load_engine(args: &ParityArgs) -> Result<Engine> {
    let started = Instant::now();
    let mut engine =
        Engine::load(&args.pack).with_context(|| format!("loading {}", args.pack.display()))?;
    let mut head_unread = Vec::new();
    if args.mtp_depth > 0 {
        head_unread = engine.enable_mtp().context("loading the MTP head")?;
    }
    if args.block_width > 0 {
        engine
            .enable_block_drafter()
            .context("loading the block drafter")?;
    }
    eprintln!("loaded in {:.1}s", started.elapsed().as_secs_f64());
    let (trunk, full, head) = engine.qsa_indexers();
    let head = match head {
        Some(true) => ", the MTP head's: yes",
        Some(false) => ", the MTP head's: no",
        None => "",
    };
    eprintln!("QSA indexers: {trunk} of {full} full-attention layers{head}");
    eprintln!("exact glue: {}", engine.model().glue());
    eprintln!("unread tensors: {}", listing(engine.unread_tensors()));
    for verdict in mtplx_engine::recurrence_verdicts() {
        eprintln!("{verdict}");
    }
    if args.mtp_depth > 0 {
        eprintln!("unread MTP head tensors: {}", listing(&head_unread));
    }
    Ok(engine)
}

/// `names` for a load report: how many, then each of them.
fn listing(names: &[String]) -> String {
    if names.is_empty() {
        "none".into()
    } else {
        format!("{} ({})", names.len(), names.join(", "))
    }
}

/// The stop ids the reference decoded with, or the pack's defaults.
fn reference_stop_ids(reference: &Document, engine: &Engine) -> BTreeSet<i64> {
    let defaults: Vec<i64> = engine.stop_ids().iter().copied().collect();
    match &reference.stop_token_ids {
        Some(ids) => {
            if *ids != defaults {
                eprintln!(
                    "note: the reference stops on {ids:?}; the pack's defaults here are {defaults:?}"
                );
            }
            ids.iter().copied().collect()
        }
        None => engine.stop_ids().clone(),
    }
}

/// One case's result, as the reference file lays it out.
fn case_result(
    engine: &Engine,
    case: &CaseResult,
    generation: mtplx_engine::Generation,
    seconds: f64,
    stop_ids: &BTreeSet<i64>,
    trace: bool,
) -> Result<CaseResult> {
    let kept = strip_terminal_stop(&generation.tokens, stop_ids);
    let acceptance = generation
        .speculation
        .as_ref()
        .and_then(SpecStats::acceptance_rate)
        .map(|rate| format!(", acceptance {:.1}%", rate * 100.0))
        .unwrap_or_default();
    eprintln!(
        "{}: {} tokens in {seconds:.1}s{acceptance}",
        case.name,
        generation.tokens.len()
    );
    Ok(CaseResult {
        name: case.name.clone(),
        prompt_ids: case.prompt_ids.clone(),
        text: Some(engine.decode(&kept)?),
        finish_reason: Some(
            match generation.finish_reason {
                FinishReason::Stop => "stop",
                FinishReason::Length => "length",
                FinishReason::Cancelled => "cancelled",
            }
            .to_owned(),
        ),
        output_ids: Some(generation.tokens),
        seconds: Some((seconds * 1000.0).round() / 1000.0),
        trace: trace.then_some(generation.trace),
        speculation: generation
            .speculation
            .map(serde_json::to_value)
            .transpose()?,
    })
}

pub fn run(args: &ParityArgs) -> Result<()> {
    let reference = read_document(&args.reference)?;
    let engine = load_engine(args)?;
    let stop_ids = reference_stop_ids(&reference, &engine);
    if let Some(dir) = &args.dump_dir {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    let mut results = Vec::new();
    for case in &reference.results {
        let wanted = args.cases.is_empty() || args.cases.contains(&case.name);
        if !wanted || case.output_ids.is_none() {
            continue;
        }
        let mut dumper = match (&args.dump_dir, &args.dump_case) {
            (Some(dir), Some(name)) if *name == case.name => Some(Dumper {
                dir: dir.clone(),
                max_forwards: args.dump_forwards,
                index: 0,
                current: None,
                error: None,
            }),
            _ => None,
        };
        let t0 = Instant::now();
        let options = GenerateOptions {
            max_tokens: args.max_tokens,
            stop_ids: &stop_ids,
            trace: args.trace,
        };
        // A dump compares the expert block's inner values, which only the stock block has.
        let _stock = dumper
            .is_some()
            .then(|| mtplx_mlx::FusedExperts::force(false));
        let mut observe = |name: &str, array: &Array| {
            if let Some(dumper) = &mut dumper {
                dumper.observe(name, array);
            }
        };
        let generation = if args.block_width > 0 {
            engine.generate_block(&case.prompt_ids, &options, args.block_width, &mut |_| true)?
        } else if args.mtp_depth > 0 {
            engine.generate_mtp_observed(
                &case.prompt_ids,
                &options,
                args.mtp_depth,
                &mut |_| true,
                &mut observe,
            )?
        } else {
            engine.generate_greedy_observed(
                &case.prompt_ids,
                args.max_tokens,
                &stop_ids,
                args.trace,
                &mut |_| true,
                &mut observe,
            )?
        };
        let seconds = t0.elapsed().as_secs_f64();
        if let Some(mut dumper) = dumper {
            dumper.flush();
            if let Some(error) = dumper.error {
                return Err(error.context("writing layer dumps"));
            }
        }
        results.push(case_result(
            &engine, case, generation, seconds, &stop_ids, args.trace,
        )?);
    }
    if results.is_empty() {
        bail!("the reference has no decoded case to run");
    }
    let lanes = mtplx_engine::recurrence_stats();
    eprintln!(
        "GDN recurrence layer calls: stock {}, wide {}, WY-NAX {} (fallbacks: wide {}, WY-NAX {})",
        lanes.stock.calls,
        lanes.wide.calls,
        lanes.wy_nax.calls,
        lanes.wide.fallbacks,
        lanes.wy_nax.fallbacks
    );
    let document = Document {
        environment: BTreeMap::new(),
        installed: BTreeMap::new(),
        stop_token_ids: Some(stop_ids.into_iter().collect()),
        results,
    };
    std::fs::write(&args.out, serde_json::to_string_pretty(&document)? + "\n")
        .with_context(|| format!("writing {}", args.out.display()))?;
    Ok(())
}

/// How one case compares.
#[derive(Debug, Serialize)]
struct CaseReport {
    name: String,
    same_prompt: bool,
    identical: bool,
    reference_tokens: usize,
    candidate_tokens: usize,
    reference_finish: Option<String>,
    candidate_finish: Option<String>,
    /// The first generated position where the ids differ.
    first_divergence: Option<usize>,
    /// At the divergence: each side's top-5, and its top-1 minus top-2 logit.
    #[serde(skip_serializing_if = "Option::is_none")]
    divergence: Option<Divergence>,
    /// Over the agreeing prefix: the largest gap between the two sides'
    /// top-1 logits, and how many steps had a trace on both sides.
    #[serde(skip_serializing_if = "Option::is_none")]
    max_top1_logit_gap: Option<f32>,
    traced_steps: usize,
    /// Each side's accepted and drafted counts, for speculative decodes.
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_drafts: Option<(u64, u64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_drafts: Option<(u64, u64)>,
    /// Each side's generated tokens over its wall seconds (prefill included).
    #[serde(skip_serializing_if = "Option::is_none")]
    reference_tokens_per_second: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate_tokens_per_second: Option<f64>,
}

/// A count as a float, saturating far past any real count.
fn float(n: u64) -> f64 {
    u32::try_from(n).map_or(f64::from(u32::MAX), f64::from)
}

/// The accepted and drafted counts of a speculative decode.
fn draft_counts(case: &CaseResult) -> Option<(u64, u64)> {
    let stats = case.speculation.as_ref()?;
    Some((
        stats.get("accepted_drafts")?.as_u64()?,
        stats.get("drafted_tokens")?.as_u64()?,
    ))
}

fn tokens_per_second(case: &CaseResult) -> Option<f64> {
    let tokens = u64::try_from(case.output_ids.as_ref()?.len()).ok()?;
    let seconds = case.seconds.filter(|s| *s > 0.0)?;
    Some(float(tokens) / seconds)
}

fn percent(counts: Option<(u64, u64)>) -> String {
    match counts {
        Some((accepted, drafted)) if drafted > 0 => format!(
            "{:.1}% ({accepted}/{drafted})",
            100.0 * float(accepted) / float(drafted)
        ),
        _ => "n/a".to_owned(),
    }
}

fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".to_owned(), |v| format!("{v:.1}"))
}

#[derive(Debug, Serialize)]
struct Divergence {
    reference_id: i64,
    candidate_id: i64,
    reference_top: Option<TopLogits>,
    candidate_top: Option<TopLogits>,
    reference_margin: Option<f32>,
    candidate_margin: Option<f32>,
}

fn margin(top: Option<&TopLogits>) -> Option<f32> {
    let top = top?;
    Some(top.top_logits.first()? - top.top_logits.get(1)?)
}

fn compare_case(reference: &CaseResult, candidate: &CaseResult) -> CaseReport {
    let empty = Vec::new();
    let ref_ids = reference.output_ids.as_ref().unwrap_or(&empty);
    let cand_ids = candidate.output_ids.as_ref().unwrap_or(&empty);
    let first_divergence = ref_ids
        .iter()
        .zip(cand_ids)
        .position(|(a, b)| a != b)
        .or_else(|| (ref_ids.len() != cand_ids.len()).then(|| ref_ids.len().min(cand_ids.len())));
    let ref_trace = reference.trace.as_deref().unwrap_or_default();
    let cand_trace = candidate.trace.as_deref().unwrap_or_default();
    let agreeing = first_divergence.unwrap_or(ref_ids.len());
    let traced_steps = ref_trace.len().min(cand_trace.len()).min(agreeing);
    let max_top1_logit_gap = ref_trace
        .iter()
        .zip(cand_trace)
        .take(traced_steps)
        .filter_map(|(a, b)| Some((a.top_logits.first()? - b.top_logits.first()?).abs()))
        .reduce(f32::max);
    let divergence = first_divergence.and_then(|at| {
        Some(Divergence {
            reference_id: *ref_ids.get(at)?,
            candidate_id: *cand_ids.get(at)?,
            reference_top: ref_trace.get(at).cloned(),
            candidate_top: cand_trace.get(at).cloned(),
            reference_margin: margin(ref_trace.get(at)),
            candidate_margin: margin(cand_trace.get(at)),
        })
    });
    CaseReport {
        name: reference.name.clone(),
        same_prompt: reference.prompt_ids == candidate.prompt_ids,
        identical: first_divergence.is_none(),
        reference_tokens: ref_ids.len(),
        candidate_tokens: cand_ids.len(),
        reference_finish: reference.finish_reason.clone(),
        candidate_finish: candidate.finish_reason.clone(),
        first_divergence,
        divergence,
        max_top1_logit_gap,
        traced_steps,
        reference_drafts: draft_counts(reference),
        candidate_drafts: draft_counts(candidate),
        reference_tokens_per_second: tokens_per_second(reference),
        candidate_tokens_per_second: tokens_per_second(candidate),
    }
}

pub fn compare(args: &CompareArgs) -> Result<()> {
    let reference = read_document(&args.reference)?;
    let candidate = read_document(&args.candidate)?;
    let by_name: BTreeMap<&str, &CaseResult> = candidate
        .results
        .iter()
        .map(|c| (c.name.as_str(), c))
        .collect();
    let mut reports = Vec::new();
    for case in reference.results.iter().filter(|c| c.output_ids.is_some()) {
        let Some(other) = by_name.get(case.name.as_str()) else {
            println!("{}: not in the candidate file", case.name);
            continue;
        };
        let report = compare_case(case, other);
        match (&report.first_divergence, &report.divergence) {
            (None, _) => println!(
                "{}: identical, {} tokens ({}); top-1 logit gap {} over {} traced steps",
                report.name,
                report.reference_tokens,
                report.reference_finish.as_deref().unwrap_or("?"),
                report
                    .max_top1_logit_gap
                    .map_or_else(|| "n/a".to_owned(), |g| format!("{g:.4}")),
                report.traced_steps,
            ),
            (Some(at), divergence) => {
                println!(
                    "{}: diverges at token {at} of {} (reference) / {} (candidate)",
                    report.name, report.reference_tokens, report.candidate_tokens
                );
                if let Some(d) = divergence {
                    println!(
                        "  reference picked {} (margin {}), candidate picked {} (margin {})",
                        d.reference_id,
                        d.reference_margin
                            .map_or_else(|| "n/a".to_owned(), |m| format!("{m:.4}")),
                        d.candidate_id,
                        d.candidate_margin
                            .map_or_else(|| "n/a".to_owned(), |m| format!("{m:.4}")),
                    );
                }
            }
        }
        if report.reference_drafts.is_some() || report.candidate_drafts.is_some() {
            println!(
                "  acceptance: reference {}, candidate {}",
                percent(report.reference_drafts),
                percent(report.candidate_drafts)
            );
        }
        println!(
            "  tok/s (wall, prefill included): reference {}, candidate {}",
            rate(report.reference_tokens_per_second),
            rate(report.candidate_tokens_per_second)
        );
        if !report.same_prompt {
            println!("  warning: the prompt ids differ");
        }
        reports.push(report);
    }
    if let Some(path) = &args.json_out {
        std::fs::write(path, serde_json::to_string_pretty(&reports)? + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
    }
    let identical = reports.iter().filter(|r| r.identical).count();
    println!("{identical} of {} cases identical", reports.len());
    let total = |pick: fn(&CaseReport) -> Option<(u64, u64)>| {
        reports
            .iter()
            .filter_map(pick)
            .reduce(|a, b| (a.0 + b.0, a.1 + b.1))
    };
    let reference_total = total(|r| r.reference_drafts);
    let candidate_total = total(|r| r.candidate_drafts);
    if reference_total.is_some() || candidate_total.is_some() {
        println!(
            "acceptance over all cases: reference {}, candidate {}",
            percent(reference_total),
            percent(candidate_total)
        );
    }
    Ok(())
}
