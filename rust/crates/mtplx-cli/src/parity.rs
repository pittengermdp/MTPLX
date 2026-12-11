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
use mtplx_engine::{Engine, FinishReason, TopLogits};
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
                // The reference keeps the last row only: `[vocab]`.
                let vocab = array.shape()[array.ndim() - 1];
                match array.reshape(&[-1, vocab]).and_then(|rows| {
                    let last = rows.shape()[0] - 1;
                    rows.take_axis(Array::from_int(last), 0)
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

pub fn run(args: &ParityArgs) -> Result<()> {
    let reference = read_document(&args.reference)?;
    let started = Instant::now();
    let engine =
        Engine::load(&args.pack).with_context(|| format!("loading {}", args.pack.display()))?;
    eprintln!("loaded in {:.1}s", started.elapsed().as_secs_f64());
    let defaults: Vec<i64> = engine.stop_ids().iter().copied().collect();
    let stop_ids: BTreeSet<i64> = match &reference.stop_token_ids {
        Some(ids) => {
            if *ids != defaults {
                eprintln!(
                    "note: the reference stops on {ids:?}; the pack's defaults here are {defaults:?}"
                );
            }
            ids.iter().copied().collect()
        }
        None => engine.stop_ids().clone(),
    };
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
        let generation = engine.generate_greedy_observed(
            &case.prompt_ids,
            args.max_tokens,
            &stop_ids,
            args.trace,
            &mut |_| true,
            &mut |name, array| {
                if let Some(dumper) = &mut dumper {
                    dumper.observe(name, array);
                }
            },
        )?;
        let seconds = t0.elapsed().as_secs_f64();
        if let Some(mut dumper) = dumper {
            dumper.flush();
            if let Some(error) = dumper.error {
                return Err(error.context("writing layer dumps"));
            }
        }
        let kept = strip_terminal_stop(&generation.tokens, &stop_ids);
        eprintln!(
            "{}: {} tokens in {seconds:.1}s",
            case.name,
            generation.tokens.len()
        );
        results.push(CaseResult {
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
            trace: args.trace.then_some(generation.trace),
        });
    }
    if results.is_empty() {
        bail!("the reference has no decoded case to run");
    }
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
    Ok(())
}
