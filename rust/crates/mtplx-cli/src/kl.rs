//! `mtplx-rs kl`: the KL gate of phase 5 item 9, `causal` SDPA against the
//! boolean mask array (the stock arm), in one process on one loaded model.
//!
//! For each prompt of a results file both arms prefill in the engine's
//! chunks (at their prefill width [`Engine::prefill_width`], the last prompt
//! token held back), each in its own cache: the stock arm under
//! `CausalSdpa::force(false)`, the causal arm under `CausalSdpa::force(true)`,
//! which takes `causal` wherever this GPU's rule (`mtplx_qwen4::causal`)
//! allows. The stock arm then decodes
//! greedily and the causal arm is fed the stock arm's tokens, so every step
//! compares the two arms' next-token distributions on the same context:
//! KL(stock ‖ causal) in float32 over the whole vocabulary, and whether the
//! argmaxes agree. A decode step is one row, which both arms attend alike,
//! so the steps measure what the prefill's attention left in the cache.
//!
//! With `--time-repeats N` it then times each arm's first token N times
//! (prefill and the first step, from a fresh cache, evaluated), alternating
//! which arm goes first, and reports each prefill chunk's seconds. Both arms
//! run under one memory setting: `MTPLX_MEMORY_LIMIT_BYTES` when it is set,
//! else MLX's default limit, and nothing wired (a test copy beside
//! production).

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use clap::Args;
use mtplx_engine::memory::parse_size;
use mtplx_engine::{Engine, next_end, prefill_width_from_env};
use mtplx_mlx::mlx_rs::memory::{memory_limit, set_memory_limit, set_wired_limit};
use mtplx_mlx::mlx_rs::nn::log_softmax;
use mtplx_mlx::mlx_rs::ops::indexing::{argmax, topk};
use mtplx_mlx::mlx_rs::ops::{exp, max, min, sum};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_qwen4::{Cache, CausalSdpa, Model};
use serde::Serialize;

use crate::parity::{Prompt, read_prompts};

#[derive(Args)]
pub struct KlArgs {
    /// The model pack directory.
    #[arg(long)]
    pack: PathBuf,
    /// A results file (`reference.py --out` or `mtplx-rs parity --out`)
    /// whose prompts to run; its generated tokens are not used.
    #[arg(long)]
    prompts: PathBuf,
    /// Only these cases (repeatable); default every case in the file.
    #[arg(long = "case")]
    cases: Vec<String>,
    /// Most tokens the stock arm decodes per case.
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Time each arm's first token this many times per case (0: no timing).
    #[arg(long, default_value_t = 0)]
    time_repeats: usize,
    /// Write the report as JSON here.
    #[arg(long)]
    json_out: Option<PathBuf>,
}

/// One case's comparison.
#[derive(Debug, Serialize)]
struct CaseKl {
    name: String,
    prompt_tokens: usize,
    steps: usize,
    kl_mean: f64,
    kl_max: f64,
    kl_max_step: usize,
    /// Steps whose argmaxes agree.
    argmax_agree: usize,
    /// The first step whose argmaxes differ: the step, each arm's argmax and
    /// the stock arm's top-1 minus top-2 log-probability there.
    #[serde(skip_serializing_if = "Option::is_none")]
    first_disagreement: Option<Disagreement>,
    /// Each step's KL, in nats.
    kl: Vec<f64>,
    /// The stock arm's greedy tokens: the mask-array path the switch leaves
    /// on when unset, for a check against a recorded stock reference.
    stock_tokens: Vec<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timing: Option<Timing>,
}

#[derive(Debug, Serialize)]
struct Disagreement {
    step: usize,
    stock: u32,
    causal: u32,
    stock_margin: f32,
}

/// Both arms' first-token times.
#[derive(Debug, Serialize)]
struct Timing {
    stock: ArmTiming,
    causal: ArmTiming,
}

/// One arm's first-token seconds, per repeat and their median, and its
/// prefill chunks' seconds per repeat (the last entry is the first step).
#[derive(Debug, Serialize)]
struct ArmTiming {
    first_token: Vec<f64>,
    median: f64,
    chunks: Vec<Vec<f64>>,
}

impl ArmTiming {
    /// From each repeat's first-token seconds and chunk seconds.
    fn new(runs: Vec<(f64, Vec<f64>)>) -> Self {
        let (first_token, chunks): (Vec<_>, Vec<_>) = runs.into_iter().unzip();
        Self {
            median: median(&first_token),
            first_token,
            chunks,
        }
    }
}

#[derive(Debug, Serialize)]
struct Report {
    pack: String,
    max_tokens: usize,
    /// MLX's memory limit for the run, and whether it came from
    /// `MTPLX_MEMORY_LIMIT_BYTES` (`env`) or MLX's default (`mlx`).
    memory_limit_bytes: usize,
    memory_limit_source: &'static str,
    /// MLX's wired limit for the run: always 0.
    wired_limit_bytes: usize,
    cases: Vec<CaseKl>,
    /// Over every step of every case.
    kl_mean: f64,
    kl_max: f64,
    steps: usize,
    argmax_agree: usize,
}

/// A test copy's memory: MLX's memory limit from `MTPLX_MEMORY_LIMIT_BYTES`
/// when it is set, else MLX's own default, and a wired limit of 0 whatever
/// `MTPLX_WIRED_LIMIT_BYTES` says (the engine's caps read `0` there as unset
/// and wire their default, 60% of the RAM). Returns the memory limit and its
/// source.
fn test_copy_memory() -> Result<(usize, &'static str)> {
    let from_env = std::env::var("MTPLX_MEMORY_LIMIT_BYTES")
        .ok()
        .as_deref()
        .and_then(parse_size);
    if let Some(limit) = from_env {
        set_memory_limit(usize::try_from(limit)?)?;
    }
    set_wired_limit(0)?;
    Ok((
        memory_limit()?,
        if from_env.is_some() { "env" } else { "mlx" },
    ))
}

/// Run `f` with `causal` allowed (`on`) or not, on this thread.
fn arm<T>(on: bool, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let _choice = CausalSdpa::force(on);
    f()
}

/// Prefill `prompt` but its last token into `cache`, chunk by chunk as an
/// engine lane does (`lane.rs`, with its default PLE lookahead: the next
/// chunk's n-gram rows load while this chunk runs), evaluating each chunk;
/// return each chunk's seconds.
fn prefill(model: &Model, prompt: &[i64], cache: &mut Cache) -> Result<Vec<f64>> {
    let width = prefill_width_from_env();
    let body = prompt.len() - 1;
    let mut seconds = Vec::new();
    let mut start = 0;
    while start < body {
        let end = next_end(start, body, width, |_| true).end;
        if start == 0 {
            model.prefetch_ple(&[], &prompt[..end]);
        }
        let ahead = next_end(end, body, width, |_| true).end;
        let ahead = if ahead == body { prompt.len() } else { ahead };
        model.prefetch_ple(&prompt[..end], &prompt[end..ahead]);
        let started = Instant::now();
        model.forward(&[prompt[start..end].to_vec()], cache, None)?;
        cache.eval()?;
        seconds.push(started.elapsed().as_secs_f64());
        start = end;
    }
    Ok(seconds)
}

/// One token's forward: its logits `[1, 1, vocab]`, unevaluated.
fn step(model: &Model, token: i64, cache: &mut Cache) -> Result<Array> {
    model
        .forward(&[vec![token]], cache, Some(1))?
        .context("the model returned no logits")
}

/// The float32 log-probabilities of logits `[1, 1, vocab]`, flattened.
fn log_probs(logits: &Array) -> Result<Array> {
    Ok(log_softmax(
        logits.as_dtype(Dtype::Float32)?.reshape(&[-1])?,
        -1,
    )?)
}

/// Compare both arms on one prompt.
fn compare_case(
    model: &Model,
    case: &Prompt,
    max_tokens: usize,
    stop_ids: &BTreeSet<i64>,
) -> Result<CaseKl> {
    let prompt = &case.ids;
    let mut stock = model.new_cache();
    let mut causal = model.new_cache();
    arm(false, || prefill(model, prompt, &mut stock))?;
    arm(true, || prefill(model, prompt, &mut causal))?;
    let mut token = prompt[prompt.len() - 1];
    let mut kl = Vec::new();
    let mut argmax_agree = 0;
    let mut first_disagreement = None;
    let mut stock_tokens = Vec::new();
    for index in 0..max_tokens {
        let stock_lp = log_probs(&arm(false, || step(model, token, &mut stock))?)?;
        let causal_lp = log_probs(&arm(true, || step(model, token, &mut causal))?)?;
        let divergence = sum(
            exp(&stock_lp)?.multiply(stock_lp.subtract(&causal_lp)?)?,
            None,
        )?;
        let stock_top = argmax(&stock_lp, None)?;
        let causal_top = argmax(&causal_lp, None)?;
        let best_two = topk(&stock_lp, 2)?;
        let margin = max(&best_two, None)?.subtract(min(&best_two, None)?)?;
        eval([&divergence, &stock_top, &causal_top, &margin])?;
        stock.eval()?;
        causal.eval()?;
        kl.push(f64::from(divergence.try_item_exact::<f32>()?));
        let (stock_id, causal_id) = (
            stock_top.try_item_exact::<u32>()?,
            causal_top.try_item_exact::<u32>()?,
        );
        if stock_id == causal_id {
            argmax_agree += 1;
        } else if first_disagreement.is_none() {
            first_disagreement = Some(Disagreement {
                step: index,
                stock: stock_id,
                causal: causal_id,
                stock_margin: margin.try_item_exact::<f32>()?,
            });
        }
        token = i64::from(stock_id);
        stock_tokens.push(token);
        if stop_ids.contains(&token) {
            break;
        }
    }
    let (kl_max_step, kl_max) = kl
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0));
    Ok(CaseKl {
        name: case.name.clone(),
        prompt_tokens: prompt.len(),
        steps: kl.len(),
        kl_mean: mean(&kl),
        kl_max,
        kl_max_step,
        argmax_agree,
        first_disagreement,
        kl,
        stock_tokens,
        timing: None,
    })
}

/// One arm's first token from a fresh cache: each chunk's seconds and the
/// first step's, and the total.
fn first_token(model: &Model, prompt: &[i64], on: bool) -> Result<(f64, Vec<f64>)> {
    arm(on, || {
        let started = Instant::now();
        let mut cache = model.new_cache();
        let mut chunks = prefill(model, prompt, &mut cache)?;
        let stepped = Instant::now();
        let logits = step(model, prompt[prompt.len() - 1], &mut cache)?;
        eval([&logits])?;
        chunks.push(stepped.elapsed().as_secs_f64());
        Ok((started.elapsed().as_secs_f64(), chunks))
    })
}

fn time_case(model: &Model, prompt: &[i64], repeats: usize) -> Result<Timing> {
    let mut stock = Vec::new();
    let mut causal = Vec::new();
    for repeat in 0..repeats {
        // Alternate which arm goes first.
        for on in [repeat % 2 == 1, repeat % 2 == 0] {
            let run = first_token(model, prompt, on)?;
            if on {
                causal.push(run);
            } else {
                stock.push(run);
            }
        }
    }
    Ok(Timing {
        stock: ArmTiming::new(stock),
        causal: ArmTiming::new(causal),
    })
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let count = u32::try_from(values.len()).map_or_else(|_| f64::from(u32::MAX), f64::from);
    values.iter().sum::<f64>() / count
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    match sorted.len() {
        0 => 0.0,
        n if n % 2 == 1 => sorted[n / 2],
        n => f64::midpoint(sorted[n / 2 - 1], sorted[n / 2]),
    }
}

pub fn run(args: &KlArgs) -> Result<()> {
    let (prompts, _) = read_prompts(&args.prompts, &args.cases)?;
    let cases: Vec<Prompt> = prompts
        .into_iter()
        .filter(|case| !case.ids.is_empty())
        .collect();
    if cases.is_empty() {
        bail!("{} has no case to run", args.prompts.display());
    }
    let (memory_limit_bytes, memory_limit_source) = test_copy_memory()?;
    eprintln!("memory limit {memory_limit_bytes} bytes ({memory_limit_source}), wired limit 0");
    let started = Instant::now();
    let engine =
        Engine::load(&args.pack).with_context(|| format!("loading {}", args.pack.display()))?;
    eprintln!("loaded in {:.1}s", started.elapsed().as_secs_f64());
    let model = engine.model();
    let mut results = Vec::new();
    for case in &cases {
        let mut result = compare_case(model, case, args.max_tokens, engine.stop_ids())?;
        if args.time_repeats > 0 {
            result.timing = Some(time_case(model, &case.ids, args.time_repeats)?);
        }
        let disagreement = result.first_disagreement.as_ref().map_or_else(
            || "none".to_owned(),
            |d| {
                format!(
                    "step {} ({} vs {}, stock margin {:.4})",
                    d.step, d.stock, d.causal, d.stock_margin
                )
            },
        );
        eprintln!(
            "{}: {} prompt tokens, {} steps, KL mean {:.3e} max {:.3e} (step {}), argmax agree {}/{}, first disagreement {disagreement}",
            result.name,
            result.prompt_tokens,
            result.steps,
            result.kl_mean,
            result.kl_max,
            result.kl_max_step,
            result.argmax_agree,
            result.steps
        );
        if let Some(timing) = &result.timing {
            eprintln!(
                "  first token: stock {:.3}s, causal {:.3}s (medians of {})",
                timing.stock.median, timing.causal.median, args.time_repeats
            );
        }
        results.push(result);
    }
    let every: Vec<f64> = results
        .iter()
        .flat_map(|case| case.kl.iter().copied())
        .collect();
    let report = Report {
        pack: args.pack.display().to_string(),
        max_tokens: args.max_tokens,
        memory_limit_bytes,
        memory_limit_source,
        wired_limit_bytes: 0,
        kl_mean: mean(&every),
        kl_max: every.iter().copied().fold(0.0, f64::max),
        steps: every.len(),
        argmax_agree: results.iter().map(|case| case.argmax_agree).sum(),
        cases: results,
    };
    eprintln!(
        "all: {} steps, KL mean {:.3e} max {:.3e}, argmax agree {}/{}",
        report.steps, report.kl_mean, report.kl_max, report.argmax_agree, report.steps
    );
    if let Some(path) = &args.json_out {
        std::fs::write(path, serde_json::to_string_pretty(&report)? + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}
