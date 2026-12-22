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

use anyhow::{Context as _, Result, anyhow, bail};
use clap::Args;
use mtplx_engine::memory::parse_size;
use mtplx_engine::{
    Engine, Sampler, SamplingParams, acceptance_probability, next_end, prefill_width_from_env,
    residual_distribution,
};
use mtplx_mlx::mlx_rs::memory::{memory_limit, set_memory_limit, set_wired_limit};
use mtplx_mlx::mlx_rs::nn::log_softmax;
use mtplx_mlx::mlx_rs::ops::indexing::{argmax, topk};
use mtplx_mlx::mlx_rs::ops::{concatenate, exp, max, min, sum};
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
    /// Which gate to run. `causal` is the phase 5 item 9 comparison (the
    /// default, so recorded runs keep their meaning). `chain` is the
    /// distributional gate for `--sampled-speculation`.
    #[arg(long, value_enum, default_value_t = KlGate::Causal)]
    gate: KlGate,
    /// Chain gate: how many times to replay one round's accept/resample at each
    /// step. Host arithmetic only, so it is cheap and can be large.
    #[arg(long, default_value_t = 50_000)]
    trials: usize,
    /// Chain gate: the request's own sampling parameters, which define the
    /// target `p` the round must reproduce. The defaults are production's
    /// 1.0 / 0.95 / 20. Raising temperature and top-k is how to get more steps
    /// whose target actually has spread: at production's settings most rows
    /// collapse to one token, and a one-hot row passes under any rule.
    #[arg(long, default_value_t = 1.0_f32)]
    temperature: f32,
    #[arg(long, default_value_t = 0.95_f32)]
    top_p: f32,
    #[arg(long, default_value_t = 20)]
    top_k: usize,
    /// Chain gate: the draft sampler's temperature, which is all a pairwise
    /// drafter's `q` row sees. Production serves 1.0.
    #[arg(long, default_value_t = 1.0)]
    draft_temperature: f64,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum KlGate {
    Causal,
    Chain,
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

/// One step's chain comparison: the target's own distribution against the
/// empirical marginal of the port's chain round on that exact pair.
#[derive(Debug, Serialize)]
struct StepChain {
    step: usize,
    /// Ids the target's processed distribution holds.
    atoms: usize,
    /// The target's most likely token, and how much mass it carries.
    top_token: i64,
    top_mass: f64,
    /// What the drafter offered, and the accept ratio of the token it drew.
    drafted: i64,
    accept: f64,
    /// KL(target || empirical) in nats, and Pearson's statistic over the union
    /// of the two supports with its degrees of freedom and upper-tail p.
    kl: f64,
    chi2: f64,
    df: usize,
    p_value: f64,
}

#[derive(Debug, Serialize)]
struct CaseChain {
    name: String,
    prompt_tokens: usize,
    steps: usize,
    trials: usize,
    kl_mean: f64,
    kl_max: f64,
    worst_step: usize,
    /// Smallest upper-tail p over the steps: how far from "this is sampling
    /// noise" the least convincing step was.
    min_p_value: f64,
    steps_detail: Vec<StepChain>,
}

/// Draw an id from a sparse distribution with one uniform in [0, 1).
///
/// Gate scaffolding, not the served path: it exists so the trial loop does not
/// need `Distribution::draw`, which is private to the engine on purpose.
fn draw_from(ids: &[u32], probs: &[f64], uniform: f64) -> i64 {
    let mut cut = 0.0;
    for (&id, &p) in ids.iter().zip(probs) {
        cut += p;
        if uniform < cut {
            return i64::from(id);
        }
    }
    i64::from(*ids.last().unwrap_or(&0))
}

/// `mtplx_rational`'s regularised upper incomplete gamma Q(a, x), the tail of a
/// chi-square with `2a` degrees of freedom at `2x`.
///
/// Series for `x < a + 1` and a modified continued fraction otherwise, both
/// summed to a relative 1e-14, which is what a p-value near a threshold needs.
fn gamma_upper(shape: f64, value: f64) -> f64 {
    if value <= 0.0 {
        return 1.0;
    }
    if value < shape + 1.0 {
        let mut sum = 1.0 / shape;
        let mut term = sum;
        for n in 1..500 {
            term *= value / (shape + f64::from(n));
            sum += term;
            if term.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        let lower = sum * (-value + shape * value.ln() - lgamma(shape)).exp();
        return 1.0 - lower;
    }
    let tiny = 1e-300f64;
    let mut b = value + 1.0 - shape;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for n in 1..500 {
        let nf = f64::from(n);
        let an = -nf * (nf - shape);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() < 1e-14 {
            break;
        }
    }
    (-value + shape * value.ln() - lgamma(shape)).exp() * h
}

/// `ln Gamma(x)` for `x > 0` by Lanczos with g = 7 and nine coefficients:
/// `Gamma(x + 1) = sqrt(2 pi) t^(x+1/2) e^-t A(x)` with `t = x + g + 1/2`, so
/// `ln Gamma(x)` is that minus `ln x`. Only `x >= 0.5` occurs here, since a
/// chi-square's shape is `df / 2` with `df >= 1`.
fn lgamma(x: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_168_358_97,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_731_489_733_3e-7,
    ];
    let shifted = x + 7.5;
    let mut series = COEFFICIENTS[0];
    for (index, &value) in COEFFICIENTS.iter().enumerate().skip(1) {
        series += value / (x + f64::from(u32::try_from(index).unwrap_or(0)));
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * shifted.ln() - shifted + series.ln()
        - x.ln()
}

/// Upper-tail probability of a chi-square statistic with `df` degrees of freedom.
fn chi_square_p(stat: f64, df: usize) -> f64 {
    if df == 0 || stat <= 0.0 {
        return 1.0;
    }
    let degrees = f64::from(u32::try_from(df).unwrap_or(u32::MAX));
    gamma_upper(degrees / 2.0, stat / 2.0).clamp(0.0, 1.0)
}

/// One case's chain gate.
///
/// Each step takes the target's own processed distribution `p` (the served law,
/// from `Sampler::row_distributions`) and the drafter's proposal row `q` (from
/// `block_propose_sampled`), both on the real model, then replays one round's
/// decision `trials` times in host arithmetic: draw the draft token from `q`,
/// keep it with the port's `acceptance_probability`, otherwise draw the port's
/// `residual_distribution`. The emitted token's histogram is then tested against
/// `p`.
///
/// Not circular: `p` reaches the comparison without passing through the accept
/// ratio or the residual, so a wrong ratio, a mis-normalised residual, or a row
/// read from the wrong position moves the histogram and shows up. And a closed
/// form would prove nothing — `min(p,q) + max(p-q,0) = p` is algebra, so the
/// statistic has to come from actually drawing.
fn chain_case(
    model: &Model,
    case: &Prompt,
    max_tokens: usize,
    trials: usize,
    draft_temperature: f64,
    sampling: SamplingParams,
    seed: u64,
) -> Result<CaseChain> {
    let mut cache = model.new_cache();
    let mut ring = model.new_draft_ring()?;
    // The lane's own entry. Every prefill chunk contributes taps, they concatenate
    // along the token axis, and one observe at the ring's start feeds it the whole
    // prompt; proposing without that asks the drafter about a context it never saw.
    cache.set_capture(true);
    let mut collected = Vec::new();
    let width = prefill_width_from_env();
    let body = case.ids.len().saturating_sub(1);
    let mut start = 0;
    while start < body {
        let end = next_end(start, body, width, |_| true).end;
        let (_none, chunk) =
            model.forward_tapped(&[case.ids[start..end].to_vec()], &mut cache, None)?;
        collected.push(chunk);
        cache.eval()?;
        start = end;
    }
    let last = *case.ids.last().ok_or_else(|| anyhow!("an empty case"))?;
    let (logits, tail) = model.forward_tapped(&[vec![last]], &mut cache, Some(1))?;
    let mut logits = logits.ok_or_else(|| anyhow!("the model returned no logits"))?;
    collected.push(tail);
    let prompt_taps = concatenate(&collected.iter().collect::<Vec<&Array>>(), 1)?;
    let at_start = ring.end();
    model.block_observe(&mut ring, &prompt_taps, at_start)?;
    eval([&logits, &prompt_taps])?;

    let mut sampler = Sampler::new(sampling);
    let mut stream = SplitMix::new(seed);
    let mut token = last;
    let mut detail = Vec::new();
    for index in 0..max_tokens {
        let mut rows = sampler.row_distributions(&logits, 1)?;
        let p = rows.pop().ok_or_else(|| anyhow!("no target row"))?;
        // One draft is all this gate reads below, so ask the proposal for one
        // row instead of the drafter's whole block.
        let (drafts, q_rows) =
            model.block_propose_sampled(&ring, token, 1, draft_temperature, &mut || {
                stream.next_unit()
            })?;
        let q = q_rows
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("no draft row"))?;
        // The residual depends only on (`p`, `q`), so one build serves every trial.
        let counts = replay_round(&p, &q, trials, &mut stream);
        let (kl, chi2, df, p_value) = goodnes_of_fit(&counts, &p, trials);
        let drafted = drafts.first().copied().unwrap_or(-1);
        let top = p.ids().first().copied().map_or(0, i64::from);
        detail.push(StepChain {
            step: index,
            atoms: p.ids().len(),
            top_token: top,
            top_mass: p.probability(top),
            drafted,
            accept: acceptance_probability(&p, &q, drafted),
            kl,
            chi2,
            df,
            p_value,
        });
        // Walk on the reference path: the next token is the target's own draw.
        token = draw_from(p.ids(), p.probs(), stream.next_unit());
        let position = cache.offset();
        let (again, step_taps) = model.forward_tapped(&[vec![token]], &mut cache, Some(1))?;
        logits = again.ok_or_else(|| anyhow!("the model returned no logits"))?;
        model.block_observe(&mut ring, &step_taps, position)?;
        eval([&logits, &step_taps])?;
    }
    let kl_max_step = detail
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.kl.total_cmp(&b.1.kl))
        .map_or(0, |(at, _)| at);
    Ok(CaseChain {
        name: case.name.clone(),
        prompt_tokens: case.ids.len(),
        steps: detail.len(),
        trials,
        kl_mean: mean(&detail.iter().map(|step| step.kl).collect::<Vec<_>>()),
        kl_max: detail.get(kl_max_step).map_or(0.0, |step| step.kl),
        worst_step: kl_max_step,
        min_p_value: detail.iter().map(|step| step.p_value).fold(1.0, f64::min),
        steps_detail: detail,
    })
}

/// Replay one chain round's decision `trials` times on a fixed `(p, q)` pair and
/// histogram the emitted token.
///
/// The residual is built once because it depends only on the pair, not on which
/// draft was drawn — which is also why a mis-scaled residual moves every atom.
fn replay_round(
    p: &mtplx_engine::Distribution,
    q: &mtplx_qwen4::DraftRow,
    trials: usize,
    stream: &mut SplitMix,
) -> std::collections::BTreeMap<i64, u64> {
    let residual = residual_distribution(p, q);
    let mut counts: std::collections::BTreeMap<i64, u64> = std::collections::BTreeMap::new();
    for _ in 0..trials {
        let drafted = draw_from(q.ids(), q.probs(), stream.next_unit());
        let held = if stream.next_unit() < acceptance_probability(p, q, drafted) {
            drafted
        } else {
            draw_from(residual.ids(), residual.probs(), stream.next_unit())
        };
        *counts.entry(held).or_insert(0) += 1;
    }
    counts
}

/// Pearson's statistic and KL between a histogram and the distribution it should
/// have come from, over the union of both supports.
fn goodnes_of_fit(
    counts: &std::collections::BTreeMap<i64, u64>,
    p: &mtplx_engine::Distribution,
    trials: usize,
) -> (f64, f64, usize, f64) {
    let drawn = f64::from(u32::try_from(trials).unwrap_or(u32::MAX));
    let union: std::collections::BTreeSet<i64> = counts
        .keys()
        .copied()
        .chain(p.ids().iter().copied().map(i64::from))
        .collect();
    let mut kl = 0.0;
    let mut chi = 0.0;
    for &atom in &union {
        let seen = f64::from(u32::try_from(counts.get(&atom).copied().unwrap_or(0)).unwrap_or(0));
        // A pseudocount of half a trial keeps the logarithm finite on atoms
        // either side never drew; out of fifty thousand trials it is not large
        // enough to manufacture or hide a failure.
        let want = p.probability(atom) + 0.5 / drawn;
        let got = seen / drawn + 0.5 / drawn;
        kl += want * (want / got).ln();
        let pooled = (seen + drawn * p.probability(atom)) / (2.0 * drawn);
        let expect = pooled * drawn;
        if expect > 0.0 {
            let gap = seen - expect;
            chi += gap * gap / expect;
        }
    }
    let df = union.len().saturating_sub(1);
    (kl, chi, df, chi_square_p(chi, df))
}

/// A deterministic stream for the gate's draws, so a run repeats exactly.
struct SplitMix(u64);

impl SplitMix {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mixed = z ^ (z >> 31);
        f64::from((mixed >> 32) as u32) / 4_294_967_296.0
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
    if matches!(args.gate, KlGate::Chain) {
        return run_chain(args);
    }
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

/// The chain gate's aggregate figures, and the verdict word.
///
/// One-hot rows pass under any rule — a target with one token to emit gives the
/// round nothing to get wrong — so the verdict is scored only on steps whose
/// target holds at least three tokens, and the coverage is reported next to it so
/// a reader can see how much of the run carried any power.
fn chain_summary(results: &[CaseChain]) -> ChainSummary {
    let every_step: Vec<&StepChain> = results
        .iter()
        .flat_map(|case| case.steps_detail.iter())
        .collect();
    let kl_values: Vec<f64> = every_step.iter().map(|step| step.kl).collect();
    let informative: Vec<&StepChain> = every_step
        .iter()
        .copied()
        .filter(|step| step.atoms >= 3)
        .collect();
    let informative_p = informative
        .iter()
        .map(|step| step.p_value)
        .fold(1.0f64, f64::min);
    let verdict = if informative.is_empty() {
        "no power: no step had a target with three or more tokens"
    } else if informative_p > 0.001 {
        "distribution-preserving"
    } else {
        "moved"
    };
    ChainSummary {
        steps: every_step.len(),
        kl_mean: mean(&kl_values),
        kl_max: kl_values.iter().copied().fold(0.0, f64::max),
        min_p_value: every_step
            .iter()
            .map(|step| step.p_value)
            .fold(1.0f64, f64::min),
        informative: informative.len(),
        informative_min_p_value: informative_p,
        informative_max_kl: informative
            .iter()
            .map(|step| step.kl)
            .fold(0.0f64, f64::max),
        verdict,
    }
}

/// What `chain_summary` computed, so the verdict's coverage travels with it.
struct ChainSummary {
    steps: usize,
    kl_mean: f64,
    kl_max: f64,
    min_p_value: f64,
    informative: usize,
    informative_min_p_value: f64,
    informative_max_kl: f64,
    verdict: &'static str,
}

/// The chain gate's whole run: one model, the drafter attached to it, every case
/// compared, and a verdict line that says which way it went.
fn run_chain(args: &KlArgs) -> Result<()> {
    let (prompts, _) = read_prompts(&args.prompts, &args.cases)?;
    let cases: Vec<Prompt> = prompts.into_iter().filter(|c| !c.ids.is_empty()).collect();
    if cases.is_empty() {
        bail!("{} has no case to run", args.prompts.display());
    }
    let (memory_limit_bytes, memory_limit_source) = test_copy_memory()?;
    eprintln!("memory limit {memory_limit_bytes} bytes ({memory_limit_source}), wired limit 0");
    let started = Instant::now();
    let (mut model, _report) =
        Model::load(&args.pack).with_context(|| format!("loading {}", args.pack.display()))?;
    model
        .attach_block_drafter(&args.pack)
        .with_context(|| format!("attaching the drafter in {}", args.pack.display()))?;
    eprintln!(
        "loaded with the block drafter in {:.1}s (block size {:?})",
        started.elapsed().as_secs_f64(),
        model.block_size()
    );
    let sampling = SamplingParams {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        seed: Some(20_261_219),
    };
    let mut results = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let result = chain_case(
            &model,
            case,
            args.max_tokens,
            args.trials,
            args.draft_temperature,
            sampling,
            0x4D54_504C_5800_0000 + u64::try_from(index).unwrap_or(0),
        )?;
        eprintln!(
            "{}: {} prompt tokens, {} steps of {} trials, KL mean {:.3e} max {:.3e} \
             (step {}), smallest chi-square p {:.3e}",
            result.name,
            result.prompt_tokens,
            result.steps,
            result.trials,
            result.kl_mean,
            result.kl_max,
            result.worst_step,
            result.min_p_value
        );
        results.push(result);
    }
    let summary = chain_summary(&results);
    let report = serde_json::json!({
        "pack": args.pack.display().to_string(),
        "gate": "chain",
        "trials": args.trials,
        "max_tokens": args.max_tokens,
        "draft_temperature": args.draft_temperature,
        "sampling": {"temperature": args.temperature, "top_p": args.top_p,
                     "top_k": args.top_k},
        "memory_limit_bytes": memory_limit_bytes,
        "memory_limit_source": memory_limit_source,
        "steps": summary.steps,
        "kl_mean": summary.kl_mean,
        "kl_max": summary.kl_max,
        "min_p_value": summary.min_p_value,
        "steps_informative": summary.informative,
        "informative_min_p_value": summary.informative_min_p_value,
        "informative_max_kl": summary.informative_max_kl,
        "verdict": summary.verdict,
        "cases": results,
    });
    eprintln!(
        "informative (>=3 atoms): {}/{} steps, max KL {:.3e}, smallest p {:.4e}",
        summary.informative,
        summary.steps,
        summary.informative_max_kl,
        summary.informative_min_p_value
    );
    eprintln!(
        "all: {} steps, KL mean {:.3e} max {:.3e}, smallest p {:.3e} => {}",
        summary.steps, summary.kl_mean, summary.kl_max, summary.min_p_value, summary.verdict
    );
    if let Some(path) = &args.json_out {
        std::fs::write(path, serde_json::to_string_pretty(&report)? + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{SplitMix, chi_square_p, draw_from, goodnes_of_fit, lgamma, replay_round};
    use mtplx_engine::Distribution;
    use mtplx_qwen4::DraftRow;
    use std::collections::BTreeMap;

    fn dist(ids: &[u32], probs: &[f64]) -> Distribution {
        Distribution::from_rows(ids, probs)
    }

    #[test]
    fn lgamma_matches_the_gamma_function() {
        for (x, want) in [
            (0.5_f64, 0.572_364_942_924_769_9),
            (1.0, 0.0),
            (2.5, 0.284_682_870_473_816_3),
            (5.0, 3.178_053_830_347_945_8),
            (10.0, 12.801_827_480_081_47),
        ] {
            let gap = (lgamma(x) - want).abs();
            assert!(gap < 1e-9, "lgamma({x}) = {}, off by {gap:e}", lgamma(x));
        }
    }

    #[test]
    fn the_chi_square_tail_matches_the_published_critical_values() {
        // The 0.05 upper-tail cutoffs, one per degree of freedom.
        for (df, critical) in [
            (1, 3.841_459),
            (2, 5.991_465),
            (3, 7.814_728),
            (5, 11.070_498),
        ] {
            let p = chi_square_p(critical, df);
            assert!((p - 0.05).abs() < 1e-4, "df {df} at {critical} gives p {p}");
        }
        // And a far tail: df 5 at 20.515 is the 0.001 point.
        let tight = chi_square_p(20.515, 5);
        assert!(
            (tight - 0.001).abs() < 1e-4,
            "df 5 at 20.515 gives p {tight}"
        );
        assert!(
            chi_square_p(0.0, 5) > 0.999_999,
            "no deviation is maximal agreement"
        );
    }

    #[test]
    fn draw_from_walks_the_cumulative() {
        let ids = [3u32, 4, 5];
        let probs = [0.5, 0.3, 0.2];
        assert_eq!(draw_from(&ids, &probs, 0.0), 3);
        assert_eq!(draw_from(&ids, &probs, 0.49), 3);
        assert_eq!(draw_from(&ids, &probs, 0.5), 4);
        assert_eq!(draw_from(&ids, &probs, 0.79), 4);
        assert_eq!(draw_from(&ids, &probs, 0.95), 5);
        assert_eq!(
            draw_from(&ids, &probs, 1.5),
            5,
            "past the end is the last atom"
        );
    }

    /// The gate has to be able to fail. A statistic that stays quiet whatever the
    /// round does would certify any lane, so this replays a correct round, a round
    /// that always keeps the draft, and a round whose residual is the target
    /// renormalised rather than the difference — and requires the first to pass and
    /// the other two to be rejected.
    #[test]
    fn the_statistic_fires_on_a_round_that_is_wrong() {
        let trials = 50_000usize;
        let p = dist(&[1, 2, 3, 4], &[0.5, 0.25, 0.15, 0.1]);
        // A proposal that overlaps partly and also offers a token p never will.
        let q = DraftRow::from_probs(vec![1, 3, 5], vec![0.2, 0.6, 0.2]);

        let good = replay_round(&p, &q, trials, &mut SplitMix::new(7));
        let (kl, chi, df, p_value) = goodnes_of_fit(&good, &p, trials);
        assert!(
            p_value > 0.001,
            "a correct round was rejected: KL {kl:e} chi2 {chi:.1} df {df} p {p_value:.2e}"
        );
        assert!(!good.contains_key(&5), "p offers no mass on token 5");

        // Always accept: the marginal becomes q, which is a different distribution.
        let mut always: BTreeMap<i64, u64> = BTreeMap::new();
        let mut stream = SplitMix::new(11);
        for _ in 0..trials {
            *always
                .entry(draw_from(q.ids(), q.probs(), stream.next_unit()))
                .or_insert(0) += 1;
        }
        let (_kl2, _chi2, _df2, p2) = goodnes_of_fit(&always, &p, trials);
        assert!(p2 < 1e-12, "an always-accept round slipped through: p {p2}");
        assert!(
            always.contains_key(&5),
            "the wrong lane must leak q's extra atom"
        );

        // Reject-with-the-target instead of the residual: over-weights what q
        // already covered, which is the classic way this lane is wrong.
        let mut biased: BTreeMap<i64, u64> = BTreeMap::new();
        let mut stream = SplitMix::new(13);
        for _ in 0..trials {
            let drafted = draw_from(q.ids(), q.probs(), stream.next_unit());
            let held = if stream.next_unit() < mtplx_engine::acceptance_probability(&p, &q, drafted)
            {
                drafted
            } else {
                draw_from(p.ids(), p.probs(), stream.next_unit())
            };
            *biased.entry(held).or_insert(0) += 1;
        }
        let (_kl3, _chi3, df3, p3) = goodnes_of_fit(&biased, &p, trials);
        assert!(
            p3 < 1e-12,
            "a target-resample round slipped through: p {p3}, df {df3}"
        );
    }

    #[test]
    fn the_stream_is_deterministic_and_spreads() {
        let a: Vec<f64> = (0..64)
            .scan(SplitMix::new(3), |s, _| Some(s.next_unit()))
            .collect();
        let b: Vec<f64> = (0..64)
            .scan(SplitMix::new(3), |s, _| Some(s.next_unit()))
            .collect();
        assert_eq!(a, b, "the same seed must repeat exactly");
        assert!(a.iter().all(|&v| (0.0..1.0).contains(&v)));
        let mean = a.iter().sum::<f64>() / 64.0;
        assert!((mean - 0.5).abs() < 0.15, "uniform mean {mean}");
    }
}
