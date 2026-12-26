//! Paired timing of the block lane's context copy: the instrument that
//! measures whether drafting from the prompt is faster than the drafter's own
//! drafts, in one process with the copy on and off, run after run in
//! alternating order, because the machine's load drifts. Each recorded run is
//! a fresh block lane over one prompt of the results file `mtplx-rs parity`
//! reads, checked token for token against a one-token greedy reference, and
//! the report keeps the tokens per second, the verify and copy counts and the
//! per-round ratio of the copy-on speed over the copy-off one, with its median
//! and quartiles. A measuring instrument, not a check of speed: the numbers
//! read one machine on one day, and nothing here serves.
//!
//! ```text
//! MTPLX_COPY_TIMING_PACK=<pack> MTPLX_COPY_TIMING_PROMPTS=<file> cargo test --release -p mtplx-engine context_copy_timing -- --ignored --nocapture
//! ```
//!
//! Optional switches: `MTPLX_COPY_TIMING_ROUNDS` (the recorded rounds per
//! prompt and width, default 5), `MTPLX_COPY_TIMING_TOKENS` (the token budget,
//! default 768), `MTPLX_COPY_TIMING_WIDTHS` (a comma list of verify widths,
//! default `4,8`) and `MTPLX_COPY_TIMING_OUT` (a path the JSON report is
//! written to). A value that does not parse is an error naming the variable,
//! and the tool sets no environment variable itself.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{ContextCopy, CopyStats};
use crate::{Engine, Generation, LaneMode, Sampler, SamplingParams};

/// The instrument's results: every fallible step ends in an error naming what
/// failed.
type Outcome<T = ()> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// Which arm of the pair a run is: the context copy on or off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Arm {
    On,
    Off,
}

impl Arm {
    /// The context copy mode `self` runs with.
    const fn context_copy(self) -> ContextCopy {
        match self {
            Self::On => ContextCopy::On,
            Self::Off => ContextCopy::Off,
        }
    }
}

impl std::fmt::Display for Arm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::On => f.write_str("on"),
            Self::Off => f.write_str("off"),
        }
    }
}

/// What the environment asks for, with the defaults.
#[derive(Serialize)]
struct Settings {
    pack: PathBuf,
    prompts: PathBuf,
    out: Option<PathBuf>,
    rounds: usize,
    tokens: usize,
    widths: Vec<usize>,
}

/// The environment the tool reads; no pack means no run.
fn settings() -> Outcome<Option<Settings>> {
    let Some(pack) = std::env::var_os("MTPLX_COPY_TIMING_PACK") else {
        return Ok(None);
    };
    let Some(prompts) = std::env::var_os("MTPLX_COPY_TIMING_PROMPTS") else {
        return Err("MTPLX_COPY_TIMING_PROMPTS must name the prompts file".into());
    };
    let rounds = positive("MTPLX_COPY_TIMING_ROUNDS", 5)?;
    let tokens = positive("MTPLX_COPY_TIMING_TOKENS", 768)?;
    let widths = widths()?;
    let out = std::env::var_os("MTPLX_COPY_TIMING_OUT").map(PathBuf::from);
    Ok(Some(Settings {
        pack: PathBuf::from(pack),
        prompts: PathBuf::from(prompts),
        out,
        rounds,
        tokens,
        widths,
    }))
}

/// A positive whole number from the environment: `default` when unset, and a
/// value that does not parse, or is zero, an error naming the variable.
fn positive(name: &str, default: usize) -> Outcome<usize> {
    let Ok(value) = std::env::var(name) else {
        return Ok(default);
    };
    let parsed: usize = value
        .trim()
        .parse()
        .map_err(|e| format!("{name}: {value}: {e}"))?;
    if parsed == 0 {
        return Err(format!("{name}: {value} is not positive").into());
    }
    Ok(parsed)
}

/// A comma list of positive widths, default `4,8`; an item that does not parse
/// is an error naming the variable.
fn widths() -> Outcome<Vec<usize>> {
    let value = std::env::var("MTPLX_COPY_TIMING_WIDTHS").unwrap_or_else(|_| "4,8".to_owned());
    value
        .split(',')
        .map(|item| {
            let item = item.trim();
            let parsed: usize = item
                .parse()
                .map_err(|e| format!("MTPLX_COPY_TIMING_WIDTHS: {item}: {e}"))?;
            if parsed == 0 {
                return Err(format!("MTPLX_COPY_TIMING_WIDTHS: {item} is not positive").into());
            }
            Ok(parsed)
        })
        .collect()
}

/// One case of a prompts file: its name and its prompt ids.
#[derive(Deserialize)]
struct Case {
    name: String,
    prompt_ids: Vec<i64>,
}

/// A prompts file: the stop ids it decoded with and its cases, as the results
/// file `mtplx-rs parity` reads. Other keys are ignored.
#[derive(Deserialize)]
struct Prompts {
    #[serde(default)]
    stop_token_ids: Option<Vec<i64>>,
    results: Vec<Case>,
}

/// Read and parse the prompts file at `path`.
fn read_prompts(path: &Path) -> Outcome<Prompts> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let prompts: Prompts =
        serde_json::from_str(&text).map_err(|e| format!("parsing {}: {e}", path.display()))?;
    Ok(prompts)
}

/// One recorded run's numbers, as the report keeps them: no prompt ids and no
/// generated ids.
#[derive(Serialize)]
struct RunEntry {
    /// The prompt's name.
    prompt: String,
    width: usize,
    mode: Arm,
    round: usize,
    /// The tokens the run generated.
    tokens: usize,
    decode_seconds: f64,
    tokens_per_second: f64,
    verify_calls: u64,
    drafted_tokens: u64,
    accepted_drafts: u64,
    draft_seconds: f64,
    verify_seconds: f64,
    /// The context copy's counts, `None` with copying off.
    context_copy: Option<CopyStats>,
}

/// One run whose tokens left the one-token reference's, and where.
#[derive(Serialize)]
struct Difference {
    prompt: String,
    width: usize,
    mode: Arm,
    round: usize,
    /// The first position where the run's tokens differ from the reference's.
    position: usize,
}

/// The whole run's report, written to `MTPLX_COPY_TIMING_OUT` when set: the
/// settings, the memory caps, every recorded run and the identity differences.
#[derive(Serialize)]
struct Report {
    settings: Settings,
    memory: crate::memory::MemoryCaps,
    runs: Vec<RunEntry>,
    differences: Vec<Difference>,
}

/// One generation of `prompt` on a fresh block lane of `width`, with the
/// context copy in `arm`, run to its end.
fn run_block(
    engine: &Engine,
    prompt: &[i64],
    width: usize,
    arm: Arm,
    settings: &Settings,
    stop_ids: &BTreeSet<i64>,
) -> Outcome<Generation> {
    let mut lane = engine
        .start_lane(
            prompt,
            settings.tokens,
            stop_ids.clone(),
            false,
            LaneMode::Block {
                width,
                sampler: None,
                draft_temperature: 1.0,
            },
        )?
        .with_context_copy(arm.context_copy());
    engine.run_lane(&mut lane, &mut |_| true, &mut |_, _| {})?;
    Ok(lane.into_generation())
}

/// The one-token greedy reference's tokens and decode speed: the identity every
/// block run is checked against, on the same budget and stop ids.
fn run_reference(
    engine: &Engine,
    prompt: &[i64],
    settings: &Settings,
    stop_ids: &BTreeSet<i64>,
) -> Outcome<(Vec<i64>, f64)> {
    let mut lane = engine.start_lane(
        prompt,
        settings.tokens,
        stop_ids.clone(),
        false,
        LaneMode::OneToken(Sampler::new(SamplingParams::greedy())),
    )?;
    engine.run_lane(&mut lane, &mut |_| true, &mut |_, _| {})?;
    let generation = lane.into_generation();
    let speed = speed_of(&generation);
    Ok((generation.tokens, speed))
}

/// The run's decode speed: `(tokens - 1) / decode_seconds`, the decode seconds
/// running from the first token, so the steps they price are the tokens after
/// it.
fn speed_of(generation: &Generation) -> f64 {
    let decoded = generation.tokens.len().saturating_sub(1);
    f64::from(u32::try_from(decoded).unwrap_or(u32::MAX)) / generation.decode_seconds
}

/// Every prompt's warmup, reference and recorded rounds, in order: the report's
/// runs and the identity differences. The warmup is one unrecorded run per
/// prompt, width and mode, to compile and warm; the reference is the one-token
/// greedy decode every block run is checked against; each recorded round runs
/// the pair with the copy on and off, swapping which goes first each round.
fn run_all(
    engine: &Engine,
    settings: &Settings,
    cases: &[Case],
    stop_ids: &BTreeSet<i64>,
) -> Outcome<(Vec<RunEntry>, Vec<Difference>)> {
    let mut runs = Vec::new();
    let mut differences = Vec::new();
    for case in cases {
        for &width in &settings.widths {
            for arm in [Arm::On, Arm::Off] {
                run_block(engine, &case.prompt_ids, width, arm, settings, stop_ids)?;
            }
        }
        let (reference, reference_speed) =
            run_reference(engine, &case.prompt_ids, settings, stop_ids)?;
        for &width in &settings.widths {
            let mut width_runs = Vec::new();
            for round in 0..settings.rounds {
                let order = if round % 2 == 0 {
                    [Arm::On, Arm::Off]
                } else {
                    [Arm::Off, Arm::On]
                };
                for arm in order {
                    let generation =
                        run_block(engine, &case.prompt_ids, width, arm, settings, stop_ids)?;
                    if let Some(position) = first_difference(&generation.tokens, &reference) {
                        differences.push(Difference {
                            prompt: case.name.clone(),
                            width,
                            mode: arm,
                            round,
                            position,
                        });
                    }
                    width_runs.push(entry(case, width, arm, round, &generation));
                }
            }
            print_summary(case, width, &width_runs, reference_speed);
            runs.extend(width_runs);
        }
    }
    Ok((runs, differences))
}

/// One recorded run as the report's entry: its numbers and the speculation's
/// counts, and no ids.
fn entry(case: &Case, width: usize, arm: Arm, round: usize, generation: &Generation) -> RunEntry {
    let stats = generation.speculation.as_deref();
    RunEntry {
        prompt: case.name.clone(),
        width,
        mode: arm,
        round,
        tokens: generation.tokens.len(),
        decode_seconds: generation.decode_seconds,
        tokens_per_second: speed_of(generation),
        verify_calls: stats.map_or(0, |stats| stats.verify_calls),
        drafted_tokens: stats.map_or(0, |stats| stats.drafted_tokens),
        accepted_drafts: stats.map_or(0, |stats| stats.accepted_drafts),
        draft_seconds: stats.map_or(0.0, |stats| stats.draft_seconds),
        verify_seconds: stats.map_or(0.0, |stats| stats.verify_seconds),
        context_copy: stats.and_then(|stats| stats.context_copy.clone()),
    }
}

/// The first position where `got` differs from `want`: the first differing id,
/// or the shorter one's length when one is a prefix of the other; `None` when
/// they are equal.
fn first_difference(got: &[i64], want: &[i64]) -> Option<usize> {
    if let Some(position) = got.iter().zip(want).position(|(a, b)| a != b) {
        return Some(position);
    }
    (got.len() != want.len()).then_some(got.len().min(want.len()))
}

/// The median and the two quartiles of the per-round `on / off` ratios of the
/// paired speeds, by the index rule the verify-step timing uses: the sorted
/// ratios indexed `(len - 1) * q / 4`. Needs at least one pair.
fn ratio_summary(on: &[f64], off: &[f64]) -> (f64, f64, f64) {
    let mut ratios: Vec<f64> = on.iter().zip(off).map(|(on, off)| on / off).collect();
    ratios.sort_by(f64::total_cmp);
    let at = |q: usize| ratios[(ratios.len() - 1) * q / 4];
    (at(1), at(2), at(3))
}

/// The middle sample, or the midpoint of the two middles.
fn median(samples: &[f64]) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        f64::midpoint(sorted[mid - 1], sorted[mid])
    }
}

/// A count as a float, saturating far past any real count.
fn count(n: u64) -> f64 {
    u32::try_from(n).map_or(f64::from(u32::MAX), f64::from)
}

/// One `(prompt, width)` block's lines: each arm's median tokens per second,
/// one line with the median and the quartiles of the per-round ratio of the
/// copy-on speed over the copy-off one, the rounds the copy was faster in, the
/// tokens per verify call of each arm and the copy counts of the last copy-on
/// run, and the one-token reference's speed.
fn print_summary(case: &Case, width: usize, runs: &[RunEntry], reference_speed: f64) {
    let speeds = |arm: Arm| -> Vec<f64> {
        runs.iter()
            .filter(|run| run.mode == arm)
            .map(|run| run.tokens_per_second)
            .collect()
    };
    let on_speeds = speeds(Arm::On);
    let off_speeds = speeds(Arm::Off);
    let (q1, median_ratio, q3) = ratio_summary(&on_speeds, &off_speeds);
    let faster = on_speeds
        .iter()
        .zip(&off_speeds)
        .filter(|(on, off)| on > off)
        .count();
    let per_call = |arm: Arm| -> f64 {
        let (tokens, calls): (u64, u64) =
            runs.iter()
                .filter(|run| run.mode == arm)
                .fold((0, 0), |(tokens, calls), run| {
                    (
                        tokens.saturating_add(u64::try_from(run.tokens).unwrap_or(u64::MAX)),
                        calls.saturating_add(run.verify_calls),
                    )
                });
        count(tokens) / count(calls)
    };
    let copies = runs
        .iter()
        .rfind(|run| run.mode == Arm::On)
        .and_then(|run| run.context_copy.as_ref());
    println!("{} width {width} ({} rounds):", case.name, on_speeds.len());
    println!("  on:  median {:.2} tok/s", median(&on_speeds));
    println!("  off: median {:.2} tok/s", median(&off_speeds));
    println!(
        "  ratio on/off: median {median_ratio:.3} (quartiles {q1:.3} to {q3:.3}), on \
         faster in {faster} of {} rounds; tokens per verify call on {:.2}, off {:.2}; \
         last on run: {}",
        on_speeds.len(),
        per_call(Arm::On),
        per_call(Arm::Off),
        copies.map_or_else(
            || "no copy counts".to_owned(),
            |copies| format!(
                "probes {}, hits {}, rounds {}, drafted {}, accepted {}, full blocks {}, \
                 promotions {}",
                copies.probes,
                copies.hits,
                copies.rounds,
                copies.drafted_tokens,
                copies.accepted_drafts,
                copies.full_blocks,
                copies.promotions
            ),
        )
    );
    println!("  one-token reference: {reference_speed:.2} tok/s");
}

/// The failure listing every run that left the reference.
fn identity_error(differences: &[Difference]) -> String {
    let listing: Vec<String> = differences
        .iter()
        .map(|difference| {
            format!(
                "{} width {} {} round {} at position {}",
                difference.prompt,
                difference.width,
                difference.mode,
                difference.round,
                difference.position
            )
        })
        .collect();
    format!(
        "identity: {} recorded runs differ from the one-token reference: {}",
        differences.len(),
        listing.join("; ")
    )
}

/// Write the report as pretty JSON at `path`.
fn write_report(report: &Report, path: &Path) -> Outcome {
    let document = serde_json::to_string_pretty(report).map_err(|e| format!("the report: {e}"))?;
    std::fs::write(path, format!("{document}\n"))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    println!("wrote {}", path.display());
    Ok(())
}

/// The instrument's run: the settings from the environment, the engine with
/// the block drafter, one prompt block after another, the JSON report when
/// `MTPLX_COPY_TIMING_OUT` names a path, and the identity failure listing every
/// run that left the reference.
#[test]
#[ignore = "loads a pack; timing on an idle GPU"]
fn context_copy_timing() -> Outcome {
    let Some(settings) = settings()? else {
        println!("skipped: set MTPLX_COPY_TIMING_PACK");
        return Ok(());
    };
    let caps = crate::memory::apply();
    println!("memory caps: {caps:?}");
    let mut engine = Engine::load(&settings.pack)?;
    engine.enable_block_drafter()?;
    let prompts = read_prompts(&settings.prompts)?;
    let stop_ids = prompts.stop_token_ids.map_or_else(
        || engine.stop_ids().clone(),
        |ids| ids.into_iter().collect(),
    );
    let (runs, differences) = run_all(&engine, &settings, &prompts.results, &stop_ids)?;
    let report = Report {
        settings,
        memory: caps,
        runs,
        differences,
    };
    if let Some(path) = &report.settings.out {
        write_report(&report, path)?;
    }
    if !report.differences.is_empty() {
        return Err(identity_error(&report.differences).into());
    }
    Ok(())
}

/// The ratio summary on five hand-written pairs: the ratios 2.0, 0.5, 1.5, 1.0
/// and 2.0 sort to 0.5, 1.0, 1.5, 2.0, 2.0, and `(len - 1) * q / 4` picks the
/// entries 1.0, 1.5 and 2.0.
#[test]
fn the_ratio_summary_reads_five_pairs() {
    let on = [2.0, 1.0, 1.5, 1.0, 3.0];
    let off = [1.0, 2.0, 1.0, 1.0, 1.5];
    assert_eq!(ratio_summary(&on, &off), (1.0, 1.5, 2.0));
}
