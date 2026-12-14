//! Timing one greedy verify forward by kernel class: the port side of M2-1,
//! an instrument loaded by hand against a real pack. It takes one verify
//! forward apart by kernel class ([`Class`]) and times each class on its own,
//! from the same cache history, under the verify's own row-stable mode: the
//! whole forward and the six classes over interleaved rounds, graph build and
//! evaluation in milliseconds, min and median. It measures the split, not the
//! tokens a generation emits; nothing here serves.
//!
//! ```text
//! MTPLX_CLASS_TIMING_PACK=<pack> cargo test --release -p mtplx-engine verify_class_timing -- --ignored --nocapture
//! ```
//!
//! Optional switches: `MTPLX_CLASS_TIMING_HISTORY` (a comma list of history
//! lengths, default `128,2048`), `MTPLX_CLASS_TIMING_ROWS` (a comma list of
//! verify widths, default `4,8`), `MTPLX_CLASS_TIMING_ROUNDS` (the timed
//! rounds, default 30) and `MTPLX_CLASS_TIMING_JSON` (a path the report is
//! written to). The tool sets no environment variable itself.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{QuantizedRows, tensor_units};
use mtplx_qwen4::model::class_timing::{Captured, Class, Snapshot};
use mtplx_qwen4::{Cache, Model};
use serde::Serialize;

use super::{row_stable_kernels, row_stable_verify};
use crate::{Engine, Error, Result};

/// The ids the tool cycles the repository README to.
const ID_COUNT: usize = 16_384;

/// Untimed rounds before the timed ones.
const WARMUP_ROUNDS: usize = 3;

/// One of the seven timed items: the whole verify forward, or one class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Item {
    Whole,
    Class(Class),
}

impl Item {
    /// The item's short name in the report.
    const fn name(self) -> &'static str {
        match self {
            Item::Whole => "whole",
            Item::Class(class) => class.name(),
        }
    }
}

/// What the environment asks for, with the defaults.
struct Settings {
    pack: PathBuf,
    histories: Vec<i32>,
    rows: Vec<i32>,
    rounds: usize,
    json: Option<PathBuf>,
}

/// The environment the tool reads; no pack means no run.
fn settings() -> Result<Option<Settings>> {
    let Ok(pack) = std::env::var("MTPLX_CLASS_TIMING_PACK") else {
        return Ok(None);
    };
    let histories = int_list("MTPLX_CLASS_TIMING_HISTORY", "128,2048")?;
    let rows = int_list("MTPLX_CLASS_TIMING_ROWS", "4,8")?;
    let rounds = match std::env::var("MTPLX_CLASS_TIMING_ROUNDS") {
        Ok(value) => {
            let rounds: usize = value
                .trim()
                .parse()
                .map_err(|e| Error::Request(format!("MTPLX_CLASS_TIMING_ROUNDS: {value}: {e}")))?;
            if rounds == 0 {
                return Err(Error::Request(
                    "MTPLX_CLASS_TIMING_ROUNDS must be at least 1".into(),
                ));
            }
            rounds
        }
        Err(_) => 30,
    };
    let json = std::env::var("MTPLX_CLASS_TIMING_JSON")
        .ok()
        .map(PathBuf::from);
    Ok(Some(Settings {
        pack: PathBuf::from(pack),
        histories,
        rows,
        rounds,
        json,
    }))
}

/// A comma list of positive `i32`s, `default` when unset.
fn int_list(name: &str, default: &str) -> Result<Vec<i32>> {
    let value = std::env::var(name).unwrap_or_else(|_| default.to_owned());
    value
        .split(',')
        .map(|item| {
            let item = item.trim();
            let parsed: i32 = item
                .parse()
                .map_err(|e| Error::Request(format!("{name}: {item}: {e}")))?;
            if parsed <= 0 {
                return Err(Error::Request(format!("{name}: {item} is not positive")));
            }
            Ok(parsed)
        })
        .collect()
}

/// The repository README cycled to [`ID_COUNT`] ids, the tool's token source.
fn readme_ids(engine: &Engine) -> Result<Vec<i64>> {
    let readme =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../README.md"))
            .map_err(|e| Error::Request(format!("the repository README: {e}")))?;
    let ids: Vec<i64> = engine
        .tokenizer()
        .encode(readme.as_str(), false)
        .map_err(|e| Error::Tokenizer(e.to_string()))?
        .get_ids()
        .iter()
        .map(|&id| i64::from(id))
        .cycle()
        .take(ID_COUNT)
        .collect();
    if ids.len() != ID_COUNT {
        return Err(Error::Request(format!(
            "the README encoded to {} ids",
            ids.len()
        )));
    }
    Ok(ids)
}

/// One item's times over the recorded rounds, in milliseconds.
#[derive(Default)]
struct Accumulator {
    totals: Vec<f64>,
    builds: Vec<f64>,
}

/// One timed item's report entry, in milliseconds; the JSON keeps the `_ms`
/// names.
#[derive(Debug, Serialize)]
struct ItemTiming {
    #[serde(rename = "min_ms")]
    min: f64,
    #[serde(rename = "median_ms")]
    median: f64,
    #[serde(rename = "build_median_ms")]
    build_median: f64,
    #[serde(rename = "total_ms")]
    total: Vec<f64>,
}

/// The row-stable dispatch counters around the timed rounds.
#[derive(Debug, Serialize)]
struct Stats {
    kernel_calls: u64,
    row_fallbacks: u64,
    proofs_passed: u64,
    proofs_failed: u64,
}

impl Stats {
    const fn of(stats: mtplx_mlx::RowStableStats) -> Self {
        Self {
            kernel_calls: stats.kernel_calls,
            row_fallbacks: stats.row_fallbacks,
            proofs_passed: stats.proofs_passed,
            proofs_failed: stats.proofs_failed,
        }
    }
}

/// One `(history, rows)` block of the report.
#[derive(Debug, Serialize)]
struct HistoryTiming {
    history: i32,
    rows: i32,
    rounds: usize,
    items: BTreeMap<String, ItemTiming>,
    /// The sum of the disjoint classes' medians.
    sum_median_ms: f64,
    /// The sum minus the whole's median: a gap between sides is only
    /// meaningful above it.
    excess_ms: f64,
    row_stable_before: Stats,
    row_stable_after: Stats,
}

/// The whole run's report, written to `MTPLX_CLASS_TIMING_JSON` when set.
#[derive(Debug, Serialize)]
struct RunReport {
    pack: String,
    glue: String,
    kernels: String,
    tensor_units: String,
    memory: String,
    rounds: usize,
    histories: Vec<HistoryTiming>,
}

/// The timed rounds' report entries and the row-stable counters around them.
struct Timed {
    entries: BTreeMap<String, ItemTiming>,
    stats_before: Stats,
    stats_after: Stats,
}

/// What one `(history, rows)` block's timed loop runs against.
struct Round<'a> {
    model: &'a Model,
    items: &'a [Item],
    captured: &'a Captured,
    verify: &'a [i64],
    rows: i32,
    snap: &'a Snapshot,
}

/// Time one `(history, rows)` block: prefill the history, capture the verify's
/// forward, check that every replay and one whole forward reproduce its arrays
/// bit for bit, then time the whole forward and each class over interleaved
/// rounds.
fn time_history(
    model: &Model,
    ids: &[i64],
    history: i32,
    rows: i32,
    rounds: usize,
) -> Result<HistoryTiming> {
    let start =
        usize::try_from(history).map_err(|_| Error::Request(format!("history {history}")))?;
    let width = usize::try_from(rows).map_err(|_| Error::Request(format!("rows {rows}")))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| Error::Request(format!("{rows} rows at {history}")))?;
    if end > ids.len() {
        return Err(Error::Request(format!(
            "{rows} rows at {history} need {end} ids, the README cycle holds {}",
            ids.len()
        )));
    }
    let verify = ids[start..end].to_vec();

    // The history is prefilled as a prompt is, outside the verify's mode.
    let mut cache = prefill(model, &ids[..start])?;

    // The verify's own mode, held for the rest of this block.
    let Some(_row_stable) = row_stable_verify() else {
        return Err(Error::Request(
            "MTPLX_ROW_STABLE_GREEDY_VERIFY is off; the tool times the verify's own path".into(),
        ));
    };
    let kernels = row_stable_kernels();
    if kernels.quantized != QuantizedRows::Qproduct {
        return Err(Error::Request(format!(
            "the row-stable quantized kernel is {:?}, not the Qproduct the verify runs; \
             set MTPLX_ROW_STABLE_QMV and MTPLX_ROW_STABLE_QPRODUCT",
            kernels.quantized
        )));
    }

    cache.set_capture(true);
    let snap = model.snapshot(&cache);
    let capture_before = mtplx_mlx::row_stable_stats();
    let captured = model.capture(&verify, &mut cache)?;
    let capture_after = mtplx_mlx::row_stable_stats();
    if capture_after.kernel_calls <= capture_before.kernel_calls
        || capture_after.row_fallbacks != capture_before.row_fallbacks
        || capture_after.proofs_failed != capture_before.proofs_failed
    {
        return Err(Error::Request(format!(
            "the capture forward did not run row-stable: before {capture_before:?}, \
             after {capture_after:?}"
        )));
    }

    exactness(model, &captured, &snap, &mut cache, &verify, rows)?;

    let items: Vec<Item> = std::iter::once(Item::Whole)
        .chain(Class::ALL.iter().copied().map(Item::Class))
        .collect();
    let ctx = Round {
        model,
        items: &items,
        captured: &captured,
        verify: &verify,
        rows,
        snap: &snap,
    };
    let timed = time_rounds(&ctx, rounds, &mut cache)?;

    let whole_median = timed
        .entries
        .get(Item::Whole.name())
        .map_or(0.0, |entry| entry.median);
    let sum_median_ms: f64 = Class::ALL
        .iter()
        .filter(|class| class.in_sum())
        .map(|class| timed.entries[class.name()].median)
        .sum();
    Ok(HistoryTiming {
        history,
        rows,
        rounds,
        items: timed.entries,
        sum_median_ms,
        excess_ms: sum_median_ms - whole_median,
        row_stable_before: timed.stats_before,
        row_stable_after: timed.stats_after,
    })
}

/// Prefill the history in forwards of at most [`crate::PREFILL_CHUNK_ROWS`]
/// rows, no logits, each evaluated.
fn prefill(model: &Model, history: &[i64]) -> Result<Cache> {
    let mut cache = model.new_cache();
    for chunk in history.chunks(crate::PREFILL_CHUNK_ROWS) {
        model.forward(&[chunk.to_vec()], &mut cache, None)?;
        cache.eval()?;
    }
    Ok(cache)
}

/// Check that every replay reproduces the forward's own arrays bit for bit,
/// and one whole forward the capture's logits. Each starts from the cache
/// restored to `snap` (the capture leaves it where its forward did), and the
/// cache is left restored.
fn exactness(
    model: &Model,
    captured: &Captured,
    snap: &Snapshot,
    cache: &mut Cache,
    verify: &[i64],
    rows: i32,
) -> Result<()> {
    for class in Class::ALL {
        model.restore(cache, snap)?;
        let replay = model.replay(class, captured, cache)?;
        let expected = model.expected(class, captured);
        if replay.outputs.len() != expected.len() {
            return Err(Error::Request(format!(
                "{} replayed {} outputs for {} expected",
                class.name(),
                replay.outputs.len(),
                expected.len()
            )));
        }
        eval(replay.outputs.iter().chain(&replay.cache))?;
        for (index, (got, want)) in replay.outputs.iter().zip(&expected).enumerate() {
            if !same_bits(got, want)? {
                return Err(Error::Request(format!(
                    "{} replay output {index} differs from the forward's",
                    class.name()
                )));
            }
        }
    }
    model.restore(cache, snap)?;
    let logits = whole_logits(model, verify, rows, cache)?;
    if !same_bits(&logits, captured.logits())? {
        return Err(Error::Request(
            "a whole forward's logits differ from the capture's".into(),
        ));
    }
    model.restore(cache, snap)?;
    Ok(())
}

/// Warm-up rounds, then the timed rounds, items rotated by round so no item
/// always follows the same one; the row-stable counters around the timed
/// rounds come back with the entries.
fn time_rounds(ctx: &Round<'_>, rounds: usize, cache: &mut Cache) -> Result<Timed> {
    let mut accumulators: Vec<Accumulator> = (0..ctx.items.len())
        .map(|_| Accumulator::default())
        .collect();
    for round in 0..WARMUP_ROUNDS {
        run_round(ctx, cache, round, false, &mut accumulators)?;
    }
    let stats_before = mtplx_mlx::row_stable_stats();
    for round in 0..rounds {
        run_round(ctx, cache, round, true, &mut accumulators)?;
    }
    let stats_after = mtplx_mlx::row_stable_stats();
    ctx.model.restore(cache, ctx.snap)?;
    let mut entries = BTreeMap::new();
    for (position, item) in ctx.items.iter().enumerate() {
        let accumulated = &accumulators[position];
        entries.insert(
            item.name().to_owned(),
            ItemTiming {
                min: min(&accumulated.totals),
                median: median(&accumulated.totals),
                build_median: median(&accumulated.builds),
                total: accumulated.totals.clone(),
            },
        );
    }
    Ok(Timed {
        entries,
        stats_before: Stats::of(stats_before),
        stats_after: Stats::of(stats_after),
    })
}

/// One round: every item once, in the order rotated by `round` (item
/// `(round + position) % len` at position `position`, so no item always
/// follows the same one), each off a restored cache; `record` keeps the item's
/// times under its own slot.
fn run_round(
    ctx: &Round<'_>,
    cache: &mut Cache,
    round: usize,
    record: bool,
    recorded: &mut [Accumulator],
) -> Result<()> {
    for position in 0..ctx.items.len() {
        let slot = (round + position) % ctx.items.len();
        let item = ctx.items[slot];
        ctx.model.restore(cache, ctx.snap)?;
        let t0 = Instant::now();
        let (outputs, wrote) = match item {
            Item::Whole => {
                let logits = ctx
                    .model
                    .forward(&[ctx.verify.to_vec()], cache, Some(ctx.rows))?
                    .ok_or_else(|| Error::Request("the model returned no logits".into()))?;
                (vec![logits], cache.arrays().cloned().collect())
            }
            Item::Class(class) => {
                let replay = ctx.model.replay(class, ctx.captured, cache)?;
                (replay.outputs, replay.cache)
            }
        };
        let built_ms = t0.elapsed().as_secs_f64() * 1e3;
        eval(outputs.iter().chain(&wrote))?;
        let total_ms = t0.elapsed().as_secs_f64() * 1e3;
        if record {
            recorded[slot].totals.push(total_ms);
            recorded[slot].builds.push(built_ms);
        }
    }
    Ok(())
}

/// One whole verify forward, evaluated with the cache: its logits.
fn whole_logits(model: &Model, verify: &[i64], rows: i32, cache: &mut Cache) -> Result<Array> {
    let logits = model
        .forward(&[verify.to_vec()], cache, Some(rows))?
        .ok_or_else(|| Error::Request("the model returned no logits".into()))?;
    eval(std::iter::once(&logits).chain(cache.arrays()))?;
    Ok(logits)
}

/// The smallest sample.
fn min(samples: &[f64]) -> f64 {
    samples.iter().copied().fold(f64::INFINITY, f64::min)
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

/// Whether `a` and `b` have the same dtype, shape and bits in every element
/// (`-0.0` and `0.0` differ, as do two NaNs of other payloads): a private copy
/// of the `mtplx-qwen4` test helper, which this crate cannot reach.
fn same_bits(a: &Array, b: &Array) -> Result<bool> {
    if a.dtype() != b.dtype() || a.shape() != b.shape() {
        return Ok(false);
    }
    let word = match a.dtype() {
        Dtype::Bfloat16 | Dtype::Float16 => Some(Dtype::Uint16),
        Dtype::Float32 => Some(Dtype::Uint32),
        _ => None,
    };
    Ok(match word {
        Some(word) => a.view_dtype(word)?.eq_exact(b.view_dtype(word)?)?,
        None => a.eq_exact(b)?,
    })
}

/// One `(history, rows)` block of the report, as the tool prints it.
fn print_history(timing: &HistoryTiming) {
    let Some(whole) = timing.items.get(Item::Whole.name()) else {
        return;
    };
    println!(
        "{} rows at {} ({} rounds): whole {:.3} / {:.3} ms (min / median), build {:.3}",
        timing.rows, timing.history, timing.rounds, whole.min, whole.median, whole.build_median
    );
    let mut first_share = true;
    for class in Class::ALL {
        let Some(item) = timing.items.get(class.name()) else {
            continue;
        };
        let share = if class.in_sum() {
            let percent = 100.0 * item.median / whole.median;
            if first_share {
                first_share = false;
                format!("({percent:>4.1}% of whole)")
            } else {
                format!("({percent:>4.1}%)")
            }
        } else {
            "(part of moe)".to_owned()
        };
        println!(
            "  {:<12} {:>8.3} / {:>8.3} ms  build {:>6.3}  {share}",
            class.name(),
            item.min,
            item.median,
            item.build_median
        );
    }
    println!(
        "  sum of the five {:.3} ms (medians), whole {:.3}: excess {:.3} ms ({:.1}%)",
        timing.sum_median_ms,
        whole.median,
        timing.excess_ms,
        100.0 * timing.excess_ms / whole.median
    );
    println!(
        "  row-stable: kernel_calls +{}, row_fallbacks +{}, proofs_failed +{} \
         over the timed rounds",
        timing
            .row_stable_after
            .kernel_calls
            .saturating_sub(timing.row_stable_before.kernel_calls),
        timing
            .row_stable_after
            .row_fallbacks
            .saturating_sub(timing.row_stable_before.row_fallbacks),
        timing
            .row_stable_after
            .proofs_failed
            .saturating_sub(timing.row_stable_before.proofs_failed)
    );
}

/// The instrument's run: one report block per `(history, rows)`, then the JSON
/// document when `MTPLX_CLASS_TIMING_JSON` names a path.
#[test]
#[ignore = "loads a pack; timing on an idle GPU"]
fn verify_class_timing() -> Result<()> {
    let Some(settings) = settings()? else {
        println!("skipped: set MTPLX_CLASS_TIMING_PACK");
        return Ok(());
    };
    let caps = crate::memory::apply();
    println!("memory caps: {caps:?}");
    let engine = Engine::load(&settings.pack)?;
    let model = &engine.model;
    let glue = format!("{:?}", model.glue());
    let kernels = format!("{:?}", row_stable_kernels());
    let units = format!("{:?}", tensor_units());
    println!("glue: {glue}");
    println!("kernels: {kernels}");
    println!("tensor units: {units}");
    let ids = readme_ids(&engine)?;
    let mut histories = Vec::new();
    for &history in &settings.histories {
        for &rows in &settings.rows {
            let timing = time_history(model, &ids, history, rows, settings.rounds)?;
            print_history(&timing);
            histories.push(timing);
        }
    }
    if let Some(path) = &settings.json {
        let report = RunReport {
            pack: settings.pack.display().to_string(),
            glue,
            kernels,
            tensor_units: units,
            memory: format!("{caps:?}"),
            rounds: settings.rounds,
            histories,
        };
        let document = serde_json::to_string_pretty(&report)
            .map_err(|e| Error::Request(format!("the report: {e}")))?;
        std::fs::write(path, format!("{document}\n"))
            .map_err(|e| Error::Request(format!("{}: {e}", path.display())))?;
        println!("wrote {}", path.display());
    }
    Ok(())
}
