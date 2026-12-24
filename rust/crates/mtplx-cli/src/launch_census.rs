//! Per-forward launch census, counted at the port's own call sites.
//!
//! This answers one question: does the port's decode lane cost more because it dispatches **more
//! graph steps per forward** than Python does, or the same steps **more slowly**? Those need opposite
//! fixes, and served timings alone cannot tell them apart.
//!
//! The unit is the one `mtplx-mlx`'s census already keeps (`crates/mtplx-mlx/src/launches.rs`): a
//! graph step recorded at a named call site. That is deliberately *not* a Metal encoder or command
//! buffer count — MLX may batch those — and it is chosen because it is what Python reports for the
//! same work, from `mtplx/engine/runtime.py`'s `Trace.exported()["steps"]`. Both sides are therefore
//! counted in one unit without either engine growing a Metal dependency.
//!
//! ## What is measured per row
//!
//! The AR lane drains the census inside its own per-token callback, so one row is the work of the
//! forward that emitted that token. The first row also carries the prompt's prefill and is reported
//! apart rather than averaged in. The block lane has no per-round callback, so it is measured by
//! differencing two runs (one token, then N) and dividing by `SpecStats::verify_calls`, which counts
//! the trunk forwards the rounds actually made.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context as _, Result, bail};
use clap::Args;
use mtplx_engine::{Engine, GenerateOptions};
use mtplx_mlx::launches;
use serde::Serialize;

/// One census row: a forward, and what the port enqueued for it.
#[derive(Serialize)]
struct Row {
    /// Which emitted token this forward produced, 0-based.
    token: usize,
    /// Steps in this forward, including the prompt prefill in row 0.
    steps: u64,
    /// Steps per named site.
    sites: Vec<(String, u64)>,
    /// Wall milliseconds since the previous token was handed back (since generation started for
    /// row 0). One round, which is what the phase column is measured against.
    wall_ms: Option<f64>,
    /// Host milliseconds per named phase, accumulated over the same span, with the shallowest nesting
    /// the site was recorded at (0 = a top-level span of the round).
    phases: Vec<(String, f64, u64, u32)>,
}

#[derive(Args)]
pub struct LaunchCensusArgs {
    /// The model pack directory.
    #[arg(long)]
    pack: PathBuf,
    /// Decode forwards to measure. Two is the minimum: one to carry the prefill, one to be the first
    /// clean forward.
    #[arg(long, default_value_t = 8)]
    steps: usize,
    /// Prompt length in tokens. The census counts dispatches, which follow shape and lane, not which
    /// ids were chosen.
    #[arg(long, default_value_t = 64)]
    prompt_tokens: usize,
    /// Measure the block drafter at this width instead of the AR lane.
    #[arg(long, default_value_t = 0)]
    block_width: usize,
    /// Record host phase timing per round: forward, cache evaluation, sampler, steering, logprobs,
    /// the caller callback and the thermal pacing hook, beside the round's own wall time.
    #[arg(long)]
    phases: bool,
    /// Write the rows as JSON here as well as printing them.
    #[arg(long)]
    json: Option<PathBuf>,
}

/// A prompt long enough to exercise the routing, and identical every run.
fn prompt_ids(len: usize) -> Vec<i64> {
    (0..len)
        .map(|i| 100 + i64::try_from(i % 900).unwrap_or(100))
        .collect()
}

/// Steps per site, largest first, ties alphabetical.
fn sites_of(census: &launches::Census) -> Vec<(String, u64)> {
    let mut rows: Vec<(String, u64)> = census
        .rows()
        .iter()
        .map(|(site, count)| ((*site).to_string(), u64::from(*count)))
        .collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    rows
}

fn median(values: &[u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    Some(sorted[sorted.len() / 2])
}

/// The AR lane: one drained census per emitted token.
///
/// The engine's decode step samples token *i*, then launches the forward for *i+1* and only then
/// calls back, so the span between two drains is one complete round: sample, bookkeeping, the next
/// forward and its evaluation, and the pacing hook that follows the step. Draining phases in the
/// same callback as the step census is what makes `wall_ms` and the phase column add up rather than
/// merely sit beside each other.
fn ar_rows(engine: &Engine, prompt: &[i64], steps: usize, phases: bool) -> Result<Vec<Row>> {
    use mtplx_engine::phases as host;

    let stop = BTreeSet::new();
    let mut rows: Vec<Row> = Vec::new();
    let _ = launches::take();
    if phases {
        host::set_recording(true);
    }
    let started = Instant::now();
    let mut previous = started;
    engine.generate_greedy_observed(
        prompt,
        steps,
        &stop,
        false,
        &mut |token| {
            let now = Instant::now();
            let census = launches::take();
            let count = rows.len();
            rows.push(Row {
                token: count,
                steps: u64::from(census.total()),
                sites: sites_of(&census),
                wall_ms: Some(now.duration_since(previous).as_secs_f64() * 1000.0),
                phases: if phases { host::take() } else { Vec::new() },
            });
            previous = now;
            token >= 0
        },
        &mut |_, _| {},
    )?;
    if phases {
        host::set_recording(false);
    }
    Ok(rows)
}

fn report_ar(args: &LaunchCensusArgs, engine: &Engine, prompt: &[i64]) -> Result<Vec<Row>> {
    let rows = ar_rows(engine, prompt, args.steps, args.phases)?;
    if rows.len() < 2 {
        bail!(
            "the AR lane emitted {} token(s); --steps must produce at least 2 so the \
             prefill-carrying first row can be reported apart from a clean forward",
            rows.len()
        );
    }
    let decode: Vec<u64> = rows[1..]
        .iter()
        .map(|row| row.steps)
        .filter(|s| *s > 0)
        .collect();
    let skipped = rows.len() - 1 - decode.len();
    if skipped > 0 {
        println!(
            "note: {skipped} callback(s) carried no dispatch (a token emitted without a trunk \
             forward, e.g. a stop id); excluded from the per-forward figures"
        );
    }
    println!("lane: ar");
    println!(
        "first forward (prefill of {} prompt tokens plus one decode step): {} steps",
        args.prompt_tokens, rows[0].steps
    );
    if let Some(median) = median(&decode) {
        let low = decode.iter().min().copied().unwrap_or(0);
        let high = decode.iter().max().copied().unwrap_or(0);
        println!(
            "steps per AR decode forward: median {median} over {} forwards (min {low} max {high})",
            decode.len()
        );
    }
    report_phases(&rows);
    Ok(rows)
}

/// The host half of the picture: what a decode round's wall time was made of.
///
/// Medians, not means: one round that waits on a straggling kernel or a scheduler tick would drag a
/// mean across a whole run, and the quantity being located is the ordinary cost of a token.
/// `unattributed` is the round's wall minus the sum of its phases -- the host work that sits outside
/// every instrumented span, which is what an argument about hidden overhead needs named.
fn report_phases(rows: &[Row]) {
    let timed: Vec<&Row> = rows
        .iter()
        .skip(1)
        .filter(|row| !row.phases.is_empty())
        .collect();
    if timed.is_empty() {
        return;
    }
    let median_ms = |values: &[f64]| -> Option<f64> {
        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        (!sorted.is_empty()).then(|| sorted[sorted.len() / 2])
    };
    let walls: Vec<f64> = timed.iter().filter_map(|row| row.wall_ms).collect();
    // Only the depth-0 spans of a round are disjoint, so only those may be summed against the wall.
    // A parent and its children both appear in the table; adding them together is what produced a
    // "unattributed" figure below zero.
    let totals_ms: Vec<f64> = timed
        .iter()
        .map(|row| {
            row.phases
                .iter()
                .filter(|(_, _, _, depth)| *depth == 0)
                .map(|(_, ms, _, _)| ms)
                .sum()
        })
        .collect();
    let mut sites: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    let mut depths: BTreeMap<&str, u32> = BTreeMap::new();
    for row in &timed {
        for (site, ms, seen, depth) in &row.phases {
            sites.entry(site).or_default().push(*ms);
            *counts.entry(site).or_default() += seen;
            let seen_depth = depths.get(site.as_str()).copied().unwrap_or(*depth);
            *depths.entry(site.as_str()).or_default() = seen_depth.min(*depth);
        }
    }
    println!(
        "host phases per AR decode round ({} rounds timed):",
        timed.len()
    );
    let mut ordered: Vec<(&str, Vec<f64>)> = sites.into_iter().collect();
    // Largest first: the item to attack sits at the top of this list.
    ordered.sort_by(|a, b| {
        let left = median_ms(&a.1).unwrap_or(0.0);
        let right = median_ms(&b.1).unwrap_or(0.0);
        right
            .partial_cmp(&left)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (site, values) in &ordered {
        let ms = median_ms(values).unwrap_or(0.0);
        let spans = counts.get(site).copied().unwrap_or(0);
        let depth = depths.get(*site).copied().unwrap_or(0);
        // Children are indented under their parent's own row and excluded from the sum above.
        println!(
            "  {:>4}{site:20} median {ms:7.3} ms over {spans} span(s)",
            if depth == 0 { "" } else { "  >" },
        );
    }
    if let (Some(wall), Some(total)) = (median_ms(&walls), median_ms(&totals_ms)) {
        println!("  {:20} median {:7.3} ms", "round wall", wall);
        println!("  {:20} median {:7.3} ms", "sum (top level)", total);
        println!(
            "  {:20} median {:7.3} ms  (round wall minus the top-level spans)",
            "unattributed",
            wall - total
        );
    }
}

fn report_block(engine: &Engine, prompt: &[i64], width: usize, steps: usize) -> Result<()> {
    let stop = BTreeSet::new();
    // Two multi-round runs, differenced. A one-token run reports `verify_calls == 0` (it needs no
    // round), which made the first version of this tool abort; differencing two runs that both
    // round past one also cancels the prompt prefill instead of leaking it into the quotient.
    let few = steps.div_ceil(4).max(4);
    let few_tokens = GenerateOptions {
        max_tokens: few,
        stop_ids: &stop,
        trace: false,
    };
    let _ = launches::take();
    let one = engine.generate_block(prompt, &few_tokens, width, &mut |_| true)?;
    let first = launches::take();
    let many_tokens = GenerateOptions {
        max_tokens: steps,
        stop_ids: &stop,
        trace: false,
    };
    let many = engine.generate_block(prompt, &many_tokens, width, &mut |_| true)?;
    let second = launches::take();
    let rounds_first = one.speculation.map_or(0, |spec| spec.verify_calls);
    let rounds_many = many.speculation.map_or(0, |spec| spec.verify_calls);
    if rounds_first == 0 || rounds_many <= rounds_first {
        bail!(
            "cannot divide steps by rounds: verify_calls read {rounds_first} at {few} tokens then \
             {rounds_many} at {steps}; raise --steps so both runs make more than one round"
        );
    }
    let between = i64::from(second.total()) - i64::from(first.total());
    if between < 0 {
        bail!("the census went backwards between the two runs");
    }
    let between = u64::try_from(between)?;
    let rounds = rounds_many - rounds_first;
    println!("lane: block, width {width}");
    println!(
        "steps per verify forward: {} (the {few}-token and {steps}-token runs differed by \
         {between} steps over {rounds} rounds; the shorter run's {} steps carry the prefill)",
        between / rounds,
        first.total()
    );
    println!("sites across the second run, largest first:");
    for (site, count) in sites_of(&second).into_iter().take(14) {
        println!("  {site:<44} {count}");
    }
    Ok(())
}

/// Steps per forward by site, printed as `whole.hundredths` from integer arithmetic so the report
/// carries no float cast and no rounding surprises.
fn report_sites(rows: &[Row]) {
    let mut totals: BTreeMap<String, u64> = BTreeMap::new();
    for row in rows.iter().skip(1) {
        for (site, count) in &row.sites {
            *totals.entry(site.clone()).or_default() += count;
        }
    }
    let forwards = u64::try_from(rows.iter().skip(1).filter(|row| row.steps > 0).count())
        .unwrap_or(1)
        .max(1);
    let mut listed: Vec<(&String, u64)> =
        totals.iter().map(|(site, count)| (site, *count)).collect();
    listed.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    println!("sites across the decode forwards, steps per forward:");
    for (site, count) in listed.iter().take(18) {
        let scaled = count.saturating_mul(100) / forwards;
        println!("  {site:<44} {:>6}.{:02}", scaled / 100, scaled % 100);
    }
}

pub fn run(args: &LaunchCensusArgs) -> Result<()> {
    if args.steps < 2 {
        bail!("--steps must be at least 2: the first row carries the prompt prefill");
    }
    if args.prompt_tokens == 0 {
        bail!("--prompt-tokens must be at least 1");
    }
    let started = Instant::now();
    let mut engine =
        Engine::load(&args.pack).with_context(|| format!("loading {}", args.pack.display()))?;
    if args.block_width > 0 {
        engine
            .enable_block_drafter()
            .context("loading the block drafter for the census")?;
    }
    let pack = args.pack.file_name().map_or_else(
        || args.pack.display().to_string(),
        |name| name.to_string_lossy().into_owned(),
    );
    println!(
        "launch census · pack {pack} · prompt {} tokens · {} steps · loaded in {:.1}s",
        args.prompt_tokens,
        args.steps,
        started.elapsed().as_secs_f64()
    );
    let prompt = prompt_ids(args.prompt_tokens);
    let rows = if args.block_width > 0 {
        report_block(&engine, &prompt, args.block_width, args.steps)?;
        Vec::new()
    } else {
        let rows = report_ar(args, &engine, &prompt)?;
        report_sites(&rows);
        rows
    };
    if let Some(path) = &args.json {
        let payload = serde_json::json!({
            "pack": pack,
            "lane": if args.block_width > 0 { "block" } else { "ar" },
            "block_width": args.block_width,
            "prompt_tokens": args.prompt_tokens,
            "steps": args.steps,
            "rows": rows,
        });
        std::fs::write(path, serde_json::to_string_pretty(&payload)?.into_bytes())
            .with_context(|| format!("writing {}", path.display()))?;
        println!("wrote {}", path.display());
    }
    Ok(())
}
