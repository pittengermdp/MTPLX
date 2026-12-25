//! Milliseconds a decoded token under several arms of the decode path, in one process on one loaded pack.
//!
//! ```text
//! cargo run --release -p mtplx-engine --example decode_arms -- PACK PROMPT_TOKENS ROUNDS ARM...
//! ```
//!
//! An arm names the fused lanes it runs, joined by commas: `experts` ([`FusedExperts`]), `reads` and `steps`
//! ([`Fused`]), or `all`, or `none`. `+N` launches the forward every `N` layers while it is built
//! ([`LaunchAhead`]): `none experts experts,reads all all+10`. The first arm is the baseline.
//!
//! One greedy generation switches arms every [`BLOCK`] tokens. A round runs the arms in order and then in
//! reverse, so a drift of the machine falls on all of them alike. A step launches the next forward before it
//! hands its token back, so the first [`SETTLE`] steps after a switch still time the arm before and are dropped.
//! The figure to read is the paired difference: each round's baseline less the same round's arm.
//!
//! The pack is loaded beside whatever else the machine serves: take the model-load lock first
//! (`rust/tools/parity/README.md`).

use std::collections::BTreeSet;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use mtplx_engine::Engine;
use mtplx_mlx::FusedExperts;
use mtplx_qwen4::fused::Forced;
use mtplx_qwen4::{Fused, LaunchAhead};

/// Tokens an arm runs before the next takes over.
const BLOCK: usize = 24;
/// Steps after a switch that still carry the arm before.
const SETTLE: usize = 4;
/// Tokens each arm decodes before the first timed block, while its kernels compile.
const WARM: usize = 16;

/// One arm: which fused lanes run, and how many layers between launches.
#[derive(Clone)]
struct Arm {
    name: String,
    experts: bool,
    reads: bool,
    steps: bool,
    ahead: usize,
}

/// The guards that hold an arm's lanes on this thread.
type Held = (FusedExperts, Forced, Forced, LaunchAhead);

impl Arm {
    fn parse(name: &str) -> Result<Self, Box<dyn Error>> {
        let (lanes, ahead) = name.split_once('+').unwrap_or((name, "0"));
        let mut arm = Self {
            name: name.to_owned(),
            experts: false,
            reads: false,
            steps: false,
            ahead: ahead.parse()?,
        };
        for lane in lanes.split(',') {
            match lane {
                "none" => {}
                "experts" => arm.experts = true,
                "reads" => arm.reads = true,
                "steps" => arm.steps = true,
                "all" => (arm.experts, arm.reads, arm.steps) = (true, true, true),
                _ => return Err(format!("{name}: no lane {lane}").into()),
            }
        }
        Ok(arm)
    }

    fn enter(&self) -> Held {
        (
            FusedExperts::force(self.experts),
            Fused::Reads.force(self.reads),
            Fused::Steps.force(self.steps),
            LaunchAhead::force(self.ahead),
        )
    }
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let half = sorted.len() / 2;
    match (sorted.get(half.wrapping_sub(1)), sorted.get(half)) {
        (Some(low), Some(high)) if sorted.len().is_multiple_of(2) => f64::midpoint(*low, *high),
        (_, Some(middle)) => *middle,
        _ => f64::NAN,
    }
}

/// The arm of block `index`: each round runs `arms` arms in order, then in reverse.
const fn arm_of(index: usize, arms: usize) -> usize {
    let place = index % (2 * arms);
    if place < arms {
        place
    } else {
        2 * arms - 1 - place
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: PACK PROMPT_TOKENS ROUNDS ARM...";
    let mut args = std::env::args().skip(1);
    let pack = PathBuf::from(args.next().ok_or(USAGE)?);
    let prompt_tokens: i64 = args.next().ok_or(USAGE)?.parse()?;
    let rounds: usize = args.next().ok_or(USAGE)?.parse()?;
    let arms: Vec<Arm> = args
        .map(|name| Arm::parse(&name))
        .collect::<Result<_, _>>()?;
    if arms.is_empty() {
        return Err(USAGE.into());
    }
    if arms.iter().any(|arm| arm.experts) && !FusedExperts::switched_on() {
        return Err("an arm with experts needs MTPLX_QWEN4_MOE_COALESCED on at load".into());
    }
    let engine = Engine::load(&pack)?;
    let prompt: Vec<i64> = (0..prompt_tokens).map(|i| 100 + i % 900).collect();
    let warm = WARM * arms.len();
    let blocks = rounds * 2 * arms.len();
    let mut times: Vec<Vec<f64>> = vec![Vec::new(); blocks];
    // The arm the step after token `token` runs.
    let arm_at = |token: usize| {
        token
            .checked_sub(warm)
            .map_or(token / WARM, |timed| arm_of(timed / BLOCK, arms.len()))
    };
    let mut held = arms.first().map(Arm::enter);
    let mut token = 0_usize;
    let mut last = Instant::now();
    engine.generate_greedy(
        &prompt,
        warm + blocks * BLOCK,
        &BTreeSet::new(),
        false,
        &mut |_| {
            let elapsed = last.elapsed().as_secs_f64() * 1e3;
            if let Some(timed) = token.checked_sub(warm)
                && timed % BLOCK >= SETTLE
                && let Some(block) = times.get_mut(timed / BLOCK)
            {
                block.push(elapsed);
            }
            token += 1;
            // Out with the old guards before the new ones go in, so each restores the switch and not an arm.
            drop(held.take());
            held = arms.get(arm_at(token)).map(Arm::enter);
            last = Instant::now();
            true
        },
    )?;
    drop(held);
    // `per_round[arm][round]`: the mean of the arm's two block medians in that round.
    let mut per_round = vec![vec![0.0_f64; rounds]; arms.len()];
    for (index, block) in times.iter().enumerate() {
        if let Some(cell) = per_round
            .get_mut(arm_of(index, arms.len()))
            .and_then(|row| row.get_mut(index / (2 * arms.len())))
        {
            *cell += median(block) / 2.0;
        }
    }
    println!("prompt {prompt_tokens} tokens, {rounds} rounds");
    let Some(baseline) = per_round.first() else {
        return Ok(());
    };
    for (arm, rows) in arms.iter().zip(&per_round) {
        let gains: Vec<f64> = baseline.iter().zip(rows).map(|(a, b)| a - b).collect();
        println!(
            "{:<20} {:7.2} ms/token   gain {:6.2} ms   faster in {:>2} of {rounds}   range {:6.2} to {:6.2}",
            arm.name,
            median(rows),
            median(&gains),
            gains.iter().filter(|gain| **gain > 0.0).count(),
            gains.iter().copied().fold(f64::INFINITY, f64::min),
            gains.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        );
    }
    Ok(())
}
