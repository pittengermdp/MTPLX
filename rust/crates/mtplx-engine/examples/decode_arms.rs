//! Milliseconds a decoded token under several arms of the decode path, in one process on one loaded pack.
//!
//! ```text
//! cargo run --release -p mtplx-engine --example decode_arms -- PACK PROMPT_TOKENS ROUNDS ARM...
//! ```
//!
//! An arm names the fused lanes it runs, joined by commas: `experts` ([`FusedExperts`]), `reads` and `steps`
//! (`Fused`), or `all`, or `none`. `+N` launches the forward every `N` layers while it is built
//! (`LaunchAhead`): `none experts experts,reads all all+10`. The first arm is the baseline.
//!
//! One greedy generation switches arms every [`BLOCK`] tokens. A round runs the arms in order and then in
//! reverse, so a drift of the machine falls on all of them alike. A step launches the next forward before it
//! hands its token back, so the first [`SETTLE`] steps after a switch still time the arm before and are dropped.
//! The figure to read is the paired difference: each round's baseline less the same round's arm.
//!
//! The pack is loaded beside whatever else the machine serves: take the model-load lock first
//! (`rust/tools/parity/README.md`).

mod arms;

use std::collections::BTreeSet;
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use mtplx_engine::Engine;
use mtplx_mlx::FusedExperts;

use arms::{Arm, arm_of, median, report};

/// Tokens an arm runs before the next takes over.
const BLOCK: usize = 24;
/// Steps after a switch that still carry the arm before.
const SETTLE: usize = 4;
/// Tokens each arm decodes before the first timed block, while its kernels compile.
const WARM: usize = 16;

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
    let mut medians = vec![vec![Vec::new(); rounds]; arms.len()];
    for (index, block) in times.iter().enumerate() {
        medians[arm_of(index, arms.len())][index / (2 * arms.len())].push(median(block));
    }
    println!("a token after a prompt of {prompt_tokens}, {rounds} rounds");
    let names: Vec<String> = arms.into_iter().map(|arm| arm.name).collect();
    report(&names, &medians);
    Ok(())
}
