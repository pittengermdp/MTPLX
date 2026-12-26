//! Milliseconds a block draft under several arms, in one process on one loaded pack.
//!
//! ```text
//! cargo run --release -p mtplx-engine --example draft_arms -- PACK HISTORY DRAFTS ROUNDS ARM...
//! ```
//!
//! An arm is a set of lanes as `decode_arms` spells them, of which a draft has two: `drafts` (the drafter's kernels)
//! and `head` (the reduced vocabulary), so `none`, `drafts`, `head` and `drafts,head`. The first arm is the baseline.
//!
//! A run gives the drafter two committed positions after `HISTORY` of them and waits for `DRAFTS` tokens, as a
//! sampled round does. The positions' taps are random: a draft costs the same whatever it reads, and a pack cut to
//! its first layers has none of its own. Such a pack holds the whole drafter, so its milliseconds are the full
//! pack's.

mod arms;

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Dtype, random};
use mtplx_qwen4::Model;

use arms::{Arm, arm_of, check_switches, report, report_replays};

/// Rounds that compile the kernels and are not timed.
const WARM: usize = 2;
/// Positions a round commits.
const KEPT: i32 = 2;
/// The drafter's taps of a position: five layers of 2,048.
const TAPS: i32 = 5 * 2048;

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: PACK HISTORY DRAFTS ROUNDS ARM...";
    let mut args = std::env::args().skip(1);
    let pack = PathBuf::from(args.next().ok_or(USAGE)?);
    let history: i32 = args.next().ok_or(USAGE)?.parse()?;
    let drafts: usize = args.next().ok_or(USAGE)?.parse()?;
    let rounds: usize = args.next().ok_or(USAGE)?.parse()?;
    let arms = args
        .map(|name| Arm::parse(&name))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    if arms.is_empty() || drafts == 0 || history <= 0 {
        return Err(USAGE.into());
    }
    check_switches(arms.iter())?;
    let (mut model, _) = Model::load(&pack)?;
    model.attach_block_drafter(&pack)?;
    let taps = random::normal::<f32>(&[1, history + KEPT, TAPS], None, None, &random::key(3)?)?
        .as_dtype(Dtype::Bfloat16)?;
    let kept = taps.index((.., history.., ..));
    let mut ring = model.new_draft_ring()?;
    model.block_observe(&mut ring, &taps.index((.., ..history, ..)), 0)?;
    eval(ring.arrays())?;
    let mut times = vec![vec![Vec::new(); rounds]; arms.len()];
    for index in 0..(WARM + rounds) * 2 * arms.len() {
        let place = arm_of(index, arms.len());
        let _lanes = arms[place].enter();
        ring.trim_to(history);
        let started = Instant::now();
        model.block_observe(&mut ring, &kept, history)?;
        let (drafted, _) = model.block_propose_sampled(&ring, 100, drafts, 1.0, &mut || 0.5)?;
        let elapsed = started.elapsed().as_secs_f64() * 1e3;
        if drafted.len() != drafts {
            return Err(format!("{} drafts of {drafts}", drafted.len()).into());
        }
        if let Some(round) = (index / (2 * arms.len())).checked_sub(WARM) {
            times[place][round].push(elapsed);
        }
    }
    println!("{drafts} drafts after {history} positions, {rounds} rounds");
    let names: Vec<String> = arms.into_iter().map(|arm| arm.name).collect();
    report(&names, &times);
    report_replays(&model);
    Ok(())
}
