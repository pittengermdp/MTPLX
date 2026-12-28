//! Milliseconds a drafted verify under several arms, in one process on one loaded pack.
//!
//! ```text
//! cargo run --release -p mtplx-engine --example verify_arms -- PACK HISTORY ROWS ROUNDS ARM...
//! ```
//!
//! An arm is `MODE:LANES`. `stable` verifies under [`RowStable`], whose rows are one-token decode's: a greedy round.
//! `free` verifies under [`FreeRows`]: a sampled round. `plain` takes neither guard. `LANES` is an arm of
//! `decode_arms`: `free:all+4`. The first arm is the baseline.
//!
//! Each forward verifies the next `ROWS` tokens of a text after `HISTORY` of it and keeps one, so every arm sees the
//! same kind of rows. A round runs the arms in order and then in reverse. The minimum is the figure to trust on a
//! busy machine, and the paired difference on a quiet one.
//!
//! The second table is the host's part: from the call until every launch is encoded. With `+0`, where nothing is
//! launched before the forward is built, it is the cost of building and encoding the graph.
//!
//! The pack is loaded beside whatever else the machine serves: take the model-load lock first
//! (`rust/tools/parity/README.md`).

mod arms;

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use mtplx_engine::Engine;
use mtplx_mlx::mlx_rs::ops::indexing::argmax_axis;
use mtplx_mlx::{QuantizedRows, RowStable, RowStableKernels};
use mtplx_qwen4::{Cache, FreeRows, Model};

use arms::{Arm, arm_of, check_switches, report, report_replays};

/// How a verify computes its rows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Stable,
    Free,
    Plain,
}

impl Mode {
    const NAMES: [(&'static str, Self); 3] = [
        ("stable", Self::Stable),
        ("free", Self::Free),
        ("plain", Self::Plain),
    ];

    /// An arm's mode and lanes.
    fn parse(name: &str) -> Result<(&'static str, Self, Arm), Box<dyn Error>> {
        let (mode, lanes) = name.split_once(':').ok_or("an arm is MODE:LANES")?;
        let (label, mode) = Self::NAMES
            .into_iter()
            .find(|(label, _)| *label == mode)
            .ok_or_else(|| format!("{name}: stable, free or plain"))?;
        Ok((label, mode, Arm::parse(lanes)?))
    }
}

/// Rounds that compile the kernels and are not timed.
const WARM: usize = 2;

/// One forward over `ids` under `arm`, evaluated as a round evaluates it; the first row is kept. Milliseconds until
/// the tokens are here, and until the host had encoded the forward.
fn verify(
    model: &Model,
    cache: &mut Cache,
    ids: &[i64],
    mode: Mode,
    arm: &Arm,
    fixed: bool,
) -> Result<(f64, f64), Box<dyn Error>> {
    let width = i32::try_from(ids.len())?;
    let _lanes = arm.enter();
    let _free = (mode == Mode::Free).then(FreeRows::enter);
    let _stable = (mode == Mode::Stable).then(|| {
        RowStable::enter_with(RowStableKernels {
            quantized: QuantizedRows::Qproduct,
            dense: true,
            attention: true,
        })
    });
    cache.set_capture(true);
    if fixed {
        model.set_fixed_dense_position(cache, cache.offset())?;
    }
    let started = Instant::now();
    let logits = model
        .forward(&[ids.to_vec()], cache, Some(width))?
        .ok_or("no logits")?;
    let targets = argmax_axis(&logits, -1, None)?;
    cache.async_eval_with([&targets])?;
    let host = started.elapsed().as_secs_f64() * 1e3;
    targets.eval()?;
    let elapsed = started.elapsed().as_secs_f64() * 1e3;
    model.commit(cache, 1, width)?;
    cache.eval()?;
    Ok((elapsed, host))
}

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: PACK HISTORY ROWS ROUNDS ARM...";
    let mut args = std::env::args().skip(1);
    let pack = PathBuf::from(args.next().ok_or(USAGE)?);
    let history: usize = args.next().ok_or(USAGE)?.parse()?;
    let rows: usize = args.next().ok_or(USAGE)?.parse()?;
    let rounds: usize = args.next().ok_or(USAGE)?.parse()?;
    let arms = args
        .map(|name| Mode::parse(&name))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    if arms.is_empty() || rows == 0 {
        return Err(USAGE.into());
    }
    check_switches(arms.iter().map(|(_, _, arm)| arm))?;
    let engine = Engine::load(&pack)?;
    let model = engine.model();
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../README.md"))?;
    let tokens = engine
        .tokenizer()
        .encode(text, false)
        .map_err(|error| error.to_string())?;
    let mut text = tokens.get_ids().iter().map(|&id| i64::from(id)).cycle();
    let forwards = (WARM + rounds) * 2 * arms.len();
    let ids: Vec<i64> = text.by_ref().take(history + forwards + rows).collect();
    let mut cache = model.new_cache();
    let fixed = matches!(
        std::env::var("MTPLX_RS_FIXED_DENSE").ok().as_deref(),
        Some("1" | "true" | "yes" | "on")
    );
    for chunk in ids[..history].chunks(2048) {
        model.forward(&[chunk.to_vec()], &mut cache, None)?;
        cache.eval()?;
    }
    if fixed {
        if history + forwards * rows > 256 {
            return Err("the fixed dense verify lane serves at most 256 positions".into());
        }
        model.prepare_fixed_dense(&mut cache, 256)?;
    }
    let mut times = vec![vec![Vec::new(); rounds]; arms.len()];
    let mut hosts = times.clone();
    for index in 0..forwards {
        let place = arm_of(index, arms.len());
        let (_, mode, arm) = &arms[place];
        let at = history + index;
        let (elapsed, host) = verify(model, &mut cache, &ids[at..at + rows], *mode, arm, fixed)?;
        if let Some(round) = (index / (2 * arms.len())).checked_sub(WARM) {
            times[place][round].push(elapsed);
            hosts[place][round].push(host);
        }
    }
    println!("{rows} rows after {history} tokens, {rounds} rounds");
    let names: Vec<String> = arms
        .into_iter()
        .map(|(label, _, arm)| format!("{label}:{}", arm.name))
        .collect();
    report(&names, &times);
    println!("host only");
    report(&names, &hosts);
    report_replays(model);
    Ok(())
}
