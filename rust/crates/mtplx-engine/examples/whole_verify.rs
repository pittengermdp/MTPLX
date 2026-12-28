//! Compare a fixed-capacity dense verify with its whole-program replay against
//! the normal dense verify, and report what the replay recorded.
//!
//! ```text
//! cargo run --release -p mtplx-engine --example whole_verify -- PACK [HISTORY ROUNDS]
//! ```

use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

use mtplx_engine::Engine;
use mtplx_qwen4::FreeRows;

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: PACK [HISTORY ROUNDS]";
    let mut args = std::env::args().skip(1);
    let pack = PathBuf::from(args.next().ok_or(USAGE)?);
    let history: usize = args.next().unwrap_or_else(|| "60".into()).parse()?;
    let rounds: usize = args.next().unwrap_or_else(|| "4".into()).parse()?;
    let mut engine = Engine::load(&pack)?;
    engine.enable_block_drafter()?;
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../README.md"))?;
    let tokens = engine
        .tokenizer()
        .encode(text, false)
        .map_err(|error| error.to_string())?;
    let mut tokens = tokens.get_ids().iter().map(|&id| i64::from(id)).cycle();
    let ids: Vec<i64> = tokens.by_ref().take(history + rounds * 4).collect();
    let model = engine.model();
    let mut lanes = model.new_cache();
    let mut whole = model.new_cache();
    for chunk in ids[..history].chunks(2048) {
        model.forward(&[chunk.to_vec()], &mut lanes, None)?;
        model.forward(&[chunk.to_vec()], &mut whole, None)?;
    }
    model.prepare_fixed_dense(&mut whole, 256)?;
    let _free = FreeRows::enter();
    for round in 0..rounds {
        let at = history + round * 4;
        let block = ids[at..at + 4].to_vec();
        lanes.set_capture(true);
        let started = Instant::now();
        let (want, _) = model.forward_tapped(&[block.clone()], &mut lanes, Some(4))?;
        let want = want.ok_or("the lanes verify returned no logits")?;
        lanes.async_eval_with([&want])?;
        let lanes_host = started.elapsed().as_secs_f64() * 1e3;
        want.eval()?;
        let lanes_total = started.elapsed().as_secs_f64() * 1e3;
        model.commit(&mut lanes, 1, 4)?;
        whole.set_capture(true);
        let offset = whole.offset();
        model.set_fixed_dense_position(&mut whole, offset)?;
        let started = Instant::now();
        let (got, _) = model.forward_tapped(&[block], &mut whole, Some(4))?;
        let got = got.ok_or("the whole verify returned no logits")?;
        whole.async_eval_with([&got])?;
        let whole_host = started.elapsed().as_secs_f64() * 1e3;
        got.eval()?;
        let whole_total = started.elapsed().as_secs_f64() * 1e3;
        model.commit(&mut whole, 1, 4)?;
        let same = got.eq_exact(&want)?;
        println!(
            "round {round}: identical {same}; lanes host {lanes_host:.2} total {lanes_total:.2}; whole host {whole_host:.2} total {whole_total:.2}"
        );
        if !same {
            return Err(format!("round {round} differs").into());
        }
    }
    if let Some(report) = model.replay_report() {
        println!("replay: {report:?}");
    }
    Ok(())
}
