//! Compare a verify with the fused PLE norm/gate lane on and off, round by
//! round, including the block drafter's taps and the committed cache state.
//!
//! ```text
//! cargo run --release -p mtplx-engine --example ple_fast_check -- PACK [HISTORY ROWS ROUNDS]
//! ```

use std::error::Error;
use std::path::PathBuf;

use mtplx_engine::Engine;
use mtplx_qwen4::{FreeRows, Fused};

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: PACK [HISTORY ROWS ROUNDS]";
    let mut args = std::env::args().skip(1);
    let pack = PathBuf::from(args.next().ok_or(USAGE)?);
    let history: usize = args.next().unwrap_or_else(|| "60".into()).parse()?;
    let rows: usize = args.next().unwrap_or_else(|| "4".into()).parse()?;
    let rounds: usize = args.next().unwrap_or_else(|| "4".into()).parse()?;
    let mut engine = Engine::load(&pack)?;
    engine.enable_block_drafter()?;
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../README.md"))?;
    let tokens = engine
        .tokenizer()
        .encode(text, false)
        .map_err(|error| error.to_string())?;
    let mut tokens = tokens.get_ids().iter().map(|&id| i64::from(id)).cycle();
    let ids: Vec<i64> = tokens.by_ref().take(history + rounds * rows).collect();
    let model = engine.model();
    let (mut fused, mut stock) = (model.new_cache(), model.new_cache());
    {
        let _lane = Fused::PleFast.force(false);
        for chunk in ids[..history].chunks(2048) {
            model.forward(&[chunk.to_vec()], &mut fused, None)?;
            model.forward(&[chunk.to_vec()], &mut stock, None)?;
        }
    }
    fused.eval()?;
    stock.eval()?;
    let _free = FreeRows::enter();
    for round in 0..rounds {
        let at = history + round * rows;
        let block = ids[at..at + rows].to_vec();
        fused.set_capture(true);
        stock.set_capture(true);
        let parsed = i32::try_from(rows)?;
        let (got_logits, got_taps) = {
            let _lane = Fused::PleFast.force(true);
            model.forward_tapped(&[block.clone()], &mut fused, Some(parsed))?
        };
        let (want_logits, want_taps) = {
            let _lane = Fused::PleFast.force(false);
            model.forward_tapped(&[block], &mut stock, Some(parsed))?
        };
        let got_logits = got_logits.ok_or("the fused verify returned no logits")?;
        let want_logits = want_logits.ok_or("the stock verify returned no logits")?;
        got_logits.eval()?;
        want_logits.eval()?;
        got_taps.eval()?;
        want_taps.eval()?;
        let logits_same = got_logits.eq_exact(&want_logits)?;
        let taps_same = got_taps.eq_exact(&want_taps)?;
        println!("round {round}: logits {logits_same}, taps {taps_same}");
        if !logits_same || !taps_same {
            return Err(format!("round {round} differs").into());
        }
        model.commit(&mut fused, 1, parsed)?;
        model.commit(&mut stock, 1, parsed)?;
        fused.eval()?;
        stock.eval()?;
    }
    Ok(())
}
