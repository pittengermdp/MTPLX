//! Compare a free-row verify with the HC read lane on and off, round by round.
//!
//! ```text
//! cargo run --release -p mtplx-engine --example hc_verify_check -- PACK [HISTORY ROWS ROUNDS]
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
    let engine = Engine::load(&pack)?;
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../README.md"))?;
    let tokens = engine
        .tokenizer()
        .encode(text, false)
        .map_err(|error| error.to_string())?;
    let mut tokens = tokens.get_ids().iter().map(|&id| i64::from(id)).cycle();
    let ids: Vec<i64> = tokens.by_ref().take(history + rounds * rows).collect();
    let model = engine.model();
    let (mut wide, mut stock) = (model.new_cache(), model.new_cache());
    for chunk in ids[..history].chunks(2048) {
        model.forward(&[chunk.to_vec()], &mut wide, None)?;
        model.forward(&[chunk.to_vec()], &mut stock, None)?;
    }
    wide.eval()?;
    stock.eval()?;
    let _free = FreeRows::enter();
    for round in 0..rounds {
        let at = history + round * rows;
        let block = ids[at..at + rows].to_vec();
        wide.set_capture(true);
        stock.set_capture(true);
        let parsed = i32::try_from(rows)?;
        let got = {
            let _lane = Fused::Reads.force(true);
            model
                .forward(&[block.clone()], &mut wide, Some(parsed))?
                .ok_or("the wide verify returned no logits")?
        };
        let want = {
            let _lane = Fused::Reads.force(false);
            model
                .forward(&[block], &mut stock, Some(parsed))?
                .ok_or("the stock verify returned no logits")?
        };
        got.eval()?;
        want.eval()?;
        let same = got.eq_exact(&want)?;
        println!("round {round}: identical {same}");
        if !same {
            return Err(format!("round {round} differs").into());
        }
        model.commit(&mut wide, 1, parsed)?;
        model.commit(&mut stock, 1, parsed)?;
        wide.eval()?;
        stock.eval()?;
    }
    Ok(())
}
