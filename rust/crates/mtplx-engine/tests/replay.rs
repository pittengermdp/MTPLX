//! Launch replay on a pack: the same bits as MLX's own graph, token after token and round after round.
//!
//! ```text
//! MTPLX_PARITY_PACK=PACK cargo test --release -p mtplx-engine --test replay -- --ignored
//! ```
//!
//! The hooks have to be in place before MLX compiles a kernel, so this file is a process of its own.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::PathBuf;

use mtplx_engine::Engine;
use mtplx_mlx::RowStable;
use mtplx_mlx::mlx_rs::Dtype;
use mtplx_qwen4::{Cache, FreeRows, LaunchReplay, Model};

type Outcome<T = ()> = Result<T, Box<dyn Error>>;

/// The bits of the logits of a verify of `ids`, of which `keep` rows are committed.
fn verify(
    model: &Model,
    cache: &mut Cache,
    ids: &[i64],
    keep: i32,
    free: bool,
) -> Outcome<Vec<u16>> {
    let width = i32::try_from(ids.len())?;
    let _free = free.then(FreeRows::enter);
    let _stable = (!free).then(RowStable::enter);
    cache.set_capture(true);
    let logits = model
        .forward(&[ids.to_vec()], cache, Some(width))?
        .ok_or("no logits")?;
    let bits = logits.view_dtype(Dtype::Uint16)?;
    cache.async_eval_with([&bits])?;
    bits.eval()?;
    model.commit(cache, keep, width)?;
    cache.eval()?;
    Ok(bits.as_slice().to_vec())
}

#[test]
#[ignore = "loads a Qwen4 pack: run by hand under the model-load lock"]
fn a_replayed_model_gives_mlx_bits() -> Outcome {
    let _load = LaunchReplay::force(true);
    let engine = Engine::load(&PathBuf::from(std::env::var("MTPLX_PARITY_PACK")?))?;
    let prompt: Vec<i64> = (2_000..2_300).collect();
    let tokens = |on: bool| -> Outcome<Vec<i64>> {
        let _arm = LaunchReplay::force(on);
        let mut tokens = Vec::new();
        engine.generate_greedy(&prompt, 96, &BTreeSet::new(), false, &mut |token| {
            tokens.push(token);
            true
        })?;
        Ok(tokens)
    };
    let built = tokens(false)?;
    assert_eq!(built.len(), 96);
    assert_eq!(tokens(true)?, built, "one token at a time");

    // Rounds of every width and every kept prefix, each arm on a cache of its own.
    let model = engine.model();
    let mut arms = [(false, model.new_cache()), (true, model.new_cache())];
    for (_, cache) in &mut arms {
        model.forward(std::slice::from_ref(&prompt), cache, None)?;
        cache.eval()?;
    }
    let mut at = 3_000;
    for free in [false, true] {
        for width in 1..=8 {
            for keep in 1..=width {
                let ids: Vec<i64> = (at..at + i64::from(width)).collect();
                at += i64::from(width);
                let [built, replayed] = &mut arms;
                let [want, got] = [built, replayed].map(|(on, cache)| {
                    let _arm = LaunchReplay::force(*on);
                    verify(model, cache, &ids, keep, free)
                });
                let (want, got) = (want?, got?);
                assert!(got == want, "{width} rows, {keep} kept, free {free}");
            }
        }
    }
    let report = model.replay_report().ok_or("loaded to replay")?;
    println!(
        "{} kinds proven, {} recorded once, {} runs",
        report.proven, report.recorded, report.runs
    );
    assert_eq!(report.refused, Vec::<String>::new());
    assert!(report.proven > 0);
    Ok(())
}
