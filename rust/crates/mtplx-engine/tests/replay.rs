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
use std::rc::Rc;

use mtplx_engine::Engine;
use mtplx_mlx::RowStable;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_qwen4::{Cache, FreeRows, LaunchReplay, Model, VisionPrompt};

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

/// An image request's state over a prompt of `rows` rows, its table reaching `past` rows further: rounds then rotate
/// inside the table, across its end and past it.
fn image(model: &Model, rows: i32, past: i32) -> Outcome<Rc<VisionPrompt>> {
    let table = (0..rows + past).map(|at| [at / 3, at % 17, at % 23]);
    let tower = Array::zeros::<f32>(&[1, model.config().text.hidden_size])?;
    Ok(Rc::new(VisionPrompt::new(
        tower,
        vec![3],
        table.collect(),
        -5,
    )?))
}

/// Rounds of every width and every kept prefix after `prompt`, with replay off and on, each on a cache of its own.
fn rounds_agree(model: &Model, prompt: &[i64], vision: Option<&Rc<VisionPrompt>>) -> Outcome {
    let mut arms = [(false, model.new_cache()), (true, model.new_cache())];
    for (_, cache) in &mut arms {
        cache.set_vision(vision.cloned());
        model.forward(&[prompt.to_vec()], cache, None)?;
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
                assert!(
                    got == want,
                    "{width} rows, {keep} kept, free {free}, after {} tokens, image {}",
                    arms[0].1.offset(),
                    vision.is_some()
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "loads a Qwen4 pack: run by hand under the model-load lock"]
fn a_replayed_model_gives_mlx_bits() -> Outcome {
    let _load = LaunchReplay::force(true);
    let engine = Engine::load(&PathBuf::from(std::env::var("MTPLX_PARITY_PACK")?))?;
    let prompt = |rows: i64| -> Vec<i64> { (2_000..2_000 + rows).collect() };
    let tokens = |prompt: &[i64], on: bool| -> Outcome<Vec<i64>> {
        let _arm = LaunchReplay::force(on);
        let mut tokens = Vec::new();
        engine.generate_greedy(prompt, 96, &BTreeSet::new(), false, &mut |token| {
            tokens.push(token);
            true
        })?;
        Ok(tokens)
    };
    // Keys are selected from 2,052 tokens on, so the second prompt decodes across that point.
    for rows in [300, 2_000] {
        let prompt = prompt(rows);
        let built = tokens(&prompt, false)?;
        assert_eq!(built.len(), 96);
        assert_eq!(tokens(&prompt, true)?, built, "one token at a time, {rows}");
    }

    // A dense context; one whose rounds cross into selection and then, at 2,304 tokens, a growth of the key buffers;
    // and a selecting one, as text and as an image request.
    let model = engine.model();
    for rows in [300, 2_040, 5_000] {
        rounds_agree(model, &prompt(rows), None)?;
    }
    rounds_agree(model, &prompt(2_500), Some(&image(model, 2_500, 100)?))?;
    let report = model.replay_report().ok_or("loaded to replay")?;
    println!(
        "{} kinds proven, {} recorded once, {} runs",
        report.proven, report.recorded, report.runs
    );
    assert_eq!(report.refused, Vec::<String>::new());
    assert!(report.proven > 0);
    Ok(())
}
