//! LUT4 step 5's whole-model check: the port loads the Optimized-Speed pack
//! end to end — every layer's routed experts through `Weights::switch`
//! (`mtplx_qwen4::weights`), the `lut4_lm` ones through the step 3 kernel
//! arm — and runs a forward through all 40 layers.
//!
//! It reads the pack's tensors and evaluates them, so it is ignored by
//! default. Run it inside an MP-M5 window, with `MTPLX_LUT4_PACK` naming the
//! pack (`tools/parity/README.md`). Force-run without the variable, it fails
//! cleanly, naming `MTPLX_LUT4_PACK`.
//!
//! The checks need no model beyond that: the message without the pack, and
//! the prompt's token ids read from the committed `encode-ref.json`, are
//! unit-tested here, so the standard workspace run stays green.

use std::path::{Path, PathBuf};

use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_qwen4::Model;
use serde_json::Value;

type Outcome<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// The pack to load, by path.
const PACK: &str = "MTPLX_LUT4_PACK";

/// The message the test gives when `MTPLX_LUT4_PACK` names no pack.
fn no_pack_message() -> String {
    format!(
        "{PACK} names no pack: the whole-model check loads the Optimized-Speed \
         pack (about 35 GB resident); run it in an MP-M5 window \
         (tools/parity/README.md)"
    )
}

/// The pack `MTPLX_LUT4_PACK` names.
///
/// # Panics
///
/// When the variable is unset, or does not name a directory.
fn pack() -> PathBuf {
    let Some(value) = std::env::var_os(PACK) else {
        panic!("{}", no_pack_message());
    };
    let path = PathBuf::from(value);
    assert!(
        path.is_dir(),
        "{PACK}={} is not a directory",
        path.display()
    );
    path
}

/// The committed reference file of prompt ids
/// (`reference.py --encode-only` writes it).
///
/// # Errors
///
/// Fails when the file cannot be read or parsed.
fn encode_ref() -> Outcome<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/encode-ref.json");
    let text = std::fs::read_to_string(&path)?;
    Ok(serde_json::from_str(&text)?)
}

/// The ids of the case `name` in a reference document.
///
/// # Errors
///
/// Fails when the document has no such case, or its ids are not integers.
fn prompt_ids(document: &Value, name: &str) -> Outcome<Vec<i64>> {
    let results = document["results"]
        .as_array()
        .ok_or("encode-ref.json has no results")?;
    let case = results
        .iter()
        .find(|case| case["name"] == name)
        .ok_or_else(|| format!("encode-ref.json has no case {name}"))?;
    case["prompt_ids"]
        .as_array()
        .ok_or_else(|| format!("{name} has no prompt_ids"))?
        .iter()
        .map(|id| {
            id.as_i64()
                .ok_or_else(|| format!("{name}: a prompt id is not an integer"))
        })
        .collect::<std::result::Result<Vec<i64>, String>>()
        .map_err(Into::into)
}

/// A bf16 array's values widened to float64, row-major.
fn widen(bits: &[u16]) -> Vec<f64> {
    bits.iter()
        .map(|b| f64::from(f32::from_bits(u32::from(*b) << 16)))
        .collect()
}

/// One forward over `ids` on a fresh cache: the last row's logits, finite,
/// as bf16 bits.
fn forward(model: &Model, ids: &[i64]) -> Outcome<Vec<u16>> {
    let mut cache = model.new_cache();
    let out = model
        .forward(&[ids.to_vec()], &mut cache, Some(1))?
        .ok_or("the forward returned no logits")?;
    let raw: &Array = &out.view_dtype(Dtype::Uint16)?.reshape(&[-1])?;
    raw.eval()?;
    Ok(raw.as_slice::<u16>().to_vec())
}

#[test]
#[ignore = "loads the whole Optimized-Speed pack (about 35 GB resident): run it in an MP-M5 window (tools/parity/README.md)"]
fn a_whole_model_forward_runs_on_the_speed_pack() -> Outcome {
    let pack = pack();
    let ids = prompt_ids(&encode_ref()?, "single-user")?;
    assert!(
        mtplx_mlx::tensor_units(),
        "the whole-model forward runs the tile kernel, which needs tensor units (an M5)"
    );
    let (model, report) = Model::load(&pack)?;
    assert_eq!(model.config().text.num_hidden_layers, 40);
    // Every routed expert went through `Weights::switch`: no tensor of one
    // was left behind.
    let unread: Vec<&String> = report
        .unused
        .iter()
        .filter(|name| name.contains("switch_mlp"))
        .collect();
    assert!(unread.is_empty(), "unread routed experts: {unread:?}");
    // The forward runs twice on fresh caches: the same bits every time, and
    // every logit finite.
    let first = forward(&model, &ids)?;
    let second = forward(&model, &ids)?;
    assert_eq!(first, second, "two fresh caches diverged");
    assert!(
        first.iter().all(|b| b & 0x7f80 != 0x7f80),
        "a logit is not finite"
    );
    // The argmax is a token of the pack's vocabulary.
    let values = widen(&first);
    let best = values
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(index, _)| index)
        .ok_or("no logits")?;
    assert!(
        i64::try_from(best).is_ok_and(|best| best < i64::from(model.config().text.vocab_size)),
        "the argmax {best} is past the vocabulary"
    );
    eprintln!("{} logits, the argmax is {best}", first.len());
    Ok(())
}

/// Without `MTPLX_LUT4_PACK` the test fails cleanly, naming the variable.
#[test]
fn the_missing_pack_message_names_the_variable() {
    let message = no_pack_message();
    assert!(message.contains(PACK), "{message}");
    assert!(message.contains("MP-M5"), "{message}");
}

/// The prompt's ids come from the committed reference file: the first parity
/// case's, non-empty, and every id a token index.
#[test]
fn the_prompt_ids_read_from_the_reference_file() -> Outcome {
    let ids = prompt_ids(&encode_ref()?, "single-user")?;
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|id| *id >= 0), "{ids:?}");
    Ok(())
}
