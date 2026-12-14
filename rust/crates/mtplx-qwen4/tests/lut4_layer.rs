//! The kernel gate of the LUT4 plan's step 4: on one layer of the
//! Optimized-Speed pack, `Lut4Switch::forward` gives Python's bits.
//!
//! `tools/parity/lut4_layer_ref.py` records Python's `Lut4SwitchLinear` on
//! the layer's three `lut4_lm` projections with seeded inputs, in
//! `tools/parity/lut4-layer-ref.json`. This test reads the same layer
//! through [`Weights::load_matching`] and [`Weights::switch`], draws the same
//! inputs, and checks that:
//!
//! - the nine tensors are the ones recorded (SHA-256 of their raw bytes),
//!   and no other tensor was loaded;
//! - every call's tile plan, shape and bf16 bits are Python's, and finite;
//! - a pair's output does not depend on the call's width, or on whether the
//!   call was sorted;
//! - the float32 reference, on the CPU, gives Python's bits there, and the
//!   kernel is within the thresholds of Python's first-use canary against it
//!   (cosine at least 0.9995, relative L2 at most 0.03, for bf16), measured
//!   over every output rather than the canary's sample;
//! - MLX's peak memory stays under 1 GiB: the layer's 453 MB and the calls'
//!   arrays, with no room for a second layer's experts, let alone a shard.
//!
//! It reads 453 MB of the pack, so it is ignored by default. Run it inside
//! an MP-M5 window, with `MTPLX_LUT4_PACK` naming the pack
//! (`tools/parity/README.md`). When that variable is unset, the test says so
//! and passes, unless `MTPLX_KERNEL_FIXTURES_REQUIRED` is true (`1`, `true`,
//! `yes` or `on`, in any case).

use std::path::{Path, PathBuf};

use mtplx_mlx::lut4::kernels::plan;
use mtplx_mlx::mlx_rs::ops::argsort_axis;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, take_axis};
use mtplx_mlx::mlx_rs::{self, Array, Device, Dtype, memory, random};
use mtplx_mlx::{Lut4Switch, tensor_units};
use mtplx_qwen4::config::Config;
use mtplx_qwen4::moe::ExpertSwitch;
use mtplx_qwen4::weights::Weights;
use serde_json::Value;
use sha2::{Digest, Sha256};

type Outcome<T = ()> = Result<T, Box<dyn std::error::Error>>;

/// The pack to read, by path.
const PACK: &str = "MTPLX_LUT4_PACK";
/// When truthy, a missing pack fails the test instead of skipping it.
const REQUIRED: &str = "MTPLX_KERNEL_FIXTURES_REQUIRED";
/// The most MLX may hold at once: the layer is 453 MB and its calls' arrays
/// about 300 MB (745 MB in all on a synthetic copy of the layer); a second
/// layer's experts would pass it, and a shard is 4.9 GB.
const PEAK_BYTES: usize = 1 << 30;
/// Python's first-use canary for bf16 (`prefill_moe_tiles._checked_lut4`).
const MIN_COS: f64 = 0.9995;
const MAX_REL_L2: f64 = 0.03;
/// The input widths of gate and up, and of down.
const TOKEN_WIDTH: i32 = 2048;
const PAIR_WIDTH: i32 = 512;

/// What `lut4_layer_ref.py` recorded.
fn python() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/lut4-layer-ref.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).expect("lut4-layer-ref.json parses")
}

/// Whether `value` reads as true, as the QSA kernel fixtures on integration
/// read `MTPLX_KERNEL_FIXTURES_REQUIRED`.
fn truthy(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// The pack `MTPLX_LUT4_PACK` names, or `None` (said on stderr) when it is
/// unset.
///
/// # Panics
///
/// When it is unset and `MTPLX_KERNEL_FIXTURES_REQUIRED` is true, or when
/// it names no directory.
fn pack() -> Option<PathBuf> {
    let Some(path) = std::env::var_os(PACK) else {
        let required = std::env::var(REQUIRED).is_ok_and(|v| truthy(&v));
        assert!(!required, "{REQUIRED} is set and {PACK} names no pack");
        eprintln!("skipped: {PACK} names no pack (tools/parity/README.md says how to run this)");
        return None;
    };
    let path = PathBuf::from(path);
    assert!(
        path.is_dir(),
        "{PACK}={} is not a directory",
        path.display()
    );
    Some(path)
}

fn int(value: &Value, key: &str) -> i32 {
    value[key]
        .as_i64()
        .and_then(|v| i32::try_from(v).ok())
        .unwrap_or_else(|| panic!("{key} is not an i32: {}", value[key]))
}

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key]
        .as_str()
        .unwrap_or_else(|| panic!("{key} is not text: {}", value[key]))
}

/// The SHA-256 of an array's bytes in row-major order.
fn raw_sha256(x: &Array) -> Outcome<String> {
    let bytes = x.view_dtype(Dtype::Uint8)?.reshape(&[-1])?;
    bytes.eval()?;
    Ok(format!("{:x}", Sha256::digest(bytes.as_slice::<u8>())))
}

/// The 16-bit values of a bf16 array, row-major.
fn bits16(x: &Array) -> Outcome<Vec<u16>> {
    let raw = x.view_dtype(Dtype::Uint16)?.reshape(&[-1])?;
    raw.eval()?;
    Ok(raw.as_slice::<u16>().to_vec())
}

fn bits_sha256(bits: &[u16]) -> String {
    let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    format!("{:x}", Sha256::digest(&bytes))
}

fn head(bits: &[u16]) -> String {
    bits.iter()
        .take(64)
        .map(|b| format!("{b:04x}"))
        .collect::<Vec<_>>()
        .concat()
}

fn widen(bits: u16) -> f64 {
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// The cosine and relative L2 distance of `got` from `want`, over every
/// value. Python's canary computes the same two measures, on at most two
/// pairs and 128 columns.
fn canary(got: &[u16], want: &[u16]) -> (f64, f64) {
    let (mut dot, mut got_sq, mut want_sq, mut diff_sq) = (0.0, 0.0, 0.0, 0.0);
    for (&g, &w) in got.iter().zip(want) {
        let (g, w) = (widen(g), widen(w));
        dot += g * w;
        got_sq += g * g;
        want_sq += w * w;
        diff_sq += (g - w) * (g - w);
    }
    let want_norm = f64::sqrt(want_sq);
    (
        dot / (want_norm * f64::sqrt(got_sq)),
        f64::sqrt(diff_sq) / want_norm,
    )
}

/// The rows and router choices `lut4_layer_ref.py` draws: token rows for
/// gate and up, pair rows for down, and each token's 8 distinct experts.
struct Inputs {
    tokens: Array,
    pairs: Array,
    indices: Array,
}

fn draw(seed: u64, tokens: i32, experts: i32, top_k: i32) -> Outcome<Inputs> {
    let key = |offset: u64| random::key(seed + offset);
    let rows = random::normal::<f32>(&[tokens, TOKEN_WIDTH], None, None, &key(0)?)?
        .as_dtype(Dtype::Bfloat16)?;
    let pairs = random::normal::<f32>(&[tokens * top_k, PAIR_WIDTH], None, None, &key(1)?)?
        .as_dtype(Dtype::Bfloat16)?;
    let noise = random::uniform::<_, f32>(0.0_f32, 1.0_f32, &[tokens, experts], &key(2)?)?;
    let indices = argsort_axis(&noise, -1)?
        .index((.., ..top_k))
        .as_dtype(Dtype::Uint32)?;
    Ok(Inputs {
        tokens: rows,
        pairs,
        indices,
    })
}

/// One call of `lut4_layer_ref.py`: the projection's first `tokens` tokens,
/// unsorted as `SwitchGLU` calls it, or sorted by expert with the rows
/// copied in that order. Returns the output and, for a sorted call, the
/// order its pairs were put in.
fn call(
    switch: &ExpertSwitch,
    down: bool,
    inputs: &Inputs,
    tokens: i32,
    sorted: bool,
) -> Outcome<(Array, Option<Array>)> {
    let top_k = inputs.indices.shape()[1];
    let pairs = tokens * top_k;
    let indices = inputs.indices.index(..tokens);
    let (source, width) = if down {
        (inputs.pairs.index(..pairs), PAIR_WIDTH)
    } else {
        (inputs.tokens.index(..tokens), TOKEN_WIDTH)
    };
    if !sorted {
        let per_token = if down { top_k } else { 1 };
        let rows = source.reshape(&[tokens, per_token, 1, width])?;
        return Ok((switch.forward(&rows, &indices, false)?, None));
    }
    let flat = indices.flatten(None, None)?;
    let order = argsort_axis(&flat, 0)?;
    let picks = if down {
        order.clone()
    } else {
        order.floor_divide(&Array::from_int(top_k).as_dtype(order.dtype())?)?
    };
    let rows = take_axis(&source.reshape(&[-1, 1, width])?, &picks, 0)?;
    let out = switch.forward(&rows, &take_axis(&flat, &order, 0)?, true)?;
    Ok((out, Some(order)))
}

/// Python's float32 reference of the projection over the first `tokens`
/// tokens' pairs, on the CPU, where a float32 matmul is float32.
fn reference(switch: &Lut4Switch, down: bool, inputs: &Inputs, tokens: i32) -> Outcome<Array> {
    let top_k = inputs.indices.shape()[1];
    let pairs = tokens * top_k;
    let flat = inputs
        .indices
        .index(..tokens)
        .flatten(None, None)?
        .as_dtype(Dtype::Int32)?;
    let (rows, row_map) = if down {
        (inputs.pairs.index(..pairs), None)
    } else {
        let per_token = Array::from_int(top_k);
        let map = Array::from_iter(0..pairs, &[pairs]).floor_divide(&per_token)?;
        (inputs.tokens.index(..tokens), Some(map))
    };
    let out = mlx_rs::with_device(Device::cpu(), || {
        let out = switch.reference(&rows, &flat, row_map.as_ref())?;
        out.eval()?;
        Ok::<_, mtplx_mlx::Error>(out)
    })?;
    Ok(out)
}

/// The projection named `name` in `python["tensors"]`: its three tensors are
/// the ones recorded.
fn check_tensors(python: &Value, name: &str, switch: &Lut4Switch) -> Outcome {
    let signs = switch
        .signs
        .as_ref()
        .unwrap_or_else(|| panic!("{name}: no hadamard_in_signs"));
    for (part, tensor) in [
        ("lut4_weight", &switch.weight),
        ("scales", &switch.scales),
        ("hadamard_in_signs", signs),
    ] {
        let want = &python["tensors"][format!("{name}.{part}")];
        let shape: Vec<i64> = tensor.shape().iter().map(|&d| i64::from(d)).collect();
        assert_eq!(
            serde_json::json!(shape),
            want["shape"],
            "{name}.{part}: shape"
        );
        assert_eq!(
            raw_sha256(tensor)?,
            text(want, "sha256"),
            "{name}.{part}: not the tensor recorded"
        );
    }
    Ok(())
}

/// Every recorded call of one projection: Python's plan, shape and bits;
/// finite; each width's outputs the widest call's first; each sorted call
/// its unsorted call, put back in pair order. Returns the widest unsorted
/// call's bits, which the reference check measures.
fn check_calls(
    python: &Value,
    name: &str,
    switch: &ExpertSwitch,
    inputs: &Inputs,
    release: &str,
) -> Outcome<Vec<u16>> {
    let down = name == "down_proj";
    let experts = int(python, "experts");
    let cases: Vec<&Value> = python["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .filter(|case| case["projection"] == name)
        .collect();
    assert_eq!(cases.len(), 16, "{name}: 8 widths, sorted and unsorted");
    let widest = cases
        .iter()
        .map(|case| int(case, "tokens"))
        .max()
        .unwrap_or(0);
    let (full, _) = call(switch, down, inputs, widest, false)?;
    let full = bits16(&full)?;
    for case in cases {
        let (tokens, pairs) = (int(case, "tokens"), int(case, "pairs"));
        let form = text(case, "form");
        let sorted = form == "sorted";
        let label = format!("{name} {form} {pairs} pairs");
        // The plan `Lut4Switch::forward` launches: its `project` asks `plan`
        // the same question, unpaired 4-bit with the core count read here.
        let tiling = plan(pairs, experts, false, 4, None);
        let want_plan: Vec<i64> = case["plan"]
            .as_array()
            .expect("plan")
            .iter()
            .map(|v| v.as_i64().unwrap_or(-1))
            .collect();
        assert_eq!(
            want_plan,
            [
                tiling.tm,
                tiling.tn,
                tiling.rg,
                i32::from(tiling.db),
                tiling.tx
            ]
            .map(i64::from),
            "{label}: plan"
        );
        let (out, order) = call(switch, down, inputs, tokens, sorted)?;
        let shape: Vec<i64> = out.shape().iter().map(|&d| i64::from(d)).collect();
        assert_eq!(
            serde_json::json!(shape),
            case["out_shape"],
            "{label}: shape"
        );
        assert_eq!(out.dtype(), Dtype::Bfloat16, "{label}: dtype");
        let bits = bits16(&out)?;
        assert!(
            bits.iter().all(|b| b & 0x7f80 != 0x7f80),
            "{label}: a value is not finite"
        );
        assert_eq!(
            head(&bits),
            text(case, "out_head"),
            "{label}: first outputs ({release})"
        );
        assert_eq!(
            bits_sha256(&bits),
            text(case, "out_sha256"),
            "{label}: outputs differ from Python's ({release})"
        );
        let in_pair_order = match order {
            None => bits,
            Some(order) => bits16(&take_axis(&out, &argsort_axis(&order, 0)?, 0)?)?,
        };
        assert!(
            full.get(..in_pair_order.len()) == Some(in_pair_order.as_slice()),
            "{label}: a pair's output depends on the call"
        );
        eprintln!("{label}: Python's bits, plan {want_plan:?}");
    }
    Ok(full)
}

/// The recorded references of one projection: the CPU reference gives
/// Python's bits, and the kernel (the widest call's first outputs) meets
/// Python's canary against it.
fn check_references(
    python: &Value,
    name: &str,
    switch: &Lut4Switch,
    inputs: &Inputs,
    kernel: &[u16],
    release: &str,
) -> Outcome {
    let down = name == "down_proj";
    let references: Vec<&Value> = python["references"]
        .as_array()
        .expect("references")
        .iter()
        .filter(|r| r["projection"] == name)
        .collect();
    assert_eq!(references.len(), 3, "{name}: three reference widths");
    for recorded in references {
        let tokens = int(recorded, "tokens");
        let label = format!("{name} reference, {tokens} tokens");
        let want = reference(switch, down, inputs, tokens)?;
        let shape: Vec<i64> = want.shape().iter().map(|&d| i64::from(d)).collect();
        assert_eq!(
            serde_json::json!(shape),
            recorded["out_shape"],
            "{label}: shape"
        );
        let bits = bits16(&want)?;
        assert_eq!(
            bits_sha256(&bits),
            text(recorded, "out_sha256"),
            "{label}: outputs differ from Python's ({release})"
        );
        let (cos, rel) = canary(&kernel[..bits.len()], &bits);
        assert!(
            cos >= MIN_COS && rel <= MAX_REL_L2,
            "{label}: the kernel misses Python's canary: cos {cos:.6}, rel L2 {rel:.5}"
        );
        eprintln!(
            "{label}: Python's bits; kernel cos {cos:.6} (Python {}), rel L2 {rel:.5} (Python {})",
            recorded["canary"]["cos"], recorded["canary"]["rel_l2"]
        );
    }
    Ok(())
}

#[test]
#[ignore = "reads 453 MB of the Optimized-Speed pack: run it in an MP-M5 window (tools/parity/README.md)"]
fn a_packs_lut4_layer_gives_pythons_bits() -> Outcome {
    let Some(pack) = pack() else {
        return Ok(());
    };
    let python = python();
    let mlx = mlx_rs::mlx_version()?;
    let release = format!(
        "recorded on MLX {}, run on {mlx}: on another release, re-record",
        text(&python, "mlx")
    );
    assert_eq!(text(&python, "mlx"), mlx, "{release}");
    assert!(
        tensor_units(),
        "the gate runs the tile kernel, which needs tensor units (an M5)"
    );
    // The tensors' digests decide whether this is the pack recorded; a copy
    // of it under another name is the same pack.
    let name = pack
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    if name != text(&python, "pack") {
        eprintln!(
            "note: {PACK} is {name}, recorded as {}",
            text(&python, "pack")
        );
    }
    memory::reset_peak_memory()?;
    let module = format!("model.layers.{}.mlp.switch_mlp", int(&python, "layer"));
    let prefix = format!("{module}.");
    let mut weights = Weights::load_matching(&pack, Config::read(&pack)?, |name| {
        name.starts_with(&prefix)
    })?;
    let names = ["gate_proj", "up_proj", "down_proj"];
    let mut switches = Vec::new();
    for name in names {
        let switch = weights.switch(&format!("{module}.{name}"))?;
        let ExpertSwitch::Lut4(lut4) = &switch else {
            panic!("{module}.{name} reads as affine, not lut4_lm");
        };
        check_tensors(&python, name, lut4)?;
        switches.push(switch);
    }
    assert!(
        weights.leftover().is_empty(),
        "loaded beyond the layer's experts: {:?}",
        weights.leftover()
    );
    let seed = u64::try_from(int(&python, "seed"))?;
    let tokens = int(&python, "tokens");
    let inputs = draw(seed, tokens, int(&python, "experts"), int(&python, "top_k"))?;
    for (part, tensor, digest) in [
        (
            "x_tokens",
            &inputs.tokens,
            bits_sha256(&bits16(&inputs.tokens)?),
        ),
        (
            "x_pairs",
            &inputs.pairs,
            bits_sha256(&bits16(&inputs.pairs)?),
        ),
        ("indices", &inputs.indices, raw_sha256(&inputs.indices)?),
    ] {
        assert_eq!(
            digest,
            text(&python["inputs"], part),
            "{part} {:?} drawn differently ({release})",
            tensor.shape()
        );
    }
    for (name, switch) in names.into_iter().zip(&switches) {
        let kernel = check_calls(&python, name, switch, &inputs, &release)?;
        let ExpertSwitch::Lut4(lut4) = switch else {
            unreachable!("checked when read");
        };
        check_references(&python, name, lut4, &inputs, &kernel, &release)?;
    }
    let peak = memory::peak_memory()?;
    eprintln!("MLX peak memory: {peak} bytes");
    assert!(
        peak < PEAK_BYTES,
        "MLX held {peak} bytes: more than the layer was read"
    );
    Ok(())
}

#[test]
fn the_required_switch_reads_one_true_yes_and_on_as_true() {
    for yes in ["1", "true", "YES", " on "] {
        assert!(truthy(yes), "{yes:?}");
    }
    for no in ["", "0", "false", "no", "off", "2"] {
        assert!(!truthy(no), "{no:?}");
    }
}
