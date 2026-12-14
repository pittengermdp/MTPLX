//! The INT8 KV lane against Python's (`tools/parity/qsa-kv-int8-ref.json`,
//! written by `tools/parity/qsa_kv_int8_ref.py` from Python's lane on an M5),
//! its mirror, its row-stable form, and its error against the stock
//! attention and a float32 oracle.

use std::cell::RefCell;
use std::path::Path;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernelOutput, ScaledDotProductAttentionMask, scaled_dot_product_attention,
};
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{
    arange, argpartition_axis, concatenate, eq, le, logical_and, lt, matmul, select, sigmoid,
    softmax_axis, zeros_dtype,
};
use mtplx_mlx::mlx_rs::{Array, Dtype, Stream, random, with_stream};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{
    COMBINE, COMBINE_GATE, Call, Dims, Kernel, Leaves, Mirror, PREAMBLE, Plan, STRIDED, Settings,
    TOK_HELPERS, TOK_SPLIT, TokenLists, attend, attend_dense, attend_tokens, choose_num_splits,
    dense_geometry, quantize_kv, settings_of, spec, token_geometry, token_lists,
};
use crate::glue::tests::same_bits;
use crate::{Error, Result, rot8};

const HQ: i32 = 16;
const HKV: i32 = 2;
const D: i32 = 256;
const RATIO: i32 = 4;
const TOPK: i32 = 512;
const SCALE: f32 = 0.0625;
const AUTO: Settings = Settings { nontemporal: None };

/// One kernel launch as the reference records it.
#[derive(Debug)]
struct Launch {
    kernel: Kernel,
    grid: Dims,
    group: Dims,
    outputs: Vec<Vec<i32>>,
    params: Vec<u32>,
}

thread_local! {
    static LAUNCHES: RefCell<Vec<Launch>> = const { RefCell::new(Vec::new()) };
}

/// Note a launch (every launch of a test's thread, for the reference's
/// geometry).
pub(super) fn record(
    kernel: Kernel,
    grid: Dims,
    group: Dims,
    outputs: &[MetalKernelOutput],
    words: &[u32],
) {
    LAUNCHES.with(|launches| {
        launches.borrow_mut().push(Launch {
            kernel,
            grid,
            group,
            outputs: outputs.iter().map(|o| o.shape.clone()).collect(),
            params: words.to_vec(),
        });
    });
}

/// The launches since the last call.
fn take_launches() -> Vec<Launch> {
    LAUNCHES.with(|launches| std::mem::take(&mut *launches.borrow_mut()))
}

fn reference() -> &'static Value {
    static REFERENCE: OnceLock<Value> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/qsa-kv-int8-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("qsa-kv-int8-ref.json parses")
    })
}

fn cases(key: &str) -> &'static [Value] {
    reference()[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key}"))
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The reference's digest of an array: its little-endian bytes in row-major
/// order, floating types widened to float32, bool as one byte.
fn digest(x: &Array) -> Result<String> {
    let flat = x.reshape(&[-1])?;
    let wide = match x.dtype() {
        Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 => flat.as_dtype(Dtype::Float32)?,
        Dtype::Bool => flat.as_dtype(Dtype::Uint8)?,
        Dtype::Int8 | Dtype::Uint8 | Dtype::Int32 | Dtype::Uint32 => flat,
        other => panic!("no digest for {other:?}"),
    };
    // The host's bytes are little-endian, as the reference's.
    let bytes = wide.view_dtype(Dtype::Uint8)?;
    bytes.eval()?;
    Ok(sha256(bytes.as_slice::<u8>()))
}

fn int(value: &Value, key: &str) -> i32 {
    value[key]
        .as_i64()
        .and_then(|v| i32::try_from(v).ok())
        .unwrap_or_else(|| panic!("{key} of {value}"))
}

fn seed(value: &Value) -> u64 {
    value["seed"].as_u64().expect("seed")
}

fn numbers(value: &Value) -> Vec<i64> {
    value
        .as_array()
        .unwrap_or_else(|| panic!("numbers {value}"))
        .iter()
        .map(|n| n.as_i64().expect("int"))
        .collect()
}

fn dims(value: &Value) -> Dims {
    let v: Vec<i32> = numbers(value)
        .into_iter()
        .map(|n| i32::try_from(n).expect("i32"))
        .collect();
    (v[0], v[1], v[2])
}

/// `normal(shape, seed, dtype)` of the reference script.
fn normal(shape: &[i32], seed: u64, dtype: Dtype) -> Result<Array> {
    let key = random::key(seed)?;
    Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(dtype)?)
}

/// `rows_layout`: `[1, kv_heads, T, 256]` as a transposed view of `[1, T,
/// kv_heads, 256]`, the attention's layout.
fn rows_layout(tokens: i32, seed: u64) -> Result<Array> {
    Ok(normal(&[1, tokens, HKV, D], seed, Dtype::Bfloat16)?.transpose_axes(&[0, 2, 1, 3])?)
}

/// `poisoned`: `value` at head `head`, token `tok` and dim `dim` (every dim
/// when `None`).
fn poisoned(x: &Array, head: i32, tok: i32, dim: Option<i32>, value: f32) -> Result<Array> {
    let shape = x.shape().to_vec();
    let at = |axis: usize, index: i32| -> Result<Array> {
        let mut view = [1, 1, 1, 1];
        view[axis] = -1;
        Ok(eq(
            &arange::<_, i32>(0, shape[axis], 1)?.reshape(&view)?,
            Array::from_int(index),
        )?)
    };
    let mut hit = logical_and(&at(1, head)?, &at(2, tok)?)?;
    if let Some(dim) = dim {
        hit = logical_and(&hit, &at(3, dim)?)?;
    }
    Ok(select(
        &hit,
        Array::from_f32(value).as_dtype(x.dtype())?,
        x,
    )?)
}

/// `queries`: the queries `[1, 16, rows, 256]` (a transposed view) and the
/// gate `[1, rows, 16, 256]` (the second half of wider rows, strided).
fn queries(rows: i32, seed: u64) -> Result<(Array, Array)> {
    let q = normal(&[1, rows, HQ, D], seed + 1, Dtype::Bfloat16)?.transpose_axes(&[0, 2, 1, 3])?;
    let gate = normal(&[1, rows, HQ, 2 * D], seed + 2, Dtype::Bfloat16)?.index((.., .., .., D..));
    Ok((q, gate))
}

/// `bank`: keys and values of `capacity` rows and their INT8 cache.
fn bank(capacity: i32, seed: u64) -> Result<(Array, Array, Leaves)> {
    let keys = rows_layout(capacity, seed)?;
    let values = rows_layout(capacity, seed + 1000)?;
    let leaves = quantize_kv(&keys, &values)?;
    Ok((keys, values, leaves))
}

/// `gather_rows_lists`: the eager top-k over `scores` (`[rows, blocks]`)
/// for rows at `pos..` and its token lists (blocks ascending with
/// `ascending`, else in the top-k's order, as Python's).
fn gather_lists(scores: &Array, pos: i32, ascending: bool) -> Result<(Array, TokenLists)> {
    let (rows, nb_total) = (scores.shape()[0], scores.shape()[1]);
    let k_eff = TOPK.min(nb_total);
    let positions: Vec<i32> = (pos..pos + rows).collect();
    let visible: Vec<i32> = positions.iter().map(|&p| (p + 1) / RATIO).collect();
    let qpos = Array::from_slice(&positions, &[rows, 1]);
    let nb_q = Array::from_slice(&visible, &[rows, 1]);
    let blk = arange::<_, i32>(0, nb_total, 1)?.expand_dims(0)?;
    let valid = lt(&blk, &nb_q)?;
    let masked = select(&valid, scores, Array::from_f32(f32::NEG_INFINITY))?.subtract(
        blk.as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(1e-12))?,
    )?;
    let top = argpartition_axis(&masked, nb_total - k_eff, -1)?.index((.., nb_total - k_eff..));
    let lists = token_lists(&top, &valid, &qpos, &nb_q, RATIO, ascending)?;
    Ok((top, lists))
}

fn call<'a>(q: &'a Array, leaves: &'a Leaves, start: i32, gate: Option<&'a Array>) -> Call<'a> {
    Call {
        q,
        leaves,
        start,
        gate,
        scale: SCALE,
        nontemporal: AUTO.nontemporal_for(leaves.capacity()),
    }
}

/// The launches since the last [`take_launches`] are the recorded ones.
fn check_launches(want: &[Value], what: &str) {
    let got = take_launches();
    assert_eq!(got.len(), want.len(), "{what}: launches {got:?}");
    for (launch, recorded) in got.iter().zip(want) {
        let name = spec(launch.kernel, true).name;
        assert_eq!(Some(name.as_str()), recorded["name"].as_str(), "{what}");
        assert_eq!(launch.grid, dims(&recorded["grid"]), "{what}: {name} grid");
        assert_eq!(
            launch.group,
            dims(&recorded["threadgroup"]),
            "{what}: {name}"
        );
        assert_eq!(recorded["template"].as_array().map(Vec::len), Some(0));
        let shapes: Vec<Vec<i32>> = recorded["output_shapes"]
            .as_array()
            .expect("output shapes")
            .iter()
            .map(|shape| {
                numbers(shape)
                    .into_iter()
                    .map(|n| i32::try_from(n).expect("i32"))
                    .collect()
            })
            .collect();
        assert_eq!(launch.outputs, shapes, "{what}: {name} outputs");
        let params: Vec<i64> = launch.params.iter().map(|&w| i64::from(w)).collect();
        assert_eq!(
            params,
            numbers(&recorded["params"]),
            "{what}: {name} params"
        );
    }
}

fn check(got: &Array, want: &Value, what: &str) -> Result<()> {
    assert_eq!(Some(digest(got)?.as_str()), want.as_str(), "{what}");
    Ok(())
}

/// Every kernel the lane can build: the quantizers, both combines, the
/// dense reader's forms and the split token reader, with and without
/// non-temporal loads.
fn every_kernel() -> Vec<Kernel> {
    let mut kernels = vec![
        Kernel::QuantKv,
        Kernel::QuantQ,
        Kernel::Combine { gate: false },
        Kernel::Combine { gate: true },
    ];
    for nontemporal in [false, true] {
        kernels.push(Kernel::Tokens { nontemporal });
        for bm in [32, 64] {
            for (split, gate) in [(true, false), (false, false), (false, true)] {
                kernels.push(Kernel::Attend {
                    bm,
                    split,
                    gate,
                    nontemporal,
                });
            }
        }
    }
    kernels
}

/// The vendored sources and header pieces are Python's (their hashes as the
/// recorder computed them from Python's builders), and every kernel Python
/// built for the cases is ours: name, inputs, outputs, row-contiguity,
/// source and the tensor-unit header.
#[test]
fn kernels_are_pythons() {
    let reference = reference();
    let pieces = [
        ("preamble_bf16.h.metal", PREAMBLE),
        ("strided.h.metal", STRIDED),
        ("tok_helpers.h.metal", TOK_HELPERS),
        ("quant_kv.metal", super::QUANT_KV),
        ("quant_q.metal", super::QUANT_Q),
        ("combine.metal", COMBINE),
        ("combine_gate.metal", COMBINE_GATE),
        ("attend_bm32_split.metal", super::ATTEND_BM32_SPLIT),
        ("attend_bm32_direct.metal", super::ATTEND_BM32_DIRECT),
        (
            "attend_bm32_direct_gate.metal",
            super::ATTEND_BM32_DIRECT_GATE,
        ),
        ("attend_bm64_split.metal", super::ATTEND_BM64_SPLIT),
        ("attend_bm64_direct.metal", super::ATTEND_BM64_DIRECT),
        (
            "attend_bm64_direct_gate.metal",
            super::ATTEND_BM64_DIRECT_GATE,
        ),
        ("tok_split.metal", TOK_SPLIT),
    ];
    let recorded = reference["pieces_sha256"].as_object().expect("pieces");
    assert_eq!(recorded.len(), pieces.len());
    for (name, text) in pieces {
        assert_eq!(
            recorded[name].as_str(),
            Some(sha256(text.as_bytes()).as_str()),
            "{name}"
        );
    }
    assert_eq!(
        reference["common_header_sha256"].as_str(),
        Some(sha256(rot8::v3_common_header(true).as_bytes()).as_str())
    );
    let kernels = reference["kernels"].as_object().expect("kernels");
    let ours: Vec<_> = every_kernel().into_iter().map(|k| spec(k, true)).collect();
    for (name, recorded) in kernels {
        let spec = ours
            .iter()
            .find(|spec| &spec.name == name)
            .unwrap_or_else(|| panic!("{name} is not a kernel of the port"));
        let names = |key: &str| -> Vec<String> {
            recorded[key]
                .as_array()
                .expect("names")
                .iter()
                .map(|n| n.as_str().expect("name").to_owned())
                .collect()
        };
        assert_eq!(names("input_names"), spec.inputs, "{name} inputs");
        assert_eq!(names("output_names"), spec.outputs, "{name} outputs");
        assert_eq!(
            recorded["ensure_row_contiguous"].as_bool(),
            Some(spec.row_contiguous),
            "{name}"
        );
        assert_eq!(
            recorded["source_sha256"].as_str(),
            Some(sha256(spec.source.as_bytes()).as_str()),
            "{name} source"
        );
        assert_eq!(
            recorded["header_sha256"].as_str(),
            Some(sha256(spec.header.as_bytes()).as_str()),
            "{name} header"
        );
    }
    assert_eq!(kernels.len(), 16);
    // Without tensor units, the attend kernels take the guarded header and
    // Python's `simd` names.
    let simd = spec(Kernel::Tokens { nontemporal: true }, false);
    assert_eq!(
        simd.name,
        "mtplx_kv_i8_nax_tok_attend_bf16_d256_sk_simd_nt_iq_ss"
    );
    assert!(simd.header.starts_with(&rot8::v3_common_header(false)));
}

/// `choose_num_splits`, `dispatch_geometry` and `tok_dispatch_geometry`
/// over Python's table.
#[test]
fn geometry_is_pythons() -> Result<()> {
    let geometry = &reference()["geometry"];
    for case in geometry["splits"].as_array().expect("splits") {
        let (kv_len, tiles) = (int(case, "kv_len"), int(case, "row_tiles"));
        assert_eq!(
            choose_num_splits(kv_len, HKV, tiles),
            int(case, "num_splits"),
            "{case}"
        );
    }
    for case in geometry["dense"].as_array().expect("dense") {
        let g = dense_geometry(HQ, HKV, int(case, "q_len"), int(case, "eff_tokens"))?;
        let got = [
            g.eff_tokens,
            g.fused_m,
            g.padded_m,
            g.bm,
            g.row_tiles,
            g.num_splits,
            g.chunk_tokens,
        ];
        let keys = [
            "eff_tokens",
            "fused_m",
            "padded_m",
            "bm",
            "row_tiles",
            "num_splits",
            "chunk_tokens",
        ];
        assert_eq!(got, keys.map(|key| int(case, key)), "{case}");
    }
    for case in geometry["tokens"].as_array().expect("tokens") {
        let g = token_geometry(HQ, HKV, int(case, "q_len"), int(case, "k_sel"), None)?;
        let got = [g.fused_m, g.padded_m, g.num_splits, g.chunk_tokens];
        let keys = ["fused_m", "padded_m", "num_splits", "chunk_tokens"];
        assert_eq!(got, keys.map(|key| int(case, key)), "{case}");
    }
    assert!(dense_geometry(HQ, 3, 1, 10).is_err());
    assert!(token_geometry(HQ, HKV, 65, 2052, None).is_err());
    assert!(token_geometry(HQ, HKV, 1, 2052, Some(65)).is_err());
    // A Qwen4 token list (2,052 slots) splits at every row count the lane
    // serves; a short one does not at 16 rows.
    assert!((1..=16).all(|rows| super::tokens_split(HQ, HKV, rows, 2052)));
    assert!(!super::tokens_split(HQ, HKV, 16, 164));
    Ok(())
}

#[test]
fn switches_parse() {
    assert_eq!(settings_of(None, None, true), None);
    assert_eq!(settings_of(Some("0"), None, true), None);
    assert_eq!(settings_of(Some("maybe"), None, true), None);
    assert_eq!(settings_of(Some("auto"), None, false), None);
    assert_eq!(settings_of(Some("auto"), None, true), Some(AUTO));
    assert_eq!(settings_of(Some(" On "), Some("x"), false), Some(AUTO));
    let off = settings_of(Some("yes"), Some(" Disabled "), false).expect("on");
    assert_eq!(off.nontemporal, Some(false));
    assert!(!off.nontemporal_for(1 << 20));
    let on = settings_of(Some("TRUE"), Some("1"), false).expect("on");
    assert!(on.nontemporal_for(1));
    assert!(!AUTO.nontemporal_for(8191));
    assert!(AUTO.nontemporal_for(8192));
}

/// `quantize_kv_sym_int8` gives Python's codes and scales with Python's
/// launch: rows in the attention's layout, a strided slice of a buffer at an
/// offset, and rows holding a NaN, an infinity and zeros.
#[test]
fn quantize_matches_python() -> Result<()> {
    for case in cases("quant_cases") {
        let (tokens, seed) = (int(case, "tokens"), seed(case));
        let (mut keys, mut values) = if case["layout"] == "rows" {
            (
                rows_layout(tokens, seed)?,
                rows_layout(tokens, seed + 1000)?,
            )
        } else {
            let slice = |seed| -> Result<Array> {
                Ok(
                    normal(&[1, HKV, tokens + 100, D], seed, Dtype::Bfloat16)?.index((
                        ..,
                        ..,
                        37..37 + tokens,
                        ..,
                    )),
                )
            };
            (slice(seed)?, slice(seed + 1000)?)
        };
        if case["poison"] == true {
            keys = poisoned(&keys, 1, 3, Some(5), f32::NAN)?;
            values = poisoned(&values, 0, 4, Some(7), f32::INFINITY)?;
            keys = poisoned(&keys, 0, 2, None, 0.0)?;
        }
        check(&keys, &case["inputs"]["k"], "keys")?;
        check(&values, &case["inputs"]["v"], "values")?;
        take_launches();
        let leaves = quantize_kv(&keys, &values)?;
        check_launches(std::slice::from_ref(&case["launch"]), "quantize");
        let outputs = &case["outputs"];
        check(&leaves.k_i8, &outputs["k_i8"], "k_i8")?;
        check(&leaves.k_sc, &outputs["k_sc"], "k_sc")?;
        check(&leaves.v_i8, &outputs["v_i8"], "v_i8")?;
        check(&leaves.v_sc, &outputs["v_sc"], "v_sc")?;
    }
    Ok(())
}

/// `kv_int8_nax_attend` gives Python's outputs with Python's launches: one
/// split (the direct kernels, with the non-temporal loads past 8,192 rows)
/// and split and combined, every row count the lane serves, with and
/// without the fused gate.
#[test]
fn dense_matches_python() -> Result<()> {
    for case in cases("dense_cases") {
        let (rows, pos, capacity) = (
            int(case, "rows"),
            int(case, "pos_start"),
            int(case, "capacity"),
        );
        let (keys, values, leaves) = bank(capacity, seed(case))?;
        let (q, gate) = queries(rows, seed(case))?;
        let inputs = &case["inputs"];
        check(&keys, &inputs["k"], "keys")?;
        check(&values, &inputs["v"], "values")?;
        check(&q, &inputs["q"], "q")?;
        check(&gate, &inputs["gate"], "gate")?;
        check(&leaves.k_i8, &case["bank"]["k_i8"], "bank")?;
        check(&leaves.v_sc, &case["bank"]["v_sc"], "bank")?;
        let geometry = dense_geometry(HQ, HKV, rows, pos + rows)?;
        assert_eq!(geometry.num_splits, int(case, "num_splits"));
        assert_eq!(geometry.bm, int(case, "bm"));
        take_launches();
        let gated = (int(case, "gate") == 1).then_some(&gate);
        let out = attend_dense(&call(&q, &leaves, pos, gated))?;
        let what = format!("dense {rows} rows at {pos} of {capacity}, gate {gated:?}");
        check_launches(case["launches"].as_array().expect("launches"), &what);
        check(&out, &case["outputs"]["out"], &what)?;
    }
    Ok(())
}

/// `kv_int8_nax_attend_tokens` over `_select_eager`'s rows-gather lists
/// gives Python's lists, outputs and launches: decodes and verifies at about
/// 4K and 22.5K tokens, rows next to the budget, with and without the gate,
/// and verifies given a one-row call's split count.
#[test]
fn tokens_match_python() -> Result<()> {
    for case in cases("token_cases") {
        let (rows, pos, capacity) = (
            int(case, "rows"),
            int(case, "pos_start"),
            int(case, "capacity"),
        );
        let (keys, values, leaves) = bank(capacity, seed(case))?;
        let (q, gate) = queries(rows, seed(case))?;
        let scores = normal(
            &[rows, (pos + rows) / RATIO],
            seed(case) + 3,
            Dtype::Float32,
        )?;
        let inputs = &case["inputs"];
        check(&keys, &inputs["k"], "keys")?;
        check(&values, &inputs["v"], "values")?;
        check(&q, &inputs["q"], "q")?;
        check(&gate, &inputs["gate"], "gate")?;
        check(&scores, &inputs["scores"], "scores")?;
        let (top, lists) = gather_lists(&scores, pos, false)?;
        check(&top, &case["lists"]["top_idx"], "top-k")?;
        check(&lists.idx, &case["lists"]["tok_idx"], "token ids")?;
        check(&lists.ok, &case["lists"]["tok_ok"], "token validity")?;
        assert_eq!(lists.width(), int(case, "width"));
        let forced = case["splits"].as_i64().map(|splits| {
            let one_row = token_geometry(HQ, HKV, 1, lists.width(), None).expect("geometry");
            assert_eq!(i64::from(one_row.num_splits), splits);
            one_row.num_splits
        });
        take_launches();
        let gated = (int(case, "gate") == 1).then_some(&gate);
        let out = attend_tokens(&call(&q, &leaves, pos, gated), &lists, forced)?;
        let what = format!("tokens {rows} rows at {pos} of {capacity}, splits {forced:?}");
        check_launches(case["launches"].as_array().expect("launches"), &what);
        check(&out, &case["outputs"]["out"], &what)?;
    }
    Ok(())
}

/// The port's integer offsets give Python's eager (integer) calls: the
/// recorder's `static` form, beside the serving bank's array form.
#[test]
fn integer_offsets_match_pythons_static_calls() -> Result<()> {
    // The recorder's `DYNAMIC_CHECKS` seeds.
    for (case, seed) in cases("dynamic_checks").iter().zip(700_u64..) {
        let (rows, pos, capacity) = (
            int(case, "rows"),
            int(case, "pos_start"),
            int(case, "capacity"),
        );
        let (_, _, leaves) = bank(capacity, seed)?;
        let (q, gate) = queries(rows, seed)?;
        take_launches();
        let out = if case["kind"] == "dense" {
            attend_dense(&call(&q, &leaves, pos, Some(&gate)))?
        } else {
            let scores = normal(&[rows, (pos + rows) / RATIO], seed + 3, Dtype::Float32)?;
            let (_, lists) = gather_lists(&scores, pos, false)?;
            attend_tokens(&call(&q, &leaves, pos, Some(&gate)), &lists, None)?
        };
        let launches = take_launches();
        let want = &case["static"];
        let names: Vec<String> = launches
            .iter()
            .map(|launch| spec(launch.kernel, true).name)
            .collect();
        let recorded: Vec<&str> = want["kernels"]
            .as_array()
            .expect("kernels")
            .iter()
            .map(|n| n.as_str().expect("name"))
            .collect();
        assert_eq!(names, recorded, "{case}");
        let grids: Vec<Dims> = launches.iter().map(|launch| launch.grid).collect();
        let want_grids: Vec<Dims> = want["grids"]
            .as_array()
            .expect("grids")
            .iter()
            .map(dims)
            .collect();
        assert_eq!(grids, want_grids, "{case}");
        check(&out, &want["digest"], "static digest")?;
    }
    Ok(())
}

/// Ascending token lists hold the same slots as Python's, row by row.
#[test]
fn ascending_lists_hold_pythons_slots() -> Result<()> {
    for (rows, pos) in [(1, 4100), (8, 2046), (4, 22528)] {
        let scores = normal(&[rows, (pos + rows) / RATIO], 90, Dtype::Float32)?;
        let (_, python) = gather_lists(&scores, pos, false)?;
        let (_, ours) = gather_lists(&scores, pos, true)?;
        let total = pos + rows;
        let (a, b) = (lists_mask(&python, total)?, lists_mask(&ours, total)?);
        assert!(a.eq_exact(&b)?, "{rows} rows at {pos}");
        // Ascending: the valid blocks first, in order.
        let ids = ours.idx.index((.., ..TOPK * RATIO));
        let ok = ours.ok.index((.., ..TOPK * RATIO));
        ids.eval()?;
        ok.eval()?;
        let (ids, ok) = (host_i32(&ids)?, host_bool(&ok)?);
        let width = usize::try_from(TOPK * RATIO).unwrap_or(0);
        for (row_ids, row_ok) in ids.chunks(width).zip(ok.chunks(width)) {
            let valid: Vec<i32> = row_ids
                .iter()
                .zip(row_ok)
                .filter(|(_, o)| **o)
                .map(|(i, _)| *i)
                .collect();
            assert!(valid.windows(2).all(|w| w[0] < w[1]));
            let first_invalid = row_ok.iter().position(|&o| !o).unwrap_or(width);
            assert!(row_ok[first_invalid..].iter().all(|&o| !o));
        }
    }
    Ok(())
}

fn host_i32(x: &Array) -> Result<Vec<i32>> {
    let flat = x.as_dtype(Dtype::Int32)?.reshape(&[-1])?;
    flat.eval()?;
    Ok(flat.as_slice::<i32>().to_vec())
}

fn host_bool(x: &Array) -> Result<Vec<bool>> {
    let flat = x.as_dtype(Dtype::Uint8)?.reshape(&[-1])?;
    flat.eval()?;
    Ok(flat.as_slice::<u8>().iter().map(|&b| b != 0).collect())
}

fn host_f32(x: &Array) -> Result<Vec<f32>> {
    let flat = x.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    flat.eval()?;
    Ok(flat.as_slice::<f32>().to_vec())
}

/// The boolean mask `[rows, total]` of the keys `lists` hold.
pub(crate) fn lists_mask(lists: &TokenLists, total: i32) -> Result<Array> {
    let rows = lists.idx.shape()[0];
    let slots = select(&lists.ok, &lists.idx, Array::from_int(total))?.as_dtype(Dtype::Int64)?;
    let mask = zeros_dtype(&[rows, total + 1], Dtype::Bool)?.put_along_axis(
        &slots,
        Array::from_bool(true),
        -1,
    )?;
    Ok(mask.index((.., ..total)))
}

/// Contiguous `[1, 2, capacity, 256]` buffers, as a KV cache holds them.
fn buffers(capacity: i32, seed: u64) -> Result<(Array, Array)> {
    Ok((
        normal(&[1, HKV, capacity, D], seed, Dtype::Bfloat16)?,
        normal(&[1, HKV, capacity, D], seed + 1, Dtype::Bfloat16)?,
    ))
}

/// The mirror's valid rows.
fn valid_rows(mirror: &Mirror) -> Result<[Array; 4]> {
    let leaves = mirror.leaves()?;
    let rows = mirror.len();
    Ok([
        leaves.k_i8.index((.., ..rows)),
        leaves.k_sc.index((.., ..rows)),
        leaves.v_i8.index((.., ..rows)),
        leaves.v_sc.index((.., ..rows)),
    ])
}

fn same_rows(a: &Mirror, b: &Mirror) -> Result<bool> {
    for (x, y) in valid_rows(a)?.iter().zip(&valid_rows(b)?) {
        if !same_bits(x, y)? {
            return Ok(false);
        }
    }
    Ok(a.len() == b.len())
}

/// A mirror synced a row, then many, then past its capacity holds one
/// quantize of the rows, growing as `SymInt8KVBank` grows; trimmed and
/// brought forward over rewritten rows it equals one built from scratch over
/// them (rebuilt == truncated).
#[test]
fn a_trimmed_mirror_equals_a_rebuilt_one() -> Result<()> {
    let (keys, values) = buffers(768, 61)?;
    let mut mirror = Mirror::new();
    assert!(mirror.is_empty() && mirror.leaves().is_err());
    mirror.sync(&keys, &values, 1)?;
    assert_eq!((mirror.len(), mirror.capacity()), (1, 256));
    mirror.sync(&keys, &values, 300)?;
    assert_eq!((mirror.len(), mirror.capacity()), (300, 512));
    mirror.sync(&keys, &values, 700)?;
    assert_eq!((mirror.len(), mirror.capacity()), (700, 1024));
    let whole = quantize_kv(&keys.index((.., .., ..700)), &values.index((.., .., ..700)))?;
    let rows = valid_rows(&mirror)?;
    for (got, want) in rows
        .iter()
        .zip([&whole.k_i8, &whole.k_sc, &whole.v_i8, &whole.v_sc])
    {
        assert!(same_bits(got, want)?);
    }
    // A verify's rejected rows: trimmed, then rewritten by the next forward.
    mirror.truncate(600);
    assert_eq!(mirror.len(), 600);
    mirror.truncate(650);
    assert_eq!(mirror.len(), 600);
    let (other_keys, other_values) = buffers(768, 63)?;
    let kept = lt(
        &arange::<_, i32>(0, 768, 1)?.reshape(&[1, 1, 768, 1])?,
        Array::from_int(600),
    )?;
    let keys = select(&kept, &keys, &other_keys)?;
    let values = select(&kept, &values, &other_values)?;
    mirror.sync(&keys, &values, 701)?;
    let mut fresh = Mirror::new();
    fresh.sync(&keys, &values, 701)?;
    assert!(same_rows(&mirror, &fresh)?);
    // Syncing to fewer rows drops the rest.
    mirror.sync(&keys, &values, 10)?;
    assert_eq!(mirror.len(), 10);
    assert_eq!(mirror.arrays().count(), 4);
    Ok(())
}

/// Under row-stable mode, a verify whose rows all select gives each row its
/// one-token decode's output bit for bit (one launch, the one-row split
/// count); so does one crossing from the dense regime (each row its own
/// call). Python's split count for the rows, given the same lists, does not.
#[test]
fn row_stable_rows_equal_one_row_calls() -> Result<()> {
    for (pos, rows) in [(4100, 8), (4100, 16), (2045, 8)] {
        let capacity = 4352;
        let (keys, values) = buffers(capacity, 70)?;
        let mut mirror = Mirror::new();
        mirror.sync(&keys, &values, pos + rows)?;
        let (q, gate) = queries(rows, 71)?;
        let decode_lists: Vec<Option<TokenLists>> = (0..rows)
            .map(|row| {
                let position = pos + row;
                if (position + 1) / RATIO <= TOPK {
                    return Ok(None);
                }
                let scores = normal(
                    &[1, (position + 1) / RATIO],
                    72 + u64::try_from(row).unwrap_or(0),
                    Dtype::Float32,
                )?;
                Ok(Some(gather_lists(&scores, position, true)?.1))
            })
            .collect::<Result<_>>()?;
        let verify = attend(
            &q,
            &gate,
            &mirror,
            pos,
            &Plan::Rows(&decode_lists),
            (SCALE, AUTO, true),
        )?;
        for (row, list) in (0..rows).zip(&decode_lists) {
            let q_row = q.index((.., .., row..row + 1));
            let gate_row = gate.index((.., row..row + 1));
            let plan = list.as_ref().map_or(Plan::Dense, Plan::Tokens);
            let decode = attend(
                &q_row,
                &gate_row,
                &mirror,
                pos + row,
                &plan,
                (SCALE, AUTO, false),
            )?;
            assert!(
                same_bits(&verify.index((.., row..row + 1)), &decode)?,
                "row {row} of {rows} at {pos}"
            );
        }
        if decode_lists.iter().all(Option::is_some) {
            // Python's form: the same lists, the split count of the rows.
            let stacked = TokenLists::stacked(decode_lists.iter().flatten())?;
            let python = attend(
                &q,
                &gate,
                &mirror,
                pos,
                &Plan::Tokens(&stacked),
                (SCALE, AUTO, false),
            )?;
            let differ = (0..rows)
                .filter(|&row| {
                    !same_bits(
                        &python.index((.., row..row + 1)),
                        &verify.index((.., row..row + 1)),
                    )
                    .unwrap_or(false)
                })
                .count();
            println!(
                "{rows} rows at {pos}: {differ} of {rows} rows differ from their decodes at the rows' split count"
            );
        }
    }
    Ok(())
}

/// Error statistics of `got` against `want`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gap {
    /// Largest absolute difference.
    pub max_abs: f64,
    /// `max_abs` over the largest magnitude of `want`.
    pub max_rel: f64,
    /// The difference's L2 norm over `want`'s.
    pub rel_l2: f64,
}

pub(crate) fn gap(got: &Array, want: &Array) -> Result<Gap> {
    let (got, want) = (host_f32(got)?, host_f32(want)?);
    let (mut max_abs, mut peak, mut diff2, mut norm2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&g, &w) in got.iter().zip(&want) {
        let (g, w) = (f64::from(g), f64::from(w));
        max_abs = max_abs.max((g - w).abs());
        peak = peak.max(w.abs());
        diff2 += (g - w) * (g - w);
        norm2 += w * w;
    }
    Ok(Gap {
        max_abs,
        max_rel: max_abs / peak,
        rel_l2: (diff2 / norm2).sqrt(),
    })
}

/// The gated attention `[1, rows, 16, 256]` of `q` over the first `total`
/// rows of `keys` and `values` under `mask` (`[rows, total]`), in float32 on
/// the CPU (the M5 GPU's float32 matmul of several rows is reduced
/// precision).
fn oracle(q: &Array, gate: &Array, keys: &Array, values: &Array, mask: &Array) -> Result<Array> {
    let (rows, total) = (mask.shape()[0], mask.shape()[1]);
    with_stream(&Stream::cpu(), || -> Result<Array> {
        let wide = |x: &Array| x.as_dtype(Dtype::Float32);
        let q = wide(q)?.reshape(&[1, HKV, (HQ / HKV) * rows, D])?;
        let keys = wide(&keys.index((.., .., ..total)))?;
        let values = wide(&values.index((.., .., ..total)))?;
        let scores = matmul(&q, &keys.transpose_axes(&[0, 1, 3, 2])?)?
            .multiply(Array::from_f32(SCALE))?
            .reshape(&[1, HKV, HQ / HKV, rows, total])?;
        let scores = select(
            &mask.reshape(&[1, 1, 1, rows, total])?,
            &scores,
            Array::from_f32(f32::NEG_INFINITY),
        )?;
        let weights =
            softmax_axis(&scores, -1, true)?.reshape(&[1, HKV, (HQ / HKV) * rows, total])?;
        let out = matmul(&weights, &values)?
            .reshape(&[1, HQ, rows, D])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let out = out.multiply(sigmoid(&wide(gate)?)?)?;
        out.eval()?;
        Ok(out)
    })
}

/// The stock attention the port runs for the same selection (SDPA under the
/// mask, gated after it as the glued layer gates), `[1, rows, 16, 256]`.
fn stock(q: &Array, gate: &Array, keys: &Array, values: &Array, mask: &Array) -> Result<Array> {
    let (rows, total) = (mask.shape()[0], mask.shape()[1]);
    let mask = mask.reshape(&[1, 1, rows, total])?;
    let out = scaled_dot_product_attention(
        q,
        keys.index((.., .., ..total)),
        values.index((.., .., ..total)),
        SCALE,
        ScaledDotProductAttentionMask::Array(&mask),
        None,
    )?;
    Ok(out
        .transpose_axes(&[0, 2, 1, 3])?
        .multiply(sigmoid(gate)?)?)
}

/// The causal mask `[rows, total]` of rows at `start..`.
fn causal_mask(start: i32, rows: i32) -> Result<Array> {
    let qpos = arange::<_, i32>(start, start + rows, 1)?.expand_dims(-1)?;
    let tpos = arange::<_, i32>(0, start + rows, 1)?.expand_dims(0)?;
    Ok(le(&tpos, &qpos)?)
}

/// The lane against the stock attention for the same selection, both
/// against a float32 oracle: the dense reader at 1.5K tokens and the token
/// reader over a real QSA indexer's selections at about 4K and 22.5K, for a
/// decode and verifies. The lane's error is INT8 rounding of the keys,
/// values and queries; the stock's is bfloat16's.
#[test]
fn lane_error_against_stock_and_a_float32_oracle() -> Result<()> {
    use crate::qsa::QsaCache;
    use crate::qsa::tests::{bf16_normal, indexer, rope};
    let rope = rope()?;
    let indexer = indexer(TOPK)?;
    for (context, rows_list) in [(1500, [1, 4, 8]), (4100, [1, 4, 8]), (22528, [1, 4, 16])] {
        let capacity = ((context + 32 + 255) / 256) * 256;
        let (keys, values) = buffers(capacity, 80)?;
        let mut mirror = Mirror::new();
        let hidden = bf16_normal(&[1, context + 32, 256], 81)?;
        let qk = indexer.project(&hidden)?;
        let mut cache = QsaCache::default();
        let mut start = 0;
        while start < context {
            let rows = 2048.min(context - start);
            indexer.select(
                &qk.index((.., start..start + rows)),
                &rope,
                &mut cache,
                start,
                rows,
            )?;
            cache.arrays().try_for_each(Array::eval)?;
            start += rows;
        }
        for rows in rows_list {
            let selection = indexer.select_tokens(
                &qk.index((.., start..start + rows)),
                &rope,
                &mut cache,
                start,
                rows,
            )?;
            let total = start + rows;
            mirror.sync(&keys, &values, total)?;
            let (q, gate) = queries(rows, 82 + u64::try_from(rows).unwrap_or(0))?;
            let (mask, lane) = match &selection {
                crate::qsa::Selection::Dense => (
                    causal_mask(start, rows)?,
                    attend(
                        &q,
                        &gate,
                        &mirror,
                        start,
                        &Plan::Dense,
                        (SCALE, AUTO, false),
                    )?,
                ),
                crate::qsa::Selection::Tokens(lists) => (
                    lists_mask(lists, total)?,
                    attend(
                        &q,
                        &gate,
                        &mirror,
                        start,
                        &Plan::Tokens(lists),
                        (SCALE, AUTO, false),
                    )?,
                ),
                _ => return Err(Error::Config("not a lane selection".into())),
            };
            let stock = stock(&q, &gate, &keys, &values, &mask)?;
            let exact = oracle(&q, &gate, &keys, &values, &mask)?;
            let (lane_gap, stock_gap, between) = (
                gap(&lane, &exact)?,
                gap(&stock, &exact)?,
                gap(&lane, &stock)?,
            );
            println!(
                "context {total} rows {rows} {}: lane vs f32 max abs {:.2e} (rel {:.2e}, L2 {:.2e}); \
                 stock vs f32 max abs {:.2e} (rel {:.2e}, L2 {:.2e}); lane vs stock max abs {:.2e} (rel {:.2e})",
                if matches!(selection, crate::qsa::Selection::Dense) {
                    "dense"
                } else {
                    "tokens"
                },
                lane_gap.max_abs,
                lane_gap.max_rel,
                lane_gap.rel_l2,
                stock_gap.max_abs,
                stock_gap.max_rel,
                stock_gap.rel_l2,
                between.max_abs,
                between.max_rel,
            );
            assert!(
                lane_gap.rel_l2 < 0.025 && lane_gap.max_rel < 0.05,
                "{lane_gap:?}"
            );
            assert!(stock_gap.rel_l2 < 0.01, "{stock_gap:?}");
            start = total;
        }
    }
    Ok(())
}

/// The real indexer's token lists hold exactly its mask's keys: a decode
/// and verifies past the budget, and row-stable verifies whose rows cross
/// into it.
#[test]
fn indexer_lists_hold_its_masks_keys() -> Result<()> {
    use crate::qsa::tests::{bf16_normal, indexer, rope};
    use crate::qsa::{QsaCache, Selection};
    use mtplx_mlx::RowStable;
    let rope = rope()?;
    let indexer = indexer(TOPK)?;
    let hidden = bf16_normal(&[1, 4200, 256], 91)?;
    let qk = indexer.project(&hidden)?;
    for (history, steps, row_stable) in [(4096, [1, 4, 8], false), (2040, [8, 16, 1], true)] {
        let mut masks = QsaCache::default();
        let mut lists = QsaCache::default();
        for cache in [&mut masks, &mut lists] {
            indexer.select(&qk.index((.., ..history)), &rope, cache, 0, history)?;
        }
        let mut start = history;
        for rows in steps {
            let _row_stable = row_stable.then(RowStable::enter);
            let chunk = qk.index((.., start..start + rows));
            let by_mask = indexer.select(&chunk, &rope, &mut masks, start, rows)?;
            let by_list = indexer.select_tokens(&chunk, &rope, &mut lists, start, rows)?;
            let total = start + rows;
            match (by_mask, by_list) {
                (Selection::Dense, Selection::Dense) => {}
                (Selection::Mask(mask), Selection::Tokens(tokens)) => {
                    assert_eq!(tokens.width(), indexer.token_width());
                    assert!(
                        mask.index((0, 0)).eq_exact(&lists_mask(&tokens, total)?)?,
                        "{rows} rows at {start}"
                    );
                }
                (Selection::Rows(row_masks), Selection::TokenRows(row_lists)) => {
                    for ((row, mask), list) in (0..).zip(&row_masks).zip(&row_lists) {
                        match (mask, list) {
                            (None, None) => {}
                            (Some(mask), Some(list)) => {
                                let want = mask.index((0, 0));
                                assert!(
                                    want.eq_exact(&lists_mask(list, start + row + 1)?)?,
                                    "row {row}"
                                );
                            }
                            _ => panic!("row {row}: a mask and a list disagree on density"),
                        }
                    }
                }
                _ => panic!("{rows} rows at {start}: the selections differ in kind"),
            }
            start = total;
        }
    }
    Ok(())
}

/// Per-layer timing of the lane's token reader against the stock attention
/// the port runs over the same selection (SDPA under the selection's mask,
/// then the gate) at Qwen4's geometry (16 query heads, 2 key heads of 256, a
/// 2,052-slot list): runs of one-token decodes and of 4- and 8-row
/// verifies over a 4K, 8K and 22.5K context, 64 forwards evaluated once a
/// run; medians of seven interleaved repetitions after an untimed one, in
/// milliseconds a forward. Also the mirror's append per forward (quantizing
/// the forward's rows into it). Run with `cargo test --release -p mtplx-qwen4
/// kv_int8_timing -- --ignored --nocapture`.
#[test]
#[ignore = "timing harness, not a check"]
fn kv_int8_timing() -> Result<()> {
    use std::time::Instant;
    const CALLS: i32 = 64;
    const ARMS: [&str; 3] = ["stock sdpa+gate", "int8 tokens", "mirror append"];
    for context in [4_096, 8_192, 22_528] {
        let end = context + CALLS * 8;
        let capacity = ((end + 255) / 256) * 256;
        let (keys, values) = buffers(capacity, 100)?;
        let mut mirror = Mirror::new();
        mirror.sync(&keys, &values, end)?;
        mirror.arrays().try_for_each(Array::eval)?;
        for rows in [1, 4, 8] {
            let forwards = timed_forwards(context, rows, CALLS)?;
            let mut times: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for repetition in 0..8 {
                for (arm, times) in times.iter_mut().enumerate() {
                    // The append arm's mirror, grown to the run's end first
                    // (growth is amortized by doubling) and cut back.
                    let mut appended = Mirror::new();
                    appended.sync(&keys, &values, end)?;
                    appended.truncate(context);
                    appended.arrays().try_for_each(Array::eval)?;
                    let began = Instant::now();
                    let mut outputs = Vec::new();
                    for forward in &forwards {
                        let total = forward.start + rows;
                        match arm {
                            0 => outputs.push(stock_attention(forward, &keys, &values)?),
                            1 => outputs.push(attend(
                                &forward.q,
                                &forward.gate,
                                &mirror,
                                forward.start,
                                &Plan::Tokens(&forward.lists),
                                (SCALE, AUTO, false),
                            )?),
                            _ => appended.sync(&keys, &values, total)?,
                        }
                    }
                    outputs.extend(appended.arrays().cloned());
                    mtplx_mlx::mlx_rs::transforms::eval(outputs.iter())?;
                    if repetition > 0 {
                        times.push(began.elapsed().as_secs_f64() * 1e3 / f64::from(CALLS));
                    }
                }
            }
            for (name, times) in ARMS.iter().zip(&mut times) {
                times.sort_by(f64::total_cmp);
                println!(
                    "context {context} rows {rows} {name}: median {:.3} ms (min {:.3}, max {:.3})",
                    times[3], times[0], times[6]
                );
            }
        }
    }
    Ok(())
}

/// One timed forward's inputs and selection.
struct Forward {
    start: i32,
    q: Array,
    gate: Array,
    lists: TokenLists,
    mask: Array,
}

/// `calls` forwards of `rows` rows from `context` on, each with its token
/// lists and their mask, evaluated.
fn timed_forwards(context: i32, rows: i32, calls: i32) -> Result<Vec<Forward>> {
    (0..calls)
        .map(|call| {
            let start = context + call * rows;
            let seed = u64::try_from(call).unwrap_or(0);
            let (q, gate) = queries(rows, 200 + seed)?;
            let scores = normal(&[rows, (start + rows) / RATIO], 300 + seed, Dtype::Float32)?;
            let (_, lists) = gather_lists(&scores, start, true)?;
            let mask = lists_mask(&lists, start + rows)?.reshape(&[1, 1, rows, start + rows])?;
            for x in [&q, &gate, &lists.idx, &lists.ok, &mask] {
                x.eval()?;
            }
            Ok(Forward {
                start,
                q,
                gate,
                lists,
                mask,
            })
        })
        .collect()
}

/// The stock arm: SDPA under the selection's mask, then the gate.
fn stock_attention(forward: &Forward, keys: &Array, values: &Array) -> Result<Array> {
    let total = forward.mask.shape()[3];
    Ok(scaled_dot_product_attention(
        &forward.q,
        keys.index((.., .., ..total)),
        values.index((.., .., ..total)),
        SCALE,
        ScaledDotProductAttentionMask::Array(&forward.mask),
        None,
    )?
    .transpose_axes(&[0, 2, 1, 3])?
    .multiply(sigmoid(&forward.gate)?)?)
}

/// A one-row list for a direct (one-split) token call is refused: the port
/// ships only the split token kernel.
#[test]
fn one_split_token_calls_are_refused() -> Result<()> {
    let (_, _, leaves) = bank(256, 5)?;
    let (q, gate) = queries(1, 6)?;
    let lists = TokenLists {
        idx: zeros_dtype(&[1, 8], Dtype::Int32)?,
        ok: zeros_dtype(&[1, 8], Dtype::Bool)?,
    };
    assert!(attend_tokens(&call(&q, &leaves, 10, Some(&gate)), &lists, None).is_err());
    assert!(attend_tokens(&call(&q, &leaves, 300, Some(&gate)), &lists, Some(2)).is_err());
    let two = TokenLists {
        idx: concatenate(&[&lists.idx, &lists.idx], 0)?,
        ok: concatenate(&[&lists.ok, &lists.ok], 0)?,
    };
    assert!(attend_tokens(&call(&q, &leaves, 10, Some(&gate)), &two, Some(2)).is_err());
    Ok(())
}
