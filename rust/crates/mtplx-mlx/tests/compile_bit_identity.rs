//! Does compiling a graph change the bits, on this MLX build? The precondition for replay.
//!
//! # Why this is the gate on the largest remaining item
//!
//! `results/graph_build_cost.rs` (2026-12-25) bounded compiled replay at roughly 1.0-1.9 ms of the ~2.7 ms served
//! gap -- apparently the biggest single lever left. It would cost a restructure of `Cache` (moving
//! `KvCache.keys/values` out of `Option<Array>` and making the write offset a graph input, since
//! `compile_with_state` binds state through `Updatable`). Before spending that, one question had to be answered,
//! and it is cheap: **does running the same ops inside a compiled graph produce the same numbers as running them
//! the way the engine does now?**
//!
//! The repo warns about this and had never tested it. `lib.rs` says "on this MLX build a compiled `silu` is not
//! bit-identical to `x * sigmoid(x)` run as two kernels", and separately "never compile a projection", because
//! `RowStable` is read while the graph is built so a trace would freeze the lane. Both are documented; neither had
//! a test. A rule that is written down but never exercised is exactly how a decision ends up resting on it
//! unchecked.
//!
//! # What this found
//!
//! **Compiling preserves bits, and replay is blocked by something else.** Every measured case came out `0e0` --
//! elementwise, dense matmul, shapeless vs shaped trace, and a cached trace reused across four different inputs.
//! So the `silu` warning does not generalize: it compares a compiled activation against a *different* op
//! sequence, not against the same sequence run eagerly.
//!
//! What stops replay is that **MLX will not trace a custom kernel**: `fwht32`, which is an
//! `mx.fast.metal_kernel`, refuses with `[Primitive::output_shapes] CustomKernel cannot infer output shapes`.
//! The binding does declare shapes -- `mlx-sys/src/mlx-c/mlx/c/fast.cpp` passes `config.output_shapes` -- so this
//! is MLX core's tracing path in the pinned 0.32.2, not a missing argument. Provenance limit: the core headers are
//! not vendored in this checkout, so the attribution rests on the message's own tag plus the fact that the shim
//! supplies the shapes, rather than on reading the code that raises it.
//!
//! Consequence: every expert tile and rotation launch in the port is a custom kernel, so a replayed decode step
//! could not contain them. Replay would cover only the cheap elementwise and reshape nodes -- ~830 nodes at
//! 0.15-0.34 us, a few tenths of a millisecond -- and the cache restructure it costs is not worth that. Fusing
//! kernels remains the structural lever, with a second reason now: eliminating a `metal_kernel` also deletes
//! ~1.4 us of host construction per launch.
//!
//! # Method notes
//!
//! MLX rejects a compiled closure that *captures* an array (`Attempting to compile a function with uncaptured
//! inputs is not allowed`), so every case here passes all its arrays as arguments -- itself a preview of what a
//! replayed step must do with weights and cache slots.
//!
//! Comparisons use `f32` payloads of `bf16` results, which is exact: every `bf16` maps to a distinct `f32`, so
//! equality means identical bits. Differences are reported by magnitude as well as asserted, because "the bits
//! differ" and "they differ by one ulp" call for different responses.

use mlx_rs::{Array, Dtype, error::Exception};
use mtplx_mlx::{Binary, cached_compile, tensor_units};

type Res<T> = Result<T, Exception>;

fn f32s(a: &Array) -> Vec<f32> {
    let converted = a.as_dtype(Dtype::Float32).expect("f32");
    converted.as_slice::<f32>().to_vec()
}

/// How the two results differ: the number of elements that are not equal, and the largest absolute gap.
///
/// The count is what the assertions use. `max == 0.0` would say the same thing through a float comparison, but
/// "zero elements differ" is the claim being made, it needs no epsilon reasoning, and it survives a future change
/// that makes the payload an integer view.
fn diff_report(a: &Array, b: &Array) -> (usize, f64) {
    let (left, right) = (f32s(a), f32s(b));
    assert_eq!(
        left.len(),
        right.len(),
        "shapes differ, so there is nothing to compare"
    );
    let mut differing = 0_usize;
    let mut worst = 0.0_f64;
    for (one, two) in left.iter().zip(right.iter()) {
        let delta = f64::from((one - two).abs());
        if delta > 0.0 {
            differing += 1;
        }
        worst = worst.max(delta);
    }
    (differing, worst)
}

fn randn(rows: i32, cols: i32, seed: u64) -> Array {
    let key = mlx_rs::random::key(seed).expect("key");
    mlx_rs::random::normal::<f32>(&[rows, cols], None, None, &key)
        .expect("normal")
        .as_dtype(Dtype::Bfloat16)
        .expect("bf16")
}

fn fwht(x: &Array, signs: &Array) -> Res<Array> {
    // `kernels::fwht32` reports the crate's own error type; the compiled closure wants an Exception.
    mtplx_mlx::lut4::kernels::fwht32(x, Some(signs)).map_err(|e| Exception::custom(e.to_string()))
}

fn signs128() -> Array {
    Array::from_slice(&[1_i8; 128], &[128])
        .as_dtype(Dtype::Int8)
        .expect("signs")
}

/// The case `lib.rs` warns about, plus a projection: does compilation move values?
#[test]
fn compiling_the_same_ops_preserves_bits() {
    if !tensor_units() {
        println!("SKIPPED: no tensor units, so matmul takes another path here");
        return;
    }
    let hidden = randn(64, 128, 1);
    let other = randn(64, 128, 2);
    let weight = randn(128, 64, 3);

    let eager = {
        let scaled = mtplx_mlx::silu(&hidden).expect("silu");
        scaled
            .multiply(&other)
            .expect("mul")
            .add(&hidden)
            .expect("add")
    };
    let compiled = cached_compile!(
        Binary,
        |(input, pair): (&Array, &Array)| -> Res<Array> {
            let sigmoid = input.multiply(mlx_rs::ops::sigmoid(input)?)?;
            sigmoid.multiply(pair)?.add(input)
        },
        (&hidden, &other)
    )
    .expect("compiled elementwise");
    let (differs, magnitude) = diff_report(&eager, &compiled);
    println!(
        "elementwise (sigmoid/mul/add): {differs} elements differ, max |diff| = {magnitude:e}"
    );
    assert_eq!(
        differs, 0,
        "compiling an elementwise chain moved values (max |diff| {magnitude:e})"
    );

    let m_eager = hidden.matmul(&weight).expect("eager matmul");
    let m_compiled = cached_compile!(
        Binary,
        |(input, mat): (&Array, &Array)| -> Res<Array> { input.matmul(mat) },
        (&hidden, &weight)
    )
    .expect("compiled matmul");
    let (differs, magnitude) = diff_report(&m_eager, &m_compiled);
    println!(
        "dense matmul [64,128]x[128,64]: {differs} elements differ, max |diff| = {magnitude:e}"
    );
    assert_eq!(differs, 0, "compiling a matmul moved values");
}

/// Trace mode is part of what a compiled closure freezes; it must not change the answer either.
#[test]
fn shapeless_and_shaped_traces_agree() {
    if !tensor_units() {
        println!("SKIPPED: no tensor units");
        return;
    }
    let hidden = randn(64, 128, 1);
    let other = randn(64, 128, 2);
    let shapeless = cached_compile!(
        Binary,
        |(lhs, rhs): (&Array, &Array)| -> Res<Array> { lhs.multiply(rhs) },
        (&hidden, &other),
        true
    )
    .expect("shapeless");
    let shaped = cached_compile!(
        Binary,
        |(lhs, rhs): (&Array, &Array)| -> Res<Array> { lhs.multiply(rhs) },
        (&hidden, &other),
        false
    )
    .expect("shaped");
    let (differs, magnitude) = diff_report(&shapeless, &shaped);
    println!(
        "shapeless vs shaped trace of the same graph: {differs} differ, max |diff| = {magnitude:e}"
    );
    assert_eq!(differs, 0, "trace mode changed the result");
}

/// A cached trace is replayed with new inputs. If it leaked state, replay would be wrong for reasons unrelated
/// to rounding -- so this is checked separately from the arithmetic.
#[test]
fn a_cached_trace_reused_across_inputs_stays_correct() {
    if !tensor_units() {
        println!("SKIPPED: no tensor units");
        return;
    }
    let other = randn(64, 128, 2);
    let mut worst = 0.0_f64;
    let mut mismatched: Vec<(u64, usize, f64)> = Vec::new();
    for seed in 10..14u64 {
        let input = randn(64, 128, seed);
        let want = input.multiply(&other).expect("eager mul");
        let got = cached_compile!(
            Binary,
            |(lhs, rhs): (&Array, &Array)| -> Res<Array> { lhs.multiply(rhs) },
            (&input, &other)
        )
        .expect("compiled mul");
        let (differs, magnitude) = diff_report(&want, &got);
        if differs > 0 {
            mismatched.push((seed, differs, magnitude));
        }
        worst = worst.max(magnitude);
    }
    println!("cached trace reused across 4 inputs: worst |diff| = {worst:e}");
    assert!(
        mismatched.is_empty(),
        "a reused trace disagreed with eager: {mismatched:?}"
    );
}

/// The decisive case. Every expert tile and rotation launch in the port is a custom Metal kernel, so whether
/// compilation survives one decides whether replay can cover the hot path at all.
#[test]
fn a_custom_metal_kernel_through_compile() {
    if !tensor_units() {
        println!("SKIPPED: no tensor units, so there is no Metal kernel to compile");
        return;
    }
    let signs = signs128();
    let input = randn(16, 128, 4);
    let eager = fwht(&input, &signs).expect("eager fwht32");
    let compiled = cached_compile!(
        Binary,
        |(data, sgn): (&Array, &Array)| -> Res<Array> { fwht(data, sgn) },
        (&input, &signs)
    );
    match compiled {
        Ok(built) => {
            let (differs, magnitude) = diff_report(&eager, &built);
            println!("fwht32 metal_kernel compiled: {differs} differ, max |diff| = {magnitude:e}");
            assert_eq!(differs, 0, "compiling a custom kernel moved values");
        }
        Err(e) => {
            // The observed outcome on 2026-12-25, deliberately not asserted: if a future MLX can trace custom
            // kernels, this branch stops firing and that is the moment replay becomes worth revisiting. Failing
            // here would hide the finding; printing it is the point.
            println!(
                "fwht32 metal_kernel REFUSED to compile: {e}\n  \
                 -> replay cannot contain any launch built with mx.fast.metal_kernel, which is every expert tile\n     \
                 and rotation launch. The cache restructure would therefore buy only the cheap-node share of the\n     \
                 build span, and kernel fusion remains the structural lever -- now with a second reason, since\n     \
                 each eliminated launch also removes ~1.4 us of host construction."
            );
        }
    }
}
