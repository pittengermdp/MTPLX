//! What the separate Hadamard rotation lane costs a decode token, priced on the device.
//!
//! # Why this file exists
//!
//! A one-row AR decode forward launches `lut4.fwht32` **101 times** -- once per `lut4_lm` projection -- and
//! the census counts those nodes (`tests/lut4_pairing.rs` asserts the lane is visible there). Python's folded
//! kernel does not: its block-32 transform runs in registers with `simd_shuffle_xor` butterflies, so the
//! rotated activations never round-trip memory and there is no dispatch to pay for. "Fold the rotation into
//! the tile launch" was proposed as the cheapest step toward that design. This is the measurement that says
//! whether it is worth a kernel change.
//!
//! # The reading that must not be taken
//!
//! The first version of this test timed one call per iteration with an `eval()` inside the loop and reported
//! **178 us per launch**, i.e. 18 ms per token of rotation -- inside the expert block the class harness measures at
//! 8.711 ms, in a forward that costs 19.8 ms *all told*. The number refuted itself, which is the point of
//! recording it: it was timing **how long a wait costs**, not how long a lane costs. Each iteration submitted
//! one tiny kernel and then blocked for it, so 178 us is the round-trip latency of an idle queue -- the same
//! trap as `compare`'s isolated loop, which could not see a served effect because it was not issuing the same
//! launch.
//!
//! So the lane is measured three ways below, and only the third is comparable to a forward:
//!
//! 1. **serialized** -- enqueue and wait per call: latency, an upper bound on nothing useful.
//! 2. **null operation** -- the same shape through `add(x, 0)`, a trivial elementwise kernel. Whatever the
//!    wait costs, it costs here too, so this is the floor the other readings are measured against.
//! 3. **pipelined** -- enqueue N launches, then wait once. This is what the engine actually does: MLX builds
//!    lazily and the device sees a queue, so marginal cost per launch is what fusing could remove.
//!
//! # What the third reading does and does not license
//!
//! The pipelined marginal cost bounds the *dispatch* part of the lane. It does not price removing the
//! activation round-trip, which needs the kernel rewritten to fuse before any of it is real. A small marginal
//! cost here is evidence against fusing the rotation for speed; it is not evidence against the fused design,
//! which is motivated by the tile launch's own 27 GiB/s at one row (see the tile-plan sweep).
//!
//! Run: `cargo test --release -p mtplx-mlx --test lut4_fwht_price -- --nocapture`

use mlx_rs::{Array, Device, Dtype};
use mtplx_mlx::lut4::kernels::fwht32;
use mtplx_mlx::tensor_units;

/// The pack's hidden width: every routed projection rotates `[..., 2048]`.
const WIDTH: i32 = 2048;
/// Routed pairs for one token at `top_k` 8 and one row -- the AR decode shape.
const PAIRS: i32 = 8;
/// Tile launches per forward that carry a rotation of their own.
const LAUNCHES: u32 = 101;
/// Launches per pipelined batch. 101 is one token; 505 is five, which is the served shape the number is
/// finally compared against.
const BATCH: u32 = 505;

/// One call per iteration, waiting on each: this is the reading that produced the absurd 18 ms.
fn serialized(run: &dyn Fn() -> Result<Array, String>, rounds: u32) -> Result<f64, String> {
    for _ in 0..25 {
        run()?.eval().map_err(|e| e.to_string())?;
    }
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        run()?.eval().map_err(|e| e.to_string())?;
    }
    Ok(start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds))
}

/// N calls enqueued, then one wait: marginal cost per launch is the slope over the null operation, which
/// carries the same queue round-trip and the same output traffic.
fn pipelined(
    run: &dyn Fn() -> Result<Array, String>,
    batch: u32,
    rounds: u32,
) -> Result<f64, String> {
    for _ in 0..5 {
        for _ in 0..batch {
            run()?;
        }
        Array::zeros::<f32>(&[1, 1])
            .map_err(|e| e.to_string())?
            .eval()
            .map_err(|e| e.to_string())?;
    }
    let start = std::time::Instant::now();
    for _ in 0..rounds {
        let mut last = None;
        for _ in 0..batch {
            last = Some(run()?);
        }
        if let Some(a) = last {
            a.eval().map_err(|e| e.to_string())?;
        }
    }
    Ok(start.elapsed().as_secs_f64() * 1e6 / (f64::from(rounds) * f64::from(batch)))
}

#[test]
fn the_separate_rotation_lane_is_priced_three_ways_and_only_one_is_comparable() -> Result<(), String>
{
    if !tensor_units() {
        println!(
            "SKIPPED: no tensor units, so this would price a CPU path the engine does not take"
        );
        return Ok(());
    }
    let _device = Device::gpu();
    let x = Array::zeros::<f32>(&[PAIRS, WIDTH])
        .map_err(|e| e.to_string())?
        .as_dtype(Dtype::Bfloat16)
        .map_err(|e| e.to_string())?;
    let signs = Array::from_slice(&vec![1_i32; WIDTH as usize], &[WIDTH])
        .as_dtype(Dtype::Int8)
        .map_err(|e| e.to_string())?;
    let zero = Array::from_int(0)
        .as_dtype(Dtype::Bfloat16)
        .map_err(|e| e.to_string())?;

    let rotate = || fwht32(&x, Some(&signs)).map_err(|e| e.to_string());
    let null = || x.add(&zero).map_err(|e| e.to_string());

    let rot_serial = serialized(&rotate, 200).expect("serialized rotation");
    let null_serial = serialized(&null, 200).expect("serialized null");
    let rot_pipe = pipelined(&rotate, BATCH, 12).expect("pipelined rotation");
    let null_pipe = pipelined(&null, BATCH, 12).expect("pipelined null");

    let bytes = f64::from(PAIRS) * f64::from(WIDTH) * 2.0 * 2.0;
    println!("rows={PAIRS} width={WIDTH} ({bytes:.0} B of activations read and written)");
    println!(
        "  serialized, wait per call : rotation {rot_serial:8.2} us   null {null_serial:8.2} us   \
         -> per token x{LAUNCHES}: {:6.2} ms  [NOT the lane's cost: see this file's header]",
        rot_serial * f64::from(LAUNCHES) / 1e3
    );
    println!(
        "  pipelined, {BATCH} launches/wait: rotation {rot_pipe:8.3} us   null {null_pipe:8.3} us"
    );
    let marginal = (rot_pipe - null_pipe).max(0.0);
    println!(
        "  marginal over the null op : {marginal:8.3} us/launch  \
         -> {:5.2} ms/token of rotation dispatch across {LAUNCHES} launches",
        marginal * f64::from(LAUNCHES) / 1e3
    );
    println!(
        "  whole pipelined rotation  : {:8.3} us/launch -> {:5.2} ms/token if the launches stay separate",
        rot_pipe,
        rot_pipe * f64::from(LAUNCHES) / 1e3
    );
    // The invariant a per-call wait violates: a lane's dispatch cost cannot exceed the block that contains
    // it. If the pipelined reading ever says that, the engine's shape changed and this file's conclusion has
    // to be revisited -- whereas the serialized reading already does, which is the finding, not a failure.
    assert!(
        rot_pipe >= null_pipe,
        "the rotation costs less than a null elementwise op on the same traffic ({rot_pipe} vs \
         {null_pipe} us), so the batch did not pipeline and these numbers are not comparable"
    );
    assert!(
        rot_pipe * f64::from(LAUNCHES) / 1e3 < 8.711,
        "the pipelined rotation alone ({:.2} ms/token) exceeds the whole 8.711 ms MoE block: the engine \
         does not issue this shape, or the batch is not pipelining",
        rot_pipe * f64::from(LAUNCHES) / 1e3
    );
    if rot_serial * f64::from(LAUNCHES) / 1e3 > 8.711 {
        println!(
            "  NOTE the serialized reading is {:.2} ms/token, over the 8.711 ms block it sits inside: \
             it measures the wait, and is reported only to show why it must not be used.",
            rot_serial * f64::from(LAUNCHES) / 1e3
        );
    }
    Ok(())
}
