//! A block that shares one route plan must produce the same numbers and enqueue less work.
//!
//! Why both halves are needed. `SparseMoe::switch_glu` calls gate, up and down with the *same* router
//! indices, and each unsorted `lut4_lm` call was flattening and argsorting them for itself. Handing the
//! ordering from the first call to the next is only a win if that work really goes away, and it is only
//! correct if the launches consume the same values. Asserting the plumbing -- a method exists, a plan
//! was passed -- would prove neither, so this runs both arms on one module and compares what comes out:
//! the projection's elements, and the graph steps each arm enqueued.
//!
//! It needs the GPU: on CPU (or on a device without tensor units) the module takes its float32
//! reference path, which derives no plan at all, and the comparison would be vacuous. That case prints
//! `SKIPPED` rather than passing quietly -- a green line from a test that never reached the code under
//! test is the failure mode this repository's own audit exists to catch. Geometry and dtype follow
//! `lut4_pairing.rs`, which builds real packed nibbles and nonzero scales so no lane of the tile loop
//! is skipped as it would be on zeros.

use mlx_rs::{Dtype, random};
use mtplx_mlx::launches;
use mtplx_mlx::{Lut4Switch, tensor_units};

/// Small but real: 8 experts, group 32, the pack's block-32 Hadamard rotation. `inputs` 128 and
/// `output` 64 satisfy the kernel's `BN`/`BK` alignment, which is what lets the tile path run at all.
const EXPERTS: i32 = 8;
/// Gate/up reads the hidden width and writes the intermediate one; down takes that intermediate width
/// back as its input. A block's two modules therefore differ in both axes, and a test that gave them
/// the same shape fails the row count before reaching anything it means to measure.
const HIDDEN: i32 = 128;
const INTERMEDIATE: i32 = 128;
const GROUP: i32 = 32;
const BLOCK: i32 = 32;
const TOP_K: i32 = 4;
const TOKENS: i32 = 2;

/// A `lut4_lm` module with real nibbles and nonzero scales, as `lut4_pairing.rs` draws them.
fn switch(tag: u64, inputs: i32, output: i32) -> Result<Lut4Switch, String> {
    let nibbles = random::randint::<_, u32>(
        0,
        16,
        &[EXPERTS, output, inputs / 8, 8],
        &random::key(tag).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    let shifts = nibble_shifts();
    let weight = nibbles
        .left_shift(&shifts)
        .and_then(|a| a.sum_axis(-1, false))
        .map_err(|e| e.to_string())?;
    let scales = random::uniform::<_, f32>(
        0.01_f32,
        0.04_f32,
        &[EXPERTS, output, inputs / GROUP],
        &random::key(tag + 1).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?
    .as_dtype(Dtype::Float16)
    .map_err(|e| e.to_string())?;
    let signs = random::randint::<_, i32>(
        0,
        2,
        &[inputs],
        &random::key(tag + 2).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?
    .multiply(mlx_rs::Array::from_int(2))
    .and_then(|a| a.subtract(mlx_rs::Array::from_int(1)))
    .map_err(|e| e.to_string())?
    .as_dtype(Dtype::Int8)
    .map_err(|e| e.to_string())?;
    Lut4Switch::new(
        "route_plan",
        weight,
        scales,
        Some(signs),
        Some(GROUP),
        BLOCK,
    )
    .map_err(|e| e.to_string())
}

/// The eight nibble positions inside one packed word.
fn nibble_shifts() -> mlx_rs::Array {
    mlx_rs::Array::from_slice(&[0_u32, 4, 8, 12, 16, 20, 24, 28], &[8])
}

/// One block's two unsorted calls, with or without a shared plan.
fn block(
    gate: &Lut4Switch,
    down: &Lut4Switch,
    x: &mlx_rs::Array,
    indices: &mlx_rs::Array,
    share: bool,
) -> Result<(Vec<f32>, u32, Vec<(String, u32)>), String> {
    let _ = launches::take();
    let (gated, folded, plan) = gate
        .forward_planned(x, indices, false, false)
        .map_err(|e| e.to_string())?;
    let reused = if share { plan.as_ref() } else { None };
    let (out, _, _) = down
        .forward_with_plan(&gated, indices, false, folded, reused)
        .map_err(|e| e.to_string())?;
    let census = launches::take();
    let steps = census.total();
    let hist: Vec<(String, u32)> = census
        .rows()
        .into_iter()
        .map(|(site, count)| (site.to_string(), count))
        .collect();
    out.eval().map_err(|e| e.to_string())?;
    // The launch writes bf16, and `as_slice::<f32>` on a bf16 buffer panics inside MLX rather than
    // returning an error, so the conversion is explicit. Bit-for-bit comparison is the point: a
    // different ordering would show up as a different element here, not within a tolerance.
    let host = out.as_dtype(Dtype::Float32).map_err(|e| e.to_string())?;
    Ok((host.as_slice::<f32>().to_vec(), steps, hist))
}

#[test]
fn one_plan_serves_two_launches_with_identical_output() -> Result<(), String> {
    if !tensor_units() {
        println!("SKIPPED: no tensor units on this device, so the tile path never runs");
        return Ok(());
    }
    let gate = switch(10, HIDDEN, INTERMEDIATE)?;
    let down = switch(40, INTERMEDIATE, HIDDEN)?;
    let x = random::normal::<f32>(
        &[TOKENS, HIDDEN],
        None,
        None,
        &random::key(11).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?
    .as_dtype(Dtype::Bfloat16)
    .map_err(|e| e.to_string())?;
    // Repeats and a duplicate pair on purpose: the identity ordering would hide both a wrong inverse
    // and a tie handled differently between the arms.
    let indices = mlx_rs::Array::from_slice(&[1i32, 5, 5, 2, 0, 1, 7, 3], &[TOKENS, TOP_K]);

    let (unshared_out, unshared_steps, unshared_hist) = block(&gate, &down, &x, &indices, false)?;
    let (shared_out, shared_steps, shared_hist) = block(&gate, &down, &x, &indices, true)?;

    assert!(
        shared_steps > 0 && unshared_steps > 0,
        "neither arm enqueued a graph step, so this device took a path that derives no plan: \
         shared {shared_steps}, unshared {unshared_steps}"
    );
    assert_eq!(
        unshared_out, shared_out,
        "sharing a route plan changed the block's output"
    );
    assert!(
        shared_steps < unshared_steps,
        "the shared plan should enqueue fewer steps: shared {shared_steps}, unshared {unshared_steps}"
    );
    println!("steps per block: unshared {unshared_steps}, shared {shared_steps}");
    for (site, count) in &unshared_hist {
        let after = shared_hist
            .iter()
            .find(|(name, _)| name == site)
            .map(|(_, c)| *c)
            .unwrap_or(0);
        if after != *count {
            println!("  {site}: {count} -> {after}");
        }
    }
    Ok(())
}
