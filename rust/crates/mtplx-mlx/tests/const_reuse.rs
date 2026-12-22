//! Reusing constant arrays across projections, and the safety property that makes it legal.
//!
//! `cargo test -p mtplx-mlx --test const_reuse`
//!
//! G4's census (measured 2026-12-21 on a full pack) attributed **9.15 of the `MoE` block's 39.88 steps per
//! layer** to arrays rebuilt identically on every projection call: the `_no_bias` / `_no_map` / `_no_signs`
//! placeholders bound to template flags the kernel never reads, and the `zeros` / `ones` seeds of
//! `schedule()`. They are constants of shape, so building them 61 times a round is dispatch carrying no
//! information.
//!
//! Reuse is correct only if the ops taking these arrays treat them as immutable. **That is not something to
//! infer from a doc comment**: `scatter_add_single`'s rustdoc says "Scatter-add updates to the array" and names
//! its first parameter "Input array", which reads ambiguously between in-place and copy. The first test is
//! therefore load-bearing. If scatter-add mutated its base, caching that base would corrupt every projection
//! after the first — and corrupt it silently, since each set of counts looks plausible on its own.

use mtplx_mlx::launches::take;
use mtplx_mlx::lut4::kernels::schedule;
use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::scatter_add_single;

/// Scatter-add must not mutate the array it scatters into.
#[test]
fn scatter_add_leaves_its_base_untouched() {
    if !mtplx_mlx::tensor_units() {
        eprintln!("scatter_add_leaves_its_base_untouched: SKIPPED, no tensor units");
        return;
    }
    mtplx_mlx::lut4::kernels::clear_constants();
    let base = Array::from_slice(&[0_i32, 0, 0, 0, 0, 0], &[6]);
    let before = base.as_slice::<i32>().to_vec();

    // Shapes mirror `schedule()`'s own call: 1-D indices, updates one column wider.
    let idx = Array::from_slice(&[0_u32, 2, 2], &[3]);
    let upd = Array::from_slice(&[1_i32, 1, 1], &[3, 1]);
    let once = scatter_add_single(base.clone(), &idx, &upd, 0).expect("first scatter");
    once.eval().expect("eval");
    assert_eq!(
        base.as_slice::<i32>(),
        &[0, 0, 0, 0, 0, 0],
        "scatter_add mutated its base"
    );
    assert_eq!(
        once.as_slice::<i32>(),
        &[1, 0, 2, 0, 0, 0],
        "wrong scatter result"
    );
    assert_eq!(
        base.as_slice::<i32>(),
        before,
        "reading the base back changed it"
    );

    // The property the cache actually depends on: one base reused with different indices gives independent
    // results, so 40 layers sharing a seed array cannot see each other's counts.
    let idx2 = Array::from_slice(&[5_u32, 5], &[2]);
    let upd2 = Array::from_slice(&[7_i32, 7], &[2, 1]);
    let twice = scatter_add_single(base.clone(), &idx2, &upd2, 0).expect("second scatter");
    twice.eval().expect("eval");
    assert_eq!(
        twice.as_slice::<i32>(),
        &[0, 0, 0, 0, 0, 14],
        "second scatter saw the first"
    );
    assert_eq!(
        base.as_slice::<i32>(),
        &[0, 0, 0, 0, 0, 0],
        "base still dirty after reuse"
    );
    once.eval().expect("reeval");
    assert_eq!(
        once.as_slice::<i32>(),
        &[1, 0, 2, 0, 0, 0],
        "first result changed after the second call"
    );
}

/// A repeated `schedule()` must build fewer nodes than the first, and the same answer.
///
/// Asserted as a count, not a duration: this is a claim about dispatch, so unlike a ms/token figure it can be
/// checked on a busy machine.
#[test]
fn a_repeated_schedule_builds_fewer_nodes() {
    if !mtplx_mlx::tensor_units() {
        eprintln!("a_repeated_schedule_builds_fewer_nodes: SKIPPED, no tensor units");
        return;
    }
    mtplx_mlx::lut4::kernels::clear_constants();
    let experts = 16_i32;
    let indices = Array::from_slice(
        &(0..64)
            .map(|i| u32::try_from(i % experts).unwrap_or(0))
            .collect::<Vec<u32>>(),
        &[64],
    );

    let _ = take();
    let (tiles_a, rows_a) = schedule(&indices, experts, 4).expect("first schedule");
    let first = take().total();
    tiles_a.eval().expect("eval");
    rows_a.eval().expect("eval");

    let _ = take();
    let (tiles_b, rows_b) = schedule(&indices, experts, 4).expect("second schedule");
    let second = take().total();
    tiles_b.eval().expect("eval");
    rows_b.eval().expect("eval");

    assert!(
        first > 0,
        "the first schedule built no counted nodes at all"
    );
    assert_eq!(
        first, 10,
        "a cold schedule should build all ten nodes, got {first}"
    );
    assert!(
        second < first,
        "a repeated schedule built as many nodes as the first ({second} vs {first}): the seed arrays are not being reused"
    );
    assert_eq!(
        tiles_a.as_slice::<i32>(),
        tiles_b.as_slice::<i32>(),
        "reuse changed the tile starts"
    );
    assert_eq!(
        rows_a.as_slice::<i32>(),
        rows_b.as_slice::<i32>(),
        "reuse changed the row starts"
    );
}

/// A schedule must follow the indices it is given, not a cached answer.
///
/// The cheap way a shape-keyed cache goes wrong is returning the previous *result*. Only the seeds are reused;
/// the scatter and the cumsums have to run every call.
#[test]
fn reuse_does_not_cache_the_schedule_result() {
    if !mtplx_mlx::tensor_units() {
        eprintln!("reuse_does_not_cache_the_schedule_result: SKIPPED, no tensor units");
        return;
    }
    mtplx_mlx::lut4::kernels::clear_constants();
    let experts = 16_i32;
    let even = Array::from_slice(
        &(0..64)
            .map(|i| u32::try_from(i % experts).unwrap_or(0))
            .collect::<Vec<u32>>(),
        &[64],
    );
    let lopsided = Array::from_slice(&[3_u32; 64], &[64]);

    let (tiles_even, _) = schedule(&even, experts, 4).expect("even schedule");
    let (tiles_lo, _) = schedule(&lopsided, experts, 4).expect("lopsided schedule");
    tiles_even.eval().expect("eval");
    tiles_lo.eval().expect("eval");

    let ev = tiles_even.as_slice::<i32>().to_vec();
    let lo = tiles_lo.as_slice::<i32>().to_vec();
    assert_ne!(
        ev, lo,
        "two different index sets gave the same tile starts: the result was cached"
    );
    // 64 rows all on expert 3, tiles of 4 rows: 16 tiles total.
    assert_eq!(
        lo.last().copied().unwrap_or(0),
        16,
        "lopsided schedule tiles: {lo:?}"
    );
}
