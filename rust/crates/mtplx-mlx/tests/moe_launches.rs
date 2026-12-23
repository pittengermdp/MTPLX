//! G4: is the port's launch census an instrument, or a number that only looks like one?
//!
//! `cargo test -p mtplx-mlx --test moe_launches`
//!
//! The grouped-MoE port's entire justification is dispatch count, so the port needs its own equivalent of
//! Python's `test_moe_grouped_verify.py:1000`, which asserts a launch count per row width. Nothing in
//! `mlx-rs` or `mlx-c` can count launches (no step counter; the Metal surface is availability, the metallib
//! path, and GPU capture), so the census is the port's own — which means it has to be *proved* to see what it
//! claims before any reduction is credited to it.
//!
//! The specific failure these tests guard against: a census that omits a lane reads as complete, the port's
//! baseline looks smaller than it is, and the grouped lane's win looks larger than the truth. That is the
//! exact shape of the error this session kept hitting with instruments that could not fail.

use mtplx_mlx::launches::{Census, counted, note, take};

/// Drain first, so a test below measures only what it ran.
fn start() {
    let _ = take();
}

/// The census must report exactly what was injected, per site and in total.
#[test]
fn the_census_counts_what_was_injected() {
    start();
    for _ in 0..3 {
        note("inject.alpha");
    }
    for _ in 0..5 {
        note("inject.beta");
    }
    let got = take();
    assert_eq!(got.at("inject.alpha"), 3, "alpha: {:?}", got.rows());
    assert_eq!(got.at("inject.beta"), 5, "beta: {:?}", got.rows());
    assert_eq!(got.total(), 8, "total: {:?}", got.rows());
    // Draining must actually drain: a census that accumulated across calls would inflate every later number.
    let empty = take();
    assert_eq!(
        empty.total(),
        0,
        "a second take() must start empty, got {:?}",
        empty.rows()
    );
}

/// A site never called must read zero, not a default.
///
/// This is the control that makes the injection test above mean something: if unknown sites returned a
/// non-zero count, the census would appear to see lanes it never observed.
#[test]
fn an_unobserved_site_reads_zero() {
    start();
    note("inject.present");
    let got = take();
    assert_eq!(got.at("inject.present"), 1);
    assert_eq!(
        got.at("inject.absent"),
        0,
        "an unobserved site must not report a launch"
    );
    assert_eq!(got.matching("inject.absent"), 0);
}

/// The prefix query must group a lane's sites without swallowing unrelated names.
#[test]
fn a_lane_groups_only_its_own_sites() {
    start();
    note("lut4.tiles.pair.contig");
    note("lut4.tiles.apart.contig");
    note("lut4.fwht32");
    note("affine.gather_qmm");
    let got = take();
    assert_eq!(
        got.matching("lut4.tiles"),
        2,
        "two tile specializations: {:?}",
        got.rows()
    );
    assert_eq!(
        got.matching("lut4"),
        3,
        "tiles plus fwht32: {:?}",
        got.rows()
    );
    assert_eq!(
        got.matching("affine"),
        1,
        "affine must not absorb the lut4 sites"
    );
    assert_eq!(
        got.total(),
        4,
        "the lanes must not double-count: {:?}",
        got.rows()
    );
}

/// `counted` must return the wrapped value unchanged, so instrumentation cannot alter arithmetic.
#[test]
fn counting_does_not_change_the_value_it_wraps() {
    start();
    let doubled = counted("inject.arith", || Ok(6_i32 * 7)).expect("counted call");
    let plain = 6_i32 * 7;
    assert_eq!(doubled, plain, "the wrapper changed a value");
    assert_eq!(
        take().at("inject.arith"),
        1,
        "and the wrapper did not count the call either"
    );
}

/// The census's total must be the sum of its sites, never a separately incremented number.
///
/// Stated as a test because it is a design claim: if a future edit adds a parallel counter that does not feed
/// `sites`, the total would keep looking plausible while the per-site rows went stale.
#[test]
fn the_total_is_the_sum_of_its_sites() {
    start();
    for i in 0..17 {
        note(if i % 2 == 0 {
            "inject.even"
        } else {
            "inject.odd"
        });
    }
    let got = take();
    let summed: u32 = got.rows().iter().map(|(_, n)| n).sum();
    assert_eq!(got.total(), summed, "total drifted from the sum of sites");
    assert_eq!(got.total(), 17);
}

/// A census of nothing is empty, so a block that enqueued no work cannot report a launch count.
#[test]
fn an_empty_census_is_distinguishable_from_a_small_one() {
    start();
    let got = take();
    assert!(
        got.rows().is_empty(),
        "expected no sites, got {:?}",
        got.rows()
    );
    assert_eq!(
        got,
        Census::default(),
        "an empty census must equal a default one"
    );
}
