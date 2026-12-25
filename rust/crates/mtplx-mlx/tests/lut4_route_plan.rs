//! What a block may share, and what sharing it is worth, measured against the same reference.
//!
//! # Why the arms are three and not two
//!
//! A block calls gate, up and down with the *same* router indices. Two things were being rebuilt per call:
//! the route ordering (`RoutePlan::build`: a flatten, two argsorts and a gather) and the tile schedule
//! (`kernels::schedule`: a scatter, two prefix sums, two concatenations, an add and a floor divide). The
//! first landed as one PR and the second as another, so each needs its own arm. Reading them together would
//! credit the ordering with the schedule's saving, which is how the previous version of this test came to
//! "prove" a reduction it was not measuring.
//!
//! # The confound this version exists to remove
//!
//! The earlier test ran the unshared arm first and the shared arm second, and reported the difference as the
//! lane's effect. `kernels::schedule` builds three seed arrays through `reused()`, which caches them per
//! thread for the life of the process -- so the second arm, whatever it did, started with those nodes
//! already built and looked cheaper. The six sites that vanished (`lut4.bind.placeholder`,
//! `lut4.schedule.ones`, `lut4.schedule.zeros`) are exactly that cache, and a launch census of the real
//! engine showed the block's step count unchanged by the lane under test. Warm both arms before timing
//! either, and assert on the sites each lane actually removes, and that reading disappears.
//!
//! # What is asserted, and why it is enough
//!
//! Identical elements across all three arms: sharing hands the *same arrays* to the same kernel, so a
//! different number is a bug, not a rounding difference -- there is no tolerance here to hide behind. Fewer
//! counted steps in each successive arm, attributed to the named sites. And the census seeing the ordering
//! nodes at all, which the instrument did not do until they were counted where they are built.
//!
//! Needs the GPU: on CPU, or on a device without tensor units, the module takes its float32 reference path,
//! which derives neither plan nor schedule, and the comparison would be vacuous. That case prints `SKIPPED`
//! rather than passing quietly. Geometry and dtype follow `lut4_pairing.rs`, which builds real packed nibbles
//! and nonzero scales so no lane of the tile loop is skipped as it would be on zeros.

use mlx_rs::{Dtype, random};
use mtplx_mlx::launches;
use mtplx_mlx::{Lut4Switch, ScheduleShare, swiglu, tensor_units};

/// Small but real: 8 experts, group 32, the pack's block-32 Hadamard rotation.
const EXPERTS: i32 = 8;
/// Gate and up read the hidden width and write the intermediate one; down takes that intermediate width back
/// as its input. Both axes differ between a block's projections, which is why the schedule is keyed by the
/// tile-row count rather than assumed equal.
const HIDDEN: i32 = 128;
const INTERMEDIATE: i32 = 64;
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

/// Which of a block's hand-offs are in play for one call of it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Arm {
    /// Every projection derives its own ordering and its own schedule: the pre-lane block.
    Nothing,
    /// Gate hands its ordering to up and down; each still builds its schedule.
    Plan,
    /// The ordering and, within it, one schedule per tile-row count: the block as it now runs.
    PlanAndSchedule,
}

impl Arm {
    fn shares_plan(self) -> bool {
        !matches!(self, Arm::Nothing)
    }
}

/// One arm's record: the block's output elements, the graph steps its launches enqueued, and the per-site
/// counts those steps came from. A struct rather than a triple because the assertions below compare all three
/// between arms, and `nothing.hist` says what it is while a bare `.2` does not.
struct Run {
    out: Vec<f32>,
    steps: u32,
    hist: Vec<(String, u32)>,
}

/// One block -- gate, up, `swiglu`, down -- run under `arm`, returning its output elements and the graph
/// steps its launches enqueued.
fn block(
    gate: &Lut4Switch,
    up: &Lut4Switch,
    down: &Lut4Switch,
    x: &mlx_rs::Array,
    indices: &mlx_rs::Array,
    arm: Arm,
) -> Result<Run, String> {
    // The lane is a thread choice, so it is forced here rather than by an environment variable this process
    // has already read: the off arm has to be reachable without restarting, or nothing is compared.
    let _share = ScheduleShare::force(arm == Arm::PlanAndSchedule);
    let (gated, _, plan) = gate
        .forward_planned(x, indices, false, false)
        .map_err(|e| e.to_string())?;
    let (up_out, _, _) = up
        .forward_with_plan(
            x,
            indices,
            false,
            false,
            if arm.shares_plan() {
                plan.as_ref()
            } else {
                None
            },
        )
        .map_err(|e| e.to_string())?;
    let product = swiglu(&gated, &up_out).map_err(|e| e.to_string())?;
    let (out, _, _) = down
        .forward_with_plan(
            &product,
            indices,
            false,
            false,
            if arm.shares_plan() {
                plan.as_ref()
            } else {
                None
            },
        )
        .map_err(|e| e.to_string())?;
    // One census for the whole block: taking it between the projections would price only the last call and
    // read the first two as free.
    let census = launches::take();
    out.eval().map_err(|e| e.to_string())?;
    // The launch writes bf16, and `as_slice::<f32>` on a bf16 buffer panics inside MLX rather than returning
    // an error, so the conversion is explicit.
    let host = out.as_dtype(Dtype::Float32).map_err(|e| e.to_string())?;
    Ok(Run {
        out: host.as_slice::<f32>().to_vec(),
        steps: census.total(),
        hist: census
            .rows()
            .into_iter()
            .map(|(site, count)| (site.to_string(), count))
            .collect(),
    })
}

/// Run `arm` twice and keep the second run, so no arm's count is paid for by a first call that built the
/// per-thread constants `reused()` caches. Every arm below therefore starts with the same warm cache, and
/// the difference between them is the difference between the lanes.
fn warm(
    gate: &Lut4Switch,
    up: &Lut4Switch,
    down: &Lut4Switch,
    x: &mlx_rs::Array,
    indices: &mlx_rs::Array,
    arm: Arm,
) -> Result<Run, String> {
    block(gate, up, down, x, indices, arm)?;
    block(gate, up, down, x, indices, arm)
}

fn count(hist: &[(String, u32)], site: &str) -> u32 {
    hist.iter()
        .find(|(name, _)| name == site)
        .map_or(0, |(_, n)| *n)
}

#[test]
fn sharing_a_blocks_plan_and_schedule_is_identical_cheaper_and_seen_by_the_census()
-> Result<(), String> {
    if !tensor_units() {
        println!("SKIPPED: no tensor units on this device, so the tile path never runs");
        return Ok(());
    }
    let gate = switch(10, HIDDEN, INTERMEDIATE)?;
    let up = switch(25, HIDDEN, INTERMEDIATE)?;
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
    // Repeats and a duplicate pair on purpose: the identity ordering would hide both a wrong inverse and a
    // tie handled differently between the arms.
    let indices = mlx_rs::Array::from_slice(&[1i32, 5, 5, 2, 0, 1, 7, 3], &[TOKENS, TOP_K]);

    // A call outside every arm, so the first arm is not measured against a cold thread either.
    block(&gate, &up, &down, &x, &indices, Arm::PlanAndSchedule)?;

    let nothing = warm(&gate, &up, &down, &x, &indices, Arm::Nothing)?;
    let ordered = warm(&gate, &up, &down, &x, &indices, Arm::Plan)?;
    let shared = warm(&gate, &up, &down, &x, &indices, Arm::PlanAndSchedule)?;

    assert_eq!(
        nothing.out, ordered.out,
        "sharing the route ordering changed the block's output"
    );
    assert_eq!(
        nothing.out, shared.out,
        "sharing the block's tile schedule changed the block's output"
    );

    // The blindness guard: the ordering's nodes must be counted, or a census cannot see the lane, which is
    // what let an unchanged 1,884 be read as a null result.
    assert!(
        count(&nothing.hist, "lut4.route_plan.argsort") > 0,
        "the census saw no route-ordering node, so it cannot price the lane: {:?}",
        nothing.hist
    );
    assert!(
        count(&nothing.hist, "lut4.schedule.cumsum") > 0,
        "the census saw no schedule node, so the tile path did not run: {:?}",
        nothing.hist
    );

    let plan_saves = i64::from(nothing.steps) - i64::from(ordered.steps);
    let schedule_saves = i64::from(ordered.steps) - i64::from(shared.steps);
    println!(
        "steps per block: nothing {}, plan {}, plan+schedule {}",
        nothing.steps, ordered.steps, shared.steps
    );
    for (label, hist) in [
        ("nothing", &nothing.hist),
        ("plan", &ordered.hist),
        ("plan+schedule", &shared.hist),
    ] {
        println!(
            "  {label:14} order {} schedule {}",
            count(hist, "lut4.route_plan.argsort") + count(hist, "lut4.route_plan.argsort_inv"),
            count(hist, "lut4.schedule.cumsum")
        );
    }
    assert!(
        plan_saves > 0,
        "sharing the ordering saved nothing: {} -> {}",
        nothing.steps,
        ordered.steps
    );
    assert!(
        schedule_saves > 0,
        "sharing the schedule saved nothing: {} -> {}",
        ordered.steps,
        shared.steps
    );
    // Each lane must show up in its own sites, or a saving came from somewhere unaccounted.
    assert_eq!(
        count(&shared.hist, "lut4.route_plan.argsort"),
        1,
        "only the first launch should order the routes"
    );
    assert!(
        count(&shared.hist, "lut4.schedule.cumsum") < count(&nothing.hist, "lut4.schedule.cumsum"),
        "the schedule sites did not fall: {:?} -> {:?}",
        nothing.hist,
        shared.hist
    );
    Ok(())
}

#[test]
fn the_schedule_choice_is_a_thread_guard_that_nests_and_restores() {
    // The lane's A/B switch is a thread choice, so the thing worth pinning is the choice's own discipline:
    // that dropping a guard returns the previous value rather than clearing it, that guards nest, and that
    // the default is on unless an operator exported a false spelling. If `force` leaked, every arm of the
    // test above would silently run the same configuration -- and the counts it prints would still look
    // like a result.
    let default = ScheduleShare::enabled();
    let outer = ScheduleShare::force(false);
    assert!(
        !ScheduleShare::enabled(),
        "force(false) did not reach this thread"
    );
    let inner = ScheduleShare::force(true);
    assert!(ScheduleShare::enabled(), "the inner guard did not win");
    drop(inner);
    assert!(
        !ScheduleShare::enabled(),
        "dropping the inner guard lost the outer one"
    );
    drop(outer);
    assert_eq!(
        ScheduleShare::enabled(),
        default,
        "dropping the last guard did not restore the process default"
    );

    // The default is on unless exported falsy; that reading is tested in `lut4.rs`, where it is written,
    // rather than restated here as a copy that would pass whatever the crate did.
}
