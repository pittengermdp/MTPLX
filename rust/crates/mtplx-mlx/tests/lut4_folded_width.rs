//! A fold-carrying paired module must never be handed the narrow tile width.
//!
//! # Why this exists
//!
//! `BN=32` shipped as the default for decode launches, and it is legal only where the epilogue does not carry
//! the block-32 rotation fold: a folded launch spreads 32 output columns over `BN / 2` staged weight rows, so
//! `BN = 32` would leave it 16. `kernels::tiles` refuses that combination — the right outcome for a mis-set
//! plan, and a hard HTTP 500 inside a server.
//!
//! The first version of the policy derived the fold from the *launch's* pairing (`self.paired &&
//! paired_plan`), while the kernel binds `PAIR` to `switch.paired` — the module's. `paired_plan_enabled()`
//! defaults **off**, so a paired module carrying `out_h32` answered "unfolded", took `BN = 32`, was compiled as
//! `PAIR && OUT_H32`, and was refused at launch. The scheduled 2026-12-25 01:00 fused-gate window hit exactly
//! that on its `paired_h32` arm: `lut4_lm tiles: a paired folded launch needs BN / 2 >= 32, got BN 32`. The
//! served default was untouched, because the port's fold is off unless an operator arms it — which is why every
//! gate run before the nightly, including the whole identity battery, was green.
//!
//! # What this asserts, and what it does not
//!
//! Not the width arithmetic (`kernels::the_fold_decides_the_width_of_a_decode_plan` covers that). This pins the
//! thing that actually broke: that the flag `tiling_with` hands the plan and the flag `tiles` checks against
//! come from the same predicate. So it drives `paired_plan` both ways — the axis the bug lived on — and checks
//! `plan_for` agrees. Nothing launches, so it runs on any machine in milliseconds, folded or not.

use mlx_rs::{Array, Dtype};
use mtplx_mlx::{Lut4Half, Lut4Switch};

/// The geometry `kernels.rs` uses for its folded-module test.
fn module(experts: i32, out: i32, inputs: i32, group: i32, block: i32) -> Lut4Switch {
    // u32 packed codes, float16 scales and int8 signs: zeros or an i32 weight would not be a lut4_lm module,
    // and the fold's own admission check is what this fixture has to pass.
    let codes = Array::from_slice(
        &vec![1_u32; usize::try_from(experts * out * (inputs / 8)).unwrap_or(0)],
        &[experts, out, inputs / 8],
    );
    let scales = Array::from_slice(
        &vec![0.01_f32; usize::try_from(experts * out * (inputs / group)).unwrap_or(0)],
        &[experts, out, inputs / group],
    )
    .as_dtype(Dtype::Float16)
    .expect("scales");
    let signs = Array::from_slice(&vec![1_i8; usize::try_from(inputs).unwrap_or(0)], &[inputs]);
    Lut4Switch::new(
        "switch_mlp",
        codes,
        scales,
        Some(signs),
        Some(group),
        block,
    )
    .expect("module")
}

fn half(experts: i32, out: i32, inputs: i32, group: i32) -> Lut4Half {
    let m = module(experts, out, inputs, group, 32);
    Lut4Half {
        weight: m.weight.clone(),
        scales: m.scales.clone(),
        signs: m.signs.clone(),
    }
}

#[test]
fn a_rotated_paired_module_keeps_the_wide_tile_whatever_the_plan_switch_says() {
    let fused = Lut4Switch::paired_from(
        "switch_mlp",
        half(1, 64, 128, 64),
        half(1, 64, 128, 64),
        Some(64),
        32,
    )
    .expect("paired module");
    let down = module(1, 64, 64, 64, 32);
    let folded = fused
        .clone()
        .with_down_rotation(&down)
        .expect("a lut4_lm down module at block 32 qualifies");
    assert!(
        folded.paired && folded.out_h32,
        "the fixture must be the case the nightly armed"
    );

    // `paired_plan` both ways is the point: the bug appeared exactly when the plan switch was off while the
    // module stayed paired, because the kernel's PAIR flag follows the module, not the switch.
    for paired_plan in [false, true] {
        let plan = folded.tiling_with(8, Some(40), paired_plan);
        assert_eq!(
            plan.bn, 64,
            "a fold-carrying paired module must not select BN {} (paired_plan={paired_plan})",
            plan.bn
        );
        assert!(
            plan.out_step(true) >= 32,
            "its columns per threadgroup must satisfy the guard the launch will check: {plan:?}"
        );
        assert!(plan.valid(), "at 64 this is Python's plan, so it is valid: {plan:?}");
    }
    assert_eq!(
        folded.plan_for(8, Some(40)).bn,
        64,
        "plan_for must agree with tiling_with about the fold"
    );

    // And the fix is not "never narrow": an unrotated paired module -- what the port runs by default -- and an
    // unpaired module still take the narrow width.
    assert!(
        !fused.out_h32,
        "a paired module without the rotation must not claim one"
    );
    assert_eq!(
        fused.tiling_with(8, Some(40), true).bn,
        32,
        "an unrotated paired launch still narrows"
    );
    assert_eq!(
        down.tiling_with(8, Some(40), false).bn,
        32,
        "and so does a genuinely unpaired module"
    );
}
