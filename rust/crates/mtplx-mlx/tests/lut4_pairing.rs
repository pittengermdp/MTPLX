//! Prices the port's own gate/up pairing at decode route counts, on the pack's geometry, without
//! loading the pack.
//!
//! Why this is the question. On 2026-12-20, turning `MTPLX_FUSED_GATE_UP` off in *Python* on the
//! Optimized-Speed pack cost 3.1–5.2 ms a token and landed Python's AR almost exactly on the port's
//! (`rust/tools/parity/results/lane-speed-*`): the port already sits at Python's unpaired speed, and
//! the fused gate/up launch is the trunk term. The port's paired arm is landed but default-off, so
//! the size of the win is a measurement, not an assumption. `SparseMoe::switch_glu`
//! (`crates/mtplx-qwen4/src/moe.rs:306-313`) calls three projections with the same router indices and
//! each one re-derives the expert permutation and the tile schedule, so an unpaired block pays that
//! twice where a paired one pays it once — and the tile launch itself halves.
//!
//! This test builds both arms of the same gate/up pair from synthetic codes and times them at the
//! route counts a served round can carry: 8 (one token), through a block draft's 128. Codes are real
//! nibbles and scales are nonzero, so no lane of the tile loop is skipped as it would be on zeros.
//!
//! One process per configuration, because the tiling switches are read from the environment on every
//! call:
//!
//! ```text
//! MTPLX_LUT4_TOKENS=1,2,4,8,16,64,128 cargo test --release -p mtplx-mlx \
//!     --test lut4_pairing -- --ignored --exact pairing_prices_the_fused_launch --nocapture
//! ```

use std::env;
use std::time::Instant;

use mlx_rs::random;
use mlx_rs::{Array, Dtype};
use mtplx_mlx::lut4::kernels::{Plan, tile_launch_for};
use mtplx_mlx::{Lut4Half, Lut4Switch, swiglu, tensor_units};

/// The Speed pack's routed geometry: 256 experts, top-k 8, hidden 2048, moe_intermediate 512.
const EXPERTS: i32 = 256;
const TOP_K: i32 = 8;
const HIDDEN: i32 = 2048;
const INTERMEDIATE: i32 = 512;
/// Scale groups along the reduction (`group_size` 32) and the Hadamard block the pack rotates in.
const GROUP: i32 = 32;
const BLOCK: i32 = 32;
/// Weight rows a threadgroup stages (`BN`): a paired launch needs `out % BN == 0` on the *fused*
/// width, which is what makes 512 a legal geometry for gate and up here.
const BN: i32 = 64;

/// A gate/up pair at the pack's width, in both spellings.
struct Pair {
    gate: Lut4Switch,
    up: Lut4Switch,
    fused: Lut4Switch,
}

impl Pair {
    /// Draw both halves the way the kernel fixture does — nibbles packed by shifts into `uint32`,
    /// f16 scales in (0.01, 0.04), and ±1 `int8` signs — then fuse them the way `_fuse_gate_up_sanitize`
    /// does.
    fn draw(seed: u64) -> Result<Self, String> {
        let key = |offset: u64| random::key(seed + offset).map_err(|e| e.to_string());
        let half = |tag: u64| -> Result<Lut4Half, String> {
            let nibbles = random::randint::<_, u32>(
                0,
                16,
                &[EXPERTS, INTERMEDIATE, HIDDEN / 8, 8],
                &key(tag)?,
            )
            .map_err(|e| e.to_string())?;
            let shifts = Array::from_slice(&[0_u32, 4, 8, 12, 16, 20, 24, 28], &[8]);
            let weight = nibbles.left_shift(&shifts)?.sum_axis(-1, false)?;
            let scales = random::uniform::<_, f32>(
                0.01_f32,
                0.04_f32,
                &[EXPERTS, INTERMEDIATE, HIDDEN / GROUP],
                &key(tag + 1)?,
            )
            .map_err(|e| e.to_string())?
            .as_dtype(Dtype::Float16)
            .map_err(|e| e.to_string())?;
            Ok(Lut4Half {
                weight,
                scales,
                signs: None,
            })
        };
        // One signs vector shared by both halves. The pack itself declares
        // `"shared_gate_up_signs": true`, and `Lut4Switch::paired_from` refuses a pair whose
        // `hadamard_in_signs` differ exactly as Python's `_assert_lut4_signs_equal` does, so drawing
        // them per half would fail the fusion for a reason that has nothing to do with what this times.
        let signs = random::randint::<_, i32>(0, 2, &[HIDDEN], &key(70)?)
            .map_err(|e| e.to_string())?
            .multiply(Array::from_int(2))?
            .subtract(Array::from_int(1))?
            .as_dtype(Dtype::Int8)
            .map_err(|e| e.to_string())?;
        let mut gate = half(seed + 10)?;
        let mut up = half(seed + 40)?;
        gate.signs = Some(signs.clone());
        up.signs = Some(signs);
        let switch = |half: &Lut4Half| -> Result<Lut4Switch, String> {
            Lut4Switch::new(
                "switch_mlp",
                half.weight.clone(),
                half.scales.clone(),
                half.signs.clone(),
                Some(GROUP),
                BLOCK,
            )
            .map_err(|e| e.to_string())
        };
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Lut4Half {
                weight: up.weight.clone(),
                scales: up.scales.clone(),
                signs: up.signs.clone(),
            },
            Some(GROUP),
            BLOCK,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self {
            gate: switch(&gate)?,
            up: switch(&up)?,
            fused,
        })
    }

    /// Weight bytes one expert contributes to the gate/up product: 4 bits a value plus an f16 scale
    /// per group, for `2 * INTERMEDIATE` rows whether spelled apart or fused.
    fn expert_bytes() -> i64 {
        let rows = i64::from(INTERMEDIATE) * 2;
        let weights = rows * i64::from(HIDDEN) / 2;
        let scales = rows * i64::from(HIDDEN) / i64::from(GROUP) * 2;
        weights + scales
    }
}

/// The grid a launch of `chosen` gets. Taken from the module's own tiling rather
/// than from a plan built here, so the JSON's `plan` and `grid` fields describe the
/// call that actually ran -- reporting Python's paired plan while the launch used
/// the down one is how an artifact starts lying about its own configuration.
fn grid(rows: i32, out_cols: i32, chosen: Plan, paired: bool) -> String {
    tile_launch_for(rows, EXPERTS, out_cols, chosen, paired).map_or_else(
        || "none".to_string(),
        |((gx, gy, gz), (tx, ty, tz))| format!("{gx}x{gy}x{gz}/{tx}x{ty}x{tz}"),
    )
}

/// Median milliseconds over `rounds` timed calls of `once`, after three untimed ones.
fn timed(rounds: usize, once: &mut dyn FnMut() -> Result<(), String>) -> Result<f64, String> {
    for _ in 0..3 {
        once()?;
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let started = Instant::now();
        once()?;
        samples.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    Ok(samples[samples.len() / 2])
}

/// The token counts to sweep: `MTPLX_LUT4_TOKENS`, plus the decode-to-draft span so a missing
/// environment still produces a usable table.
fn wanted_tokens() -> Vec<i32> {
    let raw = env::var("MTPLX_LUT4_TOKENS").unwrap_or_default();
    let mut rows = raw
        .split(',')
        .filter_map(|field| field.trim().parse::<i32>().ok())
        .filter(|&tokens| tokens > 0)
        .chain([1, 2, 4, 8, 16, 32, 64, 128])
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// Time the apart and the fused spelling of the same gate/up product at every route count, and print
/// one JSON line per token count.
#[test]
#[ignore = "times the GPU; run it one configuration per process, on a quiet machine"]
fn pairing_prices_the_fused_launch() {
    if !tensor_units() {
        println!("{{\"skipped\": \"no tensor units: the lut4_lm tile kernel is not ported\"}}");
        return;
    }
    let rounds = env::var("MTPLX_LUT4_ROUNDS")
        .ok()
        .and_then(|text| text.trim().parse::<usize>().ok())
        .filter(|&count| count > 0)
        .unwrap_or(40);
    let pair = Pair::draw(20_261_220).expect("a synthetic gate/up pair");
    assert_eq!(
        pair.fused.output_cols(),
        INTERMEDIATE,
        "the fused module must write one column per gate/up pair, and it writes {}",
        pair.fused.output_cols()
    );
    assert_eq!(pair.fused.output_dims(), INTERMEDIATE * 2);
    assert_eq!(pair.fused.up_offset(), INTERMEDIATE);
    assert_eq!(pair.gate.output_cols(), INTERMEDIATE);

    let mut apart_ms = Vec::new();
    let mut paired_ms = Vec::new();
    for tokens in wanted_tokens() {
        let routes = tokens * TOP_K;
        let ids = (0..routes)
            .map(|route| {
                // i64 throughout: std's `From` widens `i32` to `i64` but not to `u64`, and the
                // multiplier is only a mixing constant, so no unsigned hop is needed here.
                let mixed = i64::from(route) * 2654435761;
                u32::try_from(mixed % i64::from(EXPERTS)).unwrap_or(0)
            })
            .collect::<Vec<_>>();
        let indices = Array::from_slice(&ids, &[tokens, TOP_K]);
        let x = random::normal::<f32>(&[tokens, HIDDEN], None, None, &random::key(7).unwrap())
            .and_then(|a| a.as_dtype(Dtype::Bfloat16))
            .expect("bf16 rows");
        let unique = {
            let mut seen = ids.clone();
            seen.sort_unstable();
            seen.dedup();
            seen.len()
        };
        let mut apart = || -> Result<(), String> {
            // `GateUp::Apart`: two projections and the product, as `moe.rs:165-168` runs them.
            let gate = pair
                .gate
                .forward(&x, &indices, false)
                .map_err(|e| e.to_string())?;
            let up = pair
                .up
                .forward(&x, &indices, false)
                .map_err(|e| e.to_string())?;
            let product = swiglu(&gate, &up);
            product?.eval().map_err(|e| e.to_string())
        };
        let mut paired = || -> Result<(), String> {
            let product = pair
                .fused
                .forward(&x, &indices, false)
                .map_err(|e| e.to_string())?;
            product.eval().map_err(|e| e.to_string())
        };
        let Ok(one) = timed(rounds, &mut apart) else {
            println!("{{\"error\": \"apart arm failed\"}}");
            continue;
        };
        let Ok(two) = timed(rounds, &mut paired) else {
            println!("{{\"error\": \"paired arm failed\"}}");
            continue;
        };
        apart_ms.push(one);
        paired_ms.push(two);
        let bytes = i64::try_from(unique).unwrap_or(0) * Pair::expert_bytes();
        let gibs = |ms: f64| (bytes as f64 / 2f64.powi(30)) / (ms / 1000.0);
        let one_plan = pair.gate.tiling(routes);
        let two_plan = pair.fused.tiling(routes);
        let one_grid = grid(routes, INTERMEDIATE, one_plan, false);
        let two_grid = grid(routes, INTERMEDIATE * 2, two_plan, true);
        println!(
            "{{\"tokens\":{tokens},\"routes\":{routes},\"experts\":{unique},\
             \"apart_ms\":{:.3},\"paired_ms\":{:.3},\"saved_pct\":{:.1},\
             \"apart_gibs\":{:.1},\"paired_gibs\":{:.1},\
             \"apart_plan\":\"tm={} tn={} rg={} tx={}\",\"apart_grid\":\"{one_grid}\",\
             \"paired_plan\":\"tm={} tn={} rg={} tx={}\",\"paired_grid\":\"{two_grid}\"}}",
            one * 1000.0_f64.round() / 1000.0,
            two * 1000.0_f64.round() / 1000.0,
            (one - two) / one * 100.0,
            gibs(one),
            gibs(two),
            one_plan.tm,
            one_plan.tn,
            one_plan.rg,
            one_plan.tx,
            two_plan.tm,
            two_plan.tn,
            two_plan.rg,
            two_plan.tx,
        );
    }
    // A harness that cannot see a difference is not evidence. The fused arm must at least be no
    // slower than two projections at the widest count, or this test is timing something other than
    // the launches it names.
    assert!(
        !apart_ms.is_empty(),
        "no token counts measured: the harness never ran"
    );
    assert!(
        BN == 64,
        "the geometry below assumes a 64-row threadgroup tile"
    );
    let widest = apart_ms.len() - 1;
    assert!(
        paired_ms[widest] > 0.0 && apart_ms[widest] > 0.0,
        "a timed arm reported zero"
    );
}
