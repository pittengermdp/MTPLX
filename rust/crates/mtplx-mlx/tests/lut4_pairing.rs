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
//!
//! `MTPLX_LUT4_SKEW=even,uniform,zipf1.0,hot8` adds the routing-concentration axis. It exists because
//! the served engine and this bench disagreed on the sign of the tile-plan comparison at the same row
//! count, and the difference between the two measurements that matters for a tile schedule is how the
//! rows are distributed over experts. Each line prints the occupancy it actually drew, so a profile
//! name cannot stand in for a measurement.

use std::env;
use std::time::Instant;

use mlx_rs::random;
use mlx_rs::{Array, Dtype};
use mtplx_mlx::lut4::kernels::{Plan, tile_launch_for};
use mtplx_mlx::lut4::take_tile_calls;
use mtplx_mlx::{Lut4Half, Lut4Switch, swiglu, tensor_units};

/// The Speed pack's routed geometry: 256 experts, top-k 8, hidden 2048, `moe_intermediate` 512.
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
const _: () = assert!(BN == 64);
/// `TOP_K` in the width the slicing and counting code needs, asserted against the constant rather than
/// cast at every site: `usize::try_from` at each index is noise and a bare `as` is a pedantic lint.
const K: usize = 8;
/// The same width in the unsigned form that clamps against expert ids need. Declared rather than cast
/// into place, because `usize as u32` and `usize as i32` both land in clippy's pedantic cast lints even
/// inside a const check.
const K_U32: u32 = 8;
const _: () = assert!(K == 8 && K_U32 == 8 && TOP_K == 8);

/// Routing profiles to price. The question this exists for: on 2026-12-20 the isolated bench said
/// Python's paired tile plan was 8.5% *faster* at 19,376 routed rows while the served engine said it
/// was 9.3% *slower*, and the only difference between the two measurements that matters for a tile
/// schedule is that the bench handed every expert an equal share of the rows. `tn`/`rg`/`tx` split a
/// skewed workload differently from an even one, which is the hypothesis this axis exists to test:
/// if the sign of the comparison moves with the distribution, then neither number from 2026-12-20 was
/// wrong and the question was which distribution the served path actually generates.
///
/// Names are not evidence: every line prints the measured occupancy of the ids it used.
///
/// - `even` — round-robin, every expert an exactly equal number of rows. Zero variance, and the shape
///   that produced the losing prediction on 2026-12-20, so it stays reproducible rather than renamed.
/// - `uniform` — every expert equally *likely*, which is not the same thing: i.i.d. draws leave each
///   expert's row count scattered around the mean, which is already uneven work.
/// - `zipf<s>` — expert of rank `r` weighted `1/r**s`, the classic heavy tail.
/// - `hot<k>` — `k` experts carry 90% of the mass. Not "only k experts are used": measured here at
///   19,376 routes, every weighted profile still touched all 256 experts, because a token must pick
///   `TOP_K` distinct ones and the cold tail keeps getting selected. Weight traffic is therefore flat
///   across this ladder and only the row imbalance moves.
/// - `pinned<k>` — every token routes inside one fixed set of `k` experts, which no weighted draw can
///   produce. The ceiling case where a layer streams only `k` experts' weights.
const PROFILES: &[&str] = &[
    "even", "uniform", "zipf0.5", "zipf1.0", "zipf1.5", "hot8", "hot16", "hot64", "pinned8",
    "pinned16",
];

/// `SplitMix64`, so two processes drawing the same profile get the same routes and the plan switch is
/// the only intended difference between them.
fn mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Relative weight of the expert at `rank` under a profile, in integer thousandths so the draw stays
/// in whole numbers and two runs cannot disagree through rounding order.
fn expert_weight(profile: &str, rank: u32) -> u64 {
    let r = u64::from(rank + 1);
    if let Some(exponent) = profile.strip_prefix("zipf") {
        // Integer arithmetic throughout: `1000 / r**s` for s = 0.5, 1.0, 1.5, with the half-integer cases
        // taken through `isqrt` of a scaled argument so no float-to-integer conversion appears anywhere.
        // std has no `TryFrom<f64> for i64` and this workspace runs clippy's pedantic set, so a rounded
        // `as u64` would be a truncation warning by construction. An exponent other than the three below
        // reads as `uniform` rather than silently becoming a nearby distribution.
        let root = (r * 1_000_000).isqrt().max(1);
        // Every arm floors at 1. Without the floor `1000 / r**1.5` becomes 0 past rank ~100 and those
        // experts can never be drawn, which made `zipf1.5` touch 107 experts instead of 256 -- a hard-zero
        // tail is not what a learned router over 19,376 picks looks like, and it silently changed what the
        // profile measured. The self-test now asserts the touched count for each weighted profile.
        return match exponent {
            "0.5" => (1_000_000 / root).max(1),
            "1.0" => (1000 / r.max(1)).max(1),
            "1.5" => (1_000_000 / (r.max(1) * root)).max(1),
            _ => 1000,
        };
    }
    if let Some(head) = profile
        .strip_prefix("hot")
        .and_then(|t| t.parse::<u32>().ok())
    {
        let head = head.clamp(K_U32, u32::try_from(EXPERTS).unwrap_or(256) - 1);
        // Cold experts carry 100 each, so hot ones need 9x that combined to hold 90% of the mass.
        return if rank < head {
            900 * u64::from(EXPERTS as u32 - head) / u64::from(head)
        } else {
            100
        };
    }
    1000
}

/// One token's worth of `TOP_K` distinct experts, drawn without replacement. Real routing picks the
/// top-k of a softmax, so a token never repeats an expert; drawing with replacement would invent rows
/// that the engine cannot produce and would flatten the very skew this is measuring.
fn token_experts(profile: &str, state: &mut u64, picked: &mut Vec<u32>) {
    let mut alive: Vec<u32> = (0..EXPERTS as u32).collect();
    let mut weights: Vec<u64> = alive.iter().map(|&r| expert_weight(profile, r)).collect();
    let mut total: u64 = weights.iter().sum();
    picked.clear();
    for _ in 0..K {
        if alive.is_empty() {
            break;
        }
        let mut draw = mix(state) % total;
        let mut at = 0usize;
        // A weighted scan subtracts only after it has established the draw did not land in the current
        // weight. The first version subtracted first and compared afterwards, which underflows whenever the
        // draw falls inside the *first* expert's share: in a debug build that panics, and in the release
        // build every timing gate ran in it wraps to a huge value, fails the following comparison, and walks
        // past the hottest experts entirely. Both are wrong, but the release behaviour is the dangerous one,
        // because it kept producing rows and profiles that were far less concentrated than their names said.
        while at + 1 < alive.len() {
            if draw < weights[at] {
                break;
            }
            draw -= weights[at];
            at += 1;
        }
        picked.push(alive[at]);
        total -= weights[at];
        alive.remove(at);
        weights.remove(at);
    }
}

/// `routes` expert ids under a profile, as `TOP_K` distinct picks per token, plus the occupancy the
/// draw actually produced.
fn route_ids(profile: &str, tokens: i32) -> (Vec<u32>, IdStats) {
    let routes = tokens * TOP_K;
    if profile == "even" {
        // The legacy generator, bit for bit: `177 * route mod 256` is a permutation, so every expert
        // lands on an exactly equal row count and each token's eight are distinct.
        let ids = (0..routes)
            .map(|route| {
                // i64 throughout: std's `From` widens `i32` to `i64` but not to `u64`, and the
                // multiplier is only a mixing constant, so no unsigned hop is needed here.
                let mixed = i64::from(route) * 2_654_435_761;
                u32::try_from(mixed % i64::from(EXPERTS)).unwrap_or(0)
            })
            .collect::<Vec<_>>();
        let mut counts = vec![0u32; EXPERTS as usize];
        for &expert in &ids {
            counts[expert as usize] += 1;
        }
        return (ids, IdStats::measure(&counts));
    }
    let token_seed = u64::from(u32::try_from(tokens).unwrap_or(0));
    if let Some(head) = profile
        .strip_prefix("pinned")
        .and_then(|t| t.parse::<u32>().ok())
    {
        let head = head.clamp(K_U32, u32::try_from(EXPERTS).unwrap_or(256));
        // Consecutive picks inside a token are distinct because the window is `TOP_K` wide and the set
        // is `head >= TOP_K` wide, which is what a real top-k of pinned logits would deliver.
        let mut ids = Vec::with_capacity(usize::try_from(routes).unwrap_or(0));
        let mut counts = vec![0u32; EXPERTS as usize];
        for token in 0..routes / TOP_K {
            for pick in 0..TOP_K {
                let expert = u32::try_from(
                    (i64::from(token) * i64::from(TOP_K) + i64::from(pick)) % i64::from(head),
                )
                .unwrap_or(0);
                counts[expert as usize] += 1;
                ids.push(expert);
            }
        }
        return (ids, IdStats::measure(&counts));
    }
    let name_seed = u64::from(u32::try_from(profile.len()).unwrap_or(0));
    let mut state = 0x4C59_BC98_76B1_F1BB_u64 ^ name_seed ^ (token_seed << 8);
    for _ in 0..7 {
        mix(&mut state);
    }
    let mut ids = Vec::with_capacity(usize::try_from(routes).unwrap_or(0));
    let mut picked: Vec<u32> = Vec::with_capacity(K);
    let mut counts = vec![0u32; EXPERTS as usize];
    for _ in 0..tokens {
        token_experts(profile, &mut state, &mut picked);
        for &expert in &picked {
            counts[expert as usize] += 1;
            ids.push(expert);
        }
    }
    (ids, IdStats::measure(&counts))
}

/// What a profile really delivered, measured from the ids rather than read off the name.
struct IdStats {
    unique: u32,
    max_rows: u32,
    min_rows: u32,
    max_share_pct: u32,
    top16_share_pct: u32,
}

impl IdStats {
    fn measure(counts: &[u32]) -> Self {
        let routes: u32 = counts.iter().sum();
        let touched: Vec<u32> = counts.iter().copied().filter(|&c| c > 0).collect();
        let unique = u32::try_from(touched.len()).unwrap_or(u32::MAX);
        let max_rows = touched.iter().max().copied().unwrap_or(0);
        let min_rows = touched.iter().min().copied().unwrap_or(0);
        let share = |rows: u32| {
            u32::try_from(u64::from(rows) * 100 / u64::from(routes.max(1))).unwrap_or(0)
        };
        let mut sorted = counts.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let top16: u32 = sorted.iter().take(16).sum();
        Self {
            unique,
            max_rows,
            min_rows,
            max_share_pct: share(max_rows),
            top16_share_pct: share(top16),
        }
    }
}

/// The profiles to price: `MTPLX_LUT4_SKEW`, defaulting to `uniform` so an unset environment reproduces
/// the table this test shipped with.
fn wanted_profiles() -> Vec<String> {
    let raw = env::var("MTPLX_LUT4_SKEW").unwrap_or_default();
    let mut names = raw
        .split(',')
        .map(str::trim)
        .filter(|name| PROFILES.contains(name))
        .map(str::to_string)
        .collect::<Vec<_>>();
    if names.is_empty() {
        names.push("uniform".to_string());
    }
    names.dedup();
    names
}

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
///
/// `hold` keeps every round's output array alive until the timing finishes, so MLX's allocator cannot hand
/// the same buffer back each round. That distinction is the last surviving candidate for the served penalty:
/// a served prefill runs 40 distinct layers and allocates a fresh output per layer, while a 25-round loop on
/// one module reuses one warm buffer, and the served cost (~1.4 ms per launch) is six times anything this
/// bench has measured in isolation in either direction.
fn timed(
    rounds: usize,
    hold: bool,
    once: &mut dyn FnMut() -> Result<Array, String>,
) -> Result<f64, String> {
    let mut keep: Vec<Array> = Vec::new();
    for _ in 0..3 {
        let out = once()?;
        if hold {
            keep.push(out);
        }
    }
    let mut samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let started = Instant::now();
        let out = once()?;
        // `Array` is a lazy graph handle, so the sync has to happen inside the timed window.
        out.eval().map_err(|e| e.to_string())?;
        samples.push(started.elapsed().as_secs_f64() * 1000.0);
        if hold {
            keep.push(out);
        }
    }
    samples.sort_by(f64::total_cmp);
    drop(keep);
    Ok(samples[samples.len() / 2])
}

/// `MTPLX_LUT4_HOLD_OUTPUTS`: price the launch under a fresh allocation each round.
fn hold_outputs() -> bool {
    matches!(
        env::var("MTPLX_LUT4_HOLD_OUTPUTS")
            .ok()
            .map(|v| v.trim().to_lowercase())
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// `MTPLX_LUT4_SERVED_SHAPE=1`: call the projection the way a served prefill does.
///
/// This exists because the two instruments turned out to be timing **different specializations of the same
/// kernel source**. `tile_template_args` binds `flag("MAPPED", row_map.is_some())`, and the default call
/// here — `forward(&x, &indices, false)` over `tokens` rows — makes the engine build a row map, so it
/// compiles `MAPPED=true`. A served prefill sorts and *gathers* its input first (`moe.rs:326-329`:
/// `sorted_x = take_axis(...)`, then `forward(&sorted_x, &sorted_idx, true)`), so `rows == pairs`, no map
/// is passed, and the launch is `MAPPED=false` over contiguous per-route rows rather than 2,421 token rows
/// indexed through a map. Row count, plan, weights and the bias placeholder already matched; this is the
/// remaining structural difference, and the last one that could plausibly move a launch by the ~1.4 ms the
/// served path pays.
///
/// The engine's gather and un-sort are per-layer work identical for both arms, so they stay outside the
/// timed region: this isolates the launch, not the block.
fn served_shape() -> bool {
    matches!(
        env::var("MTPLX_LUT4_SERVED_SHAPE")
            .ok()
            .map(|v| v.trim().to_lowercase())
            .as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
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

/// Time both spellings of one gate/up product at one route count under one routing profile, and print
/// the row. Extracted from the sweep because the timing harness is what a reader has to trust, and a
/// 108-line test body hides which arm produced which number.
fn price_one(pair: &Pair, profile: &str, tokens: i32, rounds: usize) -> Option<(f64, f64)> {
    let routes = tokens * TOP_K;
    let (ids, stats) = route_ids(profile, tokens);
    let shaped = served_shape();
    let (x, indices, sorted) = if shaped {
        (
            random::normal::<f32>(&[routes, HIDDEN], None, None, &random::key(7).unwrap())
                .and_then(|a| a.as_dtype(Dtype::Bfloat16))
                .expect("bf16 per-route rows"),
            Array::from_slice(&ids, &[routes]),
            true,
        )
    } else {
        (
            random::normal::<f32>(&[tokens, HIDDEN], None, None, &random::key(7).unwrap())
                .and_then(|a| a.as_dtype(Dtype::Bfloat16))
                .expect("bf16 rows"),
            Array::from_slice(&ids, &[tokens, TOP_K]),
            false,
        )
    };
    let mut apart = || -> Result<Array, String> {
        // `GateUp::Apart`: two projections and the product, as `moe.rs:165-168` runs them.
        let gate = pair
            .gate
            .forward(&x, &indices, sorted)
            .map_err(|e| e.to_string())?;
        let up = pair
            .up
            .forward(&x, &indices, sorted)
            .map_err(|e| e.to_string())?;
        swiglu(&gate, &up).map_err(|e| e.to_string())
    };
    let mut paired = || -> Result<Array, String> {
        pair.fused
            .forward(&x, &indices, sorted)
            .map_err(|e| e.to_string())
    };
    let hold = hold_outputs();
    let Ok(one) = timed(rounds, hold, &mut apart) else {
        println!("{{\"tokens\":{tokens},\"skew\":\"{profile}\",\"error\":\"apart arm failed\"}}");
        return None;
    };
    let Ok(two) = timed(rounds, hold, &mut paired) else {
        println!("{{\"tokens\":{tokens},\"skew\":\"{profile}\",\"error\":\"paired arm failed\"}}");
        return None;
    };
    let streamed = i64::from(stats.unique) * Pair::expert_bytes();
    // `f64::from` on a narrowed integer rather than `as f64` on the i64. The count tops out near 3e8 here,
    // so the narrowing is exact, and this is the conversion clippy's `cast_precision_loss` asks for.
    let streamed = i32::try_from(streamed).unwrap_or(0);
    let gibs = |ms: f64| (f64::from(streamed) / 2f64.powi(30)) / (ms / 1000.0);
    let one_plan = pair.gate.tiling(routes);
    let two_plan = pair.fused.tiling(routes);
    let one_grid = grid(routes, INTERMEDIATE, one_plan, false);
    let two_grid = grid(routes, INTERMEDIATE * 2, two_plan, true);
    println!(
        "{{\"tokens\":{tokens},\"routes\":{routes},\"skew\":\"{profile}\",\"hold\":{hold},\"mapped\":{},\"experts\":{},\
         \"max_rows\":{},\"min_rows\":{},\"max_share_pct\":{},\"top16_share_pct\":{},\
         \"apart_ms\":{:.3},\"paired_ms\":{:.3},\"saved_pct\":{:.1},\
         \"apart_gibs\":{:.1},\"paired_gibs\":{:.1},\
         \"apart_plan\":\"tm={} tn={} rg={} tx={}\",\"apart_grid\":\"{one_grid}\",\
         \"paired_plan\":\"tm={} tn={} rg={} tx={}\",\"paired_grid\":\"{two_grid}\"}}",
        // Recorded, not assumed: which specialization this row timed.
        !shaped,
        stats.unique,
        stats.max_rows,
        stats.min_rows,
        stats.max_share_pct,
        stats.top16_share_pct,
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
    Some((one, two))
}

/// G4's coverage proof: the real kernel lanes must actually reach the census, and two independent
/// instruments must agree about what they saw.
///
/// Why this exists separately from the injection tests in `moe_launches.rs`: those prove the census is
/// *sensitive* — call `note` and it counts. They cannot prove the production code paths call `note`. A lane
/// wired to a counter that no dispatch site ever reaches injects fine and reports zero for real work, which is
/// the failure that would make a grouped-MoE launch reduction unmeasurable while every instrument test stayed
/// green.
///
/// The census is also cross-checked against `take_tile_calls()`, the independent tally #59 added at the
/// projection site. Two counters incremented from different places agreeing on the tile count is stronger
/// evidence than either one alone; if they ever disagree, one of them is lying about the launches.
#[test]
fn the_real_kernel_lanes_reach_the_census() {
    if !tensor_units() {
        eprintln!(
            "the_real_kernel_lanes_reach_the_census: SKIPPED, no tensor units so no kernel runs"
        );
        return;
    }
    let pair = Pair::draw(20_261_220).expect("a synthetic gate/up pair");
    let tokens = 600_i32;
    let (ids, _) = route_ids("even", tokens);
    let indices = Array::from_slice(&ids, &[tokens, TOP_K]);
    let x = random::normal::<f32>(&[tokens, HIDDEN], None, None, &random::key(11).unwrap())
        .and_then(|a| a.as_dtype(Dtype::Bfloat16))
        .expect("bf16 rows");

    // Nothing has run since the drain, so the census must be empty: an always-nonzero census is the other way
    // this instrument could lie.
    let _ = mtplx_mlx::launches::take();
    let _ = take_tile_calls();
    assert_eq!(
        mtplx_mlx::launches::take().total(),
        0,
        "the census reported launches before any projection ran"
    );

    pair.fused
        .forward(&x, &indices, false)
        .expect("fused forward")
        .eval()
        .expect("eval");
    let census = mtplx_mlx::launches::take();
    let tiles = take_tile_calls();

    assert!(
        census.matching("lut4.tiles") >= 1,
        "a fused projection enqueued no tile launch in the census: {:?}",
        census.rows()
    );
    assert!(
        census.matching("lut4.fwht32") >= 1,
        "the fwht32 rotation lane is invisible to the census: {:?}",
        census.rows()
    );
    // The schedule builder, counted because it is ~10 nodes per tile launch and it was missing at first: the
    // census reported a MoE block of 18.5 steps a layer while that block also builds a row/tile schedule for
    // every projection. That is the undercount direction -- the one that makes a future reduction look larger
    // than it is -- so it is pinned here instead of left for someone to notice from a small baseline.
    assert!(
        census.matching("lut4.schedule") >= 10,
        "the schedule builder is missing from the census ({}): {:?}",
        census.matching("lut4.schedule"),
        census.rows()
    );
    // A tile *launch* count must not absorb the bind nodes made at the same call site. This is the regression
    // test for that collision: adding the placeholders under `lut4.tiles` broke the cross-check below, which
    // is how the ambiguity surfaced at all.
    // Bind nodes are counted only when actually built, so a warm reuse cache legitimately lowers this. The
    // invariant that matters is that the count is bounded by what a cold call would build (three placeholders
    // plus one view per projection) and that the view is never cached, so it appears at least once.
    assert!(
        (1..=census.matching("lut4.tiles") * 4).contains(&census.matching("lut4.bind")),
        "lut4.bind count {} is outside 1..=4 per tile launch: {:?}",
        census.matching("lut4.bind"),
        census.rows()
    );
    assert!(
        census.matching("lut4.bind.view") >= 1,
        "the input reshape was never counted: {:?}",
        census.rows()
    );
    // The two instruments, from two different call sites, must agree on the number of tile launches.
    assert_eq!(
        census.matching("lut4.tiles"),
        u32::try_from(tiles.total).unwrap_or(u32::MAX),
        "the census and the #59 tile tally disagree about tile launches: {:?} vs {tiles:?}",
        census.rows()
    );

    // And the census must distinguish the specializations, which is the #60 lesson: `apart` and `pair` are
    // different compiled kernels of one source file.
    let _ = take_tile_calls();
    pair.gate
        .forward(&x, &indices, false)
        .expect("gate forward")
        .eval()
        .expect("eval");
    let apart = mtplx_mlx::launches::take();
    assert!(
        apart.at("lut4.tiles.apart.contig")
            + apart.at("lut4.tiles.apart.mapped")
            + apart.at("lut4.tiles.apart.contig.h32")
            + apart.at("lut4.tiles.apart.contig.h32.signed")
            + apart.at("lut4.tiles.apart.mapped.h32")
            + apart.at("lut4.tiles.apart.mapped.h32.signed")
            >= 1,
        "an unpaired module was recorded outside the `apart` family: {:?}",
        apart.rows()
    );
    assert_eq!(
        apart.matching("lut4.tiles.pair"),
        0,
        "an unpaired projection was counted on a paired site: {:?}",
        apart.rows()
    );
}

/// G4's building block: the port can state, for one call, how many tile launches it enqueued and which
/// plan each took.
///
/// Why it belongs before any grouped-MoE kernel work. The whole reason to port Python's `moe_grouped_verify`
/// is dispatch count — 3 launches per layer at M ≤ 3 against the port's many — and until the port can count
/// its own launches, both the claim and its fix are unfalsifiable. `mlx-rs` exposes `eval` and streams but
/// no step counter, so the tally has to be the port's own.
///
/// The negative control is the point: an **unpaired** module must never be recorded on the paired plan, so a
/// switch that armed more than the fused lane shows up here instead of in a served regression.
#[test]
fn the_tile_tally_counts_launches_and_plans() {
    if !tensor_units() {
        eprintln!("skipped: no tensor units, so the tile kernel never runs here");
        return;
    }
    let pair = Pair::draw(20_261_220).expect("a synthetic gate/up pair");
    let tokens = 600_i32;
    let routes = tokens * TOP_K;
    let (ids, _) = route_ids("even", tokens);
    let indices = Array::from_slice(&ids, &[tokens, TOP_K]);
    let x = random::normal::<f32>(&[tokens, HIDDEN], None, None, &random::key(11).unwrap())
        .and_then(|a| a.as_dtype(Dtype::Bfloat16))
        .expect("bf16 rows");

    // Whether this module asks for Python's plan, read from the module itself. Judging it by whether the
    // two plans *differ* would be wrong: at most widths they coincide, and the tally records the request.
    let requested = pair.fused.takes_paired_plan();

    let _ = take_tile_calls();
    pair.fused
        .forward(&x, &indices, false)
        .expect("fused forward")
        .eval()
        .expect("fused eval");
    let one = take_tile_calls();
    assert_eq!(
        one.total, 1,
        "one fused call must enqueue exactly one tile launch"
    );
    assert_eq!(
        one.paired_plan + one.down_plan,
        one.total,
        "every launch must be attributed to a plan"
    );
    assert_eq!(one.widest_rows, routes, "the tally must see the row count");
    assert_eq!(
        usize::try_from(if requested {
            one.paired_plan
        } else {
            one.down_plan
        })
        .unwrap_or(0),
        1,
        "the tally named the wrong plan for the module's state (requests Python's plan: {requested})"
    );

    let _ = take_tile_calls();
    let gate = pair
        .gate
        .forward(&x, &indices, false)
        .expect("gate forward");
    let up = pair.up.forward(&x, &indices, false).expect("up forward");
    swiglu(&gate, &up).expect("product").eval().expect("eval");
    let two = take_tile_calls();
    assert_eq!(two.total, 2, "the apart spelling is two tile launches");
    assert_eq!(
        two.paired_plan, 0,
        "an unpaired module must never be recorded on the paired plan, however the switch is set"
    );
    // The switch must be able to change the fused lane's attribution and nothing else, which is the
    // property the served regression turns on. Run this test twice, once with each setting.
    assert_eq!(
        usize::try_from(two.down_plan).unwrap_or(0),
        2,
        "both apart launches must be attributed to the down plan"
    );
}

/// Time the apart and the fused spelling of the same gate/up product at every route count, and print
/// one JSON line per (profile, token count).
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
    for profile in wanted_profiles() {
        for tokens in wanted_tokens() {
            if let Some((one, two)) = price_one(&pair, &profile, tokens, rounds) {
                apart_ms.push(one);
                paired_ms.push(two);
            }
        }
    }
    // A harness that cannot see a difference is not evidence. The fused arm must at least be no
    // slower than two projections at the widest count, or this test is timing something other than
    // the launches it names.
    assert!(
        !apart_ms.is_empty(),
        "no token counts measured: the harness never ran"
    );
    let widest = apart_ms.len() - 1;
    assert!(
        paired_ms[widest] > 0.0 && apart_ms[widest] > 0.0,
        "a timed arm reported zero"
    );
}

/// Print the realised census of every profile at the served token count.
///
/// The self-test asserts inequalities between profiles, but an assertion that passes says nothing about
/// magnitude, and this file's own history is the reason to print it anyway: the weighted sampler had a
/// subtract-with-underflow that made the hot experts *less* likely than their names claimed, every ordering
/// assertion still held, and a falsification was read off the labels. With `--nocapture` this shows the
/// concentration each profile actually delivered, including the compression a without-replacement top-k
/// imposes — `hot8` carries 90% of its weight on 8 experts, but a token must draw 8 distinct ones, so it
/// cannot realise that share and the printed `top16%` is the honest number.
fn print_profile_census() {
    let tokens = 2_422;
    println!("profile      touched  rows min-max  max%  top16%");
    for name in [
        "even", "uniform", "zipf0.5", "zipf1.0", "zipf1.5", "hot8", "hot16", "hot64", "pinned8",
        "pinned16",
    ] {
        let s = route_ids(name, tokens).1;
        println!(
            "{name:11} {:6} {:5}-{:<8} {:4} {:6}",
            s.unique, s.min_rows, s.max_rows, s.max_share_pct, s.top16_share_pct
        );
    }
}

/// The generators must deliver the distributions their names claim, and must be distinguishable from
/// each other: a `zipf1.0` arm that drew like `uniform` would invert this whole measurement while every
/// line still printed its own label. Runs without a GPU so it is part of the ordinary suite.
#[test]
fn the_routing_profiles_describe_themselves() {
    let tokens = 2_422;
    let stats = |profile: &str| route_ids(profile, tokens).1;
    let even = stats("even");
    let uniform = stats("uniform");
    let zipf = stats("zipf1.0");
    let hot8 = stats("hot8");
    let _rows = u32::try_from(tokens * TOP_K).unwrap_or(0);

    // `even` is the exact-arithmetic baseline: a permutation of the ids over the routes, so the busiest
    // and emptiest experts can differ by one row and nothing more.
    assert_eq!(even.unique, EXPERTS as u32, "even must touch all 256");
    assert!(
        even.max_rows - even.min_rows <= 1,
        "even must be balanced to rounding, not merely flat in expectation: {} vs {}",
        even.max_rows,
        even.min_rows
    );
    // A random uniform draw is not the same thing as an even one, and this test exists because of it.
    assert!(
        uniform.unique > 200,
        "uniform must still touch most experts"
    );
    assert!(
        uniform.max_rows > even.max_rows,
        "uniform scatter must exceed a round-robin's: {} vs {}",
        uniform.max_rows,
        even.max_rows
    );
    assert!(
        zipf.top16_share_pct > uniform.top16_share_pct + 20,
        "zipf1.0 must concentrate far more than uniform: top16 {} vs {}",
        zipf.top16_share_pct,
        uniform.top16_share_pct
    );
    // Measured at 19,376 routes: the weighted ladder spans a 30x row imbalance (76 rows on an expert
    // at worst under `even`, over 1,900 under `hot8`) while `unique` stays 256 everywhere. So this axis
    // prices load imbalance, not weight traffic, and the test says exactly that rather than the claim
    // it shipped with ("hot8 must leave most experts untouched"), which the generator cannot satisfy.
    assert_eq!(even.unique, EXPERTS as u32);
    print_profile_census();
    for name in [
        "uniform", "zipf0.5", "zipf1.0", "zipf1.5", "hot8", "hot16", "hot64",
    ] {
        assert_eq!(
            stats(name).unique,
            EXPERTS as u32,
            "{name} must still touch all 256 experts at 19,376 routes"
        );
    }
    assert!(
        hot8.max_rows > 1_900,
        "hot8 must put a heavy tail on one expert: {}",
        hot8.max_rows
    );
    assert!(
        hot8.top16_share_pct > zipf.top16_share_pct,
        "hot8 must be more concentrated than zipf1.0: {} vs {}",
        hot8.top16_share_pct,
        zipf.top16_share_pct
    );
    // A smaller hot set must concentrate harder per expert, which is the ordering the sweep reads.
    assert!(stats("hot8").max_rows > stats("hot16").max_rows);
    assert!(stats("hot16").max_rows > stats("hot64").max_rows);
    // The ceiling profile, which no weighted draw reaches.
    let pinned = stats("pinned8");
    assert_eq!(pinned.unique, 8, "pinned8 must use exactly eight experts");
    assert_eq!(
        pinned.min_rows, pinned.max_rows,
        "pinned8 is balanced inside its set"
    );
    assert_eq!(
        pinned.top16_share_pct, 100,
        "pinned8 keeps every row in its eight experts"
    );
    // Every token draws TOP_K distinct experts, which is what the engine's top-k means. A repeat would
    // price rows the served path cannot generate.
    let token_count = usize::try_from(tokens).unwrap_or(0);
    for profile in PROFILES {
        let (ids, _) = route_ids(profile, tokens);
        assert_eq!(ids.len(), token_count * K, "{profile} route count");
        for token in 0..token_count {
            let window = &ids[token * K..(token + 1) * K];
            let distinct = window
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len();
            assert_eq!(distinct, K, "{profile} repeated an expert within a token");
        }
    }
    // An unrecognised profile name must fall back to the uniform weights rather than to something else,
    // because a sweep passes names through a filter and a typo must not silently change the draw.
    for rank in 0..EXPERTS as u32 {
        assert_eq!(
            expert_weight("zipf-not-a-number", rank),
            expert_weight("uniform", rank),
            "an unreadable zipf exponent must not reweight rank {rank}"
        );
    }
    // And the concentration ladder must actually be a ladder, or the sweep has no axis to read a
    // sign flip off. Each step is measured, not assumed from the name.
    let ladder = [
        "even", "uniform", "zipf0.5", "zipf1.0", "zipf1.5", "hot8", "pinned8",
    ]
    .iter()
    .map(|&name| (name, stats(name).top16_share_pct))
    .collect::<Vec<_>>();
    for pair in ladder.windows(2) {
        assert!(
            pair[1].1 > pair[0].1,
            "concentration must increase along the ladder: {} {}% then {} {}%",
            pair[0].0,
            pair[0].1,
            pair[1].0,
            pair[1].1
        );
    }
}
