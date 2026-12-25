//! What building one decode step's graph costs, broken down by the kinds of node it actually contains.
//!
//! # The question this answers
//!
//! The port spends ~1.9-2.0 ms of every decode token in `engine.forward`, host time constructing ~1,617 graph
//! nodes. Whether compiled replay would recover that depends on the shape of that cost:
//!
//! - if it is **per node**, replay deletes nearly all of it, and the cache restructure `compile_with_state`
//!   needs (`KvCache.keys/values` out of `Option<Array>`, the write offset as a graph input) is worth doing;
//! - if it is mostly **fixed per forward**, replay saves little and the rewrite is not worth its risk.
//!
//! Two engine observations disagreed, which is why this exists. Average cost is 1.9 ms / 1,617 = **1.18 us a
//! node**; but removing 427 nodes (`MTPLX_LUT4_SCHEDULE_SHARE=0`, 2,044 -> 1,617) moved the span by only
//! **0.076 ms = 0.18 us a node**. Those cannot both describe a straight line, and the gap between them is the
//! entire decision.
//!
//! # What it measures
//!
//! Construction only -- `eval()` is never called, because that is the part replay would remove. Four node kinds,
//! cheapest to heaviest, ending with a real `metal_kernel` launch (the block-32 Hadamard), since that is what the
//! tile and rotation launches are, and it carries its argument buffer and encoding at build time. The chains
//! are homogeneous and price each kind; the estimate for a real step comes from multiplying by the counts
//! in `results/moe-share-20261224`, so the conclusion is arithmetic on measured rates rather than a guess.
//!
//! Run: `cargo test --release -p mtplx-mlx --test graph_build_cost -- --nocapture`
//!
//! # Measured here, 2026-12-25, MP-M5 (min of 5 per chain length, 200 to 10,000 nodes)
//!
//! | node kind | us per node built |
//! | --- | --- |
//! | `matmul [1,2048] x [2048,2048]` | **0.079 - 0.089** |
//! | `add` of a scalar | 0.148 - 0.196 |
//! | `reshape` + `reshape` + `multiply` | 0.315 - 0.337 |
//! | `fwht32` — a real `mx.fast.metal_kernel` launch | **1.369 - 1.612** |
//!
//! The first version of the `add` chain called `from_scalar(i as f32)` inside the loop, so each iteration built
//! *two* nodes -- the scalar and the add -- and the per-node figure came out ~0.28 us, roughly double. Using one
//! hoisted scalar fixed it. Recorded because the mistake is the generic one: a chain that builds more than it
//! names prices the wrong thing while looking like it measures the right one.
//!
//! The shape of the result is the opposite of the obvious guess: **the expensive nodes are not the math.** A
//! matmul node is ~0.08 us because MLX decides the kernel at eval time and construction records almost nothing;
//! a `metal_kernel` call is ~1.4-1.6 us because it builds argument arrays, the grid tuple and the template
//! specialization lookup while the host is still assembling the step.
//!
//! Multiplied by the real per-forward counts (`results/moe-share-20261224`: 101 `fwht32` + 101 tile launches,
//! both `metal_kernel`; 291 affine `gather_qmm`, also `metal_kernel`; 164 dense matmuls; ~268 schedule + 160
//! route-plan + ~400 routing/combine cheap nodes): about **0.68 ms** of metal-kernel construction at 1.4 us a
//! launch, ~0.27 ms of cheap nodes, ~0.01 ms of matmuls -- **~0.96 ms** against an observed 1.90 ms span. Tile
//! launches carry more arguments than `fwht32` and the schedule ops are reductions rather than adds, so the
//! unexplained remainder is plausibly them; this file does not price either, and says so rather than fitting the
//! gap away.
//!
//! # What that says about replay
//!
//! Two things follow. First, the engine's two contradictory-looking numbers reconcile without invoking a large
//! fixed cost: the 2,044-vs-1,617-node marginal (0.076 ms over 427 nodes) is 0.18 us a node, and the nodes
//! removed were schedule arithmetic, the 0.3 us class measured here less overlap. So build cost scales with what
//! is built.
//!
//! Second, a floor on the prize rather than a point estimate. Even reading the reconstruction conservatively --
//! assuming the unpriced remainder is entirely fixed per forward -- **at least half of the 1.9 ms is
//! construction of nodes replay would not build at all**, i.e. roughly 1 ms per token against a 2.65-2.80 ms
//! gap to production. That is the largest single remaining item, ahead of fusing the expert kernels, and it is worth
//! the cache restructure `compile_with_state` requires (`KvCache.keys/values` out of `Option<Array>`, the write
//! offset as a graph input) provided bit-identity survives compilation -- which is the thing #82 flagged and
//! has still not been tested, so it goes first.
//!
//! It also changes the fusion calculus: every `metal_kernel` a fused kernel eliminates is not only fewer bytes
//! in flight but ~1.4 us of host construction deleted, so fusion pays on both axes.

use mlx_rs::{Array, Dtype, FromScalar};
use mtplx_mlx::lut4::kernels::fwht32;

const CHAINS: [i32; 4] = [200, 1000, 4000, 10000];
const REPEATS: usize = 5;

fn report(label: &str, f: &dyn Fn(i32) -> Result<Array, String>) {
    println!("  {label}");
    for n in CHAINS {
        // One untimed build first: if this kind cannot be built at all, say so and price nothing.
        if let Err(e) = f(n) {
            println!("    {n:6} nodes  SKIPPED: {e}");
            continue;
        }
        let mut best = f64::MAX;
        for _ in 0..REPEATS {
            let t = std::time::Instant::now();
            let built = f(n).expect("proven above");
            let el = t.elapsed().as_secs_f64() * 1e6;
            // Consumed after the timer: if the value is not used, the chain can be optimised away and the
            // measurement becomes the cost of allocating nothing.
            std::hint::black_box(built);
            if el < best {
                best = el;
            }
        }
        println!(
            "    {n:6} nodes  {best:9.0} us total  {:7.3} us/node",
            best / f64::from(n)
        );
    }
}

#[test]
fn graph_construction_cost_by_node_kind() {
    let two = Array::from_scalar(2.0f32);

    report("add of a scalar (cheapest node)", &|n| {
        let mut a = Array::zeros::<f32>(&[8]).map_err(|e| e.to_string())?;
        // A fixed scalar rather than the loop index: the chain length is what varies, and an i32-to-f32
        // cast would both trip clippy and make each node build a different array.
        let seed = Array::from_scalar(1.5f32);
        for _ in 0..n {
            a = a.add(&seed).map_err(|e| e.to_string())?;
        }
        Ok(a)
    });

    report("reshape + reshape + multiply (3 cheap kinds)", &|n| {
        let mut a = Array::zeros::<f32>(&[8]).map_err(|e| e.to_string())?;
        for _ in 0..n {
            let r = a.reshape(&[2, 4]).map_err(|e| e.to_string())?;
            let s = r.reshape(&[8]).map_err(|e| e.to_string())?;
            a = s.multiply(&two).map_err(|e| e.to_string())?;
        }
        Ok(a)
    });

    // Square on purpose: a [1,2048] x [2048,512] chain changes shape after the first node and cannot be
    // iterated -- my first version reported every row as SKIPPED for exactly that reason.
    let w = Array::zeros::<f32>(&[2048, 2048]).expect("w");
    report("matmul [1,2048] x [2048,2048]", &|n| {
        let mut a = Array::zeros::<f32>(&[1, 2048]).map_err(|e| e.to_string())?;
        for _ in 0..n {
            a = a.matmul(&w).map_err(|e| e.to_string())?;
        }
        Ok(a)
    });

    let signs = Array::from_slice(&vec![1_i8; 2048], &[2048])
        .as_dtype(Dtype::Int8)
        .expect("signs");
    report("fwht32 metal_kernel over [8,2048] bf16", &|n| {
        let mut a = Array::zeros::<f32>(&[8, 2048])
            .map_err(|e| e.to_string())?
            .as_dtype(Dtype::Bfloat16)
            .map_err(|e| e.to_string())?;
        for _ in 0..n {
            a = fwht32(&a, Some(&signs)).map_err(|e| e.to_string())?;
        }
        Ok(a)
    });

    println!(
        "\nengine decode step for comparison: ~1,617 nodes in ~1.90 ms of `engine.forward` -- 1.18 us/node\n\
         average, but 0.18 us/node marginal between the 2,044- and 1,617-node arms. Multiply the per-kind\n\
         rates above by the per-forward counts in results/moe-share-20261224 (101 fwht32, 101 tile launches,\n\
         291 affine qmm, 164 dense matmul) to see which kind owns the span."
    );
}
