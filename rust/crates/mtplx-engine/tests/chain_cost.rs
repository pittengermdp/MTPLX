//! Times the chain's own device work at served shapes, with no model loaded.
//!
//! The served sampled arm costs ~1.08 ms a token more than the greedy arm at the same width
//! (10.617 vs 11.696 ms/token at width 6, measured 2026-12-19), which is ~3 ms a round and the
//! upper bound on what removing it can buy. That 3 ms has three candidate homes -- the drafter's
//! k sequential steps, `Sampler::row_distributions`, and `accept_chain` -- and the served
//! counters cannot separate them, so this does the one that touches the vocabulary directly.
//!
//! It needs no pack: the phase's only input is a `[1, rows, vocab]` float32 logits tensor, so the
//! real shape is synthesized instead of loaded. `mtplx-mlx` binds a Metal device at import, which
//! is why this is a test rather than a script.
//!
//! ```text
//! MTPLX_CHAIN_COST_ROWS=1,4,7,9 MTPLX_CHAIN_COST_ROUNDS=20 \
//!   cargo test --release -p mtplx-engine --test chain_cost -- --ignored --nocapture
//! ```
//!
//! Read it as the cost of the verify-side target read alone. If it is a small fraction of the
//! ~3 ms a round, the chain's overhead is the drafter's sequential steps and no amount of tuning
//! here will find it.

use std::time::{Duration, Instant};

use mtplx_engine::{Sampler, SamplingParams};

const VOCAB: usize = 248_320;

fn env_list(name: &str, defaults: &[usize]) -> Vec<usize> {
    match std::env::var(name) {
        Ok(raw) => raw
            .split(',')
            .filter_map(|item| item.trim().parse::<usize>().ok())
            .collect(),
        Err(_) => defaults.to_vec(),
    }
}

/// Logits that are not degenerate: a peaked row plus noise, so the top-k cut, the nucleus walk
/// and the sort all do the work they do in serving. Deterministic, because a timing harness
/// that varies its own input cannot be compared between runs.
fn logits_for(rows: usize) -> mtplx_mlx::mlx_rs::Array {
    use mtplx_mlx::mlx_rs::Array;
    let mut data = Vec::with_capacity(rows * VOCAB);
    let mut state: u64 = 0x2545_F491_4F6C_DD1D;
    for row in 0..rows {
        for index in 0..VOCAB {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            // A u16 draw, so widening to f32 is exact: std's `f32::from` covers u8, i8, u16
            // and i16 only, and a u32 here would need a cast that silently drops 16 bits.
            let draw = u16::try_from((state >> 47) & 0xFFFF).unwrap_or(0);
            let unit = f32::from(draw) / f32::from(u16::MAX);
            // A peak at a row-specific id so argpartition has a real answer to find.
            let peak = if index % VOCAB == (row * 9_719) % VOCAB {
                9.0
            } else {
                0.0
            };
            data.push(unit * 4.0 - 2.0 + peak);
        }
    }
    let shape = [
        1_i32,
        i32::try_from(rows).unwrap_or(1),
        i32::try_from(VOCAB).unwrap_or(i32::MAX),
    ];
    Array::from_slice(&data, &shape)
}

fn sampler() -> Sampler {
    Sampler::new(SamplingParams {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        seed: Some(0),
    })
}

fn time(mut body: impl FnMut() -> Result<(), String>, rounds: usize) -> (Duration, Duration) {
    for _ in 0..3 {
        body().expect("a warm-up call failed");
    }
    let mut best = Duration::MAX;
    let mut total = Duration::ZERO;
    for _ in 0..rounds {
        let at = Instant::now();
        body().expect("a timed call failed");
        let took = at.elapsed();
        best = best.min(took);
        total += took;
    }
    let divisor = u32::try_from(rounds.max(1)).unwrap_or(1);
    (best, total / divisor)
}

#[test]
#[ignore = "times a Metal phase; needs a GPU and a quiet machine"]
fn row_distributions_at_served_shapes() {
    let rows_list = env_list("MTPLX_CHAIN_COST_ROWS", &[1, 4, 7, 9]);
    let rounds = *env_list("MTPLX_CHAIN_COST_ROUNDS", &[20])
        .first()
        .unwrap_or(&20);
    println!("chain cost: vocab {VOCAB}, {rounds} rounds, rows {rows_list:?}");
    println!("  a round at block width w verifies w+1 rows; production serves w=8, best w=6");

    for &rows in &rows_list {
        let current = logits_for(rows);
        let mut sampler = sampler();
        let (best, mean) = time(
            || {
                sampler
                    .row_distributions(&current, rows)
                    .map(|_| ())
                    .map_err(|error| error.to_string())
            },
            rounds,
        );
        println!(
            "  {rows:2} rows: row_distributions min {:.3} ms  mean {:.3} ms",
            best.as_secs_f64() * 1_000.0,
            mean.as_secs_f64() * 1_000.0
        );
    }

    // The alternative the code does NOT use, for the same rows: read the whole winning row to the
    // host and run the law there. Recorded so the device-side form keeps its justification in
    // measurements rather than in a comment.
    if let Some(&rows) = rows_list.first() {
        let current = logits_for(rows);
        let mut sampler = sampler();
        let (best, mean) = time(
            || {
                sampler
                    .distribution_of_row(&current, None)
                    .map(|_| ())
                    .map_err(|error| error.to_string())
            },
            rounds,
        );
        println!(
            "  {rows:2} rows: distribution_of_row (whole-row host read) min {:.3} ms  mean {:.3} ms",
            best.as_secs_f64() * 1_000.0,
            mean.as_secs_f64() * 1_000.0
        );
    }
}

#[test]
fn the_harness_measures_what_it_claims() {
    // The guard that matters: a caller that asks for `rows` distributions gets exactly that many,
    // each non-empty. A silent short read would report a plausible cost for less work than the
    // served round does.
    let current = logits_for(2);
    let mut sampler = sampler();
    let got = sampler
        .row_distributions(&current, 2)
        .expect("2 rows of a [1,2,vocab] verify must read");
    assert_eq!(got.len(), 2, "one distribution per verified row");
    assert!(
        got.iter().all(|row| !row.ids().is_empty()),
        "every row yields a drawable support"
    );
}
