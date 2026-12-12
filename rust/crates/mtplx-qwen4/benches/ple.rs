//! PLE row hashing and n-gram table gather, for a decode step (1 token), an
//! MTP depth-3 verify (4 tokens) and a prefill chunk (2,048 tokens).
//!
//! The table is a synthetic 262,144-row file in the real 4-bit layout, written
//! to a temporary directory and removed afterwards; no model is loaded. It is
//! small enough to stay in the page cache, so `ple_gather` measures the warm
//! copy, not SSD page-ins.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use mtplx_qwen4::ple::bench::{Gathering, Hashing, write_table};

const VOCAB: u64 = 248_320;
const EOS: i64 = 248_044;
const TABLE_ROWS: u32 = 262_144;
const ROWS: [usize; 3] = [1, 4, 2048];

/// A splitmix64 stream.
struct Mix(u64);

impl Mix {
    fn next_below(&mut self, bound: u64) -> i64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        i64::try_from(z % bound).unwrap_or_else(|e| panic!("id below {bound}: {e}"))
    }
}

fn row_ids(c: &mut Criterion) {
    let hashing = Hashing::qwen4();
    let mut mix = Mix(1);
    let mut group = c.benchmark_group("ple_row_ids");
    for rows in ROWS {
        let history: Vec<i64> = (0..rows + 2)
            .map(|pos| {
                if pos % 500 == 499 {
                    EOS
                } else {
                    mix.next_below(VOCAB)
                }
            })
            .collect();
        group.bench_with_input(BenchmarkId::from_parameter(rows), &rows, |b, &rows| {
            b.iter(|| black_box(hashing.row_ids(black_box(&history), rows)));
        });
    }
    group.finish();
}

fn gather(c: &mut Criterion) {
    let dir = std::env::temp_dir().join(format!("mtplx-ple-bench-{}", std::process::id()));
    write_table(&dir, TABLE_ROWS).unwrap_or_else(|e| panic!("write the table: {e}"));
    let table = Gathering::open(&dir).unwrap_or_else(|e| panic!("open the table: {e}"));
    let mut mix = Mix(2);
    let mut group = c.benchmark_group("ple_gather");
    for rows in ROWS {
        let ids: Vec<i64> = (0..16 * rows)
            .map(|_| mix.next_below(u64::from(TABLE_ROWS)))
            .collect();
        group.bench_with_input(BenchmarkId::new("host", rows), &ids, |b, ids| {
            b.iter(|| {
                black_box(
                    table
                        .gather(black_box(ids))
                        .unwrap_or_else(|e| panic!("gather: {e}")),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("eval", rows), &ids, |b, ids| {
            b.iter(|| {
                let rows = table
                    .gather(black_box(ids))
                    .unwrap_or_else(|e| panic!("gather: {e}"));
                rows.eval().unwrap_or_else(|e| panic!("evaluate: {e}"));
                black_box(rows)
            });
        });
    }
    group.finish();
    drop(table);
    std::fs::remove_dir_all(&dir).ok();
}

criterion_group!(benches, row_ids, gather);
criterion_main!(benches);
