//! PLE row hashing and n-gram table gather, for a decode step (1 token), an
//! MTP depth-3 verify (4 tokens) and a prefill chunk (2,048 tokens).
//!
//! The table is a synthetic 262,144-row file in the real 4-bit layout, written
//! to a temporary directory and removed afterwards; no model is loaded. It is
//! small enough to stay in the page cache, so `ple_gather` measures the warm
//! copy, not SSD page-ins.
//!
//! `ple_cold_gather` measures the page-ins: one decode step's 16 rows and an
//! MTP depth-3 verify's 64, hashed with the real pack's constants from the
//! real token ids of `rust/tools/parity/encode-ref.json`, gathered from a
//! fresh APFS clone (`cp -c`) of the real table per iteration, plainly and
//! after the decode prefetch's `madvise` hint. It needs the Optimized-Quality
//! pack under `$HOME`, or `MTPLX_PARITY_PACK`, and skips without one.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Duration;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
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

/// The real pack: `MTPLX_PARITY_PACK`, or the Optimized-Quality pack under
/// `$HOME`, when it holds the n-gram table.
fn real_pack() -> Option<PathBuf> {
    let path = std::env::var_os("MTPLX_PARITY_PACK")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| {
                PathBuf::from(home)
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            })
        })?;
    path.join("ngram-table.safetensors")
        .is_file()
        .then_some(path)
}

/// The longest prompt of the encoder parity reference: real Qwen4 token ids.
fn real_history() -> Vec<i64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/encode-ref.json");
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let refs: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
    refs["results"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|case| case["prompt_ids"].as_array())
        .max_by_key(|ids| ids.len())
        .map_or_else(
            || panic!("no prompt_ids in {}", path.display()),
            |ids| ids.iter().filter_map(serde_json::Value::as_i64).collect(),
        )
}

/// A fresh APFS clone of the real table, none of whose pages are in memory
/// yet; removed on drop.
struct ColdTable {
    dir: PathBuf,
    table: Gathering,
}

impl ColdTable {
    fn new(pack: &Path, dir: &Path) -> Self {
        std::fs::remove_dir_all(dir).ok();
        std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("create {}: {e}", dir.display()));
        let status = std::process::Command::new("cp")
            .arg("-c")
            .arg(pack.join("ngram-table.safetensors"))
            .arg(dir)
            .status()
            .unwrap_or_else(|e| panic!("run cp -c: {e}"));
        assert!(
            status.success(),
            "cp -c of the table into {} failed: the clone needs the pack's volume",
            dir.display()
        );
        let table = Gathering::open(dir).unwrap_or_else(|e| panic!("open the clone: {e}"));
        Self {
            dir: dir.to_path_buf(),
            table,
        }
    }
}

impl Drop for ColdTable {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn cold_gather(c: &mut Criterion) {
    let Some(pack) = real_pack() else {
        eprintln!("skipped ple_cold_gather: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let hashing =
        Hashing::from_pack(&pack).unwrap_or_else(|e| panic!("read the pack's hashing: {e}"));
    let history = real_history();
    let dir = std::env::temp_dir().join(format!("mtplx-ple-cold-{}", std::process::id()));
    let mut group = c.benchmark_group("ple_cold_gather");
    group
        .sample_size(20)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3));
    for positions in [1, 4] {
        let ids = hashing.row_ids(&history, positions);
        group.bench_with_input(BenchmarkId::new("plain", ids.len()), &ids, |b, ids| {
            b.iter_batched_ref(
                || ColdTable::new(&pack, &dir),
                |cold| {
                    black_box(
                        cold.table
                            .gather(black_box(ids))
                            .unwrap_or_else(|e| panic!("gather: {e}")),
                    )
                },
                BatchSize::PerIteration,
            );
        });
        group.bench_with_input(BenchmarkId::new("advised", ids.len()), &ids, |b, ids| {
            b.iter_batched_ref(
                || ColdTable::new(&pack, &dir),
                |cold| {
                    black_box(cold.table.advise(black_box(ids)));
                    black_box(
                        cold.table
                            .gather(ids)
                            .unwrap_or_else(|e| panic!("gather: {e}")),
                    )
                },
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, row_ids, gather, cold_gather);
criterion_main!(benches);
