//! Cost of the scheduler policy's decisions, on a hand-advanced clock.
//!
//! The policy only does bookkeeping, so these measure the CPU time the
//! engine thread spends choosing its next action: a steady decode round over
//! 16 lanes, a 22,528-token prefill interleaved with 4 decoding lanes, and
//! admitting and removing 64 requests. No model is involved.

use std::hint::black_box;
use std::time::Duration;

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use mtplx_engine::Priority;
use mtplx_engine::scheduler::{Action, LaneId, Policy, SchedulerConfig};

const DECODE_ROUND: Duration = Duration::from_millis(15);
const PREFILL_CHUNK: Duration = Duration::from_millis(600);
const CHUNK_TOKENS: usize = 2048;
const LONG_PROMPT: usize = 22_528;

/// A fresh policy with lanes `0..lanes` admitted and decoding at `now`.
fn decoding(lanes: u64, now: Duration) -> Policy {
    let mut policy = Policy::new(SchedulerConfig::default());
    for id in 0..lanes {
        policy.submit(LaneId(id), Priority::Normal, 100, now);
    }
    for id in policy.admit() {
        policy.prefill_ran(id, 100, Duration::from_millis(1), now);
    }
    policy
}

fn decode_round_16_lanes(c: &mut Criterion) {
    let mut now = Duration::from_secs(1);
    let mut policy = decoding(16, now);
    c.benchmark_group("scheduler")
        .bench_function("decode_round_16_lanes", |b| {
            b.iter(|| {
                let action = policy.next_action(now);
                if let Action::Decode(ids) = &action {
                    policy.decode_ran(ids, DECODE_ROUND, now);
                    now += DECODE_ROUND;
                }
                black_box(action)
            });
        });
}

/// Run the long prompt to its end; returns the number of actions taken.
fn long_prefill(mut policy: Policy, long: LaneId, mut now: Duration) -> usize {
    let mut left = LONG_PROMPT;
    let mut actions = 0;
    while left > 0 && actions < 1_000 {
        actions += 1;
        match policy.next_action(now) {
            Action::Prefill(id) => {
                let tokens = CHUNK_TOKENS.min(left);
                if id == long {
                    left -= tokens;
                }
                now += PREFILL_CHUNK;
                policy.prefill_ran(id, tokens, PREFILL_CHUNK, now);
            }
            Action::Decode(ids) => {
                now += DECODE_ROUND;
                policy.decode_ran(&ids, DECODE_ROUND, now);
            }
            Action::Idle => break,
        }
    }
    actions
}

fn long_prefill_with_4_decoders(c: &mut Criterion) {
    let now = Duration::from_secs(1);
    let long = LaneId(4);
    c.benchmark_group("scheduler")
        .bench_function("long_prefill_with_4_decoders", |b| {
            b.iter_batched(
                || {
                    let mut policy = decoding(4, now);
                    policy.submit(long, Priority::Normal, LONG_PROMPT, now);
                    assert_eq!(policy.admit(), vec![long]);
                    policy
                },
                |policy| black_box(long_prefill(policy, long, now)),
                BatchSize::SmallInput,
            );
        });
}

fn admit_and_remove_64(c: &mut Criterion) {
    let now = Duration::from_secs(1);
    let priorities = [Priority::Background, Priority::Normal, Priority::Foreground];
    c.benchmark_group("scheduler")
        .bench_function("admit_and_remove_64", |b| {
            b.iter_batched(
                || Policy::new(SchedulerConfig::default()),
                |mut policy| {
                    for (id, priority) in (0..64).zip(priorities.iter().cycle()) {
                        policy.submit(LaneId(id), *priority, 100, now);
                    }
                    loop {
                        let admitted = policy.admit();
                        if admitted.is_empty() {
                            break;
                        }
                        for id in admitted {
                            black_box(policy.remove(id, false));
                        }
                    }
                    policy
                },
                BatchSize::SmallInput,
            );
        });
}

criterion_group!(
    benches,
    decode_round_16_lanes,
    long_prefill_with_4_decoders,
    admit_and_remove_64
);
criterion_main!(benches);
