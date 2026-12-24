//! Host-side phase timing for the engine's decode loop.
//!
//! The launch census (`crates/mtplx-cli/src/launch_census.rs`) counts graph steps, which answers how
//! often the port dispatches but not where a token's wall clock goes. Two measured numbers needed
//! reconciling: a `verify_class_timing` forward fits ~16.5 ms fixed while the same pack served through
//! `bench_port_fixes.py` fits ~19.8 ms per token, and the ~3.3 ms between them had no owner. It might
//! have been sampler work, cache bookkeeping, the per-round thermal pacing hook, the caller's
//! `on_token` callback (which on a server detokenizes and streams), or simply the gap between two
//! harnesses. Each wants a different fix, so each needs its own number.
//!
//! ## What is timed, and what that does not include
//!
//! A phase is the elapsed wall time of one named span on the current thread, accumulated across the
//! run. These are host-side spans around engine calls: the forward *including* its evaluation, the
//! sampler, policy steering, the trace and logprobs work, the caller callback and the pacing hook.
//! Because MLX is lazy, the forward span ends when evaluation returns, not when the GPU finishes a
//! kernel it has already been asked to finish — so a phase figure is the cost of *waiting and doing
//! host work*, and the sum of phases is comparable to the round's own wall time, not to a kernel sum.
//! That is deliberate: the quantity being located is host time that no kernel breakdown can see.
//!
//! ## Why it is off by default
//!
//! Every span costs two `Instant::now()` reads, but enabling it also allocates nothing per call and
//! keeps a thread-local map. Nothing in a served request turns it on: the census subcommand does, and
//! only for the forwards it is measuring. A timing instrument that changes the thing it times by
//! running in the serving path is not an instrument.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// One phase's accumulated wall time and how many spans contributed to it.
#[derive(Debug, Clone, Copy, Default)]
pub struct Phase {
    /// Total wall time across all spans of this phase.
    pub total: Duration,
    /// How many spans were recorded.
    pub count: u64,
}

thread_local! {
    /// Accumulated host time per named phase.
    static PHASES: RefCell<BTreeMap<&'static str, Phase>> = const { RefCell::new(BTreeMap::new()) };
    /// Whether this thread records. Off unless a tool turns it on.
    static RECORDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the current thread is recording phases.
#[must_use]
pub fn recording() -> bool {
    RECORDING.with(std::cell::Cell::get)
}

/// Turn recording on or off for the current thread, clearing what was already accumulated.
pub fn set_recording(on: bool) {
    RECORDING.with(|flag| flag.set(on));
    if on {
        let _ = take();
    }
}

/// Record `elapsed` against `site`, if recording.
///
/// `site` is a literal owned by the caller so a report line traces back to the line that produced it.
pub fn note(site: &'static str, elapsed: Duration) {
    if !recording() {
        return;
    }
    PHASES.with(|phases| {
        let mut borrowed = phases.borrow_mut();
        let entry = borrowed.entry(site).or_default();
        entry.total += elapsed;
        entry.count += 1;
    });
}

/// Run `run`, recording its wall time against `site`.
///
/// The generic form keeps a call site readable: the phase label sits next to the expression it times
/// instead of surrounding it with start/stop bookkeeping.
///
/// # Errors
///
/// Whatever `run` returns.
pub fn phase<T, E>(site: &'static str, run: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
    if !recording() {
        return run();
    }
    let start = Instant::now();
    let outcome = run();
    note(site, start.elapsed());
    outcome
}

/// Run `run`, recording its wall time against `site` when it is on.
///
/// For spans that return nothing.
pub fn phase_infallible<T>(site: &'static str, run: impl FnOnce() -> T) -> T {
    if !recording() {
        return run();
    }
    let start = Instant::now();
    let value = run();
    note(site, start.elapsed());
    value
}

/// Take what has been recorded so far, as `(site, total_ms, count)`, and clear it.
#[must_use]
pub fn take() -> Vec<(String, f64, u64)> {
    PHASES.with(|phases| {
        let drained = std::mem::take(&mut *phases.borrow_mut());
        drained
            .into_iter()
            .map(|(site, phase)| {
                (
                    (*site).to_string(),
                    phase.total.as_secs_f64() * 1000.0,
                    phase.count,
                )
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A burn of roughly `ms` milliseconds, so a recorded phase is distinguishable from zero.
    fn burn(ms: u64) {
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(ms) {}
    }

    /// Sensitivity: the instrument must move by the injected work, and a site it never saw must stay
    /// absent. A timer that reports the same thing whether or not the span ran is not a timer.
    #[test]
    fn a_recorded_phase_moves_by_the_span_it_times() {
        set_recording(true);
        let outcome: Result<u8, ()> = phase("test.forward", || {
            burn(12);
            Ok(7)
        });
        assert_eq!(outcome, Ok(7), "the wrapped value must pass through");
        let taken = take();
        assert_eq!(taken.len(), 1, "one site recorded: {taken:?}");
        let (site, ms, count) = &taken[0];
        assert_eq!(site, "test.forward");
        assert_eq!(*count, 1);
        assert!(
            *ms >= 10.0 && *ms < 200.0,
            "recorded {ms} ms for a 12 ms span"
        );
        set_recording(false);
    }

    /// Off means off: nothing accumulates, and the wrapped call still runs.
    #[test]
    fn recording_off_changes_nothing_but_runs_the_call() {
        set_recording(false);
        let mut ran = false;
        let outcome: Result<u8, ()> = phase("test.never", || {
            ran = true;
            Ok(1)
        });
        assert!(ran, "the span must run whether or not it is timed");
        assert_eq!(outcome, Ok(1));
        assert!(take().is_empty(), "nothing may accumulate while off");
    }

    /// Accumulation and the clear-on-enable contract.
    #[test]
    fn repeated_spans_accumulate_and_enable_clears_the_past() {
        set_recording(true);
        phase_infallible("test.counts", || burn(2));
        phase_infallible("test.counts", || burn(2));
        let taken = take();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].2, 2, "two spans of one site");
        phase_infallible("test.counts", || burn(2));
        let _ = take();
        set_recording(true);
        assert!(
            take().is_empty(),
            "turning recording on clears what came before"
        );
    }
}
