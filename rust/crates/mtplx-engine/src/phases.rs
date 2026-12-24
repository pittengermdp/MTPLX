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

/// One phase's accumulated wall time, how many spans contributed, and the shallowest nesting those
/// spans were seen at.
///
/// Nesting matters: `engine.sample` contains `engine.argmax_*`, so summing every site double-counts
/// the child. A report adds the spans at depth 0 -- the disjoint ones -- and shows the deeper sites
/// beneath them.
#[derive(Debug, Clone, Copy, Default)]
pub struct Phase {
    /// Total wall time across all spans of this phase.
    pub total: Duration,
    /// How many spans were recorded.
    pub count: u64,
    /// Shallowest `depth` this site was recorded at, 0 being a top-level round span.
    pub min_depth: u32,
}

thread_local! {
    /// Accumulated host time per named phase.
    static PHASES: RefCell<BTreeMap<&'static str, Phase>> = const { RefCell::new(BTreeMap::new()) };
    /// Whether this thread records. Off unless a tool turns it on.
    static RECORDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// How many phase spans are open on this thread right now.
    static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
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

/// Record `elapsed` for `site` at `depth`, if recording.
///
/// `site` is a literal owned by the caller so a report line traces back to the line that produced it,
/// and `depth` is the nesting the span was *opened* at -- read before the span, never after it, which
/// is the distinction that makes a child attributable to its parent.
pub fn note(site: &'static str, elapsed: Duration, depth: u32) {
    if !recording() {
        return;
    }
    PHASES.with(|phases| {
        let mut borrowed = phases.borrow_mut();
        // Seeded with this span's depth, not `Default`: a fresh entry whose default 0 were taken as
        // "already seen at the top level" would make every nested child look like a round span, and
        // the sum of top-level spans would then double-count exactly as before.
        let entry = borrowed.entry(site).or_insert(Phase {
            total: Duration::ZERO,
            count: 0,
            min_depth: depth,
        });
        entry.total += elapsed;
        entry.count += 1;
        entry.min_depth = entry.min_depth.min(depth);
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
    let opened = DEPTH.with(std::cell::Cell::get);
    DEPTH.with(|depth| depth.set(opened + 1));
    let start = Instant::now();
    let outcome = run();
    DEPTH.with(|depth| depth.set(depth.get() - 1));
    note(site, start.elapsed(), opened);
    outcome
}

/// Run `run`, recording its wall time against `site` when it is on.
///
/// For spans that return nothing.
pub fn phase_infallible<T>(site: &'static str, run: impl FnOnce() -> T) -> T {
    if !recording() {
        return run();
    }
    let opened = DEPTH.with(std::cell::Cell::get);
    DEPTH.with(|depth| depth.set(opened + 1));
    let start = Instant::now();
    let value = run();
    DEPTH.with(|depth| depth.set(depth.get() - 1));
    note(site, start.elapsed(), opened);
    value
}

/// Take what has been recorded so far, as `(site, total_ms, count, min_depth)`, and clear it.
///
/// The depth is what lets a report sum only the disjoint top-level spans.
#[must_use]
pub fn take() -> Vec<(String, f64, u64, u32)> {
    PHASES.with(|phases| {
        let drained = std::mem::take(&mut *phases.borrow_mut());
        drained
            .into_iter()
            .map(|(site, phase)| {
                (
                    (*site).to_string(),
                    phase.total.as_secs_f64() * 1000.0,
                    phase.count,
                    phase.min_depth,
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
        let (site, ms, count, depth) = &taken[0];
        assert_eq!(site, "test.forward");
        assert_eq!(*count, 1);
        assert_eq!(*depth, 0, "a top-level span sits at depth 0");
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

    /// Nesting has to be visible, or a report sums a parent with its children and gets a total larger
    /// than the round it timed -- which is exactly what the first version of this instrument did.
    #[test]
    fn a_nested_span_is_recorded_one_level_deeper_than_its_parent() {
        set_recording(true);
        let outer: Result<u8, ()> = phase("test.outer", || {
            let inner: Result<u8, ()> = phase("test.inner", || {
                burn(4);
                Ok(1)
            });
            assert_eq!(inner, Ok(1));
            burn(2);
            Ok(2)
        });
        assert_eq!(outer, Ok(2));
        let taken = take();
        let depth = |want: &str| -> Option<u32> {
            taken
                .iter()
                .find(|(site, ..)| site == want)
                .map(|(.., seen)| *seen)
        };
        assert_eq!(
            depth("test.outer"),
            Some(0),
            "outer is a round span: {taken:?}"
        );
        assert_eq!(depth("test.inner"), Some(1), "inner nests inside it");
        set_recording(false);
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
