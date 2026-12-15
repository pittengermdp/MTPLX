//! Thermal pacing: the decode round's tail pause, as Python's
//! `mtplx/generation.py` runs it.
//!
//! Python's Overdrive governor publishes a process-wide inter-round pacing
//! delay — `mtplx/overdrive.py`'s `active_pacing_delay_ms`, ported in
//! `mtplx-thermal` — and `generation.py` reads it at the tail of every
//! decode round: `_apply_thermal_pacing_delay` (line 12046) sleeps the delay
//! it reads, clamped to 250.0 ms, in slices of at most 10 ms when a request
//! can abort, so the pause ends within one slice of an abort. The delay is
//! `0.0` unless a governor paces, so the hook is inert by default, exactly
//! as Python's is.
//!
//! The engine's round tails are the engine worker's decode step and
//! [`Engine::run_lane`](crate::Engine::run_lane); both call
//! [`pace_decode_round`] here. Two branches of Python's function have no
//! Rust counterpart and are not ported: its `abort_event.wait` path (no
//! engine caller passes an abort event; every call site passes an abort
//! check) and its caught reader exceptions (the delay read is an infallible
//! atomic load, and an abort check is a total predicate).

use std::time::{Duration, Instant};

/// Python's `_MAX_THERMAL_PACING_DELAY_MS` (`mtplx/generation.py` line
/// 12032): no pacing sleep is ever longer, whatever a governor published.
pub const MAX_THERMAL_PACING_DELAY_MS: f64 = 250.0;

/// Python's `_THERMAL_PACING_ABORT_SLICE_S` (`mtplx/generation.py` line
/// 12033): an interruptible sleep runs in slices this long, so an abort ends
/// it within one slice.
pub const THERMAL_PACING_ABORT_SLICE_S: f64 = 0.01;

/// Python's `_apply_thermal_pacing_delay` (`mtplx/generation.py` line
/// 12046): one decode round's tail pause. Reads the pacing delay through
/// `pacing` (`None` where Python's reader resolved to nothing, as when the
/// overdrive module is missing), returns `0.0` without sleeping for a delay
/// that is not a finite positive number, and otherwise sleeps the delay
/// clamped to [`MAX_THERMAL_PACING_DELAY_MS`]: in slices of at most
/// [`THERMAL_PACING_ABORT_SLICE_S`] seconds while `abort` keeps answering
/// `false`, else in one sleep. Returns the delay it slept, as Python does
/// even when an abort cut the sleep short.
///
/// `now` reads a monotonic clock in seconds and `sleep` pauses one stretch
/// of seconds (Python's `time.sleep` takes a float; the contract test
/// injects both over a virtual clock, so a slice's double survives the
/// pause exactly, and the engine passes the real ones through
/// [`pace_decode_round`]).
pub fn apply_thermal_pacing_delay(
    pacing: Option<impl Fn() -> f64>,
    abort: Option<&dyn Fn() -> bool>,
    now: impl Fn() -> f64,
    sleep: &mut dyn FnMut(f64),
) -> f64 {
    let Some(pacing) = pacing else {
        return 0.0;
    };
    let raw_ms = pacing();
    // Python's `not (raw_ms > 0.0) or not math.isfinite(raw_ms)`: NaN fails
    // the finite check, every other non-positive number the comparison.
    if !raw_ms.is_finite() || raw_ms <= 0.0 {
        return 0.0;
    }
    let delay_ms = raw_ms.min(MAX_THERMAL_PACING_DELAY_MS);
    let pause_seconds = delay_ms / 1000.0;
    if let Some(abort) = abort {
        let deadline = now() + pause_seconds;
        loop {
            if abort() {
                break;
            }
            let remaining = deadline - now();
            if remaining <= 0.0 {
                break;
            }
            sleep(remaining.min(THERMAL_PACING_ABORT_SLICE_S));
        }
    } else {
        sleep(pause_seconds);
    }
    delay_ms
}

/// The engine's round-tail hook: the process-wide delay
/// [`mtplx_thermal::active_pacing_delay_ms`] publishes, on the real clock,
/// with real sleeps. `abort` is the lanes' cancel check (every running lane
/// cancelled, or none left to pace for); `None` sleeps the delay in one go,
/// as Python's loop does without an `abort_check`. Inert — one atomic load,
/// no sleep — unless a governor paces.
pub fn pace_decode_round(abort: Option<&dyn Fn() -> bool>) -> f64 {
    let epoch = Instant::now();
    apply_thermal_pacing_delay(
        Some(mtplx_thermal::active_pacing_delay_ms),
        abort,
        || epoch.elapsed().as_secs_f64(),
        &mut |seconds| std::thread::sleep(Duration::from_secs_f64(seconds)),
    )
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::{
        MAX_THERMAL_PACING_DELAY_MS, THERMAL_PACING_ABORT_SLICE_S, apply_thermal_pacing_delay,
        pace_decode_round,
    };

    /// A virtual clock and the sleeps it was asked for: `sleep` advances the
    /// clock by exactly what it was asked to pause, as the contract
    /// recorder's fake does.
    struct Fake {
        now: Cell<f64>,
        sleeps: std::cell::RefCell<Vec<f64>>,
    }

    impl Fake {
        fn new() -> Self {
            Self {
                now: Cell::new(1000.0),
                sleeps: std::cell::RefCell::new(Vec::new()),
            }
        }

        fn now(&self) -> f64 {
            self.now.get()
        }

        fn sleep(&self, seconds: f64) {
            self.sleeps.borrow_mut().push(seconds);
            self.now.set(self.now.get() + seconds);
        }

        fn take_sleeps(&self) -> Vec<f64> {
            std::mem::take(&mut *self.sleeps.borrow_mut())
        }
    }

    /// The delays are exact doubles the function computes or passes through,
    /// so they compare as bits (`assert_eq!` on floats is refused).
    fn same_delay(returned: f64, expected: f64) -> bool {
        returned.to_bits() == expected.to_bits()
    }

    /// A delay that is not a finite positive number sleeps nothing and
    /// returns `0.0`, as Python's `not (raw_ms > 0.0) or not
    /// math.isfinite(raw_ms)` does.
    #[test]
    fn a_delay_that_is_not_positive_or_not_finite_pauses_nothing() {
        for raw in [0.0, -0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let fake = Fake::new();
            let returned = apply_thermal_pacing_delay(
                Some(|| raw),
                Some(&|| false),
                || fake.now(),
                &mut |seconds| fake.sleep(seconds),
            );
            assert!(same_delay(returned, 0.0), "{raw}");
            assert!(fake.take_sleeps().is_empty(), "{raw}");
        }
    }

    /// No reader (Python's unresolved `pacing_fn`) sleeps nothing.
    #[test]
    fn a_missing_reader_pauses_nothing() {
        let fake = Fake::new();
        let returned = apply_thermal_pacing_delay(
            None::<fn() -> f64>,
            Some(&|| false),
            || fake.now(),
            &mut |seconds| fake.sleep(seconds),
        );
        assert!(same_delay(returned, 0.0));
        assert!(fake.take_sleeps().is_empty());
    }

    /// A delay past the hard cap sleeps the cap, in slices: 250 ms is 25
    /// full 10 ms slices plus the float remainder, and each slice is at most
    /// the slice size.
    #[test]
    fn an_over_cap_delay_sleeps_the_cap_in_slices() {
        let fake = Fake::new();
        let returned = apply_thermal_pacing_delay(
            Some(|| 300.0),
            Some(&|| false),
            || fake.now(),
            &mut |seconds| fake.sleep(seconds),
        );
        assert!(same_delay(returned, MAX_THERMAL_PACING_DELAY_MS));
        let sleeps = fake.take_sleeps();
        assert!(!sleeps.is_empty());
        assert!(
            sleeps
                .iter()
                .all(|slice| *slice <= THERMAL_PACING_ABORT_SLICE_S),
            "{sleeps:?}"
        );
        let total: f64 = sleeps.iter().sum();
        assert!((total - 0.25).abs() < 1e-9, "{total}");
    }

    /// A delay within one slice sleeps once; a delay just past it sleeps the
    /// slice and the remainder.
    #[test]
    fn short_delays_sleep_once_or_slice_plus_remainder() {
        let fake = Fake::new();
        let returned = apply_thermal_pacing_delay(
            Some(|| 10.0),
            Some(&|| false),
            || fake.now(),
            &mut |seconds| fake.sleep(seconds),
        );
        assert!(same_delay(returned, 10.0));
        // One slice, the delay: the clock's own rounding is why it is not
        // the literal `0.01` (Python's recorded slice carries it too).
        let sleeps = fake.take_sleeps();
        assert_eq!(sleeps.len(), 1, "{sleeps:?}");
        assert!((sleeps[0] - 0.01).abs() < 1e-9, "{sleeps:?}");

        let fake = Fake::new();
        let returned = apply_thermal_pacing_delay(
            Some(|| 18.0),
            Some(&|| false),
            || fake.now(),
            &mut |seconds| fake.sleep(seconds),
        );
        assert!(same_delay(returned, 18.0));
        let sleeps = fake.take_sleeps();
        assert_eq!(sleeps.len(), 2, "{sleeps:?}");
        assert!((sleeps[0] - 0.01).abs() < 1e-12, "{sleeps:?}");
        assert!((sleeps[1] - 0.008).abs() < 1e-12, "{sleeps:?}");
    }

    /// An abort ends the sleep within one slice, and the full delay is still
    /// returned, as Python's does. An abort before the first slice sleeps
    /// nothing.
    #[test]
    fn an_abort_ends_the_sleep_and_the_delay_is_returned() {
        let calls = Cell::new(0usize);
        let fake = Fake::new();
        let returned = apply_thermal_pacing_delay(
            Some(|| 250.0),
            Some(&|| {
                let n = calls.get();
                calls.set(n + 1);
                n >= 5
            }),
            || fake.now(),
            &mut |seconds| fake.sleep(seconds),
        );
        assert!(same_delay(returned, 250.0));
        assert_eq!(fake.take_sleeps(), [0.01, 0.01, 0.01, 0.01, 0.01]);

        let fake = Fake::new();
        let returned = apply_thermal_pacing_delay(
            Some(|| 18.0),
            Some(&|| true),
            || fake.now(),
            &mut |seconds| fake.sleep(seconds),
        );
        assert!(same_delay(returned, 18.0));
        assert!(fake.take_sleeps().is_empty());
    }

    /// Without an abort check the delay sleeps in one go, as Python's
    /// `time.sleep(delay_s)` does.
    #[test]
    fn without_an_abort_check_the_delay_sleeps_in_one_go() {
        let fake = Fake::new();
        let returned =
            apply_thermal_pacing_delay(Some(|| 18.0), None, || fake.now(), &mut |seconds| {
                fake.sleep(seconds);
            });
        assert!(same_delay(returned, 18.0));
        assert_eq!(fake.take_sleeps(), [0.018]);
    }

    /// Inert by default: no governor publishes a delay, so the engine hook
    /// reads `0.0` and returns without sleeping.
    #[test]
    fn the_engine_hook_is_inert_unless_a_governor_paces() {
        assert!(same_delay(mtplx_thermal::active_pacing_delay_ms(), 0.0));
        assert!(same_delay(pace_decode_round(None), 0.0));
    }
}
