//! GPU and package energy from `libIOReport`'s "Energy Model" group, the
//! port of Python's `_IOReportEnergySampler` and `_IOReportLivePowerReader`
//! (`mtplx/server/openai.py`). Unprivileged and read-only.
//!
//! [`IoReportEnergySampler`] keeps one subscription and the cumulative
//! joules of the non-overlapping top-level channels; [`IoReportLivePowerReader`]
//! turns those totals into watts against its own timestamped baseline, so
//! Overdrive's reads never disturb a request's energy deltas.

use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

use crate::audit::int_f64;
use crate::iokit::{self, CfRef, ChannelRead, IoReportSubscription};
use crate::machine::sys_platform;
use crate::{py_max0, py_round, py_strip};

/// Python's `_IOREPORT_ENERGY_CHANNELS`: the top-level energy channels that
/// do not overlap.
pub const IOREPORT_ENERGY_CHANNELS: [&str; 4] = ["CPU Energy", "GPU Energy", "ANE0", "DRAM0"];

/// Python's `_IOREPORT_UNIT_SCALES`: joules per unit of an energy channel's
/// unit label.
#[must_use]
pub fn ioreport_unit_scale(unit: &str) -> Option<f64> {
    match unit {
        "nJ" => Some(1e-9),
        "uJ" => Some(1e-6),
        "mJ" => Some(1e-3),
        "J" => Some(1.0),
        _ => None,
    }
}

/// One channel of an "Energy Model" delta sample.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnergyChannel {
    /// `IOReportChannelGetChannelName`.
    pub name: String,
    /// `IOReportChannelGetUnitLabel`, as read (Python strips it).
    pub unit: String,
    /// `IOReportSimpleGetIntegerValue(ch, 0)`: the energy in `unit`.
    pub value: i64,
}

/// The sampler's cumulative joules: all energy channels and the GPU's.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EnergyTotals {
    /// Python's `_cumulative_joules`.
    pub joules: f64,
    /// Python's `_cumulative_gpu_joules`.
    pub gpu_joules: f64,
}

impl EnergyTotals {
    /// Python's per-delta loop: add the positive values of the
    /// [`IOREPORT_ENERGY_CHANNELS`] with a known unit, in joules, in channel
    /// order (`GPU Energy` also to the GPU total); each total grows by the
    /// delta only when it is positive.
    pub fn absorb(&mut self, channels: &[EnergyChannel]) {
        let mut delta_j = 0.0_f64;
        let mut delta_gpu_j = 0.0_f64;
        for channel in channels {
            if !IOREPORT_ENERGY_CHANNELS.contains(&channel.name.as_str()) {
                continue;
            }
            let Some(scale) = ioreport_unit_scale(py_strip(&channel.unit)) else {
                continue;
            };
            if channel.value > 0 {
                let channel_j = int_f64(channel.value) * scale;
                delta_j += channel_j;
                if channel.name == "GPU Energy" {
                    delta_gpu_j += channel_j;
                }
            }
        }
        self.joules += py_max0(delta_j);
        self.gpu_joules += py_max0(delta_gpu_j);
    }

    /// `(true, GPU joules, package joules)`, each rounded to 6 places as
    /// Python's `round(x, 6)`.
    #[must_use]
    pub fn breakdown(&self) -> (bool, Option<f64>, Option<f64>) {
        (
            true,
            Some(py_round(self.gpu_joules, 6)),
            Some(py_round(self.joules, 6)),
        )
    }
}

/// A source of cumulative energy: Python's duck-typed
/// `sample_cumulative_breakdown`.
pub trait CumulativeEnergy {
    /// `(available, cumulative GPU joules, cumulative package joules)`.
    fn sample_cumulative_breakdown(&self) -> (bool, Option<f64>, Option<f64>);
}

impl<T: CumulativeEnergy + ?Sized> CumulativeEnergy for &T {
    fn sample_cumulative_breakdown(&self) -> (bool, Option<f64>, Option<f64>) {
        (**self).sample_cumulative_breakdown()
    }
}

/// The energy sampler's state, behind its one lock.
#[derive(Default)]
struct EnergyState {
    initialized: bool,
    available: bool,
    subscription: Option<IoReportSubscription>,
    prev_sample: Option<CfRef>,
    totals: EnergyTotals,
}

impl EnergyState {
    /// Python's `_init_locked`: subscribe to "Energy Model" once (lazily).
    fn init(&mut self) -> bool {
        if self.initialized {
            return self.available;
        }
        self.initialized = true;
        if sys_platform() != "darwin" {
            return false;
        }
        match IoReportSubscription::new("Energy Model", None) {
            Some((subscription, first_sample)) => {
                self.subscription = Some(subscription);
                self.prev_sample = Some(first_sample);
                self.available = true;
            }
            None => self.available = false,
        }
        self.available
    }
}

/// Python's `_IOReportEnergySampler`: one persistent "Energy Model"
/// subscription and the cumulative joules since it started. Never sleeps;
/// every CoreFoundation object it holds is released when it drops.
pub struct IoReportEnergySampler {
    state: Mutex<EnergyState>,
}

impl Default for IoReportEnergySampler {
    fn default() -> Self {
        Self::new()
    }
}

impl IoReportEnergySampler {
    /// A sampler that subscribes on first use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Mutex::new(EnergyState::default()),
        }
    }

    /// Python's `_IOREPORT_ENERGY_SAMPLER`: the process-wide sampler the
    /// server's request energy and [`IoReportLivePowerReader::new`] share.
    #[must_use]
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<IoReportEnergySampler> = OnceLock::new();
        SHARED.get_or_init(Self::new)
    }

    fn lock(&self) -> MutexGuard<'_, EnergyState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Python's `sample_cumulative_breakdown`: `(false, None, None)` when
    /// `IOReport` is unavailable; otherwise take a sample, add the delta
    /// against the previous one to the totals (the new sample is the next
    /// baseline even when the delta fails) and return `(true, GPU J,
    /// package J)` rounded to 6 places.
    #[must_use]
    pub fn sample_cumulative_breakdown(&self) -> (bool, Option<f64>, Option<f64>) {
        let mut guard = self.lock();
        let state = &mut *guard;
        if !state.init() {
            return (false, None, None);
        }
        let EnergyState {
            subscription,
            prev_sample,
            totals,
            ..
        } = state;
        let (Some(subscription), Some(prev)) = (subscription.as_ref(), prev_sample.as_ref()) else {
            return totals.breakdown();
        };
        let Some(now) = subscription.sample() else {
            return totals.breakdown();
        };
        let delta = iokit::samples_delta(prev, &now);
        *prev_sample = Some(now);
        if let Some(delta) = delta {
            let (_count, channels) = subscription.channels(&delta, |name, _count| {
                if IOREPORT_ENERGY_CHANNELS.contains(&name) {
                    ChannelRead::Simple
                } else {
                    ChannelRead::Skip
                }
            });
            let channels: Vec<EnergyChannel> = channels
                .into_iter()
                .map(|channel| EnergyChannel {
                    name: channel.name,
                    unit: channel.unit,
                    value: channel.value,
                })
                .collect();
            totals.absorb(&channels);
        }
        totals.breakdown()
    }

    /// Python's `sample_cumulative_joules`: `(available, package J)`.
    #[must_use]
    pub fn sample_cumulative_joules(&self) -> (bool, Option<f64>) {
        let (available, _gpu_j, pkg_j) = self.sample_cumulative_breakdown();
        (available, pkg_j)
    }
}

impl CumulativeEnergy for IoReportEnergySampler {
    fn sample_cumulative_breakdown(&self) -> (bool, Option<f64>, Option<f64>) {
        Self::sample_cumulative_breakdown(self)
    }
}

/// A clock in seconds, as Python's `clock` argument.
pub type Clock = Box<dyn Fn() -> f64 + Send + Sync>;

/// Seconds on a process-wide monotonic clock (Python's `time.monotonic`).
fn monotonic_s() -> f64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// The reader's baseline and last watts, behind its one lock.
#[derive(Debug, Default)]
struct PowerState {
    prev_ts: Option<f64>,
    prev_gpu_j: Option<f64>,
    prev_pkg_j: Option<f64>,
    last_gpu_w: Option<f64>,
    last_pkg_w: Option<f64>,
}

/// Python's `_IOReportLivePowerReader`: non-blocking GPU and package watts
/// from a [`CumulativeEnergy`] source's totals, over its own timestamped
/// baseline. The first good read only sets the baseline; a read sooner than
/// `min_window_s` after the last one returns the cached watts; a failed
/// sample keeps the last watts. `Send + Sync`: its state sits behind one
/// lock.
pub struct IoReportLivePowerReader<S = &'static IoReportEnergySampler> {
    sampler: S,
    clock: Clock,
    min_window_s: f64,
    state: Mutex<PowerState>,
}

impl Default for IoReportLivePowerReader {
    fn default() -> Self {
        Self::new()
    }
}

impl IoReportLivePowerReader {
    /// Python's `_IOReportLivePowerReader()`: over the process-wide
    /// [`IoReportEnergySampler::shared`], a monotonic clock in seconds and a
    /// 0.05 s minimum window.
    #[must_use]
    pub fn new() -> Self {
        Self::with_sampler(IoReportEnergySampler::shared(), Box::new(monotonic_s), 0.05)
    }
}

impl<S: CumulativeEnergy> IoReportLivePowerReader<S> {
    /// Python's `_IOReportLivePowerReader(sampler, clock=..., min_window_s=...)`;
    /// the window is at least 0.01 s.
    #[must_use]
    pub fn with_sampler(sampler: S, clock: Clock, min_window_s: f64) -> Self {
        Self {
            sampler,
            clock,
            min_window_s: 0.01_f64.max(min_window_s),
            state: Mutex::new(PowerState::default()),
        }
    }

    /// The minimum window between two baselines, in seconds.
    #[must_use]
    pub fn min_window_s(&self) -> f64 {
        self.min_window_s
    }

    /// Python's `_refresh_locked`: `(GPU W, package W)`.
    fn refresh(&self, state: &mut PowerState) -> (Option<f64>, Option<f64>) {
        if sys_platform() != "darwin" {
            return (None, None);
        }
        let now = (self.clock)();
        let last = (state.last_gpu_w, state.last_pkg_w);
        if let Some(prev_ts) = state.prev_ts
            && (now - prev_ts) < self.min_window_s
            && (last.0.is_some() || last.1.is_some())
        {
            return last;
        }
        let (ok, gpu_j, pkg_j) = self.sampler.sample_cumulative_breakdown();
        let (true, Some(gpu_j), Some(pkg_j)) = (ok, gpu_j, pkg_j) else {
            return last;
        };
        let (Some(prev_ts), Some(prev_gpu_j), Some(prev_pkg_j)) =
            (state.prev_ts, state.prev_gpu_j, state.prev_pkg_j)
        else {
            state.prev_ts = Some(now);
            state.prev_gpu_j = Some(gpu_j);
            state.prev_pkg_j = Some(pkg_j);
            return last;
        };
        let dt = now - prev_ts;
        if dt < self.min_window_s {
            return last;
        }
        state.last_gpu_w = Some(py_round(py_max0((gpu_j - prev_gpu_j) / dt), 2));
        state.last_pkg_w = Some(py_round(py_max0((pkg_j - prev_pkg_j) / dt), 2));
        state.prev_ts = Some(now);
        state.prev_gpu_j = Some(gpu_j);
        state.prev_pkg_j = Some(pkg_j);
        (state.last_gpu_w, state.last_pkg_w)
    }

    fn lock(&self) -> MutexGuard<'_, PowerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Python's `read_gpu_w`: the GPU's watts since the baseline, rounded to
    /// 2 places.
    #[must_use]
    pub fn read_gpu_w(&self) -> Option<f64> {
        let mut state = self.lock();
        self.refresh(&mut state).0
    }

    /// Python's `read_package_w`: the package's watts since the baseline,
    /// rounded to 2 places.
    #[must_use]
    pub fn read_package_w(&self) -> Option<f64> {
        let mut state = self.lock();
        self.refresh(&mut state).1
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A sampler that answers a script, one entry per call, repeating the
    /// last.
    struct Scripted {
        answers: Vec<(bool, Option<f64>, Option<f64>)>,
        calls: AtomicUsize,
    }

    impl CumulativeEnergy for Scripted {
        fn sample_cumulative_breakdown(&self) -> (bool, Option<f64>, Option<f64>) {
            let index = self.calls.fetch_add(1, Ordering::SeqCst);
            self.answers[index.min(self.answers.len() - 1)]
        }
    }

    /// A clock that answers a script, one entry per call.
    fn scripted_clock(times: Vec<f64>) -> Clock {
        let calls = Arc::new(AtomicUsize::new(0));
        Box::new(move || times[calls.fetch_add(1, Ordering::SeqCst).min(times.len() - 1)])
    }

    fn make_reader(
        answers: Vec<(bool, Option<f64>, Option<f64>)>,
        times: Vec<f64>,
    ) -> IoReportLivePowerReader<Scripted> {
        IoReportLivePowerReader::with_sampler(
            Scripted {
                answers,
                calls: AtomicUsize::new(0),
            },
            scripted_clock(times),
            0.05,
        )
    }

    #[test]
    fn first_read_only_sets_the_baseline() {
        let reader = make_reader(
            vec![(true, Some(1.0), Some(10.0)), (true, Some(3.0), Some(20.0))],
            vec![100.0, 102.0],
        );
        assert_eq!(reader.read_gpu_w(), None);
        // 2 J over 2 s, 10 J over 2 s.
        assert_eq!(reader.read_gpu_w(), Some(1.0));
        assert_eq!(reader.sampler.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_read_inside_the_window_returns_the_cached_watts() {
        let reader = make_reader(
            vec![
                (true, Some(0.0), Some(0.0)),
                (true, Some(1.0), Some(4.0)),
                (true, Some(9.0), Some(9.0)),
            ],
            vec![0.0, 1.0, 1.01],
        );
        assert_eq!(reader.read_package_w(), None);
        assert_eq!(reader.read_package_w(), Some(4.0));
        // 0.01 s later: under the 0.05 s window, so no new sample.
        assert_eq!(reader.read_package_w(), Some(4.0));
        assert_eq!(reader.sampler.calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_failed_sample_keeps_the_last_watts() {
        let reader = make_reader(
            vec![
                (true, Some(0.0), Some(0.0)),
                (true, Some(2.0), Some(2.0)),
                (false, None, None),
                (true, None, Some(5.0)),
            ],
            vec![0.0, 1.0, 2.0, 3.0],
        );
        assert_eq!(reader.read_gpu_w(), None);
        assert_eq!(reader.read_gpu_w(), Some(2.0));
        assert_eq!(reader.read_gpu_w(), Some(2.0));
        assert_eq!(reader.read_package_w(), Some(2.0));
    }

    #[test]
    fn negative_deltas_clamp_to_zero_and_watts_round_to_two_places() {
        let reader = make_reader(
            vec![
                (true, Some(5.0), Some(1.0)),
                (true, Some(4.0), Some(1.0 + 1.0 / 3.0)),
            ],
            vec![0.0, 1.0],
        );
        assert_eq!(reader.read_gpu_w(), None);
        assert_eq!(reader.read_package_w(), Some(0.33));
        // The cached GPU value: clamped at 0.
        let reader2 = make_reader(
            vec![(true, Some(5.0), Some(1.0)), (true, Some(4.0), Some(2.0))],
            vec![0.0, 1.0],
        );
        assert_eq!(reader2.read_gpu_w(), None);
        assert_eq!(reader2.read_gpu_w(), Some(0.0));
    }

    #[test]
    fn a_window_shorter_than_the_floor_is_raised_to_it() {
        let reader = IoReportLivePowerReader::with_sampler(
            Scripted {
                answers: vec![(true, Some(0.0), Some(0.0))],
                calls: AtomicUsize::new(0),
            },
            scripted_clock(vec![0.0]),
            0.0,
        );
        assert!((reader.min_window_s() - 0.01).abs() < f64::EPSILON);
    }

    #[test]
    fn totals_take_known_units_positive_values_and_gpu_energy() {
        let channel = |name: &str, unit: &str, value: i64| EnergyChannel {
            name: name.to_owned(),
            unit: unit.to_owned(),
            value,
        };
        let mut totals = EnergyTotals::default();
        totals.absorb(&[
            channel("GPU Energy", " mJ ", 1500),
            channel("CPU Energy", "uJ", 2_000_000),
            channel("ANE0", "furlongs", 99),
            channel("DRAM0", "nJ", -5),
            channel("GPU SRAM", "mJ", 1000),
        ]);
        assert_eq!(totals.breakdown(), (true, Some(1.5), Some(3.5)));
    }

    #[test]
    fn the_system_reader_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<IoReportLivePowerReader>();
        assert_send_sync::<IoReportEnergySampler>();
    }
}
