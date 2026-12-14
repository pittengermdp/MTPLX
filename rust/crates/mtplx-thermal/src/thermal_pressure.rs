//! macOS thermal pressure, sampled in the background and read from a cache:
//! the port of Python's `mtplx/thermal_pressure.py`.
//!
//! Thermal pressure is the kernel's own verdict on how hard the machine may
//! run: nominal, moderate, heavy, trapping or sleeping (the levels behind
//! `ProcessInfo.thermalState`). It is not the fan state: fans can run at
//! their maximum under nominal pressure, and a Mac throttles under heavy
//! pressure whatever its fans are doing.
//!
//! A thread reads the level every `interval_s` (one notify(3) state read)
//! and records each change. Everything else only reads the cached value, so
//! nothing on the decode path calls the operating system, and a change is
//! seen at most `interval_s` late. Reading the level changes nothing.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::iokit;
use crate::machine::sys_platform;
use crate::{py_float, py_max0};

/// `kOSThermalPressureLevel*` (libkern/OSThermalNotification.h), in
/// increasing severity.
pub const THERMAL_PRESSURE_LEVELS: [&str; 5] =
    ["nominal", "moderate", "heavy", "trapping", "sleeping"];

/// The level when nothing sampled it.
pub const UNAVAILABLE: &str = "unavailable";

/// The default seconds between samples.
pub const DEFAULT_INTERVAL_S: f64 = 2.0;

/// Heavy pressure and worse: where macOS cuts the GPU clock, so a speed read
/// there is a throttled one.
pub const THROTTLING_LEVELS: [&str; 3] = ["heavy", "trapping", "sleeping"];

/// Python's `is_throttling`: whether `level` is heavy, trapping or sleeping.
#[must_use]
pub fn is_throttling(level: Option<&str>) -> bool {
    level.is_some_and(|level| THROTTLING_LEVELS.contains(&level))
}

/// Python's `level_name`: the level's name, or `level_<n>` past the known
/// levels.
#[must_use]
pub fn level_name(level: i64) -> String {
    usize::try_from(level)
        .ok()
        .and_then(|index| THERMAL_PRESSURE_LEVELS.get(index))
        .map_or_else(|| format!("level_{level}"), |name| (*name).to_owned())
}

/// A pressure source: the current level (0 nominal … 4 sleeping), or the
/// failure as Python's `f"{type(exc).__name__}: {exc}"`.
pub type PressureReader = Box<dyn Fn() -> Result<i64, String> + Send + Sync>;

/// A clock in seconds.
pub type PressureClock = Box<dyn Fn() -> f64 + Send + Sync>;

/// Seconds on a process-wide monotonic clock: Python's `time.perf_counter`
/// for this module. Request timestamps passed to [`prefill_level`] and
/// [`receipt_fields`] must come from it.
#[must_use]
pub fn perf_counter() -> f64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Python's `notify_thermal_pressure_reader`: a reader of the notify(3)
/// state behind `kOSThermalNotificationPressureLevelName`, registered once;
/// `None` off macOS or when the registration fails. A failed read is
/// `OSError: notify_get_state returned <status>`. A state past `i64` reads
/// as `i64::MAX`.
#[must_use]
pub fn notify_thermal_pressure_reader() -> Option<PressureReader> {
    if sys_platform() != "darwin" {
        return None;
    }
    let token = iokit::thermal_pressure_token()?;
    Some(Box::new(move || match iokit::notify_state(token) {
        Ok(state) => Ok(i64::try_from(state).unwrap_or(i64::MAX)),
        Err(status) => Err(format!("OSError: notify_get_state returned {status}")),
    }))
}

/// The cached level and its history, behind the sampler's lock.
#[derive(Debug, Default)]
struct PressureState {
    /// `(clock time the level was first seen, level)`, oldest first.
    changes: VecDeque<(f64, i64)>,
    level: Option<i64>,
    sampled_at: Option<f64>,
    read_errors: u64,
    last_error: Option<String>,
}

/// The sampler thread's stop flag and whether it is still running.
#[derive(Debug, Default)]
struct ThreadControl {
    stop: bool,
    running: bool,
}

struct SamplerInner {
    reader: Option<PressureReader>,
    interval_s: f64,
    clock: PressureClock,
    history: usize,
    state: Mutex<PressureState>,
    control: Mutex<ThreadControl>,
    wake: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl SamplerInner {
    fn state(&self) -> MutexGuard<'_, PressureState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn control(&self) -> MutexGuard<'_, ThreadControl> {
        self.control.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn current(&self) -> String {
        self.state()
            .level
            .map_or_else(|| UNAVAILABLE.to_owned(), level_name)
    }

    fn sample_once(&self) -> String {
        let Some(reader) = &self.reader else {
            return UNAVAILABLE.to_owned();
        };
        let level = match reader() {
            Ok(level) => level,
            Err(error) => {
                {
                    let mut state = self.state();
                    state.read_errors += 1;
                    state.last_error = Some(error);
                }
                return self.current();
            }
        };
        let now = (self.clock)();
        let mut state = self.state();
        if state.level != Some(level) {
            state.changes.push_back((now, level));
            while state.changes.len() > self.history {
                state.changes.pop_front();
            }
            state.level = Some(level);
        }
        state.sampled_at = Some(now);
        level_name(level)
    }

    /// Python's `_run`: sample, then wait `interval_s` or until stopped.
    fn run(&self) {
        loop {
            if self.control().stop {
                break;
            }
            self.sample_once();
            let control = self.control();
            let interval = self.interval_s;
            if interval.is_nan() || interval <= 0.0 {
                // Python's `Event.wait` with no time left returns at once.
                continue;
            }
            match Duration::try_from_secs_f64(interval) {
                Ok(pause) => {
                    let _woken = self
                        .wake
                        .wait_timeout_while(control, pause, |control| !control.stop)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                Err(_) => {
                    let _woken = self
                        .wake
                        .wait_while(control, |control| !control.stop)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
        self.control().running = false;
        self.wake.notify_all();
    }
}

/// Python's `ThermalPressureSampler`: caches the thermal pressure level and
/// the changes it went through. [`current`](Self::current) and
/// [`worst_since`](Self::worst_since) never call the reader.
pub struct ThermalPressureSampler {
    inner: Arc<SamplerInner>,
}

impl ThermalPressureSampler {
    /// A sampler over `reader` (`None`: the source is unavailable) with
    /// Python's defaults: a 2 s interval, [`perf_counter`] and 512 changes
    /// of history.
    #[must_use]
    pub fn new(reader: Option<PressureReader>) -> Self {
        Self::with_options(reader, DEFAULT_INTERVAL_S, Box::new(perf_counter), 512)
    }

    /// A sampler with Python's keyword arguments.
    #[must_use]
    pub fn with_options(
        reader: Option<PressureReader>,
        interval_s: f64,
        clock: PressureClock,
        history: usize,
    ) -> Self {
        Self {
            inner: Arc::new(SamplerInner {
                reader,
                interval_s,
                clock,
                history,
                state: Mutex::new(PressureState::default()),
                control: Mutex::new(ThreadControl::default()),
                wake: Condvar::new(),
                thread: Mutex::new(None),
            }),
        }
    }

    /// Whether the sampler has a source.
    #[must_use]
    pub fn available(&self) -> bool {
        self.inner.reader.is_some()
    }

    /// The seconds between samples.
    #[must_use]
    pub fn interval_s(&self) -> f64 {
        self.inner.interval_s
    }

    /// How many reads failed.
    #[must_use]
    pub fn read_errors(&self) -> u64 {
        self.inner.state().read_errors
    }

    /// The last read failure.
    #[must_use]
    pub fn last_error(&self) -> Option<String> {
        self.inner.state().last_error.clone()
    }

    /// Python's `sample_once`: read the level and record it when it
    /// changed; a failed read is counted and the last level kept.
    /// `unavailable` without a source.
    #[expect(
        clippy::must_use_candidate,
        reason = "Python's callers sample for the side effect and drop the name"
    )]
    pub fn sample_once(&self) -> String {
        self.inner.sample_once()
    }

    /// Python's `current`: the cached level's name, `unavailable` before the
    /// first good read.
    #[must_use]
    pub fn current(&self) -> String {
        self.inner.current()
    }

    /// Python's `worst_since`: the most severe level in effect between
    /// `since_s` and `now_s` (`None`: no end). The level in effect at
    /// `since_s` is the last one seen at or before it; later changes up to
    /// `now_s` count. `since_s` `None` is the latest level; `unavailable`
    /// with no history.
    #[must_use]
    pub fn worst_since(&self, since_s: Option<f64>, now_s: Option<f64>) -> String {
        let changes: Vec<(f64, i64)> = self.inner.state().changes.iter().copied().collect();
        let Some(&(_, latest)) = changes.last() else {
            return UNAVAILABLE.to_owned();
        };
        let Some(since_s) = since_s else {
            return level_name(latest);
        };
        let end = now_s.unwrap_or(f64::INFINITY);
        let mut worst: Option<i64> = None;
        for (when, level) in changes {
            if when <= since_s {
                worst = Some(level);
                continue;
            }
            if when > end {
                break;
            }
            worst = Some(worst.map_or(level, |worst| worst.max(level)));
        }
        worst.map_or_else(|| UNAVAILABLE.to_owned(), level_name)
    }

    /// Python's `start`: run the sampling thread (once; a running thread is
    /// kept). `false` without a source.
    ///
    /// # Panics
    ///
    /// When the operating system cannot start a thread.
    pub fn start(&self) -> bool {
        if self.inner.reader.is_none() {
            return false;
        }
        let mut thread = self
            .inner
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if thread.as_ref().is_some_and(|handle| !handle.is_finished()) {
            return true;
        }
        {
            let mut control = self.inner.control();
            control.stop = false;
            control.running = true;
        }
        let inner = Arc::clone(&self.inner);
        *thread = Some(
            std::thread::Builder::new()
                .name("mtplx-thermal-pressure".to_owned())
                .spawn(move || inner.run())
                .expect("start the thermal pressure sampler thread"),
        );
        true
    }

    /// Python's `stop`: ask the thread to stop and wait up to `timeout_s`
    /// seconds for it.
    pub fn stop(&self, timeout_s: f64) {
        let control = {
            let mut control = self.inner.control();
            control.stop = true;
            control
        };
        self.inner.wake.notify_all();
        let timeout = Duration::try_from_secs_f64(timeout_s.max(0.0))
            .unwrap_or(Duration::from_secs(u64::from(u32::MAX)));
        let (control, _timed_out) = self
            .inner
            .wake
            .wait_timeout_while(control, timeout, |control| control.running)
            .unwrap_or_else(PoisonError::into_inner);
        let finished = !control.running;
        drop(control);
        if finished
            && let Some(handle) = self
                .inner
                .thread
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
        {
            let _joined = handle.join();
        }
    }

    /// Python's `health_payload`: `level`, `available`, `sampled_age_s`
    /// (seconds since the last good read, at least 0), `interval_s`,
    /// `read_errors` and `last_error`, in that order.
    #[must_use]
    pub fn health_payload(&self) -> Value {
        let (sampled_at, errors, last_error) = {
            let state = self.inner.state();
            (
                state.sampled_at,
                state.read_errors,
                state.last_error.clone(),
            )
        };
        json!({
            "level": self.current(),
            "available": self.available(),
            "sampled_age_s": sampled_at.map(|at| py_max0((self.inner.clock)() - at)),
            "interval_s": self.inner.interval_s,
            "read_errors": errors,
            "last_error": last_error,
        })
    }
}

/// Python's `_process_sampler`.
static PROCESS_SAMPLER: OnceLock<ThermalPressureSampler> = OnceLock::new();

/// Python's `process_sampler`: the process's sampler over the notify(3)
/// reader, created on first use, not started.
#[must_use]
pub fn process_sampler() -> &'static ThermalPressureSampler {
    PROCESS_SAMPLER.get_or_init(|| ThermalPressureSampler::new(notify_thermal_pressure_reader()))
}

/// Python's `start_process_sampler`: sample once now, then start the
/// thread.
#[expect(
    clippy::must_use_candidate,
    reason = "Python's callers start the sampler for the side effect"
)]
pub fn start_process_sampler() -> &'static ThermalPressureSampler {
    let sampler = process_sampler();
    sampler.sample_once();
    sampler.start();
    sampler
}

/// Python's `current_level`: the process sampler's cached level,
/// `unavailable` when it was never created.
#[must_use]
pub fn current_level() -> String {
    PROCESS_SAMPLER
        .get()
        .map_or_else(|| UNAVAILABLE.to_owned(), ThermalPressureSampler::current)
}

/// Python's `_seconds`: `float(value)` of a JSON value, `None` for null and
/// for what Python's `float` rejects.
#[must_use]
pub fn seconds(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        Value::Number(number) => number.as_f64(),
        Value::String(text) => py_float(text),
        Value::Null | Value::Array(_) | Value::Object(_) => None,
    }
}

/// Python's `prefill_level` over a given sampler: the worst level while a
/// request's prompt was read, from its arrival (`request_started_s`, on
/// [`perf_counter`]) to its first token (`ttft_s` later); `unavailable`
/// without a sampler, either time, or with a negative `ttft_s`.
#[must_use]
pub fn prefill_level_with(
    sampler: Option<&ThermalPressureSampler>,
    request_started_s: Option<f64>,
    ttft_s: Option<f64>,
) -> String {
    let (Some(sampler), Some(since), Some(ttft)) = (sampler, request_started_s, ttft_s) else {
        return UNAVAILABLE.to_owned();
    };
    if ttft < 0.0 {
        return UNAVAILABLE.to_owned();
    }
    sampler.worst_since(Some(since), Some(since + ttft))
}

/// Python's `prefill_level` over the process sampler.
#[must_use]
pub fn prefill_level(request_started_s: Option<f64>, ttft_s: Option<f64>) -> String {
    prefill_level_with(PROCESS_SAMPLER.get(), request_started_s, ttft_s)
}

/// Python's `receipt_fields` over a given sampler: `thermal_pressure` at
/// completion, `thermal_pressure_max` since the request arrived and, when it
/// reached a first token (`ttft_s` given), `thermal_pressure_prefill_max`.
/// Without a sampler both levels are `unavailable` and there is no prefill
/// field.
#[must_use]
pub fn receipt_fields_with(
    sampler: Option<&ThermalPressureSampler>,
    request_started_s: Option<f64>,
    ttft_s: Option<f64>,
) -> Map<String, Value> {
    let mut fields = Map::new();
    let Some(found) = sampler else {
        fields.insert("thermal_pressure".to_owned(), json!(UNAVAILABLE));
        fields.insert("thermal_pressure_max".to_owned(), json!(UNAVAILABLE));
        return fields;
    };
    fields.insert("thermal_pressure".to_owned(), json!(found.current()));
    fields.insert(
        "thermal_pressure_max".to_owned(),
        json!(found.worst_since(request_started_s, None)),
    );
    if ttft_s.is_some() {
        fields.insert(
            "thermal_pressure_prefill_max".to_owned(),
            json!(prefill_level_with(sampler, request_started_s, ttft_s)),
        );
    }
    fields
}

/// Python's `receipt_fields` over the process sampler.
#[must_use]
pub fn receipt_fields(request_started_s: Option<f64>, ttft_s: Option<f64>) -> Map<String, Value> {
    receipt_fields_with(PROCESS_SAMPLER.get(), request_started_s, ttft_s)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn scripted(levels: Vec<Result<i64, String>>) -> PressureReader {
        let calls = AtomicUsize::new(0);
        Box::new(move || levels[calls.fetch_add(1, Ordering::SeqCst).min(levels.len() - 1)].clone())
    }

    fn ticking(times: Vec<f64>) -> PressureClock {
        let calls = AtomicUsize::new(0);
        Box::new(move || times[calls.fetch_add(1, Ordering::SeqCst).min(times.len() - 1)])
    }

    #[test]
    fn names_and_throttling_match_python() {
        assert_eq!(level_name(0), "nominal");
        assert_eq!(level_name(4), "sleeping");
        assert_eq!(level_name(5), "level_5");
        assert_eq!(level_name(-1), "level_-1");
        assert!(is_throttling(Some("heavy")));
        assert!(!is_throttling(Some("moderate")));
        assert!(!is_throttling(None));
    }

    #[test]
    fn changes_are_recorded_and_errors_keep_the_level() {
        let sampler = ThermalPressureSampler::with_options(
            Some(scripted(vec![
                Ok(0),
                Ok(0),
                Ok(2),
                Err("OSError: boom".to_owned()),
                Ok(1),
            ])),
            2.0,
            ticking(vec![1.0, 2.0, 3.0, 5.0, 9.0]),
            512,
        );
        assert_eq!(sampler.current(), UNAVAILABLE);
        assert_eq!(sampler.sample_once(), "nominal");
        assert_eq!(sampler.sample_once(), "nominal");
        assert_eq!(sampler.sample_once(), "heavy");
        assert_eq!(sampler.sample_once(), "heavy");
        assert_eq!(sampler.read_errors(), 1);
        assert_eq!(sampler.last_error().as_deref(), Some("OSError: boom"));
        assert_eq!(sampler.sample_once(), "moderate");
        assert_eq!(sampler.worst_since(Some(2.5), None), "heavy");
        assert_eq!(sampler.worst_since(Some(3.0), None), "heavy");
        assert_eq!(sampler.worst_since(Some(4.0), Some(4.5)), "heavy");
        assert_eq!(sampler.worst_since(Some(0.0), Some(2.0)), "nominal");
        assert_eq!(sampler.worst_since(None, None), "moderate");
    }

    #[test]
    fn history_drops_the_oldest_change() {
        let sampler = ThermalPressureSampler::with_options(
            Some(scripted(vec![Ok(3), Ok(0), Ok(1)])),
            2.0,
            ticking(vec![1.0, 2.0, 3.0]),
            2,
        );
        for _ in 0..3 {
            sampler.sample_once();
        }
        // The trapping change at t=1 fell out of the window.
        assert_eq!(sampler.worst_since(Some(0.0), None), "moderate");
    }

    #[test]
    fn receipts_and_prefill_follow_python() {
        let sampler = ThermalPressureSampler::with_options(
            Some(scripted(vec![Ok(0), Ok(2), Ok(0)])),
            2.0,
            ticking(vec![10.0, 20.0, 30.0]),
            512,
        );
        for _ in 0..3 {
            sampler.sample_once();
        }
        assert_eq!(
            prefill_level_with(Some(&sampler), Some(15.0), Some(-1.0)),
            UNAVAILABLE
        );
        assert_eq!(
            prefill_level_with(Some(&sampler), Some(15.0), Some(2.0)),
            "nominal"
        );
        assert_eq!(
            prefill_level_with(Some(&sampler), Some(15.0), Some(6.0)),
            "heavy"
        );
        assert_eq!(prefill_level_with(None, Some(15.0), Some(6.0)), UNAVAILABLE);
        let fields = receipt_fields_with(Some(&sampler), Some(15.0), None);
        assert_eq!(
            Value::Object(fields),
            json!({"thermal_pressure": "nominal", "thermal_pressure_max": "heavy"})
        );
        let fields = receipt_fields_with(None, Some(15.0), Some(1.0));
        assert_eq!(
            Value::Object(fields),
            json!({"thermal_pressure": "unavailable", "thermal_pressure_max": "unavailable"})
        );
    }

    #[test]
    fn the_thread_samples_and_stops() {
        let sampler = ThermalPressureSampler::with_options(
            Some(scripted(vec![Ok(1)])),
            0.01,
            Box::new(perf_counter),
            512,
        );
        assert!(sampler.start());
        assert!(sampler.start(), "a running thread is kept");
        let deadline = Instant::now() + Duration::from_secs(5);
        while sampler.current() == UNAVAILABLE && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(sampler.current(), "moderate");
        sampler.stop(1.0);
        assert!(!ThermalPressureSampler::new(None).start());
        let payload = sampler.health_payload();
        assert_eq!(payload["level"], json!("moderate"));
        assert_eq!(payload["read_errors"], json!(0));
        let keys: Vec<&String> = payload.as_object().expect("object").keys().collect();
        assert_eq!(
            keys,
            [
                "level",
                "available",
                "sampled_age_s",
                "interval_s",
                "read_errors",
                "last_error"
            ]
        );
    }

    #[test]
    fn the_live_notify_reader_reads_a_known_level() {
        let Some(reader) = notify_thermal_pressure_reader() else {
            eprintln!("skip: no notify(3) thermal pressure source");
            return;
        };
        let level = reader().expect("notify_get_state");
        assert!((0..=4).contains(&level), "level {level}");
    }
}
