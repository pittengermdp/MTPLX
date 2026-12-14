//! Python's `SmartFanController` (`mtplx/thermal.py`): request-scoped,
//! temperature-stepped fan boosts for Smart mode.
//!
//! Each generation request holds a lease (`begin_request` / `end_request`).
//! While any lease is held a worker thread reads the `SoC` temperature every
//! two seconds and steps the fans: Apple's quiet automatic curve while the
//! turn stays cool, two intermediate rpm levels, then Max, with 5 °C of
//! downward hysteresis and different thresholds on desktop Macs. Without a
//! temperature sensor it ramps to Max once a turn outlasts the sensorless
//! delay. When the last lease ends it waits `restore_delay_s`, holds ramped
//! fans while the die is still above the heat-soak release temperature (up
//! to the hold cap), then restores the automatic curve and verifies it,
//! retrying with backoff until it is verified.
//!
//! The contracts Python's docstring names hold here too:
//! - `detach` drains in-flight hardware writes and fences stale worker steps
//!   through the detach epoch, so Smart never overwrites a switch to Max.
//! - The max lifecycle (marker, sidecar, exit cleanup) is installed before
//!   any manual fan write; leaked leases are dropped when the activity probe
//!   reports the engine idle for the stale-lease window.
//! - Heat-soak release holds ramped fans until the die cools below
//!   `MTPLX_SMART_FAN_SOAK_RELEASE_C` or the hold cap expires.
//!
//! The log callback is called while the controller's lock is held, so it
//! must not call back into the controller.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::audit::{FencePredicate, int_f64, round_i64, with_hw_fence};
use crate::control::{
    FAN_RAMP_TARGET_FRACTION, Profile, fan_max_capacity, ok_fans, summary_indicates_actual_ramp,
    summary_indicates_max,
};
use crate::lifecycle::MaxLifecycle;
use crate::marker::unix_now;
use crate::probe::run_probe;
use crate::rpm::{FAN_RPM_VERIFY_POLL, FAN_RPM_VERIFY_TIMEOUT, RpmOptions};
use crate::status::int_or_none;
use crate::verified::RestoreOptions;
use crate::{Thermal, py_str, py_truthy};

/// How long Max may take to show in the actual fan rpm.
const ACTUAL_RAMP_TIMEOUT_S: f64 = 30.0;
/// How often the actual rpm is read meanwhile.
const ACTUAL_RAMP_POLL_INTERVAL_S: f64 = 1.0;
/// How long `end_request(wait_for_restore)` and `restore_now` wait.
const WAIT_FOR_RESTORE_TIMEOUT_S: f64 = 30.0;
/// How long `detach` waits for an in-flight hardware write by default.
pub const DETACH_DRAIN_TIMEOUT: Duration = Duration::from_secs(20);
/// How often the activity probe is asked while leases are held.
const ACTIVITY_POLL_INTERVAL_S: f64 = 5.0;
/// How often the temperature is read while leases are held.
const ACTIVE_TEMP_POLL_S: f64 = 2.0;
/// How far below a step's threshold the temperature must fall to leave it.
const STEP_HYSTERESIS_C: f64 = 5.0;
/// `(threshold °C, fraction of the rpm range)` for levels 1 to 3 on laptops.
const LAPTOP_STEPS: [(f64, f64); 3] = [(70.0, 0.55), (82.0, 0.80), (90.0, 1.0)];
/// The same on desktop Macs.
const DESKTOP_STEPS: [(f64, f64); 3] = [(75.0, 0.45), (85.0, 0.70), (92.0, 1.0)];
/// Waits before retrying a failed intermediate step.
const STEP_RETRY_BACKOFF_S: [f64; 4] = [5.0, 15.0, 30.0, 60.0];
/// Waits before retrying a failed restore.
const RESTORE_RETRY_BACKOFF_S: [f64; 4] = [5.0, 15.0, 30.0, 60.0];
/// How often the die temperature is read during a heat-soak hold.
const SOAK_PROBE_INTERVAL_S: f64 = 5.0;

/// Model identifiers of desktop Macs (Python's `_DESKTOP_MAC_MODELS`).
const DESKTOP_MAC_MODELS: [&str; 15] = [
    "Mac13,1", "Mac13,2", "Mac14,3", "Mac14,8", "Mac14,12", "Mac14,13", "Mac14,14", "Mac15,4",
    "Mac15,5", "Mac15,14", "Mac16,2", "Mac16,3", "Mac16,9", "Mac16,10", "Mac16,11",
];
/// Model identifier prefixes of desktop Macs.
const DESKTOP_MAC_MODEL_PREFIXES: [&str; 4] = ["MacStudio", "MacPro", "Macmini", "iMac"];
/// Model identifiers of laptops (Python's `_LAPTOP_MAC_MODELS`).
const LAPTOP_MAC_MODELS: [&str; 26] = [
    "Mac14,2", "Mac14,5", "Mac14,6", "Mac14,7", "Mac14,9", "Mac14,10", "Mac14,15", "Mac15,3",
    "Mac15,6", "Mac15,7", "Mac15,8", "Mac15,9", "Mac15,10", "Mac15,11", "Mac15,12", "Mac15,13",
    "Mac16,1", "Mac16,5", "Mac16,6", "Mac16,7", "Mac16,8", "Mac16,12", "Mac16,13", "Mac17,2",
    "Mac17,6", "Mac17,7",
];
/// Model identifier prefixes of laptops.
const LAPTOP_MAC_MODEL_PREFIXES: [&str; 1] = ["MacBook"];

/// The controller's log callback.
pub type SmartLog = Arc<dyn Fn(&str) + Send + Sync>;

/// Whether the engine is busy: `false` means idle, so held leases may be
/// stale.
pub type ActivityProbe = Arc<dyn Fn() -> bool + Send + Sync>;

/// How a controller is built (Python's constructor arguments).
#[derive(Clone)]
pub struct SmartFanOptions {
    /// Where the controller's status lines go.
    pub log: Option<SmartLog>,
    /// How long after the last lease ends the fans are restored (clamped
    /// at 0).
    pub restore_delay_s: f64,
    /// The engine activity probe; with none, leaked leases are never dropped.
    pub activity_probe: Option<ActivityProbe>,
    /// The sensorless delay; `None` reads the configuration.
    pub sensorless_delay_s: Option<f64>,
    /// Whether this is a desktop Mac; `None` asks the machine.
    pub desktop: Option<bool>,
}

impl Default for SmartFanOptions {
    fn default() -> Self {
        Self {
            log: None,
            restore_delay_s: 2.0,
            activity_probe: None,
            sensorless_delay_s: None,
            desktop: None,
        }
    }
}

/// Seconds on a monotonic clock shared by every controller (Python's
/// `time.monotonic`).
fn mono() -> f64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Python's `value or default` for an optional float: `None` and `0.0` give
/// `default`.
fn or_f(value: Option<f64>, default: f64) -> f64 {
    match value {
        Some(found) if found != 0.0 => found,
        _ => default,
    }
}

/// `value[key]`, or `null`.
fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or(&Value::Null)
}

/// `value[key]` by Python truthiness.
fn truthy(value: &Value, key: &str) -> bool {
    py_truthy(field(value, key))
}

/// Python's `str(res.get("message") or res.get("error") or default)`.
fn message_or(result: &Value, default: &str) -> String {
    for key in ["message", "error"] {
        let found = field(result, key);
        if py_truthy(found) {
            return py_str(found);
        }
    }
    default.to_owned()
}

/// A temperature reading's `celsius`, when the reading is ok and has one.
fn reading_celsius(reading: &Value) -> Option<f64> {
    if truthy(reading, "ok") {
        field(reading, "celsius").as_f64()
    } else {
        None
    }
}

/// A backoff table's entry for the `count`th failure.
fn backoff(table: &[f64; 4], count: u64) -> f64 {
    let index = usize::try_from(count.saturating_sub(1)).map_or(3, |index| index.min(3));
    table[index]
}

/// What the worker does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Action {
    StepActive,
    ProbeActual,
    ProbeActivity,
    ProbeSoak,
    Restore,
}

/// What the heat-soak policy decides once the restore delay has passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Soak {
    Restore,
    Probe,
    Hold,
}

/// Everything behind the controller's lock.
#[derive(Default)]
struct State {
    active_requests: BTreeSet<String>,
    cleanup: Option<Arc<MaxLifecycle>>,
    generation: u64,
    detach_epoch: u64,
    hw_op_depth: u32,
    hw_op_thread: Option<ThreadId>,
    hw_dirty: bool,
    intermediate_unsupported: bool,
    requested_level: u8,
    current_level: u8,
    current_target_rpm: Option<i64>,
    active_started_at: Option<f64>,
    next_temp_probe_at: Option<f64>,
    last_active_temp_c: Option<f64>,
    last_active_sensor: Value,
    step_evaluated_generation: u64,
    step_failed_generation: Option<u64>,
    step_failed_level: Option<u8>,
    step_failure_count: u64,
    step_retry_at: Option<f64>,
    ramp: RampState,
    ramp_requested_at: Option<f64>,
    ramp_latency_s: Option<f64>,
    actual_ramp_latency_s: Option<f64>,
    ramp_attempts: u64,
    ramp_failed_generation: Option<u64>,
    actual_poll_deadline: Option<f64>,
    next_actual_probe_at: Option<f64>,
    idle_since: Option<f64>,
    last_transition_at: Option<f64>,
    last_result: Value,
    last_error: Option<String>,
    restore: RestoreState,
    engine_idle_since: Option<f64>,
    next_activity_probe_at: Option<f64>,
    stale_leases_reconciled: u64,
    soak: SoakState,
    worker: Option<JoinHandle<()>>,
    shutdown: bool,
    detaching_waiters: u32,
}

/// One temperature reading and the level it asks for (Python's
/// `temp_c`, `sensor` and `desired` locals in `_do_step_active`).
struct LevelReading {
    temp_c: f64,
    sensor: Value,
    desired: u8,
}

/// The max ramp: commanded, then verified by its target, then by the fans'
/// actual speed (Python's `_commanded_max`, `_target_verified`,
/// `_actual_ramp_verified`).
#[derive(Default)]
struct RampState {
    commanded_max: bool,
    target_verified: bool,
    actual_ramp_verified: bool,
}

/// The restore to auto that has not verified yet, and its retries (Python's
/// `_restore_unverified`, `_restore_retry_at`, `_restore_failures`).
#[derive(Default)]
struct RestoreState {
    unverified: bool,
    retry_at: Option<f64>,
    failures: u64,
}

/// The post-run soak hold (Python's `_soak_*` fields).
#[derive(Default)]
struct SoakState {
    bypass: bool,
    probe_failed: bool,
    holding: bool,
    holds: u64,
    last_temp_c: Option<f64>,
    last_sensor: Value,
    next_probe_at: Option<f64>,
    release_reason: Option<&'static str>,
}

impl State {
    fn enter_hw_op(&mut self) {
        if self.hw_op_depth == 0 {
            self.hw_op_thread = Some(thread::current().id());
        }
        self.hw_op_depth += 1;
    }

    fn exit_hw_op(&mut self) {
        self.hw_op_depth = self.hw_op_depth.saturating_sub(1);
        if self.hw_op_depth == 0 {
            self.hw_op_thread = None;
        }
    }

    fn clear_step_failure(&mut self) {
        self.step_failed_generation = None;
        self.step_failed_level = None;
        self.step_failure_count = 0;
        self.step_retry_at = None;
    }

    fn is_stale(&self, generation: u64) -> bool {
        self.generation != generation || self.shutdown || self.active_requests.is_empty()
    }

    fn is_detached(&self, epoch: u64) -> bool {
        self.detach_epoch != epoch || self.shutdown
    }

    fn stale_or_detached(&self, generation: u64, epoch: u64) -> bool {
        self.is_stale(generation) || self.is_detached(epoch)
    }

    fn mark_evaluated(&mut self, generation: u64, next_probe_at: f64) {
        self.step_evaluated_generation = self.step_evaluated_generation.max(generation);
        self.next_temp_probe_at = Some(next_probe_at);
    }

    /// Record the temperature a step was decided on.
    fn note_reading(&mut self, temp_c: f64, sensor: Value, desired: u8) {
        self.last_active_temp_c = Some(temp_c);
        self.last_active_sensor = sensor;
        self.requested_level = desired;
    }

    /// Count a failed step to `target` and schedule its retry.
    fn record_step_failure(&mut self, target: u8, generation: u64, now: f64) {
        if self.step_failed_level != Some(target) {
            self.step_failure_count = 0;
        }
        self.step_failed_level = Some(target);
        self.step_failed_generation = Some(generation);
        self.step_failure_count += 1;
        self.step_retry_at = Some(now + backoff(&STEP_RETRY_BACKOFF_S, self.step_failure_count));
    }

    fn holds_hardware(&self) -> bool {
        self.ramp.commanded_max || self.current_level > 0 || self.cleanup.is_some() || self.hw_dirty
    }
}

/// The controller's shared core: the worker thread holds one reference.
struct Inner {
    thermal: Arc<Thermal>,
    log: Option<SmartLog>,
    restore_delay_s: f64,
    activity_probe: Option<ActivityProbe>,
    sensorless_delay_s: f64,
    desktop_mac: bool,
    stale_lease_idle_s: f64,
    soak_release_temp_c: f64,
    soak_hold_cap_s: f64,
    state: Mutex<State>,
    cond: Condvar,
}

/// Ends a hardware operation when dropped (Python's `finally` blocks around
/// `_enter_hw_op_locked`).
struct HwOp<'a>(&'a Inner);

impl Drop for HwOp<'_> {
    fn drop(&mut self) {
        self.0.lock().exit_hw_op();
        self.0.cond.notify_all();
    }
}

/// Python's `SmartFanController`. Dropping it stops the worker without
/// waiting for it; `shutdown` waits.
pub struct SmartFanController {
    inner: Arc<Inner>,
}

impl SmartFanController {
    /// A controller over `thermal`, idle until the first lease.
    #[must_use]
    pub fn new(thermal: Arc<Thermal>, options: SmartFanOptions) -> Self {
        let config = thermal.config();
        let sensorless_delay_s = options
            .sensorless_delay_s
            .unwrap_or(config.smart_sensorless_delay_s)
            .max(0.0);
        let stale_lease_idle_s = config.smart_stale_lease_s;
        let soak_release_temp_c = config.smart_soak_release_c;
        let soak_hold_cap_s = config.smart_soak_hold_cap_s;
        let desktop_mac = options.desktop.unwrap_or_else(|| thermal.is_desktop_mac());
        Self {
            inner: Arc::new(Inner {
                thermal,
                log: options.log,
                restore_delay_s: options.restore_delay_s.max(0.0),
                activity_probe: options.activity_probe,
                sensorless_delay_s,
                desktop_mac,
                stale_lease_idle_s,
                soak_release_temp_c,
                soak_hold_cap_s,
                state: Mutex::new(State::default()),
                cond: Condvar::new(),
            }),
        }
    }

    /// Python's `begin_request`: take a lease for `request_id` (empty means
    /// `request`) and wake the worker. A lease already held changes nothing.
    #[must_use]
    pub fn begin_request(&self, request_id: &str) -> Value {
        self.inner.begin_request(request_id)
    }

    /// Python's `end_request`: drop the lease. With `wait_for_restore` the
    /// restore delay and the heat-soak hold are skipped and the call waits
    /// (up to 30 s) until the fans are restored.
    #[must_use]
    pub fn end_request(&self, request_id: &str, wait_for_restore: bool) -> Value {
        self.inner.end_request(request_id, wait_for_restore)
    }

    /// Python's `restore_now`: drop every lease and restore at once,
    /// waiting (up to 30 s) when `wait` is set.
    #[must_use]
    pub fn restore_now(&self, wait: bool) -> Value {
        self.inner.restore_now(wait)
    }

    /// Python's `detach()`: [`Self::detach_within`] the default 20 s.
    #[must_use]
    pub fn detach(&self) -> bool {
        self.inner.detach(DETACH_DRAIN_TIMEOUT)
    }

    /// Python's `detach(timeout_s)`: drop every lease and all pending fan
    /// work without sending any hardware command, waiting up to `drain` for
    /// an in-flight write on another thread. `true` only when no write is
    /// still in flight; otherwise the controller keeps its cleanup armed and
    /// restores the fans once that write ends.
    #[must_use]
    pub fn detach_within(&self, drain: Duration) -> bool {
        self.inner.detach(drain)
    }

    /// Python's `wait_for_ramp`: wait until the fans are boosted (`true`) or
    /// this generation's boost failed (`false`).
    #[must_use]
    pub fn wait_for_ramp(&self, timeout: Duration) -> bool {
        self.inner.wait_for_ramp(timeout)
    }

    /// Python's `wait_for_step`: wait until the current generation's
    /// temperature step was evaluated, and return the current level.
    #[must_use]
    pub fn wait_for_step(&self, timeout: Duration) -> u8 {
        self.inner.wait_for_step(timeout)
    }

    /// Python's `status()`, in its key order.
    #[must_use]
    pub fn status(&self) -> Value {
        self.inner.status_of(&self.inner.lock())
    }

    /// The level (0 to 3) `temp_c` asks for from `current_level`.
    #[must_use]
    pub fn desired_level_for_temp(&self, temp_c: f64, current_level: u8) -> u8 {
        self.inner.desired_level_for_temp(temp_c, current_level)
    }

    /// The rpm of intermediate `level`, from the fans' reported range.
    #[must_use]
    pub fn target_rpm_for_level(&self, level: u8) -> i64 {
        self.inner.target_rpm_for_level(level)
    }

    /// Stop the worker and wait for it to end. Pending hardware work is
    /// fenced off; the fans are left as they are (the max lifecycle's exit
    /// cleanup restores them).
    pub fn shutdown(&self) {
        let worker = {
            let mut state = self.inner.lock();
            state.shutdown = true;
            self.inner.cond.notify_all();
            state.worker.take()
        };
        if let Some(worker) = worker
            && worker.thread().id() != thread::current().id()
        {
            let _ = worker.join();
        }
    }
}

impl Drop for SmartFanController {
    fn drop(&mut self) {
        self.inner.lock().shutdown = true;
        self.inner.cond.notify_all();
    }
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Wait on the condition for up to `timeout` seconds (`None`: until
    /// notified).
    fn wait<'a>(
        &self,
        guard: MutexGuard<'a, State>,
        timeout: Option<f64>,
    ) -> MutexGuard<'a, State> {
        match timeout {
            None => self
                .cond
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner),
            Some(seconds) => {
                let seconds = if seconds.is_nan() {
                    0.0
                } else {
                    seconds.clamp(0.0, 86_400.0)
                };
                self.cond
                    .wait_timeout(guard, Duration::from_secs_f64(seconds))
                    .map_or_else(|poison| poison.into_inner().0, |(guard, _)| guard)
            }
        }
    }

    fn emit(&self, line: &str) {
        if let Some(log) = &self.log {
            let _ = catch_unwind(AssertUnwindSafe(|| log(line)));
        }
    }

    fn is_detached(&self, epoch: u64) -> bool {
        self.lock().is_detached(epoch)
    }

    fn stale_or_detached(&self, generation: u64, epoch: u64) -> bool {
        self.lock().stale_or_detached(generation, epoch)
    }

    /// The hardware fence for work started under detach epoch `epoch`.
    fn fence(self: &Arc<Self>, epoch: u64) -> FencePredicate {
        let inner = Arc::clone(self);
        Arc::new(move || inner.is_detached(epoch))
    }

    fn steps(&self) -> &'static [(f64, f64); 3] {
        if self.desktop_mac {
            &DESKTOP_STEPS
        } else {
            &LAPTOP_STEPS
        }
    }

    fn desired_level_for_temp(&self, temp_c: f64, current_level: u8) -> u8 {
        let steps = self.steps();
        for level in [3_u8, 2, 1] {
            let threshold = steps[usize::from(level - 1)].0;
            if temp_c >= threshold
                || (current_level >= level && temp_c > threshold - STEP_HYSTERESIS_C)
            {
                return level;
            }
        }
        0
    }

    fn target_rpm_for_level(&self, level: u8) -> i64 {
        let fraction = self.steps()[usize::from(level.saturating_sub(1).min(2))].1;
        let summary = self.thermal.fan_summary();
        let fans = ok_fans(&summary).unwrap_or_default();
        let mut lows: Vec<i64> = Vec::new();
        let mut highs: Vec<i64> = Vec::new();
        for fan in &fans {
            let raw = fan.get("raw").filter(|raw| raw.is_object());
            let low = raw.and_then(|raw| int_or_none(field(raw, "min_rpm")));
            let high = fan_max_capacity(fan);
            lows.push(low.filter(|low| *low > 0).unwrap_or(1100));
            highs.push(high.filter(|high| *high > 0).unwrap_or(4000));
        }
        let mean = |values: &[i64], default: f64| {
            if values.is_empty() {
                default
            } else {
                int_f64(values.iter().sum()) / int_f64(i64::try_from(values.len()).unwrap_or(1))
            }
        };
        let low_rpm = mean(&lows, 1100.0);
        let high_rpm = mean(&highs, 4000.0);
        round_i64(low_rpm + fraction * (high_rpm - low_rpm).max(500.0)).max(1000)
    }

    fn status_of(&self, state: &State) -> Value {
        let boost_active =
            (state.ramp.commanded_max || state.current_level > 0) && state.ramp.target_verified;
        json!({
            "active": boost_active,
            "active_count": state.active_requests.len(),
            "active_requests": state.active_requests.iter().collect::<Vec<_>>(),
            "requested_level": state.requested_level,
            "current_level": state.current_level,
            "current_target_rpm": state.current_target_rpm,
            "profile_kind": if self.desktop_mac { "desktop" } else { "laptop" },
            "active_temp_c": state.last_active_temp_c,
            "commanded_max": state.ramp.commanded_max,
            "target_verified": state.ramp.target_verified,
            "actual_ramp_verified": state.ramp.actual_ramp_verified,
            "ramp_latency_s": state.ramp_latency_s,
            "actual_ramp_latency_s": state.actual_ramp_latency_s,
            "ramp_attempts": state.ramp_attempts,
            "last_transition_at": state.last_transition_at,
            "last_error": state.last_error,
            "last_result": state.last_result,
            "restore_verified": !state.restore.unverified,
            "restore_failures": state.restore.failures,
            "stale_leases_reconciled": state.stale_leases_reconciled,
            "soak_release_temp_c": self.soak_release_temp_c,
            "soak_hold_cap_s": self.soak_hold_cap_s,
            "soak_holding": state.soak.holding,
            "soak_holds": state.soak.holds,
            "soak_last_temp_c": state.soak.last_temp_c,
            "soak_last_sensor": state.soak.last_sensor,
            "soak_release_reason": state.soak.release_reason,
        })
    }

    /// Start the worker unless one is running.
    fn ensure_worker(self: &Arc<Self>, state: &mut State) {
        if state
            .worker
            .as_ref()
            .is_some_and(|worker| !worker.is_finished())
        {
            return;
        }
        let inner = Arc::clone(self);
        state.worker = thread::Builder::new()
            .name("mtplx-smart-fan-worker".to_owned())
            .spawn(move || inner.worker_loop())
            .ok();
    }

    // -- the lease API ---------------------------------------------------

    fn begin_request(self: &Arc<Self>, request_id: &str) -> Value {
        let key = if request_id.is_empty() {
            "request"
        } else {
            request_id
        };
        let mut state = self.lock();
        if state.active_requests.contains(key) {
            return self.status_of(&state);
        }
        let was_idle = state.active_requests.is_empty();
        state.active_requests.insert(key.to_owned());
        state.generation += 1;
        state.idle_since = None;
        state.engine_idle_since = None;
        let now = mono();
        if was_idle {
            state.active_started_at = Some(now);
            state.requested_level = 0;
            state.clear_step_failure();
        }
        state.next_temp_probe_at = Some(0.0);
        state.soak.bypass = false;
        state.soak.probe_failed = false;
        state.soak.holding = false;
        state.soak.last_temp_c = None;
        state.soak.last_sensor = Value::Null;
        state.soak.next_probe_at = None;
        state.soak.release_reason = None;
        if !state.ramp.commanded_max && state.ramp_requested_at.is_none() {
            state.ramp_requested_at = Some(now);
        }
        self.ensure_worker(&mut state);
        self.cond.notify_all();
        self.status_of(&state)
    }

    fn end_request(self: &Arc<Self>, request_id: &str, wait_for_restore: bool) -> Value {
        let key = if request_id.is_empty() {
            "request"
        } else {
            request_id
        };
        {
            let mut state = self.lock();
            state.active_requests.remove(key);
            state.generation += 1;
            let became_idle = state.active_requests.is_empty();
            if became_idle {
                let mut idle_since = mono();
                if wait_for_restore {
                    idle_since -= self.restore_delay_s;
                    state.soak.bypass = true;
                }
                state.idle_since = Some(idle_since);
            }
            self.ensure_worker(&mut state);
            self.cond.notify_all();
            if !became_idle || (!state.holds_hardware() && state.hw_op_depth == 0) {
                return self.status_of(&state);
            }
        }
        if wait_for_restore {
            self.wait_until_restored();
        }
        self.status_of(&self.lock())
    }

    fn restore_now(self: &Arc<Self>, wait: bool) -> Value {
        {
            let mut state = self.lock();
            state.active_requests.clear();
            state.generation += 1;
            state.idle_since = Some(mono() - self.restore_delay_s);
            state.soak.bypass = true;
            self.ensure_worker(&mut state);
            self.cond.notify_all();
        }
        if wait {
            self.wait_until_restored();
        }
        self.status_of(&self.lock())
    }

    fn detach(self: &Arc<Self>, drain: Duration) -> bool {
        let drain_s = drain.as_secs_f64();
        let mut state = self.lock();
        state.active_requests.clear();
        state.generation += 1;
        state.detach_epoch += 1;
        state.requested_level = 0;
        state.current_level = 0;
        state.current_target_rpm = None;
        state.active_started_at = None;
        state.next_temp_probe_at = None;
        state.ramp.commanded_max = false;
        state.ramp.target_verified = false;
        state.ramp.actual_ramp_verified = false;
        state.clear_step_failure();
        state.ramp_requested_at = None;
        state.actual_poll_deadline = None;
        state.next_actual_probe_at = None;
        state.idle_since = None;
        state.restore.unverified = false;
        state.restore.retry_at = None;
        state.restore.failures = 0;
        state.engine_idle_since = None;
        state.soak.bypass = false;
        state.soak.probe_failed = false;
        state.soak.holding = false;
        state.soak.last_temp_c = None;
        state.soak.last_sensor = Value::Null;
        state.soak.next_probe_at = None;
        state.soak.release_reason = None;
        // The cleanup and the dirty flag stay until the drain completes; the
        // worker pauses meanwhile so a finishing write is not followed by a
        // restore before the drain sees the depth reach zero.
        state.detaching_waiters += 1;
        self.cond.notify_all();
        if drain_s > 0.0 {
            let deadline = mono() + drain_s;
            let me = thread::current().id();
            while state.hw_op_depth > 0 && state.hw_op_thread != Some(me) {
                let remaining = deadline - mono();
                if remaining <= 0.0 {
                    break;
                }
                state = self.wait(state, Some(remaining));
            }
        }
        state.detaching_waiters = state.detaching_waiters.saturating_sub(1);
        if state.hw_op_depth == 0 {
            state.hw_dirty = false;
            state.cleanup = None;
            self.cond.notify_all();
            return true;
        }
        // A write is still in flight: keep the cleanup armed so the verified
        // restore runs once it ends instead of stranding the fans.
        state.hw_dirty = true;
        self.ensure_worker(&mut state);
        self.cond.notify_all();
        false
    }

    fn wait_for_ramp(&self, timeout: Duration) -> bool {
        let deadline = mono() + timeout.as_secs_f64();
        let mut state = self.lock();
        loop {
            if state.ramp.commanded_max || state.current_level > 0 {
                return true;
            }
            if state.ramp_failed_generation == Some(state.generation)
                || state.step_failed_generation == Some(state.generation)
            {
                return false;
            }
            let remaining = deadline - mono();
            if remaining <= 0.0 {
                return state.ramp.commanded_max || state.current_level > 0;
            }
            state = self.wait(state, Some(remaining));
        }
    }

    fn wait_for_step(&self, timeout: Duration) -> u8 {
        let deadline = mono() + timeout.as_secs_f64();
        let mut state = self.lock();
        let target = state.generation;
        while state.step_evaluated_generation < target {
            let remaining = deadline - mono();
            if remaining <= 0.0 {
                return state.current_level;
            }
            state = self.wait(state, Some(remaining));
        }
        state.current_level
    }

    fn wait_until_restored(&self) {
        let deadline = mono() + WAIT_FOR_RESTORE_TIMEOUT_S;
        let mut state = self.lock();
        while (state.holds_hardware() || state.hw_op_depth > 0)
            && state.active_requests.is_empty()
            && !state.shutdown
        {
            let remaining = deadline - mono();
            if remaining <= 0.0 {
                return;
            }
            state = self.wait(state, Some(remaining));
        }
    }

    // -- the worker --------------------------------------------------------

    fn reconciler_enabled(&self) -> bool {
        self.activity_probe.is_some() && self.stale_lease_idle_s > 0.0
    }

    /// Wait, but no longer than until the next activity probe is due while
    /// leases are held.
    fn wait_capped<'a>(
        &self,
        state: MutexGuard<'a, State>,
        timeout: Option<f64>,
        now: f64,
    ) -> MutexGuard<'a, State> {
        let mut timeout = timeout;
        if !state.active_requests.is_empty() && self.reconciler_enabled() {
            let probe_in = (or_f(state.next_activity_probe_at, now) - now).max(0.05);
            timeout = Some(timeout.map_or(probe_in, |timeout| timeout.min(probe_in)));
        }
        self.wait(state, timeout)
    }

    fn soak_decision(&self, state: &mut State, now: f64) -> Soak {
        if !state.ramp.commanded_max && state.current_level == 0 {
            return Soak::Restore;
        }
        if state.soak.bypass
            || state.soak.probe_failed
            || self.soak_release_temp_c <= 0.0
            || self.soak_hold_cap_s <= 0.0
        {
            return Soak::Restore;
        }
        if state
            .idle_since
            .is_some_and(|idle| now >= idle + self.soak_hold_cap_s)
        {
            state.soak.release_reason = Some("hold_cap");
            return Soak::Restore;
        }
        if state
            .soak
            .last_temp_c
            .is_some_and(|temp| temp <= self.soak_release_temp_c)
        {
            state.soak.release_reason = Some("cooled");
            return Soak::Restore;
        }
        if now >= or_f(state.soak.next_probe_at, 0.0) {
            return Soak::Probe;
        }
        Soak::Hold
    }

    /// The next action and the detach epoch it runs under, or `None` at
    /// shutdown.
    fn next_action(&self) -> Option<(Action, u64)> {
        let mut state = self.lock();
        loop {
            if state.shutdown {
                return None;
            }
            if state.detaching_waiters > 0 {
                state = self.wait(state, None);
                continue;
            }
            let now = mono();
            let epoch = state.detach_epoch;
            if !state.active_requests.is_empty() {
                if self.reconciler_enabled() && now >= or_f(state.next_activity_probe_at, 0.0) {
                    return Some((Action::ProbeActivity, epoch));
                }
                if state.ramp_failed_generation == Some(state.generation) {
                    state = self.wait_capped(state, None, now);
                    continue;
                }
                let next_temp = or_f(state.next_temp_probe_at, 0.0);
                if now >= next_temp {
                    return Some((Action::StepActive, epoch));
                }
                let probing = state.ramp.commanded_max
                    && !state.ramp.actual_ramp_verified
                    && state.actual_poll_deadline.is_some();
                if probing && now >= or_f(state.next_actual_probe_at, 0.0) {
                    return Some((Action::ProbeActual, epoch));
                }
                let mut timeout = (next_temp - now).max(0.01);
                if probing {
                    timeout = timeout.min((or_f(state.next_actual_probe_at, now) - now).max(0.05));
                }
                state = self.wait_capped(state, Some(timeout), now);
            } else if state.holds_hardware() {
                let idle_since = *state.idle_since.get_or_insert(now);
                let remaining = idle_since + self.restore_delay_s - now;
                if remaining > 0.0 {
                    state = self.wait(state, Some(remaining));
                    continue;
                }
                match self.soak_decision(&mut state, now) {
                    Soak::Probe => return Some((Action::ProbeSoak, epoch)),
                    Soak::Restore => return Some((Action::Restore, epoch)),
                    Soak::Hold => {
                        let hold_until = or_f(state.soak.next_probe_at, now)
                            .min(idle_since + self.soak_hold_cap_s);
                        state = self.wait(state, Some((hold_until - now).max(0.05)));
                    }
                }
            } else if state.restore.unverified {
                let retry_in = or_f(state.restore.retry_at, now) - now;
                if retry_in <= 0.0 {
                    return Some((Action::Restore, epoch));
                }
                state = self.wait(state, Some(retry_in.max(0.05)));
            } else {
                state = self.wait_capped(state, None, now);
            }
        }
    }

    fn worker_loop(self: Arc<Self>) {
        while let Some((action, epoch)) = self.next_action() {
            match action {
                Action::StepActive => self.do_step_active(epoch),
                Action::ProbeActual => self.do_probe_actual(epoch),
                Action::ProbeActivity => self.do_probe_activity(epoch),
                Action::ProbeSoak => self.do_probe_soak(epoch),
                Action::Restore => self.do_restore(epoch),
            }
        }
    }

    /// Python's `_ensure_lifecycle_hooks`: recover a stale max marker, then
    /// install the max lifecycle (marker, sidecar, exit cleanup) once.
    /// `false` when the controller was detached meanwhile.
    fn ensure_lifecycle_hooks(&self, epoch: u64) -> bool {
        {
            let state = self.lock();
            if state.is_detached(epoch) {
                return false;
            }
            if state.cleanup.is_some() {
                return true;
            }
        }
        let _ = self.thermal.check_and_recover_stale_max();
        {
            let state = self.lock();
            if state.is_detached(epoch) {
                return false;
            }
            if state.cleanup.is_some() {
                return true;
            }
        }
        let hooks = MaxLifecycle::install(&self.thermal);
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return false;
        }
        if state.cleanup.is_none() {
            state.cleanup = Some(hooks);
        }
        true
    }

    /// Start a hardware operation unless generation `generation` is stale
    /// or the controller was detached from `epoch`.
    fn begin_hw_op(&self, generation: u64, epoch: u64) -> Option<HwOp<'_>> {
        let mut state = self.lock();
        if state.stale_or_detached(generation, epoch) {
            return None;
        }
        state.enter_hw_op();
        Some(HwOp(self))
    }

    /// Record a finished evaluation and schedule the next temperature read,
    /// unless the generation went stale meanwhile.
    fn finish_step(&self, generation: u64, epoch: u64) {
        let mut state = self.lock();
        if state.stale_or_detached(generation, epoch) {
            return;
        }
        state.mark_evaluated(generation, mono() + ACTIVE_TEMP_POLL_S);
        self.cond.notify_all();
    }

    fn do_step_active(self: &Arc<Self>, epoch: u64) {
        let (generation, current_level, intermediate_unsupported, active_started_at) = {
            let mut state = self.lock();
            let generation = state.generation;
            if state.stale_or_detached(generation, epoch) {
                return;
            }
            let started = or_f(state.active_started_at, mono());
            state.active_started_at = Some(started);
            (
                generation,
                state.current_level,
                state.intermediate_unsupported,
                started,
            )
        };
        let reading = self.thermal.soc_temperature_c();
        let now = mono();
        if self.stale_or_detached(generation, epoch) {
            return;
        }
        let Some(temp_c) = reading_celsius(&reading) else {
            self.step_sensorless(generation, epoch, current_level, active_started_at, now);
            return;
        };
        let sensor = field(&reading, "sensor").clone();
        let desired = self.desired_level_for_temp(temp_c, current_level);
        let target = if desired > 0 && intermediate_unsupported {
            3
        } else {
            desired
        };
        if target == current_level {
            let mut state = self.lock();
            if state.stale_or_detached(generation, epoch) {
                return;
            }
            state.note_reading(temp_c, sensor, desired);
            if desired == 0 {
                state.clear_step_failure();
            }
            state.mark_evaluated(generation, now + ACTIVE_TEMP_POLL_S);
            self.cond.notify_all();
            return;
        }
        if target == 3 {
            {
                let mut state = self.lock();
                if state.stale_or_detached(generation, epoch) {
                    return;
                }
                state.note_reading(temp_c, sensor, desired);
                state.clear_step_failure();
            }
            self.do_ramp(generation, epoch);
            self.finish_step(generation, epoch);
            return;
        }
        if target > 0 {
            let reading = LevelReading {
                temp_c,
                sensor,
                desired,
            };
            self.step_intermediate(generation, epoch, target, reading, now);
            return;
        }
        self.step_down(generation, epoch, desired, temp_c, sensor);
    }

    /// No temperature: stay quiet on short turns, ramp once the turn has
    /// lasted the sensorless delay.
    fn step_sensorless(
        self: &Arc<Self>,
        generation: u64,
        epoch: u64,
        current_level: u8,
        active_started_at: f64,
        now: f64,
    ) {
        if now - active_started_at >= self.sensorless_delay_s {
            if current_level < 3 {
                self.do_ramp(generation, epoch);
            }
            self.finish_step(generation, epoch);
            return;
        }
        let mut state = self.lock();
        if state.stale_or_detached(generation, epoch) {
            return;
        }
        state.mark_evaluated(
            generation,
            (now + ACTIVE_TEMP_POLL_S).min(active_started_at + self.sensorless_delay_s),
        );
        self.cond.notify_all();
    }

    /// Step to intermediate level `target` (1 or 2) with a manual rpm.
    fn step_intermediate(
        self: &Arc<Self>,
        generation: u64,
        epoch: u64,
        target: u8,
        LevelReading {
            temp_c,
            sensor,
            desired,
        }: LevelReading,
        now: f64,
    ) {
        let initial_try = {
            let mut state = self.lock();
            if state.stale_or_detached(generation, epoch) {
                return;
            }
            // Back off retries of the same failed level without stopping the
            // temperature reads or blocking a step up to Max.
            if state.step_failed_level == Some(target)
                && state.step_retry_at.is_some_and(|retry_at| now < retry_at)
            {
                state.note_reading(temp_c, sensor, desired);
                state.step_failed_generation = Some(generation);
                state.mark_evaluated(generation, now + ACTIVE_TEMP_POLL_S);
                self.cond.notify_all();
                return;
            }
            state.step_failed_level != Some(target) || state.step_failure_count == 0
        };
        let rpm = self.target_rpm_for_level(target);
        let Some(_hw) = self.begin_hw_op(generation, epoch) else {
            return;
        };
        let written = with_hw_fence(self.fence(epoch), || {
            // The lifecycle is armed before any manual write, so a kill or
            // an unverified write never leaves the fans pinned without an
            // owner to restore them.
            if !self.ensure_lifecycle_hooks(epoch) {
                return None;
            }
            let mut result = json!({"ok": false});
            let mut error: Option<String> = None;
            for _ in 0..(if initial_try { 2 } else { 1 }) {
                if self.stale_or_detached(generation, epoch) {
                    break;
                }
                result = self.thermal.set_fan_rpm(rpm, &RpmOptions::default());
                if truthy(&result, "ok") {
                    error = None;
                    break;
                }
                error = Some(message_or(&result, "set_fan_rpm failed"));
                if truthy(&result, "unsupported_controller") || truthy(&result, "cancelled") {
                    break;
                }
            }
            if truthy(&result, "unsupported_controller") {
                self.fall_back_to_max(generation, epoch, temp_c, sensor.clone(), desired);
                return None;
            }
            Some((result, error))
        });
        let Some((result, error)) = written else {
            return;
        };
        let now = mono();
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return;
        }
        if truthy(&result, "ok") {
            state.note_reading(temp_c, sensor, desired);
            state.last_result = result;
            state.last_transition_at = Some(unix_now());
            state.current_level = target;
            state.current_target_rpm = Some(rpm);
            state.ramp.commanded_max = false;
            state.ramp.target_verified = true;
            state.hw_dirty = false;
            state.last_error = None;
            state.clear_step_failure();
            self.emit(&format!(
                "[smart-fan] stepped to level {target} ({rpm} RPM at {temp_c:.1}C)"
            ));
            state.mark_evaluated(generation, now + ACTIVE_TEMP_POLL_S);
            self.cond.notify_all();
            return;
        }
        let mutated = result.get("hw_mutated");
        let restore_verified = truthy(&result, "restore_verified");
        match mutated {
            Some(Value::Bool(true)) => {
                // A manual write happened: unless the rollback verified the
                // automatic curve, keep the cleanup armed until it does.
                state.hw_dirty = !restore_verified;
                state.current_level = 0;
                state.current_target_rpm = None;
                state.ramp.commanded_max = false;
                state.ramp.target_verified = false;
            }
            None | Some(Value::Null) if !restore_verified => {
                // Unknown whether the hardware was touched: keep the cleanup.
                state.hw_dirty = true;
            }
            _ => {}
        }
        if state.is_stale(generation) {
            self.cond.notify_all();
            return;
        }
        state.note_reading(temp_c, sensor, desired);
        state.last_result = result;
        state.last_transition_at = Some(unix_now());
        state.last_error = error;
        state.record_step_failure(target, generation, now);
        state.mark_evaluated(generation, now + ACTIVE_TEMP_POLL_S);
        self.cond.notify_all();
    }

    /// The fan controller cannot hold an intermediate rpm: remember that,
    /// so every later boost goes straight to Max, and ramp now.
    fn fall_back_to_max(
        self: &Arc<Self>,
        generation: u64,
        epoch: u64,
        temp_c: f64,
        sensor: Value,
        desired: u8,
    ) {
        {
            let mut state = self.lock();
            if state.stale_or_detached(generation, epoch) {
                return;
            }
            state.intermediate_unsupported = true;
            state.note_reading(temp_c, sensor, desired);
            state.clear_step_failure();
        }
        self.do_ramp(generation, epoch);
        self.finish_step(generation, epoch);
    }

    /// Step down from an intermediate level or Max to the automatic curve.
    fn step_down(
        self: &Arc<Self>,
        generation: u64,
        epoch: u64,
        desired: u8,
        temp_c: f64,
        sensor: Value,
    ) {
        let Some(_hw) = self.begin_hw_op(generation, epoch) else {
            return;
        };
        let (result, verified_auto) = with_hw_fence(self.fence(epoch), || {
            let result = self.thermal.set_thermal_profile(Profile::Silent, false);
            let verified = truthy(&result, "ok")
                && !truthy(&result, "external_fan_lock")
                && !self.is_detached(epoch)
                && self
                    .thermal
                    .wait_for_auto_fans(FAN_RPM_VERIFY_TIMEOUT, FAN_RPM_VERIFY_POLL);
            (result, verified)
        });
        let now = mono();
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return;
        }
        state.note_reading(temp_c, sensor, desired);
        state.last_transition_at = Some(unix_now());
        if truthy(&result, "ok") && verified_auto {
            state.current_level = 0;
            state.current_target_rpm = None;
            state.ramp.commanded_max = false;
            state.ramp.target_verified = false;
            state.ramp.actual_ramp_verified = false;
            state.hw_dirty = false;
            state.last_error = None;
            state.clear_step_failure();
        } else {
            state.hw_dirty = true;
            state.last_error = Some(message_or(&result, "step-down auto was not verified"));
        }
        state.last_result = result;
        state.mark_evaluated(generation, now + ACTIVE_TEMP_POLL_S);
        self.cond.notify_all();
    }

    /// Python's `_do_ramp`: command Max (two attempts) and verify that the
    /// fans report a Max target.
    fn do_ramp(self: &Arc<Self>, generation: u64, epoch: u64) {
        let requested_at = {
            let mut state = self.lock();
            if state.stale_or_detached(generation, epoch) {
                return;
            }
            let requested_at = or_f(state.ramp_requested_at, mono());
            state.enter_hw_op();
            requested_at
        };
        let _hw = HwOp(self);
        let ramped = with_hw_fence(self.fence(epoch), || {
            if !self.ensure_lifecycle_hooks(epoch) {
                return None;
            }
            let mut result = Value::Null;
            let mut error: Option<String> = None;
            let mut ok = false;
            let mut wrote_max = false;
            let mut attempts: u64 = 0;
            for _ in 0..2 {
                if self.stale_or_detached(generation, epoch) {
                    break;
                }
                attempts += 1;
                result = self
                    .thermal
                    .set_thermal_profile(Profile::Performance, false);
                if truthy(&result, "cancelled") || self.is_detached(epoch) {
                    break;
                }
                if !truthy(&result, "ok") {
                    error = Some(message_or(&result, "max command failed"));
                    continue;
                }
                wrote_max = true;
                if summary_indicates_max(&self.thermal.fan_summary()) {
                    ok = true;
                    error = None;
                    break;
                }
                error =
                    Some("daemon accepted the command but is not commanding max target RPM".into());
            }
            Some((result, error, ok, wrote_max, attempts))
        });
        let Some((result, error, ok, wrote_max, attempts)) = ramped else {
            return;
        };
        let now = mono();
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return;
        }
        if !ok && wrote_max {
            state.hw_dirty = true;
        }
        if !ok && state.is_stale(generation) {
            self.cond.notify_all();
            return;
        }
        if attempts == 0 {
            return;
        }
        state.ramp_attempts += attempts;
        state.last_result = result;
        state.last_transition_at = Some(unix_now());
        if ok {
            let latency = now - requested_at;
            state.ramp.commanded_max = true;
            state.ramp.target_verified = true;
            state.current_level = 3;
            state.current_target_rpm = None;
            state.hw_dirty = false;
            state.last_error = None;
            state.clear_step_failure();
            state.ramp_latency_s = Some(latency);
            state.ramp.actual_ramp_verified = false;
            state.actual_poll_deadline = Some(now + ACTUAL_RAMP_TIMEOUT_S);
            state.next_actual_probe_at = Some(now);
            self.emit(&format!(
                "[smart-fan] max commanded and target verified in {latency:.2}s (attempt {attempts})"
            ));
        } else {
            state.ramp.commanded_max = false;
            if wrote_max || matches!(state.current_level, 0 | 3) {
                state.ramp.target_verified = false;
                if wrote_max {
                    state.current_level = 0;
                    state.current_target_rpm = None;
                }
            }
            self.emit(&format!(
                "[smart-fan] ramp FAILED after {attempts} attempt(s): {} \
                 — run `mtplx max --status` to check ThermalForge",
                error.as_deref().unwrap_or("None")
            ));
            state.last_error = error;
            state.ramp_failed_generation = Some(generation);
        }
        self.cond.notify_all();
    }

    /// Python's `_do_probe_actual`: has the actual rpm followed the Max
    /// target yet?
    fn do_probe_actual(&self, epoch: u64) {
        if self.is_detached(epoch) {
            return;
        }
        let ramped =
            summary_indicates_actual_ramp(&self.thermal.fan_summary(), FAN_RAMP_TARGET_FRACTION);
        let now = mono();
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return;
        }
        state.next_actual_probe_at = Some(now + ACTUAL_RAMP_POLL_INTERVAL_S);
        let Some(deadline) = state
            .actual_poll_deadline
            .filter(|_| state.ramp.commanded_max)
        else {
            return;
        };
        if ramped {
            state.ramp.actual_ramp_verified = true;
            state.actual_poll_deadline = None;
            if let Some(requested_at) = state.ramp_requested_at {
                let latency = now - requested_at;
                state.actual_ramp_latency_s = Some(latency);
                self.emit(&format!(
                    "[smart-fan] actual fan RPM ramp verified in {latency:.1}s"
                ));
            }
        } else if now >= deadline {
            state.actual_poll_deadline = None;
            let error = format!(
                "target accepted but actual fan RPM did not ramp within {ACTUAL_RAMP_TIMEOUT_S:.0}s"
            );
            self.emit(&format!(
                "[smart-fan] WARNING: {error} — check `mtplx max --status`"
            ));
            state.last_error = Some(error);
        }
        self.cond.notify_all();
    }

    /// Python's `_do_probe_activity`: drop every lease once the engine has
    /// been idle for the stale-lease window while leases are held.
    fn do_probe_activity(&self, epoch: u64) {
        if self.is_detached(epoch) {
            return;
        }
        let busy = self
            .activity_probe
            .as_ref()
            .is_none_or(|probe| catch_unwind(AssertUnwindSafe(|| probe())).unwrap_or(true));
        let now = mono();
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return;
        }
        state.next_activity_probe_at = Some(now + ACTIVITY_POLL_INTERVAL_S);
        if state.active_requests.is_empty() || busy {
            state.engine_idle_since = None;
            return;
        }
        let Some(idle_since) = state.engine_idle_since else {
            state.engine_idle_since = Some(now);
            return;
        };
        if now - idle_since < self.stale_lease_idle_s {
            return;
        }
        let dropped: Vec<String> = std::mem::take(&mut state.active_requests)
            .into_iter()
            .collect();
        state.generation += 1;
        state.stale_leases_reconciled += u64::try_from(dropped.len()).unwrap_or(u64::MAX);
        state.engine_idle_since = None;
        state.idle_since = Some(now - self.restore_delay_s);
        self.emit(&format!(
            "[smart-fan] WARNING: dropped {} stale fan lease(s) held while the engine was idle \
             for {:.0}s ({}) — restoring fans. A request path leaked its lease; please report \
             this log line on GitHub issue #201.",
            dropped.len(),
            self.stale_lease_idle_s,
            dropped.join(", ")
        ));
        self.cond.notify_all();
    }

    /// Python's `_do_probe_soak`: read the die temperature during a
    /// heat-soak hold.
    fn do_probe_soak(&self, epoch: u64) {
        if self.is_detached(epoch) {
            return;
        }
        let reading = self.thermal.soc_temperature_c();
        let now = mono();
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return;
        }
        if let Some(temp) = reading_celsius(&reading) {
            let sensor = field(&reading, "sensor").clone();
            let name = py_str(&sensor);
            state.soak.last_temp_c = Some(temp);
            state.soak.last_sensor = sensor;
            let release = self.soak_release_temp_c;
            if temp > release && !state.soak.holding {
                state.soak.holding = true;
                state.soak.holds += 1;
                self.emit(&format!(
                    "[smart-fan] heat-soak hold: {name} {temp:.1}C is above the {release:.1}C \
                     release threshold — holding max fans until the die cools (#227)"
                ));
            } else if temp <= release && state.soak.holding {
                state.soak.holding = false;
                self.emit(&format!(
                    "[smart-fan] heat-soak drained: {name} {temp:.1}C — releasing"
                ));
            }
        } else {
            state.soak.probe_failed = true;
        }
        state.soak.next_probe_at = Some(now + SOAK_PROBE_INTERVAL_S);
        self.cond.notify_all();
    }

    /// Python's `_do_restore`: give the fans back to the automatic curve
    /// (through the max lifecycle's cleanup when one is armed) and retry
    /// with backoff until that is verified.
    fn do_restore(self: &Arc<Self>, epoch: u64) {
        let cleanup = {
            let mut state = self.lock();
            if !state.active_requests.is_empty() || state.is_detached(epoch) {
                return;
            }
            if !(state.holds_hardware() || state.restore.unverified) {
                return;
            }
            let cleanup = state.cleanup.take();
            state.enter_hw_op();
            cleanup
        };
        let _hw = HwOp(self);
        let restored = with_hw_fence(self.fence(epoch), || {
            if self.is_detached(epoch) {
                return None;
            }
            if let Some(cleanup) = cleanup {
                return Some(cleanup.cleanup());
            }
            let emit = |line: &str| self.emit(line);
            let result = self
                .thermal
                .restore_thermal_profile_verified(&RestoreOptions::default(), Some(&emit));
            if truthy(&result, "ok") && !self.is_detached(epoch) {
                self.thermal.clear_max_marker();
            }
            Some(result)
        });
        let Some(result) = restored else {
            return;
        };
        let mut state = self.lock();
        if state.is_detached(epoch) {
            return;
        }
        let ok = truthy(&result, "ok");
        let error = (!ok).then(|| message_or(&result, "restore failed"));
        state.last_result = result;
        state.last_transition_at = Some(unix_now());
        state.requested_level = 0;
        state.current_level = 0;
        state.current_target_rpm = None;
        state.active_started_at = None;
        state.next_temp_probe_at = None;
        state.ramp.commanded_max = false;
        state.ramp.target_verified = false;
        state.ramp.actual_ramp_verified = false;
        state.hw_dirty = false;
        state.ramp_requested_at = None;
        state.actual_poll_deadline = None;
        if let Some(error) = error {
            state.restore.unverified = true;
            state.restore.failures += 1;
            let failures = state.restore.failures;
            let wait = backoff(&RESTORE_RETRY_BACKOFF_S, failures);
            state.restore.retry_at = Some(mono() + wait);
            if failures <= 3 || failures.is_multiple_of(5) {
                self.emit(&format!(
                    "[smart-fan] restore FAILED (attempt {failures}): {error} — retrying in \
                     {wait:.0}s; fans may still be ramped, check `mtplx max --status`"
                ));
            }
            state.last_error = Some(error);
        } else {
            state.clear_step_failure();
            state.last_error = None;
            if state.restore.unverified {
                self.emit(&format!(
                    "[smart-fan] fans verified back on the Apple auto curve after {} failed \
                     restore attempt(s)",
                    state.restore.failures
                ));
            }
            state.restore.unverified = false;
            state.restore.retry_at = None;
            state.restore.failures = 0;
        }
        self.cond.notify_all();
    }
}

impl Thermal {
    /// Python's `is_desktop_mac`: `MTPLX_DESKTOP_MAC` when set, else the
    /// model identifier, else no internal battery.
    #[must_use]
    pub fn is_desktop_mac(&self) -> bool {
        if let Some(desktop) = self.config.desktop_mac_override {
            return desktop;
        }
        let model = self.sysctl_hw_model();
        if model.is_empty() {
            return false;
        }
        if DESKTOP_MAC_MODELS.contains(&model.as_str())
            || DESKTOP_MAC_MODEL_PREFIXES
                .iter()
                .any(|prefix| model.starts_with(prefix))
        {
            return true;
        }
        if LAPTOP_MAC_MODELS.contains(&model.as_str())
            || LAPTOP_MAC_MODEL_PREFIXES
                .iter()
                .any(|prefix| model.starts_with(prefix))
        {
            return false;
        }
        self.has_internal_battery() == Some(false)
    }

    /// `sysctl -n hw.model`, or empty off macOS or when it fails.
    fn sysctl_hw_model(&self) -> String {
        if !cfg!(target_os = "macos") {
            return String::new();
        }
        let probe = run_probe(
            &self.config,
            &[
                "/usr/sbin/sysctl".to_owned(),
                "-n".to_owned(),
                "hw.model".to_owned(),
            ],
            Duration::from_secs(1),
        );
        if truthy(&probe, "ok") {
            field(&probe, "stdout")
                .as_str()
                .unwrap_or_default()
                .trim()
                .to_owned()
        } else {
            String::new()
        }
    }

    /// Whether `pmset -g batt` lists an internal battery; `None` off macOS
    /// or when it fails.
    fn has_internal_battery(&self) -> Option<bool> {
        if !cfg!(target_os = "macos") {
            return None;
        }
        let probe = run_probe(
            &self.config,
            &[
                "/usr/bin/pmset".to_owned(),
                "-g".to_owned(),
                "batt".to_owned(),
            ],
            Duration::from_secs(1),
        );
        let stdout = field(&probe, "stdout").as_str().unwrap_or_default();
        if !truthy(&probe, "ok") || stdout.trim().is_empty() {
            return None;
        }
        Some(stdout.contains("InternalBattery"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;

    fn controller(desktop: bool) -> SmartFanController {
        let config = Config::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent-mtplx-home".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        });
        SmartFanController::new(
            Arc::new(Thermal::new(config)),
            SmartFanOptions {
                desktop: Some(desktop),
                ..SmartFanOptions::default()
            },
        )
    }

    #[test]
    fn levels_step_up_and_hold_with_hysteresis() {
        let laptop = controller(false);
        assert_eq!(laptop.desired_level_for_temp(69.9, 0), 0);
        assert_eq!(laptop.desired_level_for_temp(70.0, 0), 1);
        assert_eq!(laptop.desired_level_for_temp(66.0, 1), 1);
        assert_eq!(laptop.desired_level_for_temp(65.0, 1), 0);
        assert_eq!(laptop.desired_level_for_temp(90.0, 0), 3);
        assert_eq!(laptop.desired_level_for_temp(85.5, 3), 3);
        assert_eq!(laptop.desired_level_for_temp(85.0, 3), 2);
        let desktop = controller(true);
        assert_eq!(desktop.desired_level_for_temp(74.9, 0), 0);
        assert_eq!(desktop.desired_level_for_temp(92.0, 0), 3);
    }

    #[test]
    fn python_or_treats_zero_as_missing() {
        assert_eq!(or_f(None, 3.0).to_bits(), 3.0_f64.to_bits());
        assert_eq!(or_f(Some(0.0), 3.0).to_bits(), 3.0_f64.to_bits());
        assert_eq!(or_f(Some(1.5), 3.0).to_bits(), 1.5_f64.to_bits());
    }

    #[test]
    fn backoff_saturates_at_the_last_entry() {
        assert_eq!(
            backoff(&STEP_RETRY_BACKOFF_S, 1).to_bits(),
            5.0_f64.to_bits()
        );
        assert_eq!(
            backoff(&STEP_RETRY_BACKOFF_S, 4).to_bits(),
            60.0_f64.to_bits()
        );
        assert_eq!(
            backoff(&STEP_RETRY_BACKOFF_S, 40).to_bits(),
            60.0_f64.to_bits()
        );
    }

    #[test]
    fn a_lease_without_hardware_restores_nothing() {
        let smart = controller(false);
        let status = smart.begin_request("");
        assert_eq!(status["active_requests"], json!(["request"]));
        let status = smart.end_request("", true);
        assert_eq!(status["active_count"], json!(0));
        assert_eq!(status["current_level"], json!(0));
        assert!(smart.detach_within(Duration::ZERO));
        smart.shutdown();
    }
}
