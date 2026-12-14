//! The verified, crash-safe max-fan hold every user-facing `--max` path
//! uses: the port of `mtplx/thermal.py`'s `MaxSession`.
//!
//! [`MaxSession::start`] first gives back fans a crashed session left
//! pinned, then installs the lease (marker, sidecar, exit cleanup) before it
//! commands Max, so even a crash during verification leaves a way back. A
//! background thread then re-asserts Max every minute by default, because
//! macOS `thermalmonitord` quietly reverts manual fan holds to auto after a
//! few minutes on M4 and M5 Macs; it skips a round while another process
//! holds the external fan lock, an overdrive governor owns the fans, or a
//! newer lease owns the marker. [`MaxSession::stop`] waits for any re-assert
//! in flight, then ends the lease.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{Map, Value, json};

use crate::lifecycle::MaxLifecycle;
use crate::marker::{
    MarkerLock, has_active_overdrive_fan_owner_at, has_active_reload_handoff, max_marker_owned_by,
    read_unlocked, unix_now,
};
use crate::verified::{RestoreOptions, VerifyOptions};
use crate::{Profile, Thermal, py_str, py_truthy};

/// How often a session re-asserts Max by default.
pub const MAX_SESSION_REASSERT_INTERVAL: Duration = Duration::from_secs(60);

/// A line of the session's progress, for the launcher to print.
pub type LogFn = Arc<dyn Fn(&str) + Send + Sync>;

/// A monotonic clock in seconds (Python's `clock`, `time.monotonic` by
/// default).
pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;

/// How a session starts and re-asserts.
#[derive(Clone)]
pub struct MaxSessionOptions {
    /// Where progress lines go.
    pub log: Option<LogFn>,
    /// Open the `ThermalForge` app and retry once when the first Max fails.
    pub retry_open_app: bool,
    /// Require the fans to actually spin up, not just take the target.
    pub require_actual_ramp: bool,
    /// How long the start waits for that ramp.
    pub actual_ramp_timeout: Duration,
    /// How often the background thread re-asserts Max; zero runs no thread.
    pub reassert_interval: Duration,
    /// The settle wait of each re-assert.
    pub reassert_settle: Duration,
    /// Start with re-assertion suspended (an overdrive governor re-asserts
    /// instead).
    pub reassert_suspended: bool,
    /// The clock `last_reassert_at` reads.
    pub clock: Clock,
}

impl Default for MaxSessionOptions {
    fn default() -> Self {
        let origin = Instant::now();
        Self {
            log: None,
            retry_open_app: true,
            require_actual_ramp: true,
            actual_ramp_timeout: Duration::from_secs(25),
            reassert_interval: MAX_SESSION_REASSERT_INTERVAL,
            reassert_settle: Duration::from_millis(300),
            reassert_suspended: false,
            clock: Arc::new(move || origin.elapsed().as_secs_f64()),
        }
    }
}

/// What the hardware lock guards: Python's attributes that change while the
/// session runs.
struct State {
    cleanup: Option<Arc<MaxLifecycle>>,
    owner_token: Option<String>,
    reassert_suspended: bool,
    reassert_count: u64,
    last_reassert_at: Option<f64>,
    thermal: Map<String, Value>,
}

struct Shared {
    thermal: Arc<Thermal>,
    options: MaxSessionOptions,
    active: AtomicBool,
    /// Held across every fan write the session makes (Python's `_hw_lock`).
    state: Mutex<State>,
    /// The re-assert thread's stop flag and its wake-up.
    stop: Mutex<bool>,
    wake: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Shared {
    fn emit(&self, line: &str) {
        if let Some(log) = &self.options.log {
            log(line);
        }
    }

    fn now(&self) -> f64 {
        (self.options.clock)()
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stopping(&self) -> bool {
        *self.stop.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits out one interval; true when a stop came first.
    fn wait_for_stop(&self, interval: Duration) -> bool {
        let deadline = Instant::now() + interval;
        let mut stopped = self.stop.lock().unwrap_or_else(PoisonError::into_inner);
        while !*stopped {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            stopped = self
                .wake
                .wait_timeout(stopped, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        true
    }

    /// The launcher's line about a crashed session's fans, if any.
    fn report_recovery(&self, recovery: &Value) {
        let field = |key: &str| recovery.get(key).unwrap_or(&Value::Null);
        if py_truthy(field("recovered")) {
            self.emit(&format!(
                "[max] recovered fans from a previous --max session that did not exit cleanly \
                     (stale pid {})",
                py_str(field("stale_pid"))
            ));
        } else if py_truthy(field("handoff_preserved")) {
            self.emit("[max] adopted active reload handoff without resetting fans to auto");
        } else if py_truthy(field("restore")) && !py_truthy(field("marker_cleared")) {
            self.emit(
                "[max] WARNING: previous --max marker is stale, but fan restore could not be \
                     verified; leaving the marker for the next status check",
            );
        }
    }

    fn reassert_once(&self) -> Value {
        let mut state = self.state();
        if !self.active.load(Ordering::SeqCst) || self.stopping() {
            return json!({"ok": false, "skipped": true, "reason": "session_inactive"});
        }
        if state.reassert_suspended {
            return json!({"ok": true, "skipped": true, "reason": "reassert_suspended"});
        }
        if self.thermal.has_external_fan_lock() {
            return json!({"ok": true, "skipped": true, "reason": "external_fan_lock"});
        }
        let marker = self.thermal.config().max_marker_path();
        if has_active_overdrive_fan_owner_at(&marker, unix_now()) {
            return json!({"ok": true, "skipped": true, "reason": "overdrive_owns_fans"});
        }
        if let Some(token) = state.owner_token.as_deref() {
            let _lock = MarkerLock::take(&marker);
            if !max_marker_owned_by(Some(&marker), Some(token)) {
                return json!({"ok": true, "skipped": true, "reason": "max_owner_changed"});
            }
        }
        let emit = |line: &str| self.emit(line);
        let result = self.thermal.set_thermal_profile_verified(
            Profile::Performance,
            &VerifyOptions {
                settle: self.options.reassert_settle,
                require_actual_ramp: false,
                ..VerifyOptions::default()
            },
            Some(&emit),
        );
        if py_truthy(result.get("ok").unwrap_or(&Value::Null)) {
            state.reassert_count += 1;
            let at = self.now();
            state.last_reassert_at = Some(at);
            let count = state.reassert_count;
            state.thermal.insert("reassert_count".into(), json!(count));
            state.thermal.insert("last_reassert_at".into(), json!(at));
        }
        result
    }

    fn reassert_loop(&self) {
        while !self.stopping() {
            if self.wait_for_stop(self.options.reassert_interval) {
                break;
            }
            if self.stopping() || !self.active.load(Ordering::SeqCst) {
                break;
            }
            let _ = self.reassert_once();
        }
    }
}

/// A max-fan hold: start it, let it re-assert, stop it.
pub struct MaxSession {
    shared: Arc<Shared>,
}

impl MaxSession {
    /// A session that has not started.
    #[must_use]
    pub fn new(thermal: Arc<Thermal>, options: MaxSessionOptions) -> Self {
        let suspended = options.reassert_suspended;
        let record = json!({
            "enabled": false,
            "start": null,
            "verified": null,
            "restore": null,
            "reassert_count": 0,
            "last_reassert_at": null,
        });
        let Value::Object(record) = record else {
            unreachable!("a JSON object literal")
        };
        Self {
            shared: Arc::new(Shared {
                thermal,
                options,
                active: AtomicBool::new(false),
                state: Mutex::new(State {
                    cleanup: None,
                    owner_token: None,
                    reassert_suspended: suspended,
                    reassert_count: 0,
                    last_reassert_at: None,
                    thermal: record,
                }),
                stop: Mutex::new(false),
                wake: Condvar::new(),
                thread: Mutex::new(None),
            }),
        }
    }

    /// Whether the fans are held at Max by this session.
    #[must_use]
    pub fn active(&self) -> bool {
        self.shared.active.load(Ordering::SeqCst)
    }

    /// The lease's owner token, once started.
    #[must_use]
    pub fn owner_token(&self) -> Option<String> {
        self.shared.state().owner_token.clone()
    }

    /// How many re-asserts succeeded.
    #[must_use]
    pub fn reassert_count(&self) -> u64 {
        self.shared.state().reassert_count
    }

    /// The lease cleanup, once started with a detected tool.
    #[must_use]
    pub fn lifecycle(&self) -> Option<Arc<MaxLifecycle>> {
        self.shared.state().cleanup.clone()
    }

    /// The session's record (Python's `thermal` dict): whether Max took,
    /// the start, verification and restore results, the stale-session
    /// recovery and the re-assert count.
    #[must_use]
    pub fn thermal_record(&self) -> Value {
        Value::Object(self.shared.state().thermal.clone())
    }

    /// Suspend or resume the background re-assert, after any in flight.
    pub fn suspend_reassert(&self, suspended: bool) {
        self.shared.state().reassert_suspended = suspended;
    }

    /// Re-assert Max once while this session still owns the lease.
    #[must_use]
    pub fn reassert_once(&self) -> Value {
        self.shared.reassert_once()
    }

    fn start_reassert_thread(&self) {
        let interval = self.shared.options.reassert_interval;
        if interval.is_zero() {
            return;
        }
        let mut slot = self
            .shared
            .thread
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.as_ref().is_some_and(|thread| !thread.is_finished()) {
            return;
        }
        *self
            .shared
            .stop
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = false;
        let shared = Arc::clone(&self.shared);
        *slot = thread::Builder::new()
            .name("mtplx-max-fan-reassert".to_owned())
            .spawn(move || shared.reassert_loop())
            .ok();
    }

    /// Python's `MaxSession.start`: recover a crashed session's fans,
    /// install the lease, command Max and prove it (retrying once through
    /// the `ThermalForge` app when asked), then start re-asserting. False
    /// when Max did not take; the lease is then ended again.
    pub fn start(&self) -> bool {
        let shared = &self.shared;
        let thermal = &shared.thermal;
        let emit = |line: &str| shared.emit(line);
        let recovery = thermal.check_and_recover_stale_max();
        shared.report_recovery(&recovery);
        shared.state().thermal.insert("recovery".into(), recovery);

        let detection = thermal.resolve_live_detection(thermal.detect());
        if !py_truthy(detection.get("available").unwrap_or(&Value::Null)) {
            let verified = thermal.set_thermal_profile_verified(
                Profile::Performance,
                &VerifyOptions::default(),
                Some(&emit),
            );
            let mut state = shared.state();
            let start = verified.get("set_result").cloned().unwrap_or(Value::Null);
            state.thermal.insert("verified".into(), verified);
            state.thermal.insert("start".into(), start);
            return false;
        }

        let cleanup = MaxLifecycle::install(thermal);
        {
            let mut state = shared.state();
            state.owner_token = cleanup.owner_token().map(str::to_owned);
            state.cleanup = Some(cleanup);
        }
        let options = VerifyOptions {
            require_actual_ramp: shared.options.require_actual_ramp,
            actual_ramp_timeout: shared.options.actual_ramp_timeout,
            ..VerifyOptions::default()
        };
        let mut verified =
            thermal.set_thermal_profile_verified(Profile::Performance, &options, Some(&emit));
        let ok = |verified: &Value| py_truthy(verified.get("ok").unwrap_or(&Value::Null));
        if !ok(&verified) && shared.options.retry_open_app {
            shared.emit(&format!(
                "[max] FIRST ATTEMPT FAILED: {}",
                py_str(verified.get("message").unwrap_or(&Value::Null))
            ));
            if let Some(actionable) = verified.get("actionable").filter(|value| py_truthy(value)) {
                let text = py_str(actionable);
                let first = text.split('.').next().unwrap_or_default();
                shared.emit(&format!("[max] trying recovery: {first}..."));
            }
            let opened = thermal.open_thermalforge_app();
            let opened_ok = ok(&opened);
            shared
                .state()
                .thermal
                .insert("open_thermalforge_app".into(), opened);
            if opened_ok {
                shared.emit("[max] opened ThermalForge.app; retrying in 4s...");
                thread::sleep(Duration::from_secs(4));
                verified = thermal.set_thermal_profile_verified(
                    Profile::Performance,
                    &options,
                    Some(&emit),
                );
            }
        }
        let verified_ok = ok(&verified);
        {
            let mut state = shared.state();
            let start = verified
                .get("set_result")
                .cloned()
                .unwrap_or_else(|| json!({"ok": false}));
            state.thermal.insert("verified".into(), verified);
            state.thermal.insert("start".into(), start);
        }
        if !verified_ok {
            let _ = self.stop();
            return false;
        }
        shared.active.store(true, Ordering::SeqCst);
        let at = shared.now();
        {
            let mut state = shared.state();
            state.reassert_suspended = shared.options.reassert_suspended;
            state.last_reassert_at = Some(at);
            state.thermal.insert("enabled".into(), json!(true));
            state.thermal.insert("last_reassert_at".into(), json!(at));
        }
        self.start_reassert_thread();
        true
    }

    /// Python's `MaxSession.stop`: stop re-asserting, wait for any
    /// re-assert in flight, then end the lease (or, for a session that never
    /// installed one, restore the fans unless a reload handoff is pending).
    pub fn stop(&self) -> Value {
        let shared = &self.shared;
        shared.active.store(false, Ordering::SeqCst);
        let thread = {
            let mut slot = shared.thread.lock().unwrap_or_else(PoisonError::into_inner);
            *shared.stop.lock().unwrap_or_else(PoisonError::into_inner) = true;
            shared.wake.notify_all();
            slot.take()
        };
        let restore = {
            let mut state = shared.state();
            let restore = if let Some(cleanup) = &state.cleanup {
                cleanup.cleanup()
            } else {
                let path = shared.thermal.config().max_marker_path();
                let _lock = MarkerLock::take(&path);
                let marker = read_unlocked(&path).unwrap_or(Value::Null);
                if has_active_reload_handoff(&marker, unix_now()) {
                    json!({"ok": true, "skipped": true, "reason": "reload_handoff_active"})
                } else {
                    let emit = |line: &str| shared.emit(line);
                    let restore = shared
                        .thermal
                        .restore_thermal_profile_verified(&RestoreOptions::default(), Some(&emit));
                    if py_truthy(restore.get("ok").unwrap_or(&Value::Null)) && path.exists() {
                        let _ = std::fs::remove_file(&path);
                    }
                    restore
                }
            };
            state.thermal.insert("restore".into(), restore.clone());
            restore
        };
        if let Some(thread) = thread
            && thread.thread().id() != thread::current().id()
        {
            let _ = thread.join();
        }
        restore
    }
}

impl Drop for MaxSession {
    /// Python's `__exit__`: stop a session that is still holding the fans.
    fn drop(&mut self) {
        if self.active()
            || self
                .shared
                .state()
                .cleanup
                .as_ref()
                .is_some_and(|c| !c.is_cleaned())
        {
            let _ = self.stop();
        }
    }
}
