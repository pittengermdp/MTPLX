//! Python's memory-pressure guard: its decision core and published state.
//!
//! The decision core is split out so tests can drive it with an explicit
//! clock and busy signal, as Python's `_MemoryPressureGuard` tests do. The
//! readings and guard health are published under Python's names:
//! `memory_pressure_level`, `memory_pressure_source`, `allocator_fraction`,
//! `system_available_bytes`, `memory_guard_events` and `memory_guard`.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

use mtplx_engine::{BankAnswer, BankCommand, BankTrimReason, EngineStatus};
use mtplx_thermal::os_memory::phys_footprint_bytes;
use mtplx_thermal::system_memory::{
    ReadingWindow, SystemMemory, compressor_full, memory_thrashing, pressure_level,
    read_system_memory, system_pressure_level,
};
use serde_json::{Map, Value, json};

use crate::AppState;

/// How long the guard waits for one session-bank command.
const BANK_COMMAND_TIMEOUT: Duration = Duration::from_secs(5);
/// Python's `_PRESSURE_ABORT_TICKS`: consecutive CRITICAL busy ticks that arm
/// the sustained-critical prefill abort.
const PRESSURE_ABORT_TICKS: usize = 3;
/// Python's guard trims for the dynamic ceiling only when the bank is above
/// it by more than this much, so a just-over line does not churn the cache.
const DYNAMIC_CEILING_SLACK_BYTES: u64 = 256 << 20;

/// Python's `_memory_pressure_guard_enabled`: the background guard is on
/// unless `MTPLX_MEMORY_PRESSURE_GUARD` names a false value.
#[must_use]
pub(crate) fn memory_pressure_guard_enabled() -> bool {
    !matches!(
        std::env::var("MTPLX_MEMORY_PRESSURE_GUARD")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "off" | "false" | "no"
    )
}

/// Guard actions kept for the dashboard, Python's `deque(maxlen=16)`.
const EVENTS_KEPT: usize = 16;
/// Events published by `/health` and the snapshot, Python's `[-8:]`.
const EVENTS_PUBLISHED: usize = 8;

/// Seconds on the process monotonic clock used for guard decisions.
#[must_use]
pub(crate) fn monotonic_seconds() -> f64 {
    // Python uses time.monotonic(); an arbitrary process-wide origin serves
    // the same purpose because only differences are compared.
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
}

/// Wall-clock seconds since the epoch, as Python's `time.time()`.
fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// The guard's edge/hysteresis decision core: Python's
/// `_MemoryPressureGuard`.
///
/// It acts on the rising edge into WARNING/CRITICAL and re-arms at most
/// every `min_retrim_s` while the level stays elevated. Under WARNING a busy
/// engine defers the trim up to `warning_defer_max_s`; CRITICAL never
/// defers. Flapping 1↔2 cannot re-trigger faster than `min_edge_spacing_s`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MemoryPressureGuard {
    /// Seconds before an elevated level can re-arm a trim.
    min_retrim_s: f64,
    /// Seconds WARNING may wait for the engine to go idle.
    warning_defer_max_s: f64,
    /// Seconds between edge-triggered trims for a 1↔2 flap.
    min_edge_spacing_s: f64,
    /// The previous tick's level, Python's initial `prev_level = 1`.
    prev_level: u8,
    /// When the caller last trimmed.
    last_action_ts: Option<f64>,
    /// Whether an edge or re-arm owes a trim.
    action_owed: bool,
    /// When a busy WARNING started deferring.
    defer_since: Option<f64>,
}

impl Default for MemoryPressureGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryPressureGuard {
    /// The production guard with Python's defaults: 120 s re-arm, 60 s
    /// WARNING deferral, 30 s minimum edge spacing.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::with_limits(120.0, 60.0, 30.0)
    }

    /// A guard with explicit limits, for tests.
    #[must_use]
    pub(crate) fn with_limits(
        min_retrim_s: f64,
        warning_defer_max_s: f64,
        min_edge_spacing_s: f64,
    ) -> Self {
        Self {
            min_retrim_s,
            warning_defer_max_s,
            min_edge_spacing_s,
            prev_level: 1,
            last_action_ts: None,
            action_owed: false,
            defer_since: None,
        }
    }

    /// Seconds a busy WARNING has been deferred, Python's `deferred_for_s`.
    #[must_use]
    pub(crate) fn deferred_for_s(&self, now: f64) -> f64 {
        let Some(since) = self.defer_since else {
            return 0.0;
        };
        round_tenth((now - since).max(0.0))
    }

    /// Advance one tick; `true` means the caller should trim now.
    pub(crate) fn decide(&mut self, level: u8, now: f64, busy: bool) -> bool {
        if level >= 2 {
            let spacing = if level >= 4 {
                0.0
            } else {
                self.min_edge_spacing_s
            };
            let rising = level > self.prev_level
                && self
                    .last_action_ts
                    .is_none_or(|last| (now - last) >= spacing);
            let rearmed = self
                .last_action_ts
                .is_none_or(|last| (now - last) >= self.min_retrim_s);
            if rising || rearmed {
                self.action_owed = true;
            }
        } else {
            self.action_owed = false;
            self.defer_since = None;
        }
        let result = if self.action_owed {
            let defer = level < 4 && busy;
            if defer {
                let since = *self.defer_since.get_or_insert(now);
                (now - since) >= self.warning_defer_max_s
            } else {
                true
            }
        } else {
            false
        };
        if result {
            self.action_owed = false;
            self.defer_since = None;
            self.last_action_ts = Some(now);
        }
        self.prev_level = level;
        result
    }

    /// The level of the previous tick.
    #[cfg(test)]
    pub(crate) fn prev_level(&self) -> u8 {
        self.prev_level
    }
}

/// Python's `round(value, 1)` for the receipt's deferred seconds. The
/// value is rounded from its exact binary representation when it is carried
/// through Rust's formatter, which rounds decimal ties to even just as
/// Python's `round` does; a hand-rolled `value * 10` round would disagree at
/// values such as `0.05` and `0.35`.
fn round_tenth(value: f64) -> f64 {
    format!("{value:.1}").parse::<f64>().unwrap_or(value)
}

/// The allocator probe: MLX's active+cache pool, raised to the process's real
/// footprint where that exceeds the host allowance, over the Metal limit.
/// Python's `_allocator_pressure_level`; the host allowance's RAM is
/// `_planning_ram_bytes`, host RAM clamped by the memory budget.
fn allocator_pressure(engine: &EngineStatus, footprint: Option<u64>) -> (u8, f64) {
    let Some(caps) = engine.memory_caps.as_ref() else {
        return (1, 0.0);
    };
    let limit = caps.memory_limit_bytes;
    if limit == 0 {
        return (1, 0.0);
    }
    let active = u64::try_from(engine.mlx_active_bytes.unwrap_or(0)).unwrap_or(u64::MAX);
    if active == 0 {
        return (1, 0.0);
    }
    let cache = u64::try_from(engine.mlx_cache_bytes.unwrap_or(0)).unwrap_or(u64::MAX);
    let allocator = active.saturating_add(cache);
    let memory_budget = engine.memory_budget_bytes.or_else(|| {
        engine
            .memory_plan
            .as_ref()
            .and_then(|plan| plan.memory_budget_bytes)
    });
    let planning_ram =
        mtplx_engine::memory_plan::planning_ram_bytes(Some(caps.total_ram_bytes), memory_budget);
    let allowance = crate::memory_footprint::host_memory_allowance_bytes(
        planning_ram,
        Some(limit),
        Some(caps.memory_limit_source.as_str()),
    );
    let floor = crate::memory_footprint::footprint_floor(allocator, footprint, allowance);
    let fraction = floor.evaluated_bytes as f64 / limit as f64;
    if fraction >= 1.02 {
        (4, fraction)
    } else if fraction >= 0.97 {
        (2, fraction)
    } else {
        (1, fraction)
    }
}

/// Whether a request is being served: Python's `_engine_busy_signal`. The
/// server's in-flight registry includes queued requests, as Python's
/// dashboard registry does; the engine's own counts cover a fake backend or
/// a request registered before this server built its telemetry.
pub(crate) fn engine_busy(state: &AppState, engine: &EngineStatus) -> bool {
    state.telemetry.active() > 0 || engine.active_requests > 0 || engine.queued_requests > 0
}

/// One trim command's receipt. A trim answer that reports a cache-clear
/// failure is logged, not treated as a failed trim, because Python's guard
/// swallows a `clear_cache()` error.
pub(crate) struct TrimOutcome {
    /// Entries the bank dropped.
    pub(crate) entries: usize,
    /// Bytes the bank holds afterwards.
    pub(crate) bytes_after: u64,
    /// Whether the MLX cache was cleared.
    pub(crate) cache_cleared: bool,
}

pub(crate) fn trim_command(
    state: &AppState,
    target_bytes: u64,
    reason: BankTrimReason,
    clear_mlx_cache: bool,
) -> Result<TrimOutcome, String> {
    match state.backend.bank(
        BankCommand::Trim {
            target_bytes,
            reason,
            clear_mlx_cache,
        },
        BANK_COMMAND_TIMEOUT,
    ) {
        Ok(BankAnswer::Trimmed {
            entries,
            bytes_after,
            cache_cleared,
            cache_error,
            ..
        }) => {
            if let Some(error) = &cache_error {
                tracing::warn!(%error, "the memory-pressure guard could not clear the MLX cache");
            }
            Ok(TrimOutcome {
                entries,
                bytes_after,
                cache_cleared,
            })
        }
        Ok(BankAnswer::NoBank) => Ok(TrimOutcome {
            entries: 0,
            bytes_after: 0,
            cache_cleared: false,
        }),
        Ok(_) => Err("the session bank answered a trim with an unexpected answer".to_owned()),
        Err(error) => Err(format!("the memory-pressure trim failed: {error}")),
    }
}

/// Python's pressure trim: at WARNING the bank gives back half of what it
/// holds (bounded by its budget), at CRITICAL every entry it can (active
/// sessions stay), and the allocator pool is cleared when the bank actually
/// evicted or the level is critical.
fn trim_for_pressure(state: &AppState, level: u8) -> Result<(usize, u64), String> {
    let report = match state
        .backend
        .bank(BankCommand::Report, BANK_COMMAND_TIMEOUT)
    {
        Ok(BankAnswer::Report { report, .. }) => Some(report),
        Ok(BankAnswer::NoBank) => None,
        Ok(_) => return Err("the session bank answered a report unexpectedly".to_owned()),
        Err(error) => return Err(format!("the session bank report failed: {error}")),
    };
    let reason = if level >= 4 {
        BankTrimReason::MemoryPressureCritical
    } else {
        BankTrimReason::MemoryPressureWarning
    };
    let Some(report) = report else {
        if level < 4 {
            // Python records the action even when there is no bank; with no
            // bank to shrink and no critical pressure there is nothing to do.
            return Ok((0, 0));
        }
        // No bank, critical pressure: Python still clears the allocator pool.
        return trim_command(state, 0, reason, true).map(|trim| (trim.entries, trim.bytes_after));
    };
    let target = if level >= 4 {
        0
    } else {
        report.stats.bytes.min(report.limits.max_bytes) / 2
    };
    let trimmed = trim_command(state, target, reason, level >= 4)?;
    let (entries, bytes_after) = (trimmed.entries, trimmed.bytes_after);
    if level < 4 && entries > 0 {
        // The trim's cache-clear flag has to be known before the command
        // runs. Python only clears the pool at WARNING when the trim gave
        // memory back, so clear it in a second no-eviction trim now that the
        // first one did.
        let _ = trim_command(state, bytes_after, reason, true)?;
    }
    Ok((entries, bytes_after))
}

/// Whether the operator fixed the bank budget explicitly. Python only
/// installs the dynamic ceiling on an auto-sized bank.
fn explicit_bank_budget() -> bool {
    std::env::var("MTPLX_SESSION_BANK_MAX_BYTES").is_ok_and(|value| !value.trim().is_empty())
}

/// Python's live dynamic bank ceiling, when the bank is auto-sized and every
/// reading it needs is available. `None` keeps the static budget: an
/// explicit `MTPLX_SESSION_BANK_MAX_BYTES` turns the ceiling off, and a plan
/// or allocator reading that is not available leaves the bank alone.
pub(crate) fn live_bank_ceiling(engine: &EngineStatus) -> Option<u64> {
    if explicit_bank_budget() {
        return None;
    }
    let bank_bytes = engine.session_bank.as_ref()?.bytes;
    let Some(plan) = engine.memory_plan.as_ref().filter(|plan| plan.available) else {
        return None;
    };
    let active = engine.mlx_active_bytes?;
    let active = u64::try_from(active).unwrap_or(u64::MAX);
    let peak = engine.mlx_peak_bytes.map_or(active, |peak| {
        u64::try_from(peak).unwrap_or(u64::MAX).max(active)
    });
    let working = active
        .saturating_sub(plan.model_weights_bytes)
        .saturating_sub(bank_bytes);
    let play = plan.usable_bytes.saturating_sub(plan.model_weights_bytes);
    let transient = mtplx_engine::memory_plan::transient_reserve_bytes(peak, active, Some(play));
    Some(mtplx_engine::memory_plan::bank_dynamic_ceiling(
        plan,
        working,
        Some(transient),
    ))
}

/// Python's dynamic-ceiling guard step: give back bank entries when live
/// working-set growth has lowered the plan's ceiling under the bank.
///
/// The engine protects sessions that are generating, so the trim cannot take
/// the cache a running request is about to restore from. A plan, bank or
/// allocator reading that is not available leaves the static budget alone.
fn dynamic_ceiling_check(state: &AppState, engine: &EngineStatus) {
    let Some(bank_bytes) = engine.session_bank.as_ref().map(|bank| bank.bytes) else {
        return;
    };
    let Some(ceiling) = live_bank_ceiling(engine) else {
        return;
    };
    if bank_bytes <= ceiling.saturating_add(DYNAMIC_CEILING_SLACK_BYTES) {
        state.pressure.note_ok("dynamic_ceiling");
        return;
    }
    match trim_command(state, ceiling, BankTrimReason::DynamicCeiling, false) {
        Ok(trim) => {
            state.pressure.note_ok("dynamic_ceiling");
            if trim.entries > 0 {
                state.pressure.record_event(json!({
                    "action": "dynamic_ceiling",
                    "ceiling_bytes": ceiling,
                    "bank_entries_evicted": trim.entries,
                    "bank_bytes_after": trim.bytes_after,
                }));
            }
        }
        Err(error) => {
            state.pressure.note_error("dynamic_ceiling", error.clone());
            tracing::warn!(%error, "the dynamic bank ceiling did not trim");
        }
    }
}

/// Run one guard tick: read the machine, publish its readings, decide, and
/// trim when the guard asks. Returns the seconds until the next tick.
fn tick(state: &Arc<AppState>, guard: &mut MemoryPressureGuard, window: &mut ReadingWindow) -> f64 {
    let engine = state.backend.status();
    let footprint = phys_footprint_bytes(None);
    let macos_level = pressure_level();
    let (allocator_level, allocator_fraction) = allocator_pressure(&engine, footprint);
    let previous = window.readings();
    let reading = read_system_memory();
    let system_level = system_pressure_level(reading.as_ref(), &previous);
    let system_thrashing = memory_thrashing(reading.as_ref(), &previous);
    let system_compressor_full = compressor_full(reading.as_ref(), &previous);
    window.add(reading.as_ref());
    let (base_level, _) = combine_pressure(macos_level, allocator_level, allocator_fraction, 1);
    let mut system_abort_level = system_level;
    if system_level >= 4
        && let Some(reading) = reading.as_ref()
        && !system_thrashing
        && !system_compressor_full
    {
        // The abort reads the Mac's supply with the allocator pool counted,
        // because MLX reuses that pool before asking the Mac for more. A
        // system-only CRITICAL that the pool already keeps above the abort
        // floor softens to WARNING for the tracker; trims still act on the
        // free-page reading.
        let pool = u64::try_from(engine.mlx_cache_bytes.unwrap_or(0)).unwrap_or(u64::MAX);
        let (_shed_floor, abort_floor) = mtplx_thermal::system_memory::reading_floors(reading);
        if reading.available_bytes.saturating_add(pool) >= abort_floor {
            system_abort_level = 2;
        }
    }
    let abort_level = base_level.max(system_abort_level);
    let (level, source) = combine_pressure(
        macos_level,
        allocator_level,
        allocator_fraction,
        system_level,
    );
    state.pressure.set_reading(
        level,
        source,
        allocator_fraction,
        reading.as_ref().map(|reading| reading.available_bytes),
    );
    dynamic_ceiling_check(state, &engine);
    // Python only asks the busy signal for WARNING; CRITICAL never defers.
    let busy = if (2..4).contains(&level) {
        engine_busy(state, &engine)
    } else {
        false
    };
    // CRITICAL trims never defer, so the guard's own busy signal is not
    // computed there; the abort tracker still needs to know whether the
    // engine is busy.
    let critical_busy = if abort_level >= 4 {
        engine_busy(state, &engine)
    } else {
        false
    };
    let _streak = state
        .pressure
        .note_critical_tick(abort_level, critical_busy);
    let now = monotonic_seconds();
    let deferred_s = guard.deferred_for_s(now);
    if guard.decide(level, now, busy) {
        let receipt = pressure_receipt(
            state,
            &PressureFacts {
                level,
                source,
                allocator_fraction,
                reading: reading.as_ref(),
                thrashing: system_thrashing,
                compressor_full: system_compressor_full,
                footprint,
                deferred_s,
            },
        );
        state.pressure.record_event(receipt);
    }
    guard_interval_s(system_level)
}

/// The readings and decision inputs of one pressure receipt.
struct PressureFacts<'a> {
    level: u8,
    source: &'a str,
    allocator_fraction: f64,
    reading: Option<&'a SystemMemory>,
    thrashing: bool,
    compressor_full: bool,
    footprint: Option<u64>,
    deferred_s: f64,
}

/// The `pressure_trim` event Python records: the readings that caused the
/// action, the bank receipt, and the trim error when the shrink failed.
fn pressure_receipt(state: &AppState, facts: &PressureFacts<'_>) -> Value {
    let trimmed = trim_for_pressure(state, facts.level);
    let (entries, bytes_after, trim_error) = match trimmed {
        Ok((entries, bytes_after)) => {
            state.pressure.note_ok("pressure_trim");
            (entries, bytes_after, None)
        }
        Err(error) => {
            state.pressure.note_error("pressure_trim", error.clone());
            (0, 0, Some(error))
        }
    };
    let mut receipt = Map::new();
    receipt.insert("action".to_owned(), json!("pressure_trim"));
    receipt.insert("level".to_owned(), json!(facts.level));
    receipt.insert("level_source".to_owned(), json!(facts.source));
    receipt.insert(
        "allocator_fraction".to_owned(),
        json!((facts.allocator_fraction * 1000.0).round() / 1000.0),
    );
    receipt.insert(
        "system_available_bytes".to_owned(),
        json!(facts.reading.map(|reading| reading.available_bytes)),
    );
    receipt.insert("system_thrashing".to_owned(), json!(facts.thrashing));
    receipt.insert(
        "system_compressor_full".to_owned(),
        json!(facts.compressor_full),
    );
    receipt.insert(
        "system_memory".to_owned(),
        facts.reading.map_or(Value::Null, SystemMemory::to_json),
    );
    receipt.insert("phys_footprint_bytes".to_owned(), json!(facts.footprint));
    receipt.insert("bank_entries_evicted".to_owned(), json!(entries));
    receipt.insert("bank_bytes_after".to_owned(), json!(bytes_after));
    receipt.insert("deferred_s".to_owned(), json!(facts.deferred_s));
    if let Some(error) = trim_error {
        receipt.insert("trim_error".to_owned(), json!(error));
        receipt.insert("guard_degraded".to_owned(), json!(true));
    }
    Value::Object(receipt)
}

/// Python's `_memory_pressure_loop`: every 10 s, or every 2 s while the
/// shared machine reads under pressure, publish the readings and trim the
/// bank when the guard asks. `stop` is set on server shutdown.
pub(crate) async fn run(state: Arc<AppState>, mut stop: tokio::sync::watch::Receiver<bool>) {
    let mut guard = MemoryPressureGuard::new();
    let mut window = ReadingWindow::default();
    loop {
        if *stop.borrow() {
            break;
        }
        let tick_state = Arc::clone(&state);
        let mut tick_guard = guard;
        let mut tick_window = window;
        let joined = tokio::task::spawn_blocking(move || {
            let interval = tick(&tick_state, &mut tick_guard, &mut tick_window);
            (interval, tick_guard, tick_window)
        })
        .await;
        let interval = match joined {
            Ok((interval, next_guard, next_window)) => {
                guard = next_guard;
                window = next_window;
                interval
            }
            Err(error) => {
                tracing::warn!(%error, "the memory-pressure guard tick did not finish");
                guard = MemoryPressureGuard::new();
                window = ReadingWindow::default();
                guard_interval_s(1)
            }
        };
        tokio::select! {
            () = tokio::time::sleep(Duration::from_secs_f64(interval)) => {}
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    break;
                }
            }
        }
    }
}

/// The guard's level and source after combining the three probes, Python's
/// selection order:
///
/// * the allocator wins when it reads WARNING or worse and is at least as
///   severe as macOS (ties at WARNING+ blame the allocator, because the
///   allocator accounts for the engine's own footprint);
/// * a macOS warning with no allocator reading is reported as `unknown`
///   (engine steadiness cannot be attested either way);
/// * the whole-machine supply only ever raises the level.
#[must_use]
pub(crate) fn combine_pressure(
    macos_level: u8,
    allocator_level: u8,
    allocator_fraction: f64,
    system_level: u8,
) -> (u8, &'static str) {
    let mut level = macos_level;
    let mut source = "macos";
    if allocator_level >= 2 && allocator_level >= level {
        level = allocator_level;
        source = "allocator";
    } else if level >= 2 && allocator_fraction <= 0.0 {
        source = "unknown";
    }
    if system_level > level {
        level = system_level;
        source = "system_available";
    }
    (level, source)
}

/// Seconds until the next guard check, Python's 10 s loop with a 2 s
/// cadence while the whole machine reads under pressure.
#[must_use]
pub(crate) fn guard_interval_s(system_level: u8) -> f64 {
    if system_level >= 2 { 2.0 } else { 10.0 }
}

/// Why one guard step is degraded: Python's record in
/// `_memory_guard_health`.
#[derive(Debug, Clone, PartialEq)]
struct DegradedStep {
    location: String,
    error: String,
    ts: f64,
}

impl DegradedStep {
    fn to_json(&self) -> Value {
        json!({
            "where": self.location,
            "error": self.error,
            "ts": self.ts,
        })
    }
}

/// The guard's own health: a step that raises is reported until a later
/// check of that step runs cleanly, and the last error stays readable.
#[derive(Debug, Default)]
struct GuardHealth {
    degraded: BTreeMap<String, DegradedStep>,
    errors: u64,
    last_error: Option<DegradedStep>,
}

impl GuardHealth {
    fn note_ok(&mut self, location: &str) {
        self.degraded.remove(location);
    }

    fn note_error(&mut self, location: &str, error: String) {
        let record = DegradedStep {
            location: location.to_owned(),
            error,
            ts: unix_seconds(),
        };
        self.errors = self.errors.saturating_add(1);
        self.last_error = Some(record.clone());
        self.degraded.insert(location.to_owned(), record);
    }

    fn to_json(&self) -> Value {
        let mut degraded: Vec<&DegradedStep> = self.degraded.values().collect();
        degraded.sort_by(|left, right| left.ts.total_cmp(&right.ts));
        json!({
            "guard_degraded": !degraded.is_empty(),
            "degraded": degraded.iter().map(|step| step.to_json()).collect::<Vec<_>>(),
            "errors": self.errors,
            "last_error": self.last_error.as_ref().map_or(Value::Null, DegradedStep::to_json),
        })
    }
}

#[derive(Debug)]
struct PressureInner {
    last_memory_pressure_level: u8,
    last_memory_pressure_source: String,
    last_allocator_fraction: f64,
    last_system_available_bytes: Option<u64>,
    events: VecDeque<Value>,
    health: GuardHealth,
}

impl Default for PressureInner {
    fn default() -> Self {
        Self {
            last_memory_pressure_level: 0,
            last_memory_pressure_source: "macos".to_owned(),
            last_allocator_fraction: 0.0,
            last_system_available_bytes: None,
            events: VecDeque::with_capacity(EVENTS_KEPT),
            health: GuardHealth::default(),
        }
    }
}

/// What one snapshot of the published pressure state carries.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PressureSnapshot {
    /// macOS/allocator/system pressure: 0 unknown, 1 normal, 2 warning, 4 critical.
    pub(crate) level: u8,
    /// `macos`, `allocator`, `system_available` or `unknown`.
    pub(crate) source: String,
    /// MLX's active+cache (plus charged host overhang) over the Metal limit.
    pub(crate) allocator_fraction: f64,
    /// The kernel's supply figure from the last check.
    pub(crate) system_available_bytes: Option<u64>,
    /// The last eight guard actions, oldest first.
    pub(crate) events: Vec<Value>,
    /// Python's `_memory_guard_health` shape.
    pub(crate) health: Value,
}

/// The guard's readings, event ring and degraded-step health. One per
/// server, shared by the background loop and the info routes.
#[derive(Debug, Default)]
pub(crate) struct PressureState {
    inner: Mutex<PressureInner>,
    /// The sustained-critical abort flag the guard arms and requests read.
    abort: Arc<AtomicBool>,
    /// Consecutive CRITICAL busy ticks, Python's `abort_streak`.
    abort_streak: AtomicUsize,
}

impl PressureState {
    /// A fresh state: no reading yet, no events, no degraded steps.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// The shared sustained-critical abort flag. Requests carry a clone of
    /// this to the engine, as Python's requests read
    /// `state.pressure_abort_event`.
    #[must_use]
    pub(crate) fn abort_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.abort)
    }

    /// One guard tick of Python's `_note_critical_pressure_tick`: a CRITICAL
    /// tick with the engine busy extends the streak and arms the flag on the
    /// third; any other tick resets it and clears an armed flag. Returns the
    /// new streak.
    pub(crate) fn note_critical_tick(&self, level: u8, busy: bool) -> usize {
        if level >= 4 && busy {
            let streak = self.abort_streak.fetch_add(1, Ordering::Relaxed) + 1;
            if streak >= PRESSURE_ABORT_TICKS && !self.abort.swap(true, Ordering::Relaxed) {
                self.record_event(json!({
                    "action": "pressure_abort_armed",
                    "level": level,
                    "streak": streak,
                }));
            }
            streak
        } else {
            self.abort_streak.store(0, Ordering::Relaxed);
            if self.abort.swap(false, Ordering::Relaxed) {
                self.record_event(json!({
                    "action": "pressure_abort_cleared",
                    "level": level,
                }));
            }
            0
        }
    }

    /// Publish the readings of one guard tick.
    pub(crate) fn set_reading(
        &self,
        level: u8,
        source: &str,
        allocator_fraction: f64,
        system_available_bytes: Option<u64>,
    ) {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        inner.last_memory_pressure_level = level;
        source.clone_into(&mut inner.last_memory_pressure_source);
        inner.last_allocator_fraction = allocator_fraction;
        inner.last_system_available_bytes = system_available_bytes;
    }

    /// Append one guard action to the 16-entry ring, Python's
    /// `_record_guard_event`. The payload never raises.
    pub(crate) fn record_event(&self, payload: Value) {
        let mut entry = match payload {
            Value::Object(map) => map,
            other => {
                let mut map = Map::new();
                map.insert("detail".to_owned(), other);
                map
            }
        };
        entry.insert("ts".to_owned(), json!(unix_seconds()));
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if inner.events.len() == EVENTS_KEPT {
            inner.events.pop_front();
        }
        inner.events.push_back(Value::Object(entry));
    }

    /// A step ran cleanly, Python's `_note_guard_health(error=None)`.
    pub(crate) fn note_ok(&self, location: &str) {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .health
            .note_ok(location);
    }

    /// A step raised, Python's `_note_guard_health(error)`.
    pub(crate) fn note_error(&self, location: &str, error: impl Into<String>) {
        self.inner
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .health
            .note_error(location, error.into());
    }

    /// The state the info routes publish.
    #[must_use]
    pub(crate) fn snapshot(&self) -> PressureSnapshot {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let events = inner
            .events
            .iter()
            .rev()
            .take(EVENTS_PUBLISHED)
            .rev()
            .cloned()
            .collect();
        PressureSnapshot {
            level: inner.last_memory_pressure_level,
            source: inner.last_memory_pressure_source.clone(),
            allocator_fraction: inner.last_allocator_fraction,
            system_available_bytes: inner.last_system_available_bytes,
            events,
            health: inner.health.to_json(),
        }
    }

    /// Insert Python's pressure fields into a dashboard snapshot body.
    pub(crate) fn write_fields(&self, body: &mut Map<String, Value>) {
        let snapshot = self.snapshot();
        body.insert("memory_pressure_level".to_owned(), json!(snapshot.level));
        body.insert("memory_pressure_source".to_owned(), json!(snapshot.source));
        body.insert(
            "allocator_fraction".to_owned(),
            json!(snapshot.allocator_fraction),
        );
        body.insert(
            "system_available_bytes".to_owned(),
            json!(snapshot.system_available_bytes),
        );
        body.insert("memory_guard_events".to_owned(), json!(snapshot.events));
        body.insert("memory_guard".to_owned(), snapshot.health);
    }

    /// Insert the guard health `/health` carries. Python's health has the
    /// guard health and plan, not the live pressure readings, which belong
    /// to the dashboard snapshot.
    pub(crate) fn write_health_fields(&self, body: &mut Map<String, Value>) {
        let snapshot = self.snapshot();
        body.insert("memory_guard".to_owned(), snapshot.health);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};

    use mtplx_engine::{BankLimits, BankReport, BankStats};
    use tokenizers::Tokenizer;

    use crate::{AppState, Backend, FakeBackend};

    /// The Qwen4 pack the fake-backend tests use, or `None` when it is not
    /// installed (the same skip rule the rest of the server tests use).
    fn pack() -> Option<PathBuf> {
        let pack = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            PathBuf::from,
        );
        mtplx_pack::tokenizer_json_path(&pack)
            .is_ok()
            .then_some(pack)
    }

    /// A server with no bank, over a fake backend.
    fn unbanked() -> Option<Arc<AppState>> {
        let pack = pack()?;
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&pack).ok()?);
        let backend: Arc<dyn Backend> =
            Arc::new(FakeBackend::new(tokenizer, &pack)) as Arc<dyn Backend>;
        AppState::with_backend(&pack, None, backend).ok()
    }

    struct CannedBankState {
        bytes: u64,
        commands: Vec<BankCommand>,
    }

    /// A bank that reports a fixed size and applies each trim to its size, so
    /// the guard's targets and cache-clear timing can be read back.
    struct CannedBank {
        tokenizer: Arc<Tokenizer>,
        status: EngineStatus,
        max_bytes: u64,
        state: Mutex<CannedBankState>,
    }

    impl CannedBank {
        fn commands(&self) -> Vec<BankCommand> {
            self.state
                .lock()
                .expect("the canned bank lock")
                .commands
                .clone()
        }
    }

    impl Backend for CannedBank {
        fn submit(&self, _request: mtplx_engine::Request) -> mtplx_engine::Result<()> {
            Err(mtplx_engine::Error::Stopped)
        }

        fn status(&self) -> EngineStatus {
            self.status.clone()
        }

        fn tokenizer(&self) -> &Arc<Tokenizer> {
            &self.tokenizer
        }

        fn bank(
            &self,
            command: BankCommand,
            _timeout: Duration,
        ) -> mtplx_engine::Result<BankAnswer> {
            let mut state = self.state.lock().expect("the canned bank lock");
            state.commands.push(command.clone());
            match command {
                BankCommand::Report => Ok(BankAnswer::Report {
                    report: Box::new(BankReport {
                        stats: BankStats {
                            entries: 1,
                            bytes: state.bytes,
                            ..BankStats::default()
                        },
                        limits: BankLimits {
                            max_entries: 64,
                            max_bytes: self.max_bytes,
                            per_session_max_bytes: self.max_bytes,
                            per_session_max_entries: 8,
                            idle_ttl_s: None,
                        },
                        entries: Vec::new(),
                        last_lookup: None,
                        ssd_dir: None,
                        ssd_write_only: false,
                    }),
                    ssd: None,
                }),
                BankCommand::Trim {
                    target_bytes,
                    reason,
                    clear_mlx_cache,
                } => {
                    let before = state.bytes;
                    let entries = usize::from(before > target_bytes);
                    state.bytes = before.min(target_bytes);
                    Ok(BankAnswer::Trimmed {
                        reason,
                        entries,
                        bytes_before: before,
                        bytes_after: state.bytes,
                        protected_entries: 0,
                        ssd_writes_cancelled: 0,
                        ssd_error: None,
                        cache_cleared: clear_mlx_cache,
                        cache_error: None,
                    })
                }
                _ => Ok(BankAnswer::NoBank),
            }
        }
    }

    fn canned_with(
        initial_bytes: u64,
        max_bytes: u64,
        configure: impl FnOnce(&mut EngineStatus),
    ) -> Option<(Arc<AppState>, Arc<CannedBank>)> {
        let pack = pack()?;
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&pack).ok()?);
        let mut status: EngineStatus = serde_json::from_value(json!({
            "state": "ready",
            "pack": pack.display().to_string(),
        }))
        .ok()?;
        configure(&mut status);
        let bank = Arc::new(CannedBank {
            tokenizer,
            status,
            max_bytes,
            state: Mutex::new(CannedBankState {
                bytes: initial_bytes,
                commands: Vec::new(),
            }),
        });
        let backend: Arc<dyn Backend> = Arc::clone(&bank) as Arc<dyn Backend>;
        let state = AppState::with_banked_backend(&pack, None, backend).ok()?;
        Some((state, bank))
    }

    fn canned(initial_bytes: u64, max_bytes: u64) -> Option<(Arc<AppState>, Arc<CannedBank>)> {
        canned_with(initial_bytes, max_bytes, |_| {})
    }

    fn engine_status(active_bytes: usize, cache_bytes: usize) -> EngineStatus {
        let gib = 1_u64 << 30;
        serde_json::from_value(json!({
            "state": "ready",
            "pack": "/packs/q",
            "mlx_active_bytes": active_bytes,
            "mlx_cache_bytes": cache_bytes,
            "memory_caps": {
                "applied": true,
                "total_ram_bytes": 160 * gib,
                "memory_limit_bytes": 80 * gib,
                "memory_limit_source": "default",
                "wired_limit_bytes": 0,
                "wired_limit_requested_bytes": null,
                "system_wired_limit_bytes": null,
                "error": null,
            },
        }))
        .expect("a status with memory caps parses")
    }

    #[test]
    fn allocator_pressure_reads_active_plus_cache_against_the_metal_limit() {
        let gib = 1_usize << 30;
        assert_eq!(
            allocator_pressure(&engine_status(70 * gib, 0), None),
            (1, 0.875)
        );
        assert_eq!(allocator_pressure(&engine_status(78 * gib, 0), None).0, 2);
        assert_eq!(allocator_pressure(&engine_status(82 * gib, 0), None).0, 4);
        assert_eq!(
            allocator_pressure(&engine_status(60 * gib, 18 * gib), None).0,
            2
        );
        let no_caps: EngineStatus =
            serde_json::from_value(json!({"state": "ready", "pack": "/packs/q"}))
                .expect("a status without caps parses");
        assert_eq!(allocator_pressure(&no_caps, Some(100 << 30)), (1, 0.0));
    }

    #[test]
    fn a_memory_budget_clamps_the_host_allowance_ram() {
        let gib = 1_u64 << 30;
        let status = engine_status(76 * (1_usize << 30), 0);
        let (without_level, without_fraction) = allocator_pressure(&status, Some(83 * gib));
        assert_eq!(without_level, 1);
        assert!((without_fraction - 76.0 / 80.0).abs() < 1e-12);

        let mut budgeted = status.clone();
        budgeted.memory_budget_bytes = Some(48 * gib);
        let (level, fraction) = allocator_pressure(&budgeted, Some(83 * gib));
        assert_eq!(level, 2);
        assert!((fraction - 79.0 / 80.0).abs() < 1e-12);
        assert!(fraction > without_fraction);

        // The final plan carries the same budget when the status field is
        // absent (a report written before the field existed).
        let mut planned = status;
        planned.memory_plan = Some(mtplx_engine::memory_plan::MemoryPlan {
            available: true,
            total_ram_bytes: 160 * gib,
            memory_budget_bytes: Some(48 * gib),
            ..mtplx_engine::memory_plan::MemoryPlan::default()
        });
        assert_eq!(allocator_pressure(&planned, Some(83 * gib)).0, 2);
    }

    #[test]
    fn the_footprint_raises_the_allocator_reading_it_explains() {
        let gib = 1_u64 << 30;
        let status = engine_status(76 * 1 << 30, 0);
        let (without_level, without_fraction) = allocator_pressure(&status, None);
        let (level, fraction) = allocator_pressure(&status, Some(90 * gib));
        assert_eq!(without_fraction, 76.0 / 80.0);
        assert!(fraction >= without_fraction);
        assert!(level >= without_level);
    }

    #[test]
    fn a_warning_trim_halves_the_bank_then_clears_after_evicting() {
        let Some((state, bank)) = canned(1_000, 2_000) else {
            return;
        };
        let (entries, bytes_after) = trim_for_pressure(&state, 2).expect("the trim runs");
        assert_eq!((entries, bytes_after), (1, 500));
        let commands = bank.commands();
        assert_eq!(commands.len(), 3, "{commands:?}");
        assert!(matches!(commands[0], BankCommand::Report));
        let BankCommand::Trim {
            target_bytes,
            reason,
            clear_mlx_cache,
        } = &commands[1]
        else {
            panic!("the second command is a trim");
        };
        assert_eq!(*target_bytes, 500);
        assert_eq!(*reason, BankTrimReason::MemoryPressureWarning);
        assert!(!*clear_mlx_cache);
        let BankCommand::Trim {
            target_bytes,
            clear_mlx_cache,
            ..
        } = &commands[2]
        else {
            panic!("the third command clears the pool");
        };
        assert_eq!(*target_bytes, 500);
        assert!(*clear_mlx_cache);
    }

    #[test]
    fn an_empty_bank_warning_trim_does_not_clear_the_pool() {
        let Some((state, bank)) = canned(0, 2_000) else {
            return;
        };
        let (entries, bytes_after) = trim_for_pressure(&state, 2).expect("the trim runs");
        assert_eq!((entries, bytes_after), (0, 0));
        let commands = bank.commands();
        assert_eq!(commands.len(), 2, "{commands:?}");
        let BankCommand::Trim {
            target_bytes,
            clear_mlx_cache,
            ..
        } = &commands[1]
        else {
            panic!("the second command is a trim");
        };
        assert_eq!(*target_bytes, 0);
        assert!(!*clear_mlx_cache);
    }

    #[test]
    fn a_critical_trim_empties_the_bank_and_clears_the_pool() {
        let Some((state, bank)) = canned(1_000, 2_000) else {
            return;
        };
        let (entries, bytes_after) = trim_for_pressure(&state, 4).expect("the trim runs");
        assert_eq!((entries, bytes_after), (1, 0));
        let commands = bank.commands();
        assert_eq!(commands.len(), 2, "{commands:?}");
        let BankCommand::Trim {
            target_bytes,
            reason,
            clear_mlx_cache,
        } = &commands[1]
        else {
            panic!("the second command is a trim");
        };
        assert_eq!(*target_bytes, 0);
        assert_eq!(*reason, BankTrimReason::MemoryPressureCritical);
        assert!(*clear_mlx_cache);
    }

    #[test]
    fn a_receipt_carries_pythons_pressure_fields_and_the_bank_receipt() {
        let Some((state, _bank)) = canned(1_000, 2_000) else {
            return;
        };
        let receipt = pressure_receipt(
            &state,
            &PressureFacts {
                level: 4,
                source: "allocator",
                allocator_fraction: 1.02345,
                reading: None,
                thrashing: false,
                compressor_full: false,
                footprint: Some(42),
                deferred_s: 12.5,
            },
        );
        assert_eq!(receipt["action"], "pressure_trim");
        assert_eq!(receipt["level"], 4);
        assert_eq!(receipt["level_source"], "allocator");
        assert_eq!(receipt["allocator_fraction"], 1.023);
        assert_eq!(receipt["system_available_bytes"], Value::Null);
        assert_eq!(receipt["system_memory"], Value::Null);
        assert_eq!(receipt["phys_footprint_bytes"], 42);
        assert_eq!(receipt["bank_entries_evicted"], 1);
        assert_eq!(receipt["bank_bytes_after"], 0);
        assert_eq!(receipt["deferred_s"], 12.5);
        assert!(receipt.get("trim_error").is_none());
        assert_eq!(state.pressure.snapshot().health["guard_degraded"], false);
    }

    #[test]
    fn a_receipt_without_a_bank_still_records_the_action() {
        let Some(state) = unbanked() else {
            return;
        };
        let receipt = pressure_receipt(
            &state,
            &PressureFacts {
                level: 2,
                source: "macos",
                allocator_fraction: 0.5,
                reading: None,
                thrashing: false,
                compressor_full: false,
                footprint: None,
                deferred_s: 0.0,
            },
        );
        assert_eq!(receipt["action"], "pressure_trim");
        assert_eq!(receipt["bank_entries_evicted"], 0);
        assert_eq!(receipt["bank_bytes_after"], 0);
        assert!(receipt.get("trim_error").is_none());
    }

    #[test]
    fn the_dynamic_ceiling_trims_above_its_slack_and_records_the_event() {
        let gib = 1_u64 << 30;
        let plan = mtplx_engine::memory_plan::MemoryPlan {
            available: true,
            usable_bytes: 20 * gib,
            model_weights_bytes: 10 * gib,
            runtime_transients_bytes: 3 * gib,
            bank_floor_bytes: gib,
            bank_idle_max_bytes: 8 * gib,
            ..mtplx_engine::memory_plan::MemoryPlan::default()
        };
        let Some((state, bank)) = canned_with(8 * gib, 48 * gib, |status| {
            status.memory_plan = Some(plan);
            status.session_bank = Some(BankStats {
                entries: 1,
                bytes: 8 * gib,
                ..BankStats::default()
            });
            status.mlx_active_bytes = Some(usize::try_from(14 * gib).expect("active fits"));
            status.mlx_peak_bytes = Some(usize::try_from(14 * gib).expect("peak fits"));
        }) else {
            return;
        };
        dynamic_ceiling_check(&state, &bank.status());
        let commands = bank.commands();
        assert_eq!(commands.len(), 1, "{commands:?}");
        let BankCommand::Trim {
            target_bytes,
            reason,
            clear_mlx_cache,
        } = &commands[0]
        else {
            panic!("the command is a trim");
        };
        assert_eq!(*target_bytes, 7 * gib);
        assert_eq!(*reason, BankTrimReason::DynamicCeiling);
        assert!(!*clear_mlx_cache);
        let snapshot = state.pressure.snapshot();
        assert_eq!(snapshot.events.len(), 1);
        assert_eq!(snapshot.events[0]["action"], "dynamic_ceiling");
        assert_eq!(snapshot.events[0]["ceiling_bytes"], 7 * gib);
        assert_eq!(snapshot.events[0]["bank_entries_evicted"], 1);
        assert_eq!(snapshot.events[0]["bank_bytes_after"], 7 * gib);
        assert_eq!(snapshot.health["guard_degraded"], false);
    }

    #[test]
    fn the_dynamic_ceiling_quietly_leaves_a_bank_within_its_slack() {
        let gib = 1_u64 << 30;
        let plan = mtplx_engine::memory_plan::MemoryPlan {
            available: true,
            usable_bytes: 20 * gib,
            model_weights_bytes: 10 * gib,
            runtime_transients_bytes: 3 * gib,
            bank_floor_bytes: gib,
            bank_idle_max_bytes: 8 * gib,
            ..mtplx_engine::memory_plan::MemoryPlan::default()
        };
        let bank_bytes = 7 * gib + 128 * (1 << 20);
        let Some((state, bank)) = canned_with(bank_bytes, 48 * gib, |status| {
            status.memory_plan = Some(plan);
            status.session_bank = Some(BankStats {
                entries: 1,
                bytes: bank_bytes,
                ..BankStats::default()
            });
            status.mlx_active_bytes = Some(usize::try_from(14 * gib).expect("active fits"));
            status.mlx_peak_bytes = Some(usize::try_from(14 * gib).expect("peak fits"));
        }) else {
            return;
        };
        dynamic_ceiling_check(&state, &bank.status());
        assert!(bank.commands().is_empty());
        assert!(state.pressure.snapshot().events.is_empty());
        assert_eq!(state.pressure.snapshot().health["guard_degraded"], false);
    }

    #[test]
    fn a_warning_acts_on_its_rising_edge_and_waits_out_its_rearm() {
        let mut guard = MemoryPressureGuard::new();
        assert!(guard.decide(2, 100.0, false));
        assert!(!guard.decide(2, 101.0, false));
        assert_eq!(guard.last_action_ts, Some(100.0));
        assert!(!guard.decide(1, 102.0, false));
        assert_eq!(guard.prev_level(), 1);
        assert!(!guard.decide(2, 103.0, false));
    }

    #[test]
    fn a_busy_warning_defers_for_sixty_seconds_then_acts() {
        let mut guard = MemoryPressureGuard::new();
        assert!(guard.decide(2, 100.0, false));
        assert!(!guard.decide(1, 101.0, false));
        assert!(guard.decide(2, 131.0, false));
        assert!(!guard.decide(1, 132.0, false));
        // Re-arm 120 s after the last action, busy: defer.
        assert!(!guard.decide(2, 251.0, true));
        assert!(!guard.decide(2, 310.0, true));
        assert_eq!(guard.deferred_for_s(310.0), 59.0);
        assert!(guard.decide(2, 311.0, true));
        assert_eq!(guard.deferred_for_s(311.0), 0.0);
    }

    #[test]
    fn deferred_seconds_counts_from_the_first_busy_warning() {
        let mut guard = MemoryPressureGuard::new();
        assert!(!guard.decide(2, 10.0, true));
        assert_eq!(guard.deferred_for_s(10.0), 0.0);
        assert_eq!(guard.deferred_for_s(25.25), 15.2);
        assert!(guard.decide(2, 70.0, true));
        assert_eq!(guard.deferred_for_s(70.0), 0.0);
    }

    #[test]
    fn critical_never_defers_and_rearms_like_a_warning() {
        let mut guard = MemoryPressureGuard::new();
        assert!(guard.decide(4, 100.0, true));
        assert!(!guard.decide(4, 101.0, true));
        assert!(guard.decide(4, 220.0, true));
        assert_eq!(guard.prev_level(), 4);
    }

    #[test]
    fn flapping_between_normal_and_warning_waits_thirty_seconds() {
        let mut guard = MemoryPressureGuard::new();
        assert!(guard.decide(2, 100.0, false));
        assert!(!guard.decide(1, 101.0, false));
        assert!(!guard.decide(2, 129.0, false));
        assert!(!guard.decide(1, 130.0, false));
        assert!(guard.decide(2, 131.0, false));
    }

    #[test]
    fn a_deferred_warning_that_recovers_disarms() {
        let mut guard = MemoryPressureGuard::new();
        assert!(!guard.decide(2, 10.0, true));
        assert!(!guard.decide(2, 20.0, true));
        assert!(!guard.decide(1, 21.0, false));
        assert!(!guard.decide(2, 60.0, true));
        assert_eq!(guard.deferred_for_s(60.0), 0.0);
    }

    #[test]
    fn health_keeps_the_last_error_after_a_step_recovers() {
        let state = PressureState::new();
        state.note_error("pressure_trim", "the bank refused");
        let health = state.snapshot().health;
        assert_eq!(health["guard_degraded"], true);
        assert_eq!(health["errors"], 1);
        assert_eq!(health["degraded"][0]["where"], "pressure_trim");
        assert_eq!(state.snapshot().level, 0);
        state.note_ok("pressure_trim");
        let health = state.snapshot().health;
        assert_eq!(health["guard_degraded"], false);
        assert_eq!(health["errors"], 1);
        assert_eq!(health["last_error"]["where"], "pressure_trim");
    }

    #[test]
    fn the_event_ring_keeps_sixteen_and_publishes_the_last_eight() {
        let state = PressureState::new();
        for index in 0..20 {
            state.record_event(json!({"action": "test", "index": index}));
        }
        let snapshot = state.snapshot();
        assert_eq!(snapshot.events.len(), 8);
        assert_eq!(snapshot.events[0]["index"], 12);
        assert_eq!(snapshot.events[7]["index"], 19);
        let inner = state.inner.lock().expect("the lock");
        assert_eq!(inner.events.len(), 16);
        assert!(inner.events[0]["ts"].is_f64());
    }

    #[test]
    fn readings_are_published_under_pythons_names() {
        let state = PressureState::new();
        state.set_reading(2, "system_available", 0.4, Some(3_000_000_000));
        state.note_ok("pressure_trim");
        let mut body = Map::new();
        state.write_fields(&mut body);
        assert_eq!(body["memory_pressure_level"], 2);
        assert_eq!(body["memory_pressure_source"], "system_available");
        assert_eq!(body["allocator_fraction"], 0.4);
        assert_eq!(body["system_available_bytes"], 3_000_000_000_u64);
        assert_eq!(body["memory_guard"]["guard_degraded"], false);
        assert_eq!(body["memory_guard_events"], json!([]));
    }

    #[test]
    fn the_guard_toggle_accepts_only_pythons_false_words() {
        let previous = std::env::var("MTPLX_MEMORY_PRESSURE_GUARD").ok();
        // SAFETY: this test is the only one in this module that changes the
        // variable, and it restores the previous value before returning.
        unsafe { std::env::set_var("MTPLX_MEMORY_PRESSURE_GUARD", "0") };
        assert!(!memory_pressure_guard_enabled());
        // SAFETY: same as above.
        unsafe { std::env::set_var("MTPLX_MEMORY_PRESSURE_GUARD", "OFF") };
        assert!(!memory_pressure_guard_enabled());
        // SAFETY: same as above.
        unsafe { std::env::set_var("MTPLX_MEMORY_PRESSURE_GUARD", "1") };
        assert!(memory_pressure_guard_enabled());
        match previous {
            // SAFETY: same as above; restore the operator's value.
            Some(value) => unsafe { std::env::set_var("MTPLX_MEMORY_PRESSURE_GUARD", value) },
            // SAFETY: same as above.
            None => unsafe { std::env::remove_var("MTPLX_MEMORY_PRESSURE_GUARD") },
        }
    }

    #[test]
    fn pressure_sources_follow_pythons_precedence() {
        assert_eq!(combine_pressure(1, 1, 0.4, 1), (1, "macos"));
        assert_eq!(combine_pressure(2, 2, 0.97, 1), (2, "allocator"));
        assert_eq!(combine_pressure(2, 1, 0.0, 1), (2, "unknown"));
        assert_eq!(combine_pressure(1, 4, 1.0, 2), (4, "allocator"));
        assert_eq!(combine_pressure(2, 2, 0.97, 4), (4, "system_available"));
        assert_eq!(combine_pressure(0, 1, 0.0, 1), (1, "system_available"));
    }

    #[test]
    fn the_cadence_shortens_only_under_system_pressure() {
        assert_eq!(guard_interval_s(1), 10.0);
        assert_eq!(guard_interval_s(2), 2.0);
        assert_eq!(guard_interval_s(4), 2.0);
    }

    #[test]
    fn the_guard_matches_pythons_decision_vectors() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/parity/memory-guard-vectors.json");
        let text = std::fs::read_to_string(&path).expect("the Python guard vectors are present");
        let document: Value = serde_json::from_str(&text).expect("the vectors parse");
        let vectors = document["guard_decide"]["vectors"]
            .as_array()
            .expect("the guard vectors are a list");
        assert!(!vectors.is_empty());
        for vector in vectors {
            let name = vector["name"].as_str().expect("a vector name");
            let params = &vector["params"];
            let mut guard = MemoryPressureGuard::with_limits(
                params["min_retrim_s"].as_f64().expect("min_retrim_s"),
                params["warning_defer_max_s"]
                    .as_f64()
                    .expect("warning_defer_max_s"),
                params["min_edge_spacing_s"]
                    .as_f64()
                    .expect("min_edge_spacing_s"),
            );
            for (index, step) in vector["steps"]
                .as_array()
                .expect("a vector's steps")
                .iter()
                .enumerate()
            {
                let call = &step["call"];
                let level =
                    u8::try_from(call["level"].as_u64().expect("level")).expect("a pressure level");
                let now = call["now"].as_f64().expect("now");
                let busy = call["busy"].as_bool().expect("busy");
                assert_eq!(
                    guard.deferred_for_s(now),
                    step["deferred_for_s_before"]
                        .as_f64()
                        .expect("deferred_for_s_before"),
                    "{name} step {index}: deferred_for_s before decide"
                );
                assert_eq!(
                    guard.decide(level, now, busy),
                    step["trim"].as_bool().expect("trim"),
                    "{name} step {index}: decide"
                );
                let after = &step["state_after"];
                assert_eq!(
                    guard.prev_level,
                    u8::try_from(after["prev_level"].as_u64().expect("prev_level"))
                        .expect("a pressure level"),
                    "{name} step {index}: prev_level"
                );
                assert_eq!(
                    guard.last_action_ts,
                    after["last_action_ts"].as_f64(),
                    "{name} step {index}: last_action_ts"
                );
                assert_eq!(
                    guard.action_owed,
                    after["action_owed"].as_bool().expect("action_owed"),
                    "{name} step {index}: action_owed"
                );
                assert_eq!(
                    guard.defer_since,
                    after["defer_since"].as_f64(),
                    "{name} step {index}: defer_since"
                );
                assert_eq!(
                    guard.deferred_for_s(now),
                    after["deferred_for_s_at_now"]
                        .as_f64()
                        .expect("deferred_for_s_at_now"),
                    "{name} step {index}: deferred_for_s after decide"
                );
            }
        }
    }

    #[test]
    fn the_receipt_rounding_matches_pythons_round_to_one_decimal() {
        assert_eq!(round_tenth(0.05), 0.1);
        assert_eq!(round_tenth(0.35), 0.3);
        assert_eq!(round_tenth(15.25), 15.2);
    }

    #[test]
    fn the_pressure_abort_tracker_matches_pythons_vectors() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/parity/memory-guard-vectors.json");
        let text = std::fs::read_to_string(&path).expect("the Python guard vectors are present");
        let document: Value = serde_json::from_str(&text).expect("the vectors parse");
        let vectors = document["critical_pressure_tracker"]["vectors"]
            .as_array()
            .expect("the tracker vectors are a list");
        assert!(!vectors.is_empty());
        for vector in vectors {
            let name = vector["name"].as_str().expect("a vector name");
            let state = PressureState::new();
            if name == "preexisting_event_is_cleared_by_normal_tick" {
                state.abort.store(true, Ordering::Relaxed);
            }
            let mut streak = 0_usize;
            for (index, step) in vector["steps"]
                .as_array()
                .expect("a vector's steps")
                .iter()
                .enumerate()
            {
                let before_events = {
                    let inner = state.inner.lock().expect("the state lock");
                    inner.events.len()
                };
                assert_eq!(
                    state.abort.load(Ordering::Relaxed),
                    step["abort_requested_before"]
                        .as_bool()
                        .expect("abort_requested_before"),
                    "{name} step {index}: armed before"
                );
                assert_eq!(
                    streak,
                    usize::try_from(step["streak_before"].as_u64().expect("streak_before"))
                        .expect("a streak"),
                    "{name} step {index}: streak before"
                );
                let call = &step["call"];
                let level =
                    u8::try_from(call["level"].as_u64().expect("level")).expect("a pressure level");
                let busy = call["busy"].as_bool().expect("busy");
                streak = state.note_critical_tick(level, busy);
                assert_eq!(
                    streak,
                    usize::try_from(step["streak_after"].as_u64().expect("streak_after"))
                        .expect("a streak"),
                    "{name} step {index}: streak after"
                );
                assert_eq!(
                    state.abort.load(Ordering::Relaxed),
                    step["abort_requested_after"]
                        .as_bool()
                        .expect("abort_requested_after"),
                    "{name} step {index}: armed after"
                );
                let actual: Vec<Value> = {
                    let inner = state.inner.lock().expect("the state lock");
                    inner
                        .events
                        .iter()
                        .skip(before_events)
                        .map(|event| {
                            let mut object = event.as_object().expect("an event object").clone();
                            object.remove("ts");
                            Value::Object(object)
                        })
                        .collect()
                };
                let expected = step["new_events"].as_array().expect("new_events").clone();
                assert_eq!(actual, expected, "{name} step {index}: events");
            }
        }
    }
}
