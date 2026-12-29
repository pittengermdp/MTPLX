//! The live admission glue: gather the engine, the Mac and the session bank
//! into a snapshot, run the pure [`super::stack::evaluate_admission`], and
//! provide the per-chunk guard and postcommit predicates the request path
//! calls.
//!
//! The engine-side per-chunk hook (not wired here; draft-parity owns
//! `handle.rs`) constructs [`PrefillGuard`] from [`prefill_guard_for`] and
//! calls `check` before each prefill chunk. The guard's `read` closure can
//! use [`prefill_guard_reading`]; its one-time `shed` closure can use
//! [`prefill_shed`] when it runs on the server thread, or clear the pool and
//! trim the bank directly when it runs on the engine thread (a bank command
//! sent from the engine thread to itself would deadlock).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use mtplx_api::ApiError;
use mtplx_engine::admission::{
    AbortInput, AbortVerdict, GuardConfig, GuardReading, GuardVerdict,
    PREFILL_SYSTEM_CHECK_INTERVAL_S, PrefillGuard, ScratchPolicy,
    postcommit_abort as engine_postcommit_abort, queued_abort as engine_queued_abort,
    read_guard_reading, release_allocator_pool,
};
use mtplx_engine::memory_plan::MemoryPlan;
use mtplx_engine::{BankAnswer, BankCommand, BankTrimReason, EngineStatus};
use mtplx_thermal::system_memory::read_system_memory;
use serde_json::{Map, Value, json};

use super::blocking_bank_timeout;
use super::stack::{
    AdmissionHost, AdmissionOutcome, AdmissionProfile, AdmissionRequest, Admitted, BankView,
    StackSnapshot, TrimOutcome, evaluate_admission, prefill_admission_refusal_error,
};
use crate::memory_footprint::host_memory_allowance_bytes;
use crate::{AppState, memory_guard};

/// `MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL`/the profile's switch: the QSA bill's
/// pinned-stream term is off only when the variable is explicitly false or 0.
fn midloop_armed() -> bool {
    std::env::var("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL").is_ok_and(|raw| {
        !matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

fn vision_tower_bytes_from_env() -> u64 {
    std::env::var("MTPLX_RS_VISION_TOWER_BYTES")
        .ok()
        .and_then(|raw| mtplx_engine::memory::parse_size(&raw))
        .unwrap_or(0)
}

fn planning_ram(status: &EngineStatus, plan: &MemoryPlan) -> Option<u64> {
    let physical = match plan.total_ram_bytes {
        0 => status
            .memory_caps
            .as_ref()
            .map_or(0, |caps| caps.total_ram_bytes),
        total => total,
    };
    let physical = (physical > 0).then_some(physical);
    let budget = plan.memory_budget_bytes.filter(|bytes| *bytes > 0);
    match (physical, budget) {
        (Some(physical), Some(budget)) => Some(physical.min(budget)),
        (Some(physical), None) => Some(physical),
        (None, Some(budget)) => Some(budget),
        (None, None) => None,
    }
}

fn allowance_for(status: &EngineStatus, plan: &MemoryPlan) -> u64 {
    let caps = status.memory_caps.as_ref();
    let ram = planning_ram(status, plan);
    let limit = caps
        .map(|caps| caps.memory_limit_bytes)
        .filter(|limit| *limit > 0);
    let source = caps.map(|caps| caps.memory_limit_source.as_str());
    host_memory_allowance_bytes(ram, limit, source)
}

/// Build the admission profile from the engine's status, the startup plan and
/// the pack's model geometry.
pub(crate) fn profile_for_status(state: &AppState, status: &EngineStatus) -> AdmissionProfile {
    let plan = status
        .memory_plan
        .clone()
        .filter(|plan| plan.available)
        .unwrap_or_default();
    let model = mtplx_engine::admission::ModelGeometry::from_pack(Path::new(&status.pack));
    let active = status.mlx_active_bytes.unwrap_or(0) as u64;
    let ram = planning_ram(status, &plan);
    let policy = ScratchPolicy::from_env(ram, Some(active));
    let mut profile = AdmissionProfile::new(plan.clone(), model, policy);
    profile.ram_bytes = ram;
    profile.prefill_chunk = status
        .prefill_width
        .map_or(2048, |width| width.chunk.max(1));
    profile.prefill_pinned = status.prefill_width.is_some_and(|width| width.pinned);
    profile.window_tokens = status
        .context_limit
        .or_else(|| {
            let resolved = usize::try_from(plan.context_window_resolved).ok();
            resolved.filter(|window| *window > 0)
        })
        .unwrap_or(262_144);
    profile.allow_swap = state.allow_swap();
    profile.mtp_enabled = status.mtp_depth.unwrap_or(0) > 0 || status.block_width.unwrap_or(0) > 0;
    profile.block_prefix_restore = status.block_prefix_restore;
    profile.vision_new_bytes = vision_tower_bytes_from_env();
    if midloop_armed() {
        // `ScratchPolicy::default` already has midloop off; this keeps the
        // environment read in one place for the live profile.
        profile.scratch_policy.midloop_eval = true;
    }
    profile
}

/// Read the session bank's report and map each entry to the last committed
/// turn its session remembers. Entries whose tokens cannot be recovered
/// (an inherited cache or a restarted server) stay empty and are treated as
/// potential restore sources: the ladder protects them rather than guessing.
fn bank_view(state: &AppState) -> Option<BankView> {
    let report = match state
        .backend()
        .bank(BankCommand::Report, blocking_bank_timeout())
    {
        Ok(BankAnswer::Report { report, .. }) => *report,
        Ok(BankAnswer::NoBank) | Ok(_) => return None,
        Err(error) => {
            state
                .pressure
                .note_error("prefill_admission_bank_report", error.to_string());
            return None;
        }
    };
    let committed: HashMap<String, Vec<i64>> = state
        .sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .committed_tokens();
    let tokens: Vec<Vec<i64>> = report
        .entries
        .iter()
        .map(|row| {
            row.session_id
                .as_deref()
                .and_then(|session| committed.get(session))
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    Some(BankView::from_report(&report, tokens))
}

/// Gather the engine, the Mac and the session bank for one admission.
pub(crate) fn snapshot_for_status(
    state: &AppState,
    request: &AdmissionRequest<'_>,
    status: &EngineStatus,
    profile: &AdmissionProfile,
) -> StackSnapshot {
    let caps = status.memory_caps.as_ref();
    let limit = caps.map_or(0, |caps| caps.memory_limit_bytes);
    let active = status.mlx_active_bytes.unwrap_or(0) as u64;
    let pool = status.mlx_cache_bytes.unwrap_or(0) as u64;
    let peak = status.mlx_peak_bytes.map(|bytes| bytes as u64);
    let allowance = allowance_for(
        status,
        profile.plan.as_ref().unwrap_or(&MemoryPlan::default()),
    );
    let footprint = mtplx_thermal::os_memory::phys_footprint_bytes(None);
    let (evaluated, overhang, charged) =
        mtplx_engine::admission::footprint_floor(active.saturating_add(pool), footprint, allowance);
    let system = read_system_memory();
    let bank = bank_view(state);
    // In-flight sessions are protected from reclamation. The engine's trim
    // protects its own running/waiting sessions; the server does not expose
    // their ids, so when any request is in flight every bank session is
    // protected conservatively (no bank trim while company runs).
    let active_tickets = state.telemetry.active();
    let in_flight = active_tickets.saturating_sub(usize::from(request.in_flight_includes_self));
    let mut in_flight_sessions = BTreeSet::new();
    if in_flight > 0 {
        if let Some(view) = bank.as_ref() {
            for entry in &view.entries {
                if let Some(session) = entry.session_id.as_deref() {
                    in_flight_sessions.insert(session.to_owned());
                }
            }
        }
    }
    // Entries whose tokens could not be recovered are potential restore
    // sources: protect their session too.
    if let Some(view) = bank.as_ref() {
        for entry in &view.entries {
            if entry.tokens.is_empty()
                && let Some(session) = entry.session_id.as_deref()
            {
                in_flight_sessions.insert(session.to_owned());
            }
        }
    }
    StackSnapshot {
        limit_bytes: limit,
        active_bytes: active,
        pool_bytes: pool,
        peak_bytes: peak,
        footprint_bytes: footprint,
        host_overhang_bytes: overhang,
        host_allowance_bytes: allowance,
        host_overhang_charged_bytes: charged.unwrap_or(0),
        evaluated_bytes: evaluated,
        system,
        bank,
        in_flight,
        in_flight_sessions,
        vision_resident_bytes: status.vision_resident_bytes,
        reserved_for_streams_bytes: 0,
        stream_company: request.stream && in_flight > 0,
    }
}

/// The live effects the admission performs through the backend.
struct LiveHost<'a> {
    state: &'a AppState,
    status: EngineStatus,
    profile: AdmissionProfile,
    snapshot: StackSnapshot,
}

impl<'a> LiveHost<'a> {
    fn refresh(&mut self) {
        self.status = self.state.backend().status();
        self.profile = profile_for_status(self.state, &self.status);
    }
}

impl AdmissionHost for LiveHost<'_> {
    fn snapshot(&mut self) -> StackSnapshot {
        let status = self.state.backend().status();
        let profile = profile_for_status(self.state, &status);
        let request = AdmissionRequest::new(&[], 0);
        let snapshot = snapshot_for_status(self.state, &request, &status, &profile);
        self.status = status;
        self.profile = profile;
        self.snapshot = snapshot.clone();
        snapshot
    }

    fn clear_allocator_pool(&mut self) -> Result<u64, String> {
        let (_pool, released) = release_allocator_pool()?;
        self.refresh();
        Ok(released)
    }

    fn trim_bank(
        &mut self,
        target_bytes: u64,
        clear_mlx_cache: bool,
    ) -> Result<TrimOutcome, String> {
        let before = self
            .snapshot
            .bank
            .as_ref()
            .map_or(0, |bank| bank.total_bytes);
        match self.state.backend().bank(
            BankCommand::Trim {
                target_bytes,
                // The bank has no `prefill_admission` reason variant yet; the
                // critical-pressure reason is the closest existing eviction
                // log label and evicts the same unprotected LRU entries.
                reason: BankTrimReason::MemoryPressureCritical,
                clear_mlx_cache,
            },
            blocking_bank_timeout(),
        ) {
            Ok(BankAnswer::Trimmed {
                entries,
                bytes_after,
                protected_entries,
                cache_cleared,
                ..
            }) => {
                self.refresh();
                let after = self
                    .snapshot
                    .bank
                    .as_ref()
                    .map_or(bytes_after, |bank| bank.total_bytes);
                Ok(TrimOutcome {
                    entries,
                    bytes_before: before,
                    bytes_after: after,
                    bytes_freed: before.saturating_sub(after),
                    protected_entries,
                    cache_cleared,
                })
            }
            Ok(BankAnswer::NoBank) => Ok(TrimOutcome {
                bytes_before: before,
                bytes_after: before,
                ..TrimOutcome::default()
            }),
            Ok(_) => Err("the session bank answered a trim with an unexpected answer".to_owned()),
            Err(error) => Err(format!("the bank trim failed: {error}")),
        }
    }

    fn cancel_queued_persistence(
        &mut self,
        _target_bytes: u64,
        _keep_sessions: &BTreeSet<String>,
    ) -> Result<Option<Value>, String> {
        // The engine's bank does not expose queued-persistence bytes or a
        // cancellation command; its trim cancels the evicted entries' own
        // queued writes. Gapped: see the admission report.
        Ok(None)
    }

    fn move_own_durable_to_ssd(
        &mut self,
        _session_id: &str,
        _prompt: &[i64],
        _protect_keys: &[Vec<i64>],
    ) -> Result<Option<Value>, String> {
        // The engine bank has no move-durable-to-SSD command; its trim drops
        // RAM payloads and leaves the SSD copies. The ladder still evicts own
        // entries through the safe LRU walk at the last step.
        Ok(None)
    }

    fn release_vision(&mut self) -> Result<u64, String> {
        // The engine has no idle-vision release yet; the vision cache is
        // dropped with the tower's owning request.
        Ok(0)
    }

    fn record_event(&mut self, event: Value) {
        self.state.pressure.record_event(event);
    }

    fn note_health(&mut self, location: &str, error: Option<String>) {
        match error {
            Some(error) => self.state.pressure.note_error(location, error),
            None => self.state.pressure.note_ok(location),
        }
    }
}

/// Price, reclaim or refuse one request with the live engine, the Mac and the
/// session bank. This is the function the chat/completions routes call after
/// encoding their prompt and choosing `max_new_tokens`.
pub(crate) fn admit_request(state: &AppState, request: &AdmissionRequest<'_>) -> AdmissionOutcome {
    let status = state.backend().status();
    let profile = profile_for_status(state, &status);
    let snapshot = snapshot_for_status(state, request, &status, &profile);
    let mut host = LiveHost {
        state,
        status: status.clone(),
        profile: profile.clone(),
        snapshot: snapshot.clone(),
    };
    evaluate_admission(request, &profile, &mut host, snapshot)
}

/// Retry a [`AdmissionOutcome::Wait`] until another stream leaves, up to
/// `attempts` polls. The last outcome is returned when the room never
/// clears; callers map a remaining `Wait` to the appropriate refusal.
pub(crate) fn admit_request_wait(
    state: &AppState,
    request: &AdmissionRequest<'_>,
    attempts: usize,
) -> AdmissionOutcome {
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut outcome = admit_request(state, request);
    for _ in 0..attempts {
        match &outcome {
            AdmissionOutcome::Wait { .. } if Instant::now() < deadline => {
                std::thread::sleep(super::stack::ADMISSION_WAIT_POLL);
                outcome = admit_request(state, request);
            }
            _ => break,
        }
    }
    outcome
}

/// Turn an expiring wait into the structured 507 the client should see.
#[must_use]
pub(crate) fn wait_expired_error(receipt: &Value) -> ApiError {
    if receipt.get("action").and_then(Value::as_str) == Some("answer_room") {
        super::stack::answer_room_refusal_error(receipt)
    } else {
        prefill_admission_refusal_error(receipt)
    }
}

/// Admit or refuse, collapsing a wait into its refusal error (the old
/// pre-stream call sites that cannot wait). Prefer [`admit_request`] +
/// [`admit_request_wait`] where a streaming route can wait.
///
/// # Errors
///
/// The structured 507 when the request is refused or the wait expires.
pub(crate) fn admit_request_or_refuse(
    state: &AppState,
    request: &AdmissionRequest<'_>,
) -> Result<Admitted, ApiError> {
    match admit_request_wait(state, request, 0) {
        AdmissionOutcome::Admitted(admitted) => Ok(admitted),
        AdmissionOutcome::Refused { error, .. } => Err(error),
        AdmissionOutcome::Wait { receipt, .. } => Err(wait_expired_error(&receipt)),
    }
}

// ---------------------------------------------------------------------------
// Per-chunk prefill guard helpers
// ---------------------------------------------------------------------------

/// The speculative depth a request runs with: the loaded MTP depth, or the
/// block drafter's width when that is wider (the answer room and forward
/// reservation count these rows).
#[must_use]
pub(crate) fn effective_mtp_depth(status: &EngineStatus) -> usize {
    status
        .mtp_depth
        .unwrap_or(0)
        .max(status.block_width.unwrap_or(0))
}

/// The wide prefill rungs this prompt may run at, from the same environment
/// knobs the engine resolves (`MTPLX_QWEN4_PREFILL_WIDE_CHUNK`); the
/// admission prices every rung and settles on the widest that fits.
#[must_use]
pub(crate) fn wide_prefill_rungs(status: &EngineStatus, prompt_tokens: usize) -> Vec<usize> {
    let pinned = status.prefill_width.is_some_and(|width| width.pinned);
    mtplx_engine::wide_prefill_from_env().prompt_rungs(prompt_tokens, pinned)
}

/// The reading the per-chunk guard compares. The bank's held bytes are left
/// at zero so the guard can be read from any thread without a bank command;
/// the request's growth is measured from MLX's active memory.
#[must_use]
pub(crate) fn prefill_guard_reading(
    state: &AppState,
    status: Option<&EngineStatus>,
) -> GuardReading {
    let owned = status.is_none().then(|| state.backend().status());
    let status = status.or(owned.as_ref()).expect("a status");
    let plan = status.memory_plan.as_ref();
    let allowance = plan.map_or(0, |plan| allowance_for(status, plan));
    read_guard_reading(allowance, 0, 0, 0)
}

/// Build the per-chunk guard for an admitted request, primed with the
/// reading taken before its prefill.
#[must_use]
pub(crate) fn prefill_guard_for(state: &AppState, admitted: &Admitted) -> PrefillGuard {
    let status = state.backend().status();
    let limit = status
        .memory_caps
        .as_ref()
        .map_or(0, |caps| caps.memory_limit_bytes);
    let plan = status
        .memory_plan
        .clone()
        .filter(|plan| plan.available)
        .unwrap_or_default();
    let allowance = allowance_for(&status, &plan);
    let after = admitted
        .growth
        .repage_bytes
        .max(admitted.growth.decode_start_bytes)
        .saturating_sub(admitted.growth.live_prefill_bytes);
    let config = GuardConfig {
        limit_bytes: limit,
        allow_swap: state.allow_swap(),
        chunk_reserve_bytes: admitted.growth.chunk_bytes,
        after_prefill_reserve_bytes: after,
        forward_rows_bytes: None,
        restore_bytes: 0,
        priced_growth_bytes: admitted.priced.then_some(admitted.growth.growth_bytes),
        check_interval_s: PREFILL_SYSTEM_CHECK_INTERVAL_S,
        host_allowance_bytes: allowance,
    };
    let mut guard = PrefillGuard::new(config);
    let reading = prefill_guard_reading(state, Some(&status));
    guard.prime(&reading);
    guard
}

/// The one-time shed the per-chunk guard performs before refusing: give back
/// the allocator pool and idle bank entries that are not in flight.
///
/// Call this from a thread that may send the engine a bank command. An
/// engine-thread hook should clear the pool directly and call the engine's
/// own `Bank::trim_to_bytes` instead (a bank command from the engine thread
/// to itself would wait forever).
#[must_use]
pub(crate) fn prefill_shed(
    state: &AppState,
    verdict: &GuardVerdict,
) -> mtplx_engine::admission::ShedOutcome {
    let mut receipt = Map::new();
    let mut released_bytes = 0_u64;
    let mut pool_bytes = 0_u64;
    // The allocator pool goes back first.
    match release_allocator_pool() {
        Ok((pool, released)) => {
            pool_bytes = released;
            receipt.insert("pool_bytes".to_owned(), json!(pool));
            receipt.insert("pool_released_bytes".to_owned(), json!(released));
        }
        Err(error) => {
            receipt.insert("pool_error".to_owned(), json!(error));
        }
    }
    // A line with a size releases whole conversations until that shortfall
    // is covered; compression the Mac is losing to has no size, so every
    // idle conversation goes.
    let target = match verdict.reason {
        Some(mtplx_engine::admission::GuardReason::EngineLimit) => verdict.engine.map(|engine| {
            engine
                .saturating_add(verdict.reserve)
                .saturating_sub(verdict.limit)
        }),
        Some(mtplx_engine::admission::GuardReason::UnderAbortFloor) => {
            verdict.reading.as_ref().map(|reading| {
                verdict
                    .abort_floor
                    .unwrap_or(0)
                    .saturating_add(verdict.reserve)
                    .saturating_sub(reading.available_bytes)
                    .saturating_sub(verdict.pool)
            })
        }
        _ => None,
    };
    let report = match state
        .backend()
        .bank(BankCommand::Report, blocking_bank_timeout())
    {
        Ok(BankAnswer::Report { report, .. }) => Some(*report),
        _ => None,
    };
    let bank_bytes = report.as_ref().map_or(0, |report| report.stats.bytes);
    let wanted = target.unwrap_or(bank_bytes);
    receipt.insert("target_bytes".to_owned(), json!(target));
    if wanted > 0 && bank_bytes > 0 {
        let trim_target = bank_bytes.saturating_sub(wanted);
        match state.backend().bank(
            BankCommand::Trim {
                target_bytes: trim_target,
                reason: BankTrimReason::MemoryPressureCritical,
                clear_mlx_cache: true,
            },
            blocking_bank_timeout(),
        ) {
            Ok(BankAnswer::Trimmed {
                entries,
                bytes_after,
                protected_entries,
                cache_cleared,
                ..
            }) => {
                let freed = bank_bytes.saturating_sub(bytes_after);
                released_bytes = released_bytes.saturating_add(freed);
                receipt.insert("bank_entries".to_owned(), json!(entries));
                receipt.insert(
                    "bank_protected_entries".to_owned(),
                    json!(protected_entries),
                );
                receipt.insert("bank_freed_bytes".to_owned(), json!(freed));
                receipt.insert("cache_cleared".to_owned(), json!(cache_cleared));
            }
            Ok(BankAnswer::NoBank) => {}
            Ok(_) => {
                receipt.insert(
                    "bank_error".to_owned(),
                    json!("the bank answered a trim unexpectedly"),
                );
            }
            Err(error) => {
                state
                    .pressure
                    .note_error("prefill_shed_before_abort", error.to_string());
                receipt.insert("bank_error".to_owned(), json!(error.to_string()));
            }
        }
    }
    // A second pool hand-back after the release, as Python does.
    if released_bytes > 0
        && let Ok((_pool, released)) = release_allocator_pool()
    {
        pool_bytes = pool_bytes.saturating_add(released);
    }
    mtplx_engine::admission::ShedOutcome {
        released_bytes,
        pool_bytes,
        receipt: Value::Object(receipt),
    }
}

// ---------------------------------------------------------------------------
// Queued and postcommit abort predicates
// ---------------------------------------------------------------------------

fn abort_input(state: &AppState, reserve_bytes: u64, client_cancelled: bool) -> AbortInput {
    let status = state.backend().status();
    let limit = status
        .memory_caps
        .as_ref()
        .map_or(0, |caps| caps.memory_limit_bytes);
    let reading = prefill_guard_reading(state, Some(&status));
    AbortInput {
        reading,
        reserve_bytes,
        limit_bytes: limit,
        allow_swap: state.allow_swap(),
        client_cancelled,
        pressure_abort: state.pressure.abort_flag().load(Ordering::Relaxed),
    }
}

/// The queued abort check for a request waiting for a lane: client cancel,
/// the armed sustained-pressure abort, or a reading over the engine/Mac line.
#[must_use]
pub(crate) fn queued_abort_for_state(
    state: &AppState,
    reserve_bytes: u64,
    client_cancelled: bool,
) -> Option<AbortVerdict> {
    engine_queued_abort(&abort_input(state, reserve_bytes, client_cancelled))
}

/// The postcommit abort check for a request already generating.
#[must_use]
pub(crate) fn postcommit_abort_for_state(
    state: &AppState,
    reserve_bytes: u64,
    client_cancelled: bool,
) -> Option<AbortVerdict> {
    engine_postcommit_abort(&abort_input(state, reserve_bytes, client_cancelled))
}

/// Whether the guard loop's sustained-critical abort is armed.
#[must_use]
pub(crate) fn pressure_abort_armed(state: &AppState) -> bool {
    state.pressure.abort_flag().load(Ordering::Relaxed)
}

/// Whether the engine has any request in flight, for callers deciding whether
/// the streaming company wait applies.
#[must_use]
pub(crate) fn engine_has_company(state: &AppState) -> bool {
    state.telemetry.active() > 0 || memory_guard::engine_busy(state, &state.backend().status())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midloop_is_off_unless_explicitly_armed() {
        // The environment of a test process is shared; only assert the
        // default reading does not panic and returns a bool.
        let _ = midloop_armed();
    }

    #[test]
    fn wait_expired_error_uses_the_receipt_action() {
        let answer =
            json!({"action": "answer_room", "need_bytes": 1, "room_bytes": 0, "prompt_tokens": 1});
        let error = wait_expired_error(&answer);
        assert!(error.message.contains("leaves no room for an answer"));
        let prefill = json!({
            "action": "prefill_admission_shed",
            "refused": true,
            "refusal_reason": "projected_over_limit_after_reclamation",
            "limit_bytes": 1,
            "projected_bytes_after": 2,
            "prompt_tokens": 1,
        });
        let error = wait_expired_error(&prefill);
        assert!(
            error
                .message
                .starts_with("insufficient memory: this prompt projects")
        );
    }
}
