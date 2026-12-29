//! Python's pre-stream memory-short refusal (`_reject_memory_short_before_stream`).
//!
//! The prefill admission outside a request can refuse a prompt the Mac has
//! no room for before any stream opens: when nothing is running and even the
//! memory this engine could give back leaves less free than the abort floor,
//! the request is answered with a structured 507 and a
//! `memory_refused_before_stream` guard event.


mod live;
mod stack;

pub(crate) use live::{
    admit_request, admit_request_or_refuse, admit_request_wait, effective_mtp_depth,
    engine_has_company, postcommit_abort_for_state, prefill_guard_for, prefill_guard_reading,
    prefill_shed, pressure_abort_armed, queued_abort_for_state, wait_expired_error,
    wide_prefill_rungs,
};
pub(crate) use stack::{
    ADMISSION_WAIT_ATTEMPTS, AdmissionHost, AdmissionOutcome, AdmissionProfile, AdmissionRequest,
    Admitted, BankEntry, BankView, RestorePlan, StackSnapshot, TrimOutcome,
    answer_room_refusal_error, evaluate_admission, plan_restore, prefill_admission_refusal_error,
    prefill_admission_refusal_message, prefill_system_abort_error, safe_trim_plan,
};

/// How long one session-bank command may take before the admission gives up
/// on it (the server's other bank callers use the same bound).
pub(crate) const fn blocking_bank_timeout() -> std::time::Duration {
    std::time::Duration::from_secs(5)
}

use mtplx_api::ApiError;
use mtplx_engine::EngineStatus;
use mtplx_thermal::system_memory::{SystemMemory, admission_floors, read_system_memory};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::memory_guard::engine_busy;

/// The environment switch Python's `_prefill_admission_shed_enabled` reads.
const ADMISSION_SHED_ENV: &str = "MTPLX_PREFILL_ADMISSION_SHED";

/// A pre-stream refusal: the 507 and the guard event it records.
pub(crate) struct Refusal {
    pub(crate) error: ApiError,
    pub(crate) receipt: Value,
}

/// Python's `_prefill_admission_shed_enabled`: on unless the variable names a
/// false value.
#[must_use]
pub(crate) fn prefill_admission_shed_enabled() -> bool {
    !matches!(
        std::env::var(ADMISSION_SHED_ENV)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "off" | "false" | "no"
    )
}

/// The system-memory shortfall receipt for one reading, or `None` when the
/// request is not refused. Qwen4's runtime has no idle-vision term, the
/// engine's idle temporary pool is not retained between requests, and its
/// bank keeps queued SSD snapshots in the bank bytes, so those reclaimable
/// terms are zero as Python reports them on this runtime.
fn refusal_for(
    reading: &SystemMemory,
    engine: &EngineStatus,
    prompt_tokens: usize,
    enabled: bool,
    allow_swap: bool,
) -> Option<Refusal> {
    if !enabled || allow_swap {
        return None;
    }
    let limit = engine
        .memory_caps
        .as_ref()
        .map_or(0, |caps| caps.memory_limit_bytes);
    if limit == 0 {
        return None;
    }
    if engine.mlx_active_bytes.unwrap_or(0) == 0 {
        return None;
    }
    let allocator_pool_bytes = u64::try_from(engine.mlx_cache_bytes.unwrap_or(0)).unwrap_or(0);
    let session_bank_bytes = engine.session_bank.as_ref().map_or(0, |bank| bank.bytes);
    let queued_persistence_bytes = 0_u64;
    let idle_vision_tower_bytes = 0_u64;
    let idle_temporaries_bytes = 0_u64;
    let reclaimable = allocator_pool_bytes
        .saturating_add(session_bank_bytes)
        .saturating_add(queued_persistence_bytes)
        .saturating_add(idle_vision_tower_bytes)
        .saturating_add(idle_temporaries_bytes);
    let (_shed_floor, abort_floor) = admission_floors(reading, 0);
    if reading.available_bytes.saturating_add(reclaimable) >= abort_floor {
        return None;
    }
    let mut receipt = Map::new();
    receipt.insert("action".to_owned(), json!("memory_refused_before_stream"));
    receipt.insert(
        "refusal_reason".to_owned(),
        json!("system_memory_short_before_request"),
    );
    receipt.insert("prompt_tokens".to_owned(), json!(prompt_tokens));
    receipt.insert(
        "system_available_bytes".to_owned(),
        json!(reading.available_bytes),
    );
    receipt.insert("system_abort_floor_bytes".to_owned(), json!(abort_floor));
    receipt.insert(
        "allocator_pool_bytes".to_owned(),
        json!(allocator_pool_bytes),
    );
    receipt.insert("session_bank_bytes".to_owned(), json!(session_bank_bytes));
    receipt.insert(
        "queued_persistence_bytes".to_owned(),
        json!(queued_persistence_bytes),
    );
    receipt.insert(
        "idle_vision_tower_bytes".to_owned(),
        json!(idle_vision_tower_bytes),
    );
    receipt.insert(
        "idle_temporaries_bytes".to_owned(),
        json!(idle_temporaries_bytes),
    );
    receipt.insert("system_memory".to_owned(), reading.to_json());

    let mut memory = receipt.clone();
    memory.remove("action");
    memory.remove("system_memory");
    let gib = 1_073_741_824.0_f64;
    let available = reading.available_bytes as f64 / gib;
    let abort = abort_floor as f64 / gib;
    let message = format!(
        "insufficient memory: the other apps on this Mac leave {available:.1} GiB free, \
         under the {abort:.1} GiB this Mac must keep free, before this prompt ({prompt_tokens} \
         tokens) adds anything, and nothing this engine holds would make up the difference. \
         Close some apps (another model or engine that is still loaded holds the most) and \
         try again. Refused before the response started instead of pushing the Mac into \
         swap; --allow-swap admits it anyway."
    );
    let mut detail = Map::new();
    detail.insert("message".to_owned(), json!(message));
    detail.insert("code".to_owned(), json!("insufficient_memory"));
    detail.insert("memory".to_owned(), Value::Object(memory));
    let error = ApiError::http(507, message)
        .with_code("insufficient_memory")
        .with_detail(detail);
    Some(Refusal {
        error,
        receipt: Value::Object(receipt),
    })
}

/// Refuse a prompt the idle Mac cannot hold even after this engine gives back
/// its allocator pool and bank, as Python's
/// `_reject_memory_short_before_stream` does before opening a response.
///
/// # Errors
///
/// The structured 507 when free memory plus this engine's reclaimable memory
/// is below the Mac's abort floor.
pub(crate) fn reject_memory_short_before_stream(
    state: &AppState,
    prompt_tokens: usize,
) -> Result<(), ApiError> {
    if state.allow_swap() || !prefill_admission_shed_enabled() {
        return Ok(());
    }
    let engine = state.backend.status();
    if engine
        .memory_caps
        .as_ref()
        .is_none_or(|caps| caps.memory_limit_bytes == 0)
    {
        return Ok(());
    }
    if engine_busy(state, &engine) {
        return Ok(());
    }
    let Some(reading) = read_system_memory() else {
        return Ok(());
    };
    let Some(refusal) = refusal_for(&reading, &engine, prompt_tokens, true, false) else {
        return Ok(());
    };
    state.pressure.record_event(refusal.receipt);
    Err(refusal.error)
}

#[cfg(test)]
mod tests {
    use mtplx_engine::EngineStatus;
    use mtplx_thermal::system_memory::SystemMemory;
    use serde_json::json;

    use super::refusal_for;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn reading(available: u64) -> SystemMemory {
        SystemMemory {
            available_bytes: available,
            total_bytes: 16 * GIB,
            wired_bytes: Some(0),
            ..SystemMemory::default()
        }
    }

    fn engine(active: usize, cache: usize, bank_bytes: u64) -> EngineStatus {
        let mut status: EngineStatus = serde_json::from_value(json!({
            "state": "ready",
            "pack": "/packs/q",
            "memory_caps": {
                "applied": true,
                "total_ram_bytes": 16 * GIB,
                "memory_limit_bytes": 12 * GIB,
                "memory_limit_source": "default",
                "wired_limit_bytes": 0,
                "wired_limit_requested_bytes": null,
                "system_wired_limit_bytes": null,
                "error": null,
            },
        }))
        .expect("a status parses");
        status.mlx_active_bytes = Some(active);
        status.mlx_cache_bytes = Some(cache);
        status.session_bank = Some(mtplx_engine::BankStats {
            bytes: bank_bytes,
            ..mtplx_engine::BankStats::default()
        });
        status
    }

    #[test]
    fn a_short_mac_refuses_before_the_response() {
        let refusal = refusal_for(
            &reading(100 * MIB),
            &engine(GIB as usize, 0, 0),
            1234,
            true,
            false,
        )
        .expect("short");
        assert_eq!(refusal.error.status, 507);
        assert_eq!(refusal.error.code.as_deref(), Some("insufficient_memory"));
        assert_eq!(refusal.error.kind(), "server_error");
        assert_eq!(
            refusal.error.message,
            "insufficient memory: the other apps on this Mac leave 0.1 GiB free, under the \
             0.5 GiB this Mac must keep free, before this prompt (1234 tokens) adds anything, \
             and nothing this engine holds would make up the difference. Close some apps \
             (another model or engine that is still loaded holds the most) and try again. \
             Refused before the response started instead of pushing the Mac into swap; \
             --allow-swap admits it anyway."
        );
        let detail = refusal
            .error
            .detail
            .as_deref()
            .expect("a structured detail");
        assert_eq!(detail["message"], refusal.error.message);
        assert_eq!(detail["code"], "insufficient_memory");
        assert_eq!(
            detail["memory"]["refusal_reason"],
            "system_memory_short_before_request"
        );
        assert_eq!(detail["memory"]["prompt_tokens"], 1234);
        assert_eq!(detail["memory"]["system_available_bytes"], 100 * MIB);
        assert_eq!(detail["memory"]["system_abort_floor_bytes"], 512 * MIB);
        assert_eq!(detail["memory"]["allocator_pool_bytes"], 0);
        assert_eq!(detail["memory"]["session_bank_bytes"], 0);
        assert_eq!(detail["memory"]["queued_persistence_bytes"], 0);
        assert_eq!(detail["memory"]["idle_vision_tower_bytes"], 0);
        assert_eq!(detail["memory"]["idle_temporaries_bytes"], 0);
        assert_eq!(refusal.receipt["action"], "memory_refused_before_stream");
        assert!(refusal.receipt["system_memory"].is_object());
    }

    #[test]
    fn the_allocator_pool_and_bank_count_as_reclaimable() {
        // 100 MiB free is below the 512 MiB abort floor; a 500 MiB pool
        // covers the difference, so the request is not refused.
        assert!(
            refusal_for(
                &reading(100 * MIB),
                &engine(GIB as usize, 500 * MIB as usize, 0),
                32,
                true,
                false,
            )
            .is_none()
        );
        // So does the session bank.
        assert!(
            refusal_for(
                &reading(100 * MIB),
                &engine(GIB as usize, 0, 500 * MIB),
                32,
                true,
                false,
            )
            .is_none()
        );
        // Below the floor with neither, it refuses.
        assert!(
            refusal_for(
                &reading(100 * MIB),
                &engine(GIB as usize, 0, 0),
                32,
                true,
                false,
            )
            .is_some()
        );
    }

    #[test]
    fn the_switch_and_allow_swap_bypass_the_refusal() {
        let short = reading(100 * MIB);
        let status = engine(GIB as usize, 0, 0);
        assert!(refusal_for(&short, &status, 32, false, false).is_none());
        assert!(refusal_for(&short, &status, 32, true, true).is_none());
    }

    #[test]
    fn a_missing_limit_or_allocator_reading_does_not_refuse() {
        let short = reading(100 * MIB);
        let mut no_limit = engine(GIB as usize, 0, 0);
        no_limit
            .memory_caps
            .as_mut()
            .expect("caps")
            .memory_limit_bytes = 0;
        assert!(refusal_for(&short, &no_limit, 32, true, false).is_none());
        let mut no_active = engine(0, 0, 0);
        no_active.mlx_active_bytes = None;
        assert!(refusal_for(&short, &no_active, 32, true, false).is_none());
    }
}
