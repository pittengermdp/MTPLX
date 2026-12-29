//! Python's allocation-failure and resource-count classifiers and 507 sheds.
//!
//! `mtplx/errors.py` decides whether an engine error is memory refusing an
//! allocation or Metal's limit on live buffer objects. The server answers
//! both with a structured 507 after shedding what can be given back, as
//! `_allocation_failure_http_exception` and
//! `_resource_count_failure_http_exception` do.

use std::time::Duration;

use mtplx_api::ApiError;
use mtplx_engine::memory_plan::MemoryPlan;
use mtplx_engine::admission::{ADMISSION_ABORT_PREFIX, PREFILL_SYSTEM_ABORT_PREFIX};
use mtplx_engine::{BankAnswer, BankCommand, BankTrimReason, PRESSURE_ABORT_SENTINEL};
use serde_json::{Map, Value, json};

use crate::AppState;
use crate::memory_guard::{self, trim_command};

/// `_ALLOCATION_FAILURE_MARKERS`, lowercased.
const ALLOCATION_FAILURE_MARKERS: [&str; 6] = [
    "insufficient memory",
    "out of memory",
    "failed to allocate",
    "kiogpucommandbuffercallbackerroroutofmemory",
    "metal::malloc",
    "maximum allowed buffer size",
];

/// How long a shed waits for one session-bank command.
const BANK_COMMAND_TIMEOUT: Duration = Duration::from_secs(5);

/// The OpenAI error code of every 507 memory refusal.
const MEMORY_REFUSAL_CODE: &str = "insufficient_memory";

/// The advice appended when the serve's window is not overcommitted.
const DEFAULT_ADVICE: &str =
    "Reduce --context-window, close other apps, or try q8 KV quantization.";

/// Python's `is_allocation_failure`: whether `message` is memory refusing an
/// allocation. The Rust engine reports failures as text, so only the marker
/// part of Python's classifier applies; a `MemoryError` cannot be raised
/// across the boundary as a type.
#[must_use]
pub(crate) fn is_allocation_failure(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    ALLOCATION_FAILURE_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

/// Python's `is_resource_count_failure`: whether `message` is Metal's limit
/// on live buffer objects, not a shortage of memory.
#[must_use]
pub(crate) fn is_resource_count_failure(message: &str) -> bool {
    if !is_allocation_failure(message) {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    lower.contains("resource limit") && lower.contains("exceeded")
}

/// The error a failed generation is answered with.
///
/// A non-memory failure keeps the server's existing 500. An allocation
/// failure sheds and answers Python's structured 507; a resource-count
/// failure sheds live arrays first and answers the buffer-limit 507.
#[must_use]
pub(crate) fn engine_failure(state: &AppState, message: impl Into<String>) -> ApiError {
    let message = message.into();
    if message == PRESSURE_ABORT_SENTINEL {
        return pressure_abort(state);
    }
    if let Some(rest) = message.strip_prefix(PREFILL_SYSTEM_ABORT_PREFIX)
        && let Ok(receipt) = serde_json::from_str::<Value>(rest)
    {
        // The per-chunk guard stopped a prefill before its next chunk. Record
        // the tripped receipt (the guard ran on the engine thread, which has
        // no server pressure state) and answer the structured 507.
        state.pressure.record_event(receipt.clone());
        return crate::admission::prefill_system_abort_error(&receipt);
    }
    if let Some(rest) = message.strip_prefix(ADMISSION_ABORT_PREFIX)
        && let Ok(receipt) = serde_json::from_str::<Value>(rest)
    {
        return admission_abort(state, &receipt);
    }
    if !is_allocation_failure(&message) {
        return ApiError::server(message).with_kind("server_error");
    }
    if is_resource_count_failure(&message) {
        resource_count_failure(state, &message)
    } else {
        allocation_failure(state, &message)
    }
}

/// A queued or postcommit memory-line abort: the engine's `queued_abort` or
/// `postcommit_abort` crossed the engine limit or the Mac's abort floor and
/// stopped the request before its next step. Answer the structured 507 with
/// the abort receipt in `error.detail.memory`.
fn admission_abort(state: &AppState, receipt: &Value) -> ApiError {
    state.pressure.record_event(receipt.clone());
    let reason = receipt
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("engine_limit");
    let stage = receipt
        .get("stage")
        .and_then(Value::as_str)
        .unwrap_or("request");
    let _ = shed_after_allocation_failure(state);
    let engine = state.backend().status();
    let detail = if reason == "system_abort_floor" {
        format!(
            "the Mac ran out of memory it can hand out while this request was {stage}; stopped              before its next step"
        )
    } else {
        format!(
            "the engine crossed its memory limit while this request was {stage}; stopped before              its next step"
        )
    };
    let message = allocation_message(&detail, engine.memory_plan.as_ref(), state.allow_swap());
    let mut detail_map = Map::new();
    detail_map.insert("message".to_owned(), json!(message));
    detail_map.insert("code".to_owned(), json!(MEMORY_REFUSAL_CODE));
    detail_map.insert("memory".to_owned(), receipt.clone());
    ApiError::http(507, message)
        .with_code(MEMORY_REFUSAL_CODE)
        .with_detail(detail_map)
}

/// Python's `_critical_prefill_pressure_exception`: a prefill stopped by the
/// guard's sustained-critical abort. It sheds like an allocation failure and
/// answers 507; its detail names the Mac's supply when that signal was the
/// last pressure source, else sustained critical pressure.
fn pressure_abort(state: &AppState) -> ApiError {
    let _receipt = shed_after_allocation_failure(state);
    let detail = if state.pressure.snapshot().source == "system_available" {
        "the Mac ran out of free memory during prefill (other apps hold the rest); aborted \
         before the desktop started to swap"
    } else {
        "sustained critical memory pressure during prefill; aborted before the allocator wall"
    };
    let engine = state.backend.status();
    ApiError::http(
        507,
        allocation_message(detail, engine.memory_plan.as_ref(), state.allow_swap()),
    )
    .with_code(MEMORY_REFUSAL_CODE)
}

/// Python's `_allocation_failure_http_exception`: shed the bank and allocator
/// pool, then answer 507 with the machine-plan advice that applies.
fn allocation_failure(state: &AppState, exc: &str) -> ApiError {
    let _receipt = shed_after_allocation_failure(state);
    let engine = state.backend.status();
    ApiError::http(
        507,
        allocation_message(exc, engine.memory_plan.as_ref(), state.allow_swap()),
    )
    .with_code(MEMORY_REFUSAL_CODE)
}

/// Python's `_resource_count_failure_http_exception`: release idle saved
/// state, then answer 507 that names the live-buffer limit.
fn resource_count_failure(state: &AppState, exc: &str) -> ApiError {
    let receipt = shed_after_resource_count_failure(state);
    let released = receipt
        .get("released_entries")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    ApiError::http(507, resource_count_message(exc, released)).with_code(MEMORY_REFUSAL_CODE)
}

/// The allocation-failure 507 text, including Python's plan-dependent advice.
fn allocation_message(exc: &str, plan: Option<&MemoryPlan>, allow_swap: bool) -> String {
    let advice = match plan.filter(|plan| plan.context_overcommitted) {
        Some(plan) if allow_swap => format!(
            "--allow-swap admitted this prompt past the machine's fit of {} tokens and the \
             allocator still refused; reduce the prompt, close other apps, or use q8 KV \
             quantization.",
            plan.context_window_fit
        ),
        Some(plan) => format!(
            "--context-window {} exceeds this machine's fit of {} tokens; serve at or below \
             the fit (or use q8 KV quantization).",
            plan.context_window_resolved, plan.context_window_fit
        ),
        None => DEFAULT_ADVICE.to_owned(),
    };
    format!(
        "insufficient memory: the request exceeded available GPU memory ({exc}). The engine \
         shed its caches and stays up; this request failed. {advice}"
    )
}

/// The resource-count 507 text. Releasing bank entries is the count shed this
/// server can run; each released entry is reported as a conversation, as the
/// bank fallback of Python's `_resource_count_failure_http_exception` does.
fn resource_count_message(exc: &str, released: u64) -> String {
    let outcome = if released > 0 {
        let noun = if released == 1 {
            "conversation"
        } else {
            "conversations"
        };
        format!(
            "The engine released the saved state of {released} idle {noun} (those on the SSD \
             cache restore from it) and stays up; this request failed and a retry can succeed."
        )
    } else {
        "No idle conversation held saved state to release, so the engine itself holds the \
         buffers; this request failed. Restart the engine to recover (in the app, Stop and \
         Start; on the command line, restart mtplx serve)."
            .to_owned()
    };
    format!(
        "the request reached the GPU's limit on live buffers ({exc}). This limit counts buffer \
         objects, and it is not a shortage of memory. {outcome}"
    )
}

/// Python's `_shed_after_allocation_failure`: trim the bank to half its
/// effective budget (protecting in-flight sessions), clear the allocator
/// pool, and record the `allocation_failure_shed` guard event.
fn shed_after_allocation_failure(state: &AppState) -> Map<String, Value> {
    let mut receipt = Map::new();
    receipt.insert("action".to_owned(), json!("allocation_failure_shed"));
    let engine = state.backend.status();
    let (bank, report_error) = match state
        .backend
        .bank(BankCommand::Report, BANK_COMMAND_TIMEOUT)
    {
        Ok(BankAnswer::Report { report, .. }) => (Some(report), None),
        Ok(BankAnswer::NoBank) => (None, None),
        Ok(_) => (
            None,
            Some("the session bank answered a report unexpectedly".to_owned()),
        ),
        Err(error) => (
            None,
            Some(format!("the session bank report failed: {error}")),
        ),
    };
    let target = bank.as_ref().map_or(0, |report| {
        let ceiling = memory_guard::live_bank_ceiling(&engine).unwrap_or(u64::MAX);
        report.limits.max_bytes.min(ceiling) / 2
    });
    let trimmed = trim_command(state, target, BankTrimReason::AllocationFailure, true);
    let mut degraded = report_error;
    match trimmed {
        Ok(trim) => {
            if bank.is_some() {
                receipt.insert("bank_entries_evicted".to_owned(), json!(trim.entries));
                receipt.insert("bank_bytes_after".to_owned(), json!(trim.bytes_after));
            }
            receipt.insert("cache_cleared".to_owned(), json!(trim.cache_cleared));
        }
        Err(error) => {
            receipt.insert("cache_cleared".to_owned(), json!(false));
            if degraded.is_none() {
                degraded = Some(error);
            }
        }
    }
    if let Some(error) = degraded {
        state
            .pressure
            .note_error("allocation_failure_shed", error.clone());
        receipt.insert("bank_error".to_owned(), json!(error));
        receipt.insert("guard_degraded".to_owned(), json!(true));
    } else {
        state.pressure.note_ok("allocation_failure_shed");
    }
    state.pressure.record_event(Value::Object(receipt.clone()));
    receipt
}

/// Python's `_shed_after_resource_count_failure`: release every saved state
/// that is not generating (the Rust bank path drops all unprotected entries),
/// clear the allocator pool, and record the `resource_count_shed` event.
fn shed_after_resource_count_failure(state: &AppState) -> Map<String, Value> {
    let mut receipt = Map::new();
    receipt.insert("action".to_owned(), json!("resource_count_shed"));
    receipt.insert("released_sessions".to_owned(), json!([]));
    receipt.insert("released_entries".to_owned(), json!(0));
    receipt.insert("released_bytes".to_owned(), json!(0));
    let (bank, report_error) = match state
        .backend
        .bank(BankCommand::Report, BANK_COMMAND_TIMEOUT)
    {
        Ok(BankAnswer::Report { report, .. }) => (Some(report), None),
        Ok(BankAnswer::NoBank) => (None, None),
        Ok(_) => (
            None,
            Some("the session bank answered a report unexpectedly".to_owned()),
        ),
        Err(error) => (
            None,
            Some(format!("the session bank report failed: {error}")),
        ),
    };
    let trimmed = trim_command(state, 0, BankTrimReason::ResourceCountFailure, true);
    let mut release_error = report_error;
    match trimmed {
        Ok(trim) => {
            receipt.insert("released_entries".to_owned(), json!(trim.entries));
            if let Some(report) = &bank {
                receipt.insert(
                    "bank_entries_after".to_owned(),
                    json!(report.stats.entries.saturating_sub(trim.entries)),
                );
                receipt.insert("bank_bytes_after".to_owned(), json!(trim.bytes_after));
            }
            receipt.insert("cache_cleared".to_owned(), json!(trim.cache_cleared));
        }
        Err(error) => {
            receipt.insert("cache_cleared".to_owned(), json!(false));
            if release_error.is_none() {
                release_error = Some(error);
            }
        }
    }
    if let Some(error) = release_error {
        state
            .pressure
            .note_error("resource_count_shed", error.clone());
        receipt.insert("release_error".to_owned(), json!(error));
        receipt.insert("guard_degraded".to_owned(), json!(true));
    } else {
        state.pressure.note_ok("resource_count_shed");
    }
    state.pressure.record_event(Value::Object(receipt.clone()));
    receipt
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use mtplx_engine::memory_plan::MemoryPlan;
    use mtplx_engine::{
        BankAnswer, BankCommand, BankLimits, BankReport, BankStats, BankTrimReason, EngineStatus,
    };
    use serde_json::json;
    use tokenizers::Tokenizer;

    use super::{
        allocation_message, engine_failure, is_allocation_failure, is_resource_count_failure,
        resource_count_message,
    };
    use crate::{AppState, Backend};

    #[test]
    fn allocation_markers_match_python() {
        for marker in [
            "Insufficient memory to allocate buffer",
            "kIOGPUCommandBufferCallbackErrorOutOfMemory",
            "[metal::malloc] failed to allocate 1024 bytes",
            "Metal: maximum allowed buffer size exceeded",
            "RuntimeError: OUT OF MEMORY",
        ] {
            assert!(is_allocation_failure(marker), "{marker}");
        }
        for other in ["the engine dropped the request", "cancelled", ""] {
            assert!(!is_allocation_failure(other), "{other}");
        }
        assert!(is_allocation_failure(
            "[metal::malloc] Resource limit (499000) exceeded."
        ));
        assert!(!is_resource_count_failure("out of memory"));
    }

    #[test]
    fn resource_count_is_distinct_from_memory_shortage() {
        let message = "[metal::malloc] Resource limit (499000) exceeded.";
        assert!(is_allocation_failure(message));
        assert!(is_resource_count_failure(message));
        assert!(is_resource_count_failure(
            "metal::malloc RESOURCE LIMIT(499000) EXCEEDED."
        ));
        assert!(!is_resource_count_failure("[metal::malloc] out of memory"));
    }

    #[test]
    fn allocation_text_follows_the_memory_plan() {
        let exc = "metal: out of memory";
        assert_eq!(
            allocation_message(exc, None, false),
            "insufficient memory: the request exceeded available GPU memory (metal: out of \
             memory). The engine shed its caches and stays up; this request failed. Reduce \
             --context-window, close other apps, or try q8 KV quantization."
        );
        let plan = MemoryPlan {
            context_overcommitted: true,
            context_window_resolved: 1_048_576,
            context_window_fit: 303_104,
            ..MemoryPlan::default()
        };
        assert_eq!(
            allocation_message(exc, Some(&plan), false),
            "insufficient memory: the request exceeded available GPU memory (metal: out of \
             memory). The engine shed its caches and stays up; this request failed. \
             --context-window 1048576 exceeds this machine's fit of 303104 tokens; serve at \
             or below the fit (or use q8 KV quantization)."
        );
        assert_eq!(
            allocation_message(exc, Some(&plan), true),
            "insufficient memory: the request exceeded available GPU memory (metal: out of \
             memory). The engine shed its caches and stays up; this request failed. \
             --allow-swap admitted this prompt past the machine's fit of 303104 tokens and \
             the allocator still refused; reduce the prompt, close other apps, or use q8 KV \
             quantization."
        );
    }

    #[test]
    fn resource_count_text_names_the_buffer_limit() {
        let exc = "[metal::malloc] Resource limit (499000) exceeded.";
        assert_eq!(
            resource_count_message(exc, 1),
            "the request reached the GPU's limit on live buffers ([metal::malloc] Resource \
             limit (499000) exceeded.). This limit counts buffer objects, and it is not a \
             shortage of memory. The engine released the saved state of 1 idle conversation \
             (those on the SSD cache restore from it) and stays up; this request failed and \
             a retry can succeed."
        );
        assert_eq!(
            resource_count_message(exc, 2),
            "the request reached the GPU's limit on live buffers ([metal::malloc] Resource \
             limit (499000) exceeded.). This limit counts buffer objects, and it is not a \
             shortage of memory. The engine released the saved state of 2 idle conversations \
             (those on the SSD cache restore from it) and stays up; this request failed and \
             a retry can succeed."
        );
        assert_eq!(
            resource_count_message(exc, 0),
            "the request reached the GPU's limit on live buffers ([metal::malloc] Resource \
             limit (499000) exceeded.). This limit counts buffer objects, and it is not a \
             shortage of memory. No idle conversation held saved state to release, so the \
             engine itself holds the buffers; this request failed. Restart the engine to \
             recover (in the app, Stop and Start; on the command line, restart mtplx serve)."
        );
    }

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

    struct ShedState {
        entries: usize,
        bytes: u64,
        commands: Vec<BankCommand>,
    }

    /// A bank that reports a fixed number of entries and bytes, applies each
    /// trim to them and reports that it cleared the pool when asked.
    struct ShedBank {
        tokenizer: Arc<Tokenizer>,
        status: EngineStatus,
        max_bytes: u64,
        state: Mutex<ShedState>,
    }

    impl ShedBank {
        fn commands(&self) -> Vec<BankCommand> {
            self.state
                .lock()
                .expect("the canned bank lock")
                .commands
                .clone()
        }
    }

    impl Backend for ShedBank {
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
            _timeout: std::time::Duration,
        ) -> mtplx_engine::Result<BankAnswer> {
            let mut state = self.state.lock().expect("the canned bank lock");
            state.commands.push(command.clone());
            match command {
                BankCommand::Report => Ok(BankAnswer::Report {
                    report: Box::new(BankReport {
                        stats: BankStats {
                            entries: state.entries,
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
                    let entries = if target_bytes == 0 {
                        state.entries
                    } else {
                        usize::from(before > target_bytes)
                    };
                    state.entries = state.entries.saturating_sub(entries);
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

    fn shed_bank(
        entries: usize,
        bytes: u64,
        max_bytes: u64,
        configure: impl FnOnce(&mut EngineStatus),
    ) -> Option<(Arc<AppState>, Arc<ShedBank>)> {
        let pack = pack()?;
        let tokenizer = Arc::new(mtplx_engine::load_tokenizer(&pack).ok()?);
        let mut status: EngineStatus = serde_json::from_value(json!({
            "state": "ready",
            "pack": pack.display().to_string(),
            "session_bank": {"entries": entries, "bytes": bytes},
        }))
        .ok()?;
        configure(&mut status);
        let bank = Arc::new(ShedBank {
            tokenizer,
            status,
            max_bytes,
            state: Mutex::new(ShedState {
                entries,
                bytes,
                commands: Vec::new(),
            }),
        });
        let backend: Arc<dyn Backend> = Arc::clone(&bank) as Arc<dyn Backend>;
        let state = AppState::with_banked_backend(&pack, None, backend).ok()?;
        Some((state, bank))
    }

    #[test]
    fn an_allocation_failure_sheds_the_bank_to_half_and_clears_the_pool() {
        let gib = 1_u64 << 30;
        let Some((state, bank)) = shed_bank(2, 8 * gib, 8 * gib, |_| {}) else {
            return;
        };
        let error = engine_failure(&state, "[metal::malloc] out of memory");
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert_eq!(error.kind(), "server_error");
        assert!(error.message.starts_with(
            "insufficient memory: the request exceeded available GPU memory \
             ([metal::malloc] out of memory). The engine shed its caches and stays up; this \
             request failed. Reduce --context-window"
        ));
        assert!(error.message.ends_with("try q8 KV quantization."));
        let commands = bank.commands();
        assert_eq!(commands.len(), 2, "{commands:?}");
        assert!(matches!(commands[0], BankCommand::Report));
        let BankCommand::Trim {
            target_bytes,
            reason,
            clear_mlx_cache,
        } = &commands[1]
        else {
            panic!("the second command is a trim");
        };
        assert_eq!(*target_bytes, 4 * gib);
        assert_eq!(*reason, BankTrimReason::AllocationFailure);
        assert!(*clear_mlx_cache);
        let snapshot = state.pressure.snapshot();
        assert_eq!(snapshot.events.len(), 1);
        assert_eq!(snapshot.events[0]["action"], "allocation_failure_shed");
        assert_eq!(snapshot.events[0]["bank_entries_evicted"], 1);
        assert_eq!(snapshot.events[0]["bank_bytes_after"], 4 * gib);
        assert_eq!(snapshot.events[0]["cache_cleared"], true);
        assert_eq!(snapshot.health["guard_degraded"], false);
    }

    #[test]
    fn the_allocation_shed_uses_the_live_dynamic_ceiling() {
        let gib = 1_u64 << 30;
        let plan = MemoryPlan {
            available: true,
            usable_bytes: 20 * gib,
            model_weights_bytes: 10 * gib,
            runtime_transients_bytes: 3 * gib,
            bank_floor_bytes: gib,
            bank_idle_max_bytes: 8 * gib,
            ..MemoryPlan::default()
        };
        let Some((state, bank)) = shed_bank(1, 4 * gib, 48 * gib, |status| {
            status.memory_plan = Some(plan);
            status.mlx_active_bytes = Some(usize::try_from(14 * gib).expect("active fits"));
            status.mlx_peak_bytes = Some(usize::try_from(14 * gib).expect("peak fits"));
        }) else {
            return;
        };
        let error = engine_failure(&state, "insufficient memory");
        assert_eq!(error.status, 507);
        let BankCommand::Trim { target_bytes, .. } = &bank.commands()[1] else {
            panic!("the second command is a trim");
        };
        // The plan's live ceiling is 7 GiB; the bank's static maximum is 48.
        assert_eq!(*target_bytes, 7 * gib / 2);
    }

    #[test]
    fn a_resource_count_failure_releases_all_saved_state_and_names_the_limit() {
        let gib = 1_u64 << 30;
        let Some((state, bank)) = shed_bank(3, 8 * gib, 8 * gib, |_| {}) else {
            return;
        };
        let error = engine_failure(&state, "[metal::malloc] Resource limit (499000) exceeded.");
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert_eq!(error.kind(), "server_error");
        assert!(error.message.starts_with(
            "the request reached the GPU's limit on live buffers \
             ([metal::malloc] Resource limit (499000) exceeded.). This limit counts buffer \
             objects, and it is not a shortage of memory. The engine released the saved state \
             of 3 idle conversations"
        ));
        let commands = bank.commands();
        let BankCommand::Trim {
            target_bytes,
            reason,
            clear_mlx_cache,
        } = &commands[1]
        else {
            panic!("the second command is a trim");
        };
        assert_eq!(*target_bytes, 0);
        assert_eq!(*reason, BankTrimReason::ResourceCountFailure);
        assert!(*clear_mlx_cache);
        let snapshot = state.pressure.snapshot();
        assert_eq!(snapshot.events.len(), 1);
        assert_eq!(snapshot.events[0]["action"], "resource_count_shed");
        assert_eq!(snapshot.events[0]["released_entries"], 3);
        assert_eq!(snapshot.events[0]["released_sessions"], json!([]));
        assert_eq!(snapshot.events[0]["bank_entries_after"], 0);
        assert_eq!(snapshot.events[0]["bank_bytes_after"], 0);
        assert_eq!(snapshot.events[0]["cache_cleared"], true);
        assert_eq!(snapshot.health["guard_degraded"], false);
    }

    #[test]
    fn a_plain_engine_failure_keeps_the_server_error() {
        let Some((state, bank)) = shed_bank(0, 0, 1 << 30, |_| {}) else {
            return;
        };
        let error = engine_failure(&state, "an ordinary failure");
        assert_eq!(error.status, 500);
        assert_eq!(error.message, "an ordinary failure");
        assert_eq!(error.kind(), "server_error");
        assert!(bank.commands().is_empty());
        assert!(state.pressure.snapshot().events.is_empty());
    }

    #[test]
    fn a_sustained_pressure_abort_sheds_and_answers_507() {
        let gib = 1_u64 << 30;
        let Some((state, bank)) = shed_bank(2, 8 * gib, 8 * gib, |_| {}) else {
            return;
        };
        state.pressure.set_reading(4, "allocator", 1.0, None);
        let error = engine_failure(&state, mtplx_engine::PRESSURE_ABORT_SENTINEL);
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert_eq!(error.kind(), "server_error");
        assert_eq!(
            error.message,
            "insufficient memory: the request exceeded available GPU memory (sustained \
             critical memory pressure during prefill; aborted before the allocator wall). \
             The engine shed its caches and stays up; this request failed. Reduce \
             --context-window, close other apps, or try q8 KV quantization."
        );
        let BankCommand::Trim {
            target_bytes,
            reason,
            clear_mlx_cache,
        } = &bank.commands()[1]
        else {
            panic!("the second command is a trim");
        };
        assert_eq!(*target_bytes, 4 * gib);
        assert_eq!(*reason, BankTrimReason::AllocationFailure);
        assert!(*clear_mlx_cache);
        let snapshot = state.pressure.snapshot();
        assert_eq!(snapshot.events[0]["action"], "allocation_failure_shed");
        assert_eq!(snapshot.events[0]["bank_entries_evicted"], 1);
        assert_eq!(snapshot.events[0]["cache_cleared"], true);

        state.pressure.set_reading(4, "system_available", 1.0, None);
        let error = engine_failure(&state, mtplx_engine::PRESSURE_ABORT_SENTINEL);
        assert!(error.message.contains(
            "the Mac ran out of free memory during prefill (other apps hold the rest); \
             aborted before the desktop started to swap"
        ));
    }

    #[test]
    fn the_engine_guard_and_abort_sentinels_answer_structured_507s() {
        let Some((state, _bank)) = shed_bank(0, 0, 1 << 30, |_| {}) else {
            return;
        };
        let tripped = json!({
            "action": "prefill_system_abort",
            "reason": "engine_limit",
            "chunk_reserve_bytes": 4_u64 << 30,
            "engine_bytes": 94_u64 << 30,
            "limit_bytes": 90_u64 << 30,
            "allocator_pool_bytes": 0,
        });
        let message = format!(
            "{}{}",
            mtplx_engine::admission::PREFILL_SYSTEM_ABORT_PREFIX,
            serde_json::to_string(&tripped).unwrap()
        );
        let error = engine_failure(&state, message);
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert!(error.message.contains("past its 90.0 GiB limit"));
        assert_eq!(
            state.pressure.snapshot().events[0]["action"],
            "prefill_system_abort"
        );

        let queued = json!({
            "action": "queued_abort",
            "reason": "engine_limit",
            "stage": "queued",
            "engine_bytes": 95_u64 << 30,
            "limit_bytes": 90_u64 << 30,
        });
        let message = format!(
            "{}{}",
            mtplx_engine::admission::ADMISSION_ABORT_PREFIX,
            serde_json::to_string(&queued).unwrap()
        );
        let error = engine_failure(&state, message);
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert!(error.message.contains("while this request was queued"));
        assert_eq!(
            error.detail.as_ref().unwrap()["memory"]["action"],
            "queued_abort"
        );
    }
}
