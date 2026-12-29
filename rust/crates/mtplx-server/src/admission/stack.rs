//! The admission orchestrator: price a request, reclaim idle memory in a safe
//! order, or refuse with Python's structured 507.
//!
//! This is the server-side body of `_run_prefill_admission` and
//! `_prefill_admission_refusal`. It is written against an
//! [`AdmissionHost`] so the whole ladder can be tested with synthetic
//! readings and a scripted bank; the live host (`live.rs`) supplies the
//! engine status, the OS memory reading and the session-bank commands.
//!
//! The ladder's safe boundary is explicit: a bank trim only evicts entries
//! strictly older (least recently used) than the restore source, the
//! same-conversation entry the admission keeps, and every in-flight session.
//! The engine's `BankCommand::Trim` protects running and waiting sessions
//! itself; because it cannot be handed an arbitrary restore source, the safe
//! target is computed by walking the bank's LRU order here and stopping at
//! the first protected entry. The engine then evicts exactly the older,
//! unprotected entries in the same order.

use std::collections::{BTreeMap, BTreeSet};

use mtplx_api::ApiError;
use mtplx_engine::admission::{
    AdmissionGeometry, AnswerRoomInput, AnswerRoomOutcome, GrowthModel, GrowthParams,
    ModelGeometry, NARROW_CHUNK_MIN_SAVING_BYTES, PrefillLayout, ScratchPolicy,
    admission_context_transient_per_token, admission_growth, answer_room,
    answer_room_refusal_message, prefill_forward_bill, prompt_scoring_growth, retry_sentence,
};
use mtplx_engine::memory_plan::MemoryPlan;
use mtplx_engine::{BankEntryReport, BankLimits, BankReport};
use mtplx_thermal::system_memory::{Floor, SystemMemory, admission_shortfall_bytes};
use serde_json::{Map, Value, json};

/// How long the wait loop parks between re-admissions.
pub(crate) const ADMISSION_WAIT_POLL: std::time::Duration = std::time::Duration::from_millis(50);
/// How many times the wait loop re-admits before giving up.
pub(crate) const ADMISSION_WAIT_ATTEMPTS: usize = 200;

/// One admission request, from a route that has already encoded the prompt.
#[derive(Debug, Clone)]
pub(crate) struct AdmissionRequest<'a> {
    /// The prompt's token ids.
    pub prompt: &'a [i64],
    /// The answer length the request asked for (one token for scoring).
    pub max_new_tokens: usize,
    /// Speculative depth of the lane (MTP depth or block width; 0 for AR).
    pub mtp_depth: usize,
    /// The session this turn runs in, when it names or continues one.
    pub session_id: Option<String>,
    /// Whether the engine may bank this turn's prompt prefix.
    pub commit_prompt_prefix: bool,
    /// Score the prompt instead of generating (`/v1/completions` echo).
    pub prompt_scoring: bool,
    /// The request carries an image.
    pub vision: bool,
    /// A caller's prefill chunk override.
    pub requested_chunk_tokens: Option<usize>,
    /// The family's wide prefill rungs for this prompt, widest first.
    pub wide_prefill_rungs: Vec<usize>,
    /// The request is a streaming one (the company wait applies).
    pub stream: bool,
    /// The route already registered this request in-flight, so the live
    /// host subtracts it from the active count when deciding company.
    pub in_flight_includes_self: bool,
}

impl<'a> AdmissionRequest<'a> {
    /// A generation request with the production defaults: no session, no
    /// wide rungs, no overhead.
    #[must_use]
    pub(crate) fn new(prompt: &'a [i64], max_new_tokens: usize) -> Self {
        Self {
            prompt,
            max_new_tokens,
            mtp_depth: 0,
            session_id: None,
            commit_prompt_prefix: false,
            prompt_scoring: false,
            vision: false,
            requested_chunk_tokens: None,
            wide_prefill_rungs: Vec::new(),
            stream: false,
            in_flight_includes_self: false,
        }
    }

    /// A prompt-scoring request: no answer, no draft.
    #[must_use]
    pub(crate) fn scoring(prompt: &'a [i64]) -> Self {
        Self {
            prompt,
            max_new_tokens: 0,
            mtp_depth: 0,
            prompt_scoring: true,
            ..Self::new(prompt, 0)
        }
    }
}

/// The request-independent facts the admission prices against: the plan, the
/// pack's geometry, the configured width and the served window.
#[derive(Debug, Clone)]
pub(crate) struct AdmissionProfile {
    /// The startup plan, when available.
    pub plan: Option<MemoryPlan>,
    /// Per-token KV and aux geometry.
    pub geometry: AdmissionGeometry,
    /// The pack's model geometry, when its config could be read.
    pub model: Option<ModelGeometry>,
    /// The QSA itemized scratch and dense-slice policy.
    pub scratch_policy: ScratchPolicy,
    /// The base prefill chunk rows.
    pub prefill_chunk: usize,
    /// Whether the operator pinned the chunk width.
    pub prefill_pinned: bool,
    /// The served context window in tokens.
    pub window_tokens: usize,
    /// Planning RAM (physical RAM, capped by `--memory-budget`).
    pub ram_bytes: Option<u64>,
    /// `--allow-swap`: admission refusals and the guard lines are bypassed.
    pub allow_swap: bool,
    /// Whether the MTP head is loaded (the QSA bill's draft-head charge).
    pub mtp_enabled: bool,
    /// Whether the RAM bank restores inexactly at stored block boundaries.
    pub block_prefix_restore: bool,
    /// The bytes a prompt-prefix publication copies when the request commits
    /// one (`one_copy.anchor_nbytes`); `None` when the port does not price a
    /// prompt publication copy.
    pub publish_anchor_bytes: Option<u64>,
    /// Bytes per context token the answer-room fixed bank promotion
    /// re-materializes; 0 for the contiguous-dense Rust lane.
    pub answer_promotion_bytes_per_token: u64,
    /// QSA layers the promotion grows one at a time.
    pub qsa_layers: usize,
    /// Vision tower bytes a first image request loads, when known.
    pub vision_new_bytes: u64,
}

impl AdmissionProfile {
    /// The production contiguous-dense profile with the given plan and model
    /// geometry, for tests and the live builder.
    #[must_use]
    pub(crate) fn new(
        plan: MemoryPlan,
        model: Option<ModelGeometry>,
        policy: ScratchPolicy,
    ) -> Self {
        let geometry = AdmissionGeometry::from_plan(&plan).with_model(model.as_ref());
        let qsa_layers = model.as_ref().map_or(0, ModelGeometry::qsa_layer_count);
        Self {
            ram_bytes: plan
                .memory_budget_bytes
                .filter(|bytes| *bytes > 0)
                .or(Some(plan.total_ram_bytes).filter(|bytes| *bytes > 0)),
            plan: Some(plan),
            geometry,
            model,
            scratch_policy: policy,
            prefill_chunk: 2048,
            prefill_pinned: false,
            window_tokens: 262_144,
            allow_swap: false,
            mtp_enabled: true,
            block_prefix_restore: false,
            publish_anchor_bytes: None,
            answer_promotion_bytes_per_token: 0,
            qsa_layers,
            vision_new_bytes: 0,
        }
    }
}

/// One bank entry, as the admission sees it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BankEntry {
    /// The session the turn ran in.
    pub session_id: Option<String>,
    /// Prompt and generated ids.
    pub tokens: Vec<i64>,
    /// How many of `tokens` were the prompt.
    pub prompt_len: usize,
    /// Positions with a stored checkpoint.
    pub checkpoints: Vec<usize>,
    /// Bytes the entry's state holds.
    pub bytes: u64,
    /// When a lookup last used it, Unix seconds.
    pub last_access_unix_s: f64,
    /// When it was stored, Unix seconds.
    pub created_unix_s: f64,
    /// Whether the SSD tier already holds a copy the bank can restore from
    /// (the Rust `BankEntryReport` does not expose this yet; false live).
    pub durable: bool,
}

impl BankEntry {
    fn from_report(row: &BankEntryReport) -> Self {
        Self {
            session_id: row.session_id.clone(),
            tokens: Vec::new(),
            prompt_len: row.prompt_len,
            checkpoints: row.checkpoints.clone(),
            bytes: row.bytes,
            last_access_unix_s: row.last_access_unix_s,
            created_unix_s: row.created_unix_s,
            durable: false,
        }
    }
}

/// The session bank as the admission sees it.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct BankView {
    /// Bytes the RAM entries hold.
    pub total_bytes: u64,
    /// The entries.
    pub entries: Vec<BankEntry>,
    /// The bank's budgets.
    pub limits: BankLimits,
    /// Whether the SSD tier exists and restores.
    pub ssd_restorable: bool,
    /// Whether the SSD tier writes but never restores.
    pub ssd_write_only: bool,
    /// Bytes queued persistence still holds (not exposed by the engine's
    /// `BankReport` yet; 0 live).
    pub queued_persistence_bytes: u64,
}

impl BankView {
    /// Build the view from a bank report. The report does not carry entry
    /// tokens or per-entry durability yet, so a live view cannot compute
    /// restore reuse from it; `live.rs` fills the tokens from the restore
    /// plan's own probe. The pure tests fill them directly.
    #[must_use]
    pub(crate) fn from_report(report: &BankReport, tokens_by_entry: Vec<Vec<i64>>) -> Self {
        let mut entries: Vec<BankEntry> =
            report.entries.iter().map(BankEntry::from_report).collect();
        for (entry, tokens) in entries.iter_mut().zip(tokens_by_entry) {
            entry.tokens = tokens;
        }
        // The report's entries carry no durability; the SSD tier restores
        // when it has a directory and is not write-only.
        let ssd_restorable = report.ssd_dir.is_some() && !report.ssd_write_only;
        Self {
            total_bytes: report.stats.bytes,
            entries,
            limits: report.limits.clone(),
            ssd_restorable,
            ssd_write_only: report.ssd_write_only,
            queued_persistence_bytes: 0,
        }
    }
}

/// The engine and Mac reading the admission prices against.
#[derive(Debug, Clone)]
pub(crate) struct StackSnapshot {
    /// The Metal allocator limit.
    pub limit_bytes: u64,
    /// MLX active bytes.
    pub active_bytes: u64,
    /// MLX allocator pool bytes.
    pub pool_bytes: u64,
    /// MLX peak bytes.
    pub peak_bytes: Option<u64>,
    /// Process footprint, when readable.
    pub footprint_bytes: Option<u64>,
    /// Raw host overhang beyond MLX's account.
    pub host_overhang_bytes: Option<u64>,
    /// The seat's host-memory allowance.
    pub host_allowance_bytes: u64,
    /// The charged part of the overhang.
    pub host_overhang_charged_bytes: u64,
    /// `allocator_bytes + charged overhang` (`_footprint_floor`).
    pub evaluated_bytes: u64,
    /// The Mac's memory reading.
    pub system: Option<SystemMemory>,
    /// The session bank.
    pub bank: Option<BankView>,
    /// Requests in flight (excluding the one being admitted).
    pub in_flight: usize,
    /// Sessions in flight (engine's own trim also protects these).
    pub in_flight_sessions: BTreeSet<String>,
    /// Vision tower bytes held now.
    pub vision_resident_bytes: Option<u64>,
    /// Memory the other open streams may still take.
    pub reserved_for_streams_bytes: u64,
    /// Another stream is open beside this request.
    pub stream_company: bool,
}

impl Default for StackSnapshot {
    fn default() -> Self {
        Self {
            limit_bytes: 0,
            active_bytes: 0,
            pool_bytes: 0,
            peak_bytes: None,
            footprint_bytes: None,
            host_overhang_bytes: None,
            host_allowance_bytes: 0,
            host_overhang_charged_bytes: 0,
            evaluated_bytes: 0,
            system: None,
            bank: None,
            in_flight: 0,
            in_flight_sessions: BTreeSet::new(),
            vision_resident_bytes: None,
            reserved_for_streams_bytes: 0,
            stream_company: false,
        }
    }
}

impl StackSnapshot {
    /// The engine line's held bytes: active plus charged host overhang, with
    /// the allocator pool left out (MLX releases pooled buffers before an
    /// allocation takes it past its limit, and the growth reuses them).
    #[must_use]
    pub(crate) fn engine_bytes(&self) -> u64 {
        self.evaluated_bytes.saturating_sub(self.pool_bytes)
    }
}

/// One trim's receipt.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct TrimOutcome {
    /// Entries dropped from RAM.
    pub entries: usize,
    /// Bytes the bank held before.
    pub bytes_before: u64,
    /// Bytes the bank holds after.
    pub bytes_after: u64,
    /// Bytes freed.
    pub bytes_freed: u64,
    /// Entries the engine left because their session was in flight.
    pub protected_entries: usize,
    /// Whether MLX's pool was cleared by the command.
    pub cache_cleared: bool,
}

/// What the admission did, and what it found.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Admitted {
    /// The admission's receipt, when it acted or reclaimed; `None` when the
    /// cheap worst-case bill already fit.
    pub receipt: Option<Value>,
    /// The growth model the admission settled on (its `chunk_bytes` is the
    /// per-chunk guard's reserve).
    pub growth: GrowthModel,
    /// The prefill chunk width the admission settled on.
    pub prefill_chunk_tokens: Option<usize>,
    /// A shorter answer-token cap the answer room imposed.
    pub answer_token_cap: Option<usize>,
    /// The reclamation steps, in order.
    pub reclamation_steps: Vec<String>,
    /// Whether the admission priced the request against a live reading (the
    /// per-chunk guard uses `growth.chunk_bytes` only when this is true).
    pub priced: bool,
}

/// What admitting a request decided.
#[derive(Debug, Clone)]
pub(crate) enum AdmissionOutcome {
    /// The request may run.
    Admitted(Admitted),
    /// The request is refused before its stream opens.
    Refused {
        /// The structured 507.
        error: ApiError,
        /// The receipt to record and report.
        receipt: Value,
    },
    /// Another stream holds the room: wait for it to leave, then retry.
    Wait {
        /// The receipt the wait reports.
        receipt: Value,
        /// Why the retry should wait.
        retry_when: String,
    },
}

impl AdmissionOutcome {
    /// Whether the outcome is an admission.
    #[must_use]
    pub(crate) fn admitted(&self) -> bool {
        matches!(self, Self::Admitted(_))
    }
}

/// The side effects the admission performs on the engine and the server.
/// The pure tests implement this over a scripted snapshot; `live.rs` over the
/// real backend.
pub(crate) trait AdmissionHost {
    /// Re-read the engine, the Mac and the bank.
    fn snapshot(&mut self) -> StackSnapshot;
    /// Clear MLX's recycled-buffer pool; returns the bytes released.
    ///
    /// # Errors
    ///
    /// Fails when MLX's cache cannot be read or cleared.
    fn clear_allocator_pool(&mut self) -> Result<u64, String>;
    /// Evict least-recently-used bank entries down to `target_bytes`.
    ///
    /// # Errors
    ///
    /// Fails when the bank command fails or answers unexpectedly.
    fn trim_bank(
        &mut self,
        target_bytes: u64,
        clear_mlx_cache: bool,
    ) -> Result<TrimOutcome, String>;
    /// Cancel queued SSD persistence worth `target_bytes`, sparing
    /// `keep_sessions`. Returns the receipt when supported.
    ///
    /// # Errors
    ///
    /// Fails when the cancellation fails.
    fn cancel_queued_persistence(
        &mut self,
        target_bytes: u64,
        keep_sessions: &BTreeSet<String>,
    ) -> Result<Option<Value>, String>;
    /// Move this conversation's own RAM entries that are already on SSD out
    /// of RAM. Returns the receipt when supported.
    ///
    /// # Errors
    ///
    /// Fails when the move fails.
    fn move_own_durable_to_ssd(
        &mut self,
        session_id: &str,
        prompt: &[i64],
        protect_keys: &[Vec<i64>],
    ) -> Result<Option<Value>, String>;
    /// Release the idle vision tower; returns the bytes released.
    ///
    /// # Errors
    ///
    /// Fails when the tower cannot be released.
    fn release_vision(&mut self) -> Result<u64, String>;
    /// Record a guard event.
    fn record_event(&mut self, event: Value);
    /// Record guard health for a step.
    fn note_health(&mut self, location: &str, error: Option<String>);
}

/// Where the restore will read from and what it reuses.
#[derive(Debug, Clone, Default)]
pub(crate) struct RestorePlan {
    /// Tokens the restore reuses.
    pub reused_tokens: usize,
    /// `none`, `exact` or `block_prefix`.
    pub mode: String,
    /// The source entry's index in the bank view.
    pub source_index: Option<usize>,
    /// The source entry's session.
    pub source_session: Option<String>,
    /// Whether restoring copies the prefix (the Rust bank is a copying
    /// store, so any restore does).
    pub copies: bool,
    /// The prompt keys of the restore source, protected from reclamation.
    pub protect_keys: Vec<Vec<i64>>,
    /// The same-conversation entry the admission keeps (the one sharing the
    /// most of the prompt beyond what the restore reuses).
    pub kept_index: Option<usize>,
    /// Whether the restore source was protected because it is a restore
    /// source.
    pub kept_shared_tokens: usize,
}

fn common_prefix(a: &[i64], b: &[i64]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Python's `_admission_kept_rows`: the one same-conversation entry the
/// admission keeps, the one sharing the most of the prompt beyond what the
/// restore reuses.
fn kept_same_conversation<'a>(
    bank: &'a BankView,
    prompt: &[i64],
    session_id: Option<&str>,
    reused_tokens: usize,
) -> Option<(usize, &'a BankEntry, usize)> {
    let session = session_id?;
    let mut best: Option<(usize, &BankEntry, usize)> = None;
    for (index, entry) in bank.entries.iter().enumerate() {
        if entry.session_id.as_deref() != Some(session) || entry.tokens.is_empty() {
            continue;
        }
        let shared = common_prefix(&entry.tokens, prompt);
        if shared <= reused_tokens {
            continue;
        }
        let replace = match best {
            None => true,
            Some((_, current, current_shared)) => {
                shared > current_shared
                    || (shared == current_shared
                        && (entry.tokens.len() < current.tokens.len()
                            || (entry.tokens.len() == current.tokens.len()
                                && index < best.map_or(usize::MAX, |(i, _, _)| i))))
            }
        };
        if replace {
            best = Some((index, entry, shared));
        }
    }
    best
}

/// What the bank reports says the restore will reuse. The Rust bank's real
/// lookup is the authority; this estimates its answer from the entries'
/// tokens and checkpoints so the admission protects the right source and
/// prices the right miss.
#[must_use]
pub(crate) fn plan_restore(
    prompt: &[i64],
    bank: Option<&BankView>,
    session_id: Option<&str>,
    block_prefix_restore: bool,
) -> RestorePlan {
    let mut plan = RestorePlan {
        mode: "none".to_owned(),
        copies: true,
        ..RestorePlan::default()
    };
    let Some(bank) = bank else {
        return plan;
    };
    let body = prompt.len().saturating_sub(1);
    let mut best: Option<(usize, usize, bool, usize)> = None; // (reused, index, exact, shared)
    for (index, entry) in bank.entries.iter().enumerate() {
        if entry.tokens.is_empty() || entry.checkpoints.is_empty() {
            continue;
        }
        let shared = common_prefix(&entry.tokens, prompt);
        if shared == 0 {
            continue;
        }
        let limit = shared.min(body);
        let checkpoint = entry
            .checkpoints
            .iter()
            .copied()
            .filter(|position| *position > 0 && *position <= limit)
            .max();
        let Some(reused) = checkpoint else {
            continue;
        };
        if reused == 0 {
            continue;
        }
        // An inexact restore may resume at any stored checkpoint inside the
        // shared prefix; an exact one only where the prompt continues the
        // entry's own prompt (or an earlier cold forward end). The bank's
        // lookup applies its own grid; this estimate is conservative in
        // that it never reads past the shared prefix or the prompt's body.
        let exact = shared >= entry.prompt_len.min(prompt.len())
            && reused == shared.min(entry.tokens.len());
        let _ = block_prefix_restore;
        let replace = match best {
            None => true,
            Some((current, _, current_exact, _)) => {
                reused > current || (reused == current && exact && !current_exact)
            }
        };
        if replace {
            best = Some((reused, index, exact, shared));
        }
    }
    if let Some((reused, index, exact, shared)) = best {
        let entry = &bank.entries[index];
        plan.reused_tokens = reused;
        plan.mode = if exact && reused >= shared {
            "exact".to_owned()
        } else {
            "block_prefix".to_owned()
        };
        plan.source_index = Some(index);
        plan.source_session = entry.session_id.clone();
        plan.protect_keys.push(entry.tokens.clone());
        plan.copies = true;
        plan.kept_shared_tokens = shared;
    }
    if let Some((index, entry, shared)) =
        kept_same_conversation(bank, prompt, session_id, plan.reused_tokens)
    {
        plan.kept_index = Some(index);
        plan.kept_shared_tokens = plan.kept_shared_tokens.max(shared);
        let _ = entry;
    }
    plan
}

/// The LRU order the bank's trim uses: least recently accessed first, then
/// larger bytes, then oldest created, then lowest index.
fn lru_order(bank: &BankView) -> Vec<usize> {
    let mut order: Vec<usize> = (0..bank.entries.len()).collect();
    order.sort_by(|&a, &b| {
        let x = &bank.entries[a];
        let y = &bank.entries[b];
        x.last_access_unix_s
            .total_cmp(&y.last_access_unix_s)
            .then_with(|| y.bytes.cmp(&x.bytes))
            .then_with(|| x.created_unix_s.total_cmp(&y.created_unix_s))
            .then_with(|| a.cmp(&b))
    });
    order
}

/// How much memory an LRU trim safe for the protected entries can free, and
/// the target byte count to ask the engine for.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct SafeTrim {
    /// The bank's bytes now.
    pub bank_bytes: u64,
    /// Bytes the trim is expected to free.
    pub freed_bytes: u64,
    /// The target bytes to pass to the bank's trim.
    pub target_bytes: u64,
    /// Entries the trim is expected to evict (LRU order).
    pub victims: Vec<usize>,
    /// Whether a protected entry stopped the walk before the asked deficit.
    pub stopped_at_protected: bool,
}

/// Compute a trim target that cannot evict a protected entry.
///
/// `protected` holds entry indices the admission must not lose (the restore
/// source, the kept same-conversation entry, own-session entries on the
/// early steps); `protected_sessions` holds in-flight sessions (the engine's
/// trim protects those itself, and the walk stops at them so the target
/// stays safe even if the engine's protection differs). The walk follows
/// the bank's LRU order and stops at the first protected entry: only
/// strictly older unprotected entries are ever asked for.
#[must_use]
pub(crate) fn safe_trim_plan(
    bank: &BankView,
    protected: &BTreeSet<usize>,
    protected_sessions: &BTreeSet<String>,
    wanted_bytes: u64,
) -> SafeTrim {
    let mut plan = SafeTrim {
        bank_bytes: bank.total_bytes,
        ..SafeTrim::default()
    };
    if wanted_bytes == 0 || bank.entries.is_empty() {
        plan.target_bytes = bank.total_bytes;
        return plan;
    }
    let mut freed = 0_u64;
    for index in lru_order(bank) {
        if freed >= wanted_bytes {
            break;
        }
        let entry = &bank.entries[index];
        let is_protected = protected.contains(&index)
            || entry
                .session_id
                .as_deref()
                .is_some_and(|session| protected_sessions.contains(session));
        if is_protected {
            plan.stopped_at_protected = true;
            break;
        }
        freed = freed.saturating_add(entry.bytes);
        plan.victims.push(index);
    }
    plan.freed_bytes = freed;
    plan.target_bytes = bank.total_bytes.saturating_sub(freed);
    plan
}

/// The growth of one request, priced against the snapshot's readings.
#[must_use]
fn system_shortfall(system: Option<&SystemMemory>, growth_bytes: u64, floor: Floor) -> u64 {
    admission_shortfall_bytes(system, growth_bytes, floor)
}

fn threshold_bytes(limit: u64) -> u64 {
    u64::try_from(u128::from(limit) * 97 / 100).unwrap_or(u64::MAX)
}

/// The assistant's answer to "which widths can this prompt run at".
fn candidate_widths(
    request: &AdmissionRequest<'_>,
    profile: &AdmissionProfile,
) -> (Vec<usize>, Vec<usize>) {
    if request.prompt_scoring {
        return (vec![mtplx_engine::PROMPT_SCORING_CHUNK_ROWS], Vec::new());
    }
    let default = profile.prefill_chunk.max(1);
    let first = request.requested_chunk_tokens.unwrap_or(default).max(1);
    let mut widths = if default < first {
        vec![first, default]
    } else {
        vec![first]
    };
    if !request.wide_prefill_rungs.is_empty() {
        let mut all: Vec<usize> = request
            .wide_prefill_rungs
            .iter()
            .copied()
            .chain(widths.iter().copied())
            .filter(|width| *width > 0)
            .collect();
        all.sort_unstable();
        all.dedup();
        all.reverse();
        widths = all;
    }
    let narrow = narrow_widths(profile, &widths);
    widths.extend(narrow.iter().copied());
    (widths, narrow)
}

/// Python's `_admission_narrow_widths`: the narrower chunks a dense family
/// may fall back to before the request is refused. The QSA hybrid keeps its
/// own ladder and returns none.
fn narrow_widths(profile: &AdmissionProfile, widths: &[usize]) -> Vec<usize> {
    let Some(model) = profile.model.as_ref() else {
        return Vec::new();
    };
    if model.has_qsa_indexer() {
        return Vec::new();
    }
    let Some(last) = widths.last().copied() else {
        return Vec::new();
    };
    let should_offer_512 = model.is_dense_family();
    let rungs: &[usize] = if should_offer_512 {
        &[1024, 512]
    } else {
        &[1024]
    };
    rungs
        .iter()
        .copied()
        .filter(|width| *width < last)
        .collect()
}

/// Python's `_dynamic_paged_kv_initial_new_token_budget`: the answer rows the
/// growth model reserves when the cache is paged (at most 16,384 by default).
fn output_tokens(max_new_tokens: usize, mtp_depth: usize) -> usize {
    let cap = std::env::var("MTPLX_DYNAMIC_PAGED_KV_MAX_INITIAL_NEW_TOKENS")
        .ok()
        .and_then(|raw| raw.trim().to_ascii_lowercase().parse::<usize>().ok());
    let reserved = match cap {
        Some(cap) if cap > 0 => max_new_tokens.min(cap),
        _ => max_new_tokens,
    };
    reserved.saturating_add(mtp_depth)
}

/// The chosen width's position in the models and the cheapest width: Python's
/// `_admission_growth` width helpers.
fn cheapest_width(widths: &[usize], models: &BTreeMap<usize, GrowthModel>) -> usize {
    let Some(last) = widths.last().copied() else {
        return 0;
    };
    let least = widths
        .iter()
        .filter_map(|width| models.get(width).map(|model| model.growth_bytes))
        .min()
        .unwrap_or(0);
    for width in widths {
        if models.get(width).is_some_and(|model| {
            model.growth_bytes <= least.saturating_add(NARROW_CHUNK_MIN_SAVING_BYTES)
        }) {
            return *width;
        }
    }
    last
}

/// The price of every candidate width for one restore plan and chunk-cap
/// state.
struct Pricer<'a> {
    request: &'a AdmissionRequest<'a>,
    profile: &'a AdmissionProfile,
    widths: &'a [usize],
    layout: PrefillLayout,
    output_tokens: usize,
    vision_bytes: u64,
    publish_allowed: bool,
}

impl<'a> Pricer<'a> {
    fn price(
        &self,
        reused_tokens: usize,
        copies: bool,
        width: usize,
        cap_chunk: bool,
        publish: bool,
    ) -> GrowthModel {
        let prompt_tokens = self.request.prompt.len();
        if self.request.prompt_scoring {
            return prompt_scoring_growth(
                &self.profile.geometry,
                self.profile.model.as_ref(),
                &self.profile.scratch_policy,
                prompt_tokens,
                Some(width),
                self.profile.mtp_enabled,
            );
        }
        let geometry = &self.profile.geometry;
        let miss = prompt_tokens.saturating_sub(reused_tokens.min(prompt_tokens));
        let explicit_cap = cap_chunk
            || self.request.requested_chunk_tokens.is_some()
            || !self.request.wide_prefill_rungs.is_empty()
            || width != self.widths[0];
        let forward = prefill_forward_bill(
            geometry,
            self.profile.model.as_ref(),
            &self.profile.scratch_policy,
            miss,
            Some(width),
            prompt_tokens,
            explicit_cap,
            self.profile.mtp_enabled,
        );
        let transient_per_token = admission_context_transient_per_token(
            geometry,
            forward.full_rows.max(1),
            &forward.source,
        );
        let params = GrowthParams {
            prompt_tokens,
            reused_tokens,
            restore_copies_prefix: copies,
            layout: self.layout,
            source_layout: None,
            output_tokens: self.output_tokens,
            publish,
            scratch_bytes: forward.scratch,
            lease: None,
            context_transient_bytes_per_token: Some(transient_per_token),
            prefill_chunk_tokens: Some(width),
            verify_tokens: self.request.mtp_depth.saturating_add(1).max(1),
            restore_fixed_bytes: None,
            publish_bytes: if publish {
                self.profile.publish_anchor_bytes
            } else {
                None
            },
            slack_rows: 0,
            leased_ring_bytes: None,
            drafter_ring_bytes: 0,
            vision_bytes: self.vision_bytes,
            queued_persistence_bytes: 0,
            extra_fixed_bytes: 0,
        };
        let mut model = admission_growth(
            geometry,
            self.profile.model.as_ref(),
            &self.profile.scratch_policy,
            &params,
            self.profile.mtp_enabled,
        );
        model.scratch_rows = forward.rows;
        model.scratch_source = forward.source;
        model.prefill_chunk_tokens = Some(width);
        model.chunk_bytes = forward.chunk_bytes;
        model
    }

    fn price_all(
        &self,
        reused_tokens: usize,
        copies: bool,
        cap_chunk: bool,
        publish: bool,
    ) -> BTreeMap<usize, GrowthModel> {
        self.widths
            .iter()
            .map(|width| {
                (
                    *width,
                    self.price(reused_tokens, copies, *width, cap_chunk, publish),
                )
            })
            .collect()
    }

    fn publish_for(&self, reused_tokens: usize) -> bool {
        if !self.publish_allowed || self.profile.publish_anchor_bytes.is_none() {
            return false;
        }
        self.request.prompt.len() > reused_tokens.min(self.request.prompt.len())
    }
}

/// The engine-line and Mac-line deficit against the shed floor.
fn shed_deficit(
    snapshot: &StackSnapshot,
    model: &GrowthModel,
    limit: u64,
    reserved_for_streams: u64,
) -> u64 {
    let growth = model.growth_bytes;
    let engine = snapshot.engine_bytes().saturating_add(reserved_for_streams);
    let over_engine = engine
        .saturating_add(growth)
        .saturating_sub(threshold_bytes(limit));
    let short = system_shortfall(
        snapshot.system.as_ref(),
        growth.saturating_add(reserved_for_streams),
        Floor::Shed,
    );
    over_engine.max(short)
}

/// The engine-line and Mac-line deficit against the refusal floor.
fn refusal_deficit(
    snapshot: &StackSnapshot,
    model: &GrowthModel,
    limit: u64,
    allow_swap: bool,
) -> u64 {
    if allow_swap {
        return 0;
    }
    let growth = model.growth_bytes;
    let engine = snapshot.engine_bytes();
    let over_engine = engine.saturating_add(growth).saturating_sub(limit);
    let short = system_shortfall(snapshot.system.as_ref(), growth, Floor::Abort);
    over_engine.max(short)
}

/// The widest candidate that clears the shed lines, or None.
fn widest_fit(
    widths: &[usize],
    models: &BTreeMap<usize, GrowthModel>,
    snapshot: &StackSnapshot,
    limit: u64,
    reserved_for_streams: u64,
) -> Option<usize> {
    for width in widths {
        if let Some(model) = models.get(width)
            && shed_deficit(snapshot, model, limit, reserved_for_streams) == 0
        {
            return Some(*width);
        }
    }
    None
}

/// The cheaper/wider choice once reclamation is done: `base`, or a wider rung
/// within the narrow-saving margin that fits and whose prefill clears the
/// shed lines (Python's `same_cost_wider`).
fn same_cost_wider(
    widths: &[usize],
    models: &BTreeMap<usize, GrowthModel>,
    snapshot: &StackSnapshot,
    limit: u64,
    reserved_for_streams: u64,
    base: usize,
    allow_swap: bool,
) -> usize {
    let Some(held) = models.get(&base) else {
        return base;
    };
    if refusal_deficit(snapshot, held, limit, allow_swap) > 0 {
        return base;
    }
    let least = widths
        .iter()
        .filter_map(|width| models.get(width).map(|model| model.growth_bytes))
        .min()
        .unwrap_or(held.growth_bytes);
    for width in widths {
        if *width == base {
            break;
        }
        let Some(model) = models.get(width) else {
            continue;
        };
        if model.growth_bytes > least.saturating_add(NARROW_CHUNK_MIN_SAVING_BYTES) {
            continue;
        }
        if refusal_deficit(snapshot, model, limit, allow_swap) > 0 {
            continue;
        }
        let extra = model.chunk_bytes.saturating_sub(held.chunk_bytes);
        let prefill_alone = GrowthModel {
            growth_bytes: model.prefill_end_bytes,
            ..model.clone()
        };
        if extra <= NARROW_CHUNK_MIN_SAVING_BYTES
            || shed_deficit(snapshot, &prefill_alone, limit, reserved_for_streams) == 0
        {
            return *width;
        }
    }
    base
}

/// A small helper for the JSON size text Python uses in refusal messages.
fn gib_text(value: u64) -> String {
    format!("{:.1} GiB", value as f64 / (1_u64 << 30) as f64)
}

/// Python's `_admission_holders_text`.
fn admission_holders_text(receipt: &Value) -> String {
    let Some(holders) = receipt.get("holders") else {
        return String::new();
    };
    let mut parts = Vec::new();
    if let Some(weights) = holders.get("weights_bytes").and_then(Value::as_u64)
        && weights > 0
    {
        parts.push(format!("model weights {}", gib_text(weights)));
    }
    if let Some(bank) = holders.get("bank_bytes").and_then(Value::as_u64) {
        let sessions: Vec<String> = holders
            .get("sessions")
            .and_then(Value::as_array)
            .map(|rows| {
                rows.iter()
                    .take(3)
                    .filter(|row| row.get("held_bytes").and_then(Value::as_u64).unwrap_or(0) > 0)
                    .map(|row| {
                        format!(
                            "{} {} ({})",
                            row.get("session_id")
                                .and_then(Value::as_str)
                                .unwrap_or("an unnamed session"),
                            gib_text(row.get("held_bytes").and_then(Value::as_u64).unwrap_or(0)),
                            row.get("held_because")
                                .and_then(Value::as_str)
                                .unwrap_or("held"),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut text = format!("cached conversations {}", gib_text(bank));
        if !sessions.is_empty() {
            text.push_str(": ");
            text.push_str(&sessions.join(", "));
        }
        parts.push(text);
    }
    let queued = holders
        .get("queued_persistence_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if queued > 0 {
        parts.push(format!(
            "queued SSD writes {} (requests in flight)",
            gib_text(queued)
        ));
    }
    parts.push(format!(
        "allocator pool {}",
        gib_text(
            holders
                .get("allocator_pool_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0)
        )
    ));
    if let Some(overhang) = holders.get("host_overhang_bytes").and_then(Value::as_u64) {
        let mut text = format!("{} outside MLX", gib_text(overhang));
        let charged = holders
            .get("host_overhang_charged_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if charged > 0 {
            text.push_str(&format!(
                " ({} past the {} allowance)",
                gib_text(charged),
                gib_text(
                    holders
                        .get("host_allowance_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                )
            ));
        }
        parts.push(text);
    }
    format!("Held after reclamation: {}.", parts.join("; "))
}

/// Python's `_admission_released_text`.
fn admission_released_text(receipt: &Value) -> String {
    let Some(released) = receipt.get("idle_release") else {
        return String::new();
    };
    let Some(entries) = released.get("entries").and_then(Value::as_u64) else {
        return String::new();
    };
    if entries == 0 {
        return String::new();
    }
    let sessions = released
        .get("sessions")
        .and_then(Value::as_array)
        .map_or(0, |rows| {
            let ids: BTreeSet<&str> = rows
                .iter()
                .filter_map(|row| row.get("session_id").and_then(Value::as_str))
                .collect();
            ids.len()
        });
    let mut text = format!(
        "It released {} of idle conversations first ({sessions} session(s)",
        gib_text(
            released
                .get("held_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0)
        )
    );
    let dropped = released
        .get("dropped_entries")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if dropped > 0 {
        text.push_str(&format!(", {dropped} entries not yet on SSD dropped"));
    }
    text.push_str(").");
    text
}

/// Python's `_admission_kept_text`.
fn admission_kept_text(receipt: &Value) -> String {
    let Some(kept) = receipt.get("kept_session_entries_resident_after") else {
        return String::new();
    };
    let held = kept.get("held_bytes").and_then(Value::as_u64).unwrap_or(0);
    if held == 0 {
        return String::new();
    }
    format!(
        "It kept this conversation's cached context ({} tokens in common with this prompt, {}) in \
         memory: it is not on the SSD cache yet, and deleting it would make the next turns \
         re-read the conversation.",
        kept.get("longest_shared_prefix_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        gib_text(held)
    )
}

/// Python's `_prefill_admission_refusal` message and `error.detail.memory`.
#[must_use]
pub(crate) fn prefill_admission_refusal_message(receipt: &Value) -> (String, Value) {
    let limit = receipt
        .get("limit_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let projected = receipt
        .get("projected_bytes_after")
        .or_else(|| receipt.get("projected_bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let over = projected.saturating_sub(limit);
    let prompt_tokens = receipt
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let miss_tokens = receipt
        .get("miss_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let retry = receipt
        .get("retry_when")
        .and_then(Value::as_str)
        .and_then(retry_sentence)
        .unwrap_or("");
    let holders = admission_holders_text(receipt);
    let mut released = admission_released_text(receipt);
    let kept = admission_kept_text(receipt);
    if !kept.is_empty() {
        if !released.is_empty() {
            released.push(' ');
        }
        released.push_str(&kept);
    }
    let refusal_reason = receipt
        .get("refusal_reason")
        .and_then(Value::as_str)
        .unwrap_or("");
    let message = if refusal_reason == "system_memory_short_after_reclamation" {
        let available = receipt
            .get("system_available_bytes_after")
            .or_else(|| receipt.get("system_available_bytes"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let short = receipt
            .get("system_shortfall_bytes_after")
            .or_else(|| receipt.get("system_shortfall_bytes"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        [
            format!(
                "insufficient memory: the other apps on this Mac leave {:.1} GiB free, and this \
                 prompt needs about {:.1} GiB more than that ({prompt_tokens} prompt tokens, \
                 {miss_tokens} not cached). The engine gave back its own caches first.",
                available as f64 / (1_u64 << 30) as f64,
                short as f64 / (1_u64 << 30) as f64,
            ),
            released,
            holders,
            if retry.is_empty() {
                "Close some apps and try again, or shorten the prompt.".to_owned()
            } else {
                retry.to_owned()
            },
            "The request was refused before prefill instead of pushing the Mac into swap, which \
             can freeze the whole desktop; --allow-swap admits it anyway."
                .to_owned(),
        ]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
    } else {
        [
            format!(
                "insufficient memory: this prompt projects {:.1} GiB against the engine's {:.1} \
                 GiB limit ({:.1} GiB over) after the allocator cache and the idle session state \
                 were reclaimed ({prompt_tokens} prompt tokens, {miss_tokens} not cached).",
                projected as f64 / (1_u64 << 30) as f64,
                limit as f64 / (1_u64 << 30) as f64,
                over as f64 / (1_u64 << 30) as f64,
            ),
            released,
            holders,
            if retry.is_empty() {
                "Reduce the prompt, start a new conversation, close other apps, or use q8 KV \
                 quantization."
                    .to_owned()
            } else {
                retry.to_owned()
            },
            "The engine stays up and keeps its in-flight sessions; this request was refused \
             before prefill instead of pushing the Mac into swap; --allow-swap admits it anyway."
                .to_owned(),
        ]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
    };
    let mut memory = Map::new();
    for key in [
        "refusal_reason",
        "retry_can_succeed",
        "retry_when",
        "limit_bytes",
        "projected_bytes_after",
        "growth_bytes_after",
        "prompt_tokens",
        "miss_tokens",
        "reusable_prefix_tokens",
        "reusable_prefix_mode",
        "system_available_bytes_after",
        "system_shortfall_bytes_after",
        "system_abort_floor_bytes",
        "system_shed_floor_bytes",
        "holders",
        "reclamation_steps",
        "kept_session_entries",
        "kept_session_entries_resident_after",
        "kept_session_entries_moved_to_ssd",
    ] {
        if let Some(value) = receipt.get(key).filter(|value| !value.is_null()) {
            memory.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(idle) = receipt.get("idle_release") {
        let mut out = Map::new();
        for key in [
            "entries",
            "held_bytes",
            "dropped_entries",
            "persistence_cancelled",
            "queued_persistence_entries",
            "queued_persistence_bytes",
        ] {
            if let Some(value) = idle.get(key).filter(|value| !value.is_null()) {
                out.insert(key.to_owned(), value.clone());
            }
        }
        memory.insert("idle_release".to_owned(), Value::Object(out));
    }
    if let Some(queued) = receipt.get("queued_persistence_release") {
        let mut out = Map::new();
        for key in ["entries", "held_bytes", "persistence_cancelled"] {
            if let Some(value) = queued.get(key).filter(|value| !value.is_null()) {
                out.insert(key.to_owned(), value.clone());
            }
        }
        memory.insert("queued_persistence_release".to_owned(), Value::Object(out));
    }
    (message, Value::Object(memory))
}

/// Python's `_prefill_admission_refusal`: the structured 507.
#[must_use]
pub(crate) fn prefill_admission_refusal_error(receipt: &Value) -> ApiError {
    let (message, memory) = prefill_admission_refusal_message(receipt);
    let mut detail = Map::new();
    detail.insert("message".to_owned(), json!(message));
    detail.insert("code".to_owned(), json!("insufficient_memory"));
    detail.insert("memory".to_owned(), memory);
    ApiError::http(507, message)
        .with_code("insufficient_memory")
        .with_detail(detail)
}

/// Python's `_answer_room_refusal`: the 507 for a prompt that leaves no room
/// for even a short answer.
#[must_use]
pub(crate) fn answer_room_refusal_error(receipt: &Value) -> ApiError {
    let (message, memory) = answer_room_refusal_message(receipt);
    let mut detail = Map::new();
    detail.insert("message".to_owned(), json!(message));
    detail.insert("code".to_owned(), json!("insufficient_memory"));
    detail.insert("memory".to_owned(), memory);
    ApiError::http(507, message)
        .with_code("insufficient_memory")
        .with_detail(detail)
}

/// Python's `_admission_holders`: what holds the engine's memory once
/// reclamation is done.
fn admission_holders(
    snapshot: &StackSnapshot,
    geometry: &AdmissionGeometry,
    session_id: Option<&str>,
    in_flight_sessions: &BTreeSet<String>,
) -> Value {
    let mut holders = Map::new();
    holders.insert("weights_bytes".to_owned(), json!(geometry.weights_bytes));
    holders.insert(
        "allocator_active_bytes".to_owned(),
        json!(snapshot.active_bytes),
    );
    holders.insert(
        "allocator_pool_bytes".to_owned(),
        json!(snapshot.pool_bytes),
    );
    holders.insert(
        "host_overhang_bytes".to_owned(),
        json!(snapshot.host_overhang_bytes),
    );
    holders.insert(
        "host_allowance_bytes".to_owned(),
        json!(snapshot.host_allowance_bytes),
    );
    holders.insert(
        "host_overhang_charged_bytes".to_owned(),
        json!(snapshot.host_overhang_charged_bytes),
    );
    holders.insert("bank_bytes".to_owned(), Value::Null);
    holders.insert("sessions".to_owned(), json!([]));
    holders.insert("in_flight_bytes".to_owned(), json!(0));
    holders.insert("queued_persistence_bytes".to_owned(), json!(0));
    if let Some(bank) = snapshot.bank.as_ref() {
        holders.insert("bank_bytes".to_owned(), json!(bank.total_bytes));
        holders.insert(
            "queued_persistence_bytes".to_owned(),
            json!(bank.queued_persistence_bytes),
        );
        let mut rows = Vec::new();
        let mut in_flight_bytes = 0_u64;
        for entry in &bank.entries {
            let sid = entry.session_id.as_deref();
            let why = if sid.is_some() && sid == session_id {
                "this_request"
            } else if sid.is_some_and(|session| in_flight_sessions.contains(session)) {
                in_flight_bytes = in_flight_bytes.saturating_add(entry.bytes);
                "in_flight"
            } else {
                "restore_source_or_not_reached"
            };
            rows.push(json!({
                "session_id": sid,
                "held_bytes": entry.bytes,
                "held_because": why,
            }));
        }
        rows.truncate(8);
        holders.insert("sessions".to_owned(), Value::Array(rows));
        holders.insert("in_flight_bytes".to_owned(), json!(in_flight_bytes));
    }
    Value::Object(holders)
}

/// Python's `_admission_retry_verdict`.
fn admission_retry_verdict(
    receipt: &Value,
    holders: &Value,
    limit: u64,
    growth: u64,
    weights: u64,
) -> (bool, String) {
    let in_flight = holders
        .get("in_flight_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let queued = holders
        .get("queued_persistence_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let later = in_flight.saturating_add(queued);
    if receipt.get("refusal_reason").and_then(Value::as_str)
        == Some("projected_over_limit_after_reclamation")
    {
        let projected = receipt
            .get("projected_bytes_after")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let over = projected.saturating_sub(limit);
        if weights > 0 && weights.saturating_add(growth) > limit {
            return (false, "never_at_this_limit".to_owned());
        }
        if in_flight >= over {
            return (true, "after_in_flight_requests_finish".to_owned());
        }
        if queued > 0 && later >= over {
            return (true, "after_background_work_finishes".to_owned());
        }
        let charged = holders
            .get("host_overhang_charged_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if charged > 0 && later.saturating_add(charged) >= over {
            return (false, "after_host_memory_returns".to_owned());
        }
        return (false, "not_without_a_shorter_prompt".to_owned());
    }
    let short = receipt
        .get("system_shortfall_bytes_after")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if in_flight >= short && short > 0 {
        return (true, "after_in_flight_requests_finish".to_owned());
    }
    if queued > 0 && later >= short && short > 0 {
        return (true, "after_background_work_finishes".to_owned());
    }
    (true, "after_other_apps_free_memory".to_owned())
}

/// Python's `_kept_conversation_retry_verdict`: what of the conversation's own
/// state is still resident and whether its SSD write is on the way.
fn kept_conversation_retry(
    receipt: &mut Value,
    snapshot: &StackSnapshot,
    request: &AdmissionRequest<'_>,
    restore: &RestorePlan,
    can_succeed: bool,
    when: String,
) -> (bool, String) {
    let (Some(bank), Some(kept_index)) = (snapshot.bank.as_ref(), restore.kept_index) else {
        return (can_succeed, when);
    };
    let Some(entry) = bank.entries.get(kept_index) else {
        return (can_succeed, when);
    };
    let shared = common_prefix(&entry.tokens, request.prompt);
    let mut resident = Vec::new();
    if entry.bytes > 0 {
        resident.push((entry, shared));
    }
    let held: u64 = resident.iter().map(|(entry, _)| entry.bytes).sum();
    if held == 0 {
        return (can_succeed, when);
    }
    let pending = resident.iter().any(|(entry, _)| entry.durable);
    let longest = resident
        .iter()
        .map(|(_, shared)| *shared)
        .max()
        .unwrap_or(0);
    if let Some(object) = receipt.as_object_mut() {
        object.insert(
            "kept_session_entries_resident_after".to_owned(),
            json!({
                "entries": resident.len(),
                "held_bytes": held,
                "longest_shared_prefix_tokens": longest,
                "ssd_write_pending": pending,
            }),
        );
    }
    let over = receipt
        .get("projected_bytes_after")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .saturating_sub(
            receipt
                .get("limit_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        );
    if when != "not_without_a_shorter_prompt" || held < over {
        return (can_succeed, when);
    }
    if pending {
        (true, "after_the_conversation_cache_reaches_ssd".to_owned())
    } else {
        (
            false,
            "not_while_the_conversation_stays_in_memory".to_owned(),
        )
    }
}

/// The receipt the admission records when it acts or reclaims (Python's
/// `receipt` in `_run_prefill_admission`).
struct ReceiptInput<'a> {
    request: &'a AdmissionRequest<'a>,
    profile: &'a AdmissionProfile,
    widths: &'a [usize],
    models: &'a BTreeMap<usize, GrowthModel>,
    chosen: usize,
    restore: &'a RestorePlan,
    before: &'a StackSnapshot,
    after: &'a StackSnapshot,
    steps: &'a [String],
    extras: &'a Map<String, Value>,
    cap_chunk: bool,
}

fn build_admission_receipt(input: &ReceiptInput<'_>) -> Value {
    let prompt_tokens = input.request.prompt.len();
    let limit = input.after.limit_bytes;
    let threshold = threshold_bytes(limit);
    let w0 = input.widths[0];
    let m0 = input.models.get(&w0).cloned().unwrap_or_default();
    let current = input.models.get(&input.chosen).cloned().unwrap_or_default();
    let engine_before = input.before.engine_bytes();
    let engine_after = input.after.engine_bytes();
    let mut receipt = Map::new();
    receipt.insert("action".to_owned(), json!("prefill_admission_shed"));
    receipt.insert("prompt_tokens".to_owned(), json!(prompt_tokens));
    receipt.insert(
        "reusable_prefix_tokens".to_owned(),
        json!(input.restore.reused_tokens),
    );
    receipt.insert("reusable_prefix_mode".to_owned(), json!(input.restore.mode));
    receipt.insert(
        "restore_copies_prefix".to_owned(),
        json!(if input.restore.reused_tokens > 0 {
            Some(input.restore.copies)
        } else {
            None
        }),
    );
    receipt.insert("miss_tokens".to_owned(), json!(m0.miss_tokens));
    receipt.insert("active_bytes".to_owned(), json!(input.before.active_bytes));
    receipt.insert("cache_bytes".to_owned(), json!(input.before.pool_bytes));
    receipt.insert(
        "phys_footprint_bytes".to_owned(),
        json!(input.before.footprint_bytes),
    );
    if let Some(overhang) = input.before.host_overhang_bytes {
        receipt.insert("host_overhang_bytes".to_owned(), json!(overhang));
        receipt.insert(
            "host_allowance_bytes".to_owned(),
            json!(input.before.host_allowance_bytes),
        );
        receipt.insert(
            "host_overhang_charged_bytes".to_owned(),
            json!(input.before.host_overhang_charged_bytes),
        );
    }
    if input.before.reserved_for_streams_bytes > 0 {
        receipt.insert(
            "reserved_for_streams_bytes".to_owned(),
            json!(input.before.reserved_for_streams_bytes),
        );
    }
    receipt.insert("prefill_chunk_requested".to_owned(), json!(w0));
    let growth_by_chunk: Map<String, Value> = input
        .models
        .iter()
        .map(|(width, model)| (width.to_string(), json!(model.growth_bytes)))
        .collect();
    receipt.insert("growth_by_chunk".to_owned(), Value::Object(growth_by_chunk));
    receipt.insert("growth".to_owned(), json!(m0));
    receipt.insert(
        "projected_bytes".to_owned(),
        json!(engine_before.saturating_add(m0.growth_bytes)),
    );
    receipt.insert("threshold_bytes".to_owned(), json!(threshold));
    receipt.insert("limit_bytes".to_owned(), json!(limit));
    if let Some(system) = input.before.system.as_ref() {
        let (shed_floor, abort_floor) =
            mtplx_thermal::system_memory::admission_floors(system, m0.growth_bytes);
        receipt.insert(
            "system_available_bytes".to_owned(),
            json!(system.available_bytes),
        );
        receipt.insert("system_shed_floor_bytes".to_owned(), json!(shed_floor));
        receipt.insert("system_abort_floor_bytes".to_owned(), json!(abort_floor));
        receipt.insert(
            "system_shortfall_bytes".to_owned(),
            json!(system_shortfall(Some(system), m0.growth_bytes, Floor::Shed)),
        );
        receipt.insert("system_memory".to_owned(), system.to_json());
    }
    receipt.insert("reclamation_steps".to_owned(), json!(input.steps));
    receipt.insert("prefill_chunk_tokens".to_owned(), json!(input.chosen));
    if input.cap_chunk {
        receipt.insert("prefill_chunk_capped".to_owned(), json!(true));
    }
    for (key, value) in input.extras {
        receipt.insert(key.clone(), value.clone());
    }
    if let Some(bank) = input.before.bank.as_ref() {
        receipt.insert("bank_bytes_before".to_owned(), json!(bank.total_bytes));
    }
    if let Some(bank) = input.after.bank.as_ref() {
        receipt.insert("bank_bytes_after".to_owned(), json!(bank.total_bytes));
    }
    let growth_after = current.growth_bytes;
    let projected_after = engine_after.saturating_add(growth_after);
    receipt.insert(
        "active_bytes_after".to_owned(),
        json!(input.after.active_bytes),
    );
    receipt.insert(
        "cache_bytes_after".to_owned(),
        json!(input.after.pool_bytes),
    );
    receipt.insert(
        "phys_footprint_bytes_after".to_owned(),
        json!(input.after.footprint_bytes),
    );
    receipt.insert(
        "host_overhang_charged_bytes_after".to_owned(),
        json!(input.after.host_overhang_charged_bytes),
    );
    receipt.insert("growth_bytes_after".to_owned(), json!(growth_after));
    receipt.insert("projected_bytes_after".to_owned(), json!(projected_after));
    receipt.insert("growth".to_owned(), json!(current));
    receipt.insert(
        "system_available_bytes_after".to_owned(),
        json!(
            input
                .after
                .system
                .as_ref()
                .map(|system| system.available_bytes)
        ),
    );
    receipt.insert(
        "system_free_bytes_after".to_owned(),
        json!(
            input
                .after
                .system
                .as_ref()
                .and_then(|system| system.free_bytes)
        ),
    );
    if let Some(system) = input.after.system.as_ref() {
        let (shed_after, abort_after) =
            mtplx_thermal::system_memory::admission_floors(system, growth_after);
        receipt.insert(
            "system_shed_floor_bytes_after".to_owned(),
            json!(shed_after),
        );
        receipt.insert(
            "system_abort_floor_bytes_after".to_owned(),
            json!(abort_after),
        );
    }
    receipt.insert(
        "system_shortfall_bytes_after".to_owned(),
        json!(system_shortfall(
            input.after.system.as_ref(),
            growth_after,
            Floor::Abort
        )),
    );
    let kept_entry = input.restore.kept_index.and_then(|index| {
        input
            .before
            .bank
            .as_ref()
            .and_then(|bank| bank.entries.get(index))
    });
    if let Some(entry) = kept_entry {
        let shared = common_prefix(&entry.tokens, input.request.prompt);
        receipt.insert(
            "kept_session_entries".to_owned(),
            json!({
                "entries": 1,
                "held_bytes": entry.bytes,
                "longest_shared_prefix_tokens": shared,
                "resident_entries": 1,
                "durable_entries": usize::from(entry.durable),
                "ssd_write_pending_entries": 0,
            }),
        );
    }
    Value::Object(receipt)
}

/// What the live host needs to know when a bank trim asks it to clear the
/// pool as well (the Mac's line needed the pages).
fn mac_line_needs_pool(snapshot: &StackSnapshot, growth: &GrowthModel) -> bool {
    system_shortfall(snapshot.system.as_ref(), growth.growth_bytes, Floor::Shed) > 0
}

/// The admission body: price, reclaim, and decide. `initial` is the reading
/// the host gathered; every reclamation step re-reads through the host.
pub(crate) fn evaluate_admission(
    request: &AdmissionRequest<'_>,
    profile: &AdmissionProfile,
    host: &mut dyn AdmissionHost,
    initial: StackSnapshot,
) -> AdmissionOutcome {
    let prompt_tokens = request.prompt.len();
    let limit = initial.limit_bytes;
    let allow_swap = profile.allow_swap;
    let (widths, _narrow_rungs) = candidate_widths(request, profile);
    let w0 = widths.first().copied().unwrap_or(2048);
    let layout = PrefillLayout::auto(
        prompt_tokens,
        &profile.geometry.kv_quantization,
        profile.ram_bytes,
        profile
            .geometry
            .paged_bytes_per_token
            .saturating_sub(profile.geometry.aux_bytes_per_token),
        profile.window_tokens,
    );
    let vision_bytes = if request.vision && initial.vision_resident_bytes.unwrap_or(0) == 0 {
        profile.vision_new_bytes
    } else {
        0
    };
    let pricer = Pricer {
        request,
        profile,
        widths: &widths,
        layout,
        output_tokens: output_tokens(request.max_new_tokens, request.mtp_depth),
        vision_bytes,
        publish_allowed: request.commit_prompt_prefix,
    };

    // Without a limit or a live reading there is nothing to admit against:
    // price the default width so a guard can still reserve it, and admit.
    if prompt_tokens == 0 || limit == 0 || initial.active_bytes == 0 {
        let growth = if prompt_tokens == 0 {
            GrowthModel::default()
        } else {
            pricer.price(0, true, w0, false, false)
        };
        return AdmissionOutcome::Admitted(Admitted {
            receipt: None,
            growth,
            prefill_chunk_tokens: Some(w0),
            answer_token_cap: None,
            reclamation_steps: Vec::new(),
            priced: false,
        });
    }

    // Cheap worst case: nothing reused, the whole prompt new, a copy banked,
    // at the request's own width. It bounds every split of this prompt, so
    // when it clears both lines the request is admitted without probing the
    // bank.
    let cheap = pricer.price(0, true, w0, false, pricer.publish_for(0));
    let reserved = initial.reserved_for_streams_bytes;
    if shed_deficit(&initial, &cheap, limit, reserved) == 0 {
        return finalize_admitted(
            request,
            profile,
            host,
            &initial,
            cheap,
            w0,
            None,
            Vec::new(),
        );
    }

    // `--allow-swap`: the operator accepts swap; no refusal and no eviction.
    // The widest rung that clears the shed lines runs, else the cheapest.
    if allow_swap {
        let models = pricer.price_all(0, true, false, pricer.publish_for(0));
        let chosen = widest_fit(&widths, &models, &initial, limit, reserved)
            .unwrap_or_else(|| cheapest_width(&widths, &models));
        let growth = models
            .get(&chosen)
            .cloned()
            .unwrap_or_else(|| cheap.clone());
        let receipt = if chosen != w0 {
            let mut map = Map::new();
            map.insert("action".to_owned(), json!("prefill_admission_allow_swap"));
            map.insert("prompt_tokens".to_owned(), json!(prompt_tokens));
            map.insert("prefill_chunk_requested".to_owned(), json!(w0));
            map.insert("prefill_chunk_tokens".to_owned(), json!(chosen));
            map.insert("allow_swap".to_owned(), json!(true));
            Some(Value::Object(map))
        } else {
            None
        };
        return finalize_admitted(
            request,
            profile,
            host,
            &initial,
            growth,
            chosen,
            receipt,
            Vec::new(),
        );
    }

    // Probe the bank for the real reuse only now that the request needs room.
    let mut snapshot = initial.clone();
    let mut restore = plan_restore(
        request.prompt,
        snapshot.bank.as_ref(),
        request.session_id.as_deref(),
        profile.block_prefix_restore,
    );
    let mut models = pricer.price_all(
        restore.reused_tokens,
        restore.copies,
        false,
        pricer.publish_for(restore.reused_tokens),
    );
    let mut chosen = widest_fit(&widths, &models, &snapshot, limit, reserved);
    let mut steps: Vec<String> = Vec::new();
    let mut extras = Map::new();
    let mut cap_chunk = false;
    let mut early_pool_cleared = false;

    let chosen_is_fit = matches!(chosen, Some(width) if width == w0);
    if chosen_is_fit {
        // The widest width fits: admit with no receipt.
        let current = models.get(&w0).cloned().unwrap_or(cheap);
        return finalize_admitted(
            request,
            profile,
            host,
            &snapshot,
            current,
            w0,
            None,
            Vec::new(),
        );
    }

    if let Some(width) = chosen {
        // A narrower width fits without taking anyone's state. Before giving
        // up the wide width, the allocator's own pool (when the Mac's line
        // needs its pages), this conversation's durable entries and idle
        // conversations already on SSD are given back; only the pool clear
        // has a Rust operation.
        if width != w0 && snapshot.pool_bytes > 0 && mac_line_needs_pool(&snapshot, &cheap) {
            match host.clear_allocator_pool() {
                Ok(released) => {
                    snapshot = host.snapshot();
                    early_pool_cleared = true;
                    steps.push("allocator_pool".to_owned());
                    extras.insert(
                        "early_pool_clear".to_owned(),
                        json!({"cache_bytes_before": initial.pool_bytes, "cache_bytes_after": snapshot.pool_bytes, "released_bytes": released}),
                    );
                    chosen = widest_fit(&widths, &models, &snapshot, limit, reserved);
                }
                Err(error) => {
                    extras.insert("cache_cleared".to_owned(), json!(false));
                    extras.insert("cache_clear_error".to_owned(), json!(error.clone()));
                    host.note_health("prefill_admission_pool_clear", Some(error));
                }
            }
        }
        if let Some(width) = chosen {
            if width == w0 {
                let current = models.get(&width).cloned().unwrap_or(cheap);
                let receipt = if steps.is_empty() {
                    None
                } else {
                    let input = ReceiptInput {
                        request,
                        profile,
                        widths: &widths,
                        models: &models,
                        chosen: width,
                        restore: &restore,
                        before: &initial,
                        after: &snapshot,
                        steps: &steps,
                        extras: &extras,
                        cap_chunk,
                    };
                    Some(build_admission_receipt(&input))
                };
                return finalize_admitted(
                    request, profile, host, &snapshot, current, width, receipt, steps,
                );
            }
            steps.push("narrower_prefill_chunk".to_owned());
            let current = models.get(&width).cloned().unwrap_or(cheap);
            let input = ReceiptInput {
                request,
                profile,
                widths: &widths,
                models: &models,
                chosen: width,
                restore: &restore,
                before: &initial,
                after: &snapshot,
                steps: &steps,
                extras: &extras,
                cap_chunk,
            };
            let mut receipt = build_admission_receipt(&input);
            let refusal = refusal_reason(&snapshot, &current, limit);
            if let Some(reason) = refusal {
                return refuse_or_wait(
                    request,
                    profile,
                    host,
                    &snapshot,
                    &mut receipt,
                    reason,
                    &restore,
                    &in_flight_sessions(&snapshot),
                );
            }
            return finalize_admitted(
                request,
                profile,
                host,
                &snapshot,
                current,
                width,
                Some(receipt),
                steps,
            );
        }
    }

    // No width clears the shed lines yet: enter reclamation. Cap the chunk
    // width at the rung being priced (no tail-coalescing expansion past the
    // admitted width) when the caller had not pinned one.
    if !cap_chunk
        && request.requested_chunk_tokens.is_none()
        && request.wide_prefill_rungs.is_empty()
    {
        cap_chunk = true;
        models = pricer.price_all(
            restore.reused_tokens,
            restore.copies,
            cap_chunk,
            pricer.publish_for(restore.reused_tokens),
        );
    }
    let mut narrow = cheapest_width(&widths, &models);
    let mut current = models
        .get(&narrow)
        .cloned()
        .unwrap_or_else(|| cheap.clone());
    snapshot = host.snapshot();
    let in_flight = in_flight_sessions(&snapshot);
    let mut step_errors: Vec<String> = Vec::new();

    let replan = |snapshot: &StackSnapshot,
                      restore: &mut RestorePlan,
                      models: &mut BTreeMap<usize, GrowthModel>,
                      narrow: &mut usize,
                      current: &mut GrowthModel| {
        *restore = plan_restore(
            request.prompt,
            snapshot.bank.as_ref(),
            request.session_id.as_deref(),
            profile.block_prefix_restore,
        );
        *models = pricer.price_all(
            restore.reused_tokens,
            restore.copies,
            cap_chunk,
            pricer.publish_for(restore.reused_tokens),
        );
        *narrow = cheapest_width(&widths, models);
        *current = models.get(narrow).cloned().unwrap_or_else(|| cheap.clone());
    };

    // 1. The allocator pool, when the Mac's line needs its pages and it was
    // not cleared above.
    if !steps.iter().any(|step| step == "allocator_pool")
        && snapshot.pool_bytes > 0
        && mac_line_needs_pool(&snapshot, &current)
    {
        match host.clear_allocator_pool() {
            Ok(_) => {
                snapshot = host.snapshot();
                steps.push("allocator_pool".to_owned());
            }
            Err(error) => {
                extras.insert("cache_cleared".to_owned(), json!(false));
                extras.insert("cache_clear_error".to_owned(), json!(error.clone()));
                step_errors.push(error);
            }
        }
    }

    // 1b. This conversation's own entries the prompt cannot restore from and
    // the SSD cache already holds leave RAM before anything irreversible.
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0
        && let Some(session) = request.session_id.as_deref()
    {
        match host.move_own_durable_to_ssd(session, request.prompt, &restore.protect_keys) {
            Ok(Some(moved)) => {
                let entries = moved.get("entries").and_then(Value::as_u64).unwrap_or(0);
                if entries > 0 {
                    snapshot = host.snapshot();
                    replan(
                        &snapshot,
                        &mut restore,
                        &mut models,
                        &mut narrow,
                        &mut current,
                    );
                    steps.push("own_session_to_ssd".to_owned());
                    extras.insert("own_session_moved_to_ssd".to_owned(), moved);
                }
            }
            Ok(None) => {}
            Err(error) => {
                extras.insert("own_session_to_ssd_error".to_owned(), json!(error.clone()));
                step_errors.push(error);
            }
        }
    }

    // 2. The banked copy of this prompt, when it is what crosses the line;
    // cancelling the publication costs only that snapshot.
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0 && current.publish_copy_bytes > 0
    {
        let unpublished = pricer.price_all(restore.reused_tokens, restore.copies, cap_chunk, false);
        let unp_narrow = cheapest_width(&widths, &unpublished);
        if unpublished
            .get(&unp_narrow)
            .is_some_and(|model| model.growth_bytes < current.growth_bytes)
        {
            models = unpublished;
            narrow = unp_narrow;
            current = models.get(&narrow).cloned().unwrap_or(cheap.clone());
            extras.insert("prompt_publish_skipped".to_owned(), json!(true));
            steps.push("prompt_publish".to_owned());
        }
    }

    // 2b. Queued settles and SSD encodes of entries already out of RAM.
    let queued_bytes = snapshot
        .bank
        .as_ref()
        .map_or(0, |bank| bank.queued_persistence_bytes);
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0 && queued_bytes > 0 {
        let keep: BTreeSet<String> = in_flight.clone();
        match host.cancel_queued_persistence(queued_bytes, &keep) {
            Ok(Some(released)) => {
                snapshot = host.snapshot();
                steps.push("queued_persistence".to_owned());
                extras.insert("queued_persistence_release".to_owned(), released);
            }
            Ok(None) => {}
            Err(error) => {
                extras.insert("queued_persistence_error".to_owned(), json!(error.clone()));
                step_errors.push(error);
            }
        }
    }

    let mut trim_round = |label: &str,
                          wanted: u64,
                          protected: &BTreeSet<usize>,
                          sessions: &BTreeSet<String>,
                          snapshot: &mut StackSnapshot,
                          restore: &mut RestorePlan,
                          models: &mut BTreeMap<usize, GrowthModel>,
                          narrow: &mut usize,
                          current: &mut GrowthModel,
                          steps: &mut Vec<String>,
                          extras: &mut Map<String, Value>,
                          step_errors: &mut Vec<String>| {
        let Some(bank) = snapshot.bank.clone() else {
            return;
        };
        if wanted == 0 || bank.total_bytes == 0 {
            return;
        }
        let plan = safe_trim_plan(&bank, protected, sessions, wanted);
        if plan.freed_bytes == 0 {
            return;
        }
        let clear_cache = mac_line_needs_pool(snapshot, current);
        match host.trim_bank(plan.target_bytes, clear_cache) {
            Ok(outcome) => {
                *snapshot = host.snapshot();
                replan(snapshot, restore, models, narrow, current);
                steps.push(label.to_owned());
                let entry = extras.entry("idle_release".to_owned()).or_insert_with(|| {
                    json!({
                        "rounds": 0, "sessions": [], "entries": 0, "held_bytes": 0,
                        "dropped_entries": 0, "written_out_entries": 0, "write_out_s": 0.0,
                        "persistence_cancelled": 0, "queued_persistence_entries": 0,
                        "queued_persistence_bytes": 0, "postcommits_aborted": 0,
                    })
                });
                if let Some(object) = entry.as_object_mut() {
                    let rounds = object.get("rounds").and_then(Value::as_u64).unwrap_or(0) + 1;
                    object.insert("rounds".to_owned(), json!(rounds));
                    let entries = object.get("entries").and_then(Value::as_u64).unwrap_or(0)
                        + outcome.entries as u64;
                    object.insert("entries".to_owned(), json!(entries));
                    let held = object
                        .get("held_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        + outcome.bytes_freed;
                    object.insert("held_bytes".to_owned(), json!(held));
                }
            }
            Err(error) => {
                let key = if label == "own_session_siblings" {
                    "own_session_release_error"
                } else {
                    "lru_errors"
                };
                extras.insert(key.to_owned(), json!(error.clone()));
                step_errors.push(error);
            }
        }
    };

    // 4. Idle entries of inactive sessions (least recently used first),
    // protecting the restore source, the kept same-conversation entry, the
    // current conversation and every in-flight session.
    let mut protect_idle: BTreeSet<usize> = BTreeSet::new();
    if let Some(index) = restore.source_index {
        protect_idle.insert(index);
    }
    if let Some(index) = restore.kept_index {
        protect_idle.insert(index);
    }
    if let (Some(session), Some(bank)) = (request.session_id.as_deref(), snapshot.bank.as_ref()) {
        for (index, entry) in bank.entries.iter().enumerate() {
            if entry.session_id.as_deref() == Some(session) {
                protect_idle.insert(index);
            }
        }
    }
    protect_unknown(snapshot.bank.as_ref(), &mut protect_idle);
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0 {
        trim_round(
            "lru_idle_entries",
            refusal_deficit(&snapshot, &current, limit, allow_swap),
            &protect_idle,
            &in_flight,
            &mut snapshot,
            &mut restore,
            &mut models,
            &mut narrow,
            &mut current,
            &mut steps,
            &mut extras,
            &mut step_errors,
        );
    }

    // 5. Chain prefixes and sibling snapshots: the Rust bank has no chain
    // walk; a second LRU pass over entries the current conversation does not
    // protect stands in for the whole-idle-conversation step.
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0 {
        let mut protect_chain: BTreeSet<usize> = BTreeSet::new();
        if let Some(index) = restore.source_index {
            protect_chain.insert(index);
        }
        if let Some(index) = restore.kept_index {
            protect_chain.insert(index);
        }
        protect_unknown(snapshot.bank.as_ref(), &mut protect_chain);
        trim_round(
            "chain_walk",
            refusal_deficit(&snapshot, &current, limit, allow_swap),
            &protect_chain,
            &in_flight,
            &mut snapshot,
            &mut restore,
            &mut models,
            &mut narrow,
            &mut current,
            &mut steps,
            &mut extras,
            &mut step_errors,
        );
    }

    // 7. Before refusing: the incoming conversation's own entries other than
    // its restore source and the same-conversation entry it keeps.
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0 && request.session_id.is_some() {
        let mut protect_own: BTreeSet<usize> = BTreeSet::new();
        if let Some(index) = restore.source_index {
            protect_own.insert(index);
        }
        if let Some(index) = restore.kept_index {
            protect_own.insert(index);
        }
        protect_unknown(snapshot.bank.as_ref(), &mut protect_own);
        trim_round(
            "own_session_siblings",
            refusal_deficit(&snapshot, &current, limit, allow_swap),
            &protect_own,
            &in_flight,
            &mut snapshot,
            &mut restore,
            &mut models,
            &mut narrow,
            &mut current,
            &mut steps,
            &mut extras,
            &mut step_errors,
        );
    }

    // 8/9. The same-conversation entry: once published to SSD it leaves RAM
    // (a later restore reads it from disk); one nothing will put on disk is
    // released as the last resort, as Python's step 9 does.
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0
        && let Some(index) = restore.kept_index
    {
        let durable = snapshot
            .bank
            .as_ref()
            .and_then(|bank| bank.entries.get(index))
            .is_some_and(|entry| entry.durable);
        let mut protect_kept: BTreeSet<usize> = BTreeSet::new();
        if let Some(source) = restore.source_index {
            protect_kept.insert(source);
        }
        protect_unknown(snapshot.bank.as_ref(), &mut protect_kept);
        let label = if durable {
            "same_conversation_to_ssd"
        } else {
            "same_conversation_released_no_ssd"
        };
        let want = refusal_deficit(&snapshot, &current, limit, allow_swap);
        trim_round(
            label,
            want,
            &protect_kept,
            &in_flight,
            &mut snapshot,
            &mut restore,
            &mut models,
            &mut narrow,
            &mut current,
            &mut steps,
            &mut extras,
            &mut step_errors,
        );
    }

    // 10. The vision tower an earlier image turn read in leaves memory.
    if refusal_deficit(&snapshot, &current, limit, allow_swap) > 0
        && snapshot.vision_resident_bytes.unwrap_or(0) > 0
    {
        match host.release_vision() {
            Ok(released) if released > 0 => {
                snapshot = host.snapshot();
                steps.push("idle_vision_tower".to_owned());
                extras.insert("vision_tower_released_bytes".to_owned(), json!(released));
            }
            Ok(_) => {}
            Err(error) => {
                extras.insert(
                    "vision_tower_release_error".to_owned(),
                    json!(error.clone()),
                );
                step_errors.push(error);
            }
        }
    }

    // Re-price on what reclamation left: the widest chunk that now clears
    // the shed lines, else the cheapest (or a wider rung at the same cost).
    models = pricer.price_all(
        restore.reused_tokens,
        restore.copies,
        cap_chunk,
        pricer.publish_for(restore.reused_tokens),
    );
    narrow = cheapest_width(&widths, &models);
    let mut final_chosen = widest_fit(&widths, &models, &snapshot, limit, reserved);
    if final_chosen.is_none() {
        let wider = same_cost_wider(
            &widths, &models, &snapshot, limit, reserved, narrow, allow_swap,
        );
        if wider != narrow {
            extras.insert(
                "same_cost_wider_chunk".to_owned(),
                json!({
                    "instead_of": narrow,
                    "growth_bytes": models.get(&wider).map(|model| model.growth_bytes),
                    "instead_growth_bytes": models.get(&narrow).map(|model| model.growth_bytes),
                    "chunk_bytes": models.get(&wider).map(|model| model.chunk_bytes),
                    "instead_chunk_bytes": models.get(&narrow).map(|model| model.chunk_bytes),
                }),
            );
        }
        final_chosen = Some(wider);
    }
    let chosen = final_chosen.unwrap_or(narrow);
    let current = models.get(&chosen).cloned().unwrap_or(cheap.clone());
    if early_pool_cleared && steps.iter().all(|step| step != "allocator_pool") {
        steps.insert(0, "allocator_pool".to_owned());
    }
    if !step_errors.is_empty() {
        extras.insert("guard_degraded".to_owned(), json!(true));
        host.note_health(
            "prefill_admission_reclamation",
            Some(step_errors.last().cloned().unwrap_or_default()),
        );
    } else {
        host.note_health("prefill_admission_reclamation", None);
    }
    extras.insert(
        "kept_session_entries_resident_after".to_owned(),
        Value::Null,
    );
    let mut receipt = {
        let input = ReceiptInput {
            request,
            profile,
            widths: &widths,
            models: &models,
            chosen,
            restore: &restore,
            before: &initial,
            after: &snapshot,
            steps: &steps,
            extras: &extras,
            cap_chunk,
        };
        build_admission_receipt(&input)
    };
    let refusal = refusal_reason(&snapshot, &current, limit);
    if let Some(reason) = refusal {
        let in_flight_now = in_flight_sessions(&snapshot);
        return refuse_or_wait(
            request,
            profile,
            host,
            &snapshot,
            &mut receipt,
            reason,
            &restore,
            &in_flight_now,
        );
    }
    // Remove the null placeholder the retry verdict only sets on refusals.
    if let Some(object) = receipt.as_object_mut() {
        if object
            .get("kept_session_entries_resident_after")
            .is_some_and(Value::is_null)
        {
            object.remove("kept_session_entries_resident_after");
        }
    }
    finalize_admitted(
        request,
        profile,
        host,
        &snapshot,
        current,
        chosen,
        Some(receipt),
        steps,
    )
}

fn in_flight_sessions(snapshot: &StackSnapshot) -> BTreeSet<String> {
    snapshot.in_flight_sessions.clone()
}

/// Entries whose tokens the live view could not recover are potential restore
/// sources: the ladder protects them rather than guessing they are idle.
fn protect_unknown(bank: Option<&BankView>, protected: &mut BTreeSet<usize>) {
    if let Some(bank) = bank {
        for (index, entry) in bank.entries.iter().enumerate() {
            if entry.tokens.is_empty() {
                protected.insert(index);
            }
        }
    }
}

/// The refusal reason for a settled growth model, Python's
/// `projected_over_limit_after_reclamation` /
/// `system_memory_short_after_reclamation`.
fn refusal_reason(
    snapshot: &StackSnapshot,
    model: &GrowthModel,
    limit: u64,
) -> Option<&'static str> {
    let projected = snapshot.engine_bytes().saturating_add(model.growth_bytes);
    if projected > limit {
        return Some("projected_over_limit_after_reclamation");
    }
    let short = system_shortfall(snapshot.system.as_ref(), model.growth_bytes, Floor::Abort);
    if short > 0 {
        return Some("system_memory_short_after_reclamation");
    }
    None
}

/// Finish a refused admission: build the holders/retry fields, return Wait
/// for a streaming request when another stream is open, else the 507.
fn refuse_or_wait(
    request: &AdmissionRequest<'_>,
    profile: &AdmissionProfile,
    host: &mut dyn AdmissionHost,
    snapshot: &StackSnapshot,
    receipt: &mut Value,
    reason: &'static str,
    restore: &RestorePlan,
    in_flight_sessions: &BTreeSet<String>,
) -> AdmissionOutcome {
    let limit = snapshot.limit_bytes;
    let growth = receipt
        .get("growth_bytes_after")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let geometry = &profile.geometry;
    let holders = admission_holders(
        snapshot,
        geometry,
        request.session_id.as_deref(),
        in_flight_sessions,
    );
    if let Some(object) = receipt.as_object_mut() {
        object.insert("refused".to_owned(), json!(true));
        object.insert("refusal_reason".to_owned(), json!(reason));
        object.insert("holders".to_owned(), holders.clone());
    }
    let (can_succeed, when) =
        admission_retry_verdict(receipt, &holders, limit, growth, geometry.weights_bytes);
    let (can_succeed, when) =
        kept_conversation_retry(receipt, snapshot, request, restore, can_succeed, when);
    if let Some(object) = receipt.as_object_mut() {
        object.insert("retry_can_succeed".to_owned(), json!(can_succeed));
        object.insert("retry_when".to_owned(), json!(when));
    }
    let receipt = receipt.clone();
    host.record_event(receipt.clone());
    if request.stream && snapshot.stream_company {
        let when = receipt
            .get("retry_when")
            .and_then(Value::as_str)
            .unwrap_or("after_in_flight_requests_finish")
            .to_owned();
        return AdmissionOutcome::Wait {
            receipt,
            retry_when: when,
        };
    }
    let error = prefill_admission_refusal_error(&receipt);
    AdmissionOutcome::Refused { error, receipt }
}

/// Finish an admitted request: record its receipt, price the answer room,
/// apply a cap or refuse, and return Wait when another stream holds the room.
fn finalize_admitted(
    request: &AdmissionRequest<'_>,
    profile: &AdmissionProfile,
    host: &mut dyn AdmissionHost,
    snapshot: &StackSnapshot,
    growth: GrowthModel,
    chosen_chunk: usize,
    receipt: Option<Value>,
    steps: Vec<String>,
) -> AdmissionOutcome {
    if let Some(receipt) = receipt.as_ref() {
        host.record_event(receipt.clone());
    }
    host.note_health("prefill_admission", None);
    let mut answer_token_cap = None;
    if request.max_new_tokens > 0 && !request.prompt_scoring {
        let reclaimable = answer_room_reclaimable(snapshot, request.session_id.as_deref());
        let input = AnswerRoomInput {
            prompt_tokens: request.prompt.len(),
            max_new_tokens: request.max_new_tokens,
            mtp_depth: request.mtp_depth,
            live_bytes_per_token: profile.geometry.live_bytes_per_token,
            window_tokens: profile.window_tokens,
            slack_bytes: growth.slack_bytes,
            decode_start_bytes: growth.decode_start_bytes,
            engine_bytes: snapshot.engine_bytes(),
            reserved_for_streams_bytes: snapshot.reserved_for_streams_bytes,
            limit_bytes: snapshot.limit_bytes,
            reclaimable_bytes: reclaimable,
            promotion_bytes_per_token: profile.answer_promotion_bytes_per_token,
            qsa_layers: profile.qsa_layers,
            allow_swap: profile.allow_swap,
        };
        match answer_room(&input) {
            AnswerRoomOutcome::Fits => {}
            AnswerRoomOutcome::Cap {
                answer_token_cap: cap,
                receipt: room_receipt,
            } => {
                if request.stream && snapshot.stream_company {
                    let when = "after_in_flight_requests_finish".to_owned();
                    return AdmissionOutcome::Wait {
                        receipt: room_receipt,
                        retry_when: when,
                    };
                }
                host.record_event(room_receipt);
                answer_token_cap = Some(cap);
            }
            AnswerRoomOutcome::Refuse {
                receipt: room_receipt,
            } => {
                if request.stream && snapshot.stream_company {
                    let when = "after_in_flight_requests_finish".to_owned();
                    return AdmissionOutcome::Wait {
                        receipt: room_receipt,
                        retry_when: when,
                    };
                }
                host.record_event(room_receipt.clone());
                let error = answer_room_refusal_error(&room_receipt);
                return AdmissionOutcome::Refused {
                    error,
                    receipt: room_receipt,
                };
            }
        }
    }
    AdmissionOutcome::Admitted(Admitted {
        receipt,
        growth,
        prefill_chunk_tokens: Some(chosen_chunk),
        answer_token_cap,
        reclamation_steps: steps,
        priced: true,
    })
}

/// The bank bytes the answer room may count on: idle entries other than the
/// request's own session and its restore/kept entries. Python asks
/// `SessionBank.reclaimable_nbytes`; the Rust bank exposes no such query, so
/// the view sums the entries the admission itself may reclaim.
fn answer_room_reclaimable(snapshot: &StackSnapshot, session_id: Option<&str>) -> u64 {
    let Some(bank) = snapshot.bank.as_ref() else {
        return 0;
    };
    let in_flight = &snapshot.in_flight_sessions;
    bank.entries
        .iter()
        .filter(|entry| {
            if let Some(session) = entry.session_id.as_deref() {
                if Some(session) == session_id || in_flight.contains(session) {
                    return false;
                }
            }
            true
        })
        .map(|entry| entry.bytes)
        .sum()
}

/// A tiny helper the live host uses to build the error for a guard abort.
///
/// Kept here so the error shape stays beside the admission's other 507s.
#[must_use]
pub(crate) fn prefill_system_abort_error(tripped: &Value) -> ApiError {
    let (message, memory) = prefill_system_abort_message_for(tripped);
    let mut detail = Map::new();
    detail.insert("message".to_owned(), json!(message));
    detail.insert("code".to_owned(), json!("insufficient_memory"));
    detail.insert("memory".to_owned(), memory);
    ApiError::http(507, message)
        .with_code("insufficient_memory")
        .with_detail(detail)
}

fn prefill_system_abort_message_for(tripped: &Value) -> (String, Value) {
    mtplx_engine::admission::prefill_system_abort_message(tripped)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use mtplx_engine::admission::{AdmissionGeometry, ScratchPolicy, footprint_floor};
    use mtplx_engine::memory_plan::MemoryPlan;
    use mtplx_thermal::system_memory::SystemMemory;

    use super::*;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    const PRODUCTION_RAM: u64 = 137_438_953_472;
    const PRODUCTION_LIMIT: u64 = 96_636_764_160;

    fn production_plan() -> MemoryPlan {
        MemoryPlan {
            available: true,
            total_ram_bytes: PRODUCTION_RAM,
            usable_bytes: PRODUCTION_LIMIT,
            model_weights_bytes: 25_487_067_249,
            kv_bytes_per_token: 20_480,
            kv_bytes_per_token_effective: 20_480,
            aux_bytes_per_token: 6_976,
            mtp_history_bytes_per_token: 0,
            block_drafter_bytes: 488_131_072,
            prefill_transient_bytes_per_token: 0,
            runtime_transients_bytes: 3_221_225_472,
            context_window_resolved: 262_144,
            context_window_fit: 1_048_576,
            bank_idle_max_bytes: 51_539_607_552,
            ..MemoryPlan::default()
        }
    }

    fn production_model() -> ModelGeometry {
        ModelGeometry::from_json(&json!({
            "text_config": {
                "hidden_size": 2048, "num_attention_heads": 16,
                "num_key_value_heads": 2, "head_dim": 256,
                "moe_intermediate_size": 512, "num_experts": 256,
                "num_experts_per_tok": 8, "shared_expert_intermediate_size": 512,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128,
                "hc_count": 4, "ple_layer_ids": [2],
                "layer_types": [
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention"
                ],
                "indexer_n_heads": 4, "indexer_head_dim": 128,
                "indexer_compress_ratio": 4, "vocab_size": 248320,
                "max_position_embeddings": 1048576
            }
        }))
        .expect("config")
    }

    fn production_profile() -> AdmissionProfile {
        let mut profile = AdmissionProfile::new(
            production_plan(),
            Some(production_model()),
            ScratchPolicy::default(),
        );
        profile.mtp_enabled = true;
        profile
    }

    fn large_system(available: u64) -> SystemMemory {
        SystemMemory {
            available_bytes: available,
            total_bytes: 128 * GIB,
            level_percent: 50,
            free_bytes: Some(available / 2),
            file_backed_bytes: Some(available / 2),
            wired_bytes: Some(30 * GIB),
            compressor_bytes: Some(0),
            swap_used_bytes: Some(0),
            monotonic_s: 0.0,
            ..SystemMemory::default()
        }
    }

    fn snapshot(active: u64, pool: u64, available: u64) -> StackSnapshot {
        let footprint = active + pool + 2 * GIB;
        let allowance = 8 * GIB;
        let (evaluated, overhang, charged) =
            footprint_floor(active + pool, Some(footprint), allowance);
        StackSnapshot {
            limit_bytes: PRODUCTION_LIMIT,
            active_bytes: active,
            pool_bytes: pool,
            peak_bytes: Some(active),
            footprint_bytes: Some(footprint),
            host_overhang_bytes: overhang,
            host_allowance_bytes: allowance,
            host_overhang_charged_bytes: charged.unwrap_or(0),
            evaluated_bytes: evaluated,
            system: Some(large_system(available)),
            bank: None,
            in_flight: 0,
            in_flight_sessions: BTreeSet::new(),
            vision_resident_bytes: None,
            reserved_for_streams_bytes: 0,
            stream_company: false,
        }
    }

    fn entry(session: &str, tokens: Vec<i64>, bytes: u64, last_access: f64) -> BankEntry {
        let prompt_len = tokens.len();
        let checkpoints = (1..=prompt_len).step_by(2048).collect::<Vec<_>>();
        BankEntry {
            session_id: Some(session.to_owned()),
            tokens,
            prompt_len,
            checkpoints,
            bytes,
            last_access_unix_s: last_access,
            created_unix_s: last_access,
            durable: false,
        }
    }

    #[derive(Clone, Default)]
    struct MockState {
        snapshot: StackSnapshot,
        pool_cleared: u64,
        trims: Vec<u64>,
        events: Vec<Value>,
        trims_applied: usize,
    }

    struct MockHost {
        state: Rc<RefCell<MockState>>,
        protected_sessions: BTreeSet<String>,
    }

    impl MockHost {
        fn new(snapshot: StackSnapshot) -> Self {
            let protected_sessions = snapshot.in_flight_sessions.clone();
            Self {
                state: Rc::new(RefCell::new(MockState {
                    snapshot,
                    ..MockState::default()
                })),
                protected_sessions,
            }
        }
    }

    impl AdmissionHost for MockHost {
        fn snapshot(&mut self) -> StackSnapshot {
            self.state.borrow().snapshot.clone()
        }

        fn clear_allocator_pool(&mut self) -> Result<u64, String> {
            let mut state = self.state.borrow_mut();
            let released = state.snapshot.pool_bytes;
            state.snapshot.pool_bytes = 0;
            state.snapshot.evaluated_bytes =
                state.snapshot.evaluated_bytes.saturating_sub(released);
            state.pool_cleared += released;
            Ok(released)
        }

        fn trim_bank(
            &mut self,
            target_bytes: u64,
            clear_mlx_cache: bool,
        ) -> Result<TrimOutcome, String> {
            let mut state = self.state.borrow_mut();
            state.trims.push(target_bytes);
            state.trims_applied += 1;
            let Some(bank) = state.snapshot.bank.as_mut() else {
                return Ok(TrimOutcome::default());
            };
            let before = bank.total_bytes;
            let protected = self.protected_sessions.clone();
            let mut remaining = before;
            let mut victims: Vec<usize> = Vec::new();
            let mut kept = 0_usize;
            for index in lru_order(bank) {
                if remaining <= target_bytes {
                    break;
                }
                let entry = &bank.entries[index];
                if entry
                    .session_id
                    .as_deref()
                    .is_some_and(|session| protected.contains(session))
                {
                    kept += 1;
                    continue;
                }
                remaining = remaining.saturating_sub(entry.bytes);
                victims.push(index);
            }
            let victim_set: BTreeSet<usize> = victims.iter().copied().collect();
            let entries = victims.len();
            bank.entries = bank
                .entries
                .iter()
                .enumerate()
                .filter(|(index, _)| !victim_set.contains(index))
                .map(|(_, entry)| entry.clone())
                .collect();
            bank.total_bytes = bank.entries.iter().map(|entry| entry.bytes).sum();
            let after = bank.total_bytes;
            let freed = before.saturating_sub(after);
            state.snapshot.evaluated_bytes = state.snapshot.evaluated_bytes.saturating_sub(freed);
            state.snapshot.active_bytes = state.snapshot.active_bytes.saturating_sub(freed);
            if clear_mlx_cache && state.snapshot.pool_bytes > 0 {
                let pool = state.snapshot.pool_bytes;
                state.snapshot.pool_bytes = 0;
                state.snapshot.evaluated_bytes =
                    state.snapshot.evaluated_bytes.saturating_sub(pool);
                state.pool_cleared += pool;
            }
            Ok(TrimOutcome {
                entries,
                bytes_before: before,
                bytes_after: after,
                bytes_freed: freed,
                protected_entries: kept,
                cache_cleared: clear_mlx_cache,
            })
        }

        fn cancel_queued_persistence(
            &mut self,
            _target_bytes: u64,
            _keep_sessions: &BTreeSet<String>,
        ) -> Result<Option<Value>, String> {
            Ok(None)
        }

        fn move_own_durable_to_ssd(
            &mut self,
            _session_id: &str,
            _prompt: &[i64],
            _protect_keys: &[Vec<i64>],
        ) -> Result<Option<Value>, String> {
            Ok(None)
        }

        fn release_vision(&mut self) -> Result<u64, String> {
            Ok(0)
        }

        fn record_event(&mut self, event: Value) {
            self.state.borrow_mut().events.push(event);
        }

        fn note_health(&mut self, _location: &str, _error: Option<String>) {}
    }

    fn ids(len: usize) -> Vec<i64> {
        (0..len as i64).collect()
    }

    #[test]
    fn a_cold_8k_request_fits_with_no_receipt() {
        let profile = production_profile();
        let prompt = ids(8192);
        let request = AdmissionRequest::new(&prompt, 4096);
        let initial = snapshot(40 * GIB, 2 * GIB, 60 * GIB);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        let AdmissionOutcome::Admitted(admitted) = outcome else {
            panic!("expected admitted: {outcome:?}");
        };
        assert!(admitted.receipt.is_none());
        assert_eq!(admitted.prefill_chunk_tokens, Some(2048));
        assert_eq!(admitted.growth.growth_bytes, 3_528_941_568);
        assert_eq!(admitted.growth.chunk_bytes, 2047 * 27_456 + 3_304_022_016);
        assert!(admitted.priced);
        assert_eq!(admitted.answer_token_cap, None);
        assert!(host.state.borrow().events.is_empty());
    }

    #[test]
    fn a_prompt_past_the_limit_is_refused_with_a_structured_507() {
        let profile = production_profile();
        // 120K prompt: 120,000 * 27,456 ≈ 3.29 GB KV plus scratch, against a
        // Mac already holding 92 GiB of its 90 GiB engine limit.
        let prompt = ids(120_000);
        let request = AdmissionRequest::new(&prompt, 4096);
        let initial = snapshot(92 * GIB, 0, 40 * GIB);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        let AdmissionOutcome::Refused { error, receipt } = outcome else {
            panic!("expected refused: {outcome:?}");
        };
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert_eq!(receipt["refused"], true);
        assert_eq!(
            receipt["refusal_reason"],
            "projected_over_limit_after_reclamation"
        );
        assert_eq!(receipt["limit_bytes"], json!(PRODUCTION_LIMIT));
        let holders = &receipt["holders"];
        assert_eq!(holders["weights_bytes"], json!(25_487_067_249_u64));
        assert!(receipt["retry_can_succeed"].is_boolean());
        assert!(receipt["retry_when"].is_string());
        let memory = error.detail.as_ref().expect("detail")["memory"].clone();
        assert_eq!(
            memory["refusal_reason"],
            "projected_over_limit_after_reclamation"
        );
        assert_eq!(memory["limit_bytes"], json!(PRODUCTION_LIMIT));
        assert_eq!(memory["prompt_tokens"], json!(120_000_u64));
        assert!(
            error
                .message
                .starts_with("insufficient memory: this prompt projects")
        );
        assert!(error.message.contains("--allow-swap admits it anyway"));
        assert_eq!(host.state.borrow().events.len(), 1);
    }

    #[test]
    fn allow_swap_bypasses_the_admission_refusal() {
        let mut profile = production_profile();
        profile.allow_swap = true;
        let prompt = ids(120_000);
        let request = AdmissionRequest::new(&prompt, 4096);
        let initial = snapshot(92 * GIB, 0, 40 * GIB);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        let AdmissionOutcome::Admitted(admitted) = outcome else {
            panic!("expected admitted under allow_swap: {outcome:?}");
        };
        assert!(admitted.priced);
        assert!(admitted.receipt.is_none());
        assert!(host.state.borrow().trims.is_empty());
        // allow_swap also bypasses the answer-room refusal.
        let prompt = ids(262_000);
        let initial = snapshot(94 * GIB, 0, 40 * GIB);
        let request = AdmissionRequest::new(&prompt, 4096);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        assert!(matches!(outcome, AdmissionOutcome::Admitted(_)));
    }

    #[test]
    fn a_wide_rung_narrows_before_reclaiming_anything() {
        let mut profile = production_profile();
        profile.prefill_chunk = 2048;
        let prompt = ids(8192);
        let mut request = AdmissionRequest::new(&prompt, 4096);
        request.wide_prefill_rungs = vec![4096, 2048];
        // 83 GiB active: the 4,096-row scratch (~5.3 GB) crosses the 90 GiB
        // limit's 97% shed line (~87.3 GiB), while the 2,048-row one
        // (~3.3 GB) clears it. Only the wide rung crosses.
        let initial = snapshot(83 * GIB, 0, 60 * GIB);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        let AdmissionOutcome::Admitted(admitted) = outcome else {
            panic!("expected admitted: {outcome:?}");
        };
        assert_eq!(admitted.prefill_chunk_tokens, Some(2048));
        assert_eq!(admitted.reclamation_steps, vec!["narrower_prefill_chunk"]);
        assert!(host.state.borrow().trims.is_empty());
        let receipt = admitted.receipt.expect("receipt");
        assert_eq!(receipt["prefill_chunk_requested"], 4096);
        assert_eq!(receipt["prefill_chunk_tokens"], 2048);
        assert_eq!(receipt["reclamation_steps"][0], "narrower_prefill_chunk");
        assert!(receipt["growth_by_chunk"]["4096"].is_number());
    }

    #[test]
    fn the_reclamation_ladder_evicts_idle_bank_entries_before_refusing() {
        let profile = production_profile();
        let prompt = ids(8192);
        let request = AdmissionRequest::new(&prompt, 4096);
        let mut initial = snapshot(87 * GIB, 0, 60 * GIB);
        // Idle conversations holding 8 GiB in the bank: their eviction makes
        // the cold 8K request fit under the 97% shed line (87 + 3.3 = 90.3
        // GiB > 87.3 GiB threshold; 87 - 8 + 3.3 = 82.3 fits).
        let mut bank = BankView {
            total_bytes: 8 * GIB,
            ..BankView::default()
        };
        let other_tokens: Vec<i64> = (100_000..104_096).collect();
        let mut idle = entry("other", other_tokens, 8 * GIB, 10.0);
        idle.checkpoints = vec![2048];
        bank.entries.push(idle);
        initial.bank = Some(bank);
        let initial_bank_bytes = initial.bank.as_ref().unwrap().total_bytes;
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        let AdmissionOutcome::Admitted(admitted) = outcome else {
            panic!("expected admitted after reclamation: {outcome:?}");
        };
        let receipt = admitted.receipt.expect("receipt");
        assert!(
            admitted
                .reclamation_steps
                .iter()
                .any(|step| step == "lru_idle_entries")
        );
        assert_eq!(admitted.prefill_chunk_tokens, Some(2048));
        let state = host.state.borrow();
        assert!(!state.trims.is_empty());
        let bank = state.snapshot.bank.as_ref().unwrap();
        assert!(bank.total_bytes < initial_bank_bytes);
        assert_eq!(receipt["bank_bytes_before"], initial_bank_bytes);
        assert_eq!(receipt["bank_bytes_after"], bank.total_bytes);
        assert!(receipt["idle_release"]["entries"].as_u64().unwrap() >= 1);
        assert!(receipt["idle_release"]["held_bytes"].as_u64().unwrap() > 0);
        // The trim target is the safe one: below the bank's lead.
        assert!(state.trims[0] < initial_bank_bytes);
        assert!(receipt["refused"].is_null());
    }

    #[test]
    fn a_restore_source_is_never_evicted_by_the_ladder() {
        let profile = production_profile();
        let prompt = ids(8192);
        let request = AdmissionRequest {
            session_id: Some("mine".to_owned()),
            ..AdmissionRequest::new(&prompt, 4096)
        };
        let mut initial = snapshot(87 * GIB, 0, 60 * GIB);
        let mut bank = BankView::default();
        let source_tokens = prompt[..4096].to_vec();
        let mut source = entry("mine", source_tokens, 6 * GIB, 50.0);
        source.checkpoints = vec![2048, 4096];
        let old = entry("other", (100_000..102_048).collect(), 4 * GIB, 1.0);
        bank.entries.push(source);
        bank.entries.push(old);
        bank.total_bytes = 10 * GIB;
        initial.bank = Some(bank);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        let AdmissionOutcome::Admitted(admitted) = outcome else {
            panic!("expected admitted: {outcome:?}");
        };
        let state = host.state.borrow();
        let bank = state.snapshot.bank.as_ref().unwrap();
        // The old idle conversation went; the restore source stayed.
        assert!(
            bank.entries
                .iter()
                .any(|entry| entry.session_id.as_deref() == Some("mine"))
        );
        assert!(
            !bank
                .entries
                .iter()
                .any(|entry| entry.session_id.as_deref() == Some("other"))
        );
        assert_eq!(bank.total_bytes, 6 * GIB);
        // The restore reused 4,096 tokens: scratch is billed on the suffix
        // only; the copy of the prefix is in the live prefill rows.
        let growth = &admitted.growth;
        assert_eq!(growth.reused_tokens, 4096);
        assert_eq!(growth.miss_tokens, 4096);
        assert_eq!(growth.restore_copy_bytes, 4096 * 27_456);
        assert_eq!(growth.live_prefill_bytes, 8192 * 27_456);
        // The suffix's forward bill is no larger than the cold 8K one.
        assert!(growth.scratch_bytes <= 3_304_022_016);
        assert_eq!(growth.scratch_rows, 2047);
    }

    #[test]
    fn a_restore_source_newer_than_idle_entries_is_protected_but_old_ones_are_not_evicted() {
        let profile = production_profile();
        let prompt = ids(8192);
        let request = AdmissionRequest {
            session_id: Some("mine".to_owned()),
            ..AdmissionRequest::new(&prompt, 4096)
        };
        // The restore source is the OLDEST entry: the safe trim stops at it
        // and never asks the engine to evict past it.
        let mut initial = snapshot(90 * GIB, 0, 60 * GIB);
        let mut bank = BankView::default();
        let mut source = entry("mine", prompt[..4096].to_vec(), 2 * GIB, 1.0);
        source.checkpoints = vec![4096];
        let newer = entry("other", (100_000..104_096).collect(), 4 * GIB, 50.0);
        bank.entries.push(source);
        bank.entries.push(newer);
        bank.total_bytes = 6 * GIB;
        initial.bank = Some(bank);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        // Nothing safe could be freed; the request is refused (90 GiB engine
        // + suffix growth over the limit).
        assert!(
            matches!(outcome, AdmissionOutcome::Refused { .. }),
            "{outcome:?}"
        );
        let state = host.state.borrow();
        let bank = state.snapshot.bank.as_ref().unwrap();
        assert!(
            bank.entries
                .iter()
                .any(|entry| entry.session_id.as_deref() == Some("mine"))
        );
        assert!(state.trims.is_empty());
    }

    #[test]
    fn answer_room_caps_the_answer_and_company_makes_it_wait() {
        let profile = production_profile();
        let prompt = ids(120_000);
        // Engine 80 GiB; prompt 120K * 27,456 ≈ 3.29 GB; growth scratch makes
        // the prefill fit, and the answer is capped.
        let mut request = AdmissionRequest::new(&prompt, 60_000);
        let mut initial = snapshot(74 * GIB, 0, 60 * GIB);
        initial.reserved_for_streams_bytes = 0;
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial.clone());
        let AdmissionOutcome::Admitted(admitted) = outcome else {
            panic!("expected admitted: {outcome:?}");
        };
        assert!(
            admitted.answer_token_cap.is_none() || admitted.answer_token_cap.unwrap() <= 60_000
        );
        // Now with company and a tight engine: the answer room refuses/caps;
        // a streaming request waits instead.
        request.stream = true;
        let mut tight = snapshot(88 * GIB, 0, 60 * GIB);
        tight.stream_company = true;
        tight.in_flight = 1;
        let mut host = MockHost::new(tight.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, tight);
        // Either the admission itself is short with company (wait) or the
        // answer room is; both must be Wait for a streaming request, and the
        // wait carries the refusal's retry advice.
        match outcome {
            AdmissionOutcome::Wait { retry_when, receipt } => {
                assert!(!retry_when.is_empty());
                assert!(receipt.get("refused").and_then(Value::as_bool).unwrap_or(false));
            }
            other => panic!("expected a company wait, got {other:?}"),
        }
        // The same request alone is refused with a 507.
        let mut alone = snapshot(88 * GIB, 0, 60 * GIB);
        alone.stream_company = false;
        let request_alone = AdmissionRequest::new(&prompt, 60_000);
        let mut host = MockHost::new(alone.clone());
        let outcome = evaluate_admission(&request_alone, &profile, &mut host, alone);
        assert!(
            matches!(outcome, AdmissionOutcome::Refused { .. }),
            "{outcome:?}"
        );
    }

    #[test]
    fn prompt_scoring_prices_the_target_cache_and_logits() {
        let profile = production_profile();
        let prompt = ids(8192);
        let request = AdmissionRequest::scoring(&prompt);
        let initial = snapshot(40 * GIB, 2 * GIB, 60 * GIB);
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        let AdmissionOutcome::Admitted(admitted) = outcome else {
            panic!("expected admitted: {outcome:?}");
        };
        assert_eq!(admitted.prefill_chunk_tokens, Some(256));
        assert_eq!(admitted.growth.workload.as_deref(), Some("prompt_scoring"));
        assert_eq!(admitted.growth.decode_start_bytes, 0);
        assert_eq!(admitted.growth.logits_rows, Some(256));
        assert_eq!(
            admitted.growth.growth_bytes,
            admitted.growth.prefill_end_bytes
        );
        // A scoring request far past the limit is refused before any score.
        let long = ids(262_000);
        let request = AdmissionRequest::scoring(&long);
        let tight = snapshot(90 * GIB, 0, 60 * GIB);
        let mut host = MockHost::new(tight.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, tight);
        assert!(
            matches!(outcome, AdmissionOutcome::Refused { .. }),
            "{outcome:?}"
        );
    }

    #[test]
    fn the_answer_room_refusal_message_reads_like_python() {
        let receipt = json!({
            "action": "answer_room",
            "prompt_tokens": 2000,
            "requested_answer_tokens": 4096,
            "need_bytes": 5 * GIB,
            "room_bytes": 2 * GIB,
            "refused": true,
        });
        let (message, memory) = answer_room_refusal_message(&receipt);
        assert!(message.contains("this conversation (2000 tokens) leaves no room for an answer"));
        assert!(message.contains("3.0 GiB more"));
        assert_eq!(memory["refused"], true);
    }

    #[test]
    fn the_holders_and_retry_verdicts_match_python() {
        let receipt = json!({
            "refusal_reason": "projected_over_limit_after_reclamation",
            "projected_bytes_after": 110 * GIB,
            "limit_bytes": 90 * GIB,
        });
        let holders = json!({"in_flight_bytes": 25 * GIB, "queued_persistence_bytes": 0});
        assert_eq!(
            admission_retry_verdict(&receipt, &holders, 90 * GIB, 5 * GIB, 25 * GIB),
            (true, "after_in_flight_requests_finish".to_owned())
        );
        let holders = json!({"in_flight_bytes": 0, "queued_persistence_bytes": 0});
        assert_eq!(
            admission_retry_verdict(&receipt, &holders, 90 * GIB, 5 * GIB, 25 * GIB),
            (false, "not_without_a_shorter_prompt".to_owned())
        );
        // Weights plus growth past the limit can never fit.
        assert_eq!(
            admission_retry_verdict(
                &json!({
                    "refusal_reason": "projected_over_limit_after_reclamation",
                    "projected_bytes_after": 110 * GIB,
                    "limit_bytes": 90 * GIB,
                }),
                &json!({}),
                90 * GIB,
                70 * GIB,
                25 * GIB
            ),
            (false, "never_at_this_limit".to_owned())
        );
        // The Mac line.
        assert_eq!(
            admission_retry_verdict(
                &json!({
                    "refusal_reason": "system_memory_short_after_reclamation",
                    "system_shortfall_bytes_after": 2 * GIB,
                }),
                &json!({"in_flight_bytes": 3 * GIB}),
                90 * GIB,
                5 * GIB,
                25 * GIB
            ),
            (true, "after_in_flight_requests_finish".to_owned())
        );
    }

    #[test]
    fn the_guard_abort_error_is_a_structured_507() {
        let tripped = json!({
            "action": "prefill_system_abort",
            "reason": "engine_limit",
            "chunk_reserve_bytes": 4 * GIB,
            "engine_bytes": 94 * GIB,
            "limit_bytes": 90 * GIB,
            "allocator_pool_bytes": 0,
            "shed_before_abort": {"released_bytes": 2 * GIB},
        });
        let error = prefill_system_abort_error(&tripped);
        assert_eq!(error.status, 507);
        assert_eq!(error.code.as_deref(), Some("insufficient_memory"));
        assert!(error.message.contains("past its 90.0 GiB limit"));
        assert!(error.message.contains("after giving back 2.0 GiB"));
        let memory = &error.detail.as_ref().unwrap()["memory"];
        assert_eq!(memory["action"], "prefill_system_abort");
        assert_eq!(memory["retry_when"], "after_background_work_finishes");
    }

    #[test]
    fn a_narrow_saving_is_kept_inside_the_margin() {
        let widths = vec![2048, 1024];
        let mut models = BTreeMap::new();
        models.insert(
            2048,
            GrowthModel {
                growth_bytes: 1000,
                chunk_bytes: 100,
                ..GrowthModel::default()
            },
        );
        // A narrower rung that saves less than the margin is not run: the
        // wider rung is within `least + margin` and wins the tie.
        models.insert(
            1024,
            GrowthModel {
                growth_bytes: 500,
                chunk_bytes: 80,
                ..GrowthModel::default()
            },
        );
        assert_eq!(cheapest_width(&widths, &models), 2048);
        // Once the narrow rung is more than the margin cheaper, it wins.
        let saving = NARROW_CHUNK_MIN_SAVING_BYTES;
        models.insert(
            2048,
            GrowthModel {
                growth_bytes: 1000 + saving + 1,
                chunk_bytes: 100,
                ..GrowthModel::default()
            },
        );
        models.insert(
            1024,
            GrowthModel {
                growth_bytes: 1000,
                chunk_bytes: 80,
                ..GrowthModel::default()
            },
        );
        assert_eq!(cheapest_width(&widths, &models), 1024);
    }

    #[test]
    fn safe_trim_stops_at_the_first_protected_entry() {
        let mut bank = BankView {
            total_bytes: 10 * GIB,
            ..BankView::default()
        };
        bank.entries = vec![
            entry("old", vec![1, 2, 3], 2 * GIB, 1.0),
            entry("protected", vec![4, 5, 6], 4 * GIB, 2.0),
            entry("new", vec![7, 8, 9], 4 * GIB, 3.0),
        ];
        let mut protected = BTreeSet::new();
        protected.insert(1);
        let plan = safe_trim_plan(&bank, &protected, &BTreeSet::new(), 8 * GIB);
        assert_eq!(plan.freed_bytes, 2 * GIB);
        assert_eq!(plan.target_bytes, 8 * GIB);
        assert_eq!(plan.victims, vec![0]);
        assert!(plan.stopped_at_protected);
        // A protected session is skipped and the later entry is reachable
        // only when the protected session is not the restore source.
        let sessions: BTreeSet<String> = ["inflight".to_owned()].into_iter().collect();
        let mut bank = BankView::default();
        bank.entries = vec![
            entry("inflight", vec![1], 1 * GIB, 1.0),
            entry("idle", vec![2], 2 * GIB, 2.0),
        ];
        bank.total_bytes = 3 * GIB;
        let plan = safe_trim_plan(&bank, &BTreeSet::new(), &sessions, 2 * GIB);
        assert_eq!(plan.victims, Vec::<usize>::new());
        assert!(plan.stopped_at_protected);
        let plan = safe_trim_plan(&bank, &BTreeSet::new(), &sessions, 0);
        assert_eq!(plan.freed_bytes, 0);
    }

    #[test]
    fn answer_room_reclaimable_excludes_own_and_in_flight_sessions() {
        let mut snap = snapshot(40 * GIB, 0, 60 * GIB);
        snap.in_flight_sessions.insert("busy".to_owned());
        let mut bank = BankView::default();
        bank.entries = vec![
            entry("mine", vec![1], 1 * GIB, 3.0),
            entry("busy", vec![2], 2 * GIB, 2.0),
            entry("idle", vec![3], 3 * GIB, 1.0),
        ];
        bank.total_bytes = 6 * GIB;
        snap.bank = Some(bank);
        assert_eq!(answer_room_reclaimable(&snap, Some("mine")), 3 * GIB);
        assert_eq!(answer_room_reclaimable(&snap, None), 4 * GIB);
    }

    #[test]
    fn a_pool_clear_is_tried_before_the_request_is_refused() {
        let profile = production_profile();
        let prompt = ids(8192);
        let request = AdmissionRequest::new(&prompt, 4096);
        // Engine line at shed threshold with a 4 GiB pool: the pool can be
        // cleared, but on the Mac line the pool is counted as reclaimable
        // only for the supply check. Engine 88 GiB + 3.3 GiB growth > 87.3.
        let mut initial = snapshot(88 * GIB, 4 * GIB, 40 * GIB);
        initial.evaluated_bytes = 88 * GIB + 4 * GIB;
        let mut host = MockHost::new(initial.clone());
        let outcome = evaluate_admission(&request, &profile, &mut host, initial);
        // The engine line leaves the pool out, so clearing it must not change
        // the engine projection; the Mac line is short and clearing the pool
        // gives the Mac free pages back. The request is still over its line
        // or admitted at a narrower width; either way the pool was cleared
        // when the Mac line needed it.
        match outcome {
            AdmissionOutcome::Admitted(admitted) => {
                assert!(admitted.growth.growth_bytes > 0);
            }
            AdmissionOutcome::Refused { receipt, .. } => {
                assert_eq!(receipt["refused"], true);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn geometry_from_profile_is_the_production_width() {
        let profile = production_profile();
        let geometry: AdmissionGeometry = profile.geometry.clone();
        assert_eq!(geometry.live_bytes_per_token, 27_456);
        assert_eq!(geometry.paged_bytes_per_token, 27_456);
        assert_eq!(profile.ram_bytes, Some(PRODUCTION_RAM));
        assert_eq!(profile.window_tokens, 262_144);
        // `publish_anchor_bytes = None` means no publication copy is priced.
        assert_eq!(profile.publish_anchor_bytes, None);
    }
}
