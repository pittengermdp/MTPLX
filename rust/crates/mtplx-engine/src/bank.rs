//! The session bank on the engine thread.
//!
//! A finished lane hands its state to the bank ([`Commit`]): the checkpoints
//! it took after each prefill chunk (recurrent state as handles) and handles
//! to its positional buffers. A new request whose prompt shares a prefix with
//! a stored entry resumes at the furthest checkpoint where its own cold
//! prefill would end a forward too ([`mtplx_bank::Grid`]), so the restored
//! lane gives the cold run's tokens bit for bit. The bookkeeping (which
//! entry, which position, the miss reasons the Python server reports, the
//! budgets) is [`mtplx_bank::Index`]; this module keeps the MLX arrays.

mod admin;
pub use admin::{BankEntryReport, BankLimits, BankReport, LastLookup, RamCleared};
use std::collections::{BTreeSet, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::time::Instant;

use mtplx_bank::spans::{PrefillWidth, RanPlan, ran_spans};
use mtplx_bank::{Decision, EntryId, EntryInfo, Grid, Identity, Index, IndexConfig, MissReason};
use mtplx_mlx::mlx_rs::{Array, Device, DeviceInfoValue};
use mtplx_qwen4::{Cache, Checkpoint, DraftRing, MtpCache, Positional};
use serde::{Deserialize, Serialize};

use crate::ssd::{Cold, SsdOptions, SsdStats};
use crate::{Engine, Error, Result};

/// The bank's schema: what an entry holds. A change refuses older entries
/// (`schema_version_mismatch`).
pub const BANK_SCHEMA: &str = "rust-1";

/// Checkpoints a lane keeps at most (`MTPLX_RS_SESSION_BANK_CHECKPOINTS`).
pub const DEFAULT_CHECKPOINTS: usize = 8;

/// How the engine runs its session bank.
#[derive(Debug, Clone, Default)]
pub struct BankOptions {
    /// Keep a session bank in RAM.
    pub enabled: bool,
    /// Write entries through to an SSD tier, and restore from it.
    pub ssd: Option<SsdOptions>,
    /// Also restore inexactly: at any stored checkpoint within the shared
    /// prefix, the end of the last turn included, where the restored lane's
    /// tokens may differ from a cold run's (`--session-bank-restore inexact`).
    pub inexact: bool,
}

impl BankOptions {
    /// The index budgets: Python's defaults for this Mac's memory and the
    /// loaded weights, then the `MTPLX_SESSION_BANK_*` variables. The
    /// per-session cap follows Python's memory-plan ceiling when the engine
    /// budget is known.
    pub(crate) fn index_config(
        pack: &Path,
        usable_bytes: u64,
        plan: Option<&crate::memory_plan::MemoryPlan>,
    ) -> IndexConfig {
        let (ram, weights) = memory();
        let (bank_budget, ceiling) = match plan.filter(|plan| plan.available) {
            Some(plan) => (
                Some(plan.bank_idle_max_bytes),
                plan.per_session_play_ceiling_bytes(),
            ),
            None => (
                None,
                IndexConfig::per_session_play_ceiling_bytes(
                    usable_bytes,
                    crate::memory_plan::model_weights_bytes(pack),
                    RUNTIME_TRANSIENTS_BYTES,
                ),
            ),
        };
        IndexConfig::from_env_with_memory_plan(ram, weights, bank_budget, ceiling)
    }

    /// The bank these options describe, for an engine whose model is loaded.
    pub(crate) fn bank(
        &self,
        model: String,
        pack: &Path,
        usable_bytes: u64,
        plan: Option<&crate::memory_plan::MemoryPlan>,
    ) -> Bank {
        let mut bank = Bank::new(Self::index_config(pack, usable_bytes, plan), model);
        bank.inexact = self.inexact;
        if let Some(ssd) = &self.ssd {
            match Cold::open(ssd, memory().0) {
                Ok(cold) => bank.cold = Some(cold),
                Err(error) => bank.ssd_error = Some(error.to_string()),
            }
        }
        bank.memory_plan = plan.cloned();
        bank.refresh_dynamic_ceiling();
        bank
    }
}

/// The live memory readings a bank put uses for Python's dynamic ceiling:
/// the plan, MLX's active bytes and its peak high-water at commit time.
pub(crate) struct CommitCeiling {
    pub(crate) plan: crate::memory_plan::MemoryPlan,
    /// `None` when the allocator reading failed; that counts a ceiling
    /// error and keeps the static budget, as Python's `effective_max_bytes`
    /// does.
    pub(crate) readings: Option<(u64, u64)>,
}

/// Python's `dynamic_ceiling_fn` result for the current readings: the
/// working set is active memory minus weights minus bank bytes, and the
/// reserve prices the observed peak over active.
fn dynamic_ceiling_value(
    plan: &crate::memory_plan::MemoryPlan,
    active: u64,
    peak: u64,
    bank_bytes: u64,
) -> u64 {
    let working = active
        .saturating_sub(plan.model_weights_bytes)
        .saturating_sub(bank_bytes);
    let play = plan.usable_bytes.saturating_sub(plan.model_weights_bytes);
    let transient = crate::memory_plan::transient_reserve_bytes(peak, active, Some(play));
    crate::memory_plan::bank_dynamic_ceiling(plan, working, Some(transient))
}

/// The engine budget Python's memory plan prices the per-session cap from
/// (`RUNTIME_TRANSIENTS_BYTES`).
const RUNTIME_TRANSIENTS_BYTES: u64 = 3 << 30;

/// This Mac's memory and the bytes MLX holds now (the weights, once the
/// model is loaded).
pub(crate) fn memory() -> (u64, u64) {
    let ram = Device::try_default()
        .and_then(|device| device.info())
        .ok()
        .and_then(|info| match info.get("memory_size") {
            Some(DeviceInfoValue::Size(bytes)) => u64::try_from(*bytes).ok(),
            _ => None,
        })
        .unwrap_or(0);
    let weights = mtplx_mlx::mlx_rs::memory::active_memory()
        .ok()
        .and_then(|bytes| u64::try_from(bytes).ok())
        .unwrap_or(0);
    (ram, weights)
}

/// What a request tells the engine about its session.
#[derive(Debug, Clone, Default)]
pub struct SessionKey {
    /// The session the client named and where the name came from (for
    /// example `header.x-mtplx-session-id`); `None` lets the engine infer it.
    pub named: Option<(String, String)>,
    /// What must match besides the model and the bank's schema for a restore
    /// (the chat template and the request policy's fingerprint).
    pub identity: Identity,
    /// Leave the bank alone (no lookup, no commit) and report this reason.
    pub bypass: Option<MissReason>,
    /// This request's restore mode: `Some(true)` also restores inexactly,
    /// `Some(false)` only exactly; `None` follows [`BankOptions::inexact`].
    pub inexact: Option<bool>,
}

/// What the bank did for one request: the fields the Python server reports
/// in `mtplx_stats`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionOutcome {
    /// The session the request ran in.
    pub session_id: String,
    /// Where its id came from (`header.…`, `metadata.…`, `longest_prefix`,
    /// `new`).
    pub session_source: String,
    /// Whether the prompt resumed from a stored entry.
    pub hit: bool,
    /// Why not, on a miss (`new_session`, `prefix_divergence_at_token`, …).
    pub miss_reason: Option<String>,
    /// Prompt tokens restored instead of prefilled.
    pub cached_tokens: usize,
    /// Prompt tokens the lane runs.
    pub new_prefill_tokens: usize,
    /// Where the restored state came from: `ram`, `ssd` or `none`.
    pub source: String,
    /// Seconds the restore took (the copies into a cold run's layout).
    pub restore_seconds: f64,
    /// `exact` or `inexact` for a hit when the bank or the request restores
    /// inexactly; else `None`.
    #[serde(default)]
    pub precision: Option<String>,
}

/// The bank's numbers, for status readers.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BankStats {
    /// Entries in RAM.
    pub entries: usize,
    /// Bytes the entries hold (shared buffers counted per entry).
    pub bytes: u64,
    /// Lookups that restored.
    pub hits: u64,
    /// Lookups that did not.
    pub misses: u64,
    /// Entries dropped by a budget, the idle time or a memory-pressure trim.
    pub evicted: u64,
    /// The SSD tier, when it is on.
    #[serde(default)]
    pub ssd: Option<SsdStats>,
    /// Why the SSD tier did not open.
    #[serde(default)]
    pub ssd_error: Option<String>,
    /// What the last committed entry holds.
    #[serde(default)]
    pub last_entry: Option<EntryBytes>,
    /// Python's `last_dynamic_ceiling_bytes`: the live ceiling last computed
    /// by the guard or a bank put.
    #[serde(default)]
    pub dynamic_ceiling_bytes: Option<u64>,
    /// Python's `dynamic_ceiling_errors`: allocator readings that failed.
    #[serde(default)]
    pub dynamic_ceiling_errors: u64,
    /// Python's `active_pin_ttl_s`, the session activity-pin TTL.
    #[serde(default)]
    pub active_pin_ttl_s: Option<f64>,
}

/// Why the engine's memory guard trimmed the session bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BankTrimReason {
    /// A memory-pressure warning: the bank gives half its budget back.
    MemoryPressureWarning,
    /// Critical memory pressure: the bank gives every unprotected entry back.
    MemoryPressureCritical,
    /// An allocation failed: the retry should find room.
    AllocationFailure,
    /// Metal's live-buffer limit refused an allocation: idle conversations go.
    ResourceCountFailure,
    /// The memory plan's dynamic ceiling fell below what the bank held.
    DynamicCeiling,
}

impl BankTrimReason {
    /// The reason as the Python server records it in its eviction log.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MemoryPressureWarning => "memory_pressure_warning",
            Self::MemoryPressureCritical => "memory_pressure_critical",
            Self::AllocationFailure => "allocation_failure",
            Self::ResourceCountFailure => "resource_count_failure",
            Self::DynamicCeiling => "dynamic_ceiling",
        }
    }
}

impl std::fmt::Display for BankTrimReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a memory-pressure trim did to the bank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BankTrimReceipt {
    /// Entries dropped from RAM.
    pub entries: usize,
    /// Bytes the entries held before the trim.
    pub bytes_before: u64,
    /// Bytes the entries hold after the trim.
    pub bytes_after: u64,
    /// Entries held whose session was in flight and so never a candidate.
    pub protected_entries: usize,
    /// Queued SSD writes cancelled for the dropped entries.
    pub ssd_writes_cancelled: usize,
    /// Why the SSD tier could not cancel a queued write, when it could not;
    /// the tier's in-memory queue cancellation cannot fail, so this is `None`.
    pub ssd_error: Option<String>,
}

/// The bytes of one committed entry, by part.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EntryBytes {
    /// Tokens the entry covers (prompt and reply).
    pub tokens: usize,
    /// Checkpoints it keeps.
    pub checkpoints: usize,
    /// Bytes of each checkpoint's recurrent state (and hidden row), the
    /// largest of them.
    pub checkpoint_bytes: u64,
    /// The trunk's KV and QSA buffers (whole buffers, capacity included).
    pub positional_bytes: u64,
    /// The MTP head's buffers.
    pub head_bytes: u64,
    /// The block drafter's ring.
    pub ring_bytes: u64,
}

/// A checkpoint a lane took, with the trunk's hidden row at its last
/// position for an MTP lane (the head's history row there reads it).
#[derive(Clone)]
pub(crate) struct Saved {
    pub(crate) checkpoint: Checkpoint,
    pub(crate) hidden: Option<Array>,
    /// Whether the state is a cold prefill's: not a turn's end, nor taken
    /// after an inexact restore.
    pub(crate) exact: bool,
    /// How the prefill that produced this state chunked, through its
    /// position: a restore lays its buffers out by it, and the grid compares
    /// it with the restoring request's own cold plan.
    pub(crate) ran: RanPlan,
}

impl Saved {
    pub(crate) fn position(&self) -> usize {
        usize::try_from(self.checkpoint.position()).unwrap_or(0)
    }
}

/// The positions of `saved`'s checkpoints that are not exact, ascending.
pub(crate) fn inexact_positions(saved: &[Saved]) -> Vec<usize> {
    let mut positions: Vec<usize> = saved
        .iter()
        .filter(|saved| !saved.exact)
        .map(Saved::position)
        .collect();
    positions.sort_unstable();
    positions
}

/// The `(position, ran)` of each of `saved`'s checkpoints whose plan is not
/// [`RanPlan::default`], positions ascending.
pub(crate) fn plan_positions(saved: &[Saved]) -> Vec<(usize, RanPlan)> {
    let mut plans: Vec<(usize, RanPlan)> = saved
        .iter()
        .filter(|saved| saved.ran != RanPlan::default())
        .map(|saved| (saved.position(), saved.ran))
        .collect();
    plans.sort_by_key(|&(position, _)| position);
    plans
}

/// What a finished lane hands the bank.
pub(crate) struct Commit {
    pub(crate) tokens: Vec<i64>,
    pub(crate) prompt_len: usize,
    pub(crate) checkpoints: Vec<Saved>,
    pub(crate) positional: Positional,
    pub(crate) head: Option<Positional>,
    pub(crate) ring: Option<DraftRing>,
}

/// An image lane's commit in the bank's keyed view ([`Commit::tokens`]
/// begins with `keyed`, the lane's prompt in `vision_bank_key_ids`' view),
/// so a later prompt matches its images by their content. Every checkpoint
/// inside an image goes, and with it its `plans` and `inexact` entries,
/// which [`Bank::commit`] reads from the checkpoints kept; a restore then
/// never cuts an image (`image_safe_restore_len`).
pub(crate) fn key_images(commit: &mut Commit, keyed: &[i64]) {
    debug_assert_eq!(
        keyed.len(),
        commit.prompt_len,
        "a keyed view of another prompt"
    );
    if let Some(prompt) = commit.tokens.get_mut(..keyed.len()) {
        prompt.copy_from_slice(keyed);
    }
    let tokens = &commit.tokens;
    commit
        .checkpoints
        .retain(|saved| !mtplx_vision::keys::inside_image(tokens, saved.position()));
}

/// What a restored lane starts from.
pub(crate) struct Restore {
    /// Prompt rows already in the state.
    pub(crate) position: usize,
    /// Whether the restored lane gives a cold run's tokens bit for bit.
    pub(crate) exact: bool,
    /// The trunk's cache at `position`.
    pub(crate) cache: Cache,
    /// The trunk's hidden row at `position - 1` (MTP lanes).
    pub(crate) hidden: Option<Array>,
    /// The head's cache, `position - 1` rows (MTP lanes).
    pub(crate) head: Option<MtpCache>,
    /// The drafter's ring, `position` rows (block lanes).
    pub(crate) ring: Option<DraftRing>,
    /// The entry's checkpoints at or below `position`, which hold for the
    /// new lane's tokens too.
    pub(crate) inherited: Vec<Saved>,
}

/// What a lane needs from an entry besides the trunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Needs {
    Trunk,
    Head,
    Ring,
}

/// The arrays of an entry, from RAM or loaded from the SSD tier.
pub(crate) struct Payload {
    pub(crate) checkpoints: Vec<Saved>,
    pub(crate) positional: Positional,
    pub(crate) head: Option<Positional>,
    pub(crate) ring: Option<DraftRing>,
}

impl Payload {
    /// The checkpoints' positions, ascending.
    pub(crate) fn positions(&self) -> Vec<usize> {
        let mut positions: Vec<usize> = self.checkpoints.iter().map(Saved::position).collect();
        positions.sort_unstable();
        positions
    }
}

/// The bank: the index and the arrays of its entries.
pub(crate) struct Bank {
    index: Index,
    payloads: HashMap<EntryId, Payload>,
    model: String,
    stats: BankStats,
    anon: std::collections::hash_map::RandomState,
    anon_count: u64,
    cold: Option<Cold>,
    ssd_error: Option<String>,
    /// Restore inexactly too ([`BankOptions::inexact`]).
    inexact: bool,
    /// The startup memory plan, for the live dynamic ceiling.
    memory_plan: Option<crate::memory_plan::MemoryPlan>,
    last_dynamic_ceiling_bytes: Option<u64>,
    dynamic_ceiling_errors: u64,
}

impl Bank {
    pub(crate) fn new(config: IndexConfig, model: String) -> Self {
        Self {
            index: Index::new(config),
            payloads: HashMap::new(),
            model,
            stats: BankStats::default(),
            anon: std::collections::hash_map::RandomState::new(),
            anon_count: 0,
            cold: None,
            ssd_error: None,
            inexact: false,
            memory_plan: None,
            last_dynamic_ceiling_bytes: None,
            dynamic_ceiling_errors: 0,
        }
    }

    /// Whether this bank is auto-sized, so a live dynamic ceiling applies at
    /// put time (Python installs `dynamic_ceiling_fn` only then).
    pub(crate) fn dynamic_ceiling_enabled(&self) -> bool {
        self.index.config().auto_active
    }

    /// Recompute the live dynamic ceiling from the plan and allocator
    /// readings, Python's `bank_dynamic_ceiling` behind `effective_max_bytes`.
    /// A failed reading on an auto-sized bank with an available plan counts
    /// a `dynamic_ceiling_error` and keeps the static budget.
    pub(crate) fn refresh_dynamic_ceiling(&mut self) {
        if !self.dynamic_ceiling_enabled() {
            return;
        }
        let Some(plan) = self
            .memory_plan
            .as_ref()
            .filter(|plan| plan.available)
            .cloned()
        else {
            return;
        };
        let active = mtplx_mlx::mlx_rs::memory::active_memory()
            .ok()
            .and_then(|bytes| u64::try_from(bytes).ok());
        let peak = mtplx_mlx::mlx_rs::memory::peak_memory()
            .ok()
            .and_then(|bytes| u64::try_from(bytes).ok());
        match (active, peak) {
            (Some(active), Some(peak)) => {
                self.last_dynamic_ceiling_bytes = Some(dynamic_ceiling_value(
                    &plan,
                    active,
                    peak,
                    self.index.bytes(),
                ));
            }
            _ => self.dynamic_ceiling_errors = self.dynamic_ceiling_errors.saturating_add(1),
        }
    }

    /// Whether a request with `key` restores inexactly too: its own choice
    /// ([`SessionKey::inexact`]), else the bank's ([`BankOptions::inexact`]).
    pub(crate) fn inexact_for(&self, key: &SessionKey) -> bool {
        key.inexact.unwrap_or(self.inexact)
    }

    /// The identity an entry must carry for `key`: its own, plus the model
    /// and the schema.
    pub(crate) fn identity(&self, key: &SessionKey) -> Identity {
        let mut identity = key.identity.clone();
        identity.insert("model".into(), self.model.clone());
        identity.insert("schema".into(), BANK_SCHEMA.into());
        identity
    }

    /// The restore grid at `width`, the rows the restoring request's cold
    /// prefill runs per forward ([`Engine::prefill_width`]); anywhere within
    /// the body for an `inexact` request.
    fn grid(width: PrefillWidth, inexact: bool) -> Grid {
        Grid { width, inexact }
    }

    /// Look `prompt` up for a lane that needs `needs`: the state to restore,
    /// if any, and what to report. The session id comes from `key`, else
    /// from the entry restored (`longest_prefix`), else a new `anon-` id. The
    /// restore is inexact only where [`Bank::inexact_for`] allows it.
    pub(crate) fn lookup(
        &mut self,
        engine: &Engine,
        prompt: &[i64],
        key: &SessionKey,
        needs: Needs,
    ) -> (Option<Restore>, SessionOutcome) {
        let started = Instant::now();
        for evicted in self.index.expire(started) {
            self.drop_payload(evicted.id);
        }
        let identity = self.identity(key);
        let inexact = self.inexact_for(key);
        let grid = Self::grid(engine.prefill_width(), inexact);
        let decision = self.index.lookup(prompt, &identity, grid, started);
        let (mut restore, mut entry, reason) = match decision {
            Decision::Hit {
                id,
                position,
                exact,
                ..
            } => match self.restore(engine, id, position, exact, needs) {
                Ok(restore) => (Some(restore), Some(id), None),
                Err(_) => (None, None, Some(MissReason::NoSnapshotCoverage)),
            },
            Decision::Miss(reason) => (None, None, Some(reason)),
        };
        // The SSD tier, for a restore beyond what RAM offers. Its plain
        // misses keep RAM's reason; its errors are reported on a RAM miss.
        let mut source = if restore.is_some() { "ram" } else { "none" };
        let mut ssd_reason = None;
        if let Some(cold) = self.cold.as_mut() {
            let floor = restore.as_ref().map_or(0, |restore| restore.position);
            match cold.lookup(engine, prompt, &identity, grid, floor) {
                Ok((payload, position, exact)) => {
                    match restore_from(engine, &payload, position, exact, needs) {
                        Ok(restored) => {
                            restore = Some(restored);
                            entry = None;
                            source = "ssd";
                        }
                        Err(error) => {
                            if restore.is_none() {
                                ssd_reason = Some(format!("ssd_restore_error:{error}"));
                            }
                        }
                    }
                }
                Err(why) => {
                    if restore.is_none()
                        && (why.starts_with("ssd_restore_error") || why == "ssd_payload_missing")
                    {
                        ssd_reason = Some(why);
                    }
                }
            }
        }
        let (session_id, session_source) = match (&key.named, entry) {
            (Some((id, source)), _) => (id.clone(), source.clone()),
            (None, Some(id)) => match self.index.get(id).and_then(|e| e.session_id.clone()) {
                Some(session) => (session, "longest_prefix".to_owned()),
                None => (self.anon_id(), "new".to_owned()),
            },
            (None, None) => (self.anon_id(), "new".to_owned()),
        };
        let cached = restore.as_ref().map_or(0, |r| r.position);
        if restore.is_some() {
            self.stats.hits += 1;
        } else {
            self.stats.misses += 1;
        }
        let outcome = SessionOutcome {
            session_id,
            session_source,
            hit: restore.is_some(),
            miss_reason: if restore.is_some() {
                None
            } else {
                ssd_reason.or_else(|| reason.map(|r| r.as_str().to_owned()))
            },
            cached_tokens: cached,
            new_prefill_tokens: prompt.len() - cached,
            source: source.to_owned(),
            restore_seconds: if restore.is_some() {
                started.elapsed().as_secs_f64()
            } else {
                0.0
            },
            precision: if self.inexact || inexact {
                restore.as_ref().map(|restored| {
                    if restored.exact {
                        "exact".to_owned()
                    } else {
                        "inexact".to_owned()
                    }
                })
            } else {
                None
            },
        };
        if restore.is_some() {
            self.index
                .touch_sessions([outcome.session_id.as_str()], started);
        }
        (restore, outcome)
    }

    /// Re-stamp the activity pin of in-flight sessions (Python's
    /// `touch_sessions`), so a long turn keeps its session's entries ahead
    /// of idle sessions when a later put evicts across sessions.
    pub(crate) fn touch_sessions<'a>(
        &mut self,
        sessions: impl IntoIterator<Item = &'a str>,
        now: Instant,
    ) {
        self.index.touch_sessions(sessions, now);
    }

    /// Store a finished lane's state for `session_id`.
    pub(crate) fn commit(
        &mut self,
        commit: Commit,
        key: &SessionKey,
        session_id: &str,
        ceiling: Option<&CommitCeiling>,
    ) {
        let identity = self.identity(key);
        let wide = |bytes: usize| u64::try_from(bytes).unwrap_or(u64::MAX);
        let each: Vec<u64> = commit
            .checkpoints
            .iter()
            .map(|saved| {
                wide(saved.checkpoint.nbytes() + saved.hidden.as_ref().map_or(0, Array::nbytes))
            })
            .collect();
        let parts = EntryBytes {
            tokens: commit.tokens.len(),
            checkpoints: each.len(),
            checkpoint_bytes: each.iter().copied().max().unwrap_or(0),
            positional_bytes: wide(commit.positional.nbytes()),
            head_bytes: wide(commit.head.as_ref().map_or(0, Positional::nbytes)),
            ring_bytes: wide(
                commit
                    .ring
                    .as_ref()
                    .map_or(0, |ring| ring.arrays().map(Array::nbytes).sum()),
            ),
        };
        let bytes = each
            .iter()
            .fold(parts.positional_bytes, |sum, &b| sum.saturating_add(b))
            .saturating_add(parts.head_bytes)
            .saturating_add(parts.ring_bytes);
        if commit.checkpoints.is_empty() {
            return;
        }
        self.stats.last_entry = Some(parts);
        let info = EntryInfo {
            tokens: commit.tokens,
            prompt_len: commit.prompt_len,
            checkpoints: commit.checkpoints.iter().map(Saved::position).collect(),
            inexact: inexact_positions(&commit.checkpoints),
            plans: plan_positions(&commit.checkpoints),
            identity,
            session_id: Some(session_id.to_owned()),
            bytes,
        };
        let effective_max = ceiling.and_then(|ceiling| {
            if !self.index.config().auto_active || !ceiling.plan.available {
                return None;
            }
            let Some((active, peak)) = ceiling.readings else {
                self.dynamic_ceiling_errors = self.dynamic_ceiling_errors.saturating_add(1);
                return None;
            };
            let value = dynamic_ceiling_value(
                &ceiling.plan,
                active,
                peak,
                self.index.bytes().saturating_add(bytes),
            );
            self.last_dynamic_ceiling_bytes = Some(value);
            Some(self.index.config().max_bytes.min(value))
        });
        let inserted = match effective_max {
            Some(limit) => self.index.insert_with_limit(info, Instant::now(), limit),
            None => self.index.insert(info, Instant::now()),
        };
        if let Ok((id, evicted)) = inserted {
            self.payloads.insert(
                id,
                Payload {
                    checkpoints: commit.checkpoints,
                    positional: commit.positional,
                    head: commit.head,
                    ring: commit.ring,
                },
            );
            for gone in evicted {
                self.drop_payload(gone.id);
            }
            if let Some(cold) = self.cold.as_mut() {
                cold.queue(id, Some(session_id.to_owned()));
            }
        }
    }

    /// Evict least-recently-used entries until the bank holds at most
    /// `target_bytes`, leaving every entry whose session is in
    /// `protect_sessions` in RAM; so the bank may stay above the target when
    /// every remaining entry is protected. Each evicted payload is dropped
    /// and its queued SSD write cancelled; the SSD store's published entries
    /// are left alone. This is the memory-pressure path Python's
    /// `SessionBank.shrink_to_bytes` serves: the eviction is logged with
    /// `reason`'s string rather than as an ordinary budget eviction.
    pub(crate) fn trim_to_bytes(
        &mut self,
        target_bytes: u64,
        reason: BankTrimReason,
        protect_sessions: &BTreeSet<String>,
    ) -> BankTrimReceipt {
        let bytes_before = self.index.bytes();
        let (evicted, protected_entries) =
            self.index
                .trim_to_bytes(target_bytes, reason.as_str(), protect_sessions);
        let mut removed = BTreeSet::new();
        for gone in &evicted {
            removed.insert(gone.id);
            self.drop_payload(gone.id);
        }
        let ssd_writes_cancelled = match self.cold.as_mut() {
            Some(cold) if !removed.is_empty() => cold.cancel_entries(&removed),
            _ => 0,
        };
        BankTrimReceipt {
            entries: evicted.len(),
            bytes_before,
            bytes_after: self.index.bytes(),
            protected_entries,
            ssd_writes_cancelled,
            ssd_error: None,
        }
    }

    /// The bank's numbers now.
    pub(crate) fn stats(&self) -> BankStats {
        BankStats {
            entries: self.index.len(),
            bytes: self.index.bytes(),
            ssd: self.cold.as_ref().map(Cold::stats),
            ssd_error: self.ssd_error.clone(),
            dynamic_ceiling_bytes: self.last_dynamic_ceiling_bytes,
            dynamic_ceiling_errors: self.dynamic_ceiling_errors,
            active_pin_ttl_s: Some(self.index.config().active_pin.as_secs_f64()),
            ..self.stats.clone()
        }
    }

    /// Whether SSD staging has work for an idle engine.
    pub(crate) fn has_staging(&self) -> bool {
        self.cold.as_ref().is_some_and(Cold::has_work)
    }

    /// One unit of SSD staging (call while no lane runs).
    pub(crate) fn stage_step(&mut self, engine: &Engine) {
        let Self {
            index,
            payloads,
            cold,
            ..
        } = self;
        if let Some(cold) = cold.as_mut() {
            cold.stage_step(engine, |id| Some((index.get(id)?, payloads.get(&id)?)));
        }
    }

    /// Tell the SSD writer whether lanes are running.
    pub(crate) fn set_busy(&self, busy: bool) {
        if let Some(cold) = &self.cold {
            cold.set_busy(busy);
        }
    }

    fn drop_payload(&mut self, id: EntryId) {
        if self.payloads.remove(&id).is_some() {
            self.stats.evicted += 1;
        }
    }

    fn restore(
        &self,
        engine: &Engine,
        id: EntryId,
        position: usize,
        exact: bool,
        needs: Needs,
    ) -> Result<Restore> {
        let payload = self
            .payloads
            .get(&id)
            .ok_or_else(|| Error::Request("a bank entry without its arrays".into()))?;
        restore_from(engine, payload, position, exact, needs)
    }

    fn anon_id(&mut self) -> String {
        self.anon_count += 1;
        let mut hasher = self.anon.build_hasher();
        hasher.write_u64(self.anon_count);
        hasher.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos()),
        );
        format!("anon-{:016x}", hasher.finish())
    }
}

/// Restore `payload` at `position` for a lane that needs `needs`: the
/// trunk's cache rebuilt in a cold run's layout, plus the head's cache and
/// hidden row, or the drafter's ring.
fn restore_from(
    engine: &Engine,
    payload: &Payload,
    position: usize,
    exact: bool,
    needs: Needs,
) -> Result<Restore> {
    let saved = payload
        .checkpoints
        .iter()
        .find(|saved| saved.position() == position)
        .ok_or_else(|| Error::Request(format!("no checkpoint at {position}")))?;
    let at =
        i32::try_from(position).map_err(|_| Error::Request(format!("a restore at {position}")))?;
    let (head, hidden) = if needs == Needs::Head {
        let head = payload
            .head
            .as_ref()
            .ok_or_else(|| Error::Request("an entry without the head's cache".into()))?;
        let hidden = saved
            .hidden
            .clone()
            .ok_or_else(|| Error::Request("a checkpoint without the hidden row".into()))?;
        (Some(MtpCache::from_positional(head, at - 1)?), Some(hidden))
    } else {
        (None, None)
    };
    let ring = if needs == Needs::Ring {
        let mut ring = payload
            .ring
            .as_ref()
            .ok_or_else(|| Error::Request("an entry without the drafter's ring".into()))?
            .shared();
        ring.trim_to(at);
        Some(ring)
    } else {
        None
    };
    let cache = engine.model.restore_cache(
        &saved.checkpoint,
        &payload.positional,
        &forward_ends(at, saved.ran),
    )?;
    cache.eval()?;
    Ok(Restore {
        position,
        exact,
        cache,
        hidden,
        head,
        ring,
        inherited: payload
            .checkpoints
            .iter()
            .filter(|saved| saved.position() <= position)
            .cloned()
            .collect(),
    })
}

/// The ends of the prefill that ran `ran` up to `position`: the ends of
/// [`ran_spans`] of `ran` over `position` rows (the checkpoint's own plan,
/// not the restoring request's).
pub(crate) fn forward_ends(position: i32, ran: RanPlan) -> Vec<i32> {
    if position <= 0 {
        return vec![position];
    }
    let count = usize::try_from(position).unwrap_or(0);
    ran_spans(count, ran)
        .iter()
        .map(|&(_, end)| i32::try_from(end).unwrap_or(position))
        .collect()
}

/// Keep at most `max` of `saved` (positions ascending after this), as
/// [`thin`] picks them at `chunk`-row chunks.
pub(crate) fn retain(saved: &mut Vec<Saved>, body: usize, max: usize, chunk: usize) {
    saved.sort_by_key(Saved::position);
    saved.dedup_by_key(|s| s.position());
    let positions: Vec<usize> = saved.iter().map(Saved::position).collect();
    let kept = thin(&positions, body, max, chunk);
    saved.retain(|s| kept.contains(&s.position()));
}

/// Which of `positions` (ascending, distinct) to keep, at most `max`: all of
/// them while they fit; else the body, the newest, and those 1, 2, 4, 8, …
/// chunks behind the newest, the newest first. Continuing a conversation
/// resumes at the body; a prompt that diverges earlier finds a checkpoint a
/// geometrically growing distance back.
fn thin(positions: &[usize], body: usize, max: usize, chunk: usize) -> Vec<usize> {
    if positions.len() <= max {
        return positions.to_vec();
    }
    let newest = positions.last().copied().unwrap_or(0);
    let wanted = |position: usize| {
        let behind = newest - position;
        position == body
            || behind == 0
            || (chunk > 0 && behind.is_multiple_of(chunk) && (behind / chunk).is_power_of_two())
    };
    let mut kept: Vec<usize> = positions
        .iter()
        .rev()
        .copied()
        .filter(|&position| wanted(position))
        .filter(|&position| position != body)
        .take(max.saturating_sub(usize::from(positions.contains(&body))))
        .collect();
    if positions.contains(&body) && max > 0 {
        kept.push(body);
    }
    kept.sort_unstable();
    kept
}

/// The checkpoints a lane keeps: `MTPLX_RS_SESSION_BANK_CHECKPOINTS`, at
/// least 1.
pub(crate) fn checkpoint_budget() -> usize {
    std::env::var("MTPLX_RS_SESSION_BANK_CHECKPOINTS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&count| count >= 1)
        .unwrap_or(DEFAULT_CHECKPOINTS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_ends_follow_the_chunks() {
        assert_eq!(forward_ends(2048, RanPlan::default()), vec![2048]);
        assert_eq!(forward_ends(4096, RanPlan::default()), vec![2048, 4096]);
        assert_eq!(
            forward_ends(5000, RanPlan::default()),
            vec![2048, 4096, 5000]
        );
        assert_eq!(forward_ends(17, RanPlan::default()), vec![17]);
    }

    #[test]
    fn forward_ends_follow_the_recorded_plan() {
        assert_eq!(
            forward_ends(
                4396,
                RanPlan {
                    chunk: 2048,
                    merged: true
                }
            ),
            vec![2048, 4396]
        );
        assert_eq!(
            forward_ends(
                8192,
                RanPlan {
                    chunk: 4096,
                    merged: false
                }
            ),
            vec![4096, 8192]
        );
    }

    /// A checkpoint at `position` of a prefill that ran `ran`, exact or not:
    /// no arrays, which the index never reads.
    fn saved(position: i32, exact: bool, ran: RanPlan) -> Saved {
        Saved {
            checkpoint: Checkpoint::from_arrays(position, 0, std::collections::BTreeMap::new())
                .expect("an empty checkpoint"),
            hidden: None,
            exact,
            ran,
        }
    }

    #[test]
    fn an_image_entry_keeps_no_checkpoint_inside_an_image() {
        let pad = 248_056;
        let rows = mtplx_vision::keys::image_row_keys(7, 0, 6);
        // Text 0..3, the image's six rows 3..9, text 9..12, two replies.
        let mut keyed = vec![1, 2, 3];
        keyed.extend_from_slice(&rows);
        keyed.extend_from_slice(&[4, 5, 6]);
        let mut tokens = vec![1, 2, 3, pad, pad, pad, pad, pad, pad, 4, 5, 6];
        tokens.extend_from_slice(&[7, 8]);
        let merged = RanPlan {
            chunk: 4,
            merged: true,
        };
        let split = RanPlan {
            chunk: 4,
            merged: false,
        };
        let mut commit = Commit {
            tokens,
            prompt_len: 12,
            checkpoints: vec![
                saved(2, true, merged),
                saved(5, false, split),
                saved(9, true, split),
                saved(14, false, RanPlan::default()),
            ],
            positional: Positional::from_arrays(14, 0, std::collections::BTreeMap::new())
                .expect("empty buffers"),
            head: None,
            ring: None,
        };
        key_images(&mut commit, &keyed);
        let mut bank = Bank::new(
            IndexConfig::from_vars(128 << 30, 40 << 30, |_| None),
            "qwen4".into(),
        );
        let key = SessionKey {
            named: Some(("chat-img".into(), "header.x-mtplx-session-id".into())),
            identity: Identity::new(),
            bypass: None,
            inexact: None,
        };
        bank.commit(commit, &key, "chat-img", None);
        let ids = bank.index.ids();
        assert_eq!(ids.len(), 1);
        let info = bank.index.get(ids[0]).expect("the entry");
        let mut want = keyed;
        want.extend_from_slice(&[7, 8]);
        assert_eq!(info.tokens, want);
        assert_eq!(info.checkpoints, vec![2, 9, 14]);
        assert_eq!(info.inexact, vec![14]);
        assert_eq!(info.plans, vec![(2, merged), (9, split)]);
        let payload = bank.payloads.get(&ids[0]).expect("the arrays");
        assert_eq!(payload.positions(), vec![2, 9, 14]);
    }

    #[test]
    fn a_commit_records_the_live_ceiling_and_counts_failed_readings() {
        let gib = 1_u64 << 30;
        let plan = crate::memory_plan::MemoryPlan {
            available: true,
            usable_bytes: 20 * gib,
            model_weights_bytes: 10 * gib,
            runtime_transients_bytes: 3 * gib,
            bank_floor_bytes: gib,
            bank_idle_max_bytes: 8 * gib,
            ..crate::memory_plan::MemoryPlan::default()
        };
        let mut config = trim_config();
        config.max_bytes = 48 * gib;
        config.auto_active = true;
        let key = SessionKey {
            named: Some(("s".into(), "header.x-mtplx-session-id".into())),
            identity: Identity::new(),
            bypass: None,
            inexact: None,
        };
        let commit = || Commit {
            tokens: vec![1, 2, 3],
            prompt_len: 3,
            checkpoints: vec![saved(2, true, RanPlan::default())],
            positional: Positional::from_arrays(2, 0, std::collections::BTreeMap::new())
                .expect("empty buffers"),
            head: None,
            ring: None,
        };

        let mut bank = Bank::new(config.clone(), "qwen4".into());
        let ceiling = CommitCeiling {
            plan: plan.clone(),
            readings: Some((14 * gib, 14 * gib)),
        };
        bank.commit(commit(), &key, "s", Some(&ceiling));
        let stats = bank.stats();
        assert_eq!(stats.bytes, 0);
        assert_eq!(stats.dynamic_ceiling_bytes, Some(3 * gib));
        assert_eq!(stats.dynamic_ceiling_errors, 0);
        assert_eq!(stats.active_pin_ttl_s, Some(600.0));

        let mut failed = Bank::new(config, "qwen4".into());
        failed.commit(
            commit(),
            &key,
            "s",
            Some(&CommitCeiling {
                plan,
                readings: None,
            }),
        );
        let stats = failed.stats();
        assert_eq!(stats.dynamic_ceiling_bytes, None);
        assert_eq!(stats.dynamic_ceiling_errors, 1);
    }

    #[test]
    fn thinning_keeps_the_body_and_a_geometric_spread() {
        let all: Vec<usize> = (1..=9).map(|k| k * 10).collect();
        assert_eq!(thin(&all, 90, 9, 10), all);
        // Newest 90: 80, 70, 50 and 10 are 1, 2, 4 and 8 chunks behind.
        assert_eq!(thin(&all, 90, 8, 10), vec![10, 50, 70, 80, 90]);
        assert_eq!(thin(&all, 90, 3, 10), vec![70, 80, 90]);
        // A body below the newest stays.
        let with_body = [10, 20, 25, 30, 40, 50, 60, 70, 80];
        assert_eq!(thin(&with_body, 25, 3, 10), vec![25, 70, 80]);
        assert_eq!(thin(&all, 90, 1, 10), vec![90]);
    }

    fn trim_config() -> IndexConfig {
        IndexConfig {
            max_entries: 8,
            max_bytes: 1 << 30,
            per_session_max_bytes: 1 << 30,
            per_session_max_entries: 3,
            idle_ttl: None,
            active_pin: mtplx_bank::ACTIVE_PIN,
            auto_active: false,
        }
    }

    #[test]
    fn a_live_dynamic_ceiling_follows_the_working_set_and_reserve() {
        let gib = 1_u64 << 30;
        let plan = crate::memory_plan::MemoryPlan {
            available: true,
            usable_bytes: 20 * gib,
            model_weights_bytes: 10 * gib,
            runtime_transients_bytes: 3 * gib,
            bank_floor_bytes: gib,
            bank_idle_max_bytes: 8 * gib,
            ..crate::memory_plan::MemoryPlan::default()
        };
        // Working set 0 (14 - 10 weights - 4 bank), 3 GiB reserve: 7 GiB.
        assert_eq!(
            dynamic_ceiling_value(&plan, 14 * gib, 14 * gib, 4 * gib),
            7 * gib
        );
        // The observed spike raises the reserve to half the 10 GiB play.
        assert_eq!(
            dynamic_ceiling_value(&plan, 14 * gib, 20 * gib, 4 * gib),
            5 * gib
        );
        // A high working set drives the ceiling to the bank floor.
        assert_eq!(
            dynamic_ceiling_value(&plan, 20 * gib, 20 * gib, 4 * gib),
            gib
        );
    }

    fn trim_entry(session: &str, bytes: u64) -> EntryInfo {
        EntryInfo {
            tokens: vec![1, 2, 3, 4],
            prompt_len: 4,
            checkpoints: vec![2],
            inexact: Vec::new(),
            plans: Vec::new(),
            identity: Identity::new(),
            session_id: Some(session.to_owned()),
            bytes,
        }
    }

    fn empty_payload() -> Payload {
        Payload {
            checkpoints: Vec::new(),
            positional: Positional::from_arrays(0, 0, std::collections::BTreeMap::new())
                .expect("empty buffers"),
            head: None,
            ring: None,
        }
    }

    fn insert_with_payload(bank: &mut Bank, session: &str, bytes: u64) -> EntryId {
        let (id, evicted) = bank
            .index
            .insert(trim_entry(session, bytes), Instant::now())
            .expect("the entry fits");
        assert!(evicted.is_empty());
        bank.payloads.insert(id, empty_payload());
        id
    }

    #[test]
    fn trim_reasons_match_the_python_eviction_log() {
        assert_eq!(
            BankTrimReason::MemoryPressureWarning.as_str(),
            "memory_pressure_warning"
        );
        assert_eq!(
            BankTrimReason::MemoryPressureCritical.as_str(),
            "memory_pressure_critical"
        );
        assert_eq!(
            BankTrimReason::AllocationFailure.as_str(),
            "allocation_failure"
        );
        assert_eq!(
            BankTrimReason::ResourceCountFailure.as_str(),
            "resource_count_failure"
        );
        assert_eq!(
            BankTrimReason::DynamicCeiling.to_string(),
            "dynamic_ceiling"
        );
    }

    #[test]
    fn trim_drops_evicted_payloads_and_protects_running_sessions() {
        let mut bank = Bank::new(trim_config(), "m".to_owned());
        let busy = insert_with_payload(&mut bank, "busy", 40);
        let idle = insert_with_payload(&mut bank, "idle", 40);
        let other = insert_with_payload(&mut bank, "other", 20);
        let protect = BTreeSet::from(["busy".to_owned()]);
        let receipt = bank.trim_to_bytes(50, BankTrimReason::MemoryPressureWarning, &protect);
        assert_eq!(receipt.entries, 2);
        assert_eq!(receipt.bytes_before, 100);
        assert_eq!(receipt.bytes_after, 40);
        assert_eq!(receipt.protected_entries, 1);
        assert_eq!(receipt.ssd_writes_cancelled, 0);
        assert_eq!(receipt.ssd_error, None);
        assert_eq!(bank.index.ids(), vec![busy]);
        assert!(bank.payloads.contains_key(&busy));
        assert!(!bank.payloads.contains_key(&idle));
        assert!(!bank.payloads.contains_key(&other));
        assert_eq!(bank.stats().entries, 1);
        assert_eq!(bank.stats().bytes, 40);
        assert_eq!(bank.stats().evicted, 2);
    }

    #[test]
    fn trim_cancels_queued_ssd_writes_for_evicted_entries() {
        let dir =
            std::env::temp_dir().join(format!("mtplx-engine-bank-trim-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let options = SsdOptions {
            dir: dir.clone(),
            write_only: false,
            min_prefix_tokens: 1,
        };
        let mut bank = Bank::new(trim_config(), "m".to_owned());
        bank.cold = Some(Cold::open(&options, 8 << 30).expect("the SSD tier opens"));
        let busy = insert_with_payload(&mut bank, "busy", 40);
        let idle = insert_with_payload(&mut bank, "idle", 30);
        {
            let cold = bank.cold.as_mut().expect("the cold tier");
            cold.queue(busy, Some("busy".to_owned()));
            cold.queue(idle, Some("idle".to_owned()));
        }
        let protect = BTreeSet::from(["busy".to_owned()]);
        let receipt = bank.trim_to_bytes(0, BankTrimReason::MemoryPressureCritical, &protect);
        assert_eq!(receipt.entries, 1);
        assert_eq!(receipt.bytes_before, 70);
        assert_eq!(receipt.bytes_after, 40);
        assert_eq!(receipt.protected_entries, 1);
        assert_eq!(receipt.ssd_writes_cancelled, 1);
        assert_eq!(receipt.ssd_error, None);
        assert_eq!(bank.index.ids(), vec![busy]);
        assert!(bank.payloads.contains_key(&busy));
        assert!(!bank.payloads.contains_key(&idle));
        let cold = bank.cold.as_ref().expect("the cold tier");
        assert_eq!(cold.stats().pending, 1);
        assert!(cold.has_work());

        let receipt =
            bank.trim_to_bytes(0, BankTrimReason::MemoryPressureCritical, &BTreeSet::new());
        assert_eq!(receipt.entries, 1);
        assert_eq!(receipt.bytes_before, 40);
        assert_eq!(receipt.bytes_after, 0);
        assert_eq!(receipt.protected_entries, 0);
        assert_eq!(receipt.ssd_writes_cancelled, 1);
        assert!(!bank.cold.as_ref().expect("the cold tier").has_work());
        drop(bank);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
