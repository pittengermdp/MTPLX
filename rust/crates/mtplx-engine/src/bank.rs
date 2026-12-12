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

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::time::Instant;

use mtplx_bank::{Decision, EntryId, EntryInfo, Grid, Identity, Index, IndexConfig, MissReason};
use mtplx_mlx::mlx_rs::{Array, Device, DeviceInfoValue};
use mtplx_qwen4::{Cache, Checkpoint, DraftRing, MtpCache, Positional};
use serde::{Deserialize, Serialize};

use crate::{Engine, Error, PREFILL_CHUNK_ROWS, Result};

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
}

impl BankOptions {
    /// The index budgets: Python's defaults for this Mac's memory and the
    /// loaded weights, then the `MTPLX_SESSION_BANK_*` variables.
    pub(crate) fn index_config() -> IndexConfig {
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
        IndexConfig::from_env(ram, weights)
    }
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
    /// Entries dropped by a budget or the idle time.
    pub evicted: u64,
}

/// A checkpoint a lane took, with the trunk's hidden row at its last
/// position for an MTP lane (the head's history row there reads it).
#[derive(Clone)]
pub(crate) struct Saved {
    pub(crate) checkpoint: Checkpoint,
    pub(crate) hidden: Option<Array>,
}

impl Saved {
    fn position(&self) -> usize {
        usize::try_from(self.checkpoint.position()).unwrap_or(0)
    }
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

/// What a restored lane starts from.
pub(crate) struct Restore {
    /// Prompt rows already in the state.
    pub(crate) position: usize,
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

struct Payload {
    checkpoints: Vec<Saved>,
    positional: Positional,
    head: Option<Positional>,
    ring: Option<DraftRing>,
}

/// The bank: the index and the arrays of its entries.
pub(crate) struct Bank {
    index: Index,
    payloads: HashMap<EntryId, Payload>,
    model: String,
    stats: BankStats,
    anon: std::collections::hash_map::RandomState,
    anon_count: u64,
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
        }
    }

    /// The identity an entry must carry for `key`: its own, plus the model
    /// and the schema.
    pub(crate) fn identity(&self, key: &SessionKey) -> Identity {
        let mut identity = key.identity.clone();
        identity.insert("model".into(), self.model.clone());
        identity.insert("schema".into(), BANK_SCHEMA.into());
        identity
    }

    /// Look `prompt` up for a lane that needs `needs`: the state to restore,
    /// if any, and what to report. The session id comes from `key`, else
    /// from the entry restored (`longest_prefix`), else a new `anon-` id.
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
        let decision = self.index.lookup(prompt, &identity, grid(), started);
        let (restore, entry, reason) = match decision {
            Decision::Hit { id, position, .. } => match self.restore(engine, id, position, needs) {
                Ok(restore) => (Some(restore), Some(id), None),
                Err(_) => (None, None, Some(MissReason::NoSnapshotCoverage)),
            },
            Decision::Miss(reason) => (None, None, Some(reason)),
        };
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
            miss_reason: reason.map(|r| r.as_str().to_owned()),
            cached_tokens: cached,
            new_prefill_tokens: prompt.len() - cached,
            source: if restore.is_some() { "ram" } else { "none" }.to_owned(),
            restore_seconds: if restore.is_some() {
                started.elapsed().as_secs_f64()
            } else {
                0.0
            },
        };
        (restore, outcome)
    }

    /// Store a finished lane's state for `session_id`.
    pub(crate) fn commit(&mut self, commit: Commit, key: &SessionKey, session_id: &str) {
        let identity = self.identity(key);
        let bytes = u64::try_from(
            commit.positional.nbytes()
                + commit.head.as_ref().map_or(0, Positional::nbytes)
                + commit
                    .ring
                    .as_ref()
                    .map_or(0, |ring| ring.arrays().map(Array::nbytes).sum())
                + commit
                    .checkpoints
                    .iter()
                    .map(|saved| {
                        saved.checkpoint.nbytes() + saved.hidden.as_ref().map_or(0, Array::nbytes)
                    })
                    .sum::<usize>(),
        )
        .unwrap_or(u64::MAX);
        if commit.checkpoints.is_empty() {
            return;
        }
        let info = EntryInfo {
            tokens: commit.tokens,
            prompt_len: commit.prompt_len,
            checkpoints: commit.checkpoints.iter().map(Saved::position).collect(),
            identity,
            session_id: Some(session_id.to_owned()),
            bytes,
        };
        if let Ok((id, evicted)) = self.index.insert(info, Instant::now()) {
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
        }
    }

    /// The bank's numbers now.
    pub(crate) fn stats(&self) -> BankStats {
        BankStats {
            entries: self.index.len(),
            bytes: self.index.bytes(),
            ..self.stats.clone()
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
        needs: Needs,
    ) -> Result<Restore> {
        let payload = self
            .payloads
            .get(&id)
            .ok_or_else(|| Error::Request("a bank entry without its arrays".into()))?;
        let saved = payload
            .checkpoints
            .iter()
            .find(|saved| saved.position() == position)
            .ok_or_else(|| Error::Request(format!("no checkpoint at {position}")))?;
        let at = i32::try_from(position)
            .map_err(|_| Error::Request(format!("a restore at {position}")))?;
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
            &forward_ends(at),
        )?;
        cache.eval()?;
        Ok(Restore {
            position,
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

/// The restore grid: a cold prefill's forwards end at multiples of
/// [`PREFILL_CHUNK_ROWS`] and at the prompt's body.
pub(crate) fn grid() -> Grid {
    Grid {
        chunk: PREFILL_CHUNK_ROWS,
    }
}

/// The ends of a cold prefill's forwards up to `position` (a multiple of
/// the chunk, or the body).
pub(crate) fn forward_ends(position: i32) -> Vec<i32> {
    let chunk = i32::try_from(PREFILL_CHUNK_ROWS).unwrap_or(i32::MAX);
    let mut ends = Vec::new();
    let mut end = chunk;
    while end < position {
        ends.push(end);
        end = end.saturating_add(chunk);
    }
    ends.push(position);
    ends
}

/// Keep at most `max` of `saved` (positions ascending after this), as
/// [`thin`] picks them.
pub(crate) fn retain(saved: &mut Vec<Saved>, body: usize, max: usize) {
    saved.sort_by_key(Saved::position);
    saved.dedup_by_key(|s| s.position());
    let positions: Vec<usize> = saved.iter().map(Saved::position).collect();
    let kept = thin(&positions, body, max, PREFILL_CHUNK_ROWS);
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
        assert_eq!(forward_ends(2048), vec![2048]);
        assert_eq!(forward_ends(4096), vec![2048, 4096]);
        assert_eq!(forward_ends(5000), vec![2048, 4096, 5000]);
        assert_eq!(forward_ends(17), vec![17]);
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
}
