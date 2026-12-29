//! The session bank's admin report, and the clears the server's `/admin`
//! routes ask for.
//!
//! The report runs on the engine thread between scheduler steps and reads the
//! index only: it never locks the SSD store, so no stream waits behind a save.
//! The store's own work (removing a session's rows, archiving it) happens on
//! the caller's thread, through [`SsdAdmin`], which [`Bank::ssd_admin`] hands
//! over once the engine thread has answered.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use mtplx_bank::{EntryId, IndexConfig, common_prefix};
use serde::{Deserialize, Serialize};

use super::{Bank, BankStats, SessionKey, SessionOutcome};
use crate::ssd::{Cold, SsdAdmin};

/// The bank's budgets, as its index holds them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BankLimits {
    /// Entries held at most.
    pub max_entries: usize,
    /// Bytes the entries hold at most.
    pub max_bytes: u64,
    /// Bytes one session's entries hold at most.
    pub per_session_max_bytes: u64,
    /// Entries one session holds at most.
    pub per_session_max_entries: usize,
    /// How long an unused entry stays, in seconds; `None` keeps it.
    pub idle_ttl_s: Option<f64>,
}

/// One entry of the bank, as a report row.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BankEntryReport {
    /// The session the turn ran in, if it had one.
    pub session_id: Option<String>,
    /// Tokens the entry covers (prompt and reply).
    pub tokens: usize,
    /// How many of those tokens were the prompt.
    pub prompt_len: usize,
    /// Positions with a stored checkpoint, ascending.
    pub checkpoints: Vec<usize>,
    /// The bytes the entry's state holds.
    pub bytes: u64,
    /// When the entry was stored, as Unix seconds.
    pub created_unix_s: f64,
    /// When a lookup last used it, as Unix seconds.
    pub last_access_unix_s: f64,
}

/// What the bank did for the last lookup, and which entry a prompt would have
/// resumed from.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LastLookup {
    /// How many tokens the prompt held.
    pub prompt_len: usize,
    /// The session the request ran in.
    pub session_id: String,
    /// Whether the prompt resumed from a stored entry.
    pub hit: bool,
    /// Why not, on a miss.
    pub miss_reason: Option<String>,
    /// Prompt tokens restored instead of prefilled.
    pub cached_tokens: usize,
    /// Prompt tokens the lane ran.
    pub new_prefill_tokens: usize,
    /// Where the restored state came from: `ram`, `ssd` or `none`.
    pub source: String,
    /// Seconds the restore took.
    pub restore_seconds: f64,
    /// The session of the entry that matched the prompt furthest.
    pub best_session_id: Option<String>,
    /// How many tokens that entry covers.
    pub best_prefix_len: usize,
    /// How many of the prompt's tokens it shares with the entry.
    pub common_prefix_tokens: usize,
    /// The token where the prompt and the entry part ways, when they do.
    pub divergence_at_token: Option<usize>,
    /// Whether the prompt covers all of the entry's tokens.
    pub exact_prefix_match: bool,
}

/// The session bank as of now: its numbers, its budgets, its entries, the
/// last lookup's diagnosis and the SSD tier's directory.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BankReport {
    /// The bank's numbers.
    pub stats: BankStats,
    /// The budgets the index runs under.
    pub limits: BankLimits,
    /// Its entries, the most recently used first.
    pub entries: Vec<BankEntryReport>,
    /// What the last lookup did, when one ran.
    pub last_lookup: Option<LastLookup>,
    /// The SSD tier's directory, when it is on and its store is free.
    pub ssd_dir: Option<String>,
    /// Whether the tier writes entries but never restores from them.
    pub ssd_write_only: bool,
}

/// What clearing the bank's RAM side did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RamCleared {
    /// Entries the index gave up (not evictions: the budgets are untouched).
    pub entries: usize,
    /// SSD writes the tier dropped for them.
    pub ssd_writes_cancelled: usize,
}

/// `at` as Unix seconds: `wall` minus how long ago `now` was taken against
/// `at`, or `0.0` when that falls before the epoch.
fn unix_seconds(at: Instant, now: Instant, wall: SystemTime) -> f64 {
    let age = now.saturating_duration_since(at);
    wall.checked_sub(age)
        .and_then(|moment| moment.duration_since(UNIX_EPOCH).ok())
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// The budgets of an index.
fn limits(config: &IndexConfig) -> BankLimits {
    BankLimits {
        max_entries: config.max_entries,
        max_bytes: config.max_bytes,
        per_session_max_bytes: config.per_session_max_bytes,
        per_session_max_entries: config.per_session_max_entries,
        idle_ttl_s: config.idle_ttl.map(|ttl| ttl.as_secs_f64()),
    }
}

impl Bank {
    /// The bank as of now: its numbers, its budgets, one row per entry (the
    /// most recently used first) and the SSD tier's directory. This reads the
    /// index only; it never locks the store.
    pub(crate) fn report(&self, last_lookup: Option<LastLookup>) -> BankReport {
        let now = Instant::now();
        let wall = SystemTime::now();
        let mut entries: Vec<BankEntryReport> = self
            .index
            .ids()
            .into_iter()
            .filter_map(|id| {
                let info = self.index.get(id)?;
                let (created, last_access) = self.index.times(id)?;
                let mut checkpoints = info.checkpoints.clone();
                checkpoints.sort_unstable();
                Some(BankEntryReport {
                    session_id: info.session_id.clone(),
                    tokens: info.tokens.len(),
                    prompt_len: info.prompt_len,
                    checkpoints,
                    bytes: info.bytes,
                    created_unix_s: unix_seconds(created, now, wall),
                    last_access_unix_s: unix_seconds(last_access, now, wall),
                })
            })
            .collect();
        entries.sort_by(|a, b| b.last_access_unix_s.total_cmp(&a.last_access_unix_s));
        BankReport {
            stats: self.stats(),
            limits: limits(self.index.config()),
            entries,
            last_lookup,
            ssd_dir: self.cold.as_ref().and_then(Cold::dir),
            ssd_write_only: self.cold.as_ref().is_some_and(Cold::write_only),
        }
    }

    /// Give up every entry of session `session`, in RAM and in the writer's
    /// queue. The budgets are untouched: these are not evictions.
    pub(crate) fn clear_session(&mut self, session: &str) -> RamCleared {
        let mut entries = 0;
        for id in self.index.ids() {
            let mine = self
                .index
                .get(id)
                .is_some_and(|info| info.session_id.as_deref() == Some(session));
            if !mine {
                continue;
            }
            self.index.remove(id);
            self.payloads.remove(&id);
            entries += 1;
        }
        RamCleared {
            entries,
            ssd_writes_cancelled: self
                .cold
                .as_mut()
                .map_or(0, |cold| cold.cancel_session(session)),
        }
    }

    /// Give up every entry, in RAM and in the writer's queue. The budgets and
    /// the hit, miss and eviction counts are untouched.
    pub(crate) fn clear_all(&mut self) -> RamCleared {
        let entries = self.index.len();
        for id in self.index.ids() {
            self.index.remove(id);
        }
        self.payloads.clear();
        RamCleared {
            entries,
            ssd_writes_cancelled: self.cold.as_mut().map_or(0, Cold::cancel_all),
        }
    }

    /// What the bank would have done for `prompt`: the outcome's own fields,
    /// and the entry whose identity matches `key` that shares the most tokens
    /// with the prompt (the larger id when two share the same count).
    pub(crate) fn diagnose(
        &self,
        prompt: &[i64],
        key: &SessionKey,
        outcome: &SessionOutcome,
    ) -> LastLookup {
        let identity = self.identity(key);
        // The ids ascend, so a later one wins a tie.
        let mut best: Option<(EntryId, usize)> = None;
        for id in self.index.ids() {
            let Some(info) = self.index.get(id) else {
                continue;
            };
            if info.identity != identity {
                continue;
            }
            let matched = common_prefix(prompt, &info.tokens);
            if best.is_none_or(|(_, best_matched)| matched >= best_matched) {
                best = Some((id, matched));
            }
        }
        let (
            best_session_id,
            best_prefix_len,
            common_prefix_tokens,
            divergence_at_token,
            exact_prefix_match,
        ) = match best.and_then(|(id, matched)| self.index.get(id).map(|info| (matched, info))) {
            Some((matched, info)) => (
                info.session_id.clone(),
                info.tokens.len(),
                matched,
                (matched < prompt.len() && matched < info.tokens.len()).then_some(matched),
                matched == info.tokens.len(),
            ),
            None => (None, 0, 0, None, false),
        };
        LastLookup {
            prompt_len: prompt.len(),
            session_id: outcome.session_id.clone(),
            hit: outcome.hit,
            miss_reason: outcome.miss_reason.clone(),
            cached_tokens: outcome.cached_tokens,
            new_prefill_tokens: outcome.new_prefill_tokens,
            source: outcome.source.clone(),
            restore_seconds: outcome.restore_seconds,
            best_session_id,
            best_prefix_len,
            common_prefix_tokens,
            divergence_at_token,
            exact_prefix_match,
        }
    }

    /// The store's operations, for the caller's thread, when the tier is on.
    pub(crate) fn ssd_admin(&self) -> Option<SsdAdmin> {
        self.cold.as_ref().map(Cold::admin)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use mtplx_bank::{ACTIVE_PIN, EntryInfo, Identity, IndexConfig};

    use crate::bank::{Bank, SessionKey, SessionOutcome};

    /// The budgets the report and the clears read, with no idle time. The
    /// entries the tests insert carry no payloads: the admin paths touch the
    /// index only.
    fn config() -> IndexConfig {
        IndexConfig {
            max_entries: 8,
            max_bytes: 1 << 30,
            per_session_max_bytes: 1 << 30,
            per_session_max_entries: 3,
            idle_ttl: None,
            active_pin: ACTIVE_PIN,
            auto_active: false,
        }
    }

    /// An entry of `session` for `identity`.
    fn info(
        identity: &Identity,
        session: &str,
        tokens: Vec<i64>,
        checkpoints: Vec<usize>,
    ) -> EntryInfo {
        EntryInfo {
            tokens,
            prompt_len: 4,
            checkpoints,
            identity: identity.clone(),
            session_id: Some(session.to_owned()),
            bytes: 1 << 20,
            inexact: Vec::new(),
            plans: Vec::new(),
        }
    }

    /// Any outcome: [`Bank::diagnose`] copies its fields and reads the index
    /// itself.
    fn outcome() -> SessionOutcome {
        SessionOutcome {
            session_id: "s".to_owned(),
            session_source: "header.x-mtplx-session-id".to_owned(),
            hit: true,
            miss_reason: None,
            cached_tokens: 8,
            new_prefill_tokens: 4,
            source: "ram".to_owned(),
            restore_seconds: 0.5,
            precision: None,
        }
    }

    #[test]
    fn clear_session_removes_only_that_session() {
        let mut bank = Bank::new(config(), "m".to_owned());
        let identity = bank.identity(&SessionKey::default());
        for session in ["a", "a", "b"] {
            bank.index
                .insert(
                    info(&identity, session, vec![1, 2, 3], vec![2]),
                    Instant::now(),
                )
                .expect("the entry fits");
        }
        assert_eq!(bank.clear_session("a").entries, 2);
        let report = bank.report(None);
        assert_eq!(report.entries.len(), 1);
        assert_eq!(report.entries[0].session_id.as_deref(), Some("b"));
        assert_eq!(bank.clear_session("zzz").entries, 0);
    }

    #[test]
    fn clear_all_empties_the_index() {
        let mut bank = Bank::new(config(), "m".to_owned());
        let identity = bank.identity(&SessionKey::default());
        for session in ["a", "b", "c"] {
            bank.index
                .insert(
                    info(&identity, session, vec![1, 2, 3], vec![2]),
                    Instant::now(),
                )
                .expect("the entry fits");
        }
        assert_eq!(bank.clear_all().entries, 3);
        let report = bank.report(None);
        assert!(report.entries.is_empty());
        assert_eq!(report.stats.entries, 0);
    }

    #[test]
    fn report_lists_newest_first_with_limits() {
        let mut bank = Bank::new(config(), "m".to_owned());
        let identity = bank.identity(&SessionKey::default());
        let first = Instant::now();
        bank.index
            .insert(
                info(&identity, "old", (1..=10).collect(), vec![9, 2, 5]),
                first,
            )
            .expect("the entry fits");
        bank.index
            .insert(
                info(&identity, "new", (20..=30).collect(), vec![7]),
                first + Duration::from_secs(2),
            )
            .expect("the entry fits");
        let report = bank.report(None);
        assert_eq!(report.entries.len(), 2);
        assert_eq!(report.entries[0].session_id.as_deref(), Some("new"));
        assert_eq!(report.entries[1].session_id.as_deref(), Some("old"));
        assert_eq!(report.entries[0].tokens, 11);
        assert_eq!(report.entries[0].checkpoints, vec![7]);
        assert_eq!(report.entries[1].checkpoints, vec![2, 5, 9]);
        assert_eq!(report.limits.max_entries, 8);
        assert_eq!(report.limits.idle_ttl_s, None);
        for row in &report.entries {
            let mut sorted = row.checkpoints.clone();
            sorted.sort_unstable();
            assert_eq!(row.checkpoints, sorted);
        }
    }

    #[test]
    fn diagnose_finds_the_longest_common_prefix() {
        let mut bank = Bank::new(config(), "m".to_owned());
        let identity = bank.identity(&SessionKey::default());
        bank.index
            .insert(
                info(&identity, "a", (1..=10).collect(), vec![10]),
                Instant::now(),
            )
            .expect("the entry fits");
        bank.index
            .insert(
                info(&identity, "b", [1, 2, 3, 4, 99].to_vec(), vec![4]),
                Instant::now(),
            )
            .expect("the entry fits");
        let whole = bank.diagnose(
            &(1..=12).collect::<Vec<i64>>(),
            &SessionKey::default(),
            &outcome(),
        );
        assert_eq!(whole.prompt_len, 12);
        assert_eq!(whole.best_session_id.as_deref(), Some("a"));
        assert_eq!(whole.common_prefix_tokens, 10);
        assert!(whole.exact_prefix_match);
        assert_eq!(whole.divergence_at_token, None);
        let part = bank.diagnose(&[1, 2, 3, 7], &SessionKey::default(), &outcome());
        // Both entries share three of the prompt's tokens, so the larger id,
        // entry `b`, wins the tie.
        assert_eq!(part.best_session_id.as_deref(), Some("b"));
        assert_eq!(part.best_prefix_len, 5);
        assert_eq!(part.common_prefix_tokens, 3);
        assert_eq!(part.divergence_at_token, Some(3));
        assert!(!part.exact_prefix_match);
        let empty = Bank::new(config(), "m".to_owned());
        let none = empty.diagnose(&[1, 2, 3], &SessionKey::default(), &outcome());
        assert_eq!(none.best_session_id, None);
        assert_eq!(none.best_prefix_len, 0);
        assert_eq!(none.common_prefix_tokens, 0);
        assert_eq!(none.divergence_at_token, None);
        assert!(!none.exact_prefix_match);
    }
}
