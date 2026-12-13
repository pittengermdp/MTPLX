//! The RAM index: entries, lookups by token prefix, budgets and evictions.
//!
//! An entry is one finished turn: its prompt and generated ids, the
//! positions where the engine kept a checkpoint, the identity a restore must
//! match (model, chat template, schema, policy), and its size. A lookup finds
//! the furthest checkpoint a new prompt can resume from; the engine only
//! accepts positions where the new prompt's own cold prefill ends a forward
//! ([`Grid`]), since only there is a restored state bit-identical to a cold
//! one.

use std::collections::{BTreeMap, VecDeque};
use std::time::{Duration, Instant};

/// Tokens an entry's prompt may miss at its end and still count as continued
/// by a new prompt.
pub const CONTINUE_GAP: usize = 8;

/// The default active pin: an entry used this recently is evicted only after
/// every idler one.
pub const ACTIVE_PIN: Duration = Duration::from_secs(600);

/// Evicted entries remembered for the `evicted` miss reason.
const EVICTED_RING: usize = 16;

const GIB: u64 = 1 << 30;

/// Why a request did not resume from the bank: the Python server's
/// `cache_miss_reason` strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissReason {
    /// Nothing stored yet.
    NewSession,
    /// The prompt shares no usable prefix with a stored entry.
    PrefixDivergence,
    /// The entry it continues was made by another model.
    ModelMismatch,
    /// … under another chat template.
    TemplateMismatch,
    /// … under another request policy.
    PolicyMismatch,
    /// … by another bank schema.
    SchemaVersionMismatch,
    /// … with another profile digest.
    ProfileDigestMismatch,
    /// The entry it continues was dropped by a budget.
    Evicted,
    /// A background request leaves the bank alone.
    BackgroundBypass,
    /// The session is serving another request.
    SessionBusy,
    /// The stored state no longer matches its tokens.
    SnapshotDesync,
    /// The entry it continues has no checkpoint it can resume from.
    NoSnapshotCoverage,
    /// The turn's state was larger than the bank may hold.
    OversizedSnapshotSkipped,
}

impl MissReason {
    /// The reason as the Python server spells it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NewSession => "new_session",
            Self::PrefixDivergence => "prefix_divergence_at_token",
            Self::ModelMismatch => "model_mismatch",
            Self::TemplateMismatch => "template_mismatch",
            Self::PolicyMismatch => "policy_mismatch",
            Self::SchemaVersionMismatch => "schema_version_mismatch",
            Self::ProfileDigestMismatch => "profile_digest_mismatch",
            Self::Evicted => "evicted",
            Self::BackgroundBypass => "background_bypass",
            Self::SessionBusy => "session_busy",
            Self::SnapshotDesync => "snapshot_desync",
            Self::NoSnapshotCoverage => "no_snapshot_coverage",
            Self::OversizedSnapshotSkipped => "oversized_snapshot_skipped",
        }
    }
}

impl std::fmt::Display for MissReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// What a restore must match besides the tokens: `model`, `template`,
/// `schema`, `profile` and any policy fields.
pub type Identity = BTreeMap<String, String>;

/// Why a stored entry with identity `stored` cannot serve `wanted`: `None`
/// when they are equal, else the first differing key of `model`, `template`,
/// `schema`, `profile`, and any other key as a policy mismatch.
#[must_use]
pub fn identity_mismatch(stored: &Identity, wanted: &Identity) -> Option<MissReason> {
    if stored == wanted {
        return None;
    }
    let named = [
        ("model", MissReason::ModelMismatch),
        ("template", MissReason::TemplateMismatch),
        ("schema", MissReason::SchemaVersionMismatch),
        ("profile", MissReason::ProfileDigestMismatch),
    ];
    Some(
        named
            .into_iter()
            .find(|(key, _)| stored.get(*key) != wanted.get(*key))
            .map_or(MissReason::PolicyMismatch, |(_, reason)| reason),
    )
}

/// The number of leading positions where `a` and `b` hold equal ids.
#[must_use]
pub fn common_prefix(a: &[i64], b: &[i64]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Where a restore may resume: where a cold prefill ends its forwards (every
/// `chunk` rows, and at the prompt's body), and, when `inexact` is set,
/// anywhere within the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// The rows a cold prefill runs per forward.
    pub chunk: usize,
    /// Also restore where no cold prefill ends a forward, or from a checkpoint
    /// whose state no cold prefill gives: an inexact restore.
    pub inexact: bool,
}

impl Grid {
    /// Whether a cold prefill of a `prompt_len`-token prompt ends a forward at
    /// `position`: a chunk multiple or the body, above 0 and within the body.
    /// A `chunk` of 0 leaves only the body.
    #[must_use]
    pub fn ends_forward(self, prompt_len: usize, position: usize) -> bool {
        let body = prompt_len.saturating_sub(1);
        position > 0
            && position <= body
            && (position == body || (self.chunk > 0 && position.is_multiple_of(self.chunk)))
    }

    /// Whether a restore at `position` of a checkpoint whose state is a cold
    /// prefill's (`cold`) is allowed for a `prompt_len`-token prompt, and
    /// whether it is exact: `Some(true)` when `cold` and
    /// [`Grid::ends_forward`]; `Some(false)` for any other position above 0
    /// and within the body when `inexact` is set; otherwise `None`.
    #[must_use]
    pub fn admits(self, prompt_len: usize, position: usize, cold: bool) -> Option<bool> {
        if cold && self.ends_forward(prompt_len, position) {
            return Some(true);
        }
        (self.inexact && position > 0 && position <= prompt_len.saturating_sub(1)).then_some(false)
    }
}

/// One stored turn, as the index sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryInfo {
    /// The prompt's ids, then the generated ones.
    pub tokens: Vec<i64>,
    /// How many of `tokens` were the prompt.
    pub prompt_len: usize,
    /// Positions with a stored checkpoint, in any order.
    pub checkpoints: Vec<usize>,
    /// The positions among `checkpoints` whose state is not a cold prefill's (a
    /// turn's end, or one taken after an inexact restore): only an inexact
    /// restore resumes from them.
    pub inexact: Vec<usize>,
    /// What a restore must match.
    pub identity: Identity,
    /// The session the turn ran in, if it had one.
    pub session_id: Option<String>,
    /// The bytes the entry's state holds.
    pub bytes: u64,
}

/// An entry's id: from 1 upward, never reused by one [`Index`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryId(pub u64);

/// What a lookup found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Resume entry `id` at `position`; the prompt matches its first
    /// `matched` tokens.
    Hit {
        /// The entry.
        id: EntryId,
        /// The checkpoint to restore.
        position: usize,
        /// The prompt's common prefix with the entry's tokens.
        matched: usize,
        /// Whether the restored lane gives a cold run's tokens bit for bit.
        exact: bool,
    },
    /// No restore, and why.
    Miss(MissReason),
}

/// An entry a budget or the idle time removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Evicted {
    /// The entry.
    pub id: EntryId,
    /// `session_entry_retention`, `evicted` or `idle_ttl_expired`.
    pub reason: &'static str,
}

/// The index's budgets.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexConfig {
    /// Entries held at most.
    pub max_entries: usize,
    /// Bytes held at most.
    pub max_bytes: u64,
    /// Bytes one session's entries hold at most.
    pub per_session_max_bytes: u64,
    /// Entries one session holds at most.
    pub per_session_max_entries: usize,
    /// How long an unused entry stays; `None` keeps it.
    pub idle_ttl: Option<Duration>,
    /// An entry used this recently is evicted after every idler one.
    pub active_pin: Duration,
}

impl IndexConfig {
    /// The Python server's budgets for `ram_bytes` of memory with
    /// `weight_bytes` of weights loaded, then each `MTPLX_SESSION_BANK_*`
    /// variable `var` gives that parses.
    #[must_use]
    pub fn from_vars(
        ram_bytes: u64,
        weight_bytes: u64,
        var: impl Fn(&str) -> Option<String>,
    ) -> Self {
        let large = ram_bytes >= 96 * GIB;
        let count = |name: &str| {
            var(name)
                .and_then(|text| text.trim().parse::<usize>().ok())
                .filter(|&value| value >= 1)
        };
        let seconds = |name: &str| var(name).and_then(|text| text.trim().parse::<u64>().ok());
        let bytes = |name: &str| var(name).and_then(|text| Self::parse_bytes(&text));

        let max_entries =
            count("MTPLX_SESSION_BANK_MAX_ENTRIES").unwrap_or(if large { 48 } else { 24 });
        let max_bytes =
            bytes("MTPLX_SESSION_BANK_MAX_BYTES").unwrap_or(if ram_bytes > weight_bytes {
                ((ram_bytes - weight_bytes) / 2).clamp(GIB, 48 * GIB)
            } else {
                24 * GIB
            });
        let per_session_cap = if large { 24 * GIB } else { 8 * GIB };
        let per_session_max_bytes = bytes("MTPLX_SESSION_BANK_PER_SESSION_BYTES")
            .unwrap_or_else(|| GIB.max(two_thirds(max_bytes)).min(per_session_cap));
        let per_session_max_entries =
            count("MTPLX_SESSION_BANK_PER_SESSION_MAX_ENTRIES").unwrap_or(3);
        let idle_ttl = match seconds("MTPLX_SESSION_BANK_IDLE_TTL_S") {
            Some(0) => None,
            Some(secs) => Some(Duration::from_secs(secs)),
            None => Some(Duration::from_secs(3600)),
        };
        let active_pin =
            seconds("MTPLX_SESSION_BANK_ACTIVE_PIN_TTL_S").map_or(ACTIVE_PIN, Duration::from_secs);
        Self {
            max_entries,
            max_bytes,
            per_session_max_bytes,
            per_session_max_entries,
            idle_ttl,
            active_pin,
        }
    }

    /// [`IndexConfig::from_vars`] reading the process environment.
    #[must_use]
    pub fn from_env(ram_bytes: u64, weight_bytes: u64) -> Self {
        Self::from_vars(ram_bytes, weight_bytes, |name| std::env::var(name).ok())
    }

    /// A size such as `123`, `8G` or `512MiB`: a decimal integer with an
    /// optional binary unit (`K`, `KB`, `KIB`, … `TIB`, any case). `None`
    /// when it does not parse or overflows.
    #[must_use]
    pub fn parse_bytes(text: &str) -> Option<u64> {
        let text = text.trim();
        let split = text
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(text.len());
        let (digits, unit) = text.split_at(split);
        let value: u64 = digits.parse().ok()?;
        let shift = match unit.to_ascii_uppercase().as_str() {
            "" => 0,
            "K" | "KB" | "KIB" => 10,
            "M" | "MB" | "MIB" => 20,
            "G" | "GB" | "GIB" => 30,
            "T" | "TB" | "TIB" => 40,
            _ => return None,
        };
        value.checked_mul(1u64 << shift)
    }
}

/// `value * 2 / 3` without overflow.
fn two_thirds(value: u64) -> u64 {
    value / 3 * 2 + value % 3 * 2 / 3
}

struct Stored {
    info: EntryInfo,
    created: Instant,
    last_access: Instant,
}

struct Record {
    tokens: Vec<i64>,
    prompt_len: usize,
}

fn continued(matched: usize, prompt_len: usize) -> bool {
    matched + CONTINUE_GAP >= prompt_len
}

/// The session bank's RAM index.
pub struct Index {
    config: IndexConfig,
    entries: BTreeMap<EntryId, Stored>,
    next_id: u64,
    evicted: VecDeque<Record>,
}

impl Index {
    /// An empty index with `config`'s budgets.
    #[must_use]
    pub fn new(config: IndexConfig) -> Self {
        Self {
            config,
            entries: BTreeMap::new(),
            next_id: 1,
            evicted: VecDeque::new(),
        }
    }

    /// The budgets.
    #[must_use]
    pub fn config(&self) -> &IndexConfig {
        &self.config
    }

    /// Entries held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether no entry is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The bytes the entries hold.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.entries.values().map(|stored| stored.info.bytes).sum()
    }

    /// Entry `id`, if held.
    #[must_use]
    pub fn get(&self, id: EntryId) -> Option<&EntryInfo> {
        self.entries.get(&id).map(|stored| &stored.info)
    }

    /// The ids held, ascending.
    #[must_use]
    pub fn ids(&self) -> Vec<EntryId> {
        self.entries.keys().copied().collect()
    }

    /// When entry `id` was stored and when a lookup last used it, if held.
    #[must_use]
    pub fn times(&self, id: EntryId) -> Option<(Instant, Instant)> {
        self.entries
            .get(&id)
            .map(|stored| (stored.created, stored.last_access))
    }

    /// Where `prompt` can resume, for a request with `identity`: the largest
    /// checkpoint of a matching entry within the common prefix that
    /// [`Grid::admits`] (an exact one wins a tie); else the Python server's
    /// reason.
    pub fn lookup(
        &mut self,
        prompt: &[i64],
        identity: &Identity,
        grid: Grid,
        now: Instant,
    ) -> Decision {
        let mut best: Option<(usize, bool, usize, Instant, EntryId)> = None;
        for (&id, stored) in &self.entries {
            if stored.info.identity != *identity {
                continue;
            }
            let matched = common_prefix(prompt, &stored.info.tokens);
            let usable = stored
                .info
                .checkpoints
                .iter()
                .copied()
                .filter(|&c| c <= matched)
                .filter_map(|c| {
                    let cold = !stored.info.inexact.contains(&c);
                    grid.admits(prompt.len(), c, cold).map(|exact| (c, exact))
                })
                .max();
            if let Some((position, exact)) = usable {
                let key = (position, exact, matched, stored.last_access, id);
                if best.is_none_or(|current| key > current) {
                    best = Some(key);
                }
            }
        }
        if let Some((position, exact, matched, _, id)) = best {
            if let Some(stored) = self.entries.get_mut(&id) {
                stored.last_access = now;
            }
            self.evicted.retain(|record| {
                !continued(common_prefix(prompt, &record.tokens), record.prompt_len)
            });
            return Decision::Hit {
                id,
                position,
                matched,
                exact,
            };
        }
        let nearest = self
            .entries
            .iter()
            .map(|(&id, stored)| (common_prefix(prompt, &stored.info.tokens), id, stored))
            .filter(|(matched, _, stored)| continued(*matched, stored.info.prompt_len))
            .max_by_key(|(matched, id, _)| (*matched, *id));
        if let Some((_, _, stored)) = nearest {
            return Decision::Miss(
                identity_mismatch(&stored.info.identity, identity)
                    .unwrap_or(MissReason::NoSnapshotCoverage),
            );
        }
        if self
            .evicted
            .iter()
            .any(|record| continued(common_prefix(prompt, &record.tokens), record.prompt_len))
        {
            return Decision::Miss(MissReason::Evicted);
        }
        Decision::Miss(if self.entries.is_empty() {
            MissReason::NewSession
        } else {
            MissReason::PrefixDivergence
        })
    }

    /// Store `info`, then apply the per-session and global budgets.
    ///
    /// # Errors
    ///
    /// [`MissReason::OversizedSnapshotSkipped`] (and the index unchanged)
    /// when the entry alone exceeds the bank's bytes, or its session's.
    pub fn insert(
        &mut self,
        info: EntryInfo,
        now: Instant,
    ) -> Result<(EntryId, Vec<Evicted>), MissReason> {
        if info.bytes > self.config.max_bytes
            || (info.session_id.is_some() && info.bytes > self.config.per_session_max_bytes)
        {
            return Err(MissReason::OversizedSnapshotSkipped);
        }
        let id = EntryId(self.next_id);
        self.next_id += 1;
        let session = info.session_id.clone();
        self.entries.insert(
            id,
            Stored {
                info,
                created: now,
                last_access: now,
            },
        );
        let mut removed = Vec::new();
        if let Some(session) = session {
            loop {
                let mine: Vec<(EntryId, &Stored)> = self
                    .entries
                    .iter()
                    .filter(|(_, stored)| stored.info.session_id.as_deref() == Some(&session))
                    .map(|(&key, stored)| (key, stored))
                    .collect();
                let bytes: u64 = mine.iter().map(|(_, stored)| stored.info.bytes).sum();
                if mine.len() <= self.config.per_session_max_entries
                    && bytes <= self.config.per_session_max_bytes
                {
                    break;
                }
                let Some(victim) = mine
                    .iter()
                    .filter(|(key, _)| *key != id)
                    .min_by_key(|(key, stored)| (stored.created, *key))
                    .map(|(key, _)| *key)
                else {
                    break;
                };
                self.evict(victim, "session_entry_retention", &mut removed);
            }
        }
        while self.len() > self.config.max_entries || self.bytes() > self.config.max_bytes {
            let pin = self.config.active_pin;
            let Some(victim) = self
                .entries
                .iter()
                .filter(|(key, _)| **key != id)
                .min_by_key(|(key, stored)| {
                    let pinned = now.saturating_duration_since(stored.last_access) <= pin;
                    (
                        pinned,
                        stored.last_access,
                        std::cmp::Reverse(stored.info.bytes),
                        stored.created,
                        **key,
                    )
                })
                .map(|(key, _)| *key)
            else {
                break;
            };
            self.evict(victim, "evicted", &mut removed);
        }
        Ok((id, removed))
    }

    /// Remove entry `id` without recording an eviction.
    pub fn remove(&mut self, id: EntryId) -> Option<EntryInfo> {
        self.entries.remove(&id).map(|stored| stored.info)
    }

    /// Remove every entry unused for longer than the idle time, in id order.
    pub fn expire(&mut self, now: Instant) -> Vec<Evicted> {
        let Some(ttl) = self.config.idle_ttl else {
            return Vec::new();
        };
        let stale: Vec<EntryId> = self
            .entries
            .iter()
            .filter(|(_, stored)| now.saturating_duration_since(stored.last_access) > ttl)
            .map(|(&id, _)| id)
            .collect();
        let mut removed = Vec::new();
        for id in stale {
            self.evict(id, "idle_ttl_expired", &mut removed);
        }
        removed
    }

    fn evict(&mut self, id: EntryId, reason: &'static str, removed: &mut Vec<Evicted>) {
        if let Some(stored) = self.entries.remove(&id) {
            if self.evicted.len() == EVICTED_RING {
                self.evicted.pop_front();
            }
            self.evicted.push_back(Record {
                tokens: stored.info.tokens,
                prompt_len: stored.info.prompt_len,
            });
            removed.push(Evicted { id, reason });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(pairs: &[(&str, &str)]) -> Identity {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    fn base() -> Identity {
        identity(&[("model", "m"), ("template", "t"), ("schema", "s")])
    }

    fn entry(tokens: Vec<i64>, prompt_len: usize, checkpoints: &[usize]) -> EntryInfo {
        EntryInfo {
            tokens,
            prompt_len,
            checkpoints: checkpoints.to_vec(),
            inexact: Vec::new(),
            identity: base(),
            session_id: None,
            bytes: 10,
        }
    }

    fn config() -> IndexConfig {
        IndexConfig {
            max_entries: 8,
            max_bytes: 1000,
            per_session_max_bytes: 1000,
            per_session_max_entries: 3,
            idle_ttl: Some(Duration::from_secs(3600)),
            active_pin: ACTIVE_PIN,
        }
    }

    fn ids(range: std::ops::RangeInclusive<i64>) -> Vec<i64> {
        range.collect()
    }

    const GRID: Grid = Grid {
        chunk: 4,
        inexact: false,
    };

    #[test]
    fn times_report_the_store_and_the_last_hit() {
        let mut index = Index::new(config());
        let stored = Instant::now();
        let (id, _) = index
            .insert(entry(ids(1..=12), 8, &[8]), stored)
            .expect("insert");
        assert_eq!(index.times(id), Some((stored, stored)));
        let hit = stored + Duration::from_secs(5);
        assert!(matches!(
            index.lookup(&ids(1..=12), &base(), GRID, hit),
            Decision::Hit { .. }
        ));
        assert_eq!(index.times(id), Some((stored, hit)));
        assert_eq!(index.times(EntryId(id.0 + 1)), None);
    }

    #[test]
    fn ends_forward_takes_chunk_multiples_and_the_body() {
        let grid = Grid {
            chunk: 4,
            inexact: false,
        };
        let cases = [
            (0, false),
            (4, true),
            (8, true),
            (10, true),
            (9, false),
            (11, false),
            (12, false),
        ];
        for (position, expected) in cases {
            assert_eq!(grid.ends_forward(11, position), expected, "{position}");
        }
        let body_only = Grid {
            chunk: 0,
            inexact: false,
        };
        assert!(body_only.ends_forward(11, 10));
        assert!(!body_only.ends_forward(11, 4));
    }

    #[test]
    fn admits_cold_grid_positions_exactly_and_others_only_when_inexact() {
        let exact = Grid {
            chunk: 4,
            inexact: false,
        };
        assert_eq!(exact.admits(11, 4, true), Some(true));
        assert_eq!(exact.admits(11, 10, true), Some(true));
        assert_eq!(exact.admits(11, 9, true), None);
        assert_eq!(exact.admits(11, 4, false), None);
        assert_eq!(exact.admits(11, 0, true), None);
        assert_eq!(exact.admits(11, 11, true), None);
        let inexact = Grid {
            chunk: 4,
            inexact: true,
        };
        assert_eq!(inexact.admits(11, 4, true), Some(true));
        assert_eq!(inexact.admits(11, 9, true), Some(false));
        assert_eq!(inexact.admits(11, 4, false), Some(false));
        assert_eq!(inexact.admits(11, 10, false), Some(false));
        assert_eq!(inexact.admits(11, 0, true), None);
        assert_eq!(inexact.admits(11, 11, false), None);
    }

    #[test]
    fn an_inexact_grid_resumes_at_the_last_turns_body() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let (id, _) = index
            .insert(entry(ids(1..=10), 7, &[4, 6]), now)
            .expect("insert");
        let mut prompt = ids(1..=10);
        prompt.extend([50, 51]);
        assert_eq!(
            index.lookup(&prompt, &base(), GRID, now),
            Decision::Hit {
                id,
                position: 4,
                matched: 10,
                exact: true
            }
        );
        let inexact = Grid {
            chunk: 4,
            inexact: true,
        };
        assert_eq!(
            index.lookup(&prompt, &base(), inexact, now),
            Decision::Hit {
                id,
                position: 6,
                matched: 10,
                exact: false
            }
        );
    }

    #[test]
    fn only_an_inexact_grid_uses_inexact_checkpoints() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let mut info = entry(ids(1..=10), 7, &[4, 8, 9]);
        info.inexact = vec![8, 9];
        let (id, _) = index.insert(info, now).expect("insert");
        let prompt = ids(1..=12);
        assert_eq!(
            index.lookup(&prompt, &base(), GRID, now),
            Decision::Hit {
                id,
                position: 4,
                matched: 10,
                exact: true
            }
        );
        let inexact = Grid {
            chunk: 4,
            inexact: true,
        };
        assert_eq!(
            index.lookup(&prompt, &base(), inexact, now),
            Decision::Hit {
                id,
                position: 9,
                matched: 10,
                exact: false
            }
        );
    }

    #[test]
    fn an_empty_index_reports_a_new_session() {
        let mut index = Index::new(config());
        assert_eq!(
            index.lookup(&ids(1..=9), &base(), GRID, Instant::now()),
            Decision::Miss(MissReason::NewSession)
        );
    }

    #[test]
    fn the_largest_usable_checkpoint_wins() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let (short, _) = index
            .insert(entry(ids(1..=6), 6, &[4]), now)
            .expect("insert");
        let (long, _) = index
            .insert(entry(ids(1..=10), 10, &[4, 8]), now)
            .expect("insert");
        assert_ne!(short, long);
        let prompt = ids(1..=12);
        assert_eq!(
            index.lookup(&prompt, &base(), GRID, now),
            Decision::Hit {
                id: long,
                position: 8,
                matched: 10,
                exact: true
            }
        );
    }

    #[test]
    fn checkpoints_past_the_match_or_off_the_grid_are_not_used() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let mut tokens = ids(1..=6);
        tokens.extend([70, 71, 72, 73, 74, 75]);
        let (id, _) = index
            .insert(entry(tokens, 12, &[4, 5, 8]), now)
            .expect("insert");
        // The prompt shares 6 tokens: 8 is past the match, 5 is neither a
        // chunk multiple nor the new prompt's body (11).
        let prompt = ids(1..=12);
        assert_eq!(
            index.lookup(&prompt, &base(), GRID, now),
            Decision::Hit {
                id,
                position: 4,
                matched: 6,
                exact: true
            }
        );
    }

    #[test]
    fn a_prompt_asked_again_resumes_at_its_body() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let mut tokens = ids(1..=9);
        tokens.extend([50, 51]);
        let (id, _) = index.insert(entry(tokens, 9, &[8]), now).expect("insert");
        assert_eq!(
            index.lookup(&ids(1..=9), &base(), GRID, now),
            Decision::Hit {
                id,
                position: 8,
                matched: 9,
                exact: true
            }
        );
    }

    #[test]
    fn a_continued_entry_of_another_identity_names_the_difference() {
        let now = Instant::now();
        let mut index = Index::new(config());
        let mut policy = entry(ids(1..=10), 10, &[8]);
        policy.identity.insert("policy".into(), "other".into());
        index.insert(policy, now).expect("insert");
        assert_eq!(
            index.lookup(&ids(1..=12), &base(), GRID, now),
            Decision::Miss(MissReason::PolicyMismatch)
        );

        let mut index = Index::new(config());
        let mut both = entry(ids(1..=10), 10, &[8]);
        both.identity.insert("policy".into(), "other".into());
        both.identity.insert("model".into(), "other".into());
        index.insert(both, now).expect("insert");
        assert_eq!(
            index.lookup(&ids(1..=12), &base(), GRID, now),
            Decision::Miss(MissReason::ModelMismatch)
        );
    }

    #[test]
    fn a_continued_entry_without_a_usable_checkpoint_has_no_coverage() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let mut tokens = ids(1..=9);
        tokens.extend([60, 61, 62]);
        index.insert(entry(tokens, 12, &[12]), now).expect("insert");
        // The prompt continues the entry's first 9 tokens (9 + 8 >= 12), but
        // its only checkpoint is past the match.
        let mut prompt = ids(1..=9);
        prompt.extend([90, 91]);
        assert_eq!(
            index.lookup(&prompt, &base(), GRID, now),
            Decision::Miss(MissReason::NoSnapshotCoverage)
        );
    }

    #[test]
    fn an_unrelated_prompt_diverges() {
        let mut index = Index::new(config());
        let now = Instant::now();
        index
            .insert(entry(ids(1..=40), 40, &[8]), now)
            .expect("insert");
        assert_eq!(
            index.lookup(&ids(100..=120), &base(), GRID, now),
            Decision::Miss(MissReason::PrefixDivergence)
        );
    }

    #[test]
    fn a_prompt_continuing_an_evicted_entry_reports_eviction() {
        let mut index = Index::new(IndexConfig {
            max_entries: 1,
            ..config()
        });
        let now = Instant::now();
        index
            .insert(entry(ids(1..=10), 10, &[8]), now)
            .expect("insert");
        let (_, evicted) = index
            .insert(
                entry(ids(200..=230), 31, &[8]),
                now + Duration::from_secs(1),
            )
            .expect("insert");
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].reason, "evicted");
        assert_eq!(
            index.lookup(&ids(1..=12), &base(), GRID, now + Duration::from_secs(2)),
            Decision::Miss(MissReason::Evicted)
        );
    }

    #[test]
    fn a_session_keeps_its_newest_entries() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let mut first = None;
        let mut evicted = Vec::new();
        for turn in 0..4u64 {
            let mut info = entry(ids(1..=10), 10, &[8]);
            info.tokens.push(i64::try_from(turn).expect("turn"));
            info.session_id = Some("s".into());
            let (id, removed) = index
                .insert(info, now + Duration::from_secs(turn))
                .expect("insert");
            first.get_or_insert(id);
            evicted.extend(removed);
        }
        assert_eq!(
            evicted,
            vec![Evicted {
                id: first.expect("first"),
                reason: "session_entry_retention"
            }]
        );
        assert_eq!(index.len(), 3);
    }

    #[test]
    fn the_global_budget_evicts_idle_entries_first() {
        let mut index = Index::new(IndexConfig {
            max_entries: 2,
            ..config()
        });
        let start = Instant::now();
        let (old, _) = index
            .insert(entry(ids(1..=10), 10, &[8]), start)
            .expect("insert");
        let later = start + Duration::from_secs(700);
        let (recent, _) = index
            .insert(entry(ids(20..=30), 11, &[8]), later)
            .expect("insert");
        // A lookup touches `old` after `recent` was stored, so `recent` is
        // now the least recently used, though created later.
        let touched = later + Duration::from_secs(1);
        assert!(matches!(
            index.lookup(&ids(1..=12), &base(), GRID, touched),
            Decision::Hit { id, .. } if id == old
        ));
        let (_, evicted) = index
            .insert(entry(ids(40..=50), 11, &[8]), touched)
            .expect("insert");
        assert_eq!(
            evicted,
            vec![Evicted {
                id: recent,
                reason: "evicted"
            }]
        );

        // An entry idle past the pin goes before one that is not.
        let mut index = Index::new(IndexConfig {
            max_entries: 2,
            ..config()
        });
        let (idle, _) = index
            .insert(entry(ids(1..=10), 10, &[8]), start)
            .expect("insert");
        let (_fresh, _) = index
            .insert(
                entry(ids(20..=30), 11, &[8]),
                start + Duration::from_secs(900),
            )
            .expect("insert");
        let (_, evicted) = index
            .insert(
                entry(ids(40..=50), 11, &[8]),
                start + Duration::from_secs(901),
            )
            .expect("insert");
        assert_eq!(
            evicted,
            vec![Evicted {
                id: idle,
                reason: "evicted"
            }]
        );
    }

    #[test]
    fn an_oversized_entry_is_refused() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let mut big = entry(ids(1..=10), 10, &[8]);
        big.bytes = 1001;
        assert_eq!(
            index.insert(big, now),
            Err(MissReason::OversizedSnapshotSkipped)
        );
        assert!(index.is_empty());
        let mut session = entry(ids(1..=10), 10, &[8]);
        session.session_id = Some("s".into());
        session.bytes = 900;
        let mut index = Index::new(IndexConfig {
            per_session_max_bytes: 800,
            ..config()
        });
        assert_eq!(
            index.insert(session, now),
            Err(MissReason::OversizedSnapshotSkipped)
        );
        assert_eq!(index.bytes(), 0);
    }

    #[test]
    fn expire_removes_only_idle_entries() {
        let mut index = Index::new(config());
        let start = Instant::now();
        let (stale, _) = index
            .insert(entry(ids(1..=10), 10, &[8]), start)
            .expect("insert");
        let (fresh, _) = index
            .insert(
                entry(ids(20..=30), 11, &[8]),
                start + Duration::from_secs(3000),
            )
            .expect("insert");
        let removed = index.expire(start + Duration::from_secs(3700));
        assert_eq!(
            removed,
            vec![Evicted {
                id: stale,
                reason: "idle_ttl_expired"
            }]
        );
        assert_eq!(index.ids(), vec![fresh]);

        let mut keep = Index::new(IndexConfig {
            idle_ttl: None,
            ..config()
        });
        keep.insert(entry(ids(1..=10), 10, &[8]), start)
            .expect("insert");
        assert!(
            keep.expire(start + Duration::from_secs(1_000_000))
                .is_empty()
        );
        assert_eq!(keep.len(), 1);
    }

    #[test]
    fn budgets_follow_memory_and_variables() {
        let none = |_: &str| None;
        let config = IndexConfig::from_vars(128 * GIB, 49 * GIB, none);
        assert_eq!(config.max_entries, 48);
        assert_eq!(config.max_bytes, 42_412_802_048);
        let expected = GIB.max(42_412_802_048 * 2 / 3).min(24 * GIB);
        assert_eq!(config.per_session_max_bytes, expected);
        assert_eq!(config.per_session_max_entries, 3);
        assert_eq!(config.idle_ttl, Some(Duration::from_secs(3600)));
        assert_eq!(config.active_pin, ACTIVE_PIN);

        let small = IndexConfig::from_vars(64 * GIB, 0, none);
        assert_eq!(small.max_entries, 24);
        assert_eq!(small.per_session_max_bytes, 8 * GIB);

        let vars = |name: &str| match name {
            "MTPLX_SESSION_BANK_MAX_BYTES" => Some("8G".to_owned()),
            "MTPLX_SESSION_BANK_IDLE_TTL_S" => Some("0".to_owned()),
            "MTPLX_SESSION_BANK_MAX_ENTRIES" => Some("lots".to_owned()),
            _ => None,
        };
        let set = IndexConfig::from_vars(128 * GIB, 49 * GIB, vars);
        assert_eq!(set.max_bytes, 8 * GIB);
        assert_eq!(set.idle_ttl, None);
        assert_eq!(set.max_entries, 48);
        assert_eq!(
            set.per_session_max_bytes,
            (8 * GIB * 2 / 3).clamp(GIB, 24 * GIB)
        );
    }

    #[test]
    fn parse_bytes_reads_binary_units() {
        assert_eq!(IndexConfig::parse_bytes("123"), Some(123));
        assert_eq!(IndexConfig::parse_bytes("8G"), Some(8_589_934_592));
        assert_eq!(IndexConfig::parse_bytes("512MiB"), Some(536_870_912));
        assert_eq!(IndexConfig::parse_bytes(" 2kb "), Some(2048));
        assert_eq!(IndexConfig::parse_bytes("x"), None);
        assert_eq!(IndexConfig::parse_bytes(""), None);
        assert_eq!(IndexConfig::parse_bytes("8 G"), None);
        assert_eq!(IndexConfig::parse_bytes("99999999999T"), None);
    }
}
