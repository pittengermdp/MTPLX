//! The RAM index: entries, lookups by token prefix, budgets and evictions.
//!
//! An entry is one finished turn: its prompt and generated ids, the
//! positions where the engine kept a checkpoint, the identity a restore must
//! match (model, chat template, schema, policy), and its size. A lookup finds
//! the furthest checkpoint a new prompt can resume from; the engine only
//! accepts positions where the new prompt's own cold prefill ends a forward
//! ([`Grid`]), since only there is a restored state bit-identical to a cold
//! one.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::time::{Duration, Instant};

use crate::spans::{PrefillWidth, RanPlan, ends_agree_through, ran_at, ran_spans, spans};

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

/// Where a restore may resume: exactly where the restoring request's own cold
/// prefill ends a forward (the spans [`Grid::target`] gives for the prompt's
/// body) and the checkpoint's own plan ended the same forwards up to it, and,
/// when `inexact` is set, anywhere within the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grid {
    /// The rows the restoring request's cold prefill runs per forward.
    pub width: PrefillWidth,
    /// Also restore where no cold prefill ends a forward, or from a checkpoint
    /// whose state no cold prefill gives: an inexact restore.
    pub inexact: bool,
}

impl Grid {
    /// The restoring request's cold prefill over the `prompt_len`-token
    /// prompt's body: where its forwards end and how far the body reaches,
    /// computed once for a lookup ([`Target`]).
    #[must_use]
    pub fn target(self, prompt_len: usize) -> Target {
        let body = prompt_len.saturating_sub(1);
        Target {
            spans: spans(body, self.width),
            body,
            inexact: self.inexact,
        }
    }

    /// Whether a cold prefill of a `prompt_len`-token prompt ends a forward at
    /// `position`: a cold span of its body ends there.
    #[must_use]
    pub fn ends_forward(self, prompt_len: usize, position: usize) -> bool {
        self.target(prompt_len).ends_forward(position)
    }

    /// Whether a restore at `position` of a checkpoint whose state is a cold
    /// prefill's (`cold`) and that ran `ran` is allowed for a `prompt_len`-token
    /// prompt, and whether it is exact; see [`Target::admits`].
    #[must_use]
    pub fn admits(
        self,
        prompt_len: usize,
        position: usize,
        cold: bool,
        ran: RanPlan,
    ) -> Option<bool> {
        self.target(prompt_len).admits(position, cold, ran)
    }
}

/// The restoring request's cold prefill over one prompt's body: the forwards
/// it ends and how far the body reaches, computed once per lookup
/// ([`Grid::target`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Target {
    /// The cold prefill's spans over the body, contiguous from 0.
    spans: Vec<(usize, usize)>,
    /// The body: the prompt's length minus its last token.
    body: usize,
    /// Whether inexact restores are allowed, as the [`Grid`] asked for them.
    inexact: bool,
}

impl Target {
    /// Whether the restoring request's cold prefill ends a forward at
    /// `position`: some cold span ends there.
    #[must_use]
    pub fn ends_forward(&self, position: usize) -> bool {
        position > 0 && self.spans.iter().any(|(_, end)| *end == position)
    }

    /// Whether a restore at `position` of a checkpoint whose state is a cold
    /// prefill's (`cold`) and that ran `ran` is allowed, and whether it is
    /// exact: `Some(true)` when `cold`, [`Target::ends_forward`] and
    /// [`ends_agree_through`] says the checkpoint's own plan ([`ran_spans`] of
    /// `ran`) ended the same forwards through `position`; `Some(false)` for
    /// any other position above 0 and within the body when `inexact` is set;
    /// otherwise `None`.
    #[must_use]
    pub fn admits(&self, position: usize, cold: bool, ran: RanPlan) -> Option<bool> {
        if cold
            && self.ends_forward(position)
            && ends_agree_through(&ran_spans(position, ran), &self.spans, position)
        {
            return Some(true);
        }
        (self.inexact && position > 0 && position <= self.body).then_some(false)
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
    /// The plan each checkpoint's prefill ran, for the checkpoints whose plan
    /// is not [`RanPlan::default`].
    pub plans: Vec<(usize, RanPlan)>,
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
    /// `session_entry_retention`, `evicted`, `idle_ttl_expired`, or a
    /// memory-pressure reason (`memory_pressure_warning`,
    /// `memory_pressure_critical`, `allocation_failure`,
    /// `resource_count_failure`, `dynamic_ceiling`).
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
    /// Whether the byte budget was auto-sized from the machine or memory
    /// plan (no explicit `MTPLX_SESSION_BANK_MAX_BYTES`). Python installs the
    /// live dynamic ceiling only on such a bank.
    pub auto_active: bool,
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
        Self::from_vars_with_plan(ram_bytes, weight_bytes, None, var)
    }

    /// [`IndexConfig::from_vars`], with the per-session play ceiling a
    /// memory plan gives (`per_session_play_ceiling_bytes`). With an auto
    /// bank budget the plan's ceiling caps the default cap, as Python's
    /// auto-active bank does; an explicit per-session byte value is clamped
    /// to the bank budget in that case.
    #[must_use]
    pub fn from_vars_with_plan(
        ram_bytes: u64,
        weight_bytes: u64,
        per_session_plan_ceiling: Option<u64>,
        var: impl Fn(&str) -> Option<String>,
    ) -> Self {
        Self::from_vars_with_memory_plan(
            ram_bytes,
            weight_bytes,
            None,
            per_session_plan_ceiling,
            var,
        )
    }

    /// [`IndexConfig::from_vars`], with the full memory plan's automatic
    /// bank budget and per-session play ceiling. Without an explicit
    /// `MTPLX_SESSION_BANK_MAX_BYTES`, the plan's idle bank budget wins over
    /// the legacy half-surplus formula, as in Python's auto-active bank.
    #[must_use]
    pub fn from_vars_with_memory_plan(
        ram_bytes: u64,
        weight_bytes: u64,
        bank_idle_max_bytes: Option<u64>,
        per_session_plan_ceiling: Option<u64>,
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
        let explicit_max_bytes = bytes("MTPLX_SESSION_BANK_MAX_BYTES");
        let max_bytes = explicit_max_bytes.unwrap_or_else(|| {
            bank_idle_max_bytes.unwrap_or(if ram_bytes > weight_bytes {
                ((ram_bytes - weight_bytes) / 2).clamp(GIB, 48 * GIB)
            } else {
                24 * GIB
            })
        });
        let auto_active = explicit_max_bytes.is_none()
            && (bank_idle_max_bytes.is_some() || per_session_plan_ceiling.is_some());
        let per_session_cap = if large { 24 * GIB } else { 8 * GIB };
        let per_session_max_bytes = match bytes("MTPLX_SESSION_BANK_PER_SESSION_BYTES") {
            Some(bytes) if auto_active => bytes.min(max_bytes),
            Some(bytes) => bytes,
            None => match per_session_plan_ceiling.filter(|_| auto_active) {
                Some(ceiling) => GIB.max(two_thirds(max_bytes)).min(ceiling),
                None => GIB.max(two_thirds(max_bytes)).min(per_session_cap),
            },
        };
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
            auto_active,
        }
    }

    /// [`IndexConfig::from_vars`] reading the process environment.
    #[must_use]
    pub fn from_env(ram_bytes: u64, weight_bytes: u64) -> Self {
        Self::from_vars(ram_bytes, weight_bytes, |name| std::env::var(name).ok())
    }

    /// [`IndexConfig::from_env`], with the memory plan's per-session ceiling.
    #[must_use]
    pub fn from_env_with_plan(
        ram_bytes: u64,
        weight_bytes: u64,
        per_session_plan_ceiling: Option<u64>,
    ) -> Self {
        Self::from_vars_with_plan(ram_bytes, weight_bytes, per_session_plan_ceiling, |name| {
            std::env::var(name).ok()
        })
    }

    /// [`IndexConfig::from_env`], with the full memory plan's bank budget and
    /// per-session play ceiling.
    #[must_use]
    pub fn from_env_with_memory_plan(
        ram_bytes: u64,
        weight_bytes: u64,
        bank_idle_max_bytes: Option<u64>,
        per_session_plan_ceiling: Option<u64>,
    ) -> Self {
        Self::from_vars_with_memory_plan(
            ram_bytes,
            weight_bytes,
            bank_idle_max_bytes,
            per_session_plan_ceiling,
            |name| std::env::var(name).ok(),
        )
    }

    /// Python's `per_session_play_ceiling_bytes`: the largest snapshot a
    /// restore can materialize beside its banked copy, half of what the
    /// engine budget leaves after the model weights and the runtime
    /// transients. `None` when the plan has no usable or weight figure.
    #[must_use]
    pub fn per_session_play_ceiling_bytes(
        usable_bytes: u64,
        weights_bytes: u64,
        transients_bytes: u64,
    ) -> Option<u64> {
        if usable_bytes == 0 || weights_bytes == 0 {
            return None;
        }
        let play = usable_bytes
            .saturating_sub(weights_bytes)
            .saturating_sub(transients_bytes);
        Some((play / 2).max(GIB))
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
    /// When each session last restored or put: Python's `_session_last_active`.
    session_last_active: HashMap<String, Instant>,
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
            session_last_active: HashMap::new(),
            next_id: 1,
            evicted: VecDeque::new(),
        }
    }

    /// Re-stamp the activity pin of in-flight sessions, Python's
    /// `touch_sessions`. A session touched within `active_pin` is preferred
    /// over idle sessions when the bank has to evict across sessions. The
    /// map stays bounded like Python's (pruned beyond 512 entries when a
    /// touch arrives).
    pub fn touch_sessions<'a>(
        &mut self,
        sessions: impl IntoIterator<Item = &'a str>,
        now: Instant,
    ) {
        if self.config.active_pin.is_zero() {
            return;
        }
        for session in sessions {
            if session.is_empty() {
                continue;
            }
            self.session_last_active.insert(session.to_owned(), now);
        }
        if self.session_last_active.len() > 512 {
            let cutoff = now.checked_sub(self.config.active_pin);
            self.session_last_active
                .retain(|_, touched| cutoff.is_none_or(|cutoff| *touched >= cutoff));
        }
    }

    /// The sessions touched within the active-pin TTL.
    fn active_sessions(&self, now: Instant) -> BTreeSet<String> {
        if self.config.active_pin.is_zero() || self.session_last_active.is_empty() {
            return BTreeSet::new();
        }
        let cutoff = now.checked_sub(self.config.active_pin);
        self.session_last_active
            .iter()
            .filter(|(_, touched)| cutoff.is_none_or(|cutoff| **touched >= cutoff))
            .map(|(session, _)| session.clone())
            .collect()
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
        let target = grid.target(prompt.len());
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
                    target
                        .admits(c, cold, ran_at(&stored.info.plans, c))
                        .map(|exact| (c, exact))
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
        self.insert_limited(info, now, None)
    }

    /// [`Index::insert`] under a live effective byte budget, Python's
    /// `effective_max_bytes`: the global budget becomes `min(config.max_bytes,
    /// effective_max_bytes)`. The oversized check and the per-session budget
    /// stay on the static limits, so an entry that fits the static bank but
    /// not the live ceiling stays when it is the only one left, as Python's
    /// protected new entry does.
    pub fn insert_with_limit(
        &mut self,
        info: EntryInfo,
        now: Instant,
        effective_max_bytes: u64,
    ) -> Result<(EntryId, Vec<Evicted>), MissReason> {
        self.insert_limited(info, now, Some(effective_max_bytes))
    }

    fn insert_limited(
        &mut self,
        info: EntryInfo,
        now: Instant,
        effective_max_bytes: Option<u64>,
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
        if let Some(session) = session.as_deref() {
            self.touch_sessions([session], now);
        }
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
        let global_limit = effective_max_bytes.map_or(self.config.max_bytes, |limit| {
            limit.min(self.config.max_bytes).max(1)
        });
        let active = self.active_sessions(now);
        let pin = self.config.active_pin;
        while self.len() > self.config.max_entries || self.bytes() > global_limit {
            let Some(victim) = self
                .entries
                .iter()
                .filter(|(key, _)| **key != id)
                .min_by_key(|(key, stored)| {
                    let session_active = stored
                        .info
                        .session_id
                        .as_deref()
                        .is_some_and(|session| active.contains(session));
                    let pinned = now.saturating_duration_since(stored.last_access) <= pin;
                    (
                        session_active,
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

    /// Evict least-recently-used entries until the entries hold at most
    /// `target_bytes`, never taking an entry whose session is in
    /// `protect_sessions`. Returns the entries removed (in victim order) and
    /// how many entries were left because their session was protected; the
    /// index may stay above `target_bytes` when every remaining entry is
    /// protected.
    ///
    /// Victims go least recently accessed first, then larger bytes, then
    /// oldest created, then lowest id. Each removal is recorded with
    /// `reason`, so a prompt continuing an evicted entry still reports
    /// [`MissReason::Evicted`].
    pub fn trim_to_bytes(
        &mut self,
        target_bytes: u64,
        reason: &'static str,
        protect_sessions: &BTreeSet<String>,
    ) -> (Vec<Evicted>, usize) {
        let protected = self
            .entries
            .values()
            .filter(|stored| {
                stored
                    .info
                    .session_id
                    .as_deref()
                    .is_some_and(|session| protect_sessions.contains(session))
            })
            .count();
        let mut removed = Vec::new();
        while self.bytes() > target_bytes {
            let Some(victim) = self
                .entries
                .iter()
                .filter(|(_, stored)| {
                    !stored
                        .info
                        .session_id
                        .as_deref()
                        .is_some_and(|session| protect_sessions.contains(session))
                })
                .min_by_key(|(id, stored)| {
                    (
                        stored.last_access,
                        std::cmp::Reverse(stored.info.bytes),
                        stored.created,
                        **id,
                    )
                })
                .map(|(id, _)| *id)
            else {
                break;
            };
            let before = self.entries.len();
            self.evict(victim, reason, &mut removed);
            if self.entries.len() >= before {
                break;
            }
        }
        (removed, protected)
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
    use crate::spans::{Next, next_end};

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
            plans: Vec::new(),
            identity: base(),
            session_id: None,
            bytes: 10,
        }
    }

    fn session_entry(session: &str, tokens: Vec<i64>, bytes: u64) -> EntryInfo {
        let prompt_len = tokens.len();
        let mut info = entry(tokens, prompt_len, &[]);
        info.session_id = Some(session.to_owned());
        info.bytes = bytes;
        info
    }

    fn config() -> IndexConfig {
        IndexConfig {
            max_entries: 8,
            max_bytes: 1000,
            per_session_max_bytes: 1000,
            per_session_max_entries: 3,
            idle_ttl: Some(Duration::from_secs(3600)),
            active_pin: ACTIVE_PIN,
            auto_active: false,
        }
    }

    fn ids(range: std::ops::RangeInclusive<i64>) -> Vec<i64> {
        range.collect()
    }

    const FOUR: RanPlan = RanPlan {
        chunk: 4,
        merged: false,
    };

    const GRID: Grid = Grid {
        width: PrefillWidth {
            chunk: 4,
            pinned: true,
            coalesce: true,
        },
        inexact: false,
    };

    #[test]
    fn times_report_the_store_and_the_last_hit() {
        let mut index = Index::new(config());
        let stored = Instant::now();
        // The checkpoint was produced by this grid's own cold prefill, so the
        // entry records the plan that ran it: a planless checkpoint reads as
        // the plan every prefill ran before plans were recorded, which a
        // 4-row grid does not share past its first chunk.
        let mut info = entry(ids(1..=12), 8, &[8]);
        info.plans = vec![(8, FOUR)];
        let (id, _) = index.insert(info, stored).expect("insert");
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
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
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
        // A width is at least 1: a 1-row width ends a forward at every
        // position of the 11-token prompt's body.
        let unit = Grid {
            width: PrefillWidth {
                chunk: 1,
                pinned: true,
                coalesce: true,
            },
            inexact: false,
        };
        for position in 1..=10 {
            assert!(unit.ends_forward(11, position), "{position}");
        }
    }

    #[test]
    fn admits_cold_grid_positions_exactly_and_others_only_when_inexact() {
        let exact = Grid {
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
            inexact: false,
        };
        assert_eq!(exact.admits(11, 4, true, FOUR), Some(true));
        assert_eq!(exact.admits(11, 10, true, FOUR), Some(true));
        assert_eq!(exact.admits(11, 9, true, FOUR), None);
        assert_eq!(exact.admits(11, 4, false, FOUR), None);
        assert_eq!(exact.admits(11, 0, true, FOUR), None);
        assert_eq!(exact.admits(11, 11, true, FOUR), None);
        let inexact = Grid {
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
            inexact: true,
        };
        assert_eq!(inexact.admits(11, 4, true, FOUR), Some(true));
        assert_eq!(inexact.admits(11, 9, true, FOUR), Some(false));
        assert_eq!(inexact.admits(11, 4, false, FOUR), Some(false));
        assert_eq!(inexact.admits(11, 10, false, FOUR), Some(false));
        assert_eq!(inexact.admits(11, 0, true, FOUR), None);
        assert_eq!(inexact.admits(11, 11, false, FOUR), None);
    }

    #[test]
    fn admits_only_where_the_plans_agree() {
        let grid = Grid {
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
            inexact: false,
        };
        // The grid's cold spans through 8 end at [4, 8]; a checkpoint at 8
        // produced by 8-row chunks ends only [8], so it is not exact — and
        // not admitted at all on an exact grid.
        let wide = RanPlan {
            chunk: 8,
            merged: false,
        };
        assert_eq!(grid.admits(11, 8, true, wide), None);
        let inexact = Grid {
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
            inexact: true,
        };
        assert_eq!(inexact.admits(11, 8, true, wide), Some(false));
    }

    #[test]
    fn an_unmerged_body_is_not_exact_for_a_merged_plan() {
        let grid = Grid {
            width: PrefillWidth::default(),
            inexact: false,
        };
        // The body is 4,396 = 2 × 2,048 + 300, whose tail the default width
        // merges: its cold spans end at 2,048 and 4,396.
        assert_eq!(
            grid.admits(4397, 2048, true, RanPlan::default()),
            Some(true)
        );
        assert_eq!(grid.admits(4397, 4096, true, RanPlan::default()), None);
        assert_eq!(grid.admits(4397, 4396, true, RanPlan::default()), None);
        assert_eq!(
            grid.admits(
                4397,
                4396,
                true,
                RanPlan {
                    chunk: 2048,
                    merged: true
                }
            ),
            Some(true)
        );

        // An entry written by today's build: no plans, so every checkpoint
        // reads as the plan every prefill ran before. Only 2,048 — where the
        // plans do agree — is a hit.
        let mut index = Index::new(config());
        let now = Instant::now();
        let (id, _) = index
            .insert(entry(ids(1..=4500), 4397, &[2048, 4096, 4396]), now)
            .expect("insert");
        assert_eq!(
            index.lookup(&ids(1..=4397), &base(), grid, now),
            Decision::Hit {
                id,
                position: 2048,
                matched: 4397,
                exact: true
            }
        );

        // The same entry with the merged plan recorded resumes at the body.
        let mut merged_entry = entry(ids(1..=4500), 4397, &[2048, 4096, 4396]);
        merged_entry.plans = vec![(
            4396,
            RanPlan {
                chunk: 2048,
                merged: true,
            },
        )];
        let mut index = Index::new(config());
        let (id, _) = index.insert(merged_entry, now).expect("insert");
        assert_eq!(
            index.lookup(&ids(1..=4397), &base(), grid, now),
            Decision::Hit {
                id,
                position: 4396,
                matched: 4397,
                exact: true
            }
        );
    }

    #[test]
    fn widths_restore_only_their_own_checkpoints() {
        let narrow = Grid {
            width: PrefillWidth::default(),
            inexact: false,
        };
        // The 8,193-token prompt's body is 8,192: the default width's cold
        // forwards end at 2,048, 4,096, 6,144 and 8,192.
        let wide = RanPlan {
            chunk: 4096,
            merged: false,
        };
        assert_eq!(narrow.admits(8193, 4096, true, wide), None);
        assert_eq!(
            narrow.admits(8193, 4096, true, RanPlan::default()),
            Some(true)
        );
        let wide_grid = Grid {
            width: PrefillWidth {
                chunk: 4096,
                pinned: false,
                coalesce: true,
            },
            inexact: false,
        };
        assert_eq!(wide_grid.admits(8193, 4096, true, wide), Some(true));
        assert_eq!(wide_grid.admits(8193, 4096, true, RanPlan::default()), None);
    }

    #[test]
    fn a_restored_lane_continues_under_its_own_plan() {
        let grid = Grid {
            width: PrefillWidth::default(),
            inexact: false,
        };
        // The body is 6,444 = 3 × 2,048 + 300, whose tail the default width
        // merges: its cold forwards end at 2,048, 4,096 and 6,444.
        let body = 6444usize;
        assert_eq!(
            grid.admits(6445, 4096, true, RanPlan::default()),
            Some(true)
        );
        // A lane restored at 4,096 continues under its own width: the rest of
        // the body is a merge into the chunk before it.
        assert_eq!(
            next_end(4096, body, PrefillWidth::default(), |_| true),
            Next {
                end: 6444,
                merged: true,
                merge_refused: false
            }
        );
        let merged = RanPlan {
            chunk: 2048,
            merged: true,
        };
        assert_eq!(grid.admits(6445, body, true, merged), Some(true));
        assert_eq!(
            ran_spans(body, merged),
            spans(body, PrefillWidth::default())
        );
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
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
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
            width: PrefillWidth {
                chunk: 4,
                pinned: true,
                coalesce: true,
            },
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
        // Both checkpoints were produced by this grid's own cold prefill, so
        // the entry records the plan that ran them; a planless checkpoint at
        // 8 would read as the pre-recording plan and drop off the grid.
        let mut long = entry(ids(1..=10), 10, &[4, 8]);
        long.plans = vec![(4, FOUR), (8, FOUR)];
        let (long, _) = index.insert(long, now).expect("insert");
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
        let mut info = entry(tokens, 9, &[8]);
        // The grid's own cold prefill produced the checkpoint, so the entry
        // records the plan that ran it.
        info.plans = vec![(8, FOUR)];
        let (id, _) = index.insert(info, now).expect("insert");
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
    fn trim_evicts_least_recently_used_until_target() {
        let mut index = Index::new(config());
        let start = Instant::now();
        let mut a = entry(ids(1..=10), 10, &[8]);
        a.bytes = 40;
        let mut b = entry(ids(20..=30), 11, &[8]);
        b.bytes = 30;
        let mut c = entry(ids(40..=50), 11, &[8]);
        c.bytes = 30;
        let (a, _) = index.insert(a, start).expect("insert");
        let (b, _) = index
            .insert(b, start + Duration::from_secs(1))
            .expect("insert");
        let (c, _) = index
            .insert(c, start + Duration::from_secs(2))
            .expect("insert");
        assert_eq!(index.bytes(), 100);
        let (removed, protected) =
            index.trim_to_bytes(50, "memory_pressure_critical", &BTreeSet::new());
        assert_eq!(
            removed,
            vec![
                Evicted {
                    id: a,
                    reason: "memory_pressure_critical",
                },
                Evicted {
                    id: b,
                    reason: "memory_pressure_critical",
                },
            ]
        );
        assert_eq!(protected, 0);
        assert_eq!(index.ids(), vec![c]);
        assert_eq!(index.bytes(), 30);
        assert_eq!(index.get(a), None);
        // A prompt that would have continued the evicted entry reports the
        // eviction, as a budget eviction does.
        assert_eq!(
            index.lookup(&ids(1..=12), &base(), GRID, start + Duration::from_secs(3)),
            Decision::Miss(MissReason::Evicted)
        );
    }

    #[test]
    fn trim_stops_above_target_when_remaining_are_protected() {
        let mut index = Index::new(config());
        let start = Instant::now();
        let mut busy = entry(ids(1..=10), 10, &[8]);
        busy.session_id = Some("busy".into());
        busy.bytes = 40;
        let mut also_busy = entry(ids(20..=30), 11, &[8]);
        also_busy.session_id = Some("busy-two".into());
        also_busy.bytes = 40;
        let mut idle = entry(ids(40..=50), 11, &[8]);
        idle.session_id = Some("idle".into());
        idle.bytes = 40;
        let (busy, _) = index.insert(busy, start).expect("insert");
        let (also_busy, _) = index
            .insert(also_busy, start + Duration::from_secs(1))
            .expect("insert");
        let (idle, _) = index
            .insert(idle, start + Duration::from_secs(2))
            .expect("insert");
        let protect = BTreeSet::from(["busy".to_owned(), "busy-two".to_owned()]);
        let (removed, protected) = index.trim_to_bytes(0, "memory_pressure_warning", &protect);
        assert_eq!(
            removed,
            vec![Evicted {
                id: idle,
                reason: "memory_pressure_warning",
            }]
        );
        assert_eq!(protected, 2);
        assert_eq!(index.ids(), vec![busy, also_busy]);
        assert_eq!(index.bytes(), 80);
        assert!(index.get(busy).is_some());
        assert!(index.get(also_busy).is_some());
        assert_eq!(index.get(idle), None);
    }

    #[test]
    fn trim_tie_breaks_larger_bytes_then_created_then_id() {
        let now = Instant::now();

        // Same last access and creation: the larger entry goes first.
        let mut index = Index::new(config());
        let mut small = entry(ids(1..=10), 10, &[8]);
        small.bytes = 10;
        let mut large = entry(ids(20..=30), 11, &[8]);
        large.bytes = 30;
        let (small, _) = index.insert(small, now).expect("insert");
        let (large, _) = index.insert(large, now).expect("insert");
        assert_eq!(index.bytes(), 40);
        let (removed, _) = index.trim_to_bytes(10, "allocation_failure", &BTreeSet::new());
        assert_eq!(
            removed,
            vec![Evicted {
                id: large,
                reason: "allocation_failure",
            }]
        );
        assert_eq!(index.ids(), vec![small]);

        // Same last access and bytes, different creation: the older entry goes
        // first. A lookup stamps both with the same access time.
        let mut index = Index::new(config());
        let start = Instant::now();
        let mut first = entry(ids(1..=10), 10, &[8]);
        first.plans = vec![(8, FOUR)];
        let mut second = entry(ids(20..=30), 11, &[8]);
        second.plans = vec![(8, FOUR)];
        let (first, _) = index.insert(first, start).expect("insert");
        let (second, _) = index
            .insert(second, start + Duration::from_secs(1))
            .expect("insert");
        let touched = start + Duration::from_secs(5);
        assert!(matches!(
            index.lookup(&ids(1..=12), &base(), GRID, touched),
            Decision::Hit { id, .. } if id == first
        ));
        assert!(matches!(
            index.lookup(&ids(20..=32), &base(), GRID, touched),
            Decision::Hit { id, .. } if id == second
        ));
        assert_eq!(index.times(first), Some((start, touched)));
        assert_eq!(
            index.times(second),
            Some((start + Duration::from_secs(1), touched))
        );
        let (removed, _) = index.trim_to_bytes(10, "allocation_failure", &BTreeSet::new());
        assert_eq!(
            removed,
            vec![Evicted {
                id: first,
                reason: "allocation_failure",
            }]
        );
        assert_eq!(index.ids(), vec![second]);

        // Same last access, bytes and creation: the lower id goes first.
        let mut index = Index::new(config());
        let (low, _) = index
            .insert(entry(ids(1..=10), 10, &[8]), now)
            .expect("insert");
        let (high, _) = index
            .insert(entry(ids(20..=30), 11, &[8]), now)
            .expect("insert");
        let (removed, _) = index.trim_to_bytes(10, "allocation_failure", &BTreeSet::new());
        assert_eq!(
            removed,
            vec![Evicted {
                id: low,
                reason: "allocation_failure",
            }]
        );
        assert_eq!(index.ids(), vec![high]);
    }

    #[test]
    fn trim_is_a_no_op_under_target() {
        let mut index = Index::new(config());
        let now = Instant::now();
        let mut busy = entry(ids(1..=10), 10, &[8]);
        busy.session_id = Some("busy".into());
        let (busy, _) = index.insert(busy, now).expect("insert");
        let (idle, _) = index
            .insert(entry(ids(20..=30), 11, &[8]), now)
            .expect("insert");
        let protect = BTreeSet::from(["busy".to_owned()]);
        let (removed, protected) = index.trim_to_bytes(1000, "dynamic_ceiling", &protect);
        assert!(removed.is_empty());
        assert_eq!(protected, 1);
        assert_eq!(index.ids(), vec![busy, idle]);
        assert_eq!(index.bytes(), 20);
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
        // The grid's own cold prefill produced the checkpoint, so the entry
        // records the plan that ran it.
        let mut old_info = entry(ids(1..=10), 10, &[8]);
        old_info.plans = vec![(8, FOUR)];
        let (old, _) = index.insert(old_info, start).expect("insert");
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
        assert!(!config.auto_active);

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
    fn a_memory_plan_ceiling_caps_the_auto_per_session_budget() {
        let none = |_: &str| None;
        let ceiling =
            IndexConfig::per_session_play_ceiling_bytes(90 * GIB, 25_487_067_249, 3 * GIB)
                .expect("a plan ceiling");
        assert_eq!(ceiling, 33_964_235_719);
        // The live machine's bank budget is 48 GiB: 2/3 of it is 32 GiB, but
        // the plan's play ceiling is 31.6G and wins.
        let planned = IndexConfig::from_vars_with_plan(128 * GIB, 28 * GIB, Some(ceiling), none);
        assert_eq!(planned.max_bytes, 48 * GIB);
        assert_eq!(planned.per_session_max_bytes, ceiling);
        assert!(planned.auto_active);
        // An explicit per-session value is clamped to the auto bank budget.
        let explicit =
            |name: &str| (name == "MTPLX_SESSION_BANK_PER_SESSION_BYTES").then(|| "64G".to_owned());
        let clamped =
            IndexConfig::from_vars_with_plan(128 * GIB, 28 * GIB, Some(ceiling), explicit);
        assert_eq!(clamped.per_session_max_bytes, 48 * GIB);
        // An explicit max budget turns auto mode off; the old flat cap applies.
        let fixed_budget =
            |name: &str| (name == "MTPLX_SESSION_BANK_MAX_BYTES").then(|| "48G".to_owned());
        let legacy =
            IndexConfig::from_vars_with_plan(128 * GIB, 28 * GIB, Some(ceiling), fixed_budget);
        assert_eq!(legacy.per_session_max_bytes, 24 * GIB);
        assert!(!legacy.auto_active);
    }

    #[test]
    fn a_memory_plan_budget_replaces_the_half_surplus_default() {
        let none = |_: &str| None;
        let ceiling = 33_964_235_719_u64;
        // A 96 GiB machine with a plan budget of 48 GiB: the legacy
        // half-surplus of 35.5 GiB must not shrink the auto budget.
        let planned = IndexConfig::from_vars_with_memory_plan(
            96 * GIB,
            25 * GIB,
            Some(48 * GIB),
            Some(ceiling),
            none,
        );
        assert_eq!(planned.max_bytes, 48 * GIB);
        assert_eq!(planned.per_session_max_bytes, ceiling);
        let explicit =
            |name: &str| (name == "MTPLX_SESSION_BANK_PER_SESSION_BYTES").then(|| "64G".to_owned());
        let clamped = IndexConfig::from_vars_with_memory_plan(
            96 * GIB,
            25 * GIB,
            Some(48 * GIB),
            Some(ceiling),
            explicit,
        );
        assert_eq!(clamped.max_bytes, 48 * GIB);
        assert_eq!(clamped.per_session_max_bytes, 48 * GIB);
    }

    #[test]
    fn an_effective_ceiling_evicts_idle_sessions_before_touched_ones() {
        let config = IndexConfig {
            max_entries: 8,
            max_bytes: 1000,
            per_session_max_bytes: 1000,
            per_session_max_entries: 3,
            idle_ttl: None,
            active_pin: Duration::from_secs(600),
            auto_active: true,
        };
        let mut index = Index::new(config);
        let t0 = Instant::now();
        index
            .insert(session_entry("slow", ids(1..=4), 400), t0)
            .expect("insert slow");
        let t1 = t0 + Duration::from_secs(10);
        index
            .insert(session_entry("idle", ids(10..=13), 400), t1)
            .expect("insert idle");
        // The slow session is still in flight past the idle one's TTL; the
        // guard's touch keeps it active even though its entry is older.
        let t2 = t1 + Duration::from_secs(601);
        index.touch_sessions(["slow"], t2);
        let (_, evicted) = index
            .insert_with_limit(session_entry("new", ids(20..=23), 400), t2, 900)
            .expect("insert new");
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].reason, "evicted");
        let sessions: BTreeSet<String> = index
            .entries
            .values()
            .filter_map(|stored| stored.info.session_id.clone())
            .collect();
        assert!(sessions.contains("slow"));
        assert!(sessions.contains("new"));
        assert!(!sessions.contains("idle"));
        assert_eq!(index.bytes(), 800);
    }

    #[test]
    fn an_effective_ceiling_keeps_the_new_entry_when_it_is_all_that_is_left() {
        let mut index = Index::new(IndexConfig {
            max_entries: 8,
            max_bytes: 1000,
            per_session_max_bytes: 1000,
            per_session_max_entries: 3,
            idle_ttl: None,
            active_pin: ACTIVE_PIN,
            auto_active: true,
        });
        let now = Instant::now();
        let (_, evicted) = index
            .insert_with_limit(session_entry("new", ids(1..=4), 400), now, 300)
            .expect("insert");
        assert!(evicted.is_empty());
        assert_eq!(index.len(), 1);
        assert_eq!(index.bytes(), 400);
        // A later insertion under the same ceiling evicts the older entry;
        // only the entry being inserted is protected.
        let (_, evicted) = index
            .insert_with_limit(session_entry("newer", ids(10..=13), 400), now, 300)
            .expect("insert");
        assert_eq!(evicted.len(), 1);
        assert_eq!(index.len(), 1);
        assert_eq!(
            index
                .entries
                .values()
                .next()
                .and_then(|stored| stored.info.session_id.as_deref()),
            Some("newer")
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
