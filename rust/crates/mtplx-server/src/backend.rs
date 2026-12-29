//! What serves generation requests: the engine, or a scripted stand-in.
//!
//! The routes talk to a [`Backend`], the engine handle's own interface
//! (`submit`, `status`, `tokenizer`) over the engine's own [`Request`] and
//! [`EngineStatus`]. [`EngineHandle`] is the real one; [`FakeBackend`] answers
//! from scripts keyed by prompt ids, so the HTTP contract can be tested
//! without a model.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mtplx_engine::{
    BankAnswer, BankCommand, BankEntryReport, BankLimits, BankReport, BankStats, DraftMode,
    EngineHandle, EngineStatus, Event, FinishReason, FirstLogprobs, Generation, LastLookup,
    MlxCacheCleanup, PRESSURE_ABORT_SENTINEL, PromptScores, Request, SessionOutcome, Steer,
};
use serde_json::json;
use tokenizers::Tokenizer;

/// The engine interface the server uses.
pub trait Backend: Send + Sync {
    /// Queue `request`; its events go to its sink.
    ///
    /// # Errors
    ///
    /// Fails when the backend can take no more requests (the engine thread
    /// has exited).
    fn submit(&self, request: Request) -> mtplx_engine::Result<()>;

    /// A snapshot of the backend's status.
    fn status(&self) -> EngineStatus;

    /// The pack's tokenizer.
    fn tokenizer(&self) -> &Arc<Tokenizer>;

    /// Run a session bank command and wait at most `timeout` for its answer.
    /// A backend without a session bank answers [`BankAnswer::NoBank`].
    ///
    /// # Errors
    ///
    /// As [`EngineHandle::bank`]: the engine thread is gone, or it did not
    /// answer within `timeout`.
    fn bank(&self, _command: BankCommand, _timeout: Duration) -> mtplx_engine::Result<BankAnswer> {
        Ok(BankAnswer::NoBank)
    }

    /// Change the active drafter and MTP depth between requests.
    ///
    /// # Errors
    ///
    /// Fails for a mode or depth the loaded drafters cannot serve.
    fn configure(&self, _mode: DraftMode, _mtp_depth: usize) -> mtplx_engine::Result<()> {
        Ok(())
    }
}

impl Backend for EngineHandle {
    fn submit(&self, request: Request) -> mtplx_engine::Result<()> {
        Self::submit(self, request)
    }

    fn status(&self) -> EngineStatus {
        Self::status(self)
    }

    fn tokenizer(&self) -> &Arc<Tokenizer> {
        Self::tokenizer(self)
    }

    fn bank(&self, command: BankCommand, timeout: Duration) -> mtplx_engine::Result<BankAnswer> {
        Self::bank(self, command, timeout)
    }

    fn configure(&self, mode: DraftMode, mtp_depth: usize) -> mtplx_engine::Result<()> {
        Self::configure(self, mode, mtp_depth)
    }
}

/// What the fake backend generates for one prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Script {
    /// The ids to emit, the stop token included when the script ends on one.
    pub tokens: Vec<i64>,
    /// Why it ends when the request's budget is not reached first.
    pub finish: FinishReason,
    /// Reported prefill seconds.
    pub prefill_seconds: f64,
    /// Reported decode seconds.
    pub decode_seconds: f64,
    /// The first token's logprobs, reported to a request that asks for them.
    pub first_logprobs: Option<FirstLogprobs>,
    /// What the session bank did, reported to a request that names a
    /// session.
    pub session: Option<SessionOutcome>,
    /// The prompt's scores, reported to a scoring request
    /// ([`Request::score_top_k`]) in place of tokens.
    pub prompt_scores: Option<PromptScores>,
    /// When set, the request fails immediately with this message instead of
    /// generating, as an engine allocator or scheduler failure does.
    pub failure: Option<String>,
}

impl Script {
    /// `tokens`, ending as `finish`, with fixed timings (0.1 s of prefill,
    /// 0.2 s of decode).
    #[must_use]
    pub const fn new(tokens: Vec<i64>, finish: FinishReason) -> Self {
        Self {
            tokens,
            finish,
            prefill_seconds: 0.1,
            decode_seconds: 0.2,
            first_logprobs: None,
            session: None,
            prompt_scores: None,
            failure: None,
        }
    }

    /// A script that fails immediately with `message`, before any token.
    #[must_use]
    pub fn failing(message: impl Into<String>) -> Self {
        Self {
            failure: Some(message.into()),
            ..Self::new(Vec::new(), FinishReason::Stop)
        }
    }
}

/// Bytes each token of a fake bank entry holds.
const FAKE_BYTES_PER_TOKEN: u64 = 4096;

/// A session bank a [`FakeBackend`] keeps: the entries its scripted turns
/// committed, oldest first, and what the last lookup did.
#[derive(Default)]
struct FakeBank {
    /// The entries it holds, oldest first.
    entries: Vec<BankEntryReport>,
    /// What the last recorded lookup did.
    last_lookup: Option<LastLookup>,
    /// Lookups that restored.
    hits: u64,
    /// Lookups that did not.
    misses: u64,
    /// Entries a trim dropped.
    evicted: u64,
}

impl FakeBank {
    /// Record one finished request: the hit or miss it reports, and — when
    /// the turn commits — the entry it leaves for its session, replacing
    /// that session's earlier one.
    fn record(
        &mut self,
        prompt: &[i64],
        generated: usize,
        outcome: &SessionOutcome,
        commits: bool,
    ) {
        if outcome.hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
        let previous = self
            .entries
            .iter()
            .find(|entry| entry.session_id.as_deref() == Some(outcome.session_id.as_str()));
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |elapsed| elapsed.as_secs_f64());
        self.last_lookup = Some(LastLookup {
            prompt_len: prompt.len(),
            session_id: outcome.session_id.clone(),
            hit: outcome.hit,
            miss_reason: outcome.miss_reason.clone(),
            cached_tokens: outcome.cached_tokens,
            new_prefill_tokens: outcome.new_prefill_tokens,
            source: outcome.source.clone(),
            restore_seconds: outcome.restore_seconds,
            best_session_id: previous.and_then(|entry| entry.session_id.clone()),
            best_prefix_len: previous.map_or(0, |entry| entry.tokens),
            common_prefix_tokens: outcome.cached_tokens,
            divergence_at_token: None,
            exact_prefix_match: outcome.hit,
        });
        if commits {
            self.entries
                .retain(|entry| entry.session_id.as_deref() != Some(outcome.session_id.as_str()));
            let tokens = prompt.len() + generated;
            self.entries.push(BankEntryReport {
                session_id: Some(outcome.session_id.clone()),
                tokens,
                prompt_len: prompt.len(),
                checkpoints: vec![prompt.len()],
                bytes: u64::try_from(tokens).map_or(u64::MAX, |tokens| {
                    tokens.saturating_mul(FAKE_BYTES_PER_TOKEN)
                }),
                created_unix_s: now,
                last_access_unix_s: now,
            });
        }
    }

    /// The bank as the engine's report would show it: the entries newest
    /// first, under budgets a fake engine runs under.
    fn report(&self) -> BankReport {
        let entries = self.entries.iter().rev().cloned().collect();
        let stats = BankStats {
            entries: self.entries.len(),
            bytes: self.bytes(),
            hits: self.hits,
            misses: self.misses,
            evicted: self.evicted,
            ..BankStats::default()
        };
        let limits = BankLimits {
            max_entries: 64,
            max_bytes: 1 << 34,
            per_session_max_bytes: 1 << 32,
            per_session_max_entries: 3,
            idle_ttl_s: None,
        };
        BankReport {
            stats,
            limits,
            entries,
            last_lookup: self.last_lookup.clone(),
            ssd_dir: None,
            ssd_write_only: false,
        }
    }

    /// The bytes the fake entries hold.
    fn bytes(&self) -> u64 {
        self.entries.iter().map(|entry| entry.bytes).sum()
    }

    /// Run one admin command against the fake bank, as an engine without an
    /// SSD tier does: it lists, clears the RAM side, trims least-recently-used
    /// entries and refuses the archive. The fake has no view of in-flight
    /// sessions, so a trim protects none and answers with a successful cache
    /// clear when asked, as its `ClearAll` does.
    fn command(&mut self, command: BankCommand) -> BankAnswer {
        match command {
            BankCommand::Report => BankAnswer::Report {
                report: Box::new(self.report()),
                ssd: None,
            },
            BankCommand::ClearSession(session) => {
                let removed = self
                    .entries
                    .iter()
                    .filter(|entry| entry.session_id.as_deref() == Some(session.as_str()))
                    .count();
                self.entries
                    .retain(|entry| entry.session_id.as_deref() != Some(session.as_str()));
                BankAnswer::SessionCleared {
                    ram_entries: removed,
                    ssd_entries: None,
                    ssd_writes_cancelled: 0,
                    ssd_error: None,
                }
            }
            BankCommand::ClearAll => {
                let ram_entries = self.entries.len();
                self.entries.clear();
                BankAnswer::CacheCleared {
                    ram_entries,
                    ssd_writes_cancelled: 0,
                    mlx_cache: MlxCacheCleanup {
                        cleared: true,
                        reason: "admin_cache_clear".to_owned(),
                        live_decoding_count: 0,
                        peak_memory_reset: true,
                    },
                }
            }
            BankCommand::Trim {
                target_bytes,
                reason,
                clear_mlx_cache,
            } => {
                let bytes_before = self.bytes();
                let mut entries = 0;
                while self.bytes() > target_bytes {
                    let Some(victim) = self
                        .entries
                        .iter()
                        .enumerate()
                        .min_by(|(left_index, left), (right_index, right)| {
                            left.last_access_unix_s
                                .total_cmp(&right.last_access_unix_s)
                                .then_with(|| right.bytes.cmp(&left.bytes))
                                .then_with(|| left.created_unix_s.total_cmp(&right.created_unix_s))
                                .then_with(|| left_index.cmp(right_index))
                        })
                        .map(|(index, _)| index)
                    else {
                        break;
                    };
                    self.entries.remove(victim);
                    entries += 1;
                }
                self.evicted = self
                    .evicted
                    .saturating_add(u64::try_from(entries).unwrap_or(u64::MAX));
                BankAnswer::Trimmed {
                    reason,
                    entries,
                    bytes_before,
                    bytes_after: self.bytes(),
                    protected_entries: 0,
                    ssd_writes_cancelled: 0,
                    ssd_error: None,
                    cache_cleared: clear_mlx_cache,
                    cache_error: None,
                }
            }
            BankCommand::ArchiveSsd => BankAnswer::Archived(Err("ssd_cache_disabled".to_owned())),
        }
    }
}

/// A backend that answers from scripts: each prompt's ids name the tokens it
/// generates. A prompt without a script gets the fallback, or fails with a
/// message naming its length, so a request the server encoded differently
/// from the recording shows up as that failure.
pub struct FakeBackend {
    tokenizer: Arc<Tokenizer>,
    status: EngineStatus,
    scripts: Mutex<HashMap<Vec<i64>, Script>>,
    fallback: Mutex<Option<Script>>,
    prompts: Mutex<Vec<Vec<i64>>>,
    bank: Option<Arc<Mutex<FakeBank>>>,
    steered: Arc<Mutex<Vec<Steered>>>,
}

/// One position a request's policy overlaid, as the fake played it.
#[derive(Debug, Clone, PartialEq)]
pub struct Steered {
    /// The completion position (tokens generated before it).
    pub position: usize,
    /// The overlay's entries.
    pub overlay: Vec<(i64, f32)>,
    /// The id the fake emitted there.
    pub emitted: i64,
}

impl FakeBackend {
    /// A fake for the pack at `pack`, using `tokenizer`, ready and empty.
    ///
    /// # Panics
    ///
    /// Never: the status is a fixed, valid `EngineStatus`.
    #[must_use]
    pub fn new(tokenizer: Arc<Tokenizer>, pack: &Path) -> Self {
        let status = serde_json::from_value(json!({
            "state": "ready",
            "pack": pack.display().to_string(),
            "context_limit": 262_144,
        }))
        .expect("a ready status with defaults parses");
        Self {
            tokenizer,
            status,
            scripts: Mutex::new(HashMap::new()),
            fallback: Mutex::new(None),
            prompts: Mutex::new(Vec::new()),
            bank: None,
            steered: Arc::default(),
        }
    }

    /// A fake that keeps a session bank: a scripted turn that names a session
    /// and ends at a stop or its budget commits one entry for that session,
    /// and [`Backend::bank`] lists, clears and refuses the SSD archive as an
    /// engine without an SSD tier does.
    #[must_use]
    pub fn banked(tokenizer: Arc<Tokenizer>, pack: &Path) -> Self {
        Self {
            bank: Some(Arc::default()),
            ..Self::new(tokenizer, pack)
        }
    }

    /// The same fake with a served context limit, for context-refusal tests.
    #[must_use]
    pub fn with_context_limit(mut self, limit: usize) -> Self {
        self.status.context_limit = Some(limit);
        self
    }

    /// The same fake with a startup memory plan, for plan-shaped refusal and
    /// memory-pressure tests.
    #[must_use]
    pub fn with_memory_plan(mut self, plan: mtplx_engine::memory_plan::MemoryPlan) -> Self {
        self.status.memory_plan = Some(plan);
        self
    }

    /// Answer `prompt` with `script`.
    pub fn script(&self, prompt: Vec<i64>, script: Script) {
        lock(&self.scripts).insert(prompt, script);
    }

    /// Answer every prompt without a script with `script`.
    pub fn fallback(&self, script: Script) {
        *lock(&self.fallback) = Some(script);
    }

    /// The prompts submitted so far, in order.
    #[must_use]
    pub fn prompts(&self) -> Vec<Vec<i64>> {
        lock(&self.prompts).clone()
    }

    /// The positions requests' policies overlaid so far, in order.
    #[must_use]
    pub fn steered(&self) -> Vec<Steered> {
        lock(&self.steered).clone()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Backend for FakeBackend {
    fn submit(&self, request: Request) -> mtplx_engine::Result<()> {
        lock(&self.prompts).push(request.prompt.clone());
        let script = lock(&self.scripts)
            .get(&request.prompt)
            .cloned()
            .or_else(|| lock(&self.fallback).clone());
        let bank = self.bank.clone();
        let steered = Arc::clone(&self.steered);
        std::thread::spawn(move || play(request, script, bank, &steered));
        Ok(())
    }

    fn status(&self) -> EngineStatus {
        let mut status = self.status.clone();
        if let Some(bank) = &self.bank {
            let report = lock(bank).report();
            status.session_bank = Some(report.stats.clone());
            status.bank_report = Some(report);
        }
        status
    }

    fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    fn bank(&self, command: BankCommand, _timeout: Duration) -> mtplx_engine::Result<BankAnswer> {
        self.bank.as_ref().map_or(Ok(BankAnswer::NoBank), |bank| {
            Ok(lock(bank).command(command))
        })
    }
}

/// Feed `script` to `request`'s sink, as the engine would: one event per
/// token, then `Done`; a cancelled request or a sink that went away ends it.
/// A request that names a session commits its turn to `bank` when the
/// script's outcome and the finish reason say it does.
///
/// A request with a policy asks it as the engine does: once per position
/// while it overlays, else after the free positions it promised. A position
/// whose overlay boosts an id (a negative value) emits that id in place of
/// the script's next token; every overlaid position goes to `steered`.
fn play(
    mut request: Request,
    script: Option<Script>,
    bank: Option<Arc<Mutex<FakeBank>>>,
    steered: &Mutex<Vec<Steered>>,
) {
    let Some(script) = script else {
        (request.sink)(Event::Failed(format!(
            "the fake backend has no script for this {}-token prompt",
            request.prompt.len()
        )));
        return;
    };
    if request
        .pressure_abort
        .as_ref()
        .is_some_and(|flag| flag.load(Ordering::Relaxed))
    {
        (request.sink)(Event::Failed(PRESSURE_ABORT_SENTINEL.to_owned()));
        return;
    }
    if let Some(message) = script.failure.as_ref() {
        (request.sink)(Event::Failed(message.clone()));
        return;
    }
    if request.score_top_k.is_some() {
        // A scoring request runs no decode: it ends with the scores, or
        // cancelled without them.
        let cancelled = (request.cancelled)();
        (request.sink)(Event::Done(Generation {
            tokens: Vec::new(),
            finish_reason: if cancelled {
                FinishReason::Cancelled
            } else {
                FinishReason::Length
            },
            prefill_seconds: script.prefill_seconds,
            decode_seconds: 0.0,
            trace: Vec::new(),
            speculation: None,
            first_token_logprobs: None,
            session: None,
            prompt_scores: script.prompt_scores.filter(|_| !cancelled).map(Box::new),
        }));
        return;
    }
    let mut tokens = Vec::new();
    let mut finish = script.finish;
    let mut policy = request.policy.take();
    let mut free = 0_usize;
    let mut next = 0;
    while let Some(&scripted) = script.tokens.get(next) {
        if tokens.len() == request.max_tokens {
            finish = FinishReason::Length;
            break;
        }
        let mut token = scripted;
        let mut forced = false;
        if let Some(policy) = policy.as_mut() {
            if free == 0 {
                match policy.steer(&tokens) {
                    Steer::Free(n) => free = n.max(1),
                    Steer::Overlay(overlay) => {
                        if let Some(&(id, _)) = overlay.0.iter().find(|(_, value)| *value < 0.0) {
                            token = id;
                            forced = true;
                        }
                        lock(steered).push(Steered {
                            position: tokens.len(),
                            overlay: overlay.0,
                            emitted: token,
                        });
                    }
                }
            }
            free = free.saturating_sub(1);
        }
        if (request.cancelled)() || !(request.sink)(Event::Token(token)) {
            finish = FinishReason::Cancelled;
            break;
        }
        tokens.push(token);
        if !forced {
            next += 1;
        }
    }
    if request.session.is_some()
        && let (Some(bank), Some(outcome)) = (bank, script.session.as_ref())
    {
        lock(&bank).record(
            &request.prompt,
            tokens.len(),
            outcome,
            matches!(finish, FinishReason::Stop | FinishReason::Length),
        );
    }
    (request.sink)(Event::Done(Generation {
        tokens,
        finish_reason: finish,
        prefill_seconds: script.prefill_seconds,
        decode_seconds: script.decode_seconds,
        trace: Vec::new(),
        speculation: None,
        first_token_logprobs: request
            .logprobs_top_k
            .and(script.first_logprobs)
            .map(Box::new),
        session: request
            .session
            .is_some()
            .then_some(script.session)
            .flatten()
            .map(Box::new),
        prompt_scores: None,
    }));
}

#[cfg(test)]
mod tests {
    use mtplx_engine::{BankAnswer, BankCommand, BankTrimReason, SessionOutcome};

    use super::{FAKE_BYTES_PER_TOKEN, FakeBank};

    /// The outcome of a request in session `id`, restoring from the bank when
    /// `hit`.
    fn outcome(id: &str, hit: bool) -> SessionOutcome {
        SessionOutcome {
            session_id: id.to_owned(),
            session_source: "header.x-mtplx-session-id".to_owned(),
            hit,
            miss_reason: None,
            cached_tokens: 2,
            new_prefill_tokens: 1,
            source: "ram".to_owned(),
            restore_seconds: 0.01,
            precision: None,
        }
    }

    /// A scripted turn commits its session's entry, the report lists it newest
    /// first, and the clears and the archive answer as an engine without an
    /// SSD tier does.
    #[test]
    fn fake_bank_commits_lists_and_clears() {
        let mut bank = FakeBank::default();
        bank.record(&[1, 2, 3], 2, &outcome("a", false), true);
        bank.record(&[7, 8], 1, &outcome("b", true), true);
        let report = bank.report();
        assert_eq!(report.entries.len(), 2);
        assert_eq!(report.entries[0].session_id.as_deref(), Some("b"));
        assert_eq!(report.stats.entries, 2);
        assert_eq!(report.stats.hits, 1);
        assert_eq!(report.stats.misses, 1);
        assert_eq!(
            report.stats.bytes,
            5 * FAKE_BYTES_PER_TOKEN + 3 * FAKE_BYTES_PER_TOKEN
        );
        bank.record(&[1, 2, 3, 4, 5, 6], 1, &outcome("a", true), true);
        let report = bank.report();
        assert_eq!(report.entries.len(), 2);
        let a = report
            .entries
            .iter()
            .find(|entry| entry.session_id.as_deref() == Some("a"))
            .expect("a's entry");
        assert_eq!(a.tokens, 7);
        assert!(matches!(
            bank.command(BankCommand::ClearSession("a".to_owned())),
            BankAnswer::SessionCleared { ram_entries: 1, .. }
        ));
        assert!(matches!(
            bank.command(BankCommand::ClearAll),
            BankAnswer::CacheCleared { ram_entries: 1, .. }
        ));
        assert_eq!(
            bank.command(BankCommand::ArchiveSsd),
            BankAnswer::Archived(Err("ssd_cache_disabled".to_owned()))
        );
    }

    /// A trim drops least-recently-used entries until the fake bank fits the
    /// target, reports the receipt, counts the eviction and mirrors a
    /// requested MLX cache clear.
    #[test]
    fn fake_bank_trim_reports_the_receipt_and_clears_as_asked() {
        let mut bank = FakeBank::default();
        bank.record(&[1, 2, 3, 4], 4, &outcome("a", false), true);
        bank.record(&[20, 21, 22], 1, &outcome("b", false), true);
        bank.record(&[40, 41], 1, &outcome("c", false), true);
        let a_bytes = 8 * FAKE_BYTES_PER_TOKEN;
        let b_bytes = 4 * FAKE_BYTES_PER_TOKEN;
        let c_bytes = 3 * FAKE_BYTES_PER_TOKEN;
        let bytes_before = a_bytes + b_bytes + c_bytes;
        let answer = bank.command(BankCommand::Trim {
            target_bytes: bytes_before - a_bytes,
            reason: BankTrimReason::MemoryPressureWarning,
            clear_mlx_cache: true,
        });
        assert_eq!(
            answer,
            BankAnswer::Trimmed {
                reason: BankTrimReason::MemoryPressureWarning,
                entries: 1,
                bytes_before,
                bytes_after: b_bytes + c_bytes,
                protected_entries: 0,
                ssd_writes_cancelled: 0,
                ssd_error: None,
                cache_cleared: true,
                cache_error: None,
            }
        );
        let report = bank.report();
        assert_eq!(report.entries.len(), 2);
        assert_eq!(report.entries[0].session_id.as_deref(), Some("c"));
        assert_eq!(report.entries[1].session_id.as_deref(), Some("b"));
        assert_eq!(report.stats.bytes, b_bytes + c_bytes);
        assert_eq!(report.stats.evicted, 1);

        // Under target nothing goes, and a false clear flag stays false.
        let answer = bank.command(BankCommand::Trim {
            target_bytes: 1 << 30,
            reason: BankTrimReason::DynamicCeiling,
            clear_mlx_cache: false,
        });
        assert_eq!(
            answer,
            BankAnswer::Trimmed {
                reason: BankTrimReason::DynamicCeiling,
                entries: 0,
                bytes_before: b_bytes + c_bytes,
                bytes_after: b_bytes + c_bytes,
                protected_entries: 0,
                ssd_writes_cancelled: 0,
                ssd_error: None,
                cache_cleared: false,
                cache_error: None,
            }
        );

        // Target zero drops the rest.
        let answer = bank.command(BankCommand::Trim {
            target_bytes: 0,
            reason: BankTrimReason::AllocationFailure,
            clear_mlx_cache: false,
        });
        assert_eq!(
            answer,
            BankAnswer::Trimmed {
                reason: BankTrimReason::AllocationFailure,
                entries: 2,
                bytes_before: b_bytes + c_bytes,
                bytes_after: 0,
                protected_entries: 0,
                ssd_writes_cancelled: 0,
                ssd_error: None,
                cache_cleared: false,
                cache_error: None,
            }
        );
        let report = bank.report();
        assert!(report.entries.is_empty());
        assert_eq!(report.stats.evicted, 3);
    }
}
