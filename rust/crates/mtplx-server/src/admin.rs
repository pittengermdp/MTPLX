//! What the session admin routes and the snapshot's session fields read.
//! The session bank (phase 4) lives on the engine thread, so each answer
//! may wait on it: the methods return boxed futures, which keeps the trait
//! usable as `Arc<dyn SessionAdmin>`. [`NoSessionBank`] answers Python's
//! shapes for a server that keeps no bank.

use std::collections::BTreeSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, PoisonError, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mtplx_engine::{
    BankAnswer, BankCommand, BankEntryReport, BankReport, LastLookup, SsdDescription, SsdStats,
};
use serde_json::{Value, json};

use crate::AppState;
use crate::banking::SessionMeta;

/// One admin answer, on its way.
pub type AdminFuture<'a> = Pin<Box<dyn Future<Output = Value> + Send + 'a>>;

/// The session bank as the admin routes see it.
pub trait SessionAdmin: Send + Sync {
    /// `GET /admin/sessions`: `{sessions, count, session_bank,
    /// last_prefix_diagnostic}`. The snapshot shows the same answer without
    /// `last_prefix_diagnostic`, and its `session_bank` beside it.
    fn sessions(&self) -> AdminFuture<'_>;

    /// `POST /admin/sessions/{session_id}/clear`: `{session_id, existed,
    /// bank_entries_cleared}`.
    fn clear_session(&self, session_id: String) -> AdminFuture<'_>;

    /// `POST /admin/cache/clear`: what was cleared.
    fn clear_cache(&self) -> AdminFuture<'_>;

    /// `GET /admin/cache/ssd`: the SSD tier's stats, `{enabled: false}`
    /// without one.
    fn ssd_stats(&self) -> AdminFuture<'_>;

    /// `POST /admin/cache/ssd/archive`: what the archive did (the route
    /// adds `ram_cache_unchanged`).
    fn ssd_archive(&self) -> AdminFuture<'_>;

    /// The snapshot's session fields: [`SessionAdmin::sessions`]'s answer. A
    /// bank may build it from what the engine last published instead of
    /// asking it, since the snapshot is polled several times a second.
    fn snapshot_sessions(&self) -> AdminFuture<'_> {
        self.sessions()
    }
}

/// A server without a session bank: Python's answers when there is nothing
/// to list or clear.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoSessionBank;

/// An empty bank's `session_bank` object.
fn empty_bank() -> Value {
    json!({"entries": 0, "total_nbytes": 0, "held_nbytes": 0, "hits": 0, "prefixes": [], "eviction_log": []})
}

impl SessionAdmin for NoSessionBank {
    fn sessions(&self) -> AdminFuture<'_> {
        Box::pin(async {
            json!({
                "sessions": [],
                "count": 0,
                "session_bank": empty_bank(),
                "last_prefix_diagnostic": null,
            })
        })
    }

    fn clear_session(&self, session_id: String) -> AdminFuture<'_> {
        Box::pin(async move {
            json!({"session_id": session_id, "existed": false, "bank_entries_cleared": 0})
        })
    }

    fn clear_cache(&self) -> AdminFuture<'_> {
        Box::pin(async { json!({"ok": true, "sessions_cleared": 0, "bank_entries_cleared": 0}) })
    }

    fn ssd_stats(&self) -> AdminFuture<'_> {
        Box::pin(async { json!({"enabled": false}) })
    }

    fn ssd_archive(&self) -> AdminFuture<'_> {
        Box::pin(async { json!({"archived": false, "reason": "ssd_cache_disabled"}) })
    }
}

/// `at` as Unix seconds; `0.0` when it falls before the epoch.
fn unix_s(at: SystemTime) -> f64 {
    at.duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// What the bank did for its last lookup: the union of the keys the Swift
/// app reads from Python's two diagnostic paths.
fn diagnostic(lookup: &LastLookup) -> Value {
    let reason = if lookup.best_session_id.is_none() {
        "no_existing_session_prefix"
    } else if lookup.exact_prefix_match {
        "exact_prefix_match"
    } else {
        "prefix_divergence_at_token"
    };
    json!({
        "prompt_len": lookup.prompt_len,
        "session_id": lookup.best_session_id,
        "request_session_id": lookup.session_id,
        "stored_prefix_len": lookup.best_prefix_len,
        "best_session_id": lookup.best_session_id,
        "best_prefix_len": lookup.best_prefix_len,
        "common_prefix_tokens": lookup.common_prefix_tokens,
        "matched_prefix_len": lookup.common_prefix_tokens,
        "nearest_boundary_tokens": lookup.cached_tokens,
        "new_prefill_tokens": lookup.new_prefill_tokens,
        "divergence_at_token": lookup.divergence_at_token,
        "exact_prefix_match": lookup.exact_prefix_match,
        "hit": lookup.hit,
        "miss_reason": lookup.miss_reason,
        "reason": reason,
        "cache_source": lookup.source,
        "restore_seconds": lookup.restore_seconds,
    })
}

/// The SSD tier's stats, as Python's cold-tier object, with the store's
/// own description when a command ran one.
fn ssd_object(stats: &SsdStats, report: &BankReport, ssd: Option<&SsdDescription>) -> Value {
    let dir = ssd
        .map(|description| description.dir.as_str())
        .or(report.ssd_dir.as_deref())
        .unwrap_or("");
    let mut answer = json!({
        "enabled": true,
        "mode": if report.ssd_write_only { "write_only" } else { "on" },
        "restorable": !report.ssd_write_only,
        "dir": dir,
        "max_bytes": stats.cap,
        "effective_max_bytes": stats.cap,
        "entries": stats.entries,
        "bytes": stats.bytes,
        "physical_bytes": stats.bytes,
        "logical_bytes": stats.bytes,
        "block_size": 256,
        "writes_enqueued": stats.staged,
        "writes_completed": stats.written,
        "write_failures": stats.failed,
        "writes_dropped": stats.dropped,
        "skipped_too_short": stats.skipped_short,
        "min_prefix_tokens": stats.min_prefix_tokens,
        "restore_hits": stats.hits,
        "busy_skips": stats.busy_skips,
        "writer_queue_depth": stats.pending,
        "last_error": stats.last_error,
    });
    if let Some(description) = ssd {
        answer["sessions"] = json!(description.sessions);
        answer["entries_without_session"] = json!(description.entries_without_session);
        answer["disk_free_bytes"] = json!(description.disk_free_bytes);
    }
    answer
}

/// The bank's cold tier: the SSD object when the tier has stats, else
/// disabled, with the reason it did not open when there is one.
fn cold_tier(report: &BankReport, ssd: Option<&SsdDescription>) -> Value {
    report.stats.ssd.as_ref().map_or_else(
        || {
            let mut answer = json!({"enabled": false});
            if let Some(error) = &report.stats.ssd_error {
                answer["error"] = json!(error);
            }
            answer
        },
        |stats| ssd_object(stats, report, ssd),
    )
}

/// One bank entry, as Python's prefix row.
fn prefix_row(entry: &BankEntryReport) -> Value {
    json!({
        "session_id": entry.session_id,
        "prefix_len": entry.tokens,
        "prompt_len": entry.prompt_len,
        "checkpoints": entry.checkpoints,
        "hits": 0,
        "cumulative_hits": 0,
        "nbytes": entry.bytes,
        "held_nbytes": entry.bytes,
        "created_at_s": entry.created_unix_s,
        "last_access_s": entry.last_access_unix_s,
        "has_live_ref": false,
    })
}

/// The bank's own object: its budgets, its numbers, its entries and its
/// cold tier.
pub(crate) fn session_bank(report: &BankReport, ssd: Option<&SsdDescription>) -> Value {
    let ssd_hits = report.stats.ssd.as_ref().map_or(0, |stats| stats.hits);
    let lookup = report.last_lookup.as_ref();
    let effective_max_bytes = report
        .stats
        .dynamic_ceiling_bytes
        .map_or(report.limits.max_bytes, |ceiling| {
            report.limits.max_bytes.min(ceiling)
        });
    let active_sessions: Vec<String> = report
        .entries
        .iter()
        .filter_map(|entry| entry.session_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    json!({
        "max_entries": report.limits.max_entries,
        "max_bytes": report.limits.max_bytes,
        "effective_max_bytes": effective_max_bytes,
        "dynamic_ceiling_bytes": report.stats.dynamic_ceiling_bytes,
        "dynamic_ceiling_errors": report.stats.dynamic_ceiling_errors,
        "active_pin_ttl_s": report.stats.active_pin_ttl_s,
        "per_session_max_bytes": report.limits.per_session_max_bytes,
        "per_session_max_entries": report.limits.per_session_max_entries,
        "idle_ttl_s": report.limits.idle_ttl_s,
        "entries": report.stats.entries,
        "total_nbytes": report.stats.bytes,
        "held_nbytes": report.stats.bytes,
        "lease_nbytes": 0,
        "hits": report.stats.hits,
        "cumulative_hits": report.stats.hits,
        "ram_hits": report.stats.hits.saturating_sub(ssd_hits),
        "ssd_hits": ssd_hits,
        "misses": report.stats.misses,
        "evicted": report.stats.evicted,
        "last_miss_reason": lookup.and_then(|lookup| lookup.miss_reason.clone()),
        "last_restore_source": lookup
            .filter(|lookup| lookup.hit)
            .map(|lookup| lookup.source.clone()),
        "last_ssd_restore_s": lookup
            .filter(|lookup| lookup.hit && lookup.source == "ssd")
            .map(|lookup| lookup.restore_seconds),
        "last_prefix_diagnostic": lookup.map(diagnostic),
        "active_sessions": active_sessions,
        "cold_tier": cold_tier(report, ssd),
        "prefixes": report.entries.iter().map(prefix_row).collect::<Vec<_>>(),
        "eviction_log": [],
    })
}

/// One `/admin/sessions` row: what the server knows of the session beside
/// the entries the bank holds for it. `None` when an idle session with no
/// entry is past its TTL; the row's last access comes back for sorting.
fn session_row(
    report: &BankReport,
    session_id: &str,
    known: &[(String, SessionMeta)],
    now: SystemTime,
) -> Option<(f64, Value)> {
    let own: Vec<&BankEntryReport> = report
        .entries
        .iter()
        .filter(|entry| entry.session_id.as_deref() == Some(session_id))
        .collect();
    let meta = known
        .iter()
        .find(|(id, _)| id == session_id)
        .map(|(_, meta)| meta);
    let idle = own.is_empty()
        && report.limits.idle_ttl_s.is_some_and(|ttl| {
            meta.is_some_and(|meta| {
                now.duration_since(meta.last_access)
                    .is_ok_and(|idle_for| idle_for.as_secs_f64() > ttl)
            })
        });
    if idle {
        return None;
    }
    let bytes: u64 = own.iter().map(|entry| entry.bytes).sum();
    let prefix_len = own.iter().map(|entry| entry.tokens).max().unwrap_or(0);
    let created_at_s = meta
        .map(|meta| unix_s(meta.created))
        .or_else(|| {
            own.iter()
                .map(|entry| entry.created_unix_s)
                .min_by(f64::total_cmp)
        })
        .unwrap_or_else(|| unix_s(now));
    let meta_access = meta.map(|meta| unix_s(meta.last_access));
    let newest_own = own
        .iter()
        .map(|entry| entry.last_access_unix_s)
        .max_by(f64::total_cmp);
    let last_access_s = meta_access
        .into_iter()
        .chain(newest_own)
        .fold(0.0, f64::max);
    let bank_entries = own.len();
    let mut boundaries = own;
    boundaries.sort_by_key(|entry| entry.tokens);
    let boundaries: Vec<Value> = boundaries
        .iter()
        .map(|entry| {
            json!({
                "kind": "assistant_end",
                "token_len": entry.tokens,
                "prompt_len": entry.prompt_len,
                "checkpoints": entry.checkpoints,
                "nbytes": entry.bytes,
                "held_nbytes": entry.bytes,
                "created_at_s": entry.created_unix_s,
                "last_access_s": entry.last_access_unix_s,
            })
        })
        .collect();
    let mut row = json!({
        "session_id": session_id,
        "prefix_len": prefix_len,
        "bytes": bytes,
        "created_at_s": created_at_s,
        "last_access_s": last_access_s,
        "last_commit_s": meta.and_then(|meta| meta.last_commit).map(unix_s),
        "revision": meta.map_or(0, |meta| meta.revision),
        "turn_prompt_lens": meta.map_or_else(Vec::new, |meta| meta.turn_prompt_lens.clone()),
        "in_flight": false,
        "in_flight_started_s": null,
        "last_cache_miss_reason": meta.and_then(|meta| meta.last_miss_reason.clone()),
        "last_restore_mode": meta
            .map_or_else(|| "cold".to_owned(), |meta| meta.last_restore_mode.clone()),
        "pending_postcommit": false,
        "bank_entries": bank_entries,
        "boundaries": boundaries,
    });
    if bytes > 0 {
        row["held_nbytes"] = json!(bytes);
    }
    if let Some(hits) = meta.map(|meta| meta.hits).filter(|hits| *hits > 0) {
        row["hits"] = json!(hits);
        row["cumulative_hits"] = json!(hits);
    }
    Some((last_access_s, row))
}

/// One row per session the server knows or the bank holds an entry for,
/// most recently accessed first.
fn session_rows(
    report: &BankReport,
    known: &[(String, SessionMeta)],
    now: SystemTime,
) -> Vec<Value> {
    let mut sessions: BTreeSet<String> = known.iter().map(|(id, _)| id.clone()).collect();
    sessions.extend(
        report
            .entries
            .iter()
            .filter_map(|entry| entry.session_id.clone()),
    );
    let mut rows: Vec<(f64, Value)> = sessions
        .iter()
        .filter_map(|session_id| session_row(report, session_id, known, now))
        .collect();
    rows.sort_by(|(a, _), (b, _)| b.total_cmp(a));
    rows.into_iter().map(|(_, row)| row).collect()
}

/// `GET /admin/sessions`'s answer: the rows, the bank's object and the
/// last lookup's diagnosis.
fn sessions_answer(
    report: &BankReport,
    ssd: Option<&SsdDescription>,
    known: &[(String, SessionMeta)],
    now: SystemTime,
) -> Value {
    let rows = session_rows(report, known, now);
    let count = rows.len();
    json!({
        "sessions": rows,
        "count": count,
        "session_bank": session_bank(report, ssd),
        "last_prefix_diagnostic": report.last_lookup.as_ref().map(diagnostic),
    })
}

/// `POST /admin/sessions/{id}/clear`'s answer: what the bank gave up, and
/// whether the session was known, from the server's side or the bank's.
fn clear_answer(session_id: &str, forgotten: bool, answer: &BankAnswer) -> Value {
    match answer {
        BankAnswer::SessionCleared {
            ram_entries,
            ssd_entries,
            ssd_writes_cancelled,
            ssd_error,
        } => {
            let mut value = json!({
                "session_id": session_id,
                "existed": forgotten
                    || *ram_entries > 0
                    || ssd_entries.is_some_and(|entries| entries > 0),
                "bank_entries_cleared": ram_entries,
            });
            if ssd_entries.is_some_and(|entries| entries > 0) {
                value["ssd_entries_cleared"] = json!(ssd_entries);
            }
            if *ssd_writes_cancelled > 0 {
                value["ssd_writes_cancelled"] = json!(ssd_writes_cancelled);
            }
            if let Some(error) = ssd_error {
                value["ssd_error"] = json!(error);
            }
            value
        }
        _ => json!({
            "session_id": session_id,
            "existed": forgotten,
            "bank_entries_cleared": 0,
        }),
    }
}

/// `POST /admin/cache/clear`'s answer: what the bank and the MLX cache
/// gave up, beside the sessions the server forgot.
fn cache_clear_answer(sessions_cleared: usize, answer: &BankAnswer) -> Value {
    match answer {
        BankAnswer::CacheCleared {
            ram_entries,
            ssd_writes_cancelled,
            mlx_cache,
        } => json!({
            "ok": true,
            "sessions_cleared": sessions_cleared,
            "bank_entries_cleared": ram_entries,
            "quiesced": {
                "postcommits_aborted": 0,
                "ssd_writes_cancelled": ssd_writes_cancelled,
                "cold_tier_flushed": false,
            },
            "mlx_cache_cleanup": {
                "cleared": mlx_cache.cleared,
                "reason": mlx_cache.reason,
                "trigger": "admin_cache_clear",
                "live_decoding_count": mlx_cache.live_decoding_count,
            },
            "peak_memory_reset": mlx_cache.peak_memory_reset,
        }),
        _ => json!({
            "ok": true,
            "sessions_cleared": sessions_cleared,
            "bank_entries_cleared": 0,
        }),
    }
}

/// `GET /admin/cache/ssd`'s answer: the cold tier's object, or disabled
/// for an answer that is not a report.
fn ssd_answer(answer: &BankAnswer) -> Value {
    match answer {
        BankAnswer::Report { report, ssd } => cold_tier(report, ssd.as_ref()),
        _ => json!({"enabled": false}),
    }
}

/// `POST /admin/cache/ssd/archive`'s answer: where the store went, or why
/// it could not.
fn archive_answer(answer: &BankAnswer) -> Value {
    match answer {
        BankAnswer::Archived(Ok(archived)) => json!({
            "archived": true,
            "archive_path": archived.archive_path,
            "active_dir": archived.active_dir,
        }),
        BankAnswer::Archived(Err(reason)) if reason == "ssd_cache_disabled" => {
            json!({"archived": false, "reason": reason})
        }
        BankAnswer::Archived(Err(error)) => json!({
            "archived": false,
            "reason": "ssd_cache_archive_failed",
            "error": error,
        }),
        _ => json!({"archived": false, "reason": "ssd_cache_disabled"}),
    }
}

/// The engine's session bank, as the admin routes see it: each answer runs
/// a bank command on the backend, off the async runtime, in Python's shapes.
pub(crate) struct BankAdmin {
    /// Weak: the state holds its admin.
    state: Weak<AppState>,
}

/// How long a bank command may take before the admin gives up on it.
const BANK_TIMEOUT: Duration = Duration::from_secs(30);

impl BankAdmin {
    /// The admin of `state`'s bank.
    pub(crate) fn new(state: &Arc<AppState>) -> Self {
        Self {
            state: Arc::downgrade(state),
        }
    }

    /// Run `command` on the backend's bank on a blocking thread.
    async fn ask(&self, command: BankCommand) -> Result<(Arc<AppState>, BankAnswer), String> {
        let Some(state) = self.state.upgrade() else {
            return Err("the server is shutting down".to_owned());
        };
        let backend = Arc::clone(&state.backend);
        let result = tokio::task::spawn_blocking(move || backend.bank(command, BANK_TIMEOUT)).await;
        match result {
            Ok(answer) => answer
                .map(|answer| (state, answer))
                .map_err(|error| error.to_string()),
            Err(error) => Err(error.to_string()),
        }
    }
}

impl SessionAdmin for BankAdmin {
    fn sessions(&self) -> AdminFuture<'_> {
        Box::pin(async move {
            match self.ask(BankCommand::Report).await {
                Ok((state, BankAnswer::Report { report, ssd })) => {
                    let rows = state
                        .sessions
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .rows();
                    sessions_answer(&report, ssd.as_ref(), &rows, SystemTime::now())
                }
                Ok(_) => NoSessionBank.sessions().await,
                Err(error) => {
                    let mut answer = NoSessionBank.sessions().await;
                    answer["error"] = json!(error);
                    answer
                }
            }
        })
    }

    fn snapshot_sessions(&self) -> AdminFuture<'_> {
        Box::pin(async move {
            let Some(state) = self.state.upgrade() else {
                return NoSessionBank.sessions().await;
            };
            let status = state.backend.status();
            let rows = state
                .sessions
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .rows();
            let report = match status.bank_report {
                Some(report) => report,
                None => BankReport {
                    stats: status.session_bank.unwrap_or_default(),
                    ..BankReport::default()
                },
            };
            sessions_answer(&report, None, &rows, SystemTime::now())
        })
    }

    fn clear_session(&self, session_id: String) -> AdminFuture<'_> {
        Box::pin(async move {
            match self
                .ask(BankCommand::ClearSession(session_id.clone()))
                .await
            {
                Ok((state, answer)) => {
                    let forgotten = state
                        .sessions
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .forget(&session_id);
                    clear_answer(&session_id, forgotten, &answer)
                }
                Err(error) => json!({
                    "session_id": session_id,
                    "existed": false,
                    "bank_entries_cleared": 0,
                    "error": error,
                }),
            }
        })
    }

    fn clear_cache(&self) -> AdminFuture<'_> {
        Box::pin(async move {
            match self.ask(BankCommand::ClearAll).await {
                Ok((state, answer)) => {
                    let sessions_cleared = state
                        .sessions
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .clear();
                    cache_clear_answer(sessions_cleared, &answer)
                }
                Err(error) => json!({
                    "ok": false,
                    "sessions_cleared": 0,
                    "bank_entries_cleared": 0,
                    "error": error,
                }),
            }
        })
    }

    fn ssd_stats(&self) -> AdminFuture<'_> {
        Box::pin(async move {
            match self.ask(BankCommand::Report).await {
                Ok((_state, answer)) => ssd_answer(&answer),
                Err(error) => json!({"enabled": false, "error": error}),
            }
        })
    }

    fn ssd_archive(&self) -> AdminFuture<'_> {
        Box::pin(async move {
            match self.ask(BankCommand::ArchiveSsd).await {
                Ok((_state, answer)) => archive_answer(&answer),
                Err(error) => json!({
                    "archived": false,
                    "reason": "engine_unavailable",
                    "error": error,
                }),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use mtplx_engine::{
        BankAnswer, BankEntryReport, BankLimits, BankReport, BankStats, LastLookup,
        MlxCacheCleanup, SsdArchived, SsdDescription, SsdStats,
    };
    use serde_json::{Value, json};

    use super::{
        NoSessionBank, SessionAdmin, archive_answer, cache_clear_answer, clear_answer,
        session_rows, sessions_answer, ssd_answer,
    };
    use crate::banking::SessionMeta;

    const SHAPES: &str = include_str!("../../../tools/contract/admin-shapes.json");

    /// Without a bank every answer is Python's empty one, through the trait
    /// object the server holds.
    #[tokio::test]
    async fn without_a_bank_the_answers_are_empty() {
        let admin: Arc<dyn SessionAdmin> = Arc::new(NoSessionBank);
        let sessions = admin.sessions().await;
        assert_eq!(sessions["count"], 0);
        assert_eq!(sessions["sessions"], json!([]));
        assert_eq!(sessions["session_bank"]["entries"], 0);
        assert!(sessions["last_prefix_diagnostic"].is_null());
        assert_eq!(
            admin.clear_session("abc".into()).await,
            json!({"session_id": "abc", "existed": false, "bank_entries_cleared": 0})
        );
        assert_eq!(admin.clear_cache().await["sessions_cleared"], 0);
        assert_eq!(admin.ssd_stats().await, json!({"enabled": false}));
        assert_eq!(admin.ssd_archive().await["reason"], "ssd_cache_disabled");
    }

    /// The shape the contract names `name`, from the Python server's keys.
    fn shape(name: &str) -> Value {
        let file: Value = serde_json::from_str(SHAPES).expect("the contract's shapes parse");
        file["shapes"][name].clone()
    }

    /// The pointers of `shape` whose `value` is missing or not one of the
    /// shape's types.
    fn shape_errors(value: &Value, shape: &Value) -> Vec<String> {
        let Some(fields) = shape.as_object() else {
            return Vec::new();
        };
        let mut errors = Vec::new();
        for (pointer, types) in fields {
            let Some(types) = types.as_str() else {
                continue;
            };
            let Some(target) = value.pointer(pointer) else {
                errors.push(format!("{pointer}: missing"));
                continue;
            };
            let kind = match target {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(_) => "number",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
                Value::String(_) => "string",
            };
            if !types.split('|').any(|allowed| allowed == kind) {
                errors.push(format!("{pointer}: {kind}, wanted {types}"));
            }
        }
        errors
    }

    /// `value` answers every key `name`'s shape names.
    fn assert_shape(value: &Value, name: &str) {
        let errors = shape_errors(value, &shape(name));
        assert!(errors.is_empty(), "{name}: {errors:?}");
    }

    /// A bank with two entries for `a` (40 and 20 tokens), one entry without
    /// a session, an SSD tier that served one restore, and a last lookup
    /// for `a`.
    fn bank_report() -> BankReport {
        BankReport {
            stats: BankStats {
                entries: 3,
                bytes: 6500,
                hits: 4,
                misses: 1,
                ssd: Some(SsdStats {
                    hits: 1,
                    cap: 1 << 30,
                    ..SsdStats::default()
                }),
                ..BankStats::default()
            },
            limits: BankLimits {
                max_entries: 64,
                max_bytes: 1 << 34,
                per_session_max_bytes: 1 << 32,
                per_session_max_entries: 3,
                idle_ttl_s: None,
            },
            entries: vec![
                BankEntryReport {
                    session_id: Some("a".to_owned()),
                    tokens: 40,
                    prompt_len: 30,
                    checkpoints: vec![30],
                    bytes: 4000,
                    created_unix_s: 100.0,
                    last_access_unix_s: 200.0,
                },
                BankEntryReport {
                    session_id: Some("a".to_owned()),
                    tokens: 20,
                    prompt_len: 10,
                    checkpoints: vec![10],
                    bytes: 2000,
                    created_unix_s: 50.0,
                    last_access_unix_s: 150.0,
                },
                BankEntryReport {
                    session_id: None,
                    tokens: 5,
                    prompt_len: 5,
                    checkpoints: Vec::new(),
                    bytes: 500,
                    created_unix_s: 20.0,
                    last_access_unix_s: 20.0,
                },
            ],
            last_lookup: Some(LastLookup {
                prompt_len: 30,
                session_id: "a".to_owned(),
                hit: true,
                miss_reason: None,
                cached_tokens: 20,
                new_prefill_tokens: 10,
                source: "ram".to_owned(),
                restore_seconds: 0.5,
                best_session_id: Some("a".to_owned()),
                best_prefix_len: 20,
                common_prefix_tokens: 20,
                divergence_at_token: None,
                exact_prefix_match: true,
            }),
            ssd_dir: Some("/tmp/ssd".to_owned()),
            ssd_write_only: false,
        }
    }

    /// A meta for a session last accessed at `last_access`.
    fn meta(last_access: SystemTime) -> SessionMeta {
        SessionMeta {
            created: last_access,
            last_access,
            last_commit: None,
            revision: 0,
            turn_prompt_lens: Vec::new(),
            hits: 0,
            last_miss_reason: None,
            last_restore_mode: "cold".to_owned(),
        }
    }

    /// Every answer the routes give has the shape the Python server and the
    /// app read, field for field.
    #[test]
    fn answers_have_the_python_shapes() {
        let now = SystemTime::now();
        let report = bank_report();
        let ssd = SsdDescription {
            dir: "/tmp/ssd".to_owned(),
            sessions: 2,
            entries_without_session: 1,
            disk_free_bytes: Some(1 << 40),
        };
        let known = vec![(
            "a".to_owned(),
            SessionMeta {
                created: UNIX_EPOCH,
                last_access: UNIX_EPOCH + Duration::from_secs(200),
                last_commit: Some(UNIX_EPOCH + Duration::from_secs(100)),
                revision: 2,
                turn_prompt_lens: vec![10, 30],
                hits: 3,
                last_miss_reason: None,
                last_restore_mode: "reference_lease".to_owned(),
            },
        )];
        let answer = sessions_answer(&report, Some(&ssd), &known, now);
        assert_shape(&answer, "sessions");
        assert_shape(&answer["session_bank"], "session_bank");
        for row in answer["sessions"].as_array().expect("the rows") {
            assert_shape(row, "session_row");
        }
        for prefix in answer["session_bank"]["prefixes"]
            .as_array()
            .expect("the prefixes")
        {
            assert_shape(prefix, "prefix_row");
        }
        assert_shape(&answer["last_prefix_diagnostic"], "prefix_diagnostic");
        assert_eq!(answer["count"], 1);
        let row = &answer["sessions"][0];
        assert_eq!(row["prefix_len"], 40);
        assert_eq!(row["bytes"], 6000);
        let boundaries = row["boundaries"].as_array().expect("the boundaries");
        assert_eq!(boundaries.len(), 2);
        assert_eq!(boundaries[0]["token_len"], 20);
        assert_eq!(boundaries[1]["token_len"], 40);
        assert_eq!(answer["session_bank"]["ssd_hits"], 1);
        assert_eq!(answer["session_bank"]["ram_hits"], report.stats.hits - 1);

        let ssd_state = ssd_answer(&BankAnswer::Report {
            report: Box::new(report),
            ssd: Some(ssd),
        });
        assert_shape(&ssd_state, "ssd_enabled");

        let cleared = clear_answer(
            "a",
            true,
            &BankAnswer::SessionCleared {
                ram_entries: 2,
                ssd_entries: Some(1),
                ssd_writes_cancelled: 0,
                ssd_error: None,
            },
        );
        assert_shape(&cleared, "clear_known");
        assert_eq!(cleared["existed"], true);
        assert_eq!(cleared["ssd_entries_cleared"], 1);

        let cache = cache_clear_answer(
            1,
            &BankAnswer::CacheCleared {
                ram_entries: 3,
                ssd_writes_cancelled: 0,
                mlx_cache: MlxCacheCleanup {
                    cleared: true,
                    reason: "admin_cache_clear".to_owned(),
                    live_decoding_count: 0,
                    peak_memory_reset: true,
                },
            },
        );
        assert_shape(&cache, "cache_clear");

        // The route adds `ram_cache_unchanged`; the answer itself stops
        // before it.
        let done = archive_answer(&BankAnswer::Archived(Ok(SsdArchived {
            archive_path: "/tmp/archive".to_owned(),
            active_dir: "/tmp/ssd".to_owned(),
        })));
        let mut archive_done = shape("archive_done");
        archive_done
            .as_object_mut()
            .expect("the shape")
            .remove("/ram_cache_unchanged");
        let errors = shape_errors(&done, &archive_done);
        assert!(errors.is_empty(), "archive_done: {errors:?}");

        let refused = archive_answer(&BankAnswer::Archived(Err("ssd_cache_disabled".to_owned())));
        let mut archive_refused = shape("archive_refused");
        archive_refused
            .as_object_mut()
            .expect("the shape")
            .remove("/ram_cache_unchanged");
        let errors = shape_errors(&refused, &archive_refused);
        assert!(errors.is_empty(), "archive_refused: {errors:?}");
    }

    /// An unknown session clears as Python's three keys: nothing existed,
    /// nothing cleared.
    #[test]
    fn an_unknown_session_clears_as_python_does() {
        assert_eq!(
            clear_answer(
                "unknown",
                false,
                &BankAnswer::SessionCleared {
                    ram_entries: 0,
                    ssd_entries: Some(0),
                    ssd_writes_cancelled: 0,
                    ssd_error: None,
                }
            ),
            json!({"session_id": "unknown", "existed": false, "bank_entries_cleared": 0})
        );
    }

    /// A known session with no entry past its idle TTL is not listed; one
    /// recently accessed is, with zero bytes.
    #[test]
    fn idle_sessions_without_entries_are_not_listed() {
        let now = SystemTime::now();
        let report = BankReport {
            limits: BankLimits {
                idle_ttl_s: Some(60.0),
                ..BankLimits::default()
            },
            ..BankReport::default()
        };
        let known = vec![
            ("idle".to_owned(), meta(now - Duration::from_secs(120))),
            ("fresh".to_owned(), meta(now - Duration::from_secs(10))),
        ];
        let rows = session_rows(&report, &known, now);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["session_id"], "fresh");
        assert_eq!(rows[0]["bytes"], 0);
    }
}
