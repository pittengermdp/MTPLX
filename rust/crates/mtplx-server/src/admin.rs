//! What the session admin routes and the snapshot's session fields read.
//! The session bank (phase 4) lives on the engine thread, so each answer
//! may wait on it: the methods return boxed futures, which keeps the trait
//! usable as `Arc<dyn SessionAdmin>`. [`NoSessionBank`] answers Python's
//! shapes for a server that keeps no bank.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, PoisonError, Weak};

use serde_json::{Value, json};

use crate::AppState;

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

/// The engine's session bank, as far as the engine reports it: the bank's
/// numbers from its status, the sessions the server remembers committing.
/// The engine has no operation yet to clear entries or archive its SSD
/// tier, so those answers say so instead of claiming a clear.
pub(crate) struct BankAdmin {
    /// Weak: the state holds its admin.
    state: Weak<AppState>,
}

impl BankAdmin {
    /// The admin of `state`'s bank.
    pub(crate) fn new(state: &Arc<AppState>) -> Self {
        Self {
            state: Arc::downgrade(state),
        }
    }

    /// The bank's numbers and the remembered sessions, now.
    fn read(&self) -> Option<(mtplx_engine::BankStats, Vec<(String, usize)>)> {
        let state = self.state.upgrade()?;
        let bank = state.backend.status().session_bank.unwrap_or_default();
        let sessions = state
            .sessions
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .list();
        Some((bank, sessions))
    }
}

/// What a clear answers while the engine cannot clear its bank.
const NO_CLEAR: &str = "the Rust engine cannot clear its session bank yet";

impl SessionAdmin for BankAdmin {
    fn sessions(&self) -> AdminFuture<'_> {
        Box::pin(async move {
            let Some((stats, sessions)) = self.read() else {
                return NoSessionBank.sessions().await;
            };
            let rows: Vec<Value> = sessions
                .iter()
                .map(
                    |(session_id, tokens)| json!({"session_id": session_id, "token_count": tokens}),
                )
                .collect();
            json!({
                "sessions": rows,
                "count": rows.len(),
                "session_bank": {
                    "entries": stats.entries,
                    "total_nbytes": stats.bytes,
                    "held_nbytes": stats.bytes,
                    "hits": stats.hits,
                    "misses": stats.misses,
                    "evicted": stats.evicted,
                    "prefixes": [],
                    "eviction_log": [],
                },
                "last_prefix_diagnostic": null,
            })
        })
    }

    fn clear_session(&self, session_id: String) -> AdminFuture<'_> {
        Box::pin(async move {
            let existed = self
                .read()
                .is_some_and(|(_, sessions)| sessions.iter().any(|(id, _)| *id == session_id));
            json!({
                "session_id": session_id,
                "existed": existed,
                "bank_entries_cleared": 0,
                "reason": NO_CLEAR,
            })
        })
    }

    fn clear_cache(&self) -> AdminFuture<'_> {
        Box::pin(async {
            json!({"ok": false, "sessions_cleared": 0, "bank_entries_cleared": 0, "reason": NO_CLEAR})
        })
    }

    fn ssd_stats(&self) -> AdminFuture<'_> {
        Box::pin(async move {
            match self.read().and_then(|(stats, _)| stats.ssd) {
                Some(ssd) => {
                    let mut answer = serde_json::to_value(ssd).unwrap_or_else(|_| json!({}));
                    answer["enabled"] = json!(true);
                    answer
                }
                None => json!({"enabled": false}),
            }
        })
    }

    fn ssd_archive(&self) -> AdminFuture<'_> {
        Box::pin(async {
            json!({"archived": false, "reason": "the Rust engine cannot archive its SSD tier yet"})
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;

    use super::{NoSessionBank, SessionAdmin};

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
}
