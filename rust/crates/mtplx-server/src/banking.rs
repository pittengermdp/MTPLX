//! The session bank's part of a chat request: which session it runs in (the
//! Python server's rules, in [`crate::session`]), whether it leaves the bank
//! alone (a background task, `x-mtplx-cache-mode: bypass`), and the
//! `mtplx_stats` fields and `usage.prompt_tokens_details` the Python server
//! reports.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::SystemTime;

use axum::http::HeaderMap;
use mtplx_engine::{Identity, SessionKey, SessionOutcome};
use serde_json::{Value, json};

use crate::session::{self, BodyIds};

/// Sessions whose committed tokens the server remembers.
const REMEMBERED_SESSIONS: usize = 1024;

/// What the server knows about one session, for the admin routes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SessionMeta {
    /// When a request first ended in the session.
    pub(crate) created: SystemTime,
    /// When a request in the session last ended.
    pub(crate) last_access: SystemTime,
    /// When a turn last committed, if any.
    pub(crate) last_commit: Option<SystemTime>,
    /// Turns committed.
    pub(crate) revision: u64,
    /// Each committed turn's prompt length, oldest first, the last 64.
    pub(crate) turn_prompt_lens: Vec<usize>,
    /// Requests the bank restored.
    pub(crate) hits: u64,
    /// Why the last lookup missed; `None` after a hit.
    pub(crate) last_miss_reason: Option<String>,
    /// The last restore's mode: cold, clone or `reference_lease`.
    pub(crate) last_restore_mode: String,
}

/// What the server remembers between requests for the bank.
#[derive(Default)]
pub(crate) struct Sessions {
    /// The prompt and reply ids each session committed last.
    committed: HashMap<String, Vec<i64>>,
    /// Sessions in the order they last committed, oldest first.
    order: VecDeque<String>,
    /// What the server knows about each session it has seen.
    meta: HashMap<String, SessionMeta>,
    /// The system prompt of the last request that was not a background
    /// task.
    main_system: Option<String>,
}

impl Sessions {
    /// Move `session` to the back of the order, and forget the sessions that
    /// fall off its front.
    fn bump(&mut self, session: &str) {
        self.order.retain(|known| known != session);
        self.order.push_back(session.to_owned());
        while self.order.len() > REMEMBERED_SESSIONS {
            if let Some(oldest) = self.order.pop_front() {
                self.committed.remove(&oldest);
                self.meta.remove(&oldest);
            }
        }
    }

    fn remember(&mut self, session: &str, tokens: Vec<i64>) {
        self.bump(session);
        self.committed.insert(session.to_owned(), tokens);
    }

    /// Record what a finished request did in its session: when it last
    /// ended, whether the bank restored it, why the lookup missed, and —
    /// when the turn committed — the revision and the prompt's length.
    fn touch(
        &mut self,
        session: &str,
        outcome: &SessionOutcome,
        mode: &str,
        committed_prompt: Option<usize>,
        now: SystemTime,
    ) {
        let meta = self
            .meta
            .entry(session.to_owned())
            .or_insert_with(|| SessionMeta {
                created: now,
                last_access: now,
                last_commit: None,
                revision: 0,
                turn_prompt_lens: Vec::new(),
                hits: 0,
                last_miss_reason: None,
                last_restore_mode: "cold".to_owned(),
            });
        meta.last_access = now;
        meta.hits += u64::from(outcome.hit);
        meta.last_miss_reason.clone_from(&outcome.miss_reason);
        meta.last_restore_mode.clear();
        meta.last_restore_mode.push_str(mode);
        if let Some(len) = committed_prompt {
            meta.revision += 1;
            meta.last_commit = Some(now);
            meta.turn_prompt_lens.push(len);
            let excess = meta.turn_prompt_lens.len().saturating_sub(64);
            meta.turn_prompt_lens.drain(..excess);
        }
        self.bump(session);
    }

    /// The sessions with what the server knows about them, most recent
    /// first.
    pub(crate) fn rows(&self) -> Vec<(String, SessionMeta)> {
        self.order
            .iter()
            .rev()
            .filter_map(|id| self.meta.get(id).map(|meta| (id.clone(), meta.clone())))
            .collect()
    }

    /// Forget `session` everywhere; `true` when any list held it.
    pub(crate) fn forget(&mut self, session: &str) -> bool {
        let in_order = self.order.iter().any(|known| known == session);
        self.order.retain(|known| known != session);
        let committed = self.committed.remove(session).is_some();
        let meta = self.meta.remove(session).is_some();
        in_order || committed || meta
    }

    /// Forget every session, keeping the main system prompt; the number of
    /// sessions the order held.
    pub(crate) fn clear(&mut self) -> usize {
        let count = self.order.len();
        self.order.clear();
        self.committed.clear();
        self.meta.clear();
        count
    }

    /// The ids every remembered session committed last, keyed by session.
    ///
    /// The engine's bank report carries no entry tokens, so the memory
    /// admission maps a bank entry's session to its last committed turn here
    /// when it estimates what a restore will reuse and which entry to
    /// protect. Sessions from an inherited cache or before a restart have no
    /// entry and are treated as potential restore sources.
    pub(crate) fn committed_tokens(&self) -> HashMap<String, Vec<i64>> {
        self.committed.clone()
    }

    /// The ids `session` committed last.
    #[cfg(test)]
    pub(crate) fn committed_ids(&self, session: &str) -> Option<&[i64]> {
        self.committed.get(session).map(Vec::as_slice)
    }

    /// The session whose committed ids are the longest prefix of `prompt`.
    fn longest_prefix(&self, prompt: &[i64]) -> Option<String> {
        self.committed
            .iter()
            .filter(|(_, tokens)| !tokens.is_empty() && prompt.starts_with(tokens))
            .max_by(|(a_id, a), (b_id, b)| a.len().cmp(&b.len()).then_with(|| b_id.cmp(a_id)))
            .map(|(id, _)| id.clone())
    }
}

/// The parts of a request the bank rules read.
pub(crate) struct Asked<'a> {
    pub(crate) headers: &'a HeaderMap,
    pub(crate) metadata: Option<&'a Value>,
    pub(crate) body: BodyIds<'a>,
    pub(crate) messages: &'a [Value],
    /// `max_completion_tokens` or `max_tokens` as the client sent it.
    pub(crate) max_tokens: Option<usize>,
}

/// How a request takes part in the bank.
pub(crate) struct Banking {
    /// What to send the engine; `None` leaves the bank alone.
    pub(crate) key: Option<SessionKey>,
    /// The stats to report without an engine outcome (a background task, a
    /// bypass).
    fallback: Option<Value>,
    /// `x-mtplx-restore-mode: clone` asks for a clone restore.
    clone: bool,
}

/// Decide the request's part in the bank before its prompt reaches the
/// engine. Background tasks and bypasses report Python's fallback stats and
/// never restore or commit; any other request runs in the session the
/// headers, metadata or body name, else the session whose committed turn
/// its prompt continues, else a new one the engine names.
pub(crate) fn plan(sessions: &Mutex<Sessions>, asked: &Asked<'_>, prompt: &[i64]) -> Banking {
    let mut sessions = sessions
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let background = session::is_background_request(
        asked.messages,
        asked.max_tokens,
        asked.headers,
        asked.metadata,
        sessions.main_system.as_deref(),
    );
    if !background && let Some(system) = session::system_prompt(asked.messages) {
        sessions.main_system = Some(system);
    }
    let clone = asked
        .headers
        .get("x-mtplx-restore-mode")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|mode| mode.replace('-', "_") == "clone");
    let fallback = |reason: &str, mode: &str| Banking {
        key: None,
        fallback: Some(json!({
            "session_cache_hit": false,
            "cache_miss_reason": reason,
            "cached_tokens": 0,
            "new_prefill_tokens": prompt.len(),
            "cache_source": "none",
            "session_restore_mode": mode,
            "session_id": null,
            "request_session_source": null,
        })),
        clone,
    };
    if background {
        return fallback("background_bypass", "background_bypass");
    }
    if session::cache_bypass(asked.headers, asked.metadata) {
        return fallback("new_session", "cold");
    }
    let committed = |id: &str| sessions.committed.get(id).cloned();
    let resolution = session::resolve_named(
        asked.headers,
        asked.metadata,
        asked.body,
        prompt,
        &committed,
    );
    let named = resolution
        .session
        .map(|named| (named.id, named.source))
        .or_else(|| {
            sessions
                .longest_prefix(prompt)
                .map(|id| (id, "longest_prefix".to_owned()))
        });
    Banking {
        key: Some(SessionKey {
            named,
            identity: Identity::from([("template".to_owned(), "qwen4-chat".to_owned())]),
            bypass: None,
            inexact: session::restore_inexact(asked.headers, asked.metadata),
        }),
        fallback: None,
        clone,
    }
}

/// After a generation: remember what its session committed (a stop or the
/// budget ends a turn that commits), and the stats to report.
pub(crate) struct Finished {
    pub(crate) stats: Option<Value>,
    pub(crate) cached_tokens: Option<usize>,
}

impl Banking {
    /// The stats for a request that ended with `outcome` (the engine's
    /// report, if it consulted the bank); records the committed ids
    /// (`prompt` then `generated`) when `committed`.
    pub(crate) fn finish(
        &self,
        sessions: &Mutex<Sessions>,
        outcome: Option<&SessionOutcome>,
        committed: Option<(&[i64], &[i64])>,
    ) -> Finished {
        let Some(outcome) = outcome else {
            return Finished {
                stats: self.fallback.clone(),
                cached_tokens: None,
            };
        };
        let mode = if !outcome.hit {
            "cold"
        } else if self.clone {
            "clone"
        } else {
            "reference_lease"
        };
        {
            let mut sessions = sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some((prompt, generated)) = committed {
                let mut tokens = prompt.to_vec();
                tokens.extend_from_slice(generated);
                sessions.remember(&outcome.session_id, tokens);
            }
            sessions.touch(
                &outcome.session_id,
                outcome,
                mode,
                committed.map(|(prompt, _)| prompt.len()),
                SystemTime::now(),
            );
        }
        let mut stats = json!({
            "session_cache_hit": outcome.hit,
            "cache_miss_reason": outcome.miss_reason,
            "cached_tokens": outcome.cached_tokens,
            "new_prefill_tokens": outcome.new_prefill_tokens,
            "cache_source": outcome.source,
            "session_restore_mode": mode,
            "session_id": outcome.session_id,
            "request_session_source": outcome.session_source,
            "session_restore_seconds": outcome.restore_seconds,
        });
        if let Some(precision) = &outcome.precision {
            stats["session_restore_precision"] = json!(precision);
        }
        Finished {
            stats: Some(stats),
            cached_tokens: Some(outcome.cached_tokens),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    fn asked<'a>(headers: &'a HeaderMap, messages: &'a [Value], max: Option<usize>) -> Asked<'a> {
        Asked {
            headers,
            metadata: None,
            body: BodyIds::default(),
            messages,
            max_tokens: max,
        }
    }

    #[test]
    fn a_named_session_comes_from_the_header() {
        let sessions = Mutex::new(Sessions::default());
        let mut headers = HeaderMap::new();
        headers.insert("x-mtplx-session-id", HeaderValue::from_static("chat-1"));
        let messages = [json!({"role": "user", "content": "hi"})];
        let banking = plan(
            &sessions,
            &asked(&headers, &messages, Some(100)),
            &[1, 2, 3],
        );
        let key = banking.key.expect("a key");
        assert_eq!(
            key.named,
            Some(("chat-1".to_owned(), "header.x-mtplx-session-id".to_owned()))
        );
        assert!(banking.fallback.is_none());
        assert_eq!(key.inexact, None);
    }

    #[test]
    fn the_restore_header_reaches_the_session_key() {
        let sessions = Mutex::new(Sessions::default());
        let mut headers = HeaderMap::new();
        headers.insert("x-mtplx-session-id", HeaderValue::from_static("chat-1"));
        headers.insert(
            "x-mtplx-session-restore",
            HeaderValue::from_static("inexact"),
        );
        let messages = [json!({"role": "user", "content": "hi"})];
        let banking = plan(&sessions, &asked(&headers, &messages, None), &[1, 2, 3]);
        assert_eq!(banking.key.expect("a key").inexact, Some(true));
    }

    #[test]
    fn an_unnamed_prompt_continuing_a_committed_turn_joins_its_session() {
        let sessions = Mutex::new(Sessions::default());
        sessions
            .lock()
            .expect("lock")
            .remember("anon-1", vec![1, 2, 3, 4]);
        let headers = HeaderMap::new();
        let messages = [json!({"role": "user", "content": "hi"})];
        let banking = plan(
            &sessions,
            &asked(&headers, &messages, None),
            &[1, 2, 3, 4, 5, 6],
        );
        assert_eq!(
            banking.key.expect("a key").named,
            Some(("anon-1".to_owned(), "longest_prefix".to_owned()))
        );
        let unrelated = plan(&sessions, &asked(&headers, &messages, None), &[9, 9]);
        assert_eq!(unrelated.key.expect("a key").named, None);
    }

    #[test]
    fn background_tasks_and_bypasses_leave_the_bank_alone() {
        let sessions = Mutex::new(Sessions::default());
        let mut headers = HeaderMap::new();
        headers.insert("x-openwebui-task", HeaderValue::from_static("title"));
        let messages = [json!({"role": "user", "content": "name this chat"})];
        let banking = plan(&sessions, &asked(&headers, &messages, Some(32)), &[1, 2]);
        assert!(banking.key.is_none());
        let stats = banking.finish(&sessions, None, None).stats.expect("stats");
        assert_eq!(stats["cache_miss_reason"], "background_bypass");
        assert_eq!(stats["session_restore_mode"], "background_bypass");
        assert_eq!(stats["new_prefill_tokens"], 2);

        let mut bypass = HeaderMap::new();
        bypass.insert("x-mtplx-cache-mode", HeaderValue::from_static("bypass"));
        let banking = plan(&sessions, &asked(&bypass, &messages, Some(500)), &[1, 2]);
        assert!(banking.key.is_none());
        let stats = banking.finish(&sessions, None, None).stats.expect("stats");
        assert_eq!(stats["cache_miss_reason"], "new_session");
        assert_eq!(stats["session_restore_mode"], "cold");
        assert_eq!(stats["session_id"], Value::Null);
    }

    #[test]
    fn a_finished_turn_reports_the_outcome_and_remembers_its_tokens() {
        let sessions = Mutex::new(Sessions::default());
        let headers = HeaderMap::new();
        let messages = [json!({"role": "user", "content": "hi"})];
        let banking = plan(&sessions, &asked(&headers, &messages, None), &[1, 2, 3]);
        let outcome = SessionOutcome {
            session_id: "anon-7".into(),
            session_source: "new".into(),
            hit: true,
            miss_reason: None,
            cached_tokens: 2,
            new_prefill_tokens: 1,
            source: "ram".into(),
            restore_seconds: 0.01,
            precision: None,
        };
        let finished = banking.finish(&sessions, Some(&outcome), Some((&[1, 2, 3], &[4, 5])));
        let stats = finished.stats.expect("stats");
        assert_eq!(stats["session_cache_hit"], true);
        assert_eq!(stats["cache_miss_reason"], Value::Null);
        assert_eq!(stats["session_restore_mode"], "reference_lease");
        assert!(stats.get("session_restore_precision").is_none());
        assert_eq!(finished.cached_tokens, Some(2));
        assert_eq!(
            sessions
                .lock()
                .expect("lock")
                .longest_prefix(&[1, 2, 3, 4, 5, 9]),
            Some("anon-7".to_owned())
        );
    }

    #[test]
    fn a_finished_turn_records_the_session_and_a_clear_forgets_it() {
        let sessions = Mutex::new(Sessions::default());
        let headers = HeaderMap::new();
        let messages = [json!({"role": "user", "content": "hi"})];
        let banking = plan(&sessions, &asked(&headers, &messages, None), &[1, 2, 3]);
        let hit = SessionOutcome {
            session_id: "anon-7".into(),
            session_source: "new".into(),
            hit: true,
            miss_reason: None,
            cached_tokens: 2,
            new_prefill_tokens: 1,
            source: "ram".into(),
            restore_seconds: 0.01,
            precision: None,
        };
        banking.finish(&sessions, Some(&hit), Some((&[1, 2, 3], &[4])));
        let miss = SessionOutcome {
            session_id: "anon-7".into(),
            session_source: "new".into(),
            hit: false,
            miss_reason: Some("prefix_divergence_at_token".into()),
            cached_tokens: 0,
            new_prefill_tokens: 3,
            source: "none".into(),
            restore_seconds: 0.0,
            precision: None,
        };
        banking.finish(&sessions, Some(&miss), None);
        let rows = sessions.lock().expect("lock").rows();
        assert_eq!(rows.len(), 1);
        let (session_id, meta) = &rows[0];
        assert_eq!(session_id, "anon-7");
        assert_eq!(meta.revision, 1);
        assert_eq!(meta.turn_prompt_lens, vec![3]);
        assert_eq!(meta.hits, 1);
        assert_eq!(
            meta.last_miss_reason.as_deref(),
            Some("prefix_divergence_at_token")
        );
        assert_eq!(meta.last_restore_mode, "cold");
        assert!(meta.last_commit.is_some());
        assert!(sessions.lock().expect("lock").forget("anon-7"));
        assert!(sessions.lock().expect("lock").rows().is_empty());
        assert_eq!(
            sessions
                .lock()
                .expect("lock")
                .longest_prefix(&[1, 2, 3, 4, 5]),
            None
        );
        assert!(!sessions.lock().expect("lock").forget("anon-7"));
        sessions.lock().expect("lock").remember("anon-8", vec![1]);
        sessions.lock().expect("lock").remember("anon-9", vec![2]);
        assert_eq!(sessions.lock().expect("lock").clear(), 2);
        assert!(sessions.lock().expect("lock").rows().is_empty());
    }

    #[test]
    fn an_inexact_hit_reports_its_precision() {
        let sessions = Mutex::new(Sessions::default());
        let headers = HeaderMap::new();
        let messages = [json!({"role": "user", "content": "hi"})];
        let banking = plan(&sessions, &asked(&headers, &messages, None), &[1, 2, 3]);
        let outcome = SessionOutcome {
            session_id: "anon-7".into(),
            session_source: "new".into(),
            hit: true,
            miss_reason: None,
            cached_tokens: 2,
            new_prefill_tokens: 1,
            source: "ram".into(),
            restore_seconds: 0.01,
            precision: Some("inexact".into()),
        };
        let stats = banking
            .finish(&sessions, Some(&outcome), None)
            .stats
            .expect("stats");
        assert_eq!(stats["session_restore_precision"], "inexact");
        assert_eq!(stats["session_cache_hit"], true);
    }

    #[test]
    fn the_system_prompt_of_a_foreground_request_becomes_the_main_one() {
        let sessions = Mutex::new(Sessions::default());
        let headers = HeaderMap::new();
        let main = [
            json!({"role": "system", "content": "You are helpful."}),
            json!({"role": "user", "content": "hi"}),
        ];
        plan(&sessions, &asked(&headers, &main, Some(500)), &[1]);
        let task = [
            json!({"role": "system", "content": "Write a title."}),
            json!({"role": "user", "content": "hi"}),
        ];
        let banking = plan(&sessions, &asked(&headers, &task, Some(20)), &[1]);
        assert!(
            banking.key.is_none(),
            "a new system prompt on a short request is a task"
        );
        assert_eq!(
            sessions.lock().expect("lock").main_system.as_deref(),
            Some("You are helpful.")
        );
    }
}
