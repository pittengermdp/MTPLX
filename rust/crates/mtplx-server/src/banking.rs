//! The session bank's part of a chat request: which session it runs in (the
//! Python server's rules, in [`crate::session`]), whether it leaves the bank
//! alone (a background task, `x-mtplx-cache-mode: bypass`), and the
//! `mtplx_stats` fields and `usage.prompt_tokens_details` the Python server
//! reports.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use axum::http::HeaderMap;
use mtplx_engine::{Identity, SessionKey, SessionOutcome};
use serde_json::{Value, json};

use crate::session::{self, BodyIds};

/// Sessions whose committed tokens the server remembers.
const REMEMBERED_SESSIONS: usize = 1024;

/// What the server remembers between requests for the bank.
#[derive(Default)]
pub(crate) struct Sessions {
    /// The prompt and reply ids each session committed last.
    committed: HashMap<String, Vec<i64>>,
    /// Sessions in the order they last committed, oldest first.
    order: VecDeque<String>,
    /// The system prompt of the last request that was not a background
    /// task.
    main_system: Option<String>,
}

impl Sessions {
    fn remember(&mut self, session: &str, tokens: Vec<i64>) {
        self.order.retain(|known| known != session);
        self.order.push_back(session.to_owned());
        self.committed.insert(session.to_owned(), tokens);
        while self.order.len() > REMEMBERED_SESSIONS {
            if let Some(oldest) = self.order.pop_front() {
                self.committed.remove(&oldest);
            }
        }
    }

    /// The sessions remembered, most recent first, with the tokens each
    /// committed last.
    pub(crate) fn list(&self) -> Vec<(String, usize)> {
        self.order
            .iter()
            .rev()
            .map(|id| (id.clone(), self.committed.get(id).map_or(0, Vec::len)))
            .collect()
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
        if let Some((prompt, generated)) = committed {
            let mut tokens = prompt.to_vec();
            tokens.extend_from_slice(generated);
            sessions
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remember(&outcome.session_id, tokens);
        }
        let mode = if !outcome.hit {
            "cold"
        } else if self.clone {
            "clone"
        } else {
            "reference_lease"
        };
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
