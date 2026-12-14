//! The thinking-budget guard on the chat routes: which budget a request
//! gets (`mtplx_api::thinking_budget`, Python's
//! `_thinking_guard_config_for_request`), and the [`TokenPolicy`] that lets
//! the engine run `mtplx_api::thinking_guard` while it samples.
//!
//! The policy observes lazily, when the engine asks about the next
//! position, so every lane follows Python's token-by-token (AR) cadence:
//! while the guard is quiet it answers how many positions cannot need an
//! overlay, and once it steers it answers one position at a time. The route
//! keeps a handle on the same guard to read its summary when the generation
//! ends.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use mtplx_api::thinking_budget::{BudgetRequest, ClientBudget, guard_config_for_request};
use mtplx_api::thinking_guard::ThinkingGuard;
use mtplx_engine::{Overlay, Steer, TokenPolicy};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

/// The environment the guard's variables are read from: the process
/// environment, read on each request as Python reads it, or a test's.
pub type GuardEnv = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// What the guard's resolution reads from the server: the operator's
/// `--agent-thinking-budget` and the environment.
#[derive(Clone)]
pub(crate) struct GuardSettings {
    /// `off` (the default), `auto` or an integer.
    pub(crate) agent_thinking_budget: String,
    pub(crate) env: GuardEnv,
}

impl Default for GuardSettings {
    fn default() -> Self {
        Self {
            agent_thinking_budget: "off".to_owned(),
            env: Arc::new(|name: &str| std::env::var(name).ok()),
        }
    }
}

/// Text encoded without special tokens, remembered per text: the guard
/// encodes the same markers and bridge for every request.
#[derive(Default)]
pub(crate) struct Encodings(Mutex<HashMap<String, Option<Vec<i64>>>>);

impl Encodings {
    /// `text`'s ids (`tokenizer.encode(text, add_special_tokens=False)`),
    /// `None` when it does not encode.
    pub(crate) fn encode(&self, tokenizer: &Tokenizer, text: &str) -> Option<Vec<i64>> {
        let mut known = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        known
            .entry(text.to_owned())
            .or_insert_with(|| {
                tokenizer
                    .encode(text, false)
                    .ok()
                    .map(|encoding| encoding.get_ids().iter().map(|&id| i64::from(id)).collect())
            })
            .clone()
    }
}

/// One request's guard, shared by the engine's policy and the route.
#[derive(Clone)]
pub(crate) struct Guard(Arc<Mutex<ThinkingGuard>>);

impl Guard {
    fn lock(&self) -> std::sync::MutexGuard<'_, ThinkingGuard> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The engine's policy for this guard; `request` names the request in
    /// the guard's log lines.
    pub(crate) fn policy(&self, request: &str) -> Box<dyn TokenPolicy> {
        Box::new(GuardPolicy {
            guard: self.clone(),
            request: request.to_owned(),
        })
    }

    /// The summary once the generation ended with `tokens`. Python's
    /// token-by-token loop observes before each sample, so the last token is
    /// never observed: this observes up to it, which only moves counters
    /// (the engine capped its last round at the guard's quiet span), and
    /// never back over what the policy already saw.
    pub(crate) fn finish(&self, tokens: &[i64]) -> Map<String, Value> {
        let mut guard = self.lock();
        let seen = &tokens[..tokens.len().saturating_sub(1)];
        if seen.len() > guard.observed() {
            guard.observe(seen);
        }
        guard.summary()
    }
}

/// The engine's view of a request's guard.
struct GuardPolicy {
    guard: Guard,
    request: String,
}

impl TokenPolicy for GuardPolicy {
    fn steer(&mut self, tokens: &[i64]) -> Steer {
        let mut guard = self.guard.lock();
        if let Some(transition) = guard.observe(tokens) {
            tracing::info!(
                target: "mtplx::thinking_guard",
                request = %self.request,
                transition = transition.as_str(),
                completion_tokens = tokens.len(),
                "thinking guard"
            );
        }
        if guard.steering_active() {
            return match guard.overlay_for(tokens) {
                Some((id, value)) => Steer::Overlay(Overlay(vec![(id, value)])),
                // A ban suppressed inside a tool call: still one position
                // at a time while the guard steers.
                None => Steer::Free(1),
            };
        }
        Steer::Free(guard.quiet_for())
    }
}

/// What a chat request resolved for the guard.
#[derive(Default)]
pub(crate) struct Resolved {
    /// The guard it runs under, if any.
    pub(crate) guard: Option<Guard>,
    /// The cap the client sent, when its thinking controls apply and it
    /// thinks; reported even when the environment switched the guard off.
    pub(crate) client: Option<ClientBudget>,
}

impl Resolved {
    /// The recent-row keys: `thinking_guard` (the summary, or `{}`) and the
    /// client's cap with the field that carried it.
    pub(crate) fn row_keys(
        client: Option<ClientBudget>,
        summary: Option<Map<String, Value>>,
    ) -> Map<String, Value> {
        let mut keys = Map::new();
        keys.insert(
            "thinking_guard".into(),
            Value::Object(summary.unwrap_or_default()),
        );
        if let Some(client) = client {
            keys.insert("request_thinking_budget".into(), json!(client.tokens));
            keys.insert("request_thinking_budget_field".into(), json!(client.field));
        }
        keys
    }
}

/// What the resolution reads from one chat request.
pub(crate) struct GuardRequest<'a> {
    /// The translated chat body.
    pub(crate) body: &'a Value,
    /// The request's thinking fields apply (client controls).
    pub(crate) thinking_controls: bool,
    /// The resolved effort is not `off`.
    pub(crate) thinking: bool,
    /// The resolved effort level.
    pub(crate) effort_level: &'a str,
    /// The tools the request declares.
    pub(crate) tool_count: usize,
    /// The encoded prompt.
    pub(crate) prompt: &'a [i64],
}

/// Python's `_thinking_guard_config_for_request` for one chat request.
pub(crate) fn resolve(
    request: &GuardRequest<'_>,
    settings: &GuardSettings,
    encodings: &Encodings,
    tokenizer: &Tokenizer,
) -> Resolved {
    let client = (request.thinking && request.thinking_controls)
        .then(|| mtplx_api::thinking_budget::client_thinking_budget(request.body))
        .flatten();
    let encode = |text: &str| encodings.encode(tokenizer, text);
    let env = |name: &str| (settings.env)(name);
    let config = guard_config_for_request(
        &BudgetRequest {
            thinking_enabled: request.thinking,
            client,
            tool_count: request.tool_count,
            effort_level: request.effort_level,
            prompt_ids: request.prompt,
        },
        &settings.agent_thinking_budget,
        &encode,
        &env,
    );
    Resolved {
        guard: config.map(|config| Guard(Arc::new(Mutex::new(ThinkingGuard::new(config))))),
        client,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use mtplx_api::thinking_budget::ClientBudget;
    use mtplx_api::thinking_guard::{FORCE_BOOST, GuardConfig, REENTRY_BAN, ThinkingGuard};
    use mtplx_engine::{Overlay, Steer};
    use serde_json::json;

    use super::{Guard, Resolved};

    const OPEN: i64 = 1;
    const CLOSE: i64 = 2;

    /// A guard with a `budget`, the bridge `70 71` and a two-token re-entry
    /// ban, starting inside `<think>`.
    fn guard(budget: usize) -> Guard {
        Guard(Arc::new(Mutex::new(ThinkingGuard::new(GuardConfig {
            enabled: true,
            think_open_token: Some(OPEN),
            think_close_token: Some(CLOSE),
            budget_tokens: budget,
            forced_close_ids: vec![70, 71, CLOSE],
            starts_in_think: true,
            reentry_ban_tokens: 2,
            ..GuardConfig::default()
        }))))
    }

    fn force(id: i64) -> Steer {
        Steer::Overlay(Overlay(vec![(id, FORCE_BOOST)]))
    }

    /// What the engine sees: while quiet, the positions left before the
    /// budget (so a speculative round stops at it); from the budget on, the
    /// bridge and `</think>` forced one position at a time, then `<think>`
    /// banned for the re-entry window; then free for good. The summary is
    /// the token-by-token one.
    #[test]
    fn the_policy_promises_the_quiet_span_then_steers_one_position_at_a_time() {
        let guard = guard(5);
        let mut policy = guard.policy("test");
        let mut tokens: Vec<i64> = Vec::new();
        assert_eq!(policy.steer(&tokens), Steer::Free(5));
        tokens.extend([10, 11, 12]);
        assert_eq!(policy.steer(&tokens), Steer::Free(2));
        tokens.extend([13, 14]);
        for id in [70, 71, CLOSE] {
            assert_eq!(policy.steer(&tokens), force(id));
            tokens.push(id);
        }
        let ban = Steer::Overlay(Overlay(vec![(OPEN, REENTRY_BAN)]));
        for id in [20, 21] {
            assert_eq!(policy.steer(&tokens), ban);
            tokens.push(id);
        }
        assert_eq!(policy.steer(&tokens), Steer::Free(usize::MAX));
        tokens.push(22);
        let summary = guard.finish(&tokens);
        assert_eq!(
            json!(summary),
            json!({"enabled": true, "budget_tokens": 5, "think_tokens": 7, "engaged": "budget",
                   "forced_emitted": 3, "closed_at": 8, "dormant": true, "natural_closes": 1,
                   "reopens": 0, "novelty_close": false, "reentry_banned_positions": 2})
        );
    }

    /// A speculative lane's last round committed several tokens past the
    /// last ask: the summary catches up to the token before the last, as
    /// Python's loop would have observed, and never replays backwards.
    #[test]
    fn the_summary_catches_up_to_the_token_before_the_last() {
        let guard = guard(5);
        let mut policy = guard.policy("test");
        assert_eq!(policy.steer(&[]), Steer::Free(5));
        let summary = guard.finish(&[10, 11, 12, 13]);
        assert_eq!(summary["think_tokens"], 3);
        assert_eq!(summary["engaged"], json!(null));

        // A stop string ends the relay before tokens the policy saw.
        let guard = self::guard(5);
        let mut policy = guard.policy("test");
        assert_eq!(policy.steer(&[10, 11, 12, 13]), Steer::Free(1));
        assert_eq!(guard.finish(&[10, 11])["think_tokens"], 4);
    }

    /// The recent row's keys: the summary (or `{}`), and the client's cap
    /// only when it sent one.
    #[test]
    fn the_row_reports_the_summary_and_the_clients_cap() {
        assert_eq!(
            json!(Resolved::row_keys(None, None)),
            json!({"thinking_guard": {}})
        );
        let client = ClientBudget {
            tokens: 48,
            field: "reasoning.max_tokens",
        };
        assert_eq!(
            json!(Resolved::row_keys(Some(client), None)),
            json!({"thinking_guard": {}, "request_thinking_budget": 48,
                   "request_thinking_budget_field": "reasoning.max_tokens"})
        );
    }
}
