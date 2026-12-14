//! Which thinking budget a request gets, ported from Python's
//! `_client_thinking_budget`, `_agent_thinking_budget` and
//! `_thinking_guard_config_for_request` (`mtplx/server/openai.py`).
//!
//! A cap the client sends is honoured on every thinking request, with or
//! without tools. Without one, the operator's budget
//! (`--agent-thinking-budget`, off by default) applies to requests that
//! declare tools, or to every thinking request when
//! `MTPLX_THINKING_GUARD_SCOPE=all`. `MTPLX_THINKING_BUDGET` can switch every
//! budget off or lower a client's cap; it never raises a client's cap.

use serde_json::Value;

use crate::thinking_guard::{Encode, Env, GuardConfig, think_marker_ids};

/// The operator budget for an effort level Python's table does not name.
pub const AGENT_BUDGET_FALLBACK: i64 = 3072;

/// How many trailing prompt ids are searched for `<think>`.
const STARTS_IN_THINK_WINDOW: usize = 8;

/// A cap the client sent: the tokens and the field that carried them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientBudget {
    /// The cap, a positive integer.
    pub tokens: u64,
    /// The spelling that carried it, as Python names it in the request
    /// record (`request_thinking_budget_field`).
    pub field: &'static str,
}

/// Python's `_client_thinking_budget` over a chat body: the first of
/// `thinking_budget`, `thinking_token_budget`, `reasoning.max_tokens` and
/// `chat_template_kwargs.thinking_budget` that holds a positive JSON integer.
/// Any other value (`5.0`, `"500"`, `true`, 0, negatives) counts as no cap,
/// never as an error.
#[must_use]
pub fn client_thinking_budget(body: &Value) -> Option<ClientBudget> {
    let spellings = [
        ("thinking_budget", body.get("thinking_budget")),
        ("thinking_token_budget", body.get("thinking_token_budget")),
        (
            "reasoning.max_tokens",
            body.get("reasoning")
                .and_then(|reasoning| reasoning.get("max_tokens")),
        ),
        (
            "chat_template_kwargs.thinking_budget",
            body.get("chat_template_kwargs")
                .and_then(|kwargs| kwargs.get("thinking_budget")),
        ),
    ];
    spellings.into_iter().find_map(|(field, value)| {
        value
            .and_then(Value::as_u64)
            .filter(|&tokens| tokens > 0)
            .map(|tokens| ClientBudget { tokens, field })
    })
}

/// Python's `_AGENT_THINKING_BUDGET_BY_EFFORT`, looked up by the resolved
/// effort level.
#[must_use]
pub fn agent_budget_for_effort(level: &str) -> i64 {
    match level.trim().to_lowercase().as_str() {
        "low" => 1536,
        "high" => 6144,
        "xhigh" => 12_288,
        _ => AGENT_BUDGET_FALLBACK,
    }
}

/// Python's `_thinking_guard_covers_chat`: whether `MTPLX_THINKING_GUARD_SCOPE`
/// is "all".
#[must_use]
pub fn guard_covers_chat(env: Env<'_>) -> bool {
    env("MTPLX_THINKING_GUARD_SCOPE").is_some_and(|scope| scope.trim().eq_ignore_ascii_case("all"))
}

/// Python's `_agent_thinking_budget`: the operator's budget as (switched on,
/// tokens), `None` outside its scope (no tools, and the scope is not "all").
/// `operator` is the `--agent-thinking-budget` value: "off" (or "0", "false",
/// "no", "none"), "auto" (by `effort_level`, the resolved level), or an
/// integer; anything else is off.
#[must_use]
pub fn agent_thinking_budget(
    tool_count: usize,
    covers_chat: bool,
    operator: &str,
    effort_level: &str,
) -> Option<(bool, i64)> {
    if tool_count == 0 && !covers_chat {
        return None;
    }
    let raw = operator.trim().to_lowercase();
    if ["off", "0", "false", "no", "none"].contains(&raw.as_str()) {
        return Some((false, AGENT_BUDGET_FALLBACK));
    }
    if raw == "auto" {
        return Some((true, agent_budget_for_effort(effort_level)));
    }
    Some(match raw.parse::<i64>() {
        Ok(budget) => (budget > 0, budget),
        Err(_) => (false, AGENT_BUDGET_FALLBACK),
    })
}

/// What the budget resolution reads from a request.
#[derive(Debug, Clone, Copy)]
pub struct BudgetRequest<'a> {
    /// Whether the request thinks (its resolved effort is not "off").
    pub thinking_enabled: bool,
    /// The client's cap, when its thinking controls are honoured.
    pub client: Option<ClientBudget>,
    /// How many tools the request declares.
    pub tool_count: usize,
    /// The resolved effort level ("low", "high", "xhigh").
    pub effort_level: &'a str,
    /// The encoded prompt.
    pub prompt_ids: &'a [i64],
}

/// Python's `_thinking_guard_config_for_request` for a tokenizer with
/// `<think>` markers: the guard config the request runs under, `None` for no
/// guard.
#[must_use]
pub fn guard_config_for_request(
    request: &BudgetRequest<'_>,
    operator: &str,
    encode: Encode<'_>,
    env: Env<'_>,
) -> Option<GuardConfig> {
    if !request.thinking_enabled {
        return None;
    }
    let client = request.client.map(|client| client.tokens);
    let (enabled, budget) = match client {
        Some(tokens) => (true, i64::try_from(tokens).unwrap_or(i64::MAX)),
        None => agent_thinking_budget(
            request.tool_count,
            guard_covers_chat(env),
            operator,
            request.effort_level,
        )?,
    };
    let (open, _) = think_marker_ids(encode)?;
    let tail = request
        .prompt_ids
        .len()
        .saturating_sub(STARTS_IN_THINK_WINDOW);
    let starts_in_think = request.prompt_ids[tail..].contains(&open);
    let mut config = GuardConfig::from_env(enabled, budget, starts_in_think, false, encode, env);
    if !config.enabled {
        return None;
    }
    if let Some(tokens) = client.and_then(|tokens| usize::try_from(tokens).ok())
        && tokens < config.budget_tokens
    {
        config.budget_tokens = tokens;
    }
    Some(config)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const ENCODE: fn(&str) -> Option<Vec<i64>> = |text| {
        Some(match text {
            "<think>" => vec![100],
            "</think>" => vec![101],
            "<tool_call>" => vec![102],
            "</tool_call>" => vec![103],
            _ => vec![7, 8, 9],
        })
    };

    #[test]
    fn the_first_positive_integer_spelling_wins() {
        // Measured with Python's _client_thinking_budget.
        let budget = |body: Value| client_thinking_budget(&body).map(|b| (b.tokens, b.field));
        assert_eq!(
            budget(json!({"thinking_budget": 0, "thinking_token_budget": 500})),
            Some((500, "thinking_token_budget"))
        );
        for value in [
            json!(5.0),
            json!("500"),
            json!(true),
            json!(-3),
            json!(null),
        ] {
            assert_eq!(budget(json!({"thinking_budget": value})), None);
        }
        assert_eq!(
            budget(json!({"reasoning": {"max_tokens": 7}})),
            Some((7, "reasoning.max_tokens"))
        );
        assert_eq!(budget(json!({"reasoning": 7})), None);
        assert_eq!(
            budget(json!({"chat_template_kwargs": {"thinking_budget": 9}})),
            Some((9, "chat_template_kwargs.thinking_budget"))
        );
        assert_eq!(
            budget(json!({"thinking_budget": 3, "reasoning": {"max_tokens": 7}})),
            Some((3, "thinking_budget"))
        );
        assert_eq!(budget(json!({})), None);
    }

    /// One row of the resolution table: thinking, client cap, tools, the
    /// scope env, the operator flag, the budget env, the effort level.
    type Row = (
        bool,
        Option<u64>,
        usize,
        Option<&'static str>,
        &'static str,
        Option<&'static str>,
        &'static str,
    );

    fn resolve(row: Row, prompt: &[i64]) -> Option<(usize, bool)> {
        let (thinking, client, tools, scope, operator, budget, effort) = row;
        let env = move |name: &str| match name {
            "MTPLX_THINKING_GUARD_SCOPE" => scope.map(str::to_owned),
            "MTPLX_THINKING_BUDGET" => budget.map(str::to_owned),
            _ => None,
        };
        let request = BudgetRequest {
            thinking_enabled: thinking,
            client: client.map(|tokens| ClientBudget {
                tokens,
                field: "thinking_budget",
            }),
            tool_count: tools,
            effort_level: effort,
            prompt_ids: prompt,
        };
        guard_config_for_request(&request, operator, &ENCODE, &env)
            .map(|config| (config.budget_tokens, config.starts_in_think))
    }

    #[test]
    fn the_resolution_matches_python() {
        // Every row measured with Python's _thinking_guard_config_for_request.
        let rows: [(Row, Option<usize>); 20] = [
            (
                (false, Some(2000), 2, Some("all"), "auto", None, "high"),
                None,
            ),
            ((true, Some(2000), 0, None, "off", None, "high"), Some(2000)),
            (
                (true, Some(2000), 0, None, "off", Some("off"), "high"),
                None,
            ),
            (
                (true, Some(2000), 0, None, "off", Some("500"), "high"),
                Some(500),
            ),
            (
                (true, Some(2000), 0, None, "off", Some("9000"), "high"),
                Some(2000),
            ),
            (
                (true, Some(2000), 0, None, "off", Some("none"), "high"),
                Some(2000),
            ),
            (
                (true, Some(2000), 0, None, "off", Some("abc"), "high"),
                Some(2000),
            ),
            ((true, None, 0, None, "auto", None, "high"), None),
            (
                (true, None, 0, Some("all"), "auto", None, "high"),
                Some(6144),
            ),
            (
                (true, None, 0, Some(" ALL "), "auto", None, "xhigh"),
                Some(12_288),
            ),
            ((true, None, 2, None, "off", None, "high"), None),
            (
                (true, None, 2, None, "off", Some("4000"), "high"),
                Some(4000),
            ),
            ((true, None, 2, None, "auto", None, "low"), Some(1536)),
            ((true, None, 2, None, "auto", None, "off"), Some(3072)),
            ((true, None, 2, None, "auto", Some("0"), "high"), None),
            ((true, None, 2, None, "-5", Some("100"), "high"), Some(100)),
            ((true, None, 2, None, "abc", None, "high"), None),
            ((true, None, 2, None, " 700 ", None, "high"), Some(700)),
            ((true, None, 2, None, "", None, "high"), None),
            (
                (true, None, 2, None, "none", Some("250"), "high"),
                Some(250),
            ),
        ];
        for (row, expected) in rows {
            let got = resolve(row, &[1, 100, 5]).map(|(budget, _)| budget);
            assert_eq!(got, expected, "{row:?}");
        }
    }

    #[test]
    fn think_opens_when_the_marker_is_among_the_last_eight_prompt_ids() {
        let row: Row = (true, Some(2000), 0, None, "off", None, "high");
        assert_eq!(
            resolve(row, &[100, 1, 2, 3, 4, 5, 6, 7, 8]),
            Some((2000, false))
        );
        assert_eq!(
            resolve(row, &[100, 1, 2, 3, 4, 5, 6, 7]),
            Some((2000, true))
        );
        assert_eq!(resolve(row, &[]), Some((2000, false)));
    }

    #[test]
    fn auto_reads_the_resolved_level() {
        assert_eq!(agent_budget_for_effort("low"), 1536);
        assert_eq!(agent_budget_for_effort("high"), 6144);
        assert_eq!(agent_budget_for_effort("xhigh"), 12_288);
        assert_eq!(agent_budget_for_effort("medium"), 3072);
        assert_eq!(agent_budget_for_effort(""), 3072);
    }
}
