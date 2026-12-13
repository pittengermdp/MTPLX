//! The Python server's rules for naming a request's session, bypassing the
//! session bank and spotting background requests: the header, metadata and
//! body order of `EngineSessionManager.resolve_session_id`
//! (`mtplx/engine_session.py`), the cache-bypass modes of
//! `mtplx/server/openai.py`, and its background-request rules. A later
//! ticket wires these into the chat handler.

use axum::http::HeaderMap;
use serde_json::Value;

/// The headers a request may name its session with, in the order Python
/// checks them.
pub const SESSION_HEADERS: [&str; 6] = [
    "x-mtplx-session-id",
    "x-session-affinity",
    "x-session-id",
    "x-claude-code-session-id",
    "x-openwebui-chat-id",
    "x-openwebui-user-id",
];

/// Tokens of shared committed prefix that adopt an existing session's
/// identity when no exact prefix matches.
pub const COMMON_PREFIX_REUSE_MIN_TOKENS: usize = 4096;

/// At or under this many requested tokens a request may be a background
/// task.
pub const BACKGROUND_MAX_TOKENS: usize = 48;

/// A request's session id and where it came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionId {
    /// The session id itself.
    pub id: String,
    /// Where the id came from: `header.<name>`, `metadata.<key>`, `user`,
    /// `chat_id` or `conversation_id`.
    pub source: String,
}

impl SessionId {
    /// Whether the id names a session the bank can use, as opposed to one
    /// the caller inferred.
    #[must_use]
    pub fn named(&self) -> bool {
        self.source.starts_with("header.")
            || self.source.starts_with("metadata.")
            || matches!(self.source.as_str(), "user" | "chat_id" | "conversation_id")
    }

    /// Whether this session forks when it is busy: only a Claude Code
    /// session id forks, because its subagents share the parent's id.
    #[must_use]
    pub fn forks_when_busy(&self) -> bool {
        self.source == "header.x-claude-code-session-id"
    }
}

/// The session ids a request body may carry.
#[derive(Debug, Clone, Copy, Default)]
pub struct BodyIds<'a> {
    /// The body's `user` field.
    pub user: Option<&'a Value>,
    /// The body's `chat_id` field.
    pub chat_id: Option<&'a Value>,
    /// The body's `conversation_id` field.
    pub conversation_id: Option<&'a Value>,
}

/// What [`resolve_named`] found: the session the request names, if any, and
/// why the request is a side request, if it is one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Resolution {
    /// The session the request names, if any.
    pub session: Option<SessionId>,
    /// Why the request is a side request (a title generation, an auxiliary
    /// Claude Code call, ...), if it is one.
    pub side_request: Option<String>,
}

/// Python truthiness for a JSON value: `null`, `false`, zero and the empty
/// string, array and object are false; everything else is true.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python's `str()` of a JSON value.
///
/// Arrays and objects come out as compact JSON (`Value::to_string`); Python
/// would print its own repr with single quotes and `True`/`False` inside.
fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                integer.to_string()
            } else if let Some(integer) = number.as_u64() {
                integer.to_string()
            } else {
                let float = number.as_f64().unwrap_or(f64::NAN);
                if float.fract() == 0.0 && float.abs() < 1e16 {
                    // Python prints `5.0`, not `5`.
                    format!("{float:.1}")
                } else {
                    float.to_string()
                }
            }
        }
        Value::Null => "None".to_owned(),
        Value::Array(_) | Value::Object(_) => value.to_string(),
    }
}

/// The last value of the `name` header, when it is valid UTF-8. A
/// `HeaderMap` stores lowercase names, and Python's `dict(request.headers)`
/// keeps the last of a repeated header.
fn header_last<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get_all(name)
        .iter()
        .next_back()
        .and_then(|value| value.to_str().ok())
}

/// Whether `OpenCode` sent this request: its client header says so, it
/// stamped an `x-opencode-` header, or its user agent names it.
fn from_opencode(headers: &HeaderMap) -> bool {
    let client = header_last(headers, "x-mtplx-client")
        .map(str::trim)
        .map_or_else(String::new, str::to_lowercase);
    if client == "opencode" {
        return true;
    }
    if headers
        .keys()
        .any(|name| name.as_str().starts_with("x-opencode-"))
    {
        return true;
    }
    header_last(headers, "user-agent")
        .is_some_and(|agent| agent.to_lowercase().contains("opencode"))
}

/// Claude Code stamps subagent requests with the parent's session id plus
/// their own agent id; a subagent is a separate conversation, so the agent
/// id joins the session id.
fn claude_code_session_id(headers: &HeaderMap, id: &str) -> String {
    let agent = header_last(headers, "x-claude-code-agent-id")
        .map(str::trim)
        .unwrap_or_default();
    if agent.is_empty() {
        id.to_owned()
    } else {
        format!("{id}:agent:{agent}")
    }
}

/// Why a Claude Code request is not the conversation itself: an auxiliary
/// request class, or no class at all and a prompt that does not share the
/// session's committed prefix.
fn claude_code_side_request(
    id: &str,
    prompt: &[i64],
    committed: &dyn Fn(&str) -> Option<Vec<i64>>,
    headers: &HeaderMap,
) -> Option<String> {
    let request_class = header_last(headers, "x-claude-code-request-class")
        .map(str::trim)
        .map_or_else(String::new, str::to_lowercase);
    match request_class.as_str() {
        "auxiliary" => Some("request_class_auxiliary".to_owned()),
        "main" | "subagent" | "workflow" | "compaction" => None,
        _ => prefix_reason(id, prompt, committed),
    }
}

/// The prefix check behind a class-less Claude Code request: it stays with
/// the session when its prompt shares at least [`COMMON_PREFIX_REUSE_MIN_TOKENS`]
/// committed leading tokens, and is a side request otherwise.
fn prefix_reason(
    id: &str,
    prompt: &[i64],
    committed: &dyn Fn(&str) -> Option<Vec<i64>>,
) -> Option<String> {
    if prompt.is_empty() {
        return None;
    }
    let committed = committed(id)?;
    if committed.len() < COMMON_PREFIX_REUSE_MIN_TOKENS {
        return None;
    }
    if prompt.len() >= COMMON_PREFIX_REUSE_MIN_TOKENS
        && prompt[..COMMON_PREFIX_REUSE_MIN_TOKENS] == committed[..COMMON_PREFIX_REUSE_MIN_TOKENS]
    {
        return None;
    }
    Some("prompt_does_not_share_the_conversation_prefix".to_owned())
}

/// The session the request names, resolved the way Python's
/// `EngineSessionManager.resolve_session_id` resolves it: the first
/// non-blank value of the [`SESSION_HEADERS`] headers, then the metadata
/// keys `session_id`, `mtplx_session_id`, `chat_id` and `conversation_id`,
/// then the body's `user`, `chat_id` and `conversation_id`.
///
/// `committed` gives the token ids a known session has committed so far
/// (`None` for an unknown session); it is how a Claude Code request without
/// a request class proves it shares the conversation's prefix.
#[must_use]
pub fn resolve_named(
    headers: &HeaderMap,
    metadata: Option<&Value>,
    body: BodyIds<'_>,
    prompt: &[i64],
    committed: &dyn Fn(&str) -> Option<Vec<i64>>,
) -> Resolution {
    let mut side_request: Option<String> = None;
    for key in SESSION_HEADERS {
        let Some(raw) = header_last(headers, key) else {
            continue;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if key == "x-claude-code-session-id" {
            let id = claude_code_session_id(headers, trimmed);
            if let Some(reason) = claude_code_side_request(&id, prompt, committed, headers) {
                side_request = Some(reason);
                continue;
            }
            return Resolution {
                session: Some(SessionId {
                    id,
                    source: format!("header.{key}"),
                }),
                side_request,
            };
        }
        if from_opencode(headers) {
            let kind = header_last(headers, "x-mtplx-request-kind")
                .map(str::trim)
                .map_or_else(String::new, str::to_lowercase);
            if kind == "title" {
                side_request = Some("request_kind_title".to_owned());
                break;
            }
        }
        return Resolution {
            session: Some(SessionId {
                id: trimmed.to_owned(),
                source: format!("header.{key}"),
            }),
            side_request,
        };
    }
    if let Some(Value::Object(_)) = metadata {
        for key in [
            "session_id",
            "mtplx_session_id",
            "chat_id",
            "conversation_id",
        ] {
            if let Some(value) = metadata.and_then(|m| m.get(key))
                && truthy(value)
            {
                return Resolution {
                    session: Some(SessionId {
                        id: py_str(value),
                        source: format!("metadata.{key}"),
                    }),
                    side_request,
                };
            }
        }
    }
    for (value, source) in [
        (body.user, "user"),
        (body.chat_id, "chat_id"),
        (body.conversation_id, "conversation_id"),
    ] {
        if let Some(value) = value
            && truthy(value)
        {
            return Resolution {
                session: Some(SessionId {
                    id: py_str(value),
                    source: source.to_owned(),
                }),
                side_request,
            };
        }
    }
    Resolution {
        session: None,
        side_request,
    }
}

/// Whether the request bypasses the session bank: its `x-mtplx-cache-mode`
/// header, or the metadata's `cache_mode`, names `bypass`, `stateless` or
/// `off`.
#[must_use]
pub fn cache_bypass(headers: &HeaderMap, metadata: Option<&Value>) -> bool {
    let header_mode = header_last(headers, "x-mtplx-cache-mode").map(str::to_lowercase);
    if header_mode.is_some_and(|mode| matches!(mode.as_str(), "bypass" | "stateless" | "off")) {
        return true;
    }
    // Python applies `str()` to a non-string `cache_mode`; such a value can
    // never name a mode, so reading only strings is the same.
    let metadata_mode = metadata
        .and_then(|m| m.get("cache_mode"))
        .and_then(Value::as_str);
    metadata_mode.is_some_and(|mode| {
        let lowered = mode.to_lowercase();
        matches!(lowered.as_str(), "bypass" | "stateless" | "off")
    })
}

/// The session-bank restore mode a request asks for: `Some(true)` for
/// `inexact`, `Some(false)` for `exact` (any case), from the last
/// `x-mtplx-session-restore` header or else the metadata's `session_restore`
/// string; `None` for anything else, which keeps the server's
/// `--session-bank-restore`. An inexact restore's text may differ from a cold
/// run's; its hit reports `session_restore_precision`. A port extension:
/// Python always restores where the last turn ended, so it has no such switch.
#[must_use]
pub fn restore_inexact(headers: &HeaderMap, metadata: Option<&Value>) -> Option<bool> {
    let mode = |word: &str| match word.to_lowercase().as_str() {
        "inexact" => Some(true),
        "exact" => Some(false),
        _ => None,
    };
    header_last(headers, "x-mtplx-session-restore")
        .and_then(mode)
        .or_else(|| {
            metadata
                .and_then(|m| m.get("session_restore"))
                .and_then(Value::as_str)
                .and_then(mode)
        })
}

/// The content of the first message whose role is `system` or `developer`,
/// as text; `None` when no message has such a role.
#[must_use]
pub fn system_prompt(messages: &[Value]) -> Option<String> {
    for message in messages {
        let Some(role) = message.get("role").and_then(Value::as_str) else {
            continue;
        };
        if role != "system" && role != "developer" {
            continue;
        }
        return Some(message_content_text(message));
    }
    None
}

/// A message's content as text: `null` or missing is empty, a string as is,
/// an array joined from each item's text, and anything else through
/// [`py_str`].
fn message_content_text(message: &Value) -> String {
    match message.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(items)) => items.iter().map(content_item_text).collect(),
        Some(other) => py_str(other),
    }
}

/// One item of an array content: an object contributes its `text` value
/// through [`py_str`] (empty when absent), anything else its [`py_str`].
fn content_item_text(item: &Value) -> String {
    match item {
        Value::Object(map) => map.get("text").map_or_else(String::new, py_str),
        other => py_str(other),
    }
}

/// Whether the request is a background task: `max_tokens` at or under
/// [`BACKGROUND_MAX_TOKENS`] and one of an Open `WebUI` task header, a task
/// in the metadata, or a system prompt that differs from the server's main
/// one while the messages are exactly `[system, user]` or
/// `[developer, user]`.
#[must_use]
pub fn is_background_request(
    messages: &[Value],
    max_tokens: Option<usize>,
    headers: &HeaderMap,
    metadata: Option<&Value>,
    main_system_prompt: Option<&str>,
) -> bool {
    let Some(max_tokens) = max_tokens else {
        return false;
    };
    if max_tokens > BACKGROUND_MAX_TOKENS {
        return false;
    }
    let header_task = headers
        .get("x-openwebui-task")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|task| !task.is_empty());
    let metadata_task = metadata.is_some_and(|m| {
        m.get("task").is_some_and(truthy) || m.get("openwebui_task").is_some_and(truthy)
    });
    let system_mismatch = match (main_system_prompt, system_prompt(messages)) {
        (Some(main), Some(current)) if current != main => {
            let roles: Vec<&str> = messages
                .iter()
                .filter_map(|message| message.get("role").and_then(Value::as_str))
                .collect();
            roles == ["system", "user"] || roles == ["developer", "user"]
        }
        _ => false,
    };
    header_task || metadata_task || system_mismatch
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderMap, HeaderValue};
    use serde_json::json;

    use super::{
        BodyIds, Resolution, SessionId, cache_bypass, is_background_request, resolve_named,
        restore_inexact, system_prompt,
    };

    fn header_map(pairs: &[(&'static str, &'static str)]) -> HeaderMap {
        let mut headers = HeaderMap::new();
        for &(name, value) in pairs {
            headers.insert(name, HeaderValue::from_static(value));
        }
        headers
    }

    fn no_committed(_id: &str) -> Option<Vec<i64>> {
        None
    }

    fn resolve(headers: &HeaderMap) -> Resolution {
        resolve_named(headers, None, BodyIds::default(), &[], &no_committed)
    }

    #[test]
    fn the_first_non_blank_header_names_the_session() {
        // The ticket's header order wins over a later-listed header.
        let headers = header_map(&[("x-session-id", "b"), ("x-mtplx-session-id", "a")]);
        let resolution = resolve(&headers);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "a".to_owned(),
                source: "header.x-mtplx-session-id".to_owned(),
            })
        );
        assert_eq!(resolution.side_request, None);

        // The value is trimmed.
        let headers = header_map(&[("x-mtplx-session-id", "  c  ")]);
        let resolution = resolve(&headers);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "c".to_owned(),
                source: "header.x-mtplx-session-id".to_owned(),
            })
        );

        // A blank first header falls through to the next.
        let headers = header_map(&[("x-mtplx-session-id", "  "), ("x-session-id", "b")]);
        let resolution = resolve(&headers);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "b".to_owned(),
                source: "header.x-session-id".to_owned(),
            })
        );
    }

    #[test]
    fn the_last_value_of_a_repeated_header_wins() {
        let mut headers = HeaderMap::new();
        headers.append("x-session-id", HeaderValue::from_static("first"));
        headers.append("x-session-id", HeaderValue::from_static("last"));
        let resolution = resolve(&headers);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "last".to_owned(),
                source: "header.x-session-id".to_owned(),
            })
        );
    }

    #[test]
    fn a_claude_code_agent_id_joins_the_session_id() {
        let headers = header_map(&[
            ("x-claude-code-session-id", "s"),
            ("x-claude-code-agent-id", "g"),
        ]);
        let resolution = resolve(&headers);
        assert_eq!(resolution.side_request, None);
        let session = resolution.session.expect("a session");
        assert_eq!(session.id, "s:agent:g");
        assert_eq!(session.source, "header.x-claude-code-session-id");
        assert!(session.forks_when_busy());
        assert!(session.named());
    }

    #[test]
    fn an_auxiliary_claude_code_request_is_a_side_request() {
        let headers = header_map(&[
            ("x-claude-code-session-id", "s"),
            ("x-claude-code-request-class", "Auxiliary"),
            ("x-openwebui-chat-id", "u"),
        ]);
        let resolution = resolve(&headers);
        assert_eq!(
            resolution.side_request,
            Some("request_class_auxiliary".to_owned())
        );
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "u".to_owned(),
                source: "header.x-openwebui-chat-id".to_owned(),
            })
        );

        // The main class keeps the session.
        let headers = header_map(&[
            ("x-claude-code-session-id", "s"),
            ("x-claude-code-request-class", "main"),
        ]);
        let resolution = resolve(&headers);
        assert_eq!(resolution.side_request, None);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "s".to_owned(),
                source: "header.x-claude-code-session-id".to_owned(),
            })
        );
    }

    #[test]
    fn a_class_less_claude_code_request_checks_the_prompt_prefix() {
        let headers = header_map(&[("x-claude-code-session-id", "s")]);
        let committed: Vec<i64> = vec![7; 4096];

        // The prompt does not share the committed prefix.
        let prompt: Vec<i64> = vec![8; 4096];
        let resolution = resolve_named(&headers, None, BodyIds::default(), &prompt, &|_| {
            Some(committed.clone())
        });
        assert_eq!(
            resolution.side_request,
            Some("prompt_does_not_share_the_conversation_prefix".to_owned())
        );
        assert_eq!(resolution.session, None);

        // The prompt shares the prefix and is longer.
        let shared: Vec<i64> = vec![7; 5000];
        let resolution = resolve_named(&headers, None, BodyIds::default(), &shared, &|_| {
            Some(committed.clone())
        });
        assert_eq!(resolution.side_request, None);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "s".to_owned(),
                source: "header.x-claude-code-session-id".to_owned(),
            })
        );

        // A committed shorter than the threshold keeps the session.
        let short: Vec<i64> = vec![7; 100];
        let resolution = resolve_named(&headers, None, BodyIds::default(), &prompt, &|_| {
            Some(short.clone())
        });
        assert_eq!(resolution.side_request, None);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "s".to_owned(),
                source: "header.x-claude-code-session-id".to_owned(),
            })
        );
    }

    #[test]
    fn an_opencode_title_request_leaves_the_headers_for_the_metadata() {
        let headers = header_map(&[
            ("x-mtplx-client", "opencode"),
            ("x-mtplx-request-kind", "title"),
            ("x-session-affinity", "s"),
            ("x-session-id", "s"),
        ]);
        let metadata = json!({"session_id": "m"});
        let resolution = resolve_named(
            &headers,
            Some(&metadata),
            BodyIds::default(),
            &[],
            &no_committed,
        );
        assert_eq!(
            resolution.side_request,
            Some("request_kind_title".to_owned())
        );
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "m".to_owned(),
                source: "metadata.session_id".to_owned(),
            })
        );
    }

    #[test]
    fn metadata_is_read_in_order_and_strings_are_not_trimmed() {
        let empty = HeaderMap::new();

        // An empty session_id falls through to the next key.
        let metadata = json!({"session_id": "", "chat_id": 12});
        let resolution = resolve_named(
            &empty,
            Some(&metadata),
            BodyIds::default(),
            &[],
            &no_committed,
        );
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "12".to_owned(),
                source: "metadata.chat_id".to_owned(),
            })
        );

        // A metadata string is not trimmed.
        let metadata = json!({"session_id": " x "});
        let resolution = resolve_named(
            &empty,
            Some(&metadata),
            BodyIds::default(),
            &[],
            &no_committed,
        );
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: " x ".to_owned(),
                source: "metadata.session_id".to_owned(),
            })
        );

        // A whole float prints with its trailing `.0`, a bool as Python.
        let metadata = json!({"session_id": 5.0});
        let resolution = resolve_named(
            &empty,
            Some(&metadata),
            BodyIds::default(),
            &[],
            &no_committed,
        );
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "5.0".to_owned(),
                source: "metadata.session_id".to_owned(),
            })
        );

        let metadata = json!({"session_id": true});
        let resolution = resolve_named(
            &empty,
            Some(&metadata),
            BodyIds::default(),
            &[],
            &no_committed,
        );
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "True".to_owned(),
                source: "metadata.session_id".to_owned(),
            })
        );
    }

    #[test]
    fn the_body_names_the_session_when_headers_and_metadata_do_not() {
        let empty = HeaderMap::new();

        let user = json!("u");
        let chat_id = json!("c");
        let body = BodyIds {
            user: Some(&user),
            chat_id: Some(&chat_id),
            conversation_id: None,
        };
        let resolution = resolve_named(&empty, None, body, &[], &no_committed);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "u".to_owned(),
                source: "user".to_owned(),
            })
        );

        let conversation_id = json!("c");
        let body = BodyIds {
            user: None,
            chat_id: None,
            conversation_id: Some(&conversation_id),
        };
        let resolution = resolve_named(&empty, None, body, &[], &no_committed);
        assert_eq!(
            resolution.session,
            Some(SessionId {
                id: "c".to_owned(),
                source: "conversation_id".to_owned(),
            })
        );

        let resolution = resolve_named(&empty, None, BodyIds::default(), &[], &no_committed);
        assert_eq!(resolution.session, None);

        // A source the resolver never produces is not named.
        let made_up = SessionId {
            id: String::new(),
            source: "new".to_owned(),
        };
        assert!(!made_up.named());
    }

    #[test]
    fn cache_bypass_reads_the_header_and_the_metadata() {
        let headers = header_map(&[("x-mtplx-cache-mode", "Bypass")]);
        assert!(cache_bypass(&headers, None));

        // The header is lowercased but not trimmed.
        let headers = header_map(&[("x-mtplx-cache-mode", " off")]);
        assert!(!cache_bypass(&headers, None));

        assert!(cache_bypass(
            &HeaderMap::new(),
            Some(&json!({"cache_mode": "STATELESS"}))
        ));
        // A non-string cache_mode can never name a mode.
        assert!(!cache_bypass(
            &HeaderMap::new(),
            Some(&json!({"cache_mode": 1}))
        ));
    }

    #[test]
    fn restore_inexact_reads_the_header_then_the_metadata() {
        assert_eq!(restore_inexact(&HeaderMap::new(), None), None);
        let headers = header_map(&[("x-mtplx-session-restore", "Inexact")]);
        assert_eq!(restore_inexact(&headers, None), Some(true));
        let headers = header_map(&[("x-mtplx-session-restore", "exact")]);
        assert_eq!(
            restore_inexact(&headers, Some(&json!({"session_restore": "inexact"}))),
            Some(false)
        );
        // An unknown header word leaves the metadata to decide.
        let headers = header_map(&[("x-mtplx-session-restore", "sometimes")]);
        assert_eq!(
            restore_inexact(&headers, Some(&json!({"session_restore": "INEXACT"}))),
            Some(true)
        );
        assert_eq!(
            restore_inexact(&HeaderMap::new(), Some(&json!({"session_restore": 1}))),
            None
        );
    }

    #[test]
    fn system_prompt_takes_the_first_system_or_developer_message() {
        assert_eq!(system_prompt(&[]), None);
        assert_eq!(
            system_prompt(&[json!({"role": "user", "content": "hi"})]),
            None
        );

        let messages = [json!({"role": "system", "content": "be brief"})];
        assert_eq!(system_prompt(&messages), Some("be brief".to_owned()));

        // An array content joins each item's text.
        let messages = [json!({
            "role": "developer",
            "content": [{"text": "a"}, {"type": "x"}, "b"],
        })];
        assert_eq!(system_prompt(&messages), Some("ab".to_owned()));
    }

    #[test]
    fn background_requests_are_small_task_requests() {
        let task_headers = header_map(&[("x-openwebui-task", "title")]);
        let empty = HeaderMap::new();

        // Above the bound, even with the task header.
        assert!(!is_background_request(
            &[],
            Some(49),
            &task_headers,
            None,
            None
        ));

        // At the bound, with the task header.
        assert!(is_background_request(
            &[],
            Some(48),
            &task_headers,
            None,
            None
        ));

        // A task in the metadata.
        let metadata = json!({"openwebui_task": "tags"});
        assert!(is_background_request(
            &[],
            Some(48),
            &empty,
            Some(&metadata),
            None
        ));

        // A system prompt that differs from the main one, over exactly
        // [system, user].
        let messages = [
            json!({"role": "system", "content": "side"}),
            json!({"role": "user", "content": "hi"}),
        ];
        assert!(is_background_request(
            &messages,
            Some(48),
            &empty,
            None,
            Some("main prompt")
        ));

        // An assistant message in between breaks the shape.
        let messages = [
            json!({"role": "system", "content": "side"}),
            json!({"role": "assistant", "content": "hello"}),
            json!({"role": "user", "content": "hi"}),
        ];
        assert!(!is_background_request(
            &messages,
            Some(48),
            &empty,
            None,
            Some("main prompt")
        ));

        // No main system prompt to differ from.
        assert!(!is_background_request(
            &messages,
            Some(48),
            &empty,
            None,
            None
        ));
    }
}
