//! The default-on agent request policy of the live Python server.
//!
//! Before the Qwen4 clean-room encoder renders a chat prompt, Python resolves a
//! request policy (`request_policy.py:481`) whose default posture
//! (`MTPLX_AGENT_REWRITES` unset) is passthrough for the legacy steering and
//! compaction machinery (`openai.py:15652`). The pieces below still run by
//! default and are ported here:
//!
//! * [`canonicalize_simple_chitchat_history`] (`openai.py:15445`): on a
//!   simple-chitchat plain-chat turn only the system messages before the latest
//!   user message and that user message survive.
//! * `_canonicalize_agent_transcript` (`openai.py:17099`) when tools are
//!   active: aborted assistant turns are removed, OpenCode tool-call preamble
//!   text is stripped, and `_canonicalize_user_retry_pollution`
//!   (`openai.py:15389`) collapses repeated user text, drops duplicate user
//!   messages and merges consecutive user messages. Legacy content compaction
//!   and heuristic drops stay off under the default posture.
//! * The trailing no-tools direct-reply contract (`openai.py:11759`, sentinel
//!   `MTPLX direct reply turn:`) and post-tool answer contract
//!   (`openai.py:11810`, sentinel `MTPLX post-tool answer turn:`) when the
//!   request declares tools, they are inactive (`tool_choice` disables them)
//!   and the latest user turn is not simple chitchat.
//! * The prompt's tool section omits tools the client loads on demand
//!   (`request_policy.py:588`).
//!
//! `tools/parity/agent_policy_ref.py` records the Python outputs (messages
//! after the policy and Qwen4 prompt ids) in `agent-policy-ref.json`; the tests
//! below check the Rust policy against it.

use std::borrow::Cow;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::http::HeaderMap;
use mtplx_api::request::py_repr;
use serde_json::{Value, json};

/// The sentinel that marks a no-tools direct-reply contract message.
pub(crate) const NO_TOOL_SENTINEL: &str = "MTPLX direct reply turn:";
/// The sentinel that marks a post-tool answer contract message.
pub(crate) const POST_TOOL_SENTINEL: &str = "MTPLX post-tool answer turn:";
/// How long the contract's date line stays pinned across idle gaps
/// (`_DATE_LINE_IDLE_REFRESH_S`).
const DATE_LINE_IDLE_REFRESH: Duration = Duration::from_secs(15 * 60);

/// The live agent-rewrite posture (`_agent_rewrites_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentRewritesMode {
    /// `MTPLX_AGENT_REWRITES` unset: legacy compaction and steering are off,
    /// while the default-on contracts and transcript canonicalization run.
    Default,
    /// `MTPLX_AGENT_REWRITES=on` restores the legacy machinery. The port only
    /// implements the default-on subset; see the module report.
    On,
    /// `MTPLX_AGENT_REWRITES=off` is the hard passthrough guarantee: no turn
    /// contracts. Transcript canonicalization still runs, as Python runs it
    /// outside the rewrite gate.
    Off,
}

/// What one request resolves to before the Qwen4 encoder runs.
pub(crate) struct Policy<'a> {
    /// The messages the encoder renders.
    pub(crate) messages: Cow<'a, [Value]>,
    /// Tool specs the prompt's tool section renders (deferred tools removed).
    pub(crate) prompt_tools: Vec<Value>,
    /// Whether the declared tools are active for this request.
    pub(crate) tools_active: bool,
    /// Whether transcript canonicalization ran in its tool-active form.
    pub(crate) agent_transcript_tools_active: bool,
    /// Whether the request's client hint is OpenCode.
    pub(crate) opencode_client: bool,
    /// Whether the no-tools direct-reply contract was appended.
    pub(crate) no_tools_contract_active: bool,
    /// Whether the post-tool answer contract was appended.
    pub(crate) post_tool_answer_contract_active: bool,
}

/// The request fields the policy reads.
pub(crate) struct Request<'a> {
    /// The request's chat messages as sent.
    pub(crate) messages: &'a [Value],
    /// The normalized declared tool specs (`requested_tool_specs`).
    pub(crate) tools: &'a [Value],
    /// The request's `tool_choice`, if present.
    pub(crate) tool_choice: Option<&'a Value>,
    /// The request headers (for the OpenCode client hint).
    pub(crate) headers: &'a HeaderMap,
    /// The request's `metadata` object, if any.
    pub(crate) metadata: Option<&'a Value>,
    /// Tool names the client loads on demand and the prompt must not list.
    pub(crate) deferred: &'a [String],
    /// True for the chat route; false for the encode-only `count_tokens`
    /// policy, which adds no turn contracts and never strips OpenCode
    /// preambles (`request_policy.py:655`).
    pub(crate) chat: bool,
}

/// Resolve the live policy for one request.
#[must_use]
pub(crate) fn resolve(request: Request<'_>) -> Policy<'_> {
    resolve_with(
        request,
        parse_agent_rewrites_mode(&std::env::var("MTPLX_AGENT_REWRITES").unwrap_or_default()),
        &current_date_line(),
    )
}

/// Resolve the policy with an explicit rewrite posture and contract date line.
/// The runtime calls [`resolve`]; tests pin the posture and date so a recorded
/// fixture stays reproducible across days.
fn resolve_with<'a>(request: Request<'a>, mode: AgentRewritesMode, date_line: &str) -> Policy<'a> {
    let opencode_client = is_opencode_client(request.headers, request.metadata);
    let tools_active =
        !request.tools.is_empty() && !tool_choice_disables_tools(request.tool_choice);
    let raw_tool_result_history_present = request
        .messages
        .iter()
        .any(|message| role_lower(message) == "tool");
    let agent_transcript_tools_active = tools_active
        || (request.chat
            && !request.tools.is_empty()
            && raw_tool_result_history_present
            && is_read_only_inspection_request(&last_user_text(request.messages)));
    let prompt_tools = without_deferred_tools(request.tools, request.deferred);
    let canonical = canonicalize_agent_transcript(
        request.messages,
        agent_transcript_tools_active,
        opencode_client && request.chat,
    );
    // The activation predicates read the ORIGINAL request messages, like
    // `_should_add_no_tool_contract` and `_turn_tail_contains_tool_results`.
    let no_tools_contract_applies = request.chat
        && mode != AgentRewritesMode::Off
        && !request.tools.is_empty()
        && !tools_active
        && !is_simple_chitchat_text(&last_user_text(request.messages));
    let post_tool_answer_contract_active =
        no_tools_contract_applies && turn_tail_contains_tool_results(request.messages);
    let no_tools_contract_active = no_tools_contract_applies && !post_tool_answer_contract_active;
    let messages = if post_tool_answer_contract_active {
        Cow::Owned(with_post_tool_answer_contract(&canonical, date_line))
    } else if no_tools_contract_active {
        Cow::Owned(with_no_tool_contract(&canonical))
    } else {
        canonical
    };
    Policy {
        messages,
        prompt_tools,
        tools_active,
        agent_transcript_tools_active,
        opencode_client,
        no_tools_contract_active,
        post_tool_answer_contract_active,
    }
}

/// `_agent_rewrites_mode`: `on`, `off` or the unset `default` posture.
#[must_use]
fn parse_agent_rewrites_mode(raw: &str) -> AgentRewritesMode {
    match raw.trim().to_lowercase().as_str() {
        "on" | "1" | "true" | "yes" | "legacy" => AgentRewritesMode::On,
        "off" | "0" | "false" | "no" | "passthrough" => AgentRewritesMode::Off,
        _ => AgentRewritesMode::Default,
    }
}

/// `_without_deferred_tools`: the prompt renders every declared tool except
/// the ones the client loads on demand.
#[must_use]
fn without_deferred_tools(tools: &[Value], deferred: &[String]) -> Vec<Value> {
    if deferred.is_empty() {
        return tools.to_vec();
    }
    tools
        .iter()
        .filter(|tool| tool_spec_name(tool).is_none_or(|name| !deferred.iter().any(|d| d == &name)))
        .cloned()
        .collect()
}

/// `_tool_spec_name`: `function.name` when `function` is an object, else a
/// top-level `name`, stripped and non-empty.
#[must_use]
fn tool_spec_name(tool: &Value) -> Option<String> {
    let Value::Object(object) = tool else {
        return None;
    };
    let name = match object.get("function") {
        Some(Value::Object(function)) => function.get("name"),
        _ => object.get("name"),
    }?;
    if name.is_null() {
        return None;
    }
    let text = python_str(name);
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// `_tool_choice_disables_tools`: `"none"` (any case and outer whitespace) or
/// an object whose truthy `type` or `mode` is `"none"`.
#[must_use]
pub(crate) fn tool_choice_disables_tools(tool_choice: Option<&Value>) -> bool {
    match tool_choice {
        None => false,
        Some(Value::String(choice)) => choice.trim().to_lowercase() == "none",
        Some(Value::Object(object)) => {
            let value = object
                .get("type")
                .filter(|value| truthy(Some(value)))
                .or_else(|| object.get("mode").filter(|value| truthy(Some(value))));
            matches!(value, Some(Value::String(choice)) if choice.trim().to_lowercase() == "none")
        }
        _ => false,
    }
}

/// `_is_opencode_client`: the per-request client hint names OpenCode.
#[must_use]
fn is_opencode_client(headers: &HeaderMap, metadata: Option<&Value>) -> bool {
    if let Some(explicit) = explicit_client_hint(headers, metadata) {
        return explicit.contains("opencode");
    }
    let user_agent = header_text(headers, "user-agent").to_lowercase();
    // `_request_client_hint_from_request` checks claude-cli before opencode.
    if user_agent.contains("claude-cli") {
        return false;
    }
    user_agent.contains("opencode")
}

/// The explicit client header or metadata label, normalized as
/// `_request_client_hint_from_request` returns it.
#[must_use]
fn explicit_client_hint(headers: &HeaderMap, metadata: Option<&Value>) -> Option<String> {
    for name in ["x-mtplx-client", "x-client-name"] {
        if let Some(value) = headers.get(name).and_then(|value| value.to_str().ok())
            && !value.is_empty()
        {
            return Some(normalize_client_hint(value));
        }
    }
    let object = metadata?.as_object()?;
    for key in ["client", "client_label"] {
        if let Some(value) = object.get(key).filter(|value| truthy(Some(value))) {
            let text = python_str(value);
            if !text.is_empty() {
                return Some(normalize_client_hint(&text));
            }
        }
    }
    None
}

/// `str(explicit).strip().lower().replace(" ", "_")`.
#[must_use]
fn normalize_client_hint(hint: &str) -> String {
    hint.trim().to_lowercase().replace(' ', "_")
}

/// A header value as UTF-8 text, or empty.
#[must_use]
fn header_text<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
}

/// `_last_user_text`: the content text of the last exact-`user` message,
/// stripped. A differently-cased role is skipped, as Python skips it.
#[must_use]
fn last_user_text(messages: &[Value]) -> String {
    for message in messages.iter().rev() {
        if role_str(message) != "user" {
            continue;
        }
        return content_to_text(message).trim().to_owned();
    }
    String::new()
}

/// `_turn_tail_contains_tool_results`: scanning from the end, a tool result
/// before the next user message means this turn already ran tools.
#[must_use]
fn turn_tail_contains_tool_results(messages: &[Value]) -> bool {
    for message in messages.iter().rev() {
        let role = role_lower(message);
        if role == "user" {
            return false;
        }
        if role == "tool" {
            return true;
        }
    }
    false
}

/// `_canonicalize_agent_transcript` under the live default posture.
#[must_use]
fn canonicalize_agent_transcript<'a>(
    messages: &'a [Value],
    tools_active: bool,
    strip_tool_call_preamble_text: bool,
) -> Cow<'a, [Value]> {
    if !tools_active {
        return canonicalize_simple_chitchat_history(messages);
    }
    let mut canonical: Vec<Value> = Vec::with_capacity(messages.len());
    for message in messages {
        let role = role_lower(message);
        if role == "assistant" {
            if declares_aborted_assistant_turn(message) {
                continue;
            }
            if strip_tool_call_preamble_text
                && tool_calls_truthy(message)
                && !content_to_text(message).trim().is_empty()
            {
                let mut stripped = message.clone();
                set_content(&mut stripped, Value::String(String::new()));
                canonical.push(stripped);
                continue;
            }
        }
        canonical.push(message.clone());
    }
    Cow::Owned(canonicalize_user_retry_pollution(canonical))
}

/// `_canonicalize_simple_chitchat_history` with
/// `replace_system_prompt=False`: on a simple-chitchat latest user turn keep
/// the system messages before it and that user message only.
#[must_use]
fn canonicalize_simple_chitchat_history<'a>(messages: &'a [Value]) -> Cow<'a, [Value]> {
    let mut latest_user_index: Option<usize> = None;
    let mut latest_user_text = String::new();
    for (index, message) in messages.iter().enumerate() {
        if role_lower(message) != "user" {
            continue;
        }
        latest_user_index = Some(index);
        latest_user_text = content_to_text(message);
    }
    let Some(latest_user_index) = latest_user_index else {
        return Cow::Borrowed(messages);
    };
    if !is_simple_chitchat_text(&latest_user_text) {
        return Cow::Borrowed(messages);
    }
    let mut preserved: Vec<Value> = Vec::with_capacity(messages.len());
    for message in &messages[..latest_user_index] {
        if role_lower(message) == "system" {
            preserved.push(message.clone());
        }
    }
    preserved.push(messages[latest_user_index].clone());
    if preserved.len() == messages.len() {
        return Cow::Borrowed(messages);
    }
    Cow::Owned(preserved)
}

/// `_message_declares_aborted_assistant_turn`: an assistant message with no
/// tool calls and an abort/cancel/error status in one of its extra fields.
#[must_use]
fn declares_aborted_assistant_turn(message: &Value) -> bool {
    if role_str(message) != "assistant" || tool_calls_truthy(message) {
        return false;
    }
    let Some(object) = message.as_object() else {
        return false;
    };
    for key in ["status", "finish_reason", "error", "stop_reason"] {
        let Some(value) = object.get(key).filter(|value| !value.is_null()) else {
            continue;
        };
        let text = python_str(value).to_lowercase();
        if matches!(
            text.as_str(),
            "abort" | "aborted" | "cancel" | "cancelled" | "error"
        ) || text.contains("abort")
            || text.contains("cancel")
            || text.contains("messageabortederror")
        {
            return true;
        }
    }
    false
}

/// `_canonicalize_user_retry_pollution`: collapse repeated user text, drop a
/// duplicate user message, and merge consecutive user messages. In the
/// default posture the assistant-drop heuristic that changes the merge branch
/// (`stats.skipped_repeated_assistant_messages`) is always off.
#[must_use]
fn canonicalize_user_retry_pollution(messages: Vec<Value>) -> Vec<Value> {
    if messages.is_empty() {
        return messages;
    }
    let mut canonical: Vec<Value> = Vec::with_capacity(messages.len());
    for message in messages {
        if !message.is_object() {
            canonical.push(message);
            continue;
        }
        let role = role_lower(&message);
        let mut candidate = message;
        if role == "user" && !message_has_nontext_parts(&candidate) {
            let text = content_to_text(&candidate);
            if let Some(collapsed) = collapse_repeated_user_text(&text) {
                set_content(&mut candidate, Value::String(collapsed));
            }
        }
        if role == "user"
            && canonical
                .last()
                .is_some_and(|previous| role_lower(previous) == "user")
        {
            let previous_nontext = canonical.last().is_some_and(message_has_nontext_parts);
            if previous_nontext || message_has_nontext_parts(&candidate) {
                canonical.push(candidate);
                continue;
            }
            let previous_text = {
                let previous = canonical.last().expect("a previous user message");
                content_to_text(previous).trim().to_owned()
            };
            let current_text = content_to_text(&candidate).trim().to_owned();
            let previous_key = retry_user_key(&previous_text);
            let current_key = retry_user_key(&current_text);
            if previous_key.is_some() && previous_key == current_key {
                *canonical.last_mut().expect("a previous user message") = candidate;
                continue;
            }
            if is_simple_chitchat_text(&previous_text) && is_simple_chitchat_text(&current_text) {
                *canonical.last_mut().expect("a previous user message") = candidate;
                continue;
            }
            let merged = match (previous_text.is_empty(), current_text.is_empty()) {
                (true, true) => String::new(),
                (true, false) => current_text,
                (false, true) => previous_text,
                (false, false) => format!("{previous_text}\n\n{current_text}"),
            };
            set_content(&mut candidate, Value::String(merged));
            *canonical.last_mut().expect("a previous user message") = candidate;
            continue;
        }
        canonical.push(candidate);
    }
    canonical
}

/// `_message_has_nontext_parts`: structured content that carries non-text
/// parts (images, audio, or any other non-text list item).
#[must_use]
fn message_has_nontext_parts(message: &Value) -> bool {
    let Some(Value::Array(items)) = message.get("content") else {
        return false;
    };
    for item in items {
        match item {
            Value::Object(object) => {
                let text_type = match object.get("type") {
                    None | Some(Value::Null) => true,
                    Some(Value::String(kind)) => kind == "text",
                    Some(_) => false,
                };
                if !text_type || object.contains_key("image_url") {
                    return true;
                }
            }
            Value::String(_) => {}
            _ => return true,
        }
    }
    false
}

/// `_collapse_repeated_user_text`: an exact tandem repeat split in half, or a
/// repeated simple-chitchat phrase collapsed to its canonical form.
#[must_use]
fn collapse_repeated_user_text(text: &str) -> Option<String> {
    let stripped = text.trim();
    let key = retry_user_key(stripped);
    if key.is_some()
        && stripped.chars().count() >= 16
        && let Some(first) = first_tandem_split(stripped)
    {
        return Some(first);
    }
    collapse_repeated_simple_chitchat_text(stripped)
}

/// `_first_tandem_split`: the first split from index 8 whose two trimmed
/// halves have the same retry key. Both keys may be absent (`None == None`),
/// matching Python's equality check.
#[must_use]
fn first_tandem_split(stripped: &str) -> Option<String> {
    if stripped.is_ascii() {
        return first_tandem_split_ascii(stripped);
    }
    first_tandem_split_by_scan(stripped)
}

/// The ASCII fast path. Equal retry keys imply equal non-space character
/// counts, or both keys under eight characters (both `None`); skipping the
/// other splits avoids `_retry_user_key` on every split of a long prompt
/// (Python's `_first_tandem_split` fast path exists for the same reason).
#[must_use]
fn first_tandem_split_ascii(stripped: &str) -> Option<String> {
    let bytes = stripped.as_bytes();
    let size = bytes.len();
    let is_space = |byte: u8| matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    let total_non_space = bytes.iter().filter(|byte| !is_space(**byte)).count();
    let mut non_space_first = bytes[..8.min(size)]
        .iter()
        .filter(|byte| !is_space(**byte))
        .count();
    let mut last_end = bytes[..8.min(size)]
        .iter()
        .rposition(|byte| !is_space(*byte))
        .map_or(0, |index| index + 1);
    let mut next_start = 0usize;
    let mut last_pair: Option<(usize, usize)> = None;
    for split in 8..size {
        if next_start < split {
            next_start = split;
            while next_start < size && is_space(bytes[next_start]) {
                next_start += 1;
            }
        }
        let non_space_second = total_non_space - non_space_first;
        if non_space_first > 0
            && non_space_second > 0
            && (non_space_first == non_space_second
                || (non_space_first <= 7 && non_space_second <= 7))
        {
            let pair = (last_end, next_start);
            if last_pair != Some(pair) {
                last_pair = Some(pair);
                let first = stripped[..last_end].trim();
                let second = stripped[next_start..].trim();
                if !first.is_empty()
                    && !second.is_empty()
                    && retry_user_key(first) == retry_user_key(second)
                {
                    return Some(first.to_owned());
                }
            }
        }
        if !is_space(bytes[split]) {
            non_space_first += 1;
            last_end = split + 1;
        }
    }
    None
}

/// The linear scan Python falls back to for non-ASCII text.
#[must_use]
fn first_tandem_split_by_scan(stripped: &str) -> Option<String> {
    let chars: Vec<char> = stripped.chars().collect();
    for split in 8..chars.len() {
        let first: String = chars[..split].iter().collect();
        let second: String = chars[split..].iter().collect();
        let first = first.trim();
        let second = second.trim();
        if first.is_empty() || second.is_empty() {
            continue;
        }
        if retry_user_key(first) == retry_user_key(second) {
            return Some(first.to_owned());
        }
    }
    None
}

/// `_retry_user_key`: whitespace-normalized lowercase text, 8 to 4,000
/// characters, else `None`.
#[must_use]
fn retry_user_key(text: &str) -> Option<String> {
    let key = collapse_ws_lower(text)
        .trim_matches(|c| matches!(c, ' ' | '\t' | '\r' | '\n'))
        .to_owned();
    let length = key.chars().count();
    (8..=4000).contains(&length).then_some(key)
}

/// `_simple_chitchat_compact_key`: lowercase ASCII letters and digits only.
#[must_use]
fn simple_chitchat_compact_key(text: &str) -> String {
    text.trim()
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

/// `_SIMPLE_CHITCHAT_COMPACT_CANONICAL`, ordered longest key first as Python
/// sorts it for repeated-phrase matching.
const SIMPLE_CHITCHAT_CANONICAL: &[(&str, &str)] = &[
    ("heyhowareyoudoing", "hey, how are you doing?"),
    ("hihowareyoudoing", "hi, how are you doing?"),
    ("hellohowareyou", "hello, how are you?"),
    ("hihowareudoing", "hi, how are you doing?"),
    ("heyhowareyou", "hey, how are you?"),
    ("hihowareyou", "hi, how are you?"),
    ("howsitgoing", "how's it going?"),
    ("hellothere", "hello there"),
    ("heyhowyou", "hey, how are you?"),
    ("howareyou", "how are you?"),
    ("heythere", "hey there"),
    ("hihowyou", "hi, how are you?"),
    ("hithere", "hi there"),
    ("howareu", "how are you?"),
    ("whatsup", "what's up?"),
    ("howyou", "how are you?"),
    ("hello", "hello"),
    ("howdy", "howdy"),
    ("howru", "how are you?"),
    ("hey", "hey"),
    ("sup", "sup"),
    ("hi", "hi"),
    ("yo", "yo"),
];

/// `_collapse_repeated_simple_chitchat_text`: a canonical chitchat phrase
/// repeated two to six times, concatenated without separators.
#[must_use]
fn collapse_repeated_simple_chitchat_text(text: &str) -> Option<String> {
    let compact = simple_chitchat_compact_key(text);
    if compact.is_empty() || compact.len() > 160 {
        return None;
    }
    for &(key, canonical) in SIMPLE_CHITCHAT_CANONICAL {
        let key_len = key.len();
        if compact.len() <= key_len || compact.len() % key_len != 0 {
            continue;
        }
        let repeat_count = compact.len() / key_len;
        if (2..=6).contains(&repeat_count) && compact == key.repeat(repeat_count) {
            return Some(canonical.to_owned());
        }
    }
    None
}

/// `_is_compact_simple_chitchat_key`.
#[must_use]
fn is_compact_simple_chitchat_key(compact: &str) -> bool {
    SIMPLE_CHITCHAT_CANONICAL
        .iter()
        .any(|(key, _)| *key == compact)
        || collapse_repeated_simple_chitchat_text(compact).is_some()
}

/// `_is_simple_chitchat_text`: a short greeting or thanks-style turn with no
/// coding/action words.
#[must_use]
fn is_simple_chitchat_text(text: &str) -> bool {
    let mut normalized = collapse_ws_lower(text);
    normalized = normalized
        .trim_matches(|c| matches!(c, ' ' | '.' | '!' | '?'))
        .to_owned();
    if normalized.is_empty() || normalized.chars().count() > 80 {
        return false;
    }
    const ACTION_WORDS: &[&str] = &[
        "read",
        "write",
        "edit",
        "fix",
        "build",
        "run",
        "test",
        "debug",
        "implement",
        "create",
        "search",
        "find",
        "open",
        "inspect",
        "refactor",
        "package",
        "file",
        "folder",
        "directory",
        "code",
        "script",
        "npm",
        "git",
    ];
    let words = word_tokens(&normalized);
    if words.iter().any(|word| ACTION_WORDS.contains(word)) {
        return false;
    }
    if is_compact_simple_chitchat_key(&simple_chitchat_compact_key(&normalized)) {
        return true;
    }
    fullmatch_greeting_pattern(&normalized) || fullmatch_how_pattern(&normalized)
}

/// `(hi|hello|hey|yo|sup|howdy)([, ]+(there|codex|mtplx|please|thanks|thank you))*([, ]+how ...)?`
#[must_use]
fn fullmatch_greeting_pattern(text: &str) -> bool {
    const GREETINGS: &[&str] = &["hi", "hello", "hey", "yo", "sup", "howdy"];
    GREETINGS
        .iter()
        .any(|greeting| text.strip_prefix(greeting).is_some_and(match_greeting_tail))
}

/// The tail of the greeting pattern after the greeting word.
#[must_use]
fn match_greeting_tail(rest: &str) -> bool {
    if rest.is_empty() {
        return true;
    }
    let separator = rest.chars().take_while(|c| matches!(c, ' ' | ',')).count();
    if separator == 0 {
        return false;
    }
    let after = &rest[separator..];
    if let Some(how_rest) = after.strip_prefix("how")
        && let Some(how_rest) = how_rest.strip_prefix(' ')
        && match_how_clause(how_rest)
    {
        return true;
    }
    const TAIL_WORDS: &[&str] = &["thank you", "there", "codex", "mtplx", "please", "thanks"];
    for word in TAIL_WORDS {
        if let Some(remainder) = after.strip_prefix(word)
            && match_greeting_tail(remainder)
        {
            return true;
        }
    }
    false
}

/// `how ((are|r) )?(you|u)( doing| today)?` after the `how ` prefix.
#[must_use]
fn match_how_clause(rest: &str) -> bool {
    let rest = rest
        .strip_prefix("are ")
        .or_else(|| rest.strip_prefix("r "))
        .unwrap_or(rest);
    let Some(rest) = rest.strip_prefix("you").or_else(|| rest.strip_prefix('u')) else {
        return false;
    };
    rest.is_empty() || rest == " doing" || rest == " today"
}

/// `(how ((are|r) )?(you|u)( doing| today)?|how'?s it going|what'?s up)`
#[must_use]
fn fullmatch_how_pattern(text: &str) -> bool {
    if let Some(rest) = text.strip_prefix("how ")
        && match_how_clause(rest)
    {
        return true;
    }
    matches!(
        text,
        "how's it going" | "hows it going" | "what's up" | "whats up"
    )
}

/// `_is_read_only_inspection_request`: a review/summary/assessment request
/// (or an upgrade recommendation) that does not also ask for a mutation,
/// unless it explicitly says it is read-only.
#[must_use]
fn is_read_only_inspection_request(text: &str) -> bool {
    let normalized = collapse_ws_lower(text);
    if normalized.is_empty() {
        return false;
    }
    let recommendation_request = recommendation_request(&normalized);
    if !inspection_request(&normalized) && !recommendation_request {
        return false;
    }
    if mutating_request(&normalized) {
        return recommendation_request || negation_request(&normalized);
    }
    true
}

/// `_READ_ONLY_INSPECTION_REQUEST_RE`.
#[must_use]
fn inspection_request(normalized: &str) -> bool {
    const SINGLE_WORDS: &[&str] = &[
        "review",
        "evaluate",
        "evaluation",
        "assess",
        "audit",
        "inspect",
        "summarize",
        "summarise",
        "quality",
        "strength",
        "strengths",
        // `weaknesses?` in Python's pattern matches "weaknesse" or
        // "weaknesses", not the singular "weakness".
        "weaknesse",
        "weaknesses",
        "diagnose",
        "diagnosis",
    ];
    let spans = word_spans(normalized);
    if spans.iter().any(|span| SINGLE_WORDS.contains(&span.text)) {
        return true;
    }
    if has_phrase(normalized, &spans, &["improvement", "plan"])
        || has_phrase(normalized, &spans, &["identify", "issue"])
        || has_phrase(normalized, &spans, &["identify", "the", "issue"])
        || has_phrase(normalized, &spans, &["look", "through"])
    {
        return true;
    }
    contains_bounded_literal(normalized, "read-only")
}

/// `_MUTATING_REQUEST_RE`.
#[must_use]
fn mutating_request(normalized: &str) -> bool {
    const MUTATING_WORDS: &[&str] = &[
        "fix",
        "implement",
        "edit",
        "write",
        "create",
        "build",
        "modify",
        "add",
        "remove",
        "delete",
        "refactor",
        "rewrite",
        "generate",
        "install",
        "update",
        "upgrade",
        "change",
        "patch",
    ];
    word_spans(normalized)
        .iter()
        .any(|span| MUTATING_WORDS.contains(&span.text))
}

/// `_READ_ONLY_RECOMMENDATION_REQUEST_RE`.
#[must_use]
fn recommendation_request(normalized: &str) -> bool {
    const TARGETS: &[&str] = &[
        "upgrade",
        "upgrades",
        "improvement",
        "improvements",
        "change",
        "changes",
    ];
    const VERBS: &[&str] = &["do", "make"];
    let spans = word_spans(normalized);
    for quantifier in ["what", "which"] {
        for target in TARGETS {
            for verb in VERBS {
                for modal in ["do", "would"] {
                    for subject in ["i", "we"] {
                        if has_phrase(
                            normalized,
                            &spans,
                            &[
                                quantifier, target, modal, "you", "think", subject, "should", verb,
                            ],
                        ) || has_phrase(
                            normalized,
                            &spans,
                            &[quantifier, target, modal, "you", subject, "should", verb],
                        ) {
                            return true;
                        }
                    }
                }
                for subject in ["i", "we"] {
                    if has_phrase(
                        normalized,
                        &spans,
                        &[quantifier, target, "should", subject, verb],
                    ) {
                        return true;
                    }
                }
            }
        }
    }
    // \b(?:recommend|suggest)\b.{0,80}\b(?:upgrade|...|changes)\b
    for source in &spans {
        if source.text != "recommend" && source.text != "suggest" {
            continue;
        }
        for target in &spans {
            if target.start <= source.end || !TARGETS.contains(&target.text) {
                continue;
            }
            if normalized[source.end..target.start].chars().count() <= 80 {
                return true;
            }
        }
    }
    false
}

/// The read-only exception to [`mutating_request`]:
/// `\b(no edits?|without editing|read-only)\b|\bdo not (?:edit|modify|write|change)\b|\bdon't ...\b`.
#[must_use]
fn negation_request(normalized: &str) -> bool {
    let spans = word_spans(normalized);
    if has_phrase(normalized, &spans, &["no", "edit"])
        || has_phrase(normalized, &spans, &["no", "edits"])
        || has_phrase(normalized, &spans, &["without", "editing"])
        || contains_bounded_literal(normalized, "read-only")
    {
        return true;
    }
    for verb in ["edit", "modify", "write", "change"] {
        if has_phrase(normalized, &spans, &["do", "not", verb]) {
            return true;
        }
    }
    contains_bounded_dont_verb(normalized)
}

/// `\bdon't (?:edit|modify|write|change)\b`.
#[must_use]
fn contains_bounded_dont_verb(text: &str) -> bool {
    let mut search_from = 0;
    while let Some(relative) = text[search_from..].find("don't ") {
        let start = search_from + relative;
        let verb_start = start + "don't ".len();
        let before = text[..start].chars().next_back();
        let mut matched = false;
        if !before.is_some_and(is_py_word_char) {
            for verb in ["edit", "modify", "write", "change"] {
                if let Some(rest) = text[verb_start..].strip_prefix(verb)
                    && !rest.chars().next().is_some_and(is_py_word_char)
                {
                    matched = true;
                    break;
                }
            }
        }
        if matched {
            return true;
        }
        search_from = start + 1;
    }
    false
}

/// A maximal run of Python `\w` characters (alphanumeric or underscore).
struct WordSpan<'a> {
    text: &'a str,
    start: usize,
    end: usize,
}

/// The word-character runs of `text` with their byte offsets.
#[must_use]
fn word_spans(text: &str) -> Vec<WordSpan<'_>> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (index, current) in text.char_indices() {
        if is_py_word_char(current) {
            if start.is_none() {
                start = Some(index);
            }
        } else if let Some(begin) = start.take() {
            spans.push(WordSpan {
                text: &text[begin..index],
                start: begin,
                end: index,
            });
        }
    }
    if let Some(begin) = start {
        spans.push(WordSpan {
            text: &text[begin..],
            start: begin,
            end: text.len(),
        });
    }
    spans
}

/// The word tokens of `text`.
#[must_use]
fn word_tokens(text: &str) -> Vec<&str> {
    word_spans(text).into_iter().map(|span| span.text).collect()
}

/// Whether `text` contains the words `tokens` as a single-space-separated
/// phrase (Python `\s+` after whitespace normalization).
#[must_use]
fn has_phrase(text: &str, spans: &[WordSpan<'_>], tokens: &[&str]) -> bool {
    if tokens.is_empty() || spans.len() < tokens.len() {
        return false;
    }
    spans.windows(tokens.len()).any(|window| {
        window
            .iter()
            .zip(tokens)
            .all(|(span, token)| span.text == *token)
            && window
                .windows(2)
                .all(|pair| &text[pair[0].end..pair[1].start] == " ")
    })
}

/// Whether `literal` occurs in `text` with non-word characters on both sides
/// (`\bliteral\b`).
#[must_use]
fn contains_bounded_literal(text: &str, literal: &str) -> bool {
    text.match_indices(literal).any(|(start, _)| {
        let before = text[..start].chars().next_back();
        let after = text[start + literal.len()..].chars().next();
        !before.is_some_and(is_py_word_char) && !after.is_some_and(is_py_word_char)
    })
}

/// Python's `\w` character class for the patterns here.
#[must_use]
fn is_py_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// `_with_mtplx_no_tool_contract`: append the direct-reply contract as a
/// trailing user message unless a message already carries its sentinel.
#[must_use]
fn with_no_tool_contract(messages: &[Value]) -> Vec<Value> {
    let contract = no_tool_contract_text();
    if messages.is_empty() {
        return vec![user_message(&contract)];
    }
    let mut updated = messages.to_vec();
    if !updated
        .iter()
        .any(|message| content_contains_sentinel(message, NO_TOOL_SENTINEL))
    {
        updated.push(user_message(&contract));
    }
    updated
}

/// `_with_mtplx_post_tool_answer_contract`: append the post-tool answer
/// contract as a trailing user message unless its sentinel is present.
#[must_use]
fn with_post_tool_answer_contract(messages: &[Value], date_line: &str) -> Vec<Value> {
    let contract = post_tool_answer_contract_text(date_line);
    if messages.is_empty() {
        return vec![user_message(&contract)];
    }
    let mut updated = messages.to_vec();
    if !updated
        .iter()
        .any(|message| content_contains_sentinel(message, POST_TOOL_SENTINEL))
    {
        updated.push(user_message(&contract));
    }
    updated
}

/// `ChatMessage(role="user", content=contract)`.
#[must_use]
fn user_message(content: &str) -> Value {
    json!({"role": "user", "content": content})
}

/// `_mtplx_no_tool_contract_text()`.
#[must_use]
fn no_tool_contract_text() -> String {
    format!(
        "{NO_TOOL_SENTINEL} tools are unavailable for this turn. Start with the final \
         user-facing answer to the latest user message. For greetings, answer with one short \
         friendly sentence. No markdown lists, analysis, examples, commands, searches, file \
         actions, tool names, or protocol tags. Do not emit <tool_call>, <toolExec>, <invoke>, \
         <function>, or <parameter>."
    )
}

/// `_mtplx_post_tool_answer_contract_text()` with the pinned date line.
#[must_use]
fn post_tool_answer_contract_text(date_line: &str) -> String {
    format!(
        "{POST_TOOL_SENTINEL} {date_line} The tool phase of this turn is closed and its results \
         are in the conversation above. Those results are more current than your training data \
         — when they conflict, trust the tool results instead of claiming something does not \
         exist or falling back to what was latest as of your training. Start with the final \
         user-facing answer to the latest user message, using those results as evidence. Do not \
         emit tool calls, tool names, or protocol tags such as <tool_call>, <toolExec>, \
         <invoke>, <function>, or <parameter>, and do not say 'let me search' or request more \
         tools. If a detail is genuinely unresolved by the results, say so briefly and still \
         give the best supported answer. Match the depth the user asked for: detailed questions \
         deserve thorough, well-structured answers, and markdown structure is welcome when it \
         helps the answer."
    )
}

/// `_current_date_line()`: `Today's date is <Month DD, YYYY>.` with the day
/// pinned across short gaps so prompt bytes stay stable for banked prefixes.
#[must_use]
fn current_date_line() -> String {
    format!("Today's date is {}.", pinned_render_day())
}

/// `_pinned_render_day`: the local day pinned until 15 idle minutes pass.
#[must_use]
fn pinned_render_day() -> String {
    static PIN: OnceLock<Mutex<Option<(String, Instant)>>> = OnceLock::new();
    let now = Instant::now();
    let mut pin = PIN
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let refresh = match pin.as_ref() {
        None => true,
        Some((_, last_use)) => now.duration_since(*last_use) > DATE_LINE_IDLE_REFRESH,
    };
    if refresh {
        *pin = Some((render_day_text(), now));
    } else if let Some((_, last_use)) = pin.as_mut() {
        *last_use = now;
    }
    pin.as_ref().map(|(day, _)| day.clone()).unwrap_or_default()
}

/// `time.strftime("%B %d, %Y")` for a local day.
#[must_use]
fn render_day_text() -> String {
    local_day_text().unwrap_or_else(|| {
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs());
        utc_day_text(secs)
    })
}

/// `%B %d, %Y` from a zero-based month, day of month and year.
#[must_use]
fn format_render_day(month_zero: usize, day: i32, year: i32) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let month = MONTHS.get(month_zero).copied().unwrap_or("");
    format!("{month} {day:02}, {year}")
}

/// The local calendar day (`localtime_r`) under a Unix OS; `None` falls back
/// to UTC.
#[cfg(unix)]
fn local_day_text() -> Option<String> {
    /// The prefix of C `struct tm` written by `localtime_r` on glibc, musl
    /// and macOS. Only the first six ints are read.
    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: i64,
        tm_zone: *const std::ffi::c_char,
    }
    unsafe extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
    let secs = i64::try_from(secs).ok()?;
    let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
    // SAFETY: `localtime_r` writes one `struct tm` into the zeroed buffer and
    // returns it; `Tm` matches the target platforms' layout for that struct.
    let filled = unsafe { localtime_r(&secs, tm.as_mut_ptr()) };
    if filled.is_null() {
        return None;
    }
    // SAFETY: a non-null return means `localtime_r` initialized `tm`.
    let tm = unsafe { tm.assume_init() };
    let month = usize::try_from(tm.tm_mon).ok()?;
    if month >= 12 {
        return None;
    }
    Some(format_render_day(month, tm.tm_mday, tm.tm_year + 1900))
}

/// Non-Unix fallback: the UTC calendar day.
#[cfg(not(unix))]
fn local_day_text() -> Option<String> {
    None
}

/// `%B %d, %Y` of a Unix timestamp in UTC, Howard Hinnant's civil-from-days.
#[must_use]
fn utc_day_text(secs: u64) -> String {
    let days = secs / 86_400;
    let shifted = days + 719_468;
    let era = shifted / 146_097;
    let day_of_era = shifted % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    let month = usize::try_from(month.saturating_sub(1)).unwrap_or(0);
    let day = i32::try_from(day).unwrap_or(1);
    let year = i32::try_from(year).unwrap_or(1970);
    format_render_day(month, day, year)
}

/// `_content_to_text`: the text of a content value (strings, or text parts of
/// a list; other values via Python `str`). A `type == "text"` part and a part
/// with a `text` key both contribute that text; other objects contribute
/// nothing.
#[must_use]
fn content_value_to_text(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Array(items) => {
            let mut text = String::new();
            for item in items {
                match item {
                    Value::String(part) => text.push_str(part),
                    Value::Object(object) => {
                        // `type == "text"` and the `"text"` fallback both
                        // contribute the part's text; any other object
                        // contributes nothing.
                        if object.get("type").and_then(Value::as_str) == Some("text") {
                            if let Some(value) = object.get("text") {
                                text.push_str(&python_str(value));
                            }
                        } else if let Some(value) = object.get("text") {
                            text.push_str(&python_str(value));
                        }
                    }
                    other => text.push_str(&python_str(other)),
                }
            }
            text
        }
        other => python_str(other),
    }
}

/// `_content_to_text(message.content)`.
#[must_use]
fn content_to_text(message: &Value) -> String {
    message
        .get("content")
        .map_or_else(String::new, content_value_to_text)
}

/// Python's `str(value)` for JSON values (`True`/`False`/`None`, single-quoted
/// composite reprs).
#[must_use]
fn python_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        other => python_repr(other),
    }
}

/// Python's `repr(value)` for JSON composites.
#[must_use]
fn python_repr(value: &Value) -> String {
    match value {
        Value::String(text) => py_repr(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(python_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(object) => {
            let parts: Vec<String> = object
                .iter()
                .map(|(key, value)| format!("{}: {}", py_repr(key), python_repr(value)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        other => python_str(other),
    }
}

/// Python truthiness of a JSON value.
#[must_use]
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(object)) => !object.is_empty(),
        Some(Value::Number(number)) => number.as_f64().is_some_and(|value| value != 0.0),
        Some(Value::Bool(true)) => true,
    }
}

/// `message.tool_calls` truthiness.
#[must_use]
fn tool_calls_truthy(message: &Value) -> bool {
    truthy(message.get("tool_calls"))
}

/// `str(message.role)`; a missing or non-string role is empty.
#[must_use]
fn role_str(message: &Value) -> String {
    message.get("role").map(python_str).unwrap_or_default()
}

/// `str(message.role).lower()`.
#[must_use]
fn role_lower(message: &Value) -> String {
    role_str(message).to_lowercase()
}

/// Set a message's `content` (a no-op for non-objects).
fn set_content(message: &mut Value, content: Value) {
    if let Value::Object(object) = message {
        object.insert("content".to_owned(), content);
    }
}

/// Whether `str(message.content or "")` contains `sentinel`.
#[must_use]
fn content_contains_sentinel(message: &Value, sentinel: &str) -> bool {
    let Some(content) = message.get("content") else {
        return false;
    };
    let rendered = match content {
        Value::String(text) => text.clone(),
        other if truthy(Some(other)) => python_str(other),
        _ => String::new(),
    };
    rendered.contains(sentinel)
}

/// `re.sub(r"\s+", " ", text.strip().lower())`.
#[must_use]
fn collapse_ws_lower(text: &str) -> String {
    let lowered = text.trim().to_lowercase();
    let mut out = String::with_capacity(lowered.len());
    let mut in_space = false;
    for current in lowered.chars() {
        if current.is_whitespace() {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(current);
            in_space = false;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use axum::http::{HeaderMap, HeaderName, HeaderValue};
    use serde_json::{Value, json};

    use super::{
        AgentRewritesMode, Request, canonicalize_simple_chitchat_history,
        collapse_repeated_user_text, content_to_text, current_date_line,
        declares_aborted_assistant_turn, format_render_day, is_opencode_client,
        is_read_only_inspection_request, is_simple_chitchat_text, parse_agent_rewrites_mode,
        post_tool_answer_contract_text, resolve_with, tool_choice_disables_tools, utc_day_text,
        with_no_tool_contract, with_post_tool_answer_contract,
    };

    fn fixture() -> Value {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/agent-policy-ref.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    fn headers(value: &Value) -> HeaderMap {
        let mut map = HeaderMap::new();
        if let Some(object) = value.as_object() {
            for (key, value) in object {
                if let Some(text) = value.as_str()
                    && let (Ok(name), Ok(header)) = (
                        HeaderName::from_bytes(key.as_bytes()),
                        HeaderValue::from_str(text),
                    )
                {
                    map.insert(name, header);
                }
            }
        }
        map
    }

    fn strings(value: &Value) -> Vec<String> {
        value
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    }

    fn mode(name: &str) -> AgentRewritesMode {
        match name {
            "off" => AgentRewritesMode::Off,
            "on" => AgentRewritesMode::On,
            _ => AgentRewritesMode::Default,
        }
    }

    /// The prompt-relevant message fields recorded by the Python helper.
    fn project(message: &Value) -> Value {
        let mut out = serde_json::Map::new();
        out.insert(
            "role".to_owned(),
            Value::String(
                message
                    .get("role")
                    .map(super::python_str)
                    .unwrap_or_default(),
            ),
        );
        out.insert(
            "content".to_owned(),
            message.get("content").cloned().unwrap_or(Value::Null),
        );
        for key in [
            "name",
            "tool_call_id",
            "tool_calls",
            "reasoning_content",
            "reasoning",
        ] {
            if let Some(value) = message.get(key).filter(|value| !value.is_null()) {
                out.insert(key.to_owned(), value.clone());
            }
        }
        Value::Object(out)
    }

    fn pack() -> Option<PathBuf> {
        let path = std::env::var_os("MTPLX_PARITY_PACK")
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| {
                    Path::new(&home)
                        .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed")
                })
            })?;
        mtplx_pack::tokenizer_json_path(&path).ok().map(|_| path)
    }

    #[test]
    fn contract_texts_match_python() {
        let fixture = fixture();
        let date_line = fixture["date_line"].as_str().expect("a recorded date line");
        assert_eq!(
            super::no_tool_contract_text(),
            fixture["contracts"]["no_tool"]
                .as_str()
                .expect("recorded no-tool contract")
        );
        assert_eq!(
            post_tool_answer_contract_text(date_line),
            fixture["contracts"]["post_tool"]
                .as_str()
                .expect("recorded post-tool contract")
        );
        assert_eq!(format_render_day(11, 29, 2026), "December 29, 2026");
        assert_eq!(format_render_day(0, 1, 1970), "January 01, 1970");
        assert_eq!(utc_day_text(0), "January 01, 1970");
        assert_eq!(utc_day_text(951_782_400), "February 29, 2000");
        assert_eq!(utc_day_text(1_700_000_000), "November 14, 2023");
        assert_eq!(utc_day_text(4_107_542_399), "February 28, 2100");
        let today = current_date_line();
        assert!(today.starts_with("Today's date is "), "{today}");
        assert!(today.ends_with('.'), "{today}");
        let day = today
            .strip_prefix("Today's date is ")
            .and_then(|text| text.strip_suffix('.'))
            .expect("the date-line shape");
        let (month_day, year) = day.split_once(", ").expect("month day, year");
        let (month, day_of_month) = month_day.split_once(' ').expect("month and day");
        assert!(
            [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ]
            .contains(&month),
            "{today}"
        );
        assert_eq!(day_of_month.len(), 2, "{today}");
        let day_of_month: u32 = day_of_month.parse().expect("a day number");
        assert!((1..=31).contains(&day_of_month), "{today}");
        let year: i32 = year.parse().expect("a year");
        assert!(year >= 2020, "{today}");
    }

    #[test]
    fn rewrite_mode_strings_match_python() {
        assert_eq!(parse_agent_rewrites_mode(""), AgentRewritesMode::Default);
        assert_eq!(
            parse_agent_rewrites_mode("weird"),
            AgentRewritesMode::Default
        );
        assert_eq!(parse_agent_rewrites_mode(" ON "), AgentRewritesMode::On);
        assert_eq!(parse_agent_rewrites_mode("legacy"), AgentRewritesMode::On);
        assert_eq!(parse_agent_rewrites_mode("1"), AgentRewritesMode::On);
        assert_eq!(parse_agent_rewrites_mode("true"), AgentRewritesMode::On);
        assert_eq!(parse_agent_rewrites_mode("yes"), AgentRewritesMode::On);
        assert_eq!(parse_agent_rewrites_mode("off"), AgentRewritesMode::Off);
        assert_eq!(parse_agent_rewrites_mode("0"), AgentRewritesMode::Off);
        assert_eq!(parse_agent_rewrites_mode("false"), AgentRewritesMode::Off);
        assert_eq!(parse_agent_rewrites_mode("no"), AgentRewritesMode::Off);
        assert_eq!(
            parse_agent_rewrites_mode("passthrough"),
            AgentRewritesMode::Off
        );
    }

    #[test]
    fn classifier_tables_match_python() {
        let fixture = fixture();
        let tables = &fixture["tables"];
        for case in tables["chitchat_cases"].as_array().expect("chitchat table") {
            let text = case["text"].as_str().expect("text");
            assert_eq!(
                is_simple_chitchat_text(text),
                case["chitchat"].as_bool().expect("chitchat"),
                "chitchat classification for {text:?}"
            );
        }
        for case in tables["inspection_cases"]
            .as_array()
            .expect("inspection table")
        {
            let text = case["text"].as_str().expect("text");
            assert_eq!(
                is_read_only_inspection_request(text),
                case["read_only_inspection"]
                    .as_bool()
                    .expect("inspection flag"),
                "inspection classification for {text:?}"
            );
        }
        for case in tables["collapse_cases"].as_array().expect("collapse table") {
            let text = case["text"].as_str().expect("text");
            let expected = case["collapsed"].as_str().map(str::to_owned);
            assert_eq!(
                collapse_repeated_user_text(text),
                expected,
                "collapse of {text:?}"
            );
        }
        for case in tables["aborted_cases"].as_array().expect("aborted table") {
            let message = &case["message"];
            assert_eq!(
                declares_aborted_assistant_turn(message),
                case["aborted"].as_bool().expect("aborted flag"),
                "aborted classification for {message:?}"
            );
        }
        for case in tables["tool_choice_cases"]
            .as_array()
            .expect("tool choice table")
        {
            let value = &case["tool_choice"];
            let choice = (!value.is_null()).then_some(value);
            assert_eq!(
                tool_choice_disables_tools(choice),
                case["disables"].as_bool().expect("disables flag"),
                "tool_choice {value:?}"
            );
        }
        for case in tables["opencode_cases"].as_array().expect("opencode table") {
            let metadata = case["metadata"].clone();
            let metadata = (!metadata.is_null()).then_some(&metadata);
            assert_eq!(
                is_opencode_client(&headers(&case["headers"]), metadata),
                case["opencode"].as_bool().expect("opencode flag"),
                "opencode detection for {:?}",
                case["headers"]
            );
        }
    }

    #[test]
    fn contract_helpers_append_and_deduplicate() {
        let date_line = "Today's date is December 29, 2026.";
        let empty = Vec::new();
        let no_tool = with_no_tool_contract(&empty);
        assert_eq!(no_tool.len(), 1);
        assert_eq!(no_tool[0]["role"], "user");
        assert!(
            no_tool[0]["content"]
                .as_str()
                .expect("contract text")
                .starts_with(super::NO_TOOL_SENTINEL)
        );
        let post_tool = with_post_tool_answer_contract(&empty, date_line);
        assert_eq!(post_tool.len(), 1);
        assert!(
            post_tool[0]["content"]
                .as_str()
                .expect("contract text")
                .contains(date_line)
        );
        // An existing sentinel in any message content suppresses a second copy.
        let existing =
            vec![json!({"role": "system", "content": format!("{} echo", super::NO_TOOL_SENTINEL)})];
        assert_eq!(with_no_tool_contract(&existing).len(), 1);
        let existing_post =
            vec![json!({"role": "user", "content": format!("{} echo", super::POST_TOOL_SENTINEL)})];
        assert_eq!(
            with_post_tool_answer_contract(&existing_post, date_line).len(),
            1
        );
        // A list content is rendered via Python str, so a text part carries it.
        let list_content = vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": format!("{} echo", super::NO_TOOL_SENTINEL)}]
        })];
        assert_eq!(with_no_tool_contract(&list_content).len(), 1);
    }

    #[test]
    fn messages_after_policy_match_python() {
        let fixture = fixture();
        let date_line = fixture["date_line"].as_str().expect("date line");
        for case in fixture["results"].as_array().expect("results") {
            let name = case["name"].as_str().expect("name");
            let messages = case["messages"].as_array().expect("messages").clone();
            let tools = case["tools"].as_array().expect("tools").clone();
            let deferred = strings(&case["deferred"]);
            let metadata = case["metadata"].clone();
            let metadata = (!metadata.is_null()).then_some(&metadata);
            let tool_choice = case["tool_choice"].clone();
            let tool_choice = (!tool_choice.is_null()).then_some(&tool_choice);
            let request_headers = headers(&case["headers"]);
            let policy = resolve_with(
                Request {
                    messages: &messages,
                    tools: &tools,
                    tool_choice,
                    headers: &request_headers,
                    metadata,
                    deferred: &deferred,
                    chat: case["chat"].as_bool().expect("chat flag"),
                },
                mode(case["mode"].as_str().expect("mode")),
                date_line,
            );
            let expected = &case["expected"];
            assert_eq!(
                policy.opencode_client,
                expected["opencode_client"]
                    .as_bool()
                    .expect("opencode flag"),
                "{name}: opencode_client"
            );
            assert_eq!(
                policy.tools_active,
                expected["tools_active"].as_bool().expect("tools_active"),
                "{name}: tools_active"
            );
            assert_eq!(
                policy.agent_transcript_tools_active,
                expected["agent_transcript_tools_active"]
                    .as_bool()
                    .expect("agent tools active"),
                "{name}: agent_transcript_tools_active"
            );
            assert_eq!(
                policy.no_tools_contract_active,
                expected["no_tools_contract_active"]
                    .as_bool()
                    .expect("no tools contract"),
                "{name}: no_tools_contract_active"
            );
            assert_eq!(
                policy.post_tool_answer_contract_active,
                expected["post_tool_answer_contract_active"]
                    .as_bool()
                    .expect("post tool contract"),
                "{name}: post_tool_answer_contract_active"
            );
            assert_eq!(
                Value::Array(policy.prompt_tools.clone()),
                expected["prompt_tools"],
                "{name}: prompt tools"
            );
            let got: Vec<Value> = policy.messages.iter().map(project).collect();
            assert_eq!(
                got,
                expected["messages"]
                    .as_array()
                    .expect("expected messages")
                    .clone(),
                "{name}: messages"
            );
        }
    }

    /// The Qwen4 prompt ids `encode_qwen4_chat` gave for each recorded case.
    /// Skipped without a Qwen4 pack, like the encoder parity tests.
    #[test]
    fn prompt_ids_match_python_on_every_case() {
        let Some(pack) = pack() else {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return;
        };
        let fixture = fixture();
        let date_line = fixture["date_line"].as_str().expect("date line");
        let tokenizer = tokenizers::Tokenizer::from_file(
            mtplx_pack::tokenizer_json_path(&pack).expect("tokenizer path"),
        )
        .unwrap_or_else(|error| panic!("tokenizer: {error}"));
        let encoder = mtplx_pack::ChatEncoder::new(&pack, Arc::new(tokenizer))
            .unwrap_or_else(|error| panic!("encoder: {error}"));
        for case in fixture["results"].as_array().expect("results") {
            let name = case["name"].as_str().expect("name");
            let messages = case["messages"].as_array().expect("messages").clone();
            let tools = case["tools"].as_array().expect("tools").clone();
            let deferred = strings(&case["deferred"]);
            let metadata = case["metadata"].clone();
            let metadata = (!metadata.is_null()).then_some(&metadata);
            let tool_choice = case["tool_choice"].clone();
            let tool_choice = (!tool_choice.is_null()).then_some(&tool_choice);
            let request_headers = headers(&case["headers"]);
            let policy = resolve_with(
                Request {
                    messages: &messages,
                    tools: &tools,
                    tool_choice,
                    headers: &request_headers,
                    metadata,
                    deferred: &deferred,
                    chat: case["chat"].as_bool().expect("chat flag"),
                },
                mode(case["mode"].as_str().expect("mode")),
                date_line,
            );
            let options = mtplx_pack::ChatOptions {
                reasoning_effort: None,
                enable_thinking: Some(true),
                tools: policy.prompt_tools,
                ..mtplx_pack::ChatOptions::default()
            };
            let got = encoder
                .encode(&policy.messages, &options)
                .unwrap_or_else(|error| panic!("{name}: {error}"))
                .token_ids;
            let want: Vec<u32> = case["expected"]["prompt_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_u64)
                .filter_map(|id| u32::try_from(id).ok())
                .collect();
            assert_eq!(got.len(), want.len(), "{name}: prompt length");
            assert_eq!(got, want, "{name}: prompt ids");
        }
    }

    #[test]
    fn content_text_matches_python_shapes() {
        assert_eq!(content_to_text(&json!({"content": "plain"})), "plain");
        assert_eq!(content_to_text(&json!({"content": null})), "");
        assert_eq!(
            content_to_text(&json!({
                "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
            })),
            "ab"
        );
        assert_eq!(
            content_to_text(&json!({"content": ["x", {"text": 3}, 4]})),
            "x34"
        );
        assert_eq!(
            content_to_text(
                &json!({"content": [{"type": "image_url", "image_url": {"url": "data:"}}]})
            ),
            ""
        );
        assert_eq!(
            content_to_text(&json!({"content": [{"type": "other", "text": "bar"}]})),
            "bar"
        );
    }

    #[test]
    fn nontext_user_messages_are_not_merged() {
        let image =
            json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}});
        let messages = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "look"}, image.clone()]}),
            json!({"role": "user", "content": "second"}),
            json!({"role": "assistant", "content": "x", "tool_calls": [{"id": "c"}]}),
        ];
        let canonical = super::canonicalize_agent_transcript(&messages, true, false);
        assert_eq!(
            canonical.len(),
            3,
            "a non-text first user message is not merged"
        );
        assert!(canonical[0]["content"].is_array());
        let messages = vec![
            json!({"role": "user", "content": "first"}),
            json!({"role": "user", "content": [image]}),
        ];
        let canonical = super::canonicalize_agent_transcript(&messages, true, false);
        assert_eq!(
            canonical.len(),
            2,
            "a non-text second user message is not merged"
        );
    }

    #[test]
    fn chitchat_history_keeps_only_system_and_latest_user() {
        let messages = vec![
            json!({"role": "system", "content": "sys"}),
            json!({"role": "user", "content": "explain rust"}),
            json!({"role": "assistant", "content": "ok"}),
            json!({"role": "user", "content": "hello"}),
            json!({"role": "system", "content": "late"}),
        ];
        let kept = canonicalize_simple_chitchat_history(&messages);
        assert_eq!(
            kept.iter()
                .map(|message| message["role"].clone())
                .collect::<Vec<_>>(),
            vec![json!("system"), json!("user")]
        );
        assert_eq!(kept[1]["content"], "hello");
        // Without a drop the original slice is borrowed.
        let short = vec![json!({"role": "user", "content": "hello"})];
        assert!(matches!(
            canonicalize_simple_chitchat_history(&short),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn deferred_tools_match_spec_names() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "read"}}),
            json!({"type": "function", "function": {"name": "fetch"}}),
            json!({"name": "bare"}),
        ];
        let deferred = vec!["fetch".to_owned(), "bare".to_owned()];
        let kept = super::without_deferred_tools(&tools, &deferred);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0]["function"]["name"], "read");
        assert_eq!(super::without_deferred_tools(&tools, &[]).len(), 3);
    }

    #[test]
    fn header_less_requests_are_not_opencode() {
        let empty = HeaderMap::new();
        assert!(!is_opencode_client(&empty, None));
        let mut user_agent = HeaderMap::new();
        user_agent.insert("user-agent", HeaderValue::from_static("OpenAI-Python/1.0"));
        assert!(!is_opencode_client(&user_agent, None));
        let mut opencode = HeaderMap::new();
        opencode.insert("user-agent", HeaderValue::from_static("opencode/1"));
        assert!(is_opencode_client(&opencode, None));
        let mut claude = HeaderMap::new();
        claude.insert(
            "user-agent",
            HeaderValue::from_static("claude-cli/1 opencode"),
        );
        assert!(!is_opencode_client(&claude, None));
    }
}
