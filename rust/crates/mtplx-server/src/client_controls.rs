//! Who owns a request's sampler and thinking controls, as Python decides it
//! (`_request_client_hint_from_request`, `_app_managed_client_hint`,
//! `_client_controls_allowed`, `_client_thinking_controls_allowed` and
//! `_strip_client_injected_output_cap` in `mtplx/server/openai.py`).
//!
//! A request names its client by per-request evidence only: a header, the
//! body's `metadata`, the user agent. Anonymous API callers keep `OpenAI`
//! semantics (their `temperature` and effort are honored). MTPLX's own
//! surfaces and the clients MTPLX configures are server-owned for the
//! sampler and keep their effort pickers. For the four connected clients
//! (Pi, `OpenCode`, Hermes, Open `WebUI`), the `managed_client_controls` setting
//! decides: `app` ignores both, `client` honors both, `auto` ignores the
//! sampler and honors thinking.
//!
//! Environment values are read once by the caller and passed in, so these
//! functions are pure.

use axum::http::HeaderMap;
use serde_json::{Map, Value};

/// The hints of the surfaces MTPLX manages; any hint starting `mtplx_` is
/// one too.
const MANAGED_CLIENT_HINTS: [&str; 9] = [
    "browser",
    "chat",
    "hermes",
    "mtplx",
    "mtplx_app",
    "mtplxapp",
    "opencode",
    "openwebui",
    "pi",
];

/// The connected clients `managed_client_controls` governs.
const CONNECTED_CLIENTS: [&str; 4] = ["pi", "opencode", "hermes", "openwebui"];

/// The `max_tokens` hermes-agent sends when its user set no cap.
const HERMES_INJECTED_DEFAULT_MAX_TOKENS: i64 = 65_536;
/// The `max_tokens` `DeepSeek` Harness writes when its model entry names none.
const DEEPSEEK_HARNESS_INJECTED_DEFAULT_MAX_TOKENS: i64 = 32_768;
/// The reply reserve `OpenCode` injects as every request's `max_tokens` on
/// large windows.
const OPENCODE_INJECTED_OUTPUT_CAP: i64 = 32_000;
/// The header carrying the answer cap the user asked MTPLX for, which
/// replaces `OpenCode`'s stripped value.
const OPENCODE_REQUESTED_OUTPUT_HEADER: &str = "x-mtplx-max-response-tokens";

/// A header's value, when it is present, visible ASCII and not empty.
fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
}

/// Whether Python counts `value` as true: not `None`, `False`, zero, or an
/// empty string, list or object.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// `value` as Python's `str()` writes the scalars a client sends.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Null => "None".to_owned(),
        other => other.to_string(),
    }
}

/// The request's `metadata` object, or nothing.
fn metadata_object(metadata: Option<&Value>) -> Option<&Map<String, Value>> {
    metadata.and_then(Value::as_object)
}

/// The first of `keys` in `metadata` whose value is true in Python's sense.
fn metadata_value<'a>(metadata: Option<&'a Value>, keys: &[&str]) -> Option<&'a Value> {
    let fields = metadata_object(metadata)?;
    keys.iter()
        .filter_map(|key| fields.get(*key))
        .find(|value| truthy(value))
}

/// The client a request names by its own evidence: `X-MTPLX-Client`, then
/// `X-Client-Name`, then `metadata.client` and `metadata.client_label`
/// (lowercased, spaces as `_`); else a known user agent (Claude Code,
/// `OpenCode`, Android Studio or `JetBrains`, the AI SDK); else Open `WebUI` by its
/// `x-openwebui-*` session headers. The launch environment never counts.
#[must_use]
pub fn request_client_hint(headers: &HeaderMap, metadata: Option<&Value>) -> Option<String> {
    let explicit = header(headers, "x-mtplx-client")
        .or_else(|| header(headers, "x-client-name"))
        .map(str::to_owned)
        .or_else(|| metadata_value(metadata, &["client", "client_label"]).map(python_str));
    if let Some(client) = explicit {
        return Some(client.trim().to_lowercase().replace(' ', "_"));
    }
    let agent = header(headers, "user-agent")
        .unwrap_or_default()
        .to_lowercase();
    if agent.contains("claude-cli") {
        return Some("claude_code".to_owned());
    }
    if agent.contains("opencode") {
        return Some("opencode".to_owned());
    }
    if agent.contains("android") || agent.contains("jetbrains") {
        return Some("android_studio".to_owned());
    }
    if agent.contains("ai-sdk") {
        return Some("ai_sdk_agent".to_owned());
    }
    if headers
        .keys()
        .any(|name| name.as_str().starts_with("x-openwebui-"))
    {
        return Some("openwebui".to_owned());
    }
    None
}

/// The request's client hint when it names a surface MTPLX manages
/// (hyphens read as `_`), else nothing.
#[must_use]
pub fn app_managed_client_hint(headers: &HeaderMap, metadata: Option<&Value>) -> Option<String> {
    let hint = request_client_hint(headers, metadata)?;
    let normalized = hint.trim().to_lowercase().replace(['-', ' '], "_");
    (MANAGED_CLIENT_HINTS.contains(&normalized.as_str()) || normalized.starts_with("mtplx_"))
        .then_some(normalized)
}

/// Whether a control opt-in value says yes: a JSON `true`, or text that is
/// `1`, `true`, `yes`, `on` or `allow` once trimmed and lowercased.
#[must_use]
pub fn truthy_control_value(value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        other if !truthy(other) => false,
        other => matches!(
            python_str(other).trim().to_lowercase().as_str(),
            "1" | "true" | "yes" | "on" | "allow"
        ),
    }
}

/// The `managed_client_controls` policy in force: the live setting when one
/// was posted, else `MTPLX_MANAGED_CLIENT_CONTROLS`, else `auto`; trimmed
/// and lowercased, and not validated (an unknown word acts as `auto`).
#[must_use]
pub fn managed_client_controls(stored: Option<&str>, env: Option<&str>) -> String {
    stored
        .filter(|value| !value.is_empty())
        .or(env)
        .unwrap_or("auto")
        .trim()
        .to_lowercase()
}

/// Whether `MTPLX_CLIENT_CONTROLS_DEFAULT` turns anonymous clients' controls
/// into hints: only the word `hints` does; any other value honors them.
#[must_use]
pub fn controls_default_is_hints(env: Option<&str>) -> bool {
    env.is_some_and(|value| value.trim().to_lowercase() == "hints")
}

/// What the policy says for a connected client: `Some(false)` under `app`,
/// `Some(true)` under `client`, nothing otherwise or for other requests.
fn connected_app_controls_allowed(
    headers: &HeaderMap,
    metadata: Option<&Value>,
    policy: &str,
) -> Option<bool> {
    let hint = app_managed_client_hint(headers, metadata)?;
    if !CONNECTED_CLIENTS.contains(&hint.as_str()) {
        return None;
    }
    match policy {
        "app" => Some(false),
        "client" => Some(true),
        _ => None,
    }
}

/// Whether the request's sampler controls apply (temperature, top-p, top-k,
/// penalties, and the generation mode and depth fields).
///
/// The connected-client policy decides first; other managed surfaces are
/// server-owned; an anonymous client is honored unless anonymous controls
/// are hints (`hints_default`), where only an explicit opt-in
/// (`X-MTPLX-Allow-Client-Controls`, `metadata.allow_client_controls` or
/// `metadata.mtplx_allow_client_controls`) honors them.
#[must_use]
pub fn client_controls_allowed(
    headers: &HeaderMap,
    metadata: Option<&Value>,
    policy: &str,
    hints_default: bool,
) -> bool {
    if let Some(allowed) = connected_app_controls_allowed(headers, metadata, policy) {
        return allowed;
    }
    if app_managed_client_hint(headers, metadata).is_some() {
        return false;
    }
    let opt_in = header(headers, "x-mtplx-allow-client-controls")
        .map(|text| Value::String(text.to_owned()))
        .or_else(|| {
            metadata_value(
                metadata,
                &["allow_client_controls", "mtplx_allow_client_controls"],
            )
            .cloned()
        });
    if opt_in.as_ref().is_some_and(truthy_control_value) {
        return true;
    }
    !hints_default
}

/// Whether the request's thinking controls apply (`enable_thinking`,
/// `reasoning_effort`, their `chat_template_kwargs` spellings and the
/// thinking budget). Managed surfaces keep their effort pickers; the
/// connected-client policy and the anonymous rule are as for the sampler.
#[must_use]
pub fn client_thinking_controls_allowed(
    headers: &HeaderMap,
    metadata: Option<&Value>,
    policy: &str,
    hints_default: bool,
) -> bool {
    if let Some(allowed) = connected_app_controls_allowed(headers, metadata, policy) {
        return allowed;
    }
    if app_managed_client_hint(headers, metadata).is_some() {
        return true;
    }
    client_controls_allowed(headers, metadata, policy, hints_default)
}

/// Whether the request comes from hermes-agent (its hint contains `hermes`).
#[must_use]
pub fn is_hermes_client(headers: &HeaderMap, metadata: Option<&Value>) -> bool {
    request_client_hint(headers, metadata).is_some_and(|hint| hint.contains("hermes"))
}

/// Whether the request comes from `OpenCode` (its hint contains `opencode`).
#[must_use]
pub fn is_opencode_client(headers: &HeaderMap, metadata: Option<&Value>) -> bool {
    request_client_hint(headers, metadata).is_some_and(|hint| hint.contains("opencode"))
}

/// `OpenCode`'s reply reserve for a window: half of it, at most 32,000 tokens.
#[must_use]
pub fn opencode_output_limit(context_window: i64) -> i64 {
    (context_window.max(1) / 2).clamp(1, OPENCODE_INJECTED_OUTPUT_CAP)
}

/// The request's `max_tokens` without a client's injected default cap, and
/// whether one was stripped: hermes-agent's 65,536; `DeepSeek` Harness's
/// 32,768 or the served window; `OpenCode`'s 32,000 or its reply reserve for
/// the window, which the `x-mtplx-max-response-tokens` header replaces when
/// it holds a positive number. Any other value is the client's own choice.
#[must_use]
pub fn strip_client_injected_output_cap(
    requested: Option<i64>,
    headers: &HeaderMap,
    metadata: Option<&Value>,
    context_window: Option<i64>,
) -> (Option<i64>, bool) {
    let Some(tokens) = requested else {
        return (None, false);
    };
    if tokens == HERMES_INJECTED_DEFAULT_MAX_TOKENS && is_hermes_client(headers, metadata) {
        return (None, true);
    }
    let window = context_window.unwrap_or(0);
    if request_client_hint(headers, metadata).as_deref() == Some("deepseek_harness")
        && (tokens == DEEPSEEK_HARNESS_INJECTED_DEFAULT_MAX_TOKENS || tokens == window)
    {
        return (None, true);
    }
    if is_opencode_client(headers, metadata) {
        let reserve = (window > 0).then(|| opencode_output_limit(window));
        if tokens == OPENCODE_INJECTED_OUTPUT_CAP || Some(tokens) == reserve {
            let asked = header(headers, OPENCODE_REQUESTED_OUTPUT_HEADER)
                .and_then(|text| text.trim().parse::<i64>().ok())
                .filter(|cap| *cap > 0);
            return (asked, true);
        }
    }
    (Some(tokens), false)
}

/// What the gate reads from the environment, once, when the server starts
/// (Python reads the same variables on each request; they do not change
/// while a server runs).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ControlsEnv {
    /// `MTPLX_MANAGED_CLIENT_CONTROLS`: the policy under a live setting.
    pub managed_client_controls: Option<String>,
    /// `MTPLX_CLIENT_CONTROLS_DEFAULT` is `hints`.
    pub hints_default: bool,
    /// `MTPLX_CLIENT`: a telemetry label for requests that name no client;
    /// it never decides who owns a control.
    pub client_label: Option<String>,
}

impl ControlsEnv {
    /// The variables as the process environment holds them.
    #[must_use]
    pub fn from_env() -> Self {
        let read = |name: &str| std::env::var(name).ok();
        Self {
            managed_client_controls: read("MTPLX_MANAGED_CLIENT_CONTROLS"),
            hints_default: controls_default_is_hints(
                read("MTPLX_CLIENT_CONTROLS_DEFAULT").as_deref(),
            ),
            client_label: read("MTPLX_CLIENT")
                .map(|label| label.trim().to_lowercase().replace(' ', "_"))
                .filter(|label| !label.is_empty()),
        }
    }
}

/// Who owns one request's controls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestControls {
    /// The client the telemetry names: the request's own evidence, else
    /// the `MTPLX_CLIENT` label.
    pub client_hint: Option<String>,
    /// The request's sampler fields apply.
    pub sampler: bool,
    /// The request's thinking fields apply.
    pub thinking: bool,
}

impl RequestControls {
    /// Resolve the gate for a request, with `stored` the live
    /// `managed_client_controls` setting.
    #[must_use]
    pub fn resolve(
        headers: &HeaderMap,
        metadata: Option<&Value>,
        stored: Option<&str>,
        env: &ControlsEnv,
    ) -> Self {
        let policy = managed_client_controls(stored, env.managed_client_controls.as_deref());
        Self {
            client_hint: request_client_hint(headers, metadata)
                .or_else(|| env.client_label.clone()),
            sampler: client_controls_allowed(headers, metadata, &policy, env.hints_default),
            thinking: client_thinking_controls_allowed(
                headers,
                metadata,
                &policy,
                env.hints_default,
            ),
        }
    }
}

/// Whether a request body carries `key` with a value (a JSON `null`
/// counts as absent, as it does for Python's request model).
fn sent(body: &Value, key: &str) -> bool {
    body.get(key).is_some_and(|value| !value.is_null())
}

/// The request fields that name a draft depth (`_request_depth_value`).
const DEPTH_FIELDS: [&str; 5] = [
    "depth",
    "mtp_depth",
    "speculative_depth",
    "draft_block_size",
    "gemma_draft_block_size",
];

/// The sampler a request asked for and the one it is served, for the
/// telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplerReport {
    /// The request's `temperature`, `top_p` and `top_k`.
    pub requested: (Option<f64>, Option<f64>, Option<i64>),
    /// What the sampler runs with.
    pub effective: (f64, f64, usize),
}

/// The `mtplx_stats` keys of control ownership (`_resolve_sampler` and
/// `_control_ownership_observability`): what the request asked for, what
/// was served, who owned it, and which fields were ignored.
#[must_use]
pub fn ownership_stats(
    body: &Value,
    controls: &RequestControls,
    sampler: &SamplerReport,
) -> Map<String, Value> {
    let mut stats = Map::new();
    let (temperature, top_p, top_k) = sampler.requested;
    stats.insert("request_temperature".into(), temperature.into());
    stats.insert("request_top_p".into(), top_p.into());
    stats.insert("request_top_k".into(), top_k.into());
    let sampler_fields = [
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "frequency_penalty",
    ];
    if !controls.sampler {
        let mut ignored: Vec<&str> = sampler_fields
            .into_iter()
            .filter(|key| sent(body, key))
            .collect();
        let mut extra: Vec<&str> = ["logit_bias", "min_p", "repetition_penalty"]
            .into_iter()
            .filter(|key| sent(body, key))
            .collect();
        extra.sort_unstable();
        ignored.extend(extra);
        if !ignored.is_empty() {
            stats.insert("client_sampler_fields_ignored".into(), ignored.into());
        }
    }
    let (temperature, top_p, top_k) = sampler.effective;
    stats.insert("effective_temperature".into(), temperature.into());
    stats.insert("effective_top_p".into(), top_p.into());
    stats.insert("effective_top_k".into(), top_k.into());
    stats.insert(
        "mtplx_control_owner".into(),
        if controls.sampler { "client" } else { "server" }.into(),
    );
    stats.insert("client_controls_allowed".into(), controls.sampler.into());
    if !controls.sampler {
        let mut ignored: Vec<&str> = sampler_fields
            .into_iter()
            .filter(|key| sent(body, key))
            .collect();
        if !controls.thinking {
            ignored.extend(
                ["enable_thinking", "reasoning_effort"]
                    .into_iter()
                    .filter(|key| sent(body, key)),
            );
        }
        if sent(body, "generation_mode") {
            ignored.push("generation_mode");
        }
        if DEPTH_FIELDS.iter().any(|key| sent(body, key)) {
            ignored.push("draft_control");
        }
        if !ignored.is_empty() {
            stats.insert("client_control_fields_ignored".into(), ignored.into());
        }
    }
    stats.insert(
        "request_client_hint".into(),
        controls.client_hint.clone().into(),
    );
    stats
}

/// The `mtplx_stats` keys of a chat request's thinking: the mode the
/// request resolved to (`server_mode` is the server's `reasoning`
/// setting), whether thinking is on, whether the request's own
/// `enable_thinking` was honored, and the effort the encoder resolved.
#[must_use]
pub fn thinking_stats(
    body: &Value,
    controls: &RequestControls,
    thinking_enabled: bool,
    server_mode: &str,
    resolved_effort: &str,
) -> Map<String, Value> {
    let asked = body.get("enable_thinking").and_then(Value::as_bool);
    let mode = if controls.thinking {
        match asked {
            Some(false) => "off",
            Some(true) => "on",
            None => server_mode,
        }
    } else if thinking_enabled {
        server_mode
    } else {
        "off"
    };
    let mut stats = Map::new();
    stats.insert("request_reasoning_mode".into(), mode.into());
    stats.insert("request_enable_thinking".into(), thinking_enabled.into());
    stats.insert(
        "request_enable_thinking_override".into(),
        (sent(body, "enable_thinking") && controls.thinking).into(),
    );
    stats.insert("resolved_reasoning_effort".into(), resolved_effort.into());
    stats
}

#[cfg(test)]
mod tests {
    use axum::http::{HeaderMap, HeaderName, HeaderValue};
    use serde_json::json;

    use super::{
        app_managed_client_hint, client_controls_allowed, client_thinking_controls_allowed,
        controls_default_is_hints, managed_client_controls, opencode_output_limit,
        request_client_hint, strip_client_injected_output_cap, truthy_control_value,
    };

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        map
    }

    fn client(hint: &str) -> HeaderMap {
        headers(&[("x-mtplx-client", hint)])
    }

    #[test]
    fn the_hint_comes_from_headers_then_metadata_then_the_user_agent() {
        let none = HeaderMap::new();
        assert_eq!(
            request_client_hint(&client("Open Code"), None).as_deref(),
            Some("open_code")
        );
        assert_eq!(
            request_client_hint(&headers(&[("x-client-name", " Pi ")]), None).as_deref(),
            Some("pi")
        );
        let metadata = json!({"client": "", "client_label": "Hermes Agent"});
        assert_eq!(
            request_client_hint(&none, Some(&metadata)).as_deref(),
            Some("hermes_agent")
        );
        assert_eq!(
            request_client_hint(&none, Some(&json!({"client": 5}))).as_deref(),
            Some("5")
        );
        let agents = [
            ("claude-cli/1.0.0 (external, cli)", "claude_code"),
            ("opencode/1.2", "opencode"),
            ("Mozilla Android", "android_studio"),
            ("JetBrains-IDE", "android_studio"),
            ("ai-sdk/openai", "ai_sdk_agent"),
        ];
        for (agent, hint) in agents {
            let map = headers(&[("user-agent", agent)]);
            assert_eq!(
                request_client_hint(&map, None).as_deref(),
                Some(hint),
                "{agent}"
            );
        }
        let webui = headers(&[("x-openwebui-chat-id", "abc")]);
        assert_eq!(
            request_client_hint(&webui, None).as_deref(),
            Some("openwebui")
        );
        // Python's str() of a metadata value, and `or` skipping a false one.
        assert_eq!(
            request_client_hint(&none, Some(&json!({"client": true}))).as_deref(),
            Some("true")
        );
        assert_eq!(
            request_client_hint(
                &none,
                Some(&json!({"client": false, "client_label": "X Y"}))
            )
            .as_deref(),
            Some("x_y")
        );
        assert_eq!(request_client_hint(&none, None), None);
        assert_eq!(
            request_client_hint(&none, Some(&json!("not an object"))),
            None
        );
    }

    #[test]
    fn managed_hints_are_mtplxs_surfaces() {
        for hint in [
            "opencode",
            "pi",
            "chat",
            "mtplx-browser",
            "MTPLX_App",
            "browser",
        ] {
            assert!(
                app_managed_client_hint(&client(hint), None).is_some(),
                "{hint}"
            );
        }
        assert_eq!(
            app_managed_client_hint(&client("mtplx-browser"), None).as_deref(),
            Some("mtplx_browser")
        );
        for hint in ["claude_code", "codex", "mtplxx"] {
            assert!(
                app_managed_client_hint(&client(hint), None).is_none(),
                "{hint}"
            );
        }
    }

    #[test]
    fn anonymous_controls_are_honored_unless_they_are_hints() {
        // tests/test_client_controls_default.py.
        let none = HeaderMap::new();
        assert!(client_controls_allowed(&none, None, "auto", false));
        assert!(!client_controls_allowed(&none, None, "auto", true));
        let opt_in = headers(&[("x-mtplx-allow-client-controls", "1")]);
        assert!(client_controls_allowed(&opt_in, None, "auto", true));
        assert!(client_thinking_controls_allowed(
            &opt_in, None, "auto", true
        ));
        let metadata = json!({"allow_client_controls": true});
        assert!(client_controls_allowed(
            &none,
            Some(&metadata),
            "auto",
            true
        ));
        // A present but false opt-in header wins over metadata, as `or` does.
        let refused = headers(&[("x-mtplx-allow-client-controls", "0")]);
        assert!(!client_controls_allowed(
            &refused,
            Some(&metadata),
            "auto",
            true
        ));
        assert!(client_thinking_controls_allowed(&none, None, "auto", false));
        assert!(!client_thinking_controls_allowed(&none, None, "auto", true));
    }

    #[test]
    fn managed_surfaces_own_the_sampler_and_keep_effort() {
        for hint in ["opencode", "pi", "chat"] {
            assert!(
                !client_controls_allowed(&client(hint), None, "auto", false),
                "{hint}"
            );
            assert!(
                client_thinking_controls_allowed(&client(hint), None, "auto", false),
                "{hint}"
            );
        }
        // The browser chat's opt-in header does not reach past its hint.
        let browser = headers(&[
            ("x-mtplx-client", "mtplx_browser"),
            ("x-mtplx-allow-client-controls", "1"),
        ]);
        assert!(!client_controls_allowed(&browser, None, "auto", false));
    }

    #[test]
    fn the_app_policy_is_scoped_to_connected_clients() {
        for hint in ["pi", "opencode", "hermes", "openwebui"] {
            assert!(
                !client_controls_allowed(&client(hint), None, "app", false),
                "{hint}"
            );
            assert!(
                !client_thinking_controls_allowed(&client(hint), None, "app", false),
                "{hint}"
            );
            assert!(
                client_controls_allowed(&client(hint), None, "client", false),
                "{hint}"
            );
            assert!(
                client_thinking_controls_allowed(&client(hint), None, "client", false),
                "{hint}"
            );
        }
        let none = HeaderMap::new();
        assert!(client_controls_allowed(&none, None, "app", false));
        assert!(client_thinking_controls_allowed(&none, None, "app", false));
        assert!(client_thinking_controls_allowed(
            &client("chat"),
            None,
            "app",
            false
        ));
        assert!(!client_controls_allowed(
            &client("chat"),
            None,
            "client",
            false
        ));
    }

    #[test]
    fn the_policy_reads_the_live_value_then_the_environment() {
        assert_eq!(managed_client_controls(None, None), "auto");
        assert_eq!(managed_client_controls(None, Some(" APP ")), "app");
        assert_eq!(
            managed_client_controls(Some("client"), Some("app")),
            "client"
        );
        assert_eq!(managed_client_controls(Some(""), Some("app")), "app");
        assert_eq!(managed_client_controls(None, Some("foo")), "foo");
        assert!(controls_default_is_hints(Some(" Hints ")));
        assert!(!controls_default_is_hints(Some("yolo")));
        assert!(!controls_default_is_hints(None));
    }

    #[test]
    fn opt_in_values_are_pythons_truthy_words() {
        for value in [
            json!(true),
            json!("1"),
            json!(" Yes "),
            json!("on"),
            json!("allow"),
            json!(1),
        ] {
            assert!(truthy_control_value(&value), "{value}");
        }
        for value in [
            json!(false),
            json!("0"),
            json!(""),
            json!(null),
            json!(0),
            json!("no"),
        ] {
            assert!(!truthy_control_value(&value), "{value}");
        }
    }

    #[test]
    fn injected_output_caps_are_stripped_for_their_clients_only() {
        let none = HeaderMap::new();
        let hermes = client("hermes");
        assert_eq!(
            strip_client_injected_output_cap(Some(65_536), &hermes, None, None),
            (None, true)
        );
        assert_eq!(
            strip_client_injected_output_cap(Some(65_536), &none, None, None),
            (Some(65_536), false)
        );
        assert_eq!(
            strip_client_injected_output_cap(Some(1_000), &hermes, None, None),
            (Some(1_000), false)
        );
        let harness = client("deepseek_harness");
        assert_eq!(
            strip_client_injected_output_cap(Some(32_768), &harness, None, None),
            (None, true)
        );
        assert_eq!(
            strip_client_injected_output_cap(Some(262_144), &harness, None, Some(262_144)),
            (None, true)
        );
        let opencode = client("opencode");
        assert_eq!(
            strip_client_injected_output_cap(Some(32_000), &opencode, None, None),
            (None, true)
        );
        assert_eq!(
            strip_client_injected_output_cap(Some(4_096), &opencode, None, Some(8_192)),
            (None, true)
        );
        let asked = headers(&[
            ("x-mtplx-client", "opencode"),
            ("x-mtplx-max-response-tokens", " 900 "),
        ]);
        assert_eq!(
            strip_client_injected_output_cap(Some(32_000), &asked, None, None),
            (Some(900), true)
        );
        assert_eq!(
            strip_client_injected_output_cap(Some(5_000), &opencode, None, Some(8_192)),
            (Some(5_000), false)
        );
        assert_eq!(
            strip_client_injected_output_cap(None, &hermes, None, None),
            (None, false)
        );
        let negative = headers(&[
            ("x-mtplx-client", "opencode"),
            ("x-mtplx-max-response-tokens", "-3"),
        ]);
        assert_eq!(
            strip_client_injected_output_cap(Some(32_000), &negative, None, None),
            (None, true)
        );
        // A user agent alone does not name hermes-agent.
        let agent = headers(&[("user-agent", "hermes-agent/1")]);
        assert_eq!(
            strip_client_injected_output_cap(Some(65_536), &agent, None, None),
            (Some(65_536), false)
        );
        assert_eq!(opencode_output_limit(8_192), 4_096);
        assert_eq!(opencode_output_limit(262_144), 32_000);
        assert_eq!(opencode_output_limit(1), 1);
    }
}
