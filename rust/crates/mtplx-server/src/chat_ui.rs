//! `GET /` and `HEAD /`: Python's browser chat page (`_chat_ui_html`,
//! `mtplx/server/openai.py`).
//!
//! The page is Python's template, embedded unchanged
//! (`assets/chat_ui.html`, taken from the Python source with its escapes
//! evaluated). Its eight placeholders are filled by Python's sequential
//! `str.replace`, in Python's order, so the page is byte for byte the page
//! Python serves for the same values. The page calls only `/health`,
//! `/v1/mtplx/settings` and `/v1/chat/completions`, all on this server.

use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use mtplx_api::pyjson;
use serde_json::{Map, Value, json};

use crate::AppState;

/// Python's template, with its eight placeholders.
const TEMPLATE: &str = include_str!("../assets/chat_ui.html");

/// The defaults the page's controls start from: what Python's route passes
/// as `default_settings`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PageDefaults {
    /// The sampling temperature.
    pub temperature: f64,
    /// The nucleus mass.
    pub top_p: f64,
    /// The top-k cut.
    pub top_k: i64,
    /// The draft depth.
    pub depth: i64,
    /// The largest draft depth; 0 reads as Python's default 3.
    pub depth_max: i64,
    /// Whether the server drafts with its MTP head.
    pub mtp_enabled: bool,
    /// The response cap.
    pub max_tokens: i64,
    /// The reasoning mode.
    pub reasoning: String,
}

/// Python's `html.escape`, quotes included.
fn html_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Python's `_chat_ui_html`.
pub(crate) fn render(
    model_id: &str,
    server_url: &str,
    api_key_required: bool,
    defaults: &PageDefaults,
    vision_input: bool,
) -> String {
    let api_note = if api_key_required {
        "API key required"
    } else {
        "local · no API key"
    };
    let depth_max = match defaults.depth_max {
        0 => 3,
        max => max,
    }
    .max(1);
    let depth = defaults.depth.min(depth_max).max(1);
    let mut settings = Map::new();
    settings.insert("mtp_enabled".to_owned(), json!(defaults.mtp_enabled));
    settings.insert("temperature".to_owned(), json!(defaults.temperature));
    settings.insert("top_p".to_owned(), json!(defaults.top_p));
    settings.insert("top_k".to_owned(), json!(defaults.top_k));
    settings.insert("depth".to_owned(), json!(depth));
    settings.insert("max_tokens".to_owned(), json!(defaults.max_tokens));
    settings.insert("reasoning".to_owned(), json!(defaults.reasoning));
    settings.insert("system".to_owned(), json!(""));
    TEMPLATE
        .replace("__MODEL__", &html_escape(model_id))
        .replace("__API_NOTE__", &html_escape(api_note))
        .replace("__SERVER_URL__", &html_escape(server_url))
        .replace(
            "__MODEL_JSON__",
            &pyjson::dumps(&json!(model_id), false, true),
        )
        .replace(
            "__VISION_INPUT_JSON__",
            if vision_input { "true" } else { "false" },
        )
        .replace(
            "__DEFAULT_SETTINGS_JSON__",
            &pyjson::dumps(&Value::Object(settings), true, true),
        )
        .replace("__DEPTH_VALUE__", &depth.to_string())
        .replace("__DEPTH_MAX__", &depth_max.to_string())
}

/// The page's defaults as the settings route reports them, which is what
/// Python's route reads from its arguments.
fn page_defaults(state: &AppState) -> PageDefaults {
    let current = crate::settings_view::current(state);
    let float =
        |key: &str, default: f64| current.get(key).and_then(Value::as_f64).unwrap_or(default);
    let int = |key: &str, default: i64| current.get(key).and_then(Value::as_i64).unwrap_or(default);
    PageDefaults {
        temperature: float("temperature", 0.6),
        top_p: float("top_p", 0.95),
        top_k: int("top_k", 20),
        depth: int("depth", 3),
        depth_max: int("depth_max", 3),
        mtp_enabled: current.get("generation_mode").and_then(Value::as_str) == Some("mtp"),
        max_tokens: Some(int("max_response_tokens", 0))
            .filter(|&tokens| tokens != 0)
            .unwrap_or(16_384),
        reasoning: current
            .get("reasoning")
            .and_then(Value::as_str)
            .filter(|reasoning| !reasoning.is_empty())
            .unwrap_or("auto")
            .to_owned(),
    }
}

/// `scheme://host` of the request, as Starlette's `request.base_url` without
/// its slash: the `Host` header over plain HTTP.
pub(crate) fn request_origin(headers: &HeaderMap) -> String {
    let host = headers
        .get(header::HOST)
        .and_then(|host| host.to_str().ok())
        .unwrap_or("127.0.0.1");
    format!("http://{host}")
}

/// `GET /`: the chat page.
pub(crate) async fn page(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Html<String> {
    // The note says whether the gate asks for a key, as Python's does.
    let api_key_required = state.gate().config().api_key.is_some();
    Html(render(
        &state.model_id,
        &request_origin(&headers),
        api_key_required,
        &page_defaults(&state),
        false,
    ))
}

/// `HEAD /`: 200 with no body and no content type, as Python answers.
pub(crate) async fn head() -> Response {
    StatusCode::OK.into_response()
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use sha2::{Digest, Sha256};

    use super::*;

    fn sha256(text: &str) -> String {
        Sha256::digest(text.as_bytes())
            .iter()
            .fold(String::new(), |mut out, byte| {
                let _ = write!(out, "{byte:02x}");
                out
            })
    }

    #[test]
    fn the_template_is_pythons() {
        // Python's template constant, read with `ast`: 73,379 chars.
        assert_eq!(TEMPLATE.chars().count(), 73_379);
        assert_eq!(&sha256(TEMPLATE)[..16], "8328ecb63b6f2f37");
    }

    #[test]
    fn a_plain_page_is_byte_for_byte_pythons() {
        let defaults = PageDefaults {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            depth: 2,
            depth_max: 3,
            mtp_enabled: true,
            max_tokens: 16_384,
            reasoning: "auto".to_owned(),
        };
        let page = render(
            "qwen4-35b-a3b",
            "http://127.0.0.1:8091",
            false,
            &defaults,
            false,
        );
        assert!(page.contains(r#"const DEFAULTS = {"depth": 2, "max_tokens": 16384, "mtp_enabled": true, "reasoning": "auto", "system": "", "temperature": 0.6, "top_k": 20, "top_p": 0.95};"#));
        // Measured with Python's _chat_ui_html for the same values.
        assert_eq!(page.len(), 73_466);
        assert_eq!(
            sha256(&page),
            "3355229cb46a7c5ac154b86f6a1827e484a10b62d5eb37551fbc3357ed231fe9"
        );
    }

    #[test]
    fn a_hostile_page_escapes_and_clamps_as_python_does() {
        let defaults = PageDefaults {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            depth: 9,
            depth_max: 0,
            mtp_enabled: false,
            max_tokens: 512,
            reasoning: "high".to_owned(),
        };
        let page = render(
            "q<\"&'é>__SERVER_URL__",
            "http://[::1]:9&9",
            true,
            &defaults,
            true,
        );
        // The model id's placeholder is filled by the later replace, as in
        // Python, but only where the id was written before it.
        assert!(page.contains(r#"<span class="model-badge-name">q&lt;&quot;&amp;&#x27;é&gt;http://[::1]:9&amp;9</span>"#));
        // `ensure_ascii` writes the é as an escape.
        // `ensure_ascii` writes the e-acute as a `\u` escape.
        assert!(page.contains(r#"const MODEL_ID = "q<\"&'\u00e9>__SERVER_URL__";"#));
        assert!(page.contains(r#"<span class="dim">API key required</span>"#));
        assert!(
            page.contains(
                r#"<input id="ctl-depth" type="range" min="1" max="3" step="1" value="3">"#
            )
        );
        // Measured with Python's _chat_ui_html for the same values.
        assert_eq!(page.len(), 73_542);
        assert_eq!(
            sha256(&page),
            "a5fd3d8f1c3fd25b32730f7edb049a61cf6e914fff9a72e94135208d0c58bf9e"
        );
    }
}
