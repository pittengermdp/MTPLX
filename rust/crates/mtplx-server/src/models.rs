//! `GET /v1/models` and `GET /api/v1/models`, Python 3.1's model listing.
//!
//! Standard OpenAI clients read `data`; clients that send `client_version`
//! or `x-mtplx-client` read the alternate `models` array.
//! The Qwen4 catalog's display names and descriptions are the Python
//! catalog's entries; other packs fall back to the served id.

use axum::Json;
use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::AppState;
use crate::http::error_response;
use crate::info::context_window;

/// The alternate info's default description.
const DEFAULT_DESCRIPTION: &str = "Local model served by MTPLX.";
/// The alternate model's instructions template.
const CODEX_INSTRUCTIONS: &str = "You are a helpful coding assistant working locally via MTPLX. \
Use the available tools to inspect files, run commands, and make targeted, \
verified edits accurately and concisely.";

#[derive(Debug, Deserialize)]
pub(crate) struct ModelsQuery {
    capability: Option<String>,
    client_version: Option<String>,
}

fn alternate_client(headers: &HeaderMap, client_version: Option<&str>) -> bool {
    client_version.is_some_and(|version| !version.trim().is_empty())
        || headers
            .get("x-mtplx-client")
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("codex"))
}

fn alternate_reasoning_level(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" | "off" | "none" | "minimal" | "disable" | "disabled" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" => "xhigh",
        _ => "medium",
    }
}

fn alternate_reasoning_levels() -> Value {
    json!([
        {"effort": "low", "description": "Fast responses with lighter reasoning"},
        {"effort": "medium", "description": "Balances speed and reasoning depth for everyday tasks"},
        {"effort": "high", "description": "Greater reasoning depth for complex problems"},
        {"effort": "xhigh", "description": "Extra high reasoning depth for complex problems"}
    ])
}

fn alternate_model(
    state: &AppState,
    display_name: &str,
    description: &str,
    supports_vision: bool,
) -> Value {
    let description = if description.trim().is_empty() {
        DEFAULT_DESCRIPTION
    } else {
        description
    };
    let live = state.live_settings();
    let effort = live
        .reasoning_effort
        .as_deref()
        .unwrap_or(mtplx_pack::DEFAULT_EFFORT);
    json!({
        "slug": state.model_id,
        "display_name": display_name,
        "description": description,
        "default_reasoning_level": alternate_reasoning_level(effort),
        "supported_reasoning_levels": alternate_reasoning_levels(),
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": true,
        "priority": 0,
        "model_messages": {"instructions_template": CODEX_INSTRUCTIONS},
        "default_reasoning_summary": "auto",
        "support_verbosity": false,
        "default_verbosity": null,
        "apply_patch_tool_type": "freeform",
        "web_search_tool_type": if supports_vision { "text_and_image" } else { "text" },
        "truncation_policy": {"mode": "tokens", "limit": 10000},
        "supports_image_detail_original": supports_vision,
        "effective_context_window_percent": 95,
        "input_modalities": if supports_vision { json!(["text", "image"]) } else { json!(["text"]) },
        "supports_search_tool": false,
        "supports_reasoning_effort_updates": true,
        "experimental_supported_tools": [],
        "context_window": context_window(state),
    })
}

fn chat_entry(state: &AppState, now: u64) -> Value {
    let supports_vision = state.vision.is_some();
    let window = context_window(state);
    json!({
        "id": state.model_id,
        "object": "model",
        "created": now,
        "owned_by": "mtplx",
        "capability": "chat",
        "display_name": state.pack_facts.display_name,
        "anthropic_family_tier": "opus",
        "is_family_default": true,
        "supports_vision": supports_vision,
        "modalities": {
            "input": if supports_vision { json!(["text", "image"]) } else { json!(["text"]) },
            "output": ["text"],
        },
        "context_length": window,
        "max_context_length": window,
        "max_model_len": window,
        "max_input_tokens": window,
    })
}

pub(crate) async fn list(
    State(state): State<std::sync::Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<ModelsQuery>,
) -> Response {
    let wanted = match query.capability.as_deref() {
        Some(raw) => {
            let value = raw.trim().to_ascii_lowercase();
            if !matches!(value.as_str(), "chat" | "embedding" | "rerank") {
                return error_response(&ApiError::bad_request(format!(
                    "unknown capability {raw:?}; expected 'chat', 'embedding', or 'rerank'"
                )));
            }
            Some(value)
        }
        None => None,
    };
    let now = mtplx_api::ids::unix_now();
    let mut data = Vec::new();
    let supports_vision = state.vision.is_some();
    if wanted
        .as_deref()
        .is_none_or(|capability| capability == "chat")
    {
        data.push(chat_entry(&state, now));
    }
    let mut payload = json!({"object": "list", "data": data});
    if alternate_client(&headers, query.client_version.as_deref()) {
        let models = if wanted
            .as_deref()
            .is_none_or(|capability| capability == "chat")
        {
            vec![alternate_model(
                &state,
                &state.pack_facts.display_name,
                &state.pack_facts.description,
                supports_vision,
            )]
        } else {
            Vec::new()
        };
        payload["models"] = json!(models);
    }
    Json(payload).into_response()
}

/// `GET /api/v1/models`: the active chat model in the shape clients probing
/// image support read.
pub(crate) async fn api_list(State(state): State<std::sync::Arc<AppState>>) -> Json<Value> {
    let entry = chat_entry(&state, mtplx_api::ids::unix_now());
    Json(json!({
        "models": [{
            "type": "llm",
            "key": state.model_id,
            "display_name": state.pack_facts.display_name,
            "max_context_length": context_window(&state),
            "loaded_instances": [{
                "id": state.model_id,
                "config": {"context_length": context_window(&state)}
            }],
            "capabilities": {"vision": entry["supports_vision"]},
        }]
    }))
}
