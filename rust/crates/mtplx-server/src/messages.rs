//! `POST /v1/messages` and `/v1/messages/count_tokens`, as Python's routes
//! answer them: the request translated into one chat request
//! ([`mtplx_api::messages::to_chat_request`]), run by the chat pipeline, and
//! its answer or stream translated back ([`mtplx_api::messages_reply`]).

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use mtplx_api::compute_mode;
use mtplx_api::encode::Totals;
use mtplx_api::messages::{Translation, to_chat_request};
use mtplx_api::messages_reply::{Event as WireEvent, MessagesStream, payload_from_chat};
use mtplx_api::request::bool_field;
use mtplx_api::sse::SseFrame;
use serde_json::{Value, json};

use crate::AppState;
use crate::chat::{self, Event, Writer};
use crate::http::{error_response, json_body};

/// The Qwen templates list tools as JSON lines, so a deferred tool's
/// definition can be written where the client loads it.
const DEFER_TOOLS: bool = true;

/// Qwen4's default reasoning history is `preserve`, not `scoped`: client
/// bookkeeping blocks stay a user message of their own.
const FOLD_CLIENT_METADATA: bool = false;

/// The Messages events for a chat stream.
struct MessagesWriter {
    stream: MessagesStream,
    events: Vec<WireEvent>,
}

impl MessagesWriter {
    fn drain(&mut self, out: &mut Vec<SseFrame>) {
        out.extend(
            self.events
                .drain(..)
                .map(|(name, payload)| SseFrame::named(name, &payload)),
        );
    }
}

impl Writer for MessagesWriter {
    fn start(&mut self, out: &mut Vec<SseFrame>) {
        self.stream.start(&mut self.events);
        self.drain(out);
    }

    fn event(&mut self, event: Event<'_>, out: &mut Vec<SseFrame>) {
        match event {
            Event::Reasoning(text) => self.stream.reasoning(text, &mut self.events),
            Event::Content(text) => self.stream.content(text, &mut self.events),
            Event::ToolCall {
                id,
                name,
                arguments,
                ..
            } => self.stream.tool_call(id, name, arguments, &mut self.events),
        }
        self.drain(out);
    }

    fn finish(&mut self, reason: &str, totals: Totals, out: &mut Vec<SseFrame>) {
        self.stream
            .finish(reason, &totals.usage, &totals.stats, &mut self.events);
        self.drain(out);
    }

    fn fail(&mut self, error: &ApiError, out: &mut Vec<SseFrame>) {
        self.stream
            .fail(error.kind(), &error.message, &mut self.events);
        self.drain(out);
    }
}

/// The body as Python's two routes read it: the declared fields checked, an
/// empty conversation refused, then the translation.
fn translate(body: &Value) -> Result<(Translation, bool), ApiError> {
    let Some(object) = body.as_object() else {
        return Err(ApiError::validation(
            "Input should be a valid dictionary or object to extract fields from",
            Some("body".into()),
        ));
    };
    let stream = bool_field(object, "stream")?.unwrap_or(false);
    let empty = object
        .get("messages")
        .is_none_or(|messages| messages.as_array().is_some_and(Vec::is_empty));
    if empty {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    compute_mode::check_fields(compute_mode::SERVED, object)?;
    let translation = to_chat_request(object, DEFER_TOOLS, FOLD_CLIENT_METADATA)?;
    Ok((translation, stream))
}

/// `POST /v1/messages`.
pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let (mut translation, stream) = match json_body(&body).and_then(|body| translate(&body)) {
        Ok(translated) => translated,
        Err(error) => return error_response(&error),
    };
    if let Some(chat) = translation.chat.as_object_mut() {
        chat.insert("stream".into(), Value::Bool(stream));
    }
    let started = match chat::start(
        &state,
        &headers,
        &translation.chat,
        &translation.deferred,
        "messages",
    ) {
        Ok(started) => started,
        Err(error) => return error_response(&error),
    };
    if started.stream {
        let writer = MessagesWriter {
            stream: MessagesStream::new(state.model_id.clone()),
            events: Vec::new(),
        };
        return started.answer.stream(started.relay, writer);
    }
    match started.answer.collect(started.relay).await {
        Ok(chat) => Json(payload_from_chat(&chat)).into_response(),
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/messages/count_tokens`: the prompt the chat pipeline would
/// encode for the request, counted.
pub async fn count_tokens(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let counted =
        json_body(&body)
            .and_then(|body| translate(&body))
            .and_then(|(translation, _)| {
                chat::prompt_tokens(&state, &headers, &translation.chat, &translation.deferred)
            });
    match counted {
        Ok(count) => Json(json!({"input_tokens": count})).into_response(),
        Err(error) => error_response(&error),
    }
}
