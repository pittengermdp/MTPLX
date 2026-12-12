//! `POST /v1/responses`, as Python's route answers it: the request
//! translated into one chat request ([`mtplx_api::responses::translate`]),
//! run by the chat pipeline, and its answer or stream translated back. The
//! chat pipeline stays the one owner of encoding, sampling and tool parsing.

use std::sync::Arc;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::HeaderMap;
use axum::response::{IntoResponse, Response};
use mtplx_api::encode::Totals;
use mtplx_api::responses::{self as wire, Event as WireEvent, ResponsesStream};
use mtplx_api::sse::SseFrame;
use mtplx_api::{ApiError, ids};

use crate::AppState;
use crate::chat::{self, Event, Writer};
use crate::http::{error_response, json_body};

/// The Responses events for a chat stream.
struct ResponsesWriter {
    stream: ResponsesStream,
    events: Vec<WireEvent>,
}

impl ResponsesWriter {
    fn drain(&mut self, out: &mut Vec<SseFrame>) {
        out.extend(
            self.events
                .drain(..)
                .map(|(name, payload)| SseFrame::named(name, &payload)),
        );
    }
}

impl Writer for ResponsesWriter {
    fn start(&mut self, out: &mut Vec<SseFrame>) {
        self.stream.start(&mut self.events);
        self.drain(out);
    }

    fn event(&mut self, event: Event<'_>, out: &mut Vec<SseFrame>) {
        match event {
            // Python's adapter reads only content and tool calls.
            Event::Reasoning(_) => {}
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
        self.stream.finish(reason, &totals.usage, &mut self.events);
        self.drain(out);
    }

    fn fail(&mut self, error: &ApiError, out: &mut Vec<SseFrame>) {
        let code = error.code.as_deref().unwrap_or("server_error");
        self.stream.fail(
            code,
            &error.message,
            error.param.as_deref(),
            &mut self.events,
        );
        self.drain(out);
    }
}

/// The route.
pub async fn responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let conversion = match json_body(&body).and_then(|body| wire::translate(&body)) {
        Ok(conversion) => conversion,
        Err(error) => return error_response(&error),
    };
    let started = match chat::start(
        &state,
        &headers,
        &conversion.chat,
        &conversion.inlined_tool_names,
        "responses",
    ) {
        Ok(started) => started,
        Err(error) => return error_response(&error),
    };
    let response_id = ids::uuid_hex("resp_");
    if started.stream {
        let writer = ResponsesWriter {
            stream: ResponsesStream::new(response_id, state.model_id.clone(), conversion),
            events: Vec::new(),
        };
        return started.answer.stream(started.relay, writer);
    }
    match started.answer.collect(started.relay).await {
        Ok(chat) => Json(wire::payload_from_chat(
            &chat,
            &response_id,
            None,
            None,
            &conversion,
        ))
        .into_response(),
        Err(error) => error_response(&error),
    }
}
