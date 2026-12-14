//! What every route shares: Python's error bodies, reading a JSON body as
//! `FastAPI` does, the 404 and 405 fallbacks, and the event-stream response.

use std::convert::Infallible;

use axum::Json;
use axum::body::Body;
use axum::http::{HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use mtplx_api::sse::SseFrame;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

/// The header every gate answer carries, so a response names its server.
pub(crate) const X_MTPLX_SERVER: HeaderName = HeaderName::from_static("x-mtplx-server");

/// `error`'s status and `{"error": {...}}` body. Every 401 also carries
/// the bearer challenge, and every 401 and 403 the server header, as the
/// gate's own answers do.
pub fn error_response(error: &ApiError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut response = (status, Json(error.body())).into_response();
    let headers = response.headers_mut();
    if status == StatusCode::UNAUTHORIZED {
        if !headers.contains_key(header::WWW_AUTHENTICATE) {
            headers.insert(
                header::WWW_AUTHENTICATE,
                HeaderValue::from_static("Bearer realm=\"mtplx\""),
            );
        }
        headers.insert(X_MTPLX_SERVER, HeaderValue::from_static("1"));
    } else if status == StatusCode::FORBIDDEN {
        headers.insert(X_MTPLX_SERVER, HeaderValue::from_static("1"));
    }
    response
}

/// The request body as JSON. A body that does not parse is `FastAPI`'s 422
/// `JSON decode error`, its `param` the character index Python's decoder
/// stopped at (`body.<index>`).
///
/// # Errors
///
/// That 422.
pub fn json_body(bytes: &[u8]) -> Result<Value, ApiError> {
    serde_json::from_slice(bytes).map_err(|error| {
        let at = decode_error_index(bytes, &error);
        ApiError::validation("JSON decode error", Some(format!("body.{at}")))
    })
}

/// The character index of a decode error as `json.JSONDecodeError.pos`
/// gives it: the end of the text for a truncated document, else the
/// character serde found at fault (its column is 1-based and counts bytes).
fn decode_error_index(bytes: &[u8], error: &serde_json::Error) -> usize {
    let text = String::from_utf8_lossy(bytes);
    if error.classify() == serde_json::error::Category::Eof {
        return text.chars().count();
    }
    let mut before = 0;
    for (number, line) in text.split('\n').enumerate() {
        if number + 1 == error.line() {
            let mut column = error.column().saturating_sub(1).min(line.len());
            while !line.is_char_boundary(column) {
                column -= 1;
            }
            return before + line[..column].chars().count();
        }
        before += line.chars().count() + 1;
    }
    before
}

/// `FastAPI`'s answer to a path no route serves.
pub async fn not_found() -> Response {
    (StatusCode::NOT_FOUND, Json(json!({"detail": "Not Found"}))).into_response()
}

/// `FastAPI`'s answer to a method the path does not serve.
pub async fn method_not_allowed() -> Response {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        Json(json!({"detail": "Method Not Allowed"})),
    )
        .into_response()
}

/// Where a route writes its stream's frames.
pub type FrameSender = mpsc::Sender<Result<String, Infallible>>;

/// Send `frame`; false once the client has gone.
pub async fn send(frames: &FrameSender, frame: &SseFrame) -> bool {
    frames.send(Ok(frame.to_wire())).await.is_ok()
}

/// An event-stream response and the sender its frames go to.
pub fn event_stream() -> (FrameSender, Response) {
    let (frames, receiver) = mpsc::channel(64);
    let response = Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ReceiverStream::new(receiver)))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    (frames, response)
}

#[cfg(test)]
mod tests {
    use super::json_body;

    fn param(body: &str) -> String {
        json_body(body.as_bytes())
            .unwrap_err()
            .param
            .unwrap_or_default()
    }

    #[test]
    fn decode_errors_name_python_positions() {
        // Measured with json.loads: JSONDecodeError.pos.
        assert_eq!(param("{\"messages\": ["), "body.14");
        assert_eq!(param("{\"a\": x}"), "body.6");
        assert_eq!(param("{\"é\": x}"), "body.6");
        assert_eq!(param("{\n \"a\": x}"), "body.8");
    }
}
