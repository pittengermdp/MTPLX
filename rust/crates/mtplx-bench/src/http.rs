//! The HTTP side of `mtplx bench`: Python's `_http_json` GET (the answer, or
//! the error object it returns in place of one) and a streamed chat
//! completion read chunk by chunk, with the time each chunk arrived.

use std::error::Error as _;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::jsoncheck;

/// An HTTP client with Python's `_http_json` timeout (15 s per request).
///
/// # Errors
/// When the TLS backend cannot start.
pub fn client(timeout: Duration) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|error| format!("building the HTTP client: {error}"))
}

/// A client for streamed generations: no limit on the whole request, which
/// may decode for many minutes, but a connect limit and a limit on the
/// silence between two reads.
///
/// # Errors
/// When the TLS backend cannot start.
pub fn stream_client(read_timeout: Duration) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(read_timeout)
        .build()
        .map_err(|error| format!("building the HTTP client: {error}"))
}

/// A current-thread runtime for the blocking entry points.
///
/// # Errors
/// When the runtime cannot start.
pub fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| format!("starting the async runtime: {error}"))
}

/// `str(exc)` of the `URLError` urllib raises when the request never got an
/// answer: `<urlopen error [Errno 61] Connection refused>` for an operating
/// system error, `timed out` for a timeout.
#[must_use]
pub fn url_error(error: &reqwest::Error) -> String {
    if error.is_timeout() {
        return "timed out".to_owned();
    }
    let mut source = error.source();
    while let Some(cause) = source {
        if let Some(io) = cause.downcast_ref::<std::io::Error>()
            && let Some(code) = io.raw_os_error()
        {
            let text = std::io::Error::from_raw_os_error(code).to_string();
            let suffix = format!(" (os error {code})");
            let text = text.strip_suffix(&suffix).unwrap_or(&text);
            return format!("<urlopen error [Errno {code}] {text}>");
        }
        source = cause.source();
    }
    format!("<urlopen error {error}>")
}

/// `str(exc)` of the `UnicodeDecodeError` `bytes.decode("utf-8")` raises.
fn decode_error(bytes: &[u8], error: &std::str::Utf8Error) -> String {
    let position = error.valid_up_to();
    let byte = bytes[position];
    let reason = if error.error_len().is_none() {
        "unexpected end of data"
    } else if (0x80..0xC2).contains(&byte) || byte >= 0xF5 {
        "invalid start byte"
    } else {
        "invalid continuation byte"
    };
    format!("'utf-8' codec can't decode byte 0x{byte:02x} in position {position}: {reason}")
}

/// The body read as `json.loads(response.read().decode("utf-8"))` does.
///
/// # Errors
/// Python's message for bytes that are not UTF-8 or text that is not JSON.
pub fn parse_body(bytes: &[u8]) -> Result<Value, String> {
    let text = std::str::from_utf8(bytes).map_err(|error| decode_error(bytes, &error))?;
    jsoncheck::check(text)?;
    serde_json::from_str(text).map_err(|error| error.to_string())
}

/// `_http_json(url)`: the JSON answer of `GET url`, or
/// `{"ok": false, "error": ..., "url": url}` (with `status` and
/// `auth_required` for an HTTP error status) when there is none.
pub async fn get_json(client: &reqwest::Client, url: &str) -> Value {
    fetch_json(client.get(url), url).await
}

/// [`get_json`] for a request already built (one that carries a key).
pub async fn fetch_json(request: reqwest::RequestBuilder, url: &str) -> Value {
    let response = match request.send().await {
        Ok(response) => response,
        Err(error) => return json!({"ok": false, "error": url_error(&error), "url": url}),
    };
    let status = response.status();
    if !status.is_success() {
        let code = status.as_u16();
        let reason = status.canonical_reason().unwrap_or("");
        return json!({
            "ok": false,
            "status": code,
            "auth_required": code == 401 || code == 403,
            "error": format!("HTTP Error {code}: {reason}"),
            "url": url,
        });
    }
    let bytes = match response.bytes().await {
        Ok(bytes) => bytes,
        Err(error) => return json!({"ok": false, "error": url_error(&error), "url": url}),
    };
    parse_body(&bytes).unwrap_or_else(|error| json!({"ok": false, "error": error, "url": url}))
}

/// What a streamed chat completion sent.
#[derive(Clone, Debug, Default)]
pub struct Streamed {
    /// The HTTP status, when the server answered.
    pub status: Option<u16>,
    /// The `id` of the first chunk that had one.
    pub id: Option<String>,
    /// `delta.content`, joined.
    pub content: String,
    /// `delta.reasoning_content`, joined.
    pub reasoning: String,
    /// Seconds from the request to each chunk that carried text.
    pub text_times: Vec<f64>,
    /// Seconds from the request to the end of the stream.
    pub elapsed_s: f64,
    /// The last `finish_reason` given.
    pub finish_reason: Option<String>,
    /// The last chunk's `usage`, `timings` and `mtplx_stats` (`null` when
    /// none came).
    pub usage: Value,
    /// See [`Streamed::usage`].
    pub timings: Value,
    /// See [`Streamed::usage`].
    pub stats: Value,
    /// Why the stream failed: the transport, an HTTP error status, or an
    /// `error` object in the stream.
    pub error: Option<String>,
    /// Whether the caller stopped reading before the stream ended.
    pub stopped: bool,
}

impl Streamed {
    /// `usage.completion_tokens`, when the server reported it.
    #[must_use]
    pub fn completion_tokens(&self) -> Option<u64> {
        self.usage.get("completion_tokens").and_then(Value::as_u64)
    }

    /// Take in one parsed chunk, `at` seconds after the request.
    fn absorb(&mut self, chunk: &Value, at: f64) {
        if self.id.is_none() {
            self.id = chunk.get("id").and_then(Value::as_str).map(str::to_owned);
        }
        for (key, slot) in [
            ("usage", &mut self.usage),
            ("timings", &mut self.timings),
            ("mtplx_stats", &mut self.stats),
        ] {
            if let Some(value) = chunk.get(key).filter(|v| !v.is_null()) {
                slot.clone_from(value);
            }
        }
        let Some(choice) = chunk.pointer("/choices/0") else {
            return;
        };
        let text = |key: &str| {
            choice
                .pointer(&format!("/delta/{key}"))
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
        };
        let mut carried = false;
        if let Some(reasoning) = text("reasoning_content") {
            self.reasoning.push_str(reasoning);
            carried = true;
        }
        if let Some(content) = text("content") {
            self.content.push_str(content);
            carried = true;
        }
        if choice.pointer("/delta/tool_calls").is_some() {
            carried = true;
        }
        if carried {
            self.text_times.push(at);
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_owned());
        }
    }
}

/// What to do after a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// Read on.
    Continue,
    /// Stop reading and drop the connection.
    Stop,
}

/// The message of an error body: `error.message`, `error` as text, or the
/// body itself.
fn error_message(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    let value: Option<Value> = serde_json::from_str(&text).ok();
    let message = value.as_ref().and_then(|v| {
        v.pointer("/error/message")
            .or_else(|| v.get("error"))
            .or_else(|| v.get("detail"))
            .and_then(Value::as_str)
            .map(str::to_owned)
    });
    message.unwrap_or_else(|| text.trim().to_owned())
}

/// The `data:` payload of one SSE line, if it is one.
fn data_of(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("data:")?;
    Some(rest.strip_prefix(' ').unwrap_or(rest))
}

/// POST `body` to `url` and read the server-sent events it answers with.
/// `after_chunk` sees the answer so far after every chunk and may stop it.
pub async fn stream_chat(
    request: reqwest::RequestBuilder,
    body: &Value,
    mut after_chunk: impl FnMut(&Streamed) -> Flow,
) -> Streamed {
    let started = Instant::now();
    let mut out = Streamed::default();
    let mut response = match request.json(body).send().await {
        Ok(response) => response,
        Err(error) => {
            out.error = Some(url_error(&error));
            out.elapsed_s = started.elapsed().as_secs_f64();
            return out;
        }
    };
    let status = response.status().as_u16();
    out.status = Some(status);
    if !response.status().is_success() {
        let body = response.bytes().await.unwrap_or_default();
        out.error = Some(format!("HTTP {status}: {}", error_message(&body)));
        out.elapsed_s = started.elapsed().as_secs_f64();
        return out;
    }
    // Bytes, not text: a character may straddle two network chunks.
    let mut buffer: Vec<u8> = Vec::new();
    'read: loop {
        let piece = match response.chunk().await {
            Ok(Some(piece)) => piece,
            Ok(None) => break,
            Err(error) => {
                out.error = Some(url_error(&error));
                break;
            }
        };
        buffer.extend_from_slice(&piece);
        while let Some(end) = buffer.iter().position(|&b| b == b'\n') {
            let raw: Vec<u8> = buffer.drain(..=end).collect();
            let line = String::from_utf8_lossy(&raw);
            let Some(data) = data_of(line.trim_end_matches(['\n', '\r'])) else {
                continue;
            };
            if data == "[DONE]" {
                break 'read;
            }
            let Ok(chunk) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(error) = chunk.get("error").filter(|e| !e.is_null()) {
                let message = error.get("message").and_then(Value::as_str);
                out.error = Some(message.map_or_else(|| error.to_string(), str::to_owned));
                break 'read;
            }
            out.absorb(&chunk, started.elapsed().as_secs_f64());
            if after_chunk(&out) == Flow::Stop {
                out.stopped = true;
                break 'read;
            }
        }
    }
    out.elapsed_s = started.elapsed().as_secs_f64();
    out
}

/// The first model `GET {base}/v1/models` lists.
///
/// # Errors
/// When the server does not answer, or lists none.
pub async fn first_model(
    client: &reqwest::Client,
    base: &str,
    api_key: Option<&str>,
) -> Result<String, String> {
    let url = format!("{base}/v1/models");
    let mut request = client.get(&url);
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    }
    let answer = fetch_json(request, &url).await;
    answer
        .pointer("/data/0/id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            let why = answer
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("no models listed");
            format!("could not read the model from {url}: {why}")
        })
}

#[cfg(test)]
mod tests {
    use super::{data_of, decode_error, error_message, parse_body};

    #[test]
    fn sse_data_lines() {
        assert_eq!(data_of("data: {}"), Some("{}"));
        assert_eq!(data_of("data:{}"), Some("{}"));
        assert_eq!(data_of(": keep-alive"), None);
        assert_eq!(data_of("event: x"), None);
    }

    #[test]
    fn python_decode_and_json_messages() {
        let bytes = b"ab\xff".to_vec();
        let error = std::str::from_utf8(&bytes).unwrap_err();
        assert_eq!(
            decode_error(&bytes, &error),
            "'utf-8' codec can't decode byte 0xff in position 2: invalid start byte"
        );
        let bytes = b"\xe2\x82".to_vec();
        let error = std::str::from_utf8(&bytes).unwrap_err();
        assert_eq!(
            decode_error(&bytes, &error),
            "'utf-8' codec can't decode byte 0xe2 in position 0: unexpected end of data"
        );
        assert_eq!(
            parse_body(b"fine").unwrap_err(),
            "Expecting value: line 1 column 1 (char 0)"
        );
        assert_eq!(parse_body(b"{\"a\": 1}").unwrap()["a"], 1);
    }

    #[test]
    fn error_bodies() {
        assert_eq!(error_message(br#"{"error": {"message": "bad"}}"#), "bad");
        assert_eq!(error_message(br#"{"detail": "nope"}"#), "nope");
        assert_eq!(error_message(b" plain \n"), "plain");
    }
}
