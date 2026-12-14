//! The window's HTTP client for an `mtplx-rs` server: JSON reads and writes,
//! and a streamed chat completion read as server-sent events.

use std::time::Duration;

use serde_json::{Value, json};

/// A server's base URL (`http://127.0.0.1:8091`) and the client that talks to it.
#[derive(Clone)]
pub struct Api {
    base: String,
    client: reqwest::Client,
}

/// One piece of a streamed chat answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatPiece {
    /// The request's id, from the first chunk (for the cancel route).
    Id(String),
    /// Thinking text.
    Reasoning(String),
    /// Answer text.
    Content(String),
    /// The finish reason.
    Finished(String),
}

impl Api {
    /// A client for `base`.
    pub fn new(base: &str) -> Self {
        let client = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .build()
            .unwrap_or_default();
        Self {
            base: base.trim_end_matches('/').to_owned(),
            client,
        }
    }

    /// The base URL.
    pub fn base(&self) -> &str {
        &self.base
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.base)
    }

    async fn answer(response: reqwest::Response) -> Result<Value, String> {
        let status = response.status();
        let body: Value = response.json().await.map_err(|e| e.to_string())?;
        if status.is_success() {
            return Ok(body);
        }
        let message = body
            .pointer("/error/message")
            .or_else(|| body.get("detail"))
            .map_or_else(
                || body.to_string(),
                |m| m.as_str().map_or_else(|| m.to_string(), str::to_owned),
            );
        Err(format!("HTTP {}: {message}", status.as_u16()))
    }

    /// `GET path` as JSON.
    pub async fn get(&self, path: &str) -> Result<Value, String> {
        let response = self
            .client
            .get(self.url(path))
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        Self::answer(response).await
    }

    /// `POST path` with a JSON body.
    pub async fn post(&self, path: &str, body: &Value) -> Result<Value, String> {
        self.post_for(path, body, Duration::from_secs(10)).await
    }

    /// `POST path` with a JSON body, waiting up to `timeout` for the answer.
    pub async fn post_for(
        &self,
        path: &str,
        body: &Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let response = self
            .client
            .post(self.url(path))
            .json(body)
            .timeout(timeout)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        Self::answer(response).await
    }

    /// Stream a chat completion for `messages`; each piece goes to `on_piece`.
    pub async fn chat(
        &self,
        messages: Vec<Value>,
        mut on_piece: impl FnMut(ChatPiece),
    ) -> Result<(), String> {
        let mut response = self
            .client
            .post(self.url("/v1/chat/completions"))
            .json(&json!({"messages": messages, "stream": true}))
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Self::answer(response).await.map(|_| ());
        }
        // Bytes, not text: a character may straddle two chunks.
        let mut buffer: Vec<u8> = Vec::new();
        let mut saw_id = false;
        while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
            buffer.extend_from_slice(&chunk);
            while let Some(end) = buffer.windows(2).position(|w| w == b"\n\n") {
                let raw: Vec<u8> = buffer.drain(..end + 2).collect();
                let frame = String::from_utf8_lossy(&raw);
                for data in frame.lines().filter_map(|l| l.strip_prefix("data: ")) {
                    if data == "[DONE]" {
                        return Ok(());
                    }
                    let Ok(value) = serde_json::from_str::<Value>(data) else {
                        continue;
                    };
                    if let Some(message) = value.pointer("/error/message").and_then(Value::as_str) {
                        return Err(message.to_owned());
                    }
                    if !saw_id && let Some(id) = value.get("id").and_then(Value::as_str) {
                        saw_id = true;
                        on_piece(ChatPiece::Id(id.to_owned()));
                    }
                    pieces(&value, &mut on_piece);
                }
            }
        }
        Ok(())
    }
}

/// The pieces one chat chunk carries.
fn pieces(chunk: &Value, on_piece: &mut impl FnMut(ChatPiece)) {
    let Some(choice) = chunk.pointer("/choices/0") else {
        return;
    };
    let text = |key: &str| {
        choice
            .pointer(&format!("/delta/{key}"))
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .map(str::to_owned)
    };
    if let Some(reasoning) = text("reasoning_content") {
        on_piece(ChatPiece::Reasoning(reasoning));
    }
    if let Some(content) = text("content") {
        on_piece(ChatPiece::Content(content));
    }
    if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
        on_piece(ChatPiece::Finished(reason.to_owned()));
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ChatPiece, pieces};

    #[test]
    fn a_chunk_yields_its_pieces() {
        let mut got = Vec::new();
        pieces(
            &json!({"choices": [{"delta": {"reasoning_content": "hm", "content": "Hi"}, "finish_reason": "stop"}]}),
            &mut |p| got.push(p),
        );
        assert_eq!(
            got,
            [
                ChatPiece::Reasoning("hm".into()),
                ChatPiece::Content("Hi".into()),
                ChatPiece::Finished("stop".into())
            ]
        );
    }
}
