//! One server-sent event frame, as the routes write them.
//!
//! The chat and completions routes send unnamed `data:` frames and end with
//! `data: [DONE]`; the Responses and Messages routes name every frame
//! (`event: response.created`, `event: message_start`, ...) and send no
//! `[DONE]`. Before the first token Python sends `: keep-alive` comments.

/// A frame of a `text/event-stream` body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SseFrame {
    /// `event: <name>` (when named) and `data: <data>`.
    Data {
        /// The event name, for the named-event routes.
        event: Option<&'static str>,
        /// The data line: a JSON document, or `[DONE]`.
        data: String,
    },
    /// A comment line, `: <text>`.
    Comment(&'static str),
}

impl SseFrame {
    /// An unnamed frame carrying `value` as compact JSON.
    #[must_use]
    pub fn json(value: &serde_json::Value) -> Self {
        Self::Data {
            event: None,
            data: value.to_string(),
        }
    }

    /// A frame named `event` carrying `value` as compact JSON.
    #[must_use]
    pub fn named(event: &'static str, value: &serde_json::Value) -> Self {
        Self::Data {
            event: Some(event),
            data: value.to_string(),
        }
    }

    /// `data: [DONE]`, the end of a chat or completions stream.
    #[must_use]
    pub fn done() -> Self {
        Self::Data {
            event: None,
            data: "[DONE]".to_owned(),
        }
    }

    /// The `: keep-alive` comment Python sends while a prompt prefills.
    #[must_use]
    pub const fn keep_alive() -> Self {
        Self::Comment("keep-alive")
    }

    /// The frame as it goes on the wire, ending in a blank line.
    #[must_use]
    pub fn to_wire(&self) -> String {
        match self {
            Self::Data {
                event: Some(event),
                data,
            } => format!("event: {event}\ndata: {data}\n\n"),
            Self::Data { event: None, data } => format!("data: {data}\n\n"),
            Self::Comment(text) => format!(": {text}\n\n"),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::SseFrame;

    #[test]
    fn frames_on_the_wire() {
        assert_eq!(
            SseFrame::json(&json!({"a": 1})).to_wire(),
            "data: {\"a\":1}\n\n"
        );
        assert_eq!(
            SseFrame::named("message_stop", &json!({"type": "message_stop"})).to_wire(),
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        assert_eq!(SseFrame::done().to_wire(), "data: [DONE]\n\n");
        assert_eq!(SseFrame::keep_alive().to_wire(), ": keep-alive\n\n");
    }
}
