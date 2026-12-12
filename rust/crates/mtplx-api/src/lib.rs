//! The wire protocol of the MTPLX server, without a model.
//!
//! Every text route of the Python server runs its chat pipeline: Python's
//! `/v1/responses` and `/v1/messages` call the chat route and translate its
//! server-sent events (`responses.py:stream_from_chat_sse`,
//! `openai.py:_anthropic_stream_from_openai_sse`). Here the chat pipeline's
//! output is a sequence of [`ChatEvent`]s, and each route's body is an encoder
//! over that sequence:
//!
//! - [`chat`]: the events, usage and timings, and the `chat.completion` bodies;
//! - [`error`]: Python's OpenAI-style error body;
//! - [`sse`]: one server-sent event frame;
//! - [`ids`]: response and tool-call ids.
//!
//! Nothing in this crate loads a model or a tokenizer, so every encoder can be
//! checked against recorded Python responses in a plain `cargo test`.

pub mod chat;
pub mod error;
pub mod ids;
pub mod sse;

pub use chat::{ChatEvent, ChatMeta, Finish, FinishReason, Timings, Usage};
pub use error::ApiError;
pub use sse::SseFrame;
