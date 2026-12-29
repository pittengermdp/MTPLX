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
//! - [`compute_mode`]: S-Mode's load-time compute mode and the request check;
//! - [`error`]: Python's OpenAI-style error body;
//! - [`sse`]: one server-sent event frame;
//! - [`ids`]: response and tool-call ids;
//! - [`encode`]: chat and completions bodies and stream chunks;
//! - [`logprobs`]: first-token logprob shapes;
//! - [`responses`]: the `/v1/responses` adapter;
//! - [`messages`]: the Anthropic `/v1/messages` adapter;
//! - [`messages_reply`]: the Messages answer, body and stream;
//! - [`pyjson`]: Python's `json.dumps` and `str()` for prompt texts;
//! - [`reasoning`]: the thinking-off strip and the template-sentinel strip;
//! - [`request`]: what the chat route does to a request before encoding;
//! - [`settings`]: live server settings;
//! - [`thinking_guard`]: the thinking-budget guard's state machine;
//! - [`thinking_budget`]: which thinking budget a request gets;
//! - [`tools`]: the tool-call parser.
//!
//! Nothing in this crate loads a model or a tokenizer, so every encoder can be
//! checked against recorded Python responses in a plain `cargo test`.

pub mod chat;
pub mod compute_mode;
pub mod constrained;
pub mod encode;
pub mod error;
pub mod ids;
pub mod logprobs;
pub mod messages;
pub mod messages_reply;
pub mod pyjson;
pub mod reasoning;
pub mod request;
pub mod responses;
pub mod settings;
pub mod sse;
pub mod thinking_budget;
pub mod thinking_guard;
pub mod tools;

pub use chat::{ChatEvent, ChatMeta, Finish, FinishReason, Timings, Usage};
pub use error::ApiError;
pub use sse::SseFrame;
