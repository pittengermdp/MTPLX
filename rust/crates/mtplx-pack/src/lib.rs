//! The text assets of an MTPLX pack: its tokenizer and the Qwen4 chat encoder.
//!
//! [`ChatEncoder`] is `mtplx.tokenizers.qwen4_encoder.encode_qwen4_chat`: a
//! conversation goes to token ids segment by segment, control tokens by id and
//! message text through a copy of the tokenizer without added tokens, so text
//! that spells a control token can never become one.

mod effort;
mod encoder;
mod markers;
mod pyjson;
mod reasoning;
mod template;

pub use effort::{DEFAULT_EFFORT, Effort, resolve_effort};
pub use encoder::{ChatEncoder, ChatOptions, EncodedPrompt};
pub use markers::{ControlMarkers, MarkerHit};
pub use pyjson::dumps as python_json_dumps;
pub use reasoning::{ReasoningParts, split_reasoning};
pub use template::ChatTemplate;

use std::path::{Path, PathBuf};

/// Errors of the pack crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// What went wrong.
        source: std::io::Error,
    },
    /// The tokenizer could not be loaded or failed.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// The request cannot be encoded.
    #[error("{0}")]
    Request(String),
    /// The pack's Jinja chat template cannot be used, or the template rejected
    /// the conversation.
    ///
    /// Both arrive here because transformers does: `raise_exception` inside a
    /// template becomes a `TemplateError`, so a message such as
    /// `No user query found in messages.` is the template declining a request in
    /// the same words Python would return. A caller that maps this to an HTTP
    /// status must not read it as a port gap.
    #[error("chat template: {0}")]
    Template(String),
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// The pack's `tokenizer.json`, or `tokenizer-compat/tokenizer.json` for a
/// native Qwen4 checkpoint, as `resolve_tokenizer_json_path` finds it.
///
/// # Errors
///
/// Fails when neither file exists.
pub fn tokenizer_json_path(pack: &Path) -> Result<PathBuf> {
    [
        pack.join("tokenizer.json"),
        pack.join("tokenizer-compat").join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.metadata().is_ok_and(|m| m.is_file() && m.len() > 0))
    .ok_or_else(|| Error::Tokenizer(format!("no tokenizer.json under {}", pack.display())))
}
