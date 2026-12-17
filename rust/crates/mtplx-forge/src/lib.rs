//! The Rust port of `mtplx forge`: probe a checkpoint, plan and build an MTPLX
//! pack, and check one on disk.
//!
//! Ported: the file-only commands (`probe` of local Qwen4 sources, `inspect`,
//! `verify` of checksums and tensor extents, `cancel`, the recipe table and the
//! `--dry-run` plan) and the Qwen4 Optimized-Quality build with streaming
//! verification, which reproduces the Python build byte for byte. Everything
//! else refuses with a message naming the gap (see `docs/plans`, phase 7).

pub mod audit;
pub mod body;
pub mod build;
pub mod commands;
pub mod merge_probe;
pub mod mtp;
pub mod ngram;
pub mod plan;
pub mod probe;
pub mod pyjson;
pub mod recipes;
pub mod safetensors;
pub mod source;
pub mod synth;
pub mod tensor;
pub mod tree;

use std::fmt;

/// The MTPLX release whose forge this crate reproduces; stamped into packs as
/// `mtplx_version`, as the Python forge stamps its own version.
pub const MTPLX_VERSION: &str = "3.0.0";

/// A forge failure: the message Python prints on stderr and its exit code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForgeError {
    /// What went wrong, as the Python forge words it.
    pub message: String,
    /// The process exit code (`1` by default, `2` for refused input, `130`
    /// when the run was cancelled).
    pub code: i32,
}

impl ForgeError {
    /// A failure with exit code 1.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 1,
        }
    }

    /// A refusal of the input, exit code 2.
    pub fn usage(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 2,
        }
    }

    /// An unexpected failure, worded as Python's catch-all
    /// (`forge failed: …`).
    pub fn failed(cause: impl fmt::Display) -> Self {
        Self::new(format!("forge failed: {cause}"))
    }
}

impl fmt::Display for ForgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ForgeError {}

impl From<std::io::Error> for ForgeError {
    fn from(error: std::io::Error) -> Self {
        Self::failed(error)
    }
}

impl From<serde_json::Error> for ForgeError {
    fn from(error: serde_json::Error) -> Self {
        Self::failed(error)
    }
}

impl From<mlx_rs::error::Exception> for ForgeError {
    fn from(error: mlx_rs::error::Exception) -> Self {
        Self::failed(error)
    }
}

/// The crate's result type.
pub type Result<T> = std::result::Result<T, ForgeError>;
