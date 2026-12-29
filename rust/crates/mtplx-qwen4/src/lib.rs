//! The Qwen4-35B-A3B MTPLX pack as an MLX model.
//!
//! This is the plain math of the Python runtime's stock path
//! (`mtplx/models/qwen4_exp.py` with its kernel lanes switched off), written
//! op for op on mlx-rs so that a greedy decode matches the Python one token for
//! token on the same MLX release. `rust/tools/parity/README.md` lists the
//! environment that puts the Python runtime on that path.

pub mod attention;
pub mod block;
mod block_kernels;
pub mod causal;
pub mod config;
pub mod draft_head;
mod draft_vocab;
pub mod fused;
pub mod gdn;
mod gdn_prefill;
mod gdn_step;
mod gdn_step_fused;
pub use gdn_step_fused::Suspend as GdnStepFusedSuspend;
pub mod glue;
pub mod gqa_verify;
pub mod hc_q8;
mod hc_v3;
pub use hc_v3::Suspend as HcV3Suspend;
pub mod hyper;
pub mod kv_int8;
pub mod launch_ahead;
pub mod model;
pub mod moe;
mod moe_combine;
pub mod mtp;
pub mod ple;
mod ple_fast;
pub mod prefill_w4a8;
mod qk_norm;
pub mod qsa;
mod qsa_dense;
mod qsa_dump;
pub mod qsa_lanes;
mod qsa_prepare;
mod qsa_rows;
mod qsa_select;
pub mod qsa_sparse;
pub mod ranked;
pub mod recurrence;
mod replay;
pub mod rot8;
mod stream_read;
pub mod vision;
pub mod weights;
mod wide_read;

pub use block::{BlockSpec, DraftRing, DraftRow};
pub use causal::CausalSdpa;
pub use fused::{FreeRows, Fused};
pub use glue::{Fusion, Glue};
pub use gqa_verify::GqaVerifySdpa;
pub use launch_ahead::LaunchAhead;
pub use model::{Cache, Checkpoint, LoadReport, Model, NamedArray, Positional};
pub use mtp::MtpCache;
pub use mtplx_replay::Report as ReplayReport;
pub use replay::LaunchReplay;
pub use vision::VisionPrompt;

/// The live key count the fixed-capacity dense verify lane serves.
/// Rows a fixed-capacity dense verify bank reserves: production's dense-lane
/// bucket (1,024 rows, the first attention class at the served head width).
/// The dense kernel reads the live key count as an input, so a bank of this
/// capacity serves every request whose context plus budget fits inside it.
pub const FIXED_DENSE_KEYS: i32 = 1024;

use mtplx_mlx::mlx_rs::error::Exception;

/// Errors of the model crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An MLX operation failed.
    #[error(transparent)]
    Mlx(#[from] Exception),
    /// Recorded launches could not be made or run.
    #[error(transparent)]
    Replay(#[from] mtplx_replay::ReplayError),
    /// A helper of `mtplx-mlx` failed.
    #[error(transparent)]
    Helper(#[from] mtplx_mlx::Error),
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// What went wrong.
        source: std::io::Error,
    },
    /// The pack's config or layout is not what the model expects.
    #[error("{0}")]
    Config(String),
    /// The pack has no tensor of this name.
    #[error("missing tensor {0}")]
    MissingTensor(String),
    /// A request or pack this phase of the port does not serve yet.
    #[error("not supported yet: {0}")]
    Unsupported(String),
}

impl From<mtplx_mlx::mlx_rs::ops::indexing::IndexUpdateError> for Error {
    fn from(value: mtplx_mlx::mlx_rs::ops::indexing::IndexUpdateError) -> Self {
        use mtplx_mlx::mlx_rs::ops::indexing::IndexUpdateError;
        match value {
            IndexUpdateError::Exception(source) => Self::Mlx(source),
            IndexUpdateError::ZeroStride { axis } => {
                Self::Config(format!("a zero-stride slice update on axis {axis}"))
            }
        }
    }
}

impl From<mtplx_mlx::mlx_rs::ops::QuantizationError> for Error {
    fn from(value: mtplx_mlx::mlx_rs::ops::QuantizationError) -> Self {
        Self::Helper(mtplx_mlx::Error::Quantization(value))
    }
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
