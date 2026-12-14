//! Image input for the Qwen4-35B-A3B pack.
//!
//! The Python runtime's vision path (`mtplx/vision/`), written so that each
//! step gives the bytes Python gives: the decode (`processing.decode_image`),
//! Pillow's bicubic resample, `smart_resize` and `preprocess_images`, the
//! Qwen3-VL tower (`qwen3_vl_tower.py`), the M-RoPE position table
//! (`mrope.build_mrope_positions`) and the content-keyed bank ids of an image
//! prompt (`splice.vision_bank_key_ids` and its readers).

pub mod decode;
pub mod keys;
pub mod mrope;
pub mod preprocess;
pub mod resample;
pub mod tower;

use mtplx_mlx::mlx_rs::error::Exception;

/// Errors of the vision crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The request's image is unusable: too large, not an image, or a format
    /// the port does not decode. The server answers it with a 400.
    #[error("{0}")]
    Image(String),
    /// The pack's vision config or tower weights are not what the tower expects.
    #[error("{0}")]
    Config(String),
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: String,
        /// What went wrong.
        source: std::io::Error,
    },
    /// An MLX operation failed.
    #[error(transparent)]
    Mlx(#[from] Exception),
}

/// The crate's result.
pub type Result<T> = std::result::Result<T, Error>;

/// One image's patch grid, `(t, h, w)` in Python: frames, then patch rows and
/// patch columns before the 2 x 2 merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Deserialize, serde::Serialize)]
pub struct Grid {
    /// Frames: 1 for an image.
    pub t: u32,
    /// Patch rows.
    pub h: u32,
    /// Patch columns.
    pub w: u32,
}

impl Grid {
    /// The grid `(t, h, w)`.
    #[must_use]
    pub const fn new(t: u32, h: u32, w: u32) -> Self {
        Self { t, h, w }
    }

    /// Patches in the grid: `t * h * w`, the tower's input rows.
    #[must_use]
    pub fn patches(self) -> u64 {
        u64::from(self.t) * u64::from(self.h) * u64::from(self.w)
    }
}
