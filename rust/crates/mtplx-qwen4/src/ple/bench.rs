//! Entry points for the `ple` Criterion bench: the private hashing and gather
//! of [`super`], wrapped for a bench crate. Not an API.

use std::path::Path;

use half::bf16;
use mtplx_mlx::mlx_rs::Array;

use super::{NgramHash, NgramTable};
use crate::{Error, Result};

/// Rows per hashing head: the real table's 160M rows over 16 heads, rounded
/// to a prime.
const HEAD_ROWS: i64 = 10_000_223;

/// Qwen4's n-gram row hashing.
pub struct Hashing(NgramHash);

impl Hashing {
    /// The hashing shape of Qwen4's PLE blocks: 2- and 3-grams, 8 heads
    /// each, so 16 row ids a token.
    #[must_use]
    pub fn qwen4() -> Self {
        Self(NgramHash {
            multipliers: vec![0x9E37_79B9, 0x85EB_CA77, 0xC2B2_AE3D],
            vocab_sizes: vec![HEAD_ROWS; 16],
            offsets: (0..16).map(|head| head * HEAD_ROWS).collect(),
            ngram_size: 3,
            heads_per_ngram: 8,
            eos: 248_044,
        })
    }

    /// The 16 row ids of each of the last `rows` positions of `history`.
    #[must_use]
    pub fn row_ids(&self, history: &[i64], rows: usize) -> Vec<i64> {
        self.0.row_ids(history, rows)
    }
}

/// Write `dir/ngram-table.safetensors`: a 4-bit table of `rows` rows in the
/// real layout (`dim` 128, groups of 32), with synthetic values.
///
/// # Errors
///
/// Fails when the directory or the file cannot be written.
pub fn write_table(dir: &Path, rows: u32) -> Result<()> {
    let io = |source: std::io::Error| Error::Io {
        path: dir.display().to_string(),
        source,
    };
    let rows_usize = usize::try_from(rows).map_err(|_| Error::Config("rows".into()))?;
    let mut weight = Vec::with_capacity(rows_usize * 16 * 4);
    for word in 0..u64::from(rows) * 16 {
        let packed = u32::try_from(word.wrapping_mul(0x9E37_79B9) & u64::from(u32::MAX))
            .map_err(|_| Error::Config("weight word".into()))?;
        weight.extend_from_slice(&packed.to_le_bytes());
    }
    let group_bytes = |value: f32| {
        bf16::from_f32(value)
            .to_bits()
            .to_le_bytes()
            .repeat(rows_usize * 4)
    };
    let (scales, biases) = (group_bytes(0.5), group_bytes(-1.0));
    let (w, s, b) = (weight.len(), scales.len(), biases.len());
    let header = serde_json::json!({
        "__metadata__": {
            "dim": "128",
            "ngram_group_size": "32",
            "ngram_bits": "4",
            "rows": rows.to_string(),
        },
        "ngram.weight": {"dtype": "U32", "shape": [rows, 16], "data_offsets": [0, w]},
        "ngram.scales": {"dtype": "BF16", "shape": [rows, 4], "data_offsets": [w, w + s]},
        "ngram.biases": {"dtype": "BF16", "shape": [rows, 4], "data_offsets": [w + s, w + s + b]},
    })
    .to_string();
    let mut file = u64::try_from(header.len())
        .map_err(|_| Error::Config("header length".into()))?
        .to_le_bytes()
        .to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend(weight.into_iter().chain(scales).chain(biases));
    std::fs::create_dir_all(dir).map_err(io)?;
    std::fs::write(dir.join("ngram-table.safetensors"), file).map_err(io)
}

/// A memory-mapped n-gram table.
pub struct Gathering(NgramTable);

impl Gathering {
    /// Map `dir/ngram-table.safetensors`.
    ///
    /// # Errors
    ///
    /// Fails when the file is missing or its layout is not the 4-bit table.
    pub fn open(dir: &Path) -> Result<Self> {
        NgramTable::open(dir).map(Self)
    }

    /// Copy the rows `ids` out of the table and build their lazy dequantize,
    /// `[ids.len(), dim]`.
    ///
    /// # Errors
    ///
    /// Fails when an id is outside the table or MLX fails.
    pub fn gather(&self, ids: &[i64]) -> Result<Array> {
        self.0.gather(ids)
    }
}
