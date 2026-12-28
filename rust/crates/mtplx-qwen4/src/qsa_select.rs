//! The QSA indexer's verify block scores and rows-gather token lists in one
//! Metal launch each.
//!
//! Ported from `mtplx/kernels/qsa_verify_select.py`'s `_SCORES_SOURCE` and
//! `_TOKENS_SOURCE`: the score reduction replaces the eager elementwise chain
//! after the score product, and the token lists replace the scatter, repeat
//! and concatenation around the argpartition output.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput,
};
use mtplx_mlx::mlx_rs::ops::{argsort_axis, broadcast_to, concatenate};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

const SCORES_SOURCE: &str = include_str!("qsa_select/scores.metal");
const TOKENS_SOURCE: &str = include_str!("qsa_select/tokens.metal");
const MASK_SOURCE: &str = include_str!("qsa_select/mask.metal");
const RADIX_SOURCE: &str = include_str!("qsa_select/radix_topk.metal");
const MASK_CHUNKED_SOURCE: &str = include_str!("qsa_select/mask_chunked.metal");
const LAST_K_COMMON: &str = include_str!("qsa_select/last_k_common.metal");
const LAST_K_KEYS: &str = include_str!("qsa_select/last_k_keys.metal");
const LAST_K_RANK: &str = include_str!("qsa_select/last_k_rank.metal");
const RADIX_COMMON: &str = r#"#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline uint qvs_f32_order_key(float v) {
    if (metal::isnan(v)) {
        return 0xFFFFFFFFu;
    }
    const uint bits = (v == 0.0f) ? 0u : as_type<uint>(v);
    return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}
"#;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Geometry {
    ratio: i32,
    /// The top-index dtype of a token-list launch: int32 and uint32 need
    /// separate compiled kernels even though the kernel name is the same.
    unsigned: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MaskGeometry {
    ratio: i32,
    topk: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RadixGeometry {
    topk: i32,
    tg: i32,
    per: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LastKGeometry {
    /// The number of 2,048-value blocks a row has after padding. Production's
    /// last_k sorts each of these blocks on its own.
    blocks: i32,
    topk: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MaskChunkGeometry {
    ratio: i32,
    topk: i32,
}

thread_local! {
    static SCORE_KERNELS: RefCell<HashMap<Geometry, MetalKernel>> =
        RefCell::new(HashMap::new());
    static TOKEN_KERNELS: RefCell<HashMap<Geometry, MetalKernel>> =
        RefCell::new(HashMap::new());
    static MASK_KERNELS: RefCell<HashMap<MaskGeometry, MetalKernel>> =
        RefCell::new(HashMap::new());
    static RADIX_KERNELS: RefCell<HashMap<RadixGeometry, MetalKernel>> =
        RefCell::new(HashMap::new());
    static LAST_K_KERNELS: RefCell<HashMap<LastKGeometry, (MetalKernel, MetalKernel)>> =
        RefCell::new(HashMap::new());
    static MASK_CHUNK_KERNELS: RefCell<HashMap<MaskChunkGeometry, MetalKernel>> =
        RefCell::new(HashMap::new());
}

fn header(g: Geometry) -> String {
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         constant constexpr uint RATIO = {}u;\n",
        g.ratio
    )
}

fn build(g: Geometry, tokens: bool) -> Result<MetalKernel> {
    let (name, inputs, outputs, source): (String, &[&str], &[&str], &str) = if tokens {
        (
            format!("mtplx_qsa_verify_tokens_r{}", g.ratio),
            &["top", "pos_start"],
            &["token_idx", "token_ok"],
            TOKENS_SOURCE,
        )
    } else {
        (
            format!("mtplx_qsa_verify_scores_r{}", g.ratio),
            &["raw", "pos_start", "divisor"],
            &["scores"],
            SCORES_SOURCE,
        )
    };
    Ok(MetalKernel::new(
        &name,
        inputs,
        outputs,
        source,
        MetalKernelOptions {
            header: header(g),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

/// The indexer's relu-summed block scores `[rows, blocks]` from the score
/// product `raw` (`[1, rows, heads, blocks]`), with each row's position
/// `start..`, its visible blocks, and the same tie-break as the eager chain.
/// `None` for a geometry the kernel does not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn scores(
    raw: &Array,
    start: i32,
    divisor: &Array,
    ratio: i32,
) -> Result<Option<Array>> {
    if raw.ndim() != 4 || raw.shape()[0] != 1 || raw.dtype() != Dtype::Float32 {
        return Ok(None);
    }
    let [_, rows, heads, blocks] = <[i32; 4]>::try_from(raw.shape())
        .map_err(|_| Error::Config("a four-axis score product".into()))?;
    if rows <= 0
        || heads <= 0
        || blocks <= 0
        || ratio <= 0
        || divisor.ndim() > 1
        || divisor.shape().iter().product::<i32>() != 1
        || divisor.dtype() != Dtype::Float32
    {
        return Ok(None);
    }
    let divisor = if divisor.ndim() == 0 {
        divisor.reshape(&[1])?
    } else {
        divisor.clone()
    };
    let pos = Array::from_slice(&[start], &[1]);
    let outputs = [MetalKernelOutput {
        shape: vec![rows, blocks],
        dtype: Dtype::Float32,
    }];
    let grid_x = if blocks < 256 {
        blocks
    } else {
        ((blocks + 255) / 256) * 256
    };
    SCORE_KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let kernel = match map.entry(Geometry {
            ratio,
            unsigned: false,
        }) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build(
                Geometry {
                    ratio,
                    unsigned: false,
                },
                false,
            )?),
        };
        // SAFETY: the kernel reads the score product, the row start and the
        // divisor, and writes every `[row, block]` score.
        let mut out = unsafe {
            kernel.apply(
                &[raw, &pos, &divisor],
                &outputs,
                (grid_x, rows, 1),
                (256.min(blocks.max(1)), 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        Ok(Some(out.pop().ok_or_else(|| {
            Error::Config("the QSA block-score launch returned nothing".into())
        })?))
    })
}

/// Each row's rows-gather token ids and validity from the chosen block ids
/// `top` (`[rows, k]`, int32 or uint32, as MLX's argpartition returns them):
/// the `ratio` tokens of every top block, then the row's open tail.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn tokens(top: &Array, start: i32, ratio: i32) -> Result<Option<(Array, Array)>> {
    if top.ndim() != 2 || !matches!(top.dtype(), Dtype::Int32 | Dtype::Uint32) {
        return Ok(None);
    }
    let [rows, k] = <[i32; 2]>::try_from(top.shape())
        .map_err(|_| Error::Config("a two-axis top set".into()))?;
    if rows <= 0 || k <= 0 || ratio <= 0 {
        return Ok(None);
    }
    let pos = Array::from_slice(&[start], &[1]);
    let width = k * ratio + ratio;
    let outputs = [
        MetalKernelOutput {
            shape: vec![rows, width],
            dtype: Dtype::Int32,
        },
        MetalKernelOutput {
            shape: vec![rows, width],
            dtype: Dtype::Bool,
        },
    ];
    let grid_x = if width < 256 {
        width
    } else {
        ((width + 255) / 256) * 256
    };
    TOKEN_KERNELS.with(|cell| -> Result<Option<(Array, Array)>> {
        let mut map = cell.borrow_mut();
        let kernel = match map.entry(Geometry {
            ratio,
            unsigned: top.dtype() == Dtype::Uint32,
        }) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build(
                Geometry {
                    ratio,
                    unsigned: top.dtype() == Dtype::Uint32,
                },
                true,
            )?),
        };
        // SAFETY: the kernel reads the row-major top ids and the start, and
        // writes every token and validity slot.
        let mut out = unsafe {
            kernel.apply(
                &[top, &pos],
                &outputs,
                (grid_x, rows, 1),
                (256.min(width.max(1)), 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        let ok = out.pop().ok_or_else(|| {
            Error::Config("the QSA token-list launch returned no validity".into())
        })?;
        let idx = out
            .pop()
            .ok_or_else(|| Error::Config("the QSA token-list launch returned no ids".into()))?;
        Ok(Some((idx, ok)))
    })
}

fn mask_header(g: MaskGeometry) -> String {
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         #define HEADS 1u\n\
         #define RATIO {}\n\
         #define TOPK {}u\n\
         #define MASK_WORDS 2048\n\
         #define TIE 1e-12f\n\
         #define QSA_DIVIDE 0\n\
         #define QSA_FMA_TIE 0\n",
        g.ratio, g.topk
    )
}

fn build_mask(g: MaskGeometry) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!("mtplx_qsa_verify_mask_r{}_k{}", g.ratio, g.topk),
        &["part", "pos"],
        &["mask"],
        MASK_SOURCE,
        MetalKernelOptions {
            header: mask_header(g),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

/// The selection mask `[1, 1, rows, blocks * ratio]` from production 3.0.0's
/// fused mask kernel: `part` is the full argpartition output `[rows, blocks]`
/// (uint32), and `start` is the first row's position. A selected block's
/// tokens and the open tail up to each row's position are true. `None` for a
/// geometry the kernel does not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn mask(part: &Array, start: i32, ratio: i32, topk: i32) -> Result<Option<Array>> {
    if part.ndim() != 2 || part.dtype() != Dtype::Uint32 || start < 0 {
        return Ok(None);
    }
    let [rows, blocks] = <[i32; 2]>::try_from(part.shape())
        .map_err(|_| Error::Config("a two-axis argpartition".into()))?;
    if rows <= 0 || blocks <= 0 || blocks > 65_536 || ratio <= 0 || topk <= 0 {
        return Ok(None);
    }
    let pos = Array::from_slice(&[start], &[1]);
    let outputs = [MetalKernelOutput {
        shape: vec![1, 1, rows, blocks * ratio],
        dtype: Dtype::Bool,
    }];
    MASK_KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let g = MaskGeometry { ratio, topk };
        let kernel = match map.entry(g) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build_mask(g)?),
        };
        // SAFETY: the kernel reads the argpartition and the row start, and
        // writes every `[row, token]` mask bit.
        let mut out = unsafe {
            kernel.apply(
                &[part, &pos],
                &outputs,
                (256, rows, 1),
                (256, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        Ok(Some(out.pop().ok_or_else(|| {
            Error::Config("the QSA mask launch returned nothing".into())
        })?))
    })
}

fn radix_header(g: RadixGeometry) -> String {
    format!(
        "{}#define TOPK {}u\n#define TG_SIZE {}u\n#define NUM_SG {}u\n#define PER {}u\n",
        RADIX_COMMON,
        g.topk,
        g.tg,
        g.tg / 32,
        g.per
    )
}

fn build_radix(g: RadixGeometry) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!(
            "mtplx_qsa_verify_radix_topk_k{}_tg{}_p{}",
            g.topk, g.tg, g.per
        ),
        &["masked"],
        &["out_idx"],
        RADIX_SOURCE,
        MetalKernelOptions {
            header: radix_header(g),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

/// The `k` best block indices of each row of `masked` (`[rows, blocks]`, f32)
/// by production 3.0.0's single-launch 4-pass MSB radix top-k. The result is
/// `[rows, k]` uint32 in score order (the mask path only needs the set).
/// `None` for a geometry the kernel does not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn radix_topk(masked: &Array, topk: i32) -> Result<Option<Array>> {
    if masked.ndim() != 2 || masked.dtype() != Dtype::Float32 || topk <= 0 || topk > 512 {
        return Ok(None);
    }
    let [rows, blocks] = <[i32; 2]>::try_from(masked.shape())
        .map_err(|_| Error::Config("a two-axis masked score sheet".into()))?;
    if rows <= 0 || rows > 16 || blocks <= 0 || blocks > 32_768 || blocks <= topk {
        return Ok(None);
    }
    let tg = if blocks > 16_384 && mtplx_mlx::tensor_units() {
        1024
    } else {
        512
    };
    let per = (blocks + tg - 1) / tg;
    if per > 64 {
        return Ok(None);
    }
    let outputs = [MetalKernelOutput {
        shape: vec![rows, topk],
        dtype: Dtype::Uint32,
    }];
    RADIX_KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let g = RadixGeometry { topk, tg, per };
        let kernel = match map.entry(g) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build_radix(g)?),
        };
        // SAFETY: the kernel reads every score and writes every `[row, slot]`
        // winner once.
        let mut out = unsafe {
            kernel.apply(
                &[masked],
                &outputs,
                (tg, rows, 1),
                (tg, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        Ok(Some(out.pop().ok_or_else(|| {
            Error::Config("the QSA radix top-k launch returned nothing".into())
        })?))
    })
}

fn last_k_header(g: LastKGeometry) -> String {
    let n = (g.topk - 1).max(0);
    let bit_length = 32 - n.leading_zeros() as i32;
    let steps = (bit_length + 1).max(1);
    let pivot = (g.topk + g.blocks - 1) / g.blocks;
    let near = g.topk.min(2 * pivot).max(1);
    format!(
        "{LAST_K_COMMON}\n\
         constant constexpr uint BLOCKS = {}u;\n\
         constant constexpr uint BLOCK = 2048u;\n\
         constant constexpr uint TOP = {}u;\n\
         constant constexpr uint SEARCH_STEPS = {}u;\n\
         constant constexpr uint PIVOT = {}u;\n\
         constant constexpr uint NEAR = {}u;\n",
        g.blocks, g.topk, steps, pivot, near
    )
}

fn build_last_k(g: LastKGeometry) -> Result<(MetalKernel, MetalKernel)> {
    let header = last_k_header(g);
    let keys = MetalKernel::new(
        &format!("mtplx_qsa_block_keys_b{}_k{}", g.blocks, g.topk),
        &["scores", "local"],
        &["keys"],
        LAST_K_KEYS,
        MetalKernelOptions {
            header: header.clone(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?;
    let rank = MetalKernel::new(
        &format!("mtplx_qsa_block_topk_b{}_k{}", g.blocks, g.topk),
        &["keys", "local"],
        &["part"],
        LAST_K_RANK,
        MetalKernelOptions {
            header,
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?;
    Ok((keys, rank))
}

/// Production's order-preserving order of the last `topk` columns of
/// `argpartition(masked, kth=width - topk)`: the library's block sort, then
/// the keys and rank launches. `masked` is `[rows, blocks]` float32; the
/// bank's actual block count need not be a multiple of 2,048, so it is
/// padded with `-inf` to the next multiple (at least two blocks). The result
/// is `[rows, topk]` uint32 in the library sort's order. `None` for a
/// geometry the kernels do not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn last_k(masked: &Array, topk: i32) -> Result<Option<Array>> {
    if masked.ndim() != 2 || masked.dtype() != Dtype::Float32 || topk <= 0 || topk > 2048 {
        return Ok(None);
    }
    let [rows, blocks] = <[i32; 2]>::try_from(masked.shape())
        .map_err(|_| Error::Config("a two-axis masked score sheet".into()))?;
    if rows <= 0
        || rows > 16
        || blocks <= topk
        || blocks > 256 * 2048
        || (blocks + 2047) / 2048 > 256
    {
        return Ok(None);
    }
    let padded = ((blocks + 2047) / 2048).max(2) * 2048;
    let slots = padded / 2048;
    let pad = padded - blocks;
    let masked = if pad > 0 {
        let fill = broadcast_to(Array::from_f32(f32::NEG_INFINITY), &[rows, pad])?;
        concatenate(&[masked, &fill], 1)?
    } else {
        masked.clone()
    };
    let local = argsort_axis(&masked.reshape(&[rows * slots, 2048])?, -1)?;
    let g = LastKGeometry {
        blocks: slots,
        topk,
    };
    LAST_K_KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let (keys_kernel, rank_kernel) = match map.entry(g) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build_last_k(g)?),
        };
        let keys_shape = [MetalKernelOutput {
            shape: vec![rows * slots, topk],
            dtype: Dtype::Uint32,
        }];
        // SAFETY: every `(slot, j)` candidate is written once.
        let mut keys = unsafe {
            keys_kernel.apply(
                &[&masked, &local],
                &keys_shape,
                (topk, rows * slots, 1),
                (topk.min(256), 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        let keys = keys
            .pop()
            .ok_or_else(|| Error::Config("the QSA last-k keys launch returned nothing".into()))?;
        let part_shape = [MetalKernelOutput {
            shape: vec![rows, topk],
            dtype: Dtype::Uint32,
        }];
        // SAFETY: a candidate writes `part[row, TOP - 1 - rank]` only when its
        // rank is below TOP, so every output slot is written once.
        let mut part = unsafe {
            rank_kernel.apply(
                &[&keys, &local],
                &part_shape,
                (((topk + 255) / 256) * 256, rows * slots, 1),
                (256, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        Ok(Some(part.pop().ok_or_else(|| {
            Error::Config("the QSA last-k rank launch returned nothing".into())
        })?))
    })
}

fn mask_chunk_header(g: MaskChunkGeometry) -> String {
    let chunk_blocks = (1024 / g.ratio).max(32);
    let chunk_tokens = chunk_blocks * g.ratio;
    let chunk_words = (chunk_blocks + 31) / 32;
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         #define HEADS 1u\n\
         #define RATIO {}\n\
         #define TOPK {}u\n\
         #define MASK_WORDS 2048\n\
         #define TIE 1e-12f\n\
         #define QSA_DIVIDE 0\n\
         #define QSA_FMA_TIE 0\n\
         #define CHUNK {}u\n\
         #define CHUNK_BLOCKS {}u\n\
         #define CHUNK_WORDS {}u\n",
        g.ratio, g.topk, chunk_tokens, chunk_blocks, chunk_words
    )
}

fn build_mask_chunk(g: MaskChunkGeometry) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!("mtplx_qsa_verify_mask_chunked_r{}_k{}", g.ratio, g.topk),
        &["part", "pos", "meta"],
        &["mask"],
        MASK_CHUNKED_SOURCE,
        MetalKernelOptions {
            header: mask_chunk_header(g),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

/// Production 3.0.0's chunked selection mask `[1, 1, rows, total_blocks *
/// ratio]` from a compact `part` (`[rows, k]` uint32 of the chosen block ids;
/// the last `min(cols, topk)` columns are read), the first row's position
/// `start` and the bank's `total_blocks`. `None` for a geometry the kernel
/// does not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn mask_chunked(
    part: &Array,
    start: i32,
    ratio: i32,
    topk: i32,
    total_blocks: i32,
) -> Result<Option<Array>> {
    if part.ndim() != 2
        || part.dtype() != Dtype::Uint32
        || start < 0
        || ratio <= 0
        || topk <= 0
        || total_blocks <= 0
    {
        return Ok(None);
    }
    let [rows, cols] = <[i32; 2]>::try_from(part.shape())
        .map_err(|_| Error::Config("a two-axis compact top set".into()))?;
    if rows <= 0 || cols <= 0 || rows > 16 {
        return Ok(None);
    }
    let width = total_blocks.saturating_mul(ratio);
    if width <= 0 {
        return Ok(None);
    }
    let chunk_blocks = (1024 / ratio).max(32);
    let chunk_tokens = chunk_blocks * ratio;
    let n_chunks = (width + chunk_tokens - 1) / chunk_tokens;
    let grid_tgs_x = n_chunks.min(65_535);
    let pos = Array::from_slice(&[start], &[1]);
    let meta = Array::from_slice(&[total_blocks], &[1]).as_dtype(Dtype::Uint32)?;
    let outputs = [MetalKernelOutput {
        shape: vec![1, 1, rows, width],
        dtype: Dtype::Bool,
    }];
    MASK_CHUNK_KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let g = MaskChunkGeometry { ratio, topk };
        let kernel = match map.entry(g) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build_mask_chunk(g)?),
        };
        // SAFETY: the kernel reads the compact top set, the row start and the
        // total block count, and writes every `[row, token]` mask bit once.
        let mut out = unsafe {
            kernel.apply(
                &[part, &pos, &meta],
                &outputs,
                (grid_tgs_x * 256, rows, 1),
                (256, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        };
        Ok(Some(out.pop().ok_or_else(|| {
            Error::Config("the chunked QSA mask launch returned nothing".into())
        })?))
    })
}
