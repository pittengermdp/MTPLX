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
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

const SCORES_SOURCE: &str = include_str!("qsa_select/scores.metal");
const TOKENS_SOURCE: &str = include_str!("qsa_select/tokens.metal");
const MASK_SOURCE: &str = include_str!("qsa_select/mask.metal");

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

thread_local! {
    static SCORE_KERNELS: RefCell<HashMap<Geometry, MetalKernel>> =
        RefCell::new(HashMap::new());
    static TOKEN_KERNELS: RefCell<HashMap<Geometry, MetalKernel>> =
        RefCell::new(HashMap::new());
    static MASK_KERNELS: RefCell<HashMap<MaskGeometry, MetalKernel>> =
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
