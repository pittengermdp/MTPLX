//! The QSA indexer's prepared queries in one Metal launch: `RMSNorm`, partial
//! `RoPE`, and the element-type rounding stored as float32 for the score
//! product. Its pooled keys run the block mean, `RMSNorm` and partial `RoPE` in
//! one launch as well.
//!
//! Ported from `mtplx/kernels/qsa_indexer_prepare.py`'s
//! `_prepare_queries_kernel` (the `qsa_idx_f32` launch cut) and
//! `_pool_keys_kernel`. The sources keep the stock `mx.cos`/`mx.sin` and RMS
//! arithmetic, including separate fp32 products so Metal does not contract
//! them into FMAs.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

const QUERIES_SOURCE: &str = include_str!("qsa_prepare/queries.metal");
const POOL_SOURCE: &str = include_str!("qsa_prepare/pool.metal");

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Geometry {
    heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    eps: u32,
}

thread_local! {
    static KERNELS: RefCell<HashMap<Geometry, MetalKernel>> = RefCell::new(HashMap::new());
    static POOL_KERNELS: RefCell<HashMap<PoolGeometry, MetalKernel>> = RefCell::new(HashMap::new());
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PoolGeometry {
    head_dim: i32,
    rotary_dim: i32,
    ratio: i32,
    eps: u32,
}

fn build(g: Geometry) -> Result<MetalKernel> {
    let eps = f32::from_bits(g.eps);
    let header = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         constant constexpr uint HEADS = {}u;\n\
         constant constexpr uint HEAD_DIM = {}u;\n\
         constant constexpr uint ROTARY_DIM = {}u;\n\
         constant constexpr uint HALF_ROTARY = {}u;\n\
         constant constexpr float RMS_EPS = {eps:?}f;\n\
         constant constexpr float ROPE_ATTENTION_SCALE = 1.0f;\n",
        g.heads,
        g.head_dim,
        g.rotary_dim,
        g.rotary_dim / 2,
    );
    Ok(MetalKernel::new(
        &format!(
            "mtplx_qsa_prepare_q_h{}_d{}_r{}_e{:08x}",
            g.heads, g.head_dim, g.rotary_dim, g.eps
        ),
        &["raw_q", "norm_weight", "inv_freq", "pos_start"],
        &["prepared_q"],
        QUERIES_SOURCE,
        MetalKernelOptions {
            header,
            ensure_row_contiguous: false,
            atomic_outputs: false,
        },
    )?)
}

fn build_pool(g: PoolGeometry) -> Result<MetalKernel> {
    let eps = f32::from_bits(g.eps);
    let header = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         constant constexpr uint HEAD_DIM = {}u;\n\
         constant constexpr uint ROTARY_DIM = {}u;\n\
         constant constexpr uint HALF_ROTARY = {}u;\n\
         constant constexpr uint RATIO = {}u;\n\
         constant constexpr float RMS_EPS = {eps:?}f;\n\
         constant constexpr float ROPE_ATTENTION_SCALE = 1.0f;\n",
        g.head_dim,
        g.rotary_dim,
        g.rotary_dim / 2,
        g.ratio,
    );
    Ok(MetalKernel::new(
        &format!(
            "mtplx_qsa_prepare_pool_d{}_r{}_c{}_e{:08x}",
            g.head_dim, g.rotary_dim, g.ratio, g.eps
        ),
        &["raw_keys", "norm_weight", "inv_freq", "block_start"],
        &["pooled"],
        POOL_SOURCE,
        MetalKernelOptions {
            header,
            ensure_row_contiguous: false,
            atomic_outputs: false,
        },
    )?)
}

/// The prepared queries `[1, rows, heads, head_dim]` as float32, each the
/// float32 of the element-type value the stock `rms_norm` and partial `RoPE`
/// store, or `None` for a geometry the kernel does not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn queries(
    q: &Array,
    norm_weight: &Array,
    inv_freq: &Array,
    pos_start: i32,
    eps: f32,
) -> Result<Option<Array>> {
    if q.ndim() != 4 || q.shape()[0] != 1 || q.dtype() != Dtype::Bfloat16 {
        return Ok(None);
    }
    let [_, rows, heads, head_dim] =
        <[i32; 4]>::try_from(q.shape()).map_err(|_| Error::Config("a four-axis query".into()))?;
    if rows <= 0
        || heads <= 0
        || head_dim <= 0
        || head_dim > 512
        || norm_weight.dtype() != Dtype::Bfloat16
        || norm_weight.shape() != [head_dim]
        || inv_freq.dtype() != Dtype::Float32
        || inv_freq.ndim() != 1
        || !eps.is_finite()
    {
        return Ok(None);
    }
    let pairs = inv_freq.shape()[0];
    let rotary_dim = pairs * 2;
    if pairs <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Ok(None);
    }
    let geometry = Geometry {
        heads,
        head_dim,
        rotary_dim,
        eps: eps.to_bits(),
    };
    let start = Array::from_slice(&[pos_start], &[1]);
    let outputs = [MetalKernelOutput {
        shape: vec![1, rows, heads, head_dim],
        dtype: Dtype::Float32,
    }];
    KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let kernel = match map.entry(geometry) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build(geometry)?),
        };
        // SAFETY: the kernel reads the query rows, their norm weights and
        // rotary frequencies, and writes the element-type value as float32 at
        // every `[row, head, dim]` of its output.
        let mut out = unsafe {
            kernel.apply(
                &[q, norm_weight, inv_freq, &start],
                &outputs,
                (rows.min(65_535) * 32, heads.min(65_535), 1),
                (32, 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![("T".to_owned(), TemplateArg::Dtype(q.dtype()))],
                    ..Default::default()
                },
            )?
        };
        Ok(Some(out.pop().ok_or_else(|| {
            Error::Config("the QSA query-preparation launch returned nothing".into())
        })?))
    })
}

/// The pooled blocks `[1, blocks, head_dim]` of `raw_keys`
/// (`[1, blocks * ratio, head_dim]`), rotated at each block's first row:
/// the float32 block mean cast to the key dtype, `RMSNorm` and partial `RoPE`,
/// or `None` for a geometry the kernel does not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn pool(
    raw_keys: &Array,
    norm_weight: &Array,
    inv_freq: &Array,
    block_start: i32,
    ratio: i32,
    eps: f32,
) -> Result<Option<Array>> {
    if raw_keys.ndim() != 3 || raw_keys.shape()[0] != 1 || raw_keys.dtype() != Dtype::Bfloat16 {
        return Ok(None);
    }
    let [_, tokens, head_dim] = <[i32; 3]>::try_from(raw_keys.shape())
        .map_err(|_| Error::Config("a three-axis key".into()))?;
    if ratio <= 0
        || tokens <= 0
        || tokens % ratio != 0
        || head_dim <= 0
        || head_dim > 512
        || norm_weight.dtype() != Dtype::Bfloat16
        || norm_weight.shape() != [head_dim]
        || inv_freq.dtype() != Dtype::Float32
        || inv_freq.ndim() != 1
        || !eps.is_finite()
    {
        return Ok(None);
    }
    let pairs = inv_freq.shape()[0];
    let rotary_dim = pairs * 2;
    if pairs <= 0 || rotary_dim > head_dim || rotary_dim % 2 != 0 {
        return Ok(None);
    }
    let geometry = PoolGeometry {
        head_dim,
        rotary_dim,
        ratio,
        eps: eps.to_bits(),
    };
    let blocks = tokens / ratio;
    let start = Array::from_slice(&[block_start], &[1]);
    let outputs = [MetalKernelOutput {
        shape: vec![1, blocks, head_dim],
        dtype: raw_keys.dtype(),
    }];
    POOL_KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let kernel = match map.entry(geometry) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build_pool(geometry)?),
        };
        // SAFETY: the kernel reads the completed raw key rows, their norm
        // weights and rotary frequencies, and writes every output block.
        let mut out = unsafe {
            kernel.apply(
                &[raw_keys, norm_weight, inv_freq, &start],
                &outputs,
                (blocks.min(65_535) * 32, 1, 1),
                (32, 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![("T".to_owned(), TemplateArg::Dtype(raw_keys.dtype()))],
                    ..Default::default()
                },
            )?
        };
        Ok(Some(out.pop().ok_or_else(|| {
            Error::Config("the QSA pool-key launch returned nothing".into())
        })?))
    })
}
