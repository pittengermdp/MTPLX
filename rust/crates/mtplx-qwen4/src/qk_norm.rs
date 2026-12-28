//! Production's fused QK RMSNorm and partial RoPE:
//! `qsa_dense_verify_fused.fused_qk_norm_mrope`.
//!
//! The kernel reproduces MLX's RMSNorm reduction tree and partial RoPE in one
//! launch, writing q and k in head-major layout directly. It serves the text
//! verify rows (1 to 16) in bfloat16; larger forwards, vision rows, the replay
//! lane and unsupported geometries keep the stock `rms_norm` plus
//! `apply_partial_rope` path.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

const SOURCE: &str = include_str!("qk_norm.metal");
/// The widest forward the fused verify kernel serves.
const MAX_ROWS: i32 = 16;
/// The fused kernel's switch, for A/B measurement. On unless it says off.
const SWITCH: &str = "MTPLX_RS_QK_NORM";
static SWITCHED: OnceLock<bool> = OnceLock::new();

fn enabled() -> bool {
    *SWITCHED
        .get_or_init(|| crate::recurrence::switch_on(std::env::var(SWITCH).ok().as_deref(), true))
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Geometry {
    rows: i32,
    heads: i32,
    kv_heads: i32,
    dim: i32,
    rotary: i32,
    eps: u32,
}

thread_local! {
    static KERNELS: RefCell<HashMap<Geometry, MetalKernel>> = RefCell::new(HashMap::new());
}

fn header(g: Geometry) -> String {
    let eps = f32::from_bits(g.eps);
    format!(
        "\n#include <metal_stdlib>\nusing namespace metal;\n\
         constant constexpr float MTPLX_LOG2E = 1.4426950408889634f;\n\
         constant constexpr uint ROWS = {}u;\n\
         constant constexpr uint HQ = {}u;\n\
         constant constexpr uint HK = {}u;\n\
         constant constexpr uint HEAD_DIM = {}u;\n\
         constant constexpr uint ROTARY_DIM = {}u;\n\
         constant constexpr uint HALF_ROTARY = {}u;\n\
         constant constexpr float RMS_EPS = {eps:?}f;\n\
         constant constexpr float ROPE_ATTENTION_SCALE = 1.0f;\n\
         constant constexpr bool HEAD_MAJOR = true;\n\
         constant constexpr bool USE_MROPE = false;\n\
         constant constexpr bool PER_BATCH_POS = false;\n\
         constant constexpr bool MROPE_3D = false;\n",
        g.rows,
        g.heads,
        g.kv_heads,
        g.dim,
        g.rotary,
        g.rotary / 2
    )
}

fn build(g: Geometry) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!(
            "mtplx_qsa_qk_norm_text_hm_r{}_hq{}_hk{}_d{}_rot{}_s1_bf16",
            g.rows, g.heads, g.kv_heads, g.dim, g.rotary
        ),
        &["q", "k", "q_nw", "k_nw", "inv_freq", "pos_start"],
        &["q_out", "k_out"],
        SOURCE,
        MetalKernelOptions {
            header: header(g),
            ensure_row_contiguous: false,
            atomic_outputs: false,
        },
    )?)
}

/// The fused QK norm and rotation of `q` (`[1, rows, heads, dim]`) and `k`
/// (`[1, rows, kv_heads, dim]`) at the positions `start..start + rows`,
/// head-major (`[1, heads, rows, dim]`, `[1, kv_heads, rows, dim]`).
///
/// `None` for a geometry or dtype the production kernel does not serve, so
/// the caller keeps its stock path.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn rotate(
    q: &Array,
    k: &Array,
    q_norm: &Array,
    k_norm: &Array,
    inv_freq: &Array,
    start: i32,
    eps: f64,
) -> Result<Option<(Array, Array)>> {
    let position = Array::from_slice(&[start], &[1]);
    rotate_at(q, k, q_norm, k_norm, inv_freq, &position, eps)
}

/// [`rotate`] with the first position as a dynamic input array, so a replay's
/// launches stay fixed while the position moves.
///
/// # Errors
///
/// As [`rotate`].
pub(crate) fn rotate_at(
    q: &Array,
    k: &Array,
    q_norm: &Array,
    k_norm: &Array,
    inv_freq: &Array,
    position: &Array,
    eps: f64,
) -> Result<Option<(Array, Array)>> {
    if !enabled() {
        return Ok(None);
    }
    if position.shape() != [1] || position.dtype() != Dtype::Int32 {
        return Ok(None);
    }
    if q.ndim() != 4 || k.ndim() != 4 {
        return Ok(None);
    }
    let [batch, rows, heads, dim] = <[i32; 4]>::try_from(q.shape())
        .map_err(|_| Error::Config("a four-axis query array".into()))?;
    let [key_batch, key_rows, kv_heads, key_dim] = <[i32; 4]>::try_from(k.shape())
        .map_err(|_| Error::Config("a four-axis key array".into()))?;
    if batch != 1
        || key_batch != 1
        || rows != key_rows
        || dim != key_dim
        || !(1..=MAX_ROWS).contains(&rows)
        || heads <= 0
        || kv_heads <= 0
        || heads + kv_heads > 65_535
        || !(128..=256).contains(&dim)
        || q.dtype() != Dtype::Bfloat16
        || k.dtype() != q.dtype()
        || q_norm.dtype() != q.dtype()
        || k_norm.dtype() != q.dtype()
        || q_norm.shape() != [dim]
        || k_norm.shape() != [dim]
        || inv_freq.dtype() != Dtype::Float32
        || inv_freq.ndim() != 1
    {
        return Ok(None);
    }
    let Some(pairs) = inv_freq.shape().first().copied() else {
        return Ok(None);
    };
    let rotary = pairs * 2;
    let eps = mtplx_mlx::narrow(eps);
    if !(dim == 128 || dim == 256) || rotary <= 0 || rotary > dim || !eps.is_finite() || eps <= 0.0
    {
        return Ok(None);
    }
    let g = Geometry {
        rows,
        heads,
        kv_heads,
        dim,
        rotary,
        eps: eps.to_bits(),
    };
    let outputs = [
        MetalKernelOutput {
            shape: vec![1, heads, rows, dim],
            dtype: q.dtype(),
        },
        MetalKernelOutput {
            shape: vec![1, kv_heads, rows, dim],
            dtype: q.dtype(),
        },
    ];
    KERNELS.with(|cell| -> Result<Option<(Array, Array)>> {
        let mut map = cell.borrow_mut();
        let kernel = match map.entry(g) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build(g)?),
        };
        // SAFETY: production's launch of the same source: every threadgroup
        // reads one head's rows of `q` or `k` and the matching norm weight,
        // and writes the head-major output once.
        let mut out = unsafe {
            kernel.apply(
                &[q, k, q_norm, k_norm, inv_freq, position],
                &outputs,
                ((heads + kv_heads) * 32, rows, 1),
                (32, 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![("T".to_owned(), TemplateArg::Dtype(q.dtype()))],
                    ..Default::default()
                },
            )?
        };
        let k = out.pop().ok_or_else(|| {
            Error::Config("the fused QK norm launch returned no key output".into())
        })?;
        let q = out.pop().ok_or_else(|| {
            Error::Config("the fused QK norm launch returned no query output".into())
        })?;
        Ok(Some((q, k)))
    })
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::fast::rms_norm;
    use mtplx_mlx::mlx_rs::random;

    use super::*;
    use crate::attention::{Rope, apply_partial_rope};

    /// The fused kernel gives the stock `rms_norm` plus partial rotation bits
    /// in head-major layout at every verify width and position.
    #[test]
    fn fused_matches_the_stock_chain() -> Result<()> {
        let dim = 256;
        let eps = 1e-6;
        let rope = Rope::new(10_000.0, "default", 64)?;
        for rows in [1, 2, 4, 8, 16] {
            let key = random::key(41 + u64::from(rows as u32))?;
            let q = random::normal::<f32>(&[1, rows, 16, dim], None, None, &key)?
                .as_dtype(Dtype::Bfloat16)?;
            let key = random::key(97 + u64::from(rows as u32))?;
            let k = random::normal::<f32>(&[1, rows, 2, dim], None, None, &key)?
                .as_dtype(Dtype::Bfloat16)?;
            let key = random::key(131 + u64::from(rows as u32))?;
            let q_norm =
                random::normal::<f32>(&[dim], None, None, &key)?.as_dtype(Dtype::Bfloat16)?;
            let key = random::key(173 + u64::from(rows as u32))?;
            let k_norm =
                random::normal::<f32>(&[dim], None, None, &key)?.as_dtype(Dtype::Bfloat16)?;
            for start in [0, 4096, 8192, 32_768] {
                let (cos, sin) = rope.cos_sin(start, rows)?;
                let q_normed = rms_norm(&q, Some(&q_norm), mtplx_mlx::narrow(eps))?;
                let k_normed = rms_norm(&k, Some(&k_norm), mtplx_mlx::narrow(eps))?;
                let want_q =
                    apply_partial_rope(&q_normed, &cos.expand_dims(1)?, &sin.expand_dims(1)?)?
                        .transpose_axes(&[0, 2, 1, 3])?;
                let want_k =
                    apply_partial_rope(&k_normed, &cos.expand_dims(1)?, &sin.expand_dims(1)?)?
                        .transpose_axes(&[0, 2, 1, 3])?;
                let (got_q, got_k) = rotate(&q, &k, &q_norm, &k_norm, rope.inv_freq(), start, eps)?
                    .ok_or_else(|| Error::Config("the fused QK norm declined".into()))?;
                want_q.eval()?;
                want_k.eval()?;
                got_q.eval()?;
                got_k.eval()?;
                assert!(
                    want_q.eq_exact(&got_q)? && want_k.eq_exact(&got_k)?,
                    "rows {rows}, start {start}"
                );
            }
        }
        Ok(())
    }
}
