//! Production's single-pass dense QSA verify:
//! `qsa_dense_verify_fused._dense_sdpa_single_pass_kernel`.
//!
//! The kernel fuses the dense causal SDPA, the head transpose, the exact
//! `sigmoid(gate)` multiply and the row-major store into one launch. It serves
//! the pack's bfloat16 geometry: sixteen query heads, two K/V heads, head width
//! 256, 1-16 rows and at most 1,024 live keys (the fixed dense bank bucket).
//! It is a class-C lane against the
//! port's stock causal-mask SDPA, like production's qproduct head and gather
//! attention, so it is off by default under the stock-parity bar
//! (`MTPLX_RS_QSA_DENSE_VERIFY=1` opts in). The stock path remains the fallback
//! for every other geometry and for contexts above the bank's live-key limit.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, FIXED_DENSE_KEYS, Result};

const SOURCE: &str = include_str!("qsa_dense_verify.metal");
const HEADER: &str = r#"
#include <metal_stdlib>
using namespace metal;
constant constexpr float MTPLX_LOG2E = 1.4426950408889634f;

template <typename T>
inline T mtplx_exact_sigmoid(T v) {
    const T one = static_cast<T>(1.0f);
    const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
    return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}
constant constexpr uint HQ = 16u;
constant constexpr uint HKV = 2u;
constant constexpr uint GQA = 8u;
constant constexpr uint ROWS = @ROWS@u;
constant constexpr uint HEAD_DIM = 256u;
constant constexpr uint ELEMS = 8u;
constant constexpr bool HAS_TABLE = false;
constant constexpr bool PER_BATCH_KV = false;
"#;

const HEADS: i32 = 16;
const KV_HEADS: i32 = 2;
const HEAD_DIM: i32 = 256;
const MAX_ROWS: i32 = 16;
const MAX_KEYS: i32 = FIXED_DENSE_KEYS;
const SWITCH: &str = "MTPLX_RS_QSA_DENSE_VERIFY";
static SWITCHED: OnceLock<bool> = OnceLock::new();

/// A thread's choice of the lane, in place of the switch.
#[cfg(test)]
pub(crate) struct Force {
    previous: Option<bool>,
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
impl Force {
    pub(crate) fn enter(on: bool) -> Self {
        Self {
            previous: FORCED.with(|cell| cell.replace(Some(on))),
        }
    }
}

#[cfg(test)]
impl Drop for Force {
    fn drop(&mut self) {
        FORCED.with(|cell| cell.set(self.previous));
    }
}

/// Whether the class-C dense verify lane is enabled, for production-matching
/// A/Bs. Off unless it is set to an on value.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(choice) = FORCED.with(|cell| cell.get()) {
        return choice;
    }
    *SWITCHED
        .get_or_init(|| crate::recurrence::switch_on(std::env::var(SWITCH).ok().as_deref(), false))
}

thread_local! {
    static KERNELS: RefCell<HashMap<i32, MetalKernel>> = RefCell::new(HashMap::new());
}

fn header(rows: i32) -> String {
    HEADER.replace("@ROWS@", &rows.to_string())
}

fn build(rows: i32) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!("mtplx_qsa_dense_verify_1p_hq16_hkv2_m{rows}_d256_reg_sk_bf16"),
        &["q", "k", "v", "gate", "kv_len", "scale_arr"],
        &["out"],
        SOURCE,
        MetalKernelOptions {
            header: header(rows),
            ensure_row_contiguous: false,
            atomic_outputs: false,
        },
    )?)
}

/// Production's fused dense causal attention over `kv_len` of the key/value
/// banks, with the exact sigmoid gate applied, in row-major
/// `[1, rows, 16 * 256]`. `q` is `[1, 16, rows, 256]`, `k` and `v` are
/// `[1, 2, capacity, 256]`, and `gate` is the raw `[1, rows, 16, 256]` gate.
/// `None` for a geometry, dtype or key length the single-pass kernel does
/// not serve.
///
/// # Errors
///
/// Fails when MLX rejects the kernel or its launch.
pub(crate) fn dense(
    q: &Array,
    k: &Array,
    v: &Array,
    gate: &Array,
    kv_len: i32,
    scale: f32,
) -> Result<Option<Array>> {
    if !(1..=MAX_KEYS).contains(&kv_len) {
        return Ok(None);
    }
    let length = Array::from_slice(&[kv_len], &[1]);
    dense_len(q, k, v, gate, &length, scale)
}

/// [`dense`] with the live key count as a dynamic input array, so a replay's
/// launch shapes stay fixed while the count moves.
///
/// # Errors
///
/// As [`dense`].
pub(crate) fn dense_len(
    q: &Array,
    k: &Array,
    v: &Array,
    gate: &Array,
    length: &Array,
    scale: f32,
) -> Result<Option<Array>> {
    if length.shape() != [1] || length.dtype() != Dtype::Int32 {
        return Ok(None);
    }
    if q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 || gate.ndim() != 4 {
        return Ok(None);
    }
    let [batch, heads, rows, dim] = <[i32; 4]>::try_from(q.shape())
        .map_err(|_| Error::Config("a four-axis dense verify query".into()))?;
    let [key_batch, kv_heads, capacity, key_dim] = <[i32; 4]>::try_from(k.shape())
        .map_err(|_| Error::Config("a four-axis dense verify key".into()))?;
    let [value_batch, value_heads, value_capacity, value_dim] = <[i32; 4]>::try_from(v.shape())
        .map_err(|_| Error::Config("a four-axis dense verify value".into()))?;
    let [gate_batch, gate_rows, gate_heads, gate_dim] = <[i32; 4]>::try_from(gate.shape())
        .map_err(|_| Error::Config("a four-axis dense verify gate".into()))?;
    if batch != 1
        || key_batch != 1
        || value_batch != 1
        || gate_batch != 1
        || heads != HEADS
        || kv_heads != KV_HEADS
        || value_heads != KV_HEADS
        || dim != HEAD_DIM
        || key_dim != dim
        || value_dim != dim
        || value_capacity != capacity
        || rows != gate_rows
        || gate_heads != HEADS
        || gate_dim != dim
        || !(1..=MAX_ROWS).contains(&rows)
        || capacity < rows
        || q.dtype() != Dtype::Bfloat16
        || k.dtype() != q.dtype()
        || v.dtype() != q.dtype()
        || gate.dtype() != q.dtype()
    {
        return Ok(None);
    }
    let scale = Array::from_slice(&[scale], &[1]);
    let outputs = [MetalKernelOutput {
        shape: vec![1, rows, HEADS * HEAD_DIM],
        dtype: q.dtype(),
    }];
    KERNELS.with(|cell| -> Result<Option<Array>> {
        let mut map = cell.borrow_mut();
        let kernel = match map.entry(rows) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build(rows)?),
        };
        // SAFETY: production's launch of the same source: each threadgroup
        // owns one query head and row, reads the dense causal range of `k`
        // and `v`, applies the exact sigmoid of its `gate` row, and writes
        // its `[b, m, hq * HEAD_DIM]` rows once.
        let mut out = unsafe {
            kernel.apply(
                &[q, k, v, gate, &length, &scale],
                &outputs,
                (HEADS * rows * 32, 1, 1),
                (32, 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![("T".to_owned(), TemplateArg::Dtype(q.dtype()))],
                    ..Default::default()
                },
            )?
        };
        Ok(Some(out.pop().ok_or_else(|| {
            Error::Config("the dense QSA verify launch returned nothing".into())
        })?))
    })
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::fast::{ScaledDotProductAttentionMask, scaled_dot_product_attention};
    use mtplx_mlx::mlx_rs::ops::{arange, le, sigmoid};
    use mtplx_mlx::mlx_rs::random;

    use super::*;

    /// The fused dense verify is a class-C lane: at four rows it differs from
    /// the port's stock causal-mask SDPA and sigmoid gate in a handful of last
    /// bits. The stock-parity path therefore keeps the stock kernel.
    #[test]
    fn fused_dense_is_class_c_against_the_stock_chain() -> Result<()> {
        let (dim, capacity, scale) = (HEAD_DIM, 256, 1.0_f32 / 16.0);
        for rows in [4] {
            let start = capacity - rows;
            let key = random::key(700 + rows as u64)?;
            let q = random::normal::<f32>(&[1, HEADS, rows, dim], None, None, &key)?
                .as_dtype(Dtype::Bfloat16)?;
            let key = random::key(800 + rows as u64)?;
            let k = random::normal::<f32>(&[1, KV_HEADS, capacity, dim], None, None, &key)?
                .as_dtype(Dtype::Bfloat16)?;
            let key = random::key(900 + rows as u64)?;
            let v = random::normal::<f32>(&[1, KV_HEADS, capacity, dim], None, None, &key)?
                .as_dtype(Dtype::Bfloat16)?;
            let key = random::key(1000 + rows as u64)?;
            let gate = random::normal::<f32>(&[1, rows, HEADS, dim], None, None, &key)?
                .as_dtype(Dtype::Bfloat16)?;
            let got = dense(&q, &k, &v, &gate, capacity, scale)?
                .ok_or_else(|| Error::Config("the dense verify declined".into()))?;
            let cut = dense_len(
                &q,
                &k,
                &v,
                &gate,
                &Array::from_slice(&[capacity], &[1]),
                scale,
            )?
            .ok_or_else(|| Error::Config("the dynamic-length dense verify declined".into()))?;
            let qpos = arange::<_, i32>(start, start + rows, 1)?.expand_dims(-1)?;
            let tpos = arange::<_, i32>(0, capacity, 1)?.expand_dims(0)?;
            let mask = le(&tpos, &qpos)?.expand_dims(0)?.expand_dims(0)?;
            let out = scaled_dot_product_attention(
                &q,
                &k,
                &v,
                scale,
                ScaledDotProductAttentionMask::Array(&mask),
                None,
            )?;
            let want = out
                .transpose_axes(&[0, 2, 1, 3])?
                .multiply(&sigmoid(&gate)?)?
                .reshape(&[1, rows, HEADS * dim])?;
            got.eval()?;
            cut.eval()?;
            want.eval()?;
            assert!(
                got.eq_exact(&cut)?,
                "rows {rows}: the dynamic length changed the dense verify"
            );
            let gf = got.as_dtype(Dtype::Float32)?;
            let wf = want.as_dtype(Dtype::Float32)?;
            gf.eval()?;
            wf.eval()?;
            let (gv, wv) = (gf.as_slice::<f32>(), wf.as_slice::<f32>());
            let mut max = 0.0f32;
            let mut differing = 0usize;
            for (a, b) in gv.iter().zip(wv) {
                if a.to_bits() != b.to_bits() {
                    differing += 1;
                    max = max.max((a - b).abs());
                }
            }
            assert!(
                !got.eq_exact(&want)?,
                "the dense verify unexpectedly matched the stock SDPA at rows {rows}"
            );
            assert!(max <= 1e-3, "rows {rows}: max abs {max}");
            assert!(differing > 0, "rows {rows}: no differing values");
        }
        Ok(())
    }
}
