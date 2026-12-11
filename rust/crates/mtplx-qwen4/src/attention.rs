//! Full attention layer: `qwen4_exp.Attention` on its stock dense path.
//!
//! The pack's QSA indexer selects key blocks only once a context passes its
//! budget (`T // 4 > 512`); below that the layer attends densely and the
//! indexer's selection is unused. Phase 1 serves that regime only and refuses
//! longer contexts ([`DENSE_CONTEXT_LIMIT`]).

use mtplx_mlx::mlx_rs::fast::{
    ScaledDotProductAttentionMask, rms_norm, scaled_dot_product_attention,
};
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{arange, concatenate, le, sigmoid, split_equal};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{QuantizedLinear, narrow, scalar_of};

use crate::gdn::inv_sqrt;
use crate::weights::Weights;
use crate::{Error, Result};

/// Longest context the dense path serves: the QSA indexer stays dense while
/// `T // 4 <= 512`.
pub const DENSE_CONTEXT_LIMIT: i32 = 2048;

/// Keys and values seen so far, `[B, kv_heads, T, head_dim]`.
#[derive(Default)]
pub struct KvCache {
    /// Keys.
    pub keys: Option<Array>,
    /// Values.
    pub values: Option<Array>,
    /// Tokens cached.
    pub offset: i32,
}

/// Rotary embedding frequencies of the rotated part of a head.
pub struct Rope {
    inv_freq: Array,
}

impl Rope {
    /// `_rope_inv_freq_and_scaling` for `rope_type == "default"`:
    /// `1.0 / base ** (arange(0, rotary_dim, 2, f32) / rotary_dim)`.
    ///
    /// # Errors
    ///
    /// Fails for a rotary type other than `default`, or when MLX fails.
    pub fn new(base: f64, rope_type: &str, rotary_dim: i32) -> Result<Self> {
        if rope_type != "default" {
            return Err(Error::Unsupported(format!(
                "rope_type {rope_type:?} (phase 1 serves the default RoPE)"
            )));
        }
        let positions = arange::<_, f32>(0, rotary_dim, 2)?;
        let dims = scalar_of(f64::from(rotary_dim), Dtype::Float32)?;
        let exponent = positions.divide(&dims)?;
        let frequencies = scalar_of(base, Dtype::Float32)?.power(&exponent)?;
        let inv_freq = scalar_of(1.0, Dtype::Float32)?.divide(&frequencies)?;
        Ok(Self { inv_freq })
    }

    /// `_rope_cos_sin(positions, inv_freq, 1.0)` for `start..start + rows`.
    fn cos_sin(&self, start: i32, rows: i32) -> Result<(Array, Array)> {
        let positions = arange::<_, i32>(start, start + rows, 1)?;
        let angles = positions
            .as_dtype(Dtype::Float32)?
            .expand_dims(-1)?
            .multiply(self.inv_freq.expand_dims(0)?)?;
        let emb = concatenate(&[&angles, &angles], -1)?;
        Ok((emb.cos()?, emb.sin()?))
    }
}

/// `_apply_partial_rope(x, cos, sin)` for `x` of `[B, S, heads, head_dim]`.
fn apply_partial_rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let rot = cos.shape()[1];
    let half = rot / 2;
    let x_rope = x.index((.., .., .., ..rot));
    let x_pass = x.index((.., .., .., rot..));
    let x1 = x_rope.index((.., .., .., ..half));
    let x2 = x_rope.index((.., .., .., half..));
    let rotated = concatenate(&[&x2.negative()?, &x1], -1)?;
    let cos = cos.expand_dims(1)?;
    let sin = sin.expand_dims(1)?;
    let turned = x_rope
        .as_dtype(Dtype::Float32)?
        .multiply(&cos)?
        .add(rotated.as_dtype(Dtype::Float32)?.multiply(&sin)?)?
        .as_dtype(x.dtype())?;
    Ok(concatenate(&[&turned, &x_pass], -1)?)
}

/// One full attention block.
pub struct Attention {
    q_proj: QuantizedLinear,
    k_proj: QuantizedLinear,
    v_proj: QuantizedLinear,
    o_proj: QuantizedLinear,
    q_norm: Array,
    k_norm: Array,
    eps: f64,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
}

impl Attention {
    /// Take the weights of the attention block at `module`
    /// (`model.layers.N.self_attn`). The QSA indexer's weights stay unread.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing.
    pub fn load(weights: &mut Weights, module: &str) -> Result<Self> {
        let text = weights.config().text.clone();
        Ok(Self {
            q_proj: weights.quantized(&format!("{module}.q_proj"))?,
            k_proj: weights.quantized(&format!("{module}.k_proj"))?,
            v_proj: weights.quantized(&format!("{module}.v_proj"))?,
            o_proj: weights.quantized(&format!("{module}.o_proj"))?,
            q_norm: weights.take(&format!("{module}.q_norm.weight"))?,
            k_norm: weights.take(&format!("{module}.k_norm.weight"))?,
            eps: text.rms_norm_eps,
            heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
        })
    }

    /// `Attention.__call__(x, cache)` on the dense stock path.
    ///
    /// # Errors
    ///
    /// Fails past [`DENSE_CONTEXT_LIMIT`], or when MLX rejects a shape.
    pub fn forward(&self, x: &Array, rope: &Rope, cache: &mut KvCache) -> Result<Array> {
        let (batch, rows) = (x.shape()[0], x.shape()[1]);
        let start = cache.offset;
        if start + rows > DENSE_CONTEXT_LIMIT {
            return Err(Error::Unsupported(format!(
                "a context of {} tokens: the dense attention path serves up to {DENSE_CONTEXT_LIMIT} \
                 (sparse QSA attention comes in a later phase)",
                start + rows
            )));
        }
        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[batch, rows, self.heads, -1])?;
        let halves = split_equal(&q, 2, -1)?;
        let (q, gate_heads) = (&halves[0], &halves[1]);
        let gate = gate_heads.reshape(&[batch, rows, -1])?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[batch, rows, self.kv_heads, -1])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[batch, rows, self.kv_heads, -1])?;
        let eps = narrow(self.eps);
        let q = rms_norm(q, Some(&self.q_norm), eps)?;
        let k = rms_norm(&k, Some(&self.k_norm), eps)?;
        let (cos, sin) = rope.cos_sin(start, rows)?;
        let q = apply_partial_rope(&q, &cos, &sin)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = apply_partial_rope(&k, &cos, &sin)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;

        let keys = match cache.keys.take() {
            Some(prev) => concatenate(&[&prev, &k], 2)?,
            None => k,
        };
        let values = match cache.values.take() {
            Some(prev) => concatenate(&[&prev, &v], 2)?,
            None => v,
        };
        cache.offset = start + rows;
        let total = keys.shape()[2];

        let scale = narrow(inv_sqrt(self.head_dim));
        let out = if rows > 1 {
            let qpos = arange::<_, i32>(start, start + rows, 1)?.expand_dims(-1)?;
            let tpos = arange::<_, i32>(0, total, 1)?.expand_dims(0)?;
            let mask = le(&tpos, &qpos)?.expand_dims(0)?.expand_dims(0)?;
            scaled_dot_product_attention(
                &q,
                &keys,
                &values,
                scale,
                ScaledDotProductAttentionMask::Array(&mask),
                None,
            )?
        } else {
            scaled_dot_product_attention(&q, &keys, &values, scale, None, None)?
        };
        cache.keys = Some(keys);
        cache.values = Some(values);
        let out = out
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch, rows, -1])?;
        let out = out.multiply(sigmoid(&gate)?)?;
        self.o_proj.forward(&out).map_err(Into::into)
    }
}
