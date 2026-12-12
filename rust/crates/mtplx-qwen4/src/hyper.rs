//! Hyper-connections: the `GatedResidual` read and write of `qwen4_exp.py`.
//!
//! The residual is `hc_count` streams of `hidden_size`, stored flat as
//! `[.., hc_count * hidden_size]`. A layer reads one mixed `hidden_size` input
//! from them and writes its block output back into every stream with a
//! per-stream weight.

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::fast::rms_norm;
use mtplx_mlx::mlx_rs::ops::mean_axis;
use mtplx_mlx::{DenseLinear, scalar_like, silu};

use crate::Result;
use crate::weights::Weights;

/// `GroupedRMSNorm`: RMS norm over each `group` features, then a full-width weight.
#[derive(Debug, Clone)]
pub struct GroupedRmsNorm {
    /// `[groups * group]`, used as stored.
    pub weight: Array,
    /// Features per group.
    pub group: i32,
    /// Epsilon, as the Python float.
    pub eps: f64,
}

impl GroupedRmsNorm {
    /// `rms_norm(x.reshape(.., -1, group), None, eps).reshape(x.shape) * weight`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape().to_vec();
        let mut grouped = shape[..shape.len() - 1].to_vec();
        grouped.extend([-1, self.group]);
        let normed = rms_norm(x.reshape(&grouped)?, None, mtplx_mlx::narrow(self.eps))?;
        Ok(normed.reshape(&shape)?.multiply(&self.weight)?)
    }
}

/// One `GatedResidual`: the read of a layer, or (without `inject`) the final mixer.
pub struct GatedResidual {
    norm: GroupedRmsNorm,
    down: DenseLinear,
    up: DenseLinear,
    inject: Option<DenseLinear>,
    hc_count: i32,
    hc_scale: f64,
    hidden: i32,
}

/// What a read with a block-inject head returns.
pub struct Read {
    /// The mixed block input `[.., hidden]`.
    pub mixed: Array,
    /// The streams the read was taken from `[.., hc * hidden]`.
    pub streams: Array,
    /// Per-stream write weights `[.., hc]`.
    pub inject: Array,
}

impl GatedResidual {
    /// Take the weights of the `GatedResidual` at `module`.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing.
    pub fn load(weights: &mut Weights, module: &str, with_inject: bool) -> Result<Self> {
        let text = &weights.config().text;
        let (hc_count, hidden, eps) = (text.hc_count, text.hidden_size, text.rms_norm_eps);
        let hc_scale = i16::try_from(hc_count)
            .map(f64::from)
            .map_err(|_| crate::Error::Config(format!("hc_count {hc_count} out of range")))?;
        Ok(Self {
            norm: GroupedRmsNorm {
                weight: weights.take(&format!("{module}.hc_norm.weight"))?,
                group: hidden,
                eps,
            },
            down: weights.dense(&format!("{module}.input_mix_weight_down"))?,
            up: weights.dense(&format!("{module}.input_mix_weight_up"))?,
            inject: if with_inject {
                Some(weights.dense(&format!("{module}.block_inject_weight"))?)
            } else {
                None
            },
            hc_count,
            hc_scale,
            hidden,
        })
    }

    fn mix(&self, normed: &Array) -> Result<Array> {
        let down = self.down.forward(normed)?;
        let hc = scalar_like(self.hc_scale, &down)?;
        let mix = silu(&down.divide(&hc)?)?;
        let mix = mtplx_mlx::mlx_rs::ops::sigmoid(self.up.forward(&mix)?)?;
        let lead = &normed.shape()[..normed.ndim() - 1];
        let mut split = lead.to_vec();
        split.extend([self.hc_count, self.hidden]);
        let mix = mix.reshape(&split)?;
        let grouped = normed.reshape(&split)?;
        Ok(mean_axis(mix.multiply(&grouped)?, -2, false)?)
    }

    /// The stock read of a layer: the mixed input and the inject weights.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes, or when called on the final mixer.
    pub fn read(&self, streams: Array) -> Result<Read> {
        let normed = self.norm.forward(&streams)?;
        let mixed = self.mix(&normed)?;
        let inject_head = self
            .inject
            .as_ref()
            .ok_or_else(|| crate::Error::Config("read on a mixer without inject".into()))?;
        let logits = inject_head.forward(&normed)?;
        let hc = scalar_like(self.hc_scale, &logits)?;
        let two = scalar_like(2.0, &logits)?;
        let inject = two.multiply(mtplx_mlx::mlx_rs::ops::sigmoid(logits.divide(&hc)?)?)?;
        Ok(Read {
            mixed,
            streams,
            inject,
        })
    }

    /// The final mixer: the mixed `[.., hidden]` read without inject weights.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn mix_only(&self, streams: &Array) -> Result<Array> {
        let normed = self.norm.forward(streams)?;
        self.mix(&normed)
    }
}

/// `_hyper_residual_write`, the stock spelling:
/// `streams + (block[.., None, :] * inject[.., :, None]).reshape(streams.shape)`.
///
/// # Errors
///
/// Fails when MLX rejects the shapes.
pub fn residual_write(streams: &Array, block: &Array, inject: &Array) -> Result<Array> {
    let block_rank = i32::try_from(block.ndim()).unwrap_or(3);
    let inject_rank = i32::try_from(inject.ndim()).unwrap_or(3);
    let spread = block
        .expand_dims(block_rank - 1)?
        .multiply(inject.expand_dims(inject_rank)?)?;
    Ok(streams.add(spread.reshape(streams.shape())?)?)
}
