//! Hyper-connections: the `GatedResidual` read and write of `qwen4_exp.py`.
//!
//! The residual is `hc_count` streams of `hidden_size`, stored flat as
//! `[.., hc_count * hidden_size]`. A layer reads one mixed `hidden_size` input
//! from them and writes its block output back into every stream with a
//! per-stream weight.

use mtplx_mlx::mlx_rs::fast::rms_norm;
use mtplx_mlx::mlx_rs::ops::{mean_axis, sigmoid, sum_axis};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{DenseLinear, scalar_like, silu};

use crate::Result;
use crate::glue::{Projections, hc_write};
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
    /// The down projection, then (for a read) the block-inject head: joined
    /// under the hyper-connection glue.
    heads: Projections<DenseLinear>,
    up: DenseLinear,
    with_inject: bool,
    /// Under the glue, the norm weight times 1/4 ([`GatedResidual::read`]).
    quarter_norm: Option<Array>,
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
    /// Per-stream write weights `[.., hc]`: `2 * sigmoid(..)` on the stock
    /// path; the sigmoid alone under the glue, whose write doubles it.
    pub inject: Array,
}

impl GatedResidual {
    /// Take the weights of the `GatedResidual` at `module` (with its
    /// block-inject head when `with_inject`), laid out for the exact glue
    /// when `glue` is set ([`GatedResidual::new`]).
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing.
    pub fn load(
        weights: &mut Weights,
        module: &str,
        with_inject: bool,
        glue: bool,
    ) -> Result<Self> {
        let text = &weights.config().text;
        let (hc_count, hidden, eps) = (text.hc_count, text.hidden_size, text.rms_norm_eps);
        let norm = GroupedRmsNorm {
            weight: weights.take(&format!("{module}.hc_norm.weight"))?,
            group: hidden,
            eps,
        };
        let down = weights.dense(&format!("{module}.input_mix_weight_down"))?;
        let up = weights.dense(&format!("{module}.input_mix_weight_up"))?;
        let inject = if with_inject {
            Some(weights.dense(&format!("{module}.block_inject_weight"))?)
        } else {
            None
        };
        Self::new(norm, down, inject, up, hc_count, glue)
    }

    /// A `GatedResidual` of `hc_count` streams of `norm.group` features. With
    /// `glue`, four streams and bf16 or f32 weights (where scaling by 1/4 is
    /// exact), its weights are laid out for the fused read: the down and
    /// inject weights joined, the norm weight times 1/4.
    ///
    /// # Errors
    ///
    /// Fails for an `hc_count` out of range, or when MLX cannot lay out the
    /// weights.
    pub(crate) fn new(
        norm: GroupedRmsNorm,
        down: DenseLinear,
        inject: Option<DenseLinear>,
        up: DenseLinear,
        hc_count: i32,
        glue: bool,
    ) -> Result<Self> {
        let hc_scale = i16::try_from(hc_count)
            .map(f64::from)
            .map_err(|_| crate::Error::Config(format!("hc_count {hc_count} out of range")))?;
        let with_inject = inject.is_some();
        let heads: Vec<DenseLinear> = std::iter::once(down).chain(inject).collect();
        let exact_quarter = |a: &Array| matches!(a.dtype(), Dtype::Bfloat16 | Dtype::Float32);
        let fold = glue
            && hc_count == 4
            && exact_quarter(&norm.weight)
            && heads.iter().all(|head| exact_quarter(&head.weight));
        let quarter_norm = if fold {
            let quarter = norm.weight.multiply(scalar_like(0.25, &norm.weight)?)?;
            eval([&quarter])?;
            Some(quarter)
        } else {
            None
        };
        let hidden = norm.group;
        Ok(Self {
            norm,
            heads: Projections::new(heads, fold)?,
            up,
            with_inject,
            quarter_norm,
            hc_count,
            hc_scale,
            hidden,
        })
    }

    /// `[.., hc, hidden]` for `x` of `[.., hc * hidden]`.
    fn split_streams(&self, x: &Array) -> Result<Array> {
        let lead = &x.shape()[..x.ndim() - 1];
        let mut split = lead.to_vec();
        split.extend([self.hc_count, self.hidden]);
        Ok(x.reshape(&split)?)
    }

    fn mix(&self, normed: &Array, down: &Array) -> Result<Array> {
        let hc = scalar_like(self.hc_scale, down)?;
        let mix = silu(&down.divide(&hc)?)?;
        let mix = sigmoid(self.up.forward(&mix)?)?;
        let mix = self.split_streams(&mix)?;
        let grouped = self.split_streams(normed)?;
        Ok(mean_axis(mix.multiply(&grouped)?, -2, false)?)
    }

    /// The read's projections of `normed` and their outputs (the down
    /// projection, then the inject logits).
    fn heads(&self, normed: &Array) -> Result<(Array, Option<Array>)> {
        let mut outputs = self.heads.forward(normed)?.into_iter();
        let down = outputs
            .next()
            .ok_or_else(|| crate::Error::Config("a read without a down projection".into()))?;
        Ok((down, outputs.next()))
    }

    /// The fused read of `streams` (`quarter_norm` is the norm weight / 4):
    /// the normed streams come out a quarter of the stock ones, so the joined
    /// projection gives the down output and inject logits already divided by
    /// `hc` = 4, and the sum over the streams of the gated quarter-streams is
    /// the stock mean. Every step scales exactly, so each value equals the
    /// stock read's bit for bit; the two sigmoids stay their own launches.
    fn fused(&self, streams: &Array, quarter_norm: &Array) -> Result<(Array, Option<Array>)> {
        let shape = streams.shape().to_vec();
        let grouped = self.split_streams(streams)?;
        let normed = rms_norm(&grouped, None, mtplx_mlx::narrow(self.norm.eps))?
            .reshape(&shape)?
            .multiply(quarter_norm)?;
        let (down, inject) = self.heads(&normed)?;
        let mix = sigmoid(self.up.forward(&silu(&down)?)?)?;
        let mixed = sum_axis(
            self.split_streams(&mix)?
                .multiply(self.split_streams(&normed)?)?,
            -2,
            false,
        )?;
        Ok((mixed, inject.map(|logits| sigmoid(&logits)).transpose()?))
    }

    /// The read of a layer: the mixed input and the inject weights.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes, or when called on the final mixer.
    pub fn read(&self, streams: Array) -> Result<Read> {
        if !self.with_inject {
            return Err(crate::Error::Config(
                "read on a mixer without inject".into(),
            ));
        }
        if let Some(quarter_norm) = &self.quarter_norm {
            let (mixed, gate) = self.fused(&streams, quarter_norm)?;
            let inject =
                gate.ok_or_else(|| crate::Error::Config("a read without inject".into()))?;
            return Ok(Read {
                mixed,
                streams,
                inject,
            });
        }
        let normed = self.norm.forward(&streams)?;
        let (down, logits) = self.heads(&normed)?;
        let mixed = self.mix(&normed, &down)?;
        let logits = logits.ok_or_else(|| crate::Error::Config("a read without inject".into()))?;
        let hc = scalar_like(self.hc_scale, &logits)?;
        let two = scalar_like(2.0, &logits)?;
        let inject = two.multiply(sigmoid(logits.divide(&hc)?)?)?;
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
        if let Some(quarter_norm) = &self.quarter_norm {
            return Ok(self.fused(streams, quarter_norm)?.0);
        }
        let normed = self.norm.forward(streams)?;
        let (down, _) = self.heads(&normed)?;
        self.mix(&normed, &down)
    }

    /// Write `block` (`[.., hidden]`) into the streams of `read`, each with
    /// its inject weight: [`residual_write`] on the stock path, one compiled
    /// launch under the glue.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn write(&self, read: &Read, block: &Array) -> Result<Array> {
        if self.quarter_norm.is_none() {
            return residual_write(&read.streams, block, &read.inject);
        }
        let shape = read.streams.shape();
        let out = hc_write(
            &self.split_streams(&read.streams)?,
            &block.expand_dims(-2)?,
            &read.inject.expand_dims(-1)?,
        )?;
        Ok(out.reshape(shape)?)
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

#[cfg(test)]
mod tests {
    use super::{GatedResidual, GroupedRmsNorm};
    use crate::Result;
    use crate::glue::tests::{HIDDEN, dense, each_call, norm, same_bits};
    use crate::qsa::tests::bf16_normal;

    /// A `GatedResidual` of the Quality pack's shapes (four streams of 2048,
    /// a 256-wide down projection), random bf16 weights; the same weights
    /// for any `glue`.
    fn residual(with_inject: bool, glue: bool) -> Result<GatedResidual> {
        let norm = GroupedRmsNorm {
            weight: norm(4 * HIDDEN, 1)?,
            group: HIDDEN,
            eps: 1e-6,
        };
        let inject = if with_inject {
            Some(dense(4, 4 * HIDDEN, 3, 0.02)?)
        } else {
            None
        };
        GatedResidual::new(
            norm,
            dense(256, 4 * HIDDEN, 2, 0.02)?,
            inject,
            dense(4 * HIDDEN, 256, 4, 0.05)?,
            4,
            glue,
        )
    }

    /// The fused read (joined heads, the 1/4 and the mean folded into the
    /// norm weight) and the compiled write give the stock read's mixed input
    /// and the stock write's streams, bit for bit; so does the final mixer.
    #[test]
    fn fused_read_and_write_equal_the_stock_ones() -> Result<()> {
        let (stock, fused) = (residual(true, false)?, residual(true, true)?);
        let (stock_mixer, fused_mixer) = (residual(false, false)?, residual(false, true)?);
        assert!(fused.quarter_norm.is_some() && fused.heads.is_joined());
        assert!(stock.quarter_norm.is_none() && !stock.heads.is_joined());
        each_call(|batch, rows, seed| {
            let streams = bf16_normal(&[batch, rows, 4 * HIDDEN], seed)?;
            let block = bf16_normal(&[batch, rows, HIDDEN], seed + 500)?;
            let (want, got) = (stock.read(streams.clone())?, fused.read(streams.clone())?);
            assert!(same_bits(&got.mixed, &want.mixed)?, "read {batch}x{rows}");
            let (want, got) = (stock.write(&want, &block)?, fused.write(&got, &block)?);
            assert!(same_bits(&got, &want)?, "write {batch}x{rows}");
            let (want, got) = (
                stock_mixer.mix_only(&streams)?,
                fused_mixer.mix_only(&streams)?,
            );
            assert!(same_bits(&got, &want)?, "mixer {batch}x{rows}");
            Ok(())
        })
    }
}
