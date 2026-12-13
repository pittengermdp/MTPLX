//! The pack's native multi-token-prediction head: `Qwen4ExpMTP` and
//! `TextModel.mtp_forward` of `mtplx/models/qwen4_exp.py`.
//!
//! The head reads the trunk's widened stream after its last layer (before the
//! final mixer) and the embedding of the token after it, fuses them
//! (`_prepare_inputs_eager`), runs one full-attention decoder layer with its
//! own weights (the code of the trunk's first full-attention layer without a
//! PLE block), and scores its own mixer's read with the trunk's `lm_head`.
//! The head's attention cache holds one row per position `t`: the trunk
//! hidden at `t` paired with the token at `t + 1`, roped at `t`.

use std::path::Path;

use mtplx_mlx::mlx_rs::fast::rms_norm;
use mtplx_mlx::mlx_rs::ops::concatenate;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{DenseLinear, RowStable};

use crate::attention::{Attention, KvCache};
use crate::glue::{Fusion, Glue};
use crate::hyper::GatedResidual;
use crate::model::{Layer, LayerCache, Mixer};
use crate::moe::SparseMoe;
use crate::weights::Weights;
use crate::{Error, Result};

/// The head's weights.
pub(crate) struct MtpHead {
    /// `pre_fc_norm_embedding.weight`, shifted by one as `attach_mtp` does.
    norm_embedding: Array,
    /// `pre_fc_norm_hidden.weight` over the widened stream, shifted by one.
    norm_hidden: Array,
    fc_embedding: DenseLinear,
    fc_hidden: DenseLinear,
    /// The decoder layer: full attention and the expert block.
    pub(crate) layer: Layer,
    /// `hyper_connection_mixer`, read before the `lm_head`.
    pub(crate) mixer: GatedResidual,
    hc_count: i32,
    eps: f32,
}

/// The head's per-request state: its attention cache.
#[derive(Default)]
pub struct MtpCache {
    pub(crate) layer: LayerCache,
}

impl MtpCache {
    /// Rows the head's attention has cached.
    #[must_use]
    pub fn offset(&self) -> i32 {
        self.layer.kv().offset
    }

    /// Forget the rows past `offset` (`_rollback_mtp_cache`).
    pub fn trim_to(&mut self, offset: i32) {
        let kv: &mut KvCache = self.layer.kv_mut();
        let extra = kv.offset - offset;
        kv.trim(extra);
    }

    /// The arrays the cache holds, to evaluate with a forward's outputs.
    pub fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layer.arrays()
    }
}

/// `mtp_contract.mtp_quant_group_size` of `mtplx_runtime.json`, with the
/// checks `attach_mtp` makes.
fn contract_group_size(pack: &Path) -> Result<i32> {
    let path = pack.join("mtplx_runtime.json");
    let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
        path: path.display().to_string(),
        source,
    })?;
    let runtime: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    let contract = runtime
        .get("mtp_contract")
        .ok_or_else(|| Error::Config(format!("{} has no mtp_contract", path.display())))?;
    let mode = contract
        .get("mtp_quant_mode")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("affine");
    if mode != "affine" {
        return Err(Error::Unsupported(format!("MTP quantization mode {mode}")));
    }
    let position = contract
        .get("mtp_position_mode")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("cache");
    if position != "cache" {
        return Err(Error::Unsupported(format!("MTP position mode {position}")));
    }
    contract
        .get("mtp_quant_group_size")
        .and_then(serde_json::Value::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .ok_or_else(|| Error::Config("mtp_contract has no mtp_quant_group_size".into()))
}

/// `(w.astype(float32) + 1.0).astype(w.dtype)`.
fn shifted(weight: &Array) -> Result<Array> {
    let dtype = weight.dtype();
    let one = Array::from_f32(1.0);
    Ok(weight
        .as_dtype(Dtype::Float32)?
        .add(&one)?
        .as_dtype(dtype)?)
}

impl MtpHead {
    /// Load the head from the pack's `mtp.safetensors`, its attention's QSA
    /// indexer included; return it with the names of the tensors it does not
    /// read.
    pub(crate) fn load(
        pack: &Path,
        weights_config: crate::config::Config,
        glue: Glue,
    ) -> Result<(Self, Vec<String>)> {
        let group_size = contract_group_size(pack)?;
        let text = weights_config.text.clone();
        let mut weights = Weights::load_mtp(pack, weights_config, group_size)?;
        let hyper = glue.has(Fusion::Hyper);
        let layer = Layer {
            ple: None,
            attn_hc: GatedResidual::load(
                &mut weights,
                "layers.0.attn_hyper_connection",
                true,
                hyper,
            )?,
            mixer: Mixer::Full(Attention::load(
                &mut weights,
                "layers.0.self_attn",
                glue.has(Fusion::Attention),
            )?),
            mlp_hc: GatedResidual::load(
                &mut weights,
                "layers.0.mlp_hyper_connection",
                true,
                hyper,
            )?,
            moe: SparseMoe::load(
                &mut weights,
                "layers.0.mlp",
                glue.has(Fusion::MoeJoin),
                glue.has(Fusion::MoeRenorm),
            )?,
        };
        let head = Self {
            norm_embedding: shifted(&weights.take("pre_fc_norm_embedding.weight")?)?,
            norm_hidden: shifted(&weights.take("pre_fc_norm_hidden.weight")?)?,
            fc_embedding: weights.dense("fc_embedding")?,
            fc_hidden: weights.dense("fc_hidden")?,
            layer,
            mixer: GatedResidual::load(&mut weights, "hyper_connection_mixer", false, hyper)?,
            hc_count: text.hc_count,
            eps: mtplx_mlx::narrow(text.rms_norm_eps),
        };
        Ok((head, weights.leftover()))
    }

    /// `_prepare_inputs_eager(widened, tok_emb)`: the layer input
    /// `fc_hidden(norm(widened)) + fc_embedding(norm(emb))`, the embedding
    /// part added to each of the `hc` substreams.
    pub(crate) fn fuse(&self, widened: &Array, embedded: &Array) -> Result<Array> {
        let shape = widened.shape().to_vec();
        let (batch, rows) = (shape[0], shape[1]);
        let hidden = rms_norm(widened, Some(&self.norm_hidden), self.eps)?.reshape(&[
            batch,
            rows,
            self.hc_count,
            -1,
        ])?;
        let embedding = self.fc_embedding.forward(&rms_norm(
            embedded,
            Some(&self.norm_embedding),
            self.eps,
        )?)?;
        let fused = project_positions(&self.fc_hidden, &hidden)?.add(embedding.expand_dims(2)?)?;
        Ok(fused.reshape(&shape)?)
    }
}

/// `linear` over `x` `[batch, rows, hc, in]`, each position's `hc` rows in
/// one call. Outside [`RowStable`] that is [`DenseLinear::forward`]; under it
/// the positions go one call each with the mode suspended, where the mode
/// alone would split a position's rows into one-row calls. A solo draft
/// runs outside the mode, so a lane's rows of a batched head forward (built
/// under the mode for its other projections, one row per lane) are the rows
/// of its solo draft: one GEMM over the position's rows, not a GEMV each.
fn project_positions(linear: &DenseLinear, x: &Array) -> Result<Array> {
    if !RowStable::active() {
        return Ok(linear.forward(x)?);
    }
    let shape = x.shape().to_vec();
    let (batch, rows, hc) = (shape[0], shape[1], shape[2]);
    let _whole = RowStable::suspend();
    let positions = (0..batch)
        .flat_map(|lane| (0..rows).map(move |row| (lane, row)))
        .map(|(lane, row)| Ok(linear.forward(&x.index((lane..lane + 1, row..row + 1)))?))
        .collect::<Result<Vec<_>>>()?;
    let joined = concatenate(&positions.iter().collect::<Vec<_>>(), 0)?;
    Ok(joined.reshape(&[batch, rows, hc, -1])?)
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::ops::arange;
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::{Array, Dtype};
    use mtplx_mlx::{DenseLinear, RowStable};

    use crate::Result;

    /// `[shape]` bf16 values `scale * sin(0.618 * i + phase)`.
    fn wave(shape: &[i32], phase: f32, scale: f32) -> Result<Array> {
        let count: i32 = shape.iter().product();
        Ok(arange::<_, f32>(0, count, 1)?
            .multiply(Array::from_f32(0.618_034))?
            .add(Array::from_f32(phase))?
            .sin()?
            .multiply(Array::from_f32(scale))?
            .reshape(shape)?
            .as_dtype(Dtype::Bfloat16)?)
    }

    /// The head's `fc_hidden` over lanes under row-stable mode gives each
    /// lane, bit for bit, what the lane's solo draft (outside the mode, one
    /// position) gives: real sizes, 4 rows of 2,048 per position, 1 to 16
    /// lanes.
    #[test]
    fn fc_hidden_over_lanes_under_row_stable_equals_each_lanes_solo_draft() -> Result<()> {
        let linear = DenseLinear {
            weight: wave(&[2048, 2048], 0.3, 0.03)?,
        };
        for lanes in [1, 2, 5, 16] {
            let x = wave(&[lanes, 1, 4, 2048], 1.7, 1.0)?;
            let batched = {
                let _row_stable = RowStable::enter();
                super::project_positions(&linear, &x)?
            };
            assert!(!RowStable::active());
            assert_eq!(batched.shape(), &[lanes, 1, 4, 2048]);
            for lane in 0..lanes {
                let solo = super::project_positions(&linear, &x.index(lane..lane + 1))?;
                assert!(
                    batched.index(lane..lane + 1).eq_exact(&solo)?,
                    "lane {lane} of {lanes}"
                );
            }
        }
        Ok(())
    }
}
