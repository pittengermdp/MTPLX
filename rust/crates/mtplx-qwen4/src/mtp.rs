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

use mtplx_mlx::DenseLinear;
use mtplx_mlx::mlx_rs::fast::rms_norm;
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::attention::{Attention, KvCache};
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
    /// Load the head from the pack's `mtp.safetensors`; return it with the
    /// names of the tensors it does not read (its QSA indexer, unused on the
    /// dense path).
    pub(crate) fn load(
        pack: &Path,
        weights_config: crate::config::Config,
    ) -> Result<(Self, Vec<String>)> {
        let group_size = contract_group_size(pack)?;
        let text = weights_config.text.clone();
        let mut weights = Weights::load_mtp(pack, weights_config, group_size)?;
        let layer = Layer {
            ple: None,
            attn_hc: GatedResidual::load(&mut weights, "layers.0.attn_hyper_connection", true)?,
            mixer: Mixer::Full(Attention::load(&mut weights, "layers.0.self_attn")?),
            mlp_hc: GatedResidual::load(&mut weights, "layers.0.mlp_hyper_connection", true)?,
            moe: SparseMoe::load(&mut weights, "layers.0.mlp")?,
        };
        let head = Self {
            norm_embedding: shifted(&weights.take("pre_fc_norm_embedding.weight")?)?,
            norm_hidden: shifted(&weights.take("pre_fc_norm_hidden.weight")?)?,
            fc_embedding: weights.dense("fc_embedding")?,
            fc_hidden: weights.dense("fc_hidden")?,
            layer,
            mixer: GatedResidual::load(&mut weights, "hyper_connection_mixer", false)?,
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
        let fused = self
            .fc_hidden
            .forward(&hidden)?
            .add(embedding.expand_dims(2)?)?;
        Ok(fused.reshape(&shape)?)
    }
}
