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

use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

use mtplx_mlx::mlx_rs::fast::rms_norm;
use mtplx_mlx::mlx_rs::ops::concatenate;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{DenseLinear, RowStable};

use crate::attention::{Attention, KvCache};
use crate::config::TextConfig;
use crate::glue::{Fusion, Glue};
use crate::hyper::GatedResidual;
use crate::model::{Layer, LayerCache, Mixer};
use crate::moe::SparseMoe;
use crate::vision::VisionPrompt;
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

    /// Have the head's rows rotate at `vision`'s positions and its window
    /// take the tower rows of the image pads it pairs with, as Python's
    /// history appends inside an image request's scope do; `None` (its
    /// decode forwards) rotates them as text at their index.
    pub fn set_vision(&mut self, vision: Option<Rc<VisionPrompt>>) {
        self.layer.kv_mut().vision = vision;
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

/// The checks `attach_mtp` makes of `mtp_contract` in `mtplx_runtime.json`:
/// affine quantization and cached positions. The contract's
/// `mtp_quant_group_size` is not the group of every module (the
/// Optimized-Speed pack's is 32, the group of its sidecar's experts only),
/// so the head reads each module's group off its shapes ([`head_inputs`]).
fn check_contract(pack: &Path) -> Result<()> {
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
    Ok(())
}

/// The input width of each quantized module of the head, which
/// `attach_mtp` reads off the unquantized module before it infers bits and
/// group size from the packed shapes (`qwen4_exp.py:15473-15486`).
pub(crate) fn head_inputs(text: &TextConfig) -> HashMap<String, i32> {
    let hidden = text.hidden_size;
    let attention = text.num_attention_heads * text.head_dim;
    [
        ("layers.0.self_attn.q_proj", hidden),
        ("layers.0.self_attn.k_proj", hidden),
        ("layers.0.self_attn.v_proj", hidden),
        ("layers.0.self_attn.o_proj", attention),
        ("layers.0.self_attn.indexer.index_qk_proj", hidden),
        ("layers.0.mlp.gate", hidden),
        ("layers.0.mlp.shared_expert.gate_proj", hidden),
        ("layers.0.mlp.shared_expert.up_proj", hidden),
        (
            "layers.0.mlp.shared_expert.down_proj",
            text.shared_expert_intermediate_size,
        ),
        ("layers.0.mlp.shared_expert_gate", hidden),
        ("layers.0.mlp.switch_mlp.gate_proj", hidden),
        ("layers.0.mlp.switch_mlp.up_proj", hidden),
        (
            "layers.0.mlp.switch_mlp.down_proj",
            text.moe_intermediate_size,
        ),
    ]
    .into_iter()
    .map(|(module, width)| (module.to_owned(), width))
    .collect()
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
        check_contract(pack)?;
        let text = weights_config.text.clone();
        let mut weights = Weights::load_mtp(pack, weights_config, head_inputs(&text))?;
        let hyper = glue.has(Fusion::Hyper);
        let layer = Layer {
            ple: None,
            attn_hc: GatedResidual::load(
                &mut weights,
                "layers.0.attn_hyper_connection",
                true,
                hyper,
                false,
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
                false,
            )?,
            moe: SparseMoe::load(
                &mut weights,
                "layers.0.mlp",
                glue.has(Fusion::MoeJoin),
                glue.has(Fusion::MoeRenorm),
            )?,
            replay: None,
        };
        let head = Self {
            norm_embedding: shifted(&weights.take("pre_fc_norm_embedding.weight")?)?,
            norm_hidden: shifted(&weights.take("pre_fc_norm_hidden.weight")?)?,
            fc_embedding: weights.dense("fc_embedding")?,
            fc_hidden: weights.dense("fc_hidden")?,
            layer,
            mixer: GatedResidual::load(
                &mut weights,
                "hyper_connection_mixer",
                false,
                hyper,
                false,
            )?,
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
    use std::path::Path;

    use mtplx_mlx::mlx_rs::ops::arange;
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::{Array, Dtype, random};
    use mtplx_mlx::{DenseLinear, RowStable, SafetensorsHeader};

    use super::head_inputs;
    use crate::config::Config;
    use crate::config::tests::{quality_pack, speed_pack};
    use crate::weights::infer_quantization;
    use crate::{Error, Result};

    /// The Optimized-Speed pack's own head drafts through the fused expert launches, and they write what the
    /// stock block does to within the bf16 rounding of a few hundred sums.
    #[test]
    fn the_speed_packs_head_drafts_fused() -> Result<()> {
        let Some(pack) = speed_pack().filter(|_| mtplx_mlx::tensor_units()) else {
            return Ok(());
        };
        let config = Config::read(&pack)?;
        let hidden = config.text.hidden_size;
        let (head, _) = super::MtpHead::load(&pack, config, crate::glue::Glue::STOCK)?;
        let widened = random::normal::<f32>(
            &[1, 1, head.hc_count * hidden],
            None,
            None,
            &random::key(3)?,
        )?
        .as_dtype(Dtype::Bfloat16)?;
        let read = head.layer.mlp_hc.read(widened)?;
        let _ = mtplx_mlx::launches::take();
        let fused = head.layer.moe.fused_write(&read)?;
        let fused = fused.expect("the head's packing is served");
        assert_eq!(mtplx_mlx::launches::take().total(), 3);
        let block = head.layer.moe.forward(&read.mixed)?;
        let stock = head.layer.mlp_hc.write(&read, &block)?;
        let float = |a: &Array| a.as_dtype(Dtype::Float32);
        let (fused, stock) = (float(&fused)?, float(&stock)?);
        let off = fused.subtract(&stock)?.abs()?.max(None)?;
        let scale = stock.abs()?.max(None)?;
        let (off, scale) = (off.item_exact::<f32>(), scale.item_exact::<f32>());
        assert!(off <= 0.02 * scale, "{off} of {scale}");
        Ok(())
    }

    /// Every quantized module of the pack's MTP sidecar has an input width
    /// in [`head_inputs`], every width a module, and each module reads as
    /// `want(module)` gives `(bits, group_size)`. Reads the config and the
    /// sidecar's safetensors header, never a tensor.
    fn sidecar_reads(pack: &Path, want: impl Fn(&str) -> (i32, i32)) -> Result<()> {
        let inputs = head_inputs(&Config::read(pack)?.text);
        let header = SafetensorsHeader::read(&pack.join("mtp.safetensors"))?;
        let last = |name: &str| -> Result<i32> {
            let entry = header
                .tensors
                .get(name)
                .ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
            let width = entry.shape.last().copied().unwrap_or(0);
            i32::try_from(width).map_err(|_| Error::Config(format!("{name}: width {width}")))
        };
        let mut seen = 0;
        for name in header.tensors.keys() {
            let Some(module) = name
                .strip_prefix("mtp.")
                .and_then(|rest| rest.strip_suffix(".scales"))
            else {
                continue;
            };
            let width = *inputs
                .get(module)
                .ok_or_else(|| Error::Config(format!("{module}: no input width")))?;
            let q = infer_quantization(
                module,
                width,
                last(&format!("mtp.{module}.weight"))?,
                last(name)?,
            )?;
            assert_eq!((q.bits, q.group_size), want(module), "{module}");
            seen += 1;
        }
        assert_eq!(seen, inputs.len(), "modules with an input width");
        Ok(())
    }

    /// The Optimized-Speed sidecar: 4-bit routed experts in groups of 32,
    /// every other module 8-bit in groups of 64.
    #[test]
    fn the_speed_sidecar_reads_per_module() -> Result<()> {
        let Some(pack) = speed_pack() else {
            return Ok(());
        };
        sidecar_reads(&pack, |module| {
            if module.contains(".switch_mlp.") {
                (4, 32)
            } else {
                (8, 64)
            }
        })
    }

    /// The Optimized-Quality sidecar: every module 8-bit in groups of 64,
    /// as the contract's group of 64 gave it before.
    #[test]
    fn the_quality_sidecar_reads_as_before() -> Result<()> {
        let Some(pack) = quality_pack() else {
            return Ok(());
        };
        sidecar_reads(&pack, |_| (8, 64))
    }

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
