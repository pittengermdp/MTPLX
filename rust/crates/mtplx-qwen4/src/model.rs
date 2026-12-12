//! The text model: `Qwen4ExpTextModel._forward` and `TextModel.__call__` on
//! the stock path (no deferred combine, no compiled decode runs).

use std::path::Path;

use mtplx_mlx::QuantizedLinear;
use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, take_axis};
use mtplx_mlx::mlx_rs::ops::{DequantizeOptions, dequantize, tile};
use mtplx_mlx::mlx_rs::transforms::{async_eval, eval};

use crate::attention::{Attention, KvCache, Rope};
use crate::config::{Config, LayerType};
use crate::gdn::{GatedDeltaNet, GdnCache};
use crate::hyper::{GatedResidual, residual_write};
use crate::moe::SparseMoe;
use crate::ple::{NgramTable, Ple, PleCache};
use crate::weights::Weights;
use crate::{Error, Result};

/// The token mixer of a layer.
enum Mixer {
    Linear(GatedDeltaNet),
    Full(Attention),
}

struct Layer {
    ple: Option<Ple>,
    attn_hc: GatedResidual,
    mixer: Mixer,
    mlp_hc: GatedResidual,
    moe: SparseMoe,
}

/// Everything a layer carries between forwards.
#[derive(Default)]
pub struct LayerCache {
    gdn: GdnCache,
    kv: KvCache,
    ple: PleCache,
}

impl LayerCache {
    fn arrays(&self) -> impl Iterator<Item = &Array> {
        [
            self.gdn.conv.as_ref(),
            self.gdn.state.as_ref(),
            self.kv.keys.as_ref(),
            self.kv.values.as_ref(),
            self.ple.conv.as_ref(),
        ]
        .into_iter()
        .flatten()
    }
}

/// The per-request state of the whole model.
pub struct Cache {
    layers: Vec<LayerCache>,
}

impl Cache {
    /// Tokens the attention layers have seen.
    #[must_use]
    pub fn offset(&self) -> i32 {
        self.layers.iter().map(|l| l.kv.offset).max().unwrap_or(0)
    }

    /// Evaluate every array the cache holds.
    ///
    /// # Errors
    ///
    /// Fails when MLX fails to evaluate.
    pub fn eval(&self) -> Result<()> {
        eval(self.layers.iter().flat_map(LayerCache::arrays))?;
        Ok(())
    }

    /// Start evaluating `outputs` and every array the cache holds in one
    /// command stream, without waiting: Python's `mx.async_eval(logits)` after
    /// each decode forward. Reading an output's value waits for it.
    ///
    /// # Errors
    ///
    /// Fails when MLX fails to schedule the work.
    pub fn async_eval_with<'a>(
        &'a self,
        outputs: impl IntoIterator<Item = &'a Array>,
    ) -> Result<()> {
        async_eval(
            outputs
                .into_iter()
                .chain(self.layers.iter().flat_map(LayerCache::arrays)),
        )?;
        Ok(())
    }
}

/// The quantized token embedding.
struct Embedding(QuantizedLinear);

impl Embedding {
    /// `QuantizedEmbedding.__call__`: dequantize the gathered rows.
    fn forward(&self, ids: &Array) -> Result<Array> {
        let q = &self.0;
        Ok(dequantize(
            take_axis(&q.weight, ids, 0)?,
            take_axis(&q.scales, ids, 0)?,
            Some(&take_axis(&q.biases, ids, 0)?),
            DequantizeOptions {
                group_size: Some(q.group_size),
                bits: Some(q.bits),
                ..Default::default()
            },
        )?)
    }
}

/// The Qwen4-35B-A3B text model.
pub struct Model {
    config: Config,
    embed: Embedding,
    layers: Vec<Layer>,
    final_mixer: GatedResidual,
    lm_head: QuantizedLinear,
    rope: Rope,
    table: Option<NgramTable>,
}

/// What [`Model::load`] left out of the pack, for a load report.
pub struct LoadReport {
    /// Tensors of the shards the model does not read (the QSA indexer).
    pub unused: Vec<String>,
}

impl Model {
    /// Load the text model of the pack at `pack`.
    ///
    /// # Errors
    ///
    /// Fails when the config or a tensor is missing, or for an architecture
    /// phase 1 does not serve.
    pub fn load(pack: &Path) -> Result<(Self, LoadReport)> {
        let config = Config::read(pack)?;
        if config.text.tie_word_embeddings {
            return Err(Error::Unsupported("tied word embeddings".into()));
        }
        let text = config.text.clone();
        let mut weights = Weights::load(pack, config.clone())?;
        let embed = Embedding(weights.quantized("model.embed_tokens")?);
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        for index in 0..text.num_hidden_layers {
            let base = format!("model.layers.{index}");
            let kind = text
                .layer_types
                .get(index)
                .copied()
                .ok_or_else(|| Error::Config(format!("no layer type for layer {index}")))?;
            let mixer = match kind {
                LayerType::LinearAttention => Mixer::Linear(GatedDeltaNet::load(
                    &mut weights,
                    &format!("{base}.linear_attn"),
                )?),
                LayerType::FullAttention => {
                    Mixer::Full(Attention::load(&mut weights, &format!("{base}.self_attn"))?)
                }
            };
            let ple = if text.has_ple(index) {
                Some(Ple::load(&mut weights, &format!("{base}.ple"))?)
            } else {
                None
            };
            layers.push(Layer {
                ple,
                attn_hc: GatedResidual::load(
                    &mut weights,
                    &format!("{base}.attn_hyper_connection"),
                    true,
                )?,
                mixer,
                mlp_hc: GatedResidual::load(
                    &mut weights,
                    &format!("{base}.mlp_hyper_connection"),
                    true,
                )?,
                moe: SparseMoe::load(&mut weights, &format!("{base}.mlp"))?,
            });
        }
        let final_mixer = GatedResidual::load(&mut weights, "model.hyper_connection_mixer", false)?;
        let lm_head = weights.quantized("lm_head")?;
        let rope = Rope::new(
            text.rope_parameters.rope_theta,
            &text.rope_parameters.rope_type,
            text.rotary_dim(),
        )?;
        let table = if layers.iter().any(|l| l.ple.is_some()) {
            Some(NgramTable::open(pack)?)
        } else {
            None
        };
        let report = LoadReport {
            unused: weights.leftover(),
        };
        Ok((
            Self {
                config,
                embed,
                layers,
                final_mixer,
                lm_head,
                rope,
                table,
            },
            report,
        ))
    }

    /// The pack's config.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// A fresh per-request cache.
    #[must_use]
    pub fn new_cache(&self) -> Cache {
        Cache {
            layers: self.layers.iter().map(|_| LayerCache::default()).collect(),
        }
    }

    /// One forward over `ids` (`[batch][rows]`), updating `cache`.
    ///
    /// With `logits_keep` the logits `[B, keep, vocab]` of the last `keep`
    /// rows come back; without it only the cache moves (`emit_logits=False`).
    ///
    /// # Errors
    ///
    /// Fails for ragged batches, contexts past the dense attention limit, or
    /// when MLX fails.
    pub fn forward(
        &self,
        ids: &[Vec<i64>],
        cache: &mut Cache,
        logits_keep: Option<i32>,
    ) -> Result<Option<Array>> {
        self.forward_observed(ids, cache, logits_keep, &mut |_, _| {})
    }

    /// [`Model::forward`], handing `observe` the token ids (`input_ids`,
    /// first, once per forward), the layer-0 input (`layer_in_0`), every
    /// layer's output (`layer_NN`) and the logits (`logits`), lazily, for
    /// parity dumps.
    ///
    /// # Errors
    ///
    /// As [`Model::forward`].
    pub fn forward_observed(
        &self,
        ids: &[Vec<i64>],
        cache: &mut Cache,
        logits_keep: Option<i32>,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Option<Array>> {
        let batch = ids.len();
        let rows = ids.first().map_or(0, Vec::len);
        if rows == 0 || ids.iter().any(|r| r.len() != rows) {
            return Err(Error::Config(
                "forward needs a rectangular, non-empty batch".into(),
            ));
        }
        let flat: Vec<i32> = ids
            .iter()
            .flatten()
            .map(|&id| i32::try_from(id).map_err(|_| Error::Config(format!("token id {id}"))))
            .collect::<Result<_>>()?;
        let shape = [
            i32::try_from(batch).map_err(|_| Error::Config("batch".into()))?,
            i32::try_from(rows).map_err(|_| Error::Config("rows".into()))?,
        ];
        let token_array = Array::from_slice(&flat, &shape);
        observe("input_ids", &token_array);
        let embedded = self.embed.forward(&token_array)?;
        let mut hidden = tile(&embedded, &[1, 1, self.config.text.hc_count])?;
        observe("layer_in_0", &hidden);
        for (index, (layer, layer_cache)) in
            self.layers.iter().zip(cache.layers.iter_mut()).enumerate()
        {
            hidden = self.layer_forward(layer, hidden, ids, layer_cache)?;
            observe(&format!("layer_{index:02}"), &hidden);
        }
        let Some(keep) = logits_keep else {
            return Ok(None);
        };
        let mixed = self.final_mixer.mix_only(&hidden)?;
        let total = mixed.shape()[1];
        let kept = mixed.index((.., (total - keep.max(1))..));
        let logits = self.lm_head.forward(&kept)?;
        observe("logits", &logits);
        Ok(Some(logits))
    }

    fn layer_forward(
        &self,
        layer: &Layer,
        hidden: Array,
        ids: &[Vec<i64>],
        cache: &mut LayerCache,
    ) -> Result<Array> {
        let hidden = match (&layer.ple, &self.table) {
            (Some(ple), Some(table)) => ple.forward(&hidden, ids, table, &mut cache.ple)?,
            _ => hidden,
        };
        let read = layer.attn_hc.read(hidden)?;
        let block = match &layer.mixer {
            Mixer::Linear(gdn) => gdn.forward(&read.mixed, &mut cache.gdn)?,
            Mixer::Full(attn) => attn.forward(&read.mixed, &self.rope, &mut cache.kv)?,
        };
        let streams = residual_write(&read.streams, &block, &read.inject)?;
        let read = layer.mlp_hc.read(streams)?;
        let block = layer.moe.forward(&read.mixed)?;
        residual_write(&read.streams, &block, &read.inject)
    }
}
