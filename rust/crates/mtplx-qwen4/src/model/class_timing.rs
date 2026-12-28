//! Timing one greedy verify forward by kernel class: the instrument of M2-1,
//! which takes one real verify forward apart by kernel class and times each
//! class on its own, from the same cache history, under the verify's own
//! row-stable mode. Not used by serving: it is compiled only with the
//! `class-timing` feature, which mtplx-engine's dev-dependencies turn on for
//! its `verify_class_timing` test (an `#[ignore]` test, loaded by hand against
//! a real pack), the module's only caller.
//!
//! The snapshot rule: a [`Snapshot`] holds clones of the GDN and PLE cache
//! arrays and nothing of the KV buffers. GDN and PLE replace their `conv`,
//! `state` and `history` fields with new arrays every forward (functional), so
//! holding clones of them costs nothing; the KV buffer is written with a slice
//! update that MLX can do in place only when nothing else holds it, so a
//! snapshot holding a clone of `keys` or `values` would turn every replay's
//! write into a copy of the whole buffer. [`Model::restore`] rolls each
//! layer's KV offset back with [`crate::attention::KvCache::trim`], as
//! [`Model::commit`] does, and the QSA indexer state follows the KV offset.

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::tile;
use mtplx_mlx::mlx_rs::transforms::eval;

use super::{Cache, LayerCache, Mixer, Model};
use crate::{Error, Result};

/// A part of one trunk forward, timed on its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// Every linear layer's token mixer, `GatedDeltaNet::forward`: projections, conv, recurrence.
    Gdn,
    /// Every full layer's token mixer, `Attention::forward`: projections, QSA indexer, SDPA, KV write.
    Attention,
    /// Every layer's expert block, `SparseMoe::forward`.
    Moe,
    /// The routed experts alone (`SparseMoe::switch_glu` over the captured routes); part of `Moe`.
    MoeRouted,
    /// Every PLE block and both hyper-connections' reads and writes.
    PleHyper,
    /// The embedding and its tile, then the final mixer and the LM head over the kept rows.
    Head,
}

impl Class {
    /// Every class, in the order a report lists them.
    pub const ALL: [Class; 6] = [
        Class::Gdn,
        Class::Attention,
        Class::Moe,
        Class::MoeRouted,
        Class::PleHyper,
        Class::Head,
    ];

    /// Whether the class is one of the disjoint parts whose times add up to a
    /// forward (`false` only for [`Class::MoeRouted`], which is inside
    /// [`Class::Moe`]).
    #[must_use]
    pub const fn in_sum(self) -> bool {
        !matches!(self, Class::MoeRouted)
    }

    /// The class's short name in reports: `gdn`, `attention`, `moe`,
    /// `moe_routed`, `ple_hyper`, `head`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Class::Gdn => "gdn",
            Class::Attention => "attention",
            Class::Moe => "moe",
            Class::MoeRouted => "moe_routed",
            Class::PleHyper => "ple_hyper",
            Class::Head => "head",
        }
    }
}

/// What one forward fed each class, and what each class returned, evaluated.
pub struct Captured {
    ids: Vec<Vec<i64>>,
    keep: i32,
    /// The streams into each layer: `layer_in_0` at index 0, the layer
    /// before's output streams at index `i + 1`.
    layer_in: Vec<Array>,
    mixer_in: Vec<Array>,
    mixer: Vec<Array>,
    moe_in: Vec<Array>,
    inds: Vec<Array>,
    routed: Vec<Array>,
    moe: Vec<Array>,
    /// The last layer's output streams (`layer_NN` of the last layer), the
    /// final mixer's input.
    last: Array,
    logits: Array,
    /// The capture kept the serving fused experts lane, so the MoE inner
    /// arrays are absent and only the non-MoE classes are exact.
    served: bool,
}

impl Captured {
    /// The forward's logits `[1, keep, vocab]`.
    #[must_use]
    pub fn logits(&self) -> &Array {
        &self.logits
    }

    /// Whether the capture kept the serving fused experts lane.
    #[must_use]
    pub const fn served(&self) -> bool {
        self.served
    }

    /// Every array the capture holds, in the forward's order, for one
    /// evaluation with the cache.
    fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layer_in
            .iter()
            .chain(&self.mixer_in)
            .chain(&self.mixer)
            .chain(&self.moe_in)
            .chain(&self.inds)
            .chain(&self.routed)
            .chain(&self.moe)
            .chain(std::iter::once(&self.last))
            .chain(std::iter::once(&self.logits))
    }
}

/// What the forward's observer hands one class timing collects: one field per
/// observed name, the layer fields filled in layer order so a push keeps them
/// aligned with the layers.
#[derive(Default)]
struct Sink {
    /// `layer_in_0`, then every layer's output streams (`layer_NN`): the
    /// streams into layer `i` at index `i`, the last layer's output at the
    /// end.
    layer_in: Vec<Array>,
    mixer_in: Vec<Array>,
    mixer: Vec<Array>,
    moe_in: Vec<Array>,
    inds: Vec<Array>,
    routed: Vec<Array>,
    moe: Vec<Array>,
    logits: Option<Array>,
}

impl Sink {
    /// One observed name and array. The router logits, the shared expert's
    /// output and its gate fill no class alone and are dropped.
    fn record(&mut self, name: &str, array: &Array) {
        match layer_name(name) {
            Some((_, None)) => self.layer_in.push(array.clone()),
            Some((_, Some("mixer_in"))) => self.mixer_in.push(array.clone()),
            Some((_, Some("mixer"))) => self.mixer.push(array.clone()),
            Some((_, Some("moe_in"))) => self.moe_in.push(array.clone()),
            Some((_, Some("inds"))) => self.inds.push(array.clone()),
            Some((_, Some("routed"))) => self.routed.push(array.clone()),
            Some((_, Some("moe"))) => self.moe.push(array.clone()),
            Some((_, Some(_))) => {}
            None => match name {
                "layer_in_0" => self.layer_in.push(array.clone()),
                "logits" => self.logits = Some(array.clone()),
                _ => {}
            },
        }
    }
}

/// The layer index and sub-name of an observed name (`layer_NN` or
/// `layer_NN.sub`), when it is one; `NN` is `{index:02}` and wider.
fn layer_name(name: &str) -> Option<(usize, Option<&str>)> {
    let rest = name.strip_prefix("layer_")?;
    let (digits, sub) = match rest.split_once('.') {
        Some((digits, sub)) => (digits, Some(sub)),
        None => (rest, None),
    };
    let index: usize = digits.parse().ok()?;
    Some((index, sub))
}

/// The cache state replays roll back to.
pub struct Snapshot {
    layers: Vec<LayerSnapshot>,
}

#[derive(Clone)]
struct LayerSnapshot {
    kv_offset: i32,
    gdn_conv: Option<Array>,
    gdn_state: Option<Array>,
    ple_conv: Option<Array>,
    ple_history: Option<Vec<Vec<i64>>>,
}

/// One class's graph over every layer, not yet evaluated.
pub struct Replay {
    /// The class's per-layer outputs, in layer order (what [`Model::expected`]
    /// pairs them with).
    pub outputs: Vec<Array>,
    /// The cache arrays the class wrote (GDN conv/state, KV keys/values, PLE
    /// conv), to evaluate with `outputs` as a forward's evaluation would.
    pub cache: Vec<Array>,
}

impl Model {
    /// The state [`Model::restore`] rolls `cache` back to.
    #[must_use]
    pub fn snapshot(&self, cache: &Cache) -> Snapshot {
        Snapshot {
            layers: self
                .layers
                .iter()
                .zip(&cache.layers)
                .map(|(_, layer)| LayerSnapshot {
                    kv_offset: layer.kv.offset,
                    gdn_conv: layer.gdn.conv.clone(),
                    gdn_state: layer.gdn.state.clone(),
                    ple_conv: layer.ple.conv.clone(),
                    ple_history: layer.ple.history.clone(),
                })
                .collect(),
        }
    }

    /// Put `cache` back to `snapshot`: the GDN and PLE fields from its clones,
    /// each layer's KV trimmed back to its offset. Leaves the `capture` flags
    /// as they are.
    ///
    /// # Errors
    ///
    /// Fails when `snapshot` is not of this model's layers, or a layer's KV
    /// offset is below the snapshot's (the cache is not a descendant).
    pub fn restore(&self, cache: &mut Cache, snapshot: &Snapshot) -> Result<()> {
        if snapshot.layers.len() != self.layers.len() {
            return Err(Error::Config(format!(
                "a snapshot of {} layers for a model of {}",
                snapshot.layers.len(),
                self.layers.len()
            )));
        }
        for (layer, snap) in cache.layers.iter_mut().zip(&snapshot.layers) {
            let dropped = layer.kv.offset - snap.kv_offset;
            if dropped < 0 {
                return Err(Error::Config(format!(
                    "a layer's KV offset {} is below the snapshot's {}",
                    layer.kv.offset, snap.kv_offset
                )));
            }
            layer.kv.trim(dropped);
            layer.gdn.conv.clone_from(&snap.gdn_conv);
            layer.gdn.state.clone_from(&snap.gdn_state);
            layer.ple.conv.clone_from(&snap.ple_conv);
            layer.ple.history.clone_from(&snap.ple_history);
        }
        Ok(())
    }

    /// Run one forward over `ids` (one sequence, logits of every row) through
    /// [`Model::forward_observed`], keep what each class needs, evaluate all of
    /// it with the cache, then leave `cache` where the forward left it (the
    /// caller restores it with [`Model::restore`]). The caller sets capture and
    /// any row-stable scope first, as the forward it stands for runs.
    ///
    /// # Errors
    ///
    /// Fails for no ids, when a name [`Model::forward_observed`] hands out is
    /// missing, or when MLX fails.
    pub fn capture(&self, ids: &[i64], cache: &mut Cache) -> Result<Captured> {
        self.capture_mode(ids, cache, false)
    }

    /// [`Model::capture`] with the serving fused experts lane kept on. Only
    /// the classes whose boundary arrays the fused lane still hands out
    /// ([`Class::Gdn`], [`Class::Attention`] and [`Class::Head`]) are exact;
    /// the MoE inner arrays are not present.
    ///
    /// # Errors
    ///
    /// As [`Model::capture`], and when a serving boundary name is missing.
    pub fn capture_served(&self, ids: &[i64], cache: &mut Cache) -> Result<Captured> {
        self.capture_mode(ids, cache, true)
    }

    fn capture_mode(&self, ids: &[i64], cache: &mut Cache, served: bool) -> Result<Captured> {
        if ids.is_empty() {
            return Err(Error::Config("a capture needs at least one id".into()));
        }
        let keep =
            i32::try_from(ids.len()).map_err(|_| Error::Config(format!("{} ids", ids.len())))?;
        let mut sink = Sink::default();
        // The classes replay the stock block's inner values, which the fused launches never write.
        let _stock = (!served).then(|| mtplx_mlx::FusedExperts::force(false));
        self.forward_observed(&[ids.to_vec()], cache, Some(keep), &mut |name, array| {
            sink.record(name, array);
        })?;
        let layers = self.layers.len();
        let moe_inner = [&sink.inds, &sink.routed, &sink.moe]
            .iter()
            .all(|fields| fields.len() == layers);
        let complete = sink.layer_in.len() == layers + 1
            && [&sink.mixer_in, &sink.mixer, &sink.moe_in]
                .iter()
                .all(|fields| fields.len() == layers)
            && (served || moe_inner)
            && sink.logits.is_some();
        if !complete {
            return Err(Error::Config(
                "the observed forward did not hand out every name".into(),
            ));
        }
        let logits = sink
            .logits
            .clone()
            .ok_or_else(|| Error::Config("the forward returned no logits".into()))?;
        let last = sink.layer_in[layers].clone();
        let (inds, routed, moe) = if served {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            (sink.inds, sink.routed, sink.moe)
        };
        let captured = Captured {
            ids: vec![ids.to_vec()],
            keep,
            layer_in: sink.layer_in,
            mixer_in: sink.mixer_in,
            mixer: sink.mixer,
            moe_in: sink.moe_in,
            inds,
            routed,
            moe,
            last,
            logits,
            served,
        };
        eval(captured.arrays().chain(cache.arrays()))?;
        Ok(captured)
    }

    /// [`Class`]'s part of the forward, over every layer, from `captured`'s
    /// inputs, in the forward's own calls and order. Writes `cache` as the
    /// forward would; the caller evaluates `outputs` and `cache`, then calls
    /// [`Model::restore`].
    ///
    /// # Errors
    ///
    /// Fails when the cache has no such layer, or when MLX fails.
    pub fn replay(&self, class: Class, captured: &Captured, cache: &mut Cache) -> Result<Replay> {
        match class {
            Class::Gdn => self.replay_gdn(captured, cache),
            Class::Attention => self.replay_attention(captured, cache),
            Class::Moe => self.replay_moe(captured),
            Class::MoeRouted => self.replay_moe_routed(captured),
            Class::PleHyper => self.replay_ple_hyper(captured, cache),
            Class::Head => self.replay_head(captured),
        }
    }

    /// Every linear layer's token mixer, over its captured input, from the
    /// cache the snapshot left it.
    fn replay_gdn(&self, captured: &Captured, cache: &mut Cache) -> Result<Replay> {
        let mut outputs = Vec::new();
        let mut wrote = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Mixer::Linear(gdn) = &layer.mixer else {
                continue;
            };
            let layer_cache = Self::layer_cache(cache, index)?;
            outputs.push(gdn.forward(&captured.mixer_in[index], &mut layer_cache.gdn)?);
            wrote.extend(layer_cache.gdn.conv.clone());
            wrote.extend(layer_cache.gdn.state.clone());
        }
        Ok(Replay {
            outputs,
            cache: wrote,
        })
    }

    /// Every full layer's token mixer, over its captured input, writing the
    /// layer's KV and QSA arrays as the forward would.
    fn replay_attention(&self, captured: &Captured, cache: &mut Cache) -> Result<Replay> {
        let mut outputs = Vec::new();
        let mut wrote = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Mixer::Full(attn) = &layer.mixer else {
                continue;
            };
            let kv = &mut Self::layer_cache(cache, index)?.kv;
            outputs.push(attn.forward(&captured.mixer_in[index], &self.rope, kv)?);
            wrote.extend(kv.keys.clone());
            wrote.extend(kv.values.clone());
            wrote.extend(kv.qsa.arrays().cloned());
        }
        Ok(Replay {
            outputs,
            cache: wrote,
        })
    }

    /// Every layer's expert block, over its captured input.
    fn replay_moe(&self, captured: &Captured) -> Result<Replay> {
        let mut outputs = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            outputs.push(layer.moe.forward(&captured.moe_in[index])?);
        }
        Ok(Replay {
            outputs,
            cache: Vec::new(),
        })
    }

    /// The routed experts alone, over the captured routes.
    fn replay_moe_routed(&self, captured: &Captured) -> Result<Replay> {
        let mut outputs = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            outputs.push(
                layer
                    .moe
                    .switch_glu(&captured.moe_in[index], &captured.inds[index])?,
            );
        }
        Ok(Replay {
            outputs,
            cache: Vec::new(),
        })
    }

    /// Every layer's PLE block and both hyper-connections' reads and writes,
    /// over the captured streams (never the previous replay's output, so each
    /// layer's work is independent as in the other classes).
    fn replay_ple_hyper(&self, captured: &Captured, cache: &mut Cache) -> Result<Replay> {
        let mut outputs = Vec::with_capacity(self.layers.len());
        let mut wrote = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let mut hidden = captured.layer_in[index].clone();
            if let (Some(ple), Some(table)) = (&layer.ple, &self.table) {
                let ple_cache = &mut Self::layer_cache(cache, index)?.ple;
                hidden = ple.forward(&hidden, &captured.ids, table, ple_cache)?;
                wrote.extend(ple_cache.conv.clone());
            }
            let read = layer.attn_hc.read(hidden)?;
            let streams = layer.attn_hc.write(&read, &captured.mixer[index])?;
            let read = layer.mlp_hc.read(streams)?;
            outputs.push(layer.mlp_hc.write(&read, &captured.moe[index])?);
        }
        Ok(Replay {
            outputs,
            cache: wrote,
        })
    }

    /// The embedding and its tile, then the final mixer and the LM head over
    /// the kept rows.
    fn replay_head(&self, captured: &Captured) -> Result<Replay> {
        let flat: Vec<i32> = captured
            .ids
            .iter()
            .flatten()
            .map(|&id| i32::try_from(id).map_err(|_| Error::Config(format!("token id {id}"))))
            .collect::<Result<_>>()?;
        let rows =
            i32::try_from(flat.len()).map_err(|_| Error::Config(format!("{} ids", flat.len())))?;
        let token_array = Array::from_slice(&flat, &[1, rows]);
        let embedded = self.embed.forward(&token_array)?;
        let tiled = tile(&embedded, &[1, 1, self.config.text.hc_count])?;
        let mixed = self.final_mixer.mix_only(&captured.last)?;
        let total = mixed.shape()[1];
        let kept = mixed.index((.., (total - captured.keep.max(1))..));
        let logits = self.lm_head.forward(&kept)?;
        Ok(Replay {
            outputs: vec![tiled, logits],
            cache: Vec::new(),
        })
    }

    /// The captured arrays [`Model::replay`]'s `outputs` must equal, bit for
    /// bit, in order.
    #[must_use]
    pub fn expected(&self, class: Class, captured: &Captured) -> Vec<Array> {
        let mixer_of = |wanted: fn(&Mixer) -> bool| {
            self.layers
                .iter()
                .enumerate()
                .filter(|(_, layer)| wanted(&layer.mixer))
                .map(|(index, _)| captured.mixer[index].clone())
                .collect::<Vec<_>>()
        };
        match class {
            Class::Gdn => mixer_of(|mixer| matches!(mixer, Mixer::Linear(_))),
            Class::Attention => mixer_of(|mixer| matches!(mixer, Mixer::Full(_))),
            Class::Moe => captured.moe.clone(),
            Class::MoeRouted => captured.routed.clone(),
            // Every layer's output streams: the input of the layer after it,
            // and `last` for the last layer.
            Class::PleHyper => captured.layer_in[1..].to_vec(),
            Class::Head => vec![captured.layer_in[0].clone(), captured.logits.clone()],
        }
    }

    /// `cache`'s layer `index`, when it has one.
    fn layer_cache(cache: &mut Cache, index: usize) -> Result<&mut LayerCache> {
        cache
            .layers
            .get_mut(index)
            .ok_or_else(|| Error::Config(format!("a cache has no layer {index}")))
    }
}
