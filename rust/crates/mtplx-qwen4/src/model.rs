//! The text model: `Qwen4ExpTextModel._forward` and `TextModel.__call__` on
//! the stock path (no deferred combine). An opt-in compiled-GDN lane
//! ([`compiled_gdn`]) runs contiguous non-PLE linear-attention layers through
//! shaped `mx.compile` graphs; it is off unless
//! `MTPLX_COMPILED_GDN`/`MTPLX_QWEN4EXP_COMPILE` enables it.

use std::path::Path;
use std::rc::Rc;
use std::sync::OnceLock;

use mtplx_mlx::QuantizedLinear;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis, take_axis};
use mtplx_mlx::mlx_rs::ops::{DequantizeOptions, concatenate, dequantize, stack, tile};
use mtplx_mlx::mlx_rs::transforms::{async_eval, eval};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_replay::Report as ReplayReport;

use crate::attention::{Attended, Attention, Entering, KvCache, Rope};
use crate::block::{BlockDrafter, DraftRing, DraftRow, Scored};
use crate::config::{Config, LayerType};
use crate::draft_vocab::DraftVocab;
use crate::fused::Fused;
use crate::gdn::{GatedDeltaNet, GdnCache};
use crate::glue::{Fusion, Glue};
use crate::hc_q8;
use crate::hyper::{GatedResidual, Read};
use crate::kv_int8;
use crate::launch_ahead::{LaunchAhead, chunk_layers, launches_after};
use crate::moe::SparseMoe;
use crate::mtp::{MtpCache, MtpHead};
use crate::ple::{NgramTable, Ple, PleCache};
use crate::ranked::{self, Law, Ranked};
use crate::replay::{LaunchReplay, LayerReplay};
use crate::vision::VisionPrompt;
use crate::weights::Weights;
use crate::{Error, Result};

#[cfg(feature = "class-timing")]
pub mod class_timing;
#[path = "compiled_gdn.rs"]
pub mod compiled_gdn;
mod snapshot;
mod whole;

pub use snapshot::{Checkpoint, NamedArray, Positional};

/// The token mixer of a layer.
pub(crate) enum Mixer {
    Linear(GatedDeltaNet),
    Full(Attention),
}

/// One decoder layer (also the MTP head's).
pub(crate) struct Layer {
    pub(crate) ple: Option<Ple>,
    pub(crate) attn_hc: GatedResidual,
    pub(crate) mixer: Mixer,
    pub(crate) mlp_hc: GatedResidual,
    pub(crate) moe: SparseMoe,
    /// The layer's recorded launches, when the model was loaded to replay.
    pub(crate) replay: Option<LayerReplay>,
}

impl Layer {
    /// The read of the token mixer's input from the streams `hidden`.
    fn read(&self, hidden: Array, q8: bool) -> Result<Read> {
        if q8 {
            self.attn_hc.verify_read(hidden)
        } else {
            self.attn_hc.read(hidden)
        }
    }

    /// The layer's output: the mixer's output `block` written into the streams of its `read`, and the expert
    /// block's into those.
    fn rest(
        &self,
        read: &Read,
        block: &Array,
        q8: bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Array> {
        let read = if q8 {
            self.mlp_hc.verify_read_after(&self.attn_hc, read, block)?
        } else {
            self.mlp_hc.read_after(&self.attn_hc, read, block)?
        };
        observe("moe_in", &read.mixed);
        if let Some(written) = self.moe.fused_write(&read)? {
            return Ok(written);
        }
        let block = self.moe.forward_observed(&read.mixed, observe)?;
        observe("moe", &block);
        self.mlp_hc.write(&read, &block)
    }

    /// The arrays a decode forward reads beside its streams and its cache.
    fn arrays(&self) -> Result<Vec<Array>> {
        let mut arrays = self.attn_hc.arrays()?;
        match &self.mixer {
            Mixer::Linear(gdn) => arrays.extend(gdn.arrays()?),
            Mixer::Full(attn) => arrays.extend(attn.arrays()),
        }
        arrays.extend(self.mlp_hc.arrays()?);
        arrays.extend(self.moe.fused_arrays());
        Ok(arrays)
    }
}

/// Everything a layer carries between forwards.
#[derive(Default)]
pub struct LayerCache {
    gdn: GdnCache,
    kv: KvCache,
    ple: PleCache,
}

impl LayerCache {
    /// The attention cache.
    pub(crate) fn kv(&self) -> &KvCache {
        &self.kv
    }

    /// The attention cache, to trim.
    pub(crate) fn kv_mut(&mut self) -> &mut KvCache {
        &mut self.kv
    }

    fn set_capture(&mut self, on: bool) {
        self.gdn.capture = on;
        self.ple.capture = on;
    }

    /// What a layer's recurrences carry on; attention reads its own keys and values in the forward that wrote them.
    fn recurrent(&self) -> impl Iterator<Item = &Array> {
        [&self.gdn.conv, &self.gdn.state, &self.ple.conv]
            .into_iter()
            .flatten()
    }

    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        [
            self.gdn.conv.as_ref(),
            self.gdn.state.as_ref(),
            self.kv.keys.as_ref(),
            self.kv.values.as_ref(),
            self.ple.conv.as_ref(),
        ]
        .into_iter()
        .flatten()
        .chain(self.kv.qsa.arrays())
        .chain(self.kv.int8.arrays())
    }
}

/// The per-request state of the whole model.
pub struct Cache {
    layers: Vec<LayerCache>,
    /// The image request's tower rows and positions ([`Cache::set_vision`]).
    vision: Option<Rc<VisionPrompt>>,
    /// Whether this cache is a dense request's fixed-capacity verify.
    fixed_dense: bool,
}

impl Cache {
    /// Make the cache an image request's (`None`: text): its forwards take
    /// the tower rows of `vision` for the image pads in their rows, and its
    /// attention layers rotate every row at the request's positions, rows
    /// inside its M-RoPE table at their `(t, h, w)` positions and rows past
    /// it at `index + delta` (Python's `vision_rope` scope over every trunk
    /// forward of the request). A restored cache starts as text.
    pub fn set_vision(&mut self, vision: Option<Rc<VisionPrompt>>) {
        for layer in &mut self.layers {
            layer.kv.vision.clone_from(&vision);
        }
        self.vision = vision;
    }

    /// The image request's state, when [`Cache::set_vision`] gave one.
    #[must_use]
    pub fn vision(&self) -> Option<&Rc<VisionPrompt>> {
        self.vision.as_ref()
    }

    /// Tokens the attention layers have seen.
    #[must_use]
    pub fn offset(&self) -> i32 {
        self.layers.iter().map(|l| l.kv.offset).max().unwrap_or(0)
    }

    /// Have the next forwards keep what [`Model::commit`] needs to keep only
    /// a prefix of their rows (a verify); `false` stops it.
    pub fn set_capture(&mut self, on: bool) {
        for layer in &mut self.layers {
            layer.set_capture(on);
        }
    }

    /// Whether this cache was prepared for a fixed-capacity dense verify
    /// ([`Model::prepare_fixed_dense`]).
    #[must_use]
    pub const fn fixed_dense(&self) -> bool {
        self.fixed_dense
    }

    /// Whether the next forwards capture for a commit ([`Cache::set_capture`]):
    /// the forward is a verify.
    #[must_use]
    pub fn capturing(&self) -> bool {
        self.layers.first().is_some_and(|layer| layer.gdn.capture)
    }

    /// Every array the cache holds, to evaluate with others.
    pub fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layers.iter().flat_map(LayerCache::arrays)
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

/// `embedded` (`[batch, rows, hidden]`) with each batch row's image pad rows
/// replaced by their tower rows (`_splice_rows_into_embedded`): batch row `b`
/// holds the rows from sequence index `rows[b].1` of a sequence with image
/// state `rows[b].0`. Unchanged when no pad falls in the rows.
fn spliced(embedded: Array, rows: &[(Option<&VisionPrompt>, i32)]) -> Result<Array> {
    if rows.iter().all(|(vision, _)| vision.is_none()) {
        return Ok(embedded);
    }
    let mut out = Vec::with_capacity(rows.len());
    let mut changed = false;
    for (index, &(vision, start)) in rows.iter().enumerate() {
        let batch =
            i32::try_from(index).map_err(|_| Error::Config(format!("batch row {index}")))?;
        let row = embedded.index(batch);
        match vision
            .map(|vision| vision.splice(&row, start))
            .transpose()?
            .flatten()
        {
            Some(spliced) => {
                changed = true;
                out.push(spliced);
            }
            None => out.push(row),
        }
    }
    if changed {
        Ok(stack(&out, 0)?)
    } else {
        Ok(embedded)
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

/// The most positions (batch rows times rows each) a forward may have for it
/// to advise its n-gram table rows at its start: decode steps, verify rows,
/// batched decode and MTP rounds, and a short prompt's only prefill chunk.
/// A longer forward is a prefill chunk, whose rows the lane prefetched a chunk
/// ahead on a worker thread ([`Model::prefetch_ple`]); advising them again on
/// the engine thread would cost about 0.3 µs a page.
const DECODE_PREFETCH_MAX_POSITIONS: usize = 64;

/// The Qwen4-35B-A3B text model.
pub struct Model {
    config: Config,
    embed: Embedding,
    layers: Vec<Rc<Layer>>,
    final_mixer: GatedResidual,
    lm_head: QuantizedLinear,
    rope: Rope,
    table: Option<NgramTable>,
    mtp: Option<MtpHead>,
    /// The compact vocabulary the MTP head drafts from, where the pack's `lm_head` has one.
    draft_vocab: Option<DraftVocab>,
    drafter: Option<BlockDrafter>,
    /// Whether a short forward advises its table rows first
    /// ([`Model::set_decode_prefetch`]).
    decode_prefetch: bool,
    /// The exact fusions the model was laid out for, kept for the MTP head.
    glue: Glue,
    /// Whether the trunk's hyper-connections carry S-Mode's 8-bit verify
    /// packs ([`crate::hc_q8`]).
    hc_q8: bool,
    /// The whole-verify replay site, when the switch asked for one.
    whole: Option<whole::WholeVerify>,
    /// The opt-in compiled-GDN runs, when `MTPLX_COMPILED_GDN` /
    /// `MTPLX_QWEN4EXP_COMPILE` enabled the lane at load.
    compiled_gdn: Option<compiled_gdn::CompiledGdn>,
}

/// The caches one forward reads and writes: one sequence's, or one new row
/// of each of several lanes (batch = lanes, in order).
enum Caches<'a, 'b> {
    One(&'a mut Cache),
    Lanes(&'a mut [&'b mut Cache]),
}

impl Caches<'_, '_> {
    /// Whether the forward is a verify: its caches capture for a commit
    /// (every lane's, for lanes).
    fn capturing(&self) -> bool {
        match self {
            Self::One(cache) => cache.capturing(),
            Self::Lanes(lanes) => !lanes.is_empty() && lanes.iter().all(|lane| lane.capturing()),
        }
    }

    /// The layers a sequence's cache holds.
    fn layers(&self) -> usize {
        match self {
            Self::One(cache) => cache.layers.len(),
            Self::Lanes(lanes) => lanes.first().map_or(0, |cache| cache.layers.len()),
        }
    }
}

/// Whether a forward of `positions` rows in all (batch times rows) takes
/// S-Mode's 8-bit verify read ([`crate::hc_q8`]): the model carries the packs
/// (`hc_q8`), the forward is a verify (`capturing`), and it has 2 to 16 rows.
/// A one-row forward, a batched one-token decode (which does not capture), a
/// prefill and the MTP head keep the bf16 read.
fn verify_lane(hc_q8: bool, capturing: bool, positions: usize) -> bool {
    hc_q8
        && capturing
        && i32::try_from(positions)
            .is_ok_and(|rows| (hc_q8::MIN_VERIFY_ROWS..=hc_q8::MAX_ROWS).contains(&rows))
}

/// Production 3.1's qproduct lane on the wide target head, for the widths
/// its speed fence keeps. The same switch lets `QuantizedLinear::forward`
/// take the fenced trunk-projection qproduct lane; this is the wide-head
/// fence.
const FREE_QPRODUCT: &str = "MTPLX_RS_FREE_QPRODUCT";
static FREE_QPRODUCT_ON: OnceLock<bool> = OnceLock::new();

fn free_qproduct() -> bool {
    *FREE_QPRODUCT_ON.get_or_init(|| {
        crate::recurrence::switch_on(std::env::var(FREE_QPRODUCT).ok().as_deref(), false)
    })
}

/// [`Caches`] at one layer.
enum LayerCaches<'a, 'b> {
    One(&'a mut LayerCache),
    Lanes(&'a mut [&'b mut LayerCache]),
}

/// What [`Model::load`] left out of the pack, for a load report.
pub struct LoadReport {
    /// Tensors of the shards the model does not read.
    pub unused: Vec<String>,
}

impl Model {
    /// Load the text model of the pack at `pack` with the exact fusions
    /// measured for its weights on this Mac ([`Glue::measured`]).
    ///
    /// # Errors
    ///
    /// Fails when the config or a tensor is missing, or for an architecture
    /// phase 1 does not serve.
    pub fn load(pack: &Path) -> Result<(Self, LoadReport)> {
        Self::load_with(pack, Glue::measured)
    }

    /// Load the text model of the pack at `pack`, laid out for the exact
    /// fusions `glue` picks from the pack's weight dtype (its embedding
    /// scales'); the rest keep the stock tensors and spelling. With S-Mode's
    /// `MTPLX_QWEN4_HC_VERIFY_Q8` on ([`crate::hc_q8::enabled`]), the trunk's
    /// hyper-connections and final mixer also get 8-bit verify packs.
    ///
    /// # Errors
    ///
    /// As [`Model::load`].
    pub fn load_with(pack: &Path, glue: impl FnOnce(Dtype) -> Glue) -> Result<(Self, LoadReport)> {
        let config = Config::read(pack)?;
        if config.text.tie_word_embeddings {
            return Err(Error::Unsupported("tied word embeddings".into()));
        }
        let whole_enabled = whole::enabled();
        if whole_enabled && LaunchReplay::enabled() {
            return Err(Error::Unsupported(
                "MTPLX_RS_WHOLE_VERIFY and MTPLX_RS_LAUNCH_REPLAY cannot both be on".into(),
            ));
        }
        let recorder = if whole_enabled {
            Some(mtplx_replay::Recorder::install()?)
        } else {
            LaunchReplay::recorder()?
        };
        let text = config.text.clone();
        let mut weights = Weights::load(pack, config.clone())?;
        let embed = Embedding(weights.quantized("model.embed_tokens")?);
        let glue = glue(embed.0.scales.dtype());
        let hc_q8 = hc_q8::enabled();
        let hyper = |weights: &mut Weights, module: &str, with_inject: bool| {
            GatedResidual::load(weights, module, with_inject, glue.has(Fusion::Hyper), hc_q8)
        };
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
                    glue.has(Fusion::Gdn),
                )?),
                LayerType::FullAttention => Mixer::Full(Attention::load(
                    &mut weights,
                    &format!("{base}.self_attn"),
                    glue.has(Fusion::Attention),
                )?),
            };
            let ple = if text.has_ple(index) {
                Some(Ple::load(&mut weights, &format!("{base}.ple"))?)
            } else {
                None
            };
            let replay = if LaunchReplay::enabled() {
                recorder.map(|recorder| LayerReplay::new(recorder, index))
            } else {
                None
            };
            layers.push(Rc::new(Layer {
                ple,
                attn_hc: hyper(&mut weights, &format!("{base}.attn_hyper_connection"), true)?,
                mixer,
                mlp_hc: hyper(&mut weights, &format!("{base}.mlp_hyper_connection"), true)?,
                moe: SparseMoe::load(
                    &mut weights,
                    &format!("{base}.mlp"),
                    glue.has(Fusion::MoeJoin),
                    glue.has(Fusion::MoeRenorm),
                )?,
                replay,
            }));
        }
        let final_mixer = hyper(&mut weights, "model.hyper_connection_mixer", false)?;
        let hc_q8 = final_mixer.has_verify_pack()
            && layers
                .iter()
                .all(|layer| layer.attn_hc.has_verify_pack() && layer.mlp_hc.has_verify_pack());
        let lm_head = weights.quantized("lm_head")?;
        let rope = Rope::new(
            text.rope_parameters.rope_theta,
            &text.rope_parameters.rope_type,
            text.rotary_dim(),
        )?
        .tabled(glue.has(Fusion::Attention))
        .with_mrope(
            &text.rope_parameters.mrope_section,
            text.rope_parameters.mrope_interleaved,
        );
        let table = if layers.iter().any(|l| l.ple.is_some()) {
            Some(NgramTable::open(pack)?)
        } else {
            None
        };
        let report = LoadReport {
            unused: weights.leftover(),
        };
        let whole = if whole_enabled {
            recorder.map(whole::WholeVerify::new)
        } else {
            None
        };
        let compiled_gdn = if compiled_gdn::enabled() {
            Some(compiled_gdn::CompiledGdn::new(&layers))
        } else {
            None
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
                mtp: None,
                draft_vocab: None,
                drafter: None,
                decode_prefetch: true,
                glue,
                hc_q8,
                whole,
                compiled_gdn,
            },
            report,
        ))
    }

    /// Load the pack's MTP head (`mtp.safetensors`) next to the model, as
    /// `Model.attach_mtp` does; return the names of the head's tensors it
    /// does not read.
    ///
    /// # Errors
    ///
    /// Fails when the pack has no head or its contract is one this port
    /// does not serve.
    pub fn attach_mtp(&mut self, pack: &Path) -> Result<Vec<String>> {
        let (head, unused) = MtpHead::load(pack, self.config.clone(), self.glue)?;
        self.mtp = Some(head);
        self.cut_draft_vocab()?;
        Ok(unused)
    }

    /// The reduced vocabulary both drafters score on, cut once.
    fn cut_draft_vocab(&mut self) -> Result<()> {
        if self.draft_vocab.is_none() {
            self.draft_vocab = DraftVocab::cut(&self.lm_head)?;
        }
        Ok(())
    }

    /// What the draft head installed for drafting reports: the original and
    /// draft-only layouts, FRSPEC's compact table, and the port's identity
    /// over the installed rows. `None` until a drafter has cut the head.
    #[must_use]
    pub fn draft_head_receipt(&self) -> Option<&crate::draft_head::DraftHeadReceipt> {
        self.draft_vocab.as_ref().map(DraftVocab::receipt)
    }

    /// Whether the model rotates image rows at three-axis M-RoPE positions
    /// (the pack's `mrope_section` fits its rotated pairs).
    #[must_use]
    pub fn rope_has_mrope(&self) -> bool {
        self.rope.has_mrope()
    }

    /// Whether the MTP head is loaded.
    #[must_use]
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Start reading from disk, on a worker thread, the n-gram table rows a
    /// forward of `chunk` after the tokens `before` gathers. The prefetch is
    /// a hint: it changes no output.
    pub fn prefetch_ple(&self, before: &[i64], chunk: &[i64]) {
        let Some(table) = self.table.as_ref() else {
            return;
        };
        if chunk.is_empty() {
            return;
        }
        let ids: Vec<i64> = self
            .layers
            .iter()
            .filter_map(|layer| layer.ple.as_ref())
            .flat_map(|ple| ple.prefetch_ids(before, chunk))
            .collect();
        table.prefetch(&ids);
    }

    /// Whether a forward of at most 64 positions (a decode step, a verify, a
    /// batched round) first asks the kernel for every n-gram table row its
    /// PLE layers will gather, all at once. On from load; the advice is a
    /// hint that changes no output.
    pub fn set_decode_prefetch(&mut self, on: bool) {
        self.decode_prefetch = on;
    }

    /// Ask the kernel, now, for every n-gram table row this forward's PLE
    /// layers will gather: for each batch row, its cache's last
    /// `ngram_size - 1` ids (`eos` for a fresh cache, as the gather pads)
    /// and the new ids, through each PLE layer's hash. A decode step on the
    /// Qwen4 packs (one PLE layer, 8 heads, bigrams and trigrams) gathers 16
    /// rows, each in three tensors: asked for at once, their pages are read
    /// side by side, where the gather alone faults them in one at a time.
    fn advise_ple(&self, ids: &[Vec<i64>], caches: &Caches<'_, '_>) {
        let Some(table) = self.table.as_ref() else {
            return;
        };
        let mut rows = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let Some(ple) = layer.ple.as_ref() else {
                continue;
            };
            for (batch_row, new) in ids.iter().enumerate() {
                let history = match caches {
                    Caches::One(cache) => cache
                        .layers
                        .get(index)
                        .and_then(|layer| layer.ple.history.as_ref())
                        .and_then(|history| history.get(batch_row)),
                    Caches::Lanes(lanes) => lanes
                        .get(batch_row)
                        .and_then(|cache| cache.layers.get(index))
                        .and_then(|layer| layer.ple.history.as_ref())
                        .and_then(|history| history.first()),
                };
                rows.extend(ple.prefetch_ids(history.map_or(&[][..], Vec::as_slice), new));
            }
        }
        table.advise(&rows);
    }

    /// The QSA indexers loaded: how many full-attention layers of the trunk
    /// have one, out of how many there are, and whether the MTP head's
    /// attention has one (`None` while no head is loaded).
    #[must_use]
    pub fn qsa_indexers(&self) -> (usize, usize, Option<bool>) {
        let indexed =
            |mixer: &Mixer| matches!(mixer, Mixer::Full(attention) if attention.has_indexer());
        let full = self
            .layers
            .iter()
            .filter(|layer| matches!(layer.mixer, Mixer::Full(_)))
            .count();
        let trunk = self
            .layers
            .iter()
            .filter(|layer| indexed(&layer.mixer))
            .count();
        let head = self.mtp.as_ref().map(|head| indexed(&head.layer.mixer));
        (trunk, full, head)
    }

    /// Check the chunked-WY recurrence lane for this trunk's geometry before
    /// the first request, as Python's prefill warm-up does
    /// ([`crate::recurrence::warm_up`]); `wide` is checked on its first
    /// eligible forward. Returns the verdicts made; a lane serves only
    /// geometries that passed.
    ///
    /// # Errors
    ///
    /// Fails when MLX fails.
    pub fn warm_recurrence(&self) -> Result<Vec<crate::recurrence::Verdict>> {
        let mut geometries: Vec<_> = self
            .layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Linear(gdn) => Some(gdn.recurrence_geometry()),
                Mixer::Full(_) => None,
            })
            .collect();
        geometries.dedup();
        let mut made = Vec::new();
        for (geometry, dtype) in geometries {
            made.extend(crate::recurrence::warm_up(geometry, dtype)?);
        }
        Ok(made)
    }

    /// Load the pack's `DFlash2` block drafter (`block_drafter/`), quantized as
    /// the Python server loads it.
    ///
    /// # Errors
    ///
    /// Fails when the pack has no drafter, or one whose shape does not fit
    /// this trunk.
    pub fn attach_block_drafter(&mut self, pack: &Path) -> Result<()> {
        let drafter = BlockDrafter::load(&pack.join("block_drafter"))?;
        let text = &self.config.text;
        if drafter.spec.hidden != text.hidden_size {
            return Err(Error::Config(format!(
                "the drafter is {} wide; the trunk is {}",
                drafter.spec.hidden, text.hidden_size
            )));
        }
        if let Some(layer) = drafter
            .spec
            .tap_layers
            .iter()
            .find(|&&layer| layer >= text.num_hidden_layers)
        {
            return Err(Error::Config(format!(
                "the drafter taps layer {layer} of {}",
                text.num_hidden_layers
            )));
        }
        self.drafter = Some(drafter);
        self.cut_draft_vocab()
    }

    /// The block drafter's block size, when it is loaded.
    #[must_use]
    pub fn block_size(&self) -> Option<usize> {
        self.drafter.as_ref().map(|d| d.spec.block_size)
    }

    /// The loaded block drafter's live parameter bytes, weights only (the ring
    /// KV is separate).
    #[must_use]
    pub fn block_drafter_resident_bytes(&self) -> Option<u64> {
        self.drafter.as_ref().map(BlockDrafter::resident_bytes)
    }

    fn drafter(&self) -> Result<&BlockDrafter> {
        self.drafter
            .as_ref()
            .ok_or_else(|| Error::Config("the block drafter is not loaded".into()))
    }

    /// An empty drafter context for one generation.
    ///
    /// # Errors
    ///
    /// Fails without a loaded drafter.
    pub fn new_draft_ring(&self) -> Result<DraftRing> {
        Ok(self.drafter()?.new_ring())
    }

    /// Give the drafter the taps (from [`Model::forward_tapped`]) of the
    /// committed positions `position ..`.
    ///
    /// # Errors
    ///
    /// Fails without a loaded drafter, when `position` is not where the ring
    /// ends, or when MLX fails.
    pub fn block_observe(&self, ring: &mut DraftRing, taps: &Array, position: i32) -> Result<()> {
        self.drafter()?.observe(ring, taps, position)
    }

    /// Propose up to `drafts` tokens after `anchor`, which sits at `ring.end()`,
    /// and wait for them.
    ///
    /// # Errors
    ///
    /// Fails without a loaded drafter, or when MLX fails.
    pub fn block_propose(&self, ring: &DraftRing, anchor: i64, drafts: usize) -> Result<Vec<i64>> {
        let scored = self.block_score(ring, anchor, drafts)?;
        self.drafter()?.select(&scored, anchor)
    }

    /// The same proposal drawn by sampling, for a chain round: return the
    /// drafts and one `q` row per draft, under the draft sampler's temperature.
    ///
    /// # Errors
    ///
    /// As [`Model::block_propose`].
    pub fn block_propose_sampled(
        &self,
        ring: &DraftRing,
        anchor: i64,
        drafts: usize,
        temperature: f64,
        uniform: &mut dyn FnMut() -> f64,
    ) -> Result<(Vec<i64>, Vec<DraftRow>)> {
        let scored = self.block_score(ring, anchor, drafts)?;
        self.drafter()?
            .select_sampled(&scored, anchor, temperature, uniform)
    }

    /// The drafter's head rows and their logits for a block anchored on
    /// `anchor`: the shared part of proposing, greedy or sampled.
    ///
    /// Scores `drafts` rows, not always the drafter's whole block. The proposal
    /// cost was measured flat in the served width -- 3.640 / 3.645 / 3.639 ms a
    /// round at widths 2 / 4 / 6 -- because this call sized itself from
    /// `spec.block_size` and `lane.rs` truncated the drafts afterwards, so a
    /// narrow round paid for rows it threw away.
    ///
    /// Shortening the block is bit-identical rather than a rounding trade:
    /// `Drafter::context` (`block.rs:680-707`) masks the block causally
    /// (`sees_block = le(block_i, block_j)`), so row *r* attends only to rows at
    /// or before it and dropping trailing rows cannot alter a surviving row.
    /// Clamped to `block_size - 1`, so a request wider than the drafter still
    /// gets exactly the rows it used to and the draft count is unchanged.
    fn block_score(&self, ring: &DraftRing, anchor: i64, drafts: usize) -> Result<Scored<'_>> {
        let drafter = self.drafter()?;
        let size = drafter.spec.block_size;
        let drafts = drafts.min(size - 1).max(1);
        let mut ids = vec![drafter.spec.mask_token; drafter.block_rows(drafts + 1)];
        ids[0] = anchor;
        let flat: Vec<i32> = ids
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| Error::Config(format!("token id {id}"))))
            .collect::<Result<_>>()?;
        let count = |n: usize| i32::try_from(n).map_err(|_| Error::Config(format!("block {n}")));
        let embedded = self
            .embed
            .forward(&Array::from_slice(&flat, &[1, count(ids.len())?]))?;
        // Python wraps the block drafter's projections and draft head in
        // `_quantized_linear_call`, and only those: target embed, prefill and
        // verify keep their own lanes. The scope covers the drafter's rows and
        // the head's scoring, after the target embedding.
        let _nax_q4 = mtplx_mlx::NaxQ4Draft::enter();
        let rows = drafter.rows(ring, &embedded)?.index((..count(drafts)?, ..));
        // `TargetHead.logits`: the rows in the head's dtype.
        let head_dtype = self.lm_head.scales.dtype();
        let head_rows = if rows.dtype() == head_dtype {
            rows.clone()
        } else {
            rows.as_dtype(head_dtype)?
        };
        let vocab = self
            .draft_vocab
            .as_ref()
            .filter(|_| Fused::DraftHead.enabled());
        let logits = match vocab {
            Some(vocab) => vocab.logits(&head_rows)?,
            None => self.head_forward(&head_rows)?,
        };
        Ok(Scored {
            rows,
            logits,
            tokens: vocab.map(DraftVocab::table),
        })
    }

    /// `TextModel.mtp_forward`: run the head over `widened` (`[1, S, hc *
    /// hidden]`, the trunk's stream after its last layer at positions `t`)
    /// and `tokens` (`[1, S]` int32, the tokens at `t + 1`), appending `S`
    /// rows to `cache` (a fresh one is `MtpCache::default()`). Return the
    /// head's stream before the mixer `[1, S, hc * hidden]`, which
    /// [`Model::mtp_pick`] and the next depth read.
    ///
    /// # Errors
    ///
    /// Fails without a loaded head, or when MLX rejects a shape.
    pub fn mtp_forward(
        &self,
        widened: &Array,
        tokens: &Array,
        cache: &mut MtpCache,
    ) -> Result<Array> {
        let head = self.mtp_head()?;
        // Row `r` pairs the trunk's row at `offset + r` with the token at
        // `offset + r + 1` (`spliced_embeddings_for_window`).
        let embedded = spliced(
            self.embed.forward(tokens)?,
            &[(cache.layer.kv.vision.as_deref(), cache.offset() + 1)],
        )?;
        let fused = head.fuse(widened, &embedded)?;
        let (stream, _) = self.layer_forward(
            &head.layer,
            fused,
            &[],
            false,
            LayerCaches::One(&mut cache.layer),
            &mut |_, _| {},
        )?;
        Ok(stream)
    }

    fn mtp_head(&self) -> Result<&MtpHead> {
        self.mtp
            .as_ref()
            .ok_or_else(|| Error::Config("the MTP head is not loaded".into()))
    }

    /// The token the head drafts at each row of `stream` (what
    /// [`Model::mtp_forward`] or [`Model::mtp_forward_lanes`] returned),
    /// `[batch, S]`: the best of the compact draft vocabulary, or of the
    /// whole one for a pack without it.
    ///
    /// # Errors
    ///
    /// Fails without a loaded head, or when MLX rejects a shape.
    pub fn mtp_pick(&self, stream: &Array) -> Result<Array> {
        let read = self.mtp_head()?.mixer.mix_only(stream)?;
        match &self.draft_vocab {
            Some(vocab) => vocab.tokens(&argmax_axis(vocab.logits(&read)?, -1, None)?),
            None => Ok(argmax_axis(self.head_forward(&read)?, -1, None)?),
        }
    }

    /// What the head proposes at the one row of `stream` under `law`, over the vocabulary [`Model::mtp_pick`]
    /// picks from, with a token drawn by `uniform`.
    ///
    /// # Errors
    ///
    /// Fails without a loaded head, for more than one row, or when MLX rejects a shape.
    pub fn mtp_draw(&self, stream: &Array, law: Law, uniform: f32) -> Result<Ranked> {
        let read = self.mtp_head()?.mixer.mix_only(stream)?;
        match &self.draft_vocab {
            Some(vocab) => {
                ranked::rank(&vocab.logits(&read)?, Some(vocab.table()), law, &[uniform])
            }
            None => ranked::rank(&self.head_forward(&read)?, None, law, &[uniform]),
        }
    }

    /// [`Model::mtp_forward`] over one row of each lane: `widened` is
    /// `[lanes, 1, hc * hidden]` and `tokens` `[lanes, 1]`, batch row `b`
    /// lane `b`, whose head cache is `caches[b]`. Each lane's row goes to its
    /// own head cache and attends over its own rows only. Return the head's
    /// stream `[lanes, 1, hc * hidden]`.
    ///
    /// # Errors
    ///
    /// Fails without a loaded head, for other than one row per lane, or when
    /// MLX rejects a shape.
    pub fn mtp_forward_lanes(
        &self,
        widened: &Array,
        tokens: &Array,
        caches: &mut [&mut MtpCache],
    ) -> Result<Array> {
        let head = self.mtp_head()?;
        let lanes = usize::try_from(widened.shape()[0]).ok();
        if lanes != Some(caches.len()) || widened.shape()[1] != 1 {
            return Err(Error::Config(format!(
                "a lanes head forward takes one row per lane: {:?} for {} lanes",
                widened.shape(),
                caches.len()
            )));
        }
        let embedded = spliced(
            self.embed.forward(tokens)?,
            &caches
                .iter()
                .map(|cache| (cache.layer.kv.vision.as_deref(), cache.offset() + 1))
                .collect::<Vec<_>>(),
        )?;
        let fused = head.fuse(widened, &embedded)?;
        let mut layers: Vec<&mut LayerCache> =
            caches.iter_mut().map(|cache| &mut cache.layer).collect();
        let (stream, _) = self.layer_forward(
            &head.layer,
            fused,
            &[],
            false,
            LayerCaches::Lanes(&mut layers),
            &mut |_, _| {},
        )?;
        Ok(stream)
    }

    /// Keep the first `keep` of the `verified` rows the last forward added to
    /// `cache` and forget the others (`commit_verified_window`): attention
    /// rows are trimmed, and the GDN and PLE states are rebuilt from what
    /// the forward captured (see [`Cache::set_capture`]). Capturing stops.
    ///
    /// # Errors
    ///
    /// Fails when `keep` is not in `1..=verified`, or when MLX fails.
    pub fn commit(&self, cache: &mut Cache, keep: i32, verified: i32) -> Result<()> {
        if keep < 1 || keep > verified {
            return Err(Error::Config(format!(
                "commit {keep} of {verified} verified rows"
            )));
        }
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            match &layer.mixer {
                Mixer::Linear(gdn) => gdn.commit(&mut layer_cache.gdn, keep)?,
                Mixer::Full(_) => {
                    layer_cache.kv.trim(verified - keep);
                }
            }
            if let Some(ple) = &layer.ple {
                ple.commit(&mut layer_cache.ple, keep)?;
            }
            layer_cache.set_capture(false);
        }
        Ok(())
    }

    /// The exact fusions the model was laid out for.
    #[must_use]
    pub const fn glue(&self) -> Glue {
        self.glue
    }

    /// Whether verify forwards of 2 to 16 rows take S-Mode's 8-bit
    /// hyper-connection read ([`crate::hc_q8`]): its switch was on at load
    /// and every trunk module got a pack. Lossy, and not row-stable.
    #[must_use]
    pub const fn hc_verify_q8(&self) -> bool {
        self.hc_q8
    }

    /// What the compiled-GDN lane has planned, proven, served and fallen back
    /// on, or `None` when the lane was not enabled at load.
    #[must_use]
    pub fn compiled_gdn_report(&self) -> Option<compiled_gdn::Report> {
        self.compiled_gdn
            .as_ref()
            .map(compiled_gdn::CompiledGdn::report)
    }

    /// What launch replay has recorded and refused, or `None` for a model loaded without it ([`LaunchReplay`]).
    #[must_use]
    pub fn replay_report(&self) -> Option<ReplayReport> {
        let mut report = ReplayReport::default();
        let mut any = false;
        if let Some(whole) = &self.whole {
            whole.report(&mut report);
            any = true;
        }
        let mut layers = self
            .layers
            .iter()
            .filter_map(|layer| layer.replay.as_ref())
            .peekable();
        if layers.peek().is_some() {
            any = true;
            layers.for_each(|layer| layer.report(&mut report));
        }
        any.then_some(report)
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
            vision: None,
            fixed_dense: false,
        }
    }

    /// Prepare `cache` for a fixed-capacity dense verify: every attention
    /// layer's KV buffers are grown to `capacity` once and the QSA indexer is
    /// left alone for the rest of the request. Only a request whose prompt and
    /// generation fit in the dense budget may take this lane; the caller
    /// computes the capacity from the request's last position.
    ///
    /// # Errors
    ///
    /// Fails when the dense verify kernel is off, when the cache has not
    /// prefilled, or when MLX rejects the reserved buffers.
    pub fn prepare_fixed_dense(&self, cache: &mut Cache, capacity: i32) -> Result<()> {
        if !crate::qsa_dense::enabled() {
            return Err(Error::Unsupported(
                "a fixed dense verify needs MTPLX_RS_QSA_DENSE_VERIFY".into(),
            ));
        }
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            if matches!(&layer.mixer, Mixer::Full(_)) {
                layer_cache.kv.reserve(capacity)?;
                layer_cache.kv.skip_qsa = true;
            }
        }
        cache.fixed_dense = true;
        Ok(())
    }

    /// Whether this model and process can serve the fixed dense verify lane.
    #[must_use]
    pub fn fixed_dense_supported(&self) -> bool {
        whole::fixed_requested()
            && crate::qsa_dense::enabled()
            && self.layers.iter().all(|layer| match &layer.mixer {
                Mixer::Full(attention) => attention.fixed_dense_geometry(),
                Mixer::Linear(_) => true,
            })
    }

    /// Set the live position a prepared fixed-capacity dense verify writes at
    /// and reads its dense attention over.
    ///
    /// # Errors
    ///
    /// Fails when the cache was not prepared with [`Model::prepare_fixed_dense`].
    pub fn set_fixed_dense_position(&self, cache: &mut Cache, position: i32) -> Result<()> {
        if !cache.fixed_dense {
            return Err(Error::Config(
                "a fixed position on a cache not prepared for one".into(),
            ));
        }
        let position = Array::from_slice(&[position], &[1]);
        self.set_fixed_dense_position_array(cache, &position);
        Ok(())
    }

    /// [`Model::set_fixed_dense_position`] with the position already an array
    /// input, as a whole-verify replay passes it.
    pub(crate) fn set_fixed_dense_position_array(&self, cache: &mut Cache, position: &Array) {
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            if matches!(&layer.mixer, Mixer::Full(_)) {
                layer_cache.kv.fixed = Some(position.clone());
            }
        }
    }

    /// One forward over `ids` (`[batch][rows]`), updating `cache`.
    ///
    /// With `logits_keep` the logits `[B, keep, vocab]` of the last `keep`
    /// rows come back; without it only the cache moves (`emit_logits=False`).
    ///
    /// # Errors
    ///
    /// Fails for ragged batches, a batch of more than one sequence (the QSA
    /// indexers keep one sequence per cache), or when MLX fails.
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
        Ok(self
            .run(ids, &mut Caches::One(cache), logits_keep, observe, &[])?
            .logits)
    }

    /// One forward over one new token of each lane: `ids[b]` follows what
    /// `caches[b]` holds. Return the logits `[lanes, 1, vocab]`, row `b` lane
    /// `b`'s.
    ///
    /// Row-wise work (embedding, hyper-connections, projections, experts,
    /// head) runs over every lane at once. Each lane's GDN and PLE states are
    /// stacked along the batch axis for the layer's forward and split back
    /// after it; each lane's attention writes and reads only its own keys.
    /// Under [`mtplx_mlx::RowStable`] it is built so that every row's logits
    /// equal its lane's own [`Model::forward`] of that token, bit for bit
    /// (`mtplx-rs concurrency` checks the tokens on a pack).
    ///
    /// # Errors
    ///
    /// Fails for no lanes, `ids` and `caches` of other lengths, a lane that
    /// has not prefilled, a mix of lanes capturing for a commit and lanes
    /// not, or when MLX fails.
    pub fn forward_lanes(&self, ids: &[i64], caches: &mut [&mut Cache]) -> Result<Array> {
        let rows: Vec<Vec<i64>> = ids.iter().map(|&id| vec![id]).collect();
        Ok(self.verify_lanes(&rows, caches)?.0)
    }

    /// One forward over `rows[b]`, new rows of lane `b` after what
    /// `caches[b]` holds, every lane the same number of rows (pad a shorter
    /// lane after its real rows and commit only those). Return the logits
    /// `[lanes, rows, vocab]` and the trunk's stream `[lanes, rows, hc *
    /// hidden]` the MTP head reads, lane `b`'s at batch row `b`. The lanes
    /// run as in [`Model::forward_lanes`]; a lane whose cache captures (see
    /// [`Cache::set_capture`]) keeps what [`Model::commit`] needs, and every
    /// lane must capture or none.
    ///
    /// # Errors
    ///
    /// As [`Model::forward_lanes`], and for rows of different lengths.
    pub fn verify_lanes(
        &self,
        rows: &[Vec<i64>],
        caches: &mut [&mut Cache],
    ) -> Result<(Array, Array)> {
        let width = rows.first().map_or(0, Vec::len);
        if rows.is_empty()
            || rows.len() != caches.len()
            || width == 0
            || rows.iter().any(|lane| lane.len() != width)
        {
            return Err(Error::Config(format!(
                "a lanes forward takes as many rows for each of {} lanes: got {:?}",
                caches.len(),
                rows.iter().map(Vec::len).collect::<Vec<_>>()
            )));
        }
        let keep = i32::try_from(width).map_err(|_| Error::Config(format!("{width} rows")))?;
        let pass = self.run(
            rows,
            &mut Caches::Lanes(caches),
            Some(keep),
            &mut |_, _| {},
            &[],
        )?;
        let logits = pass
            .logits
            .ok_or_else(|| Error::Config("the lanes forward returned no logits".into()))?;
        Ok((logits, pass.hidden))
    }

    /// [`Model::forward`] that also returns the widened stream after the last
    /// layer, `[B, S, hc * hidden]` before the final mixer: the hidden the
    /// MTP head reads (`return_hidden=True`).
    ///
    /// # Errors
    ///
    /// As [`Model::forward`].
    pub fn forward_hidden(
        &self,
        ids: &[Vec<i64>],
        cache: &mut Cache,
        logits_keep: Option<i32>,
    ) -> Result<(Option<Array>, Array)> {
        self.forward_hidden_observed(ids, cache, logits_keep, &mut |_, _| {})
    }

    /// [`Model::forward_hidden`], handing `observe` what
    /// [`Model::forward_observed`] hands it.
    ///
    /// # Errors
    ///
    /// As [`Model::forward`].
    pub fn forward_hidden_observed(
        &self,
        ids: &[Vec<i64>],
        cache: &mut Cache,
        logits_keep: Option<i32>,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(Option<Array>, Array)> {
        let pass = self.run(ids, &mut Caches::One(cache), logits_keep, observe, &[])?;
        Ok((pass.logits, pass.hidden))
    }

    /// [`Model::forward`] that also returns the block drafter's taps of
    /// every row, `[B, S, taps * hidden]`: for each tap layer, in the
    /// drafter's order, the mixed attention input of the layer after it (the
    /// final mixer's read after the last layer), as `taps["_reduced"]` asks.
    ///
    /// # Errors
    ///
    /// Fails without a loaded drafter, or as [`Model::forward`].
    pub fn forward_tapped(
        &self,
        ids: &[Vec<i64>],
        cache: &mut Cache,
        logits_keep: Option<i32>,
    ) -> Result<(Option<Array>, Array)> {
        let drafter = self.drafter()?;
        if let Some(whole) = &self.whole {
            if let Some(found) =
                whole.forward(self, ids, cache, logits_keep, &drafter.spec.tap_layers)?
            {
                return Ok(found);
            }
        }
        let pass = self.run(
            ids,
            &mut Caches::One(cache),
            logits_keep,
            &mut |_, _| {},
            &drafter.spec.tap_layers,
        )?;
        let taps = pass
            .taps
            .ok_or_else(|| Error::Config("the drafter has no tap layers".into()))?;
        Ok((pass.logits, taps))
    }

    /// The head's product over `x`, any leading shape: production 3.1's
    /// qproduct lane when its fence takes the wide head, MLX's product
    /// otherwise. Production wraps every call of the target head, the target
    /// verify and the block drafter's draft scoring alike, and fences it at
    /// 1-12 rows for Q8 with `k <= 3072`; the port's row-stable lane already
    /// speaks for greedy rows.
    fn head_forward(&self, x: &Array) -> Result<Array> {
        let head = &self.lm_head;
        if free_qproduct()
            && !mtplx_mlx::RowStable::active()
            && !mtplx_mlx::QuantizedRowStable::active()
        {
            let shape = x.shape();
            let (&hidden, lead) = shape
                .split_last()
                .ok_or_else(|| Error::Config("a head input needs a feature axis".into()))?;
            let count: i32 = lead.iter().product();
            if (1..=12).contains(&count)
                && head.bits == 8
                && head.group_size == 64
                && hidden <= 3072
                && head.weight.shape()[0] >= 131_072
                && x.dtype() == Dtype::Bfloat16
                && head.scales.dtype() == Dtype::Bfloat16
            {
                let flat = x.contiguous()?.reshape(&[count, hidden])?;
                let mut out = lead.to_vec();
                out.push(head.weight.shape()[0]);
                return Ok(mtplx_mlx::qproduct(&flat, head)?.reshape(&out)?);
            }
        }
        Ok(head.forward(x)?)
    }

    /// The target head over the last `keep` rows of `mixed`.
    fn target_logits(&self, mixed: &Array, keep: i32) -> Result<Array> {
        let total = mixed.shape()[1];
        let kept = mixed.index((.., (total - keep.max(1))..));
        self.head_forward(&kept)
    }

    fn run(
        &self,
        ids: &[Vec<i64>],
        caches: &mut Caches<'_, '_>,
        logits_keep: Option<i32>,
        observe: &mut dyn FnMut(&str, &Array),
        tap_layers: &[usize],
    ) -> Result<Pass> {
        self.run_inner(ids, None, true, caches, logits_keep, observe, tap_layers)
    }

    /// A verify forward that reads its token ids from `id_array` and builds
    /// its whole graph without launch-ahead evaluation, for whole-verify
    /// replay.
    fn run_whole(
        &self,
        ids: &[Vec<i64>],
        id_array: &Array,
        caches: &mut Caches<'_, '_>,
        logits_keep: Option<i32>,
        observe: &mut dyn FnMut(&str, &Array),
        tap_layers: &[usize],
    ) -> Result<Pass> {
        self.run_inner(
            ids,
            Some(id_array),
            false,
            caches,
            logits_keep,
            observe,
            tap_layers,
        )
    }

    fn run_inner(
        &self,
        ids: &[Vec<i64>],
        id_array: Option<&Array>,
        early_launch: bool,
        caches: &mut Caches<'_, '_>,
        logits_keep: Option<i32>,
        observe: &mut dyn FnMut(&str, &Array),
        tap_layers: &[usize],
    ) -> Result<Pass> {
        let batch = ids.len();
        let rows = ids.first().map_or(0, Vec::len);
        if rows == 0 || ids.iter().any(|r| r.len() != rows) {
            return Err(Error::Config(
                "forward needs a rectangular, non-empty batch".into(),
            ));
        }
        if self.decode_prefetch && batch * rows <= DECODE_PREFETCH_MAX_POSITIONS {
            self.advise_ple(ids, caches);
        }
        let q8 = verify_lane(self.hc_q8, caches.capturing(), batch * rows);
        let token_array = match id_array {
            Some(array) => array.clone(),
            None => {
                let flat: Vec<i32> = ids
                    .iter()
                    .flatten()
                    .map(|&id| {
                        i32::try_from(id).map_err(|_| Error::Config(format!("token id {id}")))
                    })
                    .collect::<Result<_>>()?;
                let shape = [
                    i32::try_from(batch).map_err(|_| Error::Config("batch".into()))?,
                    i32::try_from(rows).map_err(|_| Error::Config("rows".into()))?,
                ];
                Array::from_slice(&flat, &shape)
            }
        };
        // The INT8 KV lane serves the forwards that emit logits (decode steps
        // and verifies), never a prefill chunk.
        let _serving = kv_int8::Serving::enter(logits_keep.is_some());
        observe("input_ids", &token_array);
        let embedded = self.embed.forward(&token_array)?;
        let embedded = match caches {
            Caches::One(cache) => spliced(embedded, &[(cache.vision.as_deref(), cache.offset())])?,
            Caches::Lanes(lanes) => spliced(
                embedded,
                &lanes
                    .iter()
                    .map(|cache| (cache.vision.as_deref(), cache.offset()))
                    .collect::<Vec<_>>(),
            )?,
        };
        let mut hidden = tile(&embedded, &[1, 1, self.config.text.hc_count])?;
        observe("layer_in_0", &hidden);
        let mut tapped: Vec<(usize, Array)> = Vec::new();
        let early = if early_launch {
            Early::of(caches, batch * rows, logits_keep.is_some())
        } else {
            Early::Decode(0)
        };
        // Compiled GDN runs cover contiguous non-PLE linear layers at
        // 1..=4 rows / 1..=16 lanes without taps. A run keeps no per-layer
        // observer values; its final layer output is observed, and layers the
        // lane does not cover keep the per-layer events below.
        let compiled_eligible =
            early_launch && tap_layers.is_empty() && self.compiled_gdn.is_some();
        let mut index = 0;
        while index < self.layers.len() {
            if compiled_eligible {
                if let Some(compiled) = &self.compiled_gdn {
                    if let Some((next, last)) =
                        compiled.try_run(index, &hidden, caches, q8, rows, batch, tap_layers)
                    {
                        hidden = next;
                        observe(&format!("layer_{last:02}"), &hidden);
                        early.launch(last, &hidden, caches)?;
                        index = last + 1;
                        continue;
                    }
                }
            }
            let layer = &self.layers[index];
            let missing = || Error::Config(format!("a cache has no layer {index}"));
            let mut lane_layers: Vec<&mut LayerCache>;
            let layer_caches = match caches {
                Caches::One(cache) => {
                    LayerCaches::One(cache.layers.get_mut(index).ok_or_else(missing)?)
                }
                Caches::Lanes(lanes) => {
                    lane_layers = lanes
                        .iter_mut()
                        .map(|cache| cache.layers.get_mut(index).ok_or_else(missing))
                        .collect::<Result<_>>()?;
                    LayerCaches::Lanes(&mut lane_layers)
                }
            };
            let (next, mixed) =
                self.layer_forward(layer, hidden, ids, q8, layer_caches, &mut |name, array| {
                    observe(&format!("layer_{index:02}.{name}"), array);
                })?;
            if let Some(tap) = index.checked_sub(1).filter(|tap| tap_layers.contains(tap)) {
                tapped.push((tap, mixed));
            }
            hidden = next;
            observe(&format!("layer_{index:02}"), &hidden);
            early.launch(index, &hidden, caches)?;
            index += 1;
        }
        let last = self.layers.len().saturating_sub(1);
        let tap_last = tap_layers.contains(&last);
        let mixed = if !(logits_keep.is_some() || tap_last) {
            None
        } else if q8 {
            Some(self.final_mixer.verify_mix_only(&hidden)?)
        } else {
            Some(self.final_mixer.mix_only(&hidden)?)
        };
        if let (true, Some(mixed)) = (tap_last, &mixed) {
            tapped.push((last, mixed.clone()));
        }
        let taps = gather_taps(tap_layers, &tapped)?;
        let (Some(keep), Some(mixed)) = (logits_keep, mixed) else {
            return Ok(Pass {
                logits: None,
                hidden,
                taps,
            });
        };
        let logits = self.target_logits(&mixed, keep)?;
        observe("logits", &logits);
        Ok(Pass {
            logits: Some(logits),
            hidden,
            taps,
        })
    }

    /// One decoder layer; returns its output streams and the mixed input of
    /// its token mixer (the drafter's tap of the layer before). `observe` gets
    /// the token mixer's input and output (`mixer_in`, `mixer`), the expert
    /// block's (`moe_in`, `moe`) and what [`SparseMoe::forward_observed`]
    /// hands out; where [`SparseMoe::fused_write`] serves the call, the
    /// expert block's inner values never exist and only `moe_in` is handed
    /// out ([`mtplx_mlx::FusedExperts`] turns that off). With `q8` (a verify
    /// forward, [`verify_lane`]) both reads take S-Mode's 8-bit read, the
    /// attention block's write folded into the expert read; the layer's last
    /// write stays its own. A layer that replays ([`LaunchReplay`]) hands out
    /// none of them but an attention layer's `mixer_in`.
    fn layer_forward(
        &self,
        layer: &Layer,
        hidden: Array,
        ids: &[Vec<i64>],
        q8: bool,
        mut caches: LayerCaches<'_, '_>,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(Array, Array)> {
        let hidden = match (&layer.ple, &self.table, &mut caches) {
            (Some(ple), Some(table), LayerCaches::One(cache)) => {
                ple.forward(&hidden, ids, table, &mut cache.ple)?
            }
            (Some(ple), Some(table), LayerCaches::Lanes(lanes)) => {
                let mut stacked = PleCache::stack(lanes.iter().map(|lane| &lane.ple))?;
                let out = ple.forward(&hidden, ids, table, &mut stacked)?;
                stacked.split_into(lanes.iter_mut().map(|lane| &mut lane.ple))?;
                out
            }
            _ => hidden,
        };
        if let (Some(replay), Mixer::Linear(_), LayerCaches::One(cache)) =
            (&layer.replay, &layer.mixer, &mut caches)
        {
            let build = |hidden, gdn| {
                let mut cache = LayerCache {
                    gdn,
                    ..LayerCache::default()
                };
                let read = layer.read(hidden, q8)?;
                let block = self.mix(layer, &read.mixed, LayerCaches::One(&mut cache))?;
                let out = layer.rest(&read, &block, q8, &mut |_, _| {})?;
                Ok(((out, read.mixed), cache.gdn))
            };
            let weights = || layer.arrays();
            if let Some(out) = replay.whole(&hidden, q8, &mut cache.gdn, weights, build)? {
                return Ok(out);
            }
        }
        if let (Mixer::Full(attn), LayerCaches::One(cache)) = (&layer.mixer, &mut caches) {
            return self.attention_forward(layer, attn, hidden, q8, &mut cache.kv, observe);
        }
        let read = layer.read(hidden, q8)?;
        observe("mixer_in", &read.mixed);
        let block = self.mix(layer, &read.mixed, caches)?;
        observe("mixer", &block);
        let out = layer.rest(&read, &block, q8, observe)?;
        Ok((out, read.mixed))
    }

    /// An attention layer over one cache, in the attention's three steps
    /// ([`Attention::forward`]), of which the first and the last replay
    /// together with the layer's read and its expert block.
    fn attention_forward(
        &self,
        layer: &Layer,
        attn: &Attention,
        hidden: Array,
        q8: bool,
        cache: &mut KvCache,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(Array, Array)> {
        let replay = layer
            .replay
            .as_ref()
            .filter(|_| LaunchReplay::enabled() && cache.fixed.is_none());
        let (batch, rows) = (hidden.shape()[0], hidden.shape()[1]);
        let int8 = attn.int8_lane(batch, rows, hidden.dtype());
        let text = cache.vision.is_none();
        let start = cache.offset;
        let fixed = cache.fixed.clone();
        let tables = if fixed.is_none() {
            Some(
                self.rope
                    .chunk_cos_sin(cache.vision.as_deref(), cache.offset, rows)?,
            )
        } else {
            None
        };
        let enter = |hidden: Array, tables: &(Array, Array)| {
            let read = layer.read(hidden, q8)?;
            let entered = attn.enter(&read.mixed, tables, &self.rope, start, text)?;
            Ok((read, entered))
        };
        let weights = || layer.arrays();
        let replayed = match replay {
            Some(replay) => {
                let tables = tables
                    .as_ref()
                    .ok_or_else(|| Error::Config("an attention replay without tables".into()))?;
                replay.enter(&hidden, tables, q8, int8.is_some(), weights, enter)?
            }
            None => None,
        };
        let (read, entered) = match replayed {
            Some(entered) => entered,
            None => {
                if let Some(position) = &fixed {
                    let read = layer.read(hidden, q8)?;
                    let entered = attn.enter_with(
                        &read.mixed,
                        &self.rope,
                        Entering {
                            tables: None,
                            start,
                            text,
                            position: Some(position),
                            skip_qsa: cache.skip_qsa,
                        },
                    )?;
                    (read, entered)
                } else {
                    let tables = tables.as_ref().ok_or_else(|| {
                        Error::Config("an attention forward without tables".into())
                    })?;
                    enter(hidden, tables)?
                }
            }
        };
        observe("mixer_in", &read.mixed);
        let attended = attn.attend_cache(&entered, &self.rope, cache, int8, replay)?;
        let leave = |read: &Read, attended: &Attended| {
            layer.rest(read, &attn.leave(attended)?, q8, &mut |_, _| {})
        };
        let replayed = match replay {
            Some(replay) => replay.leave(&read, &attended, q8, weights, leave)?,
            None => None,
        };
        let out = if let Some(out) = replayed {
            out
        } else {
            let block = attn.leave(&attended)?;
            observe("mixer", &block);
            layer.rest(&read, &block, q8, observe)?
        };
        Ok((out, read.mixed))
    }

    /// The token mixer's output for its input `mixed`.
    fn mix(&self, layer: &Layer, mixed: &Array, mut caches: LayerCaches<'_, '_>) -> Result<Array> {
        Ok(match (&layer.mixer, &mut caches) {
            (Mixer::Linear(gdn), LayerCaches::One(cache)) => gdn.forward(mixed, &mut cache.gdn)?,
            (Mixer::Linear(gdn), LayerCaches::Lanes(lanes)) => {
                let mut stacked = GdnCache::stack(lanes.iter().map(|lane| &lane.gdn))?;
                let out = gdn.forward(mixed, &mut stacked)?;
                stacked.split_into(lanes.iter_mut().map(|lane| &mut lane.gdn))?;
                out
            }
            (Mixer::Full(attn), LayerCaches::One(cache)) => {
                attn.forward(mixed, &self.rope, &mut cache.kv)?
            }
            (Mixer::Full(attn), LayerCaches::Lanes(lanes)) => {
                let mut kvs: Vec<&mut KvCache> =
                    lanes.iter_mut().map(|lane| &mut lane.kv).collect();
                attn.forward_lanes(mixed, &self.rope, &mut kvs)?
            }
        })
    }
}

/// Which layers of a forward start on the GPU before the rest of it is built ([`crate::launch_ahead`]).
#[derive(Clone, Copy)]
enum Early {
    /// A decode forward: the stream, every so many layers.
    Decode(usize),
    /// A prompt chunk of one sequence: the stream and what the recurrences of those layers carry on.
    Chunk(usize),
}

impl Early {
    fn of(caches: &Caches<'_, '_>, positions: usize, emits: bool) -> Self {
        match caches {
            _ if emits && positions <= DECODE_PREFETCH_MAX_POSITIONS => {
                Self::Decode(LaunchAhead::layers())
            }
            Caches::One(_) if !emits => Self::Chunk(chunk_layers(positions)),
            _ => Self::Decode(0),
        }
    }

    /// Launch what layer `index` completes.
    fn launch(self, index: usize, hidden: &Array, caches: &Caches<'_, '_>) -> Result<()> {
        match (self, caches) {
            (Self::Decode(every), caches) if launches_after(index, caches.layers(), every) => {
                async_eval([hidden])?;
            }
            (Self::Chunk(every), Caches::One(cache))
                if launches_after(index, cache.layers.len(), every) =>
            {
                let group = &cache.layers[index + 1 - every..=index];
                async_eval(
                    std::iter::once(hidden).chain(group.iter().flat_map(LayerCache::recurrent)),
                )?;
            }
            _ => {}
        }
        Ok(())
    }
}

/// What one trunk forward returns.
struct Pass {
    logits: Option<Array>,
    /// The widened stream after the last layer.
    hidden: Array,
    /// The taps asked for, concatenated in the asked order.
    taps: Option<Array>,
}

/// Concatenate the captured `tapped` rows in the order of `tap_layers`.
fn gather_taps(tap_layers: &[usize], tapped: &[(usize, Array)]) -> Result<Option<Array>> {
    if tap_layers.is_empty() {
        return Ok(None);
    }
    let ordered = tap_layers
        .iter()
        .map(|layer| {
            tapped
                .iter()
                .find(|(tap, _)| tap == layer)
                .map(|(_, array)| array)
                .ok_or_else(|| Error::Config(format!("the trunk has no tap after layer {layer}")))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(concatenate(&ordered, -1)?))
}

#[cfg(test)]
mod tests {
    use super::{Cache, Caches, LayerCache, verify_lane};

    fn cache(layers: usize) -> Cache {
        Cache {
            layers: (0..layers).map(|_| LayerCache::default()).collect(),
            vision: None,
            fixed_dense: false,
        }
    }

    /// S-Mode's 8-bit hyper-connection read takes a forward only when the
    /// model carries the packs, the forward captures for a commit (a verify)
    /// and it has 2 to 16 rows in all.
    #[test]
    fn only_verify_forwards_of_two_to_sixteen_rows_take_the_q8_read() {
        for positions in 0..=20 {
            let want = (2..=16).contains(&positions);
            assert_eq!(verify_lane(true, true, positions), want, "{positions}");
            assert!(!verify_lane(false, true, positions));
            assert!(!verify_lane(true, false, positions));
        }
        let (mut a, mut b) = (cache(3), cache(3));
        assert!(!a.capturing() && !cache(0).capturing());
        a.set_capture(true);
        assert!(a.capturing() && Caches::One(&mut a).capturing());
        assert!(!Caches::Lanes(&mut [&mut a, &mut b]).capturing());
        b.set_capture(true);
        assert!(Caches::Lanes(&mut [&mut a, &mut b]).capturing());
        assert!(!Caches::Lanes(&mut []).capturing());
        a.set_capture(false);
        assert!(!a.capturing());
    }
}
