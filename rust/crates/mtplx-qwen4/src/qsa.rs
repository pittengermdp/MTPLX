//! The QSA indexer of a full-attention layer on its stock eager path.
//!
//! This is `QSAIndexer` and `QSACache` of `mtplx/models/qwen4_exp.py`
//! (`_call_rows` with `_prepare_queries_plain`, `_extend_pooled` with
//! `_pool_keys_eager`, and `_select_eager`'s dense-mask expression), Python's
//! numeric oracle. Prefill chunks past the sparse crossover take Python's
//! sparse lane instead where it runs ([`crate::qsa_lanes`]).
//!
//! Every forward writes its indexer keys and pools each block of `ratio` keys
//! it completes. While a context holds at most `block_topk` complete blocks
//! (`T // 4 <= 512`, about 2,051 tokens) every block is selected and attention
//! stays dense; past that each query attends to its `block_topk` best-scoring
//! complete blocks plus its open tail, through a boolean mask on the SDPA.
//! Where S-Mode's INT8 KV lane serves a forward ([`crate::kv_int8`]), the
//! selection comes as each row's token list instead
//! ([`QsaIndexer::select_tokens`]).

use mtplx_mlx::mlx_rs::fast::rms_norm;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, TryIndexUpdateOp, UpdateMode};
use mtplx_mlx::mlx_rs::ops::{
    arange, argpartition_axis, concatenate, ge, le, logical_and, logical_or, lt, matmul, maximum,
    mean_axis, repeat_axis, select, sort_axis, sum_axis, zeros_dtype,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{QuantizedLinear, RowStable, narrow};

use crate::attention::{Rope, apply_partial_rope};
use crate::gqa_verify::GqaVerifySdpa;
use crate::qsa_lanes::{self, Blocks};
use crate::replay::{LaunchReplay, LayerReplay, Verdict};
use crate::vision::VisionPrompt;
use crate::weights::Weights;
use crate::{Error, Result};
use crate::{kv_int8, qsa_dump, qsa_sparse, rot8};

/// Rows the indexer's buffers grow by: `QSACache.step`.
const QSA_STEP: i32 = 256;

/// Python's V3 QSA index selector switch (`MTPLX_V3_QSA_INDEX`). Production
/// enables it by default (`qwen4_exp.py:740-742`: unset or any value but the
/// falsy ones); `stock.env` sets it to `0`, which selects the eager oracle's
/// selector order.
pub const V3_QSA_INDEX_ENV: &str = "MTPLX_V3_QSA_INDEX";

/// Whether `raw` (the `MTPLX_V3_QSA_INDEX` value) enables Python's V3 QSA
/// index selector. Unset, empty or any non-falsy value is on; `0`, `false`,
/// `no` and `off` (case-insensitive, trimmed) turn it off.
fn v3_qsa_index_from(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|value| value.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

/// Whether Python's V3 QSA index selector is on in this process. Its default
/// is on, matching production; the stock parity arm sets the variable to 0.
#[must_use]
pub fn v3_qsa_index_enabled() -> bool {
    v3_qsa_index_from(std::env::var(V3_QSA_INDEX_ENV).ok().as_deref())
}

/// The order a token-list selection takes for a [`Want`]: the INT8 KV lane
/// always sorts; the rows-gather lane sorts under Python's V3 selector
/// (`mode="row_tokens"`), which production enables, and keeps the selector's
/// argpartition order when V3 is off (the eager oracle).
fn ascending_token_order(want: Want, v3_enabled: bool) -> bool {
    want == Want::Tokens || v3_enabled
}

/// The indexer's per-request state: `QSACache` without the KV it wraps.
///
/// The layer's [`crate::attention::KvCache`] holds both. The buffers are
/// positional: rows land at their absolute positions, and the valid lengths
/// follow the KV offset, so a trimmed cache stays in step with its keys.
#[derive(Default)]
pub struct QsaCache {
    /// Raw indexer keys `[1, capacity, head_dim]`.
    raw_keys: Option<Array>,
    /// Pooled block keys `[1, capacity_blocks, head_dim]`.
    pooled: Option<Array>,
    /// Valid pooled blocks.
    pooled_len: i32,
    /// `pooled_f32_t`: the pooled blocks as float32 `[1, 1, head_dim,
    /// capacity_blocks]`, the operand the block scores read, kept in the
    /// layout Python keeps it in (MLX picks its GEMM by operand layout).
    pooled_f32_t: Option<Array>,
    /// S-Mode's rotated INT8 mirror of the pooled blocks ([`rot8`]): empty
    /// unless the lane scores this cache.
    rot8: rot8::Mirror,
    /// `position_ids`: the `(t, h, w)` position each raw key was written at
    /// (`record_position_ids`), kept from an image request's first write on;
    /// `None` for text. Pooled blocks rotate at their first row's.
    positions: Option<Vec<[i32; 3]>>,
}

impl QsaCache {
    /// Every array the cache holds, to evaluate with others.
    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        [
            self.raw_keys.as_ref(),
            self.pooled.as_ref(),
            self.pooled_f32_t.as_ref(),
        ]
        .into_iter()
        .flatten()
        .chain(self.rot8.arrays())
    }

    /// This cache's text state over the same buffers, without the rot8
    /// mirror: for a forward that runs twice.
    fn copied(&self) -> Self {
        Self {
            raw_keys: self.raw_keys.clone(),
            pooled: self.pooled.clone(),
            pooled_len: self.pooled_len,
            pooled_f32_t: self.pooled_f32_t.clone(),
            rot8: rot8::Mirror::new(),
            positions: self.positions.clone(),
        }
    }

    /// Whether both caches hold the same pooled blocks, bit for bit, in
    /// buffers of one size.
    fn same_blocks(&self, other: &Self) -> Result<bool> {
        if self.pooled_len != other.pooled_len {
            return Ok(false);
        }
        let kept = |cache: &Self| -> Result<Option<Array>> {
            let blocks = cache.pooled.as_ref();
            Ok(blocks
                .map(|blocks| {
                    blocks
                        .index((.., ..cache.pooled_len, ..))
                        .view_dtype(Dtype::Uint16)
                })
                .transpose()?)
        };
        let width = |cache: &Self| cache.pooled.as_ref().map(|blocks| blocks.shape()[1]);
        Ok(width(self) == width(other)
            && match (kept(self)?, kept(other)?) {
                (Some(ours), Some(theirs)) => ours.eq_values(&theirs)?,
                (ours, theirs) => ours.is_none() && theirs.is_none(),
            })
    }

    /// The raw-key buffer, the pooled-block buffer and the count of valid
    /// pooled blocks, for a snapshot.
    pub(crate) const fn buffers(&self) -> (Option<&Array>, Option<&Array>, i32) {
        (
            self.raw_keys.as_ref(),
            self.pooled.as_ref(),
            self.pooled_len,
        )
    }

    /// A cache over these buffers (a snapshot's), without the float32 or
    /// rot8 mirror, which the next pooled write or block score rebuilds.
    pub(crate) const fn from_buffers(
        raw_keys: Option<Array>,
        pooled: Option<Array>,
        pooled_len: i32,
    ) -> Self {
        Self {
            raw_keys,
            pooled,
            pooled_len,
            pooled_f32_t: None,
            rot8: rot8::Mirror::new(),
            positions: None,
        }
    }

    /// The cache a cold prefill leaves after forwards ending at each of
    /// `forward_ends` (ascending), its rows copied from `raw` and `pooled` (a
    /// run over the same tokens): the buffers grow, and the float32 mirror
    /// takes its layout, as [`QsaIndexer::select`]'s writes do, so the
    /// forwards after a restore score operands laid out as a cold run's.
    ///
    /// # Errors
    ///
    /// Fails for no forward ends, a ratio below 1, or when MLX fails.
    pub(crate) fn rebuilt(
        raw: &Array,
        pooled: &Array,
        forward_ends: &[i32],
        ratio: i32,
    ) -> Result<Self> {
        let Some(&position) = forward_ends.last() else {
            return Err(Error::Config("a QSA rebuild with no forwards".into()));
        };
        if ratio < 1 {
            return Err(Error::Config(format!("a QSA rebuild at ratio {ratio}")));
        }
        let mut raw_capacity = 0;
        let mut pooled_capacity: Option<i32> = None;
        let mut pooled_len = 0;
        let mut mirror = Mirror::None;
        for &end in forward_ends {
            raw_capacity = grown_capacity(raw_capacity, end);
            let blocks = end / ratio;
            if blocks > pooled_len {
                let capacity = match pooled_capacity {
                    Some(current) if blocks <= current => current,
                    current => grown_capacity(current.unwrap_or(0), blocks),
                };
                pooled_capacity = Some(capacity);
                mirror = match mirror {
                    Mirror::None => Mirror::Transposed(capacity),
                    Mirror::Transposed(width) | Mirror::Contiguous(width) if width < capacity => {
                        Mirror::Contiguous(capacity)
                    }
                    kept => kept,
                };
                pooled_len = blocks;
            }
        }
        let copied = |source: &Array, capacity: i32, rows: i32| -> Result<Array> {
            let width = source.shape()[2];
            Ok(
                zeros_dtype(&[1, capacity, width], source.dtype())?.try_index_update(
                    (.., ..rows, ..),
                    &source.index((.., ..rows, ..)),
                    UpdateMode::Replace,
                )?,
            )
        };
        let raw_keys = copied(raw, raw_capacity, position)?;
        let (pooled, pooled_f32_t) = match pooled_capacity {
            Some(capacity) => {
                let buffer = copied(pooled, capacity, pooled_len)?;
                let transposed = |rows: &Array| -> Result<Array> {
                    Ok(rows
                        .as_dtype(Dtype::Float32)?
                        .swap_axes(1, 2)?
                        .expand_dims(1)?)
                };
                let view = match mirror {
                    Mirror::None => None,
                    Mirror::Transposed(_) => Some(transposed(&buffer)?),
                    Mirror::Contiguous(width) => {
                        let dim = buffer.shape()[2];
                        Some(
                            zeros_dtype(&[1, 1, dim, width], Dtype::Float32)?.try_index_update(
                                (.., .., .., ..pooled_len),
                                &transposed(&buffer.index((.., ..pooled_len, ..)))?,
                                UpdateMode::Replace,
                            )?,
                        )
                    }
                };
                (Some(buffer), view)
            }
            None => (None, None),
        };
        Ok(Self {
            raw_keys: Some(raw_keys),
            pooled,
            pooled_len,
            pooled_f32_t,
            rot8: rot8::Mirror::new(),
            positions: None,
        })
    }

    /// `write_raw(keys)`: store `keys` (`[1, rows, head_dim]`) at
    /// `start..start + rows`, growing the buffer as Python does, and record
    /// their positions.
    fn write_raw(&mut self, keys: &Array, start: i32, vision: Option<&VisionPrompt>) -> Result<()> {
        let end = start + keys.shape()[1];
        let buffer = grown(self.raw_keys.take(), end, keys)?;
        self.raw_keys =
            Some(buffer.try_index_update((.., start..end, ..), keys, UpdateMode::Replace)?);
        self.record_positions(vision, start, end);
        Ok(())
    }

    /// `record_position_ids(start, length)`: inside an image request's
    /// scope the rows `start..end` hold their `(t, h, w)` positions, the
    /// rows before a first record their positions under the same request;
    /// outside it, once positions are kept, the rows hold their index on
    /// every axis. A text cache keeps none.
    fn record_positions(&mut self, vision: Option<&VisionPrompt>, start: i32, end: i32) {
        if start >= end || (vision.is_none() && self.positions.is_none()) {
            return;
        }
        let at = |index: i32| vision.map_or([index; 3], |vision| vision.position3(index));
        let positions = self.positions.get_or_insert_with(Vec::new);
        let held = i32::try_from(positions.len()).unwrap_or(i32::MAX);
        for index in held..start {
            positions.push(at(index));
        }
        for index in start..end {
            let Ok(slot) = usize::try_from(index) else {
                continue;
            };
            match positions.get_mut(slot) {
                Some(position) => *position = at(index),
                None => positions.push(at(index)),
            }
        }
    }

    /// `write_pooled(blocks, nb_start, nb_total)` with Python's float32
    /// mirror (the pooled-direct scorer off, as on the stock arm).
    fn write_pooled(&mut self, fresh: &Pooled, nb_start: i32, nb_total: i32) -> Result<()> {
        let Pooled { blocks, wide } = fresh;
        // `_invalidate_rot8_adapters(from_block=nb_start)`.
        self.rot8.truncate(nb_start);
        let buffer = grown(self.pooled.take(), nb_total, blocks)?;
        let pooled =
            buffer.try_index_update((.., nb_start..nb_total, ..), blocks, UpdateMode::Replace)?;
        let capacity = pooled.shape()[1];
        let fresh_t = || -> Result<Array> { Ok(wide.swap_axes(1, 2)?.expand_dims(1)?) };
        self.pooled_f32_t =
            Some(match self.pooled_f32_t.take() {
                None => pooled
                    .as_dtype(Dtype::Float32)?
                    .swap_axes(1, 2)?
                    .expand_dims(1)?,
                Some(mirror) if mirror.shape()[3] < capacity => {
                    let width = mirror.shape()[3];
                    let dim = blocks.shape()[2];
                    let wider = zeros_dtype(&[1, 1, dim, capacity], Dtype::Float32)?
                        .try_index_update((.., .., .., ..width), &mirror, UpdateMode::Replace)?;
                    wider.try_index_update(
                        (.., .., .., nb_start..nb_total),
                        &fresh_t()?,
                        UpdateMode::Replace,
                    )?
                }
                Some(mirror) => mirror.try_index_update(
                    (.., .., .., nb_start..nb_total),
                    &fresh_t()?,
                    UpdateMode::Replace,
                )?,
            });
        self.pooled = Some(pooled);
        self.pooled_len = nb_total;
        Ok(())
    }

    /// `pooled_f32_view(nb)`: the first `nb` blocks of the mirror.
    fn pooled_f32_view(&mut self, nb: i32) -> Result<Array> {
        let pooled = self
            .pooled
            .as_ref()
            .ok_or_else(|| Error::Config("no pooled QSA blocks to score".into()))?;
        if self
            .pooled_f32_t
            .as_ref()
            .is_none_or(|mirror| mirror.shape()[3] < nb)
        {
            self.pooled_f32_t = Some(
                pooled
                    .as_dtype(Dtype::Float32)?
                    .swap_axes(1, 2)?
                    .expand_dims(1)?,
            );
        }
        let mirror = self
            .pooled_f32_t
            .as_ref()
            .ok_or_else(|| Error::Config("no pooled QSA mirror".into()))?;
        Ok(mirror.index((.., .., .., ..nb)))
    }
}

/// Freshly pooled blocks `[1, blocks, head_dim]`, and the same in float32 for the mirror.
struct Pooled {
    blocks: Array,
    wide: Array,
}

/// The float32 mirror's layout through a run of pooled writes: none yet, the
/// transposed view of the whole pooled buffer the first write makes (which
/// later writes keep), or a contiguous buffer once the pooled buffer outgrows
/// it; each with its width in blocks.
#[derive(Clone, Copy)]
enum Mirror {
    None,
    Transposed(i32),
    Contiguous(i32),
}

/// The capacity [`grown`] gives a buffer of `current` rows (0: none yet)
/// that must hold `end`.
fn grown_capacity(current: i32, end: i32) -> i32 {
    if current > 0 && end <= current {
        current
    } else {
        (((end + QSA_STEP - 1) / QSA_STEP) * QSA_STEP).max(2 * current)
    }
}

/// `buffer` with room for `end` rows on axis 1, grown as `QSACache` grows
/// its raw and pooled buffers: zeros to `max(end rounded up to a step,
/// twice the old capacity)`, the old rows copied in.
fn grown(buffer: Option<Array>, end: i32, like: &Array) -> Result<Array> {
    let current = buffer.as_ref().map_or(0, |b| b.shape()[1]);
    if buffer.is_some() && end <= current {
        return buffer.ok_or_else(|| Error::Config("QSA buffer missing".into()));
    }
    let capacity = (((end + QSA_STEP - 1) / QSA_STEP) * QSA_STEP).max(2 * current);
    let wider = zeros_dtype(&[1, capacity, like.shape()[2]], like.dtype())?;
    Ok(match buffer {
        Some(old) => wider.try_index_update((.., ..current, ..), &old, UpdateMode::Replace)?,
        None => wider,
    })
}

/// The eager top-k in block form: each row's `top` blocks (`[S, k]`, the
/// top-k partition, unordered) ascending as int32, with whether each is a
/// block complete before the row's position (`valid`, `[S, blocks]`), and a
/// slot holding one that is not set to block 0. Sorting puts the valid blocks
/// first, as Python's eager `flash_prefill` producer orders them.
///
/// # Errors
///
/// Fails when MLX rejects the shapes.
pub(crate) fn blocks_of(top: &Array, valid: &Array) -> Result<Blocks> {
    let ids = sort_axis(&top.as_dtype(Dtype::Int32)?, -1)?;
    let valid = valid.take_along_axis(&ids.as_dtype(Dtype::Int64)?, -1)?;
    let ids = select(&valid, &ids, Array::from_int(0))?;
    Ok(Blocks { ids, valid })
}

/// What the indexer gives attention for one forward.
pub enum Selection {
    /// Every key the causal mask allows: the dense regime, or no indexer.
    Dense,
    /// One boolean mask `[1, 1, rows, keys]` over the forward's rows. Under
    /// [`RowStable`], row by row what [`Selection::Rows`] holds, padded with
    /// `false`.
    Mask(Array),
    /// Under [`RowStable`], each row's own mask `[1, 1, 1, start + row + 1]`
    /// as a one-token decode at its position makes it (`None` where that
    /// decode is dense).
    Rows(Vec<Option<Array>>),
    /// A prefill chunk past the sparse crossover: each row's selected blocks
    /// (Python's `("flash_prefill", ids, valid)`), and the tier whose kernel
    /// attends over them.
    Blocks(Blocks, Tier),
    /// [`Selection::Mask`] as a token-list lane takes it: each row's token
    /// list. The INT8 KV lane's blocks are ascending; under Python's
    /// production V3 selector (`MTPLX_V3_QSA_INDEX` on, the default) the
    /// rows-gather token lists are ascending block order too
    /// (`qsa_index_select(mode="row_tokens")`), while the eager selector's
    /// rows-gather keeps the argpartition order (`stock.env`, V3 off).
    Tokens(kv_int8::TokenLists),
    /// [`Selection::Rows`] as the INT8 KV lane takes it: each row's token
    /// list as a one-token decode at its position makes it (`None` where that
    /// decode is dense).
    TokenRows(Vec<Option<kv_int8::TokenLists>>),
}

impl Selection {
    /// Whether `joined`, one selection for all the rows from position
    /// `start` on, gives each row what this one, made row by row, gives it.
    fn same_rows(&self, joined: &Self, start: i32) -> Result<bool> {
        let (masks, joined) = match (self, joined) {
            (Self::Dense, Self::Dense) => return Ok(true),
            (Self::Rows(masks), Self::Mask(joined)) => (masks, joined),
            _ => return Ok(false),
        };
        for (row, mask) in (0i32..).zip(masks) {
            let Some(mask) = mask else {
                return Ok(false);
            };
            let (seen, row_mask) = (start + row + 1, joined.index((.., .., row..row + 1, ..)));
            if !row_mask.index((.., .., .., ..seen)).eq_values(mask)?
                || row_mask
                    .index((.., .., .., seen..))
                    .any(None)?
                    .item_exact::<bool>()
            {
                return Ok(false);
            }
        }
        Ok(i32::try_from(masks.len()).ok() == joined.shape().get(2).copied())
    }
}

/// What a selection call rotates by and returns: the image request's vision
/// state (`None`: text) and the output form (masks for the stock arm, token
/// lists for the INT8 KV lane), and the layer's recordings when it replays.
/// Grouped so the shared inner steps stay under the argument limit.
#[derive(Clone, Copy)]
pub(crate) struct Sel<'a> {
    pub(crate) vision: Option<&'a VisionPrompt>,
    pub(crate) want: Want,
    pub(crate) replay: Option<&'a LayerReplay>,
}

/// The form a sparse selection takes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Want {
    /// Boolean masks over the keys (the stock attention's).
    Masks,
    /// Token lists (the INT8 KV lane's).
    Tokens,
    /// Token lists in the selector's order for the rows-gather attention:
    /// Python's rows-gather lane does not sort the selected blocks.
    TokensUnsorted,
}

/// The kernel that attends over a [`Selection::Blocks`]: the consumer
/// Python's `_qsa_prefill_dispatch_tier` picks for the chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// The flash tier (`flash_kernel`): the tensor-unit dsplit4 pair of
    /// [`crate::qsa_lanes`].
    Flash,
    /// The direct tier (`direct_kernel`): the Steel sparse-GQA kernel of
    /// [`crate::qsa_sparse`], on GPUs without tensor units.
    Direct,
}

/// `QSAIndexer`: the block selector of one full-attention layer.
pub struct QsaIndexer {
    qk_proj: QuantizedLinear,
    q_norm: Array,
    k_norm: Array,
    heads: i32,
    head_dim: i32,
    ratio: i32,
    block_topk: i32,
    eps: f32,
    /// Whether the layer's attention has the geometry of the block-sparse
    /// prefill lane ([`qsa_lanes::attention_fits`]).
    sparse_attention: bool,
    /// Whether it has the geometry of the Steel kernel's specializations
    /// ([`qsa_sparse::attention_fits`]).
    direct_attention: bool,
    /// S-Mode's rotated INT8 scorer for masks ([`rot8`]), when it is on.
    rot8: Option<rot8::Settings>,
}

impl QsaIndexer {
    /// Take the indexer at `module` (`model.layers.N.self_attn.indexer`).
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing or the config gives no geometry.
    pub fn load(weights: &mut Weights, module: &str) -> Result<Self> {
        let text = weights.config().text.clone();
        if text.indexer_n_heads <= 0
            || text.indexer_head_dim <= 0
            || text.indexer_compress_ratio <= 0
            || text.indexer_budget < text.indexer_compress_ratio
        {
            return Err(Error::Config(format!(
                "{module}: the config gives no QSA indexer geometry"
            )));
        }
        if text.indexer_kv_heads != 1 {
            return Err(Error::Unsupported(format!(
                "{module}: {} indexer key heads (the port serves one)",
                text.indexer_kv_heads
            )));
        }
        Ok(Self {
            qk_proj: weights.quantized(&format!("{module}.index_qk_proj"))?,
            q_norm: weights.take(&format!("{module}.q_layernorm.weight"))?,
            k_norm: weights.take(&format!("{module}.k_layernorm.weight"))?,
            heads: text.indexer_n_heads,
            head_dim: text.indexer_head_dim,
            ratio: text.indexer_compress_ratio,
            block_topk: text.indexer_budget / text.indexer_compress_ratio,
            eps: narrow(text.rms_norm_eps),
            sparse_attention: qsa_lanes::attention_fits(
                text.num_attention_heads,
                text.num_key_value_heads,
                text.head_dim,
            ),
            direct_attention: qsa_sparse::attention_fits(
                text.num_attention_heads,
                text.num_key_value_heads,
                text.head_dim,
            ),
            rot8: rot8::settings(),
        })
    }

    /// `index_qk_proj(x)` for `x` of `[B, S, hidden]`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn project(&self, x: &Array) -> Result<Array> {
        Ok(self.qk_proj.forward(x)?)
    }

    /// The indexer's projection, for the attention layer to join with its own.
    pub(crate) fn qk_proj(&self) -> &QuantizedLinear {
        &self.qk_proj
    }

    /// Replace the projection with the matching view of a joined one.
    pub(crate) fn replace_qk_proj(&mut self, qk_proj: QuantizedLinear) {
        self.qk_proj = qk_proj;
    }

    /// One sequence's indexer step for `rows` new rows at `start..start +
    /// rows` (`start` is the KV offset before this forward's write): `qk` is
    /// its rows of [`QsaIndexer::project`] (`[1, rows, ..]`). Write the keys,
    /// pool the blocks they complete, and select: dense while the context
    /// holds at most `block_topk` complete blocks, else a mask, one per row
    /// under [`RowStable`] for several rows; a prefill chunk past the sparse
    /// crossover gets its rows' blocks instead, where a tier's kernel serves
    /// it ([`crate::qsa_lanes`], [`crate::qsa_sparse`]).
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn select(
        &self,
        qk: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        rows: i32,
    ) -> Result<Selection> {
        self.select_as(
            qk,
            rope,
            cache,
            start,
            rows,
            Sel {
                vision: None,
                want: Want::Masks,
                replay: None,
            },
        )
    }

    /// [`QsaIndexer::select`] for a sequence whose rows rotate at `vision`'s
    /// positions (`None`: text).
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn select_at(
        &self,
        qk: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        rows: i32,
        vision: Option<&VisionPrompt>,
    ) -> Result<Selection> {
        self.select_as(
            qk,
            rope,
            cache,
            start,
            rows,
            Sel {
                vision,
                want: Want::Masks,
                replay: None,
            },
        )
    }

    /// [`QsaIndexer::select`] for a forward the INT8 KV lane serves: the same
    /// steps and selection, each mask given as the token lists of Python's
    /// rows-gather lane ([`Selection::Tokens`], [`Selection::TokenRows`]), and
    /// never a prefill chunk's blocks.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn select_tokens(
        &self,
        qk: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        rows: i32,
    ) -> Result<Selection> {
        self.select_tokens_at(qk, rope, cache, start, rows, None)
    }

    /// [`QsaIndexer::select_at`] for a forward the INT8 KV lane serves.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn select_tokens_at(
        &self,
        qk: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        rows: i32,
        vision: Option<&VisionPrompt>,
    ) -> Result<Selection> {
        self.select_as(
            qk,
            rope,
            cache,
            start,
            rows,
            Sel {
                vision,
                want: Want::Tokens,
                replay: None,
            },
        )
    }

    /// Slots of a row's token list once the indexer selects: `block_topk`
    /// blocks of `ratio` keys and a tail of `ratio`.
    #[must_use]
    pub fn token_width(&self) -> i32 {
        self.block_topk * self.ratio + self.ratio
    }

    /// Whether `total` keys have no more complete blocks than the indexer
    /// selects, so every visible block is selected and the selection is dense.
    pub(crate) fn dense_context(&self, total: i32) -> bool {
        total / self.ratio <= self.block_topk
    }

    /// Tokens per indexer block.
    #[must_use]
    pub(crate) fn ratio(&self) -> i32 {
        self.ratio
    }

    fn select_as(
        &self,
        qk: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        rows: i32,
        sel: Sel<'_>,
    ) -> Result<Selection> {
        let (q, k) = self.queries_and_keys(qk, rope, start, rows, sel.vision)?;
        self.select_prepared(&q, &k, rope, cache, start, sel)
    }

    /// [`QsaIndexer::select`] for rows whose queries and keys
    /// [`QsaIndexer::prepare`] gave.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub(crate) fn select_prepared(
        &self,
        q: &Array,
        k: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        sel: Sel<'_>,
    ) -> Result<Selection> {
        // A forward that failed after pooling left the count past its keys.
        cache.pooled_len = cache.pooled_len.min(start / self.ratio);
        let rows = q.shape()[1];
        if rows == 1 || !RowStable::active() {
            return self.select_together(q, k, rope, cache, start, sel);
        }
        let blocks = (start + rows) / self.ratio;
        let verdict = match sel.replay {
            Some(replay) if self.rows_may_join(start, rows, sel.want) => {
                replay.joined.verdict(rows, blocks)
            }
            _ => Verdict::Refused,
        };
        match verdict {
            Verdict::Proven => self.select_together(q, k, rope, cache, start, sel),
            Verdict::Refused => self.select_rows(q, k, rope, cache, start, sel),
            Verdict::Open => {
                let mut apart = cache.copied();
                let each = self.select_rows(q, k, rope, &mut apart, start, sel)?;
                let joined = self.select_together(q, k, rope, cache, start, sel)?;
                let same = cache.same_blocks(&apart)? && each.same_rows(&joined, start)?;
                if let Some(replay) = sel.replay {
                    replay.joined.judge(rows, blocks, same);
                }
                if same {
                    return Ok(joined);
                }
                *cache = apart;
                Ok(each)
            }
        }
    }

    /// Whether the rows of a row-stable verify may select in one call: they
    /// all select or all stay dense, for the stock scorer and MLX's grouped
    /// attention.
    fn rows_may_join(&self, start: i32, rows: i32, want: Want) -> bool {
        let sparse = |keys: i32| keys / self.ratio > self.block_topk;
        want == Want::Masks
            && self.rot8.is_none()
            && RowStable::kernels().is_some_and(|kernels| kernels.attention)
            && !GqaVerifySdpa::enabled()
            && sparse(start + 1) == sparse(start + rows)
    }

    /// The forward's rows in one step: write their keys, pool the blocks
    /// they complete, and select for all of them.
    fn select_together(
        &self,
        q: &Array,
        k: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        sel: Sel<'_>,
    ) -> Result<Selection> {
        cache.write_raw(k, start, sel.vision)?;
        let total = start + q.shape()[1];
        self.extend_pooled(rope, cache, total, sel.replay)?;
        if total / self.ratio <= self.block_topk {
            return Ok(Selection::Dense);
        }
        if matches!(sel.want, Want::Tokens | Want::TokensUnsorted) {
            // Python's V3 selector (production default) serves
            // `qsa_index_select(mode="row_tokens")`: selected blocks ascending,
            // then the open tail. With V3 off, `_select_eager` keeps the
            // selector's argpartition order for rows-gather (`TokensUnsorted`).
            let ascending = ascending_token_order(sel.want, v3_qsa_index_enabled());
            return Ok(Selection::Tokens(self.tokens(
                q,
                start,
                cache,
                total,
                ascending,
            )?));
        }
        if let Some((blocks, tier)) = self.sparse_blocks(q, start, cache, total)? {
            return Ok(Selection::Blocks(blocks, tier));
        }
        Ok(Selection::Mask(self.mask(q, start, cache, total)?))
    }

    /// The arrays a decode forward's launches read, its cache left out.
    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.qk_proj
            .arrays()
            .into_iter()
            .chain([&self.q_norm, &self.k_norm])
    }

    /// `qk`'s ([`QsaIndexer::project`]) queries `[1, rows, heads, head_dim]`
    /// (`q_layernorm`, rotated by the rows' `cos` and `sin`, `[rows,
    /// rotary_dim]`) and raw keys `[1, rows, head_dim]`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    fn split_qk(&self, qk: &Array) -> Result<(Array, Array)> {
        let rows = qk.shape()[1];
        let query_width = self.heads * self.head_dim;
        let q = qk
            .index((.., .., ..query_width))
            .reshape(&[1, rows, self.heads, self.head_dim])?;
        let k = qk
            .index((.., .., query_width..))
            .reshape(&[1, rows, self.head_dim])?;
        Ok((q, k))
    }

    /// The raw indexer keys of `qk`, without preparing the query half.
    pub(crate) fn raw_key(&self, qk: &Array) -> Result<Array> {
        Ok(self.split_qk(qk)?.1)
    }

    /// The selection of a dense context: write the raw keys and keep the
    /// pooled blocks current, then attend densely without preparing the
    /// indexer's queries.
    pub(crate) fn select_raw(
        &self,
        k: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        rows: i32,
        vision: Option<&VisionPrompt>,
        replay: Option<&LayerReplay>,
    ) -> Result<Selection> {
        cache.pooled_len = cache.pooled_len.min(start / self.ratio);
        cache.write_raw(k, start, vision)?;
        self.extend_pooled(rope, cache, start + rows, replay)?;
        Ok(Selection::Dense)
    }

    pub(crate) fn prepare(&self, qk: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array)> {
        let (q, k) = self.split_qk(qk)?;
        let q = rms_norm(q, Some(&self.q_norm), self.eps)?;
        let q = apply_partial_rope(&q, &cos.expand_dims(1)?, &sin.expand_dims(1)?)?;
        Ok((q, k))
    }

    /// The text query preparation as one Metal launch, with the float32 store
    /// the score product reads; `None` for a geometry the kernel does not
    /// serve or an S-Mode rotated mirror that needs element-type queries.
    pub(crate) fn prepare_fused(
        &self,
        qk: &Array,
        rope: &Rope,
        start: i32,
    ) -> Result<Option<(Array, Array)>> {
        if self.rot8.is_some() || qk.shape()[1] > 16 {
            return Ok(None);
        }
        let (q, k) = self.split_qk(qk)?;
        let Some(q) =
            crate::qsa_prepare::queries(&q, &self.q_norm, rope.inv_freq(), start, self.eps)?
        else {
            return Ok(None);
        };
        Ok(Some((q, k)))
    }

    /// `qk`'s prepared queries `[1, rows, heads, head_dim]` (`q_layernorm`,
    /// rotated at their positions) and its raw keys `[1, rows, head_dim]`.
    ///
    /// The queries of an image request (`_prepare_queries_eager`) rotate
    /// row by row at their `(t, h, w)` positions when the forward starts
    /// inside its table, else as text at `start + delta`.
    fn queries_and_keys(
        &self,
        qk: &Array,
        rope: &Rope,
        start: i32,
        rows: i32,
        vision: Option<&VisionPrompt>,
    ) -> Result<(Array, Array)> {
        if vision.is_none()
            && !LaunchReplay::enabled()
            && let Some(prepared) = self.prepare_fused(qk, rope, start)?
        {
            return Ok(prepared);
        }
        let (cos, sin) = match vision.filter(|_| rope.has_mrope()) {
            Some(vision) if start < vision.table_len() => {
                let positions: Vec<[i32; 3]> = (start..start + rows)
                    .map(|index| vision.position3(index))
                    .collect();
                rope.mrope_table(&positions)?
                    .ok_or_else(|| Error::Config("M-RoPE axes vanished".into()))?
            }
            Some(vision) => rope.cos_sin(start + vision.delta(), rows)?,
            None => rope.cos_sin(start, rows)?,
        };
        self.prepare(qk, &cos, &sin)
    }

    /// The block selection of a prefill chunk that takes the sparse lane
    /// (`_qsa_large_prefill_enabled`) and the tier that attends over it, in
    /// Python's order: the flash tier where its kernels serve the chunk (its
    /// Metal selector where that serves, else the eager selection in block
    /// form), else the direct tier where it serves (the eager selection: the
    /// Metal selector needs tensor units, which the direct tier's GPUs lack).
    /// `None` for every other forward.
    fn sparse_blocks(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        total: i32,
    ) -> Result<Option<(Blocks, Tier)>> {
        let rows = q.shape()[1];
        if !(self.block_topk == qsa_lanes::TOPK
            && self.ratio == qsa_lanes::RATIO
            && qsa_lanes::half_width(q.dtype())
            && qsa_lanes::takes_sparse_lane(rows, total))
        {
            return Ok(None);
        }
        let chosen = if qsa_lanes::switches().attention
            && self.sparse_attention
            && qsa_lanes::attention_serves(rows)
            && qsa_lanes::ready()
        {
            Some((self.flash_blocks(q, start, cache, total)?, Tier::Flash))
        } else if self.direct_attention && qsa_sparse::serves(start, rows) && qsa_sparse::ready() {
            Some((self.eager_blocks(q, start, cache, total)?, Tier::Direct))
        } else {
            None
        };
        if qsa_dump::armed() {
            // Diagnostic only: with no tier, the selection the oracle's mask is built from.
            if let Some((blocks, _)) = &chosen {
                qsa_dump::write(blocks, start, rows, total)?;
            } else {
                let top = self.eager_top(q, start, cache, total, None)?;
                qsa_dump::write(&blocks_of(&top.top, &top.valid)?, start, rows, total)?;
            }
        }
        Ok(chosen)
    }

    /// The flash tier's selection: the Metal selector where it serves, else
    /// the eager selection in block form.
    fn flash_blocks(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        total: i32,
    ) -> Result<Blocks> {
        let nb_total = total / self.ratio;
        if qsa_lanes::switches().selector && qsa_lanes::selector_serves(nb_total) {
            let pooled = cache
                .pooled
                .as_ref()
                .ok_or_else(|| Error::Config("no pooled QSA blocks to select".into()))?
                .index((.., ..nb_total, ..));
            if qsa_lanes::selector_fits(q, &pooled) {
                return qsa_lanes::select(q, &pooled, start, total);
            }
        }
        self.eager_blocks(q, start, cache, total)
    }

    /// [`QsaIndexer::select`] under [`RowStable`]: row by row, the steps a
    /// one-token decode at that row's position takes (write its key, pool the
    /// block it completes, select), so the cache passes through the very
    /// states, buffer growths and mirror layouts included, a run of decodes
    /// would, and each row's mask (or token list) is its decode's.
    fn select_rows(
        &self,
        q: &Array,
        k: &Array,
        rope: &Rope,
        cache: &mut QsaCache,
        start: i32,
        sel: Sel<'_>,
    ) -> Result<Selection> {
        let Sel { vision, want, .. } = sel;
        let rows = q.shape()[1];
        let capacity = usize::try_from(rows).unwrap_or(0);
        let mut masks = Vec::with_capacity(capacity);
        let mut lists = Vec::with_capacity(capacity);
        // Python's V3 selector (production default) serves each row's
        // `row_tokens` list in ascending block order; with V3 off the eager
        // chain keeps the selector's argpartition order.
        let v3_order = v3_qsa_index_enabled();
        for row in 0..rows {
            let position = start + row;
            cache.write_raw(&k.index((.., row..row + 1)), position, vision)?;
            self.extend_pooled(rope, cache, position + 1, None)?;
            let sparse = (position + 1) / self.ratio > self.block_topk;
            let q_row = q.index((.., row..row + 1));
            match want {
                Want::Masks if sparse => {
                    masks.push(Some(self.mask(&q_row, position, cache, position + 1)?));
                }
                Want::Tokens if sparse => {
                    lists.push(Some(self.tokens(
                        &q_row,
                        position,
                        cache,
                        position + 1,
                        true,
                    )?));
                }
                Want::TokensUnsorted if sparse => {
                    lists.push(Some(self.tokens(
                        &q_row,
                        position,
                        cache,
                        position + 1,
                        v3_order,
                    )?));
                }
                Want::Masks => masks.push(None),
                Want::Tokens | Want::TokensUnsorted => lists.push(None),
            }
        }
        Ok(
            if masks.iter().all(Option::is_none) && lists.iter().all(Option::is_none) {
                Selection::Dense
            } else if matches!(want, Want::Tokens | Want::TokensUnsorted) {
                Selection::TokenRows(lists)
            } else {
                Selection::Rows(masks)
            },
        )
    }

    /// `_extend_pooled(cache, total)`: pool the blocks of `ratio` raw keys
    /// completed since the last pooled one (`_pool_keys_eager`). A block
    /// rotates at the position its first row was written at, when the cache
    /// keeps positions.
    fn extend_pooled(
        &self,
        rope: &Rope,
        cache: &mut QsaCache,
        total: i32,
        replay: Option<&LayerReplay>,
    ) -> Result<()> {
        let nb_total = total / self.ratio;
        let nb_old = cache.pooled_len.min(nb_total);
        if nb_total <= nb_old {
            return Ok(());
        }
        let raw = cache
            .raw_keys
            .as_ref()
            .ok_or_else(|| Error::Config("no raw QSA keys to pool".into()))?;
        let fresh = raw.index((.., nb_old * self.ratio..nb_total * self.ratio, ..));
        if replay.is_none()
            && cache.positions.is_none()
            && let Some(blocks) = crate::qsa_prepare::pool(
                &fresh,
                &self.k_norm,
                rope.inv_freq(),
                nb_old,
                self.ratio,
                self.eps,
            )?
        {
            let wide = blocks.as_dtype(Dtype::Float32)?;
            return cache.write_pooled(&Pooled { blocks, wide }, nb_old, nb_total);
        }
        let kept = match &cache.positions {
            Some(positions) if rope.has_mrope() => {
                let at = (nb_old..nb_total)
                    .map(|block| {
                        usize::try_from(block * self.ratio)
                            .ok()
                            .and_then(|row| positions.get(row))
                            .copied()
                            .ok_or_else(|| {
                                Error::Config(format!("no position for QSA block {block}"))
                            })
                    })
                    .collect::<Result<Vec<_>>>()?;
                rope.mrope_table(&at)?
            }
            _ => None,
        };
        let (cos, sin) = match kept {
            Some(tables) => tables,
            None if replay.is_some() => rope.cos_sin_every(nb_old, nb_total, self.ratio)?,
            None => rope.cos_sin_of(
                &arange::<_, i32>(nb_old, nb_total, 1)?.multiply(Array::from_int(self.ratio))?,
            )?,
        };
        let inputs = [fresh, cos, sin];
        let build = |inputs: &[Array; 3]| {
            self.pool(inputs)
                .map(|Pooled { blocks, wide }| [blocks, wide])
        };
        let replayed = match replay {
            Some(replay) => {
                let weights = || Ok(vec![self.k_norm.clone()]);
                replay.pool(nb_total - nb_old, &inputs, weights, build)?
            }
            None => None,
        };
        let [blocks, wide] = match replayed {
            Some(made) => made,
            None => build(&inputs)?,
        };
        cache.write_pooled(&Pooled { blocks, wide }, nb_old, nb_total)
    }

    /// `_pool_keys_eager`: the blocks of the raw keys `[1, blocks * ratio,
    /// head_dim]`, each rotated by its row of the tables.
    fn pool(&self, [raw, cos, sin]: &[Array; 3]) -> Result<Pooled> {
        let keys = raw.reshape(&[1, -1, self.ratio, self.head_dim])?;
        let pooled = mean_axis(&keys.as_dtype(Dtype::Float32)?, 2, false)?.as_dtype(raw.dtype())?;
        let pooled = rms_norm(&pooled, Some(&self.k_norm), self.eps)?;
        let rotated = apply_partial_rope(
            &pooled.expand_dims(2)?,
            &cos.expand_dims(1)?,
            &sin.expand_dims(1)?,
        )?;
        let blocks = rotated.index((.., .., 0, ..));
        Ok(Pooled {
            wide: blocks.as_dtype(Dtype::Float32)?,
            blocks,
        })
    }

    /// `_select_eager`'s dense mask for prepared queries `q` (`[1, S, heads,
    /// head_dim]`, positions `start..start + S`) over a context of `total`
    /// keys: each row's `block_topk` best complete blocks by relu-summed
    /// score, plus its open tail, causal.
    fn mask(&self, q: &Array, start: i32, cache: &mut QsaCache, total: i32) -> Result<Array> {
        let rows = q.shape()[1];
        let nb_total = total / self.ratio;
        let lane = self
            .rot8
            .filter(|settings| settings.serves(nb_total, self.head_dim));
        let (masked, qpos, nb_total) = self.mask_scores(q, start, cache, total, lane)?;
        let k_eff = self.block_topk.min(nb_total);
        if k_eff == self.block_topk {
            if let Some(top) = crate::qsa_select::radix_topk(&masked, k_eff)? {
                if let Some(mask) = crate::qsa_select::mask_chunked(
                    &top,
                    start,
                    self.ratio,
                    self.block_topk,
                    nb_total,
                )? {
                    return Self::pad_mask(mask, &qpos, total, nb_total * self.ratio);
                }
            }
        }
        let part = argpartition_axis(&masked, nb_total - k_eff, -1)?;
        let top = part.index((.., nb_total - k_eff..));
        if let Some(mask) = crate::qsa_select::mask(&part, start, self.ratio, self.block_topk)? {
            return Self::pad_mask(mask, &qpos, total, nb_total * self.ratio);
        }
        let (_, valid, _, nb_q, _) = self.masked_scores(q, start, cache, total, lane)?;
        let selected = zeros_dtype(&[rows, nb_total], Dtype::Bool)?.put_along_axis(
            &top.as_dtype(Dtype::Int64)?,
            Array::from_bool(true),
            -1,
        )?;
        let selected = logical_and(&selected, &valid)?;
        let mut tokens = repeat_axis::<bool>(selected, self.ratio, 1)?;
        if nb_total * self.ratio < total {
            let pad = zeros_dtype(&[rows, total - nb_total * self.ratio], Dtype::Bool)?;
            tokens = concatenate(&[&tokens, &pad], 1)?;
        }
        let tpos = arange::<_, i32>(0, total, 1)?.expand_dims(0)?;
        let tail = ge(&tpos, &nb_q.multiply(Array::from_int(self.ratio))?)?;
        let causal = le(&tpos, &qpos)?;
        let mask = logical_and(&logical_or(&tokens, &tail)?, &causal)?;
        Ok(mask.expand_dims(0)?.expand_dims(0)?)
    }

    /// A mask over complete blocks (`width` tokens) with the small causal tail
    /// for the tokens past the last complete block when `total > width`.
    fn pad_mask(mask: Array, qpos: &Array, total: i32, width: i32) -> Result<Array> {
        if width < total {
            let tpos = arange::<_, i32>(width, total, 1)?.expand_dims(0)?;
            let causal = le(&tpos, qpos)?.expand_dims(0)?.expand_dims(0)?;
            Ok(concatenate(&[&mask, &causal], -1)?)
        } else {
            Ok(mask)
        }
    }

    /// `_select_eager`'s rows-gather token lists for prepared queries `q`
    /// over a context of `total` keys: [`QsaIndexer::mask`]'s selection, each
    /// row's selected blocks' keys, ascending when `ascending` and in the
    /// selector's order otherwise, then its open tail
    /// ([`kv_int8::token_lists`]). Ascending block order is exactly Python's
    /// V3 `mode="row_tokens"` epilogue: valid blocks ascending, invalid slots
    /// after them as token 0/false, then the open tail.
    fn tokens(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        total: i32,
        ascending: bool,
    ) -> Result<kv_int8::TokenLists> {
        let nb_total = total / self.ratio;
        let lane = self
            .rot8
            .filter(|settings| settings.serves(nb_total, self.head_dim));
        if ascending {
            let top = self.eager_top(q, start, cache, total, lane)?;
            return kv_int8::token_lists(
                &top.top, &top.valid, &top.qpos, &top.nb_q, self.ratio, true,
            );
        }
        let (masked, valid, qpos, nb_q, nb_total) =
            self.masked_scores(q, start, cache, total, lane)?;
        let k_eff = self.block_topk.min(nb_total);
        let top = if k_eff == self.block_topk {
            match crate::qsa_select::ordered_topk(&masked, k_eff)? {
                Some(top) => top,
                None => {
                    let part = argpartition_axis(&masked, nb_total - k_eff, -1)?;
                    part.index((.., nb_total - k_eff..))
                }
            }
        } else {
            let part = argpartition_axis(&masked, nb_total - k_eff, -1)?;
            part.index((.., nb_total - k_eff..))
        };
        if let Some((idx, ok)) = crate::qsa_select::tokens(&top, start, self.ratio)? {
            return Ok(kv_int8::TokenLists { idx, ok });
        }
        kv_int8::token_lists(&top, &valid, &qpos, &nb_q, self.ratio, false)
    }

    /// `_select_eager`'s large-prefill return: the eager selection of
    /// [`QsaIndexer::mask`] as each row's block ids, ascending, with their
    /// validity (a padded slot holds block 0).
    fn eager_blocks(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        total: i32,
    ) -> Result<Blocks> {
        let top = self.eager_top(q, start, cache, total, None)?;
        let blocks = blocks_of(&top.top, &top.valid)?;
        qsa_lanes::note_eager_selection();
        Ok(blocks)
    }

    /// The pooled key bank's score product with the prepared queries and the
    /// divisor the block scores divide by.
    fn score_product(
        &self,
        q: &Array,
        cache: &mut QsaCache,
        nb_total: i32,
    ) -> Result<(Array, Array)> {
        let pooled_t = cache.pooled_f32_view(nb_total)?;
        let divisor = Array::from_f32(narrow(f64::from(self.head_dim).sqrt()));
        let raw = matmul(&q.as_dtype(Dtype::Float32)?, &pooled_t)?;
        Ok((raw, divisor))
    }

    /// The eager block-score chain: relu, ordered head sum, divide, mask and
    /// tie-break, from the score product `raw`.
    fn eager_masked(
        &self,
        raw: &Array,
        valid: &Array,
        blk: &Array,
        divisor: &Array,
    ) -> Result<Array> {
        let scores = sum_axis(&maximum(raw, Array::from_f32(0.0))?, 2, false)?
            .divide(divisor)?
            .index(0);
        let scores = select(valid, &scores, Array::from_f32(f32::NEG_INFINITY))?;
        // torch.topk's tie-break: a block whose every head-dot is negative
        // scores exactly 0.0, and the lowest such block wins.
        Ok(scores.subtract(
            blk.as_dtype(Dtype::Float32)?
                .multiply(Array::from_f32(1e-12))?,
        )?)
    }

    /// The rows' positions, visible complete blocks, block numbers and
    /// visibility mask for queries at `start..start + rows`.
    fn visibility(
        &self,
        start: i32,
        rows: i32,
        nb_total: i32,
    ) -> Result<(Array, Array, Array, Array)> {
        let positions: Vec<i32> = (start..start + rows).collect();
        let visible: Vec<i32> = positions.iter().map(|&p| (p + 1) / self.ratio).collect();
        let qpos = Array::from_slice(&positions, &[rows, 1]);
        let nb_q = Array::from_slice(&visible, &[rows, 1]);
        let blk = arange::<_, i32>(0, nb_total, 1)?.expand_dims(0)?;
        let valid = lt(&blk, &nb_q)?;
        Ok((qpos, nb_q, blk, valid))
    }

    /// The masked block scores of prepared queries `q` (`[1, S, heads,
    /// head_dim]`, positions `start..start + S`) over a context of `total`
    /// keys, and the visibility, positions and visible block counts the
    /// selector and the eager fallback read. With `rot8`, the scores come from
    /// S-Mode's rotated INT8 mirror where its kernels serve; the top-k over
    /// them is the same.
    fn masked_scores(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        total: i32,
        rot8: Option<rot8::Settings>,
    ) -> Result<(Array, Array, Array, Array, i32)> {
        let rows = q.shape()[1];
        let nb_total = total / self.ratio;
        let (qpos, nb_q, blk, valid) = self.visibility(start, rows, nb_total)?;
        let lane = rot8.and_then(|settings| self.rot8_scores(q, start, cache, nb_total, settings));
        let masked = if let Some(scores) = lane {
            scores
        } else {
            let (raw, divisor) = self.score_product(q, cache, nb_total)?;
            if let Some(masked) = crate::qsa_select::scores(&raw, start, &divisor, self.ratio)? {
                masked
            } else {
                self.eager_masked(&raw, &valid, &blk, &divisor)?
            }
        };
        Ok((masked, valid, qpos, nb_q, nb_total))
    }

    /// The block scores for the mask path, without the visibility arrays the
    /// fused scores kernel and the radix/chunked mask do not read.
    fn mask_scores(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        total: i32,
        rot8: Option<rot8::Settings>,
    ) -> Result<(Array, Array, i32)> {
        let rows = q.shape()[1];
        let nb_total = total / self.ratio;
        let positions: Vec<i32> = (start..start + rows).collect();
        let qpos = Array::from_slice(&positions, &[rows, 1]);
        let lane = rot8.and_then(|settings| self.rot8_scores(q, start, cache, nb_total, settings));
        let masked = if let Some(scores) = lane {
            scores
        } else {
            let (raw, divisor) = self.score_product(q, cache, nb_total)?;
            if let Some(masked) = crate::qsa_select::scores(&raw, start, &divisor, self.ratio)? {
                masked
            } else {
                let (_, _, blk, valid) = self.visibility(start, rows, nb_total)?;
                self.eager_masked(&raw, &valid, &blk, &divisor)?
            }
        };
        Ok((masked, qpos, nb_total))
    }

    /// `_select_eager`'s scores and top-k for prepared queries `q` (`[1, S,
    /// heads, head_dim]`, positions `start..start + S`) over a context of
    /// `total` keys: each row's `block_topk` best complete blocks by
    /// relu-summed score (unordered, padding past a row's visible blocks),
    /// which blocks each row sees, and the rows' positions and visible block
    /// counts `[S, 1]`. With `rot8`, the scores come from S-Mode's rotated
    /// INT8 mirror (Python's v3 selector under S-Mode) where its kernels
    /// serve; the top-k over them is the same.
    fn eager_top(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        total: i32,
        rot8: Option<rot8::Settings>,
    ) -> Result<EagerTop> {
        let (masked, valid, qpos, nb_q, nb_total) =
            self.masked_scores(q, start, cache, total, rot8)?;
        let k_eff = self.block_topk.min(nb_total);
        let part = argpartition_axis(&masked, nb_total - k_eff, -1)?;
        let top = part.index((.., nb_total - k_eff..));
        Ok(EagerTop {
            top,
            valid,
            qpos,
            nb_q,
        })
    }
}

impl QsaIndexer {
    /// The rot8 lane's scores `[S, nb_total]` for prepared queries `q`, the
    /// mirror first brought up to `nb_total` blocks; `None` (the eager
    /// scorer serves) where the kernels decline, as Python falls back.
    fn rot8_scores(
        &self,
        q: &Array,
        start: i32,
        cache: &mut QsaCache,
        nb_total: i32,
        settings: rot8::Settings,
    ) -> Option<Array> {
        let lane_scores = (|| -> Result<Array> {
            let pooled = cache
                .pooled
                .as_ref()
                .ok_or_else(|| Error::Config("no pooled QSA blocks to mirror".into()))?;
            cache.rot8.sync(pooled, nb_total)?;
            cache.rot8.score(q, start, self.ratio, settings)
        })();
        if lane_scores.is_err() {
            rot8::note_decline();
        }
        lane_scores.ok()
    }
}

/// What [`QsaIndexer::eager_top`] gives.
struct EagerTop {
    /// Each row's `block_topk` best blocks `[S, k]`, in no order.
    top: Array,
    /// Which blocks each row sees `[S, blocks]`.
    valid: Array,
    /// The rows' positions `[S, 1]`.
    qpos: Array,
    /// The rows' visible complete blocks `[S, 1]`.
    nb_q: Array,
}

#[cfg(test)]
impl QsaIndexer {
    /// The pack's indexer geometry (4 heads of 128, blocks of 4) with
    /// `qk_proj`, `block_topk` blocks per query and distinct random norms.
    pub(crate) fn for_test(qk_proj: QuantizedLinear, block_topk: i32) -> Result<Self> {
        Ok(Self {
            qk_proj,
            q_norm: tests::norm_weight(41)?,
            k_norm: tests::norm_weight(42)?,
            heads: 4,
            head_dim: 128,
            ratio: 4,
            block_topk,
            eps: 1e-6,
            sparse_attention: false,
            direct_attention: false,
            rot8: None,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::ops::{
        QuantizationMode, QuantizeOptions, arange, argpartition_axis, concatenate, ge, le,
        logical_and, logical_or, lt, maximum, quantize, repeat_axis, select, sort_axis, sum_axis,
        zeros_dtype,
    };
    use mtplx_mlx::mlx_rs::{Array, Dtype, random};
    use mtplx_mlx::{QuantizedLinear, RowStable};
    use serde::Deserialize;
    use sha2::{Digest, Sha256};

    use super::{
        QsaCache, QsaIndexer, Sel, Selection, Tier, Want, ascending_token_order, v3_qsa_index_from,
    };
    use crate::attention::Rope;
    use crate::{Error, Result, rot8};

    pub fn bf16_normal(shape: &[i32], seed: u64) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(Dtype::Bfloat16)?)
    }

    /// A 4-bit group-64 projection `[out, in]` of random weights.
    pub fn projection(out: i32, inputs: i32, seed: u64) -> Result<QuantizedLinear> {
        let (weight, scales, biases) = quantize(
            bf16_normal(&[out, inputs], seed)?.multiply(Array::from_f32(0.05))?,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(4),
            },
        )?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases: biases.ok_or_else(|| Error::Config("affine biases".into()))?,
            group_size: 64,
            bits: 4,
        })
    }

    pub fn rope() -> Result<Rope> {
        Rope::new(10_000_000.0, "default", 64)
    }

    /// A 128-wide norm weight around one (`1 + 0.25 * normal`), bf16.
    pub fn norm_weight(seed: u64) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(&[128], None, None, &key)?
            .multiply(Array::from_f32(0.25))?
            .add(Array::from_f32(1.0))?
            .as_dtype(Dtype::Bfloat16)?)
    }

    /// `x` rounded to bfloat16 (to nearest, ties to even), as MLX stores it.
    fn bf16(x: f64) -> f64 {
        let bits = mtplx_mlx::narrow(x).to_bits();
        let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000;
        f64::from(f32::from_bits(rounded))
    }

    /// One 128-wide row RMS-normed with `weight`, stored as bf16.
    fn host_norm(row: &[f64], weight: &[f64]) -> Vec<f64> {
        let mean_square = row.iter().map(|v| v * v).sum::<f64>() / 128.0;
        let scale = 1.0 / (mean_square + 1e-6).sqrt();
        row.iter()
            .zip(weight)
            .map(|(v, w)| bf16(v * scale * w))
            .collect()
    }

    /// One 128-wide row with its first 64 dims rotated at `position` (the
    /// attention's `inv_freq`, base 1e7), stored as bf16.
    fn host_rope(row: &[f64], position: f64) -> Vec<f64> {
        let mut out = row.to_vec();
        for (i, pair) in (0..32_i32).zip(0_usize..) {
            let inv_freq = 1.0 / 10_000_000_f64.powf(f64::from(2 * i) / 64.0);
            let (sin, cos) = (position * inv_freq).sin_cos();
            let (x1, x2) = (row[pair], row[pair + 32]);
            out[pair] = bf16(x2.mul_add(-sin, x1 * cos));
            out[pair + 32] = bf16(x1.mul_add(sin, x2 * cos));
        }
        out
    }

    /// The array's values as f64, on the host.
    fn host_f64(array: &Array) -> Result<Vec<f64>> {
        Ok(host_f32(array)?.into_iter().map(f64::from).collect())
    }

    /// `position` as the f64 the rotary tables take.
    fn place(position: usize) -> Result<f64> {
        Ok(f64::from(
            i32::try_from(position).map_err(|_| Error::Config("position".into()))?,
        ))
    }

    /// The first `blocks` pooled blocks of the keys in `wide` (rows of the
    /// projection's 640 outputs, the key at 512), pooled on the host.
    fn host_pooling(wide: &[f64], k_norm: &[f64], blocks: usize) -> Result<Vec<Vec<f64>>> {
        (0..blocks)
            .map(|block| {
                let mean: Vec<f64> = (0..128)
                    .map(|d| {
                        bf16(
                            (0..4)
                                .map(|r| wide[(block * 4 + r) * 640 + 512 + d])
                                .sum::<f64>()
                                / 4.0,
                        )
                    })
                    .collect();
                Ok(host_rope(&host_norm(&mean, k_norm), place(block * 4)?))
            })
            .collect()
    }

    /// The four prepared query heads of the row at `position` in `wide`.
    fn host_queries(wide: &[f64], q_norm: &[f64], position: usize) -> Result<Vec<Vec<f64>>> {
        (0..4)
            .map(|head| {
                let from = position * 640 + head * 128;
                Ok(host_rope(
                    &host_norm(&wide[from..from + 128], q_norm),
                    place(position)?,
                ))
            })
            .collect()
    }

    /// An indexer over a 256-wide hidden state.
    pub fn indexer(block_topk: i32) -> Result<QsaIndexer> {
        QsaIndexer::for_test(projection(5 * 128, 256, 3)?, block_topk)
    }

    /// The one-launch text query preparation gives the eager preparation's
    /// element-type values, stored as float32, bit for bit.
    #[test]
    fn fused_query_prepare_matches_the_eager_one() -> Result<()> {
        let indexer = indexer(512)?;
        let rope = rope()?;
        let rows = 5;
        let qk = bf16_normal(&[1, rows, 5 * 128], 99)?;
        let start = 4093;
        let (cos, sin) = rope.cos_sin(start, rows)?;
        let (q_eager, _) = indexer.prepare(&qk, &cos, &sin)?;
        let q = qk.index((.., .., ..4 * 128)).reshape(&[1, rows, 4, 128])?;
        let prepared =
            crate::qsa_prepare::queries(&q, &indexer.q_norm, rope.inv_freq(), start, indexer.eps)?;
        let Some(prepared) = prepared else {
            return Err(Error::Config(
                "the query-preparation kernel declined".into(),
            ));
        };
        q_eager.eval()?;
        prepared.eval()?;
        assert!(prepared.eq_exact(&q_eager.as_dtype(Dtype::Float32)?)?);
        Ok(())
    }

    /// The one-launch pooled key gives the eager block's element-type values,
    /// element for element, bit for bit.
    #[test]
    fn fused_pool_prepare_matches_the_eager_one() -> Result<()> {
        let indexer = indexer(512)?;
        let rope = rope()?;
        let blocks = 7;
        let block_start = 4093;
        let raw = bf16_normal(&[1, blocks * indexer.ratio, indexer.head_dim], 101)?;
        let positions = arange::<_, i32>(block_start, block_start + blocks, 1)?
            .multiply(Array::from_int(indexer.ratio))?;
        let (cos, sin) = rope.cos_sin_of(&positions)?;
        let eager = indexer.pool(&[raw.clone(), cos, sin])?;
        let pooled = crate::qsa_prepare::pool(
            &raw,
            &indexer.k_norm,
            rope.inv_freq(),
            block_start,
            indexer.ratio,
            indexer.eps,
        )?;
        let Some(pooled) = pooled else {
            return Err(Error::Config("the pool-key kernel declined".into()));
        };
        eager.blocks.eval()?;
        eager.wide.eval()?;
        pooled.eval()?;
        assert!(pooled.eq_exact(&eager.blocks)?);
        assert!(pooled.as_dtype(Dtype::Float32)?.eq_exact(&eager.wide)?);
        Ok(())
    }

    /// The fused block scores give the eager relu, ordered head sum, divide,
    /// visibility mask and tie-break chain's bits, including zero-score ties.
    #[test]
    fn block_scores_kernel_matches_the_eager_chain() -> Result<()> {
        let ratio = 4;
        let heads = 4;
        let head_dim = 128;
        let divisor = Array::from_slice(&[mtplx_mlx::narrow(f64::from(head_dim).sqrt())], &[1]);
        for (start, rows, blocks, seed, ties) in [
            (2048, 4, 513, 17, false),
            (8192, 4, 2062, 19, false),
            (12288, 8, 3073, 23, true),
            (32760, 8, 8192, 29, true),
        ] {
            let key = random::key(seed)?;
            let mut raw = random::normal::<f32>(&[1, rows, heads, blocks], None, None, &key)?;
            if ties {
                raw = raw.multiply(Array::from_f32(1e-8))?;
            }
            let positions: Vec<i32> = (start..start + rows).collect();
            let visible: Vec<i32> = positions.iter().map(|&p| (p + 1) / ratio).collect();
            let nb_q = Array::from_slice(&visible, &[rows, 1]);
            let block = arange::<_, i32>(0, blocks, 1)?.expand_dims(0)?;
            let valid = lt(&block, &nb_q)?;
            let scores = sum_axis(&maximum(&raw, Array::from_f32(0.0))?, 2, false)?
                .divide(&divisor)?
                .index(0);
            let chain = select(&valid, &scores, Array::from_f32(f32::NEG_INFINITY))?.subtract(
                block
                    .as_dtype(Dtype::Float32)?
                    .multiply(Array::from_f32(1e-12))?,
            )?;
            let kernel = crate::qsa_select::scores(&raw, start, &divisor, ratio)?
                .ok_or_else(|| Error::Config("the block-score kernel declined".into()))?;
            chain.eval()?;
            kernel.eval()?;
            assert!(
                chain.eq_exact(&kernel)?,
                "start {start}, rows {rows}, blocks {blocks}, ties {ties}"
            );
        }
        Ok(())
    }

    /// The fused rows-gather token lists give the eager unsorted lists' ids
    /// and validity bits, element for element.
    #[test]
    fn token_lists_kernel_matches_the_eager_chain() -> Result<()> {
        let ratio = 4;
        for (start, rows, blocks, k) in [
            (4096, 2, 1024, 512),
            (8192, 4, 2062, 512),
            (8192, 4, 2062, 300),
            (32760, 8, 8192, 512),
        ] {
            let positions: Vec<i32> = (start..start + rows).collect();
            let visible: Vec<i32> = positions.iter().map(|&p| (p + 1) / ratio).collect();
            let qpos = Array::from_slice(&positions, &[rows, 1]);
            let nb_q = Array::from_slice(&visible, &[rows, 1]);
            let block = arange::<_, i32>(0, blocks, 1)?.expand_dims(0)?;
            let valid = lt(&block, &nb_q)?;
            let mut ids = Vec::with_capacity(usize::try_from(rows * k).expect("top slots"));
            for row in 0..rows {
                for slot in 0..k {
                    ids.push(((slot * 9_973 + row * 131) % blocks) as u32);
                }
            }
            let unsigned = Array::from_slice(&ids, &[rows, k]);
            let signed: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
            let signed = Array::from_slice(&signed, &[rows, k]);
            for (label, top) in [("int32", &signed), ("uint32", &unsigned)] {
                let chain = crate::kv_int8::token_lists(top, &valid, &qpos, &nb_q, ratio, false)?;
                let (idx, ok) = crate::qsa_select::tokens(top, start, ratio)?
                    .ok_or_else(|| Error::Config("the token-list kernel declined".into()))?;
                chain.idx.eval()?;
                chain.ok.eval()?;
                idx.eval()?;
                ok.eval()?;
                assert!(
                    chain.idx.eq_exact(&idx)? && chain.ok.eq_exact(&ok)?,
                    "start {start}, rows {rows}, blocks {blocks}, k {k}, {label}"
                );
            }
        }
        Ok(())
    }

    /// The radix top-k selects the same block set as the last `topk` columns of
    /// MLX's argpartition, including exact duplicates. Its order is the radix
    /// rank order, which is not argpartition's order; the mask path uses only
    /// the set, and the token path restores the order in [`ordered_topk`].
    #[test]
    fn radix_topk_matches_argpartition() -> Result<()> {
        for (rows, blocks, topk, seed, ties) in [
            (4, 513, 512, 11, false),
            (4, 2050, 512, 13, false),
            (8, 4096, 512, 17, true),
            (4, 8192, 512, 19, false),
        ] {
            let key = random::key(seed)?;
            let mut masked = random::normal::<f32>(&[rows, blocks], None, None, &key)?;
            if ties {
                let first = masked.index((.., ..blocks / 2));
                masked = concatenate(&[&first, &first], 1)?;
            }
            let part = argpartition_axis(&masked, blocks - topk, -1)?;
            let want = sort_axis(&part.index((.., blocks - topk..)), -1)?;
            let got = crate::qsa_select::radix_topk(&masked, topk)?
                .ok_or_else(|| Error::Config("the radix top-k declined".into()))?;
            let got = sort_axis(&got, -1)?;
            want.eval()?;
            got.eval()?;
            assert!(
                want.eq_exact(&got)?,
                "rows {rows}, blocks {blocks}, ties {ties}"
            );
        }
        Ok(())
    }

    /// The order-preserving radix selector gives the library argpartition's
    /// last `topk` columns in the same order, including exact duplicates.
    #[test]
    fn ordered_topk_matches_argpartition() -> Result<()> {
        for (rows, blocks, topk, seed, ties) in [
            (4, 513, 512, 11, false),
            (4, 2050, 512, 13, false),
            (8, 4096, 512, 17, true),
            (4, 8192, 512, 19, false),
            (4, 4097, 512, 23, true),
        ] {
            let key = random::key(seed)?;
            let mut masked = random::normal::<f32>(&[rows, blocks], None, None, &key)?;
            if ties {
                let first = masked.index((.., ..blocks / 2));
                let mut parts = vec![first.clone(), first];
                if blocks % 2 == 1 {
                    parts.push(masked.index((.., blocks - 1..)));
                }
                masked = concatenate(&parts, 1)?;
            }
            let want = argpartition_axis(&masked, blocks - topk, -1)?;
            let want = want.index((.., blocks - topk..));
            let got = crate::qsa_select::ordered_topk(&masked, topk)?
                .ok_or_else(|| Error::Config("the ordered selector declined".into()))?;
            want.eval()?;
            got.eval()?;
            assert!(
                want.eq_exact(&got)?,
                "rows {rows}, blocks {blocks}, topk {topk}, ties {ties}"
            );
        }
        Ok(())
    }

    /// The fused QSA mask kernel matches the eager selection mask, including a
    /// total that is not a multiple of the ratio (whose short tail is the
    /// causal mask past the last complete block).
    #[test]
    fn mask_kernel_matches_the_eager_chain() -> Result<()> {
        let ratio = 4;
        let topk = 512;
        for (start, rows, blocks, seed) in [
            (2050, 4, 513, 17),
            (8188, 4, 2048, 19),
            (8192, 4, 2049, 23),
            (32760, 8, 8192, 29),
        ] {
            let key = random::key(seed)?;
            let masked = random::normal::<f32>(&[rows, blocks], None, None, &key)?;
            let k_eff = topk.min(blocks);
            let part = argpartition_axis(&masked, blocks - k_eff, -1)?;
            let top = part.index((.., blocks - k_eff..));
            let positions: Vec<i32> = (start..start + rows).collect();
            let qpos = Array::from_slice(&positions, &[rows, 1]);
            let visible: Vec<i32> = positions.iter().map(|&p| (p + 1) / ratio).collect();
            let nb_q = Array::from_slice(&visible, &[rows, 1]);
            let blk = arange::<_, i32>(0, blocks, 1)?.expand_dims(0)?;
            let valid = lt(&blk, &nb_q)?;
            let selected = zeros_dtype(&[rows, blocks], Dtype::Bool)?.put_along_axis(
                &top.as_dtype(Dtype::Int64)?,
                Array::from_bool(true),
                -1,
            )?;
            let selected = logical_and(&selected, &valid)?;
            let mut tokens = repeat_axis::<bool>(selected, ratio, 1)?;
            let total = start + rows;
            let width = blocks * ratio;
            if width < total {
                let pad = zeros_dtype(&[rows, total - width], Dtype::Bool)?;
                tokens = concatenate(&[&tokens, &pad], 1)?;
            }
            let tpos = arange::<_, i32>(0, total, 1)?.expand_dims(0)?;
            let tail = ge(&tpos, &nb_q.multiply(Array::from_int(ratio))?)?;
            let causal = le(&tpos, &qpos)?;
            let eager = logical_and(&logical_or(&tokens, &tail)?, &causal)?
                .expand_dims(0)?
                .expand_dims(0)?;
            let mut fused = crate::qsa_select::mask(&part, start, ratio, topk)?
                .ok_or_else(|| Error::Config("the QSA mask kernel declined".into()))?;
            if width < total {
                let tpos = arange::<_, i32>(width, total, 1)?.expand_dims(0)?;
                let causal = le(&tpos, &qpos)?.expand_dims(0)?.expand_dims(0)?;
                fused = concatenate(&[&fused, &causal], -1)?;
            }
            eager.eval()?;
            fused.eval()?;
            assert!(
                eager.eq_exact(&fused)?,
                "start {start}, rows {rows}, blocks {blocks}"
            );
            let radix = crate::qsa_select::radix_topk(&masked, topk)?
                .ok_or_else(|| Error::Config("the radix top-k declined".into()))?;
            let mut chunked = crate::qsa_select::mask_chunked(&radix, start, ratio, topk, blocks)?
                .ok_or_else(|| Error::Config("the chunked QSA mask declined".into()))?;
            if width < total {
                let tpos = arange::<_, i32>(width, total, 1)?.expand_dims(0)?;
                let causal = le(&tpos, &qpos)?.expand_dims(0)?.expand_dims(0)?;
                chunked = concatenate(&[&chunked, &causal], -1)?;
            }
            chunked.eval()?;
            assert!(
                eager.eq_exact(&chunked)?,
                "start {start}, rows {rows}, blocks {blocks}, radix/chunked"
            );
        }
        Ok(())
    }

    /// The simd top-k selects the same 512-block set as the stock
    /// argpartition's last 512 columns, including the cutoff where every
    /// adjusted score rounds to the same value.
    #[test]
    fn the_simd_top_k_takes_the_argpartitions_blocks() -> Result<()> {
        for (start, rows, blocks) in [(2048, 4, 513), (8192, 4, 2049), (12288, 8, 3074)] {
            let total = start + rows;
            assert_eq!(total / 4, blocks);
            let visible: Vec<i32> = (start..start + rows).map(|p| (p + 1) / 4).collect();
            let mut values = Vec::new();
            for (row, &seen) in visible.iter().enumerate() {
                for block in 0..blocks {
                    values.push(if block >= seen {
                        f32::NEG_INFINITY
                    } else {
                        match row % 3 {
                            0 => 1.0,
                            1 => 0.0,
                            _ => (block as f32 * 0.37 + row as f32 * 0.11) % 1.0,
                        }
                    });
                }
            }
            let scores = Array::from_slice(&values, &[rows, blocks]);
            let blk = arange::<_, i32>(0, blocks, 1)?.expand_dims(0)?;
            let nb_q = Array::from_slice(&visible, &[rows, 1]);
            let valid = lt(&blk, &nb_q)?;
            let masked = select(&valid, &scores, Array::from_f32(f32::NEG_INFINITY))?;
            let adjusted = masked.subtract(
                &blk.as_dtype(Dtype::Float32)?
                    .multiply(Array::from_f32(1e-12))?,
            )?;
            let k = 512;
            let fallback = argpartition_axis(&adjusted, blocks - k, -1)?.index((.., blocks - k..));
            let (ids, ok, _) = crate::qsa_lanes::top_blocks(&masked, start, total, blocks)?;
            let ids_host = host_f32(&ids.as_dtype(Dtype::Float32)?)?;
            let ok_host = host_bools(&ok)?;
            let fallback_host = host_f32(&fallback.as_dtype(Dtype::Float32)?)?;
            for row in 0..usize::try_from(rows).expect("row count") {
                let base = row * 512usize;
                let mut got: Vec<i32> = (0..512usize)
                    .filter(|&slot| ok_host[base + slot])
                    .map(|slot| ids_host[base + slot] as i32)
                    .collect();
                got.sort_unstable();
                let mut want: Vec<i32> = (0..512usize)
                    .map(|slot| fallback_host[base + slot] as i32)
                    .collect();
                want.sort_unstable();
                assert_eq!(got, want, "start {start}, rows {rows}, row {row}");
            }
        }
        Ok(())
    }

    /// `rows` rows of indexer output (`[1, rows, 640]`) for the hidden rows
    /// `hidden` of a sequence.
    fn qk_of(indexer: &QsaIndexer, hidden: &Array) -> Result<Array> {
        indexer.project(hidden)
    }

    fn mask_of(selection: Selection) -> Result<Array> {
        match selection {
            Selection::Mask(mask) => Ok(mask),
            Selection::Dense => Err(Error::Config("dense, not a mask".into())),
            Selection::Rows(_) => Err(Error::Config("rows, not a mask".into())),
            Selection::Blocks(..) => Err(Error::Config("blocks, not a mask".into())),
            Selection::Tokens(_) | Selection::TokenRows(_) => {
                Err(Error::Config("token lists, not a mask".into()))
            }
        }
    }

    fn host_bools(array: &Array) -> Result<Vec<bool>> {
        let ints = array.as_dtype(Dtype::Int32)?;
        ints.eval()?;
        Ok(ints.as_slice::<i32>().iter().map(|&v| v != 0).collect())
    }

    fn host_f32(array: &Array) -> Result<Vec<f32>> {
        let floats = array.as_dtype(Dtype::Float32)?;
        floats.eval()?;
        Ok(floats.as_slice::<f32>().to_vec())
    }

    /// The indexer's pooled blocks equal a pooling done on the host from the
    /// projected keys (float32 mean of four, `k_layernorm`, rotated at the
    /// block's first position, bf16 at each step) to within bf16 rounding;
    /// and the selector's mask equals one built on the host from queries it
    /// prepares itself (`q_layernorm`, rotated at the row's position) against
    /// those blocks: each row's `block_topk` best visible blocks by
    /// relu-summed score (rows whose cut falls within a near tie are left
    /// out), its open tail, causal, no row seeing past its own position.
    #[test]
    fn the_selector_mask_equals_a_host_reference() -> Result<()> {
        let (topk, history, rows) = (6, 61, 7);
        let indexer = indexer(topk)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, history + rows, 256], 11)?;
        let mut cache = QsaCache::default();
        let qk = qk_of(&indexer, &hidden)?;
        indexer.select(&qk.index((.., ..history)), &rope, &mut cache, 0, history)?;
        let mask = mask_of(indexer.select(
            &qk.index((.., history..)),
            &rope,
            &mut cache,
            history,
            rows,
        )?)?;
        let total = history + rows;
        assert_eq!(mask.shape(), &[1, 1, rows, total]);
        let got = host_bools(&mask)?;

        let usize_of = |v: i32| usize::try_from(v).map_err(|_| Error::Config("negative".into()));
        let (rows_u, topk_u, total_u) = (usize_of(rows)?, usize_of(topk)?, usize_of(total)?);
        let wide = host_f64(&qk)?;
        let pooled = host_pooling(&wide, &host_f64(&indexer.k_norm)?, total_u / 4)?;
        let q_norm = host_f64(&indexer.q_norm)?;
        let cached = host_f32(
            &cache
                .pooled
                .as_ref()
                .ok_or_else(|| Error::Config("pooled".into()))?
                .index((.., ..total / 4)),
        )?;
        for (block, ours) in pooled.iter().enumerate() {
            for (d, &value) in ours.iter().enumerate() {
                let theirs = f64::from(cached[block * 128 + d]);
                assert!(
                    (value - theirs).abs() <= 0.01_f64.mul_add(value.abs(), 0.02),
                    "block {block}, dim {d}: host {value}, indexer {theirs}"
                );
            }
        }

        let mut checked = 0;
        for row in 0..rows_u {
            let position = usize_of(history)? + row;
            let heads = host_queries(&wide, &q_norm, position)?;
            let visible = (position + 1) / 4;
            let mut scores: Vec<(f64, usize)> = (0..visible)
                .map(|block| {
                    let score: f64 = heads
                        .iter()
                        .map(|q| {
                            let dot: f64 = q.iter().zip(&pooled[block]).map(|(a, b)| a * b).sum();
                            dot.max(0.0)
                        })
                        .sum();
                    (score, block)
                })
                .collect();
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            if visible > topk_u {
                let (cut_in, cut_out) = (scores[topk_u - 1].0, scores[topk_u].0);
                if (cut_in - cut_out).abs() <= 1e-2 * cut_in.abs().max(1e-6) {
                    continue;
                }
            }
            let chosen: Vec<usize> = scores.iter().take(topk_u).map(|&(_, b)| b).collect();
            for key in 0..total_u {
                let expected =
                    key <= position && (key >= visible * 4 || chosen.contains(&(key / 4)));
                assert_eq!(got[row * total_u + key], expected, "row {row}, key {key}");
            }
            checked += 1;
        }
        assert!(
            checked >= rows_u - 1,
            "only {checked} rows clear of a near tie"
        );

        // No row sees a key past its own position, near ties included.
        let tpos = mtplx_mlx::mlx_rs::ops::arange::<_, i32>(0, total, 1)?.expand_dims(0)?;
        let qpos = mtplx_mlx::mlx_rs::ops::arange::<_, i32>(history, total, 1)?.expand_dims(1)?;
        let future = mtplx_mlx::mlx_rs::ops::gt(&tpos, &qpos)?;
        let leaked = logical_and(mask.index((0, 0)), &future)?;
        assert!(host_bools(&leaked)?.iter().all(|&v| !v));
        Ok(())
    }

    /// The oracle's selection in block form ([`QsaIndexer::eager_blocks`],
    /// what the sparse attention reads when the Metal selector does not
    /// serve) holds exactly the blocks of its mask: each row's valid ids are
    /// distinct, ascending and the mask's selected blocks, padding slots
    /// (rows that see fewer blocks than the budget) are invalid and hold
    /// block 0, and the mask is those blocks plus the open tail, causal.
    #[test]
    fn the_block_form_carries_the_masks_selection() -> Result<()> {
        // A row past the budget everywhere, then rows that see fewer blocks.
        for (topk, history, rows) in [(6, 61, 7), (6, 13, 20)] {
            let indexer = indexer(topk)?;
            let rope = rope()?;
            let hidden = bf16_normal(&[1, history + rows, 256], 17)?;
            let qk = qk_of(&indexer, &hidden)?;
            let mut cache = QsaCache::default();
            indexer.select(&qk.index((.., ..history)), &rope, &mut cache, 0, history)?;
            let chunk = qk.index((.., history..));
            let mask = mask_of(indexer.select(&chunk, &rope, &mut cache, history, rows)?)?;
            let total = history + rows;
            let (q, _) = indexer.queries_and_keys(&chunk, &rope, history, rows, None)?;
            let blocks = indexer.eager_blocks(&q, history, &mut cache, total)?;
            let k = topk.min(total / 4);
            assert_eq!(blocks.ids.shape(), &[rows, k]);
            assert_eq!(blocks.valid.shape(), &[rows, k]);

            let ids = blocks.ids.as_dtype(Dtype::Int32)?;
            ids.eval()?;
            let valid = host_bools(&blocks.valid)?;
            let got = host_bools(&mask)?;
            let usize_of =
                |v: i32| usize::try_from(v).map_err(|_| Error::Config("negative".into()));
            let (k_u, total_u) = (usize_of(k)?, usize_of(total)?);
            for (row, (row_ids, row_valid)) in ids
                .as_slice::<i32>()
                .chunks(k_u)
                .zip(valid.chunks(k_u))
                .enumerate()
            {
                let position = usize_of(history)? + row;
                let visible = (position + 1) / 4;
                let chosen: Vec<usize> = row_ids
                    .iter()
                    .zip(row_valid)
                    .filter(|&(_, &ok)| ok)
                    .map(|(&id, _)| usize_of(id))
                    .collect::<Result<_>>()?;
                assert!(
                    chosen.windows(2).all(|w| w[0] < w[1]),
                    "row {row}: {chosen:?}"
                );
                assert_eq!(chosen.len(), visible.min(k_u), "row {row}");
                assert!(chosen.iter().all(|&b| b < visible), "row {row}: {chosen:?}");
                for (&id, &ok) in row_ids.iter().zip(row_valid) {
                    assert!(ok || id == 0, "row {row}: padding holds {id}");
                }
                for key in 0..total_u {
                    let expected =
                        key <= position && (key >= visible * 4 || chosen.contains(&(key / 4)));
                    assert_eq!(got[row * total_u + key], expected, "row {row}, key {key}");
                }
            }
        }
        Ok(())
    }

    /// On a tensor-unit GPU, a prefill chunk past the sparse crossover (2,048
    /// rows reaching 4,096 tokens) gets its rows' blocks from the Metal
    /// selector, the oracle's choice but where scores within the selector's
    /// 1e-4 straddle a row's cut; a narrow chunk at the same length keeps the
    /// mask, and so does an indexer whose attention the lane does not fit.
    #[test]
    fn a_wide_chunk_past_the_crossover_selects_blocks() -> Result<()> {
        if !(crate::qsa_lanes::switches().attention && crate::qsa_lanes::switches().selector) {
            eprintln!("skipped: the lane is off here");
            return Ok(());
        }
        let mut lane = indexer(512)?;
        lane.sparse_attention = true;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, 4096 + 32, 256], 23)?;
        // The test projection's weights are float32; a pack's are bf16, and the
        // lane reads half-width queries only.
        let qk = qk_of(&lane, &hidden)?.as_dtype(Dtype::Bfloat16)?;
        let before = crate::qsa_lanes::counts();
        let mut cache = QsaCache::default();
        assert!(matches!(
            lane.select(&qk.index((.., ..2048)), &rope, &mut cache, 0, 2048)?,
            Selection::Dense
        ));
        let chunk = qk.index((.., 2048..4096));
        let Selection::Blocks(blocks, Tier::Flash) =
            lane.select(&chunk, &rope, &mut cache, 2048, 2048)?
        else {
            return Err(Error::Config("the wide chunk did not take the lane".into()));
        };
        let after = crate::qsa_lanes::counts();
        assert_eq!(after.metal_selections, before.metal_selections + 1);
        assert!(!after.unavailable);

        // Against the oracle's own block form for the same rows.
        let (q, _) = lane.queries_and_keys(&chunk, &rope, 2048, 2048, None)?;
        let eager = lane.eager_blocks(&q, 2048, &mut cache, 4096)?;
        let same = |a: &Array, b: &Array| -> Result<Vec<bool>> {
            let eq = a.eq(b)?.all_axis(-1, false)?;
            host_bools(&eq)
        };
        let ids = same(&blocks.ids, &eager.ids)?;
        let valid = same(&blocks.valid, &eager.valid)?;
        let agree = ids.iter().zip(&valid).filter(|&(&i, &v)| i && v).count();
        assert!(agree * 100 >= 2048 * 95, "only {agree} of 2048 rows agree");

        // 32 rows at 4,128 tokens: narrow, so the mask.
        assert!(matches!(
            lane.select(&qk.index((.., 4096..)), &rope, &mut cache, 4096, 32)?,
            Selection::Mask(_)
        ));
        // An indexer whose layer the lane does not fit keeps the mask.
        let plain = indexer(512)?;
        let mut cache = QsaCache::default();
        plain.select(&qk.index((.., ..2048)), &rope, &mut cache, 0, 2048)?;
        assert!(matches!(
            plain.select(&chunk, &rope, &mut cache, 2048, 2048)?,
            Selection::Mask(_)
        ));
        Ok(())
    }

    /// Without tensor units (the test's gate stands in for the environment's,
    /// which tensor units shut), a prefill chunk past the sparse crossover that
    /// the flash tier declines (2,048 rows reaching 4,160 tokens, an indexer
    /// whose layer the lane does not fit) gets the oracle's blocks for the
    /// direct tier, whose kernel attends over them as the masked attention
    /// does over the oracle's mask, to within bf16 rounding of a float32
    /// reference. The chunk keeps the mask with the gate shut, under its
    /// history floor, under the row floor, and for a layer without the Steel
    /// geometry; the tier never serves under [`RowStable`].
    #[test]
    fn a_chunk_the_flash_tier_declines_takes_the_direct_tier() -> Result<()> {
        use crate::glue::tests::same_bits;
        use crate::qsa_sparse::{self, Gate, with_gate};
        use mtplx_mlx::mlx_rs::fast::{
            ScaledDotProductAttentionMask, scaled_dot_product_attention,
        };
        use mtplx_mlx::mlx_rs::ops::{abs, concatenate, max, zeros_dtype};

        let (history, rows) = (2112, 2048);
        let total = history + rows;
        let open = Gate {
            on: true,
            min_context: 2049,
        };
        let mut direct = indexer(512)?;
        direct.direct_attention = true;
        let plain = indexer(512)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, total, 256], 7)?;
        // A pack's indexer queries are half width (the test projection's float32).
        let qk = qk_of(&direct, &hidden)?.as_dtype(Dtype::Bfloat16)?;
        // The selection of `rows` rows after a prefill of `history`, and the cache.
        let selection = |indexer: &QsaIndexer, gate: Gate, history: i32, rows: i32| {
            let mut cache = QsaCache::default();
            let chosen = with_gate(gate, || {
                indexer.select(&qk.index((.., ..history)), &rope, &mut cache, 0, history)?;
                let chunk = qk.index((.., history..history + rows));
                indexer.select(&chunk, &rope, &mut cache, history, rows)
            })?;
            Ok::<_, Error>((chosen, cache))
        };

        let (chosen, mut cache) = selection(&direct, open, history, rows)?;
        let Selection::Blocks(blocks, Tier::Direct) = chosen else {
            return Err(Error::Config(
                "the chunk did not take the direct tier".into(),
            ));
        };
        let chunk = qk.index((.., history..));
        let (q, _) = direct.queries_and_keys(&chunk, &rope, history, rows, None)?;
        let eager = direct.eager_blocks(&q, history, &mut cache, total)?;
        assert!(
            same_bits(&blocks.ids, &eager.ids)?,
            "the oracle's block ids"
        );
        assert!(
            same_bits(&blocks.valid, &eager.valid)?,
            "the oracle's validity"
        );

        let masked = |gate: Gate, history: i32, rows: i32, indexer: &QsaIndexer| {
            selection(indexer, gate, history, rows).map(|(s, _)| matches!(s, Selection::Mask(_)))
        };
        let shut = Gate { on: false, ..open };
        let high = Gate {
            min_context: history + 1,
            ..open
        };
        assert!(masked(shut, history, rows, &direct)?, "the gate shut");
        assert!(
            masked(high, history, rows, &direct)?,
            "under the history floor"
        );
        assert!(masked(open, history, 31, &direct)?, "under the row floor");
        assert!(masked(open, history, rows, &plain)?, "no Steel geometry");
        let row_stable = with_gate(open, || {
            let _verify = RowStable::enter();
            qsa_sparse::serves(history, rows)
        });
        assert!(!row_stable, "never under RowStable");

        // The kernel over the blocks against the masked attention over the
        // oracle's mask, a cache with poisoned rows past the context.
        let (Selection::Mask(mask), _) = selection(&direct, shut, history, rows)? else {
            return Err(Error::Config("a shut gate gave no mask".into()));
        };
        let q = bf16_normal(&[1, rows, 16, 256], 8)?.transpose_axes(&[0, 2, 1, 3])?;
        let poison = Array::from_f32(1000.0).as_dtype(Dtype::Bfloat16)?;
        let past = zeros_dtype(&[1, 2, 64, 256], Dtype::Bfloat16)?.add(&poison)?;
        let buffer = |seed| -> Result<Array> {
            let live = bf16_normal(&[1, 2, total, 256], seed)?;
            Ok(concatenate(&[&live, &past], 2)?)
        };
        let (k_buf, v_buf) = (buffer(9)?, buffer(10)?);
        let keys = k_buf.index((.., .., ..total));
        let values = v_buf.index((.., .., ..total));
        let scale = qsa_sparse::SCALE;
        let launches = qsa_sparse::launches();
        let kernel = qsa_sparse::attend(&q, &keys, &values, &blocks, history, scale)?;
        assert!(qsa_sparse::launches() > launches, "the launch is counted");
        let attend = |q: &Array, k: &Array, v: &Array| {
            let mask = ScaledDotProductAttentionMask::Array(&mask);
            scaled_dot_product_attention(q, k, v, scale, mask, None)
        };
        let sdpa = attend(&q, &keys, &values)?;
        let f32 = |a: &Array| a.as_dtype(Dtype::Float32);
        let reference = attend(&f32(&q)?, &f32(&keys)?, &f32(&values)?)?;
        let max_abs_diff = |a: &Array| -> Result<f32> {
            let diff = max(&abs(f32(a)?.subtract(&reference)?)?, None)?;
            diff.eval()?;
            Ok(diff.item_exact::<f32>())
        };
        let (kernel_err, sdpa_err) = (max_abs_diff(&kernel)?, max_abs_diff(&sdpa)?);
        println!("max |error| against float32: kernel {kernel_err:e}, masked SDPA {sdpa_err:e}");
        assert!(
            kernel_err <= (2.0 * sdpa_err).max(2e-3),
            "{kernel_err} vs {sdpa_err}"
        );
        Ok(())
    }

    /// At the pack's budget (512 blocks) attention stays dense through 2,051
    /// keys and the first mask comes at 2,052.
    #[test]
    fn selection_is_dense_through_2051_keys_and_sparse_at_2052() -> Result<()> {
        let indexer = indexer(512)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, 2052, 256], 5)?;
        let qk = qk_of(&indexer, &hidden)?;
        let mut cache = QsaCache::default();
        let at = |cache: &mut QsaCache, start: i32, rows: i32| {
            indexer.select(
                &qk.index((.., start..start + rows)),
                &rope,
                cache,
                start,
                rows,
            )
        };
        assert!(matches!(at(&mut cache, 0, 2048)?, Selection::Dense));
        assert!(matches!(at(&mut cache, 2048, 3)?, Selection::Dense));
        assert_eq!(cache.pooled_len, 512);
        let mask = mask_of(at(&mut cache, 2051, 1)?)?;
        assert_eq!(mask.shape(), &[1, 1, 1, 2052]);
        assert_eq!(cache.pooled_len, 513);
        Ok(())
    }

    /// A cache rebuilt from a longer run's buffers at a cold prefill's forward
    /// end holds the cold run's buffers, laid out alike, and its next forward
    /// selects what the cold run's next forward selects.
    #[test]
    fn a_rebuilt_cache_equals_the_cold_prefills() -> Result<()> {
        // Forward ends of the cold prefill, the turn's extra forwards, and
        // the next chunk both runs take.
        for (cold_ends, extra, next) in [
            (vec![16, 32], vec![33, 34, 40], 48),
            (vec![1024, 2048], vec![2049, 2050, 2060], 2080),
        ] {
            let indexer = indexer(4)?;
            let rope = rope()?;
            let hidden = bf16_normal(&[1, next, 256], 11)?;
            let qk = qk_of(&indexer, &hidden)?;
            let run = |cache: &mut QsaCache, ends: &[i32]| -> Result<Option<Selection>> {
                let mut start = cache.pooled_len * 4;
                let mut last = None;
                for &end in ends {
                    let rows = end - start;
                    last = Some(indexer.select(
                        &qk.index((.., start..end)),
                        &rope,
                        cache,
                        start,
                        rows,
                    )?);
                    start = end;
                }
                Ok(last)
            };
            let mut cold = QsaCache::default();
            run(&mut cold, &cold_ends)?;
            let mut turn = QsaCache::default();
            run(&mut turn, &cold_ends)?;
            for &end in &extra {
                let start = end - 1;
                indexer.select(&qk.index((.., start..end)), &rope, &mut turn, start, 1)?;
            }
            let (raw, pooled, _) = turn.buffers();
            let (raw, pooled) = (
                raw.ok_or_else(|| Error::Config("raw".into()))?,
                pooled.ok_or_else(|| Error::Config("pooled".into()))?,
            );
            let mut rebuilt = QsaCache::rebuilt(raw, pooled, &cold_ends, 4)?;
            assert_eq!(rebuilt.pooled_len, cold.pooled_len);
            let pairs = [
                (&cold.raw_keys, &rebuilt.raw_keys),
                (&cold.pooled, &rebuilt.pooled),
                (&cold.pooled_f32_t, &rebuilt.pooled_f32_t),
            ];
            for (want, got) in pairs {
                let (want, got) = (
                    want.as_ref().ok_or_else(|| Error::Config("cold".into()))?,
                    got.as_ref()
                        .ok_or_else(|| Error::Config("rebuilt".into()))?,
                );
                want.eval()?;
                got.eval()?;
                assert_eq!(want.shape(), got.shape(), "ends {cold_ends:?}");
                assert_eq!(want.strides(), got.strides(), "ends {cold_ends:?}");
                assert!(want.eq_exact(got)?, "ends {cold_ends:?}");
            }
            let start = *cold_ends.last().unwrap_or(&0);
            let want = mask_of(indexer.select(
                &qk.index((.., start..next)),
                &rope,
                &mut cold,
                start,
                next - start,
            )?)?;
            let got = mask_of(indexer.select(
                &qk.index((.., start..next)),
                &rope,
                &mut rebuilt,
                start,
                next - start,
            )?)?;
            assert!(want.eq_exact(&got)?, "ends {cold_ends:?}");
        }
        Ok(())
    }

    /// A cache trimmed into its pooled blocks pools them again on its next
    /// forward to the very blocks it had, bit for bit.
    #[test]
    fn repooling_after_a_trim_equals_the_first_pooling() -> Result<()> {
        let indexer = indexer(4)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, 40, 256], 9)?;
        let qk = qk_of(&indexer, &hidden)?;
        let mut cache = QsaCache::default();
        indexer.select(&qk, &rope, &mut cache, 0, 40)?;
        let first = cache
            .pooled
            .as_ref()
            .ok_or_else(|| Error::Config("pooled".into()))?
            .index((.., ..10));
        first.eval()?;
        // The KV trimmed to 30 rows: the next forward rewrites rows 30..40.
        indexer.select(&qk.index((.., 30..)), &rope, &mut cache, 30, 10)?;
        assert_eq!(cache.pooled_len, 10);
        let again = cache
            .pooled
            .as_ref()
            .ok_or_else(|| Error::Config("pooled".into()))?
            .index((.., ..10));
        assert!(again.eq_exact(&first)?);
        Ok(())
    }

    /// Under row-stable mode each row of a several-row forward gets the mask
    /// a one-token step at its position gets, bit for bit, and leaves the
    /// cache as the steps do: once with rows crossing from dense into sparse,
    /// once with eight rows (a block-drafter verify) crossing the pooled
    /// buffers' first growth (block 257).
    #[test]
    fn row_stable_rows_equal_the_masks_of_stepped_decodes() -> Result<()> {
        row_stable_rows_equal_stepped_decodes(18, 6)?;
        row_stable_rows_equal_stepped_decodes(1020, 8)
    }

    fn row_stable_rows_equal_stepped_decodes(history: i32, rows: i32) -> Result<()> {
        let indexer = indexer(5)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, history + rows, 256], 13)?;
        let qk = qk_of(&indexer, &hidden)?;
        let mut verify = QsaCache::default();
        let mut stepped = QsaCache::default();
        indexer.select(&qk.index((.., ..history)), &rope, &mut verify, 0, history)?;
        indexer.select(&qk.index((.., ..history)), &rope, &mut stepped, 0, history)?;
        let Selection::Rows(masks) = ({
            let _row_stable = RowStable::enter();
            indexer.select(
                &qk.index((.., history..)),
                &rope,
                &mut verify,
                history,
                rows,
            )?
        }) else {
            return Err(Error::Config("expected one mask per row".into()));
        };
        assert_eq!(masks.len(), usize::try_from(rows).unwrap_or(0));
        for (row, mask) in (0..rows).zip(&masks) {
            let position = history + row;
            let step = indexer.select(
                &qk.index((.., position..position + 1)),
                &rope,
                &mut stepped,
                position,
                1,
            )?;
            match (step, mask) {
                (Selection::Dense, None) => assert!((position + 1) / 4 <= 5),
                (Selection::Mask(step), Some(mask)) => {
                    assert!(mask.eq_exact(&step)?, "row {row}");
                }
                _ => return Err(Error::Config(format!("row {row}: dense on one side only"))),
            }
        }
        assert_eq!(verify.pooled_len, stepped.pooled_len);
        for (ours, theirs) in [
            (&verify.raw_keys, &stepped.raw_keys),
            (&verify.pooled, &stepped.pooled),
            (&verify.pooled_f32_t, &stepped.pooled_f32_t),
        ] {
            let (ours, theirs) = (
                ours.as_ref()
                    .ok_or_else(|| Error::Config("no buffer".into()))?,
                theirs
                    .as_ref()
                    .ok_or_else(|| Error::Config("no buffer".into()))?,
            );
            ours.eval()?;
            theirs.eval()?;
            assert!(ours.eq_exact(theirs)?, "{history}+{rows}: buffer values");
            assert_eq!(
                ours.strides(),
                theirs.strides(),
                "{history}+{rows}: buffer layout"
            );
        }
        Ok(())
    }

    /// The rows of a row-stable verify that select in one call get the masks,
    /// and leave the buffers, of rows that select one by one: at two to eight
    /// rows, over contexts of every size class a decode meets, across the
    /// buffers' growths, and where most scores tie at zero and only their
    /// order decides.
    #[test]
    fn rows_that_select_at_once_get_their_own_selections() -> Result<()> {
        for (block_topk, history, rows) in [
            (5, 1, 8),
            (5, 30, 2),
            (5, 1018, 8),
            (512, 2052, 4),
            (512, 3001, 5),
            (512, 4090, 8),
            (512, 8190, 3),
            (512, 12_287, 4),
            (512, 33_000, 4),
        ] {
            for ties in [false, true] {
                rows_select_at_once(block_topk, history, rows, ties)?;
            }
        }
        Ok(())
    }

    fn rows_select_at_once(block_topk: i32, history: i32, rows: i32, ties: bool) -> Result<()> {
        let case = format!("top {block_topk}, {history}+{rows}, ties {ties}");
        let indexer = indexer(block_topk)?;
        let rope = rope()?;
        let mut hidden = bf16_normal(&[1, history + rows, 256], 17)?;
        if ties {
            // Rows of zeros pool into blocks of zeros, whose scores are zero.
            let kept = arange::<_, i32>(0, history + rows, 1)?
                .floor_divide(Array::from_int(4))?
                .remainder(Array::from_int(16))?
                .eq(Array::from_int(15))?
                .reshape(&[1, -1, 1])?
                .as_dtype(Dtype::Bfloat16)?;
            hidden = hidden.multiply(&kept)?;
            // The verify's own rows ask real questions.
            let asked = bf16_normal(&[1, rows, 256], 18)?;
            hidden = concatenate(&[&hidden.index((.., ..history)), &asked], 1)?;
        }
        let qk = qk_of(&indexer, &hidden)?;
        let (cos, sin) = rope.cos_sin(history, rows)?;
        let (q, k) = indexer.prepare(&qk.index((.., history..)), &cos, &sin)?;
        let sel = Sel {
            vision: None,
            want: Want::Masks,
            replay: None,
        };
        let mut caches = [QsaCache::default(), QsaCache::default()];
        for cache in &mut caches {
            indexer.select(&qk.index((.., ..history)), &rope, cache, 0, history)?;
            for array in cache.arrays() {
                array.eval()?;
            }
        }
        let [apart, joined] = &mut caches;
        let _row_stable = RowStable::enter();
        assert!(
            indexer.rows_may_join(history, rows, Want::Masks) || (history, block_topk) == (1, 5),
            "{case}"
        );
        let each = indexer.select_rows(&q, &k, &rope, apart, history, sel)?;
        let once = indexer.select_together(&q, &k, &rope, joined, history, sel)?;
        assert!(each.same_rows(&once, history)?, "{case}: masks");
        assert!(joined.same_blocks(apart)?, "{case}: blocks");
        for (ours, theirs) in joined.arrays().zip(apart.arrays()) {
            ours.eval()?;
            theirs.eval()?;
            assert!(ours.eq_exact(theirs)?, "{case}: buffer values");
            assert_eq!(ours.strides(), theirs.strides(), "{case}: buffer layout");
        }
        Ok(())
    }

    /// A dense context's raw-key path leaves the same key and pooled caches
    /// as the prepared path and returns the same dense selection.
    #[test]
    fn dense_raw_selection_matches_the_prepared_path() -> Result<()> {
        let lane = indexer(5)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, 10, 256], 33)?;
        let qk = qk_of(&lane, &hidden)?;
        let (q, k) = lane.queries_and_keys(&qk, &rope, 0, 10, None)?;
        let sel = Sel {
            vision: None,
            want: Want::Masks,
            replay: None,
        };
        let mut prepared = QsaCache::default();
        let a = lane.select_prepared(&q, &k, &rope, &mut prepared, 0, sel)?;
        let raw_k = lane.raw_key(&qk)?;
        let mut raw = QsaCache::default();
        let b = lane.select_raw(&raw_k, &rope, &mut raw, 0, 10, None, None)?;
        assert!(matches!(a, Selection::Dense) && matches!(b, Selection::Dense));
        assert_eq!(prepared.pooled_len, raw.pooled_len);
        let arrays = [
            prepared.raw_keys.as_ref(),
            raw.raw_keys.as_ref(),
            prepared.pooled.as_ref(),
            raw.pooled.as_ref(),
        ];
        if let [Some(pa), Some(ra), Some(pp), Some(rp)] = arrays {
            pa.eval()?;
            ra.eval()?;
            pp.eval()?;
            rp.eval()?;
            assert!(pa.eq_exact(ra)? && pp.eq_exact(rp)?);
        } else {
            return Err(Error::Config("the dense cache lost its keys".into()));
        }
        Ok(())
    }

    /// What tells a shared selection from the rows' own: a key more, a key
    /// less, or a row that stays dense.
    #[test]
    fn a_changed_mask_is_not_the_same_selection() -> Result<()> {
        let mask = |keys: &[bool]| -> Result<Array> {
            let width = i32::try_from(keys.len()).map_err(|_| Error::Config("width".into()))?;
            Ok(Array::from_slice(keys, &[1, 1, 1, width]))
        };
        let each = Selection::Rows(vec![
            Some(mask(&[true, false, true])?),
            Some(mask(&[true, false, false, true])?),
        ]);
        let joined = |keys: [bool; 8]| Selection::Mask(Array::from_slice(&keys, &[1, 1, 2, 4]));
        let same = [true, false, true, false, true, false, false, true];
        assert!(each.same_rows(&joined(same), 2)?);
        for changed in 0..same.len() {
            let mut keys = same;
            keys[changed] = !keys[changed];
            assert!(!each.same_rows(&joined(keys), 2)?, "key {changed}");
        }
        assert!(!each.same_rows(&Selection::Dense, 2)?);
        let crossing = Selection::Rows(vec![None, Some(mask(&[true, false, false, true])?)]);
        assert!(!crossing.same_rows(&joined(same), 2)?);
        Ok(())
    }

    /// An indexer with S-Mode's rot8 lane on from `min_blocks` blocks.
    fn rot8_indexer(block_topk: i32, min_blocks: i32) -> Result<QsaIndexer> {
        let mut indexer = indexer(block_topk)?;
        indexer.rot8 = Some(rot8::Settings {
            int8_dot: true,
            min_blocks,
        });
        Ok(indexer)
    }

    /// The blocks a mask row selects (complete blocks below the row's open
    /// tail whose first key it sees), ascending.
    fn chosen_blocks(mask: &[bool], visible: usize) -> Vec<usize> {
        (0..visible).filter(|&b| mask[b * 4]).collect()
    }

    /// Each row's `k` best visible blocks by `scores` (`[rows, blocks]`),
    /// ascending.
    fn host_top(scores: &[f32], blocks: usize, row: usize, visible: usize, k: usize) -> Vec<usize> {
        let row_scores = &scores[row * blocks..row * blocks + visible];
        let mut order: Vec<usize> = (0..visible).collect();
        order.sort_by(|&a, &b| row_scores[b].total_cmp(&row_scores[a]));
        order.truncate(k);
        order.sort_unstable();
        order
    }

    /// With the rot8 lane on, a decode and a several-row forward past its
    /// floor build their masks from the mirror's scores (each row's `k` best
    /// visible blocks by the lane's own scores, its open tail, causal), the
    /// mirror following the pooled blocks through a trim; below the floor,
    /// and with the lane off, the masks are the oracle's.
    #[test]
    fn rot8_masks_take_the_mirrors_scores() -> Result<()> {
        let (topk, history) = (5, 120);
        let lane = rot8_indexer(topk, 8)?;
        let oracle = indexer(topk)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, history + 9, 256], 23)?;
        let qk = qk_of(&lane, &hidden)?;
        let mut cache = QsaCache::default();
        let mut stock = QsaCache::default();
        let before = rot8::counts().scorings;
        lane.select(&qk.index((.., ..history)), &rope, &mut cache, 0, history)?;
        oracle.select(&qk.index((.., ..history)), &rope, &mut stock, 0, history)?;
        assert_eq!(cache.rot8.len(), history / 4);

        for (start, rows) in [(history, 1), (history + 1, 8), (history + 3, 1)] {
            // The last forward follows a trim of the eight-row one to three.
            let chunk = qk.index((.., start..start + rows));
            let mask = mask_of(lane.select(&chunk, &rope, &mut cache, start, rows)?)?;
            let total = start + rows;
            assert_eq!(cache.rot8.len(), total / 4, "mirror at {start}+{rows}");
            let (q, _) = lane.queries_and_keys(&chunk, &rope, start, rows, None)?;
            let scores = cache.rot8.score(
                &q,
                start,
                4,
                lane.rot8.ok_or_else(|| Error::Config("on".into()))?,
            )?;
            let host = host_f32(&scores)?;
            let got = host_bools(&mask)?;
            let total_u = usize::try_from(total).unwrap_or(0);
            let blocks = total_u / 4;
            for row in 0..usize::try_from(rows).unwrap_or(0) {
                let position = usize::try_from(start).unwrap_or(0) + row;
                let visible = (position + 1) / 4;
                let row_mask = &got[row * total_u..(row + 1) * total_u];
                let chosen = chosen_blocks(row_mask, visible);
                assert_eq!(
                    chosen,
                    host_top(&host, blocks, row, visible, 5),
                    "{start}+{rows}, row {row}"
                );
                for (key, &seen) in row_mask.iter().enumerate() {
                    let expected =
                        key <= position && (key >= visible * 4 || chosen.contains(&(key / 4)));
                    assert_eq!(seen, expected, "{start}+{rows}, row {row}, key {key}");
                }
            }
        }
        // The mirror after the trim equals one built over the same blocks.
        let pooled = cache
            .pooled
            .as_ref()
            .ok_or_else(|| Error::Config("pooled".into()))?;
        let mut fresh = rot8::Mirror::new();
        fresh.sync(pooled, cache.pooled_len)?;
        let ((codes, scales), (fresh_codes, fresh_scales)) = (cache.rot8.valid()?, fresh.valid()?);
        assert!(codes.eq_exact(&fresh_codes)?);
        assert!(scales.eq_exact(&fresh_scales)?);
        assert!(rot8::counts().scorings >= before + 4);

        // Below the floor the lane keeps the oracle's mask.
        let high = rot8_indexer(topk, 1_000)?;
        let mut capped = QsaCache::default();
        high.select(&qk.index((.., ..history)), &rope, &mut capped, 0, history)?;
        let chunk = qk.index((.., history..history + 1));
        let ours = mask_of(high.select(&chunk, &rope, &mut capped, history, 1)?)?;
        let theirs = mask_of(oracle.select(&chunk, &rope, &mut stock, history, 1)?)?;
        assert!(ours.eq_exact(&theirs)?);
        assert!(capped.rot8.is_empty());
        Ok(())
    }

    /// A cache restored from a snapshot's buffers has no mirror; its next
    /// mask rebuilds one over the pooled blocks and equals the mask of the
    /// cache that kept its mirror.
    #[test]
    fn a_restored_cache_rebuilds_its_rot8_mirror() -> Result<()> {
        let lane = rot8_indexer(5, 8)?;
        let rope = rope()?;
        let hidden = bf16_normal(&[1, 101, 256], 29)?;
        let qk = qk_of(&lane, &hidden)?;
        let mut kept = QsaCache::default();
        lane.select(&qk.index((.., ..100)), &rope, &mut kept, 0, 100)?;
        let (raw, pooled, len) = kept.buffers();
        let mut restored = QsaCache::from_buffers(raw.cloned(), pooled.cloned(), len);
        assert!(restored.rot8.is_empty());
        let chunk = qk.index((.., 100..101));
        let ours = mask_of(lane.select(&chunk, &rope, &mut restored, 100, 1)?)?;
        let theirs = mask_of(lane.select(&chunk, &rope, &mut kept, 100, 1)?)?;
        assert_eq!(restored.rot8.len(), 25);
        assert!(ours.eq_exact(&theirs)?);
        Ok(())
    }

    /// Under row-stable mode with the rot8 lane on, each row's mask is the
    /// mask its one-token step gets.
    #[test]
    fn rot8_row_stable_rows_equal_stepped_decodes() -> Result<()> {
        let lane = rot8_indexer(5, 8)?;
        let rope = rope()?;
        let (history, rows) = (60, 8);
        let hidden = bf16_normal(&[1, history + rows, 256], 37)?;
        let qk = qk_of(&lane, &hidden)?;
        let mut verify = QsaCache::default();
        let mut stepped = QsaCache::default();
        lane.select(&qk.index((.., ..history)), &rope, &mut verify, 0, history)?;
        lane.select(&qk.index((.., ..history)), &rope, &mut stepped, 0, history)?;
        let Selection::Rows(masks) = ({
            let _row_stable = RowStable::enter();
            lane.select(
                &qk.index((.., history..)),
                &rope,
                &mut verify,
                history,
                rows,
            )?
        }) else {
            return Err(Error::Config("expected one mask per row".into()));
        };
        for (row, mask) in (0..rows).zip(&masks) {
            let position = history + row;
            let step = mask_of(lane.select(
                &qk.index((.., position..position + 1)),
                &rope,
                &mut stepped,
                position,
                1,
            )?)?;
            let mask = mask.as_ref().ok_or_else(|| Error::Config("dense".into()))?;
            assert!(mask.eq_exact(&step)?, "row {row}");
        }
        assert_eq!(verify.rot8.len(), stepped.rot8.len());
        Ok(())
    }

    /// Per-layer timing of the rot8 lane against the eager scorer at the
    /// indexer's real geometry (4 heads of 128, 512 blocks, ratio 4): a run
    /// of one-token decodes and of 4- and 8-row verifies over a 4K, 8K and
    /// 22.5K context, evaluated once a run; medians of seven
    /// interleaved repetitions, in milliseconds a forward. Run with
    /// `cargo test --release -p mtplx-qwen4 rot8_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing harness, not a check"]
    fn rot8_timing() -> Result<()> {
        use std::time::Instant;
        let rope = rope()?;
        let oracle = indexer(512)?;
        let lane = rot8_indexer(512, 512)?;
        for context in [4_096, 8_192, 22_528] {
            let steps = 32;
            let hidden = bf16_normal(&[1, context + steps, 256], 41)?;
            let qk = qk_of(&oracle, &hidden)?;
            qk.eval()?;
            let mut caches = [QsaCache::default(), QsaCache::default()];
            for (arm, cache) in [&oracle, &lane].into_iter().zip(&mut caches) {
                let mut start = 0;
                while start < context {
                    let rows = 2048.min(context - start);
                    let sel = arm.select(
                        &qk.index((.., start..start + rows)),
                        &rope,
                        cache,
                        start,
                        rows,
                    )?;
                    if let Selection::Mask(mask) = sel {
                        mask.eval()?;
                    }
                    for array in cache.arrays() {
                        array.eval()?;
                    }
                    start += rows;
                }
            }
            for rows in [1, 4, 8] {
                let mut medians = Vec::new();
                for (name, arm, cache) in [("oracle", &oracle, 0_usize), ("rot8", &lane, 1_usize)] {
                    medians.push((name, arm, cache, Vec::new()));
                }
                for _ in 0..7 {
                    for (_, arm, cache, times) in &mut medians {
                        let cache = &mut caches[*cache];
                        let began = Instant::now();
                        let mut start = context;
                        let mut masks = Vec::new();
                        while start + rows <= context + steps {
                            let sel = arm.select(
                                &qk.index((.., start..start + rows)),
                                &rope,
                                cache,
                                start,
                                rows,
                            )?;
                            if let Selection::Mask(mask) = sel {
                                masks.push(mask);
                            }
                            start += rows;
                        }
                        // One evaluation for the run, as a decode graph has.
                        let mut outputs: Vec<&Array> = masks.iter().collect();
                        outputs.extend(cache.arrays());
                        mtplx_mlx::mlx_rs::transforms::eval(outputs)?;
                        let forwards = steps / rows;
                        times.push(began.elapsed().as_secs_f64() * 1e3 / f64::from(forwards));
                    }
                }
                for (name, _, _, times) in &mut medians {
                    times.sort_by(f64::total_cmp);
                    println!(
                        "context {context} rows {rows} {name}: median {:.3} ms (min {:.3}, max {:.3})",
                        times[3], times[0], times[6]
                    );
                }
            }
        }
        Ok(())
    }

    #[derive(Deserialize)]
    struct V3Fixture {
        cases: Vec<V3Case>,
    }

    #[derive(Deserialize)]
    struct V3Case {
        name: String,
        start: i32,
        rows: i32,
        blocks: i32,
        topk: i32,
        ratio: i32,
        row: i32,
        block_ids: Vec<i32>,
        block_valid: Vec<bool>,
        valid_blocks: usize,
        token_count: usize,
        token_sha256: String,
        dense_mask_sha256: String,
        dense_mask_true_count: usize,
        oracle_exact_set: bool,
        oracle_min_jaccard: f64,
    }

    #[test]
    fn v3_switch_and_token_order_match_python_defaults() {
        // Python's `_v3_flag_enabled(..., "1")`: unset/empty/non-falsy on.
        assert!(v3_qsa_index_from(None));
        assert!(v3_qsa_index_from(Some("")));
        assert!(v3_qsa_index_from(Some("1")));
        assert!(v3_qsa_index_from(Some("AUTO")));
        for off in ["0", "false", "no", "off", " OFF "] {
            assert!(!v3_qsa_index_from(Some(off)), "{off}");
        }
        // INT8 token lists are always ascending; rows-gather is ascending
        // under the V3 selector and keeps argpartition order with V3 off.
        assert!(ascending_token_order(Want::Tokens, false));
        assert!(ascending_token_order(Want::Tokens, true));
        assert!(ascending_token_order(Want::TokensUnsorted, true));
        assert!(!ascending_token_order(Want::TokensUnsorted, false));
    }

    /// The V3 selector's block sets equal the FP32 oracle's (its parity
    /// contract); its `row_tokens` and `dense_mask` epilogues are ascending
    /// block order. Rust's eager selection supplies the same set, and the
    /// ascending token lists / mask construction reproduce the recorded V3
    /// outputs byte for byte. Fixture: `rust/tools/parity/qsa-v3-ref.json`.
    #[test]
    fn v3_row_tokens_and_dense_mask_match_python_fixture() -> Result<()> {
        let fixture: V3Fixture =
            serde_json::from_str(include_str!("../../../tools/parity/qsa-v3-ref.json"))
                .expect("the V3 fixture parses");
        assert!(!fixture.cases.is_empty());
        for case in fixture.cases {
            assert!(
                case.oracle_exact_set && (case.oracle_min_jaccard - 1.0).abs() < 1e-12,
                "{}: V3 block set differs from the oracle",
                case.name
            );
            let total = case.start + case.rows;
            let qpos = case.start + case.row;
            // The blocks complete before this row, capped at the logical
            // blocks: `nb_q` in the eager chain and `valid_blocks` in the V3
            // epilogues.
            let nb_q = ((qpos + 1) / case.ratio).min(case.blocks);
            let expected_valid =
                usize::try_from(nb_q.min(case.blocks).min(case.topk)).expect("blocks");
            assert_eq!(case.valid_blocks, expected_valid, "{}", case.name);
            assert_eq!(case.block_ids.len(), case.topk as usize, "{}", case.name);
            assert_eq!(case.block_valid.len(), case.topk as usize, "{}", case.name);
            // V3 outputs valid block ids ascending first, then invalid slots
            // holding block 0 / valid false.
            let mut last = -1_i32;
            let mut saw_invalid = false;
            for (&id, &ok) in case.block_ids.iter().zip(&case.block_valid) {
                if ok {
                    assert!(!saw_invalid, "{}: valid after invalid", case.name);
                    assert!(id > last, "{}: valid ids not ascending", case.name);
                    last = id;
                } else {
                    saw_invalid = true;
                    assert_eq!(id, 0, "{}: invalid slot id", case.name);
                }
            }
            // Rust's ascending token list from the V3 selection: valid block
            // ids first, then filler invalid ids >= nb_q (as eager_top hands
            // them), so the ascending rule puts every valid block first.
            let valid_count = case.valid_blocks;
            let mut top_ids = case.block_ids[..valid_count].to_vec();
            let mut filler = i32::try_from(valid_count).expect("valid count");
            while top_ids.len() < case.topk as usize {
                top_ids.push(filler);
                filler += 1;
            }
            assert!(
                filler <= case.blocks,
                "{}: cannot fill invalid top slots",
                case.name
            );
            let top = Array::from_slice(&top_ids, &[1, case.topk]);
            let valid_mask: Vec<bool> = (0..case.blocks).map(|b| b < nb_q).collect();
            let valid = Array::from_slice(&valid_mask, &[1, case.blocks]);
            let qpos_arr = Array::from_slice(&[qpos], &[1, 1]);
            let nb_q_arr = Array::from_slice(&[nb_q], &[1, 1]);
            let lists = crate::kv_int8::token_lists(
                &top,
                &valid,
                &qpos_arr,
                &nb_q_arr,
                case.ratio,
                true,
            )?;
            let idx = lists.idx.as_dtype(Dtype::Int32)?;
            let ok = lists.ok.as_dtype(Dtype::Int32)?;
            assert_eq!(idx.shape(), [1, case.token_count as i32], "{}", case.name);
            let idx_host = idx.as_slice::<i32>();
            let ok_host = ok.as_slice::<i32>();
            let mut hasher = Sha256::new();
            for token in idx_host {
                hasher.update(token.to_le_bytes());
            }
            for flag in ok_host {
                hasher.update(flag.to_le_bytes());
            }
            assert_eq!(
                format!("{:x}", hasher.finalize()),
                case.token_sha256,
                "{}: row_tokens",
                case.name
            );
            // V3's dense-mask epilogue: open tail (the `nb_q` complete blocks
            // up to this row, times ratio, through the causal edge), then
            // each selected block's tokens.
            let mut mask = vec![0_u8; usize::try_from(total).expect("total")];
            let tail_start = nb_q * case.ratio;
            for (t, value) in mask.iter_mut().enumerate() {
                let t = i32::try_from(t).expect("position");
                if t >= tail_start && t <= qpos {
                    *value = 1;
                }
            }
            for (id, ok) in case.block_ids.iter().zip(&case.block_valid) {
                if !*ok {
                    continue;
                }
                for within in 0..case.ratio {
                    let token = id * case.ratio + within;
                    if token < total && token <= qpos {
                        mask[usize::try_from(token).expect("token")] = 1;
                    }
                }
            }
            let true_count = mask.iter().filter(|&&value| value != 0).count();
            assert_eq!(true_count, case.dense_mask_true_count, "{}", case.name);
            let mut hasher = Sha256::new();
            hasher.update(&mask);
            assert_eq!(
                format!("{:x}", hasher.finalize()),
                case.dense_mask_sha256,
                "{}: dense_mask",
                case.name
            );
        }
        Ok(())
    }
}
