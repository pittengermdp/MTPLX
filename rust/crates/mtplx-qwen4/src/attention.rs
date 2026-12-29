//! Full attention layer: `qwen4_exp.Attention` on its stock path.
//!
//! The layer's QSA indexer ([`crate::qsa`]) selects key blocks once a context
//! passes its budget (`T // 4 > 512`); below that the layer attends densely.
//! The pack gives one to each trunk full-attention layer and to the MTP head's
//! layer, as Python builds one in every `Attention`.
//!
//! With S-Mode's INT8 KV lane on ([`crate::kv_int8`], `MTPLX_QSA_KV_INT8`), a
//! layer with an indexer attends its decode and verify rows over an INT8 copy
//! of its cache, kept beside the bfloat16 one ([`KvCache::int8`]).

use std::cell::RefCell;
use std::rc::Rc;

use mtplx_mlx::mlx_rs::fast::{
    ScaledDotProductAttentionMask, rms_norm, scaled_dot_product_attention,
};
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, TryIndexUpdateOp, UpdateMode, take_axis};
use mtplx_mlx::mlx_rs::ops::{
    arange, broadcast_to, concatenate, le, sigmoid, split_equal, zeros_dtype,
};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{QuantizedLinear, RowStable, narrow, scalar_of};

use crate::causal::Causal;
use crate::gdn::inv_sqrt;
use crate::glue::{self, Projections};
use crate::qsa::{QsaCache, QsaIndexer, Sel, Selection, Tier, Want};
use crate::replay::{LaunchReplay, LayerReplay};
use crate::vision::{VisionPrompt, mrope_axes};
use crate::weights::Weights;
use crate::{Error, Result, prefill_w4a8};
use crate::{gqa_verify, kv_int8};

/// What an attention's first step reads of the position: the stock rotation
/// tables, or a fixed verify's dynamic position array with the indexer left
/// out.
pub(crate) struct Entering<'a> {
    pub(crate) tables: Option<&'a (Array, Array)>,
    pub(crate) start: i32,
    pub(crate) text: bool,
    pub(crate) position: Option<&'a Array>,
    pub(crate) skip_qsa: bool,
}

/// Rows a KV buffer grows by: mlx-lm's `KVCache.step`.
pub const KV_STEP: i32 = 256;

/// Keys and values seen so far, as mlx-lm's `KVCache` keeps them (Python's
/// `QSAKVCache` extends it): `[B, kv_heads, capacity, head_dim]` buffers that
/// grow by [`KV_STEP`] rows, written with a slice update, so a token writes its
/// own rows instead of copying the whole history.
#[derive(Default)]
pub struct KvCache {
    /// Key buffer; the rows from `offset` on are unused (zeros, or rows that
    /// [`KvCache::trim`] gave back, which the next write replaces).
    pub keys: Option<Array>,
    /// Value buffer, laid out like `keys`.
    pub values: Option<Array>,
    /// Tokens cached.
    pub offset: i32,
    /// The layer's QSA indexer state (empty for a layer without one), its
    /// rows in step with `offset`.
    pub qsa: QsaCache,
    /// The INT8 copy of the first rows of `keys` and `values` that the INT8
    /// KV lane attends over ([`kv_int8`]): empty until the lane serves the
    /// layer, then synced from the buffers before each forward it serves, and
    /// cut back by [`KvCache::trim`]. A cache built over restored buffers
    /// starts it empty, and the next served forward rebuilds it.
    pub int8: kv_int8::Mirror,
    /// The image request's positions, when its rows rotate at them (see
    /// [`crate::Cache::set_vision`]); `None` for text.
    pub vision: Option<Rc<VisionPrompt>>,
    /// A fixed-capacity verify's live position, as an array input. When set,
    /// writes land at this position through a scatter and the buffers never
    /// grow, so a recorded verify keeps one graph across rounds. The QSA
    /// indexer is not read or written on such a cache ([`KvCache::skip_qsa`]).
    pub(crate) fixed: Option<Array>,
    /// Whether the QSA indexer's cache is left untouched: a dense request
    /// that cannot pass the indexer's budget before it ends.
    pub(crate) skip_qsa: bool,
}

impl KvCache {
    /// `KVCache.update_and_fetch(keys, values)`: write `keys` and `values`
    /// (`[B, kv_heads, rows, head_dim]`) after the cached rows, growing the
    /// buffers as mlx-lm does, and return the first `offset` rows of each.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub fn update_and_fetch(&mut self, keys: &Array, values: &Array) -> Result<(Array, Array)> {
        let prev = self.offset;
        let rows = keys.shape()[2];
        let end = prev + rows;
        let capacity = self.keys.as_ref().map_or(0, |buffer| buffer.shape()[2]);
        if let Some(position) = self.fixed.as_ref() {
            if self.keys.is_none() || self.values.is_none() {
                return Err(Error::Config("a fixed KV cache before its buffers".into()));
            }
            if end > capacity || rows <= 0 {
                return Err(Error::Config(format!(
                    "a fixed KV write of {rows} rows at {prev} past capacity {capacity}"
                )));
            }
            let [batch, heads, _, dim] = <[i32; 4]>::try_from(keys.shape())
                .map_err(|_| Error::Config("a fixed KV write's shape".into()))?;
            let offsets = arange::<_, i32>(0, rows, 1)?;
            let positions = position.add(&offsets)?;
            let indices = broadcast_to(
                positions.reshape(&[1, 1, rows, 1])?,
                &[batch, heads, rows, dim],
            )?;
            let keys = self
                .keys
                .as_ref()
                .ok_or_else(|| Error::Config("a fixed KV key buffer is missing".into()))?
                .put_along_axis(&indices, keys, 2)?;
            let values = self
                .values
                .as_ref()
                .ok_or_else(|| Error::Config("a fixed KV value buffer is missing".into()))?
                .put_along_axis(&indices, values, 2)?;
            self.keys = Some(keys.clone());
            self.values = Some(values.clone());
            self.offset = end;
            return Ok((keys, values));
        }
        if self.keys.is_none() || end > capacity {
            let grown = ((KV_STEP + rows - 1) / KV_STEP) * KV_STEP;
            let grow = |buffer: Option<Array>, new: &Array| -> Result<Array> {
                let shape = new.shape();
                let tail = zeros_dtype(&[shape[0], shape[1], grown, shape[3]], new.dtype())?;
                Ok(match buffer {
                    Some(old) if prev % KV_STEP != 0 => {
                        concatenate(&[&old.index((.., .., ..prev, ..)), &tail], 2)?
                    }
                    Some(old) => concatenate(&[&old, &tail], 2)?,
                    None => tail,
                })
            };
            self.keys = Some(grow(self.keys.take(), keys)?);
            self.values = Some(grow(self.values.take(), values)?);
        }
        let write = |buffer: Option<Array>, new: &Array| -> Result<Array> {
            let buffer = buffer.ok_or_else(|| Error::Config("KV buffer missing".into()))?;
            Ok(buffer.try_index_update((.., .., prev..end, ..), new, UpdateMode::Replace)?)
        };
        let key_buffer = write(self.keys.take(), keys)?;
        let value_buffer = write(self.values.take(), values)?;
        let fetched = (
            key_buffer.index((.., .., ..end, ..)),
            value_buffer.index((.., .., ..end, ..)),
        );
        self.keys = Some(key_buffer);
        self.values = Some(value_buffer);
        self.offset = end;
        Ok(fetched)
    }

    /// Grow the key and value buffers to at least `capacity`, keeping the
    /// rows already cached. A fixed verify reserves here once, before its
    /// decode, and then writes at moving positions inside the same shapes.
    ///
    /// # Errors
    ///
    /// Fails before a prefill has left buffers, or when MLX rejects a shape.
    pub(crate) fn reserve(&mut self, capacity: i32) -> Result<()> {
        let keys = self
            .keys
            .as_ref()
            .ok_or_else(|| Error::Config("reserving a KV cache before prefill".into()))?;
        let values = self
            .values
            .as_ref()
            .ok_or_else(|| Error::Config("reserving a KV cache before prefill".into()))?;
        let current = keys.shape()[2];
        if capacity <= current {
            return Ok(());
        }
        let [batch, heads, _, dim] = <[i32; 4]>::try_from(keys.shape())
            .map_err(|_| Error::Config("a KV reserve's shape".into()))?;
        let key_tail = zeros_dtype(&[batch, heads, capacity - current, dim], keys.dtype())?;
        let value_tail = zeros_dtype(&[batch, heads, capacity - current, dim], values.dtype())?;
        self.keys = Some(concatenate(&[keys, &key_tail], 2)?);
        self.values = Some(concatenate(&[values, &value_tail], 2)?);
        Ok(())
    }

    /// `position + rows`, the live key count a fixed verify's dense kernel
    /// reads.
    pub(crate) fn fixed_length(&self, rows: i32) -> Result<Option<Array>> {
        let Some(position) = &self.fixed else {
            return Ok(None);
        };
        let rows = Array::from_slice(&[rows], &[1]);
        Ok(Some(position.add(&rows)?))
    }

    /// `KVCache.trim(n)`: forget the last `n` cached tokens, at most `offset`,
    /// and return how many were forgotten. The buffers keep their size; the next
    /// write replaces the forgotten rows.
    pub fn trim(&mut self, n: i32) -> i32 {
        let n = n.clamp(0, self.offset);
        self.offset -= n;
        self.int8.truncate(self.offset);
        n
    }
}

/// Positions a `RoPE` table holds at first; it doubles from there.
const ROPE_TABLE_MIN: i32 = 4096;

/// Rotary embedding frequencies of the rotated part of a head.
pub struct Rope {
    inv_freq: Array,
    /// Under the attention glue, `cos` and `sin` (`[capacity, rotary_dim]`)
    /// of every position below the table's capacity, computed by the stock
    /// spelling and grown by doubling, so a step slices its rows instead of
    /// computing them. The model runs on one thread.
    table: Option<RefCell<Option<(Array, Array)>>>,
    /// The M-RoPE axis (0 t, 1 h, 2 w) of each frequency, when the pack
    /// rotates image rows at three-axis positions (`_mrope_axes`).
    axes: Option<Vec<usize>>,
}

impl Rope {
    /// The arrays a forward reads for its rotations: the frequencies and,
    /// when tabled, the cached cos/sin rows.
    pub(crate) fn arrays(&self) -> Vec<Array> {
        let mut arrays = vec![self.inv_freq.clone()];
        if let Some(table) = &self.table {
            if let Some((cos, sin)) = table.borrow().as_ref() {
                arrays.push(cos.clone());
                arrays.push(sin.clone());
            }
        }
        arrays
    }

    /// Rows the tabled cos/sin arrays hold, or `0` when the rotations are not
    /// tabled.
    pub(crate) fn table_capacity(&self) -> i32 {
        self.table.as_ref().map_or(0, |table| {
            table.borrow().as_ref().map_or(0, |(cos, _)| cos.shape()[0])
        })
    }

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
        Ok(Self {
            inv_freq,
            table: None,
            axes: None,
        })
    }

    /// This embedding with the M-RoPE axes of `section` (`mrope_section`)
    /// when [`crate::config::rotates_image_rows`]; image rows then rotate by
    /// them, otherwise as text.
    #[must_use]
    pub fn with_mrope(mut self, section: &[i32], interleaved: bool) -> Self {
        let pairs = self.inv_freq.shape()[0];
        self.axes = crate::config::rotates_image_rows(section, pairs)
            .then(|| mrope_axes(section, interleaved, pairs));
        self
    }

    /// Whether image rows rotate at three-axis positions.
    #[must_use]
    pub fn has_mrope(&self) -> bool {
        self.axes.is_some()
    }

    /// The rotary frequencies, one per conjugate pair.
    #[must_use]
    pub(crate) fn inv_freq(&self) -> &Array {
        &self.inv_freq
    }

    /// `_mrope_cos_sin(positions3, inv_freq, axes)`: frequency `f` of row `s`
    /// rotates by `float32(positions[s][axes[f]]) * inv_freq[f]`.
    fn mrope_cos_sin(&self, axes: &[usize], positions: &[[i32; 3]]) -> Result<(Array, Array)> {
        let rows = i32::try_from(positions.len())
            .map_err(|_| Error::Config(format!("{} positions", positions.len())))?;
        let pairs = i32::try_from(axes.len())
            .map_err(|_| Error::Config(format!("{} M-RoPE axes", axes.len())))?;
        let picked: Vec<i32> = positions
            .iter()
            .flat_map(|position| axes.iter().map(move |&axis| position[axis]))
            .collect();
        let angles = Array::from_slice(&picked, &[rows, pairs])
            .as_dtype(Dtype::Float32)?
            .multiply(self.inv_freq.expand_dims(0)?)?;
        let emb = concatenate(&[&angles, &angles], -1)?;
        Ok((emb.cos()?, emb.sin()?))
    }

    /// The tables of `rows` rows from sequence index `start` of a sequence
    /// whose rows rotate at `vision`'s positions (`_vision_chunk_cos_sin`):
    /// the rows inside its table at their table positions, the rows past it
    /// as plain rows at `index + delta`. Without M-RoPE axes or an image,
    /// [`Rope::cos_sin`].
    pub(crate) fn chunk_cos_sin(
        &self,
        vision: Option<&VisionPrompt>,
        start: i32,
        rows: i32,
    ) -> Result<(Array, Array)> {
        let (Some(vision), Some(axes)) = (vision, &self.axes) else {
            return self.cos_sin(start, rows);
        };
        let inside = ((start + rows).min(vision.table_len()) - start).clamp(0, rows);
        if inside == 0 {
            return self.cos_sin(start + vision.delta(), rows);
        }
        let positions: Vec<[i32; 3]> = (start..start + inside)
            .map(|index| vision.position3(index))
            .collect();
        let (cos_in, sin_in) = self.mrope_cos_sin(axes, &positions)?;
        if inside == rows {
            return Ok((cos_in, sin_in));
        }
        let (cos_past, sin_past) = self.cos_sin(start + inside + vision.delta(), rows - inside)?;
        Ok((
            concatenate(&[&cos_in, &cos_past], 0)?,
            concatenate(&[&sin_in, &sin_past], 0)?,
        ))
    }

    /// The tables of rows at the `(t, h, w)` `positions`, one row each
    /// (`_mrope_cos_sin`); `None` without M-RoPE axes.
    pub(crate) fn mrope_table(&self, positions: &[[i32; 3]]) -> Result<Option<(Array, Array)>> {
        self.axes
            .as_deref()
            .map(|axes| self.mrope_cos_sin(axes, positions))
            .transpose()
    }

    /// This embedding with its rows read from a table (`tabled`) or computed
    /// per call. A table row is the stock computation of its position, so
    /// both give the same bits.
    #[must_use]
    pub fn tabled(mut self, tabled: bool) -> Self {
        self.table = tabled.then(|| RefCell::new(None));
        self
    }

    /// `_rope_cos_sin(positions, inv_freq, 1.0)` for `start..start + rows`:
    /// `[rows, rotary_dim]` each.
    pub(crate) fn cos_sin(&self, start: i32, rows: i32) -> Result<(Array, Array)> {
        match self.table_to(start + rows)? {
            Some((cos, sin)) => Ok((
                cos.index(start..start + rows),
                sin.index(start..start + rows),
            )),
            None => self.cos_sin_of(&arange::<_, i32>(start, start + rows, 1)?),
        }
    }

    /// [`Rope::cos_sin`] at each of `positions`, one row each: the same
    /// elementwise ops on the same values, so row `i` equals
    /// `cos_sin(positions[i], 1)` bit for bit.
    fn cos_sin_at(&self, positions: &[i32]) -> Result<(Array, Array)> {
        let count = i32::try_from(positions.len())
            .map_err(|_| Error::Config(format!("{} positions", positions.len())))?;
        let at = Array::from_slice(positions, &[count]);
        let stop = positions.iter().max().map_or(0, |&last| last + 1);
        match self.table_to(stop)? {
            Some((cos, sin)) => Ok((take_axis(&cos, &at, 0)?, take_axis(&sin, &at, 0)?)),
            None => self.cos_sin_of(&at),
        }
    }

    /// [`Rope::cos_sin`] at `step` times each of `first..last`, one row
    /// each.
    pub(crate) fn cos_sin_every(&self, first: i32, last: i32, step: i32) -> Result<(Array, Array)> {
        if last - first == 1 {
            return self.cos_sin(first * step, 1);
        }
        self.cos_sin_at(&(first..last).map(|at| at * step).collect::<Vec<_>>())
    }

    /// The table, grown to hold the positions below `stop`; `None` without
    /// one.
    fn table_to(&self, stop: i32) -> Result<Option<(Array, Array)>> {
        let Some(table) = &self.table else {
            return Ok(None);
        };
        let mut table = table.borrow_mut();
        let capacity = table.as_ref().map_or(0, |(cos, _)| cos.shape()[0]);
        if stop > capacity {
            let wanted = u32::try_from(stop.max(ROPE_TABLE_MIN))
                .map_err(|_| Error::Config(format!("RoPE position {stop}")))?
                .next_power_of_two();
            let capacity = i32::try_from(wanted)
                .map_err(|_| Error::Config(format!("RoPE position {stop}")))?;
            let (cos, sin) = self.cos_sin_of(&arange::<_, i32>(0, capacity, 1)?)?;
            eval([&cos, &sin])?;
            *table = Some((cos, sin));
        }
        Ok(table.clone())
    }

    pub(crate) fn cos_sin_of(&self, positions: &Array) -> Result<(Array, Array)> {
        let angles = positions
            .as_dtype(Dtype::Float32)?
            .expand_dims(-1)?
            .multiply(self.inv_freq.expand_dims(0)?)?;
        let emb = concatenate(&[&angles, &angles], -1)?;
        Ok((emb.cos()?, emb.sin()?))
    }
}

/// `_apply_partial_rope(x, cos, sin)` for `x` of `[B, S, heads, head_dim]`,
/// with `cos` and `sin` shaped to broadcast over it (`[S, 1, rot]` for one
/// sequence, `[B, 1, 1, rot]` for one row of each lane).
pub(crate) fn apply_partial_rope(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    let rot = cos.shape()[cos.ndim() - 1];
    let half = rot / 2;
    let x_rope = x.index((.., .., .., ..rot));
    let x_pass = x.index((.., .., .., rot..));
    let x1 = x_rope.index((.., .., .., ..half));
    let x2 = x_rope.index((.., .., .., half..));
    let rotated = concatenate(&[&x2.negative()?, &x1], -1)?;
    let turned = x_rope
        .as_dtype(Dtype::Float32)?
        .multiply(cos)?
        .add(rotated.as_dtype(Dtype::Float32)?.multiply(sin)?)?
        .as_dtype(x.dtype())?;
    Ok(concatenate(&[&turned, &x_pass], -1)?)
}

/// One full attention block.
pub struct Attention {
    /// `q_proj`, `k_proj` and `v_proj`, joined under the attention glue.
    qkv: Projections<QuantizedLinear>,
    /// Whether the rotation runs compiled and the output gate applies before
    /// the heads merge.
    glue: bool,
    o_proj: QuantizedLinear,
    q_norm: Array,
    k_norm: Array,
    eps: f64,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    /// The QSA indexer, for a layer whose weights carry one.
    indexer: Option<QsaIndexer>,
    /// The indexer's projection is the last part of `qkv`, under the glue.
    index_in_qkv: bool,
    /// S-Mode's INT8 KV lane ([`kv_int8`]), when it is on and the layer has
    /// an indexer and heads its kernels serve.
    kv8: Option<kv_int8::Settings>,
}

/// Whether the indexer's projection joins the attention qkv, for A/B
/// measurement. On unless it says off.
const INDEX_JOIN_SWITCH: &str = "MTPLX_RS_INDEX_JOIN";

impl Attention {
    /// Take the weights of the attention block at `module`
    /// (`model.layers.N.self_attn`), with its QSA indexer when the pack has
    /// one there, laid out for the exact glue when `glue` is set.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing.
    pub fn load(weights: &mut Weights, module: &str, glue: bool) -> Result<Self> {
        let text = weights.config().text.clone();
        let indexer_module = format!("{module}.indexer");
        let mut indexer = if weights.contains(&format!("{indexer_module}.index_qk_proj.weight")) {
            Some(QsaIndexer::load(weights, &indexer_module)?)
        } else {
            None
        };
        let qkv_parts = ["q", "k", "v"]
            .iter()
            .map(|part| weights.quantized(&format!("{module}.{part}_proj")))
            .collect::<Result<Vec<_>>>()?;
        let mut index_in_qkv = false;
        let index_join =
            crate::recurrence::switch_on(std::env::var(INDEX_JOIN_SWITCH).ok().as_deref(), true);
        let qkv = if glue
            && index_join
            && let Some(indexer) = indexer.as_mut()
        {
            let mut parts = qkv_parts.clone();
            parts.push(indexer.qk_proj().clone());
            let joined = Projections::new(parts, true)?;
            if joined.is_joined() {
                indexer.replace_qk_proj(joined.parts()[3].clone());
                index_in_qkv = true;
                joined
            } else {
                Projections::new(qkv_parts, true)?
            }
        } else {
            Projections::new(qkv_parts, glue)?
        };
        let kv8 = kv_int8::settings().filter(|_| {
            indexer.is_some()
                && kv_int8::serves(
                    text.num_attention_heads,
                    text.num_key_value_heads,
                    text.head_dim,
                )
        });
        Ok(Self {
            qkv,
            glue,
            o_proj: weights.quantized(&format!("{module}.o_proj"))?,
            q_norm: weights.take(&format!("{module}.q_norm.weight"))?,
            k_norm: weights.take(&format!("{module}.k_norm.weight"))?,
            eps: text.rms_norm_eps,
            heads: text.num_attention_heads,
            kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            indexer,
            index_in_qkv,
            kv8,
        })
    }

    /// Whether the layer selects its keys with a QSA indexer.
    #[must_use]
    pub fn has_indexer(&self) -> bool {
        self.indexer.is_some()
    }

    /// Whether the S-Mode INT8 KV lane can serve this layer, which a fixed
    /// dense replay leaves out.
    #[must_use]
    pub(crate) fn has_int8_lane(&self) -> bool {
        self.kv8.is_some()
    }

    /// Whether the layer's geometry is the fixed dense verify kernel's.
    #[must_use]
    pub(crate) fn fixed_dense_geometry(&self) -> bool {
        self.heads == 16
            && self.kv_heads == 2
            && self.head_dim == 256
            && self.q_norm.dtype() == Dtype::Bfloat16
            && self.k_norm.dtype() == Dtype::Bfloat16
    }

    /// `Attention.__call__(x, cache)` on the stock path: the indexer's
    /// selection, then attention over the keys it allows (through the INT8 KV
    /// lane where it serves the forward, [`kv_int8`]).
    ///
    /// # Errors
    ///
    /// Fails for more than one sequence in `cache` when the layer has an
    /// indexer (its state is one sequence's; several sequences go through
    /// [`Attention::forward_lanes`], a cache each), or when MLX rejects a
    /// shape.
    pub fn forward(&self, x: &Array, rope: &Rope, cache: &mut KvCache) -> Result<Array> {
        let (batch, rows) = (x.shape()[0], x.shape()[1]);
        let int8 = self.int8_lane(batch, rows, x.dtype());
        let text = cache.vision.is_none();
        let attended = if let Some(position) = cache.fixed.clone() {
            let entered = self.enter_with(
                x,
                rope,
                Entering {
                    tables: None,
                    start: cache.offset,
                    text,
                    position: Some(&position),
                    skip_qsa: cache.skip_qsa,
                },
            )?;
            self.attend_cache(&entered, rope, cache, int8, None)?
        } else {
            let tables = rope.chunk_cos_sin(cache.vision.as_deref(), cache.offset, rows)?;
            let entered = self.enter(x, &tables, rope, cache.offset, text)?;
            self.attend_cache(&entered, rope, cache, int8, None)?
        };
        self.leave(&attended)
    }

    /// A forward's first step, which reads no cache: everything the rows `x`
    /// (`[B, S, hidden]`) give on their own, rotated by their tables
    /// ([`Rope::chunk_cos_sin`]).
    ///
    /// # Errors
    ///
    /// Fails for more than one sequence when the layer has an indexer, or
    /// when MLX rejects a shape.
    pub(crate) fn enter(
        &self,
        x: &Array,
        tables: &(Array, Array),
        rope: &Rope,
        start: i32,
        text: bool,
    ) -> Result<Entered> {
        self.enter_with(
            x,
            rope,
            Entering {
                tables: Some(tables),
                start,
                text,
                position: None,
                skip_qsa: false,
            },
        )
    }

    /// [`Attention::enter`] with the rotation's position as a dynamic array,
    /// for a fixed-capacity verify, and with the indexer's inputs left out
    /// when [`KvCache::skip_qsa`] holds.
    ///
    /// # Errors
    ///
    /// As [`Attention::enter`], and when a fixed verify's fused QK norm is
    /// unavailable (its stock path needs the position's rotation tables).
    pub(crate) fn enter_with(
        &self,
        x: &Array,
        rope: &Rope,
        entering: Entering<'_>,
    ) -> Result<Entered> {
        let Entering {
            tables,
            start,
            text,
            position,
            skip_qsa,
        } = entering;
        let batch = x.shape()[0];
        let rows = x.shape()[1];
        if self.indexer.is_some() && batch != 1 {
            return Err(Error::Unsupported(format!(
                "{batch} sequences in one attention cache: the QSA indexer keeps one \
                 sequence per cache"
            )));
        }
        let (q, gate, k, v, projected_index) = self.project_parts(x)?;
        let raw_dense = !skip_qsa
            && self.indexer.as_ref().is_some_and(|indexer| {
                text && !LaunchReplay::enabled() && indexer.dense_context(start + rows)
            });
        let index = match (&self.indexer, skip_qsa) {
            (_, true) => None,
            (None, _) => None,
            (Some(indexer), _) => {
                let qk = match projected_index {
                    Some(qk) => qk,
                    None => indexer.project(x)?,
                };
                if raw_dense {
                    Some(IndexInput::Raw {
                        keys: indexer.raw_key(&qk)?,
                    })
                } else {
                    let prepared = if text && !LaunchReplay::enabled() {
                        match indexer.prepare_fused(&qk, rope, start)? {
                            Some(prepared) => prepared,
                            None => {
                                let Some(tables) = tables else {
                                    return Err(Error::Unsupported(
                                        "a QSA prepare without rotation tables".into(),
                                    ));
                                };
                                indexer.prepare(&qk, &tables.0, &tables.1)?
                            }
                        }
                    } else {
                        let Some(tables) = tables else {
                            return Err(Error::Unsupported(
                                "a QSA prepare without rotation tables".into(),
                            ));
                        };
                        indexer.prepare(&qk, &tables.0, &tables.1)?
                    };
                    Some(IndexInput::Prepared {
                        queries: prepared.0,
                        keys: prepared.1,
                    })
                }
            }
        };
        let (q, k) = if text && !LaunchReplay::enabled() {
            let rotated = if let Some(position) = position {
                crate::qk_norm::rotate_at(
                    &q,
                    &k,
                    &self.q_norm,
                    &self.k_norm,
                    rope.inv_freq(),
                    position,
                    self.eps,
                )?
            } else {
                crate::qk_norm::rotate(
                    &q,
                    &k,
                    &self.q_norm,
                    &self.k_norm,
                    rope.inv_freq(),
                    start,
                    self.eps,
                )?
            };
            match rotated {
                Some(pair) => pair,
                None => {
                    let Some(tables) = tables.filter(|_| position.is_none()) else {
                        return Err(Error::Unsupported(
                            "a fixed verify needs the fused QK norm".into(),
                        ));
                    };
                    let (q, k) = self.norm_qk(q, k)?;
                    self.rotate(&q, &k, &tables.0.expand_dims(1)?, &tables.1.expand_dims(1)?)?
                }
            }
        } else {
            let Some(tables) = tables else {
                return Err(Error::Unsupported(
                    "a fixed verify needs the fused QK norm".into(),
                ));
            };
            let (q, k) = self.norm_qk(q, k)?;
            self.rotate(&q, &k, &tables.0.expand_dims(1)?, &tables.1.expand_dims(1)?)?
        };
        Ok(Entered {
            q,
            gate,
            k,
            v: v.transpose_axes(&[0, 2, 1, 3])?,
            index,
        })
    }

    /// A forward's second step, the one its position shapes: write the keys
    /// and values, select, and attend. `replay` is the layer's recordings,
    /// when it replays.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub(crate) fn attend_cache(
        &self,
        entered: &Entered,
        rope: &Rope,
        cache: &mut KvCache,
        int8: Option<kv_int8::Settings>,
        replay: Option<&LayerReplay>,
    ) -> Result<Attended> {
        let Entered { q, gate, k, v, .. } = entered;
        let (start, rows) = (cache.offset, q.shape()[2]);
        let fixed = cache.fixed.clone();
        let selection = if cache.skip_qsa {
            Selection::Dense
        } else {
            match (&self.indexer, &entered.index) {
                (Some(indexer), Some(IndexInput::Prepared { queries, keys })) => {
                    let want = if int8.is_some() {
                        Want::Tokens
                    } else if !RowStable::active()
                        && crate::fused::FreeRows::active()
                        && start + rows >= crate::qsa_rows::MIN_CONTEXT
                        && crate::qsa_rows::shape_serves(
                            self.heads,
                            self.kv_heads,
                            rows,
                            indexer.token_width(),
                            self.head_dim,
                            q.dtype(),
                            indexer.ratio(),
                        )
                    {
                        Want::TokensUnsorted
                    } else {
                        Want::Masks
                    };
                    let sel = Sel {
                        vision: cache.vision.as_deref(),
                        want,
                        replay,
                    };
                    indexer.select_prepared(queries, keys, rope, &mut cache.qsa, start, sel)?
                }
                (Some(indexer), Some(IndexInput::Raw { keys })) => {
                    let vision = cache.vision.as_deref();
                    indexer.select_raw(keys, rope, &mut cache.qsa, start, rows, vision, replay)?
                }
                _ => Selection::Dense,
            }
        };
        let (keys, values) = cache.update_and_fetch(k, v)?;
        if let Some(_) = fixed.as_ref() {
            if int8.is_some()
                || RowStable::active()
                || !crate::qsa_dense::enabled()
                || !matches!(&selection, Selection::Dense)
            {
                return Err(Error::Config(
                    "a fixed verify needs the free-row dense attention kernel".into(),
                ));
            }
            let length = cache
                .fixed_length(rows)?
                .ok_or_else(|| Error::Config("a fixed KV cache lost its position".into()))?;
            let out = crate::qsa_dense::dense_len(
                q,
                &keys,
                &values,
                gate,
                &length,
                narrow(inv_sqrt(self.head_dim)),
            )?
            .ok_or_else(|| Error::Config("the fixed dense verify geometry is not served".into()))?;
            return Ok(Attended { out, gate: None });
        }
        if int8.is_none()
            && !RowStable::active()
            && crate::qsa_dense::enabled()
            && matches!(&selection, Selection::Dense)
            && let Some(out) = crate::qsa_dense::dense(
                q,
                &keys,
                &values,
                gate,
                keys.shape()[2],
                narrow(inv_sqrt(self.head_dim)),
            )?
        {
            return Ok(Attended { out, gate: None });
        }
        Ok(if let Some(settings) = int8 {
            Attended {
                out: self.int8_attend(q, gate, cache, start, &selection, settings)?,
                gate: None,
            }
        } else {
            Attended {
                out: self.attend(q, &keys, &values, start, rows, &selection)?,
                gate: Some(sigmoid(gate)?),
            }
        })
    }

    /// A forward's last step: gate what the rows attended to, merge the
    /// heads and project.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub(crate) fn leave(&self, attended: &Attended) -> Result<Array> {
        let (out, shape) = (&attended.out, attended.out.shape());
        match &attended.gate {
            Some(gate) => self.output(out, gate, shape[0], shape[2]),
            None => self.gated_output(out, shape[0], shape[1]),
        }
    }

    /// The arrays a decode forward's launches read, its cache left out.
    pub(crate) fn arrays(&self) -> Vec<Array> {
        self.qkv
            .arrays()
            .into_iter()
            .chain(self.o_proj.arrays())
            .chain([&self.q_norm, &self.k_norm])
            .chain(self.indexer.iter().flat_map(QsaIndexer::arrays))
            .cloned()
            .collect()
    }

    /// Whether S-Mode's INT8 KV lane serves a forward of `batch` sequences
    /// of `rows` rows of `dtype`, and its settings when it does: on for the
    /// layer, a forward it may serve ([`kv_int8::serving`]), one sequence of
    /// 1 to 16 rows (Python's `S <= MTPLX_QSA_GATHER_MAX_ROWS`), bfloat16, a
    /// token list the split token kernel serves at these rows and at one, and
    /// kernels that build and run here ([`kv_int8::ready`]). A servable
    /// forward it does not serve counts as a decline and keeps the stock
    /// attention.
    pub(crate) fn int8_lane(
        &self,
        batch: i32,
        rows: i32,
        dtype: Dtype,
    ) -> Option<kv_int8::Settings> {
        let settings = self.kv8?;
        let indexer = self.indexer.as_ref()?;
        if !kv_int8::serving() {
            return None;
        }
        let serves = batch == 1
            && (1..=kv_int8::MAX_ROWS).contains(&rows)
            && dtype == Dtype::Bfloat16
            && kv_int8::tokens_split(self.heads, self.kv_heads, rows, indexer.token_width())
            && kv_int8::ready();
        if !serves {
            kv_int8::note_decline();
        }
        serves.then_some(settings)
    }

    /// The INT8 KV lane's attention of one sequence's `q` (`[1, heads, rows,
    /// head_dim]`, the positions `start..start + rows`, already written to
    /// `cache`) under `selection`, gated by `gate` (`[1, rows, heads,
    /// head_dim]`): `[1, rows, heads, head_dim]`. The cache's INT8 mirror is
    /// brought up to its rows first.
    fn int8_attend(
        &self,
        q: &Array,
        gate: &Array,
        cache: &mut KvCache,
        start: i32,
        selection: &Selection,
        settings: kv_int8::Settings,
    ) -> Result<Array> {
        let (Some(keys), Some(values)) = (&cache.keys, &cache.values) else {
            return Err(Error::Config(
                "an INT8 KV lane forward without KV buffers".into(),
            ));
        };
        cache.int8.sync(keys, values, cache.offset)?;
        let plan = match selection {
            Selection::Dense => kv_int8::Plan::Dense,
            Selection::Tokens(lists) => kv_int8::Plan::Tokens(lists),
            Selection::TokenRows(lists) => kv_int8::Plan::Rows(lists),
            Selection::Mask(_) | Selection::Rows(_) | Selection::Blocks(..) => {
                return Err(Error::Config(
                    "the INT8 KV lane attends over token lists".into(),
                ));
            }
        };
        let scale = narrow(inv_sqrt(self.head_dim));
        kv_int8::attend(
            q,
            gate,
            &cache.int8,
            start,
            &plan,
            (scale, settings, RowStable::active()),
        )
    }

    /// The INT8 KV lane's gated attention `[B, rows, heads, head_dim]`, its
    /// heads merged and projected.
    fn gated_output(&self, out: &Array, batch: i32, rows: i32) -> Result<Array> {
        self.o_proj
            .forward(&out.reshape(&[batch, rows, -1])?)
            .map_err(Into::into)
    }

    /// `rows` new rows of each lane: `x` is `[lanes, rows, hidden]`, batch
    /// row `b` lane `b`, whose cache is `caches[b]`. The projections and
    /// norms run over every lane at once, and the rotary embedding gives row
    /// `r` of lane `b` the position `offset_b + r`. Each lane's keys and
    /// values go to its own cache, and its queries attend over its own keys
    /// only, as [`Attention::forward`] attends one sequence's; with an
    /// indexer, each lane selects its keys as its own forward would.
    ///
    /// # Errors
    ///
    /// Fails for other than one batch row per lane, or when MLX rejects a
    /// shape.
    pub fn forward_lanes(
        &self,
        x: &Array,
        rope: &Rope,
        caches: &mut [&mut KvCache],
    ) -> Result<Array> {
        let (batch, rows) = (x.shape()[0], x.shape()[1]);
        if usize::try_from(batch).ok() != Some(caches.len()) {
            return Err(Error::Config(format!(
                "a lanes forward takes one batch row per lane: {batch} rows for {} lanes",
                caches.len()
            )));
        }
        let offsets: Vec<i32> = caches.iter().map(|cache| cache.offset).collect();
        // Each lane is one sequence: the INT8 lane serves the lanes as it
        // serves each lane's own forward.
        let int8 = self.int8_lane(1, rows, x.dtype());
        let (q, gate, k, v, projected_index) = self.project_parts(x)?;
        let index_rows = match &self.indexer {
            Some(indexer) => Some(match projected_index {
                Some(qk) => qk,
                None => indexer.project(x)?,
            }),
            None => None,
        };
        let (q, k) = self.norm_qk(q, k)?;
        let (cos, sin) = if caches.iter().any(|cache| cache.vision.is_some()) && rope.has_mrope() {
            // A lane of an image request: each lane's rows as its own
            // forward rotates them, joined in lane order.
            let tables = caches
                .iter()
                .zip(&offsets)
                .map(|(cache, &start)| rope.chunk_cos_sin(cache.vision.as_deref(), start, rows))
                .collect::<Result<Vec<_>>>()?;
            let (cos, sin): (Vec<Array>, Vec<Array>) = tables.into_iter().unzip();
            (concatenate(&cos, 0)?, concatenate(&sin, 0)?)
        } else {
            let positions: Vec<i32> = offsets
                .iter()
                .flat_map(|&offset| offset..offset + rows)
                .collect();
            rope.cos_sin_at(&positions)?
        };
        let (cos, sin) = (
            cos.reshape(&[batch, rows, 1, -1])?,
            sin.reshape(&[batch, rows, 1, -1])?,
        );
        let (q, k) = self.rotate(&q, &k, &cos, &sin)?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        let per_lane = caches
            .iter_mut()
            .zip(0i32..)
            .zip(&offsets)
            .map(|((cache, lane), &start)| {
                let selection = match (&self.indexer, &index_rows) {
                    (Some(indexer), Some(qk)) => {
                        let qk = qk.index(lane..lane + 1);
                        if int8.is_some() {
                            indexer.select_tokens_at(
                                &qk,
                                rope,
                                &mut cache.qsa,
                                start,
                                rows,
                                cache.vision.as_deref(),
                            )?
                        } else {
                            indexer.select_at(
                                &qk,
                                rope,
                                &mut cache.qsa,
                                start,
                                rows,
                                cache.vision.as_deref(),
                            )?
                        }
                    }
                    _ => Selection::Dense,
                };
                let (keys, values) =
                    cache.update_and_fetch(&k.index(lane..lane + 1), &v.index(lane..lane + 1))?;
                let q = q.index(lane..lane + 1);
                match int8 {
                    Some(settings) => self.int8_attend(
                        &q,
                        &gate.index(lane..lane + 1),
                        cache,
                        start,
                        &selection,
                        settings,
                    ),
                    None => self.attend(&q, &keys, &values, start, rows, &selection),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let out = concatenate(&per_lane.iter().collect::<Vec<_>>(), 0)?;
        if int8.is_some() {
            return self.gated_output(&out, batch, rows);
        }
        self.output(&out, &sigmoid(&gate)?, batch, rows)
    }

    /// The attention of `q` (`[B, heads, rows, head_dim]`, the positions
    /// `start..start + rows`) over `keys` and `values` (the positions up to
    /// `start + rows`) under `selection`: the indexer's blocks through their
    /// tier's kernel (the tensor-unit lane, or the Steel kernel on GPUs without
    /// tensor units), or its mask, when it has them, else causal for
    /// several rows (MLX's `causal` where [`crate::causal`] takes it, else
    /// the boolean array); one query row at a time under [`RowStable`], each
    /// row with the mask its one-token decode has (in place of its grouped
    /// calls, through the GQA verify lane, [`crate::gqa_verify`], when it is
    /// on and serves the call).
    fn attend(
        &self,
        q: &Array,
        keys: &Array,
        values: &Array,
        start: i32,
        rows: i32,
        selection: &Selection,
    ) -> Result<Array> {
        if let Selection::Tokens(lists) = selection {
            let Some(indexer) = &self.indexer else {
                return Err(Error::Config(
                    "token lists without a QSA indexer selection".into(),
                ));
            };
            return crate::qsa_rows::attention(
                q,
                keys,
                values,
                lists,
                indexer.ratio(),
                narrow(inv_sqrt(self.head_dim)),
            );
        }
        if matches!(selection, Selection::TokenRows(_)) {
            return Err(Error::Config(
                "per-row token lists go to the row-stable path, not stock attention".into(),
            ));
        }
        let total = keys.shape()[2];
        let scale = narrow(inv_sqrt(self.head_dim));
        let row_masks = match selection {
            Selection::Rows(masks) => Some(masks.as_slice()),
            _ => None,
        };
        Ok(if let Selection::Blocks(blocks, Tier::Flash) = selection {
            crate::qsa_lanes::attend(q, keys, values, blocks, start, start + rows, scale)?
        } else if let Selection::Blocks(blocks, Tier::Direct) = selection {
            crate::qsa_sparse::attend(q, keys, values, blocks, start, scale)?
        } else if let Selection::Mask(mask) = selection
            && rows > 1
            && RowStable::active()
        {
            joined_attention(
                q,
                (keys, values),
                mask,
                scale,
                start,
                self.heads / self.kv_heads,
            )?
        } else if let Selection::Mask(mask) = selection {
            scaled_dot_product_attention(
                q,
                keys,
                values,
                scale,
                ScaledDotProductAttentionMask::Array(mask),
                None,
            )?
        } else if row_masks.is_some() || (rows > 1 && RowStable::active()) {
            // One query row at a time over the keys a one-token decode at its
            // position attends to. Under the `RowStable` attention switch the
            // rows go in groups that MLX computes as it computes each row
            // alone, or, where the GQA verify lane is on and serves the call,
            // all in one or two launches with MLX's one-row arithmetic. MLX's
            // vector kernel serves `rows * gqa <= 32` only; a wider verify
            // (the block drafter's 8 rows at GQA 8) takes its composed
            // fallback, which computes the rows another way.
            if RowStable::kernels().is_some_and(|kernels| kernels.attention) {
                let call = gqa_verify::VerifyCall {
                    q,
                    keys,
                    values,
                    scale,
                    start,
                    row_masks,
                };
                match gqa_verify::attend(&call)? {
                    Some(out) => out,
                    None => grouped_attention(
                        q,
                        keys,
                        values,
                        scale,
                        start..start + rows,
                        self.heads / self.kv_heads,
                        row_masks,
                    )?,
                }
            } else {
                per_row_attention(q, keys, values, scale, start, rows, row_masks)?
            }
        } else if let Some(causal) = Causal::wanted(q, start, total) {
            causal.attend(q, keys, values, scale)?
        } else if rows > 1 {
            let qpos = arange::<_, i32>(start, start + rows, 1)?.expand_dims(-1)?;
            let tpos = arange::<_, i32>(0, total, 1)?.expand_dims(0)?;
            let mask = le(&tpos, &qpos)?.expand_dims(0)?.expand_dims(0)?;
            scaled_dot_product_attention(
                q,
                keys,
                values,
                scale,
                ScaledDotProductAttentionMask::Array(&mask),
                None,
            )?
        } else {
            scaled_dot_product_attention(q, keys, values, scale, None, None)?
        })
    }

    /// The projections and norms of `x` (`[B, S, hidden]`): the queries,
    /// the output gate `[B, S, heads, head_dim]`, the keys and the values,
    /// the heads on axis 2.
    /// The projections and reshapes of `x`, before q and k are normalized,
    /// plus the indexer's projection when it is the fourth part of `qkv`.
    fn project_parts(&self, x: &Array) -> Result<(Array, Array, Array, Array, Option<Array>)> {
        let (batch, rows) = (x.shape()[0], x.shape()[1]);
        let mut parts = self.qkv.forward(x)?;
        let qk = if self.index_in_qkv { parts.pop() } else { None };
        let [q, k, v] = <[Array; 3]>::try_from(parts)
            .map_err(|parts| Error::Config(format!("{} attention projections", parts.len())))?;
        let q = q.reshape(&[batch, rows, self.heads, -1])?;
        let [q, gate] = <[Array; 2]>::try_from(split_equal(&q, 2, -1)?)
            .map_err(|parts| Error::Config(format!("{} query halves", parts.len())))?;
        let k = k.reshape(&[batch, rows, self.kv_heads, -1])?;
        let v = v.reshape(&[batch, rows, self.kv_heads, -1])?;
        Ok((q, gate, k, v, qk))
    }

    /// The query and key RMSNorm of the projected rows.
    fn norm_qk(&self, q: Array, k: Array) -> Result<(Array, Array)> {
        let eps = narrow(self.eps);
        let q = rms_norm(&q, Some(&self.q_norm), eps)?;
        let k = rms_norm(&k, Some(&self.k_norm), eps)?;
        Ok((q, k))
    }

    /// `q` and `k` (`[B, S, heads, head_dim]`) rotated by `cos` and `sin`,
    /// the heads moved to axis 1: under the glue, as one compiled function
    /// for a call of a step's size ([`glue::traced`]).
    fn rotate(&self, q: &Array, k: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array)> {
        let (q, k) = if self.glue && glue::traced(q) {
            glue::rope_pair(q, k, cos, sin)?
        } else {
            (
                apply_partial_rope(q, cos, sin)?,
                apply_partial_rope(k, cos, sin)?,
            )
        };
        Ok((
            q.transpose_axes(&[0, 2, 1, 3])?,
            k.transpose_axes(&[0, 2, 1, 3])?,
        ))
    }

    /// The attention output `[B, heads, S, head_dim]`, gated by the opened
    /// `gate` (`[B, S, heads, head_dim]`, its sigmoid taken) and projected.
    /// The glue gates the heads before merging them: the same products,
    /// without copying the gate into a merged layout first or, past one
    /// row, the output.
    fn output(&self, out: &Array, gate: &Array, batch: i32, rows: i32) -> Result<Array> {
        let out = out.transpose_axes(&[0, 2, 1, 3])?;
        let out = if self.glue {
            out.multiply(gate)?.reshape(&[batch, rows, -1])?
        } else {
            out.reshape(&[batch, rows, -1])?
                .multiply(gate.reshape(&[batch, rows, -1])?)?
        };
        prefill_w4a8::project(&self.o_proj, &out)
    }
}

/// The indexer's inputs as [`Attention::enter`] leaves them.
pub(crate) enum IndexInput {
    /// The prepared queries and raw keys of an ordinary selection.
    Prepared { queries: Array, keys: Array },
    /// The raw keys of a dense context, whose query preparation was skipped.
    Raw { keys: Array },
}

/// What an attention forward computes of its rows before it reads the cache.
pub(crate) struct Entered {
    /// The rotated queries `[B, heads, S, head_dim]`.
    q: Array,
    /// The raw output gate `[B, S, heads, head_dim]`; the INT8 and fused dense
    /// kernels take it themselves, and [`Attention::attend_cache`] takes its
    /// sigmoid for the stock path.
    gate: Array,
    /// The rotated keys `[B, kv_heads, S, head_dim]`, and the values.
    k: Array,
    v: Array,
    /// The indexer's inputs, prepared or raw for a dense context.
    index: Option<IndexInput>,
}

impl Entered {
    /// The arrays, in the order [`Entered::holding`] takes them.
    pub(crate) fn into_arrays(self) -> impl Iterator<Item = Array> {
        let index: Vec<Array> = match self.index {
            Some(IndexInput::Prepared { queries, keys }) => vec![queries, keys],
            Some(IndexInput::Raw { keys }) => vec![keys],
            None => Vec::new(),
        };
        [self.q, self.gate, self.k, self.v].into_iter().chain(index)
    }

    /// The step's outputs from its arrays, or `None` for another count.
    pub(crate) fn holding(mut arrays: impl Iterator<Item = Array>) -> Option<Self> {
        let mut next = || arrays.next();
        let (q, gate, k, v) = (next()?, next()?, next()?, next()?);
        let index = match (next(), next(), next()) {
            (None, ..) => None,
            (Some(queries), Some(keys), None) => Some(IndexInput::Prepared { queries, keys }),
            _ => return None,
        };
        Some(Self {
            q,
            gate,
            k,
            v,
            index,
        })
    }
}

/// What the rows of a forward attended to.
pub(crate) struct Attended {
    /// `[B, heads, S, head_dim]`, or already gated `[B, S, heads, head_dim]`
    /// from the INT8 KV lane.
    pub(crate) out: Array,
    /// The opened gate still to apply.
    pub(crate) gate: Option<Array>,
}

/// The row-stable verify attention without grouping: one query row at a time
/// over the keys a one-token decode at its position attends to, each row with
/// the mask its one-token decode has, and the rows joined on axis 2.
fn per_row_attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    start: i32,
    rows: i32,
    row_masks: Option<&[Option<Array>]>,
) -> Result<Array> {
    let per_row = (0..rows)
        .map(|row| {
            let seen = start + row + 1;
            let mask = row_masks
                .and_then(|masks| masks.get(usize::try_from(row).ok()?))
                .and_then(Option::as_ref);
            scaled_dot_product_attention(
                q.index((.., .., row..row + 1)),
                keys.index((.., .., ..seen)),
                values.index((.., .., ..seen)),
                scale,
                mask.map(ScaledDotProductAttentionMask::Array),
                None,
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(concatenate(&per_row.iter().collect::<Vec<_>>(), 2)?)
}

/// The key counts at which MLX 0.32.2's vector SDPA changes kernel or block
/// count for one query row at GQA >= 6, from
/// `scaled_dot_product_attention.cpp` in MLX v0.32.2. 1024 is where the
/// 2-pass kernel starts on 'd' and 's' GPUs, and 4096 where it starts on
/// other GPUs when there are fewer key heads than query heads; 1025, 8193,
/// 32769 and 65537 are the 's' block-count steps, and 16384 and 65536 the
/// 'd' ones. The list holds only at GQA >= 6, where a one-row call already
/// uses the block tiers that MLX keeps for more than four simdgroups (so a
/// group and its rows pick the same tier); below that, [`row_groups`] keeps
/// one row per group.
const SDPA_KEY_BOUNDARIES: [i32; 8] = [1024, 1025, 4096, 8193, 16384, 32769, 65536, 65537];

/// The consecutive groups of query rows [`grouped_attention`] runs as one
/// SDPA call each: at most `32 / gqa` rows per group, and no row joins a
/// group once the keys it attends to cross a [`SDPA_KEY_BOUNDARIES`]
/// boundary the rows before it do not. Below GQA 6, or when a call holds
/// less than two rows, one group per row.
fn row_groups(start: i32, rows: i32, gqa: i32) -> Vec<std::ops::Range<i32>> {
    let max_rows = 32 / gqa;
    if gqa < 6 || max_rows < 2 {
        return (0..rows).map(|row| row..row + 1).collect();
    }
    let mut groups = Vec::new();
    let mut first = 0;
    for row in 1..rows {
        let joins = row - first < max_rows
            && !SDPA_KEY_BOUNDARIES
                .iter()
                .any(|&boundary| start + first + 1 < boundary && boundary <= start + row + 1);
        if !joins {
            groups.push(first..row);
            first = row;
        }
    }
    if rows > 0 {
        groups.push(first..rows);
    }
    groups
}

/// The row-stable verify attention in groups over the verify rows in
/// `span`: one SDPA call per group of [`row_groups`], with a boolean mask
/// giving every row of the group the keys its one-token decode at its
/// position attends to — its own QSA mask padded with `false` up to the
/// group's key count, or the causal row `key <= start + row` when it has
/// none. A group of one row makes exactly the call [`per_row_attention`]
/// makes for it. MLX 0.32.2's vector kernel computes each row of a call as
/// it computes the row alone, so a group's output equals its rows' one-row
/// calls bit for bit.
fn grouped_attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    span: std::ops::Range<i32>,
    gqa: i32,
    row_masks: Option<&[Option<Array>]>,
) -> Result<Array> {
    let (start, rows) = (span.start, span.end - span.start);
    let mut outputs = Vec::new();
    for group in row_groups(start, rows, gqa) {
        if group.end - group.start == 1 {
            let row = group.start;
            let seen = start + row + 1;
            let mask = row_masks
                .and_then(|masks| masks.get(usize::try_from(row).ok()?))
                .and_then(Option::as_ref);
            outputs.push(scaled_dot_product_attention(
                q.index((.., .., row..row + 1)),
                keys.index((.., .., ..seen)),
                values.index((.., .., ..seen)),
                scale,
                mask.map(ScaledDotProductAttentionMask::Array),
                None,
            )?);
            continue;
        }
        let seen = start + group.end;
        let queries = q.index((.., .., group.start..group.end));
        let mut mask_rows = Vec::new();
        for row in group {
            let row_mask = row_masks
                .and_then(|masks| masks.get(usize::try_from(row).ok()?))
                .and_then(Option::as_ref);
            let mask_row = match row_mask {
                Some(mask) => {
                    let pad = seen - (start + row + 1);
                    if pad > 0 {
                        concatenate(&[mask, &zeros_dtype(&[1, 1, 1, pad], Dtype::Bool)?], 3)?
                    } else {
                        mask.clone()
                    }
                }
                None => le(&arange::<_, i32>(0, seen, 1)?, Array::from_int(start + row))?
                    .reshape(&[1, 1, 1, seen])?,
            };
            mask_rows.push(mask_row);
        }
        let mask = concatenate(&mask_rows.iter().collect::<Vec<_>>(), 2)?;
        outputs.push(scaled_dot_product_attention(
            &queries,
            keys.index((.., .., ..seen)),
            values.index((.., .., ..seen)),
            scale,
            ScaledDotProductAttentionMask::Array(&mask),
            None,
        )?);
    }
    Ok(concatenate(&outputs.iter().collect::<Vec<_>>(), 2)?)
}

/// [`grouped_attention`] for rows whose masks came joined, `[1, 1, rows,
/// keys]`: the same calls, each group with its rows and keys of the mask.
fn joined_attention(
    q: &Array,
    (keys, values): (&Array, &Array),
    mask: &Array,
    scale: f32,
    start: i32,
    gqa: i32,
) -> Result<Array> {
    let rows = q.shape()[2];
    let call = |q: &Array, keys: &Array, values: &Array, mask: &Array| {
        let mask = ScaledDotProductAttentionMask::Array(mask);
        scaled_dot_product_attention(q, keys, values, scale, mask, None)
    };
    let groups = row_groups(start, rows, gqa);
    if groups.len() == 1 {
        return Ok(call(q, keys, values, mask)?);
    }
    let outputs = groups
        .into_iter()
        .map(|group| {
            let seen = start + group.end;
            call(
                &q.index((.., .., group.clone())),
                &keys.index((.., .., ..seen)),
                &values.index((.., .., ..seen)),
                &mask.index((.., .., group, ..seen)),
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(concatenate(&outputs.iter().collect::<Vec<_>>(), 2)?)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::{KvCache, Rope, apply_partial_rope};
    use crate::{Error, Result};
    use mtplx_mlx::mlx_rs::Array;
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::ops::{arange, concatenate};

    /// The bits of a float32 table, row-major.
    fn bits(table: &Array) -> Result<Vec<u32>> {
        let table = table.as_dtype(mtplx_mlx::mlx_rs::Dtype::Float32)?;
        table.eval()?;
        Ok(table
            .as_slice::<f32>()
            .iter()
            .map(|v| v.to_bits())
            .collect())
    }

    /// The bits of a fixture file of little-endian float32 values.
    fn fixture_bits(path: &std::path::Path) -> Vec<u32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()
    }

    fn mrope_fixture() -> serde_json::Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures-mrope/cases.json"
        );
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    fn ints(value: &serde_json::Value) -> Vec<i32> {
        value
            .as_array()
            .unwrap_or_else(|| panic!("not a list: {value}"))
            .iter()
            .map(|v| i32::try_from(v.as_i64().expect("an integer")).expect("an i32"))
            .collect()
    }

    /// The trunk's chunk tables and the indexer's per-row tables of an
    /// image request equal Python's (`rust/tools/vision/make_mrope_fixture.py`)
    /// bit for bit: chunks inside the M-RoPE table, straddling its end and
    /// past it, with and without the cached text table.
    #[test]
    fn mrope_tables_equal_python_bit_for_bit() -> Result<()> {
        let fixture = mrope_fixture();
        let section = ints(&fixture["mrope_section"]);
        let rotary =
            i32::try_from(fixture["rotary_dim"].as_i64().expect("rotary_dim")).expect("an i32");
        assert_eq!(
            crate::vision::mrope_axes(&section, true, rotary / 2),
            ints(&fixture["axes"])
                .into_iter()
                .map(|a| usize::try_from(a).expect("an axis"))
                .collect::<Vec<_>>()
        );
        let table: Vec<[i32; 3]> = fixture["table"]
            .as_array()
            .expect("table")
            .iter()
            .map(|row| {
                let row = ints(row);
                [row[0], row[1], row[2]]
            })
            .collect();
        let delta = i32::try_from(fixture["delta"].as_i64().expect("delta")).expect("an i32");
        let vision = crate::vision::VisionPrompt::new(
            Array::zeros::<f32>(&[0, 4])?,
            Vec::new(),
            table,
            delta,
        )?;
        let dir =
            std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures-mrope"));
        for tabled in [false, true] {
            let rope = Rope::new(
                fixture["rope_theta"].as_f64().expect("theta"),
                "default",
                rotary,
            )?
            .tabled(tabled)
            .with_mrope(&section, true);
            for case in fixture["cases"].as_array().expect("cases") {
                let name = case["name"].as_str().expect("name");
                let (cos, sin) = match case["kind"].as_str() {
                    Some("chunk") => {
                        let at = |key: &str| {
                            i32::try_from(case[key].as_i64().expect(key)).expect("an i32")
                        };
                        rope.chunk_cos_sin(Some(&vision), at("start"), at("rows"))?
                    }
                    Some("points") => {
                        let positions: Vec<[i32; 3]> = ints(&case["positions"])
                            .into_iter()
                            .map(|p| vision.position3(p))
                            .collect();
                        rope.mrope_table(&positions)?.expect("M-RoPE axes")
                    }
                    other => panic!("{name}: kind {other:?}"),
                };
                for (kind, got) in [("cos", &cos), ("sin", &sin)] {
                    let want = fixture_bits(&dir.join(format!("{name}.{kind}.f32")));
                    let got = bits(got)?;
                    assert_eq!(got.len(), want.len(), "{name}.{kind} (tabled {tabled})");
                    let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    assert_eq!(
                        differ, 0,
                        "{name}.{kind}: {differ} values differ (tabled {tabled})"
                    );
                }
            }
        }
        Ok(())
    }

    /// With equal axes the M-RoPE table of a position is its plain table,
    /// bit for bit, so rows past an image's table may take the text table;
    /// and without an image the chunk tables are the text ones.
    #[test]
    fn equal_axes_mrope_is_plain_rope() -> Result<()> {
        for tabled in [false, true] {
            let rope = Rope::new(10_000_000.0, "default", 64)?
                .tabled(tabled)
                .with_mrope(&[11, 11, 10], true);
            for start in [0, 17, 4093, 131_071, 262_000] {
                let rows = 9;
                let positions: Vec<[i32; 3]> = (start..start + rows).map(|p| [p; 3]).collect();
                let (cos, sin) = rope.mrope_table(&positions)?.expect("M-RoPE axes");
                let (plain_cos, plain_sin) = rope.cos_sin(start, rows)?;
                assert_eq!(bits(&cos)?, bits(&plain_cos)?, "cos at {start}");
                assert_eq!(bits(&sin)?, bits(&plain_sin)?, "sin at {start}");
                let (text_cos, text_sin) = rope.chunk_cos_sin(None, start, rows)?;
                assert_eq!(bits(&text_cos)?, bits(&plain_cos)?, "text cos at {start}");
                assert_eq!(bits(&text_sin)?, bits(&plain_sin)?, "text sin at {start}");
            }
        }
        let plain = Rope::new(10_000_000.0, "default", 64)?;
        assert!(!plain.has_mrope());
        assert!(plain.mrope_table(&[[1, 2, 3]])?.is_none());
        // A section wider than the rotated pairs leaves image rows as text.
        let wide = Rope::new(10_000_000.0, "default", 64)?.with_mrope(&[20, 20, 20], true);
        assert!(!wide.has_mrope());
        Ok(())
    }

    /// Rows of several lanes rotated at `offset_b + r` equal each lane's
    /// own rows rotated as one sequence, bit for bit: one row per lane (a
    /// decode round) and three (a verify round).
    #[test]
    fn rope_at_lane_positions_equals_each_lanes_own_rope() -> Result<()> {
        let rope = Rope::new(10_000_000.0, "default", 64)?;
        let offsets = [0, 3, 511, 2040];
        for rows in [1, 3] {
            let x = arange::<_, f32>(0, 4 * rows * 2 * 256, 1)?
                .divide(Array::from_f32(997.0))?
                .sin()?
                .as_dtype(mtplx_mlx::mlx_rs::Dtype::Bfloat16)?
                .reshape(&[4, rows, 2, 256])?;
            let positions: Vec<i32> = offsets
                .iter()
                .flat_map(|&offset| offset..offset + rows)
                .collect();
            let (cos, sin) = rope.cos_sin_at(&positions)?;
            let lanes = apply_partial_rope(
                &x,
                &cos.reshape(&[4, rows, 1, -1])?,
                &sin.reshape(&[4, rows, 1, -1])?,
            )?;
            for (lane, &start) in (0i32..).zip(&offsets) {
                let (cos, sin) = rope.cos_sin(start, rows)?;
                let own = apply_partial_rope(
                    &x.index(lane..lane + 1),
                    &cos.expand_dims(1)?,
                    &sin.expand_dims(1)?,
                )?;
                let got = lanes.index(lane..lane + 1);
                assert_eq!(got.shape(), own.shape());
                assert!(got.eq_exact(&own)?, "lane at {start}, {rows} rows");
            }
        }
        Ok(())
    }

    /// `[1, 2, rows, 4]` holding the values `8 * start ..` in order.
    fn block(start: i32, rows: i32) -> Result<Array> {
        Ok(arange::<_, f32>(8 * start, 8 * (start + rows), 1)?
            .reshape(&[1, rows, 2, 4])?
            .transpose_axes(&[0, 2, 1, 3])?)
    }

    #[test]
    fn step_cache_matches_concatenation_and_mlx_lm_growth() -> Result<()> {
        let mut cache = KvCache::default();
        let mut expected_keys: Option<Array> = None;
        let mut start = 0;
        // Buffer rows after each write, by mlx-lm's `KVCache` rule: 300 rows
        // after 4 cut the buffer to 4 and add 512; 212 after 305 cut it to 305 and
        // add 256.
        for (rows, capacity) in [(3, 256), (1, 256), (300, 516), (1, 516), (212, 561)] {
            let keys = block(start, rows)?;
            let values = keys.negative()?;
            let (fetched_keys, fetched_values) = cache.update_and_fetch(&keys, &values)?;
            let expected = match expected_keys.take() {
                Some(previous) => concatenate(&[&previous, &keys], 2)?,
                None => keys,
            };
            start += rows;
            assert_eq!(cache.offset, start);
            assert_eq!(fetched_keys.shape(), expected.shape());
            assert!(fetched_keys.eq_values(&expected)?);
            assert!(fetched_values.eq_values(&expected.negative()?)?);
            let buffer_rows = cache.keys.as_ref().map(|buffer| buffer.shape()[2]);
            assert_eq!(buffer_rows, Some(capacity));
            expected_keys = Some(expected);
        }
        Ok(())
    }

    #[test]
    fn trim_forgets_rows_that_the_next_write_replaces() -> Result<()> {
        let mut cache = KvCache::default();
        let first = block(0, 5)?;
        cache.update_and_fetch(&first, &first)?;
        assert_eq!(cache.trim(2), 2);
        assert_eq!(cache.offset, 3);
        let next = block(10, 1)?;
        let (keys, values) = cache.update_and_fetch(&next, &next)?;
        let expected = concatenate(&[&first.index((.., .., ..3, ..)), &next], 2)?;
        assert_eq!(keys.shape(), expected.shape());
        assert!(keys.eq_values(&expected)?);
        assert!(values.eq_values(&expected)?);
        assert_eq!(cache.trim(10), 4);
        assert_eq!(cache.offset, 0);
        Ok(())
    }

    /// A small attention layer with an indexer (4 blocks per query, so it
    /// selects past 20 keys): 2 query heads and 1 key head of 128 over a
    /// 256-wide hidden state.
    fn sparse_attention() -> Result<super::Attention> {
        use crate::qsa::tests::{indexer, norm_weight, projection};
        Ok(super::Attention {
            qkv: crate::glue::Projections::new(
                vec![
                    projection(512, 256, 21)?,
                    projection(128, 256, 22)?,
                    projection(128, 256, 23)?,
                ],
                false,
            )?,
            glue: false,
            o_proj: projection(256, 256, 24)?,
            q_norm: norm_weight(51)?,
            k_norm: norm_weight(52)?,
            eps: 1e-6,
            heads: 2,
            kv_heads: 1,
            head_dim: 128,
            indexer: Some(indexer(4)?),
            index_in_qkv: false,
            kv8: None,
        })
    }

    /// `causal` never replaces a mask that is not plain causal: forced on,
    /// a forward past the indexer's budget (its selection mask) and a
    /// row-stable verify after it (each row's own call) give the forced-off
    /// outputs bit for bit.
    #[test]
    fn causal_leaves_selection_and_row_stable_masks_alone() -> Result<()> {
        use crate::causal::CausalSdpa;
        use crate::qsa::tests::{bf16_normal, rope};
        use mtplx_mlx::RowStable;
        let attention = sparse_attention()?;
        let rope = rope()?;
        let run = |on: bool| -> Result<(Array, Array)> {
            let _choice = CausalSdpa::force(on);
            let mut cache = KvCache::default();
            let sparse = attention.forward(&bf16_normal(&[1, 45, 256], 80)?, &rope, &mut cache)?;
            let verify = {
                let _row_stable = RowStable::enter();
                attention.forward(&bf16_normal(&[1, 6, 256], 81)?, &rope, &mut cache)?
            };
            Ok((sparse, verify))
        };
        let (sparse_off, verify_off) = run(false)?;
        let (sparse_on, verify_on) = run(true)?;
        assert!(sparse_on.eq_exact(&sparse_off)?, "selection mask");
        assert!(verify_on.eq_exact(&verify_off)?, "row-stable verify");
        Ok(())
    }

    /// Lanes of different histories, past the indexer's budget, stepped as
    /// one lanes forward give each lane its own forward's output, bit for
    /// bit: a decode round (one row each, against a solo decode) and a
    /// row-stable verify round (three rows each, against a solo verify).
    #[test]
    fn sparse_lanes_equal_each_lanes_own_forward() -> Result<()> {
        use crate::qsa::tests::{bf16_normal, rope};
        use mtplx_mlx::RowStable;
        let attention = sparse_attention()?;
        let rope = rope()?;
        let histories = [22, 31, 45];
        let fill = |seed: u64| -> Result<Vec<KvCache>> {
            histories
                .iter()
                .zip(seed..)
                .map(|(&rows, lane_seed)| {
                    let mut cache = KvCache::default();
                    attention.forward(
                        &bf16_normal(&[1, rows, 256], lane_seed)?,
                        &rope,
                        &mut cache,
                    )?;
                    Ok(cache)
                })
                .collect()
        };
        let mut solo = fill(40)?;
        let mut lanes = fill(40)?;
        for (rows, row_stable, seed) in [(1, false, 60), (3, true, 61)] {
            let x = bf16_normal(&[3, rows, 256], seed)?;
            let together = {
                let _row_stable = RowStable::enter();
                let mut caches: Vec<&mut KvCache> = lanes.iter_mut().collect();
                attention.forward_lanes(&x, &rope, &mut caches)?
            };
            for (lane, cache) in (0i32..).zip(solo.iter_mut()) {
                let alone = {
                    let _row_stable = row_stable.then(RowStable::enter);
                    attention.forward(&x.index(lane..lane + 1), &rope, cache)?
                };
                assert!(
                    together.index(lane..lane + 1).eq_exact(&alone)?,
                    "lane {lane}, {rows} rows"
                );
            }
        }
        Ok(())
    }

    /// A row-stable verify gives each row the output of a one-token forward
    /// at its position, bit for bit: rows crossing from dense into sparse
    /// (the budget is 4 blocks, so position 19 is the first sparse one) and
    /// rows all past it.
    #[test]
    fn row_stable_sparse_verify_rows_equal_stepped_decodes() -> Result<()> {
        use crate::qsa::tests::{bf16_normal, rope};
        use mtplx_mlx::RowStable;
        let attention = sparse_attention()?;
        let rope = rope()?;
        for (history, rows, seed) in [(14, 6, 70), (40, 3, 72)] {
            let prompt = bf16_normal(&[1, history, 256], seed)?;
            let x = bf16_normal(&[1, rows, 256], seed + 1)?;
            let mut verify = KvCache::default();
            let mut stepped = KvCache::default();
            attention.forward(&prompt, &rope, &mut verify)?;
            attention.forward(&prompt, &rope, &mut stepped)?;
            let together = {
                let _row_stable = RowStable::enter();
                attention.forward(&x, &rope, &mut verify)?
            };
            for row in 0..rows {
                let alone = attention.forward(&x.index((.., row..row + 1)), &rope, &mut stepped)?;
                assert!(
                    together.index((.., row..row + 1)).eq_exact(&alone)?,
                    "{history}+{rows}: row {row}"
                );
            }
        }
        Ok(())
    }

    /// The table's rows equal the computed ones bit for bit, before and
    /// after it grows, for a run of positions and for scattered ones.
    #[test]
    fn rope_table_rows_equal_computed_rows() -> Result<()> {
        use crate::glue::tests::same_bits;
        let computed = Rope::new(10_000_000.0, "default", 64)?;
        let tabled = Rope::new(10_000_000.0, "default", 64)?.tabled(true);
        for (start, rows) in [(0, 1), (5, 3), (4095, 2), (4096, 8), (20_000, 9), (17, 64)] {
            let (cos, sin) = computed.cos_sin(start, rows)?;
            let (table_cos, table_sin) = tabled.cos_sin(start, rows)?;
            assert!(
                same_bits(&table_cos, &cos)? && same_bits(&table_sin, &sin)?,
                "{start}+{rows}"
            );
        }
        let positions = [3, 4100, 20_001, 9, 0, 32_767];
        let (cos, sin) = computed.cos_sin_at(&positions)?;
        let (table_cos, table_sin) = tabled.cos_sin_at(&positions)?;
        assert!(same_bits(&table_cos, &cos)? && same_bits(&table_sin, &sin)?);
        Ok(())
    }

    /// The compiled rotation of q and k equals the stock one over angles of
    /// positions up to a million, for one sequence and for lanes.
    #[test]
    fn compiled_rotation_equals_the_stock_one() -> Result<()> {
        use crate::glue::tests::{CALLS, same_bits};
        use crate::qsa::tests::bf16_normal;
        let rope = Rope::new(10_000_000.0, "default", 64)?;
        let starts = [0, 77, 4093, 65_521, 999_000, 31, 262_100];
        for ((batch, rows), start) in CALLS.into_iter().zip(starts) {
            let q = bf16_normal(&[batch, rows, 16, 256], 500)?;
            let k = bf16_normal(&[batch, rows, 2, 256], 501)?;
            let positions: Vec<i32> = (0..batch)
                .flat_map(|lane| {
                    let first = start + 1000 * lane;
                    first..first + rows
                })
                .collect();
            let (cos, sin) = rope.cos_sin_at(&positions)?;
            let (cos, sin) = (
                cos.reshape(&[batch, rows, 1, -1])?,
                sin.reshape(&[batch, rows, 1, -1])?,
            );
            let (got_q, got_k) = crate::glue::rope_pair(&q, &k, &cos, &sin)?;
            assert!(
                same_bits(&got_q, &apply_partial_rope(&q, &cos, &sin)?)?,
                "q {batch}x{rows}"
            );
            assert!(
                same_bits(&got_k, &apply_partial_rope(&k, &cos, &sin)?)?,
                "k {batch}x{rows}"
            );
        }
        Ok(())
    }

    /// An attention layer of the Quality pack's shapes (16 query heads and 2
    /// key heads of 256, a 64-wide rotation, 2048 wide), random weights; the
    /// same weights for any `glue`.
    fn quality(glue: bool) -> Result<super::Attention> {
        use crate::glue::Projections;
        use crate::glue::tests::{HIDDEN, norm, quantized};
        let parts = [8192, 512, 512]
            .into_iter()
            .zip(600u64..)
            .map(|(width, seed)| quantized(width, HIDDEN, seed))
            .collect::<Result<Vec<_>>>()?;
        Ok(super::Attention {
            qkv: Projections::new(parts, glue)?,
            glue,
            o_proj: quantized(HIDDEN, 4096, 603)?,
            q_norm: norm(256, 604)?,
            k_norm: norm(256, 605)?,
            eps: 1e-6,
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            indexer: None,
            index_in_qkv: false,
            kv8: None,
        })
    }

    /// The glued layer (joined q, k and v, the `RoPE` table, the compiled
    /// rotation, the gate before the head merge) gives the stock layer's
    /// outputs bit for bit: lanes of different histories (one past the
    /// compiled rotation's row limit), then a decode call of each shape.
    #[test]
    fn glued_layer_equals_the_stock_layer() -> Result<()> {
        use crate::glue::tests::{HIDDEN, each_call, same_bits};
        use crate::qsa::tests::bf16_normal;
        let (stock, glued) = (quality(false)?, quality(true)?);
        let stock_rope = Rope::new(10_000_000.0, "default", 64)?;
        let glued_rope = Rope::new(10_000_000.0, "default", 64)?.tabled(true);
        let histories = [21, 100, 9];
        each_call(|batch, rows, seed| {
            let lanes = usize::try_from(batch).unwrap_or_default();
            let mut stock_caches: Vec<KvCache> = (0..lanes).map(|_| KvCache::default()).collect();
            let mut glued_caches: Vec<KvCache> = (0..lanes).map(|_| KvCache::default()).collect();
            for ((lane, &history), (stock_cache, glued_cache)) in (0u64..)
                .zip(&histories)
                .zip(stock_caches.iter_mut().zip(glued_caches.iter_mut()))
            {
                let x = bf16_normal(&[1, history, HIDDEN], seed + 10 * lane)?;
                let want = stock.forward(&x, &stock_rope, stock_cache)?;
                let got = glued.forward(&x, &glued_rope, glued_cache)?;
                assert!(same_bits(&got, &want)?, "history {history}");
            }
            for step in 0..2 {
                let x = bf16_normal(&[batch, rows, HIDDEN], seed + 100 + step)?;
                let (want, got) = if batch == 1 {
                    (
                        stock.forward(&x, &stock_rope, &mut stock_caches[0])?,
                        glued.forward(&x, &glued_rope, &mut glued_caches[0])?,
                    )
                } else {
                    let mut stock_lanes: Vec<&mut KvCache> = stock_caches.iter_mut().collect();
                    let mut glued_lanes: Vec<&mut KvCache> = glued_caches.iter_mut().collect();
                    (
                        stock.forward_lanes(&x, &stock_rope, &mut stock_lanes)?,
                        glued.forward_lanes(&x, &glued_rope, &mut glued_lanes)?,
                    )
                };
                assert!(
                    same_bits(&got, &want)?,
                    "step {step}: {batch}x{rows}, row-stable {}",
                    mtplx_mlx::RowStable::active()
                );
            }
            Ok(())
        })
    }

    /// Inside a scope that is on, S-Mode's prefill W4A8 lane serves a
    /// prefill-wide forward's `o_proj`, and the layer stays within the lane's
    /// error of the stock layer; inside a scope that is off, the layer is the
    /// stock layer bit for bit.
    #[test]
    fn prefill_w4a8_serves_o_proj_inside_its_scope() -> Result<()> {
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::prefill_w4a8::tests::{ON, relative_rms};
        use crate::prefill_w4a8::{Scope, counts};
        use crate::qsa::tests::bf16_normal;
        for glue in [false, true] {
            let layer = quality(glue)?;
            let rope = Rope::new(10_000_000.0, "default", 64)?.tabled(glue);
            let x = bf16_normal(&[1, 100, HIDDEN], 610)?;
            let stock = layer.forward(&x, &rope, &mut KvCache::default())?;
            let off = {
                let _off = Scope::enter_with(None, 4096);
                layer.forward(&x, &rope, &mut KvCache::default())?
            };
            assert!(same_bits(&off, &stock)?, "glue {glue}: lane off");
            let before = counts().calls;
            let lane = {
                let _on = Scope::enter_with(Some(ON), 4096);
                layer.forward(&x, &rope, &mut KvCache::default())?
            };
            assert!(counts().calls > before, "glue {glue}: o_proj");
            let error = relative_rms(&lane, &stock)?;
            println!("attention glue {glue}: the lane's output within {error:.5} rms of stock");
            assert!(error > 0.0 && error < 0.05, "glue {glue}: {error}");
        }
        Ok(())
    }

    /// [`super::row_groups`] keeps a group inside the call's `32 / gqa` row
    /// bound and splits it where the group's rows cross a key count where
    /// MLX 0.32.2's vector SDPA changes kernel or block count; below GQA 6,
    /// or below two rows per call, one row per group.
    #[test]
    fn row_groups_split_at_the_kernel_bound_and_key_boundaries() {
        use std::ops::Range;
        assert_eq!(super::row_groups(10, 8, 8), vec![0..4, 4..8]);
        assert_eq!(super::row_groups(1018, 8, 8), vec![0..4, 4..5, 5..6, 6..8]);
        assert_eq!(super::row_groups(8190, 4, 8), vec![0..2, 2..4]);
        assert_eq!(super::row_groups(100, 8, 16), vec![0..2, 2..4, 4..6, 6..8]);
        assert_eq!(super::row_groups(5, 3, 2), vec![0..1, 1..2, 2..3]);
        assert_eq!(super::row_groups(100, 1, 8), vec![0..1]);
        assert_eq!(super::row_groups(100, 0, 8), Vec::<Range<i32>>::new());
    }

    /// A grouped verify call gives each row the output of the one-row call
    /// [`super::per_row_attention`] makes for it, bit for bit: across the
    /// call's row bound (4 rows at GQA 8) and the key counts where MLX
    /// 0.32.2's vector SDPA changes kernel or block count, with no QSA mask
    /// on any row, in bf16 (the Quality pack) and fp16 (MP-M2's pack).
    #[test]
    fn grouped_rows_equal_per_row_calls() -> Result<()> {
        use crate::gdn::inv_sqrt;
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::mlx_rs::Dtype;
        use mtplx_mlx::narrow;
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            for (start, rows) in [(5, 4), (100, 8), (1018, 8), (1020, 4), (4090, 8), (8189, 8)] {
                let start_seed =
                    u64::try_from(start).map_err(|_| Error::Config(format!("start {start}")))?;
                let q = bf16_normal(&[1, rows, 16, 256], 1000 + start_seed)?
                    .transpose_axes(&[0, 2, 1, 3])?
                    .as_dtype(dtype)?;
                let keys =
                    bf16_normal(&[1, 2, start + rows, 256], 2000 + start_seed)?.as_dtype(dtype)?;
                let values =
                    bf16_normal(&[1, 2, start + rows, 256], 3000 + start_seed)?.as_dtype(dtype)?;
                let scale = narrow(inv_sqrt(256));
                let grouped = super::grouped_attention(
                    &q,
                    &keys,
                    &values,
                    scale,
                    start..start + rows,
                    8,
                    None,
                )?;
                let per_row =
                    super::per_row_attention(&q, &keys, &values, scale, start, rows, None)?;
                assert!(
                    grouped.eq_exact(&per_row)?,
                    "{dtype:?}, start {start}, {rows} rows"
                );
            }
        }
        Ok(())
    }

    /// A grouped verify call keeps each row's own QSA mask, padded with
    /// `false` up to the group's key count, and the causal row where a row
    /// has none: it gives each row the output of the one-row call
    /// [`super::per_row_attention`] makes for it, bit for bit.
    #[test]
    fn grouped_rows_keep_each_rows_mask() -> Result<()> {
        use crate::gdn::inv_sqrt;
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::mlx_rs::ops::logical_or;
        use mtplx_mlx::mlx_rs::random;
        use mtplx_mlx::narrow;
        let start = 40;
        let rows = 6;
        let start_seed =
            u64::try_from(start).map_err(|_| Error::Config(format!("start {start}")))?;
        let q =
            bf16_normal(&[1, rows, 16, 256], 1000 + start_seed)?.transpose_axes(&[0, 2, 1, 3])?;
        let keys = bf16_normal(&[1, 2, start + rows, 256], 2000 + start_seed)?;
        let values = bf16_normal(&[1, 2, start + rows, 256], 3000 + start_seed)?;
        let mut row_masks: Vec<Option<Array>> = Vec::new();
        for row in 0..rows {
            if matches!(row, 1 | 4) {
                row_masks.push(None);
                continue;
            }
            let seen = start + row + 1;
            let row_seed = 80 + u64::try_from(row).map_err(|_| Error::Config("row".into()))?;
            let uniform = random::uniform::<_, f32>(
                0.0,
                1.0,
                &[1, 1, 1, seen],
                Some(&random::key(row_seed)?),
            )?
            .gt(Array::from_f32(0.5))?;
            let first = arange::<_, i32>(0, seen, 1)?
                .eq(Array::from_int(0))?
                .reshape(&[1, 1, 1, seen])?;
            row_masks.push(Some(logical_or(&uniform, &first)?));
        }
        let scale = narrow(inv_sqrt(256));
        let grouped = super::grouped_attention(
            &q,
            &keys,
            &values,
            scale,
            start..start + rows,
            8,
            Some(&row_masks),
        )?;
        let per_row =
            super::per_row_attention(&q, &keys, &values, scale, start, rows, Some(&row_masks))?;
        assert!(grouped.eq_exact(&per_row)?, "rows keep their masks");
        Ok(())
    }

    /// Rows whose masks come joined get the outputs of rows whose masks come
    /// one by one, bit for bit: in one group, in several, and across the key
    /// counts where MLX's one-row kernel changes.
    #[test]
    fn joined_masks_equal_the_rows_own() -> Result<()> {
        use crate::gdn::inv_sqrt;
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::mlx_rs::ops::{le, logical_and};
        use mtplx_mlx::mlx_rs::random;
        use mtplx_mlx::narrow;
        for (start, rows) in [(40, 4), (40, 7), (1018, 8), (2052, 4), (4094, 3), (8189, 8)] {
            let seed = u64::try_from(start).map_err(|_| Error::Config(format!("start {start}")))?;
            let total = start + rows;
            let q = bf16_normal(&[1, rows, 16, 256], 1000 + seed)?.transpose_axes(&[0, 2, 1, 3])?;
            let keys = bf16_normal(&[1, 2, total, 256], 2000 + seed)?;
            let values = bf16_normal(&[1, 2, total, 256], 3000 + seed)?;
            let kept = random::uniform::<_, f32>(
                0.0,
                1.0,
                &[1, 1, rows, total],
                Some(&random::key(seed)?),
            )?
            .gt(Array::from_f32(0.5))?;
            let last = arange::<_, i32>(start, total, 1)?.reshape(&[1, 1, rows, 1])?;
            let joined = logical_and(&kept, &le(&arange::<_, i32>(0, total, 1)?, &last)?)?;
            let each: Vec<Option<Array>> = (0..rows)
                .map(|row| Some(joined.index((.., .., row..row + 1, ..=start + row))))
                .collect();
            let scale = narrow(inv_sqrt(256));
            let once = super::joined_attention(&q, (&keys, &values), &joined, scale, start, 8)?;
            let per_row =
                super::per_row_attention(&q, &keys, &values, scale, start, rows, Some(&each))?;
            assert!(once.eq_exact(&per_row)?, "start {start}, {rows} rows");
        }
        Ok(())
    }

    /// [`super::grouped_attention`] over a GQA verify call's inputs, at the
    /// call's GQA factor: the per-group path the lane replaces, for the
    /// lane's timing instrument.
    pub(crate) fn grouped(call: &crate::gqa_verify::VerifyCall) -> Result<Array> {
        let rows = call.q.shape()[2];
        let gqa = call.q.shape()[1] / call.keys.shape()[1];
        super::grouped_attention(
            call.q,
            call.keys,
            call.values,
            call.scale,
            call.start..call.start + rows,
            gqa,
            call.row_masks,
        )
    }

    /// A row-stable verify through the GQA verify lane gives the per-group
    /// path's outputs bit for bit, on the Quality pack's attention shapes
    /// (GQA 8, heads of 256): 3, 5 and 8 rows after histories that put the
    /// rows on MLX's 1-pass kernel, across its 1,024-key switch to the 2-pass
    /// kernel, and on the 2-pass kernel; the lane serves every call.
    #[test]
    fn gqa_lane_verify_equals_grouped_verify() -> Result<()> {
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::gqa_verify::{GqaVerifySdpa, stats};
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::RowStable;
        let layer = quality(true)?;
        let rope = Rope::new(10_000_000.0, "default", 64)?.tabled(true);
        for (history, seed) in [(61, 700u64), (1019, 710), (2040, 720)] {
            let prompt = bf16_normal(&[1, history, HIDDEN], seed)?;
            let mut lane = KvCache::default();
            let mut grouped = KvCache::default();
            layer.forward(&prompt, &rope, &mut lane)?;
            layer.forward(&prompt, &rope, &mut grouped)?;
            for (rows, step) in [(3, 1u64), (5, 2), (8, 3)] {
                let x = bf16_normal(&[1, rows, HIDDEN], seed + step)?;
                let before = stats().calls;
                let got = {
                    let _lane = GqaVerifySdpa::force(true);
                    let _row_stable = RowStable::enter();
                    layer.forward(&x, &rope, &mut lane)?
                };
                assert!(
                    stats().calls > before,
                    "history {history}, {rows} rows: not served"
                );
                let want = {
                    let _lane = GqaVerifySdpa::force(false);
                    let _row_stable = RowStable::enter();
                    layer.forward(&x, &rope, &mut grouped)?
                };
                assert!(same_bits(&got, &want)?, "history {history}, {rows} rows");
            }
        }
        Ok(())
    }

    /// With QSA's per-row masks (rows past the indexer's budget, and rows
    /// crossing into it), a row-stable verify through the lane gives the
    /// per-group path's outputs bit for bit. Outside `RowStable` QSA hands
    /// the rows one selection mask, which the lane leaves alone.
    #[test]
    fn gqa_lane_keeps_qsa_row_masks() -> Result<()> {
        use crate::gqa_verify::GqaVerifySdpa;
        use crate::qsa::tests::{bf16_normal, rope};
        use mtplx_mlx::RowStable;
        let attention = sparse_attention()?;
        let rope = rope()?;
        for (history, rows, seed, row_stable) in
            [(14, 6, 90u64, true), (40, 3, 92, true), (40, 4, 94, false)]
        {
            let prompt = bf16_normal(&[1, history, 256], seed)?;
            let x = bf16_normal(&[1, rows, 256], seed + 1)?;
            let mut outs = Vec::new();
            for on in [true, false] {
                let mut cache = KvCache::default();
                attention.forward(&prompt, &rope, &mut cache)?;
                let _lane = GqaVerifySdpa::force(on);
                let _row_stable = row_stable.then(RowStable::enter);
                outs.push(attention.forward(&x, &rope, &mut cache)?);
            }
            assert!(
                outs[0].eq_exact(&outs[1])?,
                "{history}+{rows}, row-stable {row_stable}"
            );
        }
        Ok(())
    }

    /// [`quality`] with an indexer over its hidden state (`block_topk`
    /// blocks, Qwen4's 4 heads of 128 and blocks of 4) and S-Mode's INT8 KV
    /// lane on (`lane`) or off.
    fn quality_qsa(block_topk: i32, lane: bool) -> Result<super::Attention> {
        use crate::glue::tests::HIDDEN;
        use crate::qsa::QsaIndexer;
        use crate::qsa::tests::projection;
        let mut attention = quality(true)?;
        attention.indexer = Some(QsaIndexer::for_test(
            projection(5 * 128, HIDDEN, 3)?,
            block_topk,
        )?);
        attention.kv8 = lane.then_some(crate::kv_int8::Settings { nontemporal: None });
        Ok(attention)
    }

    /// A cache after a prompt of `rows` rows, prefilled outside the lane in
    /// chunks of up to 2,048 rows, as the engine prefills.
    fn prefilled(attention: &super::Attention, rope: &Rope, prompt: &Array) -> Result<KvCache> {
        let mut cache = KvCache::default();
        let rows = prompt.shape()[1];
        let mut start = 0;
        while start < rows {
            let chunk = 2048.min(rows - start);
            attention.forward(&prompt.index((.., start..start + chunk)), rope, &mut cache)?;
            start += chunk;
        }
        Ok(cache)
    }

    /// With the INT8 lane on, forwards it may not serve (outside
    /// [`crate::kv_int8::Serving`], a prefill's) and ones it declines (17
    /// rows) give the stock layer's bits, and leave the mirror alone; a
    /// served decode fills the mirror to the cache's rows.
    #[test]
    fn int8_lane_off_keeps_the_stock_bits() -> Result<()> {
        use crate::glue::tests::HIDDEN;
        use crate::kv_int8::{self, Serving};
        use crate::qsa::tests::{bf16_normal, rope};
        let (stock, lane) = (quality_qsa(512, false)?, quality_qsa(512, true)?);
        let rope = rope()?;
        let prompt = bf16_normal(&[1, 2100, HIDDEN], 110)?;
        let (mut stock_cache, mut lane_cache) = (
            prefilled(&stock, &rope, &prompt)?,
            prefilled(&lane, &rope, &prompt)?,
        );
        assert!(lane_cache.int8.is_empty());
        let x = bf16_normal(&[1, 17, HIDDEN], 111)?;
        let want = stock.forward(&x.index((.., ..1)), &rope, &mut stock_cache)?;
        let got = lane.forward(&x.index((.., ..1)), &rope, &mut lane_cache)?;
        assert!(got.eq_exact(&want)?, "a forward outside the serving scope");
        assert!(lane_cache.int8.is_empty());
        let declines = kv_int8::counts().declines;
        let _serving = Serving::enter(true);
        let want = stock.forward(&x, &rope, &mut stock_cache)?;
        let got = lane.forward(&x, &rope, &mut lane_cache)?;
        assert!(got.eq_exact(&want)?, "a declined forward");
        assert!(lane_cache.int8.is_empty());
        assert!(kv_int8::counts().declines > declines);
        let tokens = kv_int8::counts().tokens;
        lane.forward(&bf16_normal(&[1, 1, HIDDEN], 112)?, &rope, &mut lane_cache)?
            .eval()?;
        assert_eq!(lane_cache.int8.len(), lane_cache.offset);
        assert!(kv_int8::counts().tokens > tokens);
        Ok(())
    }

    /// Under row-stable mode with the INT8 lane serving, a verify gives each
    /// row the output of a one-token decode at its position, bit for bit:
    /// rows crossing from the dense regime into the selected one (each row its
    /// own call), rows all past it (one token launch at a one-row call's
    /// split count), and rows all dense.
    #[test]
    fn int8_row_stable_verify_rows_equal_stepped_decodes() -> Result<()> {
        use crate::glue::tests::HIDDEN;
        use crate::kv_int8::Serving;
        use crate::qsa::tests::{bf16_normal, rope};
        use mtplx_mlx::RowStable;
        let attention = quality_qsa(512, true)?;
        let rope = rope()?;
        for (history, rows, seed) in [(2040, 16, 120), (4096, 8, 122), (1000, 4, 124)] {
            let prompt = bf16_normal(&[1, history, HIDDEN], seed)?;
            let x = bf16_normal(&[1, rows, HIDDEN], seed + 1)?;
            let mut verify = prefilled(&attention, &rope, &prompt)?;
            let mut stepped = prefilled(&attention, &rope, &prompt)?;
            let _serving = Serving::enter(true);
            let together = {
                let _row_stable = RowStable::enter();
                attention.forward(&x, &rope, &mut verify)?
            };
            for row in 0..rows {
                let alone = attention.forward(&x.index((.., row..row + 1)), &rope, &mut stepped)?;
                assert!(
                    together.index((.., row..row + 1)).eq_exact(&alone)?,
                    "{history}+{rows}: row {row}"
                );
            }
            assert_eq!(verify.int8.len(), stepped.int8.len());
        }
        Ok(())
    }

    /// With the INT8 lane serving, lanes of different histories (dense and
    /// selected) stepped as one lanes forward give each lane its own
    /// forward's output, bit for bit: a decode round and a row-stable verify
    /// round.
    #[test]
    fn int8_lanes_equal_each_lanes_own_forward() -> Result<()> {
        use crate::glue::tests::HIDDEN;
        use crate::kv_int8::Serving;
        use crate::qsa::tests::{bf16_normal, rope};
        use mtplx_mlx::RowStable;
        let attention = quality_qsa(512, true)?;
        let rope = rope()?;
        let histories = [2100, 1500, 2060];
        let fill = || -> Result<Vec<KvCache>> {
            histories
                .iter()
                .zip(130u64..)
                .map(|(&rows, seed)| {
                    prefilled(&attention, &rope, &bf16_normal(&[1, rows, HIDDEN], seed)?)
                })
                .collect()
        };
        let (mut solo, mut lanes) = (fill()?, fill()?);
        let _serving = Serving::enter(true);
        for (rows, row_stable, seed) in [(1, false, 140), (3, true, 141)] {
            let x = bf16_normal(&[3, rows, HIDDEN], seed)?;
            let together = {
                let _row_stable = RowStable::enter();
                let mut caches: Vec<&mut KvCache> = lanes.iter_mut().collect();
                attention.forward_lanes(&x, &rope, &mut caches)?
            };
            for (lane, cache) in (0i32..).zip(solo.iter_mut()) {
                let alone = {
                    let _row_stable = row_stable.then(RowStable::enter);
                    attention.forward(&x.index(lane..lane + 1), &rope, cache)?
                };
                assert!(
                    together.index(lane..lane + 1).eq_exact(&alone)?,
                    "lane {lane}, {rows} rows"
                );
            }
        }
        Ok(())
    }

    /// A served verify trimmed back (its mirror cut with the cache) decodes
    /// as a cache restored over the same buffers, whose mirror the decode
    /// rebuilds: the same output and mirror rows, bit for bit.
    #[test]
    fn int8_trimmed_cache_decodes_as_a_restored_one() -> Result<()> {
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::kv_int8::Serving;
        use crate::qsa::QsaCache;
        use crate::qsa::tests::{bf16_normal, rope};
        let attention = quality_qsa(512, true)?;
        let rope = rope()?;
        let mut cache = prefilled(&attention, &rope, &bf16_normal(&[1, 2100, HIDDEN], 150)?)?;
        let _serving = Serving::enter(true);
        attention
            .forward(&bf16_normal(&[1, 8, HIDDEN], 151)?, &rope, &mut cache)?
            .eval()?;
        assert_eq!(cache.int8.len(), 2108);
        assert_eq!(cache.trim(5), 5);
        assert_eq!(cache.int8.len(), 2103);
        let (raw, pooled, pooled_len) = cache.qsa.buffers();
        let mut restored = KvCache {
            keys: cache.keys.clone(),
            values: cache.values.clone(),
            offset: cache.offset,
            qsa: QsaCache::from_buffers(raw.cloned(), pooled.cloned(), pooled_len),
            int8: crate::kv_int8::Mirror::new(),
            vision: None,
            ..Default::default()
        };
        let x = bf16_normal(&[1, 1, HIDDEN], 152)?;
        let trimmed = attention.forward(&x, &rope, &mut cache)?;
        let rebuilt = attention.forward(&x, &rope, &mut restored)?;
        assert!(trimmed.eq_exact(&rebuilt)?);
        assert_eq!(cache.int8.len(), restored.int8.len());
        let rows = cache.int8.len();
        for (a, b) in cache.int8.arrays().zip(restored.int8.arrays()) {
            assert!(same_bits(&a.index((.., ..rows)), &b.index((.., ..rows)))?);
        }
        Ok(())
    }

    /// The layer's output with the INT8 lane against the stock layer's over
    /// the same caches: dense decodes and verifies, and selected ones.
    #[test]
    fn int8_layer_error_against_the_stock_layer() -> Result<()> {
        use crate::glue::tests::HIDDEN;
        use crate::kv_int8::Serving;
        use crate::kv_int8::tests::gap;
        use crate::qsa::tests::{bf16_normal, rope};
        let (stock, lane) = (quality_qsa(512, false)?, quality_qsa(512, true)?);
        let rope = rope()?;
        for (history, seed) in [(1500, 160), (3000, 170)] {
            let prompt = bf16_normal(&[1, history, HIDDEN], seed)?;
            let (mut stock_cache, mut lane_cache) = (
                prefilled(&stock, &rope, &prompt)?,
                prefilled(&lane, &rope, &prompt)?,
            );
            let _serving = Serving::enter(true);
            for rows in [1, 4, 8] {
                let x = bf16_normal(&[1, rows, HIDDEN], seed + u64::try_from(rows).unwrap_or(0))?;
                let want = stock.forward(&x, &rope, &mut stock_cache)?;
                let got = lane.forward(&x, &rope, &mut lane_cache)?;
                let gap = gap(&got, &want)?;
                println!(
                    "layer at {history}+{rows}: lane vs stock max abs {:.2e} (rel {:.2e}, L2 {:.2e})",
                    gap.max_abs, gap.max_rel, gap.rel_l2
                );
                assert!(gap.rel_l2 < 0.05, "{gap:?}");
            }
        }
        Ok(())
    }

    /// A fixed-capacity write scatters the new rows at the moving position
    /// into the same buffers the positional slice update leaves.
    #[test]
    fn fixed_kv_scatter_matches_the_positional_slice_update() -> Result<()> {
        use crate::qsa::tests::bf16_normal;
        let shape = [1, 2, 16];
        let mut seed = 610_u64;
        for (capacity, rows, start) in [(64_i32, 4_i32, 12_i32), (256, 2, 250), (256, 4, 0)] {
            seed += 1;
            let base_k = bf16_normal(&[1, shape[1], capacity, shape[2]], seed)?;
            seed += 1;
            let base_v = bf16_normal(&[1, shape[1], capacity, shape[2]], seed)?;
            seed += 1;
            let new_k = bf16_normal(&[1, shape[1], rows, shape[2]], seed)?;
            seed += 1;
            let new_v = bf16_normal(&[1, shape[1], rows, shape[2]], seed)?;
            let mut normal = KvCache {
                keys: Some(base_k.clone()),
                values: Some(base_v.clone()),
                offset: start,
                ..Default::default()
            };
            let mut fixed = KvCache {
                keys: Some(base_k),
                values: Some(base_v),
                offset: start,
                fixed: Some(Array::from_slice(&[start], &[1])),
                ..Default::default()
            };
            normal.update_and_fetch(&new_k, &new_v)?;
            let (fixed_k, fixed_v) = fixed.update_and_fetch(&new_k, &new_v)?;
            let normal_k = normal
                .keys
                .as_ref()
                .ok_or_else(|| Error::Config("the normal cache lost its keys".into()))?;
            let normal_v = normal
                .values
                .as_ref()
                .ok_or_else(|| Error::Config("the normal cache lost its values".into()))?;
            assert!(
                fixed_k.eq_exact(normal_k)?,
                "capacity {capacity}, rows {rows}, start {start}: keys"
            );
            assert!(
                fixed_v.eq_exact(normal_v)?,
                "capacity {capacity}, rows {rows}, start {start}: values"
            );
            assert_eq!(fixed.offset, normal.offset);
        }
        Ok(())
    }

    /// A fixed-capacity dense verify, with the indexer cache left alone and
    /// the position as a dynamic input, gives the stock dense path's bits
    /// while its KV buffers keep the reservation's shape.
    #[test]
    fn fixed_dense_attention_matches_the_stock_dense_path() -> Result<()> {
        use crate::glue::tests::HIDDEN;
        use crate::qsa::tests::{bf16_normal, rope};
        let _dense = crate::qsa_dense::Force::enter(true);
        let attention = quality_qsa(512, false)?;
        let rope = rope()?;
        let prompt = bf16_normal(&[1, 60, HIDDEN], 321)?;
        let (mut control, mut fixed) = (
            prefilled(&attention, &rope, &prompt)?,
            prefilled(&attention, &rope, &prompt)?,
        );
        fixed.reserve(256)?;
        fixed.skip_qsa = true;
        for start in [60_i32, 64, 68] {
            let x = bf16_normal(&[1, 4, HIDDEN], 400 + u64::from(start as u32))?;
            let want = attention.forward(&x, &rope, &mut control)?;
            fixed.fixed = Some(Array::from_slice(&[start], &[1]));
            let got = attention.forward(&x, &rope, &mut fixed)?;
            assert!(got.eq_exact(&want)?, "fixed attention at {start}");
            let (control_keys, fixed_keys) = (
                control
                    .keys
                    .as_ref()
                    .ok_or_else(|| Error::Config("the control lost its keys".into()))?,
                fixed
                    .keys
                    .as_ref()
                    .ok_or_else(|| Error::Config("the fixed cache lost its keys".into()))?,
            );
            assert!(control_keys.eq_exact(fixed_keys)?, "keys at {start}");
            let (control_values, fixed_values) = (
                control
                    .values
                    .as_ref()
                    .ok_or_else(|| Error::Config("the control lost its values".into()))?,
                fixed
                    .values
                    .as_ref()
                    .ok_or_else(|| Error::Config("the fixed cache lost its values".into()))?,
            );
            assert!(control_values.eq_exact(fixed_values)?, "values at {start}");
            assert_eq!(control.offset, fixed.offset);
        }
        Ok(())
    }
}
