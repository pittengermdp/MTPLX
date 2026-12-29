//! The pack's `DFlash2` block drafter (`block_drafter/`): `BlockDrafter` of
//! `mtplx/block_draft/model.py` on its plain-op path, quantized at load as
//! `load_or_cached_block_drafter` does (affine, 4 bits, 64 columns a group, the
//! gated convolutions and the selector left in BF16).
//!
//! The drafter reads five taps of the trunk at every committed position (each
//! tap is the mixed attention input of the layer after a tap layer), keeps a
//! key/value ring of them per drafter layer, and proposes a block from the
//! last emitted token (the anchor) and seven `<|MASK|>` tokens: five layers of
//! attention over the ring and the block, each sublayer wrapped in a gated
//! causal convolution, then the trunk's `lm_head` on the seven mask rows, the
//! top 16 candidates of each row, a pairwise selector that rescores every
//! candidate after every candidate of the row before, and a greedy walk over
//! that table. The drafter decides only how many tokens a round verifies:
//! every emitted token is still a trunk argmax.
//!
//! On a GPU with tensor units the layers run by Python's kernels ([`crate::block_kernels`]), and the rows are scored
//! on the reduced vocabulary ([`crate::draft_vocab`]), as production Python does both.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use mtplx_mlx::mlx_rs::fast::{
    ScaledDotProductAttentionMask, rms_norm, rope, scaled_dot_product_attention,
};
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, take_along_axis, take_axis};
use mtplx_mlx::mlx_rs::ops::{
    QuantizationMode, QuantizeOptions, arange, argpartition_axis, broadcast_to, concatenate, le,
    lt, matmul, quantize, zeros_dtype,
};
use mtplx_mlx::mlx_rs::transforms::{async_eval, eval};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{DenseLinear, QuantizedLinear, narrow, silu};
use serde::Deserialize;

use crate::attention::KvCache;
use crate::block_kernels::{Context, HEAD_DIM, Shape};
use crate::fused::Fused;
use crate::gdn::inv_sqrt;
use crate::glue::Joinable;
use crate::kv_int8::Mirror;
use crate::launch_ahead::{LaunchAhead, launches_after};
use crate::model::NamedArray;
use crate::qsa::QsaCache;
use crate::ranked::{self, Law};
use crate::{Error, Result};

/// Bits of the drafter's quantized projections (`MTPLX_BLOCK_DRAFTER_BITS`
/// default).
const QUANT_BITS: i32 = 4;
/// Columns per quantization group (`MTPLX_BLOCK_DRAFTER_GROUP_SIZE` default).
const QUANT_GROUP: i32 = 64;

/// `block_drafter/config.json`, the fields the drafter reads.
#[derive(Debug, Clone, Deserialize)]
struct RawConfig {
    hidden_size: i32,
    num_hidden_layers: usize,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    rms_norm_eps: f64,
    rope_theta: f64,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    #[serde(default)]
    sliding_window: Option<i32>,
    layer_types: Vec<String>,
    #[serde(default)]
    is_causal: Option<bool>,
    dflash_config: DflashConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct DflashConfig {
    block_size: usize,
    target_layer_ids: Vec<usize>,
    mask_token_id: i64,
    conv_kernel_size: i32,
    conv_group_size: i32,
    selector_top_k: i32,
    #[serde(default)]
    output_multiplier: Option<f64>,
    #[serde(default)]
    final_logit_softcapping: Option<f64>,
    #[serde(default)]
    projector_type: Option<String>,
}

/// The drafter's shape, from its config.
#[derive(Debug, Clone)]
pub struct BlockSpec {
    /// Rows a proposal block has: the anchor and `block_size - 1` masks.
    pub block_size: usize,
    /// Trunk layers whose next layer's attention input is a tap, in order.
    pub tap_layers: Vec<usize>,
    /// The `<|MASK|>` token id.
    pub mask_token: i64,
    /// The drafter's width, which must be the trunk's.
    pub(crate) hidden: i32,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    eps: f32,
    rope_base: f32,
    /// Each layer's attention window (`None` attends to the whole ring).
    windows: Vec<Option<i32>>,
    conv_kernel: i32,
    conv_group: i32,
    top_k: i32,
}

impl BlockSpec {
    fn read(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        let raw: RawConfig = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let d = &raw.dflash_config;
        let unsupported =
            |what: &str| Err(Error::Unsupported(format!("a block drafter with {what}")));
        if raw.is_causal == Some(false) {
            return unsupported("non-causal blocks");
        }
        if raw
            .partial_rotary_factor
            .is_some_and(|f| (f - 1.0).abs() > f64::EPSILON)
        {
            return unsupported("partial RoPE");
        }
        if d.output_multiplier
            .is_some_and(|m| (m - 1.0).abs() > f64::EPSILON)
            || d.final_logit_softcapping.is_some()
            || d.projector_type.is_some()
        {
            return unsupported("an output multiplier, softcap or projector");
        }
        if raw.layer_types.len() != raw.num_hidden_layers {
            return Err(Error::Config(format!(
                "{}: {} layer types for {} layers",
                path.display(),
                raw.layer_types.len(),
                raw.num_hidden_layers
            )));
        }
        let windows = raw
            .layer_types
            .iter()
            .map(|kind| match kind.as_str() {
                "sliding_attention" => raw
                    .sliding_window
                    .map(Some)
                    .ok_or_else(|| Error::Config("a sliding layer without a window".into())),
                "full_attention" => Ok(None),
                other => Err(Error::Unsupported(format!("drafter layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if d.block_size < 2 {
            return Err(Error::Config(format!("block size {}", d.block_size)));
        }
        Ok(Self {
            block_size: d.block_size,
            tap_layers: d.target_layer_ids.clone(),
            mask_token: d.mask_token_id,
            hidden: raw.hidden_size,
            heads: raw.num_attention_heads,
            kv_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            eps: narrow(raw.rms_norm_eps),
            rope_base: narrow(raw.rope_theta),
            windows,
            conv_kernel: d.conv_kernel_size,
            conv_group: d.conv_group_size,
            top_k: d.selector_top_k,
        })
    }

    /// `x.reshape(1, rows, heads, head_dim).transpose(0, 2, 1, 3)`.
    fn split(&self, x: &Array, heads: i32) -> Result<Array> {
        let rows = x.shape()[1];
        Ok(x.reshape(&[1, rows, heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?)
    }

    /// `mx.fast.rope(x, head_dim, traditional=False, base, scale=1.0, offset)`.
    fn rope(&self, x: &Array, position: i32) -> Result<Array> {
        Ok(rope(
            x,
            self.head_dim,
            false,
            self.rope_base,
            1.0,
            position,
            None,
        )?)
    }
}

/// The drafter's tensors by checkpoint name (without a `model.` prefix).
struct Tensors(HashMap<String, Array>);

impl Tensors {
    fn take(&mut self, name: &str) -> Result<Array> {
        self.0
            .remove(name)
            .ok_or_else(|| Error::MissingTensor(format!("block_drafter/{name}")))
    }

    fn dense(&mut self, module: &str) -> Result<DenseLinear> {
        Ok(DenseLinear {
            weight: self.take(&format!("{module}.weight"))?,
        })
    }

    /// The linear at `module`, quantized as `nn.quantize` does it.
    fn quantized(&mut self, module: &str) -> Result<QuantizedLinear> {
        let dense = self.take(&format!("{module}.weight"))?;
        let (weight, scales, biases) = quantize(
            &dense,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(QUANT_GROUP),
                bits: Some(QUANT_BITS),
            },
        )?;
        let biases = biases.ok_or_else(|| Error::Config(format!("{module}: no affine biases")))?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases,
            group_size: QUANT_GROUP,
            bits: QUANT_BITS,
        })
    }
}

/// `parts` joined along their outputs, and each part as its rows of the joined one.
fn joined<const N: usize>(
    parts: [QuantizedLinear; N],
) -> Result<(QuantizedLinear, [QuantizedLinear; N])> {
    let whole = QuantizedLinear::join(&parts)?
        .ok_or_else(|| Error::Config("drafter projections of several layouts".into()))?;
    let mut start = 0;
    let views = parts.map(|part| {
        let stop = start + part.outputs();
        let view = whole.rows(start, stop);
        start = stop;
        view
    });
    Ok((whole, views))
}

/// `_ContextAttention`: grouped-query attention over the ring and the block.
struct DraftAttention {
    /// The three input projections in one, and the last two; the three below are its rows.
    qkv: QuantizedLinear,
    kv: QuantizedLinear,
    q_proj: QuantizedLinear,
    k_proj: QuantizedLinear,
    v_proj: QuantizedLinear,
    o_proj: QuantizedLinear,
    q_norm: Array,
    k_norm: Array,
}

impl DraftAttention {
    /// `key_value(x, position)`: normed, roped keys and the values `[1,
    /// kv_heads, rows, head_dim]`.
    fn key_value(&self, spec: &BlockSpec, x: &Array, position: i32) -> Result<(Array, Array)> {
        let keys = spec.split(&self.k_proj.forward(x)?, spec.kv_heads)?;
        let keys = spec.rope(&rms_norm(&keys, Some(&self.k_norm), spec.eps)?, position)?;
        let values = spec.split(&self.v_proj.forward(x)?, spec.kv_heads)?;
        Ok((keys, values))
    }

    /// [`DraftAttention::key_value`] from the joined projection, in two launches.
    fn key_value_fused(&self, shape: &Shape, x: &Array, position: i32) -> Result<(Array, Array)> {
        shape.context_rows(&self.kv.forward(x)?, &self.k_norm, position)
    }

    /// The block's rows over `context` and themselves, in five launches.
    fn forward_fused(&self, shape: &Shape, x: &Array, context: Context<'_>) -> Result<Array> {
        let norms = [&self.q_norm, &self.k_norm];
        let own = shape.block_rows(&self.qkv.forward(x)?, norms, context.end)?;
        Ok(self.o_proj.forward(&shape.attend(&own, context)?)?)
    }

    fn forward(
        &self,
        spec: &BlockSpec,
        x: &Array,
        context: Option<&(Array, Array)>,
        position: i32,
        mask: &Array,
    ) -> Result<Array> {
        let rows = x.shape()[1];
        let queries = spec.split(&self.q_proj.forward(x)?, spec.heads)?;
        let queries = spec.rope(&rms_norm(&queries, Some(&self.q_norm), spec.eps)?, position)?;
        let (mut keys, mut values) = self.key_value(spec, x, position)?;
        if let Some((context_keys, context_values)) = context {
            keys = concatenate(&[context_keys, &keys], 2)?;
            values = concatenate(&[context_values, &values], 2)?;
        }
        let out = scaled_dot_product_attention(
            &queries,
            &keys,
            &values,
            narrow(inv_sqrt(spec.head_dim)),
            ScaledDotProductAttentionMask::Array(mask),
            None,
        )?;
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[1, rows, -1])?;
        Ok(self.o_proj.forward(&out)?)
    }
}

/// `_GatedConv`: a causal convolution over the block's rows on both sides of
/// a sublayer, with a learned per-channel kernel plus one predicted from the
/// sublayer's input and shared by each group of channels.
struct GatedConv {
    /// `[2 sides, kernel, width]`.
    base: Array,
    dynamic: DenseLinear,
}

impl GatedConv {
    /// `kernels(x)`: `[rows, 2, kernel, width / group]`.
    fn kernels(&self, spec: &BlockSpec, x: &Array) -> Result<Array> {
        let (rows, width) = (x.shape()[1], x.shape()[2]);
        Ok(self.dynamic.forward(x)?.reshape(&[
            rows,
            2,
            spec.conv_kernel,
            width / spec.conv_group,
        ])?)
    }

    /// `convolve(x, kernels, side)`: `sum_o (base[side, o] + per_channel) *
    /// x[t - o]`, each product in the stream dtype, summed in f32.
    fn convolve(&self, spec: &BlockSpec, x: &Array, kernels: &Array, side: i32) -> Result<Array> {
        let (rows, width) = (x.shape()[1], x.shape()[2]);
        let mut sum: Option<Array> = None;
        for offset in 0..spec.conv_kernel {
            let shifted = if offset == 0 {
                x.clone()
            } else if offset >= rows {
                zeros_dtype(x.shape(), x.dtype())?
            } else {
                let pad = zeros_dtype(&[1, offset, width], x.dtype())?;
                concatenate(&[&pad, &x.index((.., ..rows - offset, ..))], 1)?
            };
            // `mx.repeat(kernels[:, side, offset], group, axis=-1)`.
            let per_group = kernels.index((.., side, offset, ..));
            let groups = per_group.shape()[1];
            let per_channel =
                broadcast_to(per_group.expand_dims(-1)?, &[rows, groups, spec.conv_group])?
                    .reshape(&[rows, width])?;
            let weight = self.base.index((side, offset, ..)).add(&per_channel)?;
            let term = weight.multiply(&shifted)?.as_dtype(Dtype::Float32)?;
            sum = Some(match sum {
                Some(acc) => acc.add(&term)?,
                None => term,
            });
        }
        let sum = sum.ok_or_else(|| Error::Config("a convolution kernel of 0".into()))?;
        Ok(sum.as_dtype(x.dtype())?)
    }
}

/// `_DrafterLayer`.
struct DraftLayer {
    attn: DraftAttention,
    /// The gate and up projections in one; the two below are its rows.
    gate_up: QuantizedLinear,
    gate_proj: QuantizedLinear,
    up_proj: QuantizedLinear,
    down_proj: QuantizedLinear,
    input_norm: Array,
    post_norm: Array,
    attention_conv: GatedConv,
    mlp_conv: GatedConv,
}

impl DraftLayer {
    fn load(tensors: &mut Tensors, index: usize) -> Result<Self> {
        let base = format!("layers.{index}");
        let conv = |tensors: &mut Tensors, name: &str| -> Result<GatedConv> {
            Ok(GatedConv {
                base: tensors.take(&format!("{base}.{name}.base_kernel"))?,
                dynamic: tensors.dense(&format!("{base}.{name}.kernel_projection"))?,
            })
        };
        let (qkv, [q_proj, k_proj, v_proj]) = joined([
            tensors.quantized(&format!("{base}.self_attn.q_proj"))?,
            tensors.quantized(&format!("{base}.self_attn.k_proj"))?,
            tensors.quantized(&format!("{base}.self_attn.v_proj"))?,
        ])?;
        let (gate_up, [gate_proj, up_proj]) = joined([
            tensors.quantized(&format!("{base}.mlp.gate_proj"))?,
            tensors.quantized(&format!("{base}.mlp.up_proj"))?,
        ])?;
        Ok(Self {
            attn: DraftAttention {
                kv: qkv.rows(q_proj.outputs(), qkv.outputs()),
                qkv,
                q_proj,
                k_proj,
                v_proj,
                o_proj: tensors.quantized(&format!("{base}.self_attn.o_proj"))?,
                q_norm: tensors.take(&format!("{base}.self_attn.q_norm.weight"))?,
                k_norm: tensors.take(&format!("{base}.self_attn.k_norm.weight"))?,
            },
            gate_up,
            gate_proj,
            up_proj,
            down_proj: tensors.quantized(&format!("{base}.mlp.down_proj"))?,
            input_norm: tensors.take(&format!("{base}.input_layernorm.weight"))?,
            post_norm: tensors.take(&format!("{base}.post_attention_layernorm.weight"))?,
            attention_conv: conv(tensors, "attention_conv")?,
            mlp_conv: conv(tensors, "mlp_conv")?,
        })
    }

    /// `_sublayer`: the convolution's side 0, the body, then its side 1, with
    /// kernels predicted from the sublayer's input.
    fn sublayer(
        spec: &BlockSpec,
        conv: &GatedConv,
        x: &Array,
        body: impl FnOnce(&Array) -> Result<Array>,
    ) -> Result<Array> {
        let kernels = conv.kernels(spec, x)?;
        let inner = body(&conv.convolve(spec, x, &kernels, 0)?)?;
        conv.convolve(spec, &inner, &kernels, 1)
    }

    /// [`DraftLayer::forward`] by the drafter's kernels.
    fn forward_fused(
        &self,
        spec: &BlockSpec,
        shape: &Shape,
        x: &Array,
        residual: &Array,
        context: Context<'_>,
    ) -> Result<Array> {
        let conv = &self.attention_conv;
        let kernels = [&conv.base, &conv.kernels(spec, x)?];
        let attended =
            self.attn
                .forward_fused(shape, &shape.convolve(x, kernels, 0, None)?, context)?;
        let h = shape.convolve(&attended, kernels, 1, Some(residual))?;
        let normed = rms_norm(&h, Some(&self.post_norm), spec.eps)?;
        let conv = &self.mlp_conv;
        let kernels = [&conv.base, &conv.kernels(spec, &normed)?];
        let halves = self
            .gate_up
            .forward(&shape.convolve(&normed, kernels, 0, None)?)?;
        let cut = self.gate_proj.outputs();
        let gate = silu(&halves.index((.., .., ..cut)))?;
        let up = halves.index((.., .., cut..));
        let out = self.down_proj.forward(&gate.multiply(&up)?)?;
        shape.convolve(&out, kernels, 1, Some(&h))
    }

    /// `x` is the layer's normed input, `residual` the stream it adds to.
    fn forward(
        &self,
        spec: &BlockSpec,
        x: &Array,
        residual: &Array,
        context: Option<&(Array, Array)>,
        position: i32,
        mask: &Array,
    ) -> Result<Array> {
        let attended = Self::sublayer(spec, &self.attention_conv, x, |y| {
            self.attn.forward(spec, y, context, position, mask)
        })?;
        let h = residual.add(&attended)?;
        let normed = rms_norm(&h, Some(&self.post_norm), spec.eps)?;
        let mlp = Self::sublayer(spec, &self.mlp_conv, &normed, |y| {
            let gate = silu(&self.gate_proj.forward(y)?)?;
            let up = self.up_proj.forward(y)?;
            Ok(self.down_proj.forward(&gate.multiply(&up)?)?)
        })?;
        Ok(h.add(&mlp)?)
    }
}

/// The drafter's context: per drafter layer, the keys and values of every
/// committed position the trunk has tapped, `0 .. end`.
///
/// Python's `ContextRing` drops positions that fall out of the widest window;
/// the trunk's dense attention path serves at most one window of context, so
/// this ring never needs to.
pub struct DraftRing {
    layers: Vec<KvCache>,
    end: i32,
}

impl DraftRing {
    /// Positions observed: the next one is the anchor's.
    #[must_use]
    pub fn end(&self) -> i32 {
        self.end
    }

    /// The drafter's layers the ring holds.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// The arrays the ring holds, to evaluate with a step.
    pub fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.layers
            .iter()
            .flat_map(|kv| [kv.keys.as_ref(), kv.values.as_ref()])
            .flatten()
    }

    /// A ring over the same buffers, for the session bank (no copy; the
    /// first write copies a shared buffer).
    #[must_use]
    pub fn shared(&self) -> Self {
        Self {
            layers: self
                .layers
                .iter()
                .map(|kv| KvCache {
                    keys: kv.keys.clone(),
                    values: kv.values.clone(),
                    offset: kv.offset,
                    qsa: QsaCache::default(),
                    int8: Mirror::new(),
                    vision: None,
                    ..Default::default()
                })
                .collect(),
            end: self.end,
        }
    }

    /// Forget the positions from `end` on (at most [`DraftRing::end`]).
    pub fn trim_to(&mut self, end: i32) {
        let end = end.clamp(0, self.end);
        for kv in &mut self.layers {
            kv.trim(kv.offset - end);
        }
        self.end = end;
    }

    /// The keys and values of the positions below `rows`, by name, for the
    /// SSD tier.
    ///
    /// # Errors
    ///
    /// Fails for `rows` past [`DraftRing::end`].
    pub fn named_arrays(&self, rows: i32) -> Result<Vec<NamedArray>> {
        if rows > self.end || rows < 0 {
            return Err(Error::Config(format!(
                "rows {rows} of a ring of {}",
                self.end
            )));
        }
        let mut out = Vec::new();
        for (index, kv) in self.layers.iter().enumerate() {
            for (field, buffer) in [("keys", &kv.keys), ("values", &kv.values)] {
                if let Some(buffer) = buffer {
                    out.push(NamedArray {
                        name: format!("R{index}.{field}"),
                        array: buffer.index((.., .., ..rows, ..)),
                        token_axis: Some(2),
                    });
                }
            }
        }
        Ok(out)
    }

    /// The ring of `rows` positions from the arrays
    /// [`DraftRing::named_arrays`] gave, for a drafter of `layers` layers.
    ///
    /// # Errors
    ///
    /// Fails for a name that is not such a ring's.
    pub fn from_named_arrays(
        rows: i32,
        layers: usize,
        arrays: BTreeMap<String, Array>,
    ) -> Result<Self> {
        let mut out: Vec<KvCache> = (0..layers).map(|_| KvCache::default()).collect();
        for (name, array) in arrays {
            let parsed = name
                .strip_prefix('R')
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(index, field)| Some((index.parse::<usize>().ok()?, field)));
            let kv = match parsed {
                Some((index, field)) if index < layers => (&mut out[index], field),
                _ => return Err(Error::Config(format!("{name}: not a ring array"))),
            };
            match kv {
                (kv, "keys") => {
                    kv.keys = Some(array);
                    kv.offset = rows;
                }
                (kv, "values") => kv.values = Some(array),
                _ => return Err(Error::Config(format!("{name}: not a ring array"))),
            }
        }
        Ok(Self {
            layers: out,
            end: rows,
        })
    }
}

/// The `DFlash2` drafter's weights.
pub(crate) struct BlockDrafter {
    pub(crate) spec: BlockSpec,
    fc: QuantizedLinear,
    hidden_norm: Array,
    layers: Vec<DraftLayer>,
    norm: Array,
    row_projection: DenseLinear,
    sender_codes: Array,
    candidate_codes: Array,
    dtype: Dtype,
    /// The drafter's kernels' sizes, where this GPU and this drafter fit them.
    kernels: Option<Shape>,
    /// Live bytes of every drafter parameter, the same sum Python prices.
    resident_bytes: u64,
}

impl BlockDrafter {
    /// Load the drafter in `dir` and quantize its projections; every tensor
    /// is resident when this returns.
    pub(crate) fn load(dir: &Path) -> Result<Self> {
        let spec = BlockSpec::read(dir)?;
        let path = dir.join("model.safetensors");
        let loaded = Array::load_safetensors(&path)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let mut tensors = Tensors(
            loaded
                .into_iter()
                .map(|(name, array)| {
                    let name = name
                        .strip_prefix("model.")
                        .map_or(name.clone(), str::to_owned);
                    (name, array)
                })
                .collect(),
        );
        let hidden_norm = tensors.take("hidden_norm.weight")?;
        let dtype = hidden_norm.dtype();
        let layers = (0..spec.windows.len())
            .map(|index| DraftLayer::load(&mut tensors, index))
            .collect::<Result<Vec<_>>>()?;
        let shape = Shape {
            heads: spec.heads,
            kv_heads: spec.kv_heads,
            eps: spec.eps,
            rope_base: spec.rope_base,
            conv_kernel: spec.conv_kernel,
            conv_group: spec.conv_group,
        };
        let fits = mtplx_mlx::tensor_units()
            && dtype == Dtype::Bfloat16
            && shape.serves(spec.head_dim)
            && spec.windows.iter().all(Option::is_some);
        let mut drafter = Self {
            kernels: fits.then_some(shape),
            fc: tensors.quantized("fc")?,
            hidden_norm,
            layers,
            norm: tensors.take("norm.weight")?,
            row_projection: tensors.dense("candidate_selector.hidden_projection")?,
            sender_codes: tensors.take("candidate_selector.predecessor_codebook")?,
            candidate_codes: tensors.take("candidate_selector.successor_codebook")?,
            dtype,
            spec,
            resident_bytes: 0,
        };
        let mut left: Vec<&String> = tensors.0.keys().collect();
        if !left.is_empty() {
            left.sort_unstable();
            return Err(Error::Unsupported(format!(
                "block drafter tensors this port does not read: {left:?}"
            )));
        }
        let resident_bytes = {
            let arrays = drafter.arrays();
            eval(arrays.iter().copied())?;
            arrays
                .iter()
                .map(|array| u64::try_from(array.nbytes()).unwrap_or(u64::MAX))
                .fold(0_u64, u64::saturating_add)
        };
        drafter.resident_bytes = resident_bytes;
        Ok(drafter)
    }

    /// Live parameter bytes after load-time quantization.
    pub(crate) fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut arrays = vec![
            &self.fc.weight,
            &self.fc.scales,
            &self.fc.biases,
            &self.hidden_norm,
            &self.norm,
            &self.row_projection.weight,
            &self.sender_codes,
            &self.candidate_codes,
        ];
        for layer in &self.layers {
            // The fused qkv/gate-up weights own the storage; kv, q_proj,
            // k_proj, v_proj, gate_proj and up_proj are row views into them.
            // Evaluating the owners covers the views, and counting both would
            // double the parameter footprint.
            for q in [
                &layer.attn.qkv,
                &layer.gate_up,
                &layer.attn.o_proj,
                &layer.down_proj,
            ] {
                arrays.extend([&q.weight, &q.scales, &q.biases]);
            }
            arrays.extend([
                &layer.attn.q_norm,
                &layer.attn.k_norm,
                &layer.input_norm,
                &layer.post_norm,
                &layer.attention_conv.base,
                &layer.attention_conv.dynamic.weight,
                &layer.mlp_conv.base,
                &layer.mlp_conv.dynamic.weight,
            ]);
        }
        arrays
    }

    /// The kernels' sizes, while [`Fused::Drafts`] is on and they fit.
    fn kernels(&self) -> Option<&Shape> {
        self.kernels.as_ref().filter(|_| Fused::Drafts.enabled())
    }

    /// The rows a block of `rows` runs with. The attention's kernel is compiled for each row count, so a block gets
    /// up to two more masks, which no row before them sees; without the kernels it runs as it is.
    pub(crate) fn block_rows(&self, rows: usize) -> usize {
        match self.kernels() {
            Some(_) => rows.next_multiple_of(2).max(4).min(self.spec.block_size),
            None => rows,
        }
    }

    /// An empty ring for one generation.
    pub(crate) fn new_ring(&self) -> DraftRing {
        DraftRing {
            layers: self.layers.iter().map(|_| KvCache::default()).collect(),
            end: 0,
        }
    }

    /// `observe`: add the committed positions `position ..` (their taps
    /// `[.., taps * hidden]`, one row each) to `ring`.
    pub(crate) fn observe(&self, ring: &mut DraftRing, taps: &Array, position: i32) -> Result<()> {
        if position != ring.end {
            return Err(Error::Config(format!(
                "observe at {position}; the ring ends at {}",
                ring.end
            )));
        }
        let width = taps.shape().last().copied().unwrap_or(0);
        let taps = taps.reshape(&[1, -1, width])?;
        let taps = if taps.dtype() == self.dtype {
            taps
        } else {
            taps.as_dtype(self.dtype)?
        };
        let rows = taps.shape()[1];
        // `observe` is part of the drafter's own proposal path: Python's
        // `_quantized_linear_call` wraps `fc` and the layer key/value
        // projections here too. The target forward that produced the taps
        // has already finished.
        let _nax_q4 = mtplx_mlx::NaxQ4Draft::enter();
        let context = rms_norm(
            &self.fc.forward(&taps)?,
            Some(&self.hidden_norm),
            self.spec.eps,
        )?;
        // Python's rule: a round's few rows take the kernel, a prompt's many the stock operations.
        let kernels = self
            .kernels()
            .filter(|_| usize::try_from(rows).is_ok_and(|rows| rows <= self.spec.block_size));
        for (layer, kv) in self.layers.iter().zip(&mut ring.layers) {
            let (keys, values) = match kernels {
                Some(shape) => layer.attn.key_value_fused(shape, &context, position)?,
                None => layer.attn.key_value(&self.spec, &context, position)?,
            };
            kv.update_and_fetch(&keys, &values)?;
        }
        ring.end = position + rows;
        Ok(())
    }

    /// The ring keys and values layer `index` reads for a block at
    /// `position`, and its mask `[1, 1, rows, context + rows]` (`_mask`).
    fn context(
        &self,
        index: usize,
        ring: &DraftRing,
        position: i32,
        rows: i32,
    ) -> Result<(Option<(Array, Array)>, Array)> {
        let block = arange::<_, i32>(0, rows, 1)?;
        let sees_block = le(&block.expand_dims(0)?, &block.expand_dims(-1)?)?;
        let kv = &ring.layers[index];
        let window = self.spec.windows[index];
        let held = ring.end;
        let skip = window.map_or(0, |w| (position - (w - 1)).clamp(0, held));
        let (Some(keys), Some(values)) = (kv.keys.as_ref(), kv.values.as_ref()) else {
            return Ok((None, sees_block.expand_dims(0)?.expand_dims(0)?));
        };
        if held - skip <= 0 {
            return Ok((None, sees_block.expand_dims(0)?.expand_dims(0)?));
        }
        let context = (
            keys.index((.., .., skip..held, ..)),
            values.index((.., .., skip..held, ..)),
        );
        let sees_context = match window {
            Some(w) => {
                let row_pos = arange::<_, i32>(position, position + rows, 1)?.expand_dims(-1)?;
                let context_pos = arange::<_, i32>(skip, held, 1)?.expand_dims(0)?;
                lt(&row_pos.subtract(&context_pos)?, Array::from_int(w))?
            }
            None => broadcast_to(Array::from_bool(true), &[rows, held - skip])?,
        };
        let mask = concatenate(&[&sees_context, &sees_block], 1)?;
        Ok((Some(context), mask.expand_dims(0)?.expand_dims(0)?))
    }

    /// The block's final-normed rows after the anchor, `[block_size - 1,
    /// hidden]`, for `embedded` (`[1, block_size, hidden]`, the anchor and
    /// the masks at `ring.end ..`).
    pub(crate) fn rows(&self, ring: &DraftRing, embedded: &Array) -> Result<Array> {
        let position = ring.end;
        let h = if embedded.dtype() == self.dtype {
            embedded.clone()
        } else {
            embedded.as_dtype(self.dtype)?
        };
        let rows = h.shape()[1];
        let first = self
            .layers
            .first()
            .ok_or_else(|| Error::Config("a drafter without layers".into()))?;
        let mut x = rms_norm(&h, Some(&first.input_norm), self.spec.eps)?;
        let mut residual = h;
        let none = zeros_dtype(&[1, self.spec.kv_heads, 1, HEAD_DIM], self.dtype)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let out =
                if let (Some(shape), Some(window)) = (self.kernels(), self.spec.windows[index]) {
                    let kv = &ring.layers[index];
                    let context = Context {
                        keys: kv.keys.as_ref().unwrap_or(&none),
                        values: kv.values.as_ref().unwrap_or(&none),
                        end: position,
                        window,
                    };
                    layer.forward_fused(&self.spec, shape, &x, &residual, context)?
                } else {
                    let (context, mask) = self.context(index, ring, position, rows)?;
                    layer.forward(&self.spec, &x, &residual, context.as_ref(), position, &mask)?
                };
            let next_norm = self
                .layers
                .get(index + 1)
                .map_or(&self.norm, |next| &next.input_norm);
            x = rms_norm(&out, Some(next_norm), self.spec.eps)?;
            residual = out;
            if launches_after(index, self.layers.len(), LaunchAhead::layers()) {
                async_eval([&x, &residual])?;
            }
        }
        Ok(x.index((0, 1..)))
    }

    /// The pairwise selection after the head scored the rows: the top
    /// candidates of each row, the transition table `[n, K, K]`, and the greedy
    /// walk over it from `anchor`; return the `n` drafts.
    pub(crate) fn select(&self, scored: &Scored<'_>, anchor: i64) -> Result<Vec<i64>> {
        let (candidates, table, width) = self.transitions(scored, anchor)?;
        Ok(walk(
            candidates.as_slice::<u32>(),
            table.as_slice::<f32>(),
            width,
        ))
    }

    /// The same proposal walked by sampling instead of by argmax, as
    /// `mtplx/block_draft/chain.py`'s `draft_chain`: each row's `K` transition
    /// scores become a distribution `q` under the draft temperature, the drawn
    /// candidate is the draft, and its position is the next row's sender.
    /// Return the drafts and one `q` row per draft, which is what a chain
    /// round prices its acceptance ratio and its residual against.
    ///
    /// `uniform` is the caller's random stream, one value in [0, 1) per draw.
    pub(crate) fn select_sampled(
        &self,
        scored: &Scored<'_>,
        anchor: i64,
        temperature: f64,
        uniform: &mut dyn FnMut() -> f64,
    ) -> Result<(Vec<i64>, Vec<DraftRow>)> {
        let (candidates, table, width) = self.transitions(scored, anchor)?;
        Ok(walk_sampled(
            candidates.as_slice::<u32>(),
            table.as_slice::<f32>(),
            width,
            temperature,
            uniform,
        ))
    }

    /// The tokens of each row's best `K` logits `[n, K]`, uint32, and those logits, float32.
    fn candidates(&self, scored: &Scored<'_>) -> Result<(Array, Array)> {
        let k = self.spec.top_k;
        let logits = &scored.logits;
        if self.kernels().is_some() && ranked::serves(logits.shape()[1], k) {
            let law = Law {
                temperature: 1.0,
                top_p: 1.0,
                top_k: k,
            };
            // The launch's own draw is not read.
            let unread = vec![0.0; usize::try_from(logits.shape()[0]).unwrap_or(0)];
            let read = ranked::rank(logits, scored.tokens, law, &unread)?;
            return Ok((read.ids, read.scaled));
        }
        let places = argpartition_axis(logits.as_dtype(Dtype::Float32)?.negative()?, k - 1, -1)?
            .index((.., ..k));
        let unary = take_along_axis(logits, &places, -1)?.as_dtype(Dtype::Float32)?;
        Ok(match scored.tokens {
            Some(tokens) => (take_axis(tokens, &places, 0)?, unary),
            None => (places, unary),
        })
    }

    /// The candidate ids and the `[n, K, K]` transition table, both evaluated.
    fn transitions(&self, scored: &Scored<'_>, anchor: i64) -> Result<(Array, Array, usize)> {
        let k = self.spec.top_k;
        let (candidates, unary) = self.candidates(scored)?;
        let n = candidates.shape()[0];
        let anchor =
            u32::try_from(anchor).map_err(|_| Error::Config(format!("anchor {anchor}")))?;
        let width = usize::try_from(k).map_err(|_| Error::Config(format!("top {k}")))?;
        let anchor_row = Array::from_slice(&vec![anchor; width], &[1, k]);
        let senders = concatenate(&[&anchor_row, &candidates.index((..n - 1, ..))], 0)?;
        let projected = self.row_projection.forward(&scored.rows)?;
        let senders_side =
            take_axis(&self.sender_codes, &senders, 0)?.multiply(projected.expand_dims(1)?)?;
        let candidate_side = take_axis(&self.candidate_codes, &candidates, 0)?.swap_axes(1, 2)?;
        let pair = matmul(&senders_side, &candidate_side)?;
        let table = unary
            .expand_dims(1)?
            .add(pair.as_dtype(Dtype::Float32)?)?
            .contiguous()?;
        let candidates = candidates.contiguous()?;
        eval([&candidates, &table])?;
        Ok((candidates, table, width))
    }
}

/// A block's rows after the anchor, scored.
pub(crate) struct Scored<'a> {
    /// The rows the head read, `[n, hidden]`.
    pub(crate) rows: Array,
    /// Their logits `[n, width]`.
    pub(crate) logits: Array,
    /// The token of each logit, `[width]`; its own place without one.
    pub(crate) tokens: Option<&'a Array>,
}

/// One drafted row's proposal distribution: the candidate ids and their mass
/// under the drafter's transition scores. A chain round needs both — the ratio
/// `min(1, p/q)` for the token actually drafted, and `q` itself to build the
/// residual `max(p - q, 0)` when it rejects.
pub struct DraftRow {
    ids: Vec<u32>,
    probs: Vec<f64>,
}

impl DraftRow {
    /// A row whose `probs` already sum to one. The drafter builds its own
    /// through [`DraftRow::from_scores`]; this is for a caller that has a `q`
    /// from elsewhere — a gate replaying a recorded round, say.
    #[must_use]
    pub fn from_probs(ids: Vec<u32>, probs: Vec<f64>) -> Self {
        Self { ids, probs }
    }

    /// One drafted row's `q`: the candidates' transition scores under the draft
    /// temperature, which is `mtplx/block_draft/chain.py`'s
    /// `softmax(table[row, sender], temperature)` and nothing more for a
    /// pairwise drafter.
    #[must_use]
    pub fn from_scores(ids: &[u32], scores: &[f32], temperature: f64) -> Self {
        let temperature = temperature.max(f64::MIN_POSITIVE);
        let scaled: Vec<f64> = scores.iter().map(|&s| f64::from(s) / temperature).collect();
        let max = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp: Vec<f64> = scaled.iter().map(|&s| (s - max).exp()).collect();
        let total: f64 = exp.iter().sum();
        let ids = ids.to_vec();
        let held = ids.len();
        if !(total.is_finite() && total > 0.0) {
            // A row with no usable mass cannot be sampled from. The reference's
            // `softmax` raises on it; this row offers nothing, so every ratio
            // against it is the `q <= 0` arm and the round rejects.
            return Self {
                ids,
                probs: vec![0.0; held],
            };
        }
        Self {
            ids,
            probs: exp.iter().map(|&e| e / total).collect(),
        }
    }

    /// The row's candidate ids, in proposal order.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Each candidate's probability, `ids` in the same order.
    #[must_use]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    /// `q(token)`, zero for an id the row does not offer.
    #[must_use]
    pub fn probability(&self, id: i64) -> f64 {
        let Ok(want) = u32::try_from(id) else {
            return 0.0;
        };
        self.ids
            .iter()
            .position(|&held| held == want)
            .map_or(0.0, |at| self.probs[at])
    }
}

/// The sampled chain: row 0 reads the transitions after the anchor, each later
/// row those after the candidate the row before drew, and each row's scores
/// become a `float64` softmax that one draw walks.
///
/// The softmax is over the row's own `K` scores, with no nucleus: Python sets
/// `proposal.nucleus = spec.head is not ProposalHead.PAIRWISE`
/// (`block_draft/model.py:579`) and this drafter is pairwise, so the draft
/// temperature is the only knob the `q` rows see.
fn walk_sampled(
    candidates: &[u32],
    table: &[f32],
    k: usize,
    temperature: f64,
    uniform: &mut dyn FnMut() -> f64,
) -> (Vec<i64>, Vec<DraftRow>) {
    let rows = candidates.len() / k.max(1);
    let mut drafts = Vec::with_capacity(rows);
    let mut q_rows = Vec::with_capacity(rows);
    let mut sender = 0;
    for row in 0..rows {
        let start = (row * k + sender) * k;
        let Some(scores) = table.get(start..start + k) else {
            break;
        };
        let ids: Vec<u32> = candidates[row * k..].iter().copied().take(k).collect();
        let q = DraftRow::from_scores(&ids, scores, temperature);
        let mut draw = uniform();
        let mut pick = q.probs().len().saturating_sub(1);
        for (index, &p) in q.probs().iter().enumerate() {
            if draw < p {
                pick = index;
                break;
            }
            draw -= p;
        }
        drafts.push(i64::from(candidates[row * k + pick]));
        q_rows.push(q);
        sender = pick;
    }
    (drafts, q_rows)
}

/// `greedy_chain`: row 0 follows the anchor; each later row reads the
/// transitions after the candidate picked on the row before, and picks the
/// first highest.
fn walk(candidates: &[u32], table: &[f32], k: usize) -> Vec<i64> {
    let rows = candidates.len() / k.max(1);
    let mut drafts = Vec::with_capacity(rows);
    let mut sender = 0;
    for row in 0..rows {
        let start = (row * k + sender) * k;
        let Some(scores) = table.get(start..start + k) else {
            break;
        };
        let mut pick = 0;
        for (index, &score) in scores.iter().enumerate() {
            if score > scores[pick] {
                pick = index;
            }
        }
        drafts.push(i64::from(candidates[row * k + pick]));
        sender = pick;
    }
    drafts
}

#[cfg(test)]
mod tests {
    use super::{BlockDrafter, DraftRing, DraftRow, KvCache, Result, walk, walk_sampled};

    #[test]
    fn a_sampled_walk_prices_each_row_and_follows_its_own_pick() {
        // Two rows of three candidates. Row 0 reads the anchor's sender slot,
        // row 1 the slot row 0 drew, so a walk that forgot to move the sender
        // would read the same row of the table twice.
        let candidates = [10u32, 11, 12, 20, 21, 22];
        let table = [
            0.0f32, 0.0, 0.0, // row 0, sender 0: uniform
            1.0, 0.0, 0.0, // row 0, sender 1
            0.0, 0.0, 1.0, // row 0, sender 2
            0.0, 0.0, 0.0, // row 1, sender 0
            0.0, 30.0, 0.0, // row 1, sender 1: a spike on the middle candidate
            0.0, 0.0, 0.0, // row 1, sender 2
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let mut coins = vec![0.5, 0.9];
        let (drafts, q_rows) = walk_sampled(&candidates, &table, 3, 1.0, &mut || coins.remove(0));
        assert_eq!(drafts.len(), 2);
        // Row 0 is uniform, so 0.5 of the way in lands on the second candidate.
        assert_eq!(drafts[0], 11);
        // Row 1 now reads the sender-1 slot, whose middle score is 30: the mass
        // is essentially all on candidate 21, and 0.9 of it is still that.
        assert_eq!(drafts[1], 21);
        assert_eq!(q_rows[0].ids(), [10, 11, 12]);
        assert_eq!(q_rows[1].ids(), [20, 21, 22]);
        // Each row is a distribution: three probabilities summing to one.
        for row in &q_rows {
            let total: f64 = row.probs().iter().sum();
            assert!((total - 1.0).abs() < 1e-12, "row mass {total}");
        }
        assert!((q_rows[0].probs()[0] - 1.0 / 3.0).abs() < 1e-12);
        assert!(q_rows[1].probability(21) > 0.999, "the spike row");
        assert!(
            !q_rows[1].ids().contains(&10),
            "a row offers only its candidates"
        );
    }

    #[test]
    fn a_colder_draft_row_is_sharper_than_a_hotter_one() {
        let candidates = [1u32, 2];
        let table = [2.0f32, 0.0];
        let hot = DraftRow::from_scores(&candidates, &table, 10.0);
        let cold = DraftRow::from_scores(&candidates, &table, 0.1);
        assert!(
            hot.probs()[0] < 0.75,
            "T 10 should flatten: {}",
            hot.probs()[0]
        );
        assert!(
            cold.probs()[0] > 0.999,
            "T 0.1 should sharpen: {}",
            cold.probs()[0]
        );
    }

    #[test]
    fn a_shared_ring_trims_and_round_trips() -> Result<()> {
        let rows = crate::qsa::tests::bf16_normal(&[1, 2, 12, 8], 21)?;
        let mut kv = KvCache::default();
        kv.update_and_fetch(&rows, &rows)?;
        let ring = DraftRing {
            layers: vec![kv],
            end: 12,
        };
        let mut shared = ring.shared();
        shared.trim_to(7);
        assert_eq!(shared.end(), 7);
        assert_eq!(shared.layers[0].offset, 7);
        assert_eq!(ring.end(), 12);
        let named = shared.named_arrays(7)?;
        assert_eq!(named.len(), 2);
        assert_eq!(named[0].array.shape(), [1, 2, 7, 8]);
        assert!(shared.named_arrays(8).is_err());
        let back = DraftRing::from_named_arrays(
            7,
            1,
            named.into_iter().map(|n| (n.name, n.array)).collect(),
        )?;
        assert_eq!(back.end(), 7);
        assert_eq!(back.layers[0].offset, 7);
        Ok(())
    }

    #[test]
    fn walk_follows_the_picked_sender_and_takes_the_first_highest() {
        // Two rows of two candidates. Row 0 reads sender 0: [1, 3] picks
        // index 1 (id 11). Row 1 reads sender 1's transitions [5, 5]: the
        // tie goes to index 0 (id 20).
        let candidates = [10, 11, 20, 21];
        let table = [1.0, 3.0, 9.0, 9.0, 0.0, 7.0, 5.0, 5.0];
        assert_eq!(walk(&candidates, &table, 2), vec![11, 20]);
    }

    #[test]
    fn the_installed_optimized_speed_drafter_matches_pythons_parameter_bytes() -> Result<()> {
        let Some(home) = std::env::var_os("HOME") else {
            return Ok(());
        };
        let pack = std::path::PathBuf::from(home)
            .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed/block_drafter");
        if !pack.join("config.json").is_file() {
            return Ok(());
        }
        let drafter = BlockDrafter::load(&pack)?;
        assert_eq!(drafter.resident_bytes(), 421_022_208);
        Ok(())
    }
}
