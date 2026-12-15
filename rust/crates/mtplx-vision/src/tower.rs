//! The Qwen3-VL vision tower and its patch merger
//! (`mtplx/vision/qwen3_vl_tower.py`).
//!
//! Every step builds the op graph Python builds, on the same MLX, so the rows
//! are Python's bits: `nn.Linear` with a bias is `addmm(bias, x, W.T)`, the
//! two GELUs are compiled shapeless with Python's scalars in the input's
//! dtype, and the rotary embedding runs as MLX ops. Python's default runs the
//! rotary embedding as one Metal kernel instead, and proves on its first
//! call that the kernel equals these ops bit for bit. The 72-wide heads go
//! to MLX's attention at their own width, which Python proves equal to the
//! heads padded to 80.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use mtplx_mlx::mlx_rs::error::Exception;
use mtplx_mlx::mlx_rs::fast::ScaledDotProductAttentionMask;
use mtplx_mlx::mlx_rs::ops::indexing::{Ellipsis, IndexOp};
use mtplx_mlx::mlx_rs::ops::{self, LinspaceOptions};
use mtplx_mlx::mlx_rs::{Array, Dtype, fast, transforms};
use mtplx_mlx::{SafetensorsHeader, Unary, cached_compile, narrow, scalar_like};
use serde_json::Value;

use crate::{Error, Grid, Result};

/// The prefixes a pack keeps its tower tensors under, in the order Python
/// looks for them (`_VISION_PREFIXES`).
const PREFIXES: [&str; 3] = ["vision_tower.", "model.visual.", "visual."];

/// The tower's attention runs unmasked inside a frame.
const NO_MASK: Option<ScaledDotProductAttentionMask<'static>> = None;

/// `nn.LayerNorm(..., eps=1e-6)` of every tower norm.
const NORM_EPS: f32 = 1e-6;

/// The tower's shape, from the pack's `vision_config`
/// (`Qwen3VLVisionConfig.from_dict`).
#[derive(Debug, Clone, PartialEq)]
pub struct TowerConfig {
    /// Transformer blocks.
    pub depth: usize,
    /// Width of a patch row.
    pub hidden_size: i32,
    /// Width of a block's MLP.
    pub intermediate_size: i32,
    /// Width of a merged row: the language model's hidden size.
    pub out_hidden_size: i32,
    /// Attention heads.
    pub num_heads: i32,
    /// Pixels on a patch side.
    pub patch_size: i32,
    /// Patches on a merged row's side.
    pub spatial_merge_size: i32,
    /// Frames in a patch.
    pub temporal_patch_size: i32,
    /// Colour channels.
    pub in_channels: i32,
    /// Rows of the learned position table: a square grid.
    pub num_position_embeddings: i32,
    /// Base of the rotary embedding.
    pub rope_theta: f64,
}

impl Default for TowerConfig {
    /// The dataclass defaults, with the Qwen4 tower's output width.
    fn default() -> Self {
        Self {
            depth: 27,
            hidden_size: 1152,
            intermediate_size: 4304,
            out_hidden_size: 2048,
            num_heads: 16,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            num_position_embeddings: 2304,
            rope_theta: 10_000.0,
        }
    }
}

impl TowerConfig {
    /// Read a pack's `vision_config`. A key the config leaves out takes the
    /// dataclass default, except `out_hidden_size`, which Python takes from
    /// its Qwen4 defaults and the port requires. A list-valued patch size
    /// counts its first entry, as Python's does.
    ///
    /// # Errors
    ///
    /// Fails when a value is not a positive integer, `out_hidden_size` is
    /// missing, the heads do not divide the width, or the config asks for
    /// deepstack taps (the Qwen 3.5 family ships none, and the port builds
    /// no deepstack mergers).
    pub fn from_vision_config(vision: &Value) -> Result<Self> {
        let map = vision
            .as_object()
            .ok_or_else(|| Error::Config("vision_config is not an object".into()))?;
        let defaults = Self::default();
        let int = |key: &str, default: i32| -> Result<i32> {
            let value = match map.get(key) {
                None | Some(Value::Null) => return Ok(default),
                Some(Value::Array(items)) => items.first().cloned().unwrap_or(Value::Null),
                Some(other) => other.clone(),
            };
            value
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or_else(|| {
                    Error::Config(format!("vision_config.{key} is not a positive integer"))
                })
        };
        if map.get("out_hidden_size").is_none_or(Value::is_null) {
            return Err(Error::Config("vision_config has no out_hidden_size".into()));
        }
        let taps = map
            .get("deepstack_visual_indexes")
            .and_then(Value::as_array)
            .map_or(0, Vec::len);
        if taps > 0 {
            return Err(Error::Config(
                "vision_config asks for deepstack taps, which the port does not build".into(),
            ));
        }
        let rope_theta = map
            .get("rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| {
                map.get("rope_parameters")
                    .and_then(|p| p.get("rope_theta"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(defaults.rope_theta);
        let depth = int("depth", 27)?;
        let config = Self {
            depth: usize::try_from(depth)
                .map_err(|_| Error::Config("vision_config.depth is out of range".into()))?,
            hidden_size: int("hidden_size", defaults.hidden_size)?,
            intermediate_size: int("intermediate_size", defaults.intermediate_size)?,
            out_hidden_size: int("out_hidden_size", defaults.out_hidden_size)?,
            num_heads: int("num_heads", defaults.num_heads)?,
            patch_size: int("patch_size", defaults.patch_size)?,
            spatial_merge_size: int("spatial_merge_size", defaults.spatial_merge_size)?,
            temporal_patch_size: int("temporal_patch_size", defaults.temporal_patch_size)?,
            in_channels: int("in_channels", defaults.in_channels)?,
            num_position_embeddings: int(
                "num_position_embeddings",
                defaults.num_position_embeddings,
            )?,
            rope_theta,
        };
        if config.hidden_size % config.num_heads != 0 {
            return Err(Error::Config(format!(
                "vision_config: {} heads do not divide a width of {}",
                config.num_heads, config.hidden_size
            )));
        }
        Ok(config)
    }

    /// Width of one attention head.
    #[must_use]
    pub const fn head_dim(&self) -> i32 {
        self.hidden_size / self.num_heads
    }

    /// Width of a merged row before the merger's projections: the
    /// `spatial_merge_size`² patch rows it joins.
    #[must_use]
    pub const fn merged_width(&self) -> i32 {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Rows on a side of the learned position table:
    /// `int(num_position_embeddings ** 0.5)`.
    #[must_use]
    pub fn grid_per_side(&self) -> i32 {
        let mut side = 0;
        while (side + 1) * (side + 1) <= self.num_position_embeddings {
            side += 1;
        }
        side
    }
}

/// `nn.Linear` with a bias.
#[derive(Debug, Clone)]
struct Linear {
    /// `[out, in]`.
    weight: Array,
    /// `[out]`.
    bias: Array,
}

impl Linear {
    /// `mx.addmm(bias, x, W.T)`, as `nn.Linear.__call__` spells it.
    fn forward(&self, x: &Array) -> std::result::Result<Array, Exception> {
        ops::addmm(&self.bias, x, self.weight.t(), None, None)
    }
}

/// `nn.LayerNorm` with its affine parameters.
#[derive(Debug, Clone)]
struct LayerNorm {
    weight: Array,
    bias: Array,
}

impl LayerNorm {
    /// `mx.fast.layer_norm(x, weight, bias, 1e-6)`.
    fn forward(&self, x: &Array) -> std::result::Result<Array, Exception> {
        fast::layer_norm(x, &self.weight, &self.bias, NORM_EPS)
    }
}

/// One transformer block of the tower.
#[derive(Debug, Clone)]
struct Block {
    norm1: LayerNorm,
    norm2: LayerNorm,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
}

/// The Qwen3-VL tower of a pack, with its patch merger.
#[derive(Debug, Clone)]
pub struct Tower {
    config: TowerConfig,
    /// The patch convolution in MLX's layout, `(out, kT, kH, kW, in)`.
    patch_weight: Array,
    patch_bias: Array,
    /// `[num_position_embeddings, hidden]`.
    pos_embed: Array,
    blocks: Vec<Block>,
    merger_norm: LayerNorm,
    merger_fc1: Linear,
    merger_fc2: Linear,
}

impl Tower {
    /// Load the tower of the pack at `pack`: its `config.json`'s
    /// `vision_config` and every tensor under the tower's prefix, from the
    /// shards `model.safetensors.index.json` names (or, without an index, the
    /// shards' own headers).
    ///
    /// # Errors
    ///
    /// Fails when the pack has no vision config or tower tensors, a tensor is
    /// missing, extra or of the wrong shape, or a file cannot be read.
    pub fn load(pack: &Path) -> Result<Self> {
        let config_path = pack.join("config.json");
        let text = std::fs::read_to_string(&config_path).map_err(|source| Error::Io {
            path: config_path.display().to_string(),
            source,
        })?;
        let config: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("{}: {e}", config_path.display())))?;
        let vision = config.get("vision_config").ok_or_else(|| {
            Error::Config(format!("{} has no vision_config", config_path.display()))
        })?;
        let tower_config = TowerConfig::from_vision_config(vision)?;
        let tensors = tower_tensors(pack)?;
        Self::from_tensors(tower_config, tensors)
    }

    /// Build the tower from its tensors, named without the pack's prefix
    /// (`blocks.0.attn.qkv.weight`, ...). The patch convolution may come in
    /// `PyTorch`'s layout, `(out, in, kT, kH, kW)`; it is moved to MLX's as
    /// Python moves it. The tensors are evaluated before this returns.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing, extra or of the wrong shape, as
    /// Python's strict `load_weights` does.
    pub fn from_tensors(config: TowerConfig, mut tensors: HashMap<String, Array>) -> Result<Self> {
        let c = &config;
        let conv_key = "patch_embed.proj.weight";
        if let Some(conv) = tensors.get(conv_key)
            && !conv_in_mlx_layout(conv.shape())
        {
            let moved = conv.transpose_axes(&[0, 2, 3, 4, 1])?;
            tensors.insert(conv_key.to_owned(), moved);
        }
        let mut take = |name: &str, shape: &[i32]| -> Result<Array> {
            let array = tensors
                .remove(name)
                .ok_or_else(|| Error::Config(format!("the tower has no tensor {name}")))?;
            if array.shape() != shape {
                return Err(Error::Config(format!(
                    "tower tensor {name} has shape {:?}, expected {shape:?}",
                    array.shape()
                )));
            }
            Ok(array)
        };
        let hidden = c.hidden_size;
        let merged = c.merged_width();
        let linear = |take: &mut dyn FnMut(&str, &[i32]) -> Result<Array>,
                      name: &str,
                      out: i32,
                      inp: i32|
         -> Result<Linear> {
            Ok(Linear {
                weight: take(&format!("{name}.weight"), &[out, inp])?,
                bias: take(&format!("{name}.bias"), &[out])?,
            })
        };
        let norm = |take: &mut dyn FnMut(&str, &[i32]) -> Result<Array>,
                    name: &str,
                    width: i32|
         -> Result<LayerNorm> {
            Ok(LayerNorm {
                weight: take(&format!("{name}.weight"), &[width])?,
                bias: take(&format!("{name}.bias"), &[width])?,
            })
        };
        let patch_weight = take(
            conv_key,
            &[
                hidden,
                c.temporal_patch_size,
                c.patch_size,
                c.patch_size,
                c.in_channels,
            ],
        )?;
        let patch_bias = take("patch_embed.proj.bias", &[hidden])?;
        let pos_embed = take("pos_embed.weight", &[c.num_position_embeddings, hidden])?;
        let mut blocks = Vec::with_capacity(c.depth);
        for i in 0..c.depth {
            let p = format!("blocks.{i}");
            blocks.push(Block {
                norm1: norm(&mut take, &format!("{p}.norm1"), hidden)?,
                norm2: norm(&mut take, &format!("{p}.norm2"), hidden)?,
                qkv: linear(&mut take, &format!("{p}.attn.qkv"), 3 * hidden, hidden)?,
                proj: linear(&mut take, &format!("{p}.attn.proj"), hidden, hidden)?,
                fc1: linear(
                    &mut take,
                    &format!("{p}.mlp.linear_fc1"),
                    c.intermediate_size,
                    hidden,
                )?,
                fc2: linear(
                    &mut take,
                    &format!("{p}.mlp.linear_fc2"),
                    hidden,
                    c.intermediate_size,
                )?,
            });
        }
        let merger_norm = norm(&mut take, "merger.norm", hidden)?;
        let merger_fc1 = linear(&mut take, "merger.linear_fc1", merged, merged)?;
        let merger_fc2 = linear(&mut take, "merger.linear_fc2", c.out_hidden_size, merged)?;
        if !tensors.is_empty() {
            let mut extra: Vec<&String> = tensors.keys().collect();
            extra.sort();
            return Err(Error::Config(format!(
                "the tower has tensors it does not use: {extra:?}"
            )));
        }
        let tower = Self {
            config,
            patch_weight,
            patch_bias,
            pos_embed,
            blocks,
            merger_norm,
            merger_fc1,
            merger_fc2,
        };
        transforms::eval(tower.parameters())?;
        Ok(tower)
    }

    /// The tower's config.
    #[must_use]
    pub const fn config(&self) -> &TowerConfig {
        &self.config
    }

    /// Bytes the tower's weights hold.
    #[must_use]
    pub fn resident_bytes(&self) -> u64 {
        self.parameters()
            .iter()
            .map(|array| array.nbytes() as u64)
            .sum()
    }

    /// Every tensor of the tower.
    fn parameters(&self) -> Vec<&Array> {
        let mut out = vec![&self.patch_weight, &self.patch_bias, &self.pos_embed];
        for b in &self.blocks {
            for n in [&b.norm1, &b.norm2] {
                out.extend([&n.weight, &n.bias]);
            }
            for l in [&b.qkv, &b.proj, &b.fc1, &b.fc2] {
                out.extend([&l.weight, &l.bias]);
            }
        }
        out.extend([&self.merger_norm.weight, &self.merger_norm.bias]);
        for l in [&self.merger_fc1, &self.merger_fc2] {
            out.extend([&l.weight, &l.bias]);
        }
        out
    }

    /// The merged rows of the images whose patches are `pixel_values`
    /// (`preprocess_images`' float32 `[patches, C * T * P * P]`), in the
    /// tower's dtype: `[patches / merge², out_hidden_size]`. `grids` are the
    /// images' grids in order; attention stays inside each frame.
    ///
    /// # Errors
    ///
    /// Fails when the grids do not account for every patch row, a grid side
    /// is not a multiple of the merge size, or MLX fails.
    pub fn forward(&self, pixel_values: &Array, grids: &[Grid]) -> Result<Array> {
        let c = &self.config;
        let shape = self.check_input(pixel_values, grids)?;
        let x = pixel_values
            .as_dtype(self.patch_weight.dtype())?
            .reshape(&[
                -1,
                c.in_channels,
                c.temporal_patch_size,
                c.patch_size,
                c.patch_size,
            ])?
            .transpose_axes(&[0, 2, 3, 4, 1])?;
        let kernel = (c.temporal_patch_size, c.patch_size, c.patch_size);
        let patches = ops::conv3d(&x, &self.patch_weight, kernel, (0, 0, 0), (1, 1, 1), 1)?
            .add(&self.patch_bias)?
            .reshape(&[-1, c.hidden_size])?;
        let mut hidden = patches.add(self.position_embeddings(&shape)?)?;
        let rotary = self.rotary_freqs(&shape)?;
        let splits = frame_splits(&shape)?;
        let scale = narrow(f64::from(c.head_dim()).powf(-0.5));
        for block in &self.blocks {
            hidden = block.forward(&hidden, &splits, &rotary, c.num_heads, scale)?;
        }
        let merged = self
            .merger_norm
            .forward(&hidden)?
            .reshape(&[-1, c.merged_width()])?;
        let out = self.merger_fc1.forward(&merged)?;
        Ok(self.merger_fc2.forward(&gelu(&out)?)?)
    }

    /// The grids as i32 triples, checked against the input's rows.
    fn check_input(&self, pixel_values: &Array, grids: &[Grid]) -> Result<Vec<[i32; 3]>> {
        let c = &self.config;
        if grids.is_empty() {
            return Err(Error::Image(
                "the tower needs at least one image grid".into(),
            ));
        }
        let mut shape = Vec::with_capacity(grids.len());
        let mut rows: i64 = 0;
        for g in grids {
            let dims = [g.t, g.h, g.w].map(|v| i32::try_from(v).ok().filter(|v| *v > 0));
            let [Some(t), Some(h), Some(w)] = dims else {
                return Err(Error::Image(format!("image grid {g:?} is out of range")));
            };
            if h % c.spatial_merge_size != 0 || w % c.spatial_merge_size != 0 {
                return Err(Error::Image(format!(
                    "image grid {g:?} is not a multiple of the merge size {}",
                    c.spatial_merge_size
                )));
            }
            rows += i64::from(t) * i64::from(h) * i64::from(w);
            shape.push([t, h, w]);
        }
        let width = i64::from(c.in_channels)
            * i64::from(c.temporal_patch_size)
            * i64::from(c.patch_size)
            * i64::from(c.patch_size);
        let given = pixel_values.shape();
        if given.len() != 2 || i64::from(given[0]) != rows || i64::from(given[1]) != width {
            return Err(Error::Image(format!(
                "pixel values of shape {given:?} do not match the grids' {rows} patches of {width}"
            )));
        }
        Ok(shape)
    }

    /// `fast_pos_embed_interpolate`: the learned position table read at each
    /// patch's place on the table's grid, bilinearly, then ordered as the
    /// merged rows are.
    fn position_embeddings(&self, grids: &[[i32; 3]]) -> Result<Array> {
        let side = self.config.grid_per_side();
        let mut idx: [Vec<i32>; 4] = Default::default();
        let mut weight: [Vec<f32>; 4] = Default::default();
        for &[_, h, w] in grids {
            let spaced = |count| {
                ops::linspace::<f64, f32>(
                    0.0,
                    f64::from(side - 1),
                    LinspaceOptions {
                        count,
                        endpoint: true,
                    },
                )
            };
            let h_idxs = spaced(h)?;
            let w_idxs = spaced(w)?;
            let h_floor = h_idxs.as_dtype(Dtype::Int32)?;
            let w_floor = w_idxs.as_dtype(Dtype::Int32)?;
            let last = Array::from_int(side - 1);
            let h_ceil = ops::minimum(h_floor.add(Array::from_int(1))?, &last)?;
            let w_ceil = ops::minimum(w_floor.add(Array::from_int(1))?, &last)?;
            let dh = h_idxs.subtract(h_floor.as_dtype(Dtype::Float32)?)?;
            let dw = w_idxs.subtract(w_floor.as_dtype(Dtype::Float32)?)?;
            let side_arr = Array::from_int(side);
            let base_h = h_floor.multiply(&side_arr)?;
            let base_h_ceil = h_ceil.multiply(&side_arr)?;
            let one = Array::from_f32(1.0);
            let rest_h = one.subtract(&dh)?;
            let rest_w = one.subtract(&dw)?;
            let outer_add = |a: &Array, b: &Array| -> std::result::Result<Array, Exception> {
                a.expand_dims(1)?
                    .add(b.expand_dims(0)?)?
                    .flatten(None, None)
            };
            let outer_mul = |a: &Array, b: &Array| -> std::result::Result<Array, Exception> {
                a.expand_dims(1)?
                    .multiply(b.expand_dims(0)?)?
                    .flatten(None, None)
            };
            let indices = [
                outer_add(&base_h, &w_floor)?,
                outer_add(&base_h, &w_ceil)?,
                outer_add(&base_h_ceil, &w_floor)?,
                outer_add(&base_h_ceil, &w_ceil)?,
            ];
            let weights = [
                outer_mul(&rest_h, &rest_w)?,
                outer_mul(&rest_h, &dw)?,
                outer_mul(&dh, &rest_w)?,
                outer_mul(&dh, &dw)?,
            ];
            transforms::eval(indices.iter().chain(weights.iter()))?;
            for i in 0..4 {
                idx[i].extend_from_slice(read_slice::<i32>(&indices[i])?);
                weight[i].extend_from_slice(read_slice::<f32>(&weights[i])?);
            }
        }
        let n = i32::try_from(idx[0].len())
            .map_err(|_| Error::Image("too many patches for one tower call".into()))?;
        let idx_tensor = Array::from_slice(&idx.concat(), &[4, n]);
        // Python reads the weights back as floats and builds them in the
        // table's dtype (`mx.array(weight_list, dtype=...)`): each float32
        // rounded to the nearest bf16, which is what MLX's cast does.
        let weight_tensor =
            Array::from_slice(&weight.concat(), &[4, n]).as_dtype(self.pos_embed.dtype())?;
        let pos = self
            .pos_embed
            .take_axis(&idx_tensor, 0)?
            .multiply(weight_tensor.expand_dims(2)?)?;
        let summed = pos
            .index(0)
            .add(pos.index(1))?
            .add(pos.index(2))?
            .add(pos.index(3))?;
        let merge = self.config.spatial_merge_size;
        let feature = self.config.hidden_size;
        let mut start = 0;
        let mut parts = Vec::with_capacity(grids.len());
        for &[t, h, w] in grids {
            let mut part = summed.index(start..start + h * w);
            start += h * w;
            if t > 1 {
                part = ops::tile(&part, &[t, 1])?;
            }
            let part = part
                .reshape(&[t, h / merge, merge, w / merge, merge, feature])?
                .transpose_axes(&[0, 1, 3, 2, 4, 5])?
                .reshape(&[-1, feature])?;
            parts.push(part);
        }
        Ok(ops::concatenate(&parts, 0)?)
    }

    /// `rot_pos_emb`: each patch's rotary angles, its row's then its
    /// column's, `[patches, head_dim / 2]` in float32.
    fn rotary_freqs(&self, grids: &[[i32; 3]]) -> Result<Array> {
        let c = &self.config;
        let dim = c.head_dim() / 2;
        let max_hw = grids.iter().map(|&[_, h, w]| h.max(w)).max().unwrap_or(1);
        // VisionRotaryEmbedding(dim)(max_hw):
        // 1 / theta ** (arange(0, dim, 2) / dim), then outer(arange(max_hw), ...).
        let exponents = Array::arange::<f64, f32>(0.0, f64::from(dim), 2.0)?
            .divide(Array::from_f32(narrow(f64::from(dim))))?;
        let powers = ops::power(Array::from_f32(narrow(c.rope_theta)), &exponents)?;
        let inv_freq = Array::from_f32(1.0).divide(&powers)?;
        let seq = Array::arange::<f64, f32>(0.0, f64::from(max_hw), 1.0)?;
        let table = ops::outer(&seq, &inv_freq)?;
        let merge = c.spatial_merge_size;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        for &[t, h, w] in grids {
            let mut frame_rows = Vec::new();
            let mut frame_cols = Vec::new();
            for block_row in 0..h / merge {
                for block_col in 0..w / merge {
                    for in_row in 0..merge {
                        for in_col in 0..merge {
                            frame_rows.push(block_row * merge + in_row);
                            frame_cols.push(block_col * merge + in_col);
                        }
                    }
                }
            }
            for _ in 0..t {
                rows.extend_from_slice(&frame_rows);
                cols.extend_from_slice(&frame_cols);
            }
        }
        let n = i32::try_from(rows.len())
            .map_err(|_| Error::Image("too many patches for one tower call".into()))?;
        let by_row = table.take_axis(Array::from_slice(&rows, &[n]), 0)?;
        let by_col = table.take_axis(Array::from_slice(&cols, &[n]), 0)?;
        Ok(ops::concatenate(&[by_row, by_col], -1)?)
    }
}

impl Block {
    /// `VisionBlock.__call__`.
    fn forward(
        &self,
        hidden: &Array,
        splits: &[i32],
        rotary: &Array,
        heads: i32,
        scale: f32,
    ) -> std::result::Result<Array, Exception> {
        let attn = self.attention(&self.norm1.forward(hidden)?, splits, rotary, heads, scale)?;
        let hidden = hidden.add(&attn)?;
        let mlp = self.fc2.forward(&gelu_tanh(
            &self.fc1.forward(&self.norm2.forward(&hidden)?)?,
        )?)?;
        hidden.add(&mlp)
    }

    /// `Attention.__call__` on the ops path (`_rotary_qkv_ops`).
    fn attention(
        &self,
        x: &Array,
        splits: &[i32],
        rotary: &Array,
        heads: i32,
        scale: f32,
    ) -> std::result::Result<Array, Exception> {
        let rows = x.dim(0);
        let packed = self.qkv.forward(x)?;
        let qkv = packed
            .reshape(&[rows, 3, heads, -1])?
            .transpose_axes(&[1, 0, 2, 3])?;
        let parts = qkv.split_equal(3, 0)?;
        let [q, k, v] = parts.as_slice() else {
            return Err(Exception::custom("qkv did not split in three"));
        };
        let to_heads = |a: &Array| a.transpose_axes(&[0, 2, 1, 3]);
        let q = to_heads(&rotate(&q.expand_dims(0)?, rotary)?.index(0))?;
        let k = to_heads(&rotate(&k.expand_dims(0)?, rotary)?.index(0))?;
        let v = to_heads(v)?;
        let out = if splits.is_empty() {
            fast::scaled_dot_product_attention(&q, &k, &v, scale, NO_MASK, None)?
        } else {
            let qs = ops::split_at_indices(&q, splits, 2)?;
            let ks = ops::split_at_indices(&k, splits, 2)?;
            let vs = ops::split_at_indices(&v, splits, 2)?;
            let outs = qs
                .iter()
                .zip(&ks)
                .zip(&vs)
                .map(|((q, k), v)| {
                    fast::scaled_dot_product_attention(q, k, v, scale, NO_MASK, None)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ops::concatenate(&outs, 2)?
        };
        let out = out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[rows, -1])?;
        self.proj.forward(&out)
    }
}

/// `_apply_rotary_pos_emb_vision`: `tensor * cos + rotate_half(tensor) * sin`
/// in float32, back in the tensor's dtype. `tensor` is
/// `[1, 1, rows, heads, head_dim]`, `freqs` `[rows, head_dim / 2]`.
fn rotate(tensor: &Array, freqs: &Array) -> std::result::Result<Array, Exception> {
    let spread = |a: Array| -> std::result::Result<Array, Exception> {
        ops::tile(&a.expand_dims(1)?, &[1, 1, 2])?.expand_dims(0)
    };
    let cos = spread(freqs.cos()?)?;
    let sin = spread(freqs.sin()?)?;
    let half = tensor.dim(-1) / 2;
    let x1 = tensor.index((Ellipsis, ..half));
    let x2 = tensor.index((Ellipsis, half..));
    let rotated = ops::concatenate(&[x2.negative()?, x1], -1)?;
    tensor
        .multiply(&cos)?
        .add(rotated.multiply(&sin)?)?
        .as_dtype(tensor.dtype())
}

/// An evaluated, row-contiguous array's elements.
fn read_slice<T: mtplx_mlx::mlx_rs::ArrayElement>(array: &Array) -> Result<&[T]> {
    array
        .try_as_slice::<T>()
        .map_err(|e| Error::Mlx(Exception::custom(e.to_string())))
}

/// The row where each frame after the first starts: attention is
/// restricted to a frame.
fn frame_splits(grids: &[[i32; 3]]) -> Result<Vec<i32>> {
    let mut splits = Vec::new();
    let mut total: i32 = 0;
    for &[t, h, w] in grids {
        for _ in 0..t {
            total = total
                .checked_add(h * w)
                .ok_or_else(|| Error::Image("too many patches for one tower call".into()))?;
            splits.push(total);
        }
    }
    splits.pop();
    Ok(splits)
}

/// `_conv_weight_in_mlx_layout`: whether a 5-d convolution weight is already
/// `(out, kD, kH, kW, in)`.
fn conv_in_mlx_layout(shape: &[i32]) -> bool {
    let [_, second, kh, kw, last] = shape else {
        return false;
    };
    if *last == 3 {
        return true;
    }
    second >= kh && second >= kw && kh == kw
}

/// `mlx.nn.gelu`: `x * (1 + erf(x / sqrt(2))) / 2`, compiled shapeless as
/// `mlx.nn` compiles it, its scalars in `x`'s dtype.
fn gelu(x: &Array) -> std::result::Result<Array, Exception> {
    let f = |x: &Array| {
        let erf = ops::erf(x.divide(scalar_like(std::f64::consts::SQRT_2, x)?)?)?;
        x.multiply(erf.add(scalar_like(1.0, x)?)?)?
            .divide(scalar_like(2.0, x)?)
    };
    cached_compile!(Unary, f, x)
}

/// `mlx.nn.gelu_approx` (`nn.GELU(approx="tanh")`):
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)))`, compiled
/// shapeless, its scalars in `x`'s dtype.
fn gelu_tanh(x: &Array) -> std::result::Result<Array, Exception> {
    let f = |x: &Array| {
        let half_x = x.multiply(scalar_like(0.5, x)?)?;
        let cube = x.power(scalar_like(3.0, x)?)?;
        let inner = x.add(cube.multiply(scalar_like(0.044_715, x)?)?)?;
        let root = (2.0 / std::f64::consts::PI).sqrt();
        let tanh = ops::tanh(inner.multiply(scalar_like(root, x)?)?)?;
        half_x.multiply(tanh.add(scalar_like(1.0, x)?)?)
    };
    cached_compile!(Unary, f, x)
}

/// Whether the pack holds tower tensors under one of the tower's prefixes.
///
/// # Errors
///
/// Fails when the pack's index or shard headers cannot be read.
pub fn pack_has_tower(pack: &Path) -> Result<bool> {
    let weight_map = weight_map(pack)?;
    Ok(PREFIXES
        .iter()
        .any(|p| weight_map.keys().any(|k| k.starts_with(*p))))
}

/// Every tensor of the pack's tower, named without its prefix.
fn tower_tensors(pack: &Path) -> Result<HashMap<String, Array>> {
    let weight_map = weight_map(pack)?;
    let prefix = PREFIXES
        .iter()
        .find(|p| weight_map.keys().any(|k| k.starts_with(**p)))
        .ok_or_else(|| {
            Error::Config(format!(
                "{} has no vision tower tensors (neither vision_tower.*, model.visual.*, nor visual.*)",
                pack.display()
            ))
        })?;
    let shards: BTreeSet<&String> = weight_map
        .iter()
        .filter(|(k, _)| k.starts_with(*prefix))
        .map(|(_, shard)| shard)
        .collect();
    let mut tensors = HashMap::new();
    for shard in shards {
        let path = pack.join(shard);
        let loaded = Array::load_safetensors(&path)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        for (name, array) in loaded {
            if let Some(rest) = name.strip_prefix(*prefix) {
                tensors.insert(rest.to_owned(), array);
            }
        }
    }
    Ok(tensors)
}

/// `checkpoint_weight_map`: tensor name to shard file, from
/// `model.safetensors.index.json`, or from the headers of the pack's shards
/// when it has no index.
fn weight_map(pack: &Path) -> Result<HashMap<String, String>> {
    let index_path = pack.join("model.safetensors.index.json");
    if index_path.is_file() {
        let text = std::fs::read_to_string(&index_path).map_err(|source| Error::Io {
            path: index_path.display().to_string(),
            source,
        })?;
        let index: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("{}: {e}", index_path.display())))?;
        let map = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::Config(format!("{} has no weight_map", index_path.display())))?;
        return Ok(map
            .iter()
            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
            .collect());
    }
    let read = std::fs::read_dir(pack).map_err(|source| Error::Io {
        path: pack.display().to_string(),
        source,
    })?;
    let mut files: Vec<String> = read
        .filter_map(std::result::Result::ok)
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| {
            Path::new(name)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    files.sort();
    let named: Vec<String> = files
        .iter()
        .filter(|n| n.starts_with("model") || n.starts_with("weights"))
        .cloned()
        .collect();
    let shards = if named.is_empty() { files } else { named };
    let mut map = HashMap::new();
    for shard in shards {
        let header = SafetensorsHeader::read(&pack.join(&shard))
            .map_err(|e| Error::Config(e.to_string()))?;
        for name in header.tensors.into_keys() {
            map.insert(name, shard.clone());
        }
    }
    if map.is_empty() {
        return Err(Error::Config(format!(
            "{} has no readable weight index or shards",
            pack.display()
        )));
    }
    Ok(map)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_layout_matches_python() {
        // The pack's PyTorch layout, then MLX's.
        assert!(!conv_in_mlx_layout(&[1152, 3, 2, 16, 16]));
        assert!(conv_in_mlx_layout(&[1152, 2, 16, 16, 3]));
        assert!(!conv_in_mlx_layout(&[1152, 3, 2, 16]));
    }

    #[test]
    fn frame_splits_mark_each_later_frame() {
        assert!(frame_splits(&[[1, 4, 6]]).unwrap().is_empty());
        assert_eq!(frame_splits(&[[2, 4, 4], [1, 2, 6]]).unwrap(), vec![16, 32]);
    }

    #[test]
    fn config_reads_the_pack_vision_config() {
        let vision = serde_json::json!({
            "deepstack_visual_indexes": [], "depth": 27, "hidden_size": 1152,
            "in_channels": 3, "intermediate_size": 4304, "model_type": "qwen4_moe_vision",
            "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 2048,
            "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": [2]
        });
        let config = TowerConfig::from_vision_config(&vision).unwrap();
        assert_eq!(config, TowerConfig::default());
        assert_eq!(config.head_dim(), 72);
        assert_eq!(config.grid_per_side(), 48);
        assert_eq!(config.merged_width(), 4608);
        let mut without = vision.clone();
        without.as_object_mut().unwrap().remove("out_hidden_size");
        assert!(TowerConfig::from_vision_config(&without).is_err());
        let mut taps = vision;
        taps["deepstack_visual_indexes"] = serde_json::json!([3]);
        assert!(TowerConfig::from_vision_config(&taps).is_err());
    }
}
