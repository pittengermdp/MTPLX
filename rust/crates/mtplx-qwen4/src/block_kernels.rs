//! The block drafter's launches (`mtplx/block_draft/kernels.py`).
//!
//! By MLX's own operations a drafter layer copies its context out of the ring, builds a boolean mask, splits, norms
//! and rotates three projections, and runs each gated convolution as a sum over shifted rows. Python has one kernel
//! for each of those groups, and the port runs the same text (`rust/tools/parity/block_draft_ref.py` writes it): the
//! attention reads its window straight out of the ring.
//!
//! The kernels round in other places than the operations they stand in for, so the drafter may propose another token.
//! That moves no answer: the trunk decides every token whichever drafts it is given.

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::launches;
use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

/// The width of a head the attention's kernel is written for.
pub(crate) const HEAD_DIM: i32 = 128;
/// Keys the attention reads at a time.
const KEY_TILE: i32 = 32;
/// The most parts a query tile's keys are split into, each its own threadgroup.
const MAX_SPLITS: i32 = 32;
/// Threadgroups the splits aim for.
const TARGET_GROUPS: i32 = 80;
/// A ring capacity past every position: the port's ring never wraps.
const UNWRAPPED: i32 = 1 << 30;

type Built = std::result::Result<MetalKernel, String>;

thread_local! {
    /// The kernels by name, which spells every value their texts bake in.
    static KERNELS: RefCell<HashMap<String, Built>> = RefCell::new(HashMap::new());
}

/// The sizes the launches of one drafter share.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Shape {
    pub(crate) heads: i32,
    pub(crate) kv_heads: i32,
    pub(crate) eps: f32,
    pub(crate) rope_base: f32,
    /// Rows a convolution reads back over.
    pub(crate) conv_kernel: i32,
    /// Channels that share a predicted kernel.
    pub(crate) conv_group: i32,
}

/// Queries `[1, rows, heads, 128]`, keys and values `[1, rows, kv_heads, 128]` of the block's own rows.
pub(crate) struct BlockRows {
    pub(crate) queries: Array,
    pub(crate) keys: Array,
    pub(crate) values: Array,
}

/// The committed positions a block attends to: `[1, kv_heads, capacity, 128]` buffers holding positions `0..end`.
#[derive(Clone, Copy)]
pub(crate) struct Context<'a> {
    pub(crate) keys: &'a Array,
    pub(crate) values: &'a Array,
    pub(crate) end: i32,
    /// A row sees the last `window` positions up to its own.
    pub(crate) window: i32,
}

/// One kernel: its name, arrays and text.
struct Text<'a> {
    name: String,
    inputs: &'a [&'a str],
    outputs: &'a [&'a str],
    header: String,
    source: String,
}

/// One launch of a kernel.
struct Launch<'a> {
    inputs: &'a [Array],
    outputs: Vec<(Vec<i32>, Dtype)>,
    integers: &'a [(&'a str, i32)],
    grid: (i32, i32, i32),
    threads: i32,
}

/// Run `launch` of `text`'s kernel, built once a thread.
///
/// # Safety
///
/// The launch must keep every read inside its inputs and write every value of its outputs.
unsafe fn run(text: Text<'_>, launch: Launch<'_>) -> Result<Vec<Array>> {
    let mut template_args = vec![("T".to_owned(), TemplateArg::Dtype(Dtype::Bfloat16))];
    template_args.extend(
        launch
            .integers
            .iter()
            .map(|&(name, value)| (name.to_owned(), TemplateArg::Int(value))),
    );
    let outputs: Vec<MetalKernelOutput> = launch
        .outputs
        .into_iter()
        .map(|(shape, dtype)| MetalKernelOutput { shape, dtype })
        .collect();
    launches::note("block_draft");
    KERNELS.with_borrow_mut(|kernels| {
        let kernel = kernels
            .entry(text.name.clone())
            .or_insert_with(|| {
                MetalKernel::new(
                    &text.name,
                    text.inputs,
                    text.outputs,
                    &text.source,
                    MetalKernelOptions {
                        header: text.header,
                        ensure_row_contiguous: true,
                        atomic_outputs: false,
                    },
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Config(format!("the drafter's kernel {}: {e}", text.name)))?;
        // SAFETY: the caller's.
        Ok(unsafe {
            kernel.apply(
                launch.inputs,
                &outputs,
                launch.grid,
                (launch.threads, 1, 1),
                MetalKernelApplyOptions {
                    template_args,
                    ..Default::default()
                },
            )
        }?)
    })
}

fn only<const N: usize>(made: Vec<Array>) -> Result<[Array; N]> {
    <[Array; N]>::try_from(made)
        .map_err(|made| Error::Config(format!("{} outputs of a drafter launch", made.len())))
}

fn position_array(position: i32) -> Array {
    Array::from_slice(&[position], &[1])
}

/// Fails unless every array has its shape and is bf16, which is what the texts index by.
fn check(arrays: &[(&Array, &[i32])]) -> Result<()> {
    match arrays
        .iter()
        .find(|(array, shape)| array.shape() != *shape || array.dtype() != Dtype::Bfloat16)
    {
        None => Ok(()),
        Some((array, shape)) => Err(Error::Config(format!(
            "a drafter launch read {:?} {:?} for bf16 {shape:?}",
            array.dtype(),
            array.shape()
        ))),
    }
}

/// How a block's attention is laid over threadgroups (`ring_gqa_dispatch_geometry`).
#[derive(Debug, PartialEq, Eq)]
struct Layout {
    /// Query rows a threadgroup takes: 32 or 64.
    tile: i32,
    /// Tiles of query rows.
    tiles: i32,
    /// Parts a tile's keys are split into.
    splits: i32,
}

impl Layout {
    /// For `queries` rows a key head, and at most `keys` keys.
    fn of(queries: i32, kv_heads: i32, keys: i32) -> Self {
        let up = |a: i32, b: i32| (a + b - 1) / b;
        let tile = if queries <= 32 { 32 } else { 64 };
        let tiles = up(queries, tile);
        let key_tiles = up(keys, KEY_TILE);
        let groups = kv_heads * tiles;
        let splits = if key_tiles <= 2 || groups >= TARGET_GROUPS {
            1
        } else {
            MAX_SPLITS
                .min(key_tiles / 2)
                .min(up(TARGET_GROUPS, groups))
                .max(1)
        };
        Self {
            tile,
            tiles,
            splits,
        }
    }

    const fn threads(&self) -> i32 {
        4 * self.tile
    }

    /// The attention's text for this tile.
    fn text(&self) -> Text<'static> {
        let threads = self.threads();
        let stride = threads / 16;
        let holes = [
            ("@TILE@", self.tile),
            ("@THREADS@", threads),
            ("@SIMDGROUPS@", self.tile / 8),
            ("@STAGED@", self.tile * HEAD_DIM),
            ("@BYTES@", 16_384 + 144 * self.tile),
            ("@STRIDE@", stride),
            ("@PASSES@", KEY_TILE / stride),
        ];
        Text {
            name: format!("mtplx_draft_attend_{}", self.tile),
            inputs: &[
                "q",
                "ring_k",
                "ring_v",
                "block_k",
                "block_v",
                "ring_start",
                "ring_end",
                "pos",
            ],
            outputs: &["part_o", "part_m", "part_l"],
            header: include_str!("block_kernels/attend.h.metal").to_owned(),
            source: holes.iter().fold(
                include_str!("block_kernels/attend.metal").to_owned(),
                |text, (hole, value)| text.replace(hole, &value.to_string()),
            ),
        }
    }
}

impl Shape {
    /// Whether the kernels take this drafter's sizes.
    pub(crate) const fn serves(&self, head_dim: i32) -> bool {
        head_dim == HEAD_DIM
            && self.kv_heads > 0
            && self.heads % self.kv_heads == 0
            && self.conv_kernel > 0
            && self.conv_group > 0
    }

    /// The norm's and the rotation's constants, as the texts name them, and a name for their values.
    fn constants(&self) -> (String, String) {
        (
            format!(
                "#define RMS_EPS_LIT {:.9e}f\n#define ROPE_BASE_LIT {:.9e}f\n",
                self.eps, self.rope_base
            ),
            format!("{:x}_{:x}", self.eps.to_bits(), self.rope_base.to_bits()),
        )
    }

    /// `qkv_split_norm_rope`: the joined projection `[1, rows, (heads + 2 * kv_heads) * 128]` split, its queries and
    /// keys normed and rotated from `position` on.
    ///
    /// # Errors
    ///
    /// Fails for another shape or type, or when MLX cannot run the kernel.
    pub(crate) fn block_rows(
        &self,
        joined: &Array,
        norms: [&Array; 2],
        position: i32,
    ) -> Result<BlockRows> {
        let rows = joined.shape().get(1).copied().unwrap_or(0);
        let [q_norm, k_norm] = norms;
        let heads = self.heads + 2 * self.kv_heads;
        check(&[
            (joined, &[1, rows, heads * HEAD_DIM]),
            (q_norm, &[HEAD_DIM]),
            (k_norm, &[HEAD_DIM]),
        ])?;
        let (header, values) = self.constants();
        let text = Text {
            name: format!("mtplx_draft_query_key_value_{values}"),
            inputs: &["qkv", "q_norm_w", "k_norm_w", "pos"],
            outputs: &["q_out", "k_out", "v_out"],
            header,
            source: include_str!("block_kernels/query_key_value.metal").to_owned(),
        };
        let own = |heads: i32| (vec![1, rows, heads, HEAD_DIM], Dtype::Bfloat16);
        // SAFETY: the shapes were just checked. A threadgroup is one head of one row, and its 32 lanes read and
        // write that head's 128 values.
        let made = unsafe {
            run(
                text,
                Launch {
                    inputs: &[
                        joined.clone(),
                        q_norm.clone(),
                        k_norm.clone(),
                        position_array(position),
                    ],
                    outputs: vec![own(self.heads), own(self.kv_heads), own(self.kv_heads)],
                    integers: &[
                        ("NUM_HEADS", self.heads),
                        ("NUM_KV_HEADS", self.kv_heads),
                        ("HEAD_DIM", HEAD_DIM),
                    ],
                    grid: (heads * 32, rows, 1),
                    threads: 32,
                },
            )
        }?;
        let [queries, keys, values] = only(made)?;
        Ok(BlockRows {
            queries,
            keys,
            values,
        })
    }

    /// `kv_split_norm_rope`: the joined projection `[1, rows, 2 * kv_heads * 128]` as the ring holds it, keys (normed
    /// and rotated from `position` on) and values, each `[1, kv_heads, rows, 128]`.
    ///
    /// # Errors
    ///
    /// As [`Shape::block_rows`].
    pub(crate) fn context_rows(
        &self,
        joined: &Array,
        k_norm: &Array,
        position: i32,
    ) -> Result<(Array, Array)> {
        let rows = joined.shape().get(1).copied().unwrap_or(0);
        check(&[
            (joined, &[1, rows, 2 * self.kv_heads * HEAD_DIM]),
            (k_norm, &[HEAD_DIM]),
        ])?;
        let (header, values) = self.constants();
        let text = Text {
            name: format!("mtplx_draft_key_value_{values}"),
            inputs: &["kv", "k_norm_w", "pos"],
            outputs: &["k_out", "v_out"],
            header,
            source: include_str!("block_kernels/key_value.metal").to_owned(),
        };
        let out = (vec![1, self.kv_heads, rows, HEAD_DIM], Dtype::Bfloat16);
        // SAFETY: as in `block_rows`.
        let made = unsafe {
            run(
                text,
                Launch {
                    inputs: &[joined.clone(), k_norm.clone(), position_array(position)],
                    outputs: vec![out.clone(), out],
                    integers: &[("NUM_KV_HEADS", self.kv_heads), ("HEAD_DIM", HEAD_DIM)],
                    grid: (2 * self.kv_heads * 32, rows, 1),
                    threads: 32,
                },
            )
        }?;
        let [keys, values] = only(made)?;
        Ok((keys, values))
    }

    /// `ring_gqa_attention`: the block's rows over their window of `context` and the block's rows up to their own,
    /// `[1, rows, heads * 128]`. The keys are read in parts, which a second launch weighs together.
    ///
    /// # Errors
    ///
    /// As [`Shape::block_rows`].
    pub(crate) fn attend(&self, own: &BlockRows, context: Context<'_>) -> Result<Array> {
        let rows = own.queries.shape().get(1).copied().unwrap_or(0);
        let capacity = context.keys.shape().get(2).copied().unwrap_or(0);
        let ring = [1, self.kv_heads, capacity, HEAD_DIM];
        let block = [1, rows, self.kv_heads, HEAD_DIM];
        check(&[
            (&own.queries, &[1, rows, self.heads, HEAD_DIM]),
            (&own.keys, &block),
            (&own.values, &block),
            (context.keys, &ring),
            (context.values, &ring),
        ])?;
        if !(0..=capacity).contains(&context.end) || context.window <= 0 || rows == 0 {
            return Err(Error::Config(format!(
                "a block of {rows} rows over {} of {capacity} positions",
                context.end
            )));
        }
        let ratio = self.heads / self.kv_heads;
        let queries = rows * ratio;
        let layout = Layout::of(queries, self.kv_heads, context.window + rows);
        let splits = layout.splits;
        let sizes = [
            ("NUM_HEADS", self.heads),
            ("NUM_KV_HEADS", self.kv_heads),
            ("GQA_RATIO", ratio),
            ("BLOCK_SIZE", rows),
            ("NSPLIT", splits),
            ("RING_CAP", UNWRAPPED),
            ("WINDOW", context.window),
            ("CAUSAL", 1),
        ];
        let part = |shape: &[i32]| (shape.to_vec(), Dtype::Float32);
        let threads = layout.threads();
        let end = position_array(context.end);
        // SAFETY: the shapes were just checked. A key read is of a position in `0..end`, inside the ring's buffer, or
        // of one of the block's `rows`; a threadgroup writes its own part of its own queries.
        let parts = unsafe {
            run(
                layout.text(),
                Launch {
                    inputs: &[
                        own.queries.clone(),
                        context.keys.clone(),
                        context.values.clone(),
                        own.keys.clone(),
                        own.values.clone(),
                        position_array(0),
                        end.clone(),
                        end,
                    ],
                    outputs: vec![
                        part(&[self.kv_heads, queries, splits, HEAD_DIM]),
                        part(&[self.kv_heads, queries, splits]),
                        part(&[self.kv_heads, queries, splits]),
                    ],
                    integers: &sizes,
                    grid: (layout.tiles * threads, self.kv_heads, splits),
                    threads,
                },
            )
        }?;
        let text = Text {
            name: "mtplx_draft_combine".to_owned(),
            inputs: &["part_o", "part_m", "part_l"],
            outputs: &["out"],
            header: include_str!("block_kernels/combine.h.metal").to_owned(),
            source: include_str!("block_kernels/combine.metal").to_owned(),
        };
        // SAFETY: the parts have the shapes just asked for, and a threadgroup is one query of one key head.
        let made = unsafe {
            run(
                text,
                Launch {
                    inputs: &parts,
                    outputs: vec![(vec![1, rows, self.heads * HEAD_DIM], Dtype::Bfloat16)],
                    integers: sizes.split_at(5).0,
                    grid: (queries * HEAD_DIM, self.kv_heads, 1),
                    threads: HEAD_DIM,
                },
            )
        }?;
        let [out] = only(made)?;
        Ok(out)
    }

    /// `gated_conv_causal`: `x` `[1, rows, width]` convolved over its rows by `base` `[2, kernel, width]` plus the
    /// predicted `kernels` (`[.., 2 * kernel * width / group]` a row), on `side`, and added to `residual`.
    ///
    /// # Errors
    ///
    /// As [`Shape::block_rows`].
    pub(crate) fn convolve(
        &self,
        x: &Array,
        [base, kernels]: [&Array; 2],
        side: i32,
        residual: Option<&Array>,
    ) -> Result<Array> {
        let shape = x.shape().to_vec();
        let &[1, rows, width] = shape.as_slice() else {
            return Err(Error::Config(format!("a convolution over {shape:?}")));
        };
        let predicted = [rows, 2, self.conv_kernel, width / self.conv_group];
        check(&[
            (x, &shape),
            (base, &[2, self.conv_kernel, width]),
            (kernels, &predicted),
            (residual.unwrap_or(x), &shape),
        ])?;
        let text = Text {
            name: "mtplx_draft_convolve".to_owned(),
            inputs: &["x", "base", "kernels", "residual"],
            outputs: &["out"],
            header: String::new(),
            source: include_str!("block_kernels/convolve.metal").to_owned(),
        };
        // SAFETY: the shapes were just checked, a row reads back no further than row 0, and a thread writes its own
        // value of `[1, rows, width]`.
        let made = unsafe {
            run(
                text,
                Launch {
                    inputs: &[
                        x.clone(),
                        base.clone(),
                        kernels.clone(),
                        residual.unwrap_or(x).clone(),
                    ],
                    outputs: vec![(shape, Dtype::Bfloat16)],
                    integers: &[
                        ("WIDTH", width),
                        ("KERNEL", self.conv_kernel),
                        ("GROUP", self.conv_group),
                        ("SIDE", side),
                        ("ADDS", i32::from(residual.is_some())),
                    ],
                    grid: (width, rows, 1),
                    threads: width.clamp(32, 256),
                },
            )
        }?;
        let [out] = only(made)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use mtplx_mlx::mlx_rs::random;
    use serde::Deserialize;
    use sha2::{Digest, Sha256};

    use super::*;

    const DRAFTER: Shape = Shape {
        heads: 16,
        kv_heads: 2,
        eps: 1e-6,
        rope_base: 1e7,
        conv_kernel: 2,
        conv_group: 16,
    };
    const HIDDEN: i32 = 2048;
    const WINDOW: i32 = 2048;

    /// `block-draft-ref.json`, as `block_draft_ref.py` writes it.
    #[derive(Deserialize)]
    struct Reference {
        attention: Vec<Attention>,
        split: Vec<Split>,
        convolution: Vec<Convolution>,
    }

    #[derive(Deserialize)]
    struct Attention {
        rows: i32,
        held: i32,
        capacity: i32,
        seed: u64,
        out: String,
    }

    #[derive(Deserialize)]
    struct Split {
        rows: i32,
        position: i32,
        seed: u64,
        qkv: Vec<String>,
        kv: Vec<String>,
    }

    #[derive(Deserialize)]
    struct Convolution {
        rows: i32,
        side: i32,
        adds: bool,
        seed: u64,
        out: String,
    }

    /// The reference, or `None` on a GPU without tensor units, whose rounding it does not record.
    fn reference() -> Option<Reference> {
        if !mtplx_mlx::tensor_units() {
            eprintln!("skipped: no tensor units");
            return None;
        }
        let text = include_str!("../../../tools/parity/block-draft-ref.json");
        Some(serde_json::from_str(text).expect("block-draft-ref.json"))
    }

    fn normal(shape: &[i32], seed: u64) -> Result<Array> {
        Ok(
            random::normal::<f32>(shape, None, None, &random::key(seed)?)?
                .as_dtype(Dtype::Bfloat16)?,
        )
    }

    fn digest(array: &Array) -> Result<String> {
        let bits = array.view_dtype(Dtype::Uint16)?.contiguous()?;
        bits.eval()?;
        let mut hash = Sha256::new();
        for word in bits.as_slice::<u16>() {
            hash.update(word.to_le_bytes());
        }
        Ok(hash.finalize().iter().fold(String::new(), |mut hex, byte| {
            write!(hex, "{byte:02x}").expect("a string takes text");
            hex
        }))
    }

    #[test]
    fn the_attention_gives_pythons_bits() -> Result<()> {
        for case in reference().map_or_else(Vec::new, |reference| reference.attention) {
            let ring = [1, DRAFTER.kv_heads, case.capacity, HEAD_DIM];
            let block = [1, case.rows, DRAFTER.kv_heads, HEAD_DIM];
            let own = BlockRows {
                queries: normal(&[1, case.rows, DRAFTER.heads, HEAD_DIM], case.seed)?,
                keys: normal(&block, case.seed + 3)?,
                values: normal(&block, case.seed + 4)?,
            };
            let context = Context {
                keys: &normal(&ring, case.seed + 1)?,
                values: &normal(&ring, case.seed + 2)?,
                end: case.held,
                window: WINDOW,
            };
            let out = DRAFTER.attend(&own, context)?;
            assert_eq!(
                digest(&out)?,
                case.out,
                "{} rows over {} of {}",
                case.rows,
                case.held,
                case.capacity
            );
        }
        Ok(())
    }

    #[test]
    fn the_splits_give_pythons_bits() -> Result<()> {
        for case in reference().map_or_else(Vec::new, |reference| reference.split) {
            let (q_norm, k_norm) = (
                normal(&[HEAD_DIM], case.seed + 1)?,
                normal(&[HEAD_DIM], case.seed + 2)?,
            );
            let heads = DRAFTER.heads + 2 * DRAFTER.kv_heads;
            let joined = normal(&[1, case.rows, heads * HEAD_DIM], case.seed)?;
            let own = DRAFTER.block_rows(&joined, [&q_norm, &k_norm], case.position)?;
            let got = [&own.queries, &own.keys, &own.values].map(digest);
            assert_eq!(got.into_iter().collect::<Result<Vec<_>>>()?, case.qkv);
            let joined = normal(
                &[1, case.rows, 2 * DRAFTER.kv_heads * HEAD_DIM],
                case.seed + 3,
            )?;
            let (keys, values) = DRAFTER.context_rows(&joined, &k_norm, case.position)?;
            assert_eq!(vec![digest(&keys)?, digest(&values)?], case.kv);
        }
        Ok(())
    }

    #[test]
    fn the_convolutions_give_pythons_bits() -> Result<()> {
        for case in reference().map_or_else(Vec::new, |reference| reference.convolution) {
            let shape = [1, case.rows, HIDDEN];
            let residual = normal(&shape, case.seed + 3)?;
            let out = DRAFTER.convolve(
                &normal(&shape, case.seed)?,
                [
                    &normal(&[2, DRAFTER.conv_kernel, HIDDEN], case.seed + 1)?,
                    &normal(
                        &[
                            case.rows,
                            2,
                            DRAFTER.conv_kernel,
                            HIDDEN / DRAFTER.conv_group,
                        ],
                        case.seed + 2,
                    )?,
                ],
                case.side,
                case.adds.then_some(&residual),
            )?;
            assert_eq!(
                digest(&out)?,
                case.out,
                "{} rows, side {}",
                case.rows,
                case.side
            );
        }
        Ok(())
    }

    /// `ring_gqa_dispatch_geometry` for the shipped drafter, and for a short window.
    #[test]
    fn the_layout_is_pythons() {
        let layout = |tile, tiles, splits| Layout {
            tile,
            tiles,
            splits,
        };
        assert_eq!(Layout::of(32, 2, 2052), layout(32, 1, 32));
        assert_eq!(Layout::of(48, 2, 2054), layout(64, 1, 32));
        assert_eq!(Layout::of(64, 2, 2056), layout(64, 1, 32));
        assert_eq!(Layout::of(32, 2, 60), layout(32, 1, 1));
        assert_eq!(Layout::of(32, 2, 300), layout(32, 1, 5));
    }
}
