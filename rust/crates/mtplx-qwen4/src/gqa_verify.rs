//! The GQA-sharing decode SDPA for verify rows (phase 5 item 8 of the port
//! plan; the optimization study, sections 4.2 and 5, row 15).
//!
//! A verify forward attends `R` query rows of `heads` query heads over keys
//! shared by groups of `gqa` heads. Every row must come out as its one-token
//! decode computes it, or greedy speculation stops matching the one-token
//! decode (item 6's `RowStable`): the port does that today with one MLX SDPA
//! call per group of at most `32 / gqa` rows, each row given a boolean mask
//! (`attention::grouped_attention`), or one call per row.
//!
//! This module computes all the rows in one or two launches instead, each
//! query vector with MLX 0.32.2's own one-row decode arithmetic
//! (`sdpa_vector.h`), copied, not reworded:
//! - Below the key count where MLX takes its 2-pass kernel for a one-row call
//!   (1,024 keys on GPUs whose architecture ends in `s` or `d`, 4,096 on
//!   others), `one_pass.metal` is `sdpa_vector`: a threadgroup per (head, row).
//! - From there, `two_pass_1.metal` is `sdpa_vector_2pass_1` at MLX's block
//!   count for that key count, but each threadgroup serves all `gqa * R`
//!   vectors of its KV head, `VPS` vectors per simdgroup: a simdgroup reads
//!   each key and value once for its vectors, and the group's simdgroups read
//!   the same key together, so a K/V block is loaded once per KV group where
//!   MLX's grouped calls load it once per call (and stop at 32 vectors).
//!   `two_pass_2.metal` is `sdpa_vector_2pass_2` as it stands.
//!
//! A row's causal limit comes from its index (`start + row + 1` keys), so a
//! dense verify builds no mask arrays; a QSA selection's per-row masks go in
//! as one boolean array. Rows whose one-row calls would take different
//! kernels or block counts go in separate launches. Each launch shape is
//! proven bit-identical to the one-row SDPA calls at first use, on the
//! call's own inputs, and a failed proof sends that shape back to the
//! caller's path for the life of the process.
//!
//! `MTPLX_QWEN4_GQA_VERIFY_SDPA` turns the lane on or off (`1`, `true`, `yes`,
//! `on` / `0`, `false`, `no`, `off`); see [`GqaVerifySdpa::enabled`] for the
//! default.

use std::cell::{Cell, OnceCell};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock, PoisonError};

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput,
    ScaledDotProductAttentionMask, TemplateArg, scaled_dot_product_attention,
};
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{arange, concatenate, le, zeros_dtype};
use mtplx_mlx::mlx_rs::{Array, Device, DeviceInfoValue, Dtype, transforms};

use crate::gdn::dims4;
use crate::{Error, Result};

/// The environment switch.
pub const SWITCH_ENV: &str = "MTPLX_QWEN4_GQA_VERIFY_SDPA";

/// The most query rows one call serves: a verify round's widest.
pub const MAX_ROWS: i32 = 16;

/// The switch's value when it is unset.
const DEFAULT_ON: bool = false;

thread_local! {
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
    /// The kernels, built on first use; the handles are not `Send`.
    static KERNELS: [OnceCell<std::result::Result<MetalKernel, String>>; 3] =
        const { [OnceCell::new(), OnceCell::new(), OnceCell::new()] };
    /// The mask input of a launch without a mask, which the kernel never reads.
    static NO_MASK: Array = Array::from_slice(&[false], &[1]);
}

/// `MTPLX_QWEN4_GQA_VERIFY_SDPA`, read once.
static SWITCH: LazyLock<bool> =
    LazyLock::new(|| switch_value(std::env::var(SWITCH_ENV).ok().as_deref()));

/// MLX's `MLX_SDPA_BLOCKS` override of the 2-pass block count.
static BLOCKS_OVERRIDE: LazyLock<Option<i32>> = LazyLock::new(|| {
    std::env::var("MLX_SDPA_BLOCKS")
        .ok()
        .and_then(|raw| raw.trim().parse::<i32>().ok())
        .filter(|&blocks| blocks > 0)
        .map(|blocks| (blocks + 31) / 32 * 32)
});

static CALLS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Each launch shape's proof verdict: the layout it serves with, or `None`
/// when its proof failed.
static PROOFS: LazyLock<Mutex<HashMap<ProofKey, Option<Layout>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The switch's reading of `raw`: on for `1`, `true`, `yes` or `on`, off for
/// `0`, `false`, `no` or `off`, [`DEFAULT_ON`] otherwise.
fn switch_value(raw: Option<&str>) -> bool {
    match raw.map(|value| value.trim().to_ascii_lowercase()) {
        Some(value) if ["1", "true", "yes", "on"].contains(&value.as_str()) => true,
        Some(value) if ["0", "false", "no", "off"].contains(&value.as_str()) => false,
        _ => DEFAULT_ON,
    }
}

/// A thread's choice of the lane, in place of [`SWITCH_ENV`]: for tools and
/// tests that run both paths in one process. Only graph building reads it,
/// so a guard must cover the forward call.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct GqaVerifySdpa {
    previous: Option<bool>,
}

impl GqaVerifySdpa {
    /// Use the lane (`true`) or never (`false`) until the guard drops.
    pub fn force(on: bool) -> Self {
        Self {
            previous: FORCED.replace(Some(on)),
        }
    }

    /// Whether verify attention on this thread may take the lane: the
    /// guard's choice, else [`SWITCH_ENV`], off when unset.
    #[must_use]
    pub fn enabled() -> bool {
        FORCED.get().unwrap_or(*SWITCH)
    }
}

impl Drop for GqaVerifySdpa {
    fn drop(&mut self) {
        FORCED.set(self.previous);
    }
}

/// Diagnostic counters of the lane.
#[derive(Debug, Clone, Copy)]
pub struct GqaVerifyStats {
    /// Verify attention calls the lane served.
    pub calls: u64,
    /// Calls it handed back to the caller's path.
    pub fallbacks: u64,
    /// Launch shapes proven bit-identical to one-row calls.
    pub proofs_passed: u64,
    /// Launch shapes whose proof failed.
    pub proofs_failed: u64,
}

/// The lane's counters since the process started.
#[must_use]
pub fn stats() -> GqaVerifyStats {
    let proofs = PROOFS.lock().unwrap_or_else(PoisonError::into_inner);
    let passed = proofs.values().filter(|verdict| verdict.is_some()).count();
    GqaVerifyStats {
        calls: CALLS.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
        proofs_passed: u64::try_from(passed).unwrap_or(u64::MAX),
        proofs_failed: u64::try_from(proofs.len() - passed).unwrap_or(u64::MAX),
    }
}

/// The kernel a one-row MLX 0.32.2 SDPA call takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Pass {
    /// `sdpa_vector`.
    One,
    /// `sdpa_vector_2pass_1` and `_2` at this many blocks.
    Two { blocks: i32 },
}

/// The last letter of this GPU's architecture name (`applegpu_g17s`: `s`),
/// as MLX's `get_architecture().back()` reads it; `?` when unknown.
fn device_class() -> u8 {
    static CLASS: OnceLock<u8> = OnceLock::new();
    *CLASS.get_or_init(|| {
        Device::gpu()
            .info()
            .ok()
            .and_then(|info| match info.get("architecture") {
                Some(DeviceInfoValue::String(name)) => name.trim().bytes().last(),
                _ => None,
            })
            .unwrap_or(b'?')
    })
}

/// The kernel MLX 0.32.2's `ScaledDotProductAttention::eval_gpu` and
/// `sdpa_vector_2pass` pick for one query row over `keys` keys at
/// `gqa` query heads per KV head, on a GPU of architecture class `class`
/// (`scaled_dot_product_attention.cpp`).
fn one_row_pass(keys: i32, gqa: i32, class: u8) -> Pass {
    let two_pass = (matches!(class, b'd' | b's') && keys >= 1024) || (gqa > 1 && keys >= 4096);
    if !two_pass {
        return Pass::One;
    }
    // One row: `n_simds` is the GQA factor.
    let n_simds = gqa;
    let blocks = match class {
        b's' => {
            if keys > 1024 && n_simds > 4 {
                if keys <= 8192 {
                    128
                } else if keys <= 32768 {
                    256
                } else if keys <= 65536 {
                    512
                } else {
                    1024
                }
            } else {
                64
            }
        }
        b'd' => {
            if n_simds <= 2 && keys > 8192 {
                256
            } else if n_simds >= 6 && (16384..65536).contains(&keys) {
                512
            } else if n_simds >= 6 && keys >= 65536 {
                1024
            } else {
                128
            }
        }
        _ => {
            if n_simds >= 4 {
                64
            } else {
                32
            }
        }
    };
    Pass::Two {
        blocks: BLOCKS_OVERRIDE.unwrap_or(blocks),
    }
}

/// Whether MLX 0.32.2 runs a one-row call without a mask on its
/// `sdpa_vector_2pass_1_gqa` variant, whose arithmetic this lane does not
/// copy (head dim 64 or 128 at GQA 8 from 8,192 keys, always 2-pass).
fn takes_gqa_variant(keys: i32, gqa: i32, head_dim: i32, masked: bool) -> bool {
    !masked && gqa == 8 && matches!(head_dim, 64 | 128) && keys >= 8192
}

/// One launch shape, for its proof verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ProofKey {
    dtype: Dtype,
    head_dim: i32,
    gqa: i32,
    rows: i32,
    pass: Pass,
    masked: bool,
}

/// How a launch lays out the 2-pass first kernel's `vectors` query vectors
/// of a KV head: `vps` per simdgroup, `simdgroups` per threadgroup, `chunks`
/// threadgroups per KV head and block. The one-pass kernel has one layout,
/// the default. A vector's arithmetic is the same in every layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Layout {
    vps: i32,
    simdgroups: i32,
    chunks: i32,
}

impl Layout {
    /// `vectors` in threadgroups of at most `simdgroups` simdgroups of `vps`
    /// vectors each, spread evenly over the fewest threadgroups.
    fn new(vectors: i32, simdgroups: i32, vps: i32) -> Self {
        let chunks = (vectors + simdgroups * vps - 1) / (simdgroups * vps);
        let per_chunk = (vectors + chunks - 1) / chunks;
        Self {
            vps,
            simdgroups: (per_chunk + vps - 1) / vps,
            chunks,
        }
    }

    /// The layouts a 2-pass launch tries, widest first, each one the proof
    /// takes when MLX rejects the one before (a GPU allows fewer threads in
    /// a group than the kernel's registers need, as MP-M2 does at 1,024):
    /// every vector of a KV head in one group of at most 32 simdgroups, then
    /// groups of 16 simdgroups of up to 2 vectors, then of 8 simdgroups of
    /// one vector (MLX's own size for one row at GQA 8).
    fn candidates(vectors: i32) -> Vec<Self> {
        let mut layouts = vec![
            Self::new(vectors, 32, (vectors + 31) / 32),
            Self::new(vectors, 16, ((vectors + 15) / 16).min(2)),
            Self::new(vectors, 8, 1),
        ];
        layouts.dedup();
        layouts
    }

    /// The layouts kernel `pass` tries for `vectors` query vectors per KV
    /// head: the one-pass kernel's one, or the 2-pass candidates.
    fn for_pass(pass: Pass, vectors: i32) -> Vec<Self> {
        match pass {
            Pass::One => vec![Self::default()],
            Pass::Two { .. } => Self::candidates(vectors),
        }
    }
}

/// The lane's kernels.
#[derive(Clone, Copy)]
enum Kernel {
    OnePass,
    TwoPass1,
    TwoPass2,
}

impl Kernel {
    /// Build the kernel: name, inputs, outputs and source.
    fn build(self) -> std::result::Result<MetalKernel, String> {
        let (name, inputs, outputs, source): (&str, &[&str], &[&str], &str) = match self {
            Self::OnePass => (
                "mtplx_gqa_verify_sdpa_1pass",
                &["q", "k", "v", "mask", "params"],
                &["out"],
                include_str!("gqa_verify/one_pass.metal"),
            ),
            Self::TwoPass1 => (
                "mtplx_gqa_verify_sdpa_2pass_1",
                &["q", "k", "v", "mask", "params"],
                &["partials", "sums", "maxs"],
                include_str!("gqa_verify/two_pass_1.metal"),
            ),
            Self::TwoPass2 => (
                "mtplx_gqa_verify_sdpa_2pass_2",
                &["partials", "sums", "maxs", "blocks"],
                &["out"],
                include_str!("gqa_verify/two_pass_2.metal"),
            ),
        };
        MetalKernel::new(
            name,
            inputs,
            outputs,
            source,
            MetalKernelOptions {
                header: String::new(),
                ensure_row_contiguous: false,
                atomic_outputs: false,
            },
        )
        .map_err(|e| e.to_string())
    }

    /// Run the thread's kernel once.
    ///
    /// # Safety
    ///
    /// The launch must keep the kernel's reads inside its inputs and its
    /// writes inside its outputs.
    unsafe fn launch(
        self,
        inputs: &[&Array],
        outputs: &[MetalKernelOutput],
        grid: (i32, i32, i32),
        group: (i32, i32, i32),
        template_args: &[(&str, TemplateArg)],
    ) -> Result<Vec<Array>> {
        KERNELS.with(|cells| {
            let kernel = cells[self as usize]
                .get_or_init(|| self.build())
                .as_ref()
                .map_err(|e| Error::Config(format!("GQA verify SDPA kernel: {e}")))?;
            let template_args = template_args
                .iter()
                .map(|(name, arg)| ((*name).to_owned(), *arg))
                .collect();
            // SAFETY: the caller's contract.
            unsafe {
                kernel.apply(
                    inputs,
                    outputs,
                    grid,
                    group,
                    MetalKernelApplyOptions {
                        template_args,
                        ..Default::default()
                    },
                )
            }
            .map_err(Error::from)
        })
    }
}

/// The inputs of one launch: `rows` query rows (`q`, `[1, heads, rows,
/// head_dim]`, any strides with a contiguous last axis) whose first sees
/// `first + 1` keys, over `keys` and `values` (`[1, kv_heads, >= first +
/// rows, head_dim]`, likewise), with `mask` (`[rows, first + rows]` bool,
/// row-contiguous) when the rows have one.
struct Launch<'a> {
    q: &'a Array,
    keys: &'a Array,
    values: &'a Array,
    mask: Option<&'a Array>,
    first: i32,
    scale: f32,
}

impl Launch<'_> {
    fn dims(&self) -> (i32, i32, i32, i32) {
        let shape = self.q.shape();
        (shape[1], self.keys.shape()[1], shape[2], shape[3])
    }

    /// The kernels' `params`: the first row's key count less one, the mask's
    /// row stride, and the scale's bits.
    fn params(&self) -> Array {
        let rows = self.q.shape()[2];
        let scale = i32::from_ne_bytes(self.scale.to_ne_bytes());
        Array::from_slice(&[self.first, self.first + rows, scale], &[3])
    }

    /// A launch of `kernel` writing one output row per (head, row)
    /// threadgroup in `[1, rows, heads, head_dim]`, returned as the
    /// `[1, heads, rows, head_dim]` view the attention output takes.
    fn rows_out(
        &self,
        kernel: Kernel,
        inputs: &[&Array],
        template_args: &[(&str, TemplateArg)],
    ) -> Result<Array> {
        let (heads, _, rows, head_dim) = self.dims();
        let outputs = [MetalKernelOutput {
            shape: vec![1, rows, heads, head_dim],
            dtype: self.q.dtype(),
        }];
        // SAFETY: each kernel's own contract below; both write only output
        // row (row, head) from threadgroup (head, row).
        let mut out = unsafe {
            kernel.launch(
                inputs,
                &outputs,
                (1024 * heads, rows, 1),
                (1024, 1, 1),
                template_args,
            )
        }?;
        let out = out
            .pop()
            .ok_or_else(|| Error::Config("GQA verify SDPA output".into()))?;
        Ok(out.transpose_axes(&[0, 2, 1, 3])?)
    }

    /// The `sdpa_vector` launch.
    fn one_pass(&self) -> Result<Array> {
        let (heads, kv_heads, _, head_dim) = self.dims();
        let params = self.params();
        let no_mask = NO_MASK.with(Array::clone);
        let mask = self.mask.unwrap_or(&no_mask);
        // SAFETY (for `rows_out`): threadgroup (head, row) reads its query
        // row, the keys and values of its KV head below `first + row + 1`
        // (the inputs hold at least `first + rows`), and its mask row below
        // that count.
        self.rows_out(
            Kernel::OnePass,
            &[self.q, self.keys, self.values, mask, &params],
            &[
                ("T", TemplateArg::Dtype(self.q.dtype())),
                ("D", TemplateArg::Int(head_dim)),
                ("GQA", TemplateArg::Int(heads / kv_heads)),
                ("HAS_MASK", TemplateArg::Bool(self.mask.is_some())),
            ],
        )
    }

    /// The 2-pass launches at `blocks` blocks, the first in `layout`.
    fn two_pass(&self, blocks: i32, layout: Layout) -> Result<Array> {
        let (heads, kv_heads, rows, head_dim) = self.dims();
        let gqa = heads / kv_heads;
        let dtype = self.q.dtype();
        let params = self.params();
        let no_mask = NO_MASK.with(Array::clone);
        let mask = self.mask.unwrap_or(&no_mask);
        let Layout {
            vps,
            simdgroups,
            chunks,
        } = layout;
        let partial_outputs = [
            MetalKernelOutput {
                shape: vec![1, heads, rows, blocks, head_dim],
                dtype,
            },
            MetalKernelOutput {
                shape: vec![1, heads, rows, blocks],
                dtype: Dtype::Float32,
            },
            MetalKernelOutput {
                shape: vec![1, heads, rows, blocks],
                dtype: Dtype::Float32,
            },
        ];
        // SAFETY: threadgroup (KV head and chunk, block) reads its vectors'
        // query rows, the keys and values of its KV head below
        // `first + rows`, and mask rows below each row's count; every
        // (vector, block) slot of the three outputs is written by exactly one
        // simdgroup.
        let partials = unsafe {
            Kernel::TwoPass1.launch(
                &[self.q, self.keys, self.values, mask, &params],
                &partial_outputs,
                (32 * simdgroups, kv_heads * chunks, blocks),
                (32 * simdgroups, 1, 1),
                &[
                    ("T", TemplateArg::Dtype(dtype)),
                    ("D", TemplateArg::Int(head_dim)),
                    ("GQA", TemplateArg::Int(gqa)),
                    ("R", TemplateArg::Int(rows)),
                    ("VPS", TemplateArg::Int(vps)),
                    ("SG", TemplateArg::Int(simdgroups)),
                    ("CHUNKS", TemplateArg::Int(chunks)),
                    ("BLOCKS", TemplateArg::Int(blocks)),
                    ("HAS_MASK", TemplateArg::Bool(self.mask.is_some())),
                ],
            )
        }?;
        let [partials, sums, maxs] = <[Array; 3]>::try_from(partials)
            .map_err(|parts| Error::Config(format!("{} 2-pass outputs", parts.len())))?;
        // SAFETY (for `rows_out`): threadgroup (head, row) reads that
        // vector's `blocks` partials, sums and maxs.
        self.rows_out(
            Kernel::TwoPass2,
            &[&partials, &sums, &maxs, &Array::from_int(blocks)],
            &[
                ("T", TemplateArg::Dtype(dtype)),
                ("D", TemplateArg::Int(head_dim)),
            ],
        )
    }

    /// The launch of kernel `pass`, the 2-pass first kernel in `layout`.
    fn run(&self, pass: Pass, layout: Layout) -> Result<Array> {
        match pass {
            Pass::One => self.one_pass(),
            Pass::Two { blocks } => self.two_pass(blocks, layout),
        }
    }
}

/// The one-row SDPA call a one-token decode makes for verify row `row` (at
/// position `start + row`): its query row over the keys up to its position,
/// with its own QSA mask when it has one. The reference every launch is
/// proven against, and the call `attention::per_row_attention` makes.
fn one_row_call(
    q: &Array,
    keys: &Array,
    values: &Array,
    scale: f32,
    start: i32,
    row: i32,
    mask: Option<&Array>,
) -> Result<Array> {
    let seen = start + row + 1;
    Ok(scaled_dot_product_attention(
        q.index((.., .., row..row + 1)),
        keys.index((.., .., ..seen)),
        values.index((.., .., ..seen)),
        scale,
        mask.map(ScaledDotProductAttentionMask::Array),
        None,
    )?)
}

/// Whether two arrays hold the same bits.
fn same_bits(a: &Array, b: &Array) -> Result<bool> {
    if a.dtype() != b.dtype() || a.shape() != b.shape() {
        return Ok(false);
    }
    let word = match a.dtype() {
        Dtype::Bfloat16 | Dtype::Float16 => Some(Dtype::Uint16),
        Dtype::Float32 => Some(Dtype::Uint32),
        _ => None,
    };
    Ok(match word {
        Some(word) => a.view_dtype(word)?.eq_exact(b.view_dtype(word)?)?,
        None => a.eq_exact(b)?,
    })
}

/// One verify attention call: `q` (`[1, heads, rows, head_dim]`, the
/// positions `start..start + rows`) over `keys` and `values`
/// (`[1, kv_heads, keys, head_dim]` with at least `start + rows` keys), at
/// `scale`, each row with its QSA mask from `row_masks` where it has one.
#[derive(Clone, Copy)]
pub(crate) struct VerifyCall<'a> {
    pub q: &'a Array,
    pub keys: &'a Array,
    pub values: &'a Array,
    pub scale: f32,
    pub start: i32,
    pub row_masks: Option<&'a [Option<Array>]>,
}

impl VerifyCall<'_> {
    fn row_mask(&self, row: i32) -> Option<&Array> {
        self.row_masks
            .and_then(|masks| masks.get(usize::try_from(row).ok()?))
            .and_then(Option::as_ref)
    }

    /// Whether the lane can serve this call's shapes at all.
    fn eligible(&self) -> bool {
        let (q, keys, values) = (self.q, self.keys, self.values);
        let (qs, ks, vs) = (q.shape(), keys.shape(), values.shape());
        if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 {
            return false;
        }
        let (heads, rows, head_dim) = (qs[1], qs[2], qs[3]);
        let kv_heads = ks[1];
        qs[0] == 1
            && ks[0] == 1
            && vs[0] == 1
            && (2..=MAX_ROWS).contains(&rows)
            && kv_heads > 0
            && vs[1] == kv_heads
            && heads % kv_heads == 0
            && head_dim % 32 == 0
            && ks[3] == head_dim
            && vs[3] == head_dim
            && ks[2] >= self.start + rows
            && vs[2] >= self.start + rows
            && matches!(q.dtype(), Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32)
            && keys.dtype() == q.dtype()
            && values.dtype() == q.dtype()
            && [q, keys, values]
                .iter()
                .all(|array| array.strides().last() == Some(&1))
    }

    /// The `[rows, start + run.end]` boolean mask of verify rows `run`: each
    /// row's QSA mask padded with `false`, or its causal row
    /// `key <= start + row` where it has none.
    fn mask_rows(&self, run: Range<i32>) -> Result<Array> {
        let stride = self.start + run.end;
        let rows = run
            .map(|row| -> Result<Array> {
                Ok(match self.row_mask(row) {
                    Some(mask) => {
                        let mask = mask.reshape(&[1, -1])?;
                        let pad = stride - mask.shape()[1];
                        if pad > 0 {
                            concatenate(&[&mask, &zeros_dtype(&[1, pad], Dtype::Bool)?], 1)?
                        } else {
                            mask
                        }
                    }
                    None => le(
                        &arange::<_, i32>(0, stride, 1)?,
                        Array::from_int(self.start + row),
                    )?
                    .reshape(&[1, stride])?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(concatenate(&rows.iter().collect::<Vec<_>>(), 0)?)
    }

    /// The first use of launch shape `key` (verify rows `run`, kernel
    /// `pass`): its output in the first of `layouts` MLX runs, if that gives
    /// every row bit-identical to its one-row SDPA call, recorded as `key`'s
    /// verdict. A layout MLX rejects (a threadgroup wider than the GPU allows
    /// the kernel) passes to the next; a layout whose bits differ, or no
    /// layout that runs, fails the shape.
    fn prove(
        &self,
        launch: &Launch,
        pass: Pass,
        run: Range<i32>,
        key: ProofKey,
        layouts: &[Layout],
    ) -> Result<Option<Array>> {
        let refs = run
            .map(|row| {
                one_row_call(
                    self.q,
                    self.keys,
                    self.values,
                    self.scale,
                    self.start,
                    row,
                    self.row_mask(row),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let reference = concatenate(&refs.iter().collect::<Vec<_>>(), 2)?;
        // The launch's inputs are evaluated before any layout runs, so a
        // launch MLX rejects mid-graph leaves none of them half scheduled for
        // the next layout to read.
        let mut ready = vec![&reference, launch.q, launch.keys, launch.values];
        ready.extend(launch.mask);
        transforms::eval(ready)?;
        let mut verdict = None;
        for &layout in layouts {
            let out = launch.run(pass, layout)?;
            if let Err(error) = out.eval() {
                eprintln!(
                    "[mtplx-qwen4] GQA verify SDPA: {key:?} in {layout:?} did not run: {error}"
                );
                continue;
            }
            if same_bits(&out, &reference)? {
                verdict = Some((layout, out));
            }
            break;
        }
        PROOFS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, verdict.as_ref().map(|(layout, _)| *layout));
        if verdict.is_none() {
            eprintln!(
                "[mtplx-qwen4] GQA verify SDPA: {key:?} differs from one-row SDPA calls or \
                 does not run; that shape stays on the caller's path"
            );
        }
        Ok(verdict.map(|(_, out)| out))
    }
}

/// The verify attention of `call`, each row bit-identical to the one-row
/// SDPA call its one-token decode makes ([`one_row_call`]): `None` when the
/// lane is off, the call is outside its shapes (one batch row, 2 to
/// [`MAX_ROWS`] rows, a contiguous head axis, equal query, key and value head
/// dims that are a multiple of 32, a whole GQA factor), or a launch shape's
/// proof failed; the caller then runs its own path.
///
/// # Errors
///
/// Fails when MLX rejects a launch, a mask op or a proof's reference call.
pub(crate) fn attend(call: &VerifyCall) -> Result<Option<Array>> {
    if !GqaVerifySdpa::enabled() {
        return Ok(None);
    }
    let out = serve(call)?;
    let counter = if out.is_some() { &CALLS } else { &FALLBACKS };
    counter.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

/// [`attend`] without the switch or the counters. Rows whose one-row calls
/// take different kernels or block counts go in separate launches.
fn serve(call: &VerifyCall) -> Result<Option<Array>> {
    if !call.eligible() {
        return Ok(None);
    }
    let [_, heads, rows, head_dim] = dims4(call.q)?;
    let gqa = heads / call.keys.shape()[1];
    let class = device_class();
    let mut runs: Vec<(Range<i32>, Pass)> = Vec::new();
    for row in 0..rows {
        let keys = call.start + row + 1;
        if takes_gqa_variant(keys, gqa, head_dim, call.row_mask(row).is_some()) {
            return Ok(None);
        }
        let pass = one_row_pass(keys, gqa, class);
        match runs.last_mut() {
            Some((run, last)) if *last == pass => run.end = row + 1,
            _ => runs.push((row..row + 1, pass)),
        }
    }
    let mut outputs = Vec::with_capacity(runs.len());
    for (run, pass) in runs {
        let run_rows = run.end - run.start;
        let masked = run.clone().any(|row| call.row_mask(row).is_some());
        let key = ProofKey {
            dtype: call.q.dtype(),
            head_dim,
            gqa,
            rows: run_rows,
            pass,
            masked,
        };
        let verdict = PROOFS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
            .copied();
        if verdict == Some(None) {
            return Ok(None);
        }
        let mask = masked.then(|| call.mask_rows(run.clone())).transpose()?;
        let queries = if run_rows == rows {
            call.q.clone()
        } else {
            call.q.index((.., .., run.clone()))
        };
        let launch = Launch {
            q: &queries,
            keys: call.keys,
            values: call.values,
            mask: mask.as_ref(),
            first: call.start + run.start,
            scale: call.scale,
        };
        let out = match verdict {
            Some(Some(layout)) => launch.run(pass, layout)?,
            _ => match call.prove(
                &launch,
                pass,
                run,
                key,
                &Layout::for_pass(pass, gqa * run_rows),
            )? {
                Some(out) => out,
                None => return Ok(None),
            },
        };
        outputs.push(out);
    }
    Ok(Some(match <[Array; 1]>::try_from(outputs) {
        Ok([out]) => out,
        Err(outputs) => concatenate(&outputs.iter().collect::<Vec<_>>(), 2)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::{
        Launch, Layout, MAX_ROWS, PROOFS, Pass, ProofKey, VerifyCall, device_class, one_row_call,
        one_row_pass, same_bits, serve, switch_value,
    };
    use crate::gdn::inv_sqrt;
    use crate::qsa::tests::bf16_normal;
    use crate::{Error, Result};
    use mtplx_mlx::mlx_rs::fast::{ScaledDotProductAttentionMask, scaled_dot_product_attention};
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::ops::{arange, broadcast_to, concatenate, le, logical_or, repeat_axis};
    use mtplx_mlx::mlx_rs::{Array, Dtype, random, transforms};
    use mtplx_mlx::narrow;
    use std::sync::PoisonError;

    /// The Quality pack's attention geometry: 16 query heads, 2 KV heads,
    /// head dim 256.
    const HEADS: i32 = 16;
    const KV_HEADS: i32 = 2;
    const DIM: i32 = 256;

    fn scale() -> f32 {
        narrow(inv_sqrt(DIM))
    }

    fn seed_of(start: i32, rows: i32) -> Result<u64> {
        u64::try_from(start * 32 + rows).map_err(|_| Error::Config(format!("seed {start}")))
    }

    /// The query rows as the model lays them out (`[1, rows, heads, dim]`
    /// transposed to `[1, heads, rows, dim]`), and keys and values as the
    /// step-grown cache hands them over: the first `start + rows` rows of a
    /// longer buffer.
    fn inputs(start: i32, rows: i32, dtype: Dtype) -> Result<(Array, Array, Array)> {
        seeded_inputs(start, rows, dtype, seed_of(start, rows)?)
    }

    /// [`inputs`] from `seed`.
    fn seeded_inputs(
        start: i32,
        rows: i32,
        dtype: Dtype,
        seed: u64,
    ) -> Result<(Array, Array, Array)> {
        let capacity = (start + rows + 255) / 256 * 256 + 256;
        let q = bf16_normal(&[1, rows, HEADS, DIM], seed)?
            .transpose_axes(&[0, 2, 1, 3])?
            .as_dtype(dtype)?;
        let keys = bf16_normal(&[1, KV_HEADS, capacity, DIM], seed + 1)?.as_dtype(dtype)?;
        let values = bf16_normal(&[1, KV_HEADS, capacity, DIM], seed + 2)?.as_dtype(dtype)?;
        let total = start + rows;
        Ok((
            q,
            keys.index((.., .., ..total)),
            values.index((.., .., ..total)),
        ))
    }

    /// Every row's one-row call, joined on the row axis.
    fn per_row(call: &VerifyCall) -> Result<Array> {
        let rows = call.q.shape()[2];
        let outs = (0..rows)
            .map(|row| {
                one_row_call(
                    call.q,
                    call.keys,
                    call.values,
                    call.scale,
                    call.start,
                    row,
                    call.row_mask(row),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(concatenate(&outs.iter().collect::<Vec<_>>(), 2)?)
    }

    /// The (start, rows) cases: the 1-pass kernel; rows crossing 1,024 and
    /// 1,025 keys (1-pass, 2-pass at 64 blocks, 2-pass at 128 on an `s` GPU);
    /// the 2K budget; rows crossing 8,192 and 8,193 keys; the widest verify.
    const CASES: [(i32, i32); 12] = [
        (5, 3),
        (100, 8),
        (500, 5),
        (900, 16),
        (1018, 8),
        (1020, 4),
        (2045, 3),
        (2040, 8),
        (3000, 5),
        (2000, 16),
        (8189, 8),
        (4090, 8),
    ];

    /// Every row of a launch equals its one-row SDPA call bit for bit, in
    /// bf16 (the Quality pack) and fp16 (MP-M2's pack), with no QSA mask.
    #[test]
    fn rows_equal_one_row_calls() -> Result<()> {
        eprintln!("GPU class: {}", char::from(device_class()));
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            for (start, rows) in CASES {
                let (q, keys, values) = inputs(start, rows, dtype)?;
                let call = VerifyCall {
                    q: &q,
                    keys: &keys,
                    values: &values,
                    scale: scale(),
                    start,
                    row_masks: None,
                };
                let got = serve(&call)?.ok_or_else(|| {
                    Error::Config(format!("{dtype:?} {start}+{rows}: not served"))
                })?;
                assert!(
                    same_bits(&got, &per_row(&call)?)?,
                    "{dtype:?}, start {start}, {rows} rows"
                );
            }
        }
        Ok(())
    }

    /// The 2-pass first kernel gives the same bits in every layout: each of
    /// the proof's candidates, and one threadgroup per KV head at 1 to 8
    /// vectors per simdgroup, where MLX's one-row calls take the 2-pass
    /// kernel at one block count for every row. A layout this GPU rejects is
    /// skipped, but the narrowest candidate must run.
    #[test]
    fn two_pass_rows_equal_one_row_calls_in_every_layout() -> Result<()> {
        let (gqa, class) = (HEADS / KV_HEADS, device_class());
        for (start, rows) in [
            (2045, 3),
            (2040, 4),
            (3000, 5),
            (2040, 8),
            (2000, 16),
            (4100, 8),
            (5000, 16),
        ] {
            let pass = one_row_pass(start + 1, gqa, class);
            let Pass::Two { blocks } = pass else {
                continue;
            };
            if one_row_pass(start + rows, gqa, class) != pass {
                continue;
            }
            let (q, keys, values) = inputs(start, rows, Dtype::Bfloat16)?;
            let call = VerifyCall {
                q: &q,
                keys: &keys,
                values: &values,
                scale: scale(),
                start,
                row_masks: None,
            };
            let want = per_row(&call)?;
            // Evaluated first, so a layout MLX rejects leaves them whole.
            transforms::eval([&q, &keys, &values, &want])?;
            let launch = Launch {
                q: &q,
                keys: &keys,
                values: &values,
                mask: None,
                first: start,
                scale: scale(),
            };
            let vectors = gqa * rows;
            let candidates = Layout::candidates(vectors);
            let narrowest = candidates[candidates.len() - 1];
            let wide = [1, 2, 3, 4, 8]
                .into_iter()
                .filter(|vps| (vectors + vps - 1) / vps <= 32)
                .map(|vps| Layout::new(vectors, 32, vps));
            for layout in candidates.iter().copied().chain(wide) {
                let got = launch.two_pass(blocks, layout)?;
                match got.eval() {
                    Ok(()) => assert!(
                        same_bits(&got, &want)?,
                        "start {start}, {rows} rows, {layout:?}"
                    ),
                    Err(error) if layout != narrowest => {
                        eprintln!("start {start}, {rows} rows, {layout:?} does not run: {error}");
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
        Ok(())
    }

    /// A layout MLX rejects passes the proof to the next one, and the
    /// rejected launch leaves MLX able to run it: 2,048 threads in a group
    /// is past every Apple GPU's limit.
    #[test]
    fn a_rejected_layout_passes_to_the_next() -> Result<()> {
        let (gqa, class, start, rows) = (HEADS / KV_HEADS, device_class(), 5000, 7);
        let pass = one_row_pass(start + 1, gqa, class);
        assert!(matches!(pass, Pass::Two { .. }), "{pass:?}");
        assert_eq!(one_row_pass(start + rows, gqa, class), pass);
        let (q, keys, values) = inputs(start, rows, Dtype::Float16)?;
        let call = VerifyCall {
            q: &q,
            keys: &keys,
            values: &values,
            scale: scale(),
            start,
            row_masks: None,
        };
        let launch = Launch {
            q: &q,
            keys: &keys,
            values: &values,
            mask: None,
            first: start,
            scale: scale(),
        };
        let key = ProofKey {
            dtype: Dtype::Float16,
            head_dim: DIM,
            gqa,
            rows,
            pass,
            masked: false,
        };
        let vectors = gqa * rows;
        let too_wide = Layout {
            vps: 1,
            simdgroups: 64,
            chunks: 1,
        };
        assert!(launch.run(pass, too_wide)?.eval().is_err());
        let narrowest = *Layout::candidates(vectors).last().expect("a layout");
        let out = call
            .prove(&launch, pass, 0..rows, key, &[too_wide, narrowest])?
            .expect("served in the next layout");
        assert!(same_bits(&out, &per_row(&call)?)?);
        assert_eq!(
            PROOFS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&key)
                .copied(),
            Some(Some(narrowest))
        );
        Ok(())
    }

    /// Random QSA-like masks (the first key always kept) of `width` keys.
    fn random_mask(width: i32, seed: u64) -> Result<Array> {
        let uniform =
            random::uniform::<_, f32>(0.0, 1.0, &[1, 1, 1, width], Some(&random::key(seed)?))?
                .gt(Array::from_f32(0.5))?;
        let first = arange::<_, i32>(0, width, 1)?
            .eq(Array::from_int(0))?
            .reshape(&[1, 1, 1, width])?;
        Ok(logical_or(&uniform, &first)?)
    }

    /// Rows with their own QSA masks, and rows without (the causal row),
    /// equal their one-row calls with those masks, in both kernels.
    #[test]
    fn masked_rows_equal_one_row_calls() -> Result<()> {
        for (start, rows) in [(40, 6), (2040, 8), (1019, 8)] {
            let (q, keys, values) = inputs(start, rows, Dtype::Bfloat16)?;
            let mut masks: Vec<Option<Array>> = Vec::new();
            for row in 0..rows {
                let seed = 80 + u64::try_from(row).map_err(|_| Error::Config("row".into()))?;
                masks.push(if matches!(row, 1 | 4) {
                    None
                } else {
                    Some(random_mask(start + row + 1, seed)?)
                });
            }
            let call = VerifyCall {
                q: &q,
                keys: &keys,
                values: &values,
                scale: scale(),
                start,
                row_masks: Some(&masks),
            };
            let got = serve(&call)?
                .ok_or_else(|| Error::Config(format!("{start}+{rows}: not served")))?;
            assert!(
                same_bits(&got, &per_row(&call)?)?,
                "start {start}, {rows} rows"
            );
        }
        Ok(())
    }

    /// Outside the lane's shapes the call is handed back: one row, more than
    /// [`MAX_ROWS`], two batch rows.
    #[test]
    fn calls_outside_the_shapes_are_handed_back() -> Result<()> {
        for rows in [1, MAX_ROWS + 1] {
            let (q, keys, values) = inputs(64, rows, Dtype::Bfloat16)?;
            let call = VerifyCall {
                q: &q,
                keys: &keys,
                values: &values,
                scale: scale(),
                start: 64,
                row_masks: None,
            };
            assert!(serve(&call)?.is_none(), "{rows} rows");
        }
        let (q, keys, values) = inputs(64, 3, Dtype::Bfloat16)?;
        let (q2, k2, v2) = (
            concatenate(&[&q, &q], 0)?,
            concatenate(&[&keys, &keys], 0)?,
            concatenate(&[&values, &values], 0)?,
        );
        let call = VerifyCall {
            q: &q2,
            keys: &k2,
            values: &v2,
            scale: scale(),
            start: 64,
            row_masks: None,
        };
        assert!(serve(&call)?.is_none(), "two batch rows");
        Ok(())
    }

    /// MLX 0.32.2's kernel choice for one row at GQA 8.
    #[test]
    fn one_row_pass_follows_mlx() {
        let two = |blocks| Pass::Two { blocks };
        for (keys, want) in [
            (1023, Pass::One),
            (1024, two(64)),
            (1025, two(128)),
            (8192, two(128)),
            (8193, two(256)),
            (32769, two(512)),
            (65537, two(1024)),
        ] {
            assert_eq!(one_row_pass(keys, 8, b's'), want, "s, {keys} keys");
        }
        for (keys, want) in [
            (1023, Pass::One),
            (1024, two(128)),
            (16384, two(512)),
            (65536, two(1024)),
        ] {
            assert_eq!(one_row_pass(keys, 8, b'd'), want, "d, {keys} keys");
        }
        for (keys, want) in [(4095, Pass::One), (4096, two(64))] {
            assert_eq!(one_row_pass(keys, 8, b'g'), want, "g, {keys} keys");
        }
        assert_eq!(one_row_pass(4096, 1, b'g'), Pass::One);
    }

    #[test]
    fn switch_reads_on_off_and_default() {
        for raw in ["1", "true", "Yes", " on "] {
            assert!(switch_value(Some(raw)), "{raw}");
        }
        for raw in ["0", "false", "NO", "off"] {
            assert!(!switch_value(Some(raw)), "{raw}");
        }
        assert!(!switch_value(None), "off when unset");
        assert!(!switch_value(Some("maybe")), "off when unreadable");
    }

    /// The stock multi-row SDPA of a dense verify outside `RowStable`: the
    /// boolean `key <= start + row` array.
    fn stock_rows(call: &VerifyCall) -> Result<Array> {
        let rows = call.q.shape()[2];
        let total = call.start + rows;
        let mask = if call.row_masks.is_some() {
            call.mask_rows(0..rows)?.reshape(&[1, 1, rows, total])?
        } else {
            let qpos = arange::<_, i32>(call.start, total, 1)?.expand_dims(-1)?;
            let tpos = arange::<_, i32>(0, total, 1)?.expand_dims(0)?;
            le(&tpos, &qpos)?.expand_dims(0)?.expand_dims(0)?
        };
        Ok(scaled_dot_product_attention(
            call.q,
            call.keys.index((.., .., ..total)),
            call.values.index((.., .., ..total)),
            call.scale,
            ScaledDotProductAttentionMask::Array(&mask),
            None,
        )?)
    }

    /// `rms(a - b) / rms(b)` in float32.
    fn rms_rel(a: &Array, b: &Array) -> Result<f32> {
        let (a, b) = (a.as_dtype(Dtype::Float32)?, b.as_dtype(Dtype::Float32)?);
        let diff = a.subtract(&b)?;
        let num = diff.multiply(&diff)?.mean(None)?.sqrt()?;
        let den = b.multiply(&b)?.mean(None)?.sqrt()?;
        Ok(num.divide(&den)?.item_exact::<f32>())
    }

    /// Against the stock multi-row call a dense verify makes outside
    /// `RowStable`: identical at 2 to 4 rows (MLX's vector kernel, which
    /// computes each row as it computes it alone), and within rounding where
    /// MLX takes its composed fallback (5 to 16 rows at GQA 8). Prints each
    /// case's `rms_rel` for the plan's record.
    #[test]
    fn rms_rel_against_stock_multi_row_sdpa() -> Result<()> {
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            for (start, rows) in [
                (100, 3),
                (100, 5),
                (100, 8),
                (100, 16),
                (2040, 3),
                (2040, 4),
                (2040, 5),
                (2040, 8),
                (2040, 16),
                (8184, 8),
            ] {
                let (q, keys, values) = inputs(start, rows, dtype)?;
                let call = VerifyCall {
                    q: &q,
                    keys: &keys,
                    values: &values,
                    scale: scale(),
                    start,
                    row_masks: None,
                };
                let got = serve(&call)?
                    .ok_or_else(|| Error::Config(format!("{start}+{rows}: not served")))?;
                let stock = stock_rows(&call)?;
                let rel = rms_rel(&got, &stock)?;
                let identical = same_bits(&got, &stock)?;
                eprintln!(
                    "{dtype:?} {rows} rows at {start}: rms_rel {rel:.3e}, identical {identical}"
                );
                if rows <= 4 {
                    assert!(
                        identical,
                        "{dtype:?} {start}+{rows}: vector kernel rows differ"
                    );
                }
                assert!(rel < 5e-3, "{dtype:?} {start}+{rows}: rms_rel {rel}");
            }
        }
        Ok(())
    }

    /// QSA-like row masks past its dense limit: each row attends to about
    /// 512 complete 4-key blocks of its own (`shared`: the same blocks for
    /// every row) plus its open tail; a row within the limit has none.
    fn qsa_like_masks(start: i32, rows: i32, shared: bool) -> Result<Vec<Option<Array>>> {
        const RATIO: i32 = 4;
        const TOPK: i32 = 512;
        let first_blocks = (start + 1) / RATIO;
        (0..rows)
            .map(|row| {
                let width = start + row + 1;
                let blocks = if shared { first_blocks } else { width / RATIO };
                if width / RATIO <= TOPK {
                    return Ok(None);
                }
                let seed = 7_000
                    + if shared {
                        0
                    } else {
                        u64::try_from(row).unwrap_or(0)
                    };
                let keep: f32 = narrow(f64::from(TOPK) / f64::from(blocks));
                let chosen =
                    random::uniform::<_, f32>(0.0, 1.0, &[blocks], Some(&random::key(seed)?))?
                        .lt(Array::from_f32(keep))?;
                let tail = broadcast_to(Array::from_bool(true), &[width - blocks * RATIO])?;
                Ok(Some(
                    concatenate(&[&repeat_axis::<bool>(chosen, RATIO, 0)?, &tail], 0)?
                        .reshape(&[1, 1, 1, width])?,
                ))
            })
            .collect()
    }

    /// The microbench's QSA-like masks, shared by the rows or not, keep each
    /// row bit-identical to its one-row call.
    #[test]
    fn qsa_like_masked_rows_equal_one_row_calls() -> Result<()> {
        for (start, rows, shared) in [(4100, 8, true), (4100, 8, false), (2049, 5, false)] {
            let (q, keys, values) = inputs(start, rows, Dtype::Float16)?;
            let masks = qsa_like_masks(start, rows, shared)?;
            let call = VerifyCall {
                q: &q,
                keys: &keys,
                values: &values,
                scale: scale(),
                start,
                row_masks: Some(&masks),
            };
            let got = serve(&call)?.ok_or_else(|| Error::Config("not served".into()))?;
            assert!(
                same_bits(&got, &per_row(&call)?)?,
                "{start}+{rows} shared {shared}"
            );
        }
        Ok(())
    }

    /// Ten layers' verify attention per step, in microseconds (min and
    /// first quartile of 30 rounds): the lane, the row-stable groups it
    /// replaces, one-row calls and the stock multi-row call, in bf16 and
    /// fp16, without masks and with QSA-like ones shared by the rows or
    /// independent (the bounds of real rows, which share most blocks).
    /// `parallel` evaluates the ten layers together, as independent work;
    /// `chained` feeds each layer's output to the next as its query, so the
    /// calls run one after another, as a forward runs them. A measuring
    /// instrument, not a check: run it by hand on an idle GPU.
    #[test]
    #[ignore = "timing; run by hand on an idle GPU"]
    fn sdpa_timing() -> Result<()> {
        use mtplx_mlx::mlx_rs::transforms::eval;
        use std::time::Instant;
        const LAYERS: u64 = 10;
        const PATHS: [&str; 4] = ["lane", "grouped", "per-row", "stock"];
        let run = |name: &str, call: &VerifyCall| -> Result<Array> {
            match name {
                "lane" => serve(call)?.ok_or_else(|| Error::Config("not served".into())),
                "grouped" => crate::attention::tests::grouped(call),
                "per-row" => per_row(call),
                _ => stock_rows(call),
            }
        };
        eprintln!("GPU class: {}", char::from(device_class()));
        let dense = [
            (1021, 3),
            (1540, 8),
            (2045, 3),
            (2043, 5),
            (2040, 8),
            (2032, 16),
            (8184, 8),
        ]
        .map(|(start, rows)| (start, rows, "none"));
        let masked = [(4100, 8), (8184, 3), (8184, 5), (8184, 8)]
            .into_iter()
            .flat_map(|(start, rows)| [(start, rows, "shared"), (start, rows, "independent")]);
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            for (start, rows, masks) in dense.into_iter().chain(masked.clone()) {
                let layers = (0..LAYERS)
                    .map(|layer| {
                        seeded_inputs(start, rows, dtype, 1000 * layer + seed_of(start, rows)?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let row_masks = match masks {
                    "none" => None,
                    kind => Some(qsa_like_masks(start, rows, kind == "shared")?),
                };
                eval(
                    layers
                        .iter()
                        .flat_map(|(q, k, v)| [q, k, v])
                        .chain(row_masks.iter().flatten().flatten()),
                )?;
                for chained in [false, true] {
                    let mut micros = vec![Vec::new(); PATHS.len()];
                    for round in 0..40 {
                        for (index, name) in PATHS.iter().enumerate() {
                            let started = Instant::now();
                            let mut outs: Vec<Array> = Vec::new();
                            for (q, keys, values) in &layers {
                                let q = match outs.last() {
                                    Some(previous) if chained => previous,
                                    _ => q,
                                };
                                let call = VerifyCall {
                                    q,
                                    keys,
                                    values,
                                    scale: scale(),
                                    start,
                                    row_masks: row_masks.as_deref(),
                                };
                                let out = run(name, &call)?;
                                outs.push(out);
                            }
                            eval(&outs)?;
                            if round >= 10 {
                                micros[index].push(started.elapsed().as_secs_f64() * 1e6);
                            }
                        }
                    }
                    let line: Vec<String> = PATHS
                        .iter()
                        .zip(&mut micros)
                        .map(|(name, times)| {
                            times.sort_by(f64::total_cmp);
                            format!("{name} {:.0} / {:.0}", times[0], times[times.len() / 4])
                        })
                        .collect();
                    eprintln!(
                        "{dtype:?} {} masks {masks}, {rows} rows at {start}: {} µs",
                        if chained { "chained" } else { "parallel" },
                        line.join(", ")
                    );
                }
            }
        }
        Ok(())
    }
}
