//! S-Mode's rotated INT8 QSA indexer (lossy, off by default).
//!
//! This is `QsaRot8Mirror` of `mtplx/smode/qsa_index_rot8.py` as
//! `mtplx/kernels/v3_qsa_index.py` drives it (`QsaRot8IndexAdapter`,
//! `qsa_rot8_causal_max_blocks`): the pooled indexer keys are kept a second
//! time, each rotated by a normalized Walsh-Hadamard transform and quantized
//! to symmetric INT8 in groups of 32 with one float16 scale per group, and the
//! block scores of a decode or verify forward come from one kernel that
//! rotates the queries the same way and reads each compressed key once. Two
//! Metal kernels, launched through [`MetalKernel`] with Python's own source:
//!
//! 1. `mtplx_smode_qsa_mirror_quant_rot8`: the mirror of newly pooled blocks.
//! 2. `mtplx_smode_qsa_score_rot8_d{128,256}_h{4,16}_{h4,i8x4}`: each row's
//!    relu-summed block scores over the mirror, float32 `[rows, blocks]`,
//!    with the causal frontier (`-inf` past it) and the `-n * 1e-12`
//!    tie-break applied, as the eager scorer's are.
//!
//! Both are bit-identical to Python's on the same inputs (the tests against
//! `tools/parity/qsa-rot8-ref.json`). Against the eager float32 scores the
//! lane is class C: [`measure_quality`] is Python's own receipt of how far
//! (`measure_qsa_rot8_quality`).
//!
//! **Where it serves.** Python routes the scores of its v3 selector through
//! the mirror under S-Mode: decode, verify and the narrow prefill forwards
//! that build a mask. Its large-prefill selectors (the Metal selector, the
//! kept-keys one, the eager oracle in block form) never read the mirror, so
//! in the port only [`crate::qsa::QsaIndexer`]'s mask path does. The lane
//! serves from `MTPLX_SMODE_QSA_ROT8_MIN_BLOCKS` complete blocks (512), and the
//! indexer reaches it only past `block_topk` blocks, where selection starts.
//!
//! **Switches** (Python's names, read once): `MTPLX_SMODE_QSA_ROT8` (on only
//! for `1`, `true`, `yes` or `on`: Python's S-Mode scope, which turns it on
//! when unset, is not ported yet), `MTPLX_SMODE_QSA_ROT8_INT8_DOT` (the
//! packed int8 dot product; by default on where the GPU has tensor units) and
//! `MTPLX_SMODE_QSA_ROT8_MIN_BLOCKS`.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, TryIndexUpdateOp, UpdateMode};
use mtplx_mlx::mlx_rs::ops::{concatenate, zeros_dtype};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::tensor_units;

use crate::{Error, Result};

/// `QSA_ROT8_GROUP_SIZE`: values per INT8 group, each with one scale.
pub const GROUP: i32 = 32;
/// `_ROT8_HEAD_DIMS`: the key widths the kernels serve.
pub const HEAD_DIMS: [i32; 2] = [128, 256];
/// `_ROT8_DEFAULT_MIN_BLOCKS`.
pub const DEFAULT_MIN_BLOCKS: i32 = 512;
/// `QSA_ROT8_KEYS_PER_TG`: keys one score threadgroup covers.
const KEYS_PER_GROUP: i32 = 128;
/// `QSA_ROT8_MAX_GRID_TGS`: Apple GPUs' threadgroup grid bound per axis.
const MAX_GRID_GROUPS: i32 = 65_535;
/// `QSA_ROT8_MIRROR_GRID_X_CAP`: mirror threadgroups per grid row.
const MIRROR_GRID_X_CAP: i32 = 32_768;
/// `_pack_u32_meta`'s width and `_ensure_device_min_size`'s floor.
const META_WIDTH: usize = 16;
const MIN_DEVICE_ELEMS: i32 = 16;
/// Rows the mirror's buffers grow by (the indexer's `QSA_STEP`).
const STEP: i32 = 256;

const COMMON_HEADER: &str = include_str!("rot8/v3_common.h.metal");
const SCORE_HEADER_EXTRA: &str = include_str!("rot8/score_tg.h.metal");
const MIRROR_SOURCE: &str = include_str!("rot8/mirror.metal");
const SCORE_SOURCE: &str = include_str!("rot8/score.metal");
/// The line `load_v3_common_header` turns into `#if 0` where the GPU has no
/// tensor units (`_effective_force_simd`).
const TENSOR_GUARD: &str =
    "#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)";

const ON: [&str; 4] = ["1", "true", "yes", "on"];
const OFF: [&str; 6] = ["0", "false", "no", "off", "disabled", "none"];

static SCORINGS: AtomicU64 = AtomicU64::new(0);
static QUANTIZED_BLOCKS: AtomicU64 = AtomicU64::new(0);
static DECLINES: AtomicU64 = AtomicU64::new(0);

/// What the lane has done in this process (Python's `score_rot8` and
/// `score_rot8_fallback` route counters, and the blocks it quantized).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Forwards whose block scores came from the mirror.
    pub scorings: u64,
    /// Pooled blocks quantized into a mirror (a rebuilt mirror counts again).
    pub quantized_blocks: u64,
    /// Forwards the lane was on for but did not serve (a key width it lacks,
    /// or a context past its grid), which kept the eager scorer.
    pub declines: u64,
}

/// The lane's counts so far.
pub fn counts() -> Counts {
    Counts {
        scorings: SCORINGS.load(Ordering::Relaxed),
        quantized_blocks: QUANTIZED_BLOCKS.load(Ordering::Relaxed),
        declines: DECLINES.load(Ordering::Relaxed),
    }
}

/// Count one forward the lane declined.
pub(crate) fn note_decline() {
    DECLINES.fetch_add(1, Ordering::Relaxed);
}

/// How the lane runs when it is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// `INT8_DOT`: the packed int8 dot product, else two `half4` FMAs.
    pub int8_dot: bool,
    /// The fewest complete blocks the lane serves.
    pub min_blocks: i32,
}

impl Settings {
    /// Whether the lane scores a context of `blocks` complete blocks whose
    /// keys are `dim` wide.
    #[must_use]
    pub fn serves(self, blocks: i32, dim: i32) -> bool {
        blocks >= self.min_blocks && HEAD_DIMS.contains(&dim)
    }
}

/// The lane's settings from the environment, read once: `None` when it is
/// off.
pub fn settings() -> Option<Settings> {
    static SETTINGS: OnceLock<Option<Settings>> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        settings_of(
            var("MTPLX_SMODE_QSA_ROT8").as_deref(),
            var("MTPLX_SMODE_QSA_ROT8_INT8_DOT").as_deref(),
            var("MTPLX_SMODE_QSA_ROT8_MIN_BLOCKS").as_deref(),
            tensor_units(),
        )
    })
}

/// [`settings`] for these switch values: `smode_qsa_rot8_enabled`,
/// `_rot8_use_int8_dot` and `_rot8_min_blocks`.
fn settings_of(
    on: Option<&str>,
    int8_dot: Option<&str>,
    min_blocks: Option<&str>,
    tensor_units: bool,
) -> Option<Settings> {
    let word = |value: Option<&str>| value.map(|v| v.trim().to_lowercase());
    if !word(on).is_some_and(|v| ON.contains(&v.as_str())) {
        return None;
    }
    let int8_dot = match word(int8_dot) {
        Some(v) if OFF.contains(&v.as_str()) => false,
        Some(v) if ON.contains(&v.as_str()) => true,
        _ => tensor_units,
    };
    let min_blocks = min_blocks
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<i32>().ok())
        .map_or(DEFAULT_MIN_BLOCKS, |v| v.max(1));
    Some(Settings {
        int8_dot,
        min_blocks,
    })
}

/// A launch's grid or threadgroup size, `(x, y, z)`.
pub type Dims = (i32, i32, i32);

/// `qsa_rot8_mirror_grid`: the grid, threadgroup and grid stride that
/// quantize `blocks` keys, one simdgroup each, tiled in two dimensions so no
/// axis passes 65,535 threadgroups.
///
/// # Errors
///
/// Fails for no blocks or more than the grid holds.
pub fn mirror_grid(blocks: i32) -> Result<(Dims, Dims, i32)> {
    if blocks <= 0 {
        return Err(Error::Config(format!("a rot8 mirror of {blocks} blocks")));
    }
    let x = blocks.min(MIRROR_GRID_X_CAP);
    let y = (blocks - 1) / x + 1;
    if y > MAX_GRID_GROUPS {
        return Err(Error::Unsupported(format!(
            "a rot8 mirror of {blocks} blocks passes the Metal grid"
        )));
    }
    Ok(((x * 32, y, 1), (32, 1, 1), x))
}

/// `qsa_rot8_score_grid`: the grid and threadgroup that score `rows` queries
/// against `blocks` keys, 128 keys a threadgroup.
///
/// # Errors
///
/// Fails for no rows or blocks, or more than the grid holds.
pub fn score_grid(blocks: i32, rows: i32) -> Result<(Dims, Dims)> {
    if blocks <= 0 || rows <= 0 {
        return Err(Error::Config(format!(
            "rot8 scores of {rows} rows over {blocks} blocks"
        )));
    }
    let tiles = (blocks - 1) / KEYS_PER_GROUP + 1;
    if tiles > MAX_GRID_GROUPS || rows > MAX_GRID_GROUPS {
        return Err(Error::Unsupported(format!(
            "rot8 scores of {rows} rows over {blocks} blocks pass the Metal grid"
        )));
    }
    Ok(((tiles * KEYS_PER_GROUP, rows, 1), (KEYS_PER_GROUP, 1, 1)))
}

/// `load_v3_common_header(force_simd=False)` on this GPU.
fn common_header() -> String {
    v3_common_header(tensor_units())
}

/// `mtplx_v3_common.h` as Python's builders take it: whole with `mpp` (the
/// tensor-unit build), else with its tensor guard turned into `#if 0`
/// (`load_v3_common_header(force_simd=True)`, `_v3_preamble(use_mpp=False)`).
/// [`crate::kv_int8`] builds its headers on it too.
pub(crate) fn v3_common_header(mpp: bool) -> String {
    if mpp {
        COMMON_HEADER.to_owned()
    } else {
        COMMON_HEADER.replacen(TENSOR_GUARD, "#if 0", 1)
    }
}

/// A kernel the lane builds: name, inputs, outputs, header and source, as
/// Python's factories make them (every one row-contiguous).
pub(crate) struct Spec {
    pub name: String,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub header: String,
    pub source: &'static str,
}

/// `_qsa_mirror_quant_kernel()`.
pub(crate) fn mirror_spec() -> Spec {
    Spec {
        name: "mtplx_smode_qsa_mirror_quant_rot8".to_owned(),
        inputs: &["pooled_f32", "pooled_u16", "meta_u32"],
        outputs: &["k_rot_i8", "k_scales_f16"],
        header: common_header(),
        source: MIRROR_SOURCE,
    }
}

/// `_qsa_score_rot8_kernel(dim, chunk, int8_dot)`.
pub(crate) fn score_spec(dim: i32, chunk: i32, int8_dot: bool) -> Spec {
    let tag = if int8_dot { "i8x4" } else { "h4" };
    Spec {
        name: format!("mtplx_smode_qsa_score_rot8_d{dim}_h{chunk}_{tag}"),
        inputs: &[
            "q_f32",
            "q_u16",
            "k_rot_i8",
            "k_scales_f16",
            "causal_max_block",
            "meta_u32",
        ],
        outputs: &["scores"],
        header: format!("{}\n{SCORE_HEADER_EXTRA}", common_header()),
        source: SCORE_SOURCE,
    }
}

/// A kernel built from its [`Spec`], or why MLX refused it.
pub(crate) type Built = std::result::Result<MetalKernel, String>;

/// `mx.fast.metal_kernel(..., ensure_row_contiguous=True)` of `spec`.
pub(crate) fn build(spec: &Spec) -> Built {
    MetalKernel::new(
        &spec.name,
        spec.inputs,
        spec.outputs,
        spec.source,
        MetalKernelOptions {
            header: spec.header.clone(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )
    .map_err(|e| e.to_string())
}

thread_local! {
    /// The kernel handles are not `Send`; the engine runs every forward on
    /// one owner thread, which builds each once.
    static MIRROR_KERNEL: OnceCell<Built> = const { OnceCell::new() };
    static SCORE_KERNELS: RefCell<HashMap<(i32, i32, bool), Built>> =
        RefCell::new(HashMap::new());
}

fn kernel_error(e: &str) -> Error {
    Error::Config(format!("rot8 kernel: {e}"))
}

/// `_dtype_code`: float32 0, bfloat16 1, float16 2.
fn dtype_code(dtype: Dtype) -> Result<u32> {
    match dtype {
        Dtype::Float32 => Ok(0),
        Dtype::Bfloat16 => Ok(1),
        Dtype::Float16 => Ok(2),
        other => Err(Error::Unsupported(format!("rot8 input of {other:?}"))),
    }
}

/// `_pack_u32_meta`: `values` padded with zeros to 16 words.
pub(crate) fn meta(values: &[u32]) -> Array {
    let mut words = [0_u32; META_WIDTH];
    words[..values.len()].copy_from_slice(values);
    Array::from_slice(&words, &[16])
}

/// `_dummy_buffers`: what the kernels bind in place of the input form they
/// do not read.
pub(crate) fn dummy(dtype: Dtype) -> Result<Array> {
    Ok(zeros_dtype(&[32], dtype)?)
}

/// `_ensure_device_min_size`: arrays of fewer than 16 elements flattened and
/// padded with zeros to 16.
pub(crate) fn device_min_size(array: &Array) -> Result<Array> {
    let size = i32::try_from(array.size())
        .map_err(|_| Error::Config("a kernel operand past i32".into()))?;
    if size >= MIN_DEVICE_ELEMS {
        return Ok(array.clone());
    }
    let flat = array.reshape(&[-1])?;
    let pad = zeros_dtype(&[MIN_DEVICE_ELEMS - size], array.dtype())?;
    Ok(concatenate(&[&flat, &pad], 0)?)
}

/// An input that is float32 or 16-bit as the kernels take it: the float32
/// form and the 16-bit form viewed as `uint16`, one of them a dummy.
fn split_input(x: &Array) -> Result<(Array, Array, u32)> {
    let code = dtype_code(x.dtype())?;
    Ok(if code == 0 {
        (x.clone(), dummy(Dtype::Uint16)?, code)
    } else {
        (dummy(Dtype::Float32)?, x.view_dtype(Dtype::Uint16)?, code)
    })
}

fn as_u32(value: i32) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::Config(format!("a negative rot8 size {value}")))
}

/// `QsaRot8Mirror.append`'s kernel: `keys` (`[blocks, dim]`, float32,
/// bfloat16 or float16) rotated and quantized: int8 `[blocks, dim]` and
/// float16 scales `[blocks, dim / 32]`. A key holding a NaN quantizes to
/// zeros with NaN scales.
///
/// # Errors
///
/// Fails for a width other than 128 or 256, or when MLX fails.
pub fn quantize(keys: &Array) -> Result<(Array, Array)> {
    let [blocks, dim] = keys.shape() else {
        return Err(Error::Config(format!(
            "rot8 keys of shape {:?}",
            keys.shape()
        )));
    };
    let (blocks, dim) = (*blocks, *dim);
    if !HEAD_DIMS.contains(&dim) {
        return Err(Error::Unsupported(format!("rot8 keys {dim} wide")));
    }
    let (wide_form, half_form, code) = split_input(keys)?;
    let (grid, group, stride) = mirror_grid(blocks)?;
    let meta = meta(&[as_u32(blocks)?, as_u32(dim)?, code, as_u32(stride)?]);
    let outputs = [
        MetalKernelOutput {
            shape: vec![blocks, dim],
            dtype: Dtype::Int8,
        },
        MetalKernelOutput {
            shape: vec![blocks, dim / GROUP],
            dtype: Dtype::Float16,
        },
    ];
    let mut out = MIRROR_KERNEL.with(|cell| {
        let kernel = cell
            .get_or_init(|| build(&mirror_spec()))
            .as_ref()
            .map_err(|e| kernel_error(e))?;
        // SAFETY: Python's launch of this source for the same shapes: one
        // simdgroup per key reads that key's `dim` values and writes its row
        // of codes and scales; threadgroups past `blocks` return at once.
        unsafe {
            kernel.apply(
                &[&wide_form, &half_form, &meta],
                &outputs,
                grid,
                group,
                MetalKernelApplyOptions::default(),
            )
        }
        .map_err(Error::from)
    })?;
    QUANTIZED_BLOCKS.fetch_add(u64::try_from(blocks).unwrap_or(0), Ordering::Relaxed);
    let scales = out.pop().ok_or_else(|| kernel_error("no scales"))?;
    let codes = out.pop().ok_or_else(|| kernel_error("no codes"))?;
    Ok((codes, scales))
}

/// `QsaRot8Mirror.score`'s kernel: the block scores of `q` (`[rows, heads,
/// dim]`) over the mirror's `codes` and `scales` (`[blocks, ..]`), float32
/// `[rows, blocks]`. With `causal_max_block` (`[rows]` int32), a block past
/// its row's entry scores `-inf`; with `tie_break`, block `n` loses `n *
/// 1e-12`.
///
/// # Errors
///
/// Fails for shapes the kernels do not serve, or when MLX fails.
pub fn score(
    q: &Array,
    codes: &Array,
    scales: &Array,
    causal_max_block: Option<&Array>,
    tie_break: bool,
    int8_dot: bool,
) -> Result<Array> {
    let [rows, heads, dim] = q.shape() else {
        return Err(Error::Config(format!(
            "rot8 queries of shape {:?}",
            q.shape()
        )));
    };
    let (rows, heads, dim) = (*rows, *heads, *dim);
    let blocks = codes.shape()[0];
    if !HEAD_DIMS.contains(&dim) || codes.shape()[1] != dim || heads <= 0 {
        return Err(Error::Unsupported(format!(
            "rot8 scores of {heads} heads of {dim} over keys {:?}",
            codes.shape()
        )));
    }
    let (q_wide, q_half, code) = split_input(q)?;
    let causal = match causal_max_block {
        Some(frontier) => device_min_size(&frontier.as_dtype(Dtype::Int32)?)?,
        None => dummy(Dtype::Int32)?,
    };
    let meta = meta(&[
        as_u32(rows)?,
        as_u32(heads)?,
        as_u32(dim)?,
        as_u32(blocks)?,
        code,
        u32::from(causal_max_block.is_some()),
        u32::from(tie_break),
    ]);
    let (grid, group) = score_grid(blocks, rows)?;
    let chunk = if heads <= 4 { 4 } else { 16 };
    let outputs = [MetalKernelOutput {
        shape: vec![rows, blocks],
        dtype: Dtype::Float32,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("HEAD_DIM".to_owned(), TemplateArg::Int(dim)),
            ("MAX_H_CHUNK".to_owned(), TemplateArg::Int(chunk)),
            ("INT8_DOT".to_owned(), TemplateArg::Int(i32::from(int8_dot))),
        ],
        ..Default::default()
    };
    let codes = device_min_size(codes)?;
    let scales = device_min_size(scales)?;
    let mut out = SCORE_KERNELS.with(|cells| {
        let mut cells = cells.borrow_mut();
        let kernel = cells
            .entry((dim, chunk, int8_dot))
            .or_insert_with(|| build(&score_spec(dim, chunk, int8_dot)))
            .as_ref()
            .map_err(|e| kernel_error(e))?;
        // SAFETY: Python's launch of this source for the same shapes: each
        // threadgroup reads its row of `q` and its 128 keys' codes and
        // scales (keys past `blocks` are skipped), and writes that row's
        // scores for those keys; every `[row, block]` is written once per
        // head chunk.
        unsafe {
            kernel.apply(
                &[&q_wide, &q_half, &codes, &scales, &causal, &meta],
                &outputs,
                grid,
                group,
                options,
            )
        }
        .map_err(Error::from)
    })?;
    out.pop().ok_or_else(|| kernel_error("no scores"))
}

/// `qsa_rot8_causal_max_blocks`: each row's last visible complete block, the
/// row at position `p = start + r` seeing the blocks below
/// `min(logical, (p + 1) / ratio)` (`-1`: none).
///
/// # Errors
///
/// Fails for no rows or a ratio below 1.
pub fn causal_max_blocks(rows: i32, start: i32, ratio: i32, logical: i32) -> Result<Array> {
    if rows <= 0 || ratio <= 0 {
        return Err(Error::Config(format!(
            "a rot8 causal frontier of {rows} rows at ratio {ratio}"
        )));
    }
    let last: Vec<i32> = (start..start + rows)
        .map(|position| ((position + 1) / ratio).max(0).min(logical.max(0)) - 1)
        .collect();
    Ok(Array::from_slice(&last, &[rows]))
}

/// One layer's mirror of its pooled indexer keys: `QsaRot8IndexAdapter`.
///
/// Rows land at their block index; `len` blocks are valid. A quantized key
/// depends on that key alone, so dropping the blocks a trim or a rewrite
/// invalidates and quantizing them again gives the bytes Python's
/// reset-and-requantize does.
#[derive(Default)]
pub struct Mirror {
    /// Codes `[capacity, dim]`, int8.
    codes: Option<Array>,
    /// Scales `[capacity, dim / 32]`, float16.
    scales: Option<Array>,
    /// Valid blocks.
    len: i32,
}

impl Mirror {
    /// An empty mirror.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            codes: None,
            scales: None,
            len: 0,
        }
    }

    /// Valid blocks.
    #[must_use]
    pub const fn len(&self) -> i32 {
        self.len
    }

    /// Whether the mirror holds no block.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Every array the mirror holds, to evaluate with others.
    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        [self.codes.as_ref(), self.scales.as_ref()]
            .into_iter()
            .flatten()
    }

    /// Drop every block from `blocks` on: their pooled keys were rewritten
    /// or trimmed (`_invalidate_rot8_adapters(from_block)`).
    pub fn truncate(&mut self, blocks: i32) {
        self.len = self.len.min(blocks.max(0));
    }

    /// `sync_from_pooled`: quantize the blocks of `pooled` (`[1, capacity,
    /// dim]`) from the mirror's end to `blocks`, after dropping any past it.
    ///
    /// # Errors
    ///
    /// Fails when the kernel or MLX fails.
    pub fn sync(&mut self, pooled: &Array, blocks: i32) -> Result<()> {
        self.truncate(blocks);
        if blocks <= self.len {
            return Ok(());
        }
        let fresh = pooled.index((0, self.len..blocks, ..));
        let (codes, scales) = quantize(&fresh)?;
        self.codes = Some(placed(self.codes.take(), &codes, self.len, blocks)?);
        self.scales = Some(placed(self.scales.take(), &scales, self.len, blocks)?);
        self.len = blocks;
        Ok(())
    }

    /// The valid codes and scales.
    pub(crate) fn valid(&self) -> Result<(Array, Array)> {
        match (&self.codes, &self.scales) {
            (Some(codes), Some(scales)) if self.len > 0 => {
                Ok((codes.index(..self.len), scales.index(..self.len)))
            }
            _ => Err(Error::Config("an empty rot8 mirror".into())),
        }
    }

    /// `QsaRot8IndexAdapter.score` for prepared queries `q` (`[1, rows,
    /// heads, dim]`, positions `start..`) over the mirror's blocks: float32
    /// `[rows, blocks]`, causal, tie-broken.
    ///
    /// # Errors
    ///
    /// Fails for an empty mirror, shapes the kernels do not serve, or when
    /// MLX fails.
    pub fn score(&self, q: &Array, start: i32, ratio: i32, settings: Settings) -> Result<Array> {
        let rows = q.shape()[1];
        let (codes, scales) = self.valid()?;
        let frontier = causal_max_blocks(rows, start, ratio, self.len)?;
        let scores = score(
            &q.index(0),
            &codes,
            &scales,
            Some(&frontier),
            true,
            settings.int8_dot,
        )?;
        SCORINGS.fetch_add(1, Ordering::Relaxed);
        Ok(scores)
    }
}

/// `rows` (`[end - start, ..]`) written at `start..end` of `buffer`, grown as
/// the indexer grows its buffers: zeros to `max(end rounded up to a step,
/// twice the old capacity)`, the old rows copied in.
fn placed(buffer: Option<Array>, rows: &Array, start: i32, end: i32) -> Result<Array> {
    let current = buffer.as_ref().map_or(0, |b| b.shape()[0]);
    let buffer = match buffer {
        Some(old) if end <= current => old,
        old => {
            let capacity = (((end + STEP - 1) / STEP) * STEP).max(2 * current);
            let wider = zeros_dtype(&[capacity, rows.shape()[1]], rows.dtype())?;
            match old {
                Some(old) => wider.try_index_update(..current, &old, UpdateMode::Replace)?,
                None => wider,
            }
        }
    };
    Ok(buffer.try_index_update(start..end, rows, UpdateMode::Replace)?)
}

/// `QsaRot8QualityReceipt`: how far the lane's scores are from the float32
/// ones, as top-k overlap and KL.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Receipt {
    /// Pooled blocks scored.
    pub num_pooled_blocks: i32,
    /// Indexer query heads.
    pub num_heads: i32,
    /// Key width.
    pub head_dim: i32,
    /// The top-k compared (`min(topk, blocks)`).
    pub topk: i32,
    /// Mean over rows of |lane top-k ∩ float32 top-k| / |union|.
    pub topk_jaccard_mean: f64,
    /// Mean over rows of |lane top-k ∩ float32 top-k| / k.
    pub topk_recall_mean: f64,
    /// Largest |float32 score - lane score|.
    pub score_max_abs_err: f64,
    /// Mean over rows of KL(softmax(float32) || softmax(lane)), nats.
    pub attention_kl_nats: f64,
    /// The float32 mirror's bytes.
    pub fp32_mirror_bytes: i64,
    /// The rot8 mirror's bytes (codes and scales).
    pub rot8_mirror_bytes: i64,
    /// `fp32_mirror_bytes / rot8_mirror_bytes`.
    pub memory_reduction_ratio: f64,
}

/// `qsa_fp32_reference_scores`: the float32 block scores of `q` (`[rows,
/// heads, dim]`) over `pooled` (`[blocks, dim]`), tie-broken, no mask.
///
/// # Errors
///
/// Fails when MLX fails.
pub fn reference_scores(q: &Array, pooled: &Array) -> Result<Array> {
    use mtplx_mlx::mlx_rs::ops::{arange, matmul, maximum, sum_axis};
    let dim = q.shape()[2];
    let blocks = pooled.shape()[0];
    let per_head = matmul(
        &q.as_dtype(Dtype::Float32)?,
        &pooled.as_dtype(Dtype::Float32)?.transpose()?,
    )?;
    let scores = sum_axis(&maximum(&per_head, Array::from_f32(0.0))?, 1, false)?
        .divide(Array::from_f32(mtplx_mlx::narrow(f64::from(dim).sqrt())))?;
    let ties = arange::<_, f32>(0, blocks, 1)?
        .expand_dims(0)?
        .multiply(Array::from_f32(1e-12))?;
    Ok(scores.subtract(&ties)?)
}

/// `measure_qsa_rot8_quality`: the lane's scores of `q` (`[rows, heads,
/// dim]`) over `pooled` (`[blocks, dim]`) against [`reference_scores`],
/// with the half4 dot product, as Python measures it.
///
/// # Errors
///
/// Fails when the kernels or MLX fail.
pub fn measure_quality(q: &Array, pooled: &Array, topk: i32) -> Result<Receipt> {
    let [rows, heads, dim] = q.shape() else {
        return Err(Error::Config(format!("receipt queries {:?}", q.shape())));
    };
    let (rows, heads, dim) = (*rows, *heads, *dim);
    let blocks = pooled.shape()[0];
    let k = topk.min(blocks);
    let (codes, scales) = quantize(pooled)?;
    let lane = score(q, &codes, &scales, None, true, false)?;
    let reference = reference_scores(q, pooled)?;
    lane.eval()?;
    reference.eval()?;
    let lane = lane.as_slice::<f32>();
    let reference = reference.as_slice::<f32>();
    let width = usize::try_from(blocks).unwrap_or(0);
    let k = usize::try_from(k).unwrap_or(0);
    let mut max_err = 0.0_f64;
    for (a, b) in reference.iter().zip(lane) {
        max_err = max_err.max(f64::from((a - b).abs()));
    }
    let (mut jaccard, mut recall, mut kl) = (0.0, 0.0, 0.0);
    for row in 0..usize::try_from(rows).unwrap_or(0) {
        let r = &reference[row * width..(row + 1) * width];
        let c = &lane[row * width..(row + 1) * width];
        let (ref_top, cand_top) = (top_set(r, k), top_set(c, k));
        let inter = ref_top.iter().filter(|i| cand_top.contains(i)).count();
        let union = ref_top.len() + cand_top.len() - inter;
        jaccard += count_ratio(inter, union.max(1));
        recall += count_ratio(inter, ref_top.len().max(1));
        kl += kl_from_logits(r, c);
    }
    let n = f64::from(rows);
    let groups = i64::from(dim / GROUP);
    let rot8_bytes = i64::from(blocks) * (i64::from(dim) + groups * 2);
    let fp32_bytes = i64::from(blocks) * i64::from(dim) * 4;
    Ok(Receipt {
        num_pooled_blocks: blocks,
        num_heads: heads,
        head_dim: dim,
        topk: i32::try_from(k).unwrap_or(0),
        topk_jaccard_mean: jaccard / n,
        topk_recall_mean: recall / n,
        score_max_abs_err: max_err,
        attention_kl_nats: kl / n,
        fp32_mirror_bytes: fp32_bytes,
        rot8_mirror_bytes: rot8_bytes,
        // fp32 / rot8 bytes: the block count cancels, so the quotient is
        // Python's float division of the totals.
        memory_reduction_ratio: f64::from(dim * 4) / f64::from(dim + (dim / GROUP) * 2),
    })
}

/// The indices of the `k` largest of `values` (ties to the lower index).
fn top_set(values: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(a.cmp(&b)));
    order.truncate(k);
    order.sort_unstable();
    order
}

/// `a / b` as float64 (counts below 2^32, exact).
fn count_ratio(a: usize, b: usize) -> f64 {
    let wide = |n: usize| f64::from(u32::try_from(n).unwrap_or(u32::MAX));
    wide(a) / wide(b)
}

/// `kl_divergence_from_logits`: `KL(P_ref || P_cand)` in nats, float64, from
/// unnormalized logits; NaN when either holds a non-finite value.
fn kl_from_logits(reference: &[f32], candidate: &[f32]) -> f64 {
    if reference.iter().chain(candidate).any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    let log_softmax = |x: &[f32]| -> Vec<f64> {
        let max = x
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let shifted: Vec<f64> = x.iter().map(|&v| f64::from(v) - max).collect();
        let total: f64 = shifted.iter().map(|v| v.exp()).sum();
        let log_total = total.ln();
        shifted.iter().map(|v| v - log_total).collect()
    };
    let log_p = log_softmax(reference);
    let log_q = log_softmax(candidate);
    let kl: f64 = log_p
        .iter()
        .zip(&log_q)
        .map(|(p, q)| p.exp() * (p - q))
        .sum();
    kl.max(0.0)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mtplx_mlx::mlx_rs::ops::{arange, eq, select};
    use mtplx_mlx::mlx_rs::{Array, Dtype, random};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{
        Mirror, Result, Settings, causal_max_blocks, measure_quality, mirror_grid, mirror_spec,
        quantize, score_grid, score_spec, settings_of, tensor_units,
    };

    /// `rust/tools/parity/qsa-rot8-ref.json`, written by `qsa_rot8_ref.py`
    /// beside it from Python's lane on an M5.
    fn reference() -> Value {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/qsa-rot8-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("qsa-rot8-ref.json parses")
    }

    fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// The reference's digest of an array: its little-endian bytes in
    /// row-major order, floating types widened to float32, int8 as one byte.
    fn digest(x: &Array) -> Result<String> {
        let flat = x.reshape(&[-1])?;
        let bytes: Vec<u8> = match x.dtype() {
            Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 => {
                let wide = flat.as_dtype(Dtype::Float32)?;
                wide.eval()?;
                wide.as_slice::<f32>()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            }
            Dtype::Int8 => {
                flat.eval()?;
                flat.as_slice::<i8>()
                    .iter()
                    .map(|v| v.to_le_bytes()[0])
                    .collect()
            }
            Dtype::Int32 => {
                flat.eval()?;
                flat.as_slice::<i32>()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            }
            other => panic!("no digest for {other:?}"),
        };
        Ok(sha256(&bytes))
    }

    fn int(value: &Value, key: &str) -> i32 {
        value[key]
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or_else(|| panic!("{key}"))
    }

    fn dims(value: &Value, key: &str) -> (i32, i32, i32) {
        let v: Vec<i32> = value[key]
            .as_array()
            .unwrap_or_else(|| panic!("{key}"))
            .iter()
            .map(|n| i32::try_from(n.as_i64().expect("int")).expect("i32"))
            .collect();
        (v[0], v[1], v[2])
    }

    /// `normal(shape, seed, dtype)` of the reference script.
    fn normal(shape: &[i32], seed: u64, dtype: Dtype) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(dtype)?)
    }

    fn dtype_named(name: &str) -> Dtype {
        match name {
            "bfloat16" => Dtype::Bfloat16,
            "float16" => Dtype::Float16,
            "float32" => Dtype::Float32,
            other => panic!("dtype {other}"),
        }
    }

    #[test]
    fn kernels_are_pythons() {
        let reference = reference();
        let kernels = reference["kernels"].as_object().expect("kernels");
        let specs = [
            mirror_spec(),
            score_spec(128, 4, false),
            score_spec(128, 4, true),
            score_spec(256, 16, false),
            score_spec(256, 16, true),
        ];
        assert_eq!(kernels.len(), specs.len());
        for spec in specs {
            let recorded = &kernels[&spec.name];
            assert!(recorded.is_object(), "{} not recorded", spec.name);
            let names = |key: &str| -> Vec<String> {
                recorded[key]
                    .as_array()
                    .expect("names")
                    .iter()
                    .map(|n| n.as_str().expect("name").to_owned())
                    .collect()
            };
            assert_eq!(names("input_names"), spec.inputs, "{} inputs", spec.name);
            assert_eq!(names("output_names"), spec.outputs, "{} outputs", spec.name);
            assert_eq!(recorded["ensure_row_contiguous"].as_bool(), Some(true));
            assert_eq!(
                recorded["source_sha256"].as_str(),
                Some(sha256(spec.source.as_bytes()).as_str()),
                "{} source",
                spec.name
            );
            // The recorded header is the tensor-unit build of the common header.
            if tensor_units() {
                assert_eq!(
                    recorded["header_sha256"].as_str(),
                    Some(sha256(spec.header.as_bytes()).as_str()),
                    "{} header",
                    spec.name
                );
            }
        }
    }

    #[test]
    fn launch_geometry_is_pythons() -> Result<()> {
        let reference = reference();
        for case in reference["mirror_cases"].as_array().expect("mirror cases") {
            let (grid, group, _) = mirror_grid(int(case, "blocks"))?;
            assert_eq!(grid, dims(case, "grid"), "mirror grid of {case}");
            assert_eq!(group, dims(case, "threadgroup"));
        }
        for case in reference["score_cases"].as_array().expect("score cases") {
            let (grid, group) = score_grid(int(case, "logical"), int(case, "rows"))?;
            assert_eq!(grid, dims(case, "grid"), "score grid of {case}");
            assert_eq!(group, dims(case, "threadgroup"));
            let chunk = if int(case, "heads") <= 4 { 4 } else { 16 };
            let template = &case["template"];
            assert_eq!(template[1][1].as_i64(), Some(i64::from(chunk)));
        }
        assert!(mirror_grid(0).is_err());
        assert!(mirror_grid(i32::MAX).is_err());
        assert!(score_grid(128 * 65_536, 1).is_err());
        Ok(())
    }

    #[test]
    fn switches_parse() {
        assert_eq!(settings_of(None, None, None, true), None);
        assert_eq!(settings_of(Some("0"), None, None, true), None);
        assert_eq!(settings_of(Some("auto"), None, None, true), None);
        let on = settings_of(Some(" On "), None, None, true).expect("on");
        assert!(on.int8_dot);
        assert_eq!(on.min_blocks, 512);
        let plain = settings_of(Some("1"), None, Some("x"), false).expect("on");
        assert!(!plain.int8_dot);
        assert_eq!(plain.min_blocks, 512);
        let set = settings_of(Some("yes"), Some("off"), Some(" 0 "), true).expect("on");
        assert!(!set.int8_dot);
        assert_eq!(set.min_blocks, 1);
        assert!(set.serves(1, 128));
        assert!(!set.serves(1, 64));
        assert!(!on.serves(511, 128));
        assert!(on.serves(512, 256));
    }

    /// The mirror kernel's codes and scales hash as Python's.
    #[test]
    fn mirror_matches_python() -> Result<()> {
        for case in reference()["mirror_cases"]
            .as_array()
            .expect("mirror cases")
        {
            let (blocks, dim) = (int(case, "blocks"), int(case, "dim"));
            let dtype = dtype_named(case["dtype"].as_str().expect("dtype"));
            let mut pooled = normal(&[blocks, dim], 11, dtype)?;
            if let Some(nan_block) = case["nan_block"].as_i64() {
                let row = eq(
                    &arange::<_, i32>(0, blocks, 1)?.expand_dims(1)?,
                    Array::from_int(i32::try_from(nan_block).expect("i32")),
                )?;
                let nan = Array::from_f32(f32::NAN).as_dtype(dtype)?;
                pooled = select(&row, &nan, &pooled)?;
            }
            assert_eq!(
                Some(digest(&pooled)?.as_str()),
                case["inputs"]["pooled"].as_str(),
                "{case}: inputs"
            );
            let (codes, scales) = quantize(&pooled)?;
            assert_eq!(
                Some(digest(&codes)?.as_str()),
                case["outputs"]["k_rot_i8"].as_str(),
                "{case}: codes"
            );
            assert_eq!(
                Some(digest(&scales)?.as_str()),
                case["outputs"]["k_scales_f16"].as_str(),
                "{case}: scales"
            );
        }
        Ok(())
    }

    /// The scorer's frontier and scores hash as Python's adapter's, through
    /// a mirror synced from the pooled blocks.
    #[test]
    fn scores_match_python() -> Result<()> {
        for case in reference()["score_cases"].as_array().expect("score cases") {
            let (rows, heads, dim) = (int(case, "rows"), int(case, "heads"), int(case, "dim"));
            let (start, logical) = (int(case, "pos_start"), int(case, "logical"));
            let pooled = normal(&[1, logical, dim], 12, Dtype::Bfloat16)?;
            let q = normal(&[1, rows, heads, dim], 13, Dtype::Bfloat16)?;
            assert_eq!(
                Some(digest(&pooled)?.as_str()),
                case["inputs"]["pooled"].as_str()
            );
            assert_eq!(Some(digest(&q)?.as_str()), case["inputs"]["q"].as_str());
            let frontier = causal_max_blocks(rows, start, 4, logical)?;
            assert_eq!(
                Some(digest(&frontier)?.as_str()),
                case["outputs"]["causal_max_block"].as_str(),
                "{case}: frontier"
            );
            let mut mirror = Mirror::new();
            mirror.sync(&pooled, logical)?;
            let settings = Settings {
                int8_dot: case["int8_dot"].as_i64() == Some(1),
                min_blocks: 512,
            };
            let scores = mirror.score(&q, start, 4, settings)?;
            assert_eq!(
                Some(digest(&scores)?.as_str()),
                case["outputs"]["scores"].as_str(),
                "{case}: scores"
            );
        }
        Ok(())
    }

    /// `measure_qsa_rot8_quality`'s receipts, from the same inputs.
    #[test]
    fn receipts_match_python() -> Result<()> {
        for case in reference()["receipt_cases"]
            .as_array()
            .expect("receipt cases")
        {
            let (rows, heads, dim, blocks) = (
                int(case, "rows"),
                int(case, "heads"),
                int(case, "dim"),
                int(case, "blocks"),
            );
            let q = normal(&[rows, heads, dim], 21, Dtype::Bfloat16)?;
            let pooled = normal(&[blocks, dim], 22, Dtype::Bfloat16)?;
            assert_eq!(Some(digest(&q)?.as_str()), case["inputs"]["q"].as_str());
            assert_eq!(
                Some(digest(&super::reference_scores(&q, &pooled)?)?.as_str()),
                case["reference_scores"].as_str(),
                "{case}: float32 scores"
            );
            let got = measure_quality(&q, &pooled, 512)?;
            let want = &case["receipt"];
            let float = |key: &str| want[key].as_f64().unwrap_or_else(|| panic!("{key}"));
            assert_eq!(got.num_pooled_blocks, int(want, "num_pooled_blocks"));
            assert_eq!(got.num_heads, int(want, "num_heads"));
            assert_eq!(got.head_dim, int(want, "head_dim"));
            assert_eq!(got.topk, int(want, "topk"));
            assert_eq!(
                Some(got.fp32_mirror_bytes),
                want["fp32_mirror_bytes"].as_i64()
            );
            assert_eq!(
                Some(got.rot8_mirror_bytes),
                want["rot8_mirror_bytes"].as_i64()
            );
            assert_eq!(
                got.memory_reduction_ratio.to_bits(),
                float("memory_reduction_ratio").to_bits()
            );
            assert_eq!(
                got.score_max_abs_err.to_bits(),
                float("score_max_abs_err").to_bits()
            );
            // Means and the KL are float64 sums in another order than
            // numpy's pairwise ones: equal to well under 1e-9 relative.
            for (key, value) in [
                ("topk_jaccard_mean", got.topk_jaccard_mean),
                ("topk_recall_mean", got.topk_recall_mean),
                ("attention_kl_nats", got.attention_kl_nats),
            ] {
                let want = float(key);
                assert!(
                    (value - want).abs() <= want.abs() * 1e-9,
                    "{case}: {key} {value} against {want}"
                );
            }
        }
        Ok(())
    }

    /// A mirror trimmed and brought forward over rewritten blocks equals one
    /// built from scratch over the same pooled keys, as Python's reset and
    /// requantize gives.
    #[test]
    fn a_trimmed_mirror_equals_a_rebuilt_one() -> Result<()> {
        let first = normal(&[1, 700, 128], 31, Dtype::Bfloat16)?;
        let mut mirror = Mirror::new();
        mirror.sync(&first, 300)?;
        mirror.sync(&first, 700)?;
        assert_eq!(mirror.len(), 700);
        mirror.truncate(600);
        assert_eq!(mirror.len(), 600);
        // Blocks 600.. rewritten (a verify's rejected rows, pooled again).
        let rewritten = normal(&[1, 700, 128], 32, Dtype::Bfloat16)?;
        let pooled = select(
            &arange::<_, i32>(0, 700, 1)?
                .reshape(&[1, 700, 1])?
                .lt(Array::from_int(600))?,
            &first,
            &rewritten,
        )?;
        mirror.sync(&pooled, 700)?;
        let mut fresh = Mirror::new();
        fresh.sync(&pooled, 700)?;
        let (codes, scales) = mirror.valid()?;
        let (fresh_codes, fresh_scales) = fresh.valid()?;
        assert_eq!(digest(&codes)?, digest(&fresh_codes)?);
        assert_eq!(digest(&scales)?, digest(&fresh_scales)?);
        // A sync to fewer blocks drops the rest.
        mirror.sync(&pooled, 650)?;
        assert_eq!(mirror.len(), 650);
        Ok(())
    }

    /// The scorer alone against the eager scorer's ops (float32 GEMM over
    /// the transposed mirror, relu, head sum, scale, mask, tie-break) at the
    /// indexer's geometry: 200 scorings in one evaluation, medians of seven,
    /// microseconds a scoring. Run with `cargo test --release -p mtplx-qwen4
    /// rot8_scorer_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing harness, not a check"]
    fn rot8_scorer_timing() -> Result<()> {
        use std::time::Instant;

        use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
        use mtplx_mlx::mlx_rs::ops::{lt, matmul, maximum, sum_axis};
        for blocks in [1_024, 2_048, 5_632, 16_384] {
            let pooled = normal(&[1, blocks, 128], 51, Dtype::Bfloat16)?;
            let mut mirror = Mirror::new();
            mirror.sync(&pooled, blocks)?;
            let transposed = pooled
                .as_dtype(Dtype::Float32)?
                .swap_axes(1, 2)?
                .expand_dims(1)?;
            transposed.eval()?;
            for rows in [1, 4, 8, 16] {
                let q = normal(&[1, rows, 4, 128], 52, Dtype::Bfloat16)?;
                q.eval()?;
                let start = blocks * 4 - rows;
                let settings = Settings {
                    int8_dot: tensor_units(),
                    min_blocks: 512,
                };
                let eager = || -> Result<Array> {
                    let scores = matmul(&q.as_dtype(Dtype::Float32)?, &transposed)?;
                    let scores = sum_axis(&maximum(&scores, Array::from_f32(0.0))?, 2, false)?
                        .divide(Array::from_f32(11.313_708))?
                        .index(0);
                    let blk = arange::<_, i32>(0, blocks, 1)?.expand_dims(0)?;
                    let visible: Vec<i32> = (start..start + rows).map(|p| (p + 1) / 4).collect();
                    let valid = lt(&blk, Array::from_slice(&visible, &[rows, 1]))?;
                    let masked = select(&valid, &scores, Array::from_f32(f32::NEG_INFINITY))?;
                    Ok(masked.subtract(
                        blk.as_dtype(Dtype::Float32)?
                            .multiply(Array::from_f32(1e-12))?,
                    )?)
                };
                let lane = || mirror.score(&q, start, 4, settings);
                let mut times = [Vec::new(), Vec::new()];
                for _ in 0..7 {
                    for (arm, slot) in times.iter_mut().enumerate() {
                        let began = Instant::now();
                        let mut total = Array::from_f32(0.0);
                        for _ in 0..200 {
                            let scores = if arm == 0 { eager()? } else { lane()? };
                            total = total.add(scores.index((.., 0..1)).sum(None)?)?;
                        }
                        total.eval()?;
                        slot.push(began.elapsed().as_secs_f64() * 1e6 / 200.0);
                    }
                }
                for (name, slot) in ["eager", "rot8"].iter().zip(&mut times) {
                    slot.sort_by(f64::total_cmp);
                    println!(
                        "blocks {blocks} rows {rows} {name}: median {:.1} us (min {:.1})",
                        slot[3], slot[0]
                    );
                }
            }
        }
        Ok(())
    }
}
