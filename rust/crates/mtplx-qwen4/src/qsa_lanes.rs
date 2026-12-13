//! Python's sparse prefill lane on tensor-unit GPUs (phase 5 item 7).
//!
//! This is what `qwen4_exp` runs on an M5 for a prefill chunk past the sparse
//! crossover: four Metal kernels launched through [`MetalKernel`] with
//! Python's own source (`mtplx/kernels/qsa_indexer_prefill.py` and
//! `qsa_nax_half2.py`):
//!
//! 1. `mtplx_qsa_prefill_mpp_scores_q16_h4d128_s8k{4,8,16}`, the reuse score
//!    kernel: the indexer's relu-summed block scores, float32 `[rows,
//!    blocks]`, on the tensor units.
//! 2. `mtplx_qsa_prefill_topk_blocks_simd_nrt_k512_r4`: each row's 512 best
//!    complete blocks, exact, in ascending order, with their validity.
//! 3. `mtplx_qsa_dsplit4_merge2`: the union of two neighbouring rows' blocks.
//! 4. `mtplx_qsa_nax_dsplit4_pair`: the two rows' attention over that union
//!    and their open tail, read from the KV cache in place.
//!
//! Each kernel is bit-identical to Python's on the same inputs (the tests
//! against `tools/parity/qsa-lanes-ref.json`). Against the eager oracle in
//! [`crate::qsa`] the lane is class C: the tensor-unit scores differ from the
//! float32 matmul in the last bits, and the attention keeps its
//! probabilities in float16.

use std::cell::OnceCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{concatenate, zeros_dtype};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::narrow;

use crate::{Error, Result};

/// Blocks each query row attends to: `QSAIndexer.block_topk` for both packs.
pub(crate) const TOPK: i32 = 512;
/// Tokens per pooled block: `indexer_compress_ratio`.
pub(crate) const RATIO: i32 = 4;
/// Indexer query heads and their width, the reuse kernel's only geometry.
const INDEX_HEADS: i32 = 4;
const INDEX_DIM: i32 = 128;

/// `_qsa_prefill_min_rows`: narrower forwards keep the decode and verify
/// paths.
const MIN_ROWS: i32 = 32;
/// `_qsa_prefill_min_context`: the history a narrow forward's earliest query
/// needs before the sparse lane serves it.
const MIN_CONTEXT: i32 = 32_768;
/// `_QSA_PREFILL_WIDE_ROWS` and `_qsa_prefill_lowered_min_rows`: forwards this
/// wide take the lowered crossover.
const WIDE_ROWS: i32 = 2048;
/// `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT`, as production's turbo profile sets
/// it: a wide forward reaching this context takes the sparse lane.
const WIDE_MIN_CONTEXT: i32 = 4096;
/// `qsa_nax_half2`'s dsplit4 kernels serve forwards of at least this many
/// rows; narrower ones take Python's other half2 kernels, not ported.
const DSPLIT4_MIN_ROWS: i32 = 64;
/// `_KEPT_TOPK_MIN_BLOCKS`: from here Python's kept-keys selector serves
/// instead of the simd one; the port selects such rows on the eager path.
const SIMD_MAX_BLOCKS: i32 = 8191;

/// `DEFAULT_PREFILL_SCORE_WORKSPACE_BYTES`: the float32 score plane of one
/// launch stays under this.
const SCORE_WORKSPACE_BYTES: i64 = 128 * 1024 * 1024;
/// `PREFILL_ROW_ALIGNMENT`.
const ROW_ALIGNMENT: i32 = 32;
/// `MAX_METAL_GRID_TGS`.
const MAX_GRID_GROUPS: i32 = 65_535;
/// `_SCORE_REUSE_SIMDGROUPS`, `_SCORE_REUSE_QUERIES_PER_SIMDGROUP` and
/// `_SCORE_REUSE_KEY_TILES`.
const REUSE_SIMDGROUPS: i32 = 8;
const REUSE_QUERIES: i32 = 16;
const REUSE_KEY_TILES: i32 = 16;
/// `PREFILL_SPLIT_MIN_KV`: below this many tokens the reuse kernel keeps
/// its 16 key tiles.
const SPLIT_MIN_TOKENS: i32 = 16_384;
/// `choose_reuse_key_tiles`'s `gpu_cores` default: Python fixes it at 40, on
/// every GPU.
const REUSE_GPU_CORES: i32 = 40;
/// `_SIMD_TOPK_LANES`.
const SIMD_LANES: i32 = 32;

const SCORE_HEADER: &str = include_str!("qsa_lanes/scores.h.metal");
const SCORE_SOURCE: &str = include_str!("qsa_lanes/scores.metal");
const TOPK_HEADER: &str = include_str!("qsa_lanes/topk_simd.h.metal");
const TOPK_SOURCE: &str = include_str!("qsa_lanes/topk_simd.metal");
const MERGE_HEADER: &str = include_str!("qsa_lanes/merge2.h.metal");
const MERGE_SOURCE: &str = include_str!("qsa_lanes/merge2.metal");
const PAIR_HEADER: &str = include_str!("qsa_lanes/dsplit4_pair.h.metal");
const PAIR_SOURCE: &str = include_str!("qsa_lanes/dsplit4.metal");

static METAL_SELECTIONS: AtomicU64 = AtomicU64::new(0);
static EAGER_SELECTIONS: AtomicU64 = AtomicU64::new(0);
static SPARSE_ATTENTIONS: AtomicU64 = AtomicU64::new(0);
static UNAVAILABLE: AtomicBool = AtomicBool::new(false);

/// How many forwards each part of the lane has served in this process (the
/// lane counts of Python's `qwen4_exp`), for harnesses and traces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Selections by the Metal selector (`metal_selector`).
    pub metal_selections: u64,
    /// Selections by the eager oracle in block form (`eager_selector`).
    pub eager_selections: u64,
    /// Block-sparse attentions (`flash_kernel`).
    pub sparse_attentions: u64,
    /// Whether the first-use probe failed, so the lane is off
    /// (`qsa_prefill_lane_off` in Python's demotion ledger).
    pub unavailable: bool,
}

/// The lane's counts so far.
pub fn counts() -> Counts {
    Counts {
        metal_selections: METAL_SELECTIONS.load(Ordering::Relaxed),
        eager_selections: EAGER_SELECTIONS.load(Ordering::Relaxed),
        sparse_attentions: SPARSE_ATTENTIONS.load(Ordering::Relaxed),
        unavailable: UNAVAILABLE.load(Ordering::Relaxed),
    }
}

/// Count one eager selection in block form.
pub(crate) fn note_eager_selection() {
    EAGER_SELECTIONS.fetch_add(1, Ordering::Relaxed);
}

/// The lane's switches, read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Switches {
    /// `MTPLX_QWEN4_QSA_PREFILL_ATTENTION` (default on): the block-sparse
    /// attention for chunks past the crossover. Off, those chunks take the
    /// oracle's mask and dense attention.
    pub attention: bool,
    /// `MTPLX_QWEN4_QSA_PREFILL_SELECTOR` (default on): the Metal block
    /// selector feeding that attention. Off, the oracle's selection feeds it,
    /// in Python's `eager_selector` block form.
    pub selector: bool,
}

/// The lane's switches on this machine: both off without tensor units.
pub(crate) fn switches() -> Switches {
    static SWITCHES: OnceLock<Switches> = OnceLock::new();
    *SWITCHES.get_or_init(|| {
        let units = tensor_units();
        let on = |name: &str| units && switch_on(std::env::var(name).ok().as_deref());
        Switches {
            attention: on("MTPLX_QWEN4_QSA_PREFILL_ATTENTION"),
            selector: on("MTPLX_QWEN4_QSA_PREFILL_SELECTOR"),
        }
    })
}

thread_local! {
    static READY: OnceCell<bool> = const { OnceCell::new() };
}

/// Whether the lane's kernels compile and run here. At first use, on the
/// thread that runs the forwards, they run once on small zero inputs and are
/// evaluated, as Python's `qsa_prefill_mpp_compile_supported` probe does: a
/// Metal SDK that cannot compile the tensor-unit pipelines leaves the lane
/// off instead of failing a request.
pub(crate) fn ready() -> bool {
    READY.with(|cell| {
        *cell.get_or_init(|| {
            let ok = probe().is_ok();
            if !ok {
                UNAVAILABLE.store(true, Ordering::Relaxed);
            }
            ok
        })
    })
}

/// One forward of 64 rows ending at 2,052 tokens (513 blocks) through the
/// four kernels.
fn probe() -> Result<()> {
    let (start, rows, total, capacity) = (1988, 64, 2052, 2304);
    let q_index = zeros_dtype(&[1, rows, INDEX_HEADS, INDEX_DIM], Dtype::Bfloat16)?;
    let pooled = zeros_dtype(&[1, total / RATIO, INDEX_DIM], Dtype::Bfloat16)?;
    let (ids, valid, _) = top_blocks(&scores(&q_index, &pooled)?, start, total, total / RATIO)?;
    let q = zeros_dtype(&[1, 16, rows, 256], Dtype::Bfloat16)?;
    let kv = zeros_dtype(&[1, 2, capacity, 256], Dtype::Bfloat16)?;
    let blocks = Blocks { ids, valid };
    pair_attention(&q, &kv, &kv, &blocks, start, total, 0.0625)?.eval()?;
    Ok(())
}

/// A switch's value: on unless it says `0`, `false`, `no` or `off`.
fn switch_on(raw: Option<&str>) -> bool {
    raw.is_none_or(|value| {
        !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// `nax_detect.nax_available()`: an Apple GPU of generation 17 (M5) or later
/// on macOS 26.2 or later, unless `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`
/// rehearses one without. The port reads the chip's name (`Apple M5 Max`) for
/// the GPU generation; MLX's own rule reads the device's `architecture`
/// (`applegpu_g17s`, from `Device::info`), which the shared detector the
/// phase 5 tracks are converging on will use.
fn tensor_units() -> bool {
    if std::env::var("MTPLX_FORCE_GPU_FAMILY_FALLBACK")
        .is_ok_and(|raw| matches!(raw.trim(), "1" | "true" | "yes" | "on"))
    {
        return false;
    }
    let chip = sysctl("machdep.cpu.brand_string");
    let macos = sysctl("kern.osproductversion");
    chip.as_deref()
        .and_then(m_generation)
        .is_some_and(|m| m >= 5)
        && macos
            .as_deref()
            .and_then(major_minor)
            .is_some_and(|v| v >= (26, 2))
}

fn sysctl(name: &str) -> Option<String> {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", name])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// `5` for `Apple M5 Max`.
fn m_generation(chip: &str) -> Option<u32> {
    let rest = chip.strip_prefix("Apple M")?;
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// `(26, 2)` for `26.2` or `26.2.1`.
fn major_minor(version: &str) -> Option<(u32, u32)> {
    let mut parts = version.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().map_or(Some(0), |p| p.parse().ok())?;
    Some((major, minor))
}

/// `_qsa_large_prefill_enabled(rows, total)` with production's crossovers,
/// for a forward that is not a row-stable verify: whether `rows` rows ending
/// at `total` tokens take the sparse lane. A wide forward takes it once the
/// context it reaches is past the wide crossover; a narrower one once its
/// earliest query has the general crossover's history.
pub(crate) const fn takes_sparse_lane(rows: i32, total: i32) -> bool {
    rows >= MIN_ROWS
        && (total - rows >= floor(rows) || (rows >= WIDE_ROWS && total >= WIDE_MIN_CONTEXT))
}

/// `_qsa_prefill_floor(rows)`.
const fn floor(rows: i32) -> i32 {
    if rows >= WIDE_ROWS && WIDE_MIN_CONTEXT < MIN_CONTEXT {
        WIDE_MIN_CONTEXT
    } else {
        MIN_CONTEXT
    }
}

/// Whether the block-sparse attention serves a forward of `rows` rows: the
/// dsplit4 kernels' width.
pub(crate) const fn attention_serves(rows: i32) -> bool {
    rows >= DSPLIT4_MIN_ROWS
}

/// Whether the Metal selector serves a context of `blocks` complete blocks:
/// the simd top-k's range.
pub(crate) const fn selector_serves(blocks: i32) -> bool {
    blocks >= TOPK && blocks <= SIMD_MAX_BLOCKS
}

/// Whether the selector's kernels take these prepared queries (`[1, rows,
/// 4, 128]`) and pooled blocks (`[1, blocks, 128]`): half or bfloat16, the
/// same for both (`qsa_indexer_prefill_scores_mpp_supported`).
pub(crate) fn selector_fits(q: &Array, pooled: &Array) -> bool {
    let shape = q.shape();
    half_width(q.dtype())
        && pooled.dtype() == q.dtype()
        && shape.len() == 4
        && shape[0] == 1
        && shape[2] == INDEX_HEADS
        && shape[3] == INDEX_DIM
        && pooled.shape().len() == 3
        && pooled.shape()[2] == INDEX_DIM
}

/// Whether the dsplit4 paired kernels take an attention of `heads` query
/// heads over `kv_heads` key heads of `head_dim` (`qsa_nax_half2`'s dsplit4
/// conditions: head dim 256, at most 8 query heads a key head).
pub(crate) const fn attention_fits(heads: i32, kv_heads: i32, head_dim: i32) -> bool {
    kv_heads > 0 && heads % kv_heads == 0 && heads / kv_heads <= 8 && head_dim == 256
}

/// Half or bfloat16: the dtypes the lane's kernels read.
pub(crate) const fn half_width(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Float16 | Dtype::Bfloat16)
}

/// One forward's block selection: `[rows, 512]` block ids, ascending, and
/// whether each slot holds a complete block the row can see (a row with
/// fewer than 512 has padding, id 0).
pub struct Blocks {
    /// The block ids, int32.
    pub ids: Array,
    /// Their validity, bool.
    pub valid: Array,
}

/// `qsa_indexer_prefill_blocks_metal`: the 512 best complete blocks of each
/// of `q`'s rows (`[1, rows, 4, 128]`, positions `start..start + rows`, the
/// prepared indexer queries) among `pooled`'s (`[1, blocks, 128]`, the
/// context's complete blocks), through the score kernel and the simd top-k,
/// in row chunks whose score plane fits the workspace.
///
/// # Errors
///
/// Fails when MLX rejects a launch.
pub(crate) fn select(q: &Array, pooled: &Array, start: i32, total: i32) -> Result<Blocks> {
    let rows = q.shape()[1];
    let blocks = pooled.shape()[1];
    let chunk = score_chunk_rows(rows, blocks);
    let mut ids = Vec::new();
    let mut valid = Vec::new();
    let mut row = 0;
    while row < rows {
        let stop = rows.min(row + chunk);
        let scores = scores(&q.index((.., row..stop)), pooled)?;
        let (chunk_ids, chunk_valid, _) = top_blocks(&scores, start + row, total, blocks)?;
        ids.push(chunk_ids);
        valid.push(chunk_valid);
        row = stop;
    }
    METAL_SELECTIONS.fetch_add(1, Ordering::Relaxed);
    Ok(if ids.len() == 1 {
        Blocks {
            ids: ids.swap_remove(0),
            valid: valid.swap_remove(0),
        }
    } else {
        Blocks {
            ids: concatenate(&ids.iter().collect::<Vec<_>>(), 0)?,
            valid: concatenate(&valid.iter().collect::<Vec<_>>(), 0)?,
        }
    })
}

/// `qsa_indexer_prefill_score_chunk_rows(rows, heads, blocks,
/// producer="mpp")`: rows per score launch, one float32 plane in the
/// workspace, a multiple of 32 when it splits.
pub(crate) fn score_chunk_rows(rows: i32, blocks: i32) -> i32 {
    let per_row = i64::from(blocks.max(1)) * 4;
    let fit = i32::try_from((SCORE_WORKSPACE_BYTES / per_row).max(1)).unwrap_or(i32::MAX);
    let chunk = rows.min(fit);
    if chunk >= ROW_ALIGNMENT && chunk < rows {
        ((chunk / ROW_ALIGNMENT) * ROW_ALIGNMENT).max(ROW_ALIGNMENT)
    } else {
        chunk
    }
}

/// `choose_reuse_key_tiles(rows, blocks)` with Python's defaults: 16 key
/// tiles of 32 blocks, halved down to 4 while a long context's grid would
/// leave cores idle.
pub(crate) const fn reuse_key_tiles(rows: i32, blocks: i32) -> i32 {
    if blocks * RATIO < SPLIT_MIN_TOKENS {
        return REUSE_KEY_TILES;
    }
    let per_group = REUSE_QUERIES * REUSE_SIMDGROUPS;
    let query_tiles = (rows + per_group - 1) / per_group;
    let key_tiles = (blocks + 31) / 32;
    let target = REUSE_GPU_CORES * 4;
    let mut tiles = REUSE_KEY_TILES;
    while tiles > 4 && query_tiles * ((key_tiles + tiles - 1) / tiles) < target {
        tiles /= 2;
    }
    tiles
}

/// The reuse score kernel's launch for `rows` query rows over `blocks`
/// blocks: its key tiles, grid and threadgroup.
pub(crate) const fn score_launch(
    rows: i32,
    blocks: i32,
) -> (i32, (i32, i32, i32), (i32, i32, i32)) {
    let tiles = reuse_key_tiles(rows, blocks);
    let per_group = REUSE_QUERIES * REUSE_SIMDGROUPS;
    let query_tiles = (rows + per_group - 1) / per_group;
    let key_groups = ((blocks + 31) / 32 + tiles - 1) / tiles;
    let threads = 32 * REUSE_SIMDGROUPS;
    let key_tgs = if key_groups < MAX_GRID_GROUPS {
        key_groups
    } else {
        MAX_GRID_GROUPS
    };
    let query_tgs = if query_tiles < MAX_GRID_GROUPS {
        query_tiles
    } else {
        MAX_GRID_GROUPS
    };
    (tiles, (key_tgs * threads, query_tgs, 1), (threads, 1, 1))
}

/// The reuse kernel's header for `tiles` key tiles, as
/// `_prefill_mpp_score_reuse_kernel(8, tiles, False, True)` builds it.
pub(crate) fn score_header(tiles: i32) -> String {
    format!(
        "{SCORE_HEADER}constant constexpr uint QSA_REUSE_KEY_TILES = {tiles};\n\
         constant constexpr uint QSA_REUSE_QUERIES = {REUSE_QUERIES};\n"
    )
}

/// The reuse kernel's name for `tiles` key tiles.
pub(crate) fn score_name(tiles: i32) -> String {
    format!("mtplx_qsa_prefill_mpp_scores_q16_h4d128_s{REUSE_SIMDGROUPS}k{tiles}")
}

thread_local! {
    /// The kernel handles are not `Send`; the engine runs every forward on
    /// one owner thread, which builds each once.
    static SCORE_KERNELS: [OnceCell<std::result::Result<MetalKernel, String>>; 3] =
        const { [OnceCell::new(), OnceCell::new(), OnceCell::new()] };
    static TOPK_KERNEL: OnceCell<std::result::Result<MetalKernel, String>> =
        const { OnceCell::new() };
    static MERGE_KERNEL: OnceCell<std::result::Result<MetalKernel, String>> =
        const { OnceCell::new() };
    static PAIR_KERNEL: OnceCell<std::result::Result<MetalKernel, String>> =
        const { OnceCell::new() };
}

/// The kernels the lane builds: name, inputs, outputs, row-contiguity,
/// header and source, as Python's factories make them.
pub(crate) struct Spec {
    pub name: String,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub row_contiguous: bool,
    pub header: String,
    pub source: &'static str,
}

pub(crate) fn score_spec(tiles: i32) -> Spec {
    Spec {
        name: score_name(tiles),
        inputs: &["q", "pooled"],
        outputs: &["scores"],
        row_contiguous: false,
        header: score_header(tiles),
        source: SCORE_SOURCE,
    }
}

pub(crate) fn topk_spec() -> Spec {
    Spec {
        name: format!("mtplx_qsa_prefill_topk_blocks_simd_nrt_k{TOPK}_r{RATIO}"),
        inputs: &["scores", "pos_start", "total_tokens", "logical_blocks"],
        outputs: &["block_ids", "block_valid", "adjusted_scores"],
        row_contiguous: true,
        header: TOPK_HEADER.to_owned(),
        source: TOPK_SOURCE,
    }
}

pub(crate) fn merge_spec() -> Spec {
    Spec {
        name: "mtplx_qsa_dsplit4_merge2".to_owned(),
        inputs: &["idx_buf", "idx_valid", "params"],
        outputs: &["out_entries", "out_counts"],
        row_contiguous: false,
        header: MERGE_HEADER.to_owned(),
        source: MERGE_SOURCE,
    }
}

pub(crate) fn pair_spec() -> Spec {
    Spec {
        name: "mtplx_qsa_nax_dsplit4_pair".to_owned(),
        inputs: &["q", "k", "v", "u_entries", "u_counts", "params"],
        outputs: &["out"],
        row_contiguous: false,
        header: PAIR_HEADER.to_owned(),
        source: PAIR_SOURCE,
    }
}

fn build(spec: &Spec) -> std::result::Result<MetalKernel, String> {
    MetalKernel::new(
        &spec.name,
        spec.inputs,
        spec.outputs,
        spec.source,
        MetalKernelOptions {
            header: spec.header.clone(),
            ensure_row_contiguous: spec.row_contiguous,
            atomic_outputs: false,
        },
    )
    .map_err(|e| e.to_string())
}

/// Run `kernel` (built from `spec` on first use) once.
///
/// # Safety
///
/// The launch must keep the kernel's reads inside its inputs and its writes
/// inside its outputs, as Python's launch of the same source does.
unsafe fn launch(
    cell: &OnceCell<std::result::Result<MetalKernel, String>>,
    spec: impl FnOnce() -> Spec,
    inputs: &[&Array],
    outputs: &[MetalKernelOutput],
    grid: (i32, i32, i32),
    group: (i32, i32, i32),
    options: MetalKernelApplyOptions,
) -> Result<Vec<Array>> {
    let spec = cell.get_or_init(|| build(&spec()));
    let kernel = spec
        .as_ref()
        .map_err(|e| Error::Config(format!("QSA lane kernel: {e}")))?;
    // SAFETY: the caller's contract.
    unsafe { kernel.apply(inputs, outputs, grid, group, options) }.map_err(Error::from)
}

/// The reuse kernel's block scores of `q` (`[1, rows, 4, 128]`) against
/// `pooled` (`[1, blocks, 128]`): float32 `[rows, blocks]`.
pub(crate) fn scores(q: &Array, pooled: &Array) -> Result<Array> {
    let rows = q.shape()[1];
    let blocks = pooled.shape()[1];
    let (tiles, grid, group) = score_launch(rows, blocks);
    let slot = match tiles {
        4 => 0,
        8 => 1,
        _ => 2,
    };
    let outputs = [MetalKernelOutput {
        shape: vec![rows, blocks],
        dtype: Dtype::Float32,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("InT".to_owned(), TemplateArg::Dtype(q.dtype())),
            ("HEADS".to_owned(), TemplateArg::Int(INDEX_HEADS)),
            ("HEAD_DIM".to_owned(), TemplateArg::Int(INDEX_DIM)),
        ],
        ..Default::default()
    };
    let mut out = SCORE_KERNELS.with(|cells| {
        // SAFETY: Python's launch of this source for the same shapes: the
        // kernel reads `q` and `pooled` through their shapes and strides and
        // writes every element of the `[rows, blocks]` plane.
        unsafe {
            launch(
                &cells[slot],
                || score_spec(tiles),
                &[q, pooled],
                &outputs,
                grid,
                group,
                options,
            )
        }
    })?;
    out.pop()
        .ok_or_else(|| Error::Config("score kernel output".into()))
}

/// The simd top-k of `scores` (`[rows, blocks]`, rows at `start..`, a
/// context of `total` tokens): each row's ids, validity and adjusted scores
/// `[rows, 512]`.
pub(crate) fn top_blocks(
    scores: &Array,
    start: i32,
    total: i32,
    blocks: i32,
) -> Result<(Array, Array, Array)> {
    let rows = scores.shape()[0];
    let outputs = [
        MetalKernelOutput {
            shape: vec![rows, TOPK],
            dtype: Dtype::Int32,
        },
        MetalKernelOutput {
            shape: vec![rows, TOPK],
            dtype: Dtype::Bool,
        },
        MetalKernelOutput {
            shape: vec![rows, TOPK],
            dtype: Dtype::Float32,
        },
    ];
    let scalars = [
        Array::from_slice(&[start], &[1]),
        Array::from_slice(&[total], &[1]),
        Array::from_slice(&[blocks], &[1]),
    ];
    let mut out = TOPK_KERNEL.with(|cell| {
        // SAFETY: Python's launch: one simdgroup per row reads its score row
        // and writes the row's 512 slots of each output.
        unsafe {
            launch(
                cell,
                topk_spec,
                &[scores, &scalars[0], &scalars[1], &scalars[2]],
                &outputs,
                (rows * SIMD_LANES, 1, 1),
                (SIMD_LANES, 1, 1),
                MetalKernelApplyOptions::default(),
            )
        }
    })?;
    let adjusted = out
        .pop()
        .ok_or_else(|| Error::Config("top-k output".into()))?;
    let valid = out
        .pop()
        .ok_or_else(|| Error::Config("top-k output".into()))?;
    let ids = out
        .pop()
        .ok_or_else(|| Error::Config("top-k output".into()))?;
    Ok((ids, valid, adjusted))
}

/// `qsa_nax_half2(q, keys, values, ids, valid)` on its dsplit4 paired path:
/// the attention of `q` (`[1, heads, rows, 256]`, positions `start..start +
/// rows`) over each row's selected blocks and open tail among the first
/// `total` of `keys` and `values` (`[1, kv_heads, capacity, 256]`, read in
/// place), `[1, heads, rows, 256]` in `q`'s dtype.
///
/// # Errors
///
/// Fails when MLX rejects a launch.
pub(crate) fn attend(
    q: &Array,
    keys: &Array,
    values: &Array,
    blocks: &Blocks,
    start: i32,
    total: i32,
    scale: f32,
) -> Result<Array> {
    let out = pair_attention(q, keys, values, blocks, start, total, scale)?;
    SPARSE_ATTENTIONS.fetch_add(1, Ordering::Relaxed);
    Ok(out)
}

/// [`attend`]'s launches: the merge, then the paired attention.
fn pair_attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    blocks: &Blocks,
    start: i32,
    total: i32,
    scale: f32,
) -> Result<Array> {
    let [batch, heads, rows, head_dim] = dims4(q)?;
    let [_, kv_heads, capacity, _] = dims4(keys)?;
    let (entries, counts) = merge_pairs(blocks, start, total, capacity, None)?;
    let pair_rows = (rows + 1) / 2;
    let gqa = heads / kv_heads;
    let head_tiles = (gqa + 7) / 8;
    let params = Array::from_slice(&[start, total], &[2]);
    let outputs = [MetalKernelOutput {
        shape: vec![batch, heads, rows, head_dim],
        dtype: q.dtype(),
    }];
    let scale_log2 = narrow(f64::from(scale) * std::f64::consts::LOG2_E);
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(q.dtype())),
            ("OUT_T".to_owned(), TemplateArg::Dtype(q.dtype())),
            ("GQA".to_owned(), TemplateArg::Int(gqa)),
            (
                "SCALE_LOG2_BITS".to_owned(),
                TemplateArg::Int(scale_log2.to_bits().cast_signed()),
            ),
        ],
        ..Default::default()
    };
    let mut out = PAIR_KERNEL.with(|cell| {
        // SAFETY: Python's launch: each threadgroup reads its pair's merged
        // entries (up to its count), the tokens they name below `total` and
        // the pair's query rows, and writes those rows of the output.
        unsafe {
            launch(
                cell,
                pair_spec,
                &[q, keys, values, &entries, &counts, &params],
                &outputs,
                (128, pair_rows * kv_heads * head_tiles, batch),
                (128, 1, 1),
                options,
            )
        }
    })?;
    out.pop()
        .ok_or_else(|| Error::Config("attention kernel output".into()))
}

/// The merge kernel over `blocks` for rows at `start..` of a context of
/// `total` tokens in a cache of `capacity` keys: per row pair, the union of
/// its two rows' blocks `[1, pairs, 1024]` (uint32 entries
/// `block << 8 | rows_mask`, ascending, written up to the pair's count) and
/// the counts `[1, pairs]`. `fill` initializes the entries past each count
/// (tests); Python leaves them unwritten.
pub(crate) fn merge_pairs(
    blocks: &Blocks,
    start: i32,
    total: i32,
    capacity: i32,
    fill: Option<f32>,
) -> Result<(Array, Array)> {
    let rows = blocks.ids.shape()[0];
    let k = blocks.ids.shape()[1];
    let pairs = (rows + 1) / 2;
    let max_entries = (k * 2).min((capacity + 3) / 4).max(1);
    let params = Array::from_slice(&[start, total, capacity, max_entries], &[4]);
    let ids = blocks.ids.reshape(&[1, rows, k])?;
    let valid = blocks.valid.reshape(&[1, rows, k])?;
    let outputs = [
        MetalKernelOutput {
            shape: vec![1, pairs, max_entries],
            dtype: Dtype::Uint32,
        },
        MetalKernelOutput {
            shape: vec![1, pairs],
            dtype: Dtype::Int32,
        },
    ];
    let options = MetalKernelApplyOptions {
        init_value: fill,
        ..Default::default()
    };
    let mut out = MERGE_KERNEL.with(|cell| {
        // SAFETY: Python's launch: each threadgroup reads its two rows' ids
        // and validity and writes its pair's count and entries up to it; the
        // attention kernel reads no entry past a count.
        unsafe {
            launch(
                cell,
                merge_spec,
                &[&ids, &valid, &params],
                &outputs,
                (pairs * 128, 1, 1),
                (128, 1, 1),
                options,
            )
        }
    })?;
    let counts = out
        .pop()
        .ok_or_else(|| Error::Config("merge output".into()))?;
    let entries = out
        .pop()
        .ok_or_else(|| Error::Config("merge output".into()))?;
    Ok((entries, counts))
}

fn dims4(x: &Array) -> Result<[i32; 4]> {
    <[i32; 4]>::try_from(x.shape())
        .map_err(|_| Error::Config(format!("expected a 4-d array, got {:?}", x.shape())))
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mtplx_mlx::mlx_rs::Array;
    use mtplx_mlx::mlx_rs::fast::{ScaledDotProductAttentionMask, scaled_dot_product_attention};
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::ops::{abs, matmul, max, maximum, mean, sum_axis};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{
        Blocks, Dtype, Error, INDEX_DIM, INDEX_HEADS, RATIO, Result, TOPK, attend, m_generation,
        major_minor, merge_pairs, merge_spec, narrow, pair_spec, ready, reuse_key_tiles,
        score_chunk_rows, score_spec, scores, switch_on, takes_sparse_lane, tensor_units,
        top_blocks, topk_spec,
    };
    use crate::qsa::tests::bf16_normal;

    const HEADS: i32 = 16;
    const KV_HEADS: i32 = 2;
    const HEAD_DIM: i32 = 256;
    const SCALE: f32 = 0.0625;

    /// `rust/tools/parity/qsa-lanes-ref.json`, written by `qsa_lanes_ref.py`
    /// beside it from Python's lane on an M5.
    fn reference() -> Value {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/qsa-lanes-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("qsa-lanes-ref.json parses")
    }

    fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// The reference's digest of an array: its little-endian bytes in
    /// row-major order, floating types widened to float32, booleans as one
    /// byte.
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
            Dtype::Bool => {
                let bytes = flat.as_dtype(Dtype::Uint8)?;
                bytes.eval()?;
                bytes.as_slice::<u8>().to_vec()
            }
            Dtype::Int32 => {
                flat.eval()?;
                flat.as_slice::<i32>()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            }
            Dtype::Uint32 => {
                flat.eval()?;
                flat.as_slice::<u32>()
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            }
            other => return Err(Error::Config(format!("no digest for {other:?}"))),
        };
        Ok(sha256(&bytes))
    }

    fn int(value: &Value, key: &str) -> i32 {
        value[key]
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or_else(|| panic!("{key}"))
    }

    fn capacity(total: i32) -> i32 {
        (total + 255) / 256 * 256
    }

    /// The seeded inputs of a case, as `qsa_lanes_ref.py` draws them.
    struct Inputs {
        q_index: Array,
        pooled: Array,
        q: Array,
        k: Array,
        v: Array,
    }

    fn inputs(rows: i32, total: i32) -> Result<Inputs> {
        let cap = capacity(total);
        Ok(Inputs {
            q_index: bf16_normal(&[1, rows, INDEX_HEADS, INDEX_DIM], 1)?,
            pooled: bf16_normal(&[1, total / RATIO, INDEX_DIM], 2)?,
            q: bf16_normal(&[1, HEADS, rows, HEAD_DIM], 3)?,
            k: bf16_normal(&[1, KV_HEADS, cap, HEAD_DIM], 4)?,
            v: bf16_normal(&[1, KV_HEADS, cap, HEAD_DIM], 5)?,
        })
    }

    #[test]
    fn kernels_are_pythons() {
        let reference = reference();
        let kernels = reference["kernels"].as_object().expect("kernels");
        let mut specs = vec![topk_spec(), merge_spec(), pair_spec()];
        specs.extend([4, 8, 16].map(score_spec));
        assert_eq!(
            kernels.len(),
            specs.len(),
            "the lane builds {} kernels",
            specs.len()
        );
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
            assert_eq!(
                recorded["ensure_row_contiguous"].as_bool(),
                Some(spec.row_contiguous),
                "{} row contiguity",
                spec.name
            );
            assert_eq!(
                recorded["header_sha256"].as_str(),
                Some(sha256(spec.header.as_bytes()).as_str()),
                "{} header",
                spec.name
            );
            assert_eq!(
                recorded["source_sha256"].as_str(),
                Some(sha256(spec.source.as_bytes()).as_str()),
                "{} source",
                spec.name
            );
        }
    }

    #[test]
    fn launch_geometry_is_pythons() {
        for case in reference()["cases"].as_array().expect("cases") {
            assert_eq!(
                reuse_key_tiles(int(case, "rows"), int(case, "blocks")),
                int(case, "key_tiles"),
                "key tiles of {case}"
            );
        }
        // `_f32_bits(scale * _LOG2E)` for head dim 256, as production's
        // recorded launch passes it.
        let bits = narrow(f64::from(SCALE) * std::f64::consts::LOG2_E).to_bits();
        assert_eq!(bits.cast_signed(), 1_035_512_379);
        assert_eq!(score_chunk_rows(4096, 5632), 4096);
        assert_eq!(score_chunk_rows(2048, 40_000), 832);
        assert_eq!(score_chunk_rows(20, 40_000_000), 1);
    }

    #[test]
    fn crossovers_are_productions() {
        // A wide chunk takes the lane once it reaches 4,096 tokens.
        assert!(takes_sparse_lane(2048, 4096));
        assert!(takes_sparse_lane(4096, 4096));
        assert!(!takes_sparse_lane(2048, 4095));
        // A narrower one needs 32,768 tokens of history before its first row.
        assert!(!takes_sparse_lane(2047, 8192));
        assert!(takes_sparse_lane(32, 32_800));
        assert!(!takes_sparse_lane(32, 32_799));
        assert!(!takes_sparse_lane(31, 100_000));
    }

    #[test]
    fn switches_and_probes_parse() {
        assert!(switch_on(None));
        assert!(switch_on(Some("1")));
        assert!(!switch_on(Some(" Off ")));
        assert!(!switch_on(Some("0")));
        assert_eq!(m_generation("Apple M5 Max"), Some(5));
        assert_eq!(m_generation("Apple M10"), Some(10));
        assert_eq!(m_generation("Intel(R) Core(TM)"), None);
        assert_eq!(major_minor("26.2"), Some((26, 2)));
        assert_eq!(major_minor("27.2.1"), Some((27, 2)));
        assert_eq!(major_minor("27"), Some((27, 0)));
    }

    /// Every kernel's output on Python's seeded inputs hashes as Python's.
    #[test]
    fn stages_match_python() -> Result<()> {
        if !tensor_units() {
            eprintln!("skipped: the lane needs a tensor-unit GPU");
            return Ok(());
        }
        assert!(ready(), "the first-use probe failed");
        let reference = reference();
        for case in reference["cases"].as_array().expect("cases") {
            let (start, rows, total) = (
                int(case, "pos_start"),
                int(case, "rows"),
                int(case, "total"),
            );
            let blocks = int(case, "blocks");
            assert_eq!(capacity(total), int(case, "capacity"));
            let label = format!("case ({start}, {rows}, {total})");
            let x = inputs(rows, total)?;
            let check = |group: &str, name: &str, array: &Array| -> Result<()> {
                assert_eq!(
                    Some(digest(array)?.as_str()),
                    case[group][name].as_str(),
                    "{label}: {name}"
                );
                Ok(())
            };
            check("inputs", "q_index", &x.q_index)?;
            check("inputs", "pooled", &x.pooled)?;
            check("inputs", "q", &x.q)?;
            check("inputs", "k", &x.k)?;
            check("inputs", "v", &x.v)?;

            let block_scores = scores(&x.q_index, &x.pooled)?;
            check("outputs", "scores", &block_scores)?;
            let (ids, valid, adjusted) = top_blocks(&block_scores, start, total, blocks)?;
            check("outputs", "block_ids", &ids)?;
            check("outputs", "block_valid", &valid)?;
            check("outputs", "adjusted_scores", &adjusted)?;
            let selection = Blocks { ids, valid };
            let (entries, counts) =
                merge_pairs(&selection, start, total, capacity(total), Some(0.0))?;
            check("outputs", "u_entries", &entries)?;
            check("outputs", "u_counts", &counts)?;
            let out = attend(&x.q, &x.k, &x.v, &selection, start, total, SCALE)?;
            check("outputs", "attention", &out)?;
        }
        Ok(())
    }

    /// Host copies of a selection: per row, its valid block ids.
    fn host_selection(selection: &Blocks) -> Result<Vec<Vec<i32>>> {
        let ids = selection.ids.as_dtype(Dtype::Int32)?;
        let valid = selection.valid.as_dtype(Dtype::Int32)?;
        ids.eval()?;
        valid.eval()?;
        let k = usize::try_from(TOPK).expect("k");
        Ok(ids
            .as_slice::<i32>()
            .chunks(k)
            .zip(valid.as_slice::<i32>().chunks(k))
            .map(|(ids, valid)| {
                ids.iter()
                    .zip(valid)
                    .filter(|&(_, &ok)| ok != 0)
                    .map(|(&id, _)| id)
                    .collect()
            })
            .collect())
    }

    /// The selector against the oracle's arithmetic: the scores within
    /// Python's own bound of the float32 matmul, and the top-k exact over
    /// them: the 512 best visible blocks by the oracle's tie-broken score,
    /// `score - block * 1e-12` in float32 (so among exact zeros the lower
    /// block wins), and where that rounds away, the larger id.
    #[test]
    fn selector_matches_oracle() -> Result<()> {
        if !tensor_units() {
            eprintln!("skipped: the lane needs a tensor-unit GPU");
            return Ok(());
        }
        for (start, rows, total) in [(2000, 128, 2128), (4097, 127, 4224), (16768, 128, 16896)] {
            let blocks = total / RATIO;
            let x = inputs(rows, total)?;
            let block_scores = scores(&x.q_index, &x.pooled)?;
            let pooled_t = x
                .pooled
                .as_dtype(Dtype::Float32)?
                .transpose_axes(&[0, 2, 1])?;
            let eager = matmul(
                &x.q_index.as_dtype(Dtype::Float32)?,
                &pooled_t.expand_dims(1)?,
            )?;
            let eager = sum_axis(&maximum(&eager, Array::from_f32(0.0))?, 2, false)?
                .divide(Array::from_f32(narrow(f64::from(INDEX_DIM).sqrt())))?
                .index(0);
            let worst = max(&abs(&block_scores.subtract(&eager)?)?, None)?;
            worst.eval()?;
            assert!(
                worst.item_exact::<f32>() <= 1e-4,
                "scores off by {}",
                worst.item_exact::<f32>()
            );

            let (ids, valid, _) = top_blocks(&block_scores, start, total, blocks)?;
            let chosen = host_selection(&Blocks { ids, valid })?;
            block_scores.eval()?;
            let plane = block_scores.as_slice::<f32>();
            let width = usize::try_from(blocks).expect("blocks");
            for (row, picked) in chosen.iter().enumerate() {
                let position = start + i32::try_from(row).expect("row");
                let visible = usize::try_from((position + 1) / RATIO).expect("visible");
                let adjusted: Vec<f32> = plane[row * width..row * width + visible]
                    .iter()
                    .zip(0_u16..)
                    .map(|(&score, block)| f32::from(block).mul_add(-1e-12, score))
                    .collect();
                let mut order: Vec<usize> = (0..visible).collect();
                order.sort_by(|&a, &b| adjusted[b].total_cmp(&adjusted[a]).then(b.cmp(&a)));
                let mut best: Vec<i32> = order
                    .iter()
                    .take(usize::try_from(TOPK).expect("k"))
                    .map(|&b| i32::try_from(b).expect("block"))
                    .collect();
                best.sort_unstable();
                assert_eq!(picked, &best, "row {row} at {position}");
            }
        }
        Ok(())
    }

    /// The block-sparse attention against the oracle's masked SDPA over the
    /// same selection: class C (float16 probabilities). Measured on M5 at
    /// 0.002 most and 1.1e-4 on average; the bounds leave four times that.
    #[test]
    fn attention_matches_masked_sdpa() -> Result<()> {
        if !tensor_units() {
            eprintln!("skipped: the lane needs a tensor-unit GPU");
            return Ok(());
        }
        for (start, rows, total) in [(2000, 128, 2128), (4097, 127, 4224)] {
            let blocks = total / RATIO;
            let x = inputs(rows, total)?;
            let block_scores = scores(&x.q_index, &x.pooled)?;
            let (ids, valid, _) = top_blocks(&block_scores, start, total, blocks)?;
            let selection = Blocks { ids, valid };
            let chosen = host_selection(&selection)?;
            let width = usize::try_from(total).expect("total");
            let mut mask = vec![false; chosen.len() * width];
            for (row, picked) in chosen.iter().enumerate() {
                let position = start + i32::try_from(row).expect("row");
                let tail = (position + 1) / RATIO * RATIO;
                let line = &mut mask[row * width..(row + 1) * width];
                for &block in picked {
                    for t in block * RATIO..(block + 1) * RATIO {
                        line[usize::try_from(t).expect("t")] = true;
                    }
                }
                for t in tail..=position {
                    line[usize::try_from(t).expect("t")] = true;
                }
            }
            let mask = Array::from_slice(&mask, &[1, 1, rows, total]);
            let dense = scaled_dot_product_attention(
                &x.q,
                x.k.index((.., .., ..total)),
                x.v.index((.., .., ..total)),
                SCALE,
                ScaledDotProductAttentionMask::Array(&mask),
                None,
            )?;
            let sparse = attend(&x.q, &x.k, &x.v, &selection, start, total, SCALE)?;
            let diff = abs(&sparse
                .as_dtype(Dtype::Float32)?
                .subtract(&dense.as_dtype(Dtype::Float32)?)?)?;
            let (worst, average) = (max(&diff, None)?, mean(&diff, None)?);
            worst.eval()?;
            average.eval()?;
            eprintln!(
                "case ({start}, {rows}, {total}): max {} mean {}",
                worst.item_exact::<f32>(),
                average.item_exact::<f32>()
            );
            assert!(
                worst.item_exact::<f32>() <= 8e-3,
                "max {}",
                worst.item_exact::<f32>()
            );
            assert!(
                average.item_exact::<f32>() <= 5e-4,
                "mean {}",
                average.item_exact::<f32>()
            );
        }
        Ok(())
    }
}
