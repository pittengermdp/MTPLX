//! The QSA sparse-GQA attention kernel: Python's `Qwen4QSASparseGQAPrimitive`
//! (`native_extensions/qsa_kernels`, reached through
//! `mtplx/kernels/qsa_prefill_direct.py`) as one `fast::MetalKernel` launch.
//!
//! Each query row attends to its own 512 selected four-token blocks plus its
//! open tail (up to three keys), read straight out of the KV cache: no dense
//! `[S, T]` mask and no gathered keys. One threadgroup owns one (query row, KV
//! head) and pads that head's query heads to one 16-row Steel MMA tile; the
//! online softmax is float32. Python runs it on M1–M4 GPUs, which have no
//! tensor units for the MPP flash consumer, past
//! `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT` (32,768 history tokens).
//!
//! It is the direct tier of a [`crate::qsa::Selection::Blocks`]: the indexer
//! hands it the eager selection's blocks ([`crate::qsa_lanes::Blocks`]) for a
//! chunk the flash tier does not serve, and [`attend`] casts their ids to the
//! kernel's `uint32` layout. Off unless `MTPLX_QWEN4_QSA_SPARSE_GQA` is set.
//!
//! The Metal source is the Python extension's, byte for byte
//! (`metal/qsa_sparse_gqa`, Apache-2.0, see its `NOTICE`), over MLX 0.32.2's
//! Steel attention headers ([`mtplx_mlx::metal`]). Only the launch differs:
//! `fast::MetalKernel` writes the kernel's signature itself, so the body takes
//! the original's attribute parameters from the launch and rebuilds its
//! `Qwen4QSASparseGQAParams` block from the inputs' shapes and strides, which
//! MLX passes at evaluation, when the views' layouts are known. Inputs are not
//! copied to row-contiguous layout (the primitive's ABI is strided: a
//! transposed Q and length-sliced KV buffers), so a call reads the cache in
//! place as the primitive does.

use std::cell::OnceCell;
use std::path::PathBuf;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::zeros_dtype;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{RowStable, tensor_units};

use crate::qsa_lanes::Blocks;
use crate::{Error, Result};

/// The extension's `.metal`: Steel includes, the params block, instantiations.
const METAL_SOURCE: &str = include_str!("../metal/qsa_sparse_gqa/qwen4_qsa_sparse_gqa.metal");
/// The extension's kernel header: the reduction ops and the kernel template.
const STEEL_SOURCE: &str =
    include_str!("../metal/qsa_sparse_gqa/kernels/steel_qwen4_qsa_sparse_gqa.h");
/// The path the `.metal` includes the kernel header by.
const STEEL_INCLUDE: &str = "kernels/steel_qwen4_qsa_sparse_gqa.h";

/// KV heads of every packaged specialization.
pub const KV_HEADS: i32 = 2;
/// Head dimension of every packaged specialization.
pub const HEAD_DIM: i32 = 256;
/// Selected blocks per query row.
pub const TOP_K_BLOCKS: i32 = 512;
/// Keys per block.
pub const COMPRESS_RATIO: i32 = 4;
/// The one attention scale the kernel serves, `1 / sqrt(256)`, exact in binary.
pub const SCALE: f32 = 0.0625;
/// The query-head counts with a packaged specialization: 24 (Flash-Next, GQA
/// 12) and 16 (Qwen4-35B-A3B, GQA 8).
const QUERY_HEADS: [i32; 2] = [24, 16];
/// The longest context the Python lane admits.
const MAX_CONTEXT: i32 = 1_048_576;
/// The packaged Steel tile: keys and head dimensions per step.
const KEY_TILE: i32 = 64;
const DIMENSION_TILE: i32 = 64;
/// Query heads padded to one MMA tile, and simdgroups per threadgroup.
const HEAD_PAD: i32 = 16;
const SIMDGROUPS: i32 = 2;

/// The fewest rows a forward the kernel serves has.
///
/// Python's `MTPLX_QSA_PREFILL_MIN_ROWS` default. It keeps decode and verify
/// forwards (nine rows at most in the port: block 8 and its anchor) on the
/// masked path, as Python's prefill phase signal does.
pub const MIN_ROWS: i32 = 32;
/// `_qsa_prefill_direct_min_context`'s default and least history floor.
const DEFAULT_MIN_CONTEXT: i32 = 32_768;
const LEAST_MIN_CONTEXT: i32 = 2_049;

/// Whether an attention of `heads` query heads over `kv_heads` key heads of
/// `head_dim` has a packaged specialization: 16 or 24 query heads over 2 key
/// heads of 256.
#[must_use]
pub fn attention_fits(heads: i32, kv_heads: i32, head_dim: i32) -> bool {
    kv_heads == KV_HEADS && head_dim == HEAD_DIM && QUERY_HEADS.contains(&heads)
}

/// When the kernel serves a forward in place of the indexer's dense mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gate {
    /// `MTPLX_QWEN4_QSA_SPARSE_GQA`: off unless `1`, `true`, `yes` or `on`.
    /// The environment's gate is also off on a GPU with tensor units, where
    /// Python's flash tier serves every chunk first.
    pub on: bool,
    /// The least history (keys before the forward's first row) it serves:
    /// `MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT`, Python's floor for this
    /// consumer, read as Python reads it (32,768 when unset or not an
    /// integer, at least 2,049).
    pub min_context: i32,
}

impl Gate {
    /// The gate the two variables' values make.
    #[must_use]
    pub fn from_vars(switch: Option<&str>, min_context: Option<&str>) -> Self {
        let on = switch.is_some_and(|raw| {
            ["1", "true", "yes", "on"].contains(&raw.trim().to_lowercase().as_str())
        });
        let min_context = min_context
            .and_then(|raw| raw.trim().parse::<i64>().ok())
            .map_or(DEFAULT_MIN_CONTEXT, |floor| {
                i32::try_from(floor.max(i64::from(LEAST_MIN_CONTEXT))).unwrap_or(i32::MAX)
            });
        Self { on, min_context }
    }

    /// The gate the process environment sets on this GPU: off where it has
    /// tensor units.
    #[must_use]
    pub fn from_env() -> Self {
        let var = |name| std::env::var(name).ok();
        let mut gate = Self::from_vars(
            var("MTPLX_QWEN4_QSA_SPARSE_GQA").as_deref(),
            var("MTPLX_QSA_PREFILL_DIRECT_MIN_CONTEXT").as_deref(),
        );
        gate.on &= !tensor_units();
        gate
    }

    /// Whether the gate admits `rows` rows after `history` keys, a context
    /// within the production limit (the one [`unsupported_reason`] enforces,
    /// so an admitted chunk never fails there).
    #[must_use]
    pub const fn admits(self, history: i32, rows: i32) -> bool {
        self.on && rows >= MIN_ROWS && history >= self.min_context && rows <= MAX_CONTEXT - history
    }
}

#[cfg(test)]
thread_local! {
    /// A test's gate in place of the environment's, on its own thread.
    static TEST_GATE: std::cell::Cell<Option<Gate>> = const { std::cell::Cell::new(None) };
}

/// Run `body` with `gate` in place of the environment's on this thread.
#[cfg(test)]
pub(crate) fn with_gate<T>(gate: Gate, body: impl FnOnce() -> T) -> T {
    let before = TEST_GATE.replace(Some(gate));
    let out = body();
    TEST_GATE.set(before);
    out
}

/// Whether the kernel serves a sparse forward of `rows` rows after `history` keys.
///
/// By the environment's [`Gate`] (read once), and never under [`RowStable`]: a
/// verify's rows must compute as its one-token decodes do. The indexer asks
/// only for a chunk past the sparse crossover that the flash tier declined.
#[must_use]
pub fn serves(history: i32, rows: i32) -> bool {
    static GATE: LazyLock<Gate> = LazyLock::new(Gate::from_env);
    if RowStable::active() {
        return false;
    }
    #[cfg(test)]
    if let Some(gate) = TEST_GATE.get() {
        return gate.admits(history, rows);
    }
    GATE.admits(history, rows)
}

/// The body's opening: the original kernel's attribute parameters, and its
/// constant params block rebuilt from the launch. `q_offset` is `kL - qL`
/// and `scale` is [`SCALE`], the contract [`unsupported_reason`] enforces;
/// the output is row-contiguous `[1, q_heads, qL, D]`, as the primitive
/// allocates it.
const BODY_PROLOGUE: &str = "
  const uint simd_lane_id = thread_index_in_simdgroup;
  const uint simd_group_id = simdgroup_index_in_threadgroup;
  const uint3 tid = threadgroup_position_in_grid;
  Qwen4QSASparseGQAParams params_block;
  params_block.B = 1;
  params_block.q_heads = Q_shape[1];
  params_block.kv_heads = K_shape[1];
  params_block.qL = Q_shape[2];
  params_block.kL = K_shape[2];
  params_block.topk = Topk_shape[3];
  params_block.gqa_factor = GQA;
  params_block.q_offset = K_shape[2] - Q_shape[2];
  params_block.scale = 0.0625f;
  for (int i = 0; i < 3; ++i) {
    params_block.Q_strides[i] = Q_strides[i];
    params_block.K_strides[i] = K_strides[i];
    params_block.V_strides[i] = V_strides[i];
    params_block.Topk_strides[i] = Topk_strides[i];
  }
  params_block.O_strides[0] = int64_t(Q_shape[1]) * int64_t(Q_shape[2]) * int64_t(D);
  params_block.O_strides[1] = int64_t(Q_shape[2]) * int64_t(D);
  params_block.O_strides[2] = int64_t(D);
  const thread Qwen4QSASparseGQAParams* params = &params_block;
";

/// The kernel's header (MLX's Steel headers, the params block, the reduction
/// ops) and body (the original kernel's, behind [`BODY_PROLOGUE`]), split out
/// of the vendored source.
fn sources() -> std::result::Result<(String, String), String> {
    let metal_end = METAL_SOURCE
        .find("#define instantiate_qwen4_sparse_gqa")
        .ok_or("the .metal has no instantiation macro")?;
    let template_start = STEEL_SOURCE
        .find("// clang-format off\ntemplate <")
        .ok_or("the kernel header has no kernel template")?;
    let body_marker = "{ // clang-format on\n";
    let body_start = STEEL_SOURCE[template_start..]
        .find(body_marker)
        .map(|at| template_start + at + body_marker.len())
        .ok_or("the kernel template has no body")?;
    let body_end = STEEL_SOURCE
        .rfind('}')
        .filter(|&end| end > body_start)
        .ok_or("the kernel body is not closed")?;
    let header = mtplx_mlx::metal::inline_headers_with(
        &METAL_SOURCE[..metal_end],
        &[(STEEL_INCLUDE, &STEEL_SOURCE[..template_start])],
    )
    .map_err(|e| e.to_string())?;
    let body = format!("{BODY_PROLOGUE}{}", &STEEL_SOURCE[body_start..body_end]);
    Ok((header, body))
}

fn build_kernel() -> std::result::Result<MetalKernel, String> {
    let (header, body) = sources()?;
    MetalKernel::new(
        "qwen4_qsa_sparse_gqa",
        &["Q", "K", "V", "Topk"],
        &["O"],
        &body,
        MetalKernelOptions {
            header,
            // The primitive's ABI: strided Q, K and V read in place.
            ensure_row_contiguous: false,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())
}

thread_local! {
    /// The kernel handle is not `Send`; each thread that runs a forward builds
    /// its own once (MLX caches the compiled library by source).
    static KERNEL: OnceCell<std::result::Result<MetalKernel, String>> = const { OnceCell::new() };
}

/// Why [`attention`] cannot serve this call, or `None`.
///
/// The C++ primitive's `unsupported()` and the Python lane's
/// `qsa_prefill_direct_unsupported_reason`, clause for clause. `q` is `[1, q_heads, S, 256]` at the positions
/// `start..start + S`; `keys` and `values` are the logical cache views
/// `[1, 2, kL, 256]` with `kL == start + S`; `selected` is `[1, 1, S, 512]`
/// `uint32`. As in Python, each array must be unit-stride in its last axis,
/// which the attention's views are by construction (a transposed Q and a
/// length-sliced cache); MLX knows a view's strides only at evaluation.
#[must_use]
pub fn unsupported_reason(
    q: &Array,
    keys: &Array,
    values: &Array,
    selected: &Array,
    start: i32,
    scale: f32,
) -> Option<String> {
    let reason = |text: &str| Some(text.to_owned());
    let (Ok(qs), Ok(ks), Ok(vs), Ok(ss)) = (
        <[i32; 4]>::try_from(q.shape()),
        <[i32; 4]>::try_from(keys.shape()),
        <[i32; 4]>::try_from(values.shape()),
        <[i32; 4]>::try_from(selected.shape()),
    ) else {
        return reason("Q, K, V and the selected blocks must be rank four");
    };
    let [batch, query_heads, rows, head_dim] = qs;
    if batch != 1 || head_dim != HEAD_DIM || !QUERY_HEADS.contains(&query_heads) {
        return reason("Q must have shape [1, 24, S, 256] or [1, 16, S, 256]");
    }
    if rows <= 0 {
        return reason("the kernel needs at least one query row");
    }
    let [key_batch, kv_heads, key_len, key_dim] = ks;
    if (key_batch, kv_heads, key_dim) != (1, KV_HEADS, HEAD_DIM) {
        return reason("K must have shape [1, 2, kL, 256]");
    }
    if vs != ks {
        return reason("V must have the shape of K");
    }
    if !matches!(q.dtype(), Dtype::Float16 | Dtype::Bfloat16) {
        return reason("Q must be float16 or bfloat16");
    }
    if keys.dtype() != q.dtype() || values.dtype() != q.dtype() {
        return reason("Q, K and V dtypes must match");
    }
    if selected.dtype() != Dtype::Uint32 || ss != [1, 1, rows, TOP_K_BLOCKS] {
        return reason("the selected blocks must be uint32 [1, 1, S, 512]");
    }
    if start < 0 || start.checked_add(rows) != Some(key_len) {
        return reason("Q must be the suffix ending at the logical cache length kL");
    }
    if key_len > MAX_CONTEXT {
        return reason("the context exceeds the production limit");
    }
    if key_len / COMPRESS_RATIO <= TOP_K_BLOCKS {
        return reason("the context has not crossed the dense/sparse boundary");
    }
    if scale.to_bits() != SCALE.to_bits() {
        return reason("scale must be 1/sqrt(256)");
    }
    None
}

/// `qsa_prefill_direct`: the attention of `q` over the selected blocks and
/// open tail of each row, `[1, q_heads, S, 256]` in Q's dtype. See
/// [`unsupported_reason`] for the inputs.
///
/// # Errors
///
/// Fails with [`Error::Unsupported`] when [`unsupported_reason`] names a
/// reason, or when the kernel cannot be built. Metal failures surface when the
/// output is evaluated.
pub fn attention(
    q: &Array,
    keys: &Array,
    values: &Array,
    selected: &Array,
    start: i32,
    scale: f32,
) -> Result<Array> {
    if let Some(reason) = unsupported_reason(q, keys, values, selected, start, scale) {
        return Err(Error::Unsupported(format!(
            "QSA sparse-GQA kernel: {reason}"
        )));
    }
    let out = launch(q, keys, values, selected)?;
    count_launch();
    Ok(out)
}

/// [`attention`]'s launch, uncounted, for inputs it admitted.
fn launch(q: &Array, keys: &Array, values: &Array, selected: &Array) -> Result<Array> {
    let query_heads = q.shape()[1];
    let rows = q.shape()[2];
    let outputs = [MetalKernelOutput {
        shape: q.shape().to_vec(),
        dtype: q.dtype(),
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("T".to_owned(), TemplateArg::Dtype(q.dtype())),
            ("BK".to_owned(), TemplateArg::Int(KEY_TILE)),
            ("DC".to_owned(), TemplateArg::Int(DIMENSION_TILE)),
            ("GQA".to_owned(), TemplateArg::Int(query_heads / KV_HEADS)),
            ("H_PAD".to_owned(), TemplateArg::Int(HEAD_PAD)),
            ("D".to_owned(), TemplateArg::Int(HEAD_DIM)),
            ("WM".to_owned(), TemplateArg::Int(SIMDGROUPS)),
            ("IndexT".to_owned(), TemplateArg::Dtype(Dtype::Uint32)),
            ("AccumType".to_owned(), TemplateArg::Dtype(Dtype::Float32)),
        ],
        ..Default::default()
    };
    let inputs = [q, keys, values, selected];
    let mut out = KERNEL.with(|cell| {
        let kernel = cell
            .get_or_init(build_kernel)
            .as_ref()
            .map_err(|e| Error::Config(format!("qwen4_qsa_sparse_gqa: {e}")))?;
        // SAFETY: the shapes are the ones `unsupported_reason` admitted, the
        // contract of the C++ primitive whose source this is: each threadgroup
        // reads Q rows of its own (row, KV head), K/V rows at positions below
        // kL (the kernel drops every candidate at or past `kL` or past the
        // row's own position), and its row of `Topk`, and writes only its
        // GQA output rows of `O`, every element of which some threadgroup
        // writes. The launch is the primitive's: (S, KV heads) threadgroups
        // of (32, WM) threads.
        unsafe {
            kernel.apply(
                &inputs,
                &outputs,
                (rows * 32, KV_HEADS * SIMDGROUPS, 1),
                (32, SIMDGROUPS, 1),
                options,
            )
        }
        .map_err(Error::from)
    })?;
    out.pop()
        .ok_or_else(|| Error::Config("qwen4_qsa_sparse_gqa: no output".into()))
}

/// The direct tier's attention of `q` (`[1, q_heads, S, 256]`, positions
/// `start..start + S`) over `blocks`, the indexer's selection for those rows,
/// and each row's open tail: [`attention`] over the block ids cast to the
/// kernel's layout ([`kernel_blocks`]).
///
/// # Errors
///
/// As [`attention`].
pub(crate) fn attend(
    q: &Array,
    keys: &Array,
    values: &Array,
    blocks: &Blocks,
    start: i32,
    scale: f32,
) -> Result<Array> {
    attention(q, keys, values, &kernel_blocks(blocks)?, start, scale)
}

/// A selection's block ids (`[S, 512]` int32, ascending, a padded slot block
/// 0) as the kernel reads them: `uint32 [1, 1, S, 512]`, the buffer Python's
/// `qsa_prefill_direct_topk_buffer` makes. The kernel reads exactly the first
/// `min(512, (position + 1) / 4)` slots of a row, which hold its valid blocks.
///
/// # Errors
///
/// Fails when MLX rejects the shapes.
pub(crate) fn kernel_blocks(blocks: &Blocks) -> Result<Array> {
    let shape = blocks.ids.shape();
    let (rows, width) = (shape[0], shape[1]);
    Ok(blocks
        .ids
        .as_dtype(Dtype::Uint32)?
        .reshape(&[1, 1, rows, width])?)
}

thread_local! {
    static READY: OnceCell<bool> = const { OnceCell::new() };
}

/// Whether the kernel compiles and runs here. At first use, on the thread
/// that runs the forwards, it runs once on small zero inputs and is evaluated,
/// as Python's `qsa_prefill_direct_ready` probes its extension: a Metal SDK
/// that cannot compile it leaves the direct tier off instead of failing a
/// request. The probe's launch is not counted.
pub(crate) fn ready() -> bool {
    READY.with(|cell| *cell.get_or_init(|| probe().is_ok()))
}

/// One launch of 32 rows ending at 2,052 keys (513 blocks).
fn probe() -> Result<()> {
    let (start, rows, total) = (2020, MIN_ROWS, 2052);
    let q = zeros_dtype(&[1, QUERY_HEADS[1], rows, HEAD_DIM], Dtype::Bfloat16)?;
    let kv = zeros_dtype(&[1, KV_HEADS, total, HEAD_DIM], Dtype::Bfloat16)?;
    let selected = zeros_dtype(&[1, 1, rows, TOP_K_BLOCKS], Dtype::Uint32)?;
    if let Some(reason) = unsupported_reason(&q, &kv, &kv, &selected, start, SCALE) {
        return Err(Error::Unsupported(format!(
            "QSA sparse-GQA probe: {reason}"
        )));
    }
    launch(&q, &kv, &kv, &selected)?.eval()?;
    Ok(())
}

/// Kernel launches in this process so far.
static LAUNCHES: AtomicU64 = AtomicU64::new(0);

/// How many times this process has launched the kernel: the engagement
/// receipt Python's `_qsa_prefill_count("direct_kernel")` keeps.
#[must_use]
pub fn launches() -> u64 {
    LAUNCHES.load(Ordering::Relaxed)
}

/// Count a launch, and when `MTPLX_QSA_PREFILL_ENGAGEMENT_FILE` names a file
/// write the count there as Python writes its receipt (a failed write is
/// ignored, as Python ignores it).
fn count_launch() {
    static RECEIPT: LazyLock<Option<PathBuf>> = LazyLock::new(|| {
        std::env::var("MTPLX_QSA_PREFILL_ENGAGEMENT_FILE")
            .ok()
            .map(|raw| raw.trim().to_owned())
            .filter(|raw| !raw.is_empty())
            .map(PathBuf::from)
    });
    let count = LAUNCHES.fetch_add(1, Ordering::Relaxed) + 1;
    if let Some(path) = RECEIPT.as_ref() {
        std::fs::write(path, format!("{{\"direct_kernel\": {count}}}\n")).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_MIN_CONTEXT, Gate, LEAST_MIN_CONTEXT, MAX_CONTEXT, MIN_ROWS, SCALE, attention,
        attention_fits, kernel_blocks, ready, sources, unsupported_reason,
    };
    use crate::Result;
    use crate::qsa::blocks_of;
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::ops::zeros_dtype;
    use mtplx_mlx::mlx_rs::{Array, Dtype};

    #[test]
    fn the_source_splits_into_header_and_body() -> std::result::Result<(), String> {
        let (header, body) = sources()?;
        assert!(header.contains("struct Qwen4QSASparseGQAParams {"));
        assert!(header.contains("struct Qwen4SparseExpSubOp {"));
        assert!(header.contains("struct BlockMMA {"));
        assert!(!header.contains("qwen4_qsa_sparse_gqa_attention("));
        assert!(!header.contains("instantiate_"));
        assert!(body.contains("constexpr short kFragSize = 8;"));
        assert!(body.trim_end().ends_with('}'));
        assert!(!body.contains("[[kernel"));
        Ok(())
    }

    /// The vendored Metal source is the Python extension's, byte for byte.
    #[test]
    fn the_vendored_source_is_the_python_extensions() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let python = root.join("native_extensions/qsa_kernels");
        if !python.is_dir() {
            eprintln!(
                "skipped: no Python extension source at {}",
                python.display()
            );
            return;
        }
        let read = |path: &str| std::fs::read_to_string(python.join(path)).unwrap_or_default();
        assert_eq!(read("qwen4_qsa_sparse_gqa.metal"), super::METAL_SOURCE);
        assert_eq!(
            read("kernels/steel_qwen4_qsa_sparse_gqa.h"),
            super::STEEL_SOURCE
        );
    }

    /// `$MTPLX_KERNEL_FIXTURES/qsa_sparse_gqa`, by default under the user's
    /// caches: where `rust/tools/kernels/qsa_sparse_gqa_record.py` writes.
    fn fixture_dir() -> Option<std::path::PathBuf> {
        let base = match std::env::var_os("MTPLX_KERNEL_FIXTURES") {
            Some(root) => std::path::PathBuf::from(root),
            None => std::path::Path::new(&std::env::var_os("HOME")?)
                .join("Library/Caches/MTPLX/kernel-fixtures"),
        };
        Some(base.join("qsa_sparse_gqa"))
    }

    /// `MTPLX_KERNEL_FIXTURES_REQUIRED`: off unless `1`, `true`, `yes` or
    /// `on`, as the gate reads its switch. On, the tests that read the
    /// fixtures fail when any case the manifest lists is missing, instead of
    /// skipping it.
    fn fixtures_required(raw: Option<&str>) -> bool {
        raw.is_some_and(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    }

    /// An error naming the `missing` cases, of the manifest's `listed`, when
    /// the fixtures are `required`; nothing otherwise.
    fn check_complete(
        required: bool,
        dir: Option<&std::path::Path>,
        missing: &[String],
        listed: usize,
    ) -> Result<()> {
        if !required || missing.is_empty() {
            return Ok(());
        }
        Err(crate::Error::Config(format!(
            "MTPLX_KERNEL_FIXTURES_REQUIRED is on, but {} of the {listed} recorded cases \
             are missing at {dir:?}: {} (rust/tools/kernels/qsa_sparse_gqa_record.py \
             writes them)",
            missing.len(),
            missing.join(", ")
        )))
    }

    const MANIFEST: &str = include_str!("../../../tools/kernels/qsa_sparse_gqa.json");

    /// One recorded case: its inputs as the attention hands them to the
    /// kernel, the eager partition, and Python's output.
    struct Case {
        name: String,
        q: Array,
        keys: Array,
        values: Array,
        top: Array,
        selected: Array,
        out: Array,
        start: i32,
        total: i32,
        python_ms: Option<f64>,
    }

    /// The row-major little-endian bytes of `array`, as Python's
    /// `memoryview(array)` gives them.
    fn bytes(array: &Array) -> Result<Vec<u8>> {
        use half::{bf16, f16};
        let array = array.contiguous()?;
        array.eval()?;
        let failed = |e| crate::Error::Config(format!("fixture bytes: {e}"));
        Ok(match array.dtype() {
            Dtype::Bfloat16 => array
                .try_as_slice::<bf16>()
                .map_err(failed)?
                .iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect(),
            Dtype::Float16 => array
                .try_as_slice::<f16>()
                .map_err(failed)?
                .iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect(),
            Dtype::Uint32 => array
                .try_as_slice::<u32>()
                .map_err(failed)?
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            Dtype::Int32 => array
                .try_as_slice::<i32>()
                .map_err(failed)?
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect(),
            Dtype::Bool => array
                .try_as_slice::<bool>()
                .map_err(failed)?
                .iter()
                .map(|&x| u8::from(x))
                .collect(),
            other => return Err(crate::Error::Config(format!("fixture dtype {other:?}"))),
        })
    }

    fn sha256(array: &Array) -> Result<String> {
        use sha2::{Digest, Sha256};
        use std::fmt::Write as _;
        let digest = Sha256::digest(bytes(array)?);
        Ok(digest.iter().fold(String::new(), |mut hex, byte| {
            let _ = write!(hex, "{byte:02x}");
            hex
        }))
    }

    /// The recorded cases present on this machine (each checked against the
    /// manifest's hashes), and how many the manifest lists. Under
    /// [`fixtures_required`], an error when any listed case is missing.
    fn cases() -> Result<(Vec<Case>, usize)> {
        let manifest: serde_json::Value =
            serde_json::from_str(MANIFEST).map_err(|e| crate::Error::Config(e.to_string()))?;
        let entries = manifest["cases"]
            .as_object()
            .ok_or_else(|| crate::Error::Config("the manifest lists no cases".into()))?;
        let dir = fixture_dir();
        let missing: Vec<String> = entries
            .keys()
            .filter(|name| {
                !dir.as_ref()
                    .is_some_and(|dir| dir.join(format!("{name}.safetensors")).is_file())
            })
            .cloned()
            .collect();
        let required = fixtures_required(
            std::env::var("MTPLX_KERNEL_FIXTURES_REQUIRED")
                .ok()
                .as_deref(),
        );
        check_complete(required, dir.as_deref(), &missing, entries.len())?;
        let Some(dir) = dir else {
            return Ok((Vec::new(), entries.len()));
        };
        let mut cases = Vec::new();
        for (name, entry) in entries {
            let path = dir.join(format!("{name}.safetensors"));
            if !path.is_file() {
                continue;
            }
            let mut tensors = Array::load_safetensors(&path)
                .map_err(|e| crate::Error::Config(format!("{}: {e}", path.display())))?;
            for (key, want) in entry["sha256"]
                .as_object()
                .ok_or_else(|| crate::Error::Config(format!("{name}: no hashes")))?
            {
                let tensor = tensors
                    .get(key)
                    .ok_or_else(|| crate::Error::Config(format!("{name}: no {key}")))?;
                assert_eq!(
                    Some(sha256(tensor)?.as_str()),
                    want.as_str(),
                    "{name}: {key} is not the recorded tensor"
                );
            }
            let int = |key: &str| {
                entry[key]
                    .as_i64()
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| crate::Error::Config(format!("{name}: no {key}")))
            };
            let (start, total) = (int("start")?, int("total")?);
            let mut take = |key: &str| {
                tensors
                    .remove(key)
                    .ok_or_else(|| crate::Error::Config(format!("{name}: no {key}")))
            };
            let k_buf = take("k_buf")?;
            let v_buf = take("v_buf")?;
            cases.push(Case {
                name: name.clone(),
                q: take("q_bshd")?.transpose_axes(&[0, 2, 1, 3])?,
                keys: k_buf.index((.., .., ..total, ..)),
                values: v_buf.index((.., .., ..total, ..)),
                top: take("top")?,
                selected: take("selected")?,
                out: take("out")?,
                start,
                total,
                python_ms: entry["python_timing"]["median_ms"].as_f64(),
            });
        }
        Ok((cases, entries.len()))
    }

    /// The required switch reads as the gate's does, and fails only an
    /// incomplete fixture set, naming what is missing.
    #[test]
    fn a_required_fixture_set_must_be_complete() {
        for (raw, on) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("off"), false),
            (Some("1"), true),
            (Some(" Yes "), true),
            (Some("ON"), true),
            (Some("true"), true),
        ] {
            assert_eq!(fixtures_required(raw), on, "{raw:?}");
        }
        let dir = std::path::Path::new("/nowhere/qsa_sparse_gqa");
        let missing = ["bf16_s2049_t34817_merged".to_owned()];
        assert!(check_complete(false, Some(dir), &missing, 13).is_ok());
        assert!(check_complete(true, Some(dir), &[], 13).is_ok());
        let error = check_complete(true, Some(dir), &missing, 13)
            .expect_err("a missing case fails a required set")
            .to_string();
        assert!(error.contains("1 of the 13"), "{error}");
        assert!(error.contains("bf16_s2049_t34817_merged"), "{error}");
        assert!(check_complete(true, None, &missing, 13).is_err());
    }

    /// The kernel's output equals Python's primitive's bit for bit on every
    /// recorded case, and the eager blocks equal the recorded buffer.
    #[test]
    fn the_kernel_is_bit_identical_to_pythons_primitive() -> Result<()> {
        use mtplx_mlx::mlx_rs::ops::{arange, lt};
        let (cases, listed) = cases()?;
        if cases.is_empty() {
            eprintln!(
                "skipped: none of the {listed} recorded cases is at {:?} \
                 (rust/tools/kernels/qsa_sparse_gqa_record.py writes them)",
                fixture_dir()
            );
            return Ok(());
        }
        for case in &cases {
            let out = attention(
                &case.q,
                &case.keys,
                &case.values,
                &case.selected,
                case.start,
                SCALE,
            )?;
            let (got, want) = (bytes(&out)?, bytes(&case.out)?);
            assert_eq!(out.shape(), case.out.shape(), "{}: output shape", case.name);
            assert!(
                !got.is_empty() && got.len() == want.len(),
                "{}: output bytes",
                case.name
            );
            let differing = got
                .chunks(2)
                .zip(want.chunks(2))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(differing, 0, "{}: {differing} elements differ", case.name);

            let rows = case.total - case.start;
            let positions = arange::<_, i32>(case.start, case.total, 1)?.expand_dims(-1)?;
            let visible = positions
                .add(Array::from_int(1))?
                .floor_divide(Array::from_int(super::COMPRESS_RATIO))?;
            let blocks =
                arange::<_, i32>(0, case.total / super::COMPRESS_RATIO, 1)?.expand_dims(0)?;
            let valid = lt(&blocks, &visible)?;
            let selected = kernel_blocks(&blocks_of(&case.top, &valid)?)?;
            assert_eq!(selected.shape(), [1, 1, rows, super::TOP_K_BLOCKS]);
            assert_eq!(
                bytes(&selected)?,
                bytes(&case.selected)?,
                "{}: blocks",
                case.name
            );
            eprintln!("{}: bit-identical", case.name);
        }
        eprintln!("{} of {listed} recorded cases checked", cases.len());
        Ok(())
    }

    /// The kernel alone at each recorded case, timed as the recording script
    /// times Python's primitive: three warm-up calls, then 30 calls each
    /// evaluated synchronously. `--ignored --nocapture` prints both.
    #[test]
    #[ignore = "a timing run: cargo test --release -p mtplx-qwen4 qsa_sparse -- --ignored --nocapture"]
    fn kernel_timing_against_pythons_primitive() -> Result<()> {
        let (cases, listed) = cases()?;
        for case in &cases {
            let call = || {
                attention(
                    &case.q,
                    &case.keys,
                    &case.values,
                    &case.selected,
                    case.start,
                    SCALE,
                )
            };
            for _ in 0..3 {
                call()?.eval()?;
            }
            let mut samples = Vec::with_capacity(30);
            for _ in 0..30 {
                let t0 = std::time::Instant::now();
                call()?.eval()?;
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            samples.sort_by(f64::total_cmp);
            let median = f64::midpoint(samples[14], samples[15]);
            eprintln!(
                "{}: rust median {median:.3} ms (p10 {:.3}, p90 {:.3}); python median {}",
                case.name,
                samples[3],
                samples[27],
                case.python_ms
                    .map_or_else(|| "not recorded".to_owned(), |ms| format!("{ms:.3} ms")),
            );
        }
        eprintln!("{} of {listed} recorded cases timed", cases.len());
        Ok(())
    }

    fn zeros(shape: &[i32], dtype: Dtype) -> Result<Array> {
        Ok(zeros_dtype(shape, dtype)?)
    }

    #[test]
    fn unsupported_calls_say_why() -> Result<()> {
        let bf16 = Dtype::Bfloat16;
        let q = zeros(&[1, 16, 8, 256], bf16)?;
        let kv = zeros(&[1, 2, 4104, 256], bf16)?;
        let sel = zeros(&[1, 1, 8, 512], Dtype::Uint32)?;
        assert_eq!(unsupported_reason(&q, &kv, &kv, &sel, 4096, SCALE), None);
        let heads = zeros(&[1, 12, 8, 256], bf16)?;
        assert!(unsupported_reason(&heads, &kv, &kv, &sel, 4096, SCALE).is_some());
        let dim = zeros(&[1, 16, 8, 128], bf16)?;
        assert!(unsupported_reason(&dim, &kv, &kv, &sel, 4096, SCALE).is_some());
        assert!(unsupported_reason(&q, &kv, &kv, &sel, 4095, SCALE).is_some());
        let ids = zeros(&[1, 1, 8, 512], Dtype::Int32)?;
        assert!(unsupported_reason(&q, &kv, &kv, &ids, 4096, SCALE).is_some());
        let dense = zeros(&[1, 2, 2048, 256], bf16)?;
        let q_dense = q.index((.., .., ..8));
        assert!(unsupported_reason(&q_dense, &dense, &dense, &sel, 2040, SCALE).is_some());
        assert!(unsupported_reason(&q, &kv, &kv, &sel, 4096, 0.125).is_some());
        let f32_q = zeros(&[1, 16, 8, 256], Dtype::Float32)?;
        assert!(unsupported_reason(&f32_q, &kv, &kv, &sel, 4096, SCALE).is_some());
        assert!(attention(&heads, &kv, &kv, &sel, 4096, SCALE).is_err());
        Ok(())
    }

    #[test]
    fn the_gate_reads_its_variables_as_python_does() {
        let gate = |switch, floor| Gate::from_vars(switch, floor);
        assert_eq!(
            gate(None, None),
            Gate {
                on: false,
                min_context: DEFAULT_MIN_CONTEXT
            }
        );
        for on in ["1", "true", " ON ", "Yes"] {
            assert!(gate(Some(on), None).on, "{on:?}");
        }
        for off in ["", "0", "off", "enabled", "2"] {
            assert!(!gate(Some(off), None).on, "{off:?}");
        }
        let floor = |raw| gate(None, Some(raw)).min_context;
        assert_eq!(floor(" 4096 "), 4096);
        assert_eq!(floor("100"), LEAST_MIN_CONTEXT);
        assert_eq!(floor("-5"), LEAST_MIN_CONTEXT);
        assert_eq!(floor(""), DEFAULT_MIN_CONTEXT);
        assert_eq!(floor("32k"), DEFAULT_MIN_CONTEXT);
        assert_eq!(floor("99999999999"), i32::MAX);
        let on = Gate {
            on: true,
            min_context: 32_768,
        };
        assert!(on.admits(32_768, MIN_ROWS));
        assert!(!on.admits(32_767, 2048));
        assert!(!on.admits(40_000, MIN_ROWS - 1));
        assert!(!Gate { on: false, ..on }.admits(40_000, 2048));
        assert!(on.admits(MAX_CONTEXT - 2048, 2048));
        assert!(
            !on.admits(MAX_CONTEXT - 2047, 2048),
            "past the production limit"
        );
        assert!(!on.admits(i32::MAX, MIN_ROWS), "an overflowing context");
    }

    /// The packaged specializations: 16 or 24 query heads over 2 key heads of
    /// 256 (Qwen4-35B-A3B's attention is 16 over 2).
    #[test]
    fn the_geometry_is_the_packaged_specializations() {
        assert!(attention_fits(16, 2, 256));
        assert!(attention_fits(24, 2, 256));
        assert!(!attention_fits(12, 2, 256));
        assert!(!attention_fits(16, 4, 256));
        assert!(!attention_fits(16, 2, 128));
    }

    /// The first-use probe compiles and runs the kernel, on a thread of its
    /// own so the probe runs in this test.
    #[test]
    fn the_probe_compiles_and_runs_the_kernel() {
        let probed = std::thread::spawn(|| assert!(ready(), "the probe failed here")).join();
        if let Err(panic) = probed {
            std::panic::resume_unwind(panic);
        }
    }
}
