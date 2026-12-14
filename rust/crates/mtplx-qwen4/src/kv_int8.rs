//! S-Mode's symmetric INT8 KV cache for the QSA layers' attention (lossy,
//! off by default).
//!
//! This is `MTPLX_QSA_KV_INT8` of the Python engine: `SymInt8KVBank`
//! (`mtplx/kernels/qsa_kv_int8_cache.py`) and the kernels of
//! `mtplx/kernels/kv_int8_nax_attend.py` as `mtplx/models/qwen4_exp.py`
//! routes a full-attention layer's decode and verify rows through them. Every
//! cached key and value row of a head is kept a second time as int8 codes with
//! one float32 scale (`amax / 127`, codes `clamp(rint(x / scale), -127,
//! 127)`; `[kv_heads, T, D]` and `[kv_heads, T]`), and the rows attend over
//! those codes:
//!
//! - **dense**, while the indexer selects every block (a context of at most
//!   `block_topk` complete blocks): `kv_int8_nax_attend`, the rows' queries
//!   quantized the same way, one launch over the causal context (one split
//!   while it holds at most 128 keys), else split across threadgroups and
//!   combined;
//! - **tokens**, once it selects: `kv_int8_nax_attend_tokens` over each row's
//!   token list (its selected complete blocks' keys and its own open tail,
//!   ragged validity), the queries quantized inside the kernel, split and
//!   combined.
//!
//! Both fuse the output gate (`out * sigmoid(gate)`, `[1, S, heads, D]`) as
//! Python fuses it for a bfloat16 gate. Every kernel is Python's source byte
//! for byte (`kv_int8/`, written by `tools/parity/qsa_kv_int8_ref.py`) launched
//! through [`MetalKernel`] with Python's names, row-contiguity, grids,
//! threadgroups and `params` words, and gives Python's bits on the same inputs
//! (the tests against `tools/parity/qsa-kv-int8-ref.json`). The split counts
//! are Python's (`choose_num_splits`); a Qwen4 token list (512 blocks of 4 and
//! a 4-token tail, 2,052 slots) always splits, so only the split token kernel
//! ships.
//!
//! **Where it serves.** A layer with a QSA indexer, one sequence, 1 to 16 rows
//! of a trunk forward that emits logits ([`Serving`]: decode steps and
//! verifies, never a prefill chunk or the MTP head), bfloat16, heads of 256.
//! The INT8 copy is a [`Mirror`] beside the layer's bfloat16 cache, which the
//! port keeps: the mirror is synced from the bfloat16 rows on first use (one
//! launch over the cached rows), then appended per forward, truncated by
//! [`crate::attention::KvCache::trim`] and rebuilt for a restored cache. A
//! forward the lane cannot serve takes the stock bfloat16 path (Python
//! dequantizes its bank instead; the port never does).
//!
//! **Port differences.** (1) The offsets are host integers, as an eager call
//! passes them; Python's serving bank passes them as arrays, which gives the
//! same bits on the token path but splits a dense call by the capacity. (2) A
//! row's token list is its blocks in ascending order (Python's is the top-k
//! partition's order), so the online softmax adds them in another order. (3)
//! Under [`RowStable`](mtplx_mlx::RowStable) (greedy verify) a verify's token
//! lists are each row's own decode selection, launched together with the
//! split count of a one-row call, and a verify row on the dense path runs as
//! its own one-row call: every verify row equals its one-token decode bit for
//! bit. Python picks the split count by the row count, so its verify rows
//! differ from its decodes. (4) The queries of a token call are always
//! quantized inside the kernel (`MTPLX_KV_I8_INLINE_Q` is not read).
//!
//! **Switches** (read once): `MTPLX_QSA_KV_INT8` (on for `1`, `true`, `yes`
//! or `on`; `auto` turns it on where the GPU has tensor units, Python's S-Mode
//! scope not being ported; unset or anything else is off) and
//! `MTPLX_KV_I8_NONTEMPORAL` (the attend kernels' non-temporal loads; by
//! default on for an INT8 cache of 8,192 rows or more).

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput,
};
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, TryIndexUpdateOp, UpdateMode};
use mtplx_mlx::mlx_rs::ops::{
    arange, concatenate, le, repeat_axis, select, sort_axis, zeros_dtype,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{narrow, tensor_units};

use crate::{Error, Result, rot8};

/// The head width the vendored sources are built for.
pub const HEAD_DIM: i32 = 256;
/// The most rows a forward the lane serves has (Python's `1 <= S <= 16`).
pub const MAX_ROWS: i32 = 16;
/// `MAX_GQA`.
const MAX_GQA: i32 = 16;
/// `MAX_Q_LEN`.
const MAX_Q_LEN: i32 = 64;
/// `MAX_SPLITS`.
const MAX_SPLITS: i32 = 64;
/// `BK_TOK`: keys a split's tile covers.
const BK_TOK: i32 = 32;
/// `ATTEND_THREADS`.
const ATTEND_THREADS: i32 = 256;
/// `TOK_ATTEND_THREADS`.
const TOK_ATTEND_THREADS: i32 = 128;
/// `TOK_BM`: the query rows a token threadgroup stages.
const TOK_BM: i32 = 16;
/// `QUANT_THREADS`.
const QUANT_THREADS: i32 = 128;
/// `DEFAULT_TARGET_TGS`.
const TARGET_TGS: i32 = 128;
/// `NONTEMPORAL_MIN_KV`.
const NONTEMPORAL_MIN_KV: i32 = 8192;
/// `_LOG2E`.
const LOG2E: f64 = std::f64::consts::LOG2_E;
/// Rows a mirror grows by (`SymInt8KVBank`'s `DEFAULT_STEP`).
const STEP: i32 = 256;

/// `_v3_preamble(dtype=bfloat16)` past the common header.
const PREAMBLE: &str = include_str!("kv_int8/preamble_bf16.h.metal");
/// `_STRIDED_AND_NT_HDR`.
const STRIDED: &str = include_str!("kv_int8/strided.h.metal");
/// `_TOK_ATTEND_HELPERS_HDR`.
const TOK_HELPERS: &str = include_str!("kv_int8/tok_helpers.h.metal");
/// `_quant_header`'s input type line.
const QUANT_INPUT: &str = "\ntypedef bfloat mtplx_q_in_t;\n";
const QUANT_KV: &str = include_str!("kv_int8/quant_kv.metal");
const QUANT_Q: &str = include_str!("kv_int8/quant_q.metal");
const COMBINE: &str = include_str!("kv_int8/combine.metal");
const COMBINE_GATE: &str = include_str!("kv_int8/combine_gate.metal");
const ATTEND_BM32_SPLIT: &str = include_str!("kv_int8/attend_bm32_split.metal");
const ATTEND_BM32_DIRECT: &str = include_str!("kv_int8/attend_bm32_direct.metal");
const ATTEND_BM32_DIRECT_GATE: &str = include_str!("kv_int8/attend_bm32_direct_gate.metal");
const ATTEND_BM64_SPLIT: &str = include_str!("kv_int8/attend_bm64_split.metal");
const ATTEND_BM64_DIRECT: &str = include_str!("kv_int8/attend_bm64_direct.metal");
const ATTEND_BM64_DIRECT_GATE: &str = include_str!("kv_int8/attend_bm64_direct_gate.metal");
const TOK_SPLIT: &str = include_str!("kv_int8/tok_split.metal");

const ON: [&str; 4] = ["1", "on", "true", "yes"];
const OFF: [&str; 5] = ["0", "off", "false", "no", "disabled"];

static DENSE: AtomicU64 = AtomicU64::new(0);
static TOKENS: AtomicU64 = AtomicU64::new(0);
static QUANTIZED: AtomicU64 = AtomicU64::new(0);
static DECLINES: AtomicU64 = AtomicU64::new(0);

/// What the lane has done in this process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Forwards a layer attended through the dense kernels.
    pub dense: u64,
    /// Forwards a layer attended through the token kernel.
    pub tokens: u64,
    /// Key and value rows (per head pair) quantized into mirrors (a rebuilt
    /// mirror counts again).
    pub quantized_tokens: u64,
    /// Forwards the lane was on for but did not serve (rows, geometry, or
    /// kernels it lacks), which kept the stock attention.
    pub declines: u64,
}

/// The lane's counts so far.
#[must_use]
pub fn counts() -> Counts {
    Counts {
        dense: DENSE.load(Ordering::Relaxed),
        tokens: TOKENS.load(Ordering::Relaxed),
        quantized_tokens: QUANTIZED.load(Ordering::Relaxed),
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
    /// `MTPLX_KV_I8_NONTEMPORAL`: the attend kernels' non-temporal KV loads
    /// forced on or off; `None` turns them on for an INT8 cache of 8,192 rows
    /// or more (`nontemporal_kv_enabled`).
    pub nontemporal: Option<bool>,
}

impl Settings {
    /// Whether an attend over a cache of `capacity` rows loads its keys and
    /// values non-temporally.
    #[must_use]
    pub fn nontemporal_for(self, capacity: i32) -> bool {
        self.nontemporal.unwrap_or(capacity >= NONTEMPORAL_MIN_KV)
    }
}

/// The lane's settings from the environment, read once: `None` when it is
/// off.
pub fn settings() -> Option<Settings> {
    static SETTINGS: OnceLock<Option<Settings>> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        settings_of(
            var("MTPLX_QSA_KV_INT8").as_deref(),
            var("MTPLX_KV_I8_NONTEMPORAL").as_deref(),
            tensor_units(),
        )
    })
}

/// [`settings`] for these switch values: `kv_int8_env_mode` (with `auto` on
/// where the GPU has tensor units) and `nontemporal_kv_enabled`.
fn settings_of(
    on: Option<&str>,
    nontemporal: Option<&str>,
    tensor_units: bool,
) -> Option<Settings> {
    let word = |value: Option<&str>| value.map(|v| v.trim().to_lowercase()).unwrap_or_default();
    let on = word(on);
    if !(ON.contains(&on.as_str()) || (on == "auto" && tensor_units)) {
        return None;
    }
    let nontemporal = word(nontemporal);
    let nontemporal = if OFF.contains(&nontemporal.as_str()) {
        Some(false)
    } else if ON.contains(&nontemporal.as_str()) {
        Some(true)
    } else {
        None
    };
    Some(Settings { nontemporal })
}

thread_local! {
    static SERVING: Cell<bool> = const { Cell::new(false) };
}

/// While a guard made with `true` is alive on this thread, the forwards built
/// are ones the lane may serve: [`crate::Model`]'s trunk forwards that emit
/// logits (decode steps, verifies, a prompt's last token). Prefill chunks
/// and the MTP head's forwards run outside it. Only graph building reads it.
#[derive(Debug)]
#[must_use = "the scope ends when the guard drops"]
pub struct Serving {
    previous: bool,
}

impl Serving {
    /// Mark the forwards built until the guard drops as servable (`on`) or
    /// not.
    pub fn enter(on: bool) -> Self {
        Self {
            previous: SERVING.replace(on),
        }
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        SERVING.set(self.previous);
    }
}

/// Whether the forward being built is one the lane may serve.
#[must_use]
pub fn serving() -> bool {
    SERVING.get()
}

/// `hq / hkv`, the query heads per key head, when the kernels serve it.
fn gqa_of(hq: i32, hkv: i32) -> Result<i32> {
    if hkv < 1 || hq < 1 || hq % hkv != 0 || hq / hkv > MAX_GQA {
        return Err(Error::Unsupported(format!(
            "INT8 attention of {hq} query heads over {hkv} key heads"
        )));
    }
    Ok(hq / hkv)
}

/// Whether the kernels serve a layer of these heads.
#[must_use]
pub fn serves(heads: i32, kv_heads: i32, head_dim: i32) -> bool {
    head_dim == HEAD_DIM && gqa_of(heads, kv_heads).is_ok()
}

/// Whether token lists `width` slots wide split for a call of `rows` rows and
/// for a one-row call (the only token kernel the port ships is the split
/// one).
#[must_use]
pub fn tokens_split(heads: i32, kv_heads: i32, rows: i32, width: i32) -> bool {
    let splits =
        |rows: i32| token_geometry(heads, kv_heads, rows, width, None).map_or(0, |g| g.num_splits);
    splits(rows) > 1 && splits(1) > 1
}

/// `choose_num_splits`: the split count for `kv_len` keys over `hkv` key
/// heads and `row_tiles` row tiles (each at least one), in `1..=64`, targeting
/// 128 threadgroups, each split a whole number of 32-key tiles.
#[must_use]
pub fn choose_num_splits(kv_len: i32, hkv: i32, row_tiles: i32) -> i32 {
    let (hkv, row_tiles) = (hkv.max(1), row_tiles.max(1));
    if kv_len <= 4 * BK_TOK {
        return 1;
    }
    let base = hkv * row_tiles;
    if base >= TARGET_TGS {
        return 1;
    }
    let tiles = (kv_len + BK_TOK - 1) / BK_TOK;
    let min_tiles_per_split = if row_tiles == 1 { 2 } else { 4 };
    let max_by_len = (tiles / min_tiles_per_split).max(1);
    let desired = (TARGET_TGS + base - 1) / base;
    let raw = MAX_SPLITS.min(max_by_len).min(desired).max(1);
    let per_split = (tiles + raw - 1) / raw;
    ((tiles + per_split - 1) / per_split).clamp(1, MAX_SPLITS)
}

/// `_chunk_tokens_for_splits`: keys per split, whole tiles.
fn chunk_tokens(total: i32, splits: i32) -> i32 {
    if total <= 0 {
        return BK_TOK;
    }
    let tiles = (total - 1) / BK_TOK + 1;
    ((tiles + splits - 1) / splits) * BK_TOK
}

/// `dispatch_geometry` of a dense call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseGeometry {
    /// Query rows.
    pub q_len: i32,
    /// Query heads per key head.
    pub gqa: i32,
    /// Keys attended.
    pub eff_tokens: i32,
    /// `q_len * gqa`: the fused rows of a key head.
    pub fused_m: i32,
    /// The fused rows padded to whole row tiles.
    pub padded_m: i32,
    /// Fused rows a tile holds (32 or 64).
    pub bm: i32,
    /// Row tiles.
    pub row_tiles: i32,
    /// Splits.
    pub num_splits: i32,
    /// Keys a split covers.
    pub chunk_tokens: i32,
}

/// `dispatch_geometry(hq, hkv, q_len, head_dim=256, kv_len)`.
///
/// # Errors
///
/// Fails for heads the kernels do not serve, or `q_len` or `kv_len` out of
/// range.
pub fn dense_geometry(hq: i32, hkv: i32, q_len: i32, kv_len: i32) -> Result<DenseGeometry> {
    let gqa = gqa_of(hq, hkv)?;
    if !(1..=MAX_Q_LEN).contains(&q_len) || kv_len < 0 {
        return Err(Error::Unsupported(format!(
            "INT8 attention of {q_len} rows over {kv_len} keys"
        )));
    }
    let fused_m = q_len * gqa;
    let bm = if fused_m <= 32 { 32 } else { 64 };
    let row_tiles = (fused_m + bm - 1) / bm;
    let num_splits = choose_num_splits(kv_len, hkv, row_tiles);
    Ok(DenseGeometry {
        q_len,
        gqa,
        eff_tokens: kv_len,
        fused_m,
        padded_m: row_tiles * bm,
        bm,
        row_tiles,
        num_splits,
        chunk_tokens: chunk_tokens(kv_len, num_splits),
    })
}

/// `tok_dispatch_geometry` of a token call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenGeometry {
    /// Query rows.
    pub q_len: i32,
    /// Query heads per key head.
    pub gqa: i32,
    /// Token slots per row.
    pub k_sel: i32,
    /// `q_len * gqa`.
    pub fused_m: i32,
    /// `(q_len - 1) * gqa + 16`.
    pub padded_m: i32,
    /// Splits.
    pub num_splits: i32,
    /// Slots a split covers.
    pub chunk_tokens: i32,
}

/// `tok_dispatch_geometry(hq, hkv, q_len, head_dim=256, k_sel, num_splits)`:
/// `num_splits` forces the split count.
///
/// # Errors
///
/// Fails for heads the kernels do not serve, or a count out of range.
pub fn token_geometry(
    hq: i32,
    hkv: i32,
    q_len: i32,
    k_sel: i32,
    num_splits: Option<i32>,
) -> Result<TokenGeometry> {
    let gqa = gqa_of(hq, hkv)?;
    if !(1..=MAX_Q_LEN).contains(&q_len)
        || k_sel < 0
        || num_splits.is_some_and(|n| !(1..=MAX_SPLITS).contains(&n))
    {
        return Err(Error::Unsupported(format!(
            "INT8 token attention of {q_len} rows over {k_sel} slots in {num_splits:?} splits"
        )));
    }
    let num_splits = num_splits.unwrap_or_else(|| choose_num_splits(k_sel, hkv, q_len));
    Ok(TokenGeometry {
        q_len,
        gqa,
        k_sel,
        fused_m: q_len * gqa,
        padded_m: (q_len - 1) * gqa + TOK_BM,
        num_splits,
        chunk_tokens: chunk_tokens(k_sel, num_splits),
    })
}

/// A launch's grid or threadgroup size, `(x, y, z)`.
pub type Dims = (i32, i32, i32);

/// A kernel the lane builds, by the factory and arguments Python builds it
/// with (bfloat16, heads of 256).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kernel {
    /// `_quant_kv_kernel`.
    QuantKv,
    /// `_quant_q_kernel`.
    QuantQ,
    /// `_combine_kernel(use_gate)`.
    Combine { gate: bool },
    /// `_attend_kernel(bm, use_sparse=False, use_tree=False, split_out,
    /// nontemporal_kv, use_gate)`; `gate` only without `split`.
    Attend {
        bm: i32,
        split: bool,
        gate: bool,
        nontemporal: bool,
    },
    /// `_tok_attend_kernel(split_out=True, nontemporal_kv, inline_q=True,
    /// strided_sel=True)`.
    Tokens { nontemporal: bool },
}

/// A kernel's name, inputs, outputs, header, source and row-contiguity, as
/// Python's factory makes them.
pub(crate) struct Spec {
    pub name: String,
    pub inputs: Vec<&'static str>,
    pub outputs: Vec<&'static str>,
    pub header: String,
    pub source: &'static str,
    pub row_contiguous: bool,
}

const PARTS: [&str; 3] = ["part_o", "part_m", "part_l"];
const LEAVES: [&str; 4] = ["k_i8", "k_sc", "v_i8", "v_sc"];

/// `_attend_header` (`_tok_attend_header` adds the token helpers).
fn attend_header(mpp: bool, nontemporal: bool) -> String {
    format!(
        "{}{PREAMBLE}\n#define MTPLX_KV_I8_NT {}\n{STRIDED}",
        rot8::v3_common_header(mpp),
        u8::from(nontemporal)
    )
}

/// `kernel` as Python's factory builds it, the attend kernels with the
/// tensor-unit header when `mpp` (`nax_mpp_enabled`).
pub(crate) fn spec(kernel: Kernel, mpp: bool) -> Spec {
    let simd_free = rot8::v3_common_header(false);
    let path = if mpp { "mpp" } else { "simd" };
    let nt = |on: bool| if on { "_nt" } else { "" };
    match kernel {
        Kernel::QuantKv => Spec {
            name: "mtplx_quant_kv_sym_i8_bf16_d256_st".to_owned(),
            inputs: vec!["k_in", "v_in", "params"],
            outputs: LEAVES.to_vec(),
            header: format!("{simd_free}{PREAMBLE}{QUANT_INPUT}{STRIDED}"),
            source: QUANT_KV,
            row_contiguous: false,
        },
        Kernel::QuantQ => Spec {
            name: "mtplx_quant_q_sym_i8_bf16_d256".to_owned(),
            inputs: vec!["q_in", "params"],
            outputs: vec!["q_i8", "q_sc"],
            header: format!("{simd_free}{PREAMBLE}{QUANT_INPUT}"),
            source: QUANT_Q,
            row_contiguous: true,
        },
        Kernel::Combine { gate } => Spec {
            name: format!(
                "mtplx_kv_i8_nax_combine_bf16_d256{}",
                if gate { "_gt" } else { "" }
            ),
            inputs: if gate {
                vec!["part_o", "part_m", "part_l", "params", "gate"]
            } else {
                vec!["part_o", "part_m", "part_l", "params"]
            },
            outputs: vec!["out"],
            header: format!("{simd_free}{PREAMBLE}{}", if gate { STRIDED } else { "" }),
            source: if gate { COMBINE_GATE } else { COMBINE },
            row_contiguous: !gate,
        },
        Kernel::Attend {
            bm,
            split,
            gate,
            nontemporal,
        } => {
            let gate = gate && !split;
            let mut inputs = vec!["q_i8", "q_sc", "k_i8", "k_sc", "v_i8", "v_sc", "params"];
            if gate {
                inputs.push("gate");
            }
            let source = match (bm <= 32, split, gate) {
                (true, true, _) => ATTEND_BM32_SPLIT,
                (true, false, false) => ATTEND_BM32_DIRECT,
                (true, false, true) => ATTEND_BM32_DIRECT_GATE,
                (false, true, _) => ATTEND_BM64_SPLIT,
                (false, false, false) => ATTEND_BM64_DIRECT,
                (false, false, true) => ATTEND_BM64_DIRECT_GATE,
            };
            Spec {
                name: format!(
                    "mtplx_kv_i8_nax_attend_bf16_d256_bm{}_dn_ca_{}_{path}{}{}",
                    if bm <= 32 { 32 } else { 64 },
                    if split { "sk" } else { "dr" },
                    nt(nontemporal),
                    if gate { "_gt" } else { "" }
                ),
                inputs,
                outputs: if split { PARTS.to_vec() } else { vec!["out"] },
                header: attend_header(mpp, nontemporal),
                source,
                row_contiguous: !gate,
            }
        }
        Kernel::Tokens { nontemporal } => Spec {
            name: format!(
                "mtplx_kv_i8_nax_tok_attend_bf16_d256_sk_{path}{}_iq_ss",
                nt(nontemporal)
            ),
            inputs: vec![
                "q_in", "k_i8", "k_sc", "v_i8", "v_sc", "params", "tok_idx", "tok_ok",
            ],
            outputs: PARTS.to_vec(),
            header: format!("{}{TOK_HELPERS}", attend_header(mpp, nontemporal)),
            source: TOK_SPLIT,
            row_contiguous: false,
        },
    }
}

type Built = std::result::Result<MetalKernel, String>;

fn build(spec: &Spec) -> Built {
    MetalKernel::new(
        &spec.name,
        &spec.inputs,
        &spec.outputs,
        spec.source,
        MetalKernelOptions {
            header: spec.header.clone(),
            ensure_row_contiguous: spec.row_contiguous,
            atomic_outputs: false,
        },
    )
    .map_err(|e| e.to_string())
}

thread_local! {
    /// The kernel handles are not `Send`; the engine runs every forward on
    /// one owner thread, which builds each once.
    static KERNELS: RefCell<HashMap<Kernel, Built>> = RefCell::new(HashMap::new());
}

fn kernel_error(e: &str) -> Error {
    Error::Config(format!("kv_int8 kernel: {e}"))
}

fn output(shape: &[i32], dtype: Dtype) -> MetalKernelOutput {
    MetalKernelOutput {
        shape: shape.to_vec(),
        dtype,
    }
}

/// `value` as a `params` word.
fn word(value: i32) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::Config(format!("a negative INT8 lane size {value}")))
}

/// `values` as `params` words (`mx.array(values, dtype=mx.uint32)`).
fn words<const N: usize>(values: [i32; N]) -> Result<[u32; N]> {
    let mut out = [0_u32; N];
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = word(value)?;
    }
    Ok(out)
}

fn params(words: &[u32]) -> Result<Array> {
    let len = i32::try_from(words.len()).map_err(|_| Error::Config("params".into()))?;
    Ok(Array::from_slice(words, &[len]))
}

/// `_f32_bits(scale * _LOG2E)`.
fn scale_word(scale: f32) -> u32 {
    narrow(f64::from(scale) * LOG2E).to_bits()
}

/// Launch `kernel` over `inputs` (`words` are its `params`, for the tests'
/// record).
fn launch(
    kernel: Kernel,
    inputs: &[&Array],
    outputs: &[MetalKernelOutput],
    grid: Dims,
    group: Dims,
    words: &[u32],
) -> Result<Vec<Array>> {
    #[cfg(test)]
    tests::record(kernel, grid, group, outputs, words);
    #[cfg(not(test))]
    let _ = words;
    KERNELS.with(|cells| {
        let mut cells = cells.borrow_mut();
        let built = cells
            .entry(kernel)
            .or_insert_with(|| build(&spec(kernel, tensor_units())))
            .as_ref()
            .map_err(|e| kernel_error(e))?;
        // SAFETY: Python's launch of this source for inputs of the shapes
        // the callers check: the grid, threadgroup and output shapes are
        // Python's for those shapes, so every threadgroup reads inside its
        // inputs (key and value rows below the cache's capacity, list slots
        // below the lists' width, through their strides where the kernel is
        // not row-contiguous) and writes only its own outputs. Every output
        // element a later kernel reads is written first: the codes, scales and
        // attention outputs in full, and each split's maximum and sum; a split
        // without keys leaves its partial output rows unwritten, and the
        // combine never reads a split whose sum is zero.
        unsafe {
            built.apply(
                inputs,
                outputs,
                grid,
                group,
                MetalKernelApplyOptions::default(),
            )
        }
        .map_err(Error::from)
    })
}

/// The four arrays of an INT8 cache: codes `[kv_heads, capacity, 256]` int8
/// and scales `[kv_heads, capacity]` float32 of the keys and of the values.
#[derive(Clone)]
pub struct Leaves {
    /// Key codes.
    pub k_i8: Array,
    /// Key scales.
    pub k_sc: Array,
    /// Value codes.
    pub v_i8: Array,
    /// Value scales.
    pub v_sc: Array,
}

impl Leaves {
    /// Rows the arrays hold.
    #[must_use]
    pub fn capacity(&self) -> i32 {
        self.k_i8.shape()[1]
    }

    /// Key heads.
    #[must_use]
    pub fn kv_heads(&self) -> i32 {
        self.k_i8.shape()[0]
    }

    fn arrays(&self) -> [&Array; 4] {
        [&self.k_i8, &self.k_sc, &self.v_i8, &self.v_sc]
    }
}

fn unsupported(what: &str, shape: &[i32], dtype: Dtype) -> Error {
    Error::Unsupported(format!("INT8 {what} of shape {shape:?} and {dtype:?}"))
}

/// `quantize_kv_sym_int8`: keys and values `[1, kv_heads, T, 256]` bfloat16
/// (any strides) quantized in one launch, `T` rows of each head.
///
/// # Errors
///
/// Fails for other shapes or dtypes, or when MLX fails.
pub fn quantize_kv(k: &Array, v: &Array) -> Result<Leaves> {
    let &[1, hkv, tokens, HEAD_DIM] = k.shape() else {
        return Err(unsupported("keys", k.shape(), k.dtype()));
    };
    if v.shape() != k.shape() || k.dtype() != Dtype::Bfloat16 || v.dtype() != k.dtype() {
        return Err(unsupported("values", v.shape(), v.dtype()));
    }
    if tokens == 0 {
        let codes = zeros_dtype(&[hkv, 0, HEAD_DIM], Dtype::Int8)?;
        let scales = zeros_dtype(&[hkv, 0], Dtype::Float32)?;
        return Ok(Leaves {
            k_i8: codes.clone(),
            k_sc: scales.clone(),
            v_i8: codes,
            v_sc: scales,
        });
    }
    let words = words([hkv, tokens])?;
    let outputs = [
        output(&[hkv, tokens, HEAD_DIM], Dtype::Int8),
        output(&[hkv, tokens], Dtype::Float32),
        output(&[hkv, tokens, HEAD_DIM], Dtype::Int8),
        output(&[hkv, tokens], Dtype::Float32),
    ];
    let out = launch(
        Kernel::QuantKv,
        &[k, v, &params(&words)?],
        &outputs,
        (tokens * QUANT_THREADS, hkv, 1),
        (QUANT_THREADS, 1, 1),
        &words,
    )?;
    let [k_i8, k_sc, v_i8, v_sc] =
        <[Array; 4]>::try_from(out).map_err(|_| kernel_error("not four leaves"))?;
    QUANTIZED.fetch_add(u64::try_from(tokens).unwrap_or(0), Ordering::Relaxed);
    Ok(Leaves {
        k_i8,
        k_sc,
        v_i8,
        v_sc,
    })
}

/// The heads and rows of queries `[1, heads, rows, 256]` bfloat16.
fn query_rows(q: &Array) -> Result<(i32, i32)> {
    match *q.shape() {
        [1, heads, rows, HEAD_DIM] if q.dtype() == Dtype::Bfloat16 => Ok((heads, rows)),
        _ => Err(unsupported("queries", q.shape(), q.dtype())),
    }
}

/// `quantize_q_sym_int8(q, hkv, pad_to_multiple, min_padded_m)`: queries
/// `[1, hq, q_len, 256]` as codes `[hkv, padded_m, 256]` and scales `[hkv,
/// padded_m]`, row `r * gqa + g` the query row `r` of head `kv_head * gqa +
/// g`, the padding rows zero.
///
/// # Errors
///
/// Fails for shapes the kernel does not serve, or when MLX fails.
pub fn quantize_q(
    q: &Array,
    hkv: i32,
    pad_to_multiple: i32,
    min_padded_m: i32,
) -> Result<(Array, Array)> {
    let (hq, q_len) = query_rows(q)?;
    let gqa = gqa_of(hq, hkv)?;
    if !(1..=MAX_Q_LEN).contains(&q_len) || pad_to_multiple < 1 || min_padded_m < 0 {
        return Err(unsupported("queries", q.shape(), q.dtype()));
    }
    let fused_m = q_len * gqa;
    let target = fused_m.max(min_padded_m);
    let padded_m = ((target + pad_to_multiple - 1) / pad_to_multiple) * pad_to_multiple;
    let words = words([hkv, gqa, q_len, fused_m, padded_m])?;
    let outputs = [
        output(&[hkv, padded_m, HEAD_DIM], Dtype::Int8),
        output(&[hkv, padded_m], Dtype::Float32),
    ];
    let out = launch(
        Kernel::QuantQ,
        &[q, &params(&words)?],
        &outputs,
        (padded_m * QUANT_THREADS, hkv, 1),
        (QUANT_THREADS, 1, 1),
        &words,
    )?;
    let [codes, scales] = <[Array; 2]>::try_from(out).map_err(|_| kernel_error("not two"))?;
    Ok((codes, scales))
}

/// Checks a gate `[1, rows, heads, 256]` bfloat16.
fn check_gate(gate: &Array, rows: i32, heads: i32) -> Result<()> {
    if gate.shape() == [1, rows, heads, HEAD_DIM] && gate.dtype() == Dtype::Bfloat16 {
        Ok(())
    } else {
        Err(unsupported("gate", gate.shape(), gate.dtype()))
    }
}

/// `kv_int8_nax_combine`: the splits' partial outputs `[hkv, fused_m,
/// splits, 256]`, maxima and sums `[hkv, fused_m, splits]` combined into
/// `[1, heads, q_len, 256]` bfloat16, or with `gate` (`[1, q_len, heads,
/// 256]`, any strides) `[1, q_len, heads, 256]` gated.
fn combine(parts: &[Array], hkv: i32, gqa: i32, q_len: i32, gate: Option<&Array>) -> Result<Array> {
    let [part_o, part_m, part_l] = parts else {
        return Err(kernel_error("not three partials"));
    };
    let splits = part_o.shape()[2];
    let fused_m = q_len * gqa;
    let heads = hkv * gqa;
    let words = words([hkv, gqa, q_len, fused_m, splits])?;
    let params = params(&words)?;
    let grid = (fused_m * HEAD_DIM, hkv, 1);
    let group = (HEAD_DIM, 1, 1);
    let mut out = if let Some(gate) = gate {
        // The gated combine reads the gate strided; its other inputs as the
        // contiguous partials (`mx.contiguous`, no copy for fresh outputs).
        let (o, m, l) = (
            part_o.contiguous()?,
            part_m.contiguous()?,
            part_l.contiguous()?,
        );
        launch(
            Kernel::Combine { gate: true },
            &[&o, &m, &l, &params, gate],
            &[output(&[1, q_len, heads, HEAD_DIM], Dtype::Bfloat16)],
            grid,
            group,
            &words,
        )?
    } else {
        launch(
            Kernel::Combine { gate: false },
            &[part_o, part_m, part_l, &params],
            &[output(&[1, heads, q_len, HEAD_DIM], Dtype::Bfloat16)],
            grid,
            group,
            &words,
        )?
    };
    out.pop().ok_or_else(|| kernel_error("no output"))
}

/// One attention call of the lane: queries `q` (`[1, heads, rows, 256]`
/// bfloat16, any strides) at the positions `start..start + rows` over the
/// first `start + rows` rows of `leaves`, gated by `gate` (`[1, rows, heads,
/// 256]`) when given.
pub struct Call<'a> {
    /// The queries.
    pub q: &'a Array,
    /// The INT8 cache.
    pub leaves: &'a Leaves,
    /// The position of the first row (`pos_start`).
    pub start: i32,
    /// The output gate, fused when given.
    pub gate: Option<&'a Array>,
    /// The logit scale.
    pub scale: f32,
    /// The non-temporal key and value loads.
    pub nontemporal: bool,
}

impl Call<'_> {
    /// The heads and rows of the queries, and the keys visible to the last
    /// row, checked against the cache.
    fn shape(&self) -> Result<(i32, i32, i32)> {
        let (heads, rows) = query_rows(self.q)?;
        let kv_len = self.start + rows;
        if self.start < 0 || kv_len > self.leaves.capacity() {
            return Err(Error::Config(format!(
                "INT8 attention of rows {}..{kv_len} over a cache of {}",
                self.start,
                self.leaves.capacity()
            )));
        }
        if let Some(gate) = self.gate {
            check_gate(gate, rows, heads)?;
        }
        Ok((heads, rows, kv_len))
    }
}

/// `kv_int8_nax_attend(q, *leaves, kv_len=start, kv_len_bias=rows,
/// causal=rows > 1, anchor_pos=start, gate)`: the dense reader, causal over
/// the cache. `[1, heads, rows, 256]`, or gated `[1, rows, heads, 256]`.
///
/// # Errors
///
/// Fails for shapes the kernels do not serve, or when MLX fails.
pub fn attend_dense(call: &Call<'_>) -> Result<Array> {
    let (heads, rows, kv_len) = call.shape()?;
    let leaves = call.leaves;
    let hkv = leaves.kv_heads();
    let g = dense_geometry(heads, hkv, rows, kv_len)?;
    let (q_i8, q_sc) = quantize_q(call.q, hkv, g.bm, 0)?;
    let mut words = words([
        hkv,
        g.gqa,
        rows,
        g.fused_m,
        g.padded_m,
        kv_len,
        leaves.capacity(),
        g.num_splits,
        g.chunk_tokens,
        i32::from(rows > 1),
        call.start,
        0,
        0,
        4,
        0,
        0,
    ])?;
    words[11] = scale_word(call.scale);
    let params = params(&words)?;
    let split = g.num_splits > 1;
    let gate = call.gate.filter(|_| !split);
    let kernel = Kernel::Attend {
        bm: g.bm,
        split,
        gate: gate.is_some(),
        nontemporal: call.nontemporal,
    };
    let grid = (g.row_tiles * ATTEND_THREADS, hkv, g.num_splits);
    let group = (ATTEND_THREADS, 1, 1);
    if !split {
        let mut out = if let Some(gate) = gate {
            // The gated single pass reads the gate strided; every other input
            // row-contiguous (`mx.contiguous`, no copy when already so).
            let held = [
                &q_i8,
                &q_sc,
                &leaves.k_i8,
                &leaves.k_sc,
                &leaves.v_i8,
                &leaves.v_sc,
            ]
            .map(Array::contiguous)
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()?;
            let mut inputs: Vec<&Array> = held.iter().collect();
            inputs.extend([&params, gate]);
            launch(
                kernel,
                &inputs,
                &[output(&[1, rows, heads, HEAD_DIM], Dtype::Bfloat16)],
                grid,
                group,
                &words,
            )?
        } else {
            launch(
                kernel,
                &[
                    &q_i8,
                    &q_sc,
                    &leaves.k_i8,
                    &leaves.k_sc,
                    &leaves.v_i8,
                    &leaves.v_sc,
                    &params,
                ],
                &[output(&[1, heads, rows, HEAD_DIM], Dtype::Bfloat16)],
                grid,
                group,
                &words,
            )?
        };
        return out.pop().ok_or_else(|| kernel_error("no output"));
    }
    let parts = launch(
        kernel,
        &[
            &q_i8,
            &q_sc,
            &leaves.k_i8,
            &leaves.k_sc,
            &leaves.v_i8,
            &leaves.v_sc,
            &params,
        ],
        &partials(hkv, g.fused_m, g.num_splits),
        grid,
        group,
        &words,
    )?;
    combine(&parts, hkv, g.gqa, rows, call.gate)
}

/// The partial outputs of a split launch.
fn partials(hkv: i32, fused_m: i32, splits: i32) -> [MetalKernelOutput; 3] {
    [
        output(&[hkv, fused_m, splits, HEAD_DIM], Dtype::Float32),
        output(&[hkv, fused_m, splits], Dtype::Float32),
        output(&[hkv, fused_m, splits], Dtype::Float32),
    ]
}

/// Each row's token list of a forward (Python's rows-gather lists): `idx`
/// `[rows, width]` int32 and `ok` `[rows, width]` bool; a slot that is not
/// valid holds token 0.
pub struct TokenLists {
    /// Token positions.
    pub idx: Array,
    /// Whether each slot holds a key its row sees.
    pub ok: Array,
}

impl TokenLists {
    /// Slots per row.
    #[must_use]
    pub fn width(&self) -> i32 {
        self.idx.shape()[1]
    }

    /// The lists of `rows`, one row each, stacked.
    fn stacked<'a>(rows: impl Iterator<Item = &'a Self>) -> Result<Self> {
        let (idx, ok): (Vec<&Array>, Vec<&Array>) = rows.map(|l| (&l.idx, &l.ok)).unzip();
        Ok(Self {
            idx: concatenate(&idx, 0)?,
            ok: concatenate(&ok, 0)?,
        })
    }
}

/// `_select_eager`'s rows-gather lists from its top-k: `top` (`[S, k]`, each
/// row's blocks), `valid` (`[S, blocks]`, the blocks complete before each
/// row), the rows' positions `qpos` and visible block counts `nb_q` (`[S,
/// 1]`): each top block's `ratio` tokens (valid where the block is), then the
/// row's open tail `nb_q * ratio ..` (valid up to the row's position). With
/// `ascending`, a row's blocks in ascending order (the valid ones first);
/// else in `top`'s order, as Python's.
///
/// # Errors
///
/// Fails when MLX rejects the shapes.
pub(crate) fn token_lists(
    top: &Array,
    valid: &Array,
    qpos: &Array,
    nb_q: &Array,
    ratio: i32,
    ascending: bool,
) -> Result<TokenLists> {
    let rows = top.shape()[0];
    let ids = top.as_dtype(Dtype::Int32)?;
    let ids = if ascending { sort_axis(&ids, -1)? } else { ids };
    let blocks_ok = valid.take_along_axis(&ids.as_dtype(Dtype::Int64)?, -1)?;
    let offsets = arange::<_, i32>(0, ratio, 1)?;
    let blocks = ids
        .expand_dims(2)?
        .multiply(Array::from_int(ratio))?
        .add(&offsets)?
        .reshape(&[rows, -1])?;
    let blocks_ok = repeat_axis::<bool>(blocks_ok, ratio, 1)?;
    let tail = nb_q.multiply(Array::from_int(ratio))?.add(&offsets)?;
    let tail_ok = le(&tail, qpos)?;
    let idx = concatenate(&[&blocks, &tail], 1)?;
    let ok = concatenate(&[&blocks_ok, &tail_ok], 1)?;
    let idx = select(&ok, &idx, Array::from_int(0))?;
    Ok(TokenLists { idx, ok })
}

/// `kv_int8_nax_attend_tokens(q, *leaves, tok_idx, tok_ok, kv_len=start,
/// kv_len_bias=rows, gate, num_splits)`: each row attends over the keys its
/// list holds; `splits` forces the split count. `[1, heads, rows, 256]`, or
/// gated `[1, rows, heads, 256]`.
///
/// # Errors
///
/// Fails for lists of other than one row per query row, shapes the kernels
/// do not serve (a call of one split needs the single-pass token kernel,
/// which the port does not ship), or when MLX fails.
pub fn attend_tokens(call: &Call<'_>, lists: &TokenLists, splits: Option<i32>) -> Result<Array> {
    let (heads, rows, kv_len) = call.shape()?;
    let leaves = call.leaves;
    let hkv = leaves.kv_heads();
    let k_sel = lists.width();
    if lists.idx.shape() != [rows, k_sel]
        || lists.ok.shape() != [rows, k_sel]
        || lists.idx.dtype() != Dtype::Int32
        || lists.ok.dtype() != Dtype::Bool
        || k_sel == 0
    {
        return Err(unsupported(
            "token lists",
            lists.idx.shape(),
            lists.idx.dtype(),
        ));
    }
    let g = token_geometry(heads, hkv, rows, k_sel, splits)?;
    if g.num_splits < 2 {
        return Err(Error::Unsupported(format!(
            "INT8 token attention of {rows} rows over {k_sel} slots in one split"
        )));
    }
    let mut words = words([
        hkv,
        g.gqa,
        rows,
        g.fused_m,
        g.padded_m,
        kv_len,
        leaves.capacity(),
        g.num_splits,
        g.chunk_tokens,
        0,
        0,
        0,
        k_sel,
        1,
        0,
        0,
    ])?;
    words[11] = scale_word(call.scale);
    let [k_i8, k_sc, v_i8, v_sc] = leaves.arrays().map(Array::contiguous);
    let parts = launch(
        Kernel::Tokens {
            nontemporal: call.nontemporal,
        },
        &[
            call.q,
            &k_i8?,
            &k_sc?,
            &v_i8?,
            &v_sc?,
            &params(&words)?,
            &lists.idx,
            &lists.ok,
        ],
        &partials(hkv, g.fused_m, g.num_splits),
        (rows * TOK_ATTEND_THREADS, hkv, g.num_splits),
        (TOK_ATTEND_THREADS, 1, 1),
        &words,
    )?;
    combine(&parts, hkv, g.gqa, rows, call.gate)
}

/// One attention cache's INT8 copy: `SymInt8KVBank` beside the bfloat16
/// buffers it is synced from.
///
/// Rows land at their positions; `len` rows are valid. A quantized row
/// depends on that row alone, so dropping the rows a trim gives back and
/// quantizing them again gives the bytes a mirror built from scratch has.
#[derive(Default)]
pub struct Mirror {
    leaves: Option<Leaves>,
    len: i32,
}

impl Mirror {
    /// An empty mirror.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            leaves: None,
            len: 0,
        }
    }

    /// Valid rows.
    #[must_use]
    pub const fn len(&self) -> i32 {
        self.len
    }

    /// Whether the mirror holds no row.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Rows the mirror's arrays hold.
    #[must_use]
    pub fn capacity(&self) -> i32 {
        self.leaves.as_ref().map_or(0, Leaves::capacity)
    }

    /// Every array the mirror holds, to evaluate with others.
    pub(crate) fn arrays(&self) -> impl Iterator<Item = &Array> {
        self.leaves.iter().flat_map(Leaves::arrays)
    }

    /// Drop every row from `rows` on (a trim).
    pub fn truncate(&mut self, rows: i32) {
        self.len = self.len.min(rows.max(0));
    }

    /// Bring the mirror to the first `end` rows of `keys` and `values`
    /// (`[1, kv_heads, capacity, 256]`, the cache's bfloat16 buffers):
    /// quantize the rows from its end to `end` in one launch
    /// (`append_kv_sym_int8`), growing its arrays as `SymInt8KVBank` grows
    /// (`max(end, twice the capacity)`, a whole number of 256-row steps),
    /// after dropping any row past `end`.
    ///
    /// # Errors
    ///
    /// Fails for buffers the quantizer does not serve, or when MLX fails.
    pub fn sync(&mut self, keys: &Array, values: &Array, end: i32) -> Result<()> {
        self.truncate(end);
        let start = self.len;
        if end <= start {
            return Ok(());
        }
        let fresh = quantize_kv(
            &keys.index((.., .., start..end, ..)),
            &values.index((.., .., start..end, ..)),
        )?;
        let current = self.capacity();
        let leaves = match self.leaves.take() {
            Some(leaves) if end <= current => leaves,
            old => grown(old.as_ref(), start, end, fresh.kv_heads())?,
        };
        let codes = |buffer: &Array, rows: &Array| -> Result<Array> {
            Ok(buffer.try_index_update((.., start..end, ..), rows, UpdateMode::Replace)?)
        };
        let scales = |buffer: &Array, rows: &Array| -> Result<Array> {
            Ok(buffer.try_index_update((.., start..end), rows, UpdateMode::Replace)?)
        };
        self.leaves = Some(Leaves {
            k_i8: codes(&leaves.k_i8, &fresh.k_i8)?,
            k_sc: scales(&leaves.k_sc, &fresh.k_sc)?,
            v_i8: codes(&leaves.v_i8, &fresh.v_i8)?,
            v_sc: scales(&leaves.v_sc, &fresh.v_sc)?,
        });
        self.len = end;
        Ok(())
    }

    /// The mirror's arrays (rows from [`Mirror::len`] on are not valid).
    ///
    /// # Errors
    ///
    /// Fails for a mirror that was never synced.
    pub fn leaves(&self) -> Result<&Leaves> {
        self.leaves
            .as_ref()
            .ok_or_else(|| Error::Config("an empty INT8 KV mirror".into()))
    }
}

/// Arrays of room for `end` rows, `old`'s first `keep` rows copied in.
fn grown(old: Option<&Leaves>, keep: i32, end: i32, hkv: i32) -> Result<Leaves> {
    let current = old.map_or(0, Leaves::capacity);
    let capacity = (((end + STEP - 1) / STEP) * STEP).max(2 * current);
    let wide = |shape: &[i32], dtype: Dtype, old: Option<&Array>| -> Result<Array> {
        let buffer = zeros_dtype(shape, dtype)?;
        Ok(match old {
            Some(old) if keep > 0 => buffer.try_index_update(
                (.., ..keep),
                &old.index((.., ..keep)),
                UpdateMode::Replace,
            )?,
            _ => buffer,
        })
    };
    let codes = [hkv, capacity, HEAD_DIM];
    let scales = [hkv, capacity];
    Ok(Leaves {
        k_i8: wide(&codes, Dtype::Int8, old.map(|l| &l.k_i8))?,
        k_sc: wide(&scales, Dtype::Float32, old.map(|l| &l.k_sc))?,
        v_i8: wide(&codes, Dtype::Int8, old.map(|l| &l.v_i8))?,
        v_sc: wide(&scales, Dtype::Float32, old.map(|l| &l.v_sc))?,
    })
}

/// What the lane attends with for one forward: the indexer's selection.
pub(crate) enum Plan<'a> {
    /// Every key the causal mask allows.
    Dense,
    /// Each row's token list.
    Tokens(&'a TokenLists),
    /// Under row-stable mode, each row's list as its one-token decode makes
    /// it (`None` where that decode is dense).
    Rows(&'a [Option<TokenLists>]),
}

/// The lane's attention of one forward over a synced `mirror`, gated:
/// `[1, rows, heads, 256]`. With `row_stable` (several rows under
/// [`RowStable`](mtplx_mlx::RowStable)), every row computes as its one-token
/// decode at its position: token lists in one launch with the one-row split
/// count where every row has one, else each row its own one-row call.
///
/// # Errors
///
/// Fails when the mirror lacks the rows, for shapes the kernels do not
/// serve, or when MLX fails.
pub(crate) fn attend(
    q: &Array,
    gate: &Array,
    mirror: &Mirror,
    start: i32,
    plan: &Plan<'_>,
    settings: (f32, Settings, bool),
) -> Result<Array> {
    let (scale, settings, row_stable) = settings;
    let leaves = mirror.leaves()?;
    let (heads, rows) = query_rows(q)?;
    if mirror.len() < start + rows {
        return Err(Error::Config(format!(
            "an INT8 mirror of {} rows for rows up to {}",
            mirror.len(),
            start + rows
        )));
    }
    let call = Call {
        q,
        leaves,
        start,
        gate: Some(gate),
        scale,
        nontemporal: settings.nontemporal_for(leaves.capacity()),
    };
    let counter = if matches!(plan, Plan::Dense) {
        &DENSE
    } else {
        &TOKENS
    };
    counter.fetch_add(1, Ordering::Relaxed);
    let row_stable = row_stable && rows > 1;
    match plan {
        Plan::Dense if !row_stable => attend_dense(&call),
        Plan::Tokens(lists) => attend_tokens(&call, lists, None),
        Plan::Rows(lists) if lists.iter().all(Option::is_some) => {
            let stacked = TokenLists::stacked(lists.iter().flatten())?;
            let one_row = token_geometry(heads, leaves.kv_heads(), 1, stacked.width(), None)?;
            attend_tokens(&call, &stacked, Some(one_row.num_splits))
        }
        Plan::Dense | Plan::Rows(_) => {
            let lists: &[Option<TokenLists>] = match plan {
                Plan::Rows(lists) => lists,
                _ => &[],
            };
            let per_row = (0..rows)
                .map(|row| {
                    let q_row = q.index((.., .., row..row + 1));
                    let gate_row = gate.index((.., row..row + 1));
                    let one = Call {
                        q: &q_row,
                        start: start + row,
                        gate: Some(&gate_row),
                        ..call
                    };
                    match usize::try_from(row).ok().and_then(|r| lists.get(r)) {
                        Some(Some(list)) => attend_tokens(&one, list, None),
                        _ => attend_dense(&one),
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(concatenate(&per_row.iter().collect::<Vec<_>>(), 1)?)
        }
    }
}

/// Whether the kernels build and run here: once per thread, a decode and a
/// two-row verify through the dense kernels (one split and two) and a decode
/// through the token kernel, over a small cache.
pub(crate) fn ready() -> bool {
    thread_local! {
        static READY: OnceCell<bool> = const { OnceCell::new() };
    }
    READY.with(|cell| *cell.get_or_init(|| probe().is_ok()))
}

fn probe() -> Result<()> {
    let kv = zeros_dtype(&[1, 2, STEP, HEAD_DIM], Dtype::Bfloat16)?;
    let leaves = quantize_kv(&kv, &kv)?;
    let queries = |rows: i32| zeros_dtype(&[1, 16, rows, HEAD_DIM], Dtype::Bfloat16);
    let gates = |rows: i32| zeros_dtype(&[1, rows, 16, HEAD_DIM], Dtype::Bfloat16);
    let (q1, g1, q2, g2) = (queries(1)?, gates(1)?, queries(2)?, gates(2)?);
    let call = |q, gate, start| Call {
        q,
        leaves: &leaves,
        start,
        gate: Some(gate),
        scale: 0.0625,
        nontemporal: false,
    };
    attend_dense(&call(&q1, &g1, 99))?.eval()?;
    attend_dense(&call(&q2, &g2, 198))?.eval()?;
    let lists = TokenLists {
        idx: zeros_dtype(&[1, 132], Dtype::Int32)?,
        ok: zeros_dtype(&[1, 132], Dtype::Int32)?.eq(Array::from_int(0))?,
    };
    attend_tokens(&call(&q1, &g1, 199), &lists, None)?.eval()?;
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests;
