//! S-Mode's dense prefill W4A8 projections (lossy, off by default).
//!
//! This is `prefill_w4a8_linear` of `mtplx/smode/prefill_w4a8.py` as
//! `_SModeRequestSession.prefill_w4a8_scope` (`mtplx/generation.py`) serves it
//! from a patched `QuantizedLinear`: each row of a prefill forward's input is
//! quantized to symmetric INT8 with one float32 scale (`amax / 127`; a row
//! holding a NaN gets a NaN scale and zero codes), and the projection is an
//! int8 matmul against the pack's own codes recentered to signed int8 (`q -
//! 128` at 8 bits, `q - 8` at 4), the recentering and the affine bias folded
//! back in float32 per group: `s_w * dot(a, q - z) + (b + z * s_w) * sum(a)`,
//! the row's total times its activation scale. An 8-bit pack runs W8A8 with
//! no requantization. Three Metal kernels, launched through [`MetalKernel`]
//! with Python's own source and header:
//!
//! 1. `mtplx_smode_quant_act_int8_{mpp,simd}`: the codes `[rows, k]` and the
//!    scales `[rows]`.
//! 2. `mtplx_smode_w4a8_prefill_{mpp,simd}`: 32x64 output tiles, 32 columns
//!    of `k` a step (the `mpp` build on the tensor units' int8 matmul), split
//!    along the groups of `k` where the tiles alone would not fill the GPU
//!    ([`select_split_k`]): at split-K 1 the projection in the input's dtype,
//!    above it float32 partials `[split, rows, n]`.
//! 3. `mtplx_smode_w4a8_splitk_reduce_{mpp,simd}`: the partials summed and
//!    scaled.
//!
//! Each is bit-identical to Python's on the same inputs (the tests against
//! `tools/parity/prefill-w4a8-ref.json`). Against the stock
//! `quantized_matmul` the lane is class C: the activations keep 8 bits, about
//! 1% rms of the output on normal rows (the tests measure it against a
//! float32 oracle). Nor is it faster on an M5 Max: every served shape, from
//! 100 rows to 2,048, takes about ten times the stock call's time, in Python
//! as in the port (the `w4a8_timing` harness).
//!
//! **Where it serves.** Python patches every trunk layer's dense projections
//! that are 4- or 8-bit affine `QuantizedLinear`s of group 32 or 64. On
//! Qwen4-35B-A3B those are `linear_attn.in_proj_qkv`, `in_proj_z` and
//! `out_proj`, and `self_attn.o_proj` (q, k and v are fused into one
//! projection that is not a `QuantizedLinear`, `in_proj_b` and `in_proj_a`
//! are not in its list, and the `MoE` block has no dense projection), so the
//! port calls [`project`] at those four. A projection takes the lane only
//! inside a [`Scope`] that is on, which the engine enters around a prefill
//! chunk's trunk forward (never the last prompt token's, the MTP head's or the
//! drafter's), for a forward of 16 rows or more and, while Python's
//! dequantize-and-GEMM projection takes a tensor-unit GPU's prefill forwards
//! of 512 rows and up (`_prefill_dq_gemm_applies` in
//! `mtplx/models/qwen4_exp.py`), fewer than 512. Never under [`RowStable`]. A
//! launch that fails keeps the stock projection and is counted, as Python's
//! wrapper does.
//!
//! **Switches** (Python's names, read once):
//! `MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX` (on only for exactly `1`, and only
//! where the GPU has tensor units: Python fences the dense lane off an M5
//! unless it is `1`, which its S-Mode stamp sets; the port has no S-Mode, so
//! unset is off), `MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN` (the shortest
//! whole prompt served; 2,048, the stamp's value, when unset) and
//! `MTPLX_QWEN4_PREFILL_DQ_GEMM` (`0`, `false`, `no` or `off` turns Python's
//! dequantize-and-GEMM lane off, so the lane serves 512 rows and up too).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mtplx_mlx::mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOutput};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{QuantizedLinear, RowStable, gpu_architecture, tensor_units};

use crate::rot8::{self, Built, Dims, Spec};
use crate::{Error, Result};

/// `W4A8_BM`: output rows a GEMM threadgroup covers.
pub const BM: i32 = 32;
/// `W4A8_BN`: output columns a GEMM threadgroup covers.
pub const BN: i32 = 64;
/// The fewest rows Python's wrapper sends to the lane.
pub const MIN_ROWS: i32 = 16;
/// `_PREFILL_DQ_GEMM_MIN_ROWS`: the fewest rows Python's
/// dequantize-and-GEMM projection takes.
pub const DQ_GEMM_MIN_ROWS: i32 = 512;
/// `MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN` as the S-Mode stamp sets it
/// when unset (`smode_env_stamp`).
pub const DEFAULT_MIN_PROMPT_LEN: usize = 2048;
/// Threads of one activation-quantizer threadgroup (`kQuantThreads`).
const QUANT_THREADS: i32 = 256;
/// Threads of one GEMM threadgroup (four simdgroups).
const GEMM_THREADS: i32 = 128;
/// The reduction's threadgroup edge.
const REDUCE_EDGE: i32 = 16;
/// Elements of the outputs a launch binds but does not write.
const UNUSED: i32 = 32;

/// The shader's declarations ahead of its first kernel, comments stripped:
/// the header `extract_v3_metal_kernel` gives after the common one.
const SHADER_HEADER: &str = include_str!("prefill_w4a8/shader.h.metal");
/// `extract_v3_metal_kernel`'s body of each kernel behind its factory's
/// preamble, as Python passes it.
const QUANT_SOURCE: &str = include_str!("prefill_w4a8/quant_act_int8.metal");
const GEMM_SOURCE: &str = include_str!("prefill_w4a8/prefill.metal");
const REDUCE_SOURCE: &str = include_str!("prefill_w4a8/splitk_reduce.metal");

const FALSY: [&str; 4] = ["0", "false", "no", "off"];

static CALLS: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);

/// What the lane has done in this process: Python's `prefill_w4a8_calls`
/// and `prefill_w4a8_errors`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Projections the lane served.
    pub calls: u64,
    /// Projections the lane took but failed to build, which kept the stock
    /// call.
    pub errors: u64,
}

/// The lane's counts so far.
pub fn counts() -> Counts {
    Counts {
        calls: CALLS.load(Ordering::Relaxed),
        errors: ERRORS.load(Ordering::Relaxed),
    }
}

/// How the lane runs when it is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// The shortest prompt, in tokens and whole, whose prefill the lane
    /// serves.
    pub min_prompt_len: usize,
    /// The fewest rows Python's dequantize-and-GEMM projection takes from
    /// the lane ([`DQ_GEMM_MIN_ROWS`]), `None` when its switch turns it off.
    pub dq_gemm_rows: Option<i32>,
    /// Whether the GPU has two dies (an architecture name ending in two
    /// digits and `d`): split-K fills 160 threadgroups, else 80.
    pub dual_die: bool,
}

impl Settings {
    /// Whether the lane serves a forward of `rows` rows.
    #[must_use]
    pub fn serves(self, rows: i32) -> bool {
        rows >= MIN_ROWS && self.dq_gemm_rows.is_none_or(|floor| rows < floor)
    }
}

/// The lane's settings from the environment, read once: `None` when it is
/// off.
pub fn settings() -> Option<Settings> {
    static SETTINGS: OnceLock<Option<Settings>> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        settings_of(
            var("MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX").as_deref(),
            var("MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN").as_deref(),
            var("MTPLX_QWEN4_PREFILL_DQ_GEMM").as_deref(),
            tensor_units(),
            gpu_architecture(),
        )
    })
}

/// [`settings`] for these switch values: `prefill_w4a8_scope`'s fence
/// (`FORCE_NAX` stripped equal to `1`), the session's minimum prompt
/// (`int(...)` of the value; an unreadable one keeps the default) and
/// `_prefill_dq_gemm_applies`, which on a tensor-unit GPU takes every
/// prefill forward of 512 rows and up unless its switch is off.
fn settings_of(
    force_nax: Option<&str>,
    min_prompt_len: Option<&str>,
    dq_gemm: Option<&str>,
    tensor_units: bool,
    architecture: Option<&str>,
) -> Option<Settings> {
    if force_nax.map(str::trim) != Some("1") || !tensor_units {
        return None;
    }
    let min_prompt_len = min_prompt_len
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .and_then(|v| v.parse::<i64>().ok())
        .map_or(DEFAULT_MIN_PROMPT_LEN, |v| {
            usize::try_from(v.max(0)).unwrap_or(usize::MAX)
        });
    let dq_off = dq_gemm.is_some_and(|v| FALSY.contains(&v.trim().to_lowercase().as_str()));
    Some(Settings {
        min_prompt_len,
        dq_gemm_rows: (!dq_off).then_some(DQ_GEMM_MIN_ROWS),
        dual_die: architecture.is_some_and(dual_die),
    })
}

/// `dual_die_gpu`: the architecture name, lowercased, ends in two digits and
/// `d` (`\d{2}d$`).
fn dual_die(architecture: &str) -> bool {
    matches!(
        architecture.to_lowercase().as_bytes(),
        [.., a, b, b'd'] if a.is_ascii_digit() && b.is_ascii_digit()
    )
}

thread_local! {
    /// The lane's settings while a [`Scope`] that is on is open on this
    /// thread.
    static ACTIVE: Cell<Option<Settings>> = const { Cell::new(None) };
}

/// The lane on for the projections this thread builds until the guard drops
/// (`prefill_w4a8_scope`): entered around a prefill chunk's trunk forward.
#[must_use = "the lane is on only while the guard lives"]
pub struct Scope {
    previous: Option<Settings>,
}

impl Scope {
    /// Serve the projections of a prefill chunk of a request whose whole
    /// prompt is `prompt_len` tokens: on when the lane is on ([`settings`])
    /// and the prompt is at least its minimum, else a guard that changes
    /// nothing.
    pub fn enter(prompt_len: usize) -> Self {
        Self::enter_with(settings(), prompt_len)
    }

    /// [`Scope::enter`] with these settings.
    pub(crate) fn enter_with(settings: Option<Settings>, prompt_len: usize) -> Self {
        let on = settings.filter(|s| prompt_len >= s.min_prompt_len);
        Self {
            previous: ACTIVE.replace(on),
        }
    }

    /// The settings the lane serves with on this thread now, `None` outside
    /// a scope that is on.
    #[must_use]
    pub fn active() -> Option<Settings> {
        ACTIVE.get()
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.set(self.previous);
    }
}

/// `linear(x)` for a projection Python's scope patches: the lane's
/// projection inside a [`Scope`] that is on, for a forward it serves (16
/// rows or more of the projection's input width, below the
/// dequantize-and-GEMM floor, not under [`RowStable`]), else
/// [`QuantizedLinear::forward`]. A lane that fails to build falls back to
/// the stock call and counts an error.
///
/// # Errors
///
/// Fails when the stock call fails.
pub fn project(linear: &QuantizedLinear, x: &Array) -> Result<Array> {
    if let Some(settings) = ACTIVE.get()
        && !RowStable::active()
        && let Some(rows) = served_rows(linear, x, settings)
    {
        let (n, k) = (linear.out_features(), x.shape()[x.ndim() - 1]);
        let split = select_split_k(rows, n, k, linear.group_size, settings.dual_die);
        let served = x
            .reshape(&[rows, k])
            .map_err(Error::from)
            .and_then(|flat| linear_w4a8(&flat, linear, split))
            .and_then(|y| {
                let mut shape = x.shape()[..x.ndim() - 1].to_vec();
                shape.push(n);
                Ok(y.reshape(&shape)?)
            });
        match served {
            Ok(y) => {
                CALLS.fetch_add(1, Ordering::Relaxed);
                return Ok(y);
            }
            Err(_) => {
                ERRORS.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    Ok(linear.forward(x)?)
}

/// The rows of `x` when the patched call sends it to the lane: a 4- or
/// 8-bit pack of group 32 or 64 whose input width (a multiple of the group)
/// is `x`'s last axis, and a row count `settings` serves.
fn served_rows(linear: &QuantizedLinear, x: &Array, settings: Settings) -> Option<i32> {
    if ![4, 8].contains(&linear.bits) || ![32, 64].contains(&linear.group_size) {
        return None;
    }
    let width = linear.weight.shape().get(1)? * (32 / linear.bits);
    if width % linear.group_size != 0 || x.ndim() < 2 || x.shape()[x.ndim() - 1] != width {
        return None;
    }
    let rows = i32::try_from(x.size() / usize::try_from(width).ok()?).ok()?;
    settings.serves(rows).then_some(rows)
}

/// `select_w4a8_split_k` on a tensor-unit GPU (chip tier `M5_NAX`): the
/// split along `k` that brings the GEMM's threadgroups to 80 (160 on two
/// dies), at most 8 and at most a quarter of the groups; 1 when the tiles
/// alone reach it or `k` has fewer than 8 groups.
#[must_use]
pub fn select_split_k(m: i32, n: i32, k: i32, group_size: i32, dual_die: bool) -> i32 {
    let m_tiles = (m.max(1) + BM - 1) / BM;
    let n_tiles = (n.max(1) + BN - 1) / BN;
    let base = m_tiles * n_tiles;
    let groups = (k / group_size.max(1)).max(1);
    let target = if dual_die { 160 } else { 80 };
    if base >= target || groups < 8 {
        return 1;
    }
    let desired = (target + base - 1) / base;
    desired.min((groups / 4).max(1)).clamp(1, 8)
}

/// One projection's `MtplxSmodeW4A8Desc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Desc {
    m: i32,
    n: i32,
    k: i32,
    bits: i32,
    group_size: i32,
    /// `_io_dtype_code`: float16 0, bfloat16 1, float32 2.
    io: u32,
    split_k: i32,
}

impl Desc {
    /// `prefill_w4a8_linear`'s checks of `x` (`[m, k]`) against `weights`,
    /// and the descriptor of their projection at `split_k`.
    fn of(x: &Array, weights: &QuantizedLinear, split_k: i32) -> Result<Self> {
        let [m, k] = x.shape() else {
            return Err(Error::Config(format!(
                "W4A8 input of shape {:?}",
                x.shape()
            )));
        };
        let (m, k) = (*m, *k);
        let (bits, group_size) = (weights.bits, weights.group_size);
        if ![4, 8].contains(&bits) || ![32, 64].contains(&group_size) {
            return Err(Error::Unsupported(format!(
                "W4A8 of {bits}-bit weights in groups of {group_size}"
            )));
        }
        if k <= 0 || k % group_size != 0 {
            return Err(Error::Config(format!(
                "W4A8 input {k} wide, not a multiple of {group_size}"
            )));
        }
        let n = weights.out_features();
        let groups = [n, k / group_size];
        if weights.weight.shape() != [n, k * bits / 32].as_slice()
            || weights.scales.shape() != groups.as_slice()
            || weights.biases.shape() != groups.as_slice()
        {
            return Err(Error::Config(format!(
                "W4A8 weights {:?}, scales {:?} and biases {:?} for {k} inputs",
                weights.weight.shape(),
                weights.scales.shape(),
                weights.biases.shape()
            )));
        }
        Ok(Self {
            m,
            n,
            k,
            bits,
            group_size,
            io: io_code(x.dtype())?,
            split_k: split_k.max(1),
        })
    }

    /// `_pack_w4a8_desc`: the 16 words the kernels read (unsigned codes,
    /// `xor_recentered=False`).
    fn array(self) -> Result<Array> {
        let word = |v: i32| {
            u32::try_from(v).map_err(|_| Error::Config(format!("a negative W4A8 size {v}")))
        };
        Ok(rot8::meta(&[
            word(self.m)?,
            word(self.n)?,
            word(self.k)?,
            word(self.bits)?,
            word(self.group_size)?,
            0,
            self.io,
            word(self.split_k)?,
        ]))
    }

    /// The dtype of the projection.
    fn io_dtype(self) -> Dtype {
        match self.io {
            0 => Dtype::Float16,
            1 => Dtype::Bfloat16,
            _ => Dtype::Float32,
        }
    }

    /// The direct outputs `out_f32` and `out_16`: `[m, n]` for the one the
    /// dtype writes, a placeholder for the other.
    fn direct_outputs(self) -> [MetalKernelOutput; 2] {
        let (wide, half) = if self.io == 2 {
            (vec![self.m, self.n], vec![UNUSED])
        } else {
            (vec![UNUSED], vec![self.m, self.n])
        };
        [
            MetalKernelOutput {
                shape: wide,
                dtype: Dtype::Float32,
            },
            MetalKernelOutput {
                shape: half,
                dtype: Dtype::Uint16,
            },
        ]
    }
}

/// `_io_dtype_code`.
fn io_code(dtype: Dtype) -> Result<u32> {
    match dtype {
        Dtype::Float16 => Ok(0),
        Dtype::Bfloat16 => Ok(1),
        Dtype::Float32 => Ok(2),
        other => Err(Error::Unsupported(format!("W4A8 input of {other:?}"))),
    }
}

/// A launch's grid, threadgroup and outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Geometry {
    grid: Dims,
    group: Dims,
    outputs: Vec<MetalKernelOutput>,
}

fn grid_error(what: &str) -> Error {
    Error::Unsupported(format!("a W4A8 {what} past the Metal grid"))
}

/// `quantize_activations_int8_gpu`'s launch: a threadgroup of 256 per row.
fn quant_geometry(m: i32, k: i32) -> Result<Geometry> {
    let threads = m
        .checked_mul(QUANT_THREADS)
        .ok_or_else(|| grid_error("activation quantizer"))?;
    Ok(Geometry {
        grid: (threads, 1, 1),
        group: (QUANT_THREADS, 1, 1),
        outputs: vec![
            MetalKernelOutput {
                shape: vec![m, k],
                dtype: Dtype::Int8,
            },
            MetalKernelOutput {
                shape: vec![m],
                dtype: Dtype::Float32,
            },
        ],
    })
}

/// The GEMM's launch: a threadgroup of 128 per 32x64 tile and split, writing
/// the projection at split-K 1 and float32 partials above it.
fn gemm_geometry(desc: Desc) -> Result<Geometry> {
    let n_tiles = (desc.n + BN - 1) / BN;
    let m_tiles = (desc.m + BM - 1) / BM;
    let threads = n_tiles
        .checked_mul(GEMM_THREADS)
        .ok_or_else(|| grid_error("GEMM"))?;
    let unused = |dtype| MetalKernelOutput {
        shape: vec![UNUSED],
        dtype,
    };
    let outputs = if desc.split_k == 1 {
        let [wide, half] = desc.direct_outputs();
        vec![wide, half, unused(Dtype::Float32)]
    } else {
        vec![
            unused(Dtype::Float32),
            unused(Dtype::Uint16),
            MetalKernelOutput {
                shape: vec![desc.split_k, desc.m, desc.n],
                dtype: Dtype::Float32,
            },
        ]
    };
    Ok(Geometry {
        grid: (threads, m_tiles, desc.split_k),
        group: (GEMM_THREADS, 1, 1),
        outputs,
    })
}

/// The split-K reduction's launch: a thread per output, in threadgroups of
/// up to 16x16.
fn reduce_geometry(desc: Desc) -> Geometry {
    Geometry {
        grid: (desc.n, desc.m, 1),
        group: (desc.n.min(REDUCE_EDGE), desc.m.min(REDUCE_EDGE), 1),
        outputs: desc.direct_outputs().to_vec(),
    }
}

/// The lane's three kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kernel {
    QuantAct,
    Gemm,
    Reduce,
}

/// The factory of `kernel` (`_quant_act_int8_kernel`, `_w4a8_prefill_kernel`
/// and `_w4a8_splitk_reduce_kernel`) for the tensor-unit (`mpp`) build or the
/// portable SIMD one: the common header, the shader's own declarations and
/// the kernel's body behind its preamble.
fn spec(kernel: Kernel, mpp: bool) -> Spec {
    type Names = &'static [&'static str];
    let tag = if mpp { "mpp" } else { "simd" };
    let header = format!("{}\n{SHADER_HEADER}", rot8::common_header_for(mpp));
    let (name, inputs, outputs, source): (&str, Names, Names, &'static str) = match kernel {
        Kernel::QuantAct => (
            "mtplx_smode_quant_act_int8",
            &["x_f32", "x_16", "desc_u32"],
            &["act_q", "act_scales"],
            QUANT_SOURCE,
        ),
        Kernel::Gemm => (
            "mtplx_smode_w4a8_prefill",
            &[
                "act_q",
                "act_scales",
                "w_packed",
                "w_scales",
                "w_biases",
                "desc_u32",
            ],
            &["out_f32", "out_16", "out_partials"],
            GEMM_SOURCE,
        ),
        Kernel::Reduce => (
            "mtplx_smode_w4a8_splitk_reduce",
            &["out_partials", "act_scales", "desc_u32"],
            &["out_f32", "out_16"],
            REDUCE_SOURCE,
        ),
    };
    Spec {
        name: format!("{name}_{tag}"),
        inputs,
        outputs,
        header,
        source,
    }
}

thread_local! {
    /// The kernel handles are not `Send`; the engine runs every forward on
    /// one owner thread, which builds each once per build.
    static KERNELS: RefCell<HashMap<(Kernel, bool), Built>> = RefCell::new(HashMap::new());
}

/// `f` of `kernel`'s build for this GPU, built on first use.
fn with_kernel<T>(kernel: Kernel, f: impl FnOnce(&MetalKernel) -> Result<T>) -> Result<T> {
    let mpp = tensor_units();
    KERNELS.with(|cells| {
        let mut cells = cells.borrow_mut();
        let built = cells
            .entry((kernel, mpp))
            .or_insert_with(|| rot8::build(&spec(kernel, mpp)));
        let kernel = built
            .as_ref()
            .map_err(|e| Error::Config(format!("W4A8 kernel: {e}")))?;
        f(kernel)
    })
}

fn missing(what: &str) -> Error {
    Error::Config(format!("the W4A8 kernel returned no {what}"))
}

/// `quantize_activations_int8_gpu`: `x` (`[m, k]`, float16, bfloat16 or
/// float32) as symmetric INT8 codes `[m, k]` and float32 scales `[m]` per
/// row; a row holding a NaN gives zeros and a NaN scale, a row of zeros
/// zeros and a zero scale.
///
/// # Errors
///
/// Fails for another shape or dtype, or when MLX fails.
pub fn quantize_activations(x: &Array) -> Result<(Array, Array)> {
    let [m, k] = x.shape() else {
        return Err(Error::Config(format!(
            "W4A8 activations of shape {:?}",
            x.shape()
        )));
    };
    let (m, k) = (*m, *k);
    let io = io_code(x.dtype())?;
    let (wide, half) = if io == 2 {
        (rot8::device_min_size(x)?, rot8::dummy(Dtype::Uint16)?)
    } else {
        (
            rot8::dummy(Dtype::Float32)?,
            rot8::device_min_size(&x.view_dtype(Dtype::Uint16)?)?,
        )
    };
    let desc = Desc {
        m,
        n: 1,
        k,
        bits: 8,
        group_size: 32,
        io,
        split_k: 1,
    }
    .array()?;
    let geometry = quant_geometry(m, k)?;
    let mut out = with_kernel(Kernel::QuantAct, |kernel| {
        // SAFETY: Python's launch of this source for the same shapes: one
        // threadgroup per row reads that row's `k` values of the form the
        // descriptor names and writes its `k` codes and its scale;
        // threadgroups past `m` return at once.
        unsafe {
            kernel.apply(
                &[&wide, &half, &desc],
                &geometry.outputs,
                geometry.grid,
                geometry.group,
                MetalKernelApplyOptions::default(),
            )
        }
        .map_err(Error::from)
    })?;
    let scales = out.pop().ok_or_else(|| missing("scales"))?;
    let codes = out.pop().ok_or_else(|| missing("codes"))?;
    Ok((codes, scales))
}

/// The GEMM of `prefill_w4a8_linear`: the projection (`[m, n]` in the
/// input's dtype) at split-K 1, the float32 partials `[split, m, n]` above.
/// The scales and biases go to float16 on every call, as Python sends them.
fn gemm(act_q: &Array, act_scales: &Array, weights: &QuantizedLinear, desc: Desc) -> Result<Array> {
    let weight = rot8::device_min_size(&weights.weight)?;
    let scales = weights.scales.as_dtype(Dtype::Float16)?;
    let biases = weights.biases.as_dtype(Dtype::Float16)?;
    let words = desc.array()?;
    let geometry = gemm_geometry(desc)?;
    let mut out = with_kernel(Kernel::Gemm, |kernel| {
        // SAFETY: Python's launch of this source for the same shapes: each
        // threadgroup reads its 32 rows of codes and scales and its 64
        // weight rows over its split's groups of `k` (rows and columns past
        // `m` and `n` read as zeros), and writes its tile of the output or
        // of its split's partials; every element is written once.
        unsafe {
            kernel.apply(
                &[act_q, act_scales, &weight, &scales, &biases, &words],
                &geometry.outputs,
                geometry.grid,
                geometry.group,
                MetalKernelApplyOptions::default(),
            )
        }
        .map_err(Error::from)
    })?;
    if desc.split_k > 1 {
        return out.pop().ok_or_else(|| missing("partials"));
    }
    direct(out, desc)
}

/// The split-K reduction: `partials` summed over the splits and scaled by
/// each row's activation scale, `[m, n]` in the input's dtype.
fn reduce(partials: &Array, act_scales: &Array, desc: Desc) -> Result<Array> {
    let words = desc.array()?;
    let geometry = reduce_geometry(desc);
    let out = with_kernel(Kernel::Reduce, |kernel| {
        // SAFETY: Python's launch of this source for the same shapes: one
        // thread per output element reads its `split` partials and its row's
        // scale and writes that element; threads past `[m, n]` return.
        unsafe {
            kernel.apply(
                &[partials, act_scales, &words],
                &geometry.outputs,
                geometry.grid,
                geometry.group,
                MetalKernelApplyOptions::default(),
            )
        }
        .map_err(Error::from)
    })?;
    direct(out, desc)
}

/// The projection out of a launch's `out_f32` and `out_16`: the float32 one,
/// or the 16-bit one viewed as its dtype.
fn direct(mut out: Vec<Array>, desc: Desc) -> Result<Array> {
    out.truncate(2);
    let half = out.pop().ok_or_else(|| missing("16-bit output"))?;
    let wide = out.pop().ok_or_else(|| missing("float32 output"))?;
    if desc.io == 2 {
        Ok(wide)
    } else {
        Ok(half.view_dtype(desc.io_dtype())?)
    }
}

/// `prefill_w4a8_linear(x, weights, ..., xor_recentered=False, split_k)`:
/// `x` (`[m, k]`) projected through `weights` (4- or 8-bit, group 32 or 64)
/// by the lane, `[m, n]` in `x`'s dtype.
///
/// # Errors
///
/// Fails for shapes or dtypes the kernels do not serve, or when MLX fails.
pub fn linear_w4a8(x: &Array, weights: &QuantizedLinear, split_k: i32) -> Result<Array> {
    let desc = Desc::of(x, weights, split_k)?;
    let (act_q, act_scales) = quantize_activations(x)?;
    let out = gemm(&act_q, &act_scales, weights, desc)?;
    if desc.split_k == 1 {
        Ok(out)
    } else {
        reduce(&out, &act_scales, desc)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::Path;

    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::ops::{
        DequantizeOptions, QuantizationMode, QuantizeOptions, arange, dequantize, eq, matmul,
        quantize, select,
    };
    use mtplx_mlx::mlx_rs::{Array, Device, Dtype, random, with_device};
    use mtplx_mlx::{QuantizedLinear, RowStable};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{
        Desc, Geometry, Kernel, Scope, Settings, gemm, gemm_geometry, linear_w4a8, project,
        quant_geometry, quantize_activations, reduce, reduce_geometry, select_split_k, settings_of,
        spec, tensor_units,
    };
    use crate::glue::tests::{quantized, same_bits};
    use crate::qsa::tests::bf16_normal;
    use crate::{Error, Result};

    /// The projections the lane serves on Qwen4-35B-A3B: (name, n, k).
    const SERVED: [(&str, i32, i32); 3] = [
        ("in_proj_qkv", 8192, 2048),
        ("in_proj_z", 4096, 2048),
        ("out_proj / o_proj", 2048, 4096),
    ];

    /// The lane's settings at the S-Mode stamp's values, on one die.
    pub const ON: Settings = Settings {
        min_prompt_len: 2048,
        dq_gemm_rows: Some(512),
        dual_die: false,
    };

    /// `|y - reference|` over `|reference|`, root-mean-square, in float64.
    pub fn relative_rms(y: &Array, reference: &Array) -> Result<f64> {
        let (y, reference) = (
            y.as_dtype(Dtype::Float32)?,
            reference.as_dtype(Dtype::Float32)?,
        );
        y.eval()?;
        reference.eval()?;
        let (mut squares, mut norm) = (0.0_f64, 0.0_f64);
        for (a, b) in y.as_slice::<f32>().iter().zip(reference.as_slice::<f32>()) {
            let d = f64::from(*a) - f64::from(*b);
            squares += d * d;
            norm += f64::from(*b) * f64::from(*b);
        }
        Ok((squares / norm).sqrt())
    }

    /// `rust/tools/parity/prefill-w4a8-ref.json`, written by
    /// `prefill_w4a8_ref.py` beside it from Python's lane on an M5.
    fn reference() -> Value {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/prefill-w4a8-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("prefill-w4a8-ref.json parses")
    }

    fn cases() -> Vec<Value> {
        reference()["cases"].as_array().expect("cases").clone()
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
            Dtype::Uint32 => {
                flat.eval()?;
                flat.as_slice::<u32>()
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

    fn ints(value: &Value) -> Vec<i32> {
        value
            .as_array()
            .expect("ints")
            .iter()
            .map(|n| i32::try_from(n.as_i64().expect("int")).expect("i32"))
            .collect()
    }

    fn dims(value: &Value) -> (i32, i32, i32) {
        let v = ints(value);
        (v[0], v[1], v[2])
    }

    fn dtype_named(name: &str) -> Dtype {
        match name {
            "bfloat16" => Dtype::Bfloat16,
            "float16" => Dtype::Float16,
            "float32" => Dtype::Float32,
            other => panic!("dtype {other}"),
        }
    }

    fn dtype_name(dtype: Dtype) -> &'static str {
        match dtype {
            Dtype::Int8 => "int8",
            Dtype::Uint16 => "uint16",
            Dtype::Float32 => "float32",
            other => panic!("output dtype {other:?}"),
        }
    }

    /// `normal(shape, seed, dtype)` of the reference script.
    fn normal(shape: &[i32], seed: u64, dtype: Dtype) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(dtype)?)
    }

    /// `x` with row `row` set to `value` (`mx.where`).
    fn with_row(x: &Array, row: i64, value: f32) -> Result<Array> {
        let rows = x.shape()[0];
        let row = i32::try_from(row).expect("row");
        let mask = eq(
            &arange::<_, i32>(0, rows, 1)?.expand_dims(1)?,
            Array::from_int(row),
        )?;
        let value = Array::from_f32(value).as_dtype(x.dtype())?;
        Ok(select(&mask, &value, x)?)
    }

    /// `mx.quantize(weight, group_size, bits)` as a projection.
    fn quantize_as(weight: &Array, group_size: i32, bits: i32) -> Result<QuantizedLinear> {
        let (weight, scales, biases) = quantize(
            weight,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(group_size),
                bits: Some(bits),
            },
        )?;
        let biases = biases.ok_or_else(|| Error::Config("affine biases".into()))?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases,
            group_size,
            bits,
        })
    }

    #[test]
    fn kernels_are_pythons() {
        let reference = reference();
        let kernels = reference["kernels"].as_object().expect("kernels");
        let specs = [Kernel::QuantAct, Kernel::Gemm, Kernel::Reduce].map(|k| spec(k, true));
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
            // The reference holds the tensor-unit (mpp) build.
            assert_eq!(
                recorded["header_sha256"].as_str(),
                Some(sha256(spec.header.as_bytes()).as_str()),
                "{} header",
                spec.name
            );
        }
        // The portable build differs in the header's tensor guard alone.
        let simd = spec(Kernel::Gemm, false);
        assert_eq!(simd.name, "mtplx_smode_w4a8_prefill_simd");
        assert!(
            simd.header
                .contains("#if 0\n#define MTPLX_HAS_METAL4_MPP 1")
        );
    }

    /// `select_w4a8_split_k` on M5 over Python's table, one die and two.
    #[test]
    fn split_k_is_pythons() {
        let reference = reference();
        let table = reference["split_k"].as_array().expect("split-K table");
        assert_eq!(table.len(), 1456);
        for entry in table {
            let [m, n, k, group, dual, split] = ints(entry)[..] else {
                panic!("entry {entry}");
            };
            assert_eq!(select_split_k(m, n, k, group, dual == 1), split, "{entry}");
        }
    }

    /// Each case's launches: Python's kernel, grid, threadgroup, output
    /// shapes and dtypes, and no template arguments.
    #[test]
    fn launch_geometry_is_pythons() -> Result<()> {
        for case in cases() {
            let (n, k, m) = (int(&case, "n"), int(&case, "k"), int(&case, "rows"));
            let split = int(&case, "split_k");
            let desc = Desc {
                m,
                n,
                k,
                bits: int(&case, "bits"),
                group_size: int(&case, "group_size"),
                io: super::io_code(dtype_named(case["dtype"].as_str().expect("dtype")))?,
                split_k: split,
            };
            let mut ours: Vec<(Kernel, Geometry)> = vec![
                (Kernel::QuantAct, quant_geometry(m, k)?),
                (Kernel::Gemm, gemm_geometry(desc)?),
            ];
            if split > 1 {
                ours.push((Kernel::Reduce, reduce_geometry(desc)));
            }
            let launches = case["launches"].as_array().expect("launches");
            assert_eq!(launches.len(), ours.len(), "{case}");
            for (launch, (kernel, geometry)) in launches.iter().zip(&ours) {
                let what = format!("{} {m}x{n}: {}", case["name"], launch["name"]);
                assert_eq!(
                    launch["name"].as_str(),
                    Some(spec(*kernel, true).name.as_str())
                );
                assert_eq!(dims(&launch["grid"]), geometry.grid, "{what} grid");
                assert_eq!(dims(&launch["threadgroup"]), geometry.group, "{what} group");
                assert_eq!(launch["template"].as_array().map(Vec::len), Some(0));
                let shapes: Vec<Vec<i32>> = launch["output_shapes"]
                    .as_array()
                    .expect("shapes")
                    .iter()
                    .map(ints)
                    .collect();
                let want: Vec<Vec<i32>> =
                    geometry.outputs.iter().map(|o| o.shape.clone()).collect();
                assert_eq!(shapes, want, "{what} output shapes");
                let dtypes: Vec<&str> = launch["output_dtypes"]
                    .as_array()
                    .expect("dtypes")
                    .iter()
                    .map(|d| d.as_str().expect("dtype"))
                    .collect();
                let want: Vec<&str> = geometry
                    .outputs
                    .iter()
                    .map(|o| dtype_name(o.dtype))
                    .collect();
                assert_eq!(dtypes, want, "{what} output dtypes");
            }
        }
        Ok(())
    }

    #[test]
    fn switches_parse() {
        let m5 = Some("applegpu_g17s");
        assert_eq!(settings_of(None, None, None, true, m5), None);
        assert_eq!(settings_of(Some("true"), None, None, true, m5), None);
        assert_eq!(settings_of(Some("1"), None, None, false, m5), None);
        assert_eq!(settings_of(Some(" 1 "), None, None, true, m5), Some(ON));
        let set = |min: Option<&str>, dq: Option<&str>, arch: Option<&str>| {
            settings_of(Some("1"), min, dq, true, arch).expect("on")
        };
        assert_eq!(set(Some(" 4096 "), None, m5).min_prompt_len, 4096);
        assert_eq!(set(Some("x"), None, m5).min_prompt_len, 2048);
        assert_eq!(set(Some("-5"), None, m5).min_prompt_len, 0);
        assert_eq!(set(None, Some(" OFF "), m5).dq_gemm_rows, None);
        assert_eq!(set(None, Some("0"), m5).dq_gemm_rows, None);
        assert_eq!(set(None, Some("1"), m5).dq_gemm_rows, Some(512));
        assert!(set(None, None, Some("applegpu_g15d")).dual_die);
        assert!(!set(None, None, Some("applegpu_g15s")).dual_die);
        assert!(!set(None, None, None).dual_die);
        assert!(!ON.serves(15));
        assert!(ON.serves(16) && ON.serves(511));
        assert!(!ON.serves(512));
        let wide = Settings {
            dq_gemm_rows: None,
            ..ON
        };
        assert!(wide.serves(2048));
    }

    /// Every stage of every recorded case hashes as Python's: the inputs
    /// (seeded, the weights quantized by MLX), the activation codes and
    /// scales, the GEMM's output or partials, the reduction and the
    /// projection.
    #[test]
    fn stages_match_python() -> Result<()> {
        assert!(tensor_units(), "the reference is the tensor-unit build");
        for case in cases() {
            let (n, k, m) = (int(&case, "n"), int(&case, "k"), int(&case, "rows"));
            let (bits, group) = (int(&case, "bits"), int(&case, "group_size"));
            let what = format!("{} {m}x{n}x{k}", case["name"]);
            let seed = |key: &str| case[key].as_u64().expect("seed");
            let mut x = normal(
                &[m, k],
                seed("x_seed"),
                dtype_named(case["dtype"].as_str().expect("dtype")),
            )?;
            if let Some(row) = case["nan_row"].as_i64() {
                x = with_row(&x, row, f32::NAN)?;
            }
            if let Some(row) = case["zero_row"].as_i64() {
                x = with_row(&x, row, 0.0)?;
            }
            let weight = normal(&[n, k], seed("w_seed"), Dtype::Bfloat16)?;
            let weights = quantize_as(&weight, group, bits)?;
            let inputs = &case["inputs"];
            for (name, array) in [
                ("x", &x),
                ("weight", &weights.weight),
                ("scales", &weights.scales),
                ("biases", &weights.biases),
            ] {
                assert_eq!(
                    Some(digest(array)?.as_str()),
                    inputs[name].as_str(),
                    "{what}: input {name}"
                );
            }
            let split = select_split_k(m, n, k, group, false);
            assert_eq!(split, int(&case, "split_k"), "{what}: split-K");
            let outputs = &case["outputs"];
            let check = |name: &str, array: &Array| -> Result<()> {
                assert_eq!(
                    Some(digest(array)?.as_str()),
                    outputs[name].as_str(),
                    "{what}: {name}"
                );
                Ok(())
            };
            let desc = Desc::of(&x, &weights, split)?;
            let (act_q, act_scales) = quantize_activations(&x)?;
            check("act_q", &act_q)?;
            check("act_scales", &act_scales)?;
            let out = gemm(&act_q, &act_scales, &weights, desc)?;
            check("gemm", &out)?;
            if split > 1 {
                assert_eq!(out.shape(), [split, m, n].as_slice());
                check("reduce", &reduce(&out, &act_scales, desc)?)?;
            } else {
                assert_eq!(out.dtype(), x.dtype());
            }
            let projection = linear_w4a8(&x, &weights, split)?;
            assert_eq!(projection.dtype(), x.dtype());
            check("y", &projection)?;
        }
        Ok(())
    }

    /// The largest and the root-mean-square error of `y` against `oracle`
    /// (float32), each over the oracle's root-mean-square, in float64.
    fn error(y: &Array, oracle: &Array) -> Result<(f64, f64)> {
        let y = y.as_dtype(Dtype::Float32)?;
        y.eval()?;
        oracle.eval()?;
        let (mut max, mut squares, mut norm) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (a, b) in y.as_slice::<f32>().iter().zip(oracle.as_slice::<f32>()) {
            let d = (f64::from(*a) - f64::from(*b)).abs();
            max = max.max(d);
            squares += d * d;
            norm += f64::from(*b) * f64::from(*b);
        }
        let count = f64::from(u32::try_from(oracle.size()).unwrap_or(u32::MAX));
        Ok((max / (norm / count).sqrt(), (squares / norm).sqrt()))
    }

    /// The lane against the stock `quantized_matmul` on the served shapes,
    /// each measured against float32 math on the CPU, `x.f32 @ (s * q +
    /// b).T` (the M5 GPU's float32 matmul of several rows is not exact). The
    /// lane loses the activations' low bits, about 0.8% rms of the output on
    /// normal rows; the stock call its bf16 rounding alone. Run with
    /// `--nocapture` for the table.
    #[test]
    fn lane_error_against_stock() -> Result<()> {
        println!("projection         rows split  lane max  lane rms  stock max  stock rms");
        for (seed, (name, n, k)) in (70u64..).zip(SERVED) {
            let weights = quantized(n, k, seed)?;
            let dense = with_device(Device::cpu(), || {
                dequantize(
                    &weights.weight,
                    weights.scales.as_dtype(Dtype::Float32)?,
                    &weights.biases.as_dtype(Dtype::Float32)?,
                    DequantizeOptions {
                        mode: QuantizationMode::Affine,
                        group_size: Some(64),
                        bits: Some(8),
                    },
                )
                .map_err(Error::from)
            })?;
            for rows in [16, 100, 511] {
                let x = bf16_normal(&[rows, k], seed + 100)?;
                let oracle = with_device(Device::cpu(), || {
                    matmul(x.as_dtype(Dtype::Float32)?, dense.t())
                })?;
                let split = select_split_k(rows, n, k, 64, false);
                let (lane_max, lane_rms) = error(&linear_w4a8(&x, &weights, split)?, &oracle)?;
                let (stock_max, stock_rms) = error(&weights.forward(&x)?, &oracle)?;
                println!(
                    "{name:<18} {rows:>4} {split:>5}  {lane_max:>8.5}  {lane_rms:>8.5}  \
                     {stock_max:>9.5}  {stock_rms:>9.5}"
                );
                assert!(lane_rms < 0.02, "{name} {rows}: lane rms {lane_rms}");
                assert!(lane_max < 0.15, "{name} {rows}: lane max {lane_max}");
                assert!(stock_rms < 0.005, "{name} {rows}: stock rms {stock_rms}");
                assert!(lane_rms > stock_rms, "{name} {rows}: the lane is lossy");
            }
        }
        Ok(())
    }

    /// [`project`] takes the lane only inside a scope that is on, for a
    /// forward it serves; everywhere else it is the stock call, bit for bit.
    #[test]
    fn project_serves_only_inside_a_scope_that_is_on() -> Result<()> {
        let weights = quantized(4096, 2048, 80)?;
        let call = |rows: i32| -> Result<(Array, Array, Array)> {
            let x = bf16_normal(&[1, rows, 2048], 81)?;
            let stock = weights.forward(&x)?;
            let split = select_split_k(rows, 4096, 2048, 64, false);
            let lane = linear_w4a8(&x.reshape(&[rows, 2048])?, &weights, split)?
                .reshape(&[1, rows, 4096])?;
            Ok((x, stock, lane))
        };
        let (x, stock, lane) = call(100)?;
        assert!(!same_bits(&stock, &lane)?, "the lane is lossy");
        assert!(
            same_bits(&project(&weights, &x)?, &stock)?,
            "outside a scope"
        );
        {
            let _off = Scope::enter_with(None, 100_000);
            assert_eq!(Scope::active(), None);
            assert!(same_bits(&project(&weights, &x)?, &stock)?, "lane off");
        }
        {
            let _short = Scope::enter_with(Some(ON), 2047);
            assert!(same_bits(&project(&weights, &x)?, &stock)?, "short prompt");
        }
        {
            let _on = Scope::enter_with(Some(ON), 2048);
            assert_eq!(Scope::active(), Some(ON));
            let before = super::counts().calls;
            assert!(same_bits(&project(&weights, &x)?, &lane)?, "served");
            assert!(super::counts().calls > before);
            {
                let _rows = RowStable::enter();
                let row_stable = weights.forward(&x)?;
                assert!(
                    same_bits(&project(&weights, &x)?, &row_stable)?,
                    "row-stable"
                );
            }
            for rows in [15, 512] {
                let (x, stock, _) = call(rows)?;
                assert!(same_bits(&project(&weights, &x)?, &stock)?, "{rows} rows");
            }
            {
                let wide = Settings {
                    dq_gemm_rows: None,
                    ..ON
                };
                let _all_rows = Scope::enter_with(Some(wide), 2048);
                let (x, _, lane) = call(512)?;
                assert!(
                    same_bits(&project(&weights, &x)?, &lane)?,
                    "512 rows, DQ GEMM off"
                );
            }
            assert_eq!(
                Scope::active(),
                Some(ON),
                "an inner scope restores the outer"
            );
        }
        assert_eq!(Scope::active(), None);
        assert!(
            same_bits(&project(&weights, &x)?, &stock)?,
            "after the scope"
        );
        // A width the projection does not read keeps the stock call's error.
        let _on = Scope::enter_with(Some(ON), 4096);
        assert!(project(&weights, &bf16_normal(&[1, 100, 1024], 82)?).is_err());
        Ok(())
    }

    /// Each served shape at prefill widths, the lane against the stock
    /// `quantized_matmul` (8-bit, group 64, bf16): calls per evaluation
    /// sized to the work, the two arms interleaved (their order alternating),
    /// medians of seven, microseconds a call. Run with `cargo test --release
    /// -p mtplx-qwen4 w4a8_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "timing harness, not a check"]
    fn w4a8_timing() -> Result<()> {
        use std::time::Instant;
        for (seed, (name, n, k)) in (90u64..).zip(SERVED) {
            let weights = quantized(n, k, seed)?;
            for rows in [100, 256, 511, 2048] {
                let x = bf16_normal(&[rows, k], seed + 10)?;
                x.eval()?;
                let split = select_split_k(rows, n, k, 64, false);
                let calls = (25_600 / rows).clamp(10, 200);
                let arm = |lane: bool| -> Result<Array> {
                    if lane {
                        linear_w4a8(&x, &weights, split)
                    } else {
                        Ok(weights.forward(&x)?)
                    }
                };
                for lane in [false, true] {
                    arm(lane)?.eval()?;
                }
                let mut times = [Vec::new(), Vec::new()];
                for rep in 0..7 {
                    let order = if rep % 2 == 0 { [0, 1] } else { [1, 0] };
                    for slot in order {
                        let began = Instant::now();
                        let mut total = Array::from_f32(0.0);
                        for _ in 0..calls {
                            let y = arm(slot == 1)?;
                            total = total.add(y.index((.., 0..1)).sum(None)?)?;
                        }
                        total.eval()?;
                        times[slot].push(began.elapsed().as_secs_f64() * 1e6 / f64::from(calls));
                    }
                }
                for slot in &mut times {
                    slot.sort_by(f64::total_cmp);
                }
                println!(
                    "{name:<18} rows {rows:>4} split {split}: stock {:>8.1} us (min {:>8.1}), \
                     w4a8 {:>8.1} us (min {:>8.1}), w4a8/stock {:.3}",
                    times[0][3],
                    times[0][0],
                    times[1][3],
                    times[1][0],
                    times[1][3] / times[0][3]
                );
            }
        }
        Ok(())
    }
}
