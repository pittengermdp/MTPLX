//! Production 3.0's 4-bit NAX projection (`mtplx/kernels/nax_verify_qmm.py`).
//!
//! `nax_q4_matmul` dequantizes 4-bit affine weights in a Metal 4 MPP
//! `matmul2d` tile and reads `x` straight from device memory. On this Mac it
//! serves the block drafter's 4-bit scoring: the draft-head projection at
//! widths of five rows and up, and the drafter's gate/up and down projections
//! where `drafter_nax_q4_wins` says the NAX tile beats MLX's scalar `qmm4`.
//! A draft is a proposal, so this lane changes no emitted token; it changes
//! how fast the proposal is scored and, at some widths, which rows of the
//! drafter finish before the target verify.
//!
//! The kernel sources and headers are production 3.0's, byte for byte
//! (`nax_q4/*.h.metal`), with the same tile selection, split-K reduction and
//! environment fences. The source is generated per geometry exactly as
//! Python's `_nax_q4_kernel` generates it; the tests pin its SHA-256 against
//! the Python generator for a matrix of geometries.
//!
//! **Where it serves.** Python wraps the block drafter's projections and draft
//! head in `_quantized_linear_call` and leaves every other model's
//! `QuantizedLinear` on MLX's own path. [`NaxQ4Draft`] is that scope; the
//! engine's block `Model::block_score` holds it while the drafter proposes, so
//! target prefill, verify and MTP decode keep their own projected kernels.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::env;
use std::fmt::Write as _;

use mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mlx_rs::{Array, Dtype};

use crate::{Error, QuantizedLinear, Result};

/// The switch Python reads (`MTPLX_NAX_VERIFY_QMM`), on unless falsy.
pub const ENV_NAX_VERIFY: &str = "MTPLX_NAX_VERIFY_QMM";
const ENV_MIN_ROWS: &str = "MTPLX_NAX_VERIFY_MIN_ROWS";
const ENV_MAX_ROWS: &str = "MTPLX_NAX_VERIFY_MAX_ROWS";
const ENV_MIN_N: &str = "MTPLX_NAX_VERIFY_MIN_N";
const ENV_NARROW_TILES: &str = "MTPLX_NAX_NARROW_TILES";
const ENV_DUAL_DIE_TILE: &str = "MTPLX_NAX_Q4_DUAL_DIE_TILE";
const ENV_NONTEMPORAL: &str = "MTPLX_NAX_Q4_NONTEMPORAL";

const MIN_NAX_ROWS: i32 = 2;
const MAX_NAX_ROWS: i32 = 16;
const DEFAULT_MIN_N: i32 = 8_192;
const MAX_NAX_ROWS_ENV: i32 = 32;
const SUPPORTED_GROUPS: [i32; 2] = [32, 64];
const THREAD_CEILING: i32 = 704;
const MAX_THREADS: i32 = 256;
const MAX_TG_BYTES: i32 = 24 * 1024;
const MIN_CORES_FOR_Q4_SINGLE_SG: u32 = 65;

const FALSY: [&str; 5] = ["0", "off", "false", "no", "disabled"];

thread_local! {
    /// Reads only the block drafter's draft proposal.
    static DRAFT_SCOPE: Cell<bool> = const { Cell::new(false) };
    /// Compiled NAX Q4 projections, once per geometry and dtype.
    static MAIN_KERNELS: RefCell<HashMap<MainKey, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
    /// Compiled split-K reductions.
    static REDUCE_KERNELS: RefCell<HashMap<ReduceKey, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
}

/// Turns on the NAX Q4 route for [`QuantizedLinear::forward`] until the guard
/// drops.
///
/// The block drafter's proposal holds this guard, matching Python's
/// `_quantized_linear_call` wrappers around the drafter's projections and its
/// draft head. Target prefill, verify and MTP decode run outside it. Nested
/// guards restore the previous state.
#[derive(Debug)]
#[must_use = "the NAX Q4 draft scope ends when the guard drops"]
pub struct NaxQ4Draft {
    previous: bool,
}

impl NaxQ4Draft {
    /// Take the NAX Q4 draft route until the guard drops.
    pub fn enter() -> Self {
        Self {
            previous: DRAFT_SCOPE.replace(true),
        }
    }

    /// Whether the NAX Q4 draft route is active on this thread.
    #[must_use]
    pub fn active() -> bool {
        DRAFT_SCOPE.get()
    }
}

impl Drop for NaxQ4Draft {
    fn drop(&mut self) {
        DRAFT_SCOPE.set(self.previous);
    }
}

/// A geometry chosen by `_select_q4_tile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tile {
    /// Rows per M tile: 8 for at most eight rows, 16 otherwise.
    pub bm: i32,
    /// Simdgroups per threadgroup.
    pub n_sgs: i32,
    /// Columns per simdgroup (16 narrow or 32).
    pub sg_n: i32,
    /// K partitions.
    pub split_k: i32,
}

/// Per-call overrides, as `nax_q4_matmul`'s keyword arguments.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    /// `nontemporal_w`; `None` asks the automatic rule (N >= 65,536).
    pub nontemporal_w: Option<bool>,
    /// `k_spread`; `None` spreads for N < 131,072.
    pub k_spread: Option<bool>,
    /// `tile_override = (n_sgs, sg_n, split_k)`; `bm` still follows M.
    pub tile_override: Option<(i32, i32, i32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MainKey {
    dtype: Dtype,
    group_size: i32,
    tile: Tile,
    nontemporal: bool,
    spread: bool,
    single_m_tile: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ReduceKey {
    dtype: Dtype,
    split_k: i32,
    vec4: bool,
}

fn is_falsy(raw: &str) -> bool {
    FALSY.contains(&raw.trim().to_ascii_lowercase().as_str())
}

fn env_enabled(name: &str, default: bool) -> bool {
    match env::var(name) {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                default
            } else {
                !is_falsy(trimmed)
            }
        }
        Err(_) => default,
    }
}

fn env_int(name: &str, default: i32, lo: i32, hi: i32) -> i32 {
    env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<i32>().ok())
        .map_or(default, |value| value.clamp(lo, hi))
}

fn resolved_min_rows() -> i32 {
    env_int(ENV_MIN_ROWS, MIN_NAX_ROWS, 1, MAX_NAX_ROWS)
}

fn resolved_max_rows() -> i32 {
    env_int(ENV_MAX_ROWS, MAX_NAX_ROWS, 1, MAX_NAX_ROWS_ENV)
}

fn resolved_min_n() -> i32 {
    env_int(ENV_MIN_N, DEFAULT_MIN_N, 64, 1_048_576)
}

/// Whether the NAX Q4 route is on: `MTPLX_NAX_VERIFY_QMM` (on unless falsy)
/// and a GPU with tensor units.
fn enabled() -> bool {
    env_enabled(ENV_NAX_VERIFY, true) && crate::tensor_units()
}

/// The GPU generation and device class from an architecture string such as
/// `applegpu_g17s`: `(17, 's')`. Python's `(\d{2})([pgsd])$`.
fn arch_generation(architecture: &str) -> Option<(i32, char)> {
    let lower = architecture.trim().to_ascii_lowercase();
    let bytes = lower.as_bytes();
    if bytes.len() < 3 {
        return None;
    }
    let suffix = bytes[bytes.len() - 1] as char;
    if !matches!(suffix, 'p' | 'g' | 's' | 'd') {
        return None;
    }
    let digits = &lower[lower.len() - 3..lower.len() - 1];
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    Some((digits.parse().ok()?, suffix))
}

/// Python's `bf16_hardware_supported`: Apple9+ (phone class Apple10+).
fn bf16_hardware_supported() -> bool {
    let Some(architecture) = crate::gpu_architecture() else {
        return false;
    };
    arch_generation(architecture)
        .is_some_and(|(generation, suffix)| generation >= if suffix == 'p' { 16 } else { 15 })
}

/// Python's `nax_narrow_tile_available`: Apple11/M6+ (phone class Apple12+),
/// unless `MTPLX_NAX_NARROW_TILES` pins it, and only on a tensor-unit GPU.
fn narrow_tiles() -> bool {
    if !crate::tensor_units() {
        return false;
    }
    if let Ok(raw) = env::var(ENV_NARROW_TILES) {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return !is_falsy(trimmed);
        }
    }
    let Some(architecture) = crate::gpu_architecture() else {
        return false;
    };
    arch_generation(architecture)
        .is_some_and(|(generation, suffix)| generation >= if suffix == 'p' { 19 } else { 18 })
}

fn gpu_cores() -> u32 {
    crate::lut4::kernels::gpu_core_count()
}

/// `_select_q4_tile`: the tile geometry production picks for these shapes.
fn select_tile(
    m: i32,
    n: i32,
    k: i32,
    narrow: Option<bool>,
    cores: Option<u32>,
    allow_single_sg: bool,
) -> Tile {
    let bm = if m <= 8 { 8 } else { 16 };
    let use_narrow = narrow.unwrap_or_else(narrow_tiles);
    let narrow_8 = bm == 8 && use_narrow;
    let tile = |n_sgs, sg_n, split_k| Tile {
        bm,
        n_sgs,
        sg_n,
        split_k,
    };
    if allow_single_sg && !narrow_8 && n < 65_536 {
        let pinned = env::var(ENV_DUAL_DIE_TILE)
            .map(|raw| raw.trim().to_ascii_lowercase())
            .unwrap_or_default();
        match pinned.as_str() {
            "1x32" => return tile(1, 32, 1),
            "2x32" => return tile(2, 32, 1),
            "4x32" => {}
            _ => {
                let cores = cores.unwrap_or_else(gpu_cores);
                if cores >= MIN_CORES_FOR_Q4_SINGLE_SG {
                    return tile(1, 32, 1);
                }
            }
        }
    }
    if n >= 131_072 {
        if narrow_8 {
            return tile(4, 16, 1);
        }
        if m <= 4 {
            return tile(2, 32, 1);
        }
        return tile(4, 32, 1);
    }
    if n >= 65_536 {
        return if narrow_8 {
            tile(4, 16, 1)
        } else {
            tile(4, 32, 1)
        };
    }
    if n >= 12_288 {
        return if narrow_8 {
            tile(8, 16, 1)
        } else {
            tile(4, 32, 1)
        };
    }
    if n >= 8_192 {
        return if narrow_8 {
            tile(4, 16, 1)
        } else {
            tile(4, 32, 1)
        };
    }
    if (2_048..=4_096).contains(&n) && k >= 4_096 {
        return if narrow_8 {
            tile(4, 16, 4)
        } else {
            tile(4, 32, 1)
        };
    }
    if n < 1_024 && k >= 4_096 {
        return if narrow_8 {
            tile(2, 16, 8)
        } else {
            tile(4, 32, 1)
        };
    }
    if narrow_8 {
        return tile(4, 16, 1);
    }
    tile(4, 32, 1)
}

/// Python's `drafter_nax_q4_wins`: the M5 Max fence for 4-bit drafter
/// projections. Below five rows, and for the narrow/width shapes it leaves
/// alone, MLX's scalar `qmm4` wins.
#[must_use]
pub fn drafter_wins(m: i32, k: i32, n: i32, dtype: Dtype) -> bool {
    if m < 5 || m > MAX_NAX_ROWS || k < 64 || k % 64 != 0 {
        return false;
    }
    if dtype == Dtype::Bfloat16 && !bf16_hardware_supported() {
        return false;
    }
    if n >= 8_192 {
        return true;
    }
    if n >= 2_048 {
        return if k >= 6_144 { m >= 6 } else { m >= 9 };
    }
    if n >= 512 && k >= 2_048 {
        return m >= 7;
    }
    false
}

/// Python's `nax_q4_supported`, with the same defaults and overrides.
///
/// # Errors
///
/// This predicate has no error path; it returns `false` for anything the lane
/// does not serve.
#[must_use]
pub fn supported(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: Option<&Array>,
    group_size: i32,
    bits: i32,
    mode: &str,
    min_n: Option<i32>,
    min_rows: Option<i32>,
    max_rows: Option<i32>,
) -> bool {
    if !enabled() {
        return false;
    }
    if bits != 4 || !SUPPORTED_GROUPS.contains(&group_size) {
        return false;
    }
    if !mode.eq_ignore_ascii_case("affine") {
        return false;
    }
    let Some(biases) = biases else {
        return false;
    };
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::Bfloat16 | Dtype::Float16)
        || scales.dtype() != dtype
        || biases.dtype() != dtype
    {
        return false;
    }
    if dtype == Dtype::Bfloat16 && !bf16_hardware_supported() {
        return false;
    }
    if x.ndim() < 2 || weight.ndim() != 2 || weight.dtype() != Dtype::Uint32 {
        return false;
    }
    let rows = rows_of(x.shape());
    let Ok(rows) = rows else {
        return false;
    };
    let eff_min_rows = min_rows.unwrap_or_else(resolved_min_rows);
    let eff_max_rows = max_rows.unwrap_or_else(resolved_max_rows);
    if rows < eff_min_rows || rows > eff_max_rows {
        return false;
    }
    let k = x.shape()[x.ndim() - 1];
    let n = weight.shape()[0];
    let eff_min_n = min_n.unwrap_or_else(resolved_min_n);
    if k < 64 || k % 64 != 0 || n < eff_min_n {
        return false;
    }
    if weight.shape()[1] != k / 8 {
        return false;
    }
    scales.shape() == [n, k / group_size] && biases.shape() == [n, k / group_size]
}

/// `resolve_q4_nontemporal`: the switch, an explicit ask, else wide heads
/// (N >= 65,536) stream past the cache.
fn resolve_nontemporal(n: i32, explicit: Option<bool>) -> bool {
    if let Ok(raw) = env::var(ENV_NONTEMPORAL) {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => return true,
            "0" | "false" | "no" | "off" => return false,
            _ => {}
        }
    }
    explicit.unwrap_or(n >= 65_536)
}

fn rows_of(shape: &[i32]) -> Result<i32> {
    shape
        .get(..shape.len().saturating_sub(1))
        .unwrap_or(&[])
        .iter()
        .try_fold(1_i32, |rows, &dim| rows.checked_mul(dim))
        .filter(|rows| *rows > 0)
        .ok_or_else(|| Error::Format(format!("NAX Q4 rows from shape {shape:?}")))
}

/// `x @ dequant(weight).T` through production's NAX Q4 tile.
///
/// The inputs follow `nax_q4_matmul`: `x` is bf16 or fp16 `[..., K]`,
/// `weight` uint32 `[N, K / 8]` (LSB-first nibbles), and `scales` and
/// `biases` are in `x`'s dtype `[N, K / group_size]`.
///
/// # Errors
///
/// Fails when the shapes or dtypes are not a 4-bit affine projection, when a
/// geometry exceeds the kernel's threadgroup limits, or when MLX fails.
pub fn matmul(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    group_size: i32,
) -> Result<Array> {
    matmul_with(x, weight, scales, biases, group_size, Options::default())
}

/// [`matmul`] with the Python call's optional knobs.
///
/// # Errors
///
/// As [`matmul`].
pub fn matmul_with(
    x: &Array,
    weight: &Array,
    scales: &Array,
    biases: &Array,
    group_size: i32,
    options: Options,
) -> Result<Array> {
    let dtype = x.dtype();
    if !matches!(dtype, Dtype::Bfloat16 | Dtype::Float16) {
        return Err(Error::Format(format!("NAX Q4 x dtype {dtype:?}")));
    }
    let shape = x.shape();
    if shape.is_empty() || weight.ndim() != 2 || weight.dtype() != Dtype::Uint32 {
        return Err(Error::Format(format!(
            "NAX Q4 inputs x {:?} and weight {:?} {:?}",
            x.shape(),
            weight.dtype(),
            weight.shape()
        )));
    }
    let m = rows_of(shape)?;
    let k = shape[shape.len() - 1];
    let n = weight.shape()[0];
    if !SUPPORTED_GROUPS.contains(&group_size)
        || k < 64
        || k % 64 != 0
        || n <= 0
        || weight.shape() != [n, k / 8]
        || scales.dtype() != dtype
        || biases.dtype() != dtype
        || scales.shape() != [n, k / group_size]
        || biases.shape() != [n, k / group_size]
    {
        return Err(Error::Format(format!(
            "NAX Q4 geometry x {shape:?}, weight {:?}, scales {:?}, biases {:?}, group {group_size}",
            weight.shape(),
            scales.shape(),
            biases.shape()
        )));
    }
    let bm = if m <= 8 { 8 } else { 16 };
    let tile = match options.tile_override {
        Some((n_sgs, sg_n, split_k)) => Tile {
            bm,
            n_sgs,
            sg_n,
            split_k,
        },
        None => select_tile(m, n, k, None, None, true),
    };
    let threads = tile
        .n_sgs
        .checked_mul(32)
        .ok_or_else(|| Error::Format(format!("NAX Q4 n_sgs {} overflows threads", tile.n_sgs)))?;
    if tile.n_sgs < 1
        || !matches!(tile.sg_n, 16 | 32)
        || tile.split_k < 1
        || threads > MAX_THREADS
        || threads >= THREAD_CEILING
    {
        return Err(Error::Format(format!(
            "NAX Q4 tile {tile:?} has {threads} threads"
        )));
    }
    let bn = tile.n_sgs * tile.sg_n;
    let w_bufs = if bn <= 64 { 2 } else { 1 };
    let tg_bytes = tile.n_sgs * w_bufs * tile.sg_n * 64 * 2;
    if tg_bytes > MAX_TG_BYTES {
        return Err(Error::Format(format!(
            "NAX Q4 tile {tile:?} needs {tg_bytes} threadgroup bytes"
        )));
    }
    let gy = (m + bm - 1) / bm;
    let single_m_tile = gy == 1;
    let nontemporal = resolve_nontemporal(n, options.nontemporal_w);
    let spread = options.k_spread.unwrap_or(n < 131_072);
    let Some(header) = header(dtype, nontemporal) else {
        return Err(Error::Format(format!("NAX Q4 header for {dtype:?}")));
    };
    let source = kernel_source(
        dtype,
        group_size,
        &tile,
        bn,
        threads,
        w_bufs,
        tg_bytes,
        spread,
        single_m_tile,
    );
    let name = kernel_name(dtype, group_size, &tile, nontemporal, spread, single_m_tile);
    let key = MainKey {
        dtype,
        group_size,
        tile,
        nontemporal,
        spread,
        single_m_tile,
    };
    let gx = ((n + bn - 1) / bn) * threads;
    let out_shape = if tile.split_k > 1 {
        vec![tile.split_k, m, n]
    } else {
        vec![m, n]
    };
    let out_dtype = if tile.split_k > 1 {
        Dtype::Float32
    } else {
        dtype
    };
    let x2 = x.reshape(&[m, k])?;
    let outputs = MAIN_KERNELS.with(|cell| -> Result<Vec<Array>> {
        let mut kernels = cell.borrow_mut();
        if !kernels.contains_key(&key) {
            let built = MetalKernel::new(
                &name,
                &["x", "w", "scales", "biases"],
                &["out"],
                &source,
                MetalKernelOptions {
                    header: header.to_owned(),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )
            .map_err(|error| error.to_string());
            kernels.insert(key, built);
        }
        let kernel = kernels
            .get(&key)
            .ok_or_else(|| Error::Format("a missing NAX Q4 kernel".into()))?
            .as_ref()
            .map_err(|error| Error::Format(format!("the NAX Q4 kernel {name}: {error}")))?;
        let outputs = [MetalKernelOutput {
            shape: out_shape.clone(),
            dtype: out_dtype,
        }];
        let template_args = vec![
            ("M".to_owned(), TemplateArg::Int(m)),
            ("K".to_owned(), TemplateArg::Int(k)),
            ("N".to_owned(), TemplateArg::Int(n)),
        ];
        // SAFETY: the geometry checks above bound every row and column read
        // and write, and the kernel writes every valid output element.
        Ok(unsafe {
            kernel.apply(
                &[&x2, weight, scales, biases],
                &outputs,
                (gx, gy, tile.split_k),
                (threads, 1, 1),
                MetalKernelApplyOptions {
                    template_args,
                    ..Default::default()
                },
            )?
        })
    })?;
    let raw = outputs
        .into_iter()
        .next()
        .ok_or_else(|| Error::Format("the NAX Q4 launch returned nothing".into()))?;
    let result = if tile.split_k > 1 {
        reduce(&raw, dtype, tile.split_k, m, n)?
    } else {
        raw
    };
    let mut full = shape[..shape.len() - 1].to_vec();
    full.push(n);
    Ok(result.reshape(&full)?)
}

fn reduce(raw: &Array, dtype: Dtype, split_k: i32, m: i32, n: i32) -> Result<Array> {
    let total = m * n;
    let vec4 = total % 4 == 0;
    let work = if vec4 { total / 4 } else { total };
    let threadgroups = (work + 255) / 256;
    let source = reduce_source(split_k, vec4);
    let dt_tag = if dtype == Dtype::Bfloat16 {
        "bf16"
    } else {
        "fp16"
    };
    let tag = if vec4 { "v4" } else { "s1" };
    let name = format!("mtplx_nax_q4_reduce_{dt_tag}_sk{split_k}_{tag}");
    let key = ReduceKey {
        dtype,
        split_k,
        vec4,
    };
    let outputs = REDUCE_KERNELS.with(|cell| -> Result<Vec<Array>> {
        let mut kernels = cell.borrow_mut();
        if !kernels.contains_key(&key) {
            let built = MetalKernel::new(
                &name,
                &["partials"],
                &["out"],
                &source,
                MetalKernelOptions {
                    header: include_str!("nax_q4/reduce_header.metal").to_owned(),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )
            .map_err(|error| error.to_string());
            kernels.insert(key, built);
        }
        let kernel = kernels
            .get(&key)
            .ok_or_else(|| Error::Format("a missing NAX Q4 reduce kernel".into()))?
            .as_ref()
            .map_err(|error| Error::Format(format!("the NAX Q4 reduce kernel {name}: {error}")))?;
        let outputs = [MetalKernelOutput {
            shape: vec![m, n],
            dtype,
        }];
        let template_args = vec![
            ("M".to_owned(), TemplateArg::Int(m)),
            ("N".to_owned(), TemplateArg::Int(n)),
        ];
        // SAFETY: every thread writes one distinct plane element, and the
        // work count bounds the grid to the plane.
        Ok(unsafe {
            kernel.apply(
                &[raw],
                &outputs,
                (threadgroups * 256, 1, 1),
                (256, 1, 1),
                MetalKernelApplyOptions {
                    template_args,
                    ..Default::default()
                },
            )?
        })
    })?;
    outputs
        .into_iter()
        .next()
        .ok_or_else(|| Error::Format("the NAX Q4 reduce launch returned nothing".into()))
}

fn reduce_source(split_k: i32, vec4: bool) -> String {
    let mut acc = if vec4 {
        "  float4 acc = p4[i64];\n".to_owned()
    } else {
        "  float acc = partials[i64];\n".to_owned()
    };
    for step in 1..split_k {
        if vec4 {
            let _ = writeln!(acc, "  acc += p4[i64 + stride * {step}u];");
        } else {
            let _ = writeln!(acc, "  acc += partials[i64 + stride * {step}u];");
        }
    }
    let body = if vec4 {
        format!(
            "  static_assert(256u < {THREAD_CEILING}u, \"M1 thread limit\");\n  const uint32_t idx = thread_position_in_grid.x;\n  constexpr uint32_t PLANE_V4 = (uint32_t(M) * uint32_t(N)) / 4u;\n  if (idx >= PLANE_V4) return;\n  const uint64_t i64 = uint64_t(idx);\n  const uint64_t stride = uint64_t(PLANE_V4);\n  const device float4* p4 = reinterpret_cast<const device float4*>(partials);\n{acc}  q4_store_vec4(out, i64, acc);\n"
        )
    } else {
        format!(
            "  static_assert(256u < {THREAD_CEILING}u, \"M1 thread limit\");\n  const uint32_t idx = thread_position_in_grid.x;\n  constexpr uint32_t PLANE = uint32_t(M) * uint32_t(N);\n  if (idx >= PLANE) return;\n  const uint64_t i64 = uint64_t(idx);\n  const uint64_t stride = uint64_t(PLANE);\n{acc}  q4_store_scalar(out, i64, acc);\n"
        )
    };
    body
}

fn header(dtype: Dtype, nontemporal: bool) -> Option<&'static str> {
    match (dtype, nontemporal) {
        (Dtype::Bfloat16, false) => Some(include_str!("nax_q4/bf16_cached.h.metal")),
        (Dtype::Bfloat16, true) => Some(include_str!("nax_q4/bf16_nontemporal.h.metal")),
        (Dtype::Float16, false) => Some(include_str!("nax_q4/fp16_cached.h.metal")),
        (Dtype::Float16, true) => Some(include_str!("nax_q4/fp16_nontemporal.h.metal")),
        _ => None,
    }
}

fn kernel_name(
    dtype: Dtype,
    group_size: i32,
    tile: &Tile,
    nontemporal: bool,
    spread: bool,
    single_m_tile: bool,
) -> String {
    let dt_tag = if dtype == Dtype::Bfloat16 {
        "bf16"
    } else {
        "fp16"
    };
    let nt_tag = if nontemporal { "nt" } else { "ca" };
    let sp_tag = if spread { "sp" } else { "ls" };
    let mt_tag = if single_m_tile { "m1" } else { "mg" };
    format!(
        "mtplx_nax_q4_{dt_tag}_g{group_size}_bm{}_s{}x{}_sk{}_{nt_tag}_{sp_tag}_{mt_tag}",
        tile.bm, tile.n_sgs, tile.sg_n, tile.split_k
    )
}

fn kernel_source(
    dtype: Dtype,
    group_size: i32,
    tile: &Tile,
    bn: i32,
    threads: i32,
    w_bufs: i32,
    tg_bytes: i32,
    spread: bool,
    single_m_tile: bool,
) -> String {
    let Tile {
        bm,
        n_sgs,
        sg_n,
        split_k,
    } = *tile;
    let io_t = if dtype == Dtype::Bfloat16 {
        "bfloat"
    } else {
        "half"
    };
    let w_passes = sg_n / 16;
    let g_expr = if group_size == 64 {
        "s_var".to_owned()
    } else {
        "((s_var << 1u) + h_idx)".to_owned()
    };
    let (k_bounds, out_write) = if split_k == 1 {
        (
            "  const uint32_t step_begin = 0u;\n  const uint32_t step_end = uint32_t(K) >> 6u;"
                .to_owned(),
            format!("out[uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = {io_t}(ct[i]);"),
        )
    } else {
        (
            format!(
                "\n  const uint32_t sk = threadgroup_position_in_grid.z;\n  constexpr uint32_t K_BLOCKS = uint32_t(K) >> 6u;\n  constexpr uint32_t KB_PER_SK = (K_BLOCKS + {split_k}u - 1u) / {split_k}u;\n  const uint32_t step_begin = min(K_BLOCKS, sk * KB_PER_SK);\n  const uint32_t step_end = min(K_BLOCKS, (sk + 1u) * KB_PER_SK);"
            ),
            "out[uint64_t(sk) * uint64_t(M) * uint64_t(N) + uint64_t(gm) * uint64_t(N) + uint64_t(gn)] = ct[i];".to_owned(),
        )
    };
    let spread_init = if spread {
        format!(
            "    const uint32_t tile_id = threadgroup_position_in_grid.x * {n_sgs}u + sg;\n    const uint32_t step_first = step_begin + uint32_t((uint64_t((tile_id * 40503u) & 0xFFFFu) * uint64_t(n_steps)) >> 16u);"
        )
    } else {
        "    const uint32_t step_first = step_begin;".to_owned()
    };
    let (a_probe, a_slice, gm_expr, m_guard) = if single_m_tile {
        (
            "a_dev.template slice<64, M>(0, 0)".to_owned(),
            "a_dev.template slice<64, M>(int(s_cur << 6u), 0)".to_owned(),
            "uint32_t(coord[1])".to_owned(),
            String::new(),
        )
    } else {
        (
            "a_dev.template slice<64, dynamic_extent>(0, int(m_tile))".to_owned(),
            "a_dev.template slice<64, dynamic_extent>(int(s_cur << 6u), int(m_tile))".to_owned(),
            "m_tile + uint32_t(coord[1])".to_owned(),
            "  if (m_tile >= uint32_t(M)) return;\n".to_owned(),
        )
    };
    let pro_w = prefetch("step_first", "    ", &g_expr, w_passes);
    let nxt_w = prefetch("s_next", "        ", &g_expr, w_passes);
    let loop_template = if w_bufs == 2 {
        LOOP_TEMPLATE_2
    } else {
        LOOP_TEMPLATE_1
    };
    let loop_body = loop_template
        .replace("$w_passes$", &w_passes.to_string())
        .replace("$nxt_w$", &nxt_w)
        .replace("$a_slice$", &a_slice);
    let parts: [(&str, String); 23] = [
        ("$threads$", threads.to_string()),
        ("$ceiling$", THREAD_CEILING.to_string()),
        ("$gs$", group_size.to_string()),
        ("$bn$", bn.to_string()),
        ("$bm$", bm.to_string()),
        ("$n_sgs$", n_sgs.to_string()),
        ("$w_bufs$", w_bufs.to_string()),
        ("$w_len$", (sg_n * 64).to_string()),
        ("$sg_n$", sg_n.to_string()),
        ("$w_passes$", w_passes.to_string()),
        ("$tg_bytes$", tg_bytes.to_string()),
        ("$max_tg$", MAX_TG_BYTES.to_string()),
        ("$io_t$", io_t.to_owned()),
        ("$tb_decl$", tb_decl(sg_n, w_bufs)),
        ("$wd4_decl$", wd4_decl(w_bufs)),
        ("$a_probe$", a_probe),
        ("$gm_expr$", gm_expr),
        ("$spread_init$", spread_init),
        ("$pro_w$", pro_w),
        ("$loop_body$", loop_body),
        ("$out_write$", out_write),
        ("$m_guard$", m_guard),
        ("$k_bounds$", k_bounds),
    ];
    let mut source = SOURCE_TEMPLATE.to_owned();
    for (key, value) in parts {
        source = source.replace(key, &value);
    }
    debug_assert!(!source.contains('$'), "an unfilled NAX Q4 placeholder");
    source
}

fn tb_decl(sg_n: i32, w_bufs: i32) -> String {
    let mut text = format!(
        "  auto tB0 = tensor<threadgroup half, extents<int, 64, {sg_n}>, tensor_inline>(\n      &tg.w[sg][0][0], extents<int, 64, {sg_n}>());"
    );
    if w_bufs == 2 {
        let _ = write!(
            text,
            "\n  auto tB1 = tensor<threadgroup half, extents<int, 64, {sg_n}>, tensor_inline>(\n      &tg.w[sg][1][0], extents<int, 64, {sg_n}>());"
        );
    }
    text
}

fn wd4_decl(w_bufs: i32) -> String {
    let mut text = "    threadgroup uint4* wd4_0 = reinterpret_cast<threadgroup uint4*>(\n        &tg.w[sg][0][r_local * 64u + h_idx * 32u]);".to_owned();
    if w_bufs == 2 {
        text.push_str("\n    threadgroup uint4* wd4_1 = reinterpret_cast<threadgroup uint4*>(\n        &tg.w[sg][1][r_local * 64u + h_idx * 32u]);");
    }
    text
}

fn prefetch(step_var: &str, indent: &str, g_expr: &str, w_passes: i32) -> String {
    let ge = g_expr.replace("s_var", step_var);
    let mut text = String::new();
    let _ = writeln!(text, "{indent}{{");
    let _ = writeln!(
        text,
        "{indent}  const uint64_t wk_off = uint64_t(({step_var} << 3u) + (h_idx << 2u));"
    );
    let _ = writeln!(text, "{indent}  const uint64_t g_off = uint64_t({ge});");
    let _ = writeln!(text, "{indent}  #pragma clang loop unroll(full)");
    let _ = writeln!(
        text,
        "{indent}  for (uint32_t p = 0u; p < {w_passes}u; ++p) {{"
    );
    let _ = writeln!(
        text,
        "{indent}    if (kAlignedN || (gn0 + p * 16u) < uint32_t(N)) {{"
    );
    let _ = writeln!(
        text,
        "{indent}      pw[p] = q4_load_w_u4(w + w_base0 + uint64_t(p) * W_ROW_STEP + wk_off);"
    );
    let _ = writeln!(
        text,
        "{indent}      const uint64_t sbo = sb_base0 + uint64_t(p) * SB_ROW_STEP + g_off;"
    );
    let _ = writeln!(text, "{indent}      psc[p] = half(scales[sbo]);");
    let _ = writeln!(text, "{indent}      pbi[p] = half(biases[sbo]);");
    let _ = writeln!(text, "{indent}    }} else {{");
    let _ = writeln!(text, "{indent}      pw[p] = uint4(0u);");
    let _ = writeln!(text, "{indent}      psc[p] = 0.0h;");
    let _ = writeln!(text, "{indent}      pbi[p] = 0.0h;");
    let _ = writeln!(text, "{indent}    }}");
    let _ = writeln!(text, "{indent}  }}");
    write!(text, "{indent}}}").expect("write to a string");
    text
}

const LOOP_TEMPLATE_1: &str = r#"    uint32_t s_cur = step_first;
    for (uint32_t walked = 0u; walked < n_steps; ++walked) {
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < $w_passes$u; ++p) {
        q4_unpack_32_half(pw[p], psc[p], pbi[p], wd4_0 + p * 128u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint32_t s_next = (s_cur + 1u < step_end) ? (s_cur + 1u) : step_begin;
      const bool has_next = (walked + 1u < n_steps);
      if (has_next) {
$nxt_w$
      }
      auto a_sl = $a_slice$;
      mm.run(a_sl, tB0, ct);
      if (has_next) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      s_cur = s_next;
    }"#;

const LOOP_TEMPLATE_2: &str = r#"    uint32_t s_cur = step_first;
    uint32_t buf = 0u;
    for (uint32_t walked = 0u; walked < n_steps; ++walked) {
      threadgroup uint4* wd4 = (buf == 0u) ? wd4_0 : wd4_1;
      #pragma clang loop unroll(full)
      for (uint32_t p = 0u; p < $w_passes$u; ++p) {
        q4_unpack_32_half(pw[p], psc[p], pbi[p], wd4 + p * 128u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint32_t s_next = (s_cur + 1u < step_end) ? (s_cur + 1u) : step_begin;
      const bool has_next = (walked + 1u < n_steps);
      if (has_next) {
$nxt_w$
      }
      auto a_sl = $a_slice$;
      if (buf == 0u) {
        mm.run(a_sl, tB0, ct);
      } else {
        mm.run(a_sl, tB1, ct);
      }
      buf ^= 1u;
      s_cur = s_next;
    }"#;

const SOURCE_TEMPLATE: &str = r#"
  static_assert(($threads$u <= 256u) && ($threads$u < $ceiling$u),
                "nax_q4_matmul exceeds threadgroup size ceiling");
  constexpr uint32_t NUM_GROUPS = uint32_t(K) / $gs$u;
  constexpr uint32_t PACKED_K = uint32_t(K) / 8u;
  constexpr uint64_t W_ROW_STEP = uint64_t(16u) * uint64_t(PACKED_K);
  constexpr uint64_t SB_ROW_STEP = uint64_t(16u) * uint64_t(NUM_GROUPS);
  constexpr bool kAlignedN = ((uint32_t(N) % $bn$u) == 0u);
  const uint32_t n_tile = threadgroup_position_in_grid.x * $bn$u;
  const uint32_t m_tile = threadgroup_position_in_grid.y * $bm$u;
  (void)m_tile;
  if (n_tile >= uint32_t(N)) return;
$m_guard$$k_bounds$

  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  struct alignas(16) TgMem {
    half w[$n_sgs$][$w_bufs$][$w_len$];
  };
  static_assert(sizeof(TgMem) == $tg_bytes$u, "nax_q4_matmul TgMem size drift");
  static_assert(sizeof(TgMem) <= $max_tg$u, "nax_q4_matmul TgMem exceeds 24 KiB");
  threadgroup TgMem tg;

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      $bm$, $sg_n$, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto a_dev = tensor<device $io_t$, extents<int, K, M>, tensor_inline>(
      const_cast<device $io_t$*>(x), extents<int, K, M>());
$tb_decl$
  auto a_probe = $a_probe$;
  auto ct = mm.get_destination_cooperative_tensor<decltype(a_probe), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
    if (ct.is_valid_element(i)) ct[i] = 0.0f;
  }

  if (step_begin < step_end) {
    const uint32_t r_local = lane >> 1u;
    const uint32_t h_idx = lane & 1u;
    const uint32_t gn0 = n_tile + sg * $sg_n$u + r_local;
    const uint64_t w_base0 = uint64_t(gn0) * uint64_t(PACKED_K);
    const uint64_t sb_base0 = uint64_t(gn0) * uint64_t(NUM_GROUPS);
$wd4_decl$
    const uint32_t n_steps = step_end - step_begin;
$spread_init$

    uint4 pw[$w_passes$];
    half psc[$w_passes$];
    half pbi[$w_passes$];

$pro_w$
$loop_body$
  }

  #pragma clang loop unroll(full)
  for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
    if (ct.is_valid_element(i)) {
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t gn = n_tile + sg * $sg_n$u + uint32_t(coord[0]);
      const uint32_t gm = $gm_expr$;
      if (gm < uint32_t(M) && (kAlignedN || gn < uint32_t(N))) {
        $out_write$
      }
    }
  }
"#;

/// The routing Python's `_quantized_linear_call` gives the block drafter's
/// 4-bit projections and draft head.
pub(crate) fn draft_forward(x: &Array, linear: &QuantizedLinear) -> Result<Option<Array>> {
    if !NaxQ4Draft::active() || !enabled() {
        return Ok(None);
    }
    if linear.bits != 4 || !SUPPORTED_GROUPS.contains(&linear.group_size) {
        return Ok(None);
    }
    let shape = x.shape();
    if shape.len() < 2 {
        return Ok(None);
    }
    let rows = rows_of(shape)?;
    let k = shape[shape.len() - 1];
    let n = linear.weight.shape()[0];
    let env_pinned = env::var(ENV_MIN_N).is_ok() || env::var(ENV_MIN_ROWS).is_ok();
    let (min_n, min_rows) = if env_pinned {
        (None, None)
    } else if drafter_wins(rows, k, n, x.dtype()) {
        (Some(n), None)
    } else {
        (None, Some(5.max(rows + 1)))
    };
    if !supported(
        x,
        &linear.weight,
        &linear.scales,
        Some(&linear.biases),
        linear.group_size,
        linear.bits,
        "affine",
        min_n,
        min_rows,
        None,
    ) {
        return Ok(None);
    }
    crate::launches::note("nax_q4.draft_forward");
    Ok(Some(matmul(
        x,
        &linear.weight,
        &linear.scales,
        &linear.biases,
        linear.group_size,
    )?))
}

#[cfg(test)]
mod tests {
    use mlx_rs::transforms::eval;
    use sha2::{Digest, Sha256};
    use std::path::Path;

    use super::*;

    fn hash(source: &str) -> String {
        let mut digest = Sha256::new();
        digest.update(source.as_bytes());
        format!("{:x}", digest.finalize())
    }

    fn dirty(count: usize, kind: u8) -> Vec<f32> {
        (0..count)
            .map(|i| {
                let i = i as u64;
                match kind {
                    0 => ((((i * 73 + 19) % 257) as i64 - 128) as f32) / 97.0,
                    1 => ((((i * 13 + 7) % 17) as i64 + 1) as f32) / 113.0,
                    _ => ((((i * 5 + 3) % 9) as i64 - 4) as f32) / 109.0,
                }
            })
            .collect()
    }

    fn words_for(n: usize, k: usize) -> Vec<u32> {
        let count = n * (k / 8);
        (0..count)
            .map(|word_index| {
                let mut state = (word_index as u32)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                let mut word = 0_u32;
                for nibble in 0..8 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let code = (state >> 28) & 0xF;
                    word |= code << (4 * nibble);
                }
                word
            })
            .collect()
    }

    fn as_array(values: &[f32], shape: &[i32], dtype: Dtype) -> Result<Array> {
        Ok(Array::from_slice(values, shape).as_dtype(dtype)?)
    }

    fn output_hash(out: &Array) -> Result<String> {
        let wide = out.as_dtype(Dtype::Float32)?.contiguous()?;
        eval([&wide])?;
        let mut digest = Sha256::new();
        for value in wide.as_slice::<f32>() {
            digest.update(value.to_le_bytes());
        }
        Ok(format!("{:x}", digest.finalize()))
    }

    fn case(
        m: usize,
        k: usize,
        n: usize,
        group_size: i32,
        dtype: Dtype,
        options: Options,
    ) -> Result<String> {
        let x = as_array(&dirty(m * k, 0), &[m as i32, k as i32], dtype)?;
        let weight = Array::from_slice(&words_for(n, k), &[n as i32, (k / 8) as i32]);
        let groups = k / usize::try_from(group_size).expect("positive group");
        let scales = as_array(&dirty(n * groups, 1), &[n as i32, groups as i32], dtype)?;
        let biases = as_array(&dirty(n * groups, 2), &[n as i32, groups as i32], dtype)?;
        let out = matmul_with(&x, &weight, &scales, &biases, group_size, options)?;
        output_hash(&out)
    }

    fn fixture_x(m: usize, k: usize) -> Vec<f32> {
        (0..m * k)
            .map(|i| {
                let i = i as u64;
                let raw = ((i.wrapping_mul(1_103_515_245).wrapping_add(12_345)) >> 16) & 0xFF;
                raw as f32 / 128.0 - 1.0
            })
            .collect()
    }

    fn fixture_words(n: usize, k: usize) -> Vec<u32> {
        let words = n * (k / 8);
        (0..words)
            .map(|word_index| {
                let mut value = (word_index as u64)
                    .wrapping_mul(8)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223);
                let mut word = 0_u32;
                for nibble in 0..8 {
                    let code = ((value >> 24) & 0xF) as u32;
                    word |= code << (4 * nibble);
                    value = value.wrapping_add(1_664_525);
                }
                word
            })
            .collect()
    }

    fn fixture_groups(n: usize, k: usize, group_size: i32, scales: bool) -> Vec<f32> {
        let groups = n * (k / usize::try_from(group_size).expect("positive group"));
        (0..groups)
            .map(|g| {
                let g = g as u64;
                if scales {
                    let raw = (g.wrapping_mul(22_695_477).wrapping_add(1) >> 16) & 0xF;
                    (16 + raw) as f32 / 1024.0
                } else {
                    let raw = ((g.wrapping_mul(69_069).wrapping_add(1) >> 20) & 0xF) as i64;
                    (raw - 8) as f32 / 512.0
                }
            })
            .collect()
    }

    fn fixture_case(name: &str) -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/nax-q4-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let document: serde_json::Value = serde_json::from_str(&text).expect("fixture JSON");
        document["cases"]
            .as_array()
            .expect("fixture cases")
            .iter()
            .find(|case| case["name"] == name)
            .unwrap_or_else(|| panic!("fixture case {name}"))
            .clone()
    }

    fn fixture_output(case: &serde_json::Value, options: Options) -> Result<String> {
        let m = usize::try_from(case["M"].as_i64().expect("M")).expect("M fits");
        let k = usize::try_from(case["K"].as_i64().expect("K")).expect("K fits");
        let n = usize::try_from(case["N"].as_i64().expect("N")).expect("N fits");
        let group_size =
            i32::try_from(case["group_size"].as_i64().expect("group")).expect("group fits");
        let dtype = match case["dtype"].as_str().expect("dtype") {
            "bfloat16" => Dtype::Bfloat16,
            "float16" => Dtype::Float16,
            other => panic!("fixture dtype {other}"),
        };
        let x = as_array(&fixture_x(m, k), &[m as i32, k as i32], dtype)?;
        let weight = Array::from_slice(&fixture_words(n, k), &[n as i32, (k / 8) as i32]);
        let groups = k / usize::try_from(group_size).expect("positive group");
        let scales = as_array(
            &fixture_groups(n, k, group_size, true),
            &[n as i32, groups as i32],
            dtype,
        )?;
        let biases = as_array(
            &fixture_groups(n, k, group_size, false),
            &[n as i32, groups as i32],
            dtype,
        )?;
        let out = matmul_with(&x, &weight, &scales, &biases, group_size, options)?;
        output_hash(&out)
    }

    fn fixture_options(case: &serde_json::Value) -> Options {
        let mut options = Options::default();
        if let Some(values) = case["tile_override"].as_array() {
            options.tile_override = Some((
                i32::try_from(values[0].as_i64().expect("n_sgs")).expect("n_sgs fits"),
                i32::try_from(values[1].as_i64().expect("sg_n")).expect("sg_n fits"),
                i32::try_from(values[2].as_i64().expect("split_k")).expect("split_k fits"),
            ));
        } else if case["env"].get("MTPLX_NAX_NARROW_TILES").is_some() {
            let selector = &case["selector"];
            options.tile_override = Some((
                i32::try_from(selector["n_sgs"].as_i64().expect("n_sgs")).expect("n_sgs fits"),
                i32::try_from(selector["sg_n"].as_i64().expect("sg_n")).expect("sg_n fits"),
                i32::try_from(selector["split_k"].as_i64().expect("split_k"))
                    .expect("split_k fits"),
            ));
        }
        if let Some(value) = case["kwargs"]
            .get("nontemporal_w")
            .and_then(|value| value.as_bool())
        {
            options.nontemporal_w = Some(value);
        }
        if let Some(value) = case["kwargs"]
            .get("k_spread")
            .and_then(|value| value.as_bool())
        {
            options.k_spread = Some(value);
        }
        options
    }

    #[test]
    fn production_geometry_is_selected_on_this_gpu() {
        let gpu = gpu_cores();
        let tile = |m, n, k| select_tile(m, n, k, Some(false), Some(40), true);
        assert_eq!(
            tile(7, 65_536, 2048),
            Tile {
                bm: 8,
                n_sgs: 4,
                sg_n: 32,
                split_k: 1
            }
        );
        assert_eq!(tile(7, 12_288, 2048).n_sgs, 4);
        // The single-simdgroup tile only where the 80-core class is detected.
        assert_eq!(
            select_tile(7, 12_288, 2048, Some(false), Some(80), true),
            Tile {
                bm: 8,
                n_sgs: 1,
                sg_n: 32,
                split_k: 1
            }
        );
        assert_eq!(tile(7, 65_536, 2048).n_sgs, 4, "cores {gpu}");
    }

    #[test]
    fn narrow_tiles_use_half_height_and_split_k() {
        let tile = |m, n, k| select_tile(m, n, k, Some(true), Some(40), true);
        assert_eq!(
            tile(7, 12_288, 2048),
            Tile {
                bm: 8,
                n_sgs: 8,
                sg_n: 16,
                split_k: 1
            }
        );
        assert_eq!(tile(7, 2_048, 6_144).split_k, 4);
        assert_eq!(
            tile(7, 512, 6_144),
            Tile {
                bm: 8,
                n_sgs: 2,
                sg_n: 16,
                split_k: 8
            }
        );
        assert_eq!(
            tile(9, 12_288, 2048),
            Tile {
                bm: 16,
                n_sgs: 4,
                sg_n: 32,
                split_k: 1
            }
        );
    }

    #[test]
    fn the_draft_fence_matches_production() {
        let bf16 = Dtype::Bfloat16;
        assert!(!drafter_wins(4, 2048, 65_536, bf16));
        assert!(drafter_wins(5, 2048, 65_536, bf16));
        assert!(drafter_wins(5, 2048, 8_192, bf16));
        assert!(!drafter_wins(5, 10_240, 2_048, bf16));
        assert!(drafter_wins(6, 6_144, 2_048, bf16));
        assert!(!drafter_wins(5, 2_048, 512, bf16));
        assert!(drafter_wins(7, 2_048, 512, bf16));
        assert!(!drafter_wins(7, 2_048, 2_560, bf16));
        assert!(!drafter_wins(17, 2048, 65_536, bf16));
    }

    #[test]
    fn generated_sources_match_productions_generator() {
        let cases = [
            (
                "bf16 base",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 4,
                    sg_n: 32,
                    split_k: 1,
                },
                false,
                true,
                true,
                "55718636d5a8555692555f16c7a1c0c87dad4ada73aeef958891beaea9f0e86e",
            ),
            (
                "fp16 base",
                Dtype::Float16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 4,
                    sg_n: 32,
                    split_k: 1,
                },
                false,
                true,
                true,
                "1c3b80b5f630a54387cee9cfd70844337eceb1ab357c2cc8c863647a07e99e02",
            ),
            (
                "bf16 no spread",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 4,
                    sg_n: 32,
                    split_k: 1,
                },
                false,
                false,
                true,
                "49479f7d78a93672e2119e32b0d34ba7d8d604ae6faa9373114c4bb5e09db8e6",
            ),
            (
                "bf16 split 4",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 4,
                    sg_n: 32,
                    split_k: 4,
                },
                false,
                true,
                true,
                "bd64389532de214f2b07de9c4ffd0f26f292122746a90f9e9347bc7619c79897",
            ),
            (
                "bf16 many M tiles",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 16,
                    n_sgs: 4,
                    sg_n: 32,
                    split_k: 1,
                },
                false,
                true,
                false,
                "9f99e4e784e9c3e871a5aadd6e25aad9cb4d67e70a3a6bab8309b8dd9694b991",
            ),
            (
                "bf16 single simdgroup",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 1,
                    sg_n: 32,
                    split_k: 1,
                },
                false,
                true,
                true,
                "9957443359ca3fd0df5297adf89f51c09e18b0fca15dbe363eca566c9cd93693",
            ),
            (
                "bf16 narrow 4x16",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 4,
                    sg_n: 16,
                    split_k: 1,
                },
                false,
                true,
                true,
                "5ed056ff0f84c86f85917e0f65ac059b88981cb0bf0ba4867477cc3b13073d27",
            ),
            (
                "bf16 narrow 8x16",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 8,
                    sg_n: 16,
                    split_k: 1,
                },
                false,
                true,
                true,
                "90d5684d82fe7f6bff7032ccce02f6e3fcc8a65ec4d6bf919ee04637d0d52a1d",
            ),
            (
                "bf16 narrow split 8",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 2,
                    sg_n: 16,
                    split_k: 8,
                },
                false,
                true,
                true,
                "f8ae95e531cec3fec7121e85a89aee4b1904d316eb529340e18580c174eec6bb",
            ),
            (
                "bf16 narrow split 4",
                Dtype::Bfloat16,
                64,
                Tile {
                    bm: 8,
                    n_sgs: 4,
                    sg_n: 16,
                    split_k: 4,
                },
                false,
                true,
                true,
                "62bf58208916cd5deb5d42ec6639b6ad725b8e983176d653a38c66a5a1c89c45",
            ),
        ];
        for (label, dtype, gs, tile, nt, spread, single, expected) in cases {
            let bn = tile.n_sgs * tile.sg_n;
            let threads = tile.n_sgs * 32;
            let w_bufs = if bn <= 64 { 2 } else { 1 };
            let tg_bytes = tile.n_sgs * w_bufs * tile.sg_n * 64 * 2;
            let _ = nt;
            let source = kernel_source(
                dtype, gs, &tile, bn, threads, w_bufs, tg_bytes, spread, single,
            );
            assert_eq!(hash(&source), expected, "{label}");
        }
    }

    #[test]
    fn nax_q4_matches_production_numerics() -> Result<()> {
        let cases = [
            (
                "bf16 base",
                case(7, 1024, 512, 64, Dtype::Bfloat16, Options::default())?,
                "9ab4b4a3fe6f87b92f4469dac575fa867af4587d827edfdf34b6815b3315c312",
            ),
            (
                "bf16 tail N",
                case(7, 1024, 1000, 64, Dtype::Bfloat16, Options::default())?,
                "8d3f54a63ae6d9cb79b9d3b30c6638a7b50aaa5263a714a2595d5dea554c19c1",
            ),
            (
                "fp16 group 32",
                case(6, 1024, 512, 32, Dtype::Float16, Options::default())?,
                "e36df4e8aeb43b9c83b1bb1f2a4148d2a9b4e28c9b641e95e15ad527fdf0cbde",
            ),
            (
                "forced nontemporal",
                case(
                    7,
                    1024,
                    512,
                    64,
                    Dtype::Bfloat16,
                    Options {
                        nontemporal_w: Some(true),
                        ..Default::default()
                    },
                )?,
                "9ab4b4a3fe6f87b92f4469dac575fa867af4587d827edfdf34b6815b3315c312",
            ),
            (
                "split K 4",
                case(
                    7,
                    1024,
                    512,
                    64,
                    Dtype::Bfloat16,
                    Options {
                        tile_override: Some((4, 32, 4)),
                        ..Default::default()
                    },
                )?,
                "e318ee11a4add28978720aa8882e6af47848bd16af6e7656879292fe43bc5788",
            ),
            (
                "no K spread",
                case(
                    7,
                    1024,
                    512,
                    64,
                    Dtype::Bfloat16,
                    Options {
                        k_spread: Some(false),
                        ..Default::default()
                    },
                )?,
                "e318ee11a4add28978720aa8882e6af47848bd16af6e7656879292fe43bc5788",
            ),
            (
                "single simdgroup",
                case(
                    7,
                    1024,
                    512,
                    64,
                    Dtype::Bfloat16,
                    Options {
                        tile_override: Some((1, 32, 1)),
                        ..Default::default()
                    },
                )?,
                "9ab4b4a3fe6f87b92f4469dac575fa867af4587d827edfdf34b6815b3315c312",
            ),
            (
                "many M tiles",
                case(17, 64, 64, 64, Dtype::Bfloat16, Options::default())?,
                "b45d7f00bf6847509c8788155cf8b599195f1d08a59fa9434ab0aab9edf3a9ac",
            ),
        ];
        for (label, got, expected) in cases {
            assert_eq!(got, expected, "{label}");
        }
        Ok(())
    }

    #[test]
    fn the_real_draft_shapes_match_productions_fixture() -> Result<()> {
        let names = [
            "kv_fused_512x2048-M7-bf16-g64",
            "down_2048x6144-M7-bf16-g64",
            "fc_2048x10240-M7-bf16-g64",
            "gu_fused_12288x2048-M7-bf16-g64",
            "compact_head_65536x2048-M7-bf16-g64",
        ];
        for name in names {
            let case = fixture_case(name);
            assert_eq!(
                fixture_output(&case, Options::default())?,
                case["output"]["sha256_f32"].as_str().expect("sha256_f32"),
                "{name}"
            );
        }
        Ok(())
    }

    #[test]
    fn narrow_split_and_full_vocab_kernel_variants_match_production() -> Result<()> {
        let names = [
            "narrow_boundary_n1024x4096-M5-bf16-g64-narrow",
            "split8_tail_n1001x4096-M5-bf16-g64-narrow",
            "split4_down_2048x6144-M5-fp16-g64-narrow",
            "override_split4_down_2048x6144-M6-bf16-g64-ovr4x32x4",
            "override_bn64_fullvocab_m4-M4-bf16-g64-ovr2x32x1-nt-ls",
        ];
        for name in names {
            let case = fixture_case(name);
            let options = fixture_options(&case);
            assert_eq!(
                fixture_output(&case, options)?,
                case["output"]["sha256_f32"].as_str().expect("sha256_f32"),
                "{name}"
            );
        }
        Ok(())
    }
}
