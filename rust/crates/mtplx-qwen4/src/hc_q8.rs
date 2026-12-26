//! S-Mode's 8-bit hyper-connection verify read (lossy, off by default).
//!
//! This is `mtplx/kernels/hc_verify_read_q8.py`: the `GatedResidual` read of a
//! verify forward with its three mixer projections in 8 bits. At load,
//! `prepare_q8_verify_pack` quantizes `w1 = [down; inject]` and `w2 = up` with
//! `mx.quantize` (affine, groups of 64, 8 bits) into a [`Pack`]; the module's
//! bf16 weights stay for prefill and one-token decode. A read then runs
//! Python's Metal source through [`MetalKernel`], byte for byte
//! (`hc_q8/*.metal`), routed by rows in all as `_resolve_q8_route` routes them:
//!
//! - **1 or 2 rows, two launches:** `fused_pending_norm_q8_proj` (the pending
//!   write, the grouped RMS norm and the down and inject projections, by the
//!   norm's linearity) and `fused_up_mix_q8` (the up projection, the gate and
//!   the stream mean).
//! - **3 to 6 rows (every width from 3 without tensor units), three:** `norm`
//!   (with the pending write), `down` (with the inject rows), `up`.
//! - **7 and 8 rows with tensor units, three:** `norm`, `down`, `nax_up`.
//! - **9 to 16 rows with tensor units, four:** `norm`, `nax_down` (split over
//!   K), `nax_reduce` (the split sum and the gates), `nax_up`.
//!
//! A read returns the mixed input `[.., hidden]`, the inject gates
//! `2 * sigmoid(logits / hc)` `[.., hc]` (a layer's read; the final mixer has
//! none) and, when the block before hands its write over as [`Pending`]
//! (`block_out [.., hidden]`, `inject [.., hc]`), the written streams: each
//! value `T(x + T(block_out * inject))`, the stock write's bits, read again by
//! the same pass that writes it.
//!
//! Every launch is Python's (kernel, grid, threadgroup, template, outputs),
//! the pack equals Python's on the same weights, and every output equals
//! Python's bit for bit on the same inputs (the tests against
//! `tools/parity/hc-verify-q8-ref.json`). Against the bf16 read the lane is
//! class C: the weights carry 8 bits and the kernels sum in their own order.
//!
//! **Where it serves.** Python packs every dense `GatedResidual` when
//! `MTPLX_QWEN4_HC_VERIFY_Q8=1` (`install_qwen4_fixed_verify_route`), and
//! their verify reads take this lane. The port builds packs for the trunk's
//! layers and its final mixer, and serves a forward that captures for a commit
//! (`Cache::set_capture`, which every MTP, block-drafter and lanes verify
//! sets) of 2 to 16 rows in all: each layer's two reads, the attention
//! block's write folded into the expert read, and the final mixer's read.
//! Prefill, one-token decode, batched one-token decode and the MTP head keep
//! the bf16 read. Python also folds each layer's last write into the next
//! layer's first read (deferred combine); the port writes it.
//!
//! **Not row-stable.** A greedy verify under [`mtplx_mlx::RowStable`] is
//! built so that each verify row equals the one-token decode of its token,
//! bit for bit. This lane computes a verify row in 8 bits and a one-token
//! decode stays bf16, so with the switch on that guarantee is gone: a verify
//! row is no longer its token's one-token row, greedy speculation may part
//! from plain greedy decode, and a row's bits also depend on how many rows
//! the verify has (each width takes its own kernels). With the switch off the
//! lane builds nothing and every forward is the stock one.
//!
//! **Switches** (Python's names): `MTPLX_QWEN4_HC_VERIFY_Q8` (on only for
//! `1`, `true`, `yes` or `on`; unset or anything else is off), read once at
//! load; and the route overrides, read once: `MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH`
//! (set, two launches when true and the portable three when false, at every
//! width), `MTPLX_HC_Q8_NAX` (false keeps the NAX kernels out),
//! `MTPLX_HC_Q8_NAX_MIN_ROWS`, `MTPLX_HC_Q8_NR2_MAX_ROWS` and
//! `MTPLX_QWEN4_HC_VERIFY_Q8_NR`. Python raises on a word it does not know;
//! the port reads one as unset.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::{QuantizationMode, QuantizeOptions, concatenate, quantize};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{Ternary, cached_compile, tensor_units};

use crate::{Error, Result};

/// The switch (`ENV_OPT_IN`).
pub const SWITCH: &str = "MTPLX_QWEN4_HC_VERIFY_Q8";
/// `ENV_2LAUNCH`.
const TWO_LAUNCH_ENV: &str = "MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH";
/// `ENV_NAX`.
const NAX_ENV: &str = "MTPLX_HC_Q8_NAX";
/// `ENV_NAX_MIN_ROWS`.
const NAX_MIN_ROWS_ENV: &str = "MTPLX_HC_Q8_NAX_MIN_ROWS";
/// `ENV_NR2_MAX_ROWS`.
const NR2_MAX_ROWS_ENV: &str = "MTPLX_HC_Q8_NR2_MAX_ROWS";
/// `_fused_l1_nr`'s override.
const NR_ENV: &str = "MTPLX_QWEN4_HC_VERIFY_Q8_NR";

/// The fewest rows the kernels serve.
pub const MIN_ROWS: i32 = 1;
/// The most rows the kernels serve.
pub const MAX_ROWS: i32 = 16;
/// The fewest rows the port serves: a verify forward has two or more.
pub const MIN_VERIFY_ROWS: i32 = 2;
/// Values per quantization group.
pub const GROUP_SIZE: i32 = 64;
/// Bits per weight.
pub const BITS: i32 = 8;
/// `SUPPORTED_HC`.
const SUPPORTED_HC: [i32; 3] = [2, 4, 8];
const DEFAULT_NR2_MAX_ROWS: i32 = 8;
const DEFAULT_2LAUNCH_MAX_ROWS: i32 = 2;
const DEFAULT_NAX_UP_MIN_ROWS: i32 = 7;
const DEFAULT_NAX_MIN_ROWS: i32 = 9;
/// `_NORM_THREADS`: four simdgroups, eight values a thread.
const NORM_THREADS: i32 = 128;
/// `_DOWN_SG_PER_TG`.
const DOWN_SG_PER_TG: i32 = 4;
/// `_NAX_MAX_TG_THREADS` and `_NAX_MAX_TG_BYTES`.
const NAX_MAX_TG_THREADS: i32 = 256;
const NAX_MAX_TG_BYTES: i32 = 24_576;
/// `_fused_l2_lanes_per_col`: four lanes a column at every width.
const FUSED_L2_LANES_PER_COL: i32 = 4;
/// `red_threads` of the NAX reduce launch.
const REDUCE_THREADS: i32 = 128;

const HEADER: &str = include_str!("hc_q8/header.metal");
const NAX_HEADER: &str = include_str!("hc_q8/nax_header.metal");
const FUSED_L1_SOURCE: &str = include_str!("hc_q8/fused_l1.metal");
const FUSED_L2_SOURCE: &str = include_str!("hc_q8/fused_l2.metal");
const NORM_SOURCE: &str = include_str!("hc_q8/norm.metal");
const DOWN_SOURCE: &str = include_str!("hc_q8/down.metal");
const UP_SOURCE: &str = include_str!("hc_q8/up.metal");
const NAX_DOWN_SOURCE: &str = include_str!("hc_q8/nax_down.metal");
const NAX_REDUCE_SOURCE: &str = include_str!("hc_q8/nax_reduce.metal");
const NAX_UP_SOURCE: &str = include_str!("hc_q8/nax_up.metal");

/// The words that turn the lane on.
const ON: [&str; 4] = ["1", "true", "yes", "on"];
/// `ENV_TRUE_VALUES` and `ENV_FALSE_VALUES` of `env_bool`, for the route
/// overrides.
const TRUE_WORDS: [&str; 6] = ["1", "true", "yes", "on", "enable", "enabled"];
const FALSE_WORDS: [&str; 6] = ["0", "false", "no", "off", "disable", "disabled"];

static READS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static PACKS: AtomicU64 = AtomicU64::new(0);

/// What the lane has done in this process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Reads (a layer's or the final mixer's) the lane served.
    pub reads: u64,
    /// Verify reads of a module with a pack that kept the bf16 read (rows,
    /// dtypes or a pending write the kernels do not take).
    pub fallbacks: u64,
    /// Packs built.
    pub packs: u64,
}

/// The lane's counts so far.
pub fn counts() -> Counts {
    Counts {
        reads: READS.load(Ordering::Relaxed),
        fallbacks: FALLBACKS.load(Ordering::Relaxed),
        packs: PACKS.load(Ordering::Relaxed),
    }
}

/// Count one verify read the lane did not serve.
pub(crate) fn note_fallback() {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
}

/// Whether the switch is on: [`SWITCH`] read once, on only for `1`, `true`,
/// `yes` or `on`.
pub fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| switched_on(std::env::var(SWITCH).ok().as_deref()))
}

/// Whether `value` of [`SWITCH`] turns the lane on.
fn switched_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| ON.contains(&v.trim().to_lowercase().as_str()))
}

/// How a read's kernels are routed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// `fused_pending_norm_q8_proj`, `fused_up_mix_q8`.
    Fused,
    /// `norm`, `down`, `up`.
    Portable,
    /// `norm`, `down`, `nax_up` (tensor units).
    NaxUp,
    /// `norm`, `nax_down`, `nax_reduce`, `nax_up` (tensor units).
    Nax,
}

impl Route {
    /// The launches of one read (`hc_verify_q8_dispatch_count`).
    #[must_use]
    pub const fn launches(self) -> usize {
        match self {
            Self::Fused => 2,
            Self::Portable | Self::NaxUp => 3,
            Self::Nax => 4,
        }
    }

    /// Whether the route takes a NAX kernel (tensor units only).
    #[must_use]
    pub const fn needs_tensor_units(self) -> bool {
        matches!(self, Self::NaxUp | Self::Nax)
    }
}

/// How the lane routes a read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// `MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH` when set to a known word: two
    /// launches (`true`) or the portable three (`false`) at every width.
    pub two_launch: Option<bool>,
    /// `hc_verify_q8_nax_enabled`: tensor units, and `MTPLX_HC_Q8_NAX` not
    /// false.
    pub nax: bool,
    /// `hc_verify_q8_nax_min_rows`, in `1..=17`.
    pub nax_min_rows: i32,
    /// `hc_verify_q8_nr2_max_rows`, in `0..=16`.
    pub nr2_max_rows: i32,
    /// `MTPLX_QWEN4_HC_VERIFY_Q8_NR` when it is 1, 2 or 4.
    pub nr: Option<i32>,
}

impl Settings {
    /// Python's routing with no override set, on a GPU with tensor units or
    /// not.
    #[must_use]
    pub const fn defaults(tensor_units: bool) -> Self {
        Self {
            two_launch: None,
            nax: tensor_units,
            nax_min_rows: DEFAULT_NAX_MIN_ROWS,
            nr2_max_rows: DEFAULT_NR2_MAX_ROWS,
            nr: None,
        }
    }

    /// `_resolve_q8_route(rows)`.
    #[must_use]
    pub const fn route(&self, rows: i32) -> Route {
        if let Some(two) = self.two_launch {
            return if two { Route::Fused } else { Route::Portable };
        }
        if self.nax {
            if rows >= self.nax_min_rows {
                return Route::Nax;
            }
            if self.nax_min_rows <= MAX_ROWS && rows >= DEFAULT_NAX_UP_MIN_ROWS {
                return Route::NaxUp;
            }
        }
        if rows <= DEFAULT_2LAUNCH_MAX_ROWS {
            Route::Fused
        } else {
            Route::Portable
        }
    }

    /// `_fused_l1_nr(rows)`: output rows per threadgroup of the first fused
    /// launch.
    const fn nr(&self, rows: i32) -> i32 {
        match self.nr {
            Some(nr) => nr,
            None if rows <= self.nr2_max_rows => 2,
            None => 1,
        }
    }

    /// `_down_unroll2(rows)`.
    const fn unroll2(&self, rows: i32) -> bool {
        rows <= self.nr2_max_rows
    }
}

/// The lane's routing from the environment, read once.
pub fn settings() -> Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let var = |name: &str| std::env::var(name).ok();
        settings_of(
            var(TWO_LAUNCH_ENV).as_deref(),
            var(NAX_ENV).as_deref(),
            var(NAX_MIN_ROWS_ENV).as_deref(),
            var(NR2_MAX_ROWS_ENV).as_deref(),
            var(NR_ENV).as_deref(),
            tensor_units(),
        )
    })
}

/// A switch's word, trimmed and lowercased; `None` when unset or empty.
fn word(value: Option<&str>) -> Option<String> {
    value
        .map(|v| v.trim().to_lowercase())
        .filter(|v| !v.is_empty())
}

/// An integer switch clamped to `low..=high`; `default` when unset or not a
/// number.
fn clamped(value: Option<&str>, default: i32, low: i32, high: i32) -> i32 {
    word(value)
        .and_then(|v| v.parse::<i32>().ok())
        .map_or(default, |v| v.clamp(low, high))
}

/// [`settings`] for these switch values.
fn settings_of(
    two_launch: Option<&str>,
    nax: Option<&str>,
    nax_min_rows: Option<&str>,
    nr2_max_rows: Option<&str>,
    nr: Option<&str>,
    tensor_units: bool,
) -> Settings {
    let two_launch = word(two_launch).and_then(|v| {
        if TRUE_WORDS.contains(&v.as_str()) {
            Some(true)
        } else if FALSE_WORDS.contains(&v.as_str()) {
            Some(false)
        } else {
            None
        }
    });
    let nax = tensor_units && !word(nax).is_some_and(|v| FALSE_WORDS.contains(&v.as_str()));
    let nr = nr
        .map(str::trim)
        .filter(|v| ["1", "2", "4"].contains(v))
        .and_then(|v| v.parse::<i32>().ok());
    Settings {
        two_launch,
        nax,
        nax_min_rows: clamped(nax_min_rows, DEFAULT_NAX_MIN_ROWS, MIN_ROWS, MAX_ROWS + 1),
        nr2_max_rows: clamped(nr2_max_rows, DEFAULT_NR2_MAX_ROWS, 0, MAX_ROWS),
        nr,
    }
}

/// A read's sizes: `hc` streams of `hidden`, a `lowrank`-wide mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Streams.
    pub hc: i32,
    /// Features per stream.
    pub hidden: i32,
    /// The down projection's width.
    pub lowrank: i32,
}

impl Geometry {
    /// `hc * hidden`.
    #[must_use]
    pub const fn hcd(&self) -> i32 {
        self.hc * self.hidden
    }

    /// `hc_verify_q8_supported`: two, four or eight streams, widths in whole
    /// groups, 1 to 16 rows, bf16 or f16.
    #[must_use]
    pub fn supported(&self, rows: i32, dtype: Dtype) -> bool {
        SUPPORTED_HC.contains(&self.hc)
            && self.hidden > 0
            && self.hidden % GROUP_SIZE == 0
            && self.lowrank > 0
            && self.lowrank % GROUP_SIZE == 0
            && (MIN_ROWS..=MAX_ROWS).contains(&rows)
            && matches!(dtype, Dtype::Bfloat16 | Dtype::Float16)
    }

    /// Output rows of the down launch: the mixer's, then the inject rows.
    const fn n_total(&self, inject: bool) -> i32 {
        self.lowrank + if inject { self.hc } else { 0 }
    }
}

/// A module's 8-bit pack: `prepare_q8_verify_pack`'s six arrays.
pub struct Pack {
    /// `[down; inject]` codes `[lowrank (+ hc), hcd / 4]`, uint32.
    pub w1_q: Array,
    /// Their scales `[.., hcd / 64]`.
    pub w1_s: Array,
    /// Their biases.
    pub w1_b: Array,
    /// `up` codes `[hcd, lowrank / 4]`, uint32.
    pub w2_q: Array,
    /// Their scales.
    pub w2_s: Array,
    /// Their biases.
    pub w2_b: Array,
    /// The sizes it serves.
    pub geometry: Geometry,
    /// Whether `w1` holds the inject rows.
    pub with_inject: bool,
}

/// `mx.quantize(weight, group_size=64, bits=8)`.
fn quantize8(weight: &Array) -> Result<(Array, Array, Array)> {
    let (codes, scales, biases) = quantize(
        weight,
        QuantizeOptions {
            mode: QuantizationMode::Affine,
            group_size: Some(GROUP_SIZE),
            bits: Some(BITS),
        },
    )?;
    let biases =
        biases.ok_or_else(|| Error::Config("affine quantization without biases".into()))?;
    Ok((codes, scales, biases))
}

impl Pack {
    /// Whether a module of these sizes and weight dtype gets a pack
    /// (`prepare_q8_verify_pack` asks `hc_verify_q8_supported` at one row).
    #[must_use]
    pub fn admits(geometry: Geometry, dtype: Dtype) -> bool {
        geometry.supported(MIN_ROWS, dtype)
    }

    /// `prepare_q8_verify_pack` of dense `down` (`[lowrank, hc * hidden]`),
    /// `inject` (`[hc, hc * hidden]`, a layer's read; `None` for the final
    /// mixer) and `up` (`[hc * hidden, lowrank]`), all of one dtype:
    /// `mx.quantize(concat([down, inject]))` and `mx.quantize(up)`, evaluated.
    ///
    /// # Errors
    ///
    /// Fails for shapes or dtypes the kernels do not serve, or when MLX fails.
    pub fn quantize(down: &Array, inject: Option<&Array>, up: &Array, hc: i32) -> Result<Self> {
        let dtype = down.dtype();
        let [lowrank, hcd] = *down.shape() else {
            return Err(Error::Config(format!(
                "a q8 pack's down weight of shape {:?}",
                down.shape()
            )));
        };
        if hc <= 0 || hcd % hc != 0 {
            return Err(Error::Config(format!(
                "a q8 pack of {hc} streams over {hcd}"
            )));
        }
        let geometry = Geometry {
            hc,
            hidden: hcd / hc,
            lowrank,
        };
        if !Self::admits(geometry, dtype) {
            return Err(Error::Unsupported(format!(
                "a q8 verify pack for {geometry:?} in {dtype:?}"
            )));
        }
        if up.shape() != [hcd, lowrank] || up.dtype() != dtype {
            return Err(Error::Config(format!(
                "a q8 pack's up weight {:?} {:?} for down {:?} {dtype:?}",
                up.shape(),
                up.dtype(),
                down.shape()
            )));
        }
        let w1 = match inject {
            Some(inject) => {
                if inject.shape() != [hc, hcd] || inject.dtype() != dtype {
                    return Err(Error::Config(format!(
                        "a q8 pack's inject weight {:?} {:?}",
                        inject.shape(),
                        inject.dtype()
                    )));
                }
                concatenate(&[down, inject], 0)?
            }
            None => down.clone(),
        };
        let (w1_q, w1_s, w1_b) = quantize8(&w1)?;
        let (w2_q, w2_s, w2_b) = quantize8(up)?;
        eval([&w1_q, &w1_s, &w1_b, &w2_q, &w2_s, &w2_b])?;
        PACKS.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            w1_q,
            w1_s,
            w1_b,
            w2_q,
            w2_s,
            w2_b,
            geometry,
            with_inject: inject.is_some(),
        })
    }

    /// The pack's arrays, in Python's order.
    #[must_use]
    pub fn arrays(&self) -> [&Array; 6] {
        [
            &self.w1_q, &self.w1_s, &self.w1_b, &self.w2_q, &self.w2_s, &self.w2_b,
        ]
    }

    /// Whether the pack serves a read of `rows` rows in all of streams of
    /// `dtype` (the scales are in the stream dtype).
    #[must_use]
    pub fn serves(&self, rows: i32, dtype: Dtype) -> bool {
        self.geometry.supported(rows, dtype)
            && self.w1_s.dtype() == dtype
            && self.w2_s.dtype() == dtype
    }
}

/// `_eps_literal`: the float32 epsilon as Python's `format(x, ".9e")` writes
/// it, then `f`.
pub(crate) fn eps_literal(eps: f64) -> String {
    let narrow = f64::from(mtplx_mlx::narrow(eps));
    let text = format!("{narrow:.9e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}f", exponent.unsigned_abs())
}

/// `1.0 / hc` as Python's `repr` writes it, then `f` (exact for 2, 4, 8).
pub(crate) fn inv_hc_literal(hc: i32) -> String {
    format!("{}f", 1.0 / f64::from(hc))
}

/// The kernel-name tag of an epsilon literal.
pub(crate) fn eps_tag(literal: &str) -> String {
    literal
        .replace('.', "_")
        .replace('-', "m")
        .replace('+', "p")
}

/// `_up_lanes_per_col(lowrank)`.
const fn up_lanes_per_col(lowrank: i32) -> i32 {
    let groups = lowrank / GROUP_SIZE;
    if groups % 4 == 0 {
        16
    } else if groups % 2 == 0 {
        8
    } else {
        4
    }
}

/// `_down_sg_per_tg(rows)`.
const fn down_sg_per_tg(rows: i32) -> i32 {
    if 6 <= rows && rows <= 9 {
        2
    } else {
        DOWN_SG_PER_TG
    }
}

/// `_nax_down_layout`: `(n_sgs, sk)`, at most 256 threads and 24 KiB of
/// threadgroup memory.
fn nax_down_layout(geometry: Geometry, rows: i32, inject: bool) -> (i32, i32) {
    let groups = geometry.hcd() / GROUP_SIZE;
    let tiles = (geometry.n_total(inject) + 31) / 32;
    let target = if tiles <= 12 {
        8
    } else if tiles <= 24 {
        4
    } else {
        2
    };
    let sk = target.min(groups).max(1);
    let per_split = (groups + sk - 1) / sk;
    for candidate in [8, 4, 2, 1] {
        if candidate <= per_split
            && candidate * 32 <= NAX_MAX_TG_THREADS
            && candidate * rows * 32 * 4 <= NAX_MAX_TG_BYTES
        {
            return (candidate, sk);
        }
    }
    (1, sk)
}

/// `_nax_up_ksgs`: K-split simdgroups per stream pair.
fn nax_up_ksgs(geometry: Geometry, rows: i32) -> i32 {
    let groups = geometry.lowrank / GROUP_SIZE;
    let pairs = geometry.hc / 2;
    [4, 2]
        .into_iter()
        .find(|&candidate| {
            candidate <= groups
                && pairs * candidate * 32 <= NAX_MAX_TG_THREADS
                && geometry.hc * candidate * rows * 64 <= NAX_MAX_TG_BYTES
        })
        .unwrap_or(1)
}

/// A kernel the lane builds: name, inputs, outputs, header and source, as
/// Python's factories make them (every one row-contiguous).
#[derive(Clone, Debug)]
pub(crate) struct Spec {
    pub name: String,
    pub inputs: Vec<&'static str>,
    pub outputs: Vec<&'static str>,
    pub header: String,
    pub source: &'static str,
}

pub(crate) fn line_int(name: &str, value: i32) -> String {
    format!("constant constexpr int {name} = {value};\n")
}

pub(crate) fn line_float(name: &str, literal: &str) -> String {
    format!("constant constexpr float {name} = {literal};\n")
}

pub(crate) fn define(name: &str, value: i32) -> String {
    format!("#define {name} {value}\n")
}

/// `_fused_l1_kernel_cached`.
fn fused_l1_spec(g: Geometry, rows: i32, eps: &str, pending: bool, inject: bool, nr: i32) -> Spec {
    let header = [
        HEADER.to_owned(),
        line_int("HC", g.hc),
        line_int("D", g.hidden),
        line_int("K", g.hcd()),
        line_int("NG", g.hcd() / GROUP_SIZE),
        line_int("LOWRANK", g.lowrank),
        line_int("N_TOTAL", g.n_total(inject)),
        line_int("ROWS", rows),
        line_float("INV_HC", &inv_hc_literal(g.hc)),
        line_float("NORM_EPS", eps),
        define("NR", nr),
        define("HC_PENDING", i32::from(pending)),
        define("HC_HAS_INJECT", i32::from(inject)),
    ]
    .concat();
    let mut inputs = vec!["x", "gamma", "w1_q", "w1_s", "w1_b"];
    if pending {
        inputs.extend(["block_out", "inject_in"]);
    }
    let mut outputs = vec!["small_out"];
    if inject {
        outputs.push("inject_out");
    }
    outputs.push("inv_rms_out");
    if pending {
        outputs.push("written");
    }
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_fused_pending_norm_proj_h{}_d{}_r{}_m{rows}_nr{nr}_e{}_p{}_i{}",
            g.hc,
            g.hidden,
            g.lowrank,
            eps_tag(eps),
            i32::from(pending),
            i32::from(inject)
        ),
        inputs,
        outputs,
        header,
        source: FUSED_L1_SOURCE,
    }
}

/// `_fused_l2_kernel`.
fn fused_l2_spec(g: Geometry, rows: i32) -> Spec {
    let lanes = FUSED_L2_LANES_PER_COL;
    let header = [
        HEADER.to_owned(),
        line_int("HC", g.hc),
        line_int("D", g.hidden),
        line_int("HCD", g.hcd()),
        line_int("LOWRANK", g.lowrank),
        line_int("NG", g.lowrank / GROUP_SIZE),
        line_int("ROWS", rows),
        line_float("INV_HC", &inv_hc_literal(g.hc)),
        define("LANES_PER_COL", lanes),
    ]
    .concat();
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_fused_up_mix_h{}_d{}_r{}_m{rows}_l{lanes}",
            g.hc, g.hidden, g.lowrank
        ),
        inputs: vec![
            "small_in",
            "stream_in",
            "gamma",
            "inv_rms_in",
            "w2_q",
            "w2_s",
            "w2_b",
        ],
        outputs: vec!["mixed"],
        header,
        source: FUSED_L2_SOURCE,
    }
}

/// `_norm_kernel`.
fn norm_spec(g: Geometry, eps: &str, pending: bool) -> Spec {
    let header = [
        HEADER.to_owned(),
        line_int("HC", g.hc),
        line_int("D", g.hidden),
        line_int("HCD", g.hcd()),
        line_float("NORM_EPS", eps),
        define("HC_NORM_PENDING", i32::from(pending)),
        define("HC_NORM_REG_CACHE", i32::from(g.hidden <= 8192)),
    ]
    .concat();
    let (inputs, outputs) = if pending {
        (
            vec!["x", "block_out", "inject_in", "gamma"],
            vec!["written", "normed"],
        )
    } else {
        (vec!["x", "gamma"], vec!["normed"])
    };
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_norm_h{}_d{}_e{}_p{}",
            g.hc,
            g.hidden,
            eps_tag(eps),
            i32::from(pending)
        ),
        inputs,
        outputs,
        header,
        source: NORM_SOURCE,
    }
}

/// The outputs of a launch that ends the down projection.
fn small_outputs(inject: bool) -> Vec<&'static str> {
    if inject {
        vec!["small_out", "inject_out"]
    } else {
        vec!["small_out"]
    }
}

/// `_down_kernel_cached`.
fn down_spec(g: Geometry, rows: i32, inject: bool, unroll2: bool, sg_per_tg: i32) -> Spec {
    let header = [
        HEADER.to_owned(),
        line_int("HC", g.hc),
        line_int("K", g.hcd()),
        line_int("NG", g.hcd() / GROUP_SIZE),
        line_int("LOWRANK", g.lowrank),
        line_int("N_TOTAL", g.n_total(inject)),
        line_int("ROWS", rows),
        line_float("INV_HC", &inv_hc_literal(g.hc)),
        define("SG_PER_TG", sg_per_tg),
        define("HC_HAS_INJECT", i32::from(inject)),
        define("HC_DOWN_UNROLL2", i32::from(unroll2)),
    ]
    .concat();
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_down_h{}_d{}_r{}_m{rows}_u{}_sg{sg_per_tg}_i{}",
            g.hc,
            g.hidden,
            g.lowrank,
            i32::from(unroll2),
            i32::from(inject)
        ),
        inputs: vec!["normed", "w1_q", "w1_s", "w1_b"],
        outputs: small_outputs(inject),
        header,
        source: DOWN_SOURCE,
    }
}

/// `_up_kernel`.
fn up_spec(g: Geometry, rows: i32) -> Spec {
    let lanes = up_lanes_per_col(g.lowrank);
    let header = [
        HEADER.to_owned(),
        line_int("HC", g.hc),
        line_int("D", g.hidden),
        line_int("HCD", g.hcd()),
        line_int("LOWRANK", g.lowrank),
        line_int("NG", g.lowrank / GROUP_SIZE),
        line_int("ROWS", rows),
        line_float("INV_HC", &inv_hc_literal(g.hc)),
        define("LANES_PER_COL", lanes),
    ]
    .concat();
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_up_h{}_d{}_r{}_m{rows}_l{lanes}",
            g.hc, g.hidden, g.lowrank
        ),
        inputs: vec!["small_in", "normed", "w2_q", "w2_s", "w2_b"],
        outputs: vec!["mixed"],
        header,
        source: UP_SOURCE,
    }
}

/// `_nax_down_kernel`.
fn nax_down_spec(g: Geometry, rows: i32, inject: bool, n_sgs: i32, sk: i32) -> Spec {
    let header = [
        NAX_HEADER.to_owned(),
        line_int("K", g.hcd()),
        line_int("NG", g.hcd() / GROUP_SIZE),
        line_int("N_TOTAL", g.n_total(inject)),
        line_int("ROWS", rows),
        line_int("N_SGS", n_sgs),
        line_int("SK", sk),
    ]
    .concat();
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_nax_down_h{}_d{}_r{}_m{rows}_s{n_sgs}_k{sk}_i{}",
            g.hc,
            g.hidden,
            g.lowrank,
            i32::from(inject)
        ),
        inputs: vec!["normed", "w1_q", "w1_s", "w1_b"],
        outputs: vec!["down_partials"],
        header,
        source: NAX_DOWN_SOURCE,
    }
}

/// `_nax_reduce_kernel`.
fn nax_reduce_spec(g: Geometry, rows: i32, inject: bool, sk: i32) -> Spec {
    let header = [
        HEADER.to_owned(),
        line_int("HC", g.hc),
        line_int("LOWRANK", g.lowrank),
        line_int("N_TOTAL", g.n_total(inject)),
        line_int("ROWS", rows),
        line_int("SK", sk),
        line_float("INV_HC", &inv_hc_literal(g.hc)),
        define("HC_HAS_INJECT", i32::from(inject)),
    ]
    .concat();
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_nax_reduce_h{}_r{}_m{rows}_k{sk}_i{}",
            g.hc,
            g.lowrank,
            i32::from(inject)
        ),
        inputs: vec!["down_partials"],
        outputs: small_outputs(inject),
        header,
        source: NAX_REDUCE_SOURCE,
    }
}

/// `_nax_up_kernel`.
fn nax_up_spec(g: Geometry, rows: i32, k_sgs: i32) -> Spec {
    let header = [
        NAX_HEADER.to_owned(),
        line_int("HC", g.hc),
        line_int("D", g.hidden),
        line_int("HCD", g.hcd()),
        line_int("LOWRANK", g.lowrank),
        line_int("NG", g.lowrank / GROUP_SIZE),
        line_int("ROWS", rows),
        line_float("INV_HC", &inv_hc_literal(g.hc)),
        define("K_SGS", k_sgs),
    ]
    .concat();
    Spec {
        name: format!(
            "mtplx_hc_verify_q8_nax_up_h{}_d{}_r{}_m{rows}_k{k_sgs}",
            g.hc, g.hidden, g.lowrank
        ),
        inputs: vec!["small_in", "normed", "w2_q", "w2_s", "w2_b"],
        outputs: vec!["mixed"],
        header,
        source: NAX_UP_SOURCE,
    }
}

/// A launch's grid or threadgroup size, `(x, y, z)`.
pub type Dims = (i32, i32, i32);

/// One launch of a read: the kernel and Python's grid, threadgroup and
/// outputs for it.
#[derive(Clone, Debug)]
pub(crate) struct Launch {
    pub spec: Spec,
    pub grid: Dims,
    pub threadgroup: Dims,
    pub outputs: Vec<MetalKernelOutput>,
}

/// `groups` threadgroups of `threads` threads, in x.
fn launch(spec: Spec, groups: i32, threads: i32, outputs: Vec<MetalKernelOutput>) -> Launch {
    Launch {
        spec,
        grid: (groups * threads, 1, 1),
        threadgroup: (threads, 1, 1),
        outputs,
    }
}

/// What one read asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    pub geometry: Geometry,
    pub rows: i32,
    pub dtype: Dtype,
    pub pending: bool,
    pub inject: bool,
}

impl Call {
    /// An output of the stream dtype.
    fn typed(&self, shape: &[i32]) -> MetalKernelOutput {
        MetalKernelOutput {
            shape: shape.to_vec(),
            dtype: self.dtype,
        }
    }

    /// A float32 output.
    fn wide(shape: &[i32]) -> MetalKernelOutput {
        MetalKernelOutput {
            shape: shape.to_vec(),
            dtype: Dtype::Float32,
        }
    }

    /// The down projection's outputs: the gated mixer `[rows, lowrank]`,
    /// then the inject gates `[rows, hc]`.
    fn small(&self) -> Vec<MetalKernelOutput> {
        let g = self.geometry;
        let mut outputs = vec![self.typed(&[self.rows, g.lowrank])];
        if self.inject {
            outputs.push(self.typed(&[self.rows, g.hc]));
        }
        outputs
    }

    /// The mixed input `[rows, hidden]`.
    fn mixed(&self) -> Vec<MetalKernelOutput> {
        vec![self.typed(&[self.rows, self.geometry.hidden])]
    }
}

/// The route and launches of `call` (`_run_verify_q8_2launch`,
/// `_run_verify_q8_3launch` and `_run_verify_q8_nax`).
pub(crate) fn plan(call: Call, eps: f64, settings: &Settings) -> (Route, Vec<Launch>) {
    let eps = eps_literal(eps);
    let route = settings.route(call.rows);
    let launches = if route == Route::Fused {
        fused_launches(call, &eps, settings)
    } else {
        split_launches(call, &eps, settings, route)
    };
    (route, launches)
}

/// `_run_verify_q8_2launch`'s launches.
fn fused_launches(call: Call, eps: &str, settings: &Settings) -> Vec<Launch> {
    let Call {
        geometry: g,
        rows,
        pending,
        inject,
        ..
    } = call;
    let nr = settings.nr(rows);
    let threads = g.hc * 32;
    let mut outputs = call.small();
    outputs.push(Call::wide(&[rows, g.hc]));
    if pending {
        outputs.push(call.typed(&[rows, g.hcd()]));
    }
    let columns = 32 / FUSED_L2_LANES_PER_COL;
    vec![
        launch(
            fused_l1_spec(g, rows, eps, pending, inject, nr),
            (g.n_total(inject) + nr - 1) / nr,
            threads,
            outputs,
        ),
        launch(
            fused_l2_spec(g, rows),
            (g.hidden + columns - 1) / columns,
            threads,
            call.mixed(),
        ),
    ]
}

/// The launches of `_run_verify_q8_3launch` (the portable and the NAX-up
/// routes) and `_run_verify_q8_nax`.
fn split_launches(call: Call, eps: &str, settings: &Settings, route: Route) -> Vec<Launch> {
    let Call {
        geometry: g,
        rows,
        pending,
        inject,
        ..
    } = call;
    let hcd = g.hcd();
    let n_total = g.n_total(inject);
    let normed = if pending {
        vec![call.typed(&[rows, hcd]), call.typed(&[rows, hcd])]
    } else {
        vec![call.typed(&[rows, hcd])]
    };
    let mut launches = Vec::with_capacity(route.launches());
    launches.push(launch(
        norm_spec(g, eps, pending),
        rows * g.hc,
        NORM_THREADS,
        normed,
    ));
    if route == Route::Nax {
        let (n_sgs, sk) = nax_down_layout(g, rows, inject);
        launches.push(launch(
            nax_down_spec(g, rows, inject, n_sgs, sk),
            (n_total + 31) / 32 * sk,
            n_sgs * 32,
            vec![Call::wide(&[sk, rows, n_total])],
        ));
        launches.push(launch(
            nax_reduce_spec(g, rows, inject, sk),
            (rows * n_total + REDUCE_THREADS - 1) / REDUCE_THREADS,
            REDUCE_THREADS,
            call.small(),
        ));
    } else {
        let sg_per_tg = down_sg_per_tg(rows);
        launches.push(launch(
            down_spec(g, rows, inject, settings.unroll2(rows), sg_per_tg),
            n_total,
            sg_per_tg * 32,
            call.small(),
        ));
    }
    if route == Route::Portable {
        let columns = 32 / up_lanes_per_col(g.lowrank);
        launches.push(launch(
            up_spec(g, rows),
            (g.hidden + columns - 1) / columns,
            g.hc * 32,
            call.mixed(),
        ));
    } else {
        let k_sgs = nax_up_ksgs(g, rows);
        launches.push(launch(
            nax_up_spec(g, rows, k_sgs),
            g.hidden / 16,
            g.hc / 2 * k_sgs * 32,
            call.mixed(),
        ));
    }
    launches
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
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )
    .map_err(|e| e.to_string())
}

thread_local! {
    /// The kernel handles by name (a name spells every value its header
    /// bakes in). They are not `Send`; the engine runs every forward on one
    /// owner thread, which builds each once.
    static KERNELS: RefCell<HashMap<String, Built>> = RefCell::new(HashMap::new());
}

fn kernel_error(e: &str) -> Error {
    Error::Config(format!("hc q8 kernel: {e}"))
}

/// What one read returns.
pub struct Output {
    /// The mixed input `[.., hidden]`.
    pub mixed: Array,
    /// The written streams `[.., hc * hidden]`, when a pending write went in.
    pub written: Option<Array>,
    /// The inject gates `2 * sigmoid(logits / hc)` `[.., hc]`, for a read
    /// with inject.
    pub inject: Option<Array>,
}

/// The block before's write, handed to the read instead of written first.
#[derive(Clone, Copy)]
pub struct Pending<'a> {
    /// The block's output `[.., hidden]`.
    pub block: &'a Array,
    /// The inject gates of the read before it, `[.., hc]`, doubled.
    pub inject: &'a Array,
}

/// The input `name` of a kernel: a pack array, an earlier launch's output
/// (a consumer's `_in` is its producer's `_out`), or the read's own input.
fn bound<'a>(env: &'a [(&'static str, Array)], name: &str) -> Result<&'a Array> {
    let has = |key: &str| env.iter().any(|(n, _)| *n == key);
    let key = match name {
        "small_in" => "small_out",
        "inv_rms_in" => "inv_rms_out",
        "stream_in" if has("written") => "written",
        "stream_in" => "x",
        other => other,
    };
    env.iter()
        .find(|(n, _)| *n == key)
        .map(|(_, array)| array)
        .ok_or_else(|| kernel_error(&format!("no input {name}")))
}

/// The arrays a read binds by name: the streams `x` as `[rows, hcd]`, the
/// norm weight in the stream dtype, the pack, and the pending write.
fn bind(
    x: &Array,
    gamma: &Array,
    pack: &Pack,
    pending: Option<Pending<'_>>,
    rows: i32,
) -> Result<Vec<(&'static str, Array)>> {
    let g = pack.geometry;
    let (hcd, dtype) = (g.hcd(), x.dtype());
    if gamma.size() != usize::try_from(hcd).unwrap_or(0) {
        return Err(Error::Config(format!(
            "hc q8 norm weight of {:?} for streams of {hcd}",
            gamma.shape()
        )));
    }
    let gamma = if gamma.dtype() == dtype {
        gamma.reshape(&[hcd])?
    } else {
        gamma.as_dtype(dtype)?.reshape(&[hcd])?
    };
    let mut env: Vec<(&'static str, Array)> = vec![
        ("x", x.reshape(&[rows, hcd])?),
        ("gamma", gamma),
        ("w1_q", pack.w1_q.clone()),
        ("w1_s", pack.w1_s.clone()),
        ("w1_b", pack.w1_b.clone()),
        ("w2_q", pack.w2_q.clone()),
        ("w2_s", pack.w2_s.clone()),
        ("w2_b", pack.w2_b.clone()),
    ];
    if let Some(Pending { block, inject }) = pending {
        let sized = |a: &Array, width: i32| {
            a.dtype() == dtype && a.size() == usize::try_from(rows * width).unwrap_or(0)
        };
        if !sized(block, g.hidden) || !sized(inject, g.hc) {
            return Err(Error::Config(format!(
                "hc q8 pending write {:?} {:?} and {:?} {:?} into {rows} rows of {dtype:?}",
                block.shape(),
                block.dtype(),
                inject.shape(),
                inject.dtype()
            )));
        }
        env.push(("block_out", block.reshape(&[rows, g.hidden])?));
        env.push(("inject_in", inject.reshape(&[rows, g.hc])?));
    }
    Ok(env)
}

/// Run one launch of a read over the arrays bound so far; return its
/// outputs.
pub(crate) fn run(
    step: &Launch,
    env: &[(&'static str, Array)],
    dtype: Dtype,
) -> Result<Vec<Array>> {
    let inputs = step
        .spec
        .inputs
        .iter()
        .map(|name| bound(env, name))
        .collect::<Result<Vec<_>>>()?;
    let options = MetalKernelApplyOptions {
        template_args: vec![("T".to_owned(), TemplateArg::Dtype(dtype))],
        ..Default::default()
    };
    let outputs = KERNELS.with(|cells| {
        let mut cells = cells.borrow_mut();
        let kernel = cells
            .entry(step.spec.name.clone())
            .or_insert_with(|| build(&step.spec))
            .as_ref()
            .map_err(|e| kernel_error(e))?;
        // SAFETY: for this module's launches, Python's launch of this source
        // for the same shapes, template and grid (`plan`). Every size a kernel indexes by (ROWS,
        // HC, D, K, LOWRANK, N_TOTAL, SK) is compiled into its header from
        // the read's `Call`, and the inputs have those shapes (`bind`): `x`
        // and `normed` `[rows, hcd]`, `gamma` `[hcd]`, the pack's `[n_total..,
        // ..]` (built by `Pack::quantize` for this geometry, `w1` holding the
        // inject rows whenever the read has inject), the pending write
        // `[rows, hidden]` and `[rows, hc]`. Threads past a size return or
        // skip, and each output element is written once (the tests compare
        // every output with Python's). For `crate::stream_read`'s, every size
        // comes from the module's geometry, which `StreamRead::new` checked
        // against the weights' shapes, and `StreamRead::read` reshapes the
        // streams and the pending write to it.
        unsafe { kernel.apply(&inputs, &step.outputs, step.grid, step.threadgroup, options) }
            .map_err(Error::from)
    })?;
    if outputs.len() == step.spec.outputs.len() {
        Ok(outputs)
    } else {
        Err(kernel_error(&format!("{} outputs", step.spec.name)))
    }
}

/// `hc_verify_read_q8` (`with_inject`) or `hc_final_mix_q8` of `x` (`[..,
/// hc * hidden]`, 1 to 16 rows in all) with norm weight `gamma`, epsilon
/// `eps` and the module's `pack`, the pending write folded in when given,
/// routed by `settings`.
///
/// # Errors
///
/// Fails for shapes, dtypes or a pack the kernels do not serve, or when MLX
/// fails.
pub fn read(
    x: &Array,
    gamma: &Array,
    pack: &Pack,
    eps: f64,
    pending: Option<Pending<'_>>,
    with_inject: bool,
    settings: &Settings,
) -> Result<Output> {
    let g = pack.geometry;
    let shape = x.shape();
    if shape.len() < 2 || shape[shape.len() - 1] != g.hcd() {
        return Err(Error::Config(format!(
            "hc q8 read of {shape:?} for streams of {}",
            g.hcd()
        )));
    }
    let lead = &shape[..shape.len() - 1];
    let rows: i32 = lead.iter().product();
    let dtype = x.dtype();
    if !pack.serves(rows, dtype) {
        return Err(Error::Unsupported(format!(
            "hc q8 read of {rows} rows of {dtype:?} for {g:?}"
        )));
    }
    if with_inject && !pack.with_inject {
        return Err(Error::Config(
            "hc q8 read with inject on a mixer's pack".into(),
        ));
    }
    let mut env = bind(x, gamma, pack, pending, rows)?;
    let call = Call {
        geometry: g,
        rows,
        dtype,
        pending: pending.is_some(),
        inject: with_inject,
    };
    for step in plan(call, eps, settings).1 {
        let outputs = run(&step, &env, dtype)?;
        env.extend(step.spec.outputs.iter().copied().zip(outputs));
    }
    READS.fetch_add(1, Ordering::Relaxed);
    let take = |name: &str| env.iter().find(|(n, _)| *n == name).map(|(_, a)| a);
    let shaped = |name: &str, last: i32| -> Result<Array> {
        let mut out = lead.to_vec();
        out.push(last);
        Ok(take(name)
            .ok_or_else(|| kernel_error(&format!("no {name} output")))?
            .reshape(&out)?)
    };
    Ok(Output {
        mixed: shaped("mixed", g.hidden)?,
        written: take("written").map(|w| w.reshape(shape)).transpose()?,
        inject: with_inject
            .then(|| shaped("inject_out", g.hc))
            .transpose()?,
    })
}

/// `_hyper_residual_write` with gates already doubled (the lane's inject),
/// one compiled launch: `streams + block * inject` for `streams` `[.., hc *
/// hidden]`, `block` `[.., hidden]` and `inject` `[.., hc]`. Each node rounds
/// to the stream dtype as the stock spelling's do, so the bits are the stock
/// write's.
///
/// # Errors
///
/// Fails when MLX rejects the shapes.
pub fn write_doubled(streams: &Array, block: &Array, inject: &Array) -> Result<Array> {
    let shape = streams.shape();
    let hc = inject.shape().last().copied().unwrap_or(1);
    let mut split = shape[..shape.len().saturating_sub(1)].to_vec();
    split.extend([hc, -1]);
    let grouped = streams.reshape(&split)?;
    let block = block.expand_dims(-2)?;
    let inject = inject.expand_dims(-1)?;
    let f =
        |(streams, block, inject): (&Array, &Array, &Array)| streams.add(block.multiply(inject)?);
    let out = cached_compile!(Ternary, f, (&grouped, &block, &inject))?;
    Ok(out.reshape(shape)?)
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use mtplx_mlx::mlx_rs::{Array, Dtype};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{
        Call, Geometry, Pack, Pending, Route, Settings, Spec, eps_literal, plan, read, settings_of,
        switched_on, tensor_units,
    };
    use crate::Result;
    use crate::glue::tests::{HIDDEN, norm, scaled};
    use crate::qsa::tests::bf16_normal;

    /// The reference's sizes: Qwen4-35B-A3B's.
    pub const GEOMETRY: Geometry = Geometry {
        hc: 4,
        hidden: HIDDEN,
        lowrank: 256,
    };
    pub const EPS: f64 = 1e-6;

    /// `rust/tools/parity/hc-verify-q8-ref.json`, written by
    /// `hc_verify_q8_ref.py` beside it from Python's lane on an M5.
    fn reference() -> Value {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/hc-verify-q8-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("hc-verify-q8-ref.json parses")
    }

    fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// The reference's digest of an array: its little-endian bytes in
    /// row-major order, floating types widened to float32, uint32 as is.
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
            .expect("a list")
            .iter()
            .map(|n| i32::try_from(n.as_i64().expect("an int")).expect("i32"))
            .collect()
    }

    fn names(value: &Value) -> Vec<String> {
        value
            .as_array()
            .expect("names")
            .iter()
            .map(|n| n.as_str().expect("a name").to_owned())
            .collect()
    }

    fn route_name(route: Route) -> &'static str {
        match route {
            Route::Fused => "fused",
            Route::Portable => "portable",
            Route::NaxUp => "nax_up",
            Route::Nax => "nax",
        }
    }

    fn python_dtype(dtype: Dtype) -> &'static str {
        match dtype {
            Dtype::Bfloat16 => "mlx.core.bfloat16",
            Dtype::Float32 => "mlx.core.float32",
            other => panic!("dtype {other:?}"),
        }
    }

    /// The reference's weights (seeds 1 to 4): the norm weight, down, inject
    /// and up.
    pub struct Weights {
        pub gamma: Array,
        pub down: Array,
        pub inject: Array,
        pub up: Array,
    }

    pub fn weights() -> Result<Weights> {
        let hcd = GEOMETRY.hcd();
        Ok(Weights {
            gamma: norm(hcd, 1)?,
            down: scaled(&[GEOMETRY.lowrank, hcd], 2, 0.02)?,
            inject: scaled(&[GEOMETRY.hc, hcd], 3, 0.02)?,
            up: scaled(&[hcd, GEOMETRY.lowrank], 4, 0.05)?,
        })
    }

    /// A case's read: a layer's (with inject) or the final mixer's.
    fn is_read(case: &Value) -> bool {
        match case["kind"].as_str() {
            Some("read") => true,
            Some("mix") => false,
            other => panic!("kind {other:?}"),
        }
    }

    fn cases(reference: &Value) -> &Vec<Value> {
        reference["cases"].as_array().expect("cases")
    }

    /// Every case's route, launches (kernel, grid, threadgroup, template,
    /// outputs) and every kernel's names, header and source are Python's.
    /// Pure arithmetic: no GPU.
    #[test]
    fn launches_and_kernels_are_pythons() {
        let reference = reference();
        let mut specs: BTreeMap<String, Spec> = BTreeMap::new();
        for case in cases(&reference) {
            let rows = int(case, "rows");
            let nax = case["nax"].as_bool().expect("nax");
            let settings = Settings::defaults(nax);
            let call = Call {
                geometry: GEOMETRY,
                rows,
                dtype: Dtype::Bfloat16,
                pending: case["pending"].as_bool().expect("pending"),
                inject: is_read(case),
            };
            let (route, launches) = plan(call, EPS, &settings);
            assert_eq!(Some(route_name(route)), case["route"].as_str(), "{case}");
            assert_eq!(
                i32::try_from(route.launches()).ok(),
                Some(int(case, "dispatches"))
            );
            let recorded = case["launches"].as_array().expect("launches");
            assert_eq!(launches.len(), recorded.len(), "launches of {rows} rows");
            for (launch, want) in launches.iter().zip(recorded) {
                let label = format!("{} at {rows} rows", launch.spec.name);
                assert_eq!(Some(launch.spec.name.as_str()), want["name"].as_str());
                let (gx, gy, gz) = launch.grid;
                assert_eq!(vec![gx, gy, gz], ints(&want["grid"]), "{label} grid");
                let (tx, ty, tz) = launch.threadgroup;
                assert_eq!(vec![tx, ty, tz], ints(&want["threadgroup"]), "{label}");
                assert_eq!(
                    want["template"],
                    serde_json::json!([["T", "mlx.core.bfloat16"]]),
                    "{label}"
                );
                assert!(want["init_value"].is_null(), "{label}");
                let shapes: Vec<Vec<i32>> = want["output_shapes"]
                    .as_array()
                    .expect("shapes")
                    .iter()
                    .map(ints)
                    .collect();
                let got: Vec<Vec<i32>> = launch.outputs.iter().map(|o| o.shape.clone()).collect();
                assert_eq!(got, shapes, "{label} output shapes");
                let dtypes: Vec<&str> = launch
                    .outputs
                    .iter()
                    .map(|o| python_dtype(o.dtype))
                    .collect();
                assert_eq!(dtypes, names(&want["output_dtypes"]), "{label} dtypes");
                specs.insert(launch.spec.name.clone(), launch.spec.clone());
            }
        }
        let kernels = reference["kernels"].as_object().expect("kernels");
        assert_eq!(specs.len(), kernels.len());
        for (name, spec) in &specs {
            let recorded = &kernels[name];
            assert!(recorded.is_object(), "{name} not recorded");
            assert_eq!(names(&recorded["input_names"]), spec.inputs, "{name}");
            assert_eq!(names(&recorded["output_names"]), spec.outputs, "{name}");
            assert_eq!(recorded["ensure_row_contiguous"].as_bool(), Some(true));
            assert_eq!(
                recorded["source_sha256"].as_str(),
                Some(sha256(spec.source.as_bytes()).as_str()),
                "{name} source"
            );
            assert_eq!(
                recorded["header_sha256"].as_str(),
                Some(sha256(spec.header.as_bytes()).as_str()),
                "{name} header"
            );
        }
    }

    /// Without tensor units every width from 3 takes the portable three;
    /// the overrides route as Python's.
    #[test]
    fn routes_follow_the_switches() {
        let plain = Settings::defaults(false);
        let nax = Settings::defaults(true);
        for rows in 1..=16 {
            let want = if rows <= 2 {
                Route::Fused
            } else {
                Route::Portable
            };
            assert_eq!(plain.route(rows), want, "{rows} rows");
            let want = match rows {
                1 | 2 => Route::Fused,
                3..=6 => Route::Portable,
                7 | 8 => Route::NaxUp,
                _ => Route::Nax,
            };
            assert_eq!(nax.route(rows), want, "{rows} rows");
            assert_eq!(nax.nr(rows), if rows <= 8 { 2 } else { 1 });
        }
        let forced = settings_of(Some(" ON "), None, None, None, Some("4"), true);
        assert_eq!(forced.route(16), Route::Fused);
        assert_eq!(forced.nr(16), 4);
        let portable = settings_of(Some("0"), None, None, None, None, true);
        assert_eq!(portable.route(1), Route::Portable);
        let no_nax = settings_of(Some("auto"), Some("off"), None, None, None, true);
        assert_eq!(no_nax, Settings::defaults(false));
        let tuned = settings_of(None, Some("x"), Some("99"), Some("-3"), Some("3"), true);
        assert!(tuned.nax && tuned.nr.is_none());
        assert_eq!((tuned.nax_min_rows, tuned.nr2_max_rows), (17, 0));
        // NAX from 17 rows: never the four; and never the NAX up either.
        assert_eq!(tuned.route(16), Route::Portable);
        let early = settings_of(None, None, Some("4"), Some("x"), None, true);
        assert_eq!(
            (early.route(3), early.route(4)),
            (Route::Portable, Route::Nax)
        );
        assert_eq!(early.nr2_max_rows, 8);
        assert_eq!(settings_of(None, None, None, None, None, false), plain);
    }

    #[test]
    fn the_switch_is_on_only_for_its_words() {
        for on in ["1", "true", " Yes ", "ON"] {
            assert!(switched_on(Some(on)), "{on}");
        }
        for off in ["", "0", "off", "enable", "2", "auto"] {
            assert!(!switched_on(Some(off)), "{off}");
        }
        assert!(!switched_on(None));
    }

    /// `_eps_literal` as Python writes them.
    #[test]
    fn eps_literals_are_pythons() {
        for (eps, want) in [
            (1e-6, "9.999999975e-07f"),
            (1e-5, "9.999999747e-06f"),
            (1e-10, "1.000000013e-10f"),
            (0.5, "5.000000000e-01f"),
            (3.0, "3.000000000e+00f"),
            (1e-30, "1.000000003e-30f"),
        ] {
            assert_eq!(eps_literal(eps), want);
        }
    }

    /// The packs of a layer's read and of the final mixer equal Python's on
    /// the same weights.
    #[test]
    fn packs_are_pythons() -> Result<()> {
        let reference = reference();
        let w = weights()?;
        for (name, array) in [
            ("gamma", &w.gamma),
            ("down", &w.down),
            ("inject", &w.inject),
            ("up", &w.up),
        ] {
            assert_eq!(
                Some(digest(array)?.as_str()),
                reference["weights"][name].as_str(),
                "weight {name}"
            );
        }
        for (kind, inject) in [("read", Some(&w.inject)), ("mix", None)] {
            let pack = Pack::quantize(&w.down, inject, &w.up, GEOMETRY.hc)?;
            assert_eq!(pack.geometry, GEOMETRY);
            for (name, array) in ["w1_q", "w1_s", "w1_b", "w2_q", "w2_s", "w2_b"]
                .iter()
                .zip(pack.arrays())
            {
                assert_eq!(
                    Some(digest(array)?.as_str()),
                    reference["packs"][kind][name].as_str(),
                    "{kind} pack {name}"
                );
            }
        }
        // Sizes and dtypes the kernels do not take get no pack.
        assert!(Pack::quantize(&w.down.as_dtype(Dtype::Float32)?, None, &w.up, 4).is_err());
        assert!(Pack::quantize(&w.down, None, &w.up, 3).is_err());
        assert!(Pack::quantize(&w.down, Some(&w.up), &w.up, 4).is_err());
        Ok(())
    }

    /// Every case's outputs (mixed, inject gates, written streams) equal
    /// Python's bit for bit. A route that needs tensor units is skipped on a
    /// GPU without them.
    #[test]
    fn reads_are_pythons() -> Result<()> {
        let reference = reference();
        let w = weights()?;
        let read_pack = Pack::quantize(&w.down, Some(&w.inject), &w.up, GEOMETRY.hc)?;
        let mix_pack = Pack::quantize(&w.down, None, &w.up, GEOMETRY.hc)?;
        let (mut served, mut skipped) = (0, 0);
        for case in cases(&reference) {
            let rows = int(case, "rows");
            let nax = case["nax"].as_bool().expect("nax");
            let settings = Settings::defaults(nax && tensor_units());
            let route = Settings::defaults(nax).route(rows);
            if route.needs_tensor_units() && !tensor_units() {
                skipped += 1;
                continue;
            }
            assert_eq!(settings.route(rows), route);
            let seed = |base: u64| base + u64::from(rows.unsigned_abs());
            let hyper = bf16_normal(&[rows, GEOMETRY.hcd()], seed(100))?;
            let block = bf16_normal(&[rows, HIDDEN], seed(200))?;
            let inject_in = norm(rows * GEOMETRY.hc, seed(300))?.reshape(&[rows, GEOMETRY.hc])?;
            let inputs = &case["inputs"];
            assert_eq!(Some(digest(&hyper)?.as_str()), inputs["hyper"].as_str());
            let pending = case["pending"].as_bool().expect("pending");
            if pending {
                assert_eq!(Some(digest(&block)?.as_str()), inputs["block_out"].as_str());
                assert_eq!(
                    Some(digest(&inject_in)?.as_str()),
                    inputs["inject_in"].as_str()
                );
            }
            let with_inject = is_read(case);
            let pack = if with_inject { &read_pack } else { &mix_pack };
            let out = read(
                &hyper,
                &w.gamma,
                pack,
                EPS,
                pending.then_some(Pending {
                    block: &block,
                    inject: &inject_in,
                }),
                with_inject,
                &settings,
            )?;
            let outputs = &case["outputs"];
            let label = format!("{} {rows} rows, pending {pending}, nax {nax}", case["kind"]);
            assert_eq!(
                Some(digest(&out.mixed)?.as_str()),
                outputs["mixed"].as_str(),
                "{label}: mixed"
            );
            assert_eq!(out.mixed.shape(), [rows, HIDDEN]);
            match (&out.inject, outputs["inject"].as_str()) {
                (Some(inject), Some(want)) => {
                    assert_eq!(digest(inject)?, want, "{label}: inject");
                }
                (None, None) => {}
                _ => panic!("{label}: inject"),
            }
            match (&out.written, outputs["written"].as_str()) {
                (Some(written), Some(want)) => {
                    assert_eq!(digest(written)?, want, "{label}: written");
                    assert_eq!(written.shape(), hyper.shape());
                }
                (None, None) => {}
                _ => panic!("{label}: written"),
            }
            served += 1;
        }
        // Without tensor units, the 28 cases of the NAX routes are skipped.
        assert_eq!(served + skipped, cases(&reference).len());
        assert_eq!(skipped, if tensor_units() { 0 } else { 28 });
        Ok(())
    }

    /// The read takes `[batch, rows, ..]` as `[batch * rows, ..]` and refuses
    /// what the kernels do not serve.
    #[test]
    fn reads_check_their_inputs() -> Result<()> {
        let w = weights()?;
        let pack = Pack::quantize(&w.down, Some(&w.inject), &w.up, GEOMETRY.hc)?;
        let mixer = Pack::quantize(&w.down, None, &w.up, GEOMETRY.hc)?;
        let settings = Settings::defaults(tensor_units());
        let flat = bf16_normal(&[4, GEOMETRY.hcd()], 7)?;
        let shaped = flat.reshape(&[2, 2, GEOMETRY.hcd()])?;
        let a = read(&flat, &w.gamma, &pack, EPS, None, true, &settings)?;
        let b = read(&shaped, &w.gamma, &pack, EPS, None, true, &settings)?;
        assert_eq!(b.mixed.shape(), [2, 2, HIDDEN]);
        assert_eq!(b.inject.as_ref().map(Array::shape), Some(&[2, 2, 4][..]));
        assert_eq!(digest(&a.mixed)?, digest(&b.mixed)?);
        let wide = bf16_normal(&[17, GEOMETRY.hcd()], 8)?;
        assert!(read(&wide, &w.gamma, &pack, EPS, None, true, &settings).is_err());
        let wrong = flat.as_dtype(Dtype::Float32)?;
        assert!(read(&wrong, &w.gamma, &pack, EPS, None, true, &settings).is_err());
        assert!(read(&flat, &w.gamma, &mixer, EPS, None, true, &settings).is_err());
        let block = bf16_normal(&[3, HIDDEN], 9)?;
        let inject = norm(16, 10)?.reshape(&[4, 4])?;
        let pending = Pending {
            block: &block,
            inject: &inject,
        };
        assert!(read(&flat, &w.gamma, &pack, EPS, Some(pending), true, &settings).is_err());
        Ok(())
    }
}
