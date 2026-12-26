//! The Metal kernels Python's stock arm runs for a `lut4_lm` routed
//! projection on a GPU with tensor units (M5), launched as Python launches
//! them (`mtplx/kernels/prefill_moe_tiles.py`):
//!
//! * the FWHT32 kernel `mtplx_prefill_fwht32_vec` (`_FWHT32_VEC_SRC`, :1917),
//!   which rotates the input rows, launched as `_rotate_lut4_input` (:1980)
//!   launches it;
//! * the tile kernel `mtplx_prefill_moe_tiles` (`_SOURCE`, :565), which
//!   decodes the 4-bit codes into bf16 or f16 weights and multiplies them on
//!   the tensor units, one expert's rows to a tile, launched as `_launch`
//!   (:1777) launches it, tiled by [`plan`] (`plan`, :505) over the prefix
//!   sums of [`schedule`] (`_schedule`, :1746).
//!
//! The three Metal strings are Python's byte for byte (`kernels/lut4_*.metal`).
//! The tile kernel's header is the one `moe_sorted_gather_nax._mlx_headers`
//! assembles from MLX 0.32.2's headers, vendored in `metal/` (MIT, see
//! `metal/MLX_LICENSE`), followed by `_LUT4_HEADER`; [`tile_header`] builds
//! it the same way. The template arguments are Python's names, values and
//! order, and the placeholder inputs are Python's arrays. The grid and
//! threadgroup are Python's too, so MLX builds and runs the same kernel.
//! Parts of the tile source are adapted from MLX (Copyright (c) 2024 Apple
//! Inc., MIT), as Python's file states.
//!
//! The stock launch is the port's reference arm and the one that is always
//! available: one projection (`PAIR` off) and no rotation in the epilogue
//! (`OUT_H32` off), which is what `stock.env` selects
//! (`MTPLX_FUSED_GATE_UP=0`, `MTPLX_PREFILL_MOE_FUSED_OUT_H32=0`). Python's
//! default for a `lut4_lm` pack fuses both, so the same source also carries the
//! `PAIR` and `OUT_H32` branches. `MTPLX_FUSED_GATE_UP` pairs by default here too,
//! matching Python, because pairing is bit-inert in this kernel -- the epilogue
//! rounds each accumulator to the activation dtype before the product -- and served
//! AR measured it worth 1.6-2.0 ms a token (2026-12-20). `OUT_H32` stays
//! off-by-default: it is inert on bits but measured to *cost* 0.4-0.8 ms on top of
//! pairing, and the port has no token gate against Python's fused arm. Both are
//! reachable through [`Lut4Switch::paired_from`] and
//! [`Lut4Switch::with_down_rotation`]. The simdgroup source that M1 to M4 run
//! (`_SIMD_SOURCE`, :1058) is not ported. Note that a paired *launch* does not by
//! itself take the paired *plan*: [`Lut4Switch::tiling`] declines Python's paired
//! tiling unless `MTPLX_QWEN4_PREFILL_PAIRED_PLAN` asks for it, because that tiling
//! measured 9.3% slower served TTFT at a 2,422-token prefill.

use std::cell::RefCell;
use std::process::Command;
use std::sync::OnceLock;

use mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mlx_rs::ops::indexing::scatter_add_single;
use mlx_rs::ops::{concatenate, ones_dtype, zeros_dtype};
use mlx_rs::{Array, Dtype};

use crate::{Error, Lut4Switch, Result};

/// Python's `_SOURCE`: the tile kernel's body.
pub const TILES_SOURCE: &str = include_str!("../kernels/lut4_tiles.metal");
/// Python's `_LUT4_HEADER`: the code table, the 4-bit decoder and the
/// rotation helpers the tile kernel's header ends with.
pub const LUT4_HEADER: &str = include_str!("../kernels/lut4_header.metal");
/// Python's `_FWHT32_VEC_SRC`: the FWHT32 kernel's body.
pub const FWHT32_SOURCE: &str = include_str!("../kernels/lut4_fwht32.metal");
/// The FWHT32 kernel's header (`_fwht32_vec_kernel`).
pub const FWHT32_HEADER: &str = "#include <metal_stdlib>\nusing namespace metal;\n";

/// The kernel names Python gives `mx.fast.metal_kernel`.
const TILES_NAME: &str = "mtplx_prefill_moe_tiles";
const FWHT32_NAME: &str = "mtplx_prefill_fwht32_vec";

/// Weight rows a threadgroup stages (`BN`), and the reduction block (`BK`).
pub const BN: i32 = 64;
/// The reduction block of the tile kernel (`BK`).
pub const BK: i32 = 64;

/// The headers `_mlx_headers` inlines, in its order (`_KERNEL_HEADERS`).
const KERNEL_HEADERS: [&str; 3] = [
    "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h",
    "mlx/backend/metal/kernels/quantized_utils.h",
    "mlx/backend/metal/kernels/quantized_nax.h",
];

/// One `struct NAME { ... };` from a vendored header, verbatim, as Python's
/// `_functor` cuts it: from `struct NAME {` to the first `\n};` after it.
fn functor(path: &str, name: &str) -> Result<&'static str> {
    let text = crate::metal::vendored_header(path)
        .ok_or_else(|| Error::Format(format!("no vendored MLX header {path}")))?;
    let start = text
        .find(&format!("struct {name} {{"))
        .ok_or_else(|| Error::Format(format!("no struct {name} in {path}")))?;
    let end = text[start..]
        .find("\n};")
        .ok_or_else(|| Error::Format(format!("struct {name} in {path} does not close")))?;
    Ok(&text[start..start + end + 3])
}

/// The tile kernel's header, built as Python builds it: MLX's tile, MMA and
/// quantized-loader headers with their includes expanded once
/// (`_mlx_headers`, the headers MLX prepends to every kernel left out), its
/// `Sigmoid` and `Multiply` functors, `using namespace mlx::steel;`, then
/// [`LUT4_HEADER`] (`header=headers + "\n" + _LUT4_HEADER`).
///
/// # Errors
///
/// Fails when a vendored header is missing or a functor is not found in it.
pub fn tile_header() -> Result<String> {
    let mut includes = String::new();
    for path in KERNEL_HEADERS {
        includes.push_str("#include \"");
        includes.push_str(path);
        includes.push_str("\"\n");
    }
    // `inline_headers` ends every line with a newline, which is Python's
    // `"\n".join` up to the functors that follow.
    let mut text = crate::metal::inline_headers(&includes)?;
    text.push_str(functor("mlx/backend/metal/kernels/unary_ops.h", "Sigmoid")?);
    text.push('\n');
    text.push_str(functor(
        "mlx/backend/metal/kernels/binary_ops.h",
        "Multiply",
    )?);
    text.push_str("\nusing namespace mlx::steel;\n");
    text.push('\n');
    text.push_str(LUT4_HEADER);
    Ok(text)
}

/// [`tile_header`], built once per process.
fn cached_tile_header() -> Result<&'static str> {
    static HEADER: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    HEADER
        .get_or_init(|| tile_header().map_err(|e| e.to_string()))
        .as_deref()
        .map_err(|e| Error::Format(e.clone()))
}

/// How one product is tiled: Python's `Plan`. A simdgroup holds an output
/// tile of `16 * tm` rows by `16 * tn` columns; a threadgroup stages 64
/// weight rows, so it has `4 / tn` column groups and `rg` row groups, and
/// its tile is `16 * tm * rg` rows tall. `db`: the weight tile is
/// double-buffered. `tx`: tiles across the grid's x axis (0: output columns
/// across x, one tile per grid row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Plan {
    /// Row fragments per simdgroup (`TMF`).
    pub tm: i32,
    /// Column fragments per simdgroup (`TNF`).
    pub tn: i32,
    /// Weight rows a threadgroup stages (`BN`): 64 as Python's shader does, or 32.
    ///
    /// Halving it doubles the column tiles of an unpaired launch (`OUTC / BN` for a plain store) and halves
    /// the threadgroup memory each holds, and both raise residency -- which is what the decode launch is short
    /// of: ~128 threadgroups against ~40 cores, with `DB` staging 18.4 KB so only one fits per core at a time.
    /// Legal only while `OUT_STEP` stays at least 32 columns, so a **paired folded** launch (the served
    /// gate/up, whose epilogue runs the block-32 Hadamard in registers) must keep 64; [`tiles`] refuses
    /// anything else, because `lut4_tiles.metal` has no `static_assert` of its own to catch it -- the note at
    /// `a_compatible_down_module_moves_its_rotation_into_the_epilogue` describes Python's shader, not this one.
    pub bn: i32,
    /// Row groups per threadgroup (`RG`).
    pub rg: i32,
    /// Whether the weight tile is double-buffered (`DB`).
    pub db: bool,
    /// Tiles across the grid's x axis (`TX`).
    pub tx: i32,
}

impl Plan {
    /// Rows a threadgroup's tile holds (`BM`).
    #[must_use]
    pub const fn tile_rows(self) -> i32 {
        16 * self.tm * self.rg
    }

    /// Threads a threadgroup has: `RG` row groups of `BN / 16 / TNF` column groups of one simdgroup each.
    ///
    /// The `4` here was `BN / 16` evaluated at Python's fixed width, and it is what made `threads()` and the
    /// shader's `WN` agree; with `BN` a parameter both must read from the plan.
    #[must_use]
    pub const fn threads(self) -> i32 {
        32 * self.rg * ((self.bn / 16) / self.tn)
    }

    /// The threads that dequantize (`LT`): the largest power of two the
    /// threadgroup holds, at most 256.
    #[must_use]
    pub const fn loading_threads(self) -> i32 {
        let cap = if self.threads() < 256 {
            self.threads()
        } else {
            256
        };
        let mut lt = 32;
        while lt * 2 <= cap {
            lt *= 2;
        }
        lt
    }

    /// Columns one threadgroup writes: `BN / 2` when paired (half the staged rows are the up projection) and
    /// `BN` otherwise. The shader's folded epilogue needs this at least 32.
    #[must_use]
    pub const fn out_step(self, paired: bool) -> i32 {
        if paired { self.bn / 2 } else { self.bn }
    }

    /// Whether the plan is one the kernel takes (`Plan.valid`).
    ///
    /// `bn / 16 % tn == 0` is the shader's `WN = (BN / 16) / TNF`: a threadgroup's column fragments must
    /// divide into whole simdgroups, and `threads()` above is computed from the same quotient, so a plan that
    /// fails it would size the grid for one geometry and launch another.
    #[must_use]
    pub const fn valid(self) -> bool {
        (self.tm == 2 || self.tm == 4)
            && (self.tn == 2 || self.tn == 4)
            && (self.bn == 32 || self.bn == 64)
            && (self.bn / 16) % self.tn == 0
            && 1 <= self.rg
            && self.rg <= 16
            && 32 <= self.threads()
            && self.threads() <= 1024
            && self.tx >= 0
    }
}

/// The switch that forces the tiling of both products (`ENV_PLAN`), a
/// measuring knob: `tm=2,tn=4,rg=3,db=1,tx=0`.
pub const PLAN_ENV: &str = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN";
/// The switch that forces the tiling of the gate/up product
/// (`ENV_PLAN_GATEUP`), ahead of [`PLAN_ENV`].
pub const PLAN_GATE_UP_ENV: &str = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP";
/// The switch that forces the tiling of the down product, which every
/// unpaired call is (`ENV_PLAN_DOWN`), ahead of [`PLAN_ENV`].
pub const PLAN_DOWN_ENV: &str = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN";

/// The sign and digits of a Python `int(text)` literal in the ASCII forms a
/// plan switch holds: surrounding whitespace, an optional sign, digits with
/// single underscores between them; none for any other text.
fn python_digits(text: &str) -> Option<(bool, String)> {
    let text = text.trim();
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let underscores_between_digits = !digits.starts_with('_')
        && !digits.ends_with('_')
        && !digits.contains("__")
        && digits.chars().all(|c| c.is_ascii_digit() || c == '_');
    if digits.is_empty() || !underscores_between_digits {
        return None;
    }
    Some((negative, digits.replace('_', "")))
}

/// Python's `int(text)` ([`python_digits`]) as an `i32`. A value past `i32`
/// is none. For `tm`, `tn` and `rg` Python's [`Plan::valid`] refuses such a
/// value too. For `tx` Python takes it and its launch fails, where here the
/// switch is skipped.
fn python_int(text: &str) -> Option<i32> {
    let (negative, digits) = python_digits(text)?;
    let value: i64 = digits.parse().ok()?;
    i32::try_from(if negative { -value } else { value }).ok()
}

/// A plan switch's value as Python's `_parse_plan_env` reads it: `key=value`
/// fields joined by commas over `tm` (default 2), `tn` (2), `rg` (required),
/// `db` (1) and `tx` (0), case ignored; a zero `tm` or `tn` is the default.
/// An unknown key, an unparsable value, no `rg`, or a plan that is not
/// [`Plan::valid`] is none.
#[must_use]
pub fn parse_plan(raw: &str) -> Option<Plan> {
    let raw = raw.trim().to_lowercase();
    if raw.is_empty() {
        return None;
    }
    let (mut tm, mut tn, mut rg, mut db, mut tx) = (2, 2, None, true, 0);
    // A port extension: Python's `_parse_plan_env` has no `bn` and returns None on an unknown key, so a body
    // carrying one is accepted here and rejected there. That is deliberate for a measuring knob -- the whole
    // point is to price a width Python's table does not offer -- and it is why the default stays Python's 64.
    let mut bn = 64;
    for part in raw.split(',') {
        let (key, value) = part.split_once('=').unwrap_or((part, ""));
        let slot = match key.trim() {
            "tm" => &mut tm,
            "tn" => &mut tn,
            "tx" => &mut tx,
            "bn" => &mut bn,
            "rg" => {
                rg = Some(python_int(value)?);
                continue;
            }
            // `bool(int(value))`: any nonzero value, however long.
            "db" => {
                db = python_digits(value)?.1.bytes().any(|d| d != b'0');
                continue;
            }
            _ => return None,
        };
        *slot = python_int(value)?;
    }
    let or_two = |v: i32| if v == 0 { 2 } else { v };
    let plan = Plan {
        tm: or_two(tm),
        tn: or_two(tn),
        bn,
        rg: rg?,
        db,
        tx,
    };
    plan.valid().then_some(plan)
}

/// The environment switch a call of this pairing consults, ahead of [`PLAN_ENV`].
///
/// Split out so a test can pin which name a paired call reads: Python's
/// `_forced_plan` takes `paired: bool | None` and consults `ENV_PLAN_GATEUP` only
/// when it is exactly `True`, so a caller that hardcodes an unpaired call makes
/// `MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP` unreachable rather than merely unused.
#[must_use]
pub const fn plan_env_name(paired: bool) -> &'static str {
    if paired {
        PLAN_GATE_UP_ENV
    } else {
        PLAN_DOWN_ENV
    }
}

/// The plan a switch forces (`_forced_plan`): the product's own switch when
/// it parses, else [`PLAN_ENV`].
fn forced_plan(paired: bool) -> Option<Plan> {
    let read = |name: &str| std::env::var(name).ok().as_deref().and_then(parse_plan);
    read(plan_env_name(paired)).or_else(|| read(PLAN_ENV))
}

/// The tiling for a call of `rows` routed rows over `experts` experts,
/// Python's `plan`: a forced plan when a switch sets one, else by mean rows
/// per expert, with the dual-die plans from 65 GPU cores (`gpu_cores`, or
/// [`gpu_core_count`] on a GPU with tensor units when `None`).
#[must_use]
pub fn plan(rows: i32, experts: i32, paired: bool, bits: i32, gpu_cores: Option<u32>) -> Plan {
    plan_at(rows, experts, paired, bits, gpu_cores, true)
}

/// Rows per expert from which an unfolded launch takes Python's wide plan ([`plan_at`]).
const NARROW_ROWS: i32 = 128;

/// [`plan`], with the one fact the table cannot infer: whether this launch's epilogue carries the block-32
/// rotation fold.
///
/// `folded` is `PAIR && OUT_H32` as the shader sees it. A folded epilogue spreads 32 output columns across
/// `BN / 2` staged weight rows, so it needs `BN = 64`; every other launch may stage 32 rows, which doubles the
/// column tiles and halves the threadgroup memory -- the residency lever, since a decode forward's 8 pairs fit
/// inside a row tile that already bottoms out at 32 rows. Plain [`plan`] passes `true`, the conservative
/// default: an unknown caller gets Python's width rather than an illegal plan.
///
/// The evidence, all 2026-12-24 on one binary: **-5.5% decode ms/token served with 0/18 text-sha mismatches**
/// (`results/portwide-20261224`), **-7.4% `engine.cache_eval`**, and 10/10 identical token sequences on the
/// block-verify lane with identical acceptance vectors. The same run holds the plan for prompt chunks: its
/// `port-wide` arms forced it at every width, and an 8,249-token prompt's first token came 42 and 50 ms sooner
/// (1.903 to 1.861 and 1.853 s, six rounds each; 10 and 11 ms at 2,105 tokens) with the same text. Its 2,048-row
/// chunks route 80 rows an expert, so the narrow plan stands for unfolded launches below [`NARROW_ROWS`] and a
/// wider chunk keeps Python's plan until one is timed.
#[must_use]
pub fn plan_at(
    rows: i32,
    experts: i32,
    paired: bool,
    bits: i32,
    gpu_cores: Option<u32>,
    folded: bool,
) -> Plan {
    if let Some(forced) = forced_plan(paired) {
        return forced;
    }
    let p = |tm, tn, rg, tx| Plan {
        tm,
        tn,
        bn: 64,
        rg,
        db: true,
        tx,
    };
    let per_expert = rows / experts.max(1);
    let chunk = !folded && !paired && bits < 8 && per_expert < NARROW_ROWS;
    if per_expert < 48 || chunk {
        // The narrow width, wherever the fold does not forbid it: 32 staged rows instead of 64 doubles the
        // column tiles (`OUTC / (BN / 2)` paired, `OUTC / BN` plain) and halves the staged tile from 9,216 B,
        // which is what lets more than one threadgroup per core stay resident.
        return Plan {
            bn: if folded { 64 } else { 32 },
            ..p(2, 2, 2, 32)
        };
    }
    // Read only where it can change the plan, as the core count is read
    // from `ioreg` the first time: an unpaired call under 8 bits takes the same
    // plan on one die or two. That shortcut covers the `down_proj` product only —
    // a paired `lut4_lm` gate+up call reaches the `paired` arms below once it has
    // 48 or more rows per expert, exactly as Python's non-dual-die branch does.
    if !paired && bits < 8 {
        return p(2, 4, 4, 32);
    }
    let dual_die = match gpu_cores {
        Some(cores) => cores >= 65,
        None => crate::tensor_units() && gpu_core_count() >= 65,
    };
    match (dual_die, paired) {
        (false, true) => p(2, 2, 3, 0),
        (true, true) if bits >= 8 && per_expert >= 128 => p(2, 4, 8, 32),
        (true, true) => p(2, 2, 4, 32),
        (true, false) if bits >= 8 => {
            if per_expert >= 128 {
                p(2, 4, 8, 32)
            } else {
                p(2, 2, 4, 32)
            }
        }
        // The down product is ten K blocks deep and wide: a simdgroup that
        // holds 64 columns loads each row fragment once for two products.
        (_, false) => p(2, 4, 4, 32),
    }
}

/// The GPU's core count, read once as Python's `gpu_core_count` reads it: the
/// first positive `gpu-core-count` of an `IOAccelerator` service, else by the
/// architecture's suffix (`d` 80, `s` 40, `p` 6), else 10.
#[must_use]
pub fn gpu_core_count() -> u32 {
    static CORES: OnceLock<u32> = OnceLock::new();
    *CORES.get_or_init(|| {
        registry_core_count().unwrap_or_else(|| cores_by_architecture(crate::gpu_architecture()))
    })
}

/// The first positive `"gpu-core-count" = N` that `ioreg` lists for an
/// `IOAccelerator` service.
fn registry_core_count() -> Option<u32> {
    let output = Command::new("/usr/sbin/ioreg")
        .args(["-r", "-c", "IOAccelerator", "-d", "1"])
        .output()
        .ok()?;
    core_count_in(&String::from_utf8_lossy(&output.stdout))
}

/// The first positive `"gpu-core-count" = N` in `ioreg`'s listing.
fn core_count_in(listing: &str) -> Option<u32> {
    listing
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once('=')?;
            (key.trim() == "\"gpu-core-count\"")
                .then(|| value.trim().parse::<u32>().ok())
                .flatten()
        })
        .find(|&cores| cores > 0)
}

/// Python's fallback by architecture name (`_parse_gpu_gen`: two digits and
/// a suffix at the end, such as `applegpu_g17s`).
fn cores_by_architecture(architecture: Option<&str>) -> u32 {
    let suffix = architecture.and_then(|name| {
        let name = name.trim().to_lowercase();
        let bytes = name.as_bytes();
        let n = bytes.len();
        (n >= 3
            && bytes[n - 3].is_ascii_digit()
            && bytes[n - 2].is_ascii_digit()
            && b"pgsd".contains(&bytes[n - 1]))
        .then(|| bytes[n - 1])
    });
    match suffix {
        Some(b'd') => 80,
        Some(b's') => 40,
        Some(b'p') => 6,
        _ => 10,
    }
}

// Reused constant arrays, keyed by a literal kind plus the length that distinguishes instances.
//
// A plain comment because a `thread_local!` invocation cannot carry a doc comment at all. The cache is
// thread-local because an MLX array belongs to the device and stream of the thread that built it, and because
// a shared cache would put a lock on the hottest path in the kernel.
thread_local! {
    static REUSED: std::cell::RefCell<std::collections::BTreeMap<(&'static str, i64), Array>> =
        const { std::cell::RefCell::new(std::collections::BTreeMap::new()) };
}

/// Return the array cached under `(kind, len)`, building and storing it on a miss.
///
/// Legal only because MLX ops are functional — a cached array handed to a kernel or a scatter is never written
/// through. That is asserted in `tests/const_reuse.rs` rather than assumed from a rustdoc line that reads
/// ambiguously between in-place and copy: if the scatter mutated its base, sharing one seed across 40 layers
/// would corrupt every projection after the first, and corrupt it silently, since each set of counts still
/// looks plausible on its own.
///
/// `site` is noted **only on a miss**, so the G4 census counts nodes actually created rather than calls made.
/// Noting before the lookup — as this first did — makes a reused array still read as a dispatch, and the count
/// then lies in the same direction as a missing counter.
///
/// # Errors
///
/// Whatever `make` returns on a miss.
fn reused(
    kind: &'static str,
    len: i64,
    site: &'static str,
    make: impl FnOnce() -> Result<Array>,
) -> Result<Array> {
    REUSED.with(|cache| {
        if let Some(hit) = cache.borrow().get(&(kind, len)) {
            return Ok(hit.clone());
        }
        crate::launches::note(site);
        let built = make()?;
        cache.borrow_mut().insert((kind, len), built.clone());
        Ok(built)
    })
}

/// The `[experts]` int32 zeros `schedule()` scatters expert counts into.
///
/// # Errors
///
/// Fails when MLX rejects the shape.
fn seed_counts(experts: i32) -> Result<Array> {
    reused(
        "schedule.zeros_experts",
        i64::from(experts),
        "lut4.schedule.zeros",
        || Ok(zeros_dtype(&[experts], Dtype::Int32)?),
    )
}

/// The `[rows, 1]` int32 units `schedule()` adds.
///
/// # Errors
///
/// Fails when MLX rejects the shape.
fn seed_ones(rows: i32) -> Result<Array> {
    reused(
        "schedule.ones_rows",
        i64::from(rows),
        "lut4.schedule.ones",
        || Ok(ones_dtype(&[rows, 1], Dtype::Int32)?),
    )
}

/// The single `[1]` int32 zero both prefix sums are prefixed with.
///
/// # Errors
///
/// Fails when MLX rejects the shape.
fn seed_zero() -> Result<Array> {
    reused("schedule.zero", 1, "lut4.schedule.zeros", || {
        Ok(zeros_dtype(&[1], Dtype::Int32)?)
    })
}

/// Drop every cached constant array.
///
/// Tests call this so their node counts do not depend on what else ran on the same thread. Without it the
/// reuse cache silently makes census assertions order-dependent: a test expecting "the first `schedule()`
/// builds ten nodes" fails when an earlier test on that thread already built them — a flaky test, not a wrong
/// kernel.
pub fn clear_constants() {
    REUSED.with(|cache| cache.borrow_mut().clear());
}

/// Exclusive prefix sums over `experts` experts of `bm`-row tiles and of
/// routed rows, `[experts + 1]` `int32` each: `(tile_start, row_start)`, as
/// Python's `_schedule` computes them from the expert of every sorted row.
///
/// Three of its ten nodes are constants of shape and are reused across every projection in a forward; see
/// [`reused`]. This function keeps no result of its own -- `reuse_does_not_cache_the_schedule_result` guards
/// exactly that -- but its *caller* may: a block hands one [`super::RoutePlan`] to gate, up and down, and
/// `tiles` shares the answer between launches with the same tile-row count under
/// `MTPLX_LUT4_SCHEDULE_SHARE`. The scope of that sharing is one plan, built from one set of router indices
/// in one block in one step, so a reused result cannot belong to different routes.
///
/// # Errors
///
/// Fails when MLX rejects the shapes.
pub fn schedule(indices: &Array, experts: i32, bm: i32) -> Result<(Array, Array)> {
    let rows = indices.shape().first().copied().unwrap_or(0);
    // G4: every node this builder creates is a step the tile launch is paid for, and it runs once per
    // projection. Leaving it uncounted made the census report the MoE block at 18.5 steps a layer while the
    // block also builds a schedule per tile launch -- the undercount direction, the one that inflates a future
    // reduction. Each op is counted where it is called rather than by a constant, so the number cannot drift
    // when this function changes. It is the reason a *reduction* here is visible at all: an uncounted op is
    // invisible to `Census::total()`, which sums only the sites it was told about.
    //
    // The three seed arrays are constants of shape: every layer of a forward has the same expert count and the
    // same routed-row count, so `reused` builds each once per thread instead of once per projection. Reuse is
    // safe because the scatter is functional (`tests/const_reuse.rs` asserts the base is untouched and that
    // two different index sets sharing one seed stay independent). This function still runs its scatter and
    // prefix sums on every call it is handed; what changed on 2026-12-24 is that a block no longer hands it
    // three calls, because `tiles` shares the answer across launches of one `RoutePlan`.
    let base = seed_counts(experts)?;
    let ones = seed_ones(rows)?;
    crate::launches::note("lut4.schedule.scatter_add");
    let counts = scatter_add_single(base, indices, ones, 0)?;
    let zero = seed_zero()?;
    crate::launches::note("lut4.schedule.cumsum");
    let row_cum = counts.cumsum(None, None, None)?;
    crate::launches::note("lut4.schedule.concatenate");
    let row_start = concatenate(&[zero.clone(), row_cum], 0)?;
    crate::launches::note("lut4.schedule.add");
    let shifted = counts.add(Array::from_int(bm - 1))?;
    crate::launches::note("lut4.schedule.floor_divide");
    let tiles = shifted.floor_divide(Array::from_int(bm))?;
    crate::launches::note("lut4.schedule.cumsum");
    let tile_cum = tiles.cumsum(None, None, None)?;
    crate::launches::note("lut4.schedule.concatenate");
    let tile_start = concatenate(&[zero, tile_cum], 0)?;
    Ok((tile_start, row_start))
}

/// A kernel launch's grid and threadgroup sizes, in threads.
pub type Launch = ((i32, i32, i32), (i32, i32, i32));

/// A launch's grid and threadgroup size, in threads, as Python's `_launch`
/// sizes them for an unpaired product of `rows` routed rows, `experts`
/// experts and `out_cols` output columns; `None` for a plan that is not
/// [`Plan::valid`], or when a size passes `i32` (a forced plan's swizzle
/// width can), where Python's launch fails.
#[must_use]
pub fn tile_launch(rows: i32, experts: i32, out_cols: i32, plan: Plan) -> Option<Launch> {
    tile_launch_for(rows, experts, out_cols, plan, false)
}

/// The launch as Python's `_launch` sizes it for either pairing.
///
/// A paired threadgroup consumes `BN` weight rows to write `BN / 2` columns,
/// because each column takes one gate row and one up row, so Python divides the
/// output width by `BN // 2` there instead of `BN` and the grid doubles in
/// width. The tile count is unchanged: it is still one partial tile per expert.
#[must_use]
pub fn tile_launch_for(
    rows: i32,
    experts: i32,
    out_cols: i32,
    plan: Plan,
    paired: bool,
) -> Option<Launch> {
    if !plan.valid() {
        return None;
    }
    let bm = plan.tile_rows();
    let threads = plan.threads();
    // Every expert adds at most one partial tile.
    let tiles = rows
        .checked_add(bm - 1)?
        .checked_div(bm)?
        .checked_add(experts)?;
    let cols = out_cols / plan.out_step(paired);
    let grid = if plan.tx > 0 {
        let swizzled = tiles.checked_add(plan.tx - 1)? / plan.tx;
        (
            plan.tx.checked_mul(threads)?,
            swizzled.checked_mul(cols)?,
            1,
        )
    } else {
        (cols.checked_mul(threads)?, tiles, 1)
    };
    Some((grid, (threads, 1, 1)))
}

/// The FWHT32 kernel's grid width and threadgroup size for `rows` rows of
/// `width` values, as `_rotate_lut4_input` sizes them: four threads to a
/// 32-wide block, 256 to a threadgroup, or the threads rounded up to a
/// whole simdgroup when fewer.
#[must_use]
pub fn fwht32_launch(rows: i64, width: i64) -> (i64, i64) {
    let threads = rows * (width / 32) * 4;
    let group = if threads >= 256 {
        256
    } else {
        ((threads + 31) / 32 * 32).max(32)
    };
    ((threads + group - 1) / group * group, group)
}

thread_local! {
    /// This thread's FWHT32 kernel, built on first use: a [`MetalKernel`] is
    /// not `Send`, so every thread owns its own.
    static FWHT32_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    /// This thread's tile kernel, built on first use.
    static TILES_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// Run `kernel`, built by `build` on this thread's first use.
fn with_kernel<T>(
    slot: &'static std::thread::LocalKey<RefCell<Option<MetalKernel>>>,
    build: fn() -> Result<MetalKernel>,
    run: impl FnOnce(&MetalKernel) -> Result<T>,
) -> Result<T> {
    slot.with(|cell| {
        let mut cell = cell.borrow_mut();
        if cell.is_none() {
            *cell = Some(build()?);
        }
        let kernel = cell
            .as_ref()
            .ok_or_else(|| Error::Format("a lut4_lm kernel is missing".into()))?;
        run(kernel)
    })
}

fn build_fwht32() -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        FWHT32_NAME,
        &["x", "signs"],
        &["y"],
        FWHT32_SOURCE,
        MetalKernelOptions {
            header: FWHT32_HEADER.to_owned(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

fn build_tiles() -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        TILES_NAME,
        &[
            "x",
            "w",
            "scales",
            "biases",
            "wu",
            "scales_u",
            "biases_u",
            "tile_start",
            "row_start",
            "row_map",
            "out_signs",
        ],
        &["y"],
        TILES_SOURCE,
        MetalKernelOptions {
            header: cached_tile_header()?.to_owned(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

/// Python's stand-in for absent signs (`_no_signs`): four `int8` ones,
/// bound where the kernel's `HAS_SIGNS` or `HAS_OUT_SIGNS` is false.
fn no_signs() -> Result<Array> {
    Ok(ones_dtype(&[4], Dtype::Int8)?)
}

/// The FWHT32 rotation of `x`'s rows on the GPU (`[..., width]`, bf16 or
/// f16, `width` a nonzero multiple of 32): each 32-wide block multiplied by
/// its `signs` (`[width]`, int8, bf16, f16 or f32) when given, transformed in
/// Sylvester order, scaled by `1 / sqrt(32)` in float32 and rounded to `x`'s
/// dtype. Python's `_rotate_lut4_input` on its kernel path.
///
/// # Errors
///
/// Fails when the shapes or dtypes are not ones the kernel takes, or when
/// MLX rejects the launch.
pub fn fwht32(x: &Array, signs: Option<&Array>) -> Result<Array> {
    let width = x.shape().last().copied().unwrap_or(0);
    let half_width = matches!(x.dtype(), Dtype::Bfloat16 | Dtype::Float16);
    let signs_fit = signs.is_none_or(|s| {
        s.shape() == [width]
            && matches!(
                s.dtype(),
                Dtype::Int8 | Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32
            )
    });
    if x.size() == 0 || width < 32 || width % 32 != 0 || !half_width || !signs_fit {
        return Err(Error::Format(format!(
            "lut4_lm FWHT32 kernel: x {:?} {:?} with signs {:?}",
            x.shape(),
            x.dtype(),
            signs.map(|s| (s.shape().to_vec(), s.dtype()))
        )));
    }
    let size = i64::try_from(x.size()).map_err(|_| Error::Format("FWHT32: x too large".into()))?;
    let rows = size / i64::from(width);
    let (grid, group) = fwht32_launch(rows, i64::from(width));
    let as_i32 =
        |v: i64| i32::try_from(v).map_err(|_| Error::Format(format!("FWHT32: {v} threads")));
    let placeholder = no_signs()?;
    let signs_in = signs.unwrap_or(&placeholder);
    let flat = x.reshape(&[as_i32(rows)?, width])?;
    let template_args = vec![
        ("T".to_owned(), TemplateArg::Dtype(x.dtype())),
        ("ST".to_owned(), TemplateArg::Dtype(signs_in.dtype())),
        ("HAS_SIGNS".to_owned(), TemplateArg::Bool(signs.is_some())),
    ];
    let output = MetalKernelOutput {
        shape: x.shape().to_vec(),
        dtype: x.dtype(),
    };
    let (grid, group) = (as_i32(grid)?, as_i32(group)?);
    crate::launches::note("lut4.fwht32");
    with_kernel(&FWHT32_KERNEL, build_fwht32, |kernel| {
        // SAFETY: Each thread reads eight values (two four-wide loads) of
        // one 32-wide block of the row-contiguous `[rows, width]` input, and
        // the same eight of `signs` (`[width]`, checked above) when
        // HAS_SIGNS; it returns when its block is past the input, and writes
        // its own eight values of the output, which has the input's size.
        let outputs = unsafe {
            kernel.apply(
                &[&flat, signs_in],
                &[output],
                (grid, 1, 1),
                (group, 1, 1),
                MetalKernelApplyOptions {
                    template_args,
                    ..Default::default()
                },
            )?
        };
        outputs
            .into_iter()
            .next()
            .ok_or_else(|| Error::Format("the FWHT32 kernel returned no output".into()))
    })
}

/// The template arguments of a `lut4_lm` tile launch, in Python's order
/// (`_launch`'s `template=`).
///
/// `n` is the buffer's row count, which for a paired module is both projections'
/// rows; `UD` is Python's `up_rows`, equal to `n` whether paired (the same fused
/// buffer, read from `UOFF`) or not. `OUT_H32` follows the module's folded
/// down-projection rotation, and `HAS_OUT_SIGNS` only when that fold actually
/// carries signs: without them the epilogue binds `_no_signs()` and Python's
/// `out_sign_mode="pre"` transform runs unsigned. `OST` is the bound buffer's
/// dtype, `int8` in both the absent case and every pack seen here.
fn tile_template_args(
    x_dtype: Dtype,
    switch: &Lut4Switch,
    mapped: bool,
    plan: Plan,
) -> Vec<(String, TemplateArg)> {
    let n = switch.output_dims();
    let int = |name: &str, v: i32| (name.to_owned(), TemplateArg::Int(v));
    let flag = |name: &str, v: bool| (name.to_owned(), TemplateArg::Bool(v));
    let out_signs = switch
        .out_h32
        .then_some(switch.out_signs.as_ref())
        .flatten();
    vec![
        ("T".to_owned(), TemplateArg::Dtype(x_dtype)),
        ("ST".to_owned(), TemplateArg::Dtype(switch.scales.dtype())),
        (
            "OST".to_owned(),
            TemplateArg::Dtype(out_signs.map_or(Dtype::Int8, Array::dtype)),
        ),
        int("GS", switch.group_size),
        int("BITS", 4),
        int("KD", switch.input_dims()),
        int("ND", n),
        int("UD", n),
        int("UOFF", switch.up_offset()),
        int("OUTC", switch.output_cols()),
        int("ED", switch.experts()),
        flag("PAIR", switch.paired),
        flag("MAPPED", mapped),
        flag("LUT4", true),
        flag("OUT_H32", switch.out_h32),
        flag("HAS_OUT_SIGNS", out_signs.is_some()),
        // Python's wide verify of six to eight streams lists its tiles instead of prefix-summing them. The
        // port always prefix-sums.
        flag("DIRECT_TILES", false),
        int("TMF", plan.tm),
        int("TNF", plan.tn),
        // Bound, not assumed. The shader names this `BNW` and declares `constexpr int BN = BNW;`, because a
        // template parameter called `BN` would be SHADOWED by that line rather than feeding it -- the one
        // failure mode here that produces no error, only a kernel silently compiled at Python's width.
        // Two lines of the shader differ from Python's for this; `the_metal_text_is_pythons` normalizes
        // exactly those two and still pins the whole remaining text by digest.
        int("BNW", plan.bn),
        int("RG", plan.rg),
        flag("DB", plan.db),
        int("TX", plan.tx),
        int("LT", plan.loading_threads()),
    ]
}

/// The census site for one tile launch, naming the template flags that change what the launch *is*.
///
/// `PAIR`, `MAPPED`, `OUT_H32` and `HAS_OUT_SIGNS` are the flags that alter the work a threadgroup does, as
/// opposed to the dtype and dimension arguments that only size it (`LUT4` is constant `true` on this path). A
/// count that cannot tell the specializations apart is the ambiguity that cost a day in #60: `MAPPED` alone
/// moved the same plan pair from -9.5% to +66.8% at the same row count.
///
/// The name is assembled by nested `str` concatenation so it stays `&'static` without a leak or an allocation,
/// and the whole matrix is spelled out rather than formatted at runtime.
fn tile_site(switch: &Lut4Switch, mapped: bool) -> &'static str {
    // Eight named variants: PAIR x MAPPED x OUT_H32. HAS_OUT_SIGNS is only ever true when OUT_H32 is, and the
    // kernel reads it as "there is a sign array to apply", so it is folded into the h32 name below.
    // HAS_OUT_SIGNS is `out_h32.then_some(out_signs.as_ref()).flatten().is_some()`, so a present array is what
    // the kernel template binds; `Option::is_some` is the same predicate.
    let signs = switch.out_h32 && switch.out_signs.is_some();
    match (switch.paired, mapped, switch.out_h32, signs) {
        (true, true, true, true) => "lut4.tiles.pair.mapped.h32.signed",
        (true, true, true, false) => "lut4.tiles.pair.mapped.h32",
        (true, true, false, _) => "lut4.tiles.pair.mapped",
        (true, false, true, true) => "lut4.tiles.pair.contig.h32.signed",
        (true, false, true, false) => "lut4.tiles.pair.contig.h32",
        (true, false, false, _) => "lut4.tiles.pair.contig",
        (false, true, true, true) => "lut4.tiles.apart.mapped.h32.signed",
        (false, true, true, false) => "lut4.tiles.apart.mapped.h32",
        (false, true, false, _) => "lut4.tiles.apart.mapped",
        (false, false, true, true) => "lut4.tiles.apart.contig.h32.signed",
        (false, false, true, false) => "lut4.tiles.apart.contig.h32",
        (false, false, false, _) => "lut4.tiles.apart.contig",
    }
}

/// The projection of routed rows by `switch`'s experts on the tile kernel,
/// as `[rows, 1, out]` in `x`'s dtype: row `i` is expert `indices[i]` times
/// row `row_map[i]` of `x` (`[n, 1, in]` or `[n, in]`, already rotated), or
/// row `i` without a map. `indices` (`[rows]`, `uint32`) must be sorted by
/// expert. Python's `_launch` with `lut4=True`; `out` is the width the module
/// writes, which for a paired gate+up buffer is half its rows, since the kernel
/// emits `silu(gate) * up` for each column in its epilogue.
///
/// Every index must name one of the experts and every row map entry a row
/// of `x`, as every MLX gather requires of its indices: the kernel reads
/// where they point. [`Lut4Switch::forward`] passes the router's indices and
/// a map it builds from their order.
///
/// # Errors
///
/// Fails when `switch`'s fields no longer agree
/// ([`Lut4Switch::holds_its_shapes`]); when `indices` are not 1-D; when
/// `x`'s rows are not `in` wide; when without a map `x` holds other than one
/// row a pair, or a map is not `[rows]` of `uint32`; when `plan` is not
/// valid or its launch passes `i32`; or when MLX rejects the shapes or the
/// launch.
pub(crate) fn tiles(
    x: &Array,
    row_map: Option<&Array>,
    switch: &Lut4Switch,
    indices: &Array,
    plan: Plan,
    route: Option<&super::RoutePlan>,
) -> Result<Array> {
    if !switch.holds_its_shapes() {
        return Err(Error::Format(
            "lut4_lm tiles: the projection's fields no longer agree".into(),
        ));
    }
    // The folded epilogue runs a block-32 Hadamard across the columns one threadgroup writes, so it needs
    // `OUT_STEP >= 32`. Python's shader has a `static_assert` for that (`BN / 2 % 32 == 0`); this one has no
    // such assert, so the host refuses the combination instead of compiling a kernel that would read past its
    // own column group. Paired halves the width, which is why only a folded *paired* launch is restricted.
    if switch.paired && switch.out_h32 && plan.out_step(true) < 32 {
        return Err(Error::Format(format!(
            "lut4_lm tiles: a paired folded launch needs BN / 2 >= 32, got BN {}",
            plan.bn
        )));
    }
    let rows = indices.shape().first().copied().unwrap_or(0);
    let experts = switch.experts();
    let k = switch.input_dims();
    let out_cols = switch.output_cols();
    let fits = indices.ndim() == 1
        && x.shape().last() == Some(&k)
        && match row_map {
            None => x.size() == super::dims(rows) * super::dims(k),
            Some(map) => map.shape() == [rows] && map.dtype() == Dtype::Uint32,
        };
    if !fits {
        return Err(Error::Format(format!(
            "lut4_lm tiles: rows {:?}, indices {:?}, row map {:?} for {k} inputs",
            x.shape(),
            indices.shape(),
            row_map.map(|m| (m.shape().to_vec(), m.dtype()))
        )));
    }
    // A block calls this three times -- gate, up, down -- over one set of routes, and the schedule below
    // depends on nothing but those routes, the expert count and this plan's tile rows. Building it per call
    // was seven graph nodes apiece: 707 of a one-row decode forward's 1,884 counted steps, on arrays of 256
    // and 8 entries. `schedule_share` lets the first launch of a `bm` pay for it and the rest read it, which
    // changes no value the kernel sees -- it is the same array -- so the gate on this lane is the token
    // table, not a tolerance.
    let (tile_start, row_start) =
        if let Some(shared) = route.and_then(|route| route.schedule_for(plan.tile_rows())) {
            shared
        } else {
            let built = schedule(indices, experts, plan.tile_rows())?;
            if let Some(route) = route {
                route.remember_schedule(plan.tile_rows(), &built);
            }
            built
        };
    let (grid, group) =
        tile_launch_for(rows, experts, out_cols, plan, switch.paired).ok_or_else(|| {
        Error::Format(format!(
            "lut4_lm tiles: {rows} rows over {experts} experts with {plan:?} pass a launch's i32 sizes"
        ))
    })?;
    // Bound where `LUT4` is true and never read (`_no_bias`), as are the
    // absent row map (`_no_map`) and output signs (`_no_signs`). The signs are
    // real only when this module folds `down_proj`'s rotation into its epilogue.
    // Counted as the nodes they are. These three exist only to bind a template flag that never reads its
    // argument (`_no_bias`, `_no_map`, `_no_signs`), so they are dispatch the kernel does not need -- exactly
    // the overhead a grouped lane would remove, and leaving them out would flatter the current block. Named
    // under `lut4.bind`, not `lut4.tiles`, so a query for tile *launches* cannot silently absorb them: that
    // collision is what the census-vs-tally cross-check in `tests/lut4_pairing.rs` caught.
    //
    // Built once per dtype instead of once per projection: the values are constants, and all 40 layers of a
    // forward bind the same flags. Reuse is legal only because MLX ops are functional; asserted in
    // `tests/const_reuse.rs` rather than assumed from a rustdoc line.
    let no_bias = reused(
        "tile.no_bias",
        i64::from(u32::from(x.dtype() == Dtype::Float16)),
        "lut4.bind.placeholder",
        || Ok(zeros_dtype(&[1], x.dtype())?),
    )?;
    let no_map = reused("tile.no_map", 16, "lut4.bind.placeholder", || {
        Ok(zeros_dtype(&[16], Dtype::Uint32)?)
    })?;
    let placeholder = reused("tile.no_signs", 4, "lut4.bind.placeholder", no_signs)?;
    let out_signs = match (&switch.out_signs, switch.out_h32) {
        (Some(signs), true) => signs,
        _ => &placeholder,
    };
    // A view, not a kernel: MLX builds `reshape` without launching. Counted under its own name so the record
    // can separate nodes that dispatch from nodes that only relabel, rather than mixing them into one total.
    crate::launches::note("lut4.bind.view");
    let flat = x.reshape(&[-1, k])?;
    let template_args = tile_template_args(x.dtype(), switch, row_map.is_some(), plan);
    // G4's census names the *specialization*, not just the kernel. One source file compiles to many different
    // launches depending on these flags, and #60 lost a day to exactly that: `MAPPED` alone moved the same plan
    // pair from -9.5% to +66.8% at the same row count. A count that cannot tell the two apart is the ambiguity
    // that produced the wrong conclusion, so it is resolved here at the launch site.
    crate::launches::note(tile_site(switch, row_map.is_some()));
    let output = MetalKernelOutput {
        shape: vec![rows, out_cols],
        dtype: x.dtype(),
    };
    let y = with_kernel(&TILES_KERNEL, build_tiles, |kernel| {
        // SAFETY: A threadgroup reads the 64 weight rows and scales of one
        // expert inside `[experts, out, in / 8]` and `[experts, out,
        // in / group]`, and the rows of `x` that `row_map` (or the sorted
        // position) names for the rows of its tile, which `tile_start` and
        // `row_start` bound to the routed rows; threadgroups past the last
        // tile return. It writes only its tile's rows of its columns — 64
        // unpaired, 32 when paired, where it reads the up half from `UOFF` —
        // so each element of `[rows, out]` is written once.
        let outputs = unsafe {
            kernel.apply(
                &[
                    &flat,
                    &switch.weight,
                    &switch.scales,
                    &no_bias,
                    &switch.weight,
                    &switch.scales,
                    &no_bias,
                    &tile_start,
                    &row_start,
                    row_map.unwrap_or(&no_map),
                    out_signs,
                ],
                &[output],
                grid,
                group,
                MetalKernelApplyOptions {
                    template_args,
                    ..Default::default()
                },
            )?
        };
        outputs
            .into_iter()
            .next()
            .ok_or_else(|| Error::Format("the tile kernel returned no output".into()))
    })?;
    Ok(y.reshape(&[rows, 1, out_cols])?)
}

#[cfg(test)]
mod tests {
    use mlx_rs::ops::indexing::{IndexOp, take_axis};
    use mlx_rs::ops::{argsort_axis, bitwise_or};
    use mlx_rs::{Array, Dtype, random};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{
        FWHT32_SOURCE, LUT4_HEADER, Plan, TILES_SOURCE, cores_by_architecture, fwht32_launch,
        parse_plan, plan, plan_at, python_int, schedule, tile_header, tile_launch, tile_launch_for,
        tile_template_args,
    };
    use crate::lut4::tests::{digest, host_f32, int};
    use crate::{Lut4Half, Lut4Switch, Result};
    use mlx_rs::fast::TemplateArg;

    const TOP_K: i32 = 8;

    fn python() -> Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tools/parity/lut4-kernel-ref.json"
        );
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        serde_json::from_str(&text).expect("lut4-kernel-ref.json")
    }

    fn text_digest(text: &str) -> String {
        format!("{:x}", Sha256::digest(text.as_bytes()))
    }

    /// The 16-bit values of a bf16 or f16 array, row-major.
    fn bits16(x: &Array) -> Result<Vec<u16>> {
        let raw = x.view_dtype(Dtype::Uint16)?.reshape(&[-1])?;
        raw.eval()?;
        Ok(raw.as_slice::<u16>().to_vec())
    }

    /// A case's experts: its own count, or the file's.
    fn experts_of(case: &Value, file: i32) -> i32 {
        case["experts"]
            .as_i64()
            .map_or(file, |e| i32::try_from(e).unwrap_or(file))
    }

    /// A case's inputs, drawn as `lut4_kernel_ref.py` draws them: codes,
    /// scales, signs, the rows of `x` and the `[tokens, 8]` router indices.
    /// Codes are nibbles packed by shifts, or (`"draw": "halves"`) two
    /// 16-bit halves of each word.
    fn draw(case: &Value, experts: i32) -> Result<[Array; 5]> {
        let seed = u64::try_from(int(case, "seed")).unwrap_or(0);
        let (inputs, outputs) = (int(case, "inputs"), int(case, "outputs"));
        let group = case["group_size"]
            .as_i64()
            .map_or(32, |g| i32::try_from(g).unwrap_or(32));
        let tokens = int(case, "tokens");
        let key = |offset: u64| random::key(seed + offset);
        let weight = if case["draw"] == "halves" {
            let shape = [experts, outputs, inputs / 8];
            let low = random::randint::<_, u32>(0, 1 << 16, &shape, &key(0)?)?;
            let high = random::randint::<_, u32>(0, 1 << 16, &shape, &key(5)?)?;
            bitwise_or(&low, high.left_shift(Array::from_slice(&[16_u32], &[1]))?)?
        } else {
            let nibbles =
                random::randint::<_, u32>(0, 16, &[experts, outputs, inputs / 8, 8], &key(0)?)?;
            let shifts = Array::from_slice(&[0_u32, 4, 8, 12, 16, 20, 24, 28], &[8]);
            nibbles.left_shift(&shifts)?.sum_axis(-1, false)?
        };
        let scales = random::uniform::<_, f32>(
            0.01_f32,
            0.04_f32,
            &[experts, outputs, inputs / group],
            &key(1)?,
        )?
        .as_dtype(Dtype::Float16)?;
        let signs = random::randint::<_, i32>(0, 2, &[inputs], &key(2)?)?
            .multiply(Array::from_int(2))?
            .subtract(Array::from_int(1))?
            .as_dtype(Dtype::Int8)?;
        let rows = tokens * if case["form"] == "pair" { TOP_K } else { 1 };
        let dtype = if case["dtype"] == "float16" {
            Dtype::Float16
        } else {
            Dtype::Bfloat16
        };
        let x = random::normal::<f32>(&[rows, inputs], None, None, &key(3)?)?.as_dtype(dtype)?;
        let indices = random::randint::<_, i32>(0, experts, &[tokens, TOP_K], &key(4)?)?
            .as_dtype(Dtype::Uint32)?;
        Ok([weight, scales, signs, x, indices])
    }

    /// A case's projection over its drawn tensors.
    fn switch_of(
        case: &Value,
        weight: &Array,
        scales: &Array,
        signs: &Array,
    ) -> Result<Lut4Switch> {
        let block = case["hadamard_block"]
            .as_i64()
            .map_or(32, |b| i32::try_from(b).unwrap_or(32));
        let with_signs = case["signs"].as_bool().unwrap_or(true);
        Lut4Switch::new(
            "case",
            weight.clone(),
            scales.clone(),
            with_signs.then(|| signs.clone()),
            None,
            block,
        )
    }

    /// `SwitchGLU`'s call of a case: unsorted over tokens (`token`) or one
    /// row per pair (`pair`), or over the token rows copied in expert order
    /// (`sorted`, `_gather_sort`).
    fn call(switch: &Lut4Switch, case: &Value, x: &Array, indices: &Array) -> Result<Array> {
        let tokens = indices.shape()[0];
        let inputs = switch.input_dims();
        match case["form"].as_str() {
            Some("token") => switch.forward(&x.reshape(&[tokens, 1, 1, inputs])?, indices, false),
            Some("pair") => {
                switch.forward(&x.reshape(&[tokens, TOP_K, 1, inputs])?, indices, false)
            }
            _ => {
                let flat = indices.flatten(None, None)?;
                let order = argsort_axis(&flat, 0)?;
                let per_token = Array::from_int(TOP_K).as_dtype(order.dtype())?;
                let rows = take_axis(
                    &x.reshape(&[tokens, 1, inputs])?,
                    order.floor_divide(&per_token)?,
                    0,
                )?;
                switch.forward(&rows, &take_axis(&flat, &order, 0)?, true)
            }
        }
    }

    /// The tile header with Python's shim for Metal before 3.2 (macOS 14)
    /// around `integral_constant.h`. Metal 3.2 compiles the shim out, and the
    /// MLX the port links needs macOS 26.2, so the port leaves it out.
    fn with_macos_14_shim(header: &str, metal: &Value) -> String {
        let shim = |part: &str| {
            let text = metal["header_shim"][part].as_str().expect("a shim part");
            format!("{text}\n")
        };
        let path = "mlx/backend/metal/kernels/steel/utils/integral_constant.h";
        let vendored = crate::metal::vendored_header(path).expect("the vendored header");
        // Its last lines, from the first after its includes.
        let start = vendored.find("#pragma METAL internals").expect("a pragma");
        let body = format!("\n{}", &vendored[start..]);
        assert_eq!(header.matches(&body).count(), 1, "one integral_constant.h");
        let trait_name = "metal::remove_addrspace_t";
        assert!(body.contains(trait_name), "nothing left for the shim");
        let shimmed = body.replace(trait_name, "MTPLX_METAL_REMOVE_ADDRSPACE_T");
        header.replace(
            &body,
            &format!("{}{shimmed}{}", shim("before"), shim("after")),
        )
    }

    /// The Metal text the kernels are built from is Python's, byte for
    /// byte: the tile kernel's header (MLX's headers as `_mlx_headers`
    /// assembles them, then `_LUT4_HEADER`) but for a shim the port has no
    /// use for, its body, and the FWHT32 kernel's body.
    #[test]
    fn the_metal_text_is_pythons() -> Result<()> {
        let metal = &python()["metal"];
        assert_eq!(
            text_digest(&with_macos_14_shim(&tile_header()?, metal)),
            metal["tile_header"],
            "tile header"
        );
        // The port's tile shader differs from Python's in exactly two lines, both mechanical: `BN` is a
        // template parameter (`BNW`) so a narrow plan can stage fewer weight rows, and `WN` is therefore
        // derived from it instead of the literal 4. Restoring those two lines must reproduce Python's bytes
        // digest exactly -- that keeps the whole-file guard intact, and each `replace` is asserted so the
        // normalization cannot go stale and quietly pass against a third divergence.
        let mut python_tile = TILES_SOURCE.to_owned();
        for (ours, theirs) in [
            ("constexpr int BN = BNW;", "constexpr int BN = 64;"),
            (
                "constexpr int WN = (BN / 16) / TNF;",
                "constexpr int WN = 4 / TNF;",
            ),
        ] {
            assert!(
                python_tile.contains(ours),
                "the tile shader no longer contains {ours:?}: update the documented divergence, \
                 do not widen the normalization"
            );
            python_tile = python_tile.replace(ours, theirs);
        }
        assert_eq!(
            python_tile.matches("constexpr int BN =").count(),
            1,
            "BN is declared more than once in the shader"
        );
        assert_eq!(
            text_digest(&python_tile),
            metal["tile_source"],
            "tile source, apart from the two documented BN lines"
        );
        assert_eq!(
            text_digest(LUT4_HEADER),
            metal["lut4_header"],
            "LUT4 header"
        );
        assert_eq!(
            text_digest(FWHT32_SOURCE),
            metal["fwht32_source"],
            "FWHT32 source"
        );
        Ok(())
    }

    /// On a GPU with tensor units, every case `lut4_kernel_ref.py` recorded
    /// gives Python's kernels' bits at every output, with Python's tile
    /// plan and output shape: gate and up width and down's, one token,
    /// MTP3, block-8 and 3,064 to 3,072 pairs (both plans), unsorted through
    /// a row map and sorted without one, no signs, no rotation, groups of 64,
    /// and f16 rows; and at the pack's shapes (256 experts, 2,048 to 512 and
    /// 512 to 2,048), from one token to 16,384 pairs, both plans. The Metal
    /// text is vendored, so another MLX release changes no bit of it; a
    /// failure there means re-recording on that release, not a skip.
    #[test]
    fn the_kernels_match_pythons() -> Result<()> {
        if !crate::tensor_units() {
            eprintln!("skipped: this GPU has no tensor units");
            return Ok(());
        }
        let python = python();
        let mlx = mlx_rs::mlx_version()?;
        let release = format!(
            "recorded on MLX {}, run on {mlx}: on another release, re-record",
            python["mlx"].as_str().unwrap_or("no release")
        );
        let file_experts = int(&python, "experts");
        for case in python["cases"].as_array().expect("cases") {
            let name = case["name"].as_str().unwrap_or("?");
            let experts = experts_of(case, file_experts);
            let [weight, scales, signs, x, indices] = draw(case, experts)?;
            let digests = &case["digests"];
            // The pack-sized codes and scales are digested by their head.
            let prefix = |array: &Array| -> Result<Array> {
                Ok(match case["digest_head"].as_i64() {
                    Some(n) => array
                        .flatten(None, None)?
                        .index(..i32::try_from(n).unwrap_or(i32::MAX)),
                    None => array.clone(),
                })
            };
            for (what, array) in [
                ("weight", &prefix(&weight)?),
                ("scales", &prefix(&scales)?),
                ("signs", &signs),
                ("x", &x),
                ("indices", &indices),
            ] {
                assert_eq!(
                    digest(array)?,
                    digests[what],
                    "{name}: {what} drawn differently ({release})"
                );
            }
            let pairs = int(case, "tokens") * TOP_K;
            let tiling = plan(pairs, experts, false, 4, None);
            let want_plan: Vec<i64> = case["plan"]
                .as_array()
                .expect("plan")
                .iter()
                .map(|v| v.as_i64().unwrap_or(-1))
                .collect();
            assert_eq!(
                want_plan,
                [
                    tiling.tm,
                    tiling.tn,
                    tiling.rg,
                    i32::from(tiling.db),
                    tiling.tx
                ]
                .map(i64::from),
                "{name}: plan"
            );
            let switch = switch_of(case, &weight, &scales, &signs)?;
            let out = call(&switch, case, &x, &indices)?;
            let shape: Vec<i64> = out.shape().iter().map(|&d| i64::from(d)).collect();
            assert_eq!(serde_json::json!(shape), case["out_shape"], "{name}: shape");
            assert_eq!(out.dtype(), x.dtype(), "{name}: dtype");
            let bits = bits16(&out)?;
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            let head = bits
                .iter()
                .take(64)
                .map(|b| format!("{b:04x}"))
                .collect::<Vec<_>>()
                .concat();
            assert_eq!(head, case["out_head"], "{name}: first outputs ({release})");
            assert_eq!(
                format!("{:x}", Sha256::digest(&bytes)),
                case["out_sha256"],
                "{name}: outputs differ from Python's ({release})"
            );
            eprintln!("{name}: {} outputs, Python's bits", bits.len());
        }
        Ok(())
    }

    /// The FWHT32 kernel's output is the float32 rotation rounded once to
    /// the rows' dtype: bf16 and f16, with signs and without, at gate and
    /// up's width and down's.
    #[test]
    fn the_fwht32_kernel_rounds_the_reference_once() -> Result<()> {
        for (width, dtype, with_signs, seed) in [
            (2_048, Dtype::Bfloat16, true, 31),
            (512, Dtype::Bfloat16, true, 32),
            (2_048, Dtype::Bfloat16, false, 33),
            (512, Dtype::Float16, true, 34),
            (32, Dtype::Bfloat16, true, 35),
        ] {
            let key = random::key(seed)?;
            let x = random::normal::<f32>(&[5, 1, width], None, None, &key)?.as_dtype(dtype)?;
            let signs = random::randint::<_, i32>(0, 2, &[width], &random::key(seed + 100)?)?
                .multiply(Array::from_int(2))?
                .subtract(Array::from_int(1))?
                .as_dtype(Dtype::Int8)?;
            let signs = with_signs.then_some(signs);
            let got = super::fwht32(&x, signs.as_ref())?;
            assert_eq!(got.shape(), x.shape());
            let want = crate::lut4::fwht32(&x, signs.as_ref())?.as_dtype(dtype)?;
            assert_eq!(
                bits16(&got)?,
                bits16(&want)?,
                "{width} {dtype:?} {with_signs}"
            );
        }
        Ok(())
    }

    /// `_schedule` on skewed routes: experts 0, 2 and 5 of 6 hold 3, 2 and 1
    /// rows, in tiles of 2.
    #[test]
    fn the_schedule_is_pythons_prefix_sums() -> Result<()> {
        let indices = Array::from_slice(&[0_u32, 0, 0, 2, 2, 5], &[6]);
        let (tile_start, row_start) = schedule(&indices, 6, 2)?;
        assert_eq!(tile_start.dtype(), Dtype::Int32);
        assert_eq!(row_start.dtype(), Dtype::Int32);
        tile_start.eval()?;
        row_start.eval()?;
        assert_eq!(row_start.as_slice::<i32>(), [0, 3, 3, 5, 5, 5, 6]);
        assert_eq!(tile_start.as_slice::<i32>(), [0, 2, 2, 3, 3, 3, 4]);
        Ok(())
    }

    /// The tile kernel refuses rows it would read past: without a map, other
    /// than one row a pair; a map not `[rows]` of `uint32`; rows not `in`
    /// wide; indices not 1-D.
    #[test]
    fn the_tile_kernel_refuses_misfits() -> Result<()> {
        use mlx_rs::ops::zeros_dtype;
        let switch = Lut4Switch::new(
            "t",
            zeros_dtype(&[4, 64, 8], Dtype::Uint32)?,
            zeros_dtype(&[4, 64, 2], Dtype::Float16)?,
            None,
            None,
            0,
        )?;
        let tiling = plan(8, 4, false, 4, Some(40));
        let indices = zeros_dtype(&[8], Dtype::Uint32)?;
        let rows = |n: i32, k: i32| zeros_dtype(&[n, k], Dtype::Bfloat16);
        for (x, map, idx) in [
            (rows(4, 64)?, None, indices.clone()),
            (
                rows(4, 64)?,
                Some(zeros_dtype(&[4], Dtype::Uint32)?),
                indices.clone(),
            ),
            (
                rows(4, 64)?,
                Some(zeros_dtype(&[8], Dtype::Int32)?),
                indices.clone(),
            ),
            (rows(8, 32)?, None, indices.clone()),
            (rows(8, 64)?, None, zeros_dtype(&[2, 4], Dtype::Uint32)?),
        ] {
            let refused = super::tiles(&x, map.as_ref(), &switch, &idx, tiling, None);
            assert!(
                matches!(&refused, Err(crate::Error::Format(m)) if m.contains("lut4_lm tiles")),
                "{:?}",
                refused.map(|a| a.shape().to_vec())
            );
        }
        Ok(())
    }

    /// The tile launch's template arguments are Python's 22, in its order, plus exactly one of the port's own.
    ///
    /// `BNW` is the addition (Python bakes that width into the shader text instead); the list is compared
    /// exactly rather than as a subsequence so that any *further* addition reddens here.
    #[test]
    fn the_template_arguments_are_pythons() -> Result<()> {
        let switch = Lut4Switch::new(
            "t",
            mlx_rs::ops::zeros_dtype(&[4, 64, 8], Dtype::Uint32)?,
            mlx_rs::ops::zeros_dtype(&[4, 64, 2], Dtype::Float16)?,
            None,
            None,
            32,
        )?;
        let args = tile_template_args(
            Dtype::Bfloat16,
            &switch,
            true,
            plan(8, 4, false, 4, Some(40)),
        );
        let names: Vec<&str> = args.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            [
                "T",
                "ST",
                "OST",
                "GS",
                "BITS",
                "KD",
                "ND",
                "UD",
                "UOFF",
                "OUTC",
                "ED",
                "PAIR",
                "MAPPED",
                "LUT4",
                "OUT_H32",
                "HAS_OUT_SIGNS",
                "DIRECT_TILES",
                "TMF",
                "TNF",
                "BNW", // the port's one addition; Python bakes this width into the shader text instead
                "RG",
                "DB",
                "TX",
                "LT",
            ]
        );
        Ok(())
    }

    /// Unsorted outputs of the first tokens of a call, pair by pair, under
    /// both plans and in place or copied in expert order.
    fn pairs_of(out: &Array, tokens: i32) -> Result<Vec<u16>> {
        let n = out.shape()[out.ndim() - 1];
        let bits = bits16(&out.reshape(&[-1, n])?)?;
        Ok(bits[..usize::try_from(tokens * TOP_K * n).unwrap_or(0)].to_vec())
    }

    /// **Staging fewer weight rows must not change one bit.** `BN` sets how many of an expert's output rows a
    /// threadgroup stages per K block, which decides which threadgroup computes which output element -- never
    /// the order that element's K products are summed in. That is the whole claim the column-tiling experiment
    /// rests on, so it is asserted on the shader rather than argued: the same call through `tiles` at BN 64 and
    /// at BN 32 has to return identical bf16 payloads, element for element.
    ///
    /// Both widths are exercised at several row counts, including one that leaves a tile partly empty -- the
    /// shape where a masked-store mistake would show up -- and the assertion is on raw bits, not a tolerance,
    /// because a tolerance here would be indistinguishable from the numerics this is meant to rule out.
    #[test]
    fn a_narrower_tile_writes_the_same_bits() -> Result<()> {
        if !crate::tensor_units() {
            eprintln!("skipped: this GPU has no tensor units");
            return Ok(());
        }
        // outputs 128 keeps `holds_its_shapes` satisfied for both widths (it divides by Python's 64); the
        // unpaired form is the one a narrow plan is legal for -- a paired folded launch is refused below 64.
        let case = serde_json::json!({
            "seed": 90210, "inputs": 128, "outputs": 128, "tokens": 48, "form": "pair",
        });
        let [weight, scales, signs, x, indices] = draw(&case, 8)?;
        let switch = switch_of(&case, &weight, &scales, &signs)?;
        let flat = indices.flatten(None, None)?;
        // Both plans are written out rather than taken from `plan`, because the table's wide branch answers a
        // different row regime with TNF 4 -- and BN 32 with TNF 4 is not a plan at all. Only `bn` may differ
        // here, or the comparison measures something else.
        let base = Plan {
            tm: 2,
            tn: 2,
            bn: 64,
            rg: 2,
            db: true,
            tx: 32,
        };
        let narrow = Plan { bn: 32, ..base };
        assert!(base.valid() && narrow.valid(), "both widths are plans");
        for rows in [8_i32, 37, 48, 64] {
            let idx = flat.index(..rows);
            let input = x.index(..rows);
            let a = super::tiles(&input, None, &switch, &idx, base, None)?;
            let b = super::tiles(&input, None, &switch, &idx, narrow, None)?;
            a.eval()?;
            b.eval()?;
            assert_eq!(
                bits16(&a)?,
                bits16(&b)?,
                "BN 64 vs BN 32 differ at {rows} rows -- the staged width changed the arithmetic"
            );
        }
        Ok(())
    }

    /// A folded paired launch cannot take the narrow width: its epilogue runs a block-32 Hadamard across the
    /// `BN / 2` columns one threadgroup writes, and 16 is not 32. Python's shader asserts that in Metal; this
    /// port's shader has no `static_assert` at all, so the host refuses it -- which is what this pins.
    #[test]
    fn a_folded_paired_launch_refuses_a_narrow_tile() -> Result<()> {
        if !crate::tensor_units() {
            eprintln!("skipped: this GPU has no tensor units");
            return Ok(());
        }
        // A genuinely folded module: paired gate/up that took down_proj's rotation into its epilogue. An
        // ordinary `switch_of` module is unpaired, and would pass this test with the guard deleted entirely.
        let gate = module(1, 64, 128, 64, 32, true)?;
        let up = module(1, 64, 128, 64, 32, true)?;
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Lut4Half {
                weight: up.weight.clone(),
                scales: up.scales.clone(),
                signs: up.signs.clone(),
            },
            Some(64),
            32,
        )?;
        let down = module(1, 64, 64, 64, 32, true)?;
        let folded = fused
            .with_down_rotation(&down)
            .expect("a lut4_lm down module at block 32 qualifies");
        assert!(
            folded.paired && folded.out_h32,
            "the fixture is the guarded case"
        );
        let x = Array::zeros::<f32>(&[8, 128])?.as_dtype(Dtype::Bfloat16)?;
        let idx = Array::zeros::<u32>(&[8])?;
        let refused = super::tiles(
            &x,
            None,
            &folded,
            &idx,
            Plan {
                bn: 32,
                tn: 2,
                tm: 2,
                rg: 2,
                db: true,
                tx: 32,
            },
            None,
        );
        assert!(
            matches!(&refused, Err(crate::Error::Format(m)) if m.contains("BN / 2 >= 32")),
            "a narrow folded paired plan must be refused, got {:?}",
            refused.map(|a| a.shape().to_vec())
        );
        // Same call at Python's width still runs, so this is a width rule and not a blanket refusal.
        let allowed = super::tiles(
            &x,
            None,
            &folded,
            &idx,
            Plan {
                bn: 64,
                ..plan(8, 8, true, 4, Some(40))
            },
            None,
        );
        assert!(allowed.is_ok(), "BN 64 folded must still launch");
        Ok(())
    }

    /// A pair's output does not depend on the call it is in: the first
    /// tokens' pairs give the same bits alone (1, 4 and 9 tokens, the narrow
    /// plan) as among 384 tokens (3,072 pairs, the wide plan), and the same
    /// read in place through a row map as copied in expert order. The port's
    /// row-stable mode runs the unsorted call at every width on that.
    #[test]
    fn a_pairs_bits_do_not_depend_on_its_call() -> Result<()> {
        if !crate::tensor_units() {
            eprintln!("skipped: this GPU has no tensor units");
            return Ok(());
        }
        let case = serde_json::json!({
            "seed": 4242, "inputs": 2048, "outputs": 128, "tokens": 384, "form": "token",
        });
        let [weight, scales, signs, x, indices] = draw(&case, 64)?;
        let switch = switch_of(&case, &weight, &scales, &signs)?;
        let full = call(&switch, &case, &x, &indices)?;
        let sorted_case = serde_json::json!({ "form": "sorted" });
        let unsort = |tokens: i32| -> Result<Array> {
            let idx = indices.index(..tokens);
            let sorted = call(&switch, &sorted_case, &x.index(..tokens), &idx)?;
            let order = argsort_axis(&idx.flatten(None, None)?, 0)?;
            Ok(take_axis(&sorted, argsort_axis(&order, 0)?, 0)?)
        };
        for tokens in [1, 4, 9, 383] {
            let idx = indices.index(..tokens);
            let alone = call(&switch, &case, &x.index(..tokens), &idx)?;
            assert_eq!(
                pairs_of(&alone, tokens)?,
                pairs_of(&full, tokens)?,
                "{tokens} unsorted"
            );
            assert_eq!(
                pairs_of(&unsort(tokens)?, tokens)?,
                pairs_of(&full, tokens)?,
                "{tokens} sorted"
            );
        }
        assert_eq!(
            pairs_of(&unsort(384)?, 384)?,
            pairs_of(&full, 384)?,
            "384 sorted"
        );
        Ok(())
    }

    /// Half a bf16 step at `v`'s binade.
    fn half_bf16_step(v: f64) -> f64 {
        if v == 0.0 {
            0.0
        } else {
            (v.abs().log2().floor() - 8.0).exp2()
        }
    }

    /// The kernel's output against the format computed from the operands it
    /// multiplies: rows rotated and rounded to bf16 (the FWHT32 kernel's
    /// output), weights `level * scale` rounded to bf16, products summed in
    /// float64. Each output is that sum rounded once to bf16, after float32
    /// accumulation in the tensor units' order. That accumulation is allowed
    /// `2^-16` of the sum of the terms' magnitudes: an empirical allowance on
    /// this fixed draw, which the worst case over 2,048 terms (about
    /// `2^-13`) exceeds. A wrong code, scale or row moves an output by a
    /// term, about `2^-11` of that sum, eight times the allowance. It also meets Python's first-use canary
    /// against the float32 reference: cosine at least 0.9995 and relative
    /// L2 distance at most 0.03.
    #[test]
    fn the_kernel_rounds_its_operands_products_once() -> Result<()> {
        if !crate::tensor_units() {
            eprintln!("skipped: this GPU has no tensor units");
            return Ok(());
        }
        let case = serde_json::json!({
            "seed": 5151, "inputs": 2048, "outputs": 128, "tokens": 4, "form": "token",
        });
        let [weight, scales, signs, rows, indices] = draw(&case, 8)?;
        let switch = switch_of(&case, &weight, &scales, &signs)?;
        let got = host_f32(&call(&switch, &case, &rows, &indices)?)?;
        let rotated = host_f32(&super::fwht32(&rows, Some(&signs))?)?;
        let weights =
            host_f32(&crate::lut4::dequantize(&weight, &scales, 32)?.as_dtype(Dtype::Bfloat16)?)?;
        indices.eval()?;
        let experts = indices.as_slice::<u32>().to_vec();
        let (width, outputs) = (2_048_usize, 128_usize);
        let mut worst: f64 = 0.0;
        for (pair, &expert) in experts.iter().enumerate() {
            let row = &rotated[pair / 8 * width..][..width];
            for col in 0..outputs {
                let expert = usize::try_from(expert).unwrap_or(0);
                let column = &weights[(expert * outputs + col) * width..][..width];
                let (sum, bound) = column.iter().zip(row).fold((0.0, 0.0), |(s, b), (&a, &r)| {
                    let t = f64::from(a) * f64::from(r);
                    (s + t, b + t.abs())
                });
                let slack = bound * (-16.0_f64).exp2();
                let g = f64::from(got[pair * outputs + col]);
                let tolerance = half_bf16_step(sum.abs() + slack) + slack;
                assert!(
                    (g - sum).abs() <= tolerance,
                    "pair {pair} col {col}: {g} against {sum}"
                );
                worst = worst.max((g - sum).abs() / tolerance);
            }
        }
        eprintln!("worst distance {worst:.3} of the tolerance");
        let flat = indices.flatten(None, None)?;
        let map: Vec<u32> = (0..32).map(|p| p / 8).collect();
        let want = mlx_rs::with_device(mlx_rs::Device::cpu(), || {
            switch.reference(&rows, &flat, Some(&Array::from_slice(&map, &[32])))
        })?;
        let want = host_f32(&want)?;
        let dot: f64 = got
            .iter()
            .zip(&want)
            .map(|(&g, &w)| f64::from(g) * f64::from(w))
            .sum();
        let norm = |v: &[f32]| v.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
        let diff: f64 = got
            .iter()
            .zip(&want)
            .map(|(&g, &w)| (f64::from(g) - f64::from(w)).powi(2))
            .sum::<f64>()
            .sqrt();
        let (cos, rel) = (dot / (norm(&got) * norm(&want)), diff / norm(&want));
        eprintln!("canary: cos {cos:.6}, rel L2 {rel:.5}");
        assert!(cos >= 0.9995 && rel <= 0.03, "cos {cos} rel {rel}");
        Ok(())
    }

    /// The forward refuses a projection whose public fields were changed
    /// out of agreement, and, on the kernels, token rows that are not one
    /// for every 8 routes: the kernels would read past them.
    #[test]
    fn the_forward_refuses_what_its_kernels_would_read_past() -> Result<()> {
        let case = serde_json::json!({
            "seed": 8181, "inputs": 512, "outputs": 64, "tokens": 4, "form": "token",
        });
        let [weight, scales, signs, x, indices] = draw(&case, 4)?;
        let switch = switch_of(&case, &weight, &scales, &signs)?;
        let rows = x.reshape(&[4, 1, 1, 512])?;
        let mut regrouped = switch.clone();
        regrouped.group_size = 64;
        let refused = regrouped.forward(&rows, &indices, false);
        assert!(
            matches!(&refused, Err(crate::Error::Format(m)) if m.contains("no longer agree")),
            "{:?}",
            refused.map(|a| a.shape().to_vec())
        );
        if !crate::tensor_units() {
            eprintln!("skipped the row check: this GPU has no tensor units");
            return Ok(());
        }
        for short in [x.index(..2).reshape(&[2, 1, 1, 512])?, x.index(..0)] {
            let refused = switch.forward(&short, &indices, false);
            assert!(
                matches!(&refused, Err(crate::Error::Format(m)) if m.contains("rows of x")),
                "{:?}",
                refused.map(|a| a.shape().to_vec())
            );
        }
        Ok(())
    }

    /// Off the GPU the forward is the float32 reference, in the kernels'
    /// shape: token rows mapped by repetition, unsorted.
    #[test]
    fn off_the_gpu_the_reference_serves() -> Result<()> {
        let case = serde_json::json!({
            "seed": 6161, "inputs": 512, "outputs": 64, "tokens": 2, "form": "token",
        });
        let [weight, scales, signs, x, indices] = draw(&case, 4)?;
        let switch = switch_of(&case, &weight, &scales, &signs)?;
        mlx_rs::with_device(mlx_rs::Device::cpu(), || -> Result<()> {
            let got = call(&switch, &case, &x, &indices)?;
            assert_eq!(got.shape(), [2, 8, 1, 64]);
            let map: Vec<u32> = (0..16).map(|p| p / 8).collect();
            let want = switch.reference(
                &x,
                &indices.flatten(None, None)?,
                Some(&Array::from_slice(&map, &[16])),
            )?;
            assert_eq!(bits16(&got.reshape(&[16, 64])?)?, bits16(&want)?);
            Ok(())
        })
    }

    /// On a GPU without tensor units the forward refuses: Python's simdgroup
    /// kernel is not ported. Run with `MTPLX_FORCE_GPU_FAMILY_FALLBACK=1` to
    /// check it on an M5; without it, an M5 skips it.
    #[test]
    fn without_tensor_units_the_forward_refuses() -> Result<()> {
        if crate::tensor_units() {
            eprintln!("skipped: this GPU has tensor units");
            return Ok(());
        }
        let case = serde_json::json!({
            "seed": 7171, "inputs": 512, "outputs": 64, "tokens": 1, "form": "token",
        });
        let [weight, scales, signs, x, indices] = draw(&case, 4)?;
        let switch = switch_of(&case, &weight, &scales, &signs)?;
        let refused = call(&switch, &case, &x, &indices);
        assert!(
            matches!(&refused, Err(crate::Error::Format(m)) if m.contains("_SIMD_SOURCE")),
            "{:?}",
            refused.map(|a| a.shape().to_vec())
        );
        Ok(())
    }

    fn p(tm: i32, tn: i32, rg: i32, tx: i32) -> Plan {
        Plan {
            tm,
            tn,
            // Every plan in Python's table stages 64 weight rows; the narrow width exists only as a forced
            // measurement, so the parity assertions below keep comparing at 64.
            bn: 64,
            rg,
            db: true,
            tx,
        }
    }

    /// What a narrow plan is for: more column tiles and less threadgroup memory, at the same row geometry.
    #[test]
    fn a_narrow_plan_doubles_the_column_tiles_and_halves_the_stage() {
        let wide = p(2, 2, 2, 32);
        let mut narrow = wide;
        narrow.bn = 32;
        assert!(narrow.valid(), "BN=32 with TNF=2 is a whole column group");
        // The served down_proj: 2,048 output columns, unpaired, one row-tile per expert.
        let ((wx, wy, _), _) = tile_launch_for(8, 8, 2048, wide, false).expect("wide launch");
        let ((nx, ny, _), ng) = tile_launch_for(8, 8, 2048, narrow, false).expect("narrow launch");
        assert_eq!(
            (ny, nx),
            (wy * 2, wx / 2),
            "BN=32 must double the column tiles and shrink the x axis to match"
        );
        assert_eq!(ng, (64, 1, 1), "the threadgroup shrinks with the plan");
        // THREADS = RG * (BN/16/TNF) * 32, so halving BN halves the threads and the staged tile.
        assert_eq!(narrow.threads(), wide.threads() / 2);
        assert_eq!(narrow.loading_threads(), wide.loading_threads() / 2);
        // `out_step` is what the grid divisor and the fold guard both read.
        assert_eq!(wide.out_step(false), 64);
        assert_eq!(wide.out_step(true), 32);
        assert_eq!(narrow.out_step(true), 16);
    }

    /// Plans the kernel cannot take, each for its own stated reason.
    #[test]
    fn invalid_plans_are_refused_not_clamped() {
        let ok = p(2, 2, 2, 32);
        for (name, bad) in [
            ("bn other than 32 or 64", Plan { bn: 48, ..ok }),
            (
                "bn 16 leaves no column fragment pair",
                Plan { bn: 16, ..ok },
            ),
            (
                "bn/16 not a multiple of tn",
                Plan {
                    bn: 32,
                    tn: 4,
                    ..ok
                },
            ),
        ] {
            assert!(!bad.valid(), "{name}: {bad:?} must not be a plan");
        }
        // A narrow plan that parses is the only way the switch can reach BN at all.
        assert_eq!(
            parse_plan("tm=2,tn=2,rg=2,bn=32,db=1,tx=32").map(|q| q.bn),
            Some(32)
        );
        assert_eq!(parse_plan("tm=2,tn=2,rg=2,bn=48").map(|q| q.bn), None);
        assert_eq!(parse_plan("tm=2,tn=2,rg=2").map(|q| q.bn), Some(64));
    }

    /// The narrow width is chosen by the caller's fold, not by the row count alone.
    #[test]
    fn the_fold_decides_the_width_of_a_decode_plan() {
        // 8 pairs over 256 experts is the served AR decode shape: per_expert 0, so the first branch answers.
        let decode = |paired: bool, folded: bool| plan_at(8, 256, paired, 4, Some(40), folded);

        // Unpaired (down, and gate/up at MTPLX_FUSED_GATE_UP=0): narrow, no fold can be in the way.
        assert_eq!(
            decode(false, false).bn,
            32,
            "an unpaired decode launch narrows"
        );
        // Paired without the fold -- what the port runs by default, since `fused_out_h32_enabled` is off
        // unless the operator arms it.
        assert_eq!(
            decode(true, false).bn,
            32,
            "a paired unrotated launch narrows too"
        );
        // Paired *with* the fold: 32 staged rows would leave `BN / 2` = 16 columns for a block-32 Hadamard.
        // This is the case that must not be handed to `tiles`, which refuses it -- an armed fold on a server
        // would otherwise fail every decode step rather than run slower.
        assert_eq!(
            decode(true, true).bn,
            64,
            "a folded launch keeps Python's width"
        );

        for folded in [true, false] {
            for paired in [true, false] {
                let q = decode(paired, folded);
                assert!(
                    q.valid(),
                    "every width decision must still be a plan: {q:?}"
                );
            }
        }
        // And the narrow choice is exactly what `tiles` accepts: `out_step` at the fold's own threshold.
        assert_eq!(
            decode(true, false).out_step(true),
            16,
            "narrow paired writes 16 columns"
        );
        assert!(
            decode(true, false).out_step(true) < 32,
            "which is why the folded combination must not select it"
        );
        // A 2,048-row prompt chunk keeps the narrow plan where no fold is in the way; a wider chunk, a folded
        // launch and Python's paired plan take the table's wide answers.
        let chunk = |rows, paired, folded| plan_at(rows, 256, paired, 4, Some(40), folded);
        assert_eq!(chunk(20_480, false, false), decode(false, false));
        assert_eq!(chunk(40_960, false, false), p(2, 4, 4, 32));
        assert_eq!(chunk(20_480, false, true), p(2, 4, 4, 32));
        assert_eq!(chunk(20_480, true, false), p(2, 2, 3, 0));
    }

    /// Python's plan table, per expert count of 256 and 4-bit codes.
    #[test]
    fn plans_follow_rows_per_expert() {
        for (rows, paired, cores, want) in [
            (8, false, 40, p(2, 2, 2, 32)),
            (12_280, false, 40, p(2, 2, 2, 32)),
            (12_288, false, 40, p(2, 4, 4, 32)),
            (16_384, false, 40, p(2, 4, 4, 32)),
            (12_288, true, 40, p(2, 2, 3, 0)),
            (12_280, false, 80, p(2, 2, 2, 32)),
            (12_288, false, 80, p(2, 4, 4, 32)),
            (12_288, true, 80, p(2, 2, 4, 32)),
            (12_288, false, 65, p(2, 4, 4, 32)),
            (12_288, false, 64, p(2, 4, 4, 32)),
        ] {
            assert_eq!(
                plan(rows, 256, paired, 4, Some(cores)),
                want,
                "{rows} {paired} {cores}"
            );
        }
        // 8-bit dual-die plans, which an affine call would take.
        assert_eq!(plan(32_768, 256, true, 8, Some(80)), p(2, 4, 8, 32));
        assert_eq!(plan(32_768, 256, false, 8, Some(80)), p(2, 4, 8, 32));
        assert_eq!(plan(12_288, 256, false, 8, Some(80)), p(2, 2, 4, 32));
        assert_eq!(plan(5, 0, false, 4, Some(40)), p(2, 2, 2, 32));
    }

    /// A module asks for the tiling of **its own** pairing, and the two answers
    /// provably coincide below 48 rows per expert.
    ///
    /// `project` passed a literal `false` here, so a paired gate+up call got the down
    /// product's plan once a chunk was wide enough for the table to branch, and
    /// Python's gate+up plan switch had no reader at all. The agreement below the
    /// boundary is the half that made shipping pairing inert at decode widths, so it
    /// is asserted rather than assumed; the divergence above it is what this fixes.
    #[test]
    fn a_module_asks_for_its_own_pairing_at_the_boundary() {
        // One expert keeps `per_expert` equal to `rows`, so the 48-row boundary is
        // reachable without allocating a 256-expert buffer.
        let plain = module(1, 64, 128, 64, 32, true).expect("an unpaired module");
        let gate = module(1, 64, 128, 64, 32, true).expect("a gate half");
        let up = module(1, 64, 128, 64, 32, true).expect("an up half");
        // Both halves are moved: `paired_from` takes owned halves, and re-reading
        // `gate`/`up` afterwards would need clones this test has no use for.
        let paired = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight,
                scales: gate.scales,
                signs: gate.signs,
            },
            Lut4Half {
                weight: up.weight,
                scales: up.scales,
                signs: up.signs,
            },
            Some(64),
            32,
        )
        .expect("a paired gate+up module");
        assert!(!plain.paired, "the unpaired module is the control");
        assert!(paired.paired, "the fused module is the case under test");

        for rows in [1, 8, 47] {
            assert_eq!(
                plain.plan_for(rows, Some(40)),
                paired.plan_for(rows, Some(40)),
                "{rows} rows per expert is below the boundary, so pairing must not move the plan"
            );
        }
        let narrow = Plan {
            bn: 32,
            ..p(2, 2, 2, 32)
        };
        for (rows, one_die_plain, one_die_paired, two_die_paired) in [
            (48, narrow, p(2, 2, 3, 0), p(2, 2, 4, 32)),
            (
                super::NARROW_ROWS - 1,
                narrow,
                p(2, 2, 3, 0),
                p(2, 2, 4, 32),
            ),
            (4_096, p(2, 4, 4, 32), p(2, 2, 3, 0), p(2, 2, 4, 32)),
        ] {
            assert_eq!(
                plain.plan_for(rows, Some(40)),
                one_die_plain,
                "{rows} unpaired on one die"
            );
            assert_eq!(
                paired.plan_for(rows, Some(40)),
                one_die_paired,
                "{rows} paired on one die: Python's gate+up plan, not the down plan"
            );
            assert_eq!(
                paired.plan_for(rows, Some(80)),
                two_die_paired,
                "{rows} paired on two dies"
            );
            assert_eq!(
                paired.plan_for(rows, Some(40)),
                plan(rows, 1, true, 4, Some(40)),
                "the module's answer is plan() called with its own pairing"
            );
        }
    }

    /// What a launch actually asks for is `tiling_with`, and its default declines
    /// Python's paired plan.
    ///
    /// `plan_for` reports the module's pairing and is used by no launch; the gate
    /// here is what #45's follow-up put in front of it, because the paired tiling
    /// measured 9.3% slower served time to first token at a 2,422-token prefill on
    /// one binary with one environment difference. Asserting both states keeps the
    /// wiring honest: off must reproduce the old down-style plan exactly, and armed
    /// must reproduce Python's.
    #[test]
    fn a_launch_declines_the_paired_plan_unless_the_switch_arms_it() {
        let plain = module(1, 64, 128, 64, 32, true).expect("an unpaired module");
        let gate = module(1, 64, 128, 64, 32, true).expect("a gate half");
        let up = module(1, 64, 128, 64, 32, true).expect("an up half");
        let paired = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight,
                scales: gate.scales,
                signs: gate.signs,
            },
            Lut4Half {
                weight: up.weight,
                scales: up.scales,
                signs: up.signs,
            },
            Some(64),
            32,
        )
        .expect("a paired gate+up module");
        for rows in [48, 4096] {
            assert_eq!(
                paired.tiling_with(rows, Some(40), false),
                plain.tiling_with(rows, Some(40), true),
                "{rows} rows with the switch off must take the down product's tiling"
            );
            assert_eq!(
                paired.tiling_with(rows, Some(40), true),
                plan(rows, 1, true, 4, Some(40)),
                "{rows} rows with the switch armed must take Python's paired tiling"
            );
            assert_ne!(
                paired.tiling_with(rows, Some(40), false),
                paired.tiling_with(rows, Some(40), true),
                "{rows} rows: arming the switch has to change something, or this test is vacuous"
            );
        }
        // An unpaired module cannot be armed into a paired plan, so this is not a
        // global override that would also move the down product's launches.
        assert_eq!(
            plain.tiling_with(48, Some(40), true),
            plain.tiling_with(48, Some(40), false),
            "the switch may not change a down-product launch"
        );
    }

    /// Python's `_forced_plan` consults `ENV_PLAN_GATEUP` only for a call that is
    /// exactly paired, so the name is reachable only if some caller reports pairing.
    #[test]
    fn a_paired_call_reads_the_gate_up_plan_switch() {
        assert_eq!(
            super::plan_env_name(true),
            "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP"
        );
        assert_eq!(
            super::plan_env_name(false),
            "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN"
        );
        assert_ne!(
            super::plan_env_name(true),
            super::plan_env_name(false),
            "one switch cannot serve both products"
        );
    }

    /// Why a plan change cannot move a bit here: the tile kernel has no split-K
    /// accumulation and no atomic write, so each output element is produced by one
    /// threadgroup over a fixed compile-time K loop however `tn`, `rg` and `tx` divide
    /// the work. If a future kernel adds atomics or a K split, this test fails and the
    /// inertness claim above has to be re-argued, not quietly kept.
    #[test]
    fn the_tile_plan_moves_work_and_not_arithmetic() {
        for (name, text) in [
            ("tile source", TILES_SOURCE),
            ("tile header", &tile_header().expect("the header composes")),
        ] {
            assert!(
                !text.contains("atomic"),
                "{name} gained an atomic write: a plan change can now reorder accumulation"
            );
            assert!(
                !text.to_lowercase().contains("interlock"),
                "{name} gained a device-wide reduction"
            );
        }
        assert!(
            TILES_SOURCE.contains("K_IT"),
            "the K loop is no longer a compile-time count, so tile shape may bound it"
        );
    }

    #[test]
    fn plan_sizes_are_pythons() {
        let narrow = p(2, 2, 2, 32);
        assert_eq!(
            (
                narrow.tile_rows(),
                narrow.threads(),
                narrow.loading_threads()
            ),
            (64, 128, 128)
        );
        let wide = p(2, 4, 4, 32);
        assert_eq!(
            (wide.tile_rows(), wide.threads(), wide.loading_threads()),
            (128, 128, 128)
        );
        let paired = p(2, 2, 3, 0);
        assert_eq!(
            (
                paired.tile_rows(),
                paired.threads(),
                paired.loading_threads()
            ),
            (96, 192, 128)
        );
        let tall = p(2, 2, 8, 32);
        assert_eq!((tall.threads(), tall.loading_threads()), (512, 256));
        assert!(narrow.valid() && wide.valid() && paired.valid());
        assert!(!p(3, 2, 2, 0).valid());
        assert!(!p(2, 2, 17, 0).valid());
        assert!(!p(2, 2, 2, -1).valid());
        assert!(p(4, 2, 16, 0).valid(), "1,024 threads, the most, is valid");
    }

    #[test]
    fn plan_switches_read_as_python_reads_them() {
        assert_eq!(parse_plan("rg=3"), Some(p(2, 2, 3, 0)));
        assert_eq!(parse_plan(" TM=2,TN=4,RG=3,DB=0,TX=8 "), {
            let mut want = p(2, 4, 3, 8);
            want.db = false;
            Some(want)
        });
        assert_eq!(parse_plan("tm=0,tn=0,rg=2"), Some(p(2, 2, 2, 0)));
        assert_eq!(parse_plan("rg=1_6"), Some(p(2, 2, 16, 0)));
        assert_eq!(parse_plan("rg= +4 ,db=7"), Some(p(2, 2, 4, 0)));
        for bad in [
            "",
            "tm=2",
            "rg=x",
            "rg=3,zz=1",
            "rg",
            "rg=17",
            "rg=3,tm=3",
            "rg=1__6",
        ] {
            assert_eq!(parse_plan(bad), None, "{bad:?}");
        }
        assert_eq!(python_int("-0"), Some(0));
        assert_eq!(python_int("_1"), None);
        assert_eq!(python_int("99999999999"), None);
    }

    #[test]
    fn launches_are_sized_as_pythons() {
        // 8 pairs over 256 experts on the narrow plan: one 64-row tile per
        // expert at most, columns across x in swizzle groups of 32.
        assert_eq!(
            tile_launch(8, 256, 512, p(2, 2, 2, 32)),
            Some(((32 * 128, (257 + 31) / 32 * 8, 1), (128, 1, 1)))
        );
        // The tx = 0 form: columns across x, one tile per grid row.
        assert_eq!(
            tile_launch(1_000, 16, 2_048, p(2, 2, 3, 0)),
            Some(((32 * 192, (1_000 + 95) / 96 + 16, 1), (192, 1, 1)))
        );
        // Production's widest call on the wide plan: 16,384 pairs over 256
        // experts, down's 2,048 columns.
        assert_eq!(
            tile_launch(16_384, 256, 2_048, p(2, 4, 4, 32)),
            Some(((32 * 128, (384 + 31) / 32 * 32, 1), (128, 1, 1)))
        );
        // A forced swizzle width past `i32` launches nothing.
        assert_eq!(tile_launch(8, 256, 512, p(4, 2, 16, 1 << 22)), None);
        assert_eq!(tile_launch(i32::MAX, 256, 512, p(2, 2, 2, 32)), None);
        assert_eq!(fwht32_launch(1, 2_048), (256, 256));
        assert_eq!(fwht32_launch(1, 512), (64, 64));
        assert_eq!(fwht32_launch(1, 32), (32, 32));
        assert_eq!(fwht32_launch(3, 512), (192, 192));
        assert_eq!(fwht32_launch(72, 512), (4_608, 256));
        assert_eq!(fwht32_launch(5, 2_048), (1_280, 256));
    }

    /// A paired threadgroup writes `BN / 2` columns, so Python halves the divisor
    /// there: one paired kernel spans the tiles two unpaired launches would have
    /// covered, and the row tile count — which is about rows, not columns — holds.
    #[test]
    fn a_paired_launch_spans_both_projections() {
        // `tx` 0 keeps the grid's first extent a plain column count.
        let plan = p(2, 2, 3, 0);
        let single = tile_launch(8, 256, 512, plan).expect("a valid plan");
        let paired = tile_launch_for(8, 256, 512, plan, true).expect("a valid plan");
        assert_eq!(paired.0.0, single.0.0 * 2, "the column tiles double");
        assert_eq!(paired.0.1, single.0.1, "the tiles follow the rows");
        assert_eq!(paired.1, single.1, "the threadgroup is the pairing's own");
    }

    /// The paired template values are Python's `_launch` for `paired=True,
    /// up=None`: `ND` and `UD` the whole buffer, `UOFF` and `OUTC` half of it,
    /// `PAIR` set, and the epilogue rotation off because no down module was
    /// folded in — pairing and folding are separate switches.
    #[test]
    fn a_paired_switch_launches_with_pythons_paired_arguments() -> Result<()> {
        let codes = |rows: i32| {
            Array::from_slice(
                &vec![1_u32; usize::try_from(2 * rows * 8).unwrap_or(0)],
                &[2, rows, 8],
            )
        };
        let scales = |rows: i32| -> Result<Array> {
            Ok(Array::from_slice(
                &vec![0.01_f32; usize::try_from(2 * rows).unwrap_or(0)],
                &[2, rows, 1],
            )
            .as_dtype(Dtype::Float16)?)
        };
        let signs = Array::from_slice(&[1_i8; 64], &[64]).as_dtype(Dtype::Int8)?;
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: codes(4),
                scales: scales(4)?,
                signs: Some(signs.clone()),
            },
            Lut4Half {
                weight: codes(4),
                scales: scales(4)?,
                signs: Some(signs),
            },
            None,
            32,
        )?;
        let args = tile_template_args(Dtype::Bfloat16, &fused, true, p(2, 2, 3, 0));
        let ints = |name: &str| {
            args.iter()
                .find_map(|(key, value)| match (key.as_str(), value) {
                    (want, TemplateArg::Int(v)) if want == name => Some(*v),
                    _ => None,
                })
        };
        let flags = |name: &str| {
            args.iter()
                .find_map(|(key, value)| match (key.as_str(), value) {
                    (want, TemplateArg::Bool(v)) if want == name => Some(*v),
                    _ => None,
                })
        };
        assert_eq!(ints("ND"), Some(8), "the buffer holds both projections");
        assert_eq!(ints("UD"), Some(8), "the up half is read at UOFF");
        assert_eq!(ints("UOFF"), Some(4));
        assert_eq!(ints("OUTC"), Some(4), "one column is one gate/up pair");
        assert_eq!(flags("PAIR"), Some(true));
        assert_eq!(
            flags("OUT_H32"),
            Some(false),
            "pairing alone does not fold the rotation"
        );
        assert_eq!(flags("HAS_OUT_SIGNS"), Some(false));
        assert_eq!(ints("GS"), Some(64), "concatenating rows keeps the group");
        assert_eq!(ints("KD"), Some(64));
        Ok(())
    }

    /// A module's stacked codes, scales and input signs at one geometry:
    /// `[experts, out, in / 8]` `uint32`, `[experts, out, in / group]` f16, and
    /// `[in]` `int8` signs when asked for. `block` is the Hadamard block, kept
    /// separate from the signs because a module may rotate unsigned, exactly as
    /// `Lut4SwitchLinear(has_signs=False)` does.
    fn module(
        experts: i32,
        out: i32,
        inputs: i32,
        group: i32,
        block: i32,
        with_signs: bool,
    ) -> Result<Lut4Switch> {
        let codes = Array::from_slice(
            &vec![1_u32; usize::try_from(experts * out * (inputs / 8)).unwrap_or(0)],
            &[experts, out, inputs / 8],
        );
        let scales = Array::from_slice(
            &vec![0.01_f32; usize::try_from(experts * out * (inputs / group)).unwrap_or(0)],
            &[experts, out, inputs / group],
        )
        .as_dtype(Dtype::Float16)?;
        let signs = with_signs.then(|| {
            Array::from_slice(&vec![1_i8; usize::try_from(inputs).unwrap_or(0)], &[inputs])
        });
        Lut4Switch::new("switch_mlp", codes, scales, signs, Some(group), block)
    }

    /// `_down_proj_h32_spec`: a compatible `down_proj` moves its own block-32
    /// input rotation into the paired epilogue, and the launch takes
    /// `OUT_H32`/`HAS_OUT_SIGNS` from it. The down module's signs ARE the
    /// epilogue's `out_signs`, which is why no separate tensor is needed.
    #[test]
    fn a_compatible_down_module_moves_its_rotation_into_the_epilogue() -> Result<()> {
        // 64 epilogue columns is the smallest geometry the spec admits. Note the wording carefully, because
        // it was wrong here once: `BN / 2 % 32 == 0` is asserted by **Python's** shader, and no
        // `static_assert` exists anywhere in this port's `.metal` files -- the host guard in [`tiles`] is
        // what enforces it here, added with the narrow-plan work rather than inherited. `_validate_out_h32`
        // requires `out_cols % 32`, and `_applies` wants `out_cols % BK`.
        let gate = module(1, 64, 128, 64, 32, true)?;
        let up = module(1, 64, 128, 64, 32, true)?;
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Lut4Half {
                weight: up.weight.clone(),
                scales: up.scales.clone(),
                signs: up.signs.clone(),
            },
            Some(64),
            32,
        )?;
        assert_eq!(fused.output_cols(), 64, "one column is one gate/up pair");

        let down = module(1, 64, 64, 64, 32, true)?;
        let folded = fused
            .clone()
            .with_down_rotation(&down)
            .expect("a lut4_lm down module at block 32 qualifies");
        assert!(folded.out_h32, "the fold is taken");
        assert_eq!(
            folded.out_signs.as_ref().map(|s| s.shape().to_vec()),
            Some(vec![64]),
            "out_signs are down_proj's own input signs"
        );

        let args = tile_template_args(Dtype::Bfloat16, &folded, true, p(2, 2, 3, 0));
        let flag = |name: &str| {
            args.iter()
                .find_map(|(key, value)| match (key.as_str(), value) {
                    (want, TemplateArg::Bool(v)) if want == name => Some(*v),
                    _ => None,
                })
        };
        assert_eq!(flag("OUT_H32"), Some(true));
        assert_eq!(
            flag("HAS_OUT_SIGNS"),
            Some(true),
            "the down module has signs"
        );
        assert_eq!(flag("PAIR"), Some(true), "the fold needs the paired branch");

        // A down module with no signs still qualifies — Python binds
        // `_no_signs()` and rotates unsigned.
        let unsigned_down = module(1, 64, 64, 64, 32, false)?;
        let bare = fused
            .with_down_rotation(&unsigned_down)
            .expect("signs are optional in the spec");
        assert!(bare.out_h32);
        assert!(bare.out_signs.is_none());
        let bare_args = tile_template_args(Dtype::Bfloat16, &bare, true, p(2, 2, 3, 0));
        let bare_flag = |name: &str| {
            bare_args
                .iter()
                .find_map(|(key, value)| match (key.as_str(), value) {
                    (want, TemplateArg::Bool(v)) if want == name => Some(*v),
                    _ => None,
                })
        };
        assert_eq!(bare_flag("OUT_H32"), Some(true));
        assert_eq!(
            bare_flag("HAS_OUT_SIGNS"),
            Some(false),
            "no signs means the placeholder is bound, as Python does"
        );
        Ok(())
    }

    /// The spec declines what it does not recognize, and declining is always
    /// correct: the two launches each do their own work.
    #[test]
    fn an_incompatible_down_module_keeps_its_own_rotation() -> Result<()> {
        let gate = module(1, 64, 128, 64, 32, true)?;
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Some(64),
            32,
        )?;
        // `dp.hadamard_block != 32`.
        let unrotated = module(1, 64, 64, 64, 0, false)?;
        assert!(
            fused.clone().with_down_rotation(&unrotated).is_none(),
            "a down module that does not rotate cannot be folded"
        );
        // `dp_w.shape[2] * 8 != out_cols`: the epilogue's output must be exactly
        // down_proj's input.
        let narrower = module(1, 64, 128, 64, 32, true)?;
        assert!(
            fused.clone().with_down_rotation(&narrower).is_none(),
            "down_proj taking 128 columns is not fed by a 64-column epilogue"
        );
        // `out_cols % BN != 0` on the down side.
        let odd_out = module(1, 96, 64, 64, 32, true)?;
        assert!(
            fused.clone().with_down_rotation(&odd_out).is_none(),
            "a down width the tile cannot cover is declined"
        );
        // An unpaired module cannot carry the fold at all.
        assert!(
            gate.with_down_rotation(&module(1, 64, 128, 64, 32, true)?)
                .is_none(),
            "the shader branch is PAIR && OUT_H32"
        );
        Ok(())
    }

    /// The gate crashed on this: the tile kernel writes `out / 2` columns for a
    /// paired module, but `forward` reshaped with `output_dims()`, so a real request
    /// died in MLX with "Cannot reshape array of size 135168 into shape
    /// (264,1,1024)". A paired module must also take `silu(gate) * up` on the
    /// reference path, where there is no epilogue to do it.
    #[test]
    fn a_paired_module_writes_and_shapes_the_product() -> Result<()> {
        if !crate::tensor_units() {
            eprintln!("skipped: this GPU has no tensor units");
            return Ok(());
        }
        let gate = module(2, 64, 64, 64, 32, true)?;
        let up = module(2, 64, 64, 64, 32, true)?;
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Lut4Half {
                weight: up.weight.clone(),
                scales: up.scales.clone(),
                signs: up.signs.clone(),
            },
            Some(64),
            32,
        )?;
        assert_eq!(fused.output_cols(), 64);
        assert_eq!(
            fused.output_dims(),
            128,
            "the buffer holds both projections"
        );

        let rows: i32 = 4;
        let x = Array::from_slice(
            &vec![0.5_f32; usize::try_from(rows * 64).unwrap_or(0)],
            &[rows, 1, 64],
        )
        .as_dtype(Dtype::Bfloat16)?;
        let idx = Array::from_slice(&[0_u32, 0, 1, 1], &[rows]);

        let paired = fused.forward(&x, &idx, true)?;
        assert_eq!(
            paired.shape(),
            &[rows, 1, 64],
            "a paired module writes out / 2 columns"
        );

        let apart = crate::swiglu(&gate.forward(&x, &idx, true)?, &up.forward(&x, &idx, true)?)
            .map_err(|e| crate::Error::Format(format!("apart swiglu: {e:?}")))?;
        assert_eq!(apart.shape(), paired.shape(), "same shape, same meaning");
        assert_eq!(
            host_f32(&paired)?,
            host_f32(&apart)?,
            "pairing must change the dispatch count, not the numbers"
        );
        Ok(())
    }

    /// The Optimized-Speed pack quantizes its LUT4 bodies in groups of 32, not 64,
    /// so the acceptance path that production geometry actually takes is the group-32
    /// one. Grouping is also the term `_down_proj_h32_spec` checks against the epilogue
    /// width, so a 32-group module whose columns are not a multiple of 32 must decline.
    #[test]
    fn a_group_32_down_module_is_accepted_and_a_misaligned_one_declines() -> Result<()> {
        let gate = module(2, 64, 128, 32, 32, true)?;
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Lut4Half {
                weight: gate.weight.clone(),
                scales: gate.scales.clone(),
                signs: gate.signs.clone(),
            },
            Some(32),
            32,
        )?;
        // 64 epilogue columns, a group-32 down module at block 32: the Speed pack's shape.
        let down = module(2, 64, 64, 32, 32, true)?;
        assert!(
            fused.clone().with_down_rotation(&down).is_some(),
            "the pack's own group size must be admitted"
        );
        // A down module whose group does not divide the epilogue columns is declined.
        let awkward = module(2, 64, 64, 64, 32, true)?;
        let mut narrow = awkward;
        narrow.group_size = 96;
        assert!(
            fused.with_down_rotation(&narrow).is_none(),
            "a group that does not divide out_cols is not spec-valid"
        );
        Ok(())
    }

    /// The core count is the first positive `"gpu-core-count"` in `ioreg`'s
    /// listing, as Python reads it.
    #[test]
    fn core_counts_read_from_the_registry() {
        let listing = r#"+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X>
    {
      "gpu-core-count" = 0
      "model" = "Apple M5 Max"
      "gpu-core-count" = 40
      "gpu-core-count" = 80
    }"#;
        assert_eq!(super::core_count_in(listing), Some(40));
        assert_eq!(super::core_count_in("\"gpu-core-count\" = -1\n"), None);
        assert_eq!(super::core_count_in("\"core-count\" = 40\n"), None);
        assert_eq!(super::core_count_in(""), None);
    }

    #[test]
    fn core_counts_fall_back_by_architecture() {
        assert_eq!(cores_by_architecture(Some("applegpu_g17s")), 40);
        assert_eq!(cores_by_architecture(Some(" AppleGPU_G17D ")), 80);
        assert_eq!(cores_by_architecture(Some("applegpu_g16p")), 6);
        assert_eq!(cores_by_architecture(Some("applegpu_g15g")), 10);
        assert_eq!(cores_by_architecture(Some("gpu")), 10);
        assert_eq!(cores_by_architecture(None), 10);
        assert!(super::gpu_core_count() > 0);
    }
}
