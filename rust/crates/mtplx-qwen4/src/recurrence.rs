//! The gated delta-rule recurrence of a GDN layer: mlx-lm's stock kernel and
//! the two lanes Python's production runs on a prefill forward (phase 5 items
//! 1 and 2).
//!
//! `qwen4_exp.GatedDeltaNet` calls `gdn_recurrence_wide.gated_delta_update`,
//! which serves a prefill-phase forward without a mask on a tensor-unit GPU:
//! - 256 rows or more: the chunked-WY recurrence on NAX
//!   (`mtplx/kernels/gdn_chunked_wy_nax.py`), two Metal 4 tensor-op kernels,
//!   on the log-space decay gate;
//! - 128 rows or more: the `wide` recurrence
//!   (`mtplx/kernels/gdn_recurrence_wide.py`), 32 state columns a thread;
//! - anything else, every decode and verify forward included: the stock kernel.
//!
//! Each lane is Python's Metal source, byte for byte (the `recurrence/`
//! files), launched through `fast::MetalKernel` as Python launches it, so its
//! outputs are Python's bits (`gdn_recurrence_ref.py` records them). Both
//! lanes are class C against the stock kernel: WY-NAX by 1.2e-3 rms on the
//! outputs, `wide` by about 2e-5. As in Python, the first forward of each
//! geometry runs the lane and the stock kernel over its first 128 rows and
//! compares; a lane that fails to build or exceeds Python's bounds leaves that
//! geometry on the stock kernel for the process. [`warm_up`] makes WY-NAX's check
//! at load, as Python's prefill warm-up does.
//!
//! `MTPLX_QWEN4_GDN_WY_NAX=0` turns the chunked-WY lane off and
//! `MTPLX_QWEN4_GDN_WIDE=1` turns `wide` on, each only its own, where Python's
//! `wide` switch also takes WY-NAX away. On a tensor-unit GPU the chunked-WY
//! lane is on by default, as in Python. `wide` is off by default, where Python
//! serves it, until it passes the port's noise-floor gate past the first chunk
//! (plan, phase 5 items 1 and 2). Neither lane runs on other GPUs.

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::{abs, logical_and, maximum, sigmoid, zeros};
use mtplx_mlx::mlx_rs::{Array, Dtype, random};
use serde::Serialize;

use crate::gdn::{dims4, gated_delta_kernel, slice_rows};
use crate::{Error, Result};

/// Rows from which a prefill forward takes the chunked-WY lane:
/// `gdn_chunked_wy_nax.MIN_ROWS`.
pub const WY_NAX_MIN_ROWS: i32 = 256;

/// Rows from which a prefill forward takes the `wide` lane:
/// `gdn_recurrence_wide.MIN_ROWS`.
pub const WIDE_MIN_ROWS: i32 = 128;

/// The switch of the chunked-WY lane.
pub const WY_NAX_SWITCH: &str = "MTPLX_QWEN4_GDN_WY_NAX";

/// The switch of the `wide` lane.
pub const WIDE_SWITCH: &str = "MTPLX_QWEN4_GDN_WIDE";

/// Whether the chunked-WY lane serves with its switch unset: yes, as in Python.
const WY_NAX_DEFAULT: bool = true;

/// Whether `wide` serves with its switch unset: no, where Python serves it,
/// until it passes the noise-floor gate past the first chunk (plan, phase 5
/// items 1 and 2).
const WIDE_DEFAULT: bool = false;

/// Rows of a lane's first-use comparison with the stock kernel (`_CHECK_ROWS`).
const CHECK_ROWS: i32 = 128;

/// WY-NAX's chunk width and threadgroup (`CHUNK_SIZE`, `_THREADS`, `_VT`).
const WY_CHUNK: i32 = 64;
const WY_THREADS: i32 = 128;
const WY_VALUE_TILE: i32 = 32;

/// `wide`'s state columns a thread and the simdgroup width.
const WIDE_COLUMNS: i32 = 32;
const SIMD_WIDTH: i32 = 32;

/// A recurrence lane: a kernel that serves in place of mlx-lm's stock
/// `gated_delta_step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lane {
    /// `mtplx_gdn_recurrence_wide_c32`.
    Wide,
    /// `mtplx_gdn_wy_precompute_c64` then `mtplx_gdn_wy_scan_c64`.
    WyNax,
}

impl Lane {
    /// Python's first-use bounds on the rms of the outputs and of the state,
    /// relative to the stock kernel's.
    const fn bounds(self) -> (f32, f32) {
        match self {
            Self::WyNax => (3e-3, 1e-3),
            Self::Wide => (1e-3, 1e-5),
        }
    }

    /// The tag Python's first-use message starts with.
    const fn tag(self) -> &'static str {
        match self {
            Self::WyNax => "gdn-chunked-wy-nax",
            Self::Wide => "gdn-wide-recurrence",
        }
    }

    /// How Python's message for a failed check ends.
    const fn fallback(self) -> &'static str {
        match self {
            Self::WyNax => "falling back to sequential recurrence",
            Self::Wide => "the stock kernel serves",
        }
    }
}

/// One forward's recurrence: the stock kernel's inputs, plus the parts of the
/// decay gate, which the chunked-WY lane takes in log space.
pub(crate) struct Step<'a> {
    /// `[B, T, Hk, Dk]`, scaled and normalized.
    pub queries: &'a Array,
    /// `[B, T, Hk, Dk]`, normalized.
    pub keys: &'a Array,
    /// `[B, T, Hv, Dv]`.
    pub values: &'a Array,
    /// `sigmoid(b)`, `[B, T, Hv]`.
    pub beta: &'a Array,
    /// mlx-lm's `compute_g`, `[B, T, Hv]`, float32.
    pub decay: &'a Array,
    /// The layer's `A_log`.
    pub a_log: &'a Array,
    /// `in_proj_a`'s output, `[B, T, Hv]`.
    pub decay_logits: &'a Array,
    /// The layer's `dt_bias`.
    pub dt_bias: &'a Array,
    /// `[B, Hv, Dv, Dk]`, float32.
    pub state: &'a Array,
}

/// The output rows `[B, T, Hv, Dv]` and the state after the last row of a
/// forward's recurrence, through the first lane that serves it.
///
/// `prefill` says the forward is a prefill chunk: one sequence whose cache
/// does not capture for a commit. A verify forward captures, and its commit
/// replays the stock kernel over the rows it keeps, so it must run that
/// kernel too; a lanes forward pads its lanes, and WY-NAX's chunk scaling
/// would read the padding.
///
/// # Errors
///
/// Fails when MLX fails. A lane that cannot serve hands the forward on.
pub(crate) fn run(step: &Step<'_>, prefill: bool) -> Result<(Array, Array)> {
    let rows = step.keys.shape().get(1).copied().unwrap_or(0);
    // The switches are read per forward, as Python reads them, but only on a
    // forward some lane could serve: decode steps and verifies read nothing.
    let allowed = if prefill && rows >= WIDE_MIN_ROWS {
        Allowed::from_env()
    } else {
        Allowed::NONE
    };
    dispatch(step, prefill, allowed)
}

/// [`run`] once the lanes `allowed` are decided: the first of them that
/// serves the forward, or the stock kernel.
fn dispatch(step: &Step<'_>, prefill: bool, allowed: Allowed) -> Result<(Array, Array)> {
    let rows = step.keys.shape().get(1).copied().unwrap_or(0);
    for lane in candidates(rows, prefill, allowed) {
        if let Some(out) = serve(lane, step) {
            count(lane, |stats| &mut stats.calls);
            return Ok(out);
        }
    }
    STATS.with_borrow_mut(|stats| stats.stock.calls += 1);
    gated_delta_kernel(
        step.queries,
        step.keys,
        step.values,
        step.decay,
        step.beta,
        step.state,
    )
}

/// Which lanes may serve, from the switches and the GPU.
#[derive(Debug, Clone, Copy)]
struct Allowed {
    wy_nax: bool,
    wide: bool,
}

impl Allowed {
    const NONE: Self = Self {
        wy_nax: false,
        wide: false,
    };

    fn from_env() -> Self {
        let units = mtplx_mlx::tensor_units();
        Self {
            wy_nax: units
                && switch_on(std::env::var(WY_NAX_SWITCH).ok().as_deref(), WY_NAX_DEFAULT),
            wide: units && switch_on(std::env::var(WIDE_SWITCH).ok().as_deref(), WIDE_DEFAULT),
        }
    }

    const fn allows(self, lane: Lane) -> bool {
        match lane {
            Lane::WyNax => self.wy_nax,
            Lane::Wide => self.wide,
        }
    }
}

/// Whether a switch is on: `default` when unset; when set, empty or anything
/// but `0`, `false`, `no`, `off` or `disabled` (any case), as Python reads its
/// switches.
pub(crate) fn switch_on(raw: Option<&str>, default: bool) -> bool {
    raw.map_or(default, |raw| {
        !matches!(
            raw.trim().to_lowercase().as_str(),
            "0" | "false" | "no" | "off" | "disabled"
        )
    })
}

/// The lanes a forward of `rows` rows tries, in order, before the stock
/// kernel: `gated_delta_update`'s order.
fn candidates(rows: i32, prefill: bool, allowed: Allowed) -> impl Iterator<Item = Lane> {
    [(Lane::WyNax, WY_NAX_MIN_ROWS), (Lane::Wide, WIDE_MIN_ROWS)]
        .into_iter()
        .filter(move |&(lane, floor)| prefill && allowed.allows(lane) && rows >= floor)
        .map(|(lane, _)| lane)
}

/// The geometry a lane's verdict is kept for: Python's `_CHECKED` key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct Geometry {
    /// Key heads `Hk`.
    pub key_heads: i32,
    /// Key head width `Dk`.
    pub key_dim: i32,
    /// Value heads `Hv`.
    pub value_heads: i32,
    /// Value head width `Dv`.
    pub value_dim: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    lane: Lane,
    input: Dtype,
    gate: Dtype,
    beta: Dtype,
    geometry: Geometry,
}

/// A lane's first-use comparison with the stock kernel.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Verdict {
    /// The lane checked.
    pub lane: Lane,
    /// The geometry it was checked for.
    pub geometry: Geometry,
    /// The input, gate and beta element types, as Python's key names them.
    pub dtypes: [String; 3],
    /// Whether the lane serves this geometry from now on.
    pub passed: bool,
    /// Rows compared.
    pub rows: i32,
    /// The outputs' rms difference, relative to the stock kernel's rms.
    pub output_rms: Option<f32>,
    /// The state's rms difference, relative.
    pub state_rms: Option<f32>,
    /// Why the lane is off, in Python's words, when it is.
    pub reason: Option<String>,
}

impl std::fmt::Display for Verdict {
    /// Python's first-use message, as its log prints it.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = self.geometry;
        let [input, gate, beta] = &self.dtypes;
        let log_g = match self.lane {
            Lane::WyNax => ", True",
            Lane::Wide => "",
        };
        let key = format!(
            "('{input}', '{gate}', '{beta}', {}, {}, {}, {}{log_g})",
            g.key_heads, g.key_dim, g.value_heads, g.value_dim
        );
        let tag = self.lane.tag();
        match (&self.reason, self.output_rms, self.state_rms) {
            (None, Some(out), Some(state)) if self.passed => write!(
                f,
                "[{tag}] on for {key}: first {} rows within {} RMS (outputs) and {} (state) of \
                 the stock kernel",
                self.rows,
                py_sci(out, 1),
                py_sci(state, 1)
            ),
            (reason, ..) => write!(
                f,
                "[{tag}] off for {key}: {}; {}",
                reason.as_deref().unwrap_or("unchecked"),
                self.lane.fallback()
            ),
        }
    }
}

/// Python's `f"{x:.{digits}e}"`: a two-digit signed exponent, `nan`, `inf`.
fn py_sci(x: f32, digits: usize) -> String {
    let x = f64::from(x);
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.into();
    }
    let rust = format!("{x:.digits$e}");
    let (mantissa, exponent) = rust.split_once('e').unwrap_or((rust.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs())
}

/// Python's `str(bool)`.
const fn py_bool(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

/// Forwards each lane served and what its checks decided, on this thread
/// (the engine's owner thread runs every forward): Python's `stats()`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct LaneStats {
    /// Forwards served.
    pub calls: u64,
    /// First-use checks run.
    pub checks: u64,
    /// Checks that turned the lane off.
    pub check_failures: u64,
    /// Eligible forwards handed on because the lane's check had failed.
    pub fallbacks: u64,
}

/// [`LaneStats`] per lane.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct RecurrenceStats {
    /// The stock kernel.
    pub stock: LaneStats,
    /// The `wide` lane.
    pub wide: LaneStats,
    /// The chunked-WY lane.
    pub wy_nax: LaneStats,
}

impl RecurrenceStats {
    const fn lane(&mut self, lane: Lane) -> &mut LaneStats {
        match lane {
            Lane::Wide => &mut self.wide,
            Lane::WyNax => &mut self.wy_nax,
        }
    }
}

thread_local! {
    static VERDICTS: RefCell<HashMap<Key, Verdict>> = RefCell::new(HashMap::new());
    static STATS: RefCell<RecurrenceStats> = RefCell::new(RecurrenceStats::default());
}

fn count(lane: Lane, field: fn(&mut LaneStats) -> &mut u64) {
    STATS.with_borrow_mut(|stats| *field(stats.lane(lane)) += 1);
}

/// What each lane has done on this thread so far.
#[must_use]
pub fn stats() -> RecurrenceStats {
    STATS.with_borrow(|stats| *stats)
}

/// Every first-use verdict made on this thread so far, in the order of their
/// messages.
#[must_use]
pub fn verdicts() -> Vec<Verdict> {
    let mut made: Vec<Verdict> =
        VERDICTS.with_borrow(|verdicts| verdicts.values().cloned().collect());
    made.sort_by_cached_key(ToString::to_string);
    made
}

/// Run `lane` over the whole step if its geometry has passed (checking it
/// first if it is new); `None` when it does not apply or has failed.
fn serve(lane: Lane, step: &Step<'_>) -> Option<(Array, Array)> {
    let log_g = match lane {
        Lane::WyNax => {
            let Ok(log_g) =
                mtplx_mlx::gated_delta_log_g(step.a_log, step.decay_logits, step.dt_bias)
            else {
                return None;
            };
            Some(log_g)
        }
        Lane::Wide => None,
    };
    let x = LaneInputs {
        queries: step.queries,
        keys: step.keys,
        values: step.values,
        beta: step.beta,
        gate: log_g.as_ref().unwrap_or(step.decay),
        state: step.state,
    };
    let key = key_of(lane, &x)?;
    let known = VERDICTS.with_borrow(|verdicts| verdicts.get(&key).map(|v| v.passed));
    let passed = known.unwrap_or_else(|| check(key, &x).passed);
    if !passed {
        count(lane, |stats| &mut stats.fallbacks);
        return None;
    }
    match launch(lane, &x) {
        Ok(out) => Some(out),
        Err(error) => {
            // A launch that fails after a passed check turns the lane off for
            // this geometry, as a failed check would, and the forward goes on.
            VERDICTS.with_borrow_mut(|verdicts| {
                if let Some(verdict) = verdicts.get_mut(&key) {
                    verdict.passed = false;
                    verdict.reason = Some(format!("launch failed: {error}"));
                }
            });
            count(lane, |stats| &mut stats.check_failures);
            count(lane, |stats| &mut stats.fallbacks);
            None
        }
    }
}

/// The arrays a lane's launch reads; `gate` is log-space for WY-NAX and
/// linear for `wide`.
struct LaneInputs<'a> {
    queries: &'a Array,
    keys: &'a Array,
    values: &'a Array,
    beta: &'a Array,
    gate: &'a Array,
    state: &'a Array,
}

fn launch(lane: Lane, x: &LaneInputs<'_>) -> Result<(Array, Array)> {
    match lane {
        Lane::WyNax => wy_nax_scan(x, &wy_nax_precompute(x)?),
        Lane::Wide => wide(x),
    }
}

/// `applies` / `_applies`: the shape and dtype conditions, on metadata only.
/// The verdict's key when they hold.
fn key_of(lane: Lane, x: &LaneInputs<'_>) -> Option<Key> {
    let [batch, rows, key_heads, key_dim] = dims4(x.keys).ok()?;
    let [value_batch, value_rows, value_heads, value_dim] = dims4(x.values).ok()?;
    let floats = [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32];
    let input = x.queries.dtype();
    let shaped = x.queries.shape() == x.keys.shape()
        && batch > 0
        && value_batch == batch
        && value_rows == rows
        && key_heads > 0
        && value_heads > 0
        && value_heads % key_heads == 0
        && x.beta.shape() == [batch, rows, value_heads]
        && x.gate.shape() == [batch, rows, value_heads]
        && x.state.shape() == [batch, value_heads, value_dim, key_dim]
        && x.state.dtype() == Dtype::Float32
        && floats.contains(&input)
        && x.keys.dtype() == input
        && x.values.dtype() == input
        && floats.contains(&x.beta.dtype())
        && floats.contains(&x.gate.dtype());
    let lane_shape = match lane {
        Lane::WyNax => matches!(key_dim, 64 | 128) && value_dim % WY_VALUE_TILE == 0,
        Lane::Wide => {
            let lanes = key_dim / WIDE_COLUMNS;
            key_dim % WIDE_COLUMNS == 0
                && matches!(lanes, 1 | 2 | 4 | 8 | 16 | 32)
                && value_dim % (SIMD_WIDTH / lanes) == 0
        }
    };
    (shaped && lane_shape && value_dim > 0).then_some(Key {
        lane,
        input,
        gate: x.gate.dtype(),
        beta: x.beta.dtype(),
        geometry: Geometry {
            key_heads,
            key_dim,
            value_heads,
            value_dim,
        },
    })
}

/// `_check`: the lane and the stock kernel over the forward's first rows,
/// from its state; latch the verdict for `key`. WY-NAX's log-space gate goes
/// to the stock kernel as `exp(log_g)`.
fn check(key: Key, x: &LaneInputs<'_>) -> Verdict {
    count(key.lane, |stats| &mut stats.checks);
    let rows = x.keys.shape()[1].min(CHECK_ROWS);
    let head = |a: &Array| slice_rows(a, 0, rows);
    let (queries, keys, values, beta, gate) = (
        head(x.queries),
        head(x.keys),
        head(x.values),
        head(x.beta),
        head(x.gate),
    );
    let measured = compare(
        key.lane,
        &LaneInputs {
            queries: &queries,
            keys: &keys,
            values: &values,
            beta: &beta,
            gate: &gate,
            state: x.state,
        },
    );
    let mut verdict = Verdict {
        lane: key.lane,
        geometry: key.geometry,
        dtypes: [key.input, key.gate, key.beta].map(python_dtype),
        passed: false,
        rows,
        output_rms: None,
        state_rms: None,
        reason: None,
    };
    match measured {
        Ok((output_rms, state_rms, finite)) => {
            let (output_bound, state_bound) = key.lane.bounds();
            verdict.output_rms = Some(output_rms);
            verdict.state_rms = Some(state_rms);
            verdict.passed = finite && output_rms <= output_bound && state_rms <= state_bound;
            if !verdict.passed {
                let (out, state) = (py_sci(output_rms, 2), py_sci(state_rms, 2));
                let bounds = format!(
                    "(bounds {}, {}), finite={}",
                    py_sci(output_bound, 0),
                    py_sci(state_bound, 0),
                    py_bool(finite)
                );
                verdict.reason = Some(match key.lane {
                    Lane::WyNax => {
                        format!("prefix mismatch out_rms={out} state_rms={state} {bounds}")
                    }
                    Lane::Wide => format!(
                        "first rows differ from the stock kernel by {out} RMS on the outputs \
                         and {state} on the state {bounds}"
                    ),
                });
            }
        }
        Err(error) => verdict.reason = Some(error.to_string()),
    }
    if !verdict.passed {
        count(key.lane, |stats| &mut stats.check_failures);
    }
    VERDICTS.with_borrow_mut(|verdicts| verdicts.insert(key, verdict.clone()));
    verdict
}

/// The rms differences (outputs, state) of `lane` from the stock kernel over
/// `x`, relative to the stock kernel's, and whether every value is finite.
fn compare(lane: Lane, x: &LaneInputs<'_>) -> Result<(f32, f32, bool)> {
    let (y, state) = launch(lane, x)?;
    let linear = match lane {
        Lane::WyNax => x.gate.as_dtype(Dtype::Float32)?.exp()?,
        Lane::Wide => x.gate.clone(),
    };
    let (stock_y, stock_state) =
        gated_delta_kernel(x.queries, x.keys, x.values, &linear, x.beta, x.state)?;
    let output_rms = relative_rms(&y, &stock_y)?;
    let state_rms = relative_rms(&state, &stock_state)?;
    let finite = logical_and(
        y.as_dtype(Dtype::Float32)?.is_finite()?.all(None)?,
        state.is_finite()?.all(None)?,
    )?;
    mtplx_mlx::mlx_rs::transforms::eval([&output_rms, &state_rms, &finite])?;
    Ok((scalar(&output_rms)?, scalar(&state_rms)?, scalar(&finite)?))
}

/// An evaluated scalar's value.
fn scalar<T: mtplx_mlx::mlx_rs::ArrayElement>(x: &Array) -> Result<T> {
    x.try_item_exact::<T>()
        .map_err(|e| Error::Config(format!("a recurrence check's scalar: {e}")))
}

/// `_relative_rms`: `sqrt(mean((ours - ref)²)) / max(sqrt(mean(ref²)), 1e-30)`
/// in float32.
fn relative_rms(ours: &Array, reference: &Array) -> Result<Array> {
    let ours = ours.as_dtype(Dtype::Float32)?;
    let reference = reference.as_dtype(Dtype::Float32)?;
    let delta = ours.subtract(&reference)?;
    let num = delta.multiply(&delta)?.mean(None)?.sqrt()?;
    let den = reference.multiply(&reference)?.mean(None)?.sqrt()?;
    Ok(num.divide(maximum(&den, Array::from_f32(1e-30))?)?)
}

/// How Python's key prints a dtype.
fn python_dtype(dtype: Dtype) -> String {
    let name = match dtype {
        Dtype::Bfloat16 => "bfloat16",
        Dtype::Float16 => "float16",
        Dtype::Float32 => "float32",
        other => return format!("{other:?}"),
    };
    format!("mlx.core.{name}")
}

/// The chunked-WY lane's first-use check, made before the first request.
///
/// It is Python's `warmup_chunked_wy_nax`, on a 128-row canary of `geometry`
/// and `dtype` activations (log-space float32 gates, beta in the activations'
/// type). `wide` is checked on its first eligible forward instead, on that
/// forward's rows, as Python checks it. Returns the verdict made, if any: none
/// when the lane is off or the geometry was checked already.
///
/// # Errors
///
/// Fails when MLX cannot draw the canary.
pub fn warm_up(geometry: Geometry, dtype: Dtype) -> Result<Vec<Verdict>> {
    if !Allowed::from_env().wy_nax {
        return Ok(Vec::new());
    }
    let canary = Canary::draw(geometry, dtype)?;
    let x = LaneInputs {
        queries: &canary.queries,
        keys: &canary.keys,
        values: &canary.values,
        beta: &canary.beta,
        gate: &canary.log_g,
        state: &canary.state,
    };
    let Some(key) = key_of(Lane::WyNax, &x) else {
        return Ok(Vec::new());
    };
    if VERDICTS.with_borrow(|verdicts| verdicts.contains_key(&key)) {
        return Ok(Vec::new());
    }
    Ok(vec![check(key, &x)])
}

/// Python's warm-up canary: 128 rows of scaled normal queries and keys,
/// values at 0.25, beta through a sigmoid, log-space gates in
/// `-(|0.15 n| + 0.01)`, a zero state.
struct Canary {
    queries: Array,
    keys: Array,
    values: Array,
    beta: Array,
    log_g: Array,
    state: Array,
}

impl Canary {
    fn draw(g: Geometry, dtype: Dtype) -> Result<Self> {
        let normal = |shape: &[i32], seed: u64| -> Result<Array> {
            Ok(random::normal::<f32>(
                shape,
                None,
                None,
                &random::key(seed)?,
            )?)
        };
        let rows = CHECK_ROWS;
        let scale = Array::from_f32(mtplx_mlx::narrow(crate::gdn::inv_sqrt(g.key_dim)));
        let log_g = abs(normal(&[1, rows, g.value_heads], 33)?.multiply(Array::from_f32(0.15))?)?
            .add(Array::from_f32(0.01))?
            .negative()?;
        Ok(Self {
            queries: normal(&[1, rows, g.key_heads, g.key_dim], 29)?
                .multiply(&scale)?
                .as_dtype(dtype)?,
            keys: normal(&[1, rows, g.key_heads, g.key_dim], 30)?
                .multiply(&scale)?
                .as_dtype(dtype)?,
            values: normal(&[1, rows, g.value_heads, g.value_dim], 31)?
                .multiply(Array::from_f32(0.25))?
                .as_dtype(dtype)?,
            beta: sigmoid(normal(&[1, rows, g.value_heads], 32)?)?.as_dtype(dtype)?,
            log_g,
            state: zeros::<f32>(&[1, g.value_heads, g.value_dim, g.key_dim])?,
        })
    }
}

/// A Metal kernel as Python builds it: its name, argument names, header and
/// source, every input copied row-contiguous first.
struct Spec {
    name: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    header: &'static str,
    source: &'static str,
}

const WY_NAX_HEADER: &str = include_str!("recurrence/wy_nax.h.metal");

/// `_precompute_kernel()`.
const WY_NAX_PRECOMPUTE: Spec = Spec {
    name: "mtplx_gdn_wy_precompute_c64",
    inputs: &["q", "k", "g_in", "beta", "T_len"],
    outputs: &[
        "m_out",
        "t_out",
        "d_state",
        "d_tail",
        "d_chunk",
        "mt_scales",
        "kq_scales",
    ],
    header: WY_NAX_HEADER,
    source: include_str!("recurrence/wy_nax_precompute.metal"),
};

/// `_scan_kernel()`.
const WY_NAX_SCAN: Spec = Spec {
    name: "mtplx_gdn_wy_scan_c64",
    inputs: &[
        "q",
        "k",
        "v",
        "beta",
        "m_in",
        "t_in",
        "d_state",
        "d_tail",
        "d_chunk",
        "mt_scales",
        "kq_scales",
        "state_in",
        "T_len",
    ],
    outputs: &["y", "state_out"],
    header: WY_NAX_HEADER,
    source: include_str!("recurrence/wy_nax_scan.metal"),
};

/// `gdn_recurrence_wide._kernel()`; Python's `metal_kernel` copies inputs
/// row-contiguous by default.
const WIDE: Spec = Spec {
    name: "mtplx_gdn_recurrence_wide_c32",
    inputs: &["q", "k", "v", "g", "beta", "state_in", "T"],
    outputs: &["y", "state_out"],
    header: include_str!("recurrence/wide.h.metal"),
    source: include_str!("recurrence/wide.metal"),
};

thread_local! {
    /// Kernel handles are not `Send`; the engine runs every forward on one
    /// owner thread, which builds each kernel once.
    static KERNELS: RefCell<HashMap<&'static str, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
}

/// One launch of `spec`, to its `N` outputs.
fn apply<const N: usize>(
    spec: &Spec,
    inputs: &[&Array],
    outputs: &[MetalKernelOutput; N],
    grid: (i32, i32, i32),
    threadgroup: (i32, i32, i32),
    template_args: Vec<(String, TemplateArg)>,
) -> Result<[Array; N]> {
    KERNELS.with_borrow_mut(|kernels| {
        let kernel = kernels
            .entry(spec.name)
            .or_insert_with(|| {
                MetalKernel::new(
                    spec.name,
                    spec.inputs,
                    spec.outputs,
                    spec.source,
                    MetalKernelOptions {
                        header: spec.header.to_owned(),
                        ensure_row_contiguous: true,
                        atomic_outputs: false,
                    },
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Config(format!("{}: {e}", spec.name)))?;
        let options = MetalKernelApplyOptions {
            template_args,
            ..Default::default()
        };
        // SAFETY: the sources are Python's, launched with Python's grids,
        // threadgroups and output shapes for these input shapes
        // (`launch_chunked_wy_nax`, `gdn_recurrence_wide._launch`), which
        // `applies` has checked; each kernel reads its inputs and writes its
        // outputs only inside those shapes.
        let out = unsafe { kernel.apply(inputs, outputs, grid, threadgroup, options) }?;
        <[Array; N]>::try_from(out)
            .map_err(|out| Error::Config(format!("{} returned {} outputs", spec.name, out.len())))
    })
}

fn template(entries: &[(&str, TemplateArg)]) -> Vec<(String, TemplateArg)> {
    entries
        .iter()
        .map(|(name, arg)| ((*name).to_owned(), *arg))
        .collect()
}

fn output(shape: &[i32], dtype: Dtype) -> MetalKernelOutput {
    MetalKernelOutput {
        shape: shape.to_vec(),
        dtype,
    }
}

/// The first half of `launch_chunked_wy_nax(..., is_log_g=True)`: the
/// precompute kernel's `m_out, t_out, d_state, d_tail, d_chunk, mt_scales,
/// kq_scales`.
///
/// Like Python's launch, it leaves the top-right 32x32 block of each 64x64
/// `m_out` and `t_out` tile unwritten, so that block holds whatever its buffer
/// held before. The scan never reads it: with the block full of NaN, either
/// infinity or float16's largest value, `y` and the state are still Python's
/// bits (`the_scan_never_reads_the_unwritten_block`), so the port need not
/// clear it.
fn wy_nax_precompute(x: &LaneInputs<'_>) -> Result<[Array; 7]> {
    let [batch, rows, key_heads, key_dim] = dims4(x.keys)?;
    let [_, _, value_heads, _] = dims4(x.values)?;
    let chunks = (rows + WY_CHUNK - 1) / WY_CHUNK;
    let bhv = batch * value_heads;
    let bhk = batch * key_heads;
    let f16 = Dtype::Float16;
    let f32 = Dtype::Float32;
    apply(
        &WY_NAX_PRECOMPUTE,
        &[x.queries, x.keys, x.gate, x.beta, &Array::from_int(rows)],
        &[
            output(&[bhv, chunks, WY_CHUNK, WY_CHUNK], f16),
            output(&[bhv, chunks, WY_CHUNK, WY_CHUNK], f16),
            output(&[bhv, rows], f32),
            output(&[bhv, rows], f32),
            output(&[bhv, chunks], f32),
            output(&[bhv, chunks, 2], f32),
            output(&[bhk, chunks, 2], f32),
        ],
        (WY_THREADS, chunks, bhk),
        (WY_THREADS, 1, 1),
        template(&[
            ("InT", TemplateArg::Dtype(x.queries.dtype())),
            ("GateT", TemplateArg::Dtype(x.gate.dtype())),
            ("BetaT", TemplateArg::Dtype(x.beta.dtype())),
            ("Dk", TemplateArg::Int(key_dim)),
            ("Hk", TemplateArg::Int(key_heads)),
            ("Hv", TemplateArg::Int(value_heads)),
            ("IS_LOG_G", TemplateArg::Bool(true)),
        ]),
    )
}

/// The second half of `launch_chunked_wy_nax`: the scan over the precompute
/// kernel's outputs, to the output rows and the final state.
fn wy_nax_scan(x: &LaneInputs<'_>, precomputed: &[Array; 7]) -> Result<(Array, Array)> {
    let [batch, rows, key_heads, key_dim] = dims4(x.keys)?;
    let [_, _, value_heads, value_dim] = dims4(x.values)?;
    let [m, t, d_state, d_tail, d_chunk, mt_scales, kq_scales] = precomputed;
    let outputs = apply(
        &WY_NAX_SCAN,
        &[
            x.queries,
            x.keys,
            x.values,
            x.beta,
            m,
            t,
            d_state,
            d_tail,
            d_chunk,
            mt_scales,
            kq_scales,
            x.state,
            &Array::from_int(rows),
        ],
        &[
            output(&[batch, rows, value_heads, value_dim], x.queries.dtype()),
            output(x.state.shape(), Dtype::Float32),
        ],
        (WY_THREADS, value_dim / WY_VALUE_TILE, batch * value_heads),
        (WY_THREADS, 1, 1),
        template(&[
            ("InT", TemplateArg::Dtype(x.queries.dtype())),
            ("BetaT", TemplateArg::Dtype(x.beta.dtype())),
            ("Dk", TemplateArg::Int(key_dim)),
            ("Dv", TemplateArg::Int(value_dim)),
            ("Hk", TemplateArg::Int(key_heads)),
            ("Hv", TemplateArg::Int(value_heads)),
        ]),
    )?;
    // The outputs (`y`, then `state_out`) as a pair.
    Ok(outputs.into())
}

/// `gdn_recurrence_wide._launch(q, k, v, g, beta, state)`.
fn wide(x: &LaneInputs<'_>) -> Result<(Array, Array)> {
    let [batch, rows, key_heads, key_dim] = dims4(x.keys)?;
    let [_, _, value_heads, value_dim] = dims4(x.values)?;
    let lanes = key_dim / WIDE_COLUMNS;
    let steps = Array::from_int(rows);
    let outputs = apply(
        &WIDE,
        &[x.queries, x.keys, x.values, x.gate, x.beta, x.state, &steps],
        &[
            output(&[batch, rows, value_heads, value_dim], x.queries.dtype()),
            output(x.state.shape(), x.state.dtype()),
        ],
        (
            SIMD_WIDTH,
            value_dim / (SIMD_WIDTH / lanes),
            batch * value_heads,
        ),
        (SIMD_WIDTH, 1, 1),
        template(&[
            ("InT", TemplateArg::Dtype(x.queries.dtype())),
            ("GateT", TemplateArg::Dtype(x.gate.dtype())),
            ("BetaT", TemplateArg::Dtype(x.beta.dtype())),
            ("StT", TemplateArg::Dtype(x.state.dtype())),
            ("Dk", TemplateArg::Int(key_dim)),
            ("Dv", TemplateArg::Int(value_dim)),
            ("Hk", TemplateArg::Int(key_heads)),
            ("Hv", TemplateArg::Int(value_heads)),
        ]),
    )?;
    // The outputs (`y`, then `state_out`) as a pair.
    Ok(outputs.into())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mtplx_mlx::mlx_rs::ops::{select, sigmoid, zeros};
    use mtplx_mlx::mlx_rs::{Array, Dtype, random};
    use mtplx_mlx::{gated_delta_g, gated_delta_log_g};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{
        Allowed, Geometry, Key, Lane, LaneInputs, Spec, Step, VERDICTS, Verdict, WIDE,
        WIDE_DEFAULT, WY_CHUNK, WY_NAX_DEFAULT, WY_NAX_PRECOMPUTE, WY_NAX_SCAN, candidates,
        dispatch, key_of, py_sci, run, stats, switch_on, warm_up, wide, wy_nax_precompute,
        wy_nax_scan,
    };
    use crate::Result;

    /// The Quality pack's GDN geometry, which the reference uses.
    const QWEN4: Geometry = Geometry {
        key_heads: 16,
        key_dim: 128,
        value_heads: 32,
        value_dim: 128,
    };

    /// Both lanes allowed, whatever the switches' defaults.
    const BOTH: Allowed = Allowed {
        wy_nax: true,
        wide: true,
    };

    /// `rust/tools/parity/gdn-recurrence-ref.json`, written by
    /// `gdn_recurrence_ref.py` beside it from Python's lanes on an M5.
    fn reference() -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/parity/gdn-recurrence-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("gdn-recurrence-ref.json parses")
    }

    fn sha256(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// The reference's digest of a floating array: its little-endian bytes
    /// in row-major order, widened to float32.
    fn digest(x: &Array) -> Result<String> {
        let wide = x.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
        wide.eval()?;
        let bytes: Vec<u8> = wide
            .as_slice::<f32>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        Ok(sha256(&bytes))
    }

    /// A `[..., 64, 64]` precompute tile (`m_out`, `t_out`) with the top-right
    /// 32x32 block zeroed: the kernel never writes it (the scan never reads
    /// it), so it holds whatever the buffer held before, here as in Python.
    fn written(tile: &Array) -> Result<Array> {
        unwritten_as(tile, 0.0)
    }

    /// A precompute tile with its unwritten top-right 32x32 block set to
    /// `value`.
    fn unwritten_as(tile: &Array, value: f32) -> Result<Array> {
        let width = WY_CHUNK;
        let half = width / 2;
        let unwritten: Vec<bool> = (0..width * width)
            .map(|i| i / width < half && i % width >= half)
            .collect();
        let mask = Array::from_slice(&unwritten, &[width, width]);
        let fill = Array::from_f32(value).as_dtype(tile.dtype())?;
        Ok(select(&mask, &fill, tile)?)
    }

    fn recorded<'a>(value: &'a Value, key: &str) -> &'a str {
        value[key]
            .as_str()
            .unwrap_or_else(|| panic!("{key} not recorded"))
    }

    fn int(value: &Value, key: &str) -> i32 {
        value[key]
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or_else(|| panic!("{key}"))
    }

    /// `normal(shape, seed, scale, dtype)` of the recorder.
    fn normal(shape: &[i32], seed: u64, scale: f32, dtype: Dtype) -> Result<Array> {
        let drawn = random::normal::<f32>(shape, None, None, &random::key(seed)?)?;
        Ok(drawn.multiply(Array::from_f32(scale))?.as_dtype(dtype)?)
    }

    /// A case's seeded inputs and production's gates, as the recorder draws
    /// and computes them.
    struct Case {
        name: String,
        q: Array,
        k: Array,
        v: Array,
        a: Array,
        b: Array,
        a_log: Array,
        dt_bias: Array,
        state: Array,
        beta: Array,
        log_g: Array,
        g: Array,
    }

    impl Case {
        fn draw(case: &Value) -> Result<Self> {
            let rows = int(case, "rows");
            let seed = u64::try_from(int(case, "seed")).expect("seed");
            let carried = case["carried_state"].as_bool().expect("carried_state");
            let offset = case["a_log_offset"].as_f64().expect("a_log_offset");
            let base = seed * 16;
            let bf16 = Dtype::Bfloat16;
            let g = QWEN4;
            let key_dim = f64::from(g.key_dim);
            let q_scale = mtplx_mlx::narrow(key_dim.recip());
            let k_scale = mtplx_mlx::narrow(key_dim.powf(-0.5));
            let a_log =
                random::normal::<f32>(&[g.value_heads], None, None, &random::key(base + 6)?)?
                    .multiply(Array::from_f32(0.5))?
                    .add(Array::from_f32(mtplx_mlx::narrow(offset)))?
                    .as_dtype(bf16)?;
            let state_shape = [1, g.value_heads, g.value_dim, g.key_dim];
            let state = if carried {
                normal(&state_shape, base + 8, 0.01, Dtype::Float32)?
            } else {
                zeros::<f32>(&state_shape)?
            };
            let a = normal(&[1, rows, g.value_heads], base + 4, 1.0, bf16)?;
            let b = normal(&[1, rows, g.value_heads], base + 5, 1.0, bf16)?;
            let dt_bias = normal(&[g.value_heads], base + 7, 0.5, bf16)?;
            Ok(Self {
                name: case["name"].as_str().expect("name").to_owned(),
                q: normal(&[1, rows, g.key_heads, g.key_dim], base + 1, q_scale, bf16)?,
                k: normal(&[1, rows, g.key_heads, g.key_dim], base + 2, k_scale, bf16)?,
                v: normal(&[1, rows, g.value_heads, g.value_dim], base + 3, 0.5, bf16)?,
                beta: sigmoid(&b)?,
                log_g: gated_delta_log_g(&a_log, &a, &dt_bias)?,
                g: gated_delta_g(&a_log, &a, &dt_bias)?,
                a,
                b,
                a_log,
                dt_bias,
                state,
            })
        }

        fn lane_inputs<'a>(&'a self, gate: &'a Array) -> LaneInputs<'a> {
            LaneInputs {
                queries: &self.q,
                keys: &self.k,
                values: &self.v,
                beta: &self.beta,
                gate,
                state: &self.state,
            }
        }

        fn step(&self) -> Step<'_> {
            Step {
                queries: &self.q,
                keys: &self.k,
                values: &self.v,
                beta: &self.beta,
                decay: &self.g,
                a_log: &self.a_log,
                decay_logits: &self.a,
                dt_bias: &self.dt_bias,
                state: &self.state,
            }
        }
    }

    fn cases(reference: &Value) -> &Vec<Value> {
        reference["cases"].as_array().expect("cases")
    }

    fn assert_digests(case: &str, lane: &str, recorded: &Value, ours: &[(&str, &Array)]) {
        for (name, array) in ours {
            assert_eq!(
                digest(array).expect("digest"),
                super::tests::recorded(recorded, name),
                "{case}: {lane} {name} differs from Python's"
            );
        }
    }

    #[test]
    fn kernels_are_pythons() {
        let reference = reference();
        let kernels = reference["kernels"].as_object().expect("kernels");
        let specs: [&Spec; 3] = [&WY_NAX_PRECOMPUTE, &WY_NAX_SCAN, &WIDE];
        assert_eq!(kernels.len(), specs.len(), "the lanes build three kernels");
        for spec in specs {
            let recorded = &kernels[spec.name];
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
                Some(true),
                "{} row contiguity",
                spec.name
            );
            assert_eq!(
                sha256(spec.header.as_bytes()),
                super::tests::recorded(recorded, "header_sha256"),
                "{} header",
                spec.name
            );
            assert_eq!(
                sha256(spec.source.as_bytes()),
                super::tests::recorded(recorded, "source_sha256"),
                "{} source",
                spec.name
            );
        }
        let geometry = &reference["geometry"];
        assert_eq!(
            [
                int(geometry, "key_heads"),
                int(geometry, "key_dim"),
                int(geometry, "value_heads"),
                int(geometry, "value_dim"),
            ],
            [
                QWEN4.key_heads,
                QWEN4.key_dim,
                QWEN4.value_heads,
                QWEN4.value_dim,
            ]
        );
    }

    #[test]
    fn inputs_and_gates_are_pythons() -> Result<()> {
        let reference = reference();
        for case in cases(&reference) {
            let x = Case::draw(case)?;
            assert_digests(
                &x.name,
                "input",
                &case["inputs"],
                &[
                    ("q", &x.q),
                    ("k", &x.k),
                    ("v", &x.v),
                    ("a", &x.a),
                    ("b", &x.b),
                    ("a_log", &x.a_log),
                    ("dt_bias", &x.dt_bias),
                    ("state", &x.state),
                ],
            );
            assert_digests(
                &x.name,
                "gate",
                &case["gates"],
                &[("beta", &x.beta), ("log_g", &x.log_g), ("g", &x.g)],
            );
        }
        Ok(())
    }

    #[test]
    fn wy_nax_is_pythons() -> Result<()> {
        let reference = reference();
        let mut ran = 0;
        for case in cases(&reference).iter().filter(|c| c["wy"].is_object()) {
            let x = Case::draw(case)?;
            let inputs = x.lane_inputs(&x.log_g);
            let precomputed = wy_nax_precompute(&inputs)?;
            let (y, state) = wy_nax_scan(&inputs, &precomputed)?;
            let names = [
                "m_out",
                "t_out",
                "d_state",
                "d_tail",
                "d_chunk",
                "mt_scales",
                "kq_scales",
            ];
            let [m, t, ..] = &precomputed;
            let (m, t) = (written(m)?, written(t)?);
            let mut ours: Vec<(&str, &Array)> = names.into_iter().zip(&precomputed).collect();
            ours[0].1 = &m;
            ours[1].1 = &t;
            ours.extend([("y", &y), ("state_out", &state)]);
            assert_digests(&x.name, "WY-NAX", &case["wy"], &ours);
            ran += 1;
        }
        assert!(ran >= 7, "the reference records WY-NAX on {ran} cases");
        Ok(())
    }

    /// The scan never reads the block of `m_out` and `t_out` the precompute
    /// kernel leaves unwritten: with that block full of NaN, either infinity
    /// or float16's largest value (stale bytes from MLX's pool could be any
    /// of them), `y` and the state are still Python's bits on every case.
    #[test]
    fn the_scan_never_reads_the_unwritten_block() -> Result<()> {
        let reference = reference();
        let mut ran = 0;
        for case in cases(&reference).iter().filter(|c| c["wy"].is_object()) {
            let x = Case::draw(case)?;
            let inputs = x.lane_inputs(&x.log_g);
            let precomputed = wy_nax_precompute(&inputs)?;
            for fill in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 65504.0] {
                let mut poisoned = precomputed.clone();
                poisoned[0] = unwritten_as(&precomputed[0], fill)?;
                poisoned[1] = unwritten_as(&precomputed[1], fill)?;
                assert_ne!(
                    digest(&poisoned[0])?,
                    digest(&written(&precomputed[0])?)?,
                    "{}: the fill {fill} reached m_out's unwritten block",
                    x.name
                );
                let (y, state) = wy_nax_scan(&inputs, &poisoned)?;
                assert_digests(
                    &format!("{} (unwritten block = {fill})", x.name),
                    "WY-NAX",
                    &case["wy"],
                    &[("y", &y), ("state_out", &state)],
                );
            }
            ran += 1;
        }
        assert!(ran >= 7, "the reference records WY-NAX on {ran} cases");
        Ok(())
    }

    #[test]
    fn wide_is_pythons() -> Result<()> {
        let reference = reference();
        let mut ran = 0;
        for case in cases(&reference).iter().filter(|c| c["wide"].is_object()) {
            let x = Case::draw(case)?;
            let (y, state) = wide(&x.lane_inputs(&x.g))?;
            assert_digests(
                &x.name,
                "wide",
                &case["wide"],
                &[("y", &y), ("state_out", &state)],
            );
            ran += 1;
        }
        assert!(ran >= 5, "the reference records wide on {ran} cases");
        Ok(())
    }

    /// With both lanes allowed, the dispatch serves each prefill width with
    /// the lane Python's production uses there, Python's bits included, and a
    /// capturing forward with the stock kernel.
    #[test]
    fn the_dispatch_serves_production_lanes() -> Result<()> {
        if !mtplx_mlx::tensor_units() {
            return Ok(());
        }
        let reference = reference();
        let find = |name: &str| {
            cases(&reference)
                .iter()
                .find(|c| c["name"] == name)
                .unwrap_or_else(|| panic!("{name} recorded"))
        };
        let before = stats();
        let ragged = find("wy-ragged");
        let x = Case::draw(ragged)?;
        let (y, state) = dispatch(&x.step(), true, BOTH)?;
        assert_digests(
            &x.name,
            "dispatch",
            &ragged["wy"],
            &[("y", &y), ("state_out", &state)],
        );
        let narrow = find("wide-200");
        let x = Case::draw(narrow)?;
        let (y, state) = dispatch(&x.step(), true, BOTH)?;
        assert_digests(
            &x.name,
            "dispatch",
            &narrow["wide"],
            &[("y", &y), ("state_out", &state)],
        );
        let (y, state) = run(&x.step(), false)?;
        let (stock_y, stock_state) =
            super::gated_delta_kernel(&x.q, &x.k, &x.v, &x.g, &x.beta, &x.state)?;
        assert_eq!(
            digest(&y)?,
            digest(&stock_y)?,
            "a capturing forward runs stock"
        );
        assert_eq!(digest(&state)?, digest(&stock_state)?);
        let after = stats();
        assert_eq!(after.wy_nax.calls - before.wy_nax.calls, 1);
        assert_eq!(after.wide.calls - before.wide.calls, 1);
        assert_eq!(after.stock.calls - before.stock.calls, 1);
        Ok(())
    }

    #[test]
    fn the_warm_up_passes_pythons_bounds() -> Result<()> {
        if !mtplx_mlx::tensor_units() {
            return Ok(());
        }
        let verdicts = warm_up(QWEN4, Dtype::Bfloat16)?;
        let allowed = Allowed::from_env();
        let expected = usize::from(allowed.wy_nax);
        assert_eq!(verdicts.len(), expected, "{verdicts:?}");
        for verdict in &verdicts {
            assert_eq!(verdict.lane, Lane::WyNax);
            assert!(verdict.passed, "{verdict}");
            assert_eq!(verdict.rows, 128);
        }
        assert!(
            warm_up(QWEN4, Dtype::Bfloat16)?.is_empty(),
            "a checked geometry is not checked again"
        );
        Ok(())
    }

    /// A geometry whose check failed hands every forward on to the next lane
    /// and counts the fallback.
    #[test]
    fn a_failed_check_hands_the_forward_on() -> Result<()> {
        if !mtplx_mlx::tensor_units() {
            return Ok(());
        }
        let reference = reference();
        let case = cases(&reference)
            .iter()
            .find(|c| c["name"] == "wy-floor")
            .expect("wy-floor recorded");
        let x = Case::draw(case)?;
        let log_g = x.log_g.clone();
        let key = key_of(Lane::WyNax, &x.lane_inputs(&log_g)).expect("WY-NAX applies");
        VERDICTS.with_borrow_mut(|verdicts| {
            verdicts.insert(
                key,
                Verdict {
                    lane: Lane::WyNax,
                    geometry: key.geometry,
                    dtypes: Default::default(),
                    passed: false,
                    rows: 128,
                    output_rms: None,
                    state_rms: None,
                    reason: Some("forced".into()),
                },
            )
        });
        let before = stats();
        let (y, state) = dispatch(&x.step(), true, BOTH)?;
        let after = stats();
        VERDICTS.with_borrow_mut(|verdicts| verdicts.remove(&key));
        assert_eq!(after.wy_nax.fallbacks - before.wy_nax.fallbacks, 1);
        assert_eq!(after.wy_nax.calls, before.wy_nax.calls);
        assert_digests(
            &x.name,
            "fallback",
            &case["wide"],
            &[("y", &y), ("state_out", &state)],
        );
        Ok(())
    }

    #[test]
    fn switches_read_pythons_words() {
        for default in [true, false] {
            assert_eq!(switch_on(None, default), default);
            for on in ["", "1", "true", "on", "yes", " 2 "] {
                assert!(switch_on(Some(on), default), "{on:?}");
            }
            for off in ["0", "false", "No", " off ", "DISABLED"] {
                assert!(!switch_on(Some(off), default), "{off:?}");
            }
        }
        assert!(
            switch_on(None, WY_NAX_DEFAULT),
            "the chunked-WY lane is on by default"
        );
        assert!(
            !switch_on(None, WIDE_DEFAULT),
            "`wide` is off until it passes the noise-floor gate"
        );
    }

    #[test]
    fn candidates_follow_production() {
        let both = Allowed {
            wy_nax: true,
            wide: true,
        };
        let lanes = |rows, prefill, allowed| candidates(rows, prefill, allowed).collect::<Vec<_>>();
        for rows in [1, 3, 8, 127] {
            assert!(lanes(rows, true, both).is_empty(), "{rows}");
        }
        for rows in [128, 200, 255] {
            assert_eq!(lanes(rows, true, both), [Lane::Wide], "{rows}");
        }
        for rows in [256, 300, 2047, 4096] {
            assert_eq!(lanes(rows, true, both), [Lane::WyNax, Lane::Wide], "{rows}");
        }
        assert!(
            lanes(4096, false, both).is_empty(),
            "verify and lanes run stock"
        );
        let wide_only = Allowed {
            wy_nax: false,
            wide: true,
        };
        assert_eq!(lanes(300, true, wide_only), [Lane::Wide]);
        let wy_only = Allowed {
            wy_nax: true,
            wide: false,
        };
        assert_eq!(lanes(300, true, wy_only), [Lane::WyNax]);
        assert!(lanes(200, true, wy_only).is_empty());
    }

    #[test]
    fn applies_follows_python() -> Result<()> {
        let bf16 = Dtype::Bfloat16;
        let draw =
            |shape: &[i32], dtype: Dtype| zeros::<f32>(shape).and_then(|z| z.as_dtype(dtype));
        let inputs = |key_dim: i32, value_dim: i32, state: Dtype| -> Result<[Array; 6]> {
            Ok([
                draw(&[1, 300, 16, key_dim], bf16)?,
                draw(&[1, 300, 16, key_dim], bf16)?,
                draw(&[1, 300, 32, value_dim], bf16)?,
                draw(&[1, 300, 32], bf16)?,
                draw(&[1, 300, 32], Dtype::Float32)?,
                draw(&[1, 32, value_dim, key_dim], state)?,
            ])
        };
        let applies = |lane, [q, k, v, beta, gate, state]: &[Array; 6]| {
            key_of(
                lane,
                &LaneInputs {
                    queries: q,
                    keys: k,
                    values: v,
                    beta,
                    gate,
                    state,
                },
            )
        };
        let qwen4 = inputs(128, 128, Dtype::Float32)?;
        assert_eq!(
            applies(Lane::WyNax, &qwen4),
            Some(Key {
                lane: Lane::WyNax,
                input: bf16,
                gate: Dtype::Float32,
                beta: bf16,
                geometry: QWEN4,
            })
        );
        assert!(applies(Lane::Wide, &qwen4).is_some());
        let bf16_state = inputs(128, 128, bf16)?;
        assert!(
            applies(Lane::WyNax, &bf16_state).is_none(),
            "a float32 state"
        );
        assert!(applies(Lane::Wide, &bf16_state).is_none());
        let narrow_keys = inputs(96, 128, Dtype::Float32)?;
        assert!(applies(Lane::WyNax, &narrow_keys).is_none(), "Dk 64 or 128");
        assert!(
            applies(Lane::Wide, &narrow_keys).is_none(),
            "Dk / 32 a power of two"
        );
        let ragged_values = inputs(64, 48, Dtype::Float32)?;
        assert!(
            applies(Lane::WyNax, &ragged_values).is_none(),
            "Dv a multiple of 32"
        );
        assert!(
            applies(Lane::Wide, &ragged_values).is_some(),
            "Dv a multiple of 16"
        );
        Ok(())
    }

    #[test]
    fn verdicts_print_pythons_message() {
        let verdict = Verdict {
            lane: Lane::WyNax,
            geometry: QWEN4,
            dtypes: [
                "mlx.core.bfloat16".into(),
                "mlx.core.float32".into(),
                "mlx.core.bfloat16".into(),
            ],
            passed: true,
            rows: 128,
            output_rms: Some(1.2e-3),
            state_rms: Some(3.5e-4),
            reason: None,
        };
        // Production's log line, 2026-12-12.
        assert_eq!(
            verdict.to_string(),
            "[gdn-chunked-wy-nax] on for ('mlx.core.bfloat16', 'mlx.core.float32', \
             'mlx.core.bfloat16', 16, 128, 32, 128, True): first 128 rows within 1.2e-03 RMS \
             (outputs) and 3.5e-04 (state) of the stock kernel"
        );
        let wide = Verdict {
            lane: Lane::Wide,
            output_rms: Some(8.1e-7),
            state_rms: Some(1.0e-7),
            ..verdict
        };
        assert_eq!(
            wide.to_string(),
            "[gdn-wide-recurrence] on for ('mlx.core.bfloat16', 'mlx.core.float32', \
             'mlx.core.bfloat16', 16, 128, 32, 128): first 128 rows within 8.1e-07 RMS \
             (outputs) and 1.0e-07 (state) of the stock kernel"
        );
        let failed = Verdict {
            passed: false,
            reason: Some("RuntimeError: no kernel".into()),
            ..wide
        };
        assert_eq!(
            failed.to_string(),
            "[gdn-wide-recurrence] off for ('mlx.core.bfloat16', 'mlx.core.float32', \
             'mlx.core.bfloat16', 16, 128, 32, 128): RuntimeError: no kernel; the stock kernel \
             serves"
        );
    }

    #[test]
    fn numbers_print_as_python_prints_them() {
        assert_eq!(py_sci(1.2e-3, 1), "1.2e-03");
        assert_eq!(py_sci(3e-3, 0), "3e-03");
        assert_eq!(py_sci(1.5, 2), "1.50e+00");
        assert_eq!(py_sci(2.5e12, 1), "2.5e+12");
        assert_eq!(py_sci(f32::NAN, 2), "nan");
        assert_eq!(py_sci(f32::NEG_INFINITY, 2), "-inf");
    }
}
