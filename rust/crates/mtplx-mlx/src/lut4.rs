//! The float32 reference of a `lut4_lm` expert projection: Python's
//! `_lut4_fwht32_f32`, `_lut4_dequant_f32` and `_lut4_indexed_mm_ref`
//! (`mtplx/models/qwen4_exp.py:3197-3290`), op for op.
//!
//! It is the oracle the projection's Metal kernels are checked against, as
//! Python checks its own (`_checked_lut4`, `prefill_moe_tiles.py:2393`). It
//! runs Python's arithmetic operations in Python's order, in float32 on the
//! default device: the same 16-entry table, the same five butterfly stages, and
//! one matmul per expert over that expert's rows, with experts dequantized eight
//! at a time. Only the data movement between them differs (a split and a
//! concatenation where Python indexes and stacks). On the inputs
//! `lut4_mm_ref.py` records (`tools/parity/lut4-mm-ref.json`) every output is
//! Python's bits, which the test requires while both sides run the same MLX
//! release.
//!
//! "Float32" holds for the dequantized weights, the rotation and one-row
//! products, not for every product: on a tensor-unit GPU (M5), MLX's float32
//! matmul of two or more rows runs at reduced precision, measured at up to
//! 3e-4 of the sum of the terms' magnitudes against 1e-7 on the CPU. Python's
//! reference shares that, and this one matches it; run it inside
//! `mlx_rs::with_device(Device::cpu(), ..)` for float32 throughout.
//!
//! [`Lut4Switch::forward`] is the projection the model runs, Python's
//! `Lut4SwitchLinear.__call__` (`qwen4_exp.py:3408`): on a GPU with tensor
//! units, Python's FWHT32 and tile kernels ([`kernels`]) over the routed
//! pairs sorted by expert; elsewhere, this reference.

pub mod kernels;

use std::collections::BTreeMap;

use mlx_rs::ops::indexing::{IndexOp, put_along_axis, take_axis};
use mlx_rs::ops::{argsort_axis, concatenate, zeros_dtype};
use mlx_rs::{Array, Device, Dtype, Stream};

use crate::{Error, Lut4Switch, Result};

/// The eight Lloyd-Max magnitudes a code's low three bits index, as Python
/// holds them (`_LM4_MAG_EXACT`, `qwen4_exp.py:3142`): float16 values, so
/// exact in float32.
pub const MAGNITUDES: [f32; 8] = [
    0.128_417_97,
    0.387_939_45,
    0.656_738_3,
    0.942_382_8,
    1.255_859_4,
    1.618_164_1,
    2.068_359_4,
    2.732_421_9,
];

/// `1 / sqrt(32)` rounded to float32, as MLX rounds Python's
/// `1.0 / math.sqrt(32.0)` when it multiplies a float32 array.
const NORM: f32 = 0.176_776_69;

/// Experts dequantized per batch, as `_lut4_indexed_mm_ref`'s `expert_chunk`.
const EXPERT_CHUNK: usize = 8;

/// The orthonormal 32-wide Walsh-Hadamard transform of each 32-column block
/// of `x`'s last axis, in float32, after multiplying by `signs` when given
/// (`_lut4_fwht32_f32` with `sign_mode` "pre"): Sylvester order, butterfly
/// strides 1 to 16, then a multiply by `1 / sqrt(32)`.
///
/// # Errors
///
/// Fails when the last axis is not a whole number of 32-blocks, when `signs`
/// is not one value per column, or when MLX rejects an operation.
pub fn fwht32(x: &Array, signs: Option<&Array>) -> Result<Array> {
    // G4 detector, not a step count. This host spelling builds roughly thirty nodes per call (a reshape, a
    // split, an add, a subtract, a concatenate and a reshape at each of five butterfly strides), and it is the
    // dequant/reference path -- the served block rotates through `kernels::fwht32` on device instead. One note
    // per call is enough to prove from a census whether that reference path is ever reached on a measured
    // shape; if it reads nonzero, the block's step count is far larger than the device census alone reports.
    crate::launches::note("lut4.fwht32.host_reference_path");
    let Some(&width) = x.shape().last() else {
        return Err(Error::Format("fwht32: a scalar input".into()));
    };
    if width == 0 || width % 32 != 0 {
        return Err(Error::Format(format!(
            "fwht32: a last axis of {width}, not whole 32-blocks"
        )));
    }
    let mut y = x.as_dtype(Dtype::Float32)?;
    if let Some(signs) = signs {
        if signs.shape() != [width] {
            return Err(Error::Format(format!(
                "fwht32: signs {:?} for a last axis of {width}",
                signs.shape()
            )));
        }
        y = y.multiply(signs.as_dtype(Dtype::Float32)?)?;
    }
    let mut stride = 1;
    while stride < 32 {
        let halves = y
            .reshape(&[-1, 32 / (2 * stride), 2, stride])?
            .split_equal(2, 2)?;
        let (left, right) = (&halves[0], &halves[1]);
        y = concatenate(&[left.add(right)?, left.subtract(right)?], 2)?.reshape(&[-1, 32])?;
        stride *= 2;
    }
    Ok(y.reshape(x.shape())?.multiply(Array::from_f32(NORM))?)
}

/// The float32 weights `[..., out, in]` of packed codes `weight`
/// (`uint32 [..., out, in / 8]`) and their `scales`
/// (`[..., out, in / group_size]`), still in the rotated basis
/// (`_lut4_dequant_f32` without `unrotate`): input `k` of a row is nibble
/// `k % 8` of word `k / 8`; its low three bits index [`MAGNITUDES`], bit 3
/// negates, and the group's scale multiplies.
///
/// # Errors
///
/// Fails when the shapes disagree with `group_size` or MLX rejects an
/// operation.
pub fn dequantize(weight: &Array, scales: &Array, group_size: i32) -> Result<Array> {
    let shape = weight.shape();
    let Some((&words, lead)) = shape.split_last() else {
        return Err(Error::Format("dequantize: scalar codes".into()));
    };
    let inputs = words * 8;
    if group_size <= 0
        || inputs % group_size != 0
        || scales.shape().split_last() != Some((&(inputs / group_size), lead))
    {
        return Err(Error::Format(format!(
            "dequantize: codes {shape:?} and scales {:?} do not make groups of {group_size}",
            scales.shape()
        )));
    }
    let mut table = MAGNITUDES.to_vec();
    table.extend(MAGNITUDES.iter().map(|m| -m));
    let table = Array::from_slice(&table, &[16]);
    let shifts = Array::from_slice(&[0_u32, 4, 8, 12, 16, 20, 24, 28], &[8]);
    let mut spread = lead.to_vec();
    spread.extend([words, 1]);
    let codes = mlx_rs::ops::bitwise_and(
        weight.reshape(&spread)?.right_shift(&shifts)?,
        Array::from_slice(&[0xF_u32], &[1]),
    )?
    .as_dtype(Dtype::Int32)?;
    let mut flat = lead.to_vec();
    flat.push(inputs);
    let mut grouped = lead.to_vec();
    grouped.extend([inputs / group_size, group_size]);
    let mut per_scale = lead.to_vec();
    per_scale.extend([inputs / group_size, 1]);
    let levels = table.take_axis(codes.reshape(&flat)?, 0)?;
    Ok(levels
        .reshape(&grouped)?
        .multiply(scales.as_dtype(Dtype::Float32)?.reshape(&per_scale)?)?
        .reshape(&flat)?)
}

/// The integer values of a 1-D array, on the host.
fn host_ints(what: &str, values: &Array) -> Result<Vec<i32>> {
    let integer = matches!(
        values.dtype(),
        Dtype::Int8
            | Dtype::Int16
            | Dtype::Int32
            | Dtype::Int64
            | Dtype::Uint8
            | Dtype::Uint16
            | Dtype::Uint32
            | Dtype::Uint64
    );
    if !integer || values.ndim() != 1 {
        return Err(Error::Format(format!(
            "lut4_lm reference: {what} are {:?} {:?}, not a 1-D integer array",
            values.dtype(),
            values.shape()
        )));
    }
    if values.size() == 0 {
        return Ok(Vec::new());
    }
    // `as_dtype` keeps a strided view strided when the dtype already fits;
    // the host copy needs row-major data.
    let wide = values.as_dtype(Dtype::Int32)?.contiguous()?;
    wide.eval()?;
    let host = wide
        .try_as_slice::<i32>()
        .map_err(|e| Error::Format(format!("lut4_lm reference: {what}: {e:?}")))?;
    Ok(host.to_vec())
}

/// An `i32` length of a host list.
fn length(what: &str, n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::Format(format!("lut4_lm reference: {n} {what}")))
}

/// `MTPLX_QWEN4_PREFILL_PAIRED_PLAN`: ask a paired gate+up launch for Python's
/// paired tile plan instead of the down product's. Off unless the value is
/// truthy, because Python's plan is slower on the served launch at every width
/// where the two plans differ at all — see [`Lut4Switch::tiling`].
const PAIRED_PLAN_ENV: &str = "MTPLX_QWEN4_PREFILL_PAIRED_PLAN";

/// `MTPLX_LUT4_SCHEDULE_SHARE`: let one block's tile launches reuse the route schedule the first of them
/// built. On by default; a falsy value restores the per-launch build, which is the arm the A/B measures.
///
/// The lane exists because `schedule()` is the largest counted consumer of a decode forward: seven graph
/// nodes per tile launch, and a block launches gate, up and down over the *same* indices, so 707 of the
/// 1,884 counted steps of a one-row AR decode rebuild identical arrays. `kernels::schedule` says plainly
/// that "no schedule *result* is ever cached" -- true of its seeds, which `reused()` builds once per
/// shape, and the reason this hand-off is separate from that.
const SCHEDULE_SHARE_ENV: &str = "MTPLX_LUT4_SCHEDULE_SHARE";

/// [`SCHEDULE_SHARE_ENV`], read once: consulted on every tile launch, so it must not add an environment
/// lookup on top of the plan switch's. Defaults on; only a truthy-spelled false value turns it off.
static SCHEDULE_SHARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

thread_local! {
    static SCHEDULE_SHARE_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A thread's choice of the schedule-sharing lane, in place of the `MTPLX_LUT4_SCHEDULE_SHARE` switch.
///
/// Only graph building reads it, so a guard has to cover the forward calls being priced. It exists because a
/// lane that can only be A/B'd by restarting the process cannot be A/B'd by a test at all, and the arm that
/// is *off* is the one whose count this lane is claimed to reduce.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct ScheduleShare {
    previous: Option<bool>,
}

impl ScheduleShare {
    /// Share a block's schedule (`true`) or rebuild it per launch (`false`) until the guard drops.
    pub fn force(on: bool) -> Self {
        let previous = SCHEDULE_SHARE_FORCED.with(std::cell::Cell::get);
        SCHEDULE_SHARE_FORCED.with(|cell| cell.set(Some(on)));
        Self { previous }
    }

    /// Whether the lane is on for this thread: the guard's choice, else the switch.
    #[must_use]
    pub fn enabled() -> bool {
        SCHEDULE_SHARE_FORCED
            .with(std::cell::Cell::get)
            .unwrap_or_else(|| {
                *SCHEDULE_SHARE
                    .get_or_init(|| schedule_share_from(std::env::var(SCHEDULE_SHARE_ENV).ok()))
            })
    }
}

/// [`SCHEDULE_SHARE_ENV`]'s value read as the lane's rule: on unless the value is a false spelled plainly.
///
/// Deliberately the opposite truthiness of `env_yes` in this file. A typo in a lane that is already running
/// costs time and shows up in a bench, while a typo that silently turned a default-on lane off would be read
/// as the lane having been inert -- which is the exact misreading this whole investigation started from.
fn schedule_share_from(raw: Option<String>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_lowercase()).as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

impl Drop for ScheduleShare {
    fn drop(&mut self) {
        SCHEDULE_SHARE_FORCED.with(|cell| cell.set(self.previous));
    }
}

fn schedule_share_enabled() -> bool {
    ScheduleShare::enabled()
}

/// `MTPLX_QWEN4_TILE_PLAN_TRACE`: print every tile launch's row count and chosen plan.
///
/// Added because the two measurements of the switch above disagreed by an order of magnitude and nothing short
/// of the engine's own per-layer record could say which one was asking the wrong question. It turned out both
/// were: the served prefill issues 40 paired launches at rows=19,368, and the bench was compiling a different
/// template specialization than those launches use. See [`Lut4Switch::tiling`] for the resolution.
const TILE_TRACE_ENV: &str = "MTPLX_QWEN4_TILE_PLAN_TRACE";

/// Read once, because the trace is consulted on every tile launch and must not add a second
/// environment lookup per launch on top of the plan switch's.
static TILE_TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Whether a value arms a switch: `1`, `true`, `yes`, `on`, in any case, and nothing else — so a typo
/// leaves the feature off rather than guessing. Shared so two switches cannot drift apart on a spelling.
fn env_yes(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Read with the same truthiness the other engine switches use.
fn paired_plan_enabled() -> bool {
    paired_plan_from(std::env::var(PAIRED_PLAN_ENV).ok().as_deref())
}

/// [`paired_plan_enabled`]'s reading of one value, split out so the spellings are
/// testable without mutating this process's environment.
fn paired_plan_from(raw: Option<&str>) -> bool {
    env_yes(raw)
}

fn tile_trace_enabled() -> bool {
    *TILE_TRACE.get_or_init(|| {
        std::env::var(TILE_TRACE_ENV)
            .ok()
            .is_some_and(|value| env_yes(Some(value.as_str())))
    })
}

/// Tile launches one thread has enqueued, and which plan each took.
///
/// Thread-local and take-on-read rather than a global atomic: the question this answers is "how many
/// launches does *one forward* issue", the process serves many threads at once, and a snapshot-delta on
/// a global counter can be polluted by any other request in flight.
///
/// It counts tile launches enqueued by this thread — the port's own call-site arithmetic, not the GPU's
/// dispatch queue. `mlx-rs` exposes no step counter, so this is what makes a claim like "the port issues N
/// launches per `MoE` layer" checkable rather than rhetorical.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TileCalls {
    /// Tile launches enqueued since the last take.
    pub total: u64,
    /// Of those, the ones that took Python's paired plan.
    pub paired_plan: u64,
    /// Of those, the ones that took the down product's plan (the shipped default).
    pub down_plan: u64,
    /// Widest row count seen, which is how a served prefill's real width gets caught: the prediction
    /// was one forward of prompt-token rows, and only the engine knows whether that held.
    pub widest_rows: i32,
}

impl TileCalls {
    /// A tally with nothing in it. Needed because a `thread_local!` initializer runs in a const context,
    /// where the derived `Default` is not callable.
    const fn zero() -> Self {
        Self {
            total: 0,
            paired_plan: 0,
            down_plan: 0,
            widest_rows: 0,
        }
    }
}

thread_local! {
    static TILE_CALLS: std::cell::RefCell<TileCalls> = const { std::cell::RefCell::new(TileCalls::zero()) };
}

/// Record one tile launch on this thread, and print it when the trace is armed.
///
/// The printed geometry identifies the module: a gate/up pair is 1024 output dims over the hidden width,
/// `down_proj` is 2048 over 512. A line that only says "a tile launched" cannot distinguish a down
/// projection that was never asked for from one that went somewhere else, and that is the question this
/// trace exists to answer on a served request.
fn note_tile_call(rows: i32, plan: &kernels::Plan, module: &Lut4Switch, took_paired_plan: bool) {
    if tile_trace_enabled() {
        eprintln!(
            "lut4 tile: rows={rows} paired_module={} out={} in={} took_paired_plan={took_paired_plan} \
             plan=tm={} tn={} rg={} tx={} db={}",
            module.paired,
            module.output_dims(),
            module.input_dims(),
            plan.tm,
            plan.tn,
            plan.rg,
            plan.tx,
            plan.db
        );
    }
    TILE_CALLS.with(|calls| {
        let mut calls = calls.borrow_mut();
        calls.total += 1;
        if took_paired_plan {
            calls.paired_plan += 1;
        } else {
            calls.down_plan += 1;
        }
        calls.widest_rows = calls.widest_rows.max(rows);
    });
}

/// This thread's tile-launch tally, reset by the read.
#[must_use]
pub fn take_tile_calls() -> TileCalls {
    TILE_CALLS.with(|calls| std::mem::take(&mut *calls.borrow_mut()))
}

/// The route ordering an unsorted `lut4_lm` call derives from its router indices.
///
/// A block's projections are called with the *same* indices, and each unsorted call was flattening and
/// argsorting them for itself -- two argsorts, a flatten and a gather, twice per block per token. At
/// the ~7.7 us per step this pack measures under decode, that duplication is on the order of a
/// millisecond a token. The ordering depends on `indices` alone, so the first call returns one of these
/// and the next takes it as input. It is a hand-off, not a cache: no key to collide with and no window
/// in which the second call could disagree with the first, because they read the same arrays.
///
/// `row_map` is deliberately absent. The block's two calls take different branches of the unsorted
/// path -- gate/up's rows are tokens, down's rows are already one per pair -- so that array is derived
/// per call from the shared `order`, which is what keeps the sharing exact.
#[derive(Clone)]
pub struct RoutePlan {
    /// Pairs in expert order.
    order: Array,
    /// The inverse permutation, used for the unsort after the launch.
    inv_order: Array,
    /// Expert ids in `order`, in the `uint32` the kernels index with.
    sorted_idx: Array,
    /// Tile schedules built for these routes, one per distinct tile-row count, in `[(bm, tile_start,
    /// row_start)]`. Shared by every clone of this plan: a block hands one plan to gate, up and down, and
    /// whichever launch first needs a given `bm` pays for it.
    schedules: std::rc::Rc<std::cell::RefCell<Vec<(i32, Array, Array)>>>,
}

impl RoutePlan {
    /// Derive the ordering of `indices`, exactly as an unsorted call would have.
    ///
    /// Every node is counted. The census totals only the sites it is told about, so an uncounted op here made
    /// the sharing this type performs invisible to the instrument used to judge it: two censuses of the same
    /// arm read 1,884 steps with and without the lane, which was not evidence the lane did nothing, only
    /// evidence the census could not see it.
    fn build(indices: &Array) -> Result<Self> {
        crate::launches::note("lut4.route_plan.flatten");
        let flat = indices.flatten(None, None)?;
        crate::launches::note("lut4.route_plan.argsort");
        let order = argsort_axis(&flat, 0)?;
        crate::launches::note("lut4.route_plan.take");
        let sorted_idx = as_u32(&take_axis(&flat, &order, 0)?)?;
        crate::launches::note("lut4.route_plan.argsort_inv");
        // `inverse_permutation`: a permutation's inverse, which its argsort also is.
        let inv_order = argsort_axis(&order, 0)?;
        Ok(Self {
            order,
            inv_order,
            sorted_idx,
            schedules: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
        })
    }

    /// The ordering of a prompt chunk's routes `indices`, its inverse from one scatter in place of a second sort:
    /// a permutation has one inverse, so both give the same array.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects an operation.
    pub fn of_chunk(indices: &Array) -> Result<Self> {
        let flat = crate::stock_step!("flatten", indices.flatten(None, None)?)?;
        let order = crate::stock_step!("argsort", argsort_axis(&flat, 0)?)?;
        let sorted_idx = as_u32(&crate::stock_step!(
            "take_axis",
            take_axis(&flat, &order, 0)?
        )?)?;
        let places = Array::arange::<i32, u32>(None, order.shape()[0], None)?;
        let inv_order =
            crate::stock_step!("scatter", put_along_axis(&places, &order, &places, 0)?)?;
        Ok(Self {
            order,
            inv_order,
            sorted_idx,
            schedules: std::rc::Rc::new(std::cell::RefCell::new(Vec::new())),
        })
    }

    /// The token row each of the sorted pairs reads, `per_token` pairs a token.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects an operation.
    pub fn token_rows(&self, per_token: i32) -> Result<Array> {
        let per_token = Array::from_int(per_token).as_dtype(self.order.dtype())?;
        Ok(self
            .order
            .floor_divide(&per_token)?
            .as_dtype(Dtype::Uint32)?)
    }

    /// Where each pair of the routes stands in expert order.
    #[must_use]
    pub fn inv_order(&self) -> &Array {
        &self.inv_order
    }

    /// The schedule these routes produce for a tile-row count of `bm`, if a launch has already built one.
    ///
    /// Keyed by `bm` alone, because the plan is the rest of the key: the arrays are built over this plan's
    /// `sorted_idx` and a clone shares the list, so an entry here can only have come from these routes.
    pub(crate) fn schedule_for(&self, bm: i32) -> Option<(Array, Array)> {
        if !schedule_share_enabled() {
            return None;
        }
        self.schedules
            .borrow()
            .iter()
            .find(|(rows, _, _)| *rows == bm)
            .map(|(_, tile_start, row_start)| (tile_start.clone(), row_start.clone()))
    }

    /// Record a schedule so the block's other launches over these routes skip building it.
    pub(crate) fn remember_schedule(&self, bm: i32, schedule: &(Array, Array)) {
        if !schedule_share_enabled() {
            return;
        }
        let mut held = self.schedules.borrow_mut();
        if !held.iter().any(|(rows, _, _)| *rows == bm) {
            held.push((bm, schedule.0.clone(), schedule.1.clone()));
        }
    }

    /// The pairs, in expert order, that a tile launch reads.
    #[must_use]
    pub fn sorted_idx(&self) -> &Array {
        &self.sorted_idx
    }

    /// The permutation itself, from which a caller derives its row map.
    #[must_use]
    pub fn order(&self) -> &Array {
        &self.order
    }

    /// How many pairs the plan orders.
    #[must_use]
    pub fn pairs(&self) -> usize {
        usize::try_from(self.sorted_idx.shape()[0]).unwrap_or(0)
    }
}

impl Lut4Switch {
    /// The float32 reference of this projection over routed pairs
    /// (`_lut4_indexed_mm_ref`): row `p` of the result is input row
    /// `row_map[p]` (`p` without a map), rotated as the projection's block
    /// and signs say, times expert `indices[p]`'s dequantized weights, in
    /// float32 and then rounded to `x`'s dtype. `x` is `[rows, in]`;
    /// `indices` and `row_map` are 1-D integer arrays of one entry per pair.
    ///
    /// # Errors
    ///
    /// Fails when `x` is not `[rows, in]` for this projection's `in`; when
    /// `indices` or `row_map` is not a 1-D integer array, or they differ in
    /// length; when an index names no expert or a map entry no row; or when
    /// MLX rejects an operation.
    pub fn reference(&self, x: &Array, indices: &Array, row_map: Option<&Array>) -> Result<Array> {
        self.reference_as(x, indices, row_map, false)
    }

    fn reference_as(
        &self,
        x: &Array,
        indices: &Array,
        row_map: Option<&Array>,
        pre_rotated: bool,
    ) -> Result<Array> {
        let bad = |what: String| Err(Error::Format(format!("lut4_lm reference: {what}")));
        let inputs = self.input_dims();
        if x.ndim() != 2 || x.shape()[1] != inputs {
            return bad(format!("x is {:?}, not [rows, {inputs}]", x.shape()));
        }
        let rows = x.shape()[0];
        let experts = self.experts();
        let eids = host_ints("indices", indices)?;
        let rmap = match row_map {
            Some(map) => host_ints("row_map entries", map)?,
            None => (0..length("pairs", eids.len())?).collect(),
        };
        // Python returns before it reads the map when there are no pairs.
        if eids.is_empty() {
            return Ok(zeros_dtype(&[0, self.output_cols()], x.dtype())?);
        }
        if rmap.len() != eids.len() {
            return bad(format!(
                "{} row_map entries for {} indices",
                rmap.len(),
                eids.len()
            ));
        }
        if let Some(e) = eids.iter().find(|&&e| e < 0 || e >= experts) {
            return bad(format!("expert {e} of {experts}"));
        }
        if let Some(r) = rmap.iter().find(|&&r| r < 0 || r >= rows) {
            return bad(format!("row {r} of {rows}"));
        }
        // `pre_rotated` arrives from a paired gate+up launch that already folded
        // this projection's block-32 rotation into its epilogue, so rotating
        // again would apply the transform twice. The rows are in the activation
        // dtype, which is what the kernel wrote, and the reference works in
        // float32 either way.
        let x_rot = if self.hadamard_block == 32 && !pre_rotated {
            fwht32(x, self.signs.as_ref())?
        } else {
            x.as_dtype(Dtype::Float32)?
        };
        // Python's `by_expert`: each expert's pairs in pair order, experts
        // taken in ascending order.
        let mut by_expert: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (p, &e) in eids.iter().enumerate() {
            by_expert.entry(e).or_default().push(p);
        }
        let uniq: Vec<i32> = by_expert.keys().copied().collect();
        let mut parts = Vec::with_capacity(uniq.len());
        let mut order = Vec::with_capacity(eids.len());
        for chunk in uniq.chunks(EXPERT_CHUNK) {
            let picked = Array::from_slice(chunk, &[length("experts", chunk.len())?]);
            let w_sub = dequantize(
                &self.weight.take_axis(&picked, 0)?,
                &self.scales.take_axis(&picked, 0)?,
                self.group_size,
            )?;
            for (li, e) in chunk.iter().enumerate() {
                let pairs = &by_expert[e];
                let toks: Vec<i32> = pairs.iter().map(|&p| rmap[p]).collect();
                let toks = Array::from_slice(&toks, &[length("pairs", toks.len())?]);
                let w = w_sub.index(length("experts", li)?);
                parts.push(
                    x_rot
                        .take_axis(&toks, 0)?
                        .matmul(w.transpose()?)?
                        .as_dtype(x.dtype())?,
                );
                order.extend_from_slice(pairs);
            }
        }
        // Back to pair order: pair `p` sits at `position[p]` of the
        // expert-grouped rows.
        let mut position = vec![0; order.len()];
        for (i, &p) in order.iter().enumerate() {
            position[p] = length("pairs", i)?;
        }
        let position = Array::from_slice(&position, &[length("pairs", order.len())?]);
        let product = concatenate(&parts, 0)?.take_axis(&position, 0)?;
        if !self.paired {
            return Ok(product);
        }
        // A paired buffer holds gate rows then up rows, and the tile kernel writes
        // their product from its epilogue. This path has no epilogue, so it must take
        // that product itself: returning the raw concatenation would be both twice as
        // wide and arithmetically wrong. Python does the same split and product in
        // `_FusedGateUpSwitchGLU.__call__`'s reference branch (`mx.split(gu_2d, 2,
        // axis=-1)`, then `nn.silu(g_t) * u_t`).
        let half = self.up_offset();
        crate::swiglu(&product.index((.., 0..half)), &product.index((.., half..)))
            .map_err(|e| Error::Format(format!("lut4_lm paired reference: {e:?}")))
    }

    /// The projection of `x` by the experts `indices`, as Python's
    /// `Lut4SwitchLinear.__call__(x, indices, sorted_indices=sorted)`.
    ///
    /// * `sorted`: `x` is `[rows, ..., in]`, its rows already copied in expert
    ///   order, and `indices` the `[rows]` experts, sorted; the result is
    ///   `x`'s shape with `out` for `in` (`switch_down`).
    /// * Unsorted: the pairs `indices` (`[..., k]`) are sorted by expert
    ///   (`argsort`), read through a row map in place, and put back in pair
    ///   order, `indices.shape + [1, out]`. With one row of `x` per pair (the
    ///   down projection's input) pair `p` reads row `p`; otherwise (gate and
    ///   up) the rows are tokens, and pair `p` reads row `p / k`
    ///   (`sort_rows`).
    ///
    /// On a GPU with tensor units, when `in` and `out` are multiples of 64 and
    /// `x` is bf16 or f16, the rows run on Python's kernels
    /// ([`kernels::fwht32`], then the tile kernel tiled by
    /// [`kernels::plan`]), Python's `down`. Off the GPU, or when the shapes
    /// or dtype do not fit, they run on [`Lut4Switch::reference`], as
    /// Python's do. So do calls with no pairs,
    /// which Python's kernel path refuses ("failed to dispatch") and its
    /// reference returns as no rows. Python's first-use canary
    /// (`_checked_lut4`) is not run here.
    ///
    /// Router indices must name the projection's experts, as every MLX
    /// gather (and `gather_qmm`) requires: the kernels read where they point.
    ///
    /// # Errors
    ///
    /// Fails when the public fields no longer agree as
    /// [`Lut4Switch::new`] made them ([`Lut4Switch::holds_its_shapes`]); on a
    /// GPU without tensor units (M1 to M4), whose kernel (`_SIMD_SOURCE`) is
    /// not ported; when unsorted token rows are not one for every `k` routes
    /// of `[.., k]` indices; when sorted `indices` are not 1-D;
    /// when the shapes do not fit the projection; or when MLX rejects an
    /// operation or a launch.
    pub fn forward(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        self.forward_as(x, indices, sorted, false, None)
            .map(|(y, _, _)| y)
    }

    /// [`Lut4Switch::forward_as`], also returning the route ordering this call derived -- `None` when
    /// the call took a path that derives none (sorted indices, the float32 reference, a CPU step).
    ///
    /// A `SparseMoe` block calls gate/up and then down with the same router indices; this is how the
    /// first call passes what it computed to the second.
    ///
    /// # Errors
    ///
    /// As [`Lut4Switch::forward_as`].
    pub fn forward_planned(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
        pre_rotated: bool,
    ) -> Result<(Array, bool, Option<RoutePlan>)> {
        self.forward_as(x, indices, sorted, pre_rotated, None)
    }

    /// As [`Lut4Switch::forward_planned`], reusing the plan a previous call handed back.
    ///
    /// Handing a plan in is only correct when `indices` is the array it was built from, which is the
    /// caller's guarantee; the row-count check inside still reads `indices`, so a mismatched pair fails
    /// there rather than launching over the wrong rows.
    ///
    /// # Errors
    ///
    /// As [`Lut4Switch::forward_as`].
    pub fn forward_with_plan(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
        pre_rotated: bool,
        plan: Option<&RoutePlan>,
    ) -> Result<(Array, bool, Option<RoutePlan>)> {
        self.forward_as(x, indices, sorted, pre_rotated, plan)
    }

    /// `forward`, plus whether the result carries this module's folded
    /// `OUT_H32` rotation, which is true only when the tile kernel actually ran.
    ///
    /// The flag exists because the fold is a property of the launch, not of the
    /// module: when the shapes or the device push a call onto the float32
    /// reference there is no epilogue to fold into, and the next projection must
    /// still rotate its own input. Reporting it keeps that decision with the call
    /// that made it.
    ///
    /// # Errors
    ///
    /// As [`Lut4Switch::forward`].
    pub fn forward_folded(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
    ) -> Result<(Array, bool)> {
        let (y, folded, _) = self.forward_as(x, indices, sorted, false, None)?;
        Ok((y, folded))
    }

    /// `forward` for rows whose block-32 rotation a paired gate+up launch already
    /// applied in its epilogue, so this projection must not apply its own.
    ///
    /// Only valid immediately after such a launch: pair it with
    /// [`Lut4Switch::rotates_down_input`], which is what tells the caller the
    /// fold happened.
    ///
    /// # Errors
    ///
    /// As [`Lut4Switch::forward`].
    pub fn forward_pre_rotated(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        self.forward_as(x, indices, sorted, true, None)
            .map(|(y, _, _)| y)
    }

    /// [`Lut4Switch::forward_pre_rotated`] reusing a block's route plan.
    ///
    /// # Errors
    ///
    /// As [`Lut4Switch::forward_as`].
    pub fn forward_pre_rotated_with_plan(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
        plan: Option<&RoutePlan>,
    ) -> Result<(Array, bool, Option<RoutePlan>)> {
        self.forward_as(x, indices, sorted, true, plan)
    }

    /// Whether calls of `dtype` rows run the tile kernel here: aligned sizes, a 16-bit type, a GPU with tensor
    /// units.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot name the default device.
    pub fn tiles(&self, dtype: Dtype) -> Result<bool> {
        Ok(self.holds_its_shapes()
            && self.output_dims() % kernels::BN == 0
            && self.input_dims() % kernels::BK == 0
            && matches!(dtype, Dtype::Bfloat16 | Dtype::Float16)
            && crate::tensor_units()
            && on_gpu()?)
    }

    /// The projection of a prompt chunk's pairs in expert order, `[pairs, 1, out]`, and whether it carries the
    /// folded rotation: with `row_map`, pair `i` reads row `row_map[i]` of `x` in place; without, row `i`. Only
    /// where [`Lut4Switch::tiles`] holds.
    ///
    /// # Errors
    ///
    /// Fails when the shapes do not fit the projection, or when MLX rejects a launch.
    pub fn forward_sorted(
        &self,
        x: &Array,
        row_map: Option<&Array>,
        plan: &RoutePlan,
        pre_rotated: bool,
    ) -> Result<(Array, bool)> {
        let rows = x.reshape(&[-1, 1, self.input_dims()])?;
        let y = self.project(&rows, plan.sorted_idx(), row_map, pre_rotated, Some(plan))?;
        Ok((y, self.out_h32))
    }

    fn forward_as(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
        pre_rotated: bool,
        plan: Option<&RoutePlan>,
    ) -> Result<(Array, bool, Option<RoutePlan>)> {
        if !self.holds_its_shapes() {
            return Err(Error::Format(
                "lut4_lm: the projection's fields no longer agree".into(),
            ));
        }
        let inputs = self.input_dims();
        let aligned = self.output_dims() % kernels::BN == 0
            && inputs % kernels::BK == 0
            && matches!(x.dtype(), Dtype::Bfloat16 | Dtype::Float16);
        if indices.size() == 0 || !aligned || !on_gpu()? {
            let y = self.forward_reference(x, indices, sorted, pre_rotated)?;
            // No plan is handed back: this path derives none, so a block that falls back here must not
            // pass on something the next call would ignore.
            return Ok((y, false, None));
        }
        if !crate::tensor_units() {
            return Err(Error::Format(
                "lut4_lm experts on a GPU without tensor units: Python's simdgroup kernel \
                 (_SIMD_SOURCE) is not ported"
                    .into(),
            ));
        }
        if sorted {
            if indices.ndim() != 1 {
                return Err(Error::Format(format!(
                    "lut4_lm sorted experts {:?}, not [rows]",
                    indices.shape()
                )));
            }
            let rows = indices.shape()[0];
            // No route plan reaches the sorted call: its caller already sorted, so there is nothing for the
            // launch to share with a sibling and no schedule to hand on.
            let y = self.project(
                &x.reshape(&[rows, 1, inputs])?,
                &as_u32(indices)?,
                None,
                pre_rotated,
                None,
            )?;
            return Ok((
                y.reshape(&with_last(x.shape(), self.output_cols()))?,
                self.out_h32,
                None,
            ));
        }
        // Reuse the block's plan or build the one this call would have made, then hand it on.
        // Cloning a plan is refcount bumps: `Array` is a shared handle, not a buffer. The three
        // bindings below keep the call's own wording intact -- the arrays are the same values
        // whether this call derived them or its block handed them over.
        let plan = match plan {
            Some(plan) => plan.clone(),
            None => RoutePlan::build(indices)?,
        };
        let order = plan.order.clone();
        let inv_order = plan.inv_order.clone();
        let sorted_idx = plan.sorted_idx.clone();
        let pairs = plan.pairs();
        let x_rows = x.size().checked_div(dims(inputs)).unwrap_or(0);
        let (tokens, row_map) = if x_rows == pairs {
            (x.reshape(&[-1, 1, inputs])?, order.as_dtype(Dtype::Uint32)?)
        } else {
            let top_k = indices.shape().last().copied().unwrap_or(1);
            // `sort_rows` reads row `p / k` for pair `p`: there must be
            // a row for every `k` pairs, or the kernel would read past `x`.
            if x_rows.checked_mul(dims(top_k)) != Some(pairs) {
                return Err(Error::Format(format!(
                    "lut4_lm: {x_rows} rows of x for {:?} routes",
                    indices.shape()
                )));
            }
            let per_token = Array::from_int(top_k).as_dtype(order.dtype())?;
            (
                x.reshape(&[-1, 1, inputs])?,
                order.floor_divide(&per_token)?.as_dtype(Dtype::Uint32)?,
            )
        };
        let y = self.project(
            &tokens,
            &sorted_idx,
            Some(&row_map),
            pre_rotated,
            Some(&plan),
        )?;
        let mut shape = indices.shape().to_vec();
        shape.extend([1, self.output_cols()]);
        Ok((
            take_axis(&y, &inv_order, 0)?.reshape(&shape)?,
            self.out_h32,
            Some(plan),
        ))
    }

    /// Whether the fields, which are public, still agree as
    /// [`Lut4Switch::new`] made them: `uint32` codes `[E, out, in / 8]`, f16
    /// or bf16 scales `[E, out, in / group]` with a group of 32 or 64, and a
    /// block of 0 without signs or of 32 with `int8` signs `[in]` or none.
    /// The kernels read where these shapes say.
    #[must_use]
    pub fn holds_its_shapes(&self) -> bool {
        let (codes, scales) = (self.weight.shape(), self.scales.shape());
        if self.weight.dtype() != Dtype::Uint32 || codes.len() != 3 {
            return false;
        }
        let Some(inputs) = codes[2].checked_mul(8) else {
            return false;
        };
        let group = self.group_size;
        Self::GROUP_SIZES.contains(&group)
            && inputs % group == 0
            && matches!(self.scales.dtype(), Dtype::Float16 | Dtype::Bfloat16)
            && scales == [codes[0], codes[1], inputs / group]
            && match (self.hadamard_block, &self.signs) {
                (0, None) => true,
                (32, signs) => {
                    inputs % 32 == 0
                        && signs
                            .as_ref()
                            .is_none_or(|s| s.dtype() == Dtype::Int8 && s.shape() == [inputs])
                }
                _ => false,
            }
    }

    /// Python's `down` for a `lut4_lm` projection: `rows` (`[n, 1, in]`)
    /// rotated by the FWHT32 kernel when the block is 32, then the tile
    /// kernel over the sorted pairs.
    /// The tiling this module's next launch takes: Python's `plan` called with
    /// **the module's own pairing**, at the pack's 4 bits.
    ///
    /// This used to be a constant `false` inside [`Self::project`], which had two
    /// consequences. Any call at 48 or more rows per expert asked for the down
    /// product's plan instead of the paired gate+up plan Python records
    /// (`Plan(2, 2, 3, db, 0)` on one die against `(2, 4, 4, db, 32)`), and
    /// [`kernels::plan_env_name`] never returned the gate+up name, so
    /// `MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP` could not be read at all.
    ///
    /// Below 48 rows per expert the two pairings answer identically, so decode and
    /// a narrow draft keep the tiling they had before — which is why reading this
    /// as a numerics change is wrong and reading it as a prefill one is right.
    ///
    /// Nothing here consults the environment: [`Self::tiling`] is what a launch
    /// actually asks for, and it can decline the pairing on measurement.
    #[must_use]
    pub fn plan_for(&self, rows: i32, gpu_cores: Option<u32>) -> kernels::Plan {
        // The fold lives in the paired epilogue, so it constrains only a launch that is both paired and
        // rotated. Everything else may stage 32 weight rows; see `kernels::plan_at`.
        kernels::plan_at(
            rows,
            self.experts(),
            self.paired,
            4,
            gpu_cores,
            self.paired && self.out_h32,
        )
    }

    /// The tiling a launch of this module takes: Python's paired plan only when
    /// `MTPLX_QWEN4_PREFILL_PAIRED_PLAN` asks for it.
    ///
    /// **Default off, which is a deliberate divergence from Python.** The served
    /// evidence is strong and reproduces: one binary, interleaved server restarts in
    /// off/armed/off/armed order, six requests each, reading `timings.prompt_ms` for a
    /// 2,422-token prefill — +64.5 and +50.2 ms in the first session and +9.1% to +11.8%
    /// in a second on an idle machine, with within-process spreads of 1.5–2.2 ms and the
    /// same output digest every time. `rust/tools/parity/results/served-plan-iab-*`.
    ///
    /// What an earlier revision of this comment asserted is now known to be wrong in two
    /// ways, and both corrections came from instruments built to test them:
    ///
    /// - *the served prefill is not 19,376 routed rows.* Traced on the engine itself
    ///   (`MTPLX_QWEN4_TILE_PLAN_TRACE`), a 2,422-token request issues 40 paired tile
    ///   launches at **rows=19,368** — 2,421 routed tokens. The width never changes sign
    ///   either way, so this corrected a claim rather than the conclusion.
    /// - *routing skew does not explain the microbench's opposite sign.* Ten concentration
    ///   profiles from exactly-even to 2,401 rows on one expert, including one where only 8
    ///   experts are ever touched, all leave the paired plan faster or inside noise
    ///   (`rust/tools/parity/skew_plan_ab.sh`). The hypothesis was wrong. (The peak row count
    ///   here is the corrected one: PR #58's table quoted 2,283, measured through a weighted
    ///   sampler that underflowed and drew hot experts last. The conclusion survives the fix.)
    ///
    /// The reconciliation, and the withdrawal of an earlier conclusion here. The isolated loop could not see
    /// the effect because it was not timing the same launch: `tile_template_args` binds
    /// `flag("MAPPED", row_map.is_some())`, the bench's default call passes a row map (`MAPPED=true`) while the
    /// engine gathers sorted rows and passes none (`MAPPED=false`). Same source, plan, rows, weights and bias
    /// placeholder — **different compiled specialization.** Matched one binary, five alternating passes,
    /// 40 rounds at rows=19,368: the mapped pair reads −9.5% for Python's plan, the unmapped pair reads
    /// +66.8%, and 4.006 − 2.402 = **+1.604 ms per launch × 40 layers = +64.2 ms** against served measurements
    /// of +45.8…+64.5 ms. So the earlier statement here that *"nothing measured in isolation reproduces the
    /// served penalty"* was false, and so was the advice to *"treat the tile microbench as a plan-shape probe,
    /// not a timing authority"* — it becomes a timing authority once it asks the kernel the question the engine
    /// asks. The allocation hypothesis that replaced it was also falsified: `MTPLX_LUT4_HOLD_OUTPUTS=1` moved
    /// the armed arm *better*, not worse.
    ///
    /// `MTPLX_LUT4_SERVED_SHAPE=1` exists for that reason and is what the nightly chain now sets, and the 02:00
    /// run of 2026-12-21 reproduces the sign independently at all three decidable widths and all three routing
    /// profiles — +1.46…+1.51 ms at 19,368 rows, +5.46…+5.82 at 64,168, +7.26…+8.36 at 96,000, every delta
    /// clearing its own spread. The default stays declined on a mechanism that is now explained rather than
    /// correlated. The open question is no longer *whether* but *which dimension* of Python's `tx=0` paired plan
    /// costs the extra time on a contiguous per-route layout.
    #[must_use]
    pub fn tiling(&self, rows: i32) -> kernels::Plan {
        self.tiling_with(rows, None, paired_plan_enabled())
    }

    /// Whether a launch of this module asks the tile kernel for Python's paired plan.
    ///
    /// Public because the tally in [`note_tile_call`] records the *request*, and a test
    /// has to compare against the same notion: judging it by whether the resulting plans
    /// differ is wrong at widths where the two plans coincide, which is most of them.
    #[must_use]
    pub fn takes_paired_plan(&self) -> bool {
        self.paired && paired_plan_enabled()
    }

    /// [`Self::tiling`] with the switch passed in, so the wiring is testable
    /// without mutating this process's environment.
    #[must_use]
    pub fn tiling_with(
        &self,
        rows: i32,
        gpu_cores: Option<u32>,
        paired_plan: bool,
    ) -> kernels::Plan {
        // The fold lives in the paired epilogue, and the kernel binds `PAIR` to `switch.paired` -- the
        // MODULE's pairing, not the launch's. Deriving `folded` from `self.paired && paired_plan` was the
        // bug: `paired_plan_enabled()` defaults OFF, so a paired module carrying `out_h32` reported
        // "unfolded", took the narrow width, and was then compiled as `PAIR && OUT_H32` and refused by
        // `kernels::tiles`. That is the HTTP 500 the 2026-12-25 01:00 nightly hit on its `paired_h32` arm:
        // "a paired folded launch needs BN / 2 >= 32, got BN 32". Whatever decides the fold must read the
        // same pairing the guard does. `paired` below stays launch-based, because that is what selects the
        // table branch and the kernel's PAIR is a separate question from which plan shape to use.
        kernels::plan_at(
            rows,
            self.experts(),
            self.paired && paired_plan,
            4,
            gpu_cores,
            self.paired && self.out_h32,
        )
    }

    fn project(
        &self,
        rows: &Array,
        indices: &Array,
        row_map: Option<&Array>,
        pre_rotated: bool,
        route: Option<&RoutePlan>,
    ) -> Result<Array> {
        let rotated = if pre_rotated {
            rows.clone()
        } else {
            match (self.hadamard_block, &self.signs) {
                (32, signs) => kernels::fwht32(rows, signs.as_ref())?,
                (0, None) => rows.clone(),
                (block, signs) => {
                    return Err(Error::Format(format!(
                        "lut4_lm hadamard_block {block} with signs: {}",
                        signs.is_some()
                    )));
                }
            }
        };
        let rows = indices.shape()[0];
        // One read of the switch, shared by the plan choice and the tally, so the record cannot disagree
        // with the launch it describes if the environment were ever to change between them.
        let requested = self.takes_paired_plan();
        let plan = self.tiling_with(rows, None, requested);
        note_tile_call(rows, &plan, self, requested);
        kernels::tiles(&rotated, row_map, self, indices, plan, route)
    }

    /// `Lut4SwitchLinear.__call__` off its kernel path: the float32
    /// reference over the pairs, with token rows mapped by repetition
    /// (`mx.repeat(arange(rows), k)`) when there are fewer rows than pairs.
    fn forward_reference(
        &self,
        x: &Array,
        indices: &Array,
        sorted: bool,
        pre_rotated: bool,
    ) -> Result<Array> {
        let inputs = self.input_dims();
        let x_flat = x.reshape(&[-1, inputs])?;
        let flat = indices.flatten(None, None)?;
        if sorted {
            let y = self.reference_as(&x_flat, &flat, None, pre_rotated)?;
            return Ok(y.reshape(&with_last(x.shape(), self.output_cols()))?);
        }
        let rows = x_flat.shape()[0];
        let pairs = flat.shape()[0];
        let row_map = if rows == pairs {
            None
        } else if rows == 0 {
            return Err(Error::Format(format!(
                "lut4_lm: {pairs} pairs over no rows"
            )));
        } else {
            let k = pairs / rows;
            let map: Vec<u32> = (0..rows)
                .flat_map(|r| std::iter::repeat_n(r, dims(k)))
                .map(|r| u32::try_from(r).unwrap_or(0))
                .collect();
            Some(Array::from_slice(&map, &[rows * k]))
        };
        let y = self.reference_as(&x_flat, &flat, row_map.as_ref(), pre_rotated)?;
        let mut shape = indices.shape().to_vec();
        shape.extend([1, self.output_cols()]);
        Ok(y.reshape(&shape)?)
    }
}

/// Whether work runs on the GPU here: this thread's stream is on it and MLX
/// can use Metal (Python's `_is_gpu_metal_context`).
fn on_gpu() -> Result<bool> {
    Ok(Stream::thread_local_or_default().device()? == Device::gpu()
        && mlx_rs::metal::is_available()?)
}

/// `values` as `uint32`, as Python's `indices.astype(mx.uint32)`.
fn as_u32(values: &Array) -> Result<Array> {
    Ok(if values.dtype() == Dtype::Uint32 {
        values.clone()
    } else {
        values.as_dtype(Dtype::Uint32)?
    })
}

/// `shape` with its last axis replaced by `last`.
fn with_last(shape: &[i32], last: i32) -> Vec<i32> {
    let mut out = shape.to_vec();
    if let Some(end) = out.last_mut() {
        *end = last;
    }
    out
}

/// A nonnegative `i32` as a count (negative ones count none).
fn dims(n: i32) -> usize {
    usize::try_from(n).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mlx_rs::random;
    use mlx_rs::{Array, Dtype};
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{MAGNITUDES, NORM, ScheduleShare, dequantize, fwht32, schedule_share_from};
    use crate::{Error, Lut4Switch, Result};

    /// The switch's rule, tested where it is written rather than restated in a test file.
    #[test]
    fn the_schedule_lane_reads_a_missing_value_as_on() {
        assert!(
            schedule_share_from(None),
            "an unset switch must leave the lane on"
        );
        assert!(
            schedule_share_from(Some(String::new())),
            "an empty export must not silently disarm the lane"
        );
        for off in ["0", "false", "no", "off", " OFF "] {
            assert!(
                !schedule_share_from(Some(off.into())),
                "{off:?} must read as off"
            );
        }
        for on in ["1", "true", "yes", "on", "0ff", ""] {
            assert!(
                schedule_share_from(Some(on.into())),
                "{on:?} must read as on, so a typo cannot disarm it quietly"
            );
        }
        // And the guard overrides it in both directions, restoring on drop.
        let before = ScheduleShare::enabled();
        let held = ScheduleShare::force(!before);
        assert_eq!(ScheduleShare::enabled(), !before);
        drop(held);
        assert_eq!(ScheduleShare::enabled(), before);
    }

    /// Python's `_LM4_MAG_EXACT`, as written there.
    const PYTHON_MAGNITUDES: [f64; 8] = [
        0.128_417_968_75,
        0.387_939_453_125,
        0.656_738_281_25,
        0.942_382_812_5,
        1.255_859_375,
        1.618_164_062_5,
        2.068_359_375,
        2.732_421_875,
    ];

    /// `n` deterministic values in `[-1, 1)` (a 32-bit LCG).
    fn wave(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                f32::from(u16::try_from(state >> 16).unwrap_or(0)) / 32_768.0 - 1.0
            })
            .collect()
    }

    /// `n` deterministic words of packed codes.
    fn words(n: usize, seed: u32) -> Vec<u32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                state ^ (state >> 13)
            })
            .collect()
    }

    pub(super) fn host_f32(x: &Array) -> Result<Vec<f32>> {
        let wide = x.as_dtype(Dtype::Float32)?;
        wide.eval()?;
        Ok(wide.as_slice::<f32>().to_vec())
    }

    fn ints(values: &[i32]) -> Array {
        Array::from_slice(values, &[i32::try_from(values.len()).unwrap_or(0)])
    }

    /// A projection of 4 experts, 8 rows and 64 inputs in groups of 32.
    const E: i32 = 4;
    const OUT: i32 = 8;
    const IN: i32 = 64;

    /// The small projection's tensors, rotated by `block` with `signs`.
    fn small(block: i32, signs: Option<&[f32]>) -> Result<Lut4Switch> {
        let codes = words(usize::try_from(E * OUT * IN / 8).unwrap_or(0), 7);
        let scales: Vec<f32> = wave(usize::try_from(E * OUT * IN / 32).unwrap_or(0), 11)
            .iter()
            .map(|v| 0.02 + 0.01 * v)
            .collect();
        Lut4Switch::new(
            "test",
            Array::from_slice(&codes, &[E, OUT, IN / 8]),
            Array::from_slice(&scales, &[E, OUT, IN / 32]).as_dtype(Dtype::Float16)?,
            signs
                .map(|s| Array::from_slice(s, &[IN]).as_dtype(Dtype::Int8))
                .transpose()?,
            Some(32),
            block,
        )
    }

    /// `f` with MLX's operations on the CPU, where a float32 matmul of many
    /// rows is float32 (the module documentation says why that matters).
    fn on_cpu<T>(f: impl FnOnce() -> T) -> T {
        mlx_rs::with_device(mlx_rs::Device::cpu(), f)
    }

    fn alternating() -> Vec<f32> {
        (0..IN)
            .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect()
    }

    /// `[rows, IN]` bf16 inputs.
    fn inputs(rows: i32, seed: u32) -> Result<Array> {
        let values = wave(usize::try_from(rows * IN).unwrap_or(0), seed);
        Ok(Array::from_slice(&values, &[rows, IN]).as_dtype(Dtype::Bfloat16)?)
    }

    /// The projection over the pairs in float64 on the host, from the
    /// format's definition: the weight of input `k` of row `o` of expert `e`
    /// is the code's magnitude, negated by bit 3, times its group's scale;
    /// the input is `H32(signs * x)` with `H[i][j] = (-1)^popcount(i & j) /
    /// sqrt(32)` when `rotate`. Each output comes with a bound on the
    /// magnitudes float32 rounds against: the sum over inputs of the weight's
    /// magnitude times the largest the rotated input can be (its block's
    /// magnitudes over `sqrt(32)`, or its own without rotation).
    fn exact(
        switch: &Lut4Switch,
        x: &Array,
        indices: &[i32],
        rows: &[i32],
        rotate: bool,
    ) -> Result<Vec<(f64, f64)>> {
        switch.weight.eval()?;
        let codes = switch.weight.as_slice::<u32>().to_vec();
        let scales = host_f32(&switch.scales)?;
        let signs = match &switch.signs {
            Some(s) => host_f32(s)?,
            None => vec![1.0; usize::try_from(IN).unwrap_or(0)],
        };
        let values = host_f32(x)?;
        let width = usize::try_from(IN).unwrap_or(0);
        let outputs = usize::try_from(OUT).unwrap_or(0);
        let group = usize::try_from(switch.group_size).unwrap_or(1);
        let mut result = Vec::new();
        for (&expert, &source) in indices.iter().zip(rows) {
            let expert = usize::try_from(expert).unwrap_or(0);
            let source = usize::try_from(source).unwrap_or(0);
            let signed: Vec<f64> = (0..width)
                .map(|col| f64::from(values[source * width + col]) * f64::from(signs[col]))
                .collect();
            let block_sum = |col: usize| {
                let start = col / 32 * 32;
                signed[start..start + 32]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
                    / 32.0_f64.sqrt()
            };
            let (rotated, reach): (Vec<f64>, Vec<f64>) = if rotate {
                (0..width)
                    .map(|col| {
                        let (start, within) = (col / 32 * 32, col % 32);
                        let value = (0..32)
                            .map(|other| {
                                let parity = (within & other).count_ones() % 2;
                                let sign = if parity == 0 { 1.0 } else { -1.0 };
                                sign * signed[start + other]
                            })
                            .sum::<f64>()
                            / 32.0_f64.sqrt();
                        (value, block_sum(col))
                    })
                    .unzip()
            } else {
                signed.iter().map(|v| (*v, v.abs())).unzip()
            };
            for output in 0..outputs {
                let row = expert * outputs + output;
                let (dot, bound) = (0..width)
                    .map(|col| {
                        let code = (codes[(row * width + col) / 8] >> (4 * (col % 8))) & 0xF;
                        let magnitude =
                            f64::from(MAGNITUDES[usize::try_from(code & 7).unwrap_or(0)]);
                        let level = if code & 8 == 0 { magnitude } else { -magnitude };
                        let weight = level * f64::from(scales[row * (width / group) + col / group]);
                        (weight * rotated[col], weight.abs() * reach[col])
                    })
                    .fold((0.0, 0.0), |(d, b), (t, m)| (d + t, b + m));
                result.push((dot, bound));
            }
        }
        Ok(result)
    }

    /// Half a bf16 step at `v`'s binade: the most rounding to bf16 moves it.
    fn half_bf16_step(v: f64) -> f64 {
        if v == 0.0 {
            0.0
        } else {
            (v.abs().log2().floor() - 8.0).exp2()
        }
    }

    /// Each output is its float64 value rounded once to bf16, after float32
    /// arithmetic that moves it by at most `2^-16` of its bound (two hundred
    /// float32 roundings of every term, far past the CPU's; a wrong code,
    /// sign, scale or rotation moves it by a share of the bound itself).
    /// Holds for the reference on the CPU ([`on_cpu`]), where its matmul is
    /// float32.
    fn near(got: &[f32], want: &[(f64, f64)]) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &(w, bound))) in got.iter().zip(want).enumerate() {
            let float32 = bound * (-16.0_f64).exp2();
            let tolerance = half_bf16_step(w.abs() + float32) + float32;
            assert!(
                (f64::from(g) - w).abs() <= tolerance,
                "output {i}: {g} against {w} (tolerance {tolerance:e})"
            );
        }
    }

    /// The table holds Python's float16 magnitudes, and the norm is
    /// `1 / sqrt(32)` rounded to float32.
    #[test]
    fn the_paired_plan_switch_needs_an_explicit_yes() {
        for on in [Some("1"), Some("true"), Some("YES"), Some(" on ")] {
            assert!(super::paired_plan_from(on), "{on:?} must arm it");
        }
        // Unset, empty, an unread value and every falsy spelling all leave the
        // faster measured default in place. A typo must not silently adopt the
        // tiling that measured 9.3% slower served.
        for off in [
            None,
            Some(""),
            Some("maybe"),
            Some("0"),
            Some("false"),
            Some("off"),
        ] {
            assert!(!super::paired_plan_from(off), "{off:?} must not arm it");
        }
    }

    #[test]
    fn the_constants_are_pythons() {
        for (m, p) in MAGNITUDES.iter().zip(PYTHON_MAGNITUDES) {
            assert_eq!(f64::from(*m).to_bits(), p.to_bits(), "{m} against {p}");
        }
        assert_eq!(NORM.to_bits(), 0x3E35_04F3);
        let exact = 32.0_f64.sqrt().recip();
        assert!((f64::from(NORM) - exact).abs() <= exact * f64::from(f32::EPSILON) / 2.0);
    }

    /// Input `k` reads nibble `k % 8` of word `k / 8`; codes 0 to 7 are the
    /// magnitudes and 8 to 15 their negations, each times its group's scale.
    #[test]
    fn codes_read_by_nibble_and_scale_by_group() -> Result<()> {
        let weight = Array::from_slice(&[0x7654_3210_u32, 0xFEDC_BA98, 0, 0], &[1, 1, 4]);
        let scales = Array::from_slice(&[0.5_f32, 2.0], &[1, 1, 2]).as_dtype(Dtype::Float16)?;
        let w = host_f32(&dequantize(&weight, &scales, 16)?)?;
        assert_eq!(w.len(), 32);
        for j in 0..8 {
            assert_eq!(w[j].to_bits(), (MAGNITUDES[j] * 0.5).to_bits(), "code {j}");
            let negated = -MAGNITUDES[j] * 0.5;
            assert_eq!(w[8 + j].to_bits(), negated.to_bits(), "code {}", 8 + j);
        }
        for (k, v) in w.iter().enumerate().skip(16) {
            assert_eq!(v.to_bits(), (MAGNITUDES[0] * 2.0).to_bits(), "input {k}");
        }
        Ok(())
    }

    /// Codes and scales whose shapes do not make the group are refused.
    #[test]
    fn dequantize_refuses_misfit_groups() -> Result<()> {
        let weight = Array::from_slice(&[0_u32; 8], &[1, 1, 8]);
        let scales = Array::from_slice(&[1.0_f32; 3], &[1, 1, 3]).as_dtype(Dtype::Float16)?;
        assert!(matches!(
            dequantize(&weight, &scales, 32),
            Err(Error::Format(_))
        ));
        assert!(matches!(
            dequantize(&weight, &scales, 0),
            Err(Error::Format(_))
        ));
        Ok(())
    }

    /// The transform of basis vector `j` is row `j` of Sylvester's
    /// Hadamard matrix times `1 / sqrt(32)`, exactly.
    #[test]
    fn fwht32_of_a_basis_vector_is_a_sylvester_row() -> Result<()> {
        let identity: Vec<f32> = (0..32 * 32)
            .map(|n| if n / 32 == n % 32 { 1.0 } else { 0.0 })
            .collect();
        let h = host_f32(&fwht32(&Array::from_slice(&identity, &[32, 32]), None)?)?;
        for (n, v) in h.iter().enumerate() {
            let (j, i) = (n / 32, n % 32);
            let want = if (i & j).count_ones() % 2 == 0 {
                NORM
            } else {
                -NORM
            };
            assert_eq!(v.to_bits(), want.to_bits(), "H[{j}][{i}] = {v}");
        }
        Ok(())
    }

    /// The transform is its own inverse, to float32 rounding.
    #[test]
    fn fwht32_twice_is_the_identity() -> Result<()> {
        let x = wave(3 * 64, 5);
        let back = host_f32(&fwht32(
            &fwht32(&Array::from_slice(&x, &[3, 64]), None)?,
            None,
        )?)?;
        for (a, b) in x.iter().zip(&back) {
            assert!((a - b).abs() <= 1e-6, "{a} came back as {b}");
        }
        Ok(())
    }

    /// Signs multiply the input before the transform.
    #[test]
    fn fwht32_signs_multiply_first() -> Result<()> {
        let x = wave(2 * 64, 9);
        let signs = alternating();
        let flipped: Vec<f32> = x
            .iter()
            .zip(signs.iter().cycle())
            .map(|(v, s)| v * s)
            .collect();
        let s = Array::from_slice(&signs, &[64]).as_dtype(Dtype::Int8)?;
        let with = host_f32(&fwht32(&Array::from_slice(&x, &[2, 64]), Some(&s))?)?;
        let without = host_f32(&fwht32(&Array::from_slice(&flipped, &[2, 64]), None)?)?;
        assert_eq!(with, without);
        Ok(())
    }

    /// A width that is not whole 32-blocks, or signs of another width, are
    /// refused.
    #[test]
    fn fwht32_refuses_misfits() {
        let x = Array::from_slice(&[0.0_f32; 48], &[1, 48]);
        assert!(matches!(fwht32(&x, None), Err(Error::Format(_))));
        let x = Array::from_slice(&[0.0_f32; 64], &[1, 64]);
        let s = Array::from_slice(&[1_i8; 32], &[32]);
        assert!(matches!(fwht32(&x, Some(&s)), Err(Error::Format(_))));
    }

    /// Row `p` of the reference is expert `indices[p]` over input row
    /// `row_map[p]`, as the format defines it in float64, rounded to the
    /// input's dtype (on the CPU).
    #[test]
    fn the_reference_is_the_format_rounded_once() -> Result<()> {
        let signs = alternating();
        let switch = small(32, Some(&signs))?;
        let x = inputs(3, 21)?;
        let (idx, rows) = ([2, 0, 3, 2, 1, 2, 0], [0, 0, 1, 1, 2, 2, 2]);
        let out = on_cpu(|| switch.reference(&x, &ints(&idx), Some(&ints(&rows))))?;
        assert_eq!(out.dtype(), Dtype::Bfloat16);
        assert_eq!(out.shape(), &[7, OUT]);
        near(&host_f32(&out)?, &exact(&switch, &x, &idx, &rows, true)?);
        Ok(())
    }

    /// Without a map, pair `p` reads row `p`, as with the identity map.
    #[test]
    fn no_row_map_reads_row_p() -> Result<()> {
        let signs = alternating();
        let switch = small(32, Some(&signs))?;
        let x = inputs(4, 23)?;
        let idx = ints(&[1, 3, 1, 0]);
        let plain = host_f32(&switch.reference(&x, &idx, None)?)?;
        let mapped = host_f32(&switch.reference(&x, &idx, Some(&ints(&[0, 1, 2, 3])))?)?;
        assert_eq!(plain, mapped);
        Ok(())
    }

    /// Reordering the pairs reorders the output rows and changes no value.
    #[test]
    fn reordering_pairs_reorders_rows() -> Result<()> {
        let signs = alternating();
        let switch = small(32, Some(&signs))?;
        let x = inputs(3, 25)?;
        let (idx, rows) = ([2, 0, 3, 2, 1, 2, 0], [0, 0, 1, 1, 2, 2, 2]);
        let perm = [6, 2, 0, 5, 3, 1, 4];
        let first = host_f32(&switch.reference(&x, &ints(&idx), Some(&ints(&rows)))?)?;
        let moved_experts: Vec<i32> = perm.iter().map(|&p| idx[p]).collect();
        let moved_rows: Vec<i32> = perm.iter().map(|&p| rows[p]).collect();
        let second =
            host_f32(&switch.reference(&x, &ints(&moved_experts), Some(&ints(&moved_rows)))?)?;
        let width = usize::try_from(OUT).unwrap_or(0);
        for (i, &p) in perm.iter().enumerate() {
            assert_eq!(
                second[i * width..(i + 1) * width],
                first[p * width..(p + 1) * width],
                "pair {p}"
            );
        }
        Ok(())
    }

    /// Block 0 multiplies the raw input; block 32 without signs rotates it
    /// unsigned (on the CPU).
    #[test]
    fn the_block_and_signs_choose_the_rotation() -> Result<()> {
        let x = inputs(2, 27)?;
        let (idx, rows) = ([3, 1, 0], [0, 1, 1]);
        let plain = small(0, None)?;
        let out = on_cpu(|| plain.reference(&x, &ints(&idx), Some(&ints(&rows))))?;
        near(&host_f32(&out)?, &exact(&plain, &x, &idx, &rows, false)?);
        let signless = small(32, None)?;
        let out = on_cpu(|| signless.reference(&x, &ints(&idx), Some(&ints(&rows))))?;
        near(&host_f32(&out)?, &exact(&signless, &x, &idx, &rows, true)?);
        Ok(())
    }

    /// No pairs give an empty `[0, out]` of the input's dtype.
    #[test]
    fn no_pairs_give_no_rows() -> Result<()> {
        let switch = small(32, Some(&alternating()))?;
        let out = switch.reference(&inputs(1, 29)?, &ints(&[]), None)?;
        assert_eq!(out.shape(), &[0, OUT]);
        assert_eq!(out.dtype(), Dtype::Bfloat16);
        Ok(())
    }

    /// Inputs of another width, an index past the experts, a map entry past
    /// the rows, a map of another length, and float indices are refused.
    #[test]
    fn the_reference_refuses_misfits() -> Result<()> {
        let switch = small(32, Some(&alternating()))?;
        let x = inputs(2, 31)?;
        let refused = |out: Result<Array>, want: &str| match out {
            Err(Error::Format(m)) => assert!(m.contains(want), "{m:?} lacks {want:?}"),
            other => panic!("expected a refusal containing {want:?}, got {other:?}"),
        };
        let narrow = Array::from_slice(&[0.0_f32; 32], &[1, 32]);
        refused(
            switch.reference(&narrow, &ints(&[0]), None),
            "not [rows, 64]",
        );
        refused(switch.reference(&x, &ints(&[0, 4]), None), "expert 4 of 4");
        refused(
            switch.reference(&x, &ints(&[0, -1]), None),
            "expert -1 of 4",
        );
        refused(
            switch.reference(&x, &ints(&[0, 1]), Some(&ints(&[0, 2]))),
            "row 2 of 2",
        );
        refused(
            switch.reference(&x, &ints(&[0, 1]), Some(&ints(&[0]))),
            "1 row_map entries for 2 indices",
        );
        let floats = Array::from_slice(&[0.0_f32], &[1]);
        refused(
            switch.reference(&x, &floats, None),
            "not a 1-D integer array",
        );
        Ok(())
    }

    /// `rust/tools/parity/lut4-mm-ref.json`, written by `lut4_mm_ref.py`
    /// beside it from Python's `_lut4_indexed_mm_ref`.
    fn python() -> Value {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/lut4-mm-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("lut4-mm-ref.json parses")
    }

    /// The reference's digest of an array: its little-endian bytes in
    /// row-major order, floating types widened to float32, integers at their
    /// own width.
    pub(super) fn digest(x: &Array) -> Result<String> {
        let flat = x.reshape(&[-1])?;
        flat.eval()?;
        let bytes: Vec<u8> = match x.dtype() {
            Dtype::Float16 | Dtype::Bfloat16 | Dtype::Float32 => host_f32(&flat)?
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Dtype::Int8 => flat
                .as_slice::<i8>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Dtype::Int32 => flat
                .as_slice::<i32>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            Dtype::Uint32 => flat
                .as_slice::<u32>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            other => return Err(Error::Format(format!("no digest for {other:?}"))),
        };
        Ok(format!("{:x}", Sha256::digest(&bytes)))
    }

    pub(super) fn int(case: &Value, key: &str) -> i32 {
        case[key]
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or_else(|| panic!("{key} in {case}"))
    }

    /// A case's inputs, drawn from MLX's seeded generator as
    /// `lut4_mm_ref.py` draws them: codes, scales, signs, `x` and the
    /// drawn expert indices.
    fn draw(case: &Value, experts: i32, top_k: i32) -> Result<[Array; 5]> {
        let seed = u64::try_from(int(case, "seed")).unwrap_or(0);
        let (inputs, outputs) = (int(case, "inputs"), int(case, "outputs"));
        let (group, pairs) = (int(case, "group_size"), int(case, "pairs"));
        let key = |offset: u64| random::key(seed + offset);
        let nibbles =
            random::randint::<_, u32>(0, 16, &[experts, outputs, inputs / 8, 8], &key(0)?)?;
        let shifts = Array::from_slice(&[0_u32, 4, 8, 12, 16, 20, 24, 28], &[8]);
        let weight = nibbles.left_shift(&shifts)?.sum_axis(-1, false)?;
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
        let rows = if case["rows"] == "pair" {
            pairs
        } else {
            pairs / top_k
        };
        let x = random::normal::<f32>(&[rows, inputs], None, None, &key(3)?)?
            .as_dtype(Dtype::Bfloat16)?;
        let indices = random::randint::<_, i32>(0, experts, &[pairs], &key(4)?)?;
        Ok([weight, scales, signs, x, indices])
    }

    /// The distance in bf16 steps between two bf16 bit patterns.
    fn ulps(a: u16, b: u16) -> i32 {
        let ordered = |v: u16| {
            let magnitude = i32::from(v & 0x7FFF);
            if v & 0x8000 == 0 {
                magnitude
            } else {
                -magnitude
            }
        };
        (ordered(a) - ordered(b)).abs()
    }

    /// The reference on the seeded inputs of every case `lut4_mm_ref.py`
    /// recorded gives Python's `_lut4_indexed_mm_ref` bits at every output
    /// on the MLX release Python ran (one bf16 step on another): gate and up
    /// widths (2,048 inputs) and down's (512),
    /// one token, MTP3 and a sorted block-8 batch with its row map, groups of
    /// 32 and 64, and rotations with signs, without and none.
    #[test]
    fn the_reference_matches_pythons() -> Result<()> {
        let python = python();
        let experts = int(&python, "experts");
        let top_k = int(&python, "top_k");
        let cases = python["cases"].as_array().expect("cases");
        // The same MLX release runs the same kernels: Python's bits. Another
        // release may sum the matmul in another order: one bf16 step, and a
        // failure there asks for a re-recording on that release.
        let mlx = mlx_rs::mlx_version()?;
        let allowed = i32::from(python["mlx"] != mlx.as_str());
        eprintln!(
            "MLX {mlx} here, {} recorded: {allowed} bf16 steps allowed",
            python["mlx"].as_str().unwrap_or("no release")
        );
        assert!(cases.len() >= 8, "{} cases", cases.len());
        for case in cases {
            let name = case["name"].as_str().expect("name");
            let [weight, scales, signs, x, indices] = draw(case, experts, top_k)?;
            for (array, key) in [
                (&weight, "weight"),
                (&scales, "scales"),
                (&signs, "signs"),
                (&x, "x"),
                (&indices, "indices"),
            ] {
                assert_eq!(
                    digest(array)?,
                    case["digests"][key].as_str().expect("digest"),
                    "{name}: {key} drawn otherwise than Python's"
                );
            }
            let block = int(case, "hadamard_block");
            let with_signs = case["signs"].as_bool().expect("signs");
            let switch = Lut4Switch::new(
                name,
                weight,
                scales,
                with_signs.then_some(signs),
                Some(int(case, "group_size")),
                block,
            )?;
            indices.eval()?;
            let drawn = indices.as_slice::<i32>().to_vec();
            let pairs: Vec<i32> = (0..int(case, "pairs")).collect();
            let (idx, map) = match case["rows"].as_str().expect("rows") {
                "pair" => (drawn, None),
                "token" => (
                    drawn,
                    Some(pairs.iter().map(|p| p / top_k).collect::<Vec<_>>()),
                ),
                "sorted" => {
                    let mut order = pairs.clone();
                    order.sort_by_key(|&p| (drawn[usize::try_from(p).unwrap_or(0)], p));
                    let idx = order
                        .iter()
                        .map(|&p| drawn[usize::try_from(p).unwrap_or(0)])
                        .collect();
                    (idx, Some(order.iter().map(|p| p / top_k).collect()))
                }
                other => panic!("{name}: rows {other}"),
            };
            let out = switch.reference(&x, &ints(&idx), map.as_deref().map(ints).as_ref())?;
            let bits: Vec<u16> = host_f32(&out)?
                .iter()
                .map(|v| u16::try_from(v.to_bits() >> 16).unwrap_or(0))
                .collect();
            let want = case["out"].as_str().expect("out");
            assert_eq!(want.len(), bits.len() * 4, "{name}: output size");
            let mut worst = 0;
            let mut identical = 0;
            for (i, got) in bits.iter().enumerate() {
                let want = u16::from_str_radix(&want[i * 4..i * 4 + 4], 16).expect("hex");
                let d = ulps(*got, want);
                worst = worst.max(d);
                identical += usize::from(d == 0);
            }
            eprintln!(
                "{name}: {identical} of {} outputs Python's bits, worst {worst} ulp",
                bits.len()
            );
            assert!(
                worst <= allowed,
                "{name}: an output {worst} bf16 steps from Python's (MLX {mlx} here, {} there)",
                python["mlx"].as_str().unwrap_or("no release")
            );
        }
        Ok(())
    }
}
