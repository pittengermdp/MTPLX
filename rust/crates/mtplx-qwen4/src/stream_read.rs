//! A hyper-connection read in three launches, every row its one-row read bit for bit.
//!
//! The chain of [`crate::hyper::GatedResidual`] is nine launches a read (the RMS norm, its weight, the joined
//! down and inject product, silu, the up product, two sigmoids, the gated product and the stream sum), after
//! the write of the block before. A token takes 81 reads. Here a read is:
//!
//! 1. `norm`: the pending write (`x + block_out * inject_in`), when there is one, the grouped RMS norm and
//!    its weight;
//! 2. `down`: the joined `[down; inject]` product with `silu(y / hc)` on the down rows and
//!    `2 * sigmoid(y / hc)` on the inject rows;
//! 3. `up`: for each output column, its `hc` rows of the up product, the sigmoid gate times the normed value,
//!    and the mean over the streams.
//!
//! The arithmetic is Python's `mtplx/kernels/hc_verify_read.py` at one row, whose products are the library's own
//! one-vector template (`stream_read/gemv.metal`) and whose sigmoids are read from tables that MLX's two
//! lowerings fill for all 65,536 inputs of the element type. Two things differ from Python's launches:
//!
//! - the down and inject weights are the joined tensor the port already holds, one product instead of two;
//! - several rows run their one-row products together inside each threadgroup, each weight element loaded once,
//!   where Python launches the library's wide product, whose bits are not the one-row ones. A drafted verify
//!   therefore equals plain decoding row by row, and the weights are read from memory once for all rows.
//!
//! **Where it serves:** 1 to [`MAX_ROWS`] rows whose bits are asked to be their one-row ones (one row, or
//! [`mtplx_mlx::RowStable`]), in bf16, four streams, under the glue. The first read of each geometry on a thread
//! compares the launches with the chain, the pending write included; a difference or a kernel that does not
//! build leaves that geometry on the chain. [`crate::fused::Fused::Reads`] turns the lane off.
//!
//! **Free-row verifies.** A sampled verify runs outside [`mtplx_mlx::RowStable`], so its rows may be computed
//! any way. For 2 to 8 rows the same three launches take the library's wide product (`gemv_wide.metal` and the
//! split down form in `gemv_split.metal`) with Python's `hc_verify_read.py` arithmetic at those widths. The silu
//! reads the fused sigmoid table, the inject gate the standalone half, as the port's class-A chain does; the
//! first use of each width proves that against the chain, the pending write included, and a difference keeps
//! that width on the chain. The one-row launches above stay for row-stable greedy rows.

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::mlx_rs::fast::MetalKernelOutput;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{concatenate, ones_dtype, sigmoid};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{Binary, RowStable, cached_compile, launches};

use crate::fused::{FreeRows, Fused};
use crate::glue::one_row_calls;
use crate::hc_q8::{
    Dims, Geometry, Launch, Output, Pending, Spec, define, eps_literal, eps_tag, inv_hc_literal,
    line_float, line_int, run,
};
use crate::{Error, Result};

/// The most rows a read serves: a decode step or a drafted verify, never a prompt chunk.
pub const MAX_ROWS: i32 = 16;

/// Threads of a norm threadgroup.
const NORM_THREADS: i32 = 256;

/// The widest stream MLX's single-row RMS norm takes; a wider one runs its looped norm, another order.
const SINGLE_ROW_NORM: i32 = 4096;

const GEMV: &str = include_str!("stream_read/gemv.metal");
const GEMV_ROWS: &str = include_str!("stream_read/gemv_rows.metal");
const GEMV_WIDE: &str = include_str!("stream_read/gemv_wide.metal");
const GEMV_SPLIT: &str = include_str!("stream_read/gemv_split.metal");
const NORM_SOURCE: &str = include_str!("stream_read/norm.metal");
const DOWN_SOURCE: &str = include_str!("stream_read/down.metal");
const UP_SOURCE: &str = include_str!("stream_read/up.metal");
const WIDE_ROWS: std::ops::RangeInclusive<i32> = 2..=8;

/// The two sigmoids of the stock read, read from a table by every input's bits.
const WIDE_COMMON: &str = r#"
template <typename U>
inline U hc_sigmoid(U x, const device U* table) {
    return table[as_type<ushort>(x)];
}
"#;

/// Production's `hc_verify_read.py` down projection at several rows: the split
/// wide product, its gates, and the raw projections it stores and reads back.
const WIDE_DOWN_SOURCE: &str = r#"
    const uint part = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint out = threadgroup_position_in_grid.y;
    const uint chunk = threadgroup_position_in_grid.z;
    const int r_begin = (int)chunk * NV;
    const int r_end = min(r_begin + NV, ROWS);
    const device T* no_bias = nullptr;
    threadgroup float accs[SPLIT_ACCS];
    if (out < DOWN_TGS) {
        constexpr uint RPS = 32u / (uint)KL_DOWN;
        constexpr uint NSG_W = (uint)KL_DOWN / 8u;
        GemvWideSplit<T, NV, KL_DOWN>::run(
            w_down, normed, no_bias, down_raw, HCD, LOWRANK, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(chunk, out / NSG_W, 0), uint3(PASSES, DOWN_BLOCKS, 1),
            out % NSG_W, lane, accs, (int)part, SPLIT_PARTS);
        const int out_row = (int)(out * RPS + lane / (uint)KL_DOWN);
        if (part == 0u && ((int)lane % KL_DOWN) == 0 && out_row < LOWRANK) {
            for (int r = r_begin; r < r_end; ++r) {
                const T projected = down_raw[(size_t)r * LOWRANK + out_row];
                const T scaled = projected / T(HC);
                mix[(size_t)r * LOWRANK + out_row] = scaled * hc_sigmoid(scaled, sigmoid);
            }
        }
    } else if (INJECT) {
        const uint irow = out - DOWN_TGS;
        GemvWideSplit<T, NV, 32>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(chunk, irow / 4u, 0), uint3(PASSES, INJECT_BLOCKS, 1),
            irow % 4u, lane, accs, (int)part, SPLIT_PARTS);
        if (part == 0u && lane == 0u) {
            for (int r = r_begin; r < r_end; ++r) {
                const T logit = inject_raw[(size_t)r * HC + irow];
                const T scaled = logit / T(HC);
                // The port's stock inject gate is the standalone sigmoid (its class-A glue
                // keeps no fused sigmoid), the second half of the same table.
                inject[(size_t)r * HC + irow] =
                    T(2) * hc_sigmoid(scaled, sigmoid + 65536);
            }
        }
    }
"#;

/// Production's `hc_verify_read.py` up projection and stream mix at several rows.
const WIDE_UP_SOURCE: &str = r#"
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.y;
    const device T* no_bias = nullptr;
    device T* raw = up_raw + (size_t)c * (ROWS * HC);
    if (sg < (uint)(KL_UP / 8)) {
        for (int b = 0; b < UP_BLOCKS; ++b) {
            GemvWide<T, NV, KL_UP>::run(
                w_up + (size_t)c * LOWRANK, mix, no_bias, raw, LOWRANK, HC, ROWS, D * LOWRANK, LOWRANK,
                1.0f, 0.0f, 0, 0, uint3(0, b, 0), uint3(1, UP_BLOCKS, 1), sg, lane);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint t = thread_position_in_threadgroup.x;
    if (t < (uint)ROWS) {
        T total = T(0);
        for (int s = 0; s < HC; ++s) {
            const T gate = hc_sigmoid(raw[(size_t)t * HC + s], sigmoid + 65536);
            const T product = gate * normed[(size_t)t * HCD + (size_t)s * D + c];
            const T lane_total = product + T(0);
            total = (s == 0) ? lane_total : T(lane_total + total);
        }
        mixed[(size_t)t * D + c] = total * T(INV_HC);
    }
"#;

/// The library's wide product for `rows` rows: `(passes, vectors a pass)`.
const fn passes(rows: i32) -> (i32, i32) {
    let passes = (rows + 4) / 5;
    (passes, (rows + passes - 1) / passes)
}

/// Lanes a projection row has in the library's wide product.
const fn k_lanes(rows: i32, outputs: i32) -> i32 {
    let passes = (rows + 4) / 5;
    if passes == 1 || outputs <= 64 { 32 } else { 16 }
}

/// Simdgroups a split down threadgroup has, or 0 when the shipped product serves.
fn down_split_parts(g: Geometry, rows: i32) -> i32 {
    let r = rows;
    let hcd = g.hcd();
    let lr = g.lowrank;
    if r < 2 || r >= 16 || hcd % (4 * 32 * 8) != 0 {
        return 0;
    }
    let steps_inj = (hcd / 4) / (32 * 8);
    if steps_inj < 2 {
        return 0;
    }
    let (_, nv) = passes(r);
    let kl = k_lanes(r, lr);
    if kl != 16 && kl != 32 {
        return 0;
    }
    let rps = 32 / kl;
    if lr <= 0 || lr % rps != 0 {
        return 0;
    }
    let steps_down = (hcd / 4) / (kl * 8);
    if steps_down * 32 * nv * 4 > 24 * 1024 {
        return 0;
    }
    [5, 8, 7, 6, 4, 3, 2]
        .into_iter()
        .find(|parts| *parts <= steps_inj)
        .unwrap_or(0)
}

thread_local! {
    /// [`sigmoids`], once a thread: arrays are not `Send`.
    static SIGMOIDS: RefCell<Option<Array>> = const { RefCell::new(None) };
    /// Whether the launches gave the chain's bits, by geometry and whether the read has inject rows.
    static VERDICTS: RefCell<HashMap<(Dims, bool), bool>> = RefCell::new(HashMap::new());
    /// The same verdict for the wide verify launches, by geometry, inject and rows.
    static WIDE_VERDICTS: RefCell<HashMap<(Dims, bool, i32), bool>> =
        RefCell::new(HashMap::new());
}

/// The weights of one module's reads.
pub(crate) struct StreamRead {
    /// The norm weight `[hc * hidden]`.
    gamma: Array,
    /// `[down; inject]`, or a mixer's down weight alone, `[outputs, hc * hidden]`.
    heads: Array,
    /// The down rows of `heads`, as the wide product's own input.
    down: Array,
    /// The inject rows of `heads`, or `heads` when the read has none.
    inject_weight: Array,
    /// `[hc * hidden, lowrank]`.
    up: Array,
    eps: f64,
    geometry: Geometry,
    inject: bool,
}

impl StreamRead {
    /// The launches of a module with these weights, or `None` for sizes or a dtype they do not take.
    pub(crate) fn new(
        gamma: &Array,
        heads: &Array,
        up: &Array,
        eps: f64,
        geometry: Geometry,
        inject: bool,
    ) -> Option<Self> {
        let g = geometry;
        let outputs = g.lowrank + if inject { g.hc } else { 0 };
        let fits = g.hc == 4
            && g.hidden % 4 == 0
            && (4..=SINGLE_ROW_NORM).contains(&g.hidden)
            && g.lowrank % 4 == 0
            && gamma.shape() == [g.hcd()]
            && heads.shape() == [outputs, g.hcd()]
            && up.shape() == [g.hcd(), g.lowrank]
            && [gamma, heads, up]
                .iter()
                .all(|weight| weight.dtype() == Dtype::Bfloat16);
        if !fits {
            return None;
        }
        let down = heads.index((..g.lowrank, ..));
        let inject_weight = if inject {
            heads.index((g.lowrank.., ..))
        } else {
            down.clone()
        };
        Some(Self {
            gamma: gamma.clone(),
            heads: heads.clone(),
            down,
            inject_weight,
            up: up.clone(),
            eps,
            geometry,
            inject,
        })
    }

    /// The arrays the launches read beside the streams.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot build the table.
    pub(crate) fn arrays(&self) -> Result<[Array; 4]> {
        Ok([
            self.gamma.clone(),
            self.heads.clone(),
            self.up.clone(),
            sigmoids()?,
        ])
    }

    /// Whether the launches may take the read of `x` (`[.., hc * hidden]`): the lane is on, and `x` is a few
    /// bf16 rows that each want their one-row bits, or may have them.
    pub(crate) fn takes(x: &Array) -> bool {
        let shape = x.shape();
        let rows: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
        (1..=MAX_ROWS).contains(&rows)
            && x.dtype() == Dtype::Bfloat16
            && one_row_calls(x)
            && Fused::Reads.enabled()
    }

    /// Whether the production wide launches may take the read of `x`: a free-row verify of 2 to 8 rows.
    pub(crate) fn takes_free(&self, x: &Array) -> bool {
        let shape = x.shape();
        let rows: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
        WIDE_ROWS.contains(&rows)
            && x.dtype() == Dtype::Bfloat16
            && Fused::Reads.enabled()
            && FreeRows::active()
            && !RowStable::active()
            && self.geometry.hidden <= SINGLE_ROW_NORM
            && down_split_parts(self.geometry, rows) > 0
    }

    /// The verdict on this geometry, from `prove` at its first use on this thread. A launch that fails to
    /// build or run counts as a difference.
    pub(crate) fn proven(&self, prove: impl FnOnce() -> Result<bool>) -> bool {
        let g = self.geometry;
        let key = ((g.hc, g.hidden, g.lowrank), self.inject);
        if let Some(verdict) = VERDICTS.with_borrow(|verdicts| verdicts.get(&key).copied()) {
            return verdict;
        }
        let verdict = prove().unwrap_or(false);
        VERDICTS.with_borrow_mut(|verdicts| verdicts.insert(key, verdict));
        verdict
    }

    /// The wide launches' verdict for this geometry and width.
    pub(crate) fn proven_free(&self, rows: i32, prove: impl FnOnce() -> Result<bool>) -> bool {
        let g = self.geometry;
        let key = ((g.hc, g.hidden, g.lowrank), self.inject, rows);
        if let Some(verdict) = WIDE_VERDICTS.with_borrow(|verdicts| verdicts.get(&key).copied()) {
            return verdict;
        }
        let verdict = prove().unwrap_or(false);
        WIDE_VERDICTS.with_borrow_mut(|verdicts| verdicts.insert(key, verdict));
        verdict
    }

    /// The read of `x`, or of `x` with `pending` written into it, which then comes back as `written`.
    ///
    /// # Errors
    ///
    /// Fails for a pending write of other sizes or another dtype, or when MLX fails.
    pub(crate) fn read(&self, x: &Array, pending: Option<Pending<'_>>) -> Result<Output> {
        let g = self.geometry;
        let shape = x.shape();
        let lead = &shape[..shape.len().saturating_sub(1)];
        let rows: i32 = lead.iter().product();
        let mut env = vec![
            ("x", x.reshape(&[rows, g.hcd()])?),
            ("gamma", self.gamma.clone()),
            ("heads", self.heads.clone()),
            ("up", self.up.clone()),
            ("sigmoid", sigmoids()?),
        ];
        if let Some(Pending { block, inject }) = pending {
            if block.dtype() != x.dtype() || inject.dtype() != x.dtype() {
                return Err(Error::Config(format!(
                    "a pending write of {:?} and {:?} into {:?} streams",
                    block.dtype(),
                    inject.dtype(),
                    x.dtype()
                )));
            }
            env.push(("block_out", block.reshape(&[rows, g.hidden])?));
            env.push(("inject_in", inject.reshape(&[rows, g.hc])?));
        }
        for step in self.steps(rows, pending.is_some()) {
            launches::note("stream_read");
            let outputs = run(&step, &env, x.dtype())?;
            env.extend(step.spec.outputs.iter().copied().zip(outputs));
        }
        let shaped = |name: &str, last: i32| -> Result<Option<Array>> {
            let mut out = lead.to_vec();
            out.push(last);
            env.iter()
                .find(|(n, _)| *n == name)
                .map(|(_, array)| Ok(array.reshape(&out)?))
                .transpose()
        };
        Ok(Output {
            mixed: shaped("mixed", g.hidden)?
                .ok_or_else(|| Error::Config("a read without a mixed output".into()))?,
            written: shaped("written", g.hcd())?,
            inject: shaped("inject", g.hc)?,
        })
    }

    /// The production wide read of `x` at 2 to 8 rows, with its pending write folded in.
    ///
    /// # Errors
    ///
    /// Fails for a pending write of another dtype, at a width the wide launches do not
    /// serve, or when MLX fails.
    pub(crate) fn read_free(&self, x: &Array, pending: Option<Pending<'_>>) -> Result<Output> {
        let g = self.geometry;
        let shape = x.shape();
        let lead = &shape[..shape.len().saturating_sub(1)];
        let rows: i32 = lead.iter().product();
        let dtype = x.dtype();
        let parts = down_split_parts(g, rows);
        if parts <= 0 {
            return Err(Error::Config(format!(
                "the wide read has no down split at {rows} rows"
            )));
        }
        if let Some(Pending { block, inject }) = pending
            && (block.dtype() != dtype || inject.dtype() != dtype)
        {
            return Err(Error::Config(format!(
                "a pending write of {:?} and {:?} into {:?} streams",
                block.dtype(),
                inject.dtype(),
                dtype
            )));
        }
        let typed = |shape: &[i32]| MetalKernelOutput {
            shape: shape.to_vec(),
            dtype,
        };
        let mut env = vec![
            ("x", x.reshape(&[rows, g.hcd()])?),
            ("gamma", self.gamma.clone()),
        ];
        if let Some(Pending { block, inject }) = pending {
            env.push(("block_out", block.reshape(&[rows, g.hidden])?));
            env.push(("inject_in", inject.reshape(&[rows, g.hc])?));
        }
        let norm = Launch {
            spec: self.norm_spec(pending.is_some()),
            grid: (rows * g.hc * NORM_THREADS, 1, 1),
            threadgroup: (NORM_THREADS, 1, 1),
            outputs: vec![typed(&[rows, g.hcd()]); if pending.is_some() { 2 } else { 1 }],
        };
        launches::note("stream_read");
        let normed_outputs = run(&norm, &env, dtype)?;
        let (written, normed) = if pending.is_some() {
            (Some(normed_outputs[0].clone()), normed_outputs[1].clone())
        } else {
            (None, normed_outputs[0].clone())
        };
        let (pass_count, _) = passes(rows);
        let kl = k_lanes(rows, g.lowrank);
        let rps = 32 / kl;
        let down_tgs = (g.lowrank + rps - 1) / rps;
        let down = Launch {
            spec: self.wide_down_spec(rows, parts),
            grid: (
                32 * parts,
                down_tgs + if self.inject { g.hc } else { 0 },
                pass_count,
            ),
            threadgroup: (32 * parts, 1, 1),
            outputs: vec![
                typed(&[rows, g.lowrank]),
                typed(&[rows, g.hc]),
                typed(&[rows, g.lowrank]),
                typed(&[rows, g.hc]),
            ],
        };
        launches::note("stream_read");
        let sigmoid = sigmoids()?;
        let down_env = [
            ("normed", normed.clone()),
            ("w_down", self.down.clone()),
            ("w_inject", self.inject_weight.clone()),
            ("sigmoid", sigmoid.clone()),
        ];
        let down_outputs = run(&down, &down_env, dtype)?;
        let mix = down_outputs[0].clone();
        let inject = down_outputs[1].clone();
        let up = Launch {
            spec: self.wide_up_spec(rows),
            grid: (128, g.hidden, 1),
            threadgroup: (128, 1, 1),
            outputs: vec![typed(&[rows, g.hidden]), typed(&[g.hidden, rows, g.hc])],
        };
        launches::note("stream_read");
        let up_env = [
            ("mix", mix),
            ("w_up", self.up.clone()),
            ("normed", normed),
            ("sigmoid", sigmoid),
        ];
        let up_outputs = run(&up, &up_env, dtype)?;
        let shaped = |array: &Array, last: i32| -> Result<Array> {
            let mut shape = lead.to_vec();
            shape.push(last);
            Ok(array.reshape(&shape)?)
        };
        Ok(Output {
            mixed: shaped(&up_outputs[0], g.hidden)?,
            written: written
                .as_ref()
                .map(|array| shaped(array, g.hcd()))
                .transpose()?,
            inject: self.inject.then(|| shaped(&inject, g.hc)).transpose()?,
        })
    }

    /// The `HC`, `D`, `HCD`, `LOWRANK`, epsilon and inverse stream constants of a wide launch.
    fn wide_base(&self) -> String {
        let g = self.geometry;
        [
            line_int("HC", g.hc),
            line_int("D", g.hidden),
            line_int("HCD", g.hcd()),
            line_int("LOWRANK", g.lowrank),
            line_float("NORM_EPS", &eps_literal(self.eps)),
            line_float("INV_HC", &inv_hc_literal(g.hc)),
            "constant constexpr uint SIMDGROUPS = 8u;\n".to_owned(),
        ]
        .concat()
    }

    /// The split down kernel for `rows` rows: the production wide product and its gates.
    fn wide_down_spec(&self, rows: i32, parts: i32) -> Spec {
        let g = self.geometry;
        let (pass_count, nv) = passes(rows);
        let kl = k_lanes(rows, g.lowrank);
        let rps = 32 / kl;
        let down_tgs = (g.lowrank + rps - 1) / rps;
        let steps_down = (g.hcd() / 4) / (kl * 8);
        let eps = eps_literal(self.eps);
        let header = [
            WIDE_COMMON.to_owned(),
            GEMV_SPLIT.to_owned(),
            self.wide_base(),
            line_int("ROWS", rows),
            line_int("NV", nv),
            format!("constant constexpr uint PASSES = {pass_count}u;\n"),
            line_int("KL_DOWN", kl),
            format!("constant constexpr uint DOWN_TGS = {down_tgs}u;\n"),
            format!(
                "constant constexpr uint DOWN_BLOCKS = {}u;\n",
                (g.lowrank + 3) / 4
            ),
            format!(
                "constant constexpr uint INJECT_BLOCKS = {}u;\n",
                (g.hc + 3) / 4
            ),
            format!(
                "constant constexpr bool INJECT = {};\n",
                if self.inject { "true" } else { "false" }
            ),
            line_int("SPLIT_PARTS", parts),
            line_int("SPLIT_ACCS", steps_down * 32 * nv),
        ]
        .concat();
        Spec {
            name: format!(
                "mtplx_hc_verify_down_split_h{}_d{}_l{}_r{}_i{}_p{}_e{}",
                g.hc,
                g.hidden,
                g.lowrank,
                rows,
                i32::from(self.inject),
                parts,
                eps_tag(&eps)
            ),
            inputs: vec!["normed", "w_down", "w_inject", "sigmoid"],
            outputs: vec!["mix", "inject", "down_raw", "inject_raw"],
            header,
            source: WIDE_DOWN_SOURCE,
        }
    }

    /// The up kernel for `rows` rows: the production wide product, gate and stream sum.
    fn wide_up_spec(&self, rows: i32) -> Spec {
        let g = self.geometry;
        let nv = rows;
        let kl = k_lanes(rows, g.hcd());
        let eps = eps_literal(self.eps);
        let header = [
            WIDE_COMMON.to_owned(),
            GEMV_WIDE.to_owned(),
            self.wide_base(),
            line_int("ROWS", rows),
            line_int("NV", nv),
            line_int("KL_UP", kl),
            format!("constant constexpr uint UP_BLOCKS = {}u;\n", (g.hc + 3) / 4),
        ]
        .concat();
        Spec {
            name: format!(
                "mtplx_hc_verify_up_h{}_d{}_l{}_r{}_nv{}_e{}",
                g.hc,
                g.hidden,
                g.lowrank,
                rows,
                nv,
                eps_tag(&eps)
            ),
            inputs: vec!["mix", "w_up", "normed", "sigmoid"],
            outputs: vec!["mixed", "up_raw"],
            header,
            source: WIDE_UP_SOURCE,
        }
    }

    /// The three launches of a read of `rows` rows.
    fn steps(&self, rows: i32, pending: bool) -> [Launch; 3] {
        let g = self.geometry;
        let typed = |shape: &[i32]| MetalKernelOutput {
            shape: shape.to_vec(),
            dtype: Dtype::Bfloat16,
        };
        let streams = typed(&[rows, g.hcd()]);
        let outputs = g.lowrank + if self.inject { g.hc } else { 0 };
        let wide = simdgroups_a_row(g.hcd(), outputs);
        let mut small = vec![typed(&[rows, g.lowrank]), typed(&[rows, outputs])];
        if self.inject {
            small.push(typed(&[rows, g.hc]));
        }
        [
            Launch {
                spec: self.norm_spec(pending),
                grid: (rows * g.hc * NORM_THREADS, 1, 1),
                threadgroup: (NORM_THREADS, 1, 1),
                outputs: vec![streams; if pending { 2 } else { 1 }],
            },
            Launch {
                spec: self.down_spec(outputs, wide, rows),
                grid: (32 * wide, outputs / 4, 1),
                threadgroup: (32 * wide, 1, 1),
                outputs: small,
            },
            Launch {
                spec: self.up_spec(rows),
                grid: (32, g.hidden, 1),
                threadgroup: (32, 1, 1),
                outputs: vec![typed(&[rows, g.hidden]), typed(&[g.hidden, rows, g.hc])],
            },
        ]
    }

    /// `HC`, `D`, `HCD` and `LOWRANK`, which every kernel names.
    fn sizes(&self) -> String {
        let g = self.geometry;
        [
            line_int("HC", g.hc),
            line_int("D", g.hidden),
            line_int("HCD", g.hcd()),
            line_int("LOWRANK", g.lowrank),
        ]
        .concat()
    }

    /// The library's product template with the plain call's scalars.
    fn product_header(&self) -> String {
        [
            GEMV.to_owned(),
            GEMV_ROWS.to_owned(),
            self.sizes(),
            line_float("ONE", "1.0f"),
            line_float("ZERO", "0.0f"),
            line_int("STRIDE", 1),
        ]
        .concat()
    }

    fn tag(&self) -> String {
        let g = self.geometry;
        format!("h{}_d{}_r{}", g.hc, g.hidden, g.lowrank)
    }

    fn norm_spec(&self, pending: bool) -> Spec {
        let eps = eps_literal(self.eps);
        let lanes = self.geometry.hidden / 4;
        let header = [
            self.sizes(),
            line_uint("VL", lanes),
            line_uint("VS", (lanes + 31) / 32),
            line_uint("ROUNDS", (lanes + NORM_THREADS - 1) / NORM_THREADS),
            line_float("NORM_EPS", &eps),
            define("PENDING", i32::from(pending)),
        ]
        .concat();
        Spec {
            name: format!(
                "mtplx_stream_read_norm_{}_e{}_p{}",
                self.tag(),
                eps_tag(&eps),
                i32::from(pending)
            ),
            inputs: if pending {
                vec!["x", "block_out", "inject_in", "gamma"]
            } else {
                vec!["x", "gamma"]
            },
            outputs: if pending {
                vec!["written", "normed"]
            } else {
                vec!["normed"]
            },
            header,
            source: NORM_SOURCE,
        }
    }

    fn down_spec(&self, outputs: i32, simdgroups: i32, rows: i32) -> Spec {
        let mut names = vec!["mix", "raw"];
        if self.inject {
            names.push("inject");
        }
        Spec {
            name: format!(
                "mtplx_stream_read_down_{}_i{}_r{}",
                self.tag(),
                i32::from(self.inject),
                rows
            ),
            inputs: vec!["normed", "heads", "sigmoid"],
            outputs: names,
            header: [
                self.product_header(),
                line_int("OUTPUTS", outputs),
                line_int("BN", simdgroups),
                define("INJECT", i32::from(self.inject)),
                define("ROWS", rows),
            ]
            .concat(),
            source: DOWN_SOURCE,
        }
    }

    fn up_spec(&self, rows: i32) -> Spec {
        let g = self.geometry;
        Spec {
            name: format!("mtplx_stream_read_up_{}_r{}", self.tag(), rows),
            inputs: vec!["mix", "up", "normed", "sigmoid"],
            outputs: vec!["mixed", "raw"],
            header: [
                self.product_header(),
                line_int("COLUMN", g.hidden * g.lowrank),
                line_float("INV_HC", &inv_hc_literal(g.hc)),
                define("ROWS", rows),
            ]
            .concat(),
            source: UP_SOURCE,
        }
    }
}

pub(crate) fn line_uint(name: &str, value: i32) -> String {
    format!("constant constexpr uint {name} = {value};\n")
}

/// The simdgroups that share one output row of the library's one-vector product.
const fn simdgroups_a_row(inputs: i32, outputs: i32) -> i32 {
    if inputs >= 8192 && outputs < 4096 {
        8
    } else {
        1
    }
}

/// MLX's sigmoid of every bf16 value, by its bits: first as it computes it fused with a product (the silu's),
/// then as its own launch (the inject and mix gates'). The two differ at one input.
fn sigmoids() -> Result<Array> {
    if let Some(table) = SIGMOIDS.with_borrow(Clone::clone) {
        return Ok(table);
    }
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    let values = Array::from_slice(&bits, &[65_536]).view_dtype(Dtype::Bfloat16)?;
    let ones = ones_dtype(&[65_536], Dtype::Bfloat16)?;
    let scaled = |(x, scale): (&Array, &Array)| sigmoid(x)?.multiply(scale);
    let fused = cached_compile!(Binary, scaled, (&values, &ones))?;
    let table = concatenate(&[&fused, &sigmoid(&values)?], 0)?;
    eval([&table])?;
    SIGMOIDS.with_borrow_mut(|cell| *cell = Some(table.clone()));
    Ok(table)
}
