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

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::mlx_rs::fast::MetalKernelOutput;
use mtplx_mlx::mlx_rs::ops::{concatenate, ones_dtype, sigmoid};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{Binary, cached_compile, launches};

use crate::fused::Fused;
use crate::glue::takes_one_row_lanes;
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
const NORM_SOURCE: &str = include_str!("stream_read/norm.metal");
const DOWN_SOURCE: &str = include_str!("stream_read/down.metal");
const UP_SOURCE: &str = include_str!("stream_read/up.metal");

thread_local! {
    /// [`sigmoids`], once a thread: arrays are not `Send`.
    static SIGMOIDS: RefCell<Option<Array>> = const { RefCell::new(None) };
    /// Whether the launches gave the chain's bits, by geometry and whether the read has inject rows.
    static VERDICTS: RefCell<HashMap<(Dims, bool), bool>> = RefCell::new(HashMap::new());
}

/// The weights of one module's reads.
pub(crate) struct StreamRead {
    /// The norm weight `[hc * hidden]`.
    gamma: Array,
    /// `[down; inject]`, or a mixer's down weight alone, `[outputs, hc * hidden]`.
    heads: Array,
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
        fits.then(|| Self {
            gamma: gamma.clone(),
            heads: heads.clone(),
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
            && takes_one_row_lanes(x)
            && Fused::Reads.enabled()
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
