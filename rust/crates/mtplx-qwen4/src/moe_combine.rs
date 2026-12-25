//! A prompt chunk's expert outputs, put back in token order, weighted, summed and joined with the shared expert in
//! one launch.
//!
//! The chain writes three `[rows, k, hidden]` arrays for one `[rows, hidden]` result: the unsorted outputs, their
//! products with the routing scores, and the sum's input. This launch (`mtplx/kernels/qwen4_moe_prefill_combine.py`)
//! reads each output once, through the inverse of the sort, with the chain's rounding steps in the chain's order.
//! [`crate::fused::Fused::Combine`] turns it off.

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::launches;
use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::indexing::take_axis;
use mtplx_mlx::mlx_rs::ops::sum_axis;
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype, random};

use crate::hc_q8::line_int;
use crate::{Error, Result};

/// The most experts a token the kernel takes, as in Python.
const MAX_TOP_K: i32 = 32;

type Built = std::result::Result<MetalKernel, String>;

thread_local! {
    /// The kernel of each `(k, hidden)`, and whether it gave the chain's bits on this GPU.
    static KERNELS: RefCell<HashMap<(i32, i32), Built>> = RefCell::new(HashMap::new());
    static PROVEN: RefCell<HashMap<(i32, i32), bool>> = RefCell::new(HashMap::new());
}

/// One chunk's expert outputs and what they join with, all bf16 but the order.
pub(crate) struct Chunk<'a> {
    /// `[rows * k, hidden]`, in expert order.
    pub(crate) sorted: &'a Array,
    /// Where each `(row, slot)` stands in that order, `[rows * k]`, `uint32`.
    pub(crate) inv_order: &'a Array,
    /// `[rows, k]`.
    pub(crate) scores: &'a Array,
    /// The gated shared expert, `[rows, hidden]`.
    pub(crate) shared: &'a Array,
}

impl Chunk<'_> {
    fn sizes(&self) -> (i32, i32) {
        let last = |array: &Array| array.shape().last().copied().unwrap_or(0);
        (last(self.scores), last(self.shared))
    }

    /// `[rows, hidden]`, by the launch where it serves, else by the chain.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape or cannot run the kernel.
    pub(crate) fn combine(&self) -> Result<Array> {
        if self.fits() && proven(self.sizes()) {
            self.launch()
        } else {
            self.chain()
        }
    }

    fn fits(&self) -> bool {
        let (top_k, hidden) = self.sizes();
        let rows = self.shared.shape().first().copied().unwrap_or(0);
        (1..=MAX_TOP_K).contains(&top_k)
            && rows > 0
            && self.sorted.shape() == [rows * top_k, hidden]
            && self.inv_order.shape() == [rows * top_k]
            && self.inv_order.dtype() == Dtype::Uint32
            && self.scores.shape() == [rows, top_k]
            && self.shared.shape() == [rows, hidden]
            && [self.sorted, self.scores, self.shared]
                .iter()
                .all(|array| array.dtype() == Dtype::Bfloat16)
    }

    /// What the launch stands in for: unsort, weight, sum, add.
    fn chain(&self) -> Result<Array> {
        let (top_k, hidden) = self.sizes();
        let routed =
            mtplx_mlx::stock_step!("take_axis", take_axis(self.sorted, self.inv_order, 0)?)?
                .reshape(&[-1, top_k, hidden])?;
        let weighted =
            mtplx_mlx::stock_step!("multiply", routed.multiply(self.scores.expand_dims(-1)?)?)?;
        let routed = mtplx_mlx::stock_step!("sum", sum_axis(weighted, -2, false)?)?;
        Ok(mtplx_mlx::stock_step!("add", routed.add(self.shared)?)?)
    }

    fn launch(&self) -> Result<Array> {
        let (top_k, hidden) = self.sizes();
        let shape = self.shared.shape().to_vec();
        let threads: i32 = shape.iter().product();
        let inputs = [self.sorted, self.inv_order, self.scores, self.shared].map(Array::clone);
        let options = MetalKernelApplyOptions {
            template_args: vec![("T".to_owned(), TemplateArg::Dtype(Dtype::Bfloat16))],
            ..Default::default()
        };
        launches::note("moe_combine");
        KERNELS.with_borrow_mut(|kernels| {
            let kernel = kernels
                .entry((top_k, hidden))
                .or_insert_with(|| {
                    MetalKernel::new(
                        &format!("mtplx_moe_combine_k{top_k}_h{hidden}"),
                        &["y_sorted", "inv_order", "scores", "shared"],
                        &["out"],
                        include_str!("moe_combine.metal"),
                        MetalKernelOptions {
                            header: [
                                line_int("TOP_K", top_k),
                                line_int("HIDDEN", hidden),
                                line_int("TY", top_k.min(8)),
                            ]
                            .concat(),
                            ensure_row_contiguous: true,
                            atomic_outputs: false,
                        },
                    )
                    .map_err(|e| e.to_string())
                })
                .as_ref()
                .map_err(|e| Error::Config(format!("the expert combine's kernel: {e}")))?;
            // SAFETY: `fits` checked every shape and type against the header's sizes, the inverse of a sort of
            // `rows * k` pairs holds their places only, and a thread writes its own value of `[rows, hidden]`.
            unsafe {
                kernel.apply(
                    &inputs,
                    &[MetalKernelOutput {
                        shape,
                        dtype: Dtype::Bfloat16,
                    }],
                    (threads, 1, 1),
                    (threads.clamp(1, 256), 1, 1),
                    options,
                )
            }?
            .pop()
            .ok_or_else(|| Error::Config("an expert combine without output".into()))
        })
    }
}

/// Whether the launch gives the chain's bits for `(k, hidden)` on this GPU: asked once a thread, over random rows
/// in a random order. A failure to build or launch is a no.
fn proven(sizes: (i32, i32)) -> bool {
    if let Some(verdict) = PROVEN.with_borrow(|verdicts| verdicts.get(&sizes).copied()) {
        return verdict;
    }
    let verdict = agrees(sizes).unwrap_or(false);
    PROVEN.with_borrow_mut(|verdicts| verdicts.insert(sizes, verdict));
    verdict
}

fn agrees((top_k, hidden): (i32, i32)) -> Result<bool> {
    const ROWS: i32 = 16;
    let normal = |shape: &[i32], seed: u64| -> Result<Array> {
        Ok(
            random::normal::<f32>(shape, None, None, &random::key(seed)?)?
                .as_dtype(Dtype::Bfloat16)?,
        )
    };
    let draw = random::uniform::<_, f32>(0.0, 1.0, &[ROWS * top_k], &random::key(4)?)?;
    let chunk = Chunk {
        sorted: &normal(&[ROWS * top_k, hidden], 1)?,
        inv_order: &mtplx_mlx::mlx_rs::ops::argsort_axis(&draw, 0)?.as_dtype(Dtype::Uint32)?,
        scores: &normal(&[ROWS, top_k], 2)?,
        shared: &normal(&[ROWS, hidden], 3)?,
    };
    let bits = |array: Array| array.view_dtype(Dtype::Uint16);
    let (got, want) = (bits(chunk.launch()?)?, bits(chunk.chain()?)?);
    eval([&got, &want])?;
    Ok(got.eq_values(&want)?)
}
