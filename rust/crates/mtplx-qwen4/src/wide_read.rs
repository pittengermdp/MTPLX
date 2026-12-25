//! A prompt chunk's hyper-connection read in three launches on a GPU with tensor units.
//!
//! The chain writes the normed streams, the down projection, its scaled and activated copies, the up projection
//! over all four streams (`[rows, 8192]`, as large as the streams themselves), its sigmoid, the products and their
//! mean. These launches (`mtplx/kernels/hc_prefill_nax.py`, its dense forms) norm the streams and take the inject
//! products in one pass over them, activate the down projection in its registers, and mix the streams in the up
//! projection's registers, which writes nothing wider than the hidden size.
//!
//! **Not the chain's bits.** The products run on the tensor units as MLX's do, but the inject products sum in their
//! own order. Production Python serves its prompts through these launches ([`crate::fused::Fused::WideReads`]).

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{RowStable, launches, tensor_units};

use crate::fused::Fused;
use crate::hc_q8::{Output, Pending};
use crate::{Error, Result};

/// Rows of a forward the launches serve, as Python bounds them.
const MIN_ROWS: i32 = 32;
const MAX_ROWS: i32 = 16_384;
/// Threads of every threadgroup: four simdgroups.
const THREADS: i32 = 128;

thread_local! {
    static KERNELS: RefCell<HashMap<&'static str, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
}

/// One module's weights, as its projections hold them.
pub(crate) struct WideRead {
    pub(crate) norm: Array,
    /// `[rank, hc * hidden]`.
    pub(crate) down: Array,
    /// `[hc * hidden, rank]`.
    pub(crate) up: Array,
    /// `[hc, hc * hidden]`; a final mixer has none.
    pub(crate) inject: Option<Array>,
    pub(crate) eps: f64,
    pub(crate) hc: i32,
    pub(crate) hidden: i32,
}

/// A kernel's names and text.
struct Text {
    name: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    header: &'static str,
    source: &'static str,
}

const NORM: Text = Text {
    name: "mtplx_wide_read_norm",
    inputs: &[
        "x",
        "norm_w",
        "eps_buf",
        "pending_block_out",
        "pending_inject",
        "inj_w",
        "inj_scales",
        "inj_biases",
    ],
    outputs: &["normed_out", "inj_partials", "stream_out"],
    header: include_str!("wide_read/norm_header.metal"),
    source: include_str!("wide_read/norm.metal"),
};
const DOWN: Text = Text {
    name: "mtplx_wide_read_down",
    inputs: &["normed", "down_w"],
    outputs: &["small_out"],
    header: include_str!("wide_read/mpp_header.metal"),
    source: include_str!("wide_read/down.metal"),
};
const UP: Text = Text {
    name: "mtplx_wide_read_up",
    inputs: &["small", "up_w", "normed", "inj_partials"],
    outputs: &["mixed_out", "inject_out"],
    header: include_str!("wide_read/mpp_header.metal"),
    source: include_str!("wide_read/up.metal"),
};

impl WideRead {
    /// Whether the sizes and types are ones the launches take.
    pub(crate) fn fits(&self) -> bool {
        let width = self.hc * self.hidden;
        let rank = self.down.shape().first().copied().unwrap_or(0);
        self.hc == 4
            && self.hidden > 0
            && self.hidden % 32 == 0
            && rank > 0
            && rank % 32 == 0
            && self.norm.shape() == [width]
            && self.down.shape() == [rank, width]
            && self.up.shape() == [width, rank]
            && self
                .inject
                .as_ref()
                .is_none_or(|inject| inject.shape() == [self.hc, width])
            && [&self.norm, &self.down, &self.up]
                .into_iter()
                .chain(&self.inject)
                .all(|weight| weight.dtype() == Dtype::Bfloat16)
    }

    /// Whether the launches serve a read of the streams `x`: a prompt chunk of one stream, with the lane on.
    pub(crate) fn takes(x: &Array) -> bool {
        let rows: i32 = x.shape()[..x.ndim().saturating_sub(1)].iter().product();
        (MIN_ROWS..=MAX_ROWS).contains(&rows)
            && x.shape().first() == Some(&1)
            && x.dtype() == Dtype::Bfloat16
            && !RowStable::active()
            && Fused::WideReads.enabled()
            && tensor_units()
    }

    /// Read `x` (`[1, rows, hc * hidden]`) after the `pending` write, whose inject weights come whole, as this
    /// read's leave.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape or cannot build or run a kernel.
    pub(crate) fn read(&self, x: &Array, pending: Option<Pending<'_>>) -> Result<Output> {
        let (hc, hidden) = (self.hc, self.hidden);
        let width = hc * hidden;
        let rank = self.down.shape()[0];
        let lead = &x.shape()[..x.ndim() - 1];
        let rows: i32 = lead.iter().product();
        // Wide enough that MLX binds it as a device buffer, which the text's pointers are.
        let unused = Array::from_slice(&[0.0_f32; 64], &[64]).as_dtype(Dtype::Bfloat16)?;
        let (block, gates) = match &pending {
            Some(pending) => (
                pending.block.reshape(&[rows, hidden])?,
                pending.inject.reshape(&[rows, hc])?,
            ),
            None => (unused.clone(), unused.clone()),
        };
        let sizes = [("HC", hc), ("H", hidden)];
        let flags = [
            ("HAS_PENDING", pending.is_some()),
            ("HAS_INJECT", self.inject.is_some()),
        ];
        let or_one = |present: bool, shape: Vec<i32>| if present { shape } else { vec![1] };
        let made = launch(
            &NORM,
            &[
                x.reshape(&[rows, width])?,
                self.norm.clone(),
                Array::from_slice(&[mtplx_mlx::narrow(self.eps)], &[1]),
                block,
                gates,
                self.inject.clone().unwrap_or_else(|| unused.clone()),
                unused.clone(),
                unused,
            ],
            &[sizes.as_slice(), &[("INJ_BITS", 0), ("INJ_GS", 64)]].concat(),
            &flags,
            (rows * hc * THREADS, 1, 1),
            vec![
                (vec![rows, width], Dtype::Bfloat16),
                (
                    or_one(self.inject.is_some(), vec![rows, hc, hc]),
                    Dtype::Float32,
                ),
                (
                    or_one(pending.is_some(), vec![rows, width]),
                    Dtype::Bfloat16,
                ),
            ],
        )?;
        let [normed, partials, written] = exactly(made)?;
        let tall = match rows {
            ..=512 => 32,
            513..=2048 => 64,
            _ => 128,
        };
        let across = if rank % 64 == 0 { 64 } else { 32 };
        let made = launch(
            &DOWN,
            &[normed.clone(), self.down.clone()],
            &[
                sizes.as_slice(),
                &[("R", rank), ("BM", tall), ("BN", across)],
            ]
            .concat(),
            &[],
            (tiles(rank, across) * THREADS, tiles(rows, tall), 1),
            vec![(vec![rows, rank], Dtype::Bfloat16)],
        )?;
        let [small] = exactly(made)?;
        let made = launch(
            &UP,
            &[small, self.up.clone(), normed, partials],
            &[sizes.as_slice(), &[("R", rank)]].concat(),
            &flags[1..],
            (tiles(hidden, 32) * THREADS, tiles(rows, 64), 1),
            vec![
                (vec![rows, hidden], Dtype::Bfloat16),
                (
                    or_one(self.inject.is_some(), vec![rows, hc]),
                    Dtype::Bfloat16,
                ),
            ],
        )?;
        let [mixed, inject] = exactly(made)?;
        let shaped = |array: &Array, last: i32| -> Result<Array> {
            Ok(array.reshape(&[lead, &[last]].concat())?)
        };
        Ok(Output {
            mixed: shaped(&mixed, hidden)?,
            inject: match self.inject {
                Some(_) => Some(shaped(&inject, hc)?),
                None => None,
            },
            written: match pending {
                Some(_) => Some(shaped(&written, width)?),
                None => None,
            },
        })
    }
}

/// Tiles of `size` that cover `length`.
const fn tiles(length: i32, size: i32) -> i32 {
    (length + size - 1) / size
}

fn exactly<const N: usize>(made: Vec<Array>) -> Result<[Array; N]> {
    <[Array; N]>::try_from(made)
        .map_err(|made| Error::Config(format!("{} outputs of a wide read", made.len())))
}

fn launch(
    text: &Text,
    inputs: &[Array],
    sizes: &[(&str, i32)],
    flags: &[(&str, bool)],
    grid: (i32, i32, i32),
    outputs: Vec<(Vec<i32>, Dtype)>,
) -> Result<Vec<Array>> {
    let mut template_args = vec![("T".to_owned(), TemplateArg::Dtype(Dtype::Bfloat16))];
    template_args.extend(
        sizes
            .iter()
            .map(|&(name, size)| (name.to_owned(), TemplateArg::Int(size))),
    );
    template_args.extend(
        flags
            .iter()
            .map(|&(name, flag)| (name.to_owned(), TemplateArg::Bool(flag))),
    );
    let options = MetalKernelApplyOptions {
        template_args,
        ..Default::default()
    };
    let outputs: Vec<MetalKernelOutput> = outputs
        .into_iter()
        .map(|(shape, dtype)| MetalKernelOutput { shape, dtype })
        .collect();
    launches::note("wide_read");
    KERNELS.with_borrow_mut(|kernels| {
        let kernel = kernels
            .entry(text.name)
            .or_insert_with(|| {
                MetalKernel::new(
                    text.name,
                    text.inputs,
                    text.outputs,
                    text.source,
                    MetalKernelOptions {
                        header: text.header.to_owned(),
                        ensure_row_contiguous: true,
                        atomic_outputs: false,
                    },
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Config(format!("a wide read's kernel: {e}")))?;
        // SAFETY: Python's launches of this text for these sizes. `WideRead::fits` checked the weights against
        // them, `WideRead::read` reshapes the streams and the pending write to `rows` rows of them, and an operand
        // that a flag turns off is never read. Each tile is cut at the last row and column.
        unsafe { kernel.apply(inputs, &outputs, grid, (THREADS, 1, 1), options) }
            .map_err(Error::from)
    })
}
