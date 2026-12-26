//! A GDN layer's rows between its two projections, in one launch.
//!
//! The chain of [`crate::gdn::GatedDeltaNet`] waits on about a dozen launches there: the conv tail and its copy,
//! the depthwise conv, silu, two l2 norms, the beta sigmoid, the decay, the recurrence, the RMS norm, its gate
//! and their product. 30 of the 40 layers are GDN layers. This kernel (`gdn_step/step.metal`) runs one
//! threadgroup per value head, which owns the head's channels, gates, state and outputs, so nothing crosses
//! threadgroups.
//!
//! It is the stock-exact form of Python's `mtplx/kernels/gdn_rows_fused.py`: every part repeats its launch's
//! arithmetic in its launch's order, with MLX's own `exp` and `logaddexp` for the decay and tables of MLX's
//! sigmoids and silu at all 65,536 inputs. Python's launch also writes the normed queries, keys and values for a
//! later commit. The port's does not: a commit of a verify's first rows runs the same launch over those rows from
//! the state before it, so the state is the one the forward passed through.
//!
//! **Where it serves:** one stream of 1 to [`MAX_ROWS`] rows in bf16 with a float32 state, 128-wide heads and a
//! 4-tap conv. A layer compares the launch with its chain, on its own weights, at its first use; a difference or
//! a threadgroup the GPU refuses leaves the layer on the chain. [`crate::fused::Fused::Steps`] turns it off.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::sigmoid;
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{launches, silu};

use crate::fused::Fused;
use crate::gdn::{contiguous, slice_rows};
use crate::hc_q8::{eps_literal, eps_tag, line_float, line_int};
use crate::recurrence::Geometry;
use crate::{Error, Result};

/// The most rows the launch serves: a decode step or a drafted verify, never a prompt chunk.
pub(crate) const MAX_ROWS: i32 = 16;

/// Threads of a value head's threadgroup, in the order they are tried. The bits do not depend on them.
const LAYOUTS: [i32; 2] = [512, 256];

const HEADER: &str = include_str!("gdn_step/header.metal");
const SOURCE: &str = include_str!("gdn_step/step.metal");

/// MLX's sigmoid of every bf16 value (bf16, then of its float32), and its silu, by the value's bits.
#[derive(Clone)]
pub(crate) struct Tables {
    beta: Array,
    pub(crate) gate: Array,
    pub(crate) silu: Array,
}

thread_local! {
    static TABLES: RefCell<Option<Tables>> = const { RefCell::new(None) };
    /// The kernels by name, which spells every value their headers bake in.
    static KERNELS: RefCell<HashMap<String, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
}

/// What the input projection gives a forward, each `[1, rows, ..]`.
#[derive(Clone)]
pub(crate) struct Projected {
    pub(crate) qkv: Array,
    pub(crate) gate: Array,
    pub(crate) beta: Array,
    pub(crate) decay: Array,
}

impl Projected {
    /// The first `keep` rows.
    fn first(&self, keep: i32) -> Self {
        let rows = |x: &Array| slice_rows(x, 0, keep);
        Self {
            qkv: rows(&self.qkv),
            gate: rows(&self.gate),
            beta: rows(&self.beta),
            decay: rows(&self.decay),
        }
    }
}

/// What one launch starts from, kept so that a commit can run its first rows again.
#[derive(Clone)]
pub(crate) struct Inputs {
    pub(crate) projected: Projected,
    /// The conv tail before the forward `[1, 3, channels]`.
    pub(crate) conv: Array,
    /// The state before the forward `[1, Hv, Dv, Dk]`.
    pub(crate) state: Array,
}

impl Inputs {
    pub(crate) fn rows(&self) -> i32 {
        self.projected.qkv.shape().get(1).copied().unwrap_or(0)
    }

    /// The same forward over its first `keep` rows only.
    pub(crate) fn first(&self, keep: i32) -> Self {
        Self {
            projected: self.projected.first(keep),
            conv: self.conv.clone(),
            state: self.state.clone(),
        }
    }
}

/// What one launch gives.
pub(crate) struct Stepped {
    /// The gated norm of the recurrence's outputs `[1, rows, Hv * Dv]`: the output projection's input.
    pub(crate) out: Array,
    /// The conv tail after the forward.
    pub(crate) conv: Array,
    /// The state after the forward.
    pub(crate) state: Array,
}

/// One layer's launch.
pub(crate) struct GdnStep {
    /// The conv's taps, flat.
    taps: Array,
    a_log: Array,
    dt_bias: Array,
    norm: Array,
    eps: f64,
    geometry: Geometry,
    /// The threadgroup the layer's proof passed with, or `None` when none did.
    layout: OnceCell<Option<i32>>,
}

impl GdnStep {
    /// The launch of a layer with these weights, or `None` for sizes or types it does not take.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub(crate) fn new(
        conv_weight: &Array,
        a_log: &Array,
        dt_bias: &Array,
        norm: &Array,
        eps: f64,
        geometry: Geometry,
    ) -> Result<Option<Self>> {
        let g = geometry;
        let fits = g.key_dim == 128
            && g.value_dim == 128
            && g.key_heads > 0
            && g.value_heads % g.key_heads == 0
            && conv_weight.shape() == [channels(g), 4, 1]
            && a_log.shape() == [g.value_heads]
            && matches!(a_log.dtype(), Dtype::Float32 | Dtype::Bfloat16)
            && dt_bias.shape() == [g.value_heads]
            && norm.shape() == [g.value_dim]
            && [conv_weight, dt_bias, norm]
                .iter()
                .all(|weight| weight.dtype() == Dtype::Bfloat16);
        if !fits {
            return Ok(None);
        }
        Ok(Some(Self {
            taps: contiguous(&conv_weight.reshape(&[-1])?)?,
            a_log: contiguous(a_log)?,
            dt_bias: contiguous(dt_bias)?,
            norm: contiguous(norm)?,
            eps,
            geometry,
            layout: OnceCell::new(),
        }))
    }

    /// The arrays the launch reads beside a forward's.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot build the tables.
    pub(crate) fn arrays(&self) -> Result<[Array; 7]> {
        let Tables { beta, gate, silu } = tables()?;
        let own = [&self.taps, &self.a_log, &self.dt_bias, &self.norm];
        let [taps, a_log, dt_bias, norm] = own.map(Clone::clone);
        Ok([taps, a_log, dt_bias, norm, beta, gate, silu])
    }

    /// The conv's taps, flat.
    pub(crate) fn taps(&self) -> &Array {
        &self.taps
    }

    /// Whether the launch may serve `inputs`: the lane is on, for one stream of a few bf16 rows.
    pub(crate) fn takes(inputs: &Inputs) -> bool {
        inputs.projected.qkv.shape().first() == Some(&1)
            && (1..=MAX_ROWS).contains(&inputs.rows())
            && inputs.projected.qkv.dtype() == Dtype::Bfloat16
            && inputs.conv.dtype() == Dtype::Bfloat16
            && inputs.state.dtype() == Dtype::Float32
            && Fused::Steps.enabled()
    }

    /// The threadgroup that `prove(threads)` passed with, asked once; one the GPU refuses does not pass.
    pub(crate) fn layout(&self, prove: impl Fn(i32) -> Result<bool>) -> Option<i32> {
        *self.layout.get_or_init(|| {
            LAYOUTS
                .into_iter()
                .find(|&threads| prove(threads).unwrap_or(false))
        })
    }

    /// Run `inputs` with `threads` threads a value head.
    ///
    /// # Errors
    ///
    /// Fails for inputs of other sizes, or when MLX cannot build or run the kernel.
    pub(crate) fn run(&self, inputs: &Inputs, threads: i32) -> Result<Stepped> {
        let g = self.geometry;
        let rows = inputs.rows();
        let values = g.value_heads * g.value_dim;
        let tables = tables()?;
        let p = &inputs.projected;
        let arrays = [
            p.qkv.reshape(&[rows, channels(g)])?,
            p.gate.reshape(&[rows, values])?,
            p.decay.reshape(&[rows, g.value_heads])?,
            p.beta.reshape(&[rows, g.value_heads])?,
            inputs.conv.reshape(&[3 * channels(g)])?,
            self.taps.clone(),
            self.a_log.clone(),
            self.dt_bias.clone(),
            inputs
                .state
                .reshape(&[g.value_heads * g.value_dim * g.key_dim])?,
            self.norm.clone(),
            tables.beta,
            tables.gate,
            tables.silu,
        ];
        let output = |shape: &[i32], dtype| MetalKernelOutput {
            shape: shape.to_vec(),
            dtype,
        };
        let outputs = [
            output(&[1, rows, values], Dtype::Bfloat16),
            output(&[1, 3, channels(g)], Dtype::Bfloat16),
            output(&[1, g.value_heads, g.value_dim, g.key_dim], Dtype::Float32),
        ];
        let options = MetalKernelApplyOptions {
            template_args: vec![
                ("T".to_owned(), TemplateArg::Dtype(Dtype::Bfloat16)),
                ("StT".to_owned(), TemplateArg::Dtype(Dtype::Float32)),
                ("S".to_owned(), TemplateArg::Int(rows)),
            ],
            ..Default::default()
        };
        let name = format!(
            "mtplx_gdn_step_t{threads}_hv{}_hk{}_e{}",
            g.value_heads,
            g.key_heads,
            eps_tag(&eps_literal(self.eps))
        );
        launches::note("gdn_step");
        let made = KERNELS.with_borrow_mut(|kernels| {
            let kernel = kernels
                .entry(name)
                .or_insert_with_key(|name| self.build(name, threads))
                .as_ref()
                .map_err(|e| Error::Config(format!("the GDN step's kernel: {e}")))?;
            // SAFETY: the header's sizes are the geometry's, which `new` checked against the weights; `rows` is
            // compiled in and every input was just reshaped to it. The source reads the projected rows and the
            // two states by the strides MLX hands it and the rest flat (`new` and `tables` made them
            // contiguous). It writes one threadgroup's head into each output and nothing past it.
            unsafe {
                kernel.apply(
                    &arrays,
                    &outputs,
                    (threads, 1, g.value_heads),
                    (threads, 1, 1),
                    options,
                )
            }
            .map_err(Error::from)
        })?;
        let [out, conv, state] = <[Array; 3]>::try_from(made)
            .map_err(|made| Error::Config(format!("{} outputs of a GDN step", made.len())))?;
        Ok(Stepped { out, conv, state })
    }

    fn build(&self, name: &str, threads: i32) -> std::result::Result<MetalKernel, String> {
        let g = self.geometry;
        let header = [
            HEADER.to_owned(),
            line_float("NORM_EPS", &eps_literal(self.eps)),
            line_int("THREADS", threads),
            line_int("C", channels(g)),
            line_int("QK", g.key_heads * g.key_dim),
            line_int("HD", g.value_dim),
            line_int("HV", g.value_heads),
            line_int("HV_PER_HK", g.value_heads / g.key_heads),
        ]
        .concat();
        MetalKernel::new(
            name,
            &[
                "xnew",
                "zrow",
                "arow",
                "brow",
                "state",
                "cw",
                "A_log",
                "dt_bias",
                "dstate",
                "norm_w",
                "beta_table",
                "gate_table",
                "silu_table",
            ],
            &["y", "state_out", "dstate_out"],
            SOURCE,
            MetalKernelOptions {
                header,
                // The projected rows are columns of one wider array: read where they lie, by their strides.
                ensure_row_contiguous: false,
                atomic_outputs: false,
            },
        )
        .map_err(|e| e.to_string())
    }
}

/// The conv's channels: the queries', keys' and values'.
pub(crate) const fn channels(g: Geometry) -> i32 {
    2 * g.key_heads * g.key_dim + g.value_heads * g.value_dim
}

pub(crate) fn tables() -> Result<Tables> {
    if let Some(tables) = TABLES.with_borrow(Clone::clone) {
        return Ok(tables);
    }
    let bits: Vec<u16> = (0..=u16::MAX).collect();
    let values = Array::from_slice(&bits, &[65_536]).view_dtype(Dtype::Bfloat16)?;
    let tables = Tables {
        beta: sigmoid(&values)?,
        gate: sigmoid(values.as_dtype(Dtype::Float32)?)?,
        silu: silu(&values)?,
    };
    eval([&tables.beta, &tables.gate, &tables.silu])?;
    TABLES.with_borrow_mut(|cell| *cell = Some(tables.clone()));
    Ok(tables)
}
