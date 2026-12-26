//! A GDN layer's prompt rows around the recurrence, in two launches.
//!
//! A prompt chunk's rows pass through a joined copy of the conv input, the depthwise conv, silu, a split and two l2
//! norms before the recurrence, and an RMS norm, a widened sigmoid and a product after it, each of them reading and
//! writing the whole chunk. These two launches read each side once.
//!
//! They are the 128-wide forms of Python's `mtplx/kernels/gdn_prefill_prework.py` and `gdn_gated_norm.py`: the
//! chain's rounding steps in the chain's order, with MLX's silu and sigmoid from tables of all 65,536 inputs
//! ([`crate::gdn_step::tables`]). [`crate::fused::Fused::Prework`] turns them off.

use std::cell::RefCell;
use std::collections::HashMap;

use mtplx_mlx::launches;
use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::gdn_step::{channels, tables};
use crate::hc_q8::{eps_literal, eps_tag, line_float, line_int};
use crate::recurrence::Geometry;
use crate::{Error, Result};

/// The fewest rows the launches serve, as in Python; below it a forward is a decode step or a verify.
pub(crate) const MIN_ROWS: i32 = 32;

thread_local! {
    /// The kernels by name, which spells every value their headers bake in.
    static KERNELS: RefCell<HashMap<String, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
}

thread_local! {
    /// Whether the launches gave the chain's bits on this GPU, by geometry: their arithmetic is the same for every
    /// layer's weights.
    static PROVEN: RefCell<HashMap<Geometry, bool>> = RefCell::new(HashMap::new());
}

/// The verdict of `prove` for this geometry, asked once a thread; a failure to build or launch is a no.
pub(crate) fn proven(geometry: Geometry, prove: impl FnOnce() -> Result<bool>) -> bool {
    if let Some(verdict) = PROVEN.with_borrow(|verdicts| verdicts.get(&geometry).copied()) {
        return verdict;
    }
    let verdict = prove().unwrap_or(false);
    PROVEN.with_borrow_mut(|verdicts| verdicts.insert(geometry, verdict));
    verdict
}

/// One launch of a kernel over `(heads, rows)` simdgroups.
struct Launch<'a> {
    name: String,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
    source: &'static str,
    header: String,
    arrays: &'a [Array],
    shapes: Vec<Vec<i32>>,
    heads: i32,
    rows: i32,
}

impl Launch<'_> {
    fn run(self) -> Result<Vec<Array>> {
        let outputs: Vec<MetalKernelOutput> = self
            .shapes
            .into_iter()
            .map(|shape| MetalKernelOutput {
                shape,
                dtype: Dtype::Bfloat16,
            })
            .collect();
        let options = MetalKernelApplyOptions {
            template_args: vec![("T".to_owned(), TemplateArg::Dtype(Dtype::Bfloat16))],
            ..Default::default()
        };
        launches::note("gdn_prefill");
        KERNELS.with_borrow_mut(|kernels| {
            let kernel = kernels
                .entry(self.name)
                .or_insert_with_key(|name| {
                    MetalKernel::new(
                        name,
                        self.inputs,
                        self.outputs,
                        self.source,
                        MetalKernelOptions {
                            header: self.header,
                            // The projected rows are columns of one wider array: read by their strides.
                            ensure_row_contiguous: false,
                            atomic_outputs: false,
                        },
                    )
                    .map_err(|e| e.to_string())
                })
                .as_ref()
                .map_err(|e| Error::Config(format!("a GDN prefill kernel: {e}")))?;
            // SAFETY: the header's sizes are the geometry's, and the two callers below reshape every input to them
            // for `rows` rows, reading the projected ones by their row stride and making the rest contiguous. A
            // simdgroup writes its own head of its own row and nothing past it.
            unsafe {
                kernel.apply(
                    self.arrays,
                    &outputs,
                    (32 * self.heads, self.rows, 1),
                    (32, 1, 1),
                    options,
                )
            }
            .map_err(Error::from)
        })
    }
}

/// The normed queries and keys and the values of the rows `qkv` (`[1, rows, channels]`) after the conv tail `conv`
/// (`[1, 3, channels]`), with the conv's `taps` flat: each `[1, rows, heads, width]`.
///
/// # Errors
///
/// Fails when MLX rejects a shape or cannot build or run the kernel.
pub(crate) fn prework(qkv: &Array, conv: &Array, taps: &Array, g: Geometry) -> Result<[Array; 3]> {
    let rows = qkv.shape().get(1).copied().unwrap_or(0);
    let arrays = [
        qkv.reshape(&[rows, channels(g)])?,
        crate::gdn::contiguous(&conv.reshape(&[-1])?)?,
        taps.clone(),
        tables()?.silu,
    ];
    let made = Launch {
        name: format!("mtplx_gdn_prework_hv{}_hk{}", g.value_heads, g.key_heads),
        inputs: &["qkv", "conv_state", "taps", "silu_table"],
        outputs: &["q_out", "k_out", "v_out"],
        source: include_str!("gdn_prefill/prework.metal"),
        header: [
            line_int("C", channels(g)),
            line_int("QK", g.key_heads * g.key_dim),
            line_int("HD", g.value_dim),
        ]
        .concat(),
        arrays: &arrays,
        shapes: vec![
            vec![1, rows, g.key_heads, g.key_dim],
            vec![1, rows, g.key_heads, g.key_dim],
            vec![1, rows, g.value_heads, g.value_dim],
        ],
        heads: 2 * g.key_heads + g.value_heads,
        rows,
    }
    .run()?;
    <[Array; 3]>::try_from(made)
        .map_err(|made| Error::Config(format!("{} outputs of a GDN prework", made.len())))
}

/// The RMS norm of the recurrence's outputs `out` (`[1, rows, Hv, Dv]`) by `norm`, times the sigmoid of `gate`
/// (`[1, rows, Hv * Dv]`), in `out`'s shape.
///
/// # Errors
///
/// As [`prework`].
pub(crate) fn gated_norm(
    out: &Array,
    gate: &Array,
    norm: &Array,
    eps: f64,
    g: Geometry,
) -> Result<Array> {
    let rows = out.shape().get(1).copied().unwrap_or(0);
    let eps = eps_literal(eps);
    let arrays = [
        crate::gdn::contiguous(out)?,
        gate.reshape(&[rows, g.value_heads * g.value_dim])?,
        crate::gdn::contiguous(norm)?,
        tables()?.gate,
    ];
    Launch {
        name: format!(
            "mtplx_gdn_gated_norm_hv{}_e{}",
            g.value_heads,
            eps_tag(&eps)
        ),
        inputs: &["x", "gate", "norm_w", "gate_table"],
        outputs: &["out"],
        source: include_str!("gdn_prefill/gated_norm.metal"),
        header: [
            line_float("NORM_EPS", &eps),
            line_int("HV", g.value_heads),
            line_int("HD", g.value_dim),
        ]
        .concat(),
        arrays: &arrays,
        shapes: vec![out.shape().to_vec()],
        heads: g.value_heads,
        rows,
    }
    .run()?
    .pop()
    .ok_or_else(|| Error::Config("a gated norm without output".into()))
}
