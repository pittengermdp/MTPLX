//! Python's fused expert block, `mtplx/kernels/moe_grouped_verify.py`: a whole sparse `MoE` block and the
//! hyper-connection write after it in three launches (one to three rows) or four (four to ten).
//!
//! | rows | launches |
//! |---|---|
//! | 1–3 | router and shared gate · route, routed gate and up, shared gate and up · both downs, the weighted sum and the stream write |
//! | 4–10 | router and shared gate · route and group by expert · routed gate and up by expert, shared gate and up · both downs, the weighted sum and the stream write |
//!
//! This is the lane production Python decodes with (`MTPLX_QWEN4_MOE_COALESCED`, on by default there), and
//! switching it off costs Python about 4.5 ms a token: the largest single difference between the two engines.
//!
//! ## The text
//!
//! The Metal under `kernels/moe_grouped/` is what Python's own builders emit for the Optimized-Speed pack,
//! written by `rust/tools/parity/moe_grouped_ref.py`. Python generates one text per row count; within a family
//! they differ in a few integers, so a template here has `@ROWS@`-style holes ([`filled`]) and the tests check
//! that filling it gives Python's bytes, name, grid and threadgroup at every row count.
//!
//! The kernels have the pack's sizes compiled in, so [`GroupedMoe::new`] declines any other shape or packing
//! and the block keeps its stock path.
//!
//! The MTP head's block has another packing, 4-bit affine routed projections, and Python runs it fused one row at
//! a time. The port takes those one-row texts, and runs a call of more rows (lanes drafting together) with each
//! row alone.
//!
//! ## One-expert views
//!
//! The kernels index a whole expert stack (134 to 268 MB) but bind it as its first expert only. The view shares
//! the stack's buffer, so every expert is still addressable; what changes is MLX's accounting. MLX ends a
//! command buffer once the arrays bound to it pass 50 MB, so binding whole stacks would end one at every launch.
//!
//! ## Row stability
//!
//! A row's result can depend on the row count, because MLX's own one-row and many-row products differ in their
//! arithmetic and these kernels copy each. A greedy verify has to give what decoding its tokens one at a time
//! gives, so under [`RowStable`] Python leaves this lane for its stock block. The port stays in it: Python's
//! one-row text, reading its row from the grid's second axis ([`Step::each_row`]), runs every row of a call of
//! any width in the same three launches with the one-row arithmetic untouched.
//!
//! ## The write weights
//!
//! The hyper-connection read ends in `2 * sigmoid(..)`. The last launch can do that doubling itself
//! ([`Inject::Half`]), which saves the block one launch and moves no bit: doubling is exact.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::OnceLock;

use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput};
use mlx_rs::ops::concatenate;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{Array, Dtype, transforms};

use crate::moe_tables::{gate_table, silu_table};
use crate::{Error, Lut4Switch, QuantizedLinear, QuantizedSwitch, Result, RowStable};

/// Model width.
pub const HIDDEN: i32 = 2048;
/// Routed experts.
pub const EXPERTS: i32 = 256;
/// Inner width of a routed expert and of the shared one.
pub const INTER: i32 = 512;
/// Experts a row routes to.
pub const TOP_K: i32 = 8;
/// Hyper-connection streams.
pub const STREAMS: i32 = 4;
/// The most rows Python's launches take together; wider calls keep the stock block, except under [`RowStable`].
pub const MAX_ROWS: i32 = 10;
/// The most rows whose routing folds into the gate and up launch.
const FOLD_MAX_ROWS: i32 = 3;

/// `MTPLX_QWEN4_MOE_COALESCED`, the switch Python reads for the same lane.
const SWITCH: &str = "MTPLX_QWEN4_MOE_COALESCED";

static SWITCHED: OnceLock<bool> = OnceLock::new();

thread_local! {
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// A thread's choice of the fused lane, in place of the `MTPLX_QWEN4_MOE_COALESCED` switch.
///
/// Only graph building reads it. It lets one loaded model run both arms, and lets a forward whose observer
/// needs the block's inner values (the router, the routed outputs) build the stock block, which has them.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct FusedExperts {
    previous: Option<bool>,
}

impl FusedExperts {
    /// Run expert blocks fused (`true`) or stock (`false`) until the guard drops.
    pub fn force(on: bool) -> Self {
        Self {
            previous: FORCED.replace(Some(on)),
        }
    }

    /// Whether the lane is on for this thread: the guard's choice, else the switch.
    #[must_use]
    pub fn enabled() -> bool {
        FORCED.get().unwrap_or_else(Self::switched_on)
    }

    /// Whether the switch has the lane on, which is also whether blocks lay their weights out for it at load.
    #[must_use]
    pub fn switched_on() -> bool {
        *SWITCHED.get_or_init(|| on_unless_off(std::env::var(SWITCH).ok().as_deref()))
    }
}

impl Drop for FusedExperts {
    fn drop(&mut self) {
        FORCED.set(self.previous);
    }
}

/// Python's reading of the switch: on unless the value plainly says off.
fn on_unless_off(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|value| value.trim().to_lowercase()).as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

/// One launch of the lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Step {
    /// The router's logits and the shared expert's gate logit.
    RouteLogits,
    /// Softmax, top-k, renorm, routed `silu(gate) * up` and the shared expert's, for up to three rows.
    Folded,
    /// Softmax, top-k, renorm and the grouping of (row, expert) pairs by expert.
    RouteTail,
    /// Routed `silu(gate) * up` by expert, and the shared expert's.
    GroupedGlu,
    /// Both down projections, the weighted sum, the gated shared output and the stream write, for a `lut4_lm`
    /// routed down projection.
    DownLut4,
    /// [`Step::DownLut4`] for an 8-bit affine routed down projection.
    DownAffine8,
    /// [`Step::Folded`] for 4-bit affine routed projections, one row at a time.
    FoldedAffine4,
    /// [`Step::DownLut4`] for a 4-bit affine routed down projection, one row at a time.
    DownAffine4,
}

/// How a call's rows are computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Rows {
    /// All at once, by Python's launches for this many rows.
    Together(i32),
    /// Each as a one-row call computes it: Python's one-row launches, run over this many rows ([`each_row`]).
    Alone(i32),
}

impl Rows {
    const fn count(self) -> i32 {
        match self {
            Self::Together(rows) | Self::Alone(rows) => rows,
        }
    }

    /// The row count compiled into the kernels.
    const fn compiled(self) -> i32 {
        match self {
            Self::Together(rows) => rows,
            Self::Alone(_) => 1,
        }
    }
}

/// The per-stream write weights of a hyper-connection read, `2 * sigmoid(..)`.
#[derive(Debug, Clone, Copy)]
pub enum Inject<'a> {
    /// The weights.
    Whole(&'a Array),
    /// The sigmoid alone. The last launch doubles it, which is exact.
    Half(&'a Array),
}

impl Inject<'_> {
    const fn array(&self) -> &Array {
        match self {
            Self::Whole(array) | Self::Half(array) => array,
        }
    }
}

/// A kernel's text and signature, before its row count is filled in.
struct Text {
    name: &'static str,
    header: &'static str,
    body: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
}

macro_rules! text {
    ($stem:literal, $name:literal, $inputs:expr, $outputs:expr) => {
        Text {
            name: $name,
            header: include_str!(concat!("kernels/moe_grouped/", $stem, "_header.metal")),
            body: include_str!(concat!("kernels/moe_grouped/", $stem, ".metal")),
            inputs: $inputs,
            outputs: $outputs,
        }
    };
}

const LOGITS_IN: &[&str] = &[
    "x",
    "router_weights",
    "router_scales",
    "router_biases",
    "gate_weights",
    "gate_scales",
    "gate_biases",
];
const LOGITS_OUT: &[&str] = &["logits", "shared_logits"];
const FOLDED_IN: &[&str] = &[
    "value",
    "logits",
    "weights",
    "scales",
    "silu_table",
    "gu_signs",
    "shared_logits",
    "shared_gu_w",
    "shared_gu_s",
    "shared_gu_b",
    "gate_table",
];
const FOLDED_AFFINE4_IN: &[&str] = &[
    "value",
    "logits",
    "weights",
    "scales",
    "biases",
    "silu_table",
    "shared_logits",
    "shared_gu_w",
    "shared_gu_s",
    "shared_gu_b",
    "gate_table",
];
const FOLDED_OUT: &[&str] = &[
    "routed_h",
    "expert_ids",
    "route_scores",
    "shared_h",
    "shared_factor",
];
const TAIL_IN: &[&str] = &["logits", "shared_logits", "gate_table"];
const TAIL_OUT: &[&str] = &[
    "expert_ids",
    "route_scores",
    "shared_factor",
    "unique_experts",
    "pair_offsets",
    "pair_indices",
    "num_unique",
];
const GLU_IN: &[&str] = &[
    "value",
    "weights",
    "scales",
    "unique_experts",
    "pair_offsets",
    "pair_indices",
    "num_unique",
    "silu_table",
    "gu_signs",
    "shared_gu_w",
    "shared_gu_s",
    "shared_gu_b",
];
const GLU_OUT: &[&str] = &["routed_h", "shared_h"];
const DOWN_LUT4_IN: &[&str] = &[
    "routed_h",
    "weights",
    "scales",
    "expert_ids",
    "route_scores",
    "down_signs",
    "shared_h",
    "shared_w",
    "shared_s",
    "shared_b",
    "shared_factor",
    "hyper",
    "inject",
];
const DOWN_AFFINE_IN: &[&str] = &[
    "routed_h",
    "weights",
    "scales",
    "biases",
    "expert_ids",
    "route_scores",
    "shared_h",
    "shared_w",
    "shared_s",
    "shared_b",
    "shared_factor",
    "hyper",
    "inject",
];
const DOWN_OUT: &[&str] = &["output"];

static LOGITS_ONE: Text = text!(
    "route_logits_one",
    "mtplx_moe_grouped_rlog_m1_h2048_e256_rb8g64_sg8g64",
    LOGITS_IN,
    LOGITS_OUT
);
static LOGITS_ROWS: Text = text!(
    "route_logits_rows",
    "mtplx_moe_grouped_rlog_r@ROWS@_h2048_e256_rb8g64_sg8g64",
    LOGITS_IN,
    LOGITS_OUT
);
static FOLDED_ONE: Text = text!(
    "folded_one",
    "mtplx_moe_folded_rglu_fast_m1_h2048_i512_e256_k8_n1_b4g32_lm4_h32_sg_sf16_sh_si512_sb8g64_sp_st",
    FOLDED_IN,
    FOLDED_OUT
);
static FOLDED_ROWS: Text = text!(
    "folded_rows",
    "mtplx_moe_folded_rglu_fast_m@ROWS@_h2048_i512_e256_k8_n1_b4g32_lm4_h32_sg_sf16_sh_si512_sb8g64_sp_st",
    FOLDED_IN,
    FOLDED_OUT
);
static FOLDED_AFFINE4: Text = text!(
    "folded_affine4_one",
    "mtplx_moe_folded_rglu_fast_m1_h2048_i512_e256_k8_n1_b4g32_sh_si512_sb8g64_sp_st",
    FOLDED_AFFINE4_IN,
    FOLDED_OUT
);
static TAIL: Text = text!(
    "route_tail",
    "mtplx_moe_grouped_route_tailbm_sh_m@ROWS@_e256_k8_n1",
    TAIL_IN,
    TAIL_OUT
);
static TAIL_WIDE: Text = text!(
    "route_tail_wide",
    "mtplx_moe_grouped_route_tail1sg_sh_m@ROWS@_e256_k8_n1",
    TAIL_IN,
    TAIL_OUT
);
static GLU: Text = text!(
    "grouped_glu",
    "mtplx_moe_grouped_glu_fast_m@ROWS@_h2048_i512_k8_b4g32_lm4_h32_sg_sf16_sh_si512_sb8g64_sp_st",
    GLU_IN,
    GLU_OUT
);
static DOWN_LUT4_ONE: Text = text!(
    "fused_down_lut4_one",
    "mtplx_moe_fused_down_res4_m1_h2048_i512_k8_b4g32_lm4_h32_sg_sf16_si512_sb8g64_st",
    DOWN_LUT4_IN,
    DOWN_OUT
);
static DOWN_LUT4_ROWS: Text = text!(
    "fused_down_lut4_rows",
    "mtplx_moe_fused_down_res4_mw_h2048_i512_k8_b4g32_lm4_h32_sg_sf16_si512_sb8g64_st",
    DOWN_LUT4_IN,
    DOWN_OUT
);
static DOWN_AFFINE8_ONE: Text = text!(
    "fused_down_affine8_one",
    "mtplx_moe_fused_down_res4_m1_h2048_i512_k8_b8g64_si512_sb8g64_st",
    DOWN_AFFINE_IN,
    DOWN_OUT
);
static DOWN_AFFINE8_ROWS: Text = text!(
    "fused_down_affine8_rows",
    "mtplx_moe_fused_down_res4_mw_h2048_i512_k8_b8g64_si512_sb8g64_st",
    DOWN_AFFINE_IN,
    DOWN_OUT
);
static DOWN_AFFINE4: Text = text!(
    "fused_down_affine4_one",
    "mtplx_moe_fused_down_res4_m1_h2048_i512_k8_b4g32_si512_sb8g64_st",
    DOWN_AFFINE_IN,
    DOWN_OUT
);

/// `template` with its holes filled for `rows` rows, as `moe_grouped_ref.py`'s `HOLES` defines them.
fn filled(template: &str, rows: i32) -> String {
    let lanes = if rows == 3 { 32 } else { 8 * rows.min(4) };
    let holes = [
        ("@ROWS@", rows),
        ("@PAIRS@", rows * TOP_K),
        ("@SPLITS@", rows * 2),
        ("@CHUNK@", rows.min(8)),
        ("@VECS@", (rows + rows.min(4) - 1) / rows.min(4)),
        ("@LANES@", lanes),
        ("@PER_SG@", 32 / lanes),
    ];
    holes
        .iter()
        .fold(template.to_owned(), |text, (hole, value)| {
            text.replace(hole, &value.to_string())
        })
}

/// What turns Python's one-row text into one that runs over the grid's rows: the row it works on, and that row's
/// offset wherever the text reads or writes row 0. The arithmetic stays Python's, so each row comes out as its
/// one-row call does.
const EACH_LOGITS: &[(&str, &str)] = &[
    (
        "const uint blk = threadgroup_position_in_grid.x;",
        "const uint blk = threadgroup_position_in_grid.x;\n        const uint row = threadgroup_position_in_grid.y;",
    ),
    ("x_p = x + lane * 4u;", "x_p = x + row * 2048u + lane * 4u;"),
    ("x_p = x + lane * 8u;", "x_p = x + row * 2048u + lane * 8u;"),
    ("shared_logits[0] =", "shared_logits[row] ="),
    ("logits[row0] =", "logits[row * 256u + row0] ="),
    ("logits[row1] =", "logits[row * 256u + row1] ="),
];
/// Each row has four rows of threadgroups: two halves of its top 8, then its shared expert's two.
const EACH_FOLDED: &[(&str, &str)] = &[
    (
        "const uint y_id = threadgroup_position_in_grid.y;",
        "const uint row = threadgroup_position_in_grid.y / 4u;\n    const uint y_id = threadgroup_position_in_grid.y % 4u;",
    ),
    ("const uint row = y_id / SPLITS;", ""),
    (
        "sx_p = value + lane * 8u;",
        "sx_p = value + row * HIDDEN + lane * 8u;",
    ),
    ("shared_h[scol0] ", "shared_h[row * INTER + scol0] "),
    (
        "shared_h[scol0 + 1u] ",
        "shared_h[row * INTER + scol0 + 1u] ",
    ),
];
const EACH_DOWN: &[(&str, &str)] = &[(
    "sx_p = shared_h + lane * 8u;",
    "sx_p = shared_h + row * INTER + lane * 8u;",
)];
/// The last launch taking [`Inject::Half`].
const HALF: &[(&str, &str)] = &[(
    "float(inject[row * 4u + stream])",
    "(2.0f * float(inject[row * 4u + stream]))",
)];

/// `text` with each of `edits` made. Each must apply at one place exactly: the text is Python's, and one that
/// moved must fail here rather than compute something else.
fn edited(text: String, edits: &[(&str, &str)]) -> Result<String> {
    edits
        .iter()
        .try_fold(text, |text, (from, to)| match text.matches(from).count() {
            1 => Ok(text.replacen(from, to, 1)),
            count => Err(Error::Format(format!(
                "a fused expert kernel has {from:?} {count} times"
            ))),
        })
}

/// One kernel: a launch, the rows compiled into it (`None`: any, each alone) and whether it doubles the write
/// weights.
type Key = (Step, Option<i32>, bool);

impl Step {
    /// The edits that make this launch's one-row text run each of many rows.
    const fn each_row(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::RouteLogits => EACH_LOGITS,
            Self::Folded | Self::FoldedAffine4 => EACH_FOLDED,
            Self::DownLut4 | Self::DownAffine8 | Self::DownAffine4 => EACH_DOWN,
            // One row never takes these.
            Self::RouteTail | Self::GroupedGlu => &[],
        }
    }

    fn text(self, rows: i32) -> &'static Text {
        match (self, rows) {
            (Self::RouteLogits, 1) => &LOGITS_ONE,
            (Self::RouteLogits, _) => &LOGITS_ROWS,
            (Self::Folded, 1) => &FOLDED_ONE,
            (Self::Folded, _) => &FOLDED_ROWS,
            (Self::RouteTail, ..=8) => &TAIL,
            (Self::RouteTail, _) => &TAIL_WIDE,
            (Self::GroupedGlu, _) => &GLU,
            (Self::DownLut4, 1) => &DOWN_LUT4_ONE,
            (Self::DownLut4, _) => &DOWN_LUT4_ROWS,
            (Self::DownAffine8, 1) => &DOWN_AFFINE8_ONE,
            (Self::DownAffine8, _) => &DOWN_AFFINE8_ROWS,
            (Self::FoldedAffine4, _) => &FOLDED_AFFINE4,
            (Self::DownAffine4, _) => &DOWN_AFFINE4,
        }
    }

    /// The grid and threadgroup Python launches this kernel with.
    fn threads(self, rows: i32) -> ((i32, i32, i32), (i32, i32, i32)) {
        match self {
            // One simdgroup a threadgroup: two output rows to each up to two input rows, else one.
            Self::RouteLogits => {
                let outputs = EXPERTS + 1;
                let groups = if rows <= 2 {
                    (outputs + 1) / 2
                } else {
                    outputs
                };
                ((groups * 32, 1, 1), (32, 1, 1))
            }
            // 64 column tiles by two halves of the top 8 a row, then the shared expert's tiles.
            Self::Folded | Self::FoldedAffine4 => {
                let shared = if rows == 1 { 2 } else { 1 };
                ((INTER / 8 * 128, rows * 2 + shared, 1), (128, 1, 1))
            }
            Self::RouteTail => {
                let width = if rows <= 8 { 256 } else { rows * 32 };
                ((width, 1, 1), (width, 1, 1))
            }
            Self::GroupedGlu => ((INTER / 8 * 128, rows * TOP_K + 1, 1), (128, 1, 1)),
            // Four simdgroups of routed experts and one of the shared, four columns a threadgroup.
            Self::DownLut4 | Self::DownAffine8 | Self::DownAffine4 => {
                ((HIDDEN / 4 * 160, rows, 1), (160, 1, 1))
            }
        }
    }

    /// The grid and threadgroup of a call: Python's, or its one-row launch repeated down the grid's rows.
    fn grid(self, rows: Rows) -> ((i32, i32, i32), (i32, i32, i32)) {
        let ((x, y, z), threadgroup) = self.threads(rows.compiled());
        match rows {
            Rows::Together(_) => ((x, y, z), threadgroup),
            Rows::Alone(rows) => ((x, y * rows, z), threadgroup),
        }
    }

    /// The census name of this launch.
    const fn site(self) -> &'static str {
        match self {
            Self::RouteLogits => "moe_grouped.route_logits",
            Self::Folded | Self::FoldedAffine4 => "moe_grouped.folded",
            Self::RouteTail => "moe_grouped.route_tail",
            Self::GroupedGlu => "moe_grouped.glu",
            Self::DownLut4 | Self::DownAffine8 | Self::DownAffine4 => "moe_grouped.down",
        }
    }
}

thread_local! {
    /// The kernels built so far. They are not `Send`; the engine runs every forward on one thread.
    static KERNELS: RefCell<HashMap<Key, MetalKernel>> = RefCell::new(HashMap::new());
}

fn build((step, compiled, half): Key) -> Result<MetalKernel> {
    let rows = compiled.unwrap_or(1);
    let text = step.text(rows);
    let (mut name, mut body) = (filled(text.name, rows), filled(text.body, rows));
    if compiled.is_none() {
        name += "_each";
        body = edited(body, step.each_row())?;
    }
    if half {
        name += "_half";
        body = edited(body, HALF)?;
    }
    Ok(MetalKernel::new(
        &name,
        text.inputs,
        text.outputs,
        &body,
        MetalKernelOptions {
            header: filled(text.header, rows),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

fn output(shape: &[i32], dtype: Dtype) -> MetalKernelOutput {
    MetalKernelOutput {
        shape: shape.to_vec(),
        dtype,
    }
}

/// Run `step` over `rows` and return its `N` outputs. `half` is for the last launch: its write weights are
/// [`Inject::Half`].
fn launch<const N: usize>(
    step: Step,
    rows: Rows,
    half: bool,
    inputs: &[&Array],
    outputs: &[MetalKernelOutput; N],
) -> Result<[Array; N]> {
    crate::launches::note(step.site());
    let (grid, threadgroup) = step.grid(rows);
    let key = match rows {
        Rows::Together(rows) => (step, Some(rows), half),
        Rows::Alone(_) => (step, None, half),
    };
    let got = KERNELS.with(|cells| {
        let mut cells = cells.borrow_mut();
        let kernel = match cells.entry(key) {
            std::collections::hash_map::Entry::Occupied(slot) => slot.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => slot.insert(build(key)?),
        };
        // SAFETY: this is Python's launch of the same text at the same grid, or its one-row launch with each row
        // of the grid at that row's offsets, over outputs of as many rows. Every size the kernels index by is
        // compiled in, and `GroupedMoe::new` accepts only weights of those shapes and dtypes in row-major
        // storage, with the expert stacks bound as views of buffers that hold all `EXPERTS` experts and expert
        // indices taken from a top-k over `EXPERTS` logits. `GroupedMoe::serves` checks the activations. Each
        // output element is written once; the tests compare every output with Python's.
        unsafe {
            kernel.apply(
                inputs,
                outputs,
                grid,
                threadgroup,
                MetalKernelApplyOptions::default(),
            )
        }
        .map_err(Error::from)
    })?;
    <[Array; N]>::try_from(got)
        .map_err(|got| Error::Format(format!("{}: {} outputs, not {N}", step.site(), got.len())))
}

/// Whether `array` is stored row-major without gaps, so a view of its first expert addresses the rest.
fn row_major(array: &Array) -> bool {
    let mut stride = 1_usize;
    array
        .shape()
        .iter()
        .zip(array.strides())
        .rev()
        .all(|(&size, &got)| {
            let fits = size == 1 || got == stride;
            stride *= usize::try_from(size).unwrap_or(0);
            fits
        })
}

/// The routed down projection a block has.
#[derive(Debug, Clone, Copy)]
pub enum Down<'a> {
    /// `lut4_lm`, 4-bit codes in groups of 32, its input rotated in blocks of 32 with signs.
    Lut4(&'a Lut4Switch),
    /// Affine, 8-bit in groups of 64, or 4-bit in groups of 32 beside [`GateUp::Affine`].
    Affine(&'a QuantizedSwitch),
}

/// The routed gate and up projections a block has.
#[derive(Debug, Clone, Copy)]
pub enum GateUp<'a> {
    /// `lut4_lm`, one `[gate | up]` stack ([`Lut4Switch::paired_from`]).
    Lut4(&'a Lut4Switch),
    /// Affine, 4-bit in groups of 32.
    Affine {
        /// `switch_mlp.gate_proj`.
        gate: &'a QuantizedSwitch,
        /// `switch_mlp.up_proj`.
        up: &'a QuantizedSwitch,
    },
}

/// The weights of one expert block.
#[derive(Debug, Clone, Copy)]
pub struct Parts<'a> {
    /// The router, `gate`.
    pub router: &'a QuantizedLinear,
    /// `shared_expert.gate_proj`.
    pub shared_gate: &'a QuantizedLinear,
    /// `shared_expert.up_proj`.
    pub shared_up: &'a QuantizedLinear,
    /// `shared_expert.down_proj`.
    pub shared_down: &'a QuantizedLinear,
    /// `shared_expert_gate`.
    pub shared_expert_gate: &'a QuantizedLinear,
    /// The routed gate and up.
    pub gate_up: GateUp<'a>,
    /// The routed down projection.
    pub down: Down<'a>,
}

/// An affine weight as the kernels bind it.
struct Pack {
    weight: Array,
    scales: Array,
    biases: Array,
}

impl Pack {
    fn of(linear: &QuantizedLinear) -> Self {
        Self {
            weight: linear.weight.clone(),
            scales: linear.scales.clone(),
            biases: linear.biases.clone(),
        }
    }

    /// The first expert of an affine stack ([`one_expert_view`]).
    fn one_expert(stack: &QuantizedSwitch) -> Result<Self> {
        Ok(Self {
            weight: one_expert_view(&stack.weight)?,
            scales: one_expert_view(&stack.scales)?,
            biases: one_expert_view(&stack.biases)?,
        })
    }

    const fn arrays(&self) -> [&Array; 3] {
        [&self.weight, &self.scales, &self.biases]
    }
}

/// A routed projection's arrays, its stacks as one-expert views.
enum Routes {
    Lut4 {
        weight: Array,
        scales: Array,
        signs: Array,
    },
    Affine8(Pack),
    Affine4(Pack),
}

impl Routes {
    fn lut4(stack: &Lut4Switch) -> Result<Self> {
        Ok(Self::Lut4 {
            weight: one_expert_view(&stack.weight)?,
            scales: one_expert_view(&stack.scales)?,
            signs: stack
                .signs
                .clone()
                .ok_or_else(|| Error::Format("a rotated lut4_lm stack without signs".into()))?,
        })
    }

    const fn arrays(&self) -> [&Array; 3] {
        match self {
            Self::Lut4 {
                weight,
                scales,
                signs,
            } => [weight, scales, signs],
            Self::Affine8(pack) | Self::Affine4(pack) => pack.arrays(),
        }
    }
}

/// One expert block's weights, laid out for the fused launches.
pub struct GroupedMoe {
    router: Pack,
    shared_expert_gate: Pack,
    shared_gate_up: Pack,
    shared_down: Pack,
    /// The routed `[gate | up]`.
    gate_up: Routes,
    down: Routes,
    silu: Array,
    gate: Array,
}

/// Whether `linear` is 8-bit in groups of 64, bf16, `outputs` by `inputs`.
fn is_q8(linear: &QuantizedLinear, outputs: i32, inputs: i32) -> bool {
    linear.bits == 8
        && linear.group_size == 64
        && linear.weight.dtype() == Dtype::Uint32
        && linear.weight.shape() == [outputs, inputs / 4]
        && [&linear.scales, &linear.biases]
            .iter()
            .all(|a| a.dtype() == Dtype::Bfloat16 && a.shape() == [outputs, inputs / 64])
}

/// Whether `stack` holds `EXPERTS` rotated `lut4_lm` projections of `outputs` by `inputs`, with f16 scales.
fn is_lut4(stack: &Lut4Switch, outputs: i32, inputs: i32) -> bool {
    stack.group_size == 32
        && stack.hadamard_block == 32
        && stack.weight.dtype() == Dtype::Uint32
        && stack.weight.shape() == [EXPERTS, outputs, inputs / 8]
        && stack.scales.dtype() == Dtype::Float16
        && stack.scales.shape() == [EXPERTS, outputs, inputs / 32]
        && stack
            .signs
            .as_ref()
            .is_some_and(|s| s.dtype() == Dtype::Int8 && s.shape() == [inputs])
}

/// Whether `stack` holds `EXPERTS` affine projections of `outputs` by `inputs`: 8-bit in groups of 64 or 4-bit in
/// groups of 32, with bf16 scales.
fn is_affine(stack: &QuantizedSwitch, bits: i32, outputs: i32, inputs: i32) -> bool {
    let group = 8 * bits;
    stack.bits == bits
        && stack.group_size == group
        && stack.weight.dtype() == Dtype::Uint32
        && stack.weight.shape() == [EXPERTS, outputs, inputs * bits / 32]
        && [&stack.scales, &stack.biases].iter().all(|a| {
            a.dtype() == Dtype::Bfloat16 && a.shape() == [EXPERTS, outputs, inputs / group]
        })
}

impl Parts<'_> {
    /// Whether these are the Optimized-Speed pack's shapes and packings, which the kernels have compiled in.
    fn served(&self) -> bool {
        let routed = match (self.gate_up, self.down) {
            (GateUp::Lut4(gate_up), down) => {
                gate_up.paired
                    && is_lut4(gate_up, 2 * INTER, HIDDEN)
                    && match down {
                        Down::Lut4(stack) => is_lut4(stack, HIDDEN, INTER) && !stack.paired,
                        Down::Affine(stack) => is_affine(stack, 8, HIDDEN, INTER),
                    }
            }
            (GateUp::Affine { gate, up }, Down::Affine(down)) => {
                is_affine(gate, 4, INTER, HIDDEN)
                    && is_affine(up, 4, INTER, HIDDEN)
                    && is_affine(down, 4, HIDDEN, INTER)
            }
            (GateUp::Affine { .. }, Down::Lut4(_)) => false,
        };
        routed
            && is_q8(self.router, EXPERTS, HIDDEN)
            && is_q8(self.shared_expert_gate, 1, HIDDEN)
            && is_q8(self.shared_gate, INTER, HIDDEN)
            && is_q8(self.shared_up, INTER, HIDDEN)
            && is_q8(self.shared_down, HIDDEN, INTER)
    }
}

/// The first expert of a stack, sharing the stack's buffer (Python's `one_expert_view`).
fn one_expert_view(stack: &Array) -> Result<Array> {
    stack.eval()?;
    if !row_major(stack) {
        return Err(Error::Format(format!(
            "an expert stack of {:?} with strides {:?} is not row-major",
            stack.shape(),
            stack.strides()
        )));
    }
    Ok(stack.index(..1))
}

impl GroupedMoe {
    /// Lay `parts` out for the fused launches, or `None` when the kernels do not serve their shapes or
    /// packings. The routed stacks are shared, not copied, except an affine gate and up, which are joined into
    /// one stack (0.3 GB; only the MTP head's block has them). The shared expert's gate and up are joined into
    /// one `[gate | up]` weight (2 MB a block).
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot evaluate the weights or the activation tables.
    pub fn new(parts: &Parts<'_>) -> Result<Option<Self>> {
        if !parts.served() {
            return Ok(None);
        }
        let joined = |of: fn(&QuantizedLinear) -> &Array| -> Result<Array> {
            Ok(concatenate(
                &[of(parts.shared_gate), of(parts.shared_up)],
                0,
            )?)
        };
        let shared_gate_up = Pack {
            weight: joined(|p| &p.weight)?,
            scales: joined(|p| &p.scales)?,
            biases: joined(|p| &p.biases)?,
        };
        let gate_up = match parts.gate_up {
            GateUp::Lut4(stack) => Routes::lut4(stack)?,
            GateUp::Affine { gate, up } => Routes::Affine4(Pack::one_expert(&QuantizedSwitch {
                weight: concatenate(&[&gate.weight, &up.weight], 1)?,
                scales: concatenate(&[&gate.scales, &up.scales], 1)?,
                biases: concatenate(&[&gate.biases, &up.biases], 1)?,
                ..*gate
            })?),
        };
        let down = match parts.down {
            Down::Lut4(stack) => Routes::lut4(stack)?,
            Down::Affine(stack) if stack.bits == 4 => Routes::Affine4(Pack::one_expert(stack)?),
            Down::Affine(stack) => Routes::Affine8(Pack::one_expert(stack)?),
        };
        let lane = Self {
            router: Pack::of(parts.router),
            shared_expert_gate: Pack::of(parts.shared_expert_gate),
            shared_gate_up,
            shared_down: Pack::of(parts.shared_down),
            gate_up,
            down,
            silu: silu_table(Dtype::Bfloat16)?,
            gate: gate_table(Dtype::Bfloat16, true)?,
        };
        transforms::eval(lane.arrays())?;
        Ok(Some(lane))
    }

    /// The arrays the launches read beside a call's.
    #[must_use]
    pub fn arrays(&self) -> Vec<&Array> {
        [
            &self.router,
            &self.shared_expert_gate,
            &self.shared_gate_up,
            &self.shared_down,
        ]
        .into_iter()
        .flat_map(Pack::arrays)
        .chain(self.gate_up.arrays())
        .chain(self.down.arrays())
        .chain([&self.silu, &self.gate])
        .collect()
    }

    /// Whether every call runs its rows alone, whatever [`RowStable`] says: Python has only one-row launches for
    /// this packing.
    const fn one_row(&self) -> bool {
        matches!(self.gate_up, Routes::Affine4(_))
    }

    /// Whether the launches serve a block input `x` (`[.., HIDDEN]`), the streams it was read from
    /// (`[.., STREAMS * HIDDEN]`) and their write weights (`[.., STREAMS]`): bf16, one to [`MAX_ROWS`] rows.
    /// Under [`RowStable`] any number of rows, since each runs as a call of its own would.
    #[must_use]
    pub fn serves(&self, x: &Array, streams: &Array, inject: &Array) -> bool {
        let Some((&HIDDEN, lead)) = x.shape().split_last() else {
            return false;
        };
        let rows: i32 = lead.iter().product();
        let fits = |a: &Array, width: i32| {
            a.dtype() == Dtype::Bfloat16 && a.shape().split_last() == Some((&width, lead))
        };
        rows >= 1
            && (rows <= MAX_ROWS || RowStable::active())
            && x.dtype() == Dtype::Bfloat16
            && fits(streams, STREAMS * HIDDEN)
            && fits(inject, STREAMS)
    }

    /// The expert block of `x`, written into `streams` with the per-stream weights `inject`: Python's
    /// `moe_grouped_verify.forward(block, x, hyper, inject)`. The arguments must be ones
    /// [`GroupedMoe::serves`] accepts. Under [`RowStable`] each row comes out as its one-row call does.
    ///
    /// # Errors
    ///
    /// Fails when the arguments are not served, or when MLX fails.
    pub fn write(&self, x: &Array, streams: &Array, inject: Inject<'_>) -> Result<Array> {
        if !self.serves(x, streams, inject.array()) {
            return Err(Error::Format(format!(
                "the fused expert launches do not serve {:?} {:?} into {:?} by {:?}",
                x.shape(),
                x.dtype(),
                streams.shape(),
                inject.array().shape()
            )));
        }
        let rows: i32 = x.shape().iter().product::<i32>() / HIDDEN;
        let rows = if rows > 1 && (self.one_row() || RowStable::active()) {
            Rows::Alone(rows)
        } else {
            Rows::Together(rows)
        };
        self.run([x, streams], inject, rows, &mut |_, _| {})
    }

    /// The launches for `rows`, handing `observe` each output under Python's name for it.
    fn run(
        &self,
        [x, streams]: [&Array; 2],
        inject: Inject<'_>,
        rows: Rows,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Array> {
        let bf16 = Dtype::Bfloat16;
        let half = matches!(inject, Inject::Half(_));
        let inject = inject.array();
        let [router_w, router_s, router_b] = self.router.arrays();
        let [gate_w, gate_s, gate_b] = self.shared_expert_gate.arrays();
        let [logits, shared_logits] = launch(
            Step::RouteLogits,
            rows,
            false,
            &[x, router_w, router_s, router_b, gate_w, gate_s, gate_b],
            &[
                output(&[rows.count(), EXPERTS], bf16),
                output(&[rows.count()], bf16),
            ],
        )?;
        let routed = match rows {
            Rows::Together(together) if together > FOLD_MAX_ROWS => {
                self.grouped(x, &logits, &shared_logits, together)?
            }
            _ => self.folded(x, &logits, &shared_logits, rows)?,
        };
        let [shared_w, shared_s, shared_b] = self.shared_down.arrays();
        let Routed {
            hidden,
            expert_ids,
            scores,
            shared_hidden,
            shared_factor,
        } = &routed;
        for (name, array) in [
            ("logits", &logits),
            ("shared_logits", &shared_logits),
            ("expert_ids", expert_ids),
            ("route_scores", scores),
            ("shared_factor", shared_factor),
            ("routed_h", hidden),
            ("shared_h", shared_hidden),
        ] {
            observe(name, array);
        }
        let [w, s, last] = self.down.arrays();
        // The signs go after the routing, the biases before it.
        let (step, routing) = match &self.down {
            Routes::Lut4 { .. } => (Step::DownLut4, [expert_ids, scores, last]),
            Routes::Affine8(_) => (Step::DownAffine8, [last, expert_ids, scores]),
            Routes::Affine4(_) => (Step::DownAffine4, [last, expert_ids, scores]),
        };
        let [first, second, third] = routing;
        let [written] = launch(
            step,
            rows,
            half,
            &[
                hidden,
                w,
                s,
                first,
                second,
                third,
                shared_hidden,
                shared_w,
                shared_s,
                shared_b,
                shared_factor,
                streams,
                inject,
            ],
            &[output(streams.shape(), bf16)],
        )?;
        observe("output", &written);
        Ok(written)
    }

    /// Up to three rows together, or any number alone: routing folded into the gate and up launch.
    fn folded(
        &self,
        x: &Array,
        logits: &Array,
        shared_logits: &Array,
        rows: Rows,
    ) -> Result<Routed> {
        let (bf16, count) = (Dtype::Bfloat16, rows.count());
        let [weight, scales, last] = self.gate_up.arrays();
        // The signs go after the table, the biases before it.
        let (step, [first, second]) = match &self.gate_up {
            Routes::Lut4 { .. } => (Step::Folded, [&self.silu, last]),
            Routes::Affine8(_) | Routes::Affine4(_) => (Step::FoldedAffine4, [last, &self.silu]),
        };
        let [shared_w, shared_s, shared_b] = self.shared_gate_up.arrays();
        let [hidden, expert_ids, scores, shared_hidden, shared_factor] = launch(
            step,
            rows,
            false,
            &[
                x,
                logits,
                weight,
                scales,
                first,
                second,
                shared_logits,
                shared_w,
                shared_s,
                shared_b,
                &self.gate,
            ],
            &[
                output(&[count, TOP_K, INTER], bf16),
                output(&[count, TOP_K], Dtype::Uint32),
                output(&[count, TOP_K], bf16),
                output(&[count, INTER], bf16),
                output(&[count], bf16),
            ],
        )?;
        Ok(Routed {
            hidden,
            expert_ids,
            scores,
            shared_hidden,
            shared_factor,
        })
    }

    /// Four rows and more: routing and grouping, then gate and up expert by expert.
    fn grouped(
        &self,
        x: &Array,
        logits: &Array,
        shared_logits: &Array,
        rows: i32,
    ) -> Result<Routed> {
        let (bf16, u32) = (Dtype::Bfloat16, Dtype::Uint32);
        let pairs = rows * TOP_K;
        let [
            expert_ids,
            scores,
            shared_factor,
            unique,
            offsets,
            indices,
            count,
        ] = launch(
            Step::RouteTail,
            Rows::Together(rows),
            false,
            &[logits, shared_logits, &self.gate],
            &[
                output(&[rows, TOP_K], u32),
                output(&[rows, TOP_K], bf16),
                output(&[rows], bf16),
                output(&[pairs], u32),
                output(&[pairs + 1], u32),
                output(&[pairs], u32),
                output(&[1], u32),
            ],
        )?;
        let [weight, scales, signs] = self.gate_up.arrays();
        let [shared_w, shared_s, shared_b] = self.shared_gate_up.arrays();
        let [hidden, shared_hidden] = launch(
            Step::GroupedGlu,
            Rows::Together(rows),
            false,
            &[
                x, weight, scales, &unique, &offsets, &indices, &count, &self.silu, signs,
                shared_w, shared_s, shared_b,
            ],
            &[
                output(&[rows, TOP_K, INTER], bf16),
                output(&[rows, INTER], bf16),
            ],
        )?;
        Ok(Routed {
            hidden,
            expert_ids,
            scores,
            shared_hidden,
            shared_factor,
        })
    }
}

/// What the launches before the last hand it.
struct Routed {
    /// `silu(gate) * up` of each routed pair, `[rows, TOP_K, INTER]`.
    hidden: Array,
    expert_ids: Array,
    scores: Array,
    /// The shared expert's `silu(gate) * up`, `[rows, INTER]`.
    shared_hidden: Array,
    /// The shared expert's gate after its sigmoid, `[rows]`.
    shared_factor: Array,
}

#[cfg(test)]
mod tests {
    use mlx_rs::ops::bitwise_or;
    use mlx_rs::random;
    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::*;
    use crate::Lut4Half;

    /// `moe-grouped-ref.json`, as `moe_grouped_ref.py` writes it.
    fn python() -> Value {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tools/parity/moe-grouped-ref.json"
        );
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        serde_json::from_str(&text).expect("moe-grouped-ref.json")
    }

    fn sha(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// The array's own bytes, row-major.
    fn digest(array: &Array) -> Result<String> {
        let flat = array.contiguous()?.reshape(&[-1])?;
        let bytes: Vec<u8> = if array.dtype() == Dtype::Uint32 {
            flat.eval()?;
            flat.as_slice::<u32>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        } else {
            let raw = flat.view_dtype(Dtype::Uint16)?;
            raw.eval()?;
            raw.as_slice::<u16>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect()
        };
        Ok(sha(&bytes))
    }

    /// The launches the recorder names, by the port's step.
    fn family(step: Step, rows: i32) -> String {
        let width = if rows == 1 { "one" } else { "rows" };
        match step {
            Step::RouteLogits => format!("route_logits_{width}"),
            Step::Folded => format!("folded_{width}"),
            Step::RouteTail if rows <= 8 => "route_tail".into(),
            Step::RouteTail => "route_tail_wide".into(),
            Step::GroupedGlu => "grouped_glu".into(),
            Step::DownLut4 => format!("fused_down_lut4_{width}"),
            Step::DownAffine8 => format!("fused_down_affine8_{width}"),
            Step::FoldedAffine4 => format!("folded_affine4_{width}"),
            Step::DownAffine4 => format!("fused_down_affine4_{width}"),
        }
    }

    fn steps(rows: i32) -> Vec<Step> {
        let mut steps = vec![Step::RouteLogits, Step::DownLut4, Step::DownAffine8];
        if rows <= FOLD_MAX_ROWS {
            steps.push(Step::Folded);
        } else {
            steps.extend([Step::RouteTail, Step::GroupedGlu]);
        }
        if rows == 1 {
            steps.extend([Step::FoldedAffine4, Step::DownAffine4]);
        }
        steps
    }

    /// Every launch at every row count is Python's: kernel name, header, body, inputs, outputs, grid and
    /// threadgroup. The recorder's table holds no launch this does not visit.
    #[test]
    fn every_launch_is_pythons() {
        let python = python();
        let mut seen = 0;
        for rows in 1..=MAX_ROWS {
            for step in steps(rows) {
                let want = &python["launches"][family(step, rows)][rows.to_string()];
                let (text, (grid, threadgroup)) = (step.text(rows), step.threads(rows));
                let what = format!("{step:?} at {rows} rows");
                assert_eq!(want["name"], filled(text.name, rows), "{what}: name");
                assert_eq!(
                    want["header"],
                    sha(filled(text.header, rows).as_bytes()),
                    "{what}: header"
                );
                assert_eq!(
                    want["source"],
                    sha(filled(text.body, rows).as_bytes()),
                    "{what}: body"
                );
                assert_eq!(
                    want["inputs"],
                    serde_json::json!(text.inputs),
                    "{what}: inputs"
                );
                assert_eq!(
                    want["outputs"],
                    serde_json::json!(text.outputs),
                    "{what}: outputs"
                );
                assert_eq!(want["grid"], serde_json::json!(grid), "{what}: grid");
                assert_eq!(
                    want["threadgroup"],
                    serde_json::json!(threadgroup),
                    "{what}: threadgroup"
                );
                seen += 1;
            }
        }
        let recorded: usize = python["launches"]
            .as_object()
            .expect("launches")
            .values()
            .map(|by_rows| by_rows.as_object().map_or(0, serde_json::Map::len))
            .sum();
        assert_eq!(seen, recorded, "launches recorded but not checked");
    }

    fn normal(shape: &[i32], seed: u64) -> Result<Array> {
        Ok(
            random::normal::<f32>(shape, None, None, &random::key(seed)?)?
                .as_dtype(Dtype::Bfloat16)?,
        )
    }

    fn words(shape: &[i32], seed: u64) -> Result<Array> {
        let half = |seed| random::randint::<_, u32>(0, 1 << 16, shape, &random::key(seed)?);
        let high = half(seed + 1)?.left_shift(Array::from_slice(&[16_u32], &[1]))?;
        Ok(bitwise_or(half(seed)?, high)?)
    }

    fn scales(shape: &[i32], seed: u64, dtype: Dtype, top: f32) -> Result<Array> {
        Ok(
            random::uniform::<_, f32>(top / 4.0, top, shape, &random::key(seed)?)?
                .as_dtype(dtype)?,
        )
    }

    fn signs(n: i32, seed: u64) -> Result<Array> {
        Ok(random::randint::<_, i32>(0, 2, &[n], &random::key(seed)?)?
            .multiply(Array::from_int(2))?
            .subtract(Array::from_int(1))?
            .as_dtype(Dtype::Int8)?)
    }

    /// An 8-bit pack in groups of 64, or a 4-bit one in groups of 32.
    fn affine(lead: &[i32], out: i32, inputs: i32, seed: u64, bits: i32) -> Result<[Array; 3]> {
        let shape = |last: i32| [lead, &[out, last]].concat();
        let (top, half) = if bits == 4 {
            (0.004, -8.0)
        } else {
            (0.0005, -128.0)
        };
        let s = scales(&shape(inputs / (8 * bits)), seed + 2, Dtype::Bfloat16, top)?;
        let b = s
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(half))?
            .as_dtype(Dtype::Bfloat16)?;
        Ok([words(&shape(inputs * bits / 32), seed)?, s, b])
    }

    fn linear(out: i32, inputs: i32, seed: u64) -> Result<QuantizedLinear> {
        let [weight, scales, biases] = affine(&[], out, inputs, seed, 8)?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases,
            group_size: 64,
            bits: 8,
        })
    }

    fn rows_of(whole: &QuantizedLinear, rows: std::ops::Range<i32>) -> QuantizedLinear {
        QuantizedLinear {
            weight: whole.weight.index(rows.clone()),
            scales: whole.scales.index(rows.clone()),
            biases: whole.biases.index(rows),
            ..*whole
        }
    }

    fn switch(out: i32, inputs: i32, seed: u64, bits: i32) -> Result<QuantizedSwitch> {
        let [weight, scales, biases] = affine(&[EXPERTS], out, inputs, seed, bits)?;
        Ok(QuantizedSwitch {
            weight,
            scales,
            biases,
            group_size: 8 * bits,
            bits,
        })
    }

    fn laid_out(seed: u64, gate_up: GateUp<'_>, down: Down<'_>) -> Result<GroupedMoe> {
        let shared = linear(2 * INTER, HIDDEN, seed + 40)?;
        let lane = GroupedMoe::new(&Parts {
            router: &linear(EXPERTS, HIDDEN, seed)?,
            shared_gate: &rows_of(&shared, 0..INTER),
            shared_up: &rows_of(&shared, INTER..2 * INTER),
            shared_down: &linear(HIDDEN, INTER, seed + 50)?,
            shared_expert_gate: &linear(1, HIDDEN, seed + 10)?,
            gate_up,
            down,
        })?;
        Ok(lane.expect("the pack's shapes are served"))
    }

    /// The recorder's `Weights(down, seed)`, as the lane takes a block's.
    fn block(down: &str, seed: u64) -> Result<GroupedMoe> {
        if down == "affine4" {
            let whole = switch(2 * INTER, HIDDEN, seed + 20, 4)?;
            let half = |rows: std::ops::Range<i32>| QuantizedSwitch {
                weight: whole.weight.index((.., rows.clone())),
                scales: whole.scales.index((.., rows.clone())),
                biases: whole.biases.index((.., rows)),
                ..whole
            };
            let (gate, up) = (half(0..INTER), half(INTER..2 * INTER));
            return laid_out(
                seed,
                GateUp::Affine {
                    gate: &gate,
                    up: &up,
                },
                Down::Affine(&switch(HIDDEN, INTER, seed + 30, 4)?),
            );
        }
        let codes = words(&[EXPERTS, 2 * INTER, HIDDEN / 8], seed + 20)?;
        let steps = scales(
            &[EXPERTS, 2 * INTER, HIDDEN / 32],
            seed + 22,
            Dtype::Float16,
            0.04,
        )?;
        let sign = signs(HIDDEN, seed + 23)?;
        sign.eval()?;
        let half = |rows: std::ops::Range<i32>| Lut4Half {
            weight: codes.index((.., rows.clone())),
            scales: steps.index((.., rows)),
            signs: Some(sign.clone()),
        };
        let gate_up =
            Lut4Switch::paired_from("test", half(0..INTER), half(INTER..2 * INTER), Some(32), 32)?;
        let (lut4, affine8);
        let down = if down == "lut4" {
            lut4 = Lut4Switch::new(
                "test",
                words(&[EXPERTS, HIDDEN, INTER / 8], seed + 30)?,
                scales(
                    &[EXPERTS, HIDDEN, INTER / 32],
                    seed + 32,
                    Dtype::Float16,
                    0.04,
                )?,
                Some(signs(INTER, seed + 33)?),
                Some(32),
                32,
            )?;
            Down::Lut4(&lut4)
        } else {
            affine8 = switch(HIDDEN, INTER, seed + 30, 8)?;
            Down::Affine(&affine8)
        };
        laid_out(seed, GateUp::Lut4(&gate_up), down)
    }

    /// A recorded case's block input, streams and write weights.
    fn inputs(rows: i32, seed: u64) -> Result<[Array; 3]> {
        Ok([
            normal(&[1, rows, HIDDEN], seed)?,
            normal(&[1, rows, STREAMS * HIDDEN], seed + 1)?,
            random::uniform::<_, f32>(0.0, 2.0, &[1, rows, STREAMS], &random::key(seed + 2)?)?
                .as_dtype(Dtype::Bfloat16)?,
        ])
    }

    /// Every launch output of a call, by Python's name for it.
    fn observed(
        lane: &GroupedMoe,
        [x, streams, inject]: [&Array; 3],
        rows: Rows,
    ) -> Result<HashMap<String, Array>> {
        let mut outputs = HashMap::new();
        lane.run(
            [x, streams],
            Inject::Whole(inject),
            rows,
            &mut |name, array| {
                outputs.insert(name.to_owned(), array.clone());
            },
        )?;
        Ok(outputs)
    }

    fn check(down: &str) -> Result<()> {
        if !crate::tensor_units() {
            eprintln!("skipped: the bits were recorded on a GPU with tensor units");
            return Ok(());
        }
        let python = python();
        let mut lane = None;
        for case in python["cases"].as_array().expect("cases") {
            if case["down"] != down {
                continue;
            }
            let rows = i32::try_from(case["rows"].as_i64().expect("rows")).expect("rows");
            if lane.is_none() {
                lane = Some(block(down, case["weights_seed"].as_u64().expect("seed"))?);
            }
            let lane = lane.as_ref().expect("a block");
            let [x, streams, inject] = inputs(rows, case["seed"].as_u64().expect("seed"))?;
            assert!(lane.serves(&x, &streams, &inject));
            let outputs = observed(lane, [&x, &streams, &inject], Rows::Together(rows))?;
            assert_eq!(
                outputs.len(),
                case["digests"].as_object().map_or(0, serde_json::Map::len)
            );
            for (name, array) in &outputs {
                assert_eq!(
                    digest(array)?,
                    case["digests"][name],
                    "{down} down, {rows} rows: {name} is not Python's"
                );
            }
        }
        Ok(())
    }

    /// Every output of every launch is Python's, bit for bit, at 1 to 10 rows with a `lut4_lm` down.
    #[test]
    fn the_lut4_down_lane_gives_pythons_bits() -> Result<()> {
        check("lut4")
    }

    /// The same with an 8-bit affine down.
    #[test]
    fn the_affine_down_lane_gives_pythons_bits() -> Result<()> {
        check("affine8")
    }

    /// The MTP head's packing at one row.
    #[test]
    fn the_draft_heads_lane_gives_pythons_bits() -> Result<()> {
        check("affine4")
    }

    /// Under [`RowStable`] a call of any width is three launches, and every output of each gives a row what a
    /// call of its own gives.
    #[test]
    fn row_stable_calls_equal_one_row_calls() -> Result<()> {
        // Past `MAX_ROWS` too: a wide greedy verify that fell back to the stock block would round its rows
        // unlike the one-row steps it stands for.
        for (down, seed) in [("lut4", 9000), ("affine8", 9500), ("affine4", 9700)] {
            let lane = block(down, seed)?;
            for rows in [2, 5, MAX_ROWS + 6] {
                let [x, streams, inject] = inputs(rows, 77)?;
                assert_eq!(
                    lane.serves(&x, &streams, &inject),
                    rows <= MAX_ROWS,
                    "{rows} rows at once"
                );
                // The draft head's rows are alone without the mode, up to the widest call.
                let _guard = (down != "affine4" || rows > MAX_ROWS).then(RowStable::enter);
                assert!(lane.serves(&x, &streams, &inject), "{rows} rows");
                let _ = crate::launches::take();
                let written = lane.write(&x, &streams, Inject::Whole(&inject))?;
                assert_eq!(crate::launches::take().total(), 3, "{rows} rows");
                let alone = observed(&lane, [&x, &streams, &inject], Rows::Alone(rows))?;
                assert_eq!(digest(&written)?, digest(&alone["output"])?);
                for row in 0..rows {
                    let at = |a: &Array| a.index((.., row..row + 1));
                    let own = [at(&x), at(&streams), at(&inject)];
                    for (name, one) in observed(&lane, own.each_ref(), Rows::Together(1))? {
                        // The streams keep the call's `[1, rows, ..]`; everything else is `[rows, ..]`.
                        let whole = &alone[&name];
                        let got = if name == "output" {
                            at(whole)
                        } else {
                            whole.index(row..row + 1)
                        };
                        assert_eq!(
                            digest(&got)?,
                            digest(&one)?,
                            "{down} {name}, row {row} of {rows}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Write weights handed over as the bare sigmoid come out as the doubled ones do, however the rows run.
    #[test]
    fn halved_write_weights_are_doubled_exactly() -> Result<()> {
        for (down, seed) in [("lut4", 9000), ("affine8", 9500), ("affine4", 9700)] {
            let lane = block(down, seed)?;
            for (rows, row_stable) in [(1, false), (4, false), (3, true)] {
                let [x, streams, half] = inputs(rows, 79)?;
                let whole = half.add(&half)?;
                let _guard = row_stable.then(RowStable::enter);
                let want = lane.write(&x, &streams, Inject::Whole(&whole))?;
                let got = lane.write(&x, &streams, Inject::Half(&half))?;
                assert_eq!(digest(&want)?, digest(&got)?, "{down}, {rows} rows");
                assert_ne!(
                    digest(&want)?,
                    digest(&lane.write(&x, &streams, Inject::Whole(&half))?)?
                );
            }
        }
        Ok(())
    }

    /// Three launches to three rows, four to ten.
    #[test]
    fn a_block_is_three_or_four_launches() -> Result<()> {
        let lane = block("affine8", 9500)?;
        for (rows, launches) in [(1, 3), (3, 3), (4, 4), (10, 4)] {
            let [x, streams, inject] = inputs(rows, 78)?;
            let _ = crate::launches::take();
            lane.write(&x, &streams, Inject::Whole(&inject))?;
            assert_eq!(crate::launches::take().total(), launches, "{rows} rows");
        }
        Ok(())
    }

    /// The views the kernels bind are one expert long and still sit in the stack's own buffer, which is what
    /// keeps a launch under MLX's per-command-buffer byte limit without copying the experts.
    #[test]
    fn stacks_are_bound_as_one_expert() -> Result<()> {
        for (down, seed) in [("lut4", 9000), ("affine4", 9700)] {
            let lane = block(down, seed)?;
            for routes in [&lane.gate_up, &lane.down] {
                let [weight, scales, _] = routes.arrays();
                assert_eq!((weight.shape()[0], scales.shape()[0]), (1, 1), "{down}");
            }
        }
        Ok(())
    }

    /// The switch reads as Python's does, and a guard holds only while it lives.
    #[test]
    fn the_switch_is_on_unless_it_says_off() {
        for on in [None, Some(""), Some("1"), Some("yes"), Some("typo")] {
            assert!(on_unless_off(on), "{on:?}");
        }
        for off in ["0", "false", "No", " off "] {
            assert!(!on_unless_off(Some(off)), "{off:?}");
        }
        let _outer = FusedExperts::force(true);
        {
            let _inner = FusedExperts::force(false);
            assert!(!FusedExperts::enabled());
        }
        assert!(FusedExperts::enabled());
    }

    /// Wider calls and other dtypes are not served, and asking for them anyway is an error, not a wrong launch.
    #[test]
    fn what_the_kernels_do_not_cover_is_refused() -> Result<()> {
        let lane = block("affine8", 9500)?;
        let [x, streams, inject] = inputs(MAX_ROWS + 1, 79)?;
        assert!(!lane.serves(&x, &streams, &inject));
        assert!(lane.write(&x, &streams, Inject::Whole(&inject)).is_err());
        let [x, streams, inject] = inputs(1, 80)?;
        let wide = x.as_dtype(Dtype::Float32)?;
        assert!(!lane.serves(&wide, &streams, &inject));
        assert!(!lane.serves(&x, &x, &inject));
        Ok(())
    }
}
