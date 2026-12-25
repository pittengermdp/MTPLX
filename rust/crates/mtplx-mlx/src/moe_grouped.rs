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
//! ## One-expert views
//!
//! The kernels index a whole expert stack (134 to 268 MB) but bind it as its first expert only. The view shares
//! the stack's buffer, so every expert is still addressable; what changes is MLX's accounting. MLX ends a
//! command buffer once the arrays bound to it pass 50 MB, so binding whole stacks would end one at every launch.
//!
//! ## Row stability
//!
//! A row's result can depend on the row count, because MLX's own one-row and many-row products differ in their
//! arithmetic and these kernels copy each. Under [`RowStable`] every row therefore runs on its own through the
//! one-row launches, so a verify forward reproduces what decoding those tokens one at a time gives.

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
/// The most rows one set of launches takes; wider calls keep the stock block, except row by row under
/// [`RowStable`].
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
const DOWN_AFFINE8_IN: &[&str] = &[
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
    DOWN_AFFINE8_IN,
    DOWN_OUT
);
static DOWN_AFFINE8_ROWS: Text = text!(
    "fused_down_affine8_rows",
    "mtplx_moe_fused_down_res4_mw_h2048_i512_k8_b8g64_si512_sb8g64_st",
    DOWN_AFFINE8_IN,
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

impl Step {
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
            Self::Folded => {
                let shared = if rows == 1 { 2 } else { 1 };
                ((INTER / 8 * 128, rows * 2 + shared, 1), (128, 1, 1))
            }
            Self::RouteTail => {
                let width = if rows <= 8 { 256 } else { rows * 32 };
                ((width, 1, 1), (width, 1, 1))
            }
            Self::GroupedGlu => ((INTER / 8 * 128, rows * TOP_K + 1, 1), (128, 1, 1)),
            // Four simdgroups of routed experts and one of the shared, four columns a threadgroup.
            Self::DownLut4 | Self::DownAffine8 => ((HIDDEN / 4 * 160, rows, 1), (160, 1, 1)),
        }
    }

    /// The census name of this launch.
    const fn site(self) -> &'static str {
        match self {
            Self::RouteLogits => "moe_grouped.route_logits",
            Self::Folded => "moe_grouped.folded",
            Self::RouteTail => "moe_grouped.route_tail",
            Self::GroupedGlu => "moe_grouped.glu",
            Self::DownLut4 | Self::DownAffine8 => "moe_grouped.down",
        }
    }
}

thread_local! {
    /// The kernels by launch and row count. They are not `Send`; the engine runs every forward on one thread.
    static KERNELS: RefCell<HashMap<(Step, i32), MetalKernel>> = RefCell::new(HashMap::new());
}

fn build(step: Step, rows: i32) -> Result<MetalKernel> {
    let text = step.text(rows);
    Ok(MetalKernel::new(
        &filled(text.name, rows),
        text.inputs,
        text.outputs,
        &filled(text.body, rows),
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

/// Run `step` over `rows` rows and return its `N` outputs.
fn launch<const N: usize>(
    step: Step,
    rows: i32,
    inputs: &[&Array],
    outputs: &[MetalKernelOutput; N],
) -> Result<[Array; N]> {
    crate::launches::note(step.site());
    let (grid, threadgroup) = step.threads(rows);
    let got = KERNELS.with(|cells| {
        let mut cells = cells.borrow_mut();
        let kernel = match cells.entry((step, rows)) {
            std::collections::hash_map::Entry::Occupied(slot) => slot.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => slot.insert(build(step, rows)?),
        };
        // SAFETY: this is Python's launch of the same text at the same grid. Every size the kernels index by is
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
    /// Affine, 8-bit in groups of 64.
    Affine(&'a QuantizedSwitch),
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
    /// The routed gate and up as one `[gate | up]` stack ([`Lut4Switch::paired_from`]).
    pub gate_up: &'a Lut4Switch,
    /// The routed down projection.
    pub down: Down<'a>,
}

/// An affine 8-bit, group-64 weight as the kernels bind it.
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

    const fn arrays(&self) -> [&Array; 3] {
        [&self.weight, &self.scales, &self.biases]
    }
}

/// The routed down projection's arrays, its stacks as one-expert views.
enum DownPack {
    Lut4 {
        weight: Array,
        scales: Array,
        signs: Array,
    },
    Affine8(Pack),
}

/// One expert block's weights, laid out for the fused launches.
pub struct GroupedMoe {
    router: Pack,
    shared_expert_gate: Pack,
    shared_gate_up: Pack,
    shared_down: Pack,
    /// The routed `[gate | up]` codes, scales and input signs.
    gate_up: [Array; 3],
    down: DownPack,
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

impl Parts<'_> {
    /// Whether these are the Optimized-Speed pack's shapes and packings, which the kernels have compiled in.
    fn served(&self) -> bool {
        let down = match self.down {
            Down::Lut4(stack) => is_lut4(stack, HIDDEN, INTER) && !stack.paired,
            Down::Affine(stack) => {
                stack.bits == 8
                    && stack.group_size == 64
                    && stack.weight.dtype() == Dtype::Uint32
                    && stack.weight.shape() == [EXPERTS, HIDDEN, INTER / 4]
                    && [&stack.scales, &stack.biases].iter().all(|a| {
                        a.dtype() == Dtype::Bfloat16 && a.shape() == [EXPERTS, HIDDEN, INTER / 64]
                    })
            }
        };
        down && self.gate_up.paired
            && is_lut4(self.gate_up, 2 * INTER, HIDDEN)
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

fn signs_of(stack: &Lut4Switch) -> Result<Array> {
    stack
        .signs
        .clone()
        .ok_or_else(|| Error::Format("a rotated lut4_lm stack without signs".into()))
}

impl GroupedMoe {
    /// Lay `parts` out for the fused launches, or `None` when the kernels do not serve their shapes or
    /// packings. The routed stacks are shared, not copied; the shared expert's gate and up are joined into one
    /// `[gate | up]` weight (2 MB a block).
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
        let down = match parts.down {
            Down::Lut4(stack) => DownPack::Lut4 {
                weight: one_expert_view(&stack.weight)?,
                scales: one_expert_view(&stack.scales)?,
                signs: signs_of(stack)?,
            },
            Down::Affine(stack) => DownPack::Affine8(Pack {
                weight: one_expert_view(&stack.weight)?,
                scales: one_expert_view(&stack.scales)?,
                biases: one_expert_view(&stack.biases)?,
            }),
        };
        let lane = Self {
            router: Pack::of(parts.router),
            shared_expert_gate: Pack::of(parts.shared_expert_gate),
            shared_gate_up,
            shared_down: Pack::of(parts.shared_down),
            gate_up: [
                one_expert_view(&parts.gate_up.weight)?,
                one_expert_view(&parts.gate_up.scales)?,
                signs_of(parts.gate_up)?,
            ],
            down,
            silu: silu_table(Dtype::Bfloat16)?,
            gate: gate_table(Dtype::Bfloat16, true)?,
        };
        transforms::eval(lane.arrays())?;
        Ok(Some(lane))
    }

    fn arrays(&self) -> Vec<&Array> {
        let mut arrays: Vec<&Array> = [
            &self.router,
            &self.shared_expert_gate,
            &self.shared_gate_up,
            &self.shared_down,
        ]
        .into_iter()
        .flat_map(Pack::arrays)
        .chain(&self.gate_up)
        .chain([&self.silu, &self.gate])
        .collect();
        match &self.down {
            DownPack::Lut4 {
                weight,
                scales,
                signs,
            } => arrays.extend([weight, scales, signs]),
            DownPack::Affine8(pack) => arrays.extend(pack.arrays()),
        }
        arrays
    }

    /// Whether the launches serve a block input `x` (`[.., HIDDEN]`), the streams it was read from
    /// (`[.., STREAMS * HIDDEN]`) and their write weights (`[.., STREAMS]`): bf16, one to [`MAX_ROWS`] rows.
    /// Under [`RowStable`] any number of rows, since each runs alone: a wide greedy verify must round as the
    /// one-row steps it stands for do.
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
    /// [`GroupedMoe::serves`] accepts. Under [`RowStable`] each row runs on its own.
    ///
    /// # Errors
    ///
    /// Fails when the arguments are not served, or when MLX fails.
    pub fn write(&self, x: &Array, streams: &Array, inject: &Array) -> Result<Array> {
        if !self.serves(x, streams, inject) {
            return Err(Error::Format(format!(
                "the fused expert launches do not serve {:?} {:?} into {:?} by {:?}",
                x.shape(),
                x.dtype(),
                streams.shape(),
                inject.shape()
            )));
        }
        let rows: i32 = x.shape().iter().product::<i32>() / HIDDEN;
        if rows == 1 || !RowStable::active() {
            return self.run([x, streams, inject], rows, &mut |_, _| {});
        }
        let flat = [
            x.reshape(&[rows, HIDDEN])?,
            streams.reshape(&[rows, STREAMS * HIDDEN])?,
            inject.reshape(&[rows, STREAMS])?,
        ];
        let out = (0..rows)
            .map(|row| {
                let one = flat.each_ref().map(|a| a.index(row..row + 1));
                self.run(one.each_ref(), 1, &mut |_, _| {})
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(concatenate(&out, 0)?.reshape(streams.shape())?)
    }

    /// The launches for `rows` rows in one go, handing `observe` each output under Python's name for it.
    fn run(
        &self,
        [x, streams, inject]: [&Array; 3],
        rows: i32,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Array> {
        let bf16 = Dtype::Bfloat16;
        let [router_w, router_s, router_b] = self.router.arrays();
        let [gate_w, gate_s, gate_b] = self.shared_expert_gate.arrays();
        let [logits, shared_logits] = launch(
            Step::RouteLogits,
            rows,
            &[x, router_w, router_s, router_b, gate_w, gate_s, gate_b],
            &[output(&[rows, EXPERTS], bf16), output(&[rows], bf16)],
        )?;
        let routed = if rows <= FOLD_MAX_ROWS {
            self.folded(x, &logits, &shared_logits, rows)?
        } else {
            self.grouped(x, &logits, &shared_logits, rows)?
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
        let shape = [output(streams.shape(), bf16)];
        let [written] = match &self.down {
            DownPack::Lut4 {
                weight,
                scales,
                signs,
            } => launch(
                Step::DownLut4,
                rows,
                &[
                    hidden,
                    weight,
                    scales,
                    expert_ids,
                    scores,
                    signs,
                    shared_hidden,
                    shared_w,
                    shared_s,
                    shared_b,
                    shared_factor,
                    streams,
                    inject,
                ],
                &shape,
            )?,
            DownPack::Affine8(Pack {
                weight,
                scales,
                biases,
            }) => launch(
                Step::DownAffine8,
                rows,
                &[
                    hidden,
                    weight,
                    scales,
                    biases,
                    expert_ids,
                    scores,
                    shared_hidden,
                    shared_w,
                    shared_s,
                    shared_b,
                    shared_factor,
                    streams,
                    inject,
                ],
                &shape,
            )?,
        };
        observe("output", &written);
        Ok(written)
    }

    /// Up to three rows: routing folded into the gate and up launch.
    fn folded(
        &self,
        x: &Array,
        logits: &Array,
        shared_logits: &Array,
        rows: i32,
    ) -> Result<Routed> {
        let bf16 = Dtype::Bfloat16;
        let [weight, scales, signs] = &self.gate_up;
        let [shared_w, shared_s, shared_b] = self.shared_gate_up.arrays();
        let [hidden, expert_ids, scores, shared_hidden, shared_factor] = launch(
            Step::Folded,
            rows,
            &[
                x,
                logits,
                weight,
                scales,
                &self.silu,
                signs,
                shared_logits,
                shared_w,
                shared_s,
                shared_b,
                &self.gate,
            ],
            &[
                output(&[rows, TOP_K, INTER], bf16),
                output(&[rows, TOP_K], Dtype::Uint32),
                output(&[rows, TOP_K], bf16),
                output(&[rows, INTER], bf16),
                output(&[rows], bf16),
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
            rows,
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
        let [weight, scales, signs] = &self.gate_up;
        let [shared_w, shared_s, shared_b] = self.shared_gate_up.arrays();
        let [hidden, shared_hidden] = launch(
            Step::GroupedGlu,
            rows,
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
        }
    }

    fn steps(rows: i32) -> Vec<Step> {
        let mut steps = vec![Step::RouteLogits, Step::DownLut4, Step::DownAffine8];
        if rows <= FOLD_MAX_ROWS {
            steps.push(Step::Folded);
        } else {
            steps.extend([Step::RouteTail, Step::GroupedGlu]);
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

    fn affine(lead: &[i32], out: i32, inputs: i32, seed: u64) -> Result<[Array; 3]> {
        let shape = |last: i32| [lead, &[out, last]].concat();
        let s = scales(&shape(inputs / 64), seed + 2, Dtype::Bfloat16, 0.0005)?;
        let b = s
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(-128.0))?
            .as_dtype(Dtype::Bfloat16)?;
        Ok([words(&shape(inputs / 4), seed)?, s, b])
    }

    fn linear(out: i32, inputs: i32, seed: u64) -> Result<QuantizedLinear> {
        let [weight, scales, biases] = affine(&[], out, inputs, seed)?;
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

    /// The recorder's `Weights(down, seed)`, as the lane takes a block's.
    fn block(down: &str, seed: u64) -> Result<GroupedMoe> {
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
        let shared = linear(2 * INTER, HIDDEN, seed + 40)?;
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
            let [weight, scales, biases] = affine(&[EXPERTS], HIDDEN, INTER, seed + 30)?;
            affine8 = QuantizedSwitch {
                weight,
                scales,
                biases,
                group_size: 64,
                bits: 8,
            };
            Down::Affine(&affine8)
        };
        let lane = GroupedMoe::new(&Parts {
            router: &linear(EXPERTS, HIDDEN, seed)?,
            shared_gate: &rows_of(&shared, 0..INTER),
            shared_up: &rows_of(&shared, INTER..2 * INTER),
            shared_down: &linear(HIDDEN, INTER, seed + 50)?,
            shared_expert_gate: &linear(1, HIDDEN, seed + 10)?,
            gate_up: &gate_up,
            down,
        })?;
        Ok(lane.expect("the pack's shapes are served"))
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
            let mut outputs = Vec::new();
            lane.run([&x, &streams, &inject], rows, &mut |name, array| {
                outputs.push((name.to_owned(), array.clone()));
            })?;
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

    /// Under [`RowStable`] a wide call gives each row what a call of its own gives, and three launches a row.
    #[test]
    fn row_stable_calls_equal_one_row_calls() -> Result<()> {
        let lane = block("affine8", 9500)?;
        // Past `MAX_ROWS` too: a wide greedy verify that fell back to the stock block would round its rows
        // unlike the one-row steps it stands for.
        for rows in [2, 5, MAX_ROWS + 2] {
            let [x, streams, inject] = inputs(rows, 77)?;
            let whole = {
                let _guard = RowStable::enter();
                assert!(lane.serves(&x, &streams, &inject), "{rows} rows");
                let _ = crate::launches::take();
                let out = lane.write(&x, &streams, &inject)?;
                assert_eq!(
                    crate::launches::take().matching("moe_grouped"),
                    u32::try_from(3 * rows).expect("a count"),
                    "{rows} rows"
                );
                out
            };
            for row in 0..rows {
                let at = |a: &Array| a.index((.., row..row + 1));
                let one = lane.write(&at(&x), &at(&streams), &at(&inject))?;
                assert_eq!(digest(&one)?, digest(&at(&whole))?, "row {row} of {rows}");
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
            lane.write(&x, &streams, &inject)?;
            assert_eq!(crate::launches::take().total(), launches, "{rows} rows");
        }
        Ok(())
    }

    /// The views the kernels bind are one expert long and still sit in the stack's own buffer, which is what
    /// keeps a launch under MLX's per-command-buffer byte limit without copying the experts.
    #[test]
    fn stacks_are_bound_as_one_expert() -> Result<()> {
        let lane = block("lut4", 9000)?;
        for stack in &lane.gate_up[..2] {
            assert_eq!(stack.shape()[0], 1);
        }
        let DownPack::Lut4 { weight, scales, .. } = &lane.down else {
            panic!("a lut4 down");
        };
        assert_eq!((weight.shape()[0], scales.shape()[0]), (1, 1));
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
        assert!(lane.write(&x, &streams, &inject).is_err());
        let [x, streams, inject] = inputs(1, 80)?;
        let wide = x.as_dtype(Dtype::Float32)?;
        assert!(!lane.serves(&wide, &streams, &inject));
        assert!(!lane.serves(&x, &x, &inject));
        Ok(())
    }
}
