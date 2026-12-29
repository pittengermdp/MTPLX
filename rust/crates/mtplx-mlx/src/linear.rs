//! The projection kinds a quantized MLX pack holds, and the row-stable
//! mode greedy verify forwards run [`QuantizedLinear`] in.

use std::cell::Cell;

use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{
    GatherQmmOptions, QuantizedMatmulOptions, concatenate, gather_qmm, matmul, quantized_matmul,
};
use mlx_rs::{Array, Dtype};

use crate::Result;

thread_local! {
    static ROW_STABLE: Cell<Option<RowStableKernels>> = const { Cell::new(None) };
    static QUANTIZED_STABLE: Cell<Option<QuantizedRows>> = const { Cell::new(None) };
}

/// How a [`RowStable`] scope computes the rows of a quantized projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantizedRows {
    /// One `quantized_matmul` call per row.
    PerRow,
    /// The row-stable `qmv` Metal kernel (`MTPLX_ROW_STABLE_QMV`).
    Qmv,
    /// The `qproduct` kernel for 2 to 16 rows with 16-bit scales, as Python's
    /// `MTPLX_ROW_STABLE_QPRODUCT` does, and the `qmv` kernel otherwise.
    Qproduct,
}

/// The single-launch forms a [`RowStable`] scope may use in place of one call
/// per row. Each computes every row bit-identical to its one-row call; a form
/// that is off, or that a shape does not fit, leaves those rows to one call
/// each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RowStableKernels {
    /// Quantized projections.
    pub quantized: QuantizedRows,
    /// Dense projections as one batched gemv (`MTPLX_ROW_STABLE_DENSE_GEMV`).
    pub dense: bool,
    /// Attention as one call per group of query rows
    /// (`MTPLX_ROW_STABLE_ATTENTION_GROUPS`).
    pub attention: bool,
}

impl RowStableKernels {
    /// Every single-launch form.
    pub const ALL: Self = Self {
        quantized: QuantizedRows::Qproduct,
        dense: true,
        attention: true,
    };

    /// No single-launch form: every row its own call.
    pub const NONE: Self = Self {
        quantized: QuantizedRows::PerRow,
        dense: false,
        attention: false,
    };
}

/// While a guard is alive on this thread, [`QuantizedLinear::forward`] and
/// [`DenseLinear::forward`] compute an input of more than one row so that
/// every row equals its one-row call, as `mtplx.row_stable_verify` does for
/// the quantized projections of greedy verify forwards
/// (`row_stable_verify(temperature <= 0)`): through the single-launch forms
/// the guard's [`RowStableKernels`] allow, else one row at a time.
///
/// On MLX 0.32.2 `quantized_matmul` runs `qmv` for one row and `qmv_wide` for 2
/// to 24 rows, and a dense `matmul` runs a GEMV for one row and a GEMM for
/// more; both accumulate in another order and, at rare inputs, round to
/// another result than the one-row call. One-row calls keep every verify row
/// equal to the one-token decode's. Only graph building reads the mode, so a
/// guard must cover the forward call; evaluation may happen after it drops.
/// `gather_qmm` (the experts) is not affected: it already computes every
/// (row, expert) pair on its own, as at one row.
#[derive(Debug)]
#[must_use = "the mode ends when the guard drops"]
pub struct RowStable {
    previous: Option<RowStableKernels>,
}

impl RowStable {
    /// Turn the mode on until the guard drops, with every single-launch form.
    pub fn enter() -> Self {
        Self::enter_with(RowStableKernels::ALL)
    }

    /// Turn the mode on until the guard drops, with the single-launch forms
    /// `kernels` allows.
    pub fn enter_with(kernels: RowStableKernels) -> Self {
        Self {
            previous: ROW_STABLE.replace(Some(kernels)),
        }
    }

    /// Turn the mode off until the guard drops: for a projection whose
    /// rows a forward outside the mode runs in one call, as one call.
    pub fn suspend() -> Self {
        Self {
            previous: ROW_STABLE.replace(None),
        }
    }

    /// Whether the mode is on for this thread.
    #[must_use]
    pub fn active() -> bool {
        ROW_STABLE.get().is_some()
    }

    /// The single-launch forms the mode allows on this thread, or `None`
    /// outside the mode.
    #[must_use]
    pub fn kernels() -> Option<RowStableKernels> {
        ROW_STABLE.get()
    }
}

impl Drop for RowStable {
    fn drop(&mut self) {
        ROW_STABLE.set(self.previous);
    }
}

/// While this guard is alive on this thread,
/// [`QuantizedLinear::forward`] computes every row of a multi-row input so
/// that it equals its one-row call, while [`DenseLinear`] and every other
/// lane keep free rows. This is the scope production's
/// `mtplx.row_stable_verify` gives greedy verify forwards: it installs a hook
/// on `mx.quantized_matmul` only, so quantized projections are row-stable and
/// the attention, dense, hyper-connection and expert lanes are not.
///
/// The full [`RowStable`] guard also row-stabilizes dense projections and
/// attention; the engine's production verify uses this narrower guard for
/// greedy rounds, and the full guard remains for the port's one-token
/// identity mode.
#[derive(Debug)]
#[must_use = "the mode ends when the guard drops"]
pub struct QuantizedRowStable {
    previous: Option<QuantizedRows>,
}

impl QuantizedRowStable {
    /// Turn quantized-only row stability on until the guard drops, with the
    /// `qproduct` kernel for 2 to 16 rows where the geometry fits.
    pub fn enter() -> Self {
        Self::enter_with(QuantizedRows::Qproduct)
    }

    /// Turn quantized-only row stability on with the kernel form `rows`
    /// allows.
    pub fn enter_with(rows: QuantizedRows) -> Self {
        Self {
            previous: QUANTIZED_STABLE.replace(Some(rows)),
        }
    }

    /// Whether the quantized-only mode is on for this thread.
    #[must_use]
    pub fn active() -> bool {
        QUANTIZED_STABLE.get().is_some()
    }

    /// The quantized kernel form the mode allows on this thread, or `None`
    /// outside it.
    #[must_use]
    pub fn kernels() -> Option<QuantizedRows> {
        QUANTIZED_STABLE.get()
    }
}

impl Drop for QuantizedRowStable {
    fn drop(&mut self) {
        QUANTIZED_STABLE.set(self.previous);
    }
}

/// An affine-quantized `nn.QuantizedLinear` without bias: `x @ W.T`.
#[derive(Debug, Clone)]
pub struct QuantizedLinear {
    /// Packed weights `[out, in * bits / 32]`.
    pub weight: Array,
    /// Per-group scales `[out, in / group_size]`.
    pub scales: Array,
    /// Per-group biases `[out, in / group_size]`.
    pub biases: Array,
    /// Columns per quantization group.
    pub group_size: i32,
    /// Bits per weight.
    pub bits: i32,
}

impl QuantizedLinear {
    /// The arrays a call reads.
    #[must_use]
    pub const fn arrays(&self) -> [&Array; 3] {
        [&self.weight, &self.scales, &self.biases]
    }

    /// `mx.quantized_matmul(x, w, scales, biases, transpose=True, ...)`, the
    /// stock call of `QuantizedLinear.__call__` (6 to 12 rows of a wide
    /// projection padded to 16 while [`crate::QmmPad16`] is on); under
    /// [`RowStable`], the
    /// row-stable `qmv` and `qproduct` kernels, proven per shape at first use
    /// to equal one-row calls bit for bit, else one call per row
    /// (`_row_by_row_fallback`), concatenated.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes or the quantization options.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        if let Some(out) = crate::nax_q4::draft_forward(x, self)? {
            return Ok(out);
        }
        if let Some(out) = crate::row_stable::quantized_rows(x, self)? {
            return Ok(out);
        }
        let quantized_stable = RowStable::active() || QuantizedRowStable::active();
        if !quantized_stable && let Some(out) = crate::row_stable::free_qproduct(x, self)? {
            return Ok(out);
        }
        project_rows(x, self.out_features(), quantized_stable, |rows| {
            self.matmul(rows)
        })
    }

    /// The stock call, or with [`crate::QmmPad16`] on, its rows padded to
    /// 16 where MLX would run `qmv_wide` and 16 rows reach `qmm`
    /// ([`crate::qmm_pad`]), or a prompt chunk's rows through the dense
    /// matrix ([`crate::wide_rows`]).
    fn matmul(&self, x: &Array) -> Result<Array> {
        if let Some(out) = crate::qmm_pad::padded(x, self.out_features(), |x| self.call(x))? {
            return Ok(out);
        }
        if let Some(out) = crate::wide_rows::dense(x, self)? {
            return Ok(out);
        }
        self.call(x)
    }

    fn call(&self, x: &Array) -> Result<Array> {
        // G4's census: the affine quantized projection, one step per call. Counted at the dispatch rather than at
        // `matmul` because `qmm_pad` can take the padded route, which is a different kernel on the same
        // projection, and the census has to say which one ran.
        crate::launches::note("affine.quantized_matmul");
        Ok(quantized_matmul(
            x,
            &self.weight,
            &self.scales,
            Some(&self.biases),
            QuantizedMatmulOptions {
                group_size: Some(self.group_size),
                bits: Some(self.bits),
                transpose: true,
                ..Default::default()
            },
        )?)
    }

    /// The number of output features.
    #[must_use]
    pub fn out_features(&self) -> i32 {
        self.weight.shape()[0]
    }
}

/// A dense `nn.Linear` without bias: `x @ W.T`.
#[derive(Debug, Clone)]
pub struct DenseLinear {
    /// `[out, in]`.
    pub weight: Array,
}

impl DenseLinear {
    /// `x @ W.T` as `nn.Linear.__call__` spells it; under [`RowStable`], the
    /// rows as one batched gemv when [`RowStableKernels::dense`] allows it
    /// and the shape has proven bit-identical to one-row calls, else one call
    /// per row, concatenated.
    ///
    /// # Errors
    ///
    /// Fails when the shapes do not match.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        if let Some(out) = crate::dense_rows::dense_rows(x, &self.weight)? {
            return Ok(out);
        }
        project_rows(x, self.weight.shape()[0], RowStable::active(), |rows| {
            crate::launches::note("dense.matmul");
            Ok(matmul(rows, self.weight.t())?)
        })
    }
}

/// `project(x)`, or when `stable` is set and there is more than one row,
/// `project` of each row on its own, the results joined in `x`'s leading
/// shape with `out_features` last.
fn project_rows(
    x: &Array,
    out_features: i32,
    stable: bool,
    project: impl Fn(&Array) -> Result<Array>,
) -> Result<Array> {
    let shape = x.shape();
    let (&features, lead) = shape
        .split_last()
        .ok_or_else(|| crate::Error::Format("a projection input needs a feature axis".into()))?;
    let rows: i32 = lead.iter().product();
    if rows <= 1 || !stable {
        return project(x);
    }
    let flat = x.reshape(&[rows, features])?;
    let outputs = (0..rows)
        .map(|row| project(&flat.index(row..row + 1)))
        .collect::<Result<Vec<_>>>()?;
    let joined = concatenate(&outputs.iter().collect::<Vec<_>>(), 0)?;
    let mut out_shape = lead.to_vec();
    out_shape.push(out_features);
    Ok(joined.reshape(&out_shape)?)
}

/// An affine-quantized `SwitchLinear` (one matrix per expert) without bias.
#[derive(Debug, Clone)]
pub struct QuantizedSwitch {
    /// Packed weights `[experts, out, in * bits / 32]`.
    pub weight: Array,
    /// Per-group scales `[experts, out, in / group_size]`.
    pub scales: Array,
    /// Per-group biases `[experts, out, in / group_size]`.
    pub biases: Array,
    /// Columns per quantization group.
    pub group_size: i32,
    /// Bits per weight.
    pub bits: i32,
}

impl QuantizedSwitch {
    /// `mx.gather_qmm(x, w, scales, biases, rhs_indices=indices,
    /// transpose=True, sorted_indices=sorted)`, the call of
    /// `QuantizedSwitchLinear.__call__`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes or the quantization options.
    pub fn forward(&self, x: &Array, indices: &Array, sorted: bool) -> Result<Array> {
        crate::launches::note("affine.gather_qmm");
        Ok(gather_qmm(
            x,
            &self.weight,
            &self.scales,
            Some(&self.biases),
            GatherQmmOptions {
                rhs_indices: Some(indices),
                transpose: true,
                group_size: Some(self.group_size),
                bits: Some(self.bits),
                sorted_indices: sorted,
                ..Default::default()
            },
        )?)
    }
}

/// One `lut4_lm` projection's tensors as the pack stores them, before pairing.
///
/// Grouped with [`Lut4Switch::paired_from`] so a caller hands over a half rather
/// than six arguments.
pub struct Lut4Half {
    /// Packed codes `[experts, out, in / 8]`, `uint32`.
    pub weight: Array,
    /// Per-group scales `[experts, out, in / group]`, f16 or bf16.
    pub scales: Array,
    /// The input signs `[in]`, each ±1, for a module that rotates its input.
    pub signs: Option<Array>,
}

/// A `lut4_lm` `SwitchLinear` (`Lut4SwitchLinear`, `qwen4_exp.py:3291`):
/// one matrix per expert in 4-bit Lloyd-Max codes with one scale per group
/// and no biases, stored in the basis of a Hadamard transform of
/// `hadamard_block` columns that the input goes through first
/// (`x_rot = H(signs ⊙ x)`, `sign_mode` "pre", or `H(x)` for a module
/// without signs).
///
/// A code is a nibble, eight to a word: input `k` of a row is nibble `k % 8`
/// (`(w >> 4 * (k % 8)) & 0xF`) of word `k / 8`. Bit 3 is the sign and bits
/// 0–2 index eight magnitudes (`_LM4_MAG_EXACT`, `qwen4_exp.py:3142`).
#[derive(Debug, Clone)]
pub struct Lut4Switch {
    /// Packed codes `[experts, out, in / 8]`, `uint32`.
    pub weight: Array,
    /// Per-group scales `[experts, out, in / group_size]`, f16 or bf16.
    pub scales: Array,
    /// The input signs `[in]`, `int8`, each ±1. Only a module with
    /// `hadamard_block` 32 has them; one without them rotates its input
    /// unsigned, as `Lut4SwitchLinear(has_signs=False)` does.
    pub signs: Option<Array>,
    /// Columns per scale group, 32 or 64, as the shapes give it.
    pub group_size: i32,
    /// Columns per Hadamard block: 32, or 0 for no rotation.
    pub hadamard_block: i32,
    /// Whether `weight` is Python's fused `[gate | up]` buffer rather than one
    /// projection. A paired module writes half its own row count and the tile
    /// kernel takes `PAIR`, `UOFF` and the wider grid from this.
    pub paired: bool,
    /// Whether this paired module's `SwiGLU` epilogue also applies
    /// `down_proj`'s block-32 input rotation (`OUT_H32`), so `down_proj` must not
    /// apply it a second time. Only a paired module can carry it, because the shader's
    /// branch is `PAIR && OUT_H32`.
    ///
    /// Fusing changes the dispatch count, not the arithmetic: Python documents
    /// the epilogue as "bit-identical to a standalone FWHT-32 pass"
    /// (`prefill_moe_tiles.gate_up`).
    pub out_h32: bool,
    /// The epilogue's signs. These are `down_proj`'s own `hadamard_in_signs`,
    /// which `_down_proj_h32_spec` hands back as `out_signs` — the rotation that
    /// opens `down_proj` is the one its input already carries. `None` binds
    /// Python's `_no_signs()` and rotates unsigned.
    pub out_signs: Option<Array>,
}

impl Lut4Switch {
    /// The group sizes `Lut4SwitchLinear` takes (`_LUT4_SUPPORTED_GROUPS`).
    pub const GROUP_SIZES: [i32; 2] = [32, 64];

    /// Check a module's tensors as `Lut4SwitchLinear` and
    /// `_install_lut4_switch_linears` do (`qwen4_exp.py:3317-3360`,
    /// `:5360-5432`, `_validate_lut4_signs` at `:3157`), and hold them.
    /// `group_size` is the module's configured group, which the scales'
    /// shape must agree with; `None` leaves the group to the shapes.
    ///
    /// # Errors
    ///
    /// Fails, naming `module`, when the weight is not a 3-D `uint32` array;
    /// the scales are not a 3-D f16 or bf16 array with the weight's leading
    /// dims; the input width the shapes give is not a whole number of
    /// groups, or its group is not 32 or 64, or not `group_size` when given;
    /// `hadamard_block` is not 0 or 32, or 32 with a width that is not a
    /// multiple of 32; signs come with block 0; or the signs are not `int8`
    /// of shape `[in]` with every value ±1.
    pub fn new(
        module: &str,
        weight: Array,
        scales: Array,
        signs: Option<Array>,
        group_size: Option<i32>,
        hadamard_block: i32,
    ) -> Result<Self> {
        let bad = |what: String| Err(crate::Error::Format(format!("{module}: {what}")));
        if weight.dtype() != Dtype::Uint32 || weight.ndim() != 3 {
            return bad(format!(
                "lut4_weight is {:?} {:?}, not a 3-D uint32 array",
                weight.dtype(),
                weight.shape()
            ));
        }
        if !matches!(scales.dtype(), Dtype::Float16 | Dtype::Bfloat16) || scales.ndim() != 3 {
            return bad(format!(
                "scales are {:?} {:?}, not a 3-D f16 or bf16 array",
                scales.dtype(),
                scales.shape()
            ));
        }
        if scales.shape()[..2] != weight.shape()[..2] {
            return bad(format!(
                "scales {:?} and lut4_weight {:?} differ in experts or rows",
                scales.shape(),
                weight.shape()
            ));
        }
        let inputs = weight.shape()[2] * 8;
        let groups = scales.shape()[2];
        if groups == 0 || inputs % groups != 0 {
            return bad(format!("{inputs} inputs do not split into {groups} groups"));
        }
        let shape_group = inputs / groups;
        if !Self::GROUP_SIZES.contains(&shape_group) {
            return bad(format!("group size {shape_group}, not 32 or 64"));
        }
        if let Some(group_size) = group_size
            && shape_group != group_size
        {
            return bad(format!(
                "the shapes give group size {shape_group}, the config {group_size}"
            ));
        }
        match hadamard_block {
            0 => {
                if signs.is_some() {
                    return bad("hadamard_in_signs with hadamard_block 0".into());
                }
            }
            32 => {
                if inputs % 32 != 0 {
                    return bad(format!("{inputs} inputs are not whole 32-blocks"));
                }
                if let Some(signs) = &signs {
                    check_signs(module, signs, inputs)?;
                }
            }
            block => return bad(format!("hadamard_block {block}, not 0 or 32")),
        }
        Ok(Self {
            weight,
            scales,
            signs,
            group_size: shape_group,
            hadamard_block,
            paired: false,
            out_h32: false,
            out_signs: None,
        })
    }

    /// The paired gate+up module `_fuse_gate_up_sanitize` builds for a
    /// `lut4_lm` pack (`qwen4_exp.py:5484`, the `has_lut4_keys` branch): both
    /// projections' codes concatenated along the row axis into one
    /// `[experts, 2 * out, in / 8]` buffer, their scales the same way, and one
    /// shared `hadamard_in_signs`.
    ///
    /// The concatenated buffer keeps each projection's input width, so the group
    /// size the shapes give is unchanged and the module is validated by
    /// [`Lut4Switch::new`] afterwards. Python refuses a pack whose two
    /// projections differ in shape or dtype, or whose signs differ by a single
    /// byte, and so does this: the kernel addresses the up half at `UOFF`, so
    /// unequal halves would read the wrong rows.
    ///
    /// # Errors
    ///
    /// Fails, naming `module`, when the two halves differ in rank, shape,
    /// experts or dtype, when either half fails [`Lut4Switch::new`] on its own,
    /// or when both carry signs that are not byte-identical.
    pub fn paired_from(
        module: &str,
        gate: Lut4Half,
        up: Lut4Half,
        group_size: Option<i32>,
        hadamard_block: i32,
    ) -> Result<Self> {
        let bad = |what: String| Err(crate::Error::Format(format!("{module}: {what}")));
        let Lut4Half {
            weight: gate_weight,
            scales: gate_scales,
            signs: gate_signs,
        } = gate;
        let Lut4Half {
            weight: up_weight,
            scales: up_scales,
            signs: up_signs,
        } = up;
        if gate_weight.ndim() != 3 || up_weight.ndim() != 3 {
            return bad(format!(
                "gate {:?} and up {:?} are not both 3-D lut4 buffers",
                gate_weight.shape(),
                up_weight.shape()
            ));
        }
        if gate_weight.shape() != up_weight.shape() {
            return bad(format!(
                "gate_proj {:?} and up_proj {:?} differ in shape",
                gate_weight.shape(),
                up_weight.shape()
            ));
        }
        if gate_scales.shape() != up_scales.shape() {
            return bad(format!(
                "gate_proj scales {:?} and up_proj scales {:?} differ in shape",
                gate_scales.shape(),
                up_scales.shape()
            ));
        }
        if gate_scales.dtype() != up_scales.dtype() {
            return bad(format!(
                "gate_proj scales are {:?} but up_proj scales are {:?}",
                gate_scales.dtype(),
                up_scales.dtype()
            ));
        }
        if gate_weight.dtype() != up_weight.dtype() {
            return bad(format!(
                "gate_proj codes are {:?} but up_proj codes are {:?}",
                gate_weight.dtype(),
                up_weight.dtype()
            ));
        }
        let shared_signs = match (&gate_signs, &up_signs) {
            (None, None) => None,
            (Some(g), Some(u)) => {
                // `_assert_lut4_signs_equal`: the fused module keeps one sign
                // vector, so the two must be the same bytes.
                let same = g
                    .try_as_slice::<i8>()
                    .ok()
                    .zip(u.try_as_slice::<i8>().ok())
                    .is_some_and(|(left, right)| left == right);
                if !same {
                    return bad("gate_proj and up_proj hadamard_in_signs differ".into());
                }
                gate_signs.clone()
            }
            _ => return bad("one projection carries hadamard_in_signs, the other does not".into()),
        };
        let weight = concatenate(&[gate_weight, up_weight], 1)
            .map_err(|e| crate::Error::Format(format!("{module}: concatenating codes: {e:?}")))?;
        let scales = concatenate(&[gate_scales, up_scales], 1)
            .map_err(|e| crate::Error::Format(format!("{module}: concatenating scales: {e:?}")))?;
        let mut fused = Self::new(
            module,
            weight,
            scales,
            shared_signs,
            group_size,
            hadamard_block,
        )?;
        fused.paired = true;
        Ok(fused)
    }

    /// Columns one launch writes: `out` unpaired, `out / 2` paired, because a
    /// paired buffer holds gate rows then up rows and the kernel emits their
    /// product (`_launch`'s `out_cols = n // 2` when paired).
    #[must_use]
    pub fn output_cols(&self) -> i32 {
        if self.paired {
            self.output_dims() / 2
        } else {
            self.output_dims()
        }
    }

    /// Where the up half begins within a paired buffer: `_launch`'s `UOFF`,
    /// zero when unpaired.
    #[must_use]
    pub fn up_offset(&self) -> i32 {
        if self.paired {
            self.output_dims() / 2
        } else {
            0
        }
    }

    /// Take `down_proj`'s block-32 input rotation into this paired module's
    /// epilogue, as `switch_gate_up` does through `_down_proj_h32_spec`.
    ///
    /// `None` means the spec declines and the two launches each do their own
    /// work — always correct, one dispatch slower. Python declines rather than
    /// failing for each condition below, so this does too: a pack whose
    /// `down_proj` is not a compatible `lut4_lm` module simply keeps the
    /// standalone FWHT-32 pass, and the standalone pass is what the epilogue is
    /// bit-identical to.
    ///
    /// `x_dtype` is not checked here: the tile kernel only runs for bf16 or f16
    /// activations, and a call that falls back to the float32 reference reports
    /// that it folded nothing, so the dtype condition is enforced by the launch.
    #[must_use]
    pub fn with_down_rotation(&self, down: &Self) -> Option<Self> {
        use crate::lut4::kernels::{BK, BN};
        // The shader's branch is `PAIR && OUT_H32`, so an unpaired module cannot
        // carry the fold at all.
        if !self.paired {
            return None;
        }
        let out_cols = self.output_cols();
        let eligible =
            // `_down_proj_h32_spec`: only a lut4_lm down module rotating its
            // input in blocks of 32 with sign_mode "pre". This port's
            // `Lut4Switch` has no biases field at all, because
            // `Lut4SwitchLinear` rejects biases for `lut4_lm`, so Python's two
            // bias checks and its bits == 4 check hold by construction.
            down.hadamard_block == 32
            && Self::GROUP_SIZES.contains(&down.group_size)
            && out_cols % down.group_size == 0
            && down.experts() == self.experts()
            // The epilogue's output IS down_proj's input.
            && down.input_dims() == out_cols
            && down.output_dims() % BN == 0
            // `_validate_out_h32`.
            && out_cols % BK == 0
            && out_cols % 32 == 0
            && down.holds_its_shapes();
        if !eligible {
            return None;
        }
        // Python declines when the signs are present but do not fit.
        if let Some(signs) = &down.signs
            && (signs.shape() != [out_cols] || signs.dtype() != Dtype::Int8)
        {
            return None;
        }
        let mut folded = self.clone();
        folded.out_h32 = true;
        folded.out_signs.clone_from(&down.signs);
        Some(folded)
    }

    /// Whether `down` must skip its own input rotation because this module's
    /// epilogue already applied it.
    #[must_use]
    pub fn rotates_down_input(&self) -> bool {
        self.out_h32
    }

    /// Input width.
    #[must_use]
    pub fn input_dims(&self) -> i32 {
        self.weight.shape()[2] * 8
    }

    /// Output width.
    #[must_use]
    pub fn output_dims(&self) -> i32 {
        self.weight.shape()[1]
    }

    /// Number of experts.
    #[must_use]
    pub fn experts(&self) -> i32 {
        self.weight.shape()[0]
    }
}

/// `_validate_lut4_signs` (`qwen4_exp.py:3157`): `int8`, shape `[inputs]`,
/// every value ±1.
fn check_signs(module: &str, signs: &Array, inputs: i32) -> Result<()> {
    if signs.dtype() != Dtype::Int8 || signs.shape() != [inputs] {
        return Err(crate::Error::Format(format!(
            "{module}: hadamard_in_signs are {:?} {:?}, not int8 [{inputs}]",
            signs.dtype(),
            signs.shape()
        )));
    }
    let values = signs
        .try_as_slice::<i8>()
        .map_err(|e| crate::Error::Format(format!("{module}: hadamard_in_signs: {e:?}")))?;
    if let Some(bad) = values.iter().find(|&&s| s != 1 && s != -1) {
        return Err(crate::Error::Format(format!(
            "{module}: a hadamard_in_signs value is {bad}, not ±1"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        DenseLinear, Lut4Half, Lut4Switch, QuantizedLinear, QuantizedRowStable, QuantizedRows,
        RowStable, RowStableKernels,
    };
    use crate::{Error, Result};
    use mlx_rs::ops::indexing::IndexOp;
    use mlx_rs::ops::{QuantizationMode, QuantizeOptions, concatenate, quantize};
    use mlx_rs::{Array, Dtype, random};

    /// One half as `paired_from` takes it.
    fn half(weight: Array, scales: Array, signs: Option<Array>) -> Lut4Half {
        Lut4Half {
            weight,
            scales,
            signs,
        }
    }

    /// A `lut4_lm` half: codes `[experts, out, inputs / 8]` `uint32`, scales
    /// `[experts, out, inputs / group]` f16, and `inputs` signs of +1.
    fn lut4_half(experts: i32, out: i32, inputs: i32, group: i32) -> Result<(Array, Array, Array)> {
        let codes = Array::from_slice(
            &vec![1_u32; usize::try_from(experts * out * (inputs / 8)).unwrap_or(0)],
            &[experts, out, inputs / 8],
        );
        let scales = Array::from_slice(
            &vec![0.01_f32; usize::try_from(experts * out * (inputs / group)).unwrap_or(0)],
            &[experts, out, inputs / group],
        )
        .as_dtype(Dtype::Float16)?;
        let signs = Array::from_slice(&vec![1_i8; usize::try_from(inputs).unwrap_or(0)], &[inputs])
            .as_dtype(Dtype::Int8)?;
        Ok((codes, scales, signs))
    }

    /// A paired module is Python's `[experts, 2 * out, in / 8]` buffer: rows
    /// concatenate, the input width and so the group size do not move, and one
    /// sign vector serves both halves.
    #[test]
    fn pairing_concatenates_rows_and_keeps_the_group() -> Result<()> {
        let (gw, gs, signs) = lut4_half(2, 4, 64, 64)?;
        let (uw, us, _) = lut4_half(2, 4, 64, 64)?;
        let fused = Lut4Switch::paired_from(
            "switch_mlp",
            half(gw, gs, Some(signs.clone())),
            half(uw, us, Some(signs)),
            None,
            32,
        )?;
        assert!(fused.paired);
        assert_eq!(fused.weight.shape(), [2, 8, 8]);
        assert_eq!(fused.scales.shape(), [2, 8, 1]);
        assert_eq!(fused.group_size, 64, "concatenating rows keeps the group");
        assert_eq!(fused.input_dims(), 64);
        assert_eq!(fused.output_dims(), 8, "the buffer holds both halves");
        assert_eq!(fused.output_cols(), 4, "one launch writes one projection");
        assert_eq!(
            fused.up_offset(),
            4,
            "the up half begins after the gate rows"
        );
        Ok(())
    }

    /// An unpaired module writes its whole width from offset zero.
    #[test]
    fn an_unpaired_module_writes_its_own_rows() -> Result<()> {
        let (w, s, signs) = lut4_half(2, 4, 64, 64)?;
        let one = Lut4Switch::new("switch_mlp", w, s, Some(signs), None, 32)?;
        assert!(!one.paired);
        assert_eq!(one.output_cols(), one.output_dims());
        assert_eq!(one.up_offset(), 0);
        Ok(())
    }

    /// The kernel addresses the up half at `UOFF`, so halves that differ would
    /// read the wrong rows; Python refuses them and so does this.
    #[test]
    fn pairing_refuses_halves_the_pack_disagrees_about() -> Result<()> {
        let (gw, gs, signs) = lut4_half(2, 4, 64, 64)?;
        let cases: Vec<(&str, Array, Array, Option<Array>)> = {
            let (bad_rows, bad_scales, _) = lut4_half(2, 6, 64, 64)?;
            let (narrow, narrow_scales, _) = lut4_half(2, 4, 32, 32)?;
            vec![
                ("differing rows", bad_rows, bad_scales, Some(signs.clone())),
                (
                    "differing width",
                    narrow,
                    narrow_scales,
                    Some(signs.clone()),
                ),
            ]
        };
        for (what, uw, us, up_signs) in cases {
            let error = Lut4Switch::paired_from(
                "switch_mlp",
                half(gw.clone(), gs.clone(), Some(signs.clone())),
                half(uw, us, up_signs),
                None,
                32,
            )
            .expect_err("halves that differ must not pair");
            assert!(error.to_string().contains("switch_mlp"), "{what}: {error}");
        }
        Ok(())
    }

    /// `_assert_lut4_signs_equal`: the fused module keeps one vector, so signs
    /// that differ by one byte, or present on only one side, are refused.
    #[test]
    fn pairing_refuses_signs_that_are_not_the_same_bytes() -> Result<()> {
        let (gw, gs, signs) = lut4_half(2, 4, 64, 64)?;
        let (uw, us, _) = lut4_half(2, 4, 64, 64)?;
        let other = Array::from_slice(&[-1_i8; 64], &[64]).as_dtype(Dtype::Int8)?;
        let differing = Lut4Switch::paired_from(
            "switch_mlp",
            half(gw.clone(), gs.clone(), Some(signs.clone())),
            half(uw.clone(), us.clone(), Some(other)),
            None,
            32,
        )
        .expect_err("differing signs must not pair");
        assert!(
            differing.to_string().contains("hadamard_in_signs"),
            "{differing}"
        );
        let one_sided = Lut4Switch::paired_from(
            "switch_mlp",
            half(gw, gs, Some(signs)),
            half(uw, us, None),
            None,
            32,
        )
        .expect_err("one sided signs must not pair");
        assert!(
            one_sided.to_string().contains("the other does not"),
            "{one_sided}"
        );
        Ok(())
    }

    /// Both halves without rotation pair cleanly, and keep `hadamard_block` 0.
    #[test]
    fn pairing_both_unsigned_is_allowed() -> Result<()> {
        let (gw, gs, _) = lut4_half(2, 4, 64, 64)?;
        let (uw, us, _) = lut4_half(2, 4, 64, 64)?;
        let fused = Lut4Switch::paired_from(
            "shared_expert",
            half(gw, gs, None),
            half(uw, us, None),
            None,
            0,
        )?;
        assert!(fused.paired);
        assert!(fused.signs.is_none());
        assert_eq!(fused.output_cols(), 4);
        Ok(())
    }

    fn bf16_normal(shape: &[i32], seed: u64) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(Dtype::Bfloat16)?)
    }

    fn projection() -> Result<QuantizedLinear> {
        let (weight, scales, biases) = quantize(
            bf16_normal(&[256, 512], 7)?,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(4),
            },
        )?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases: biases.ok_or_else(|| Error::Format("affine biases".into()))?,
            group_size: 64,
            bits: 4,
        })
    }

    #[test]
    fn row_stable_guards_nest_with_their_kernels() {
        assert_eq!(RowStable::kernels(), None);
        {
            let _outer = RowStable::enter_with(RowStableKernels::NONE);
            assert_eq!(RowStable::kernels(), Some(RowStableKernels::NONE));
            {
                let _inner = RowStable::enter();
                assert_eq!(RowStable::kernels(), Some(RowStableKernels::ALL));
                {
                    let _off = RowStable::suspend();
                    assert!(!RowStable::active());
                }
                assert_eq!(RowStable::kernels(), Some(RowStableKernels::ALL));
            }
            assert_eq!(RowStable::kernels(), Some(RowStableKernels::NONE));
        }
        assert_eq!(RowStable::kernels(), None);
    }

    #[test]
    fn quantized_row_stable_guards_nest_with_their_kernels() {
        assert_eq!(QuantizedRowStable::kernels(), None);
        {
            let _outer = QuantizedRowStable::enter_with(QuantizedRows::Qmv);
            assert_eq!(QuantizedRowStable::kernels(), Some(QuantizedRows::Qmv));
            assert!(!RowStable::active(), "dense and attention stay free rows");
            {
                let _inner = QuantizedRowStable::enter();
                assert_eq!(QuantizedRowStable::kernels(), Some(QuantizedRows::Qproduct));
            }
            assert_eq!(QuantizedRowStable::kernels(), Some(QuantizedRows::Qmv));
        }
        assert_eq!(QuantizedRowStable::kernels(), None);
    }

    #[test]
    fn row_stable_rows_equal_one_row_calls() -> Result<()> {
        let projection = projection()?;
        let x = bf16_normal(&[1, 4, 512], 8)?;
        let one_row = (0..4)
            .map(|row| projection.forward(&x.index((.., row..row + 1))))
            .collect::<Result<Vec<_>>>()?;
        let expected = concatenate(&one_row.iter().collect::<Vec<_>>(), 1)?;
        let stable = {
            let _outer = RowStable::enter();
            {
                let _inner = RowStable::enter();
            }
            assert!(RowStable::active(), "an inner guard restores the outer one");
            projection.forward(&x)?
        };
        assert!(!RowStable::active(), "the mode ends with its guard");
        assert_eq!(stable.shape(), &[1, 4, 256]);
        assert!(stable.eq_values(&expected)?);
        Ok(())
    }

    /// Production's greedy verify row-stabilizes quantized projections only:
    /// the quantized rows equal one-row calls under the narrower guard, while a
    /// dense projection keeps the stock multi-row product even where that
    /// product differs from its one-row calls.
    #[test]
    fn quantized_row_stable_keeps_dense_projections_on_free_rows() -> Result<()> {
        let projection = projection()?;
        let x = bf16_normal(&[1, 4, 512], 8)?;
        let one_row = (0..4)
            .map(|row| projection.forward(&x.index((.., row..row + 1))))
            .collect::<Result<Vec<_>>>()?;
        let expected = concatenate(&one_row.iter().collect::<Vec<_>>(), 1)?;
        let stable = {
            let _guard = QuantizedRowStable::enter();
            projection.forward(&x)?
        };
        assert!(stable.eq_values(&expected)?);

        let mut differing = None;
        'search: for rows in [4, 8, 12, 16] {
            for seed in [9_u64, 11, 13] {
                let dense = DenseLinear {
                    weight: bf16_normal(&[256, 8192], seed)?,
                };
                let streams = bf16_normal(&[1, rows, 8192], seed + 100)?;
                let one_row = (0..rows)
                    .map(|row| dense.forward(&streams.index((.., row..row + 1))))
                    .collect::<Result<Vec<_>>>()?;
                let expected = concatenate(&one_row.iter().collect::<Vec<_>>(), 1)?;
                let stock = dense.forward(&streams)?;
                if !stock.eq_values(&expected)? {
                    differing = Some((dense, streams, stock, expected));
                    break 'search;
                }
            }
        }
        let Some((dense, streams, stock, expected)) = differing else {
            panic!("no tested dense shape rounded its multi-row product unlike its one-row calls");
        };
        let guarded = {
            let _guard = QuantizedRowStable::enter();
            dense.forward(&streams)?
        };
        assert!(
            guarded.eq_values(&stock)?,
            "the quantized-only guard must leave the dense product as the stock multi-row call"
        );
        assert!(
            !guarded.eq_values(&expected)?,
            "the dense product must stay the stock one, not the row-stable one"
        );
        Ok(())
    }

    /// A hyper-connection read's down projection, `[256, 8192]` in bf16: at
    /// four rows MLX's GEMM rounds a few outputs unlike its one-row GEMV.
    #[test]
    fn row_stable_dense_rows_equal_one_row_calls() -> Result<()> {
        let projection = DenseLinear {
            weight: bf16_normal(&[256, 8192], 9)?,
        };
        let x = bf16_normal(&[1, 4, 8192], 10)?;
        let one_row = (0..4)
            .map(|row| projection.forward(&x.index((.., row..row + 1))))
            .collect::<Result<Vec<_>>>()?;
        let expected = concatenate(&one_row.iter().collect::<Vec<_>>(), 1)?;
        let stable = {
            let _guard = RowStable::enter();
            projection.forward(&x)?
        };
        assert_eq!(stable.shape(), &[1, 4, 256]);
        assert!(stable.eq_values(&expected)?);
        Ok(())
    }
}
