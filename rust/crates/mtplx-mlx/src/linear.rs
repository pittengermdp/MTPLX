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
}

/// How a [`RowStable`] scope computes the rows of a quantized projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
        if let Some(out) = crate::row_stable::quantized_rows(x, self)? {
            return Ok(out);
        }
        project_rows(x, self.out_features(), |rows| self.matmul(rows))
    }

    /// The stock call, or with [`crate::QmmPad16`] on, its rows padded to
    /// 16 where MLX would run `qmv_wide` and 16 rows reach `qmm`
    /// ([`crate::qmm_pad`]).
    fn matmul(&self, x: &Array) -> Result<Array> {
        if let Some(out) = crate::qmm_pad::padded(x, self.out_features(), |x| self.call(x))? {
            return Ok(out);
        }
        self.call(x)
    }

    fn call(&self, x: &Array) -> Result<Array> {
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
        project_rows(x, self.weight.shape()[0], |rows| {
            Ok(matmul(rows, self.weight.t())?)
        })
    }
}

/// `project(x)`, or under [`RowStable`] and for more than one row, `project`
/// of each row on its own, the results joined in `x`'s leading shape with
/// `out_features` last.
fn project_rows(
    x: &Array,
    out_features: i32,
    project: impl Fn(&Array) -> Result<Array>,
) -> Result<Array> {
    let shape = x.shape();
    let (&features, lead) = shape
        .split_last()
        .ok_or_else(|| crate::Error::Format("a projection input needs a feature axis".into()))?;
    let rows: i32 = lead.iter().product();
    if rows <= 1 || !RowStable::active() {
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
        })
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
    use super::{DenseLinear, QuantizedLinear, RowStable, RowStableKernels};
    use crate::{Error, Result};
    use mlx_rs::ops::indexing::IndexOp;
    use mlx_rs::ops::{QuantizationMode, QuantizeOptions, concatenate, quantize};
    use mlx_rs::{Array, Dtype, random};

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
