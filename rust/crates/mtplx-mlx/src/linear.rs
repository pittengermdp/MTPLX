//! The three projection kinds a quantized MLX pack holds.

use mlx_rs::Array;
use mlx_rs::error::Exception;
use mlx_rs::ops::{GatherQmmOptions, QuantizedMatmulOptions, gather_qmm, matmul, quantized_matmul};

use crate::Result;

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
    /// stock call of `QuantizedLinear.__call__`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes or the quantization options.
    pub fn forward(&self, x: &Array) -> Result<Array> {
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
    /// `x @ W.T` as `nn.Linear.__call__` spells it.
    ///
    /// # Errors
    ///
    /// Fails when the shapes do not match.
    pub fn forward(&self, x: &Array) -> std::result::Result<Array, Exception> {
        matmul(x, self.weight.t())
    }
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
