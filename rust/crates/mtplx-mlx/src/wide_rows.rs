//! A prompt chunk's quantized projection as one dequantize and one dense multiply.
//!
//! On a GPU with tensor units, from [`MIN_ROWS`] rows and [`MIN_OUTPUTS`] outputs, MLX's `quantized_matmul` and a
//! dense `matmul` by the dequantized matrix give the same bits, and the second form lets MLX schedule the dequantize
//! apart from the multiply. Only one matrix is dequantized at a time, and its copy ends with the multiply.
//!
//! Python's `_prefill_dq_gemm_applies` asks for the rows alone. The outputs matter too: MLX splits a small product
//! along its inner dimension and adds the parts, by one rule for the dense call (inputs at least three times the
//! rows and the outputs, or over twice both up to 1,024) and another for the quantized one (under 512 tiles of 32 by
//! 32 outputs). Where one splits and the other does not, they round differently: at 1,024 rows and 2,048 inputs, in
//! 97,949 of a 256-output projection's 262,144 values. Neither splits what this lane takes.
//!
//! `MTPLX_QWEN4_PREFILL_DQ_GEMM` (`0`, `false`, `no`, `off`) turns the lane off; [`WideRows`] overrides it on one
//! thread, for tools that run both arms in one process.

use std::cell::Cell;
use std::sync::LazyLock;

use mlx_rs::Array;
use mlx_rs::ops::{DequantizeOptions, QuantizationMode, dequantize, matmul};

use crate::{Error, QuantizedLinear, Result};

/// The environment switch of the lane.
pub const SWITCH: &str = "MTPLX_QWEN4_PREFILL_DQ_GEMM";

/// The fewest rows the lane takes: below it a forward is a short prompt, a verify or a decode step.
pub const MIN_ROWS: i32 = 512;

/// The fewest outputs of a projection the lane takes.
pub const MIN_OUTPUTS: i32 = 2048;

thread_local! {
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// [`SWITCH`], read once: on unless it says off.
static SWITCHED: LazyLock<bool> = LazyLock::new(|| {
    let raw = std::env::var(SWITCH).unwrap_or_default();
    !["0", "false", "no", "off"].contains(&raw.trim().to_ascii_lowercase().as_str())
});

/// A thread's choice of the lane, in place of [`SWITCH`], until the guard drops.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct WideRows {
    previous: Option<bool>,
}

impl WideRows {
    /// Turn the lane on, where this GPU's rule allows it, or off.
    pub fn force(on: bool) -> Self {
        Self {
            previous: FORCED.replace(Some(on)),
        }
    }

    /// Whether the lane is on for this thread.
    #[must_use]
    pub fn enabled() -> bool {
        FORCED.get().unwrap_or(*SWITCHED)
    }
}

impl Drop for WideRows {
    fn drop(&mut self) {
        FORCED.set(self.previous);
    }
}

/// `x @ W.T` through the dequantized `linear`, or `None` where the lane leaves the call alone.
pub(crate) fn dense(x: &Array, linear: &QuantizedLinear) -> Result<Option<Array>> {
    let rows: i32 = x.shape()[..x.ndim().saturating_sub(1)].iter().product();
    if rows < MIN_ROWS
        || linear.out_features() < MIN_OUTPUTS
        || x.dim(-1) >= 3 * linear.out_features()
        || x.dtype() != linear.scales.dtype()
        || !WideRows::enabled()
        || !crate::tensor_units()
    {
        return Ok(None);
    }
    crate::launches::note("affine.dense_wide");
    let weight = dequantize(
        &linear.weight,
        &linear.scales,
        &linear.biases,
        DequantizeOptions {
            mode: QuantizationMode::Affine,
            group_size: Some(linear.group_size),
            bits: Some(linear.bits),
        },
    )
    .map_err(|e| Error::Format(format!("a projection's dequantize: {e}")))?;
    Ok(Some(matmul(x, weight.t())?))
}

#[cfg(test)]
mod tests {
    use mlx_rs::ops::{QuantizationMode, QuantizeOptions, quantize};
    use mlx_rs::transforms::eval;
    use mlx_rs::{Array, Dtype, random};

    use super::{MIN_OUTPUTS, MIN_ROWS, WideRows};
    use crate::{Error, QuantizedLinear, Result, launches, tensor_units};

    fn normal(shape: &[i32], scale: f32, seed: u64) -> Result<Array> {
        Ok(
            random::normal::<f32>(shape, None, Some(scale), &random::key(seed)?)?
                .as_dtype(Dtype::Bfloat16)?,
        )
    }

    fn quantized(out: i32, input: i32, bits: i32, group_size: i32) -> Result<QuantizedLinear> {
        let (weight, scales, biases) = quantize(
            &normal(&[out, input], 0.02, 1)?,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(group_size),
                bits: Some(bits),
            },
        )
        .map_err(|e| Error::Format(e.to_string()))?;
        let biases = biases.ok_or_else(|| Error::Format("no biases".into()))?;
        eval([&weight, &scales, &biases])?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases,
            group_size,
            bits,
        })
    }

    /// The packs' projection shapes at the row counts of prompt chunks and their tails: the same bits as the stock
    /// call, through the lane exactly where its rule says.
    #[test]
    fn the_dense_multiply_equals_the_quantized_one() -> Result<()> {
        for (out, input, bits, group) in [
            (12_352, 2048, 8, 64),
            (8192, 2048, 8, 64),
            (2048, 4096, 8, 64),
            (2048, 512, 8, 64),
            (12_352, 2560, 4, 32),
            (2560, 4096, 4, 32),
            (640, 2048, 8, 64),
            (256, 2048, 8, 64),
        ] {
            let linear = quantized(out, input, bits, group)?;
            for rows in [MIN_ROWS - 1, MIN_ROWS, 593, 1024, 1109, 2048, 4096] {
                let x = normal(&[1, rows, input], 1.0, 7 + u64::from(rows.unsigned_abs()))?;
                let run = |on: bool| -> Result<(Array, u32)> {
                    let _arm = WideRows::force(on);
                    let _ = launches::take();
                    let y = linear.forward(&x)?.view_dtype(Dtype::Uint16)?;
                    Ok((y, launches::take().matching("affine.dense_wide")))
                };
                let ((want, none), (got, count)) = (run(false)?, run(true)?);
                let label = format!("{out}x{input} {bits}-bit, {rows} rows");
                assert_eq!(none, 0, "{label}");
                let served = rows >= MIN_ROWS && out >= MIN_OUTPUTS && tensor_units();
                assert_eq!(count, u32::from(served), "{label}");
                assert!(got.eq_exact(&want)?, "{label}");
            }
        }
        Ok(())
    }
}
