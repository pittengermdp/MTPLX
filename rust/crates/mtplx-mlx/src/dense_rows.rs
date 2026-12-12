//! Dense projections of several rows in one launch, every row bit-identical
//! to its one-row `x @ W.T` ([`crate::RowStableKernels::dense`]).
//!
//! On MLX 0.32.2 a one-row `x @ W.T` runs the `gemv` kernel, while several
//! rows run `gemv_wide` (2 to 15 rows on M3 and later GPUs) or a GEMM, which
//! round some outputs differently. A batch of one-row products runs `gemv`
//! over the batch with the one-row call's tiling, as long as MLX keeps the
//! batch: `Matmul::eval_gpu` folds a batch into the row count when the input's
//! batch stride is `rows * K` and the weight's is 0, and the `matmul` front end
//! flattens a batched input against a 2-D weight. So the rows go in as a
//! `[rows, 1, K]` view with batch stride `2 * K` (the first half of each row of
//! a `[rows, 2, K]` array), against the weight broadcast to `[rows, K, N]`.
//! Each shape is proven against one-row calls at its first use; a shape that
//! fails keeps one call per row.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex, PoisonError};

use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{broadcast_to, concatenate, matmul};
use mlx_rs::transforms::eval;
use mlx_rs::{Array, Dtype};

use crate::{Result, RowStable};

/// A proven (or refused) dense shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ShapeKey {
    rows: i32,
    k: i32,
    n: i32,
    dtype: Dtype,
}

/// Each shape's verdict: `true` once its batched gemv equalled one-row
/// calls bit for bit, `false` once it did not.
static PROOFS: LazyLock<Mutex<HashMap<ShapeKey, bool>>> = LazyLock::new(Mutex::default);

fn verdict(key: ShapeKey) -> Option<bool> {
    PROOFS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
        .copied()
}

fn record(key: ShapeKey, proven: bool) {
    PROOFS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(key, proven);
}

/// `x @ weight.T` for every row of `x` (`[..., K]`, `weight` `[N, K]`) as
/// one batched gemv, when the row-stable mode allows dense single launches,
/// `x` has more than one row and the shape has proven bit-identical to
/// one-row calls; `None` otherwise, for the caller's one call per row.
///
/// # Errors
///
/// Fails when the shapes do not match or MLX fails.
pub(crate) fn dense_rows(x: &Array, weight: &Array) -> Result<Option<Array>> {
    if !RowStable::kernels().is_some_and(|kernels| kernels.dense) {
        return Ok(None);
    }
    let shape = x.shape();
    let Some((&k, lead)) = shape.split_last() else {
        return Ok(None);
    };
    let rows: i32 = lead.iter().product();
    if rows <= 1 {
        return Ok(None);
    }
    let n = weight.shape()[0];
    let key = ShapeKey {
        rows,
        k,
        n,
        dtype: x.dtype(),
    };
    let known = verdict(key);
    if known == Some(false) {
        return Ok(None);
    }
    let flat = x.reshape(&[rows, k])?;
    let out = batched_gemv(&flat, weight)?;
    if known.is_none() {
        let proven = prove(&out, &flat, weight)?;
        record(key, proven);
        if !proven {
            return Ok(None);
        }
    }
    let mut out_shape = lead.to_vec();
    out_shape.push(n);
    Ok(Some(out.reshape(&out_shape)?))
}

/// The rows of `x` (`[rows, K]`) times `weight.T` as a batch of one-row
/// products: `[rows, N]`.
fn batched_gemv(x: &Array, weight: &Array) -> Result<Array> {
    let (rows, k) = (x.shape()[0], x.shape()[1]);
    let n = weight.shape()[0];
    let column = x.reshape(&[rows, 1, k])?;
    let strided = concatenate(&[&column, &column], 1)?.index((.., 0..1, ..));
    let weights = broadcast_to(weight.t().expand_dims(0)?, &[rows, k, n])?;
    Ok(matmul(&strided, &weights)?.reshape(&[rows, n])?)
}

/// Whether `out` (the batched rows of `x`) equals one-row `x @ weight.T`
/// calls bit for bit: every row up to 8 rows, else the first, middle and
/// last, as Python's row-stable proofs pick them.
fn prove(out: &Array, x: &Array, weight: &Array) -> Result<bool> {
    let rows = x.shape()[0];
    let picks: Vec<i32> = if rows <= 8 {
        (0..rows).collect()
    } else {
        let mut picks = vec![0, rows / 2, rows - 1];
        picks.dedup();
        picks
    };
    let references = picks
        .iter()
        .map(|&row| Ok(matmul(x.index(row..row + 1), weight.t())?))
        .collect::<Result<Vec<_>>>()?;
    eval(std::iter::once(out).chain(&references))?;
    for (&row, reference) in picks.iter().zip(&references) {
        if !bit_equal(&out.index(row..row + 1), reference)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Shape, dtype and every bit equal: 16- and 32-bit floats compared as
/// unsigned integers, so `-0.0` differs from `0.0` and equal NaNs match.
fn bit_equal(a: &Array, b: &Array) -> Result<bool> {
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        return Ok(false);
    }
    let bits = match a.dtype() {
        Dtype::Bfloat16 | Dtype::Float16 => Dtype::Uint16,
        Dtype::Float32 => Dtype::Uint32,
        _ => return Ok(a.eq_values(b)?),
    };
    Ok(a.view_dtype(bits)?.eq_values(b.view_dtype(bits)?)?)
}

#[cfg(test)]
mod tests {
    use super::{batched_gemv, dense_rows};
    use crate::{DenseLinear, Result, RowStable, RowStableKernels};
    use mlx_rs::ops::concatenate;
    use mlx_rs::ops::indexing::IndexOp;
    use mlx_rs::{Array, Dtype, random};

    fn normal(shape: &[i32], dtype: Dtype, seed: u64) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(dtype)?)
    }

    fn one_row_calls(x: &Array, weight: &Array) -> Result<Array> {
        let rows = x.shape()[0];
        let outs = (0..rows)
            .map(|row| Ok(mlx_rs::ops::matmul(x.index(row..row + 1), weight.t())?))
            .collect::<Result<Vec<_>>>()?;
        Ok(concatenate(&outs.iter().collect::<Vec<_>>(), 0)?)
    }

    /// The hyper-connection read's three projections (`input_mix_weight_down`
    /// `[256, 8192]`, `input_mix_weight_up` `[8192, 256]`, `block_inject_weight`
    /// `[4, 8192]`), in bf16 (the Quality pack) and fp16 (MP-M2's pack), at
    /// every verify width from 2 to 16 rows and at 32 (batched lanes): the
    /// batched gemv equals one-row calls bit for bit, where the stock
    /// multi-row `x @ W.T` does not.
    #[test]
    fn batched_gemv_rows_equal_one_row_calls() -> Result<()> {
        let mut seed = 0;
        let mut stock_differs = 0;
        for dtype in [Dtype::Bfloat16, Dtype::Float16] {
            for (n, k) in [(256, 8192), (8192, 256), (4, 8192)] {
                seed += 1;
                let weight = normal(&[n, k], dtype, seed)?
                    .multiply(Array::from_f32(0.02))?
                    .as_dtype(dtype)?;
                for rows in (2..=16).chain([32]) {
                    seed += 1;
                    let x = normal(&[rows, k], dtype, seed)?;
                    let expected = one_row_calls(&x, &weight)?;
                    assert!(
                        super::bit_equal(&batched_gemv(&x, &weight)?, &expected)?,
                        "{dtype:?} [{n}, {k}], {rows} rows"
                    );
                    let stock = mlx_rs::ops::matmul(&x, weight.t())?;
                    if !super::bit_equal(&stock, &expected)? {
                        stock_differs += 1;
                    }
                }
            }
        }
        assert!(
            stock_differs > 0,
            "the stock multi-row matmul equalled one-row calls on every shape"
        );
        Ok(())
    }

    /// Under the mode with dense single launches, `DenseLinear::forward`
    /// takes the batched gemv and keeps the input's leading shape; with them
    /// off, and outside the mode, it declines.
    #[test]
    fn dense_rows_follows_the_mode() -> Result<()> {
        let weight = normal(&[256, 8192], Dtype::Bfloat16, 7)?;
        let x = normal(&[1, 4, 8192], Dtype::Bfloat16, 8)?;
        let expected = one_row_calls(&x.reshape(&[4, 8192])?, &weight)?.reshape(&[1, 4, 256])?;
        let linear = DenseLinear {
            weight: weight.clone(),
        };
        {
            let _mode = RowStable::enter();
            let got = dense_rows(&x, &weight)?.expect("a proven dense shape");
            assert!(super::bit_equal(&got, &expected)?);
            assert!(super::bit_equal(&linear.forward(&x)?, &expected)?);
        }
        {
            let _mode = RowStable::enter_with(RowStableKernels {
                dense: false,
                ..RowStableKernels::ALL
            });
            assert!(dense_rows(&x, &weight)?.is_none());
            assert!(super::bit_equal(&linear.forward(&x)?, &expected)?);
        }
        assert!(dense_rows(&x, &weight)?.is_none());
        let one = x.index((.., 0..1));
        let _mode = RowStable::enter();
        assert!(dense_rows(&one, &weight)?.is_none());
        Ok(())
    }
}
