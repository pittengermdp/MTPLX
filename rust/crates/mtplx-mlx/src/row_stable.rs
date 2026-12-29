//! The row-stable quantized Metal kernels, ported unchanged from Python: the
//! `qmv` kernel and its launch from `mtplx/row_stable_verify.py`
//! (`_ROW_STABLE_QMV_SOURCE`, `_launch_row_stable_qmv`,
//! `row_stable_quantized_matmul`), and the `qproduct` kernel and its launch
//! from `mtplx/kernels/qwen4_qproduct.py` (`_SOURCE`, `select_launch_config`,
//! `qproduct_matmul`). Every kernel output is proven bit-identical to
//! one-row `quantized_matmul` calls at first use per shape, with a
//! row-by-row fallback, as Python's `row_stable_quantized_matmul` does.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError};

use mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{QuantizedMatmulOptions, quantized_matmul};
use mlx_rs::{Array, Dtype, transforms};

use crate::linear::{
    QuantizedLinear, QuantizedRowStable, QuantizedRows, RowStable, RowStableKernels,
};
use crate::{Error, Result};

const QMV_HEADER: &str = include_str!("kernels/row_stable_qmv_header.metal");
const QMV_SOURCE: &str = include_str!("kernels/row_stable_qmv.metal");
const QPRODUCT_HEADER: &str = include_str!("kernels/qproduct_header.metal");
const QPRODUCT_SOURCE: &str = include_str!("kernels/qproduct.metal");

static KERNEL_CALLS: AtomicU64 = AtomicU64::new(0);
static ROW_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static PROOFS_PASSED: AtomicU64 = AtomicU64::new(0);
static PROOFS_FAILED: AtomicU64 = AtomicU64::new(0);

/// Diagnostic counters of the row-stable kernel dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RowStableStats {
    /// Kernel launches the row-stable dispatch returned.
    pub kernel_calls: u64,
    /// Calls that returned `None` for an active multi-row input and fell back
    /// to one call per row.
    pub row_fallbacks: u64,
    /// Shape proofs the kernels passed.
    pub proofs_passed: u64,
    /// Shape proofs the kernels failed.
    pub proofs_failed: u64,
}

/// A snapshot of the row-stable kernel dispatch counters.
#[must_use]
pub fn row_stable_stats() -> RowStableStats {
    RowStableStats {
        kernel_calls: KERNEL_CALLS.load(Ordering::Relaxed),
        row_fallbacks: ROW_FALLBACKS.load(Ordering::Relaxed),
        proofs_passed: PROOFS_PASSED.load(Ordering::Relaxed),
        proofs_failed: PROOFS_FAILED.load(Ordering::Relaxed),
    }
}

/// MLX 0.32.2's one-row `VPT` (values per lane per block) for `(bits, n, k)`,
/// or 0 when the `qmv` kernel does not cover the shape: Python's
/// `row_stable_lane_vpt`. MLX dispatches `qmv_quad` for `k <= 128`; those tiny
/// widths go through the exact one-row fallback instead of `simd_sum`.
#[must_use]
pub fn lane_vpt(bits: i32, n: i32, k: i32) -> i32 {
    if bits != 4 && bits != 8 {
        return 0;
    }
    if k <= 128 {
        return 0;
    }
    let pack = 32 / bits;
    let fast = n % 8 == 0 && k % (pack * 64) == 0;
    let vpt = if fast { 2 * pack } else { pack };
    if k % (vpt * 32) != 0 {
        return 0;
    }
    vpt
}

/// The `qmv` kernel's launch shape for `(rows, n, k)` at `vpt` values per
/// lane, as `_launch_row_stable_qmv` computes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QmvLaunch {
    /// Threads per threadgroup: 128 while `n <= 16384`, else 256.
    pub threads: i32,
    /// Input rows per chunk.
    pub rch: i32,
    /// Output rows per simdgroup.
    pub nr: i32,
    /// Whether the kernel precomputes per-block input totals in shared memory.
    pub sums: bool,
}

/// `qmv_launch(rows, n, k, vpt)`: the `qmv` launch rule of Python's
/// `_launch_row_stable_qmv`.
#[must_use]
pub fn qmv_launch(rows: i32, n: i32, k: i32, vpt: i32) -> QmvLaunch {
    let nb = k / (vpt * 32);
    let small = n <= 16_384;
    let threads = if small { 128 } else { 256 };
    let rch = rows.min(if small { 8 } else { 4 });
    let nr = if small { 2 } else { 4 };
    let sums = small && rows * nb * 32 * 4 <= 24 * 1024;
    QmvLaunch {
        threads,
        rch,
        nr,
        sums,
    }
}

/// The `qproduct` kernel's launch shape for `(n, bits, rows)`, as Python's
/// `select_launch_config` returns it. `mode` is 1 in every case: quad
/// streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QproductLaunch {
    /// The kernel's quad-streaming mode.
    pub mode: i32,
    /// Threads per threadgroup.
    pub threads: i32,
    /// Output rows per simdgroup.
    pub nr: i32,
    /// Input rows per chunk.
    pub rch: i32,
}

/// `qproduct_launch(n, bits, rows)`: Python's `select_launch_config`, tuned on
/// Apple M5 Max for `(N, K, bits, M)`.
#[must_use]
pub fn qproduct_launch(n: i32, bits: i32, rows: i32) -> QproductLaunch {
    if n >= 131_072 {
        if bits == 8 {
            if rows <= 2 {
                return QproductLaunch {
                    mode: 1,
                    threads: 256,
                    nr: 2,
                    rch: rows,
                };
            }
            return QproductLaunch {
                mode: 1,
                threads: 256,
                nr: 4,
                rch: rows.min(4),
            };
        }
        return QproductLaunch {
            mode: 1,
            threads: 256,
            nr: 4,
            rch: rows.min(4),
        };
    }
    if n >= 65_536 {
        if bits == 8 {
            if rows <= 4 {
                return QproductLaunch {
                    mode: 1,
                    threads: 256,
                    nr: 4,
                    rch: rows.min(4),
                };
            }
            return QproductLaunch {
                mode: 1,
                threads: 256,
                nr: 2,
                rch: rows.min(8),
            };
        }
        return QproductLaunch {
            mode: 1,
            threads: 256,
            nr: 4,
            rch: rows.min(4),
        };
    }
    if bits == 8 {
        if rows <= 8 {
            return QproductLaunch {
                mode: 1,
                threads: 128,
                nr: 2,
                rch: rows,
            };
        }
        if n >= 16_384 && rows == 12 {
            return QproductLaunch {
                mode: 1,
                threads: 128,
                nr: 4,
                rch: 4,
            };
        }
        return QproductLaunch {
            mode: 1,
            threads: 128,
            nr: 2,
            rch: 6,
        };
    }
    QproductLaunch {
        mode: 1,
        threads: if n <= 16_544 { 64 } else { 128 },
        nr: 4,
        rch: rows.min(4),
    }
}

thread_local! {
    /// The `qmv` kernel of this thread, built on first use: a [`MetalKernel`]
    /// is not `Send`, so every thread owns its own.
    static QMV_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
    /// The `qproduct` kernel of this thread, built on first use.
    static QPRODUCT_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// A row-stable kernel: the four inputs `x`, `codes`, `scales`, `biases` and
/// one output `out`, with inputs copied to row-contiguous layout as Python's
/// `mx.fast.metal_kernel` defaults to.
fn row_stable_kernel(name: &str, header: &str, source: &str) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        name,
        &["x", "codes", "scales", "biases"],
        &["out"],
        source,
        MetalKernelOptions {
            header: header.to_owned(),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

fn qmv_kernel() -> Result<MetalKernel> {
    row_stable_kernel("mtplx_row_stable_affine_qmv", QMV_HEADER, QMV_SOURCE)
}

fn qproduct_kernel() -> Result<MetalKernel> {
    row_stable_kernel("mtplx_qwen4_qproduct", QPRODUCT_HEADER, QPRODUCT_SOURCE)
}

/// The one-row `quantized_matmul` of every row of `x` (`[rows, k]`,
/// row-contiguous is ensured by the kernel option), in one `qmv` dispatch,
/// with MLX 0.32.2's one-row arithmetic. Python's `_launch_row_stable_qmv`.
///
/// # Errors
///
/// Fails when the lane layout does not exist for the shape, or when MLX
/// rejects the kernel launch.
pub fn qmv(x: &Array, linear: &QuantizedLinear) -> Result<Array> {
    let n = linear.weight.shape()[0];
    let k = x.shape()[1];
    let bits = linear.bits;
    let vpt = lane_vpt(bits, n, k);
    if vpt == 0 {
        return Err(Error::Format(format!(
            "no row-stable kernel lane layout for bits {bits}, n {n}, k {k}"
        )));
    }
    let rows = x.shape()[0];
    let launch = qmv_launch(rows, n, k, vpt);
    let template_args = vec![
        ("T".to_owned(), TemplateArg::Dtype(x.dtype())),
        ("S".to_owned(), TemplateArg::Dtype(linear.scales.dtype())),
        ("W".to_owned(), TemplateArg::Int(rows)),
        ("K".to_owned(), TemplateArg::Int(k)),
        ("N".to_owned(), TemplateArg::Int(n)),
        ("BITS".to_owned(), TemplateArg::Int(bits)),
        ("G".to_owned(), TemplateArg::Int(linear.group_size)),
        ("VPT".to_owned(), TemplateArg::Int(vpt)),
        ("RCH".to_owned(), TemplateArg::Int(launch.rch)),
        ("THREADS".to_owned(), TemplateArg::Int(launch.threads)),
        ("SUMS".to_owned(), TemplateArg::Bool(launch.sums)),
        ("NR".to_owned(), TemplateArg::Int(launch.nr)),
    ];
    let output = MetalKernelOutput {
        shape: vec![rows, n],
        dtype: x.dtype(),
    };
    let rows_per_group = (launch.threads / 32) * launch.nr;
    let grid = (
        (n + rows_per_group - 1) / rows_per_group * launch.threads,
        1,
        1,
    );
    QMV_KERNEL.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(qmv_kernel()?);
        }
        let kernel = slot
            .as_ref()
            .ok_or_else(|| Error::Format("the qmv kernel is missing".into()))?;
        // SAFETY: The kernel reads only inside the row-contiguous x, codes,
        // scales and biases buffers and writes each element of the [rows, n]
        // output exactly once; Python proves this kernel bit-exact against
        // one-row quantized_matmul on this MLX build.
        Ok(unsafe {
            kernel
                .apply(
                    &[x, &linear.weight, &linear.scales, &linear.biases],
                    &[output],
                    grid,
                    (launch.threads, 1, 1),
                    MetalKernelApplyOptions {
                        template_args,
                        ..Default::default()
                    },
                )?
                .into_iter()
                .next()
                .ok_or_else(|| Error::Format("the qmv kernel returned no output".into()))?
        })
    })
}

/// The one-row `quantized_matmul` of every row of `x` (`[rows, k]`,
/// row-contiguous is ensured by the kernel option), in one `qproduct`
/// dispatch. Python's `qproduct_matmul` launch.
///
/// # Errors
///
/// Fails when the lane layout does not exist for the shape, or when MLX
/// rejects the kernel launch.
pub fn qproduct(x: &Array, linear: &QuantizedLinear) -> Result<Array> {
    let n = linear.weight.shape()[0];
    let k = x.shape()[1];
    let bits = linear.bits;
    let vpt = lane_vpt(bits, n, k);
    if vpt == 0 {
        return Err(Error::Format(format!(
            "no row-stable kernel lane layout for bits {bits}, n {n}, k {k}"
        )));
    }
    let rows = x.shape()[0];
    let launch = qproduct_launch(n, bits, rows);
    let template_args = vec![
        ("T".to_owned(), TemplateArg::Dtype(x.dtype())),
        ("O".to_owned(), TemplateArg::Dtype(x.dtype())),
        ("S".to_owned(), TemplateArg::Dtype(linear.scales.dtype())),
        ("WIDE".to_owned(), TemplateArg::Bool(false)),
        ("W".to_owned(), TemplateArg::Int(rows)),
        ("K".to_owned(), TemplateArg::Int(k)),
        ("N".to_owned(), TemplateArg::Int(n)),
        ("BITS".to_owned(), TemplateArg::Int(bits)),
        ("G".to_owned(), TemplateArg::Int(linear.group_size)),
        ("VPT".to_owned(), TemplateArg::Int(vpt)),
        (
            "RCH".to_owned(),
            TemplateArg::Int(launch.rch.min(rows).max(1)),
        ),
        ("THREADS".to_owned(), TemplateArg::Int(launch.threads)),
        ("NR".to_owned(), TemplateArg::Int(launch.nr)),
        ("MODE".to_owned(), TemplateArg::Int(launch.mode)),
    ];
    let output = MetalKernelOutput {
        shape: vec![rows, n],
        dtype: x.dtype(),
    };
    let rows_per_group = (launch.threads / 32) * launch.nr;
    let grid = (
        (n + rows_per_group - 1) / rows_per_group * launch.threads,
        1,
        1,
    );
    QPRODUCT_KERNEL.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(qproduct_kernel()?);
        }
        let kernel = slot
            .as_ref()
            .ok_or_else(|| Error::Format("the qproduct kernel is missing".into()))?;
        // SAFETY: The kernel reads only inside the row-contiguous x, codes,
        // scales and biases buffers and writes each element of the [rows, n]
        // output exactly once; Python proves this kernel bit-exact against
        // one-row quantized_matmul on this MLX build.
        Ok(unsafe {
            kernel
                .apply(
                    &[x, &linear.weight, &linear.scales, &linear.biases],
                    &[output],
                    grid,
                    (launch.threads, 1, 1),
                    MetalKernelApplyOptions {
                        template_args,
                        ..Default::default()
                    },
                )?
                .into_iter()
                .next()
                .ok_or_else(|| Error::Format("the qproduct kernel returned no output".into()))?
        })
    })
}

/// Which kernel computes a shape's rows, and proves them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum KernelKind {
    /// The `qmv` kernel.
    Qmv,
    /// The `qproduct` kernel.
    Qproduct,
}

/// The identity of a proven shape: the kernel, the projection and input
/// geometry, the quantization and the dtypes the kernel was launched with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ShapeKey {
    kind: KernelKind,
    n: i32,
    k: i32,
    bits: i32,
    group_size: i32,
    rows: i32,
    x_dtype: Dtype,
    scales_dtype: Dtype,
    vpt: i32,
}

/// The identity of a proof class: everything about a shape except its size,
/// as Python's `class_key`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ClassKey {
    kind: KernelKind,
    bits: i32,
    group_size: i32,
    x_dtype: Dtype,
    scales_dtype: Dtype,
    vpt: i32,
}

/// Process-wide verdicts per shape, as Python's `_SHAPE_PROOFS`.
static PROOFS: LazyLock<Mutex<HashMap<ShapeKey, bool>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
/// Process-wide verdicts per proof class, as Python's `_CLASS_PROOFS`.
static CLASS_PROOFS: LazyLock<Mutex<HashMap<ClassKey, bool>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Whether two arrays hold the same bits: Python's `_bit_exact`. Shapes and
/// dtypes must match; 2- and 4-byte dtypes are compared as their integer
/// views, so no arithmetic rounds the comparison.
pub(crate) fn bit_equal(a: &Array, b: &Array) -> Result<bool> {
    if a.shape() != b.shape() || a.dtype() != b.dtype() {
        return Ok(false);
    }
    let view = match a.item_size() {
        2 => Dtype::Uint16,
        4 => Dtype::Uint32,
        _ => return Ok(a.eq_values(b)?),
    };
    Ok(a.view_dtype(view)?.eq_values(&b.view_dtype(view)?)?)
}

/// The one-row `quantized_matmul` of a single row of `x`, the reference every
/// kernel output is proven against: transpose true, the linear's group size
/// and bits, as `QuantizedLinear::matmul` and Python's proof both pass.
fn one_row_matmul(x: &Array, linear: &QuantizedLinear) -> Result<Array> {
    Ok(quantized_matmul(
        x,
        &linear.weight,
        &linear.scales,
        Some(&linear.biases),
        QuantizedMatmulOptions {
            group_size: Some(linear.group_size),
            bits: Some(linear.bits),
            transpose: true,
            ..Default::default()
        },
    )?)
}

/// The proof step: whether every picked row of the kernel output `out` equals
/// its one-row `quantized_matmul` reference, computed and evaluated together
/// with the output. The picked rows are every row when `rows <= 8`, else rows
/// 0, `rows / 2` and `rows - 1`, deduplicated, as Python's proof picks them.
fn prove(out: &Array, x: &Array, linear: &QuantizedLinear, rows: i32) -> Result<bool> {
    let picks: Vec<i32> = if rows <= 8 {
        (0..rows).collect()
    } else {
        let mut picks = vec![0, rows / 2, rows - 1];
        picks.sort_unstable();
        picks.dedup();
        picks
    };
    let refs = picks
        .iter()
        .map(|row| one_row_matmul(&x.index(*row..*row + 1), linear))
        .collect::<Result<Vec<_>>>()?;
    transforms::eval(std::iter::once(out).chain(refs.iter()))?;
    for (row, reference) in picks.iter().zip(&refs) {
        let output_row = out.index(*row..*row + 1);
        if !bit_equal(&output_row, reference)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the kernels may compute this projection at all: the checks
/// Python's `can_use_kernel` makes, minus the stream and mode ones this
/// dispatch has already settled.
fn eligible(x: &Array, linear: &QuantizedLinear, k: i32) -> bool {
    let weight_shape = linear.weight.shape();
    weight_shape.len() == 2
        && linear.weight.dtype() == Dtype::Uint32
        && (linear.bits == 4 || linear.bits == 8)
        && matches!(linear.group_size, 32 | 64 | 128)
        && matches!(
            linear.scales.dtype(),
            Dtype::Bfloat16 | Dtype::Float16 | Dtype::Float32
        )
        && linear.biases.dtype() == linear.scales.dtype()
        && (x.dtype() == linear.scales.dtype() || x.dtype() == Dtype::Float32)
        && k == weight_shape[1] * 32 / linear.bits
        && k % linear.group_size == 0
        && lane_vpt(linear.bits, weight_shape[0], k) != 0
}

/// The port's switch for production's fenced `qproduct` lane on free-row
/// projections.
const FREE_QPRODUCT_ENV: &str = "MTPLX_RS_FREE_QPRODUCT";
static FREE_QPRODUCT_ON: LazyLock<bool> = LazyLock::new(|| {
    std::env::var(FREE_QPRODUCT_ENV).ok().is_some_and(|raw| {
        !matches!(
            raw.trim().to_lowercase().as_str(),
            "0" | "false" | "no" | "off" | "disabled"
        )
    })
});

/// Production's M5 `qproduct` speed fence for native 16-bit activations and
/// scales. The port's pack has no widened projections, so the FP32 and widen
/// branches of `shape_wins_fence` are absent.
fn qproduct_shape_wins(n: i32, k: i32, bits: i32, rows: i32, nax: bool) -> bool {
    let max_rows = if nax { 12 } else { 16 };
    if !(1..=max_rows).contains(&rows) {
        return false;
    }
    if n >= 131_072 {
        return match bits {
            8 => k <= 3072 || rows >= 2,
            4 => rows >= 2,
            _ => false,
        };
    }
    if n >= 65_536 {
        return bits == 8 && rows >= 6;
    }
    if bits == 8 {
        if n >= 10_240 {
            return rows >= 6;
        }
        if (8192..10_240).contains(&n) && n % 8 == 0 && k == 2048 {
            return rows >= 6;
        }
        return (2048..=4096).contains(&n) && k <= 4096 && (6..=8.min(max_rows)).contains(&rows);
    }
    bits == 4 && n >= 16_384 && rows >= 11
}

/// A free-row projection through production's fenced `qproduct` lane, or
/// `None` when the switch, the row window or the geometry keeps the stock
/// `quantized_matmul` call.
///
/// # Errors
///
/// Fails when MLX rejects the reshape or the kernel launch.
pub(crate) fn free_qproduct(x: &Array, linear: &QuantizedLinear) -> Result<Option<Array>> {
    if !*FREE_QPRODUCT_ON || RowStable::active() || QuantizedRowStable::active() {
        return Ok(None);
    }
    let Some((&k, lead)) = x.shape().split_last() else {
        return Ok(None);
    };
    let rows: i32 = lead.iter().product();
    if rows <= 0
        || !eligible(x, linear, k)
        || !matches!(linear.scales.dtype(), Dtype::Bfloat16 | Dtype::Float16)
        || x.dtype() != linear.scales.dtype()
    {
        return Ok(None);
    }
    let n = linear.weight.shape()[0];
    if !qproduct_shape_wins(n, k, linear.bits, rows, crate::tensor_units()) {
        return Ok(None);
    }
    let flat = x.contiguous()?.reshape(&[rows, k])?;
    let out = qproduct(&flat, linear)?;
    let mut shape = lead.to_vec();
    shape.push(n);
    Ok(Some(out.reshape(&shape)?))
}

/// Every row of `x` through the row-stable kernels under [`RowStable`], or
/// `None` when the mode is off or allows no kernel form, the input holds one
/// row, the shape is not covered, or the shape's proof failed: the caller
/// then runs one call per row. A shape's kernel output is proven
/// bit-identical to one-row `quantized_matmul` calls at first use, as
/// Python's `row_stable_quantized_matmul` proves it.
///
/// # Errors
///
/// Fails when MLX rejects the reshape, a kernel launch or a proof's reference
/// call.
pub(crate) fn quantized_rows(x: &Array, linear: &QuantizedLinear) -> Result<Option<Array>> {
    let kernels = match RowStable::kernels() {
        Some(kernels) => kernels,
        None => match QuantizedRowStable::kernels() {
            Some(quantized) => RowStableKernels {
                quantized,
                dense: false,
                attention: false,
            },
            None => return Ok(None),
        },
    };
    let Some((&k, lead)) = x.shape().split_last() else {
        return Ok(None);
    };
    let rows: i32 = lead.iter().product();
    if rows <= 1 || kernels.quantized == QuantizedRows::PerRow {
        if rows > 1 {
            ROW_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(None);
    }
    if !eligible(x, linear, k) {
        ROW_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    }
    let n = linear.weight.shape()[0];
    let vpt = lane_vpt(linear.bits, n, k);
    let kind = if kernels.quantized == QuantizedRows::Qproduct
        && (2..=16).contains(&rows)
        && matches!(linear.scales.dtype(), Dtype::Bfloat16 | Dtype::Float16)
    {
        KernelKind::Qproduct
    } else {
        KernelKind::Qmv
    };
    let shape_key = ShapeKey {
        kind,
        n,
        k,
        bits: linear.bits,
        group_size: linear.group_size,
        rows,
        x_dtype: x.dtype(),
        scales_dtype: linear.scales.dtype(),
        vpt,
    };
    let class_key = ClassKey {
        kind,
        bits: linear.bits,
        group_size: linear.group_size,
        x_dtype: x.dtype(),
        scales_dtype: linear.scales.dtype(),
        vpt,
    };
    let shape_verdict = PROOFS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&shape_key)
        .copied();
    let class_verdict = CLASS_PROOFS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&class_key)
        .copied();
    if shape_verdict == Some(false) || (shape_verdict.is_none() && class_verdict == Some(false)) {
        ROW_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    }
    let flat = x.reshape(&[rows, k])?;
    let out = match kind {
        KernelKind::Qmv => qmv(&flat, linear)?,
        KernelKind::Qproduct => qproduct(&flat, linear)?,
    };
    if shape_verdict.is_none() {
        let verdict = prove(&out, &flat, linear, rows)?;
        PROOFS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(shape_key, verdict);
        if verdict {
            CLASS_PROOFS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(class_key)
                .or_insert(true);
            PROOFS_PASSED.fetch_add(1, Ordering::Relaxed);
        } else {
            CLASS_PROOFS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(class_key, false);
            PROOFS_FAILED.fetch_add(1, Ordering::Relaxed);
            ROW_FALLBACKS.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
    }
    KERNEL_CALLS.fetch_add(1, Ordering::Relaxed);
    // The census mirrors this counter rather than replacing it, so `row_stable_stats()` keeps its existing
    // meaning while a census taken across a block sees this lane too. Omitting it would understate the baseline
    // the grouped lane is measured against, which is the one error a launch counter must not make.
    crate::launches::note("row_stable.kernel");
    let mut out_shape = lead.to_vec();
    out_shape.push(n);
    Ok(Some(out.reshape(&out_shape)?))
}

#[cfg(test)]
mod tests {
    use super::{
        bit_equal, prove, qmv, qproduct, qproduct_shape_wins, quantized_rows, row_stable_stats,
    };
    use crate::linear::{QuantizedLinear, QuantizedRows, RowStable, RowStableKernels};
    use crate::{Error, Result, scalar_of};
    use mlx_rs::ops::indexing::IndexOp;
    use mlx_rs::ops::{QuantizationMode, QuantizeOptions, concatenate, quantize};
    use mlx_rs::{Array, Dtype, random};

    /// A random normal `[shape]` matrix cast to `dtype`, as `linear.rs`'s
    /// tests build their inputs.
    fn normal(shape: &[i32], dtype: Dtype, seed: u64) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(dtype)?)
    }

    /// An affine [`QuantizedLinear`]: a random normal `[n, k]` matrix times
    /// 0.02, cast to `dtype`, quantized at the given group size and bits.
    fn projection(
        n: i32,
        k: i32,
        bits: i32,
        group: i32,
        dtype: Dtype,
        seed: u64,
    ) -> Result<QuantizedLinear> {
        let weight = normal(&[n, k], dtype, seed)?.multiply(&scalar_of(0.02, dtype)?)?;
        let (weight, scales, biases) = quantize(
            &weight,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(group),
                bits: Some(bits),
            },
        )?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases: biases.ok_or_else(|| Error::Format("affine biases".into()))?,
            group_size: group,
            bits,
        })
    }

    /// The one-row reference: the transpose-true `quantized_matmul` of every
    /// row of `x` (`[rows, k]`), concatenated on axis 0.
    fn reference(x: &Array, linear: &QuantizedLinear) -> Result<Array> {
        let rows = x.shape()[0];
        let outs = (0..rows)
            .map(|row| super::one_row_matmul(&x.index(row..row + 1), linear))
            .collect::<Result<Vec<_>>>()?;
        Ok(concatenate(&outs.iter().collect::<Vec<_>>(), 0)?)
    }

    /// The shape a comparison names in its message.
    struct Case {
        n: i32,
        k: i32,
        bits: i32,
        group: i32,
        dtype: Dtype,
        rows: i32,
    }

    impl Case {
        /// The message a failed comparison names.
        fn label(&self) -> String {
            format!(
                "n {n}, k {k}, bits {bits}, group {group}, dtype {dtype:?}, rows {rows}",
                n = self.n,
                k = self.k,
                bits = self.bits,
                group = self.group,
                dtype = self.dtype,
                rows = self.rows
            )
        }
    }

    /// A kernel output against its one-row reference, bit for bit.
    fn assert_bit_equal(out: &Array, expected: &Array, case: &Case) -> Result<()> {
        assert!(bit_equal(out, expected)?, "{}", case.label());
        Ok(())
    }

    #[test]
    fn qmv_and_qproduct_rows_equal_one_row_calls_on_qwen4_shapes() -> Result<()> {
        let shapes = [
            (8192, 2048),
            (512, 2048),
            (2048, 4096),
            (4096, 2048),
            (32, 2048),
            (256, 2048),
            (640, 2048),
            (2048, 512),
            (1, 2048),
        ];
        let mut seed = 99_u64;
        for &(n, k) in &shapes {
            let dtype = Dtype::Bfloat16;
            seed += 1;
            let linear = projection(n, k, 8, 64, dtype, seed)?;
            for rows in 2..=16 {
                let case = Case {
                    n,
                    k,
                    bits: 8,
                    group: 64,
                    dtype,
                    rows,
                };
                seed += 1;
                let x = normal(&[rows, k], dtype, seed)?;
                let expected = reference(&x, &linear)?;
                assert_bit_equal(&qmv(&x, &linear)?, &expected, &case)?;
                assert_bit_equal(&qproduct(&x, &linear)?, &expected, &case)?;
            }
        }
        Ok(())
    }

    #[test]
    fn qmv_and_qproduct_rows_equal_one_row_calls_on_the_vocab_head() -> Result<()> {
        let (n, k) = (248_320, 2048);
        let dtype = Dtype::Bfloat16;
        let mut seed = 300_u64;
        seed += 1;
        let linear = projection(n, k, 8, 64, dtype, seed)?;
        for rows in [2, 3, 5, 8, 12, 16] {
            let case = Case {
                n,
                k,
                bits: 8,
                group: 64,
                dtype,
                rows,
            };
            seed += 1;
            let x = normal(&[rows, k], dtype, seed)?;
            let expected = reference(&x, &linear)?;
            assert_bit_equal(&qmv(&x, &linear)?, &expected, &case)?;
            assert_bit_equal(&qproduct(&x, &linear)?, &expected, &case)?;
        }
        Ok(())
    }

    /// The qproduct head matches MLX's own one-row product for the vocab head
    /// (so a one-row decode is unchanged) and differs from its four-row
    /// product, so the stock-parity verify keeps the stock product and cannot
    /// take production's qproduct lane.
    #[test]
    fn qproduct_matches_one_row_and_differs_from_the_four_row_head() -> Result<()> {
        let (n, k) = (248_320, 2048);
        let dtype = Dtype::Bfloat16;
        let mut seed = 500_u64;
        let linear = projection(n, k, 8, 64, dtype, seed)?;
        for rows in [1, 4] {
            seed += 1;
            let x = normal(&[rows, k], dtype, seed)?;
            let case = Case {
                n,
                k,
                bits: 8,
                group: 64,
                dtype,
                rows,
            };
            let got = qproduct(&x, &linear)?;
            let stock = linear.forward(&x)?;
            let equal = bit_equal(&got, &stock)?;
            if rows == 1 {
                assert!(equal, "qproduct changed the one-row head: {}", case.label());
            } else {
                assert!(
                    !equal,
                    "qproduct unexpectedly matched the stock head: {}",
                    case.label()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn free_qproduct_fence_matches_production_windows() {
        assert!(qproduct_shape_wins(248_320, 2048, 8, 1, true));
        assert!(qproduct_shape_wins(248_320, 2048, 8, 12, true));
        assert!(!qproduct_shape_wins(248_320, 2048, 8, 13, true));
        assert!(!qproduct_shape_wins(12_352, 2048, 8, 4, true));
        assert!(qproduct_shape_wins(12_352, 2048, 8, 6, true));
        assert!(qproduct_shape_wins(12_352, 2048, 8, 12, true));
        assert!(!qproduct_shape_wins(12_352, 2048, 8, 13, true));
        assert!(qproduct_shape_wins(9856, 2048, 8, 8, true));
        assert!(!qproduct_shape_wins(2048, 4096, 8, 4, true));
        assert!(qproduct_shape_wins(2048, 4096, 8, 8, true));
        assert!(!qproduct_shape_wins(2048, 4096, 8, 9, true));
        assert!(qproduct_shape_wins(70_000, 2048, 8, 6, true));
        assert!(!qproduct_shape_wins(70_000, 2048, 8, 5, true));
        assert!(!qproduct_shape_wins(16_640, 2048, 4, 10, true));
        assert!(qproduct_shape_wins(16_640, 2048, 4, 12, true));
    }

    /// The trunk projection shapes of this pack, through the same qproduct
    /// kernel at the widths the free-row fence selects, equal one-row calls.
    #[test]
    fn qproduct_trunk_projections_equal_one_row_calls() -> Result<()> {
        let dtype = Dtype::Bfloat16;
        let mut seed = 900_u64;
        for (n, k) in [(12_352, 2048), (9856, 2048), (2048, 4096)] {
            seed += 1;
            let linear = projection(n, k, 8, 64, dtype, seed)?;
            for rows in [6, 8, 12] {
                seed += 1;
                let x = normal(&[1, rows, k], dtype, seed)?;
                let flat = x.reshape(&[rows, k])?;
                let expected = reference(&flat, &linear)?;
                let case = Case {
                    n,
                    k,
                    bits: 8,
                    group: 64,
                    dtype,
                    rows,
                };
                assert_bit_equal(&qproduct(&flat, &linear)?, &expected, &case)?;
            }
        }
        Ok(())
    }

    #[test]
    fn kernels_cover_four_bits_groups_and_fp16() -> Result<()> {
        let mut seed = 399_u64;
        for bits in [4, 8] {
            for group in [32, 64, 128] {
                for dtype in [Dtype::Bfloat16, Dtype::Float16] {
                    for (n, k) in [(512, 2048), (67, 512)] {
                        seed += 1;
                        let linear = projection(n, k, bits, group, dtype, seed)?;
                        for rows in [2, 5, 16] {
                            let case = Case {
                                n,
                                k,
                                bits,
                                group,
                                dtype,
                                rows,
                            };
                            seed += 1;
                            let x = normal(&[rows, k], dtype, seed)?;
                            let expected = reference(&x, &linear)?;
                            assert_bit_equal(&qmv(&x, &linear)?, &expected, &case)?;
                            assert_bit_equal(&qproduct(&x, &linear)?, &expected, &case)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn kernels_take_f32_inputs_with_16_bit_scales() -> Result<()> {
        let (n, k) = (512, 2048);
        let scales_dtype = Dtype::Bfloat16;
        let mut seed = 600_u64;
        seed += 1;
        let linear = projection(n, k, 8, 64, scales_dtype, seed)?;
        for rows in [2, 4, 9] {
            let case = Case {
                n,
                k,
                bits: 8,
                group: 64,
                dtype: Dtype::Float32,
                rows,
            };
            seed += 1;
            let x = normal(&[rows, k], Dtype::Float32, seed)?;
            let expected = reference(&x, &linear)?;
            assert_bit_equal(&qmv(&x, &linear)?, &expected, &case)?;
            assert_bit_equal(&qproduct(&x, &linear)?, &expected, &case)?;
        }
        Ok(())
    }

    #[test]
    fn qmv_rows_above_sixteen_equal_one_row_calls() -> Result<()> {
        let mut seed = 699_u64;
        for (n, k) in [(2048, 4096), (512, 2048)] {
            let dtype = Dtype::Bfloat16;
            seed += 1;
            let linear = projection(n, k, 8, 64, dtype, seed)?;
            for rows in [17, 24, 32] {
                let case = Case {
                    n,
                    k,
                    bits: 8,
                    group: 64,
                    dtype,
                    rows,
                };
                seed += 1;
                let x = normal(&[rows, k], dtype, seed)?;
                let expected = reference(&x, &linear)?;
                assert_bit_equal(&qmv(&x, &linear)?, &expected, &case)?;
            }
        }
        Ok(())
    }

    #[test]
    fn quantized_rows_returns_the_kernel_under_row_stable() -> Result<()> {
        let (n, k) = (512, 2048);
        let dtype = Dtype::Bfloat16;
        let linear = projection(n, k, 8, 64, dtype, 800)?;
        let x = normal(&[1, 4, 2048], dtype, 801)?;
        let expected = reference(&x.reshape(&[4, 2048])?, &linear)?.reshape(&[1, 4, 512])?;
        let case = Case {
            n,
            k,
            bits: 8,
            group: 64,
            dtype,
            rows: 4,
        };
        let before = row_stable_stats().kernel_calls;
        let out = {
            let _guard = RowStable::enter();
            quantized_rows(&x, &linear)?
        }
        .ok_or_else(|| Error::Format("the kernel returned no output".into()))?;
        assert_bit_equal(&out, &expected, &case)?;
        assert!(
            row_stable_stats().kernel_calls > before,
            "kernel_calls grew"
        );
        {
            let _guard = RowStable::enter_with(RowStableKernels {
                quantized: QuantizedRows::PerRow,
                ..RowStableKernels::ALL
            });
            assert!(quantized_rows(&x, &linear)?.is_none(), "PerRow declines");
        }
        assert!(quantized_rows(&x, &linear)?.is_none(), "outside the mode");
        Ok(())
    }

    #[test]
    fn quantized_rows_declines_shapes_the_kernels_do_not_cover() -> Result<()> {
        let dtype = Dtype::Bfloat16;
        // k = 128: MLX dispatches qmv_quad there; the lane rule declines it.
        let narrow = projection(64, 128, 8, 64, dtype, 900)?;
        let x = normal(&[4, 128], dtype, 901)?;
        let narrow_case = Case {
            n: 64,
            k: 128,
            bits: 8,
            group: 64,
            dtype,
            rows: 4,
        };
        // Bits 6: no kernel lane layout exists.
        let wide = projection(512, 2048, 6, 64, dtype, 902)?;
        let x_wide = normal(&[4, 2048], dtype, 903)?;
        let _guard = RowStable::enter();
        assert!(quantized_rows(&x, &narrow)?.is_none(), "k = 128 declines");
        assert!(quantized_rows(&x_wide, &wide)?.is_none(), "bits 6 declines");
        let expected = reference(&x, &narrow)?;
        assert_bit_equal(&narrow.forward(&x)?, &expected, &narrow_case)?;
        Ok(())
    }

    #[test]
    fn a_wrong_kernel_output_fails_its_proof() -> Result<()> {
        let (n, k) = (512, 2048);
        let rows = 4;
        let linear = projection(n, k, 8, 64, Dtype::Bfloat16, 1000)?;
        let x = normal(&[rows, k], Dtype::Bfloat16, 1001)?;
        let out = qmv(&x, &linear)?;
        assert!(prove(&out, &x, &linear, rows)?, "the kernel output proves");
        let wrong = out.add(&crate::scalar_like(1.0, &out)?)?;
        assert!(!prove(&wrong, &x, &linear, rows)?, "plus one does not");
        Ok(())
    }
}
