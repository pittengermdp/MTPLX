//! The activation lookup tables `moe_grouped_verify` indexes instead of evaluating a transcendental.
//!
//! `moe_grouped_verify` replaces `silu(gate) * up` and the shared-expert gate sigmoid with a table lookup
//! addressed by the raw 16-bit input pattern, so the fused `MoE` kernels never run `exp`. That turns two
//! expressions into a **byte contract**: 65,536 entries each, one per bit pattern of the dtype, including the
//! patterns that round to signed zero and the NaN/Inf patterns the sweep walks past the finite ones.
//!
//! Getting an entry wrong is not a small numerical difference. The table's output feeds the routed expert
//! product, so a single ulp at one input pattern is a different bf16 weight on the way to the logits, and that
//! is what a token-parity gate reports as a routing flip. So these functions are checked entry-for-entry
//! against a dump of the running module (`rust/tools/parity/moe_table_ref.py`), not against a float
//! reimplementation that agrees "to within rounding".
//!
//! Three facts from that dump shape the spelling here, all of them measured rather than assumed:
//!
//! * **The table is per-backend.** The same expression on CPU differs from Metal on 1,215 of 65,536 patterns,
//!   starting at pattern `0x0002`. The contract is the Metal one, because that is the only device the lane runs
//!   on, so these builders must evaluate on the default GPU stream like the rest of the crate.
//! * **`silu` compiled and eager are the same table** here (0 differing patterns), which is why Python's
//!   `_tables_for_context` can take the compiled table regardless of context.
//! * **The two gate spellings are not the same table.** `mx.sigmoid(x) * 1` and `mx.sigmoid(x)` differ at
//!   pattern `0xc0db` (-6.84375): fused gives `0x3a8c`, plain `0x3a8b`. It is not a tie — the exact sigmoid is
//!   `0.00106496267` against a midpoint of `0.00106430054`, so round-to-nearest is `0x3a8c` and the plain arm
//!   is a ulp low. Multiplying by exactly 1.0 is not a no-op through MLX's compiled path, so the two variants
//!   are built and kept apart rather than collapsed into one table.

use mlx_rs::ops::{arange, ones_dtype};
use mlx_rs::{Array, Dtype};

use crate::cached_compile;
use crate::mlx_rs;

/// Entries in every table: one per 16-bit input pattern.
pub const PATTERNS: usize = 1 << 16;

/// [`PATTERNS`] as a one-element shape. mlx-rs spells shapes in `i32`, and both constants are pinned to the same
/// literal below so neither can drift from a 16-bit pattern space.
const SHAPE: [i32; 1] = [65_536];

const _: () = assert!(PATTERNS == 65_536 && SHAPE[0] == 65_536);

/// `moe_grouped_verify._all_16bit`: every 16-bit pattern of `dtype`, in pattern order.
///
/// Built as `arange(0, 65536, uint32).astype(uint16)` viewed as the float dtype, so index `i` of the result
/// *is* the bit pattern `i` — including the patterns MLX reads as NaN and infinity. A view, not a conversion:
/// `as_dtype` would round the integers into the nearest representable float instead of reinterpreting them.
///
/// # Errors
///
/// Fails when MLX fails to build or run the range.
pub fn all_16bit_patterns(dtype: Dtype) -> mlx_rs::error::Result<Array> {
    let stop = i32::try_from(PATTERNS).unwrap_or(i32::MAX);
    arange::<_, u32>(0, stop, 1)?
        .as_dtype(Dtype::Uint16)?
        .view_dtype(dtype)
}

/// `moe_grouped_verify.silu_table(dtype, compiled=True)`: `silu(gate) * 1` at every input pattern.
///
/// `crate::swiglu` is the port's shapeless-compiled `silu(gate) * x` with the inner `silu` inlined, which is
/// the graph `mx.compile(lambda g, u: nn.silu(g) * u)` traces to. Passing ones for `x` turns the product into
/// the table, and going through the compiled graph is the point: `lib.rs` records that a compiled `silu` is not
/// bit-identical to `x * sigmoid(x)` run as two kernels, so the two-kernel spelling is a different table.
///
/// # Errors
///
/// Fails when MLX fails to build or run the compiled graph.
pub fn silu_table(dtype: Dtype) -> mlx_rs::error::Result<Array> {
    let values = all_16bit_patterns(dtype)?;
    let ones = ones_dtype(&SHAPE, dtype)?;
    crate::swiglu(&values, &ones)
}

/// `moe_grouped_verify.gate_table(dtype, fused)`: the shared-expert gate sigmoid at every input pattern.
///
/// `fused` follows Python's `context != EAGER_PLAIN`, and the two spellings are genuinely different tables —
/// see the module comment on pattern `0xc0db`. The fused arm compiles `sigmoid(x) * o`; the plain arm is the
/// bare `mx.sigmoid`, one kernel, no product.
///
/// # Errors
///
/// Fails when MLX fails to build or run the graph.
pub fn gate_table(dtype: Dtype, fused: bool) -> mlx_rs::error::Result<Array> {
    let values = all_16bit_patterns(dtype)?;
    if fused {
        let ones = ones_dtype(&SHAPE, dtype)?;
        // The same tuple-argument spelling `swiglu` uses, so the trace shape matches Python's
        // `mx.compile(lambda x, o: mx.sigmoid(x) * o)` rather than inventing a new one.
        let f = |(x, o): (&Array, &Array)| mlx_rs::ops::sigmoid(x)?.multiply(o);
        cached_compile!(crate::Binary, f, (&values, &ones))
    } else {
        mlx_rs::ops::sigmoid(values)
    }
}

/// The table's entries as raw 16-bit patterns, index-aligned with the input pattern.
///
/// Views rather than converts, so what comes back is the bits MLX produced and not a re-rounding of them.
///
/// # Errors
///
/// Fails when MLX fails to materialise the table.
pub fn table_bits(table: &Array) -> mlx_rs::error::Result<Vec<u16>> {
    let raw = table.view_dtype(Dtype::Uint16)?.reshape(&SHAPE)?;
    raw.eval()?;
    Ok(raw.as_slice::<u16>().to_vec())
}
