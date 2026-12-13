//! The exact decode fusions: fewer kernel launches per step, each
//! bit-identical to the stock spelling it replaces.
//!
//! They are the class A rows of the optimization study
//! (`docs/plans/2026-12-11-rust-port-optimization.md`, section 5 rows 5–8 and
//! 11, and section 6's `all+` spellings).
//!
//! Three rules keep them exact (study section 3):
//!
//! * **No fused sigmoid.** MLX's JIT sigmoid differs from its precompiled one
//!   by an ulp in a quarter of f32 inputs, so every standalone `sigmoid` of the
//!   stock path (the hyper-connection mix and inject gates, the attention gate,
//!   GDN's z gate and beta) stays its own launch, and only the arithmetic
//!   around it is compiled.
//! * **Concatenated projections only as one-row calls.** On MLX 0.32.2
//!   `quantized_matmul` switches from `qmv` to `qmv_wide`/`qmm` at a row count
//!   that depends on the output width, and a dense GEMM's tiling depends on it
//!   too. A one-row call computes every output alone, whatever the width, so a
//!   joined projection runs as one call only where each row is a one-row call
//!   (one row, or [`RowStable`]); other calls run each part on its rows of the
//!   joined weight, the same bytes as its own tensors.
//! * **Powers of two only.** The hyper-connection fold scales by 1/4, which
//!   bf16 and f32 carry exactly; it is not used for an fp16 pack (subnormals).
//!
//! Each fusion group ([`Fusion`]) has its own switch, read once at load into a
//! [`Glue`]. A group whose switch is unset is on only where its identity was
//! measured: a GPU with tensor units (M5 class) and bf16 weights
//! ([`Glue::measured`]).

use std::fmt;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::error::Exception;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, take_along_axis};
use mtplx_mlx::mlx_rs::ops::{concatenate, rsqrt, split_at_indices, sum_axis};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Device, DeviceInfoValue, Dtype};
use mtplx_mlx::{
    Binary, DenseLinear, Many, QuantizedLinear, RowStable, Ternary, Unary, cached_compile,
    scalar_like,
};

use crate::Result;

/// A group of exact fusions with its own switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fusion {
    /// Hyper-connections (study row 5): the read's down and inject weights
    /// joined, its 1/4 and the stream mean folded into the norm weight, and
    /// one compiled write. Switch `MTPLX_QWEN4_EXACT_HC_GLUE`.
    Hyper,
    /// GDN (row 6): the four input projections joined, the q/k l2 norms
    /// compiled, and the gated norm's product compiled around its sigmoid.
    /// Switch `MTPLX_QWEN4_EXACT_GDN_GLUE`.
    Gdn,
    /// Attention (row 7): a `RoPE` table, the rotation compiled, the output gate
    /// applied before the head merge, and q, k and v joined. Switch
    /// `MTPLX_QWEN4_EXACT_ATTN_GLUE`.
    Attention,
    /// Experts (row 11 and section 6): the router's renorm compiled and the
    /// router, shared gate and shared up projections joined. Switch
    /// `MTPLX_QWEN4_EXACT_MOE_GLUE`.
    Moe,
}

impl Fusion {
    /// Every group, in switch order.
    pub const EVERY: [Self; 4] = [Self::Hyper, Self::Gdn, Self::Attention, Self::Moe];

    /// The environment switch that turns the group on (`1`) or off (`0`,
    /// `false`, `no` or `off`); unset, [`Glue::measured`] decides.
    #[must_use]
    pub const fn switch(self) -> &'static str {
        match self {
            Self::Hyper => "MTPLX_QWEN4_EXACT_HC_GLUE",
            Self::Gdn => "MTPLX_QWEN4_EXACT_GDN_GLUE",
            Self::Attention => "MTPLX_QWEN4_EXACT_ATTN_GLUE",
            Self::Moe => "MTPLX_QWEN4_EXACT_MOE_GLUE",
        }
    }

    /// The group's short name in load reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Hyper => "hc",
            Self::Gdn => "gdn",
            Self::Attention => "attn",
            Self::Moe => "moe",
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Hyper => 0,
            Self::Gdn => 1,
            Self::Attention => 2,
            Self::Moe => 3,
        }
    }
}

/// Which exact fusions a model runs, decided once at load from
/// [`Glue::measured`] and the switches. A group that is off keeps the stock
/// tensors and spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glue {
    on: [bool; 4],
}

impl Glue {
    /// Every fusion on: the default on an M5-class GPU with bf16 weights.
    pub const ALL: Self = Self { on: [true; 4] };

    /// Every fusion off: the stock path.
    pub const STOCK: Self = Self { on: [false; 4] };

    /// This set with `fusion` turned on or off.
    #[must_use]
    pub const fn with(mut self, fusion: Fusion, on: bool) -> Self {
        self.on[fusion.index()] = on;
        self
    }

    /// Whether `fusion` is on.
    #[must_use]
    pub const fn has(self, fusion: Fusion) -> bool {
        self.on[fusion.index()]
    }
}

impl Glue {
    /// The fusions measured bit-identical for weights of `dtype` on this Mac,
    /// each group's default: all of them on a GPU with tensor units (M5
    /// class) and bf16 weights, none elsewhere.
    ///
    /// The study measured identity per (GPU, dtype, rows) (section 3): on M2
    /// the GDN input join differs at 6–32 rows, and in fp16 the 1/4 fold and
    /// a fused gated-norm sigmoid differ. This code avoids those spellings
    /// (joins run as one-row calls only, no fused sigmoid, no fold in fp16),
    /// but its identity tests ran on an M5 with bf16 only, so other machines
    /// and dtypes keep the stock path unless a switch turns a group on.
    #[must_use]
    pub fn measured(dtype: Dtype) -> Self {
        if dtype == Dtype::Bfloat16 && tensor_unit_gpu() {
            Self::ALL
        } else {
            Self::STOCK
        }
    }
}

/// The groups that are on, by short name, or `none`.
impl fmt::Display for Glue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let on: Vec<&str> = Fusion::EVERY
            .iter()
            .filter(|&&fusion| self.has(fusion))
            .map(|fusion| fusion.name())
            .collect();
        if on.is_empty() {
            f.write_str("none")
        } else {
            f.write_str(&on.join(" "))
        }
    }
}

/// Whether this Mac's GPU has the tensor units MLX's NAX kernels use, decided
/// as MLX 0.32.2's `is_nax_available` (and Python's `nax_detect`) decide it:
/// the hardware alone, since MLX picks its kernels by it.
fn tensor_unit_gpu() -> bool {
    static TENSOR_UNITS: OnceLock<bool> = OnceLock::new();
    *TENSOR_UNITS.get_or_init(|| {
        let architecture = Device::gpu().info().ok().and_then(|info| match info.get("architecture") {
            Some(DeviceInfoValue::String(name)) => Some(name.clone()),
            _ => None,
        });
        let macos = std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
            .ok()
            .and_then(|plist| plist_string(&plist, "ProductVersion"));
        matches!((macos, architecture), (Some(macos), Some(architecture)) if tensor_units(&macos, &architecture))
    })
}

/// The string after `<key>{key}</key>` in a property list.
fn plist_string(plist: &str, key: &str) -> Option<String> {
    let rest = &plist[plist.find(&format!("<key>{key}</key>"))?..];
    let start = rest.find("<string>")? + "<string>".len();
    let end = start + rest[start..].find("</string>")?;
    Some(rest[start..end].trim().to_owned())
}

/// `is_nax_available`'s parser: macOS 26.2 or newer, and an architecture
/// (`applegpu_g17s`) whose last two digits, the generation, are 17 or more,
/// or 18 for the phone class `p`. Unknown formats are no.
pub(crate) fn tensor_units(macos: &str, architecture: &str) -> bool {
    let mut version = macos.trim().split('.');
    let major = version.next().and_then(|major| major.parse::<u32>().ok());
    let minor = version.next().and_then(|minor| {
        let digits: String = minor.chars().take_while(char::is_ascii_digit).collect();
        digits.parse::<u32>().ok()
    });
    let (Some(major), Some(minor)) = (major, minor) else {
        return false;
    };
    if (major, minor) < (26, 2) {
        return false;
    }
    let architecture = architecture.trim().to_ascii_lowercase();
    let [.., tens, ones, class] = architecture.as_bytes() else {
        return false;
    };
    if !tens.is_ascii_digit() || !ones.is_ascii_digit() || !b"pgsd".contains(class) {
        return false;
    }
    let generation = u32::from(tens - b'0') * 10 + u32::from(ones - b'0');
    generation >= if *class == b'p' { 18 } else { 17 }
}

/// The most rows (`B * S`) a call may have to use a shape-specialized compiled
/// function: a decode, verify or block round. MLX keeps a trace per input
/// shape, and a prefill chunk's row count follows the prompt, so longer calls
/// keep the stock spelling and the traces stay few.
pub(crate) const TRACED_ROWS: i32 = 64;

/// Whether a call on `x` (`[B, S, ..]`) is small enough for a
/// shape-specialized compiled function ([`TRACED_ROWS`]).
pub(crate) fn traced(x: &Array) -> bool {
    let shape = x.shape();
    shape.len() >= 2 && shape[0] * shape[1] <= TRACED_ROWS
}

/// Whether every row of a projection of `x` (`[.., features]`) is a one-row
/// call: `x` holds one row, or [`RowStable`] computes its rows one at a time.
pub(crate) fn one_row_calls(x: &Array) -> bool {
    let shape = x.shape();
    let rows: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
    rows <= 1 || RowStable::active()
}

/// A projection whose output rows can be joined with another's.
pub(crate) trait Joinable: Sized {
    /// `x @ W.T` as the projection computes it alone.
    fn project(&self, x: &Array) -> Result<Array>;
    /// The number of output features.
    fn outputs(&self) -> i32;
    /// The projections joined along their outputs, in order, or `None` when
    /// their layouts differ.
    fn join(parts: &[Self]) -> Result<Option<Self>>;
    /// Output rows `start..stop` of the projection, sharing its storage.
    fn rows(&self, start: i32, stop: i32) -> Self;
    /// The arrays to evaluate once a view is taken.
    fn arrays(&self) -> Vec<&Array>;
}

impl Joinable for QuantizedLinear {
    fn project(&self, x: &Array) -> Result<Array> {
        Ok(self.forward(x)?)
    }

    fn outputs(&self) -> i32 {
        self.out_features()
    }

    fn join(parts: &[Self]) -> Result<Option<Self>> {
        let Some(first) = parts.first() else {
            return Ok(None);
        };
        let same = |a: &Array, b: &Array| {
            a.dtype() == b.dtype() && a.ndim() == 2 && a.shape()[1..] == b.shape()[1..]
        };
        if parts.iter().any(|part| {
            part.bits != first.bits
                || part.group_size != first.group_size
                || !same(&part.weight, &first.weight)
                || !same(&part.scales, &first.scales)
                || !same(&part.biases, &first.biases)
        }) {
            return Ok(None);
        }
        let cat = |pick: fn(&Self) -> &Array| -> Result<Array> {
            Ok(concatenate(&parts.iter().map(pick).collect::<Vec<_>>(), 0)?)
        };
        Ok(Some(Self {
            weight: cat(|p| &p.weight)?,
            scales: cat(|p| &p.scales)?,
            biases: cat(|p| &p.biases)?,
            group_size: first.group_size,
            bits: first.bits,
        }))
    }

    fn rows(&self, start: i32, stop: i32) -> Self {
        Self {
            weight: self.weight.index(start..stop),
            scales: self.scales.index(start..stop),
            biases: self.biases.index(start..stop),
            group_size: self.group_size,
            bits: self.bits,
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        vec![&self.weight, &self.scales, &self.biases]
    }
}

impl Joinable for DenseLinear {
    fn project(&self, x: &Array) -> Result<Array> {
        Ok(self.forward(x)?)
    }

    fn outputs(&self) -> i32 {
        self.weight.shape()[0]
    }

    fn join(parts: &[Self]) -> Result<Option<Self>> {
        let Some(first) = parts.first() else {
            return Ok(None);
        };
        if parts.iter().any(|part| {
            part.weight.dtype() != first.weight.dtype()
                || part.weight.ndim() != 2
                || part.weight.shape()[1..] != first.weight.shape()[1..]
        }) {
            return Ok(None);
        }
        let weights: Vec<&Array> = parts.iter().map(|part| &part.weight).collect();
        Ok(Some(Self {
            weight: concatenate(&weights, 0)?,
        }))
    }

    fn rows(&self, start: i32, stop: i32) -> Self {
        Self {
            weight: self.weight.index(start..stop),
        }
    }

    fn arrays(&self) -> Vec<&Array> {
        vec![&self.weight]
    }
}

/// Projections of one input: each with its own tensors (stock), or joined
/// along their outputs. Joined, a call where every row is a one-row call
/// ([`one_row_calls`]) is one projection split after; any other call runs
/// each part on its rows of the joined weight, as the stock path would.
pub(crate) enum Projections<P> {
    /// Each part's own tensors.
    Separate(Vec<P>),
    /// The parts joined.
    Joined {
        /// All parts in one.
        joined: P,
        /// Each part's rows of `joined`.
        parts: Vec<P>,
        /// Where each part after the first starts in the joined output.
        splits: Vec<i32>,
    },
}

impl<P: Joinable> Projections<P> {
    /// `parts` joined when `join` is set and their layouts allow it, else
    /// kept separate. Joining frees the parts' own tensors: the views share
    /// the joined ones.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot concatenate or evaluate the weights.
    pub(crate) fn new(parts: Vec<P>, join: bool) -> Result<Self> {
        if !join || parts.len() < 2 {
            return Ok(Self::Separate(parts));
        }
        let Some(joined) = P::join(&parts)? else {
            return Ok(Self::Separate(parts));
        };
        let mut splits = Vec::with_capacity(parts.len() - 1);
        let mut views = Vec::with_capacity(parts.len());
        let mut start = 0;
        for part in &parts {
            let stop = start + part.outputs();
            if start > 0 {
                splits.push(start);
            }
            views.push(joined.rows(start, stop));
            start = stop;
        }
        eval(
            std::iter::once(&joined)
                .chain(views.iter())
                .flat_map(Joinable::arrays),
        )?;
        Ok(Self::Joined {
            joined,
            parts: views,
            splits,
        })
    }

    /// Every part's projection of `x`, in order.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub(crate) fn forward(&self, x: &Array) -> Result<Vec<Array>> {
        match self {
            Self::Joined { joined, splits, .. } if one_row_calls(x) => {
                Ok(split_at_indices(&joined.project(x)?, splits, -1)?)
            }
            Self::Joined { parts, .. } | Self::Separate(parts) => {
                parts.iter().map(|part| part.project(x)).collect()
            }
        }
    }

    /// Whether the parts are joined.
    #[cfg(test)]
    pub(crate) const fn is_joined(&self) -> bool {
        matches!(self, Self::Joined { .. })
    }
}

/// The hyper-connection write with its inject gate's doubling inside, one
/// launch: `streams + block * (2 * gate)` for `streams` `[.., hc, hidden]`,
/// `block` `[.., 1, hidden]` and `gate` (the inject sigmoid) `[.., hc, 1]`.
/// The stock spelling rounds `2 * gate`, then the product, then the sum to the
/// stream dtype; so does each node here, and doubling is exact.
pub(crate) fn hc_write(streams: &Array, block: &Array, gate: &Array) -> Result<Array> {
    let f = |(streams, block, gate): (&Array, &Array, &Array)| {
        let doubled = scalar_like(2.0, gate)?.multiply(gate)?;
        streams.add(block.multiply(&doubled)?)
    };
    Ok(cached_compile!(Ternary, f, (streams, block, gate))?)
}

/// `x.f32 * x.f32`, the first step of the FLA l2norm, one launch.
fn l2_square(x: &Array) -> std::result::Result<Array, Exception> {
    let f = |x: &Array| {
        let xf = x.as_dtype(Dtype::Float32)?;
        xf.multiply(&xf)
    };
    cached_compile!(Unary, f, x)
}

/// `(x.f32 * rsqrt(sum + 1e-6)).astype(x.dtype)`, the l2norm after its sum,
/// one launch.
fn l2_finish(x: &Array, sum: &Array) -> std::result::Result<Array, Exception> {
    let f = |(x, sum): (&Array, &Array)| {
        let eps = scalar_like(1e-6, sum)?;
        let inv = rsqrt(sum.add(&eps)?)?;
        x.as_dtype(Dtype::Float32)?
            .multiply(&inv)?
            .as_dtype(x.dtype())
    };
    cached_compile!(Binary, f, (x, sum))
}

/// `scale * l2norm(x)` with the same rounding steps, one launch after the sum.
fn l2_finish_scaled(
    x: &Array,
    sum: &Array,
    scale: &Array,
) -> std::result::Result<Array, Exception> {
    let f = |(x, sum, scale): (&Array, &Array, &Array)| {
        let eps = scalar_like(1e-6, sum)?;
        let inv = rsqrt(sum.add(&eps)?)?;
        let normed = x
            .as_dtype(Dtype::Float32)?
            .multiply(&inv)?
            .as_dtype(x.dtype())?;
        scale.multiply(normed)
    };
    cached_compile!(Ternary, f, (x, sum, scale))
}

/// GDN's l2norm of `x` (`[.., dim]`), then times `scale` when given: the
/// stock ops in three launches (square, sum, the rest) instead of seven or
/// eight.
pub(crate) fn l2norm(x: &Array, scale: Option<&Array>) -> Result<Array> {
    let sum = sum_axis(&l2_square(x)?, -1, true)?;
    Ok(match scale {
        Some(scale) => l2_finish_scaled(x, &sum, scale)?,
        None => l2_finish(x, &sum)?,
    })
}

/// GDN's gated norm after its sigmoid: `(gate * normed.f32).astype(normed)`,
/// one launch for the cast and the product.
pub(crate) fn gated_product(gate: &Array, normed: &Array) -> Result<Array> {
    let f = |(gate, normed): (&Array, &Array)| {
        gate.multiply(normed.as_dtype(Dtype::Float32)?)?
            .as_dtype(normed.dtype())
    };
    Ok(cached_compile!(Binary, f, (gate, normed))?)
}

/// `_apply_partial_rope` on `q` and `k` (`[B, S, heads, head_dim]`, normed)
/// with `cos` and `sin` shaped to broadcast over them: the stock ops, compiled
/// per shape, so the casts, products and sum of each run as one launch.
pub(crate) fn rope_pair(q: &Array, k: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array)> {
    let f = |args: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
        let (cos, sin) = (&args[2], &args[3]);
        Ok(vec![
            rotate(&args[0], cos, sin)?,
            rotate(&args[1], cos, sin)?,
        ])
    };
    let inputs = [q.clone(), k.clone(), cos.clone(), sin.clone()];
    let mut out = cached_compile!(Many, f, &inputs, false)?;
    let k = out.pop();
    let q = out.pop();
    q.zip(k)
        .ok_or_else(|| crate::Error::Config("the compiled rotation lost an output".into()))
}

/// The ops of [`crate::attention::apply_partial_rope`], for tracing.
fn rotate(x: &Array, cos: &Array, sin: &Array) -> std::result::Result<Array, Exception> {
    let rot = cos.shape()[cos.ndim() - 1];
    let half = rot / 2;
    let x_rope = x.index((.., .., .., ..rot));
    let x_pass = x.index((.., .., .., rot..));
    let x1 = x_rope.index((.., .., .., ..half));
    let x2 = x_rope.index((.., .., .., half..));
    let rotated = concatenate(&[&x2.negative()?, &x1], -1)?;
    let turned = x_rope
        .as_dtype(Dtype::Float32)?
        .multiply(cos)?
        .add(rotated.as_dtype(Dtype::Float32)?.multiply(sin)?)?
        .as_dtype(x.dtype())?;
    concatenate(&[&turned, &x_pass], -1)
}

/// The router's renorm: the top-k `gates` at `inds`, over their sum. One
/// compiled function (study row 11), traced per shape; the softmax and the
/// `argpartition` stay MLX's own primitives on the same arrays.
pub(crate) fn router_scores(gates: &Array, inds: &Array) -> Result<Array> {
    let f = |(gates, inds): (&Array, &Array)| {
        let scores = take_along_axis(gates, inds, -1)?;
        scores.divide(sum_axis(&scores, -1, true)?)
    };
    Ok(cached_compile!(Binary, f, (gates, inds), false)?)
}

#[cfg(test)]
pub(crate) mod tests {
    use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, take_along_axis};
    use mtplx_mlx::mlx_rs::ops::{
        QuantizationMode, QuantizeOptions, argpartition_axis, quantize, sigmoid, softmax_axis,
        sum_axis,
    };
    use mtplx_mlx::mlx_rs::{Array, Dtype};
    use mtplx_mlx::{DenseLinear, QuantizedLinear, QuantizedSwitch, RowStable, scalar_like};

    use super::{Fusion, Glue, Projections, hc_write, plist_string, router_scores, tensor_units};
    use crate::hyper::residual_write;
    use crate::qsa::tests::bf16_normal;
    use crate::{Error, Result};

    /// The Quality pack's hidden width.
    pub const HIDDEN: i32 = 2048;

    /// The `[batch, rows]` of a decode's calls: one row, three, an MTP3
    /// verify's four, a block-8 verify, and lanes of one and of four rows;
    /// and 16 rows, where a joined `quantized_matmul` over several rows stops
    /// matching its parts' calls on MLX 0.32.2 (the case the one-row rule
    /// guards).
    pub const CALLS: [(i32, i32); 7] = [(1, 1), (1, 3), (1, 4), (1, 8), (1, 16), (3, 1), (2, 4)];

    /// Whether `a` and `b` have the same dtype, shape and bits in every
    /// element (`-0.0` and `0.0` differ, as do two NaNs of other payloads).
    pub fn same_bits(a: &Array, b: &Array) -> Result<bool> {
        if a.dtype() != b.dtype() || a.shape() != b.shape() {
            return Ok(false);
        }
        let word = match a.dtype() {
            Dtype::Bfloat16 | Dtype::Float16 => Some(Dtype::Uint16),
            Dtype::Float32 => Some(Dtype::Uint32),
            _ => None,
        };
        Ok(match word {
            Some(word) => a.view_dtype(word)?.eq_exact(b.view_dtype(word)?)?,
            None => a.eq_exact(b)?,
        })
    }

    /// `1 + 0.25 * normal` of `width`, bf16: a norm weight.
    pub fn norm(width: i32, seed: u64) -> Result<Array> {
        Ok(bf16_normal(&[width], seed)?
            .multiply(Array::from_f32(0.25))?
            .add(Array::from_f32(1.0))?
            .as_dtype(Dtype::Bfloat16)?)
    }

    /// `scale * normal` of `shape`, bf16.
    pub fn scaled(shape: &[i32], seed: u64, scale: f32) -> Result<Array> {
        Ok(bf16_normal(shape, seed)?
            .multiply(Array::from_f32(scale))?
            .as_dtype(Dtype::Bfloat16)?)
    }

    fn quantize8(weight: &Array) -> Result<(Array, Array, Array)> {
        let (weight, scales, biases) = quantize(
            weight,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
            },
        )?;
        let biases = biases.ok_or_else(|| Error::Config("affine biases".into()))?;
        Ok((weight, scales, biases))
    }

    /// An 8-bit group-64 projection `[out, in]` with bf16 scales, as the
    /// Quality pack stores its projections.
    pub fn quantized(out: i32, inputs: i32, seed: u64) -> Result<QuantizedLinear> {
        let (weight, scales, biases) = quantize8(&scaled(&[out, inputs], seed, 0.02)?)?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases,
            group_size: 64,
            bits: 8,
        })
    }

    /// [`quantized`] of each expert: `[experts, out, in]`.
    pub fn switch(experts: i32, out: i32, inputs: i32, seed: u64) -> Result<QuantizedSwitch> {
        let (weight, scales, biases) = quantize8(&scaled(&[experts, out, inputs], seed, 0.02)?)?;
        Ok(QuantizedSwitch {
            weight,
            scales,
            biases,
            group_size: 64,
            bits: 8,
        })
    }

    /// A bf16 dense projection `[out, in]`, `scale * normal`.
    pub fn dense(out: i32, inputs: i32, seed: u64, scale: f32) -> Result<DenseLinear> {
        Ok(DenseLinear {
            weight: scaled(&[out, inputs], seed, scale)?,
        })
    }

    /// `check(batch, rows, seed)` for every call of [`CALLS`], plain and under
    /// [`RowStable`], with a fresh seed each.
    pub fn each_call(mut check: impl FnMut(i32, i32, u64) -> Result<()>) -> Result<()> {
        for (row_stable, base) in [(false, 1000), (true, 2000)] {
            for ((batch, rows), seed) in CALLS.into_iter().zip(base..) {
                let _row_stable = row_stable.then(RowStable::enter);
                check(batch, rows, seed)?;
            }
        }
        Ok(())
    }

    /// The Quality pack's joined projections (GDN's four inputs, attention's
    /// q, k and v, the router and shared expert inputs, the hyper-connection
    /// down and inject heads) give every part the bits of its own call, at
    /// each decode call shape, plain and row-stable.
    #[test]
    fn tensor_units_follow_mlx_rules() {
        for (macos, architecture, expected) in [
            ("27.2", "applegpu_g17s", true),
            ("26.2", "applegpu_g17s", true),
            ("26.2.1", "applegpu_g17d", true),
            ("26.3 (beta)", "applegpu_g17g", true),
            ("26.1", "applegpu_g17s", false),
            ("27.2", "applegpu_g14s", false),
            ("27.2", "applegpu_g16g", false),
            ("27.2", "applegpu_g17p", false),
            ("27.2", "applegpu_g18p", true),
            ("27", "applegpu_g17s", false),
            ("27.2", "applegpu_g17x", false),
            ("27.2", "", false),
            ("", "applegpu_g17s", false),
        ] {
            assert_eq!(
                tensor_units(macos, architecture),
                expected,
                "{macos} {architecture}"
            );
        }
        let plist = "<dict>\n\t<key>ProductName</key>\n\t<string>macOS</string>\n\t<key>ProductVersion</key>\n\t<string>27.2</string>\n</dict>";
        assert_eq!(
            plist_string(plist, "ProductVersion").as_deref(),
            Some("27.2")
        );
        assert_eq!(plist_string(plist, "BuildVersion"), None);
    }

    #[test]
    fn only_bf16_weights_default_to_the_glue() {
        for dtype in [Dtype::Float16, Dtype::Float32] {
            assert_eq!(Glue::measured(dtype), Glue::STOCK);
        }
        let bf16 = Glue::measured(Dtype::Bfloat16);
        assert!(bf16 == Glue::ALL || bf16 == Glue::STOCK);
        assert_eq!(Glue::STOCK.to_string(), "none");
        assert_eq!(Glue::ALL.to_string(), "hc gdn attn moe");
        assert_eq!(
            Glue::STOCK.with(Fusion::Attention, true).to_string(),
            "attn"
        );
    }

    #[test]
    fn joined_projections_equal_their_parts() -> Result<()> {
        let groups: [(&str, &[i32]); 3] = [
            ("gdn", &[8192, 4096, 32, 32]),
            ("attention", &[8192, 512, 512]),
            ("experts", &[256, 512, 512]),
        ];
        for ((name, widths), seed) in groups.into_iter().zip((10u64..).step_by(10)) {
            let parts = widths
                .iter()
                .zip(seed..)
                .map(|(&width, part_seed)| quantized(width, HIDDEN, part_seed))
                .collect::<Result<Vec<_>>>()?;
            let joined = Projections::new(parts.clone(), true)?;
            let separate = Projections::new(parts, false)?;
            assert!(joined.is_joined() && !separate.is_joined(), "{name}");
            each_call(|batch, rows, call_seed| {
                let x = bf16_normal(&[batch, rows, HIDDEN], call_seed)?;
                compare(
                    name,
                    &joined.forward(&x)?,
                    &separate.forward(&x)?,
                    batch,
                    rows,
                )
            })?;
        }
        let heads = vec![
            dense(256, 4 * HIDDEN, 41, 0.02)?,
            dense(4, 4 * HIDDEN, 42, 0.02)?,
        ];
        let joined = Projections::new(heads.clone(), true)?;
        let separate = Projections::new(heads, false)?;
        assert!(joined.is_joined());
        each_call(|batch, rows, seed| {
            let x = bf16_normal(&[batch, rows, 4 * HIDDEN], seed)?;
            compare(
                "hyper heads",
                &joined.forward(&x)?,
                &separate.forward(&x)?,
                batch,
                rows,
            )
        })
    }

    fn compare(name: &str, got: &[Array], want: &[Array], batch: i32, rows: i32) -> Result<()> {
        assert_eq!(got.len(), want.len(), "{name}");
        for (part, (got, want)) in got.iter().zip(want).enumerate() {
            assert!(
                same_bits(got, want)?,
                "{name} part {part}, {batch}x{rows}, row-stable {}",
                RowStable::active()
            );
        }
        Ok(())
    }

    /// The compiled write equals `_hyper_residual_write` with the doubled
    /// gate, bit for bit.
    #[test]
    fn compiled_write_equals_the_stock_write() -> Result<()> {
        for ((batch, rows), seed) in CALLS.into_iter().zip((50u64..).step_by(3)) {
            let streams = bf16_normal(&[batch, rows, 4 * HIDDEN], seed)?;
            let block = bf16_normal(&[batch, rows, HIDDEN], seed + 1)?;
            let gate = sigmoid(bf16_normal(&[batch, rows, 4], seed + 2)?)?;
            let doubled = scalar_like(2.0, &gate)?.multiply(&gate)?;
            let want = residual_write(&streams, &block, &doubled)?;
            let got = hc_write(
                &streams.reshape(&[batch, rows, 4, HIDDEN])?,
                &block.expand_dims(-2)?,
                &gate.expand_dims(-1)?,
            )?
            .reshape(&[batch, rows, -1])?;
            assert!(same_bits(&got, &want)?, "{batch}x{rows}");
        }
        Ok(())
    }

    /// The compiled renorm equals the stock top-k renorm, bit for bit.
    #[test]
    fn compiled_router_renorm_equals_the_stock_one() -> Result<()> {
        for ((batch, rows), seed) in CALLS.into_iter().zip(70u64..) {
            let gates = softmax_axis(bf16_normal(&[batch, rows, 256], seed)?, -1, true)?;
            let inds = argpartition_axis(&gates, -8, -1)?.index((.., .., -8..));
            let scores = take_along_axis(&gates, &inds, -1)?;
            let want = scores.divide(sum_axis(&scores, -1, true)?)?;
            assert!(
                same_bits(&router_scores(&gates, &inds)?, &want)?,
                "{batch}x{rows}"
            );
        }
        Ok(())
    }
}
