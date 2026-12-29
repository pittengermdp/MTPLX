//! Production's fused PLE post-projection kernel, with the stock chain's bits.
//!
//! `mtplx/kernels/ple_fast_decode.py` fuses `PLELayer`'s norm, gate, norm and
//! dilated short conv into two launches. Its gate dot accumulates in float32
//! and its gate scales by a reciprocal, so its output is close to the stock
//! PLE chain but not equal to it. This port keeps production's first launch and
//! the stock short conv: MLX's grouped conv is width-dependent in its own
//! right, and the stock short conv already keeps the cache and capture window.
//!
//! The fused launch keeps the stock arithmetic:
//!
//! - the key/query dot accumulates in the element type in MLX's 512-lane
//!   reduction tree, rounds each simdgroup's float sum back to the element
//!   type, and sums the logical simdgroups the same way;
//! - the gate scales by a true bf16 division by `sqrt(H)`, as the stock
//!   `gate / math.sqrt(H)` does, rather than a reciprocal multiply;
//! - the norm gate floor is the element type's `1e-6`, not a float32 one.
//!
//! The lane serves bf16, batch and rows 1 to 16, and `hidden_size == 2048`,
//! where MLX's RMSNorm and row-sum reductions both use 512 logical lanes of
//! four elements. Other shapes keep the stock chain. The caller still runs
//! the stock short conv on the fused normed output, so its cache and capture
//! window are exactly the ones [`crate::Ple::commit`] expects.

use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

const HEADER: &str = include_str!("ple_fast/header.metal");
const NORM_SOURCE: &str = include_str!("ple_fast/norm_gate_norm.metal");
const PRODUCTION_NORM_SOURCE: &str = include_str!("ple_fast/norm_gate_norm_production.metal");
const CONV_SOURCE: &str = include_str!("ple_fast/conv_silu_add.metal");

/// The hidden width whose RMSNorm and row-sum reduction trees this lane
/// reproduces. The pool of Qwen4 packs has this width.
const EXACT_HIDDEN: i32 = 2048;
/// The widest batch production's PLE fast path serves.
const MAX_BATCH: i32 = 16;
/// The most rows production's PLE fast path serves.
const MAX_ROWS: i32 = 16;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct NormKey {
    hidden: i32,
    hc: i32,
    tg: i32,
    eps: u32,
}

thread_local! {
    /// The compiled kernels by geometry. They are built once per geometry on
    /// the thread that runs the forward.
    static NORM_KERNELS: RefCell<HashMap<NormKey, MetalKernel>> = RefCell::new(HashMap::new());
}

/// The fused norm, gate and grouped-norm outputs.
pub(crate) struct PostGather {
    /// `value * sigmoid(gate)`, for the residual add.
    pub(crate) gated: Array,
    /// `GroupedRMSNorm(gated) * norm_conv.weight`, the short conv's input.
    pub(crate) normed: Array,
}

/// The GPU generation number in MLX's architecture name, or 0 when the name
/// has none. Production's `device_threadgroup_cap` uses the same split
/// between the 1024-thread M3 and newer and the 512-thread M1 and M2.
pub(crate) fn gpu_generation() -> i32 {
    let Some(architecture) = mtplx_mlx::gpu_architecture() else {
        return 0;
    };
    let bytes = architecture.as_bytes();
    let mut generation = 0;
    for (index, byte) in bytes.iter().enumerate() {
        if *byte != b'g' {
            continue;
        }
        let mut value = 0;
        let mut digits = false;
        for next in &bytes[index + 1..] {
            if !next.is_ascii_digit() {
                break;
            }
            value = value * 10 + i32::from(*next - b'0');
            digits = true;
        }
        if digits {
            generation = value;
        }
    }
    generation
}

/// Production's high-register threadgroup cap: 1024 on M3 and newer, 256 on
/// M1 and M2 and when the GPU reports no generation.
fn high_register_cap() -> i32 {
    if gpu_generation() >= 15 { 1024 } else { 256 }
}

/// Production's logical reduction lanes for a row of `hidden` values.
fn logical_threads(hidden: i32) -> i32 {
    ((hidden + 127) / 128 * 32).clamp(32, 512)
}

fn norm_header(key: NormKey) -> String {
    let eps = f32::from_bits(key.eps);
    let logical_tg = logical_threads(key.hidden);
    let logical_sg = logical_tg / 32;
    let num_sg = key.tg / 32;
    let sqrt_h = f64::from(key.hidden).sqrt() as f32;
    format!(
        "{HEADER}\n\
         constant constexpr uint HC = {}u;\n\
         constant constexpr uint H = {}u;\n\
         constant constexpr float RMS_EPS = {eps:?}f;\n\
         constant constexpr float SQRT_H = {sqrt_h:?}f;\n\
         constant constexpr uint LOGICAL_TG = {logical_tg}u;\n\
         constant constexpr uint LOGICAL_SG = {logical_sg}u;\n\
         constant constexpr uint TG_THREADS = {}u;\n\
         constant constexpr uint NUM_SG = {num_sg}u;\n\
         constant constexpr uint N_READS = 4u;\n",
        key.hc, key.hidden, key.tg
    )
}

fn build(key: NormKey) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!(
            "mtplx_rs_ple_norm_gate_norm_hc{}_h{}_tg{}_e{:08x}_bf16",
            key.hc, key.hidden, key.tg, key.eps
        ),
        &[
            "key_in",
            "value_in",
            "hidden_in",
            "norm_key_w",
            "norm_query_w",
            "norm_conv_w",
        ],
        &["gate_sig_out", "normed_out", "gated_out"],
        NORM_SOURCE,
        MetalKernelOptions {
            header: norm_header(key),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

/// The fused norms and gate over raw `key` and `value` projections, at batch
/// and rows 1 to 16 in bf16 and `hidden_size == 2048`.
///
/// `None` keeps the stock chain for a geometry, dtype or weight this lane does
/// not serve.
///
/// # Errors
///
/// Fails when MLX rejects a launch or a kernel does not build.
pub(crate) fn post_gather(
    key: &Array,
    value: &Array,
    hidden: &Array,
    norm_key_weight: &Array,
    norm_query_weight: &Array,
    norm_conv_weight: &Array,
    hc_count: i32,
    hidden_size: i32,
    eps: f64,
) -> Result<Option<PostGather>> {
    let exact_dtype = Dtype::Bfloat16;
    if hidden_size != EXACT_HIDDEN
        || hc_count <= 0
        || !eps.is_finite()
        || eps <= 0.0
        || hidden.ndim() != 3
        || hidden.dtype() != exact_dtype
    {
        return Ok(None);
    }
    let channels = hc_count
        .checked_mul(hidden_size)
        .ok_or_else(|| Error::Config("PLE channels overflow".into()))?;
    let [batch, rows, width] = <[i32; 3]>::try_from(hidden.shape())
        .map_err(|_| Error::Config("a three-axis PLE hidden state".into()))?;
    if width != channels
        || !(1..=MAX_BATCH).contains(&batch)
        || !(1..=MAX_ROWS).contains(&rows)
        || key.shape() != [batch, rows, channels]
        || value.shape() != [batch, rows, hidden_size]
        || key.dtype() != exact_dtype
        || value.dtype() != exact_dtype
    {
        return Ok(None);
    }
    let norm_size = usize::try_from(channels).unwrap_or(0);
    for weight in [norm_key_weight, norm_query_weight, norm_conv_weight] {
        if weight.size() != norm_size || weight.dtype() != exact_dtype {
            return Ok(None);
        }
    }

    let key = key.contiguous()?;
    let value = value.contiguous()?;
    let hidden = hidden.contiguous()?;
    let norm_key_weight = norm_key_weight.contiguous()?;
    let norm_query_weight = norm_query_weight.contiguous()?;
    let norm_conv_weight = norm_conv_weight.contiguous()?;

    let logical_tg = logical_threads(hidden_size);
    let tg = high_register_cap().min(logical_tg);
    let eps = mtplx_mlx::narrow(eps);
    let norm_key = NormKey {
        hidden: hidden_size,
        hc: hc_count,
        tg,
        eps: eps.to_bits(),
    };
    let outputs = vec![
        MetalKernelOutput {
            shape: vec![batch, rows, hc_count],
            dtype: exact_dtype,
        },
        MetalKernelOutput {
            shape: vec![batch, rows, channels],
            dtype: exact_dtype,
        },
        MetalKernelOutput {
            shape: vec![batch, rows, channels],
            dtype: exact_dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![("T".to_owned(), TemplateArg::Dtype(exact_dtype))],
        ..Default::default()
    };
    let [_gate_sig, normed, gated] = NORM_KERNELS.with(|cell| -> Result<[Array; 3]> {
        let mut kernels = cell.borrow_mut();
        let kernel = match kernels.entry(norm_key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build(norm_key)?),
        };
        // SAFETY: this module's launch of its source. Every geometry size is
        // baked into the header or the input shape; each threadgroup covers
        // one (row, stream) and writes each gate, normed and gated element
        // once.
        let outputs = unsafe {
            kernel.apply(
                &[
                    &key,
                    &value,
                    &hidden,
                    &norm_key_weight,
                    &norm_query_weight,
                    &norm_conv_weight,
                ],
                &outputs,
                (rows * hc_count * tg, batch, 1),
                (tg, 1, 1),
                options,
            )?
        };
        outputs.try_into().map_err(|outputs: Vec<Array>| {
            Error::Config(format!(
                "the fused PLE norm returned {} outputs",
                outputs.len()
            ))
        })
    })?;

    Ok(Some(PostGather { gated, normed }))
}

/// The production PLE post-gather's two intermediate outputs: the sigmoid
/// gate and the normed conv input.
pub(crate) struct ProductionPostGather {
    /// `sigmoid(gate)` from Python's float32-accumulating gate.
    pub(crate) gate_sig: Array,
    /// `GroupedRMSNorm(value * sigmoid(gate)) * norm_conv.weight`.
    pub(crate) normed: Array,
}

/// The fused dilated depthwise conv, silu and attention-gate add, and the
/// updated conv state.
pub(crate) struct FusedConv {
    /// `value * sigmoid(gate) + silu(conv)`.
    pub(crate) out: Array,
    /// The new `STATE_LEN` tail of the conv window.
    pub(crate) new_state: Array,
}

/// Production's norm and gate header, which uses a reciprocal `sqrt(H)`
/// constant where the stock-bit lane divides by `sqrt(H)`.
fn production_norm_header(key: NormKey) -> String {
    let eps = f32::from_bits(key.eps);
    let logical_tg = logical_threads(key.hidden);
    let logical_sg = logical_tg / 32;
    let num_sg = key.tg / 32;
    let inv_sqrt_h = 1.0 / f64::from(key.hidden).sqrt();
    format!(
        "{HEADER}\n\
         constant constexpr uint HC = {}u;\n\
         constant constexpr uint H = {}u;\n\
         constant constexpr float RMS_EPS = {eps:?}f;\n\
         constant constexpr float INV_SQRT_H = {inv_sqrt_h:?}f;\n\
         constant constexpr uint LOGICAL_TG = {logical_tg}u;\n\
         constant constexpr uint LOGICAL_SG = {logical_sg}u;\n\
         constant constexpr uint TG_THREADS = {}u;\n\
         constant constexpr uint NUM_SG = {num_sg}u;\n\
         constant constexpr uint N_READS = 4u;\n",
        key.hc, key.hidden, key.tg
    )
}

fn build_production_norm(key: NormKey) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!(
            "mtplx_rs_ple_production_norm_gate_norm_hc{}_h{}_tg{}_e{:08x}_bf16",
            key.hc, key.hidden, key.tg, key.eps
        ),
        &[
            "key_in",
            "value_in",
            "hidden_in",
            "norm_key_w",
            "norm_query_w",
            "norm_conv_w",
        ],
        &["gate_sig_out", "normed_out"],
        PRODUCTION_NORM_SOURCE,
        MetalKernelOptions {
            header: production_norm_header(key),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

thread_local! {
    /// The production norm/gate kernels by geometry.
    static PRODUCTION_NORM_KERNELS: RefCell<HashMap<NormKey, MetalKernel>> =
        RefCell::new(HashMap::new());
    /// The production conv/silu/add kernels by geometry.
    static CONV_KERNELS: RefCell<HashMap<ConvKey, MetalKernel>> = RefCell::new(HashMap::new());
}

/// The production conv/silu/add kernel's constants.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ConvKey {
    hc: i32,
    hidden: i32,
    rows: i32,
    kernel: i32,
    dilation: i32,
}

fn conv_header(key: ConvKey) -> String {
    let channels = key.hc * key.hidden;
    let state_len = (key.kernel - 1) * key.dilation;
    format!(
        "{HEADER}\n\
         constant constexpr uint HC = {}u;\n\
         constant constexpr uint H = {}u;\n\
         constant constexpr uint C = {channels}u;\n\
         constant constexpr uint S = {}u;\n\
         constant constexpr uint K = {}u;\n\
         constant constexpr uint DILATION = {}u;\n\
         constant constexpr uint STATE_LEN = {state_len}u;\n",
        key.hc, key.hidden, key.rows, key.kernel, key.dilation
    )
}

fn build_conv(key: ConvKey) -> Result<MetalKernel> {
    Ok(MetalKernel::new(
        &format!(
            "mtplx_rs_ple_conv_silu_add_hc{}_h{}_s{}_k{}_d{}_bf16",
            key.hc, key.hidden, key.rows, key.kernel, key.dilation
        ),
        &[
            "conv_state",
            "normed_in",
            "value_in",
            "gate_sig_in",
            "conv_weight",
        ],
        &["out", "new_state"],
        CONV_SOURCE,
        MetalKernelOptions {
            header: conv_header(key),
            ensure_row_contiguous: true,
            atomic_outputs: false,
        },
    )?)
}

/// `MTPLX_RS_PLE_PRODUCTION`: the two-launch production PLE fast path.
#[must_use]
pub(crate) fn production_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        crate::recurrence::switch_on(
            std::env::var("MTPLX_RS_PLE_PRODUCTION").ok().as_deref(),
            false,
        )
    })
}

/// Production's PLE norm and gate with its float32 dot accumulation and
/// reciprocal `sqrt(H)` scale, at bf16, batch and rows 1 to 16, and
/// `hidden_size == 2048`.
///
/// # Errors
///
/// Fails when MLX rejects a launch or a kernel does not build.
pub(crate) fn production_post_gather(
    key: &Array,
    value: &Array,
    hidden: &Array,
    norm_key_weight: &Array,
    norm_query_weight: &Array,
    norm_conv_weight: &Array,
    hc_count: i32,
    hidden_size: i32,
    eps: f64,
) -> Result<Option<ProductionPostGather>> {
    let exact_dtype = Dtype::Bfloat16;
    if hidden_size != EXACT_HIDDEN
        || hc_count <= 0
        || !eps.is_finite()
        || eps <= 0.0
        || hidden.ndim() != 3
        || hidden.dtype() != exact_dtype
    {
        return Ok(None);
    }
    let channels = hc_count
        .checked_mul(hidden_size)
        .ok_or_else(|| Error::Config("PLE channels overflow".into()))?;
    let [batch, rows, width] = <[i32; 3]>::try_from(hidden.shape())
        .map_err(|_| Error::Config("a three-axis PLE hidden state".into()))?;
    if width != channels
        || !(1..=MAX_BATCH).contains(&batch)
        || !(1..=MAX_ROWS).contains(&rows)
        || key.shape() != [batch, rows, channels]
        || value.shape() != [batch, rows, hidden_size]
        || key.dtype() != exact_dtype
        || value.dtype() != exact_dtype
    {
        return Ok(None);
    }
    let norm_size = usize::try_from(channels).unwrap_or(0);
    for weight in [norm_key_weight, norm_query_weight, norm_conv_weight] {
        if weight.size() != norm_size || weight.dtype() != exact_dtype {
            return Ok(None);
        }
    }

    let key = key.contiguous()?;
    let value = value.contiguous()?;
    let hidden = hidden.contiguous()?;
    let norm_key_weight = norm_key_weight.contiguous()?;
    let norm_query_weight = norm_query_weight.contiguous()?;
    let norm_conv_weight = norm_conv_weight.contiguous()?;

    let logical_tg = logical_threads(hidden_size);
    let tg = high_register_cap().min(logical_tg);
    let norm_key = NormKey {
        hidden: hidden_size,
        hc: hc_count,
        tg,
        eps: mtplx_mlx::narrow(eps).to_bits(),
    };
    let outputs = vec![
        MetalKernelOutput {
            shape: vec![batch, rows, hc_count],
            dtype: exact_dtype,
        },
        MetalKernelOutput {
            shape: vec![batch, rows, channels],
            dtype: exact_dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![("T".to_owned(), TemplateArg::Dtype(exact_dtype))],
        ..Default::default()
    };
    let [gate_sig, normed] = PRODUCTION_NORM_KERNELS.with(|cell| -> Result<[Array; 2]> {
        let mut kernels = cell.borrow_mut();
        let kernel = match kernels.entry(norm_key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build_production_norm(norm_key)?),
        };
        // SAFETY: this module's launch of its source. Every geometry size
        // is baked into the header or the input shape; each threadgroup
        // covers one (row, stream) and writes each gate and normed
        // element once.
        let outputs = unsafe {
            kernel.apply(
                &[
                    &key,
                    &value,
                    &hidden,
                    &norm_key_weight,
                    &norm_query_weight,
                    &norm_conv_weight,
                ],
                &outputs,
                (rows * hc_count * tg, batch, 1),
                (tg, 1, 1),
                options,
            )?
        };
        outputs.try_into().map_err(|outputs: Vec<Array>| {
            Error::Config(format!(
                "the production PLE norm returned {} outputs",
                outputs.len()
            ))
        })
    })?;

    Ok(Some(ProductionPostGather { gate_sig, normed }))
}

/// Production's fused dilated depthwise conv, silu and attention-gate add,
/// returning the per-row conv state's new tail.
///
/// # Errors
///
/// Fails when MLX rejects a launch or a kernel does not build.
pub(crate) fn conv_silu_add(
    normed: &Array,
    value: &Array,
    gate_sig: &Array,
    conv_state: Option<&Array>,
    conv_weight: &Array,
    hc_count: i32,
    hidden_size: i32,
    kernel_size: i32,
    dilation: i32,
) -> Result<Option<FusedConv>> {
    let exact_dtype = Dtype::Bfloat16;
    if hidden_size != EXACT_HIDDEN
        || hc_count <= 0
        || kernel_size < 1
        || dilation < 1
        || normed.ndim() != 3
        || normed.dtype() != exact_dtype
        || value.dtype() != exact_dtype
        || gate_sig.dtype() != exact_dtype
    {
        return Ok(None);
    }
    let channels = hc_count
        .checked_mul(hidden_size)
        .ok_or_else(|| Error::Config("PLE channels overflow".into()))?;
    let [batch, rows, width] = <[i32; 3]>::try_from(normed.shape())
        .map_err(|_| Error::Config("a three-axis PLE hidden state".into()))?;
    let state_len = (kernel_size - 1)
        .checked_mul(dilation)
        .ok_or_else(|| Error::Config("PLE conv state overflow".into()))?;
    if width != channels
        || !(1..=MAX_BATCH).contains(&batch)
        || !(1..=MAX_ROWS).contains(&rows)
        || value.shape() != [batch, rows, hidden_size]
        || gate_sig.shape() != [batch, rows, hc_count]
        || conv_weight.size() != channels as usize * kernel_size as usize
        || conv_weight.dtype() != exact_dtype
    {
        return Ok(None);
    }
    if let Some(state) = conv_state
        && (state.shape() != [batch, state_len, channels] || state.dtype() != exact_dtype)
    {
        return Ok(None);
    }

    let normed = normed.contiguous()?;
    let value = value.contiguous()?;
    let gate_sig = gate_sig.contiguous()?;
    let conv_weight = conv_weight
        .reshape(&[channels, kernel_size])?
        .contiguous()?;
    let zeros;
    let state = match conv_state {
        Some(state) => state.contiguous()?,
        None => {
            zeros = crate::gdn::zeros_of(&[batch, state_len, channels], exact_dtype)?;
            zeros.clone()
        }
    };

    let conv_key = ConvKey {
        hc: hc_count,
        hidden: hidden_size,
        rows,
        kernel: kernel_size,
        dilation,
    };
    let outputs = vec![
        MetalKernelOutput {
            shape: vec![batch, rows, channels],
            dtype: exact_dtype,
        },
        MetalKernelOutput {
            shape: vec![batch, state_len, channels],
            dtype: exact_dtype,
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![("T".to_owned(), TemplateArg::Dtype(exact_dtype))],
        ..Default::default()
    };
    let threads = ((channels + 255) / 256) * 256;
    let [out, new_state] = CONV_KERNELS.with(|cell| -> Result<[Array; 2]> {
        let mut kernels = cell.borrow_mut();
        let kernel = match kernels.entry(conv_key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build_conv(conv_key)?),
        };
        // SAFETY: this module's launch of its source. Every geometry size is
        // baked into the header or the input shape; each thread covers one
        // channel and row and writes each output and state element once.
        let outputs = unsafe {
            kernel.apply(
                &[&state, &normed, &value, &gate_sig, &conv_weight],
                &outputs,
                (threads, batch, 1),
                (256, 1, 1),
                options,
            )?
        };
        outputs.try_into().map_err(|outputs: Vec<Array>| {
            Error::Config(format!(
                "the production PLE conv returned {} outputs",
                outputs.len()
            ))
        })
    })?;

    Ok(Some(FusedConv { out, new_state }))
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::fast::rms_norm;
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::ops::{concatenate, conv1d, maximum, sigmoid, sign, sum_axis};
    use mtplx_mlx::mlx_rs::random;
    use mtplx_mlx::mlx_rs::transforms::eval;
    use mtplx_mlx::{scalar_like, silu};

    use super::*;

    fn normal_array(shape: &[i32], seed: u64) -> Result<Array> {
        let key = random::key(seed)?;
        Ok(random::normal::<f32>(shape, None, None, &key)?.as_dtype(Dtype::Bfloat16)?)
    }

    fn group_norm(x: &Array, weight: &Array, group: i32, eps: f64) -> Result<Array> {
        let shape = x.shape().to_vec();
        let mut grouped = shape[..shape.len() - 1].to_vec();
        grouped.extend([-1, group]);
        let normed = rms_norm(&x.reshape(&grouped)?, None, mtplx_mlx::narrow(eps))?;
        Ok(normed.reshape(&shape)?.multiply(weight)?)
    }

    /// The fused chain gives the stock PLE chain's bits at every served
    /// geometry, including the batch and row counts that route MLX's row sum
    /// through its looped and simple kernels.
    #[test]
    fn fused_post_gather_gives_the_stock_chain_bits() -> Result<()> {
        let (hidden_size, hc, kernel, dilation) = (2048, 4, 4, 3);
        let channels = hc * hidden_size;
        let state_len = (kernel - 1) * dilation;
        let eps = 1e-6;
        for (batch, rows, seed) in [
            (1, 1, 10_u64),
            (1, 4, 20),
            (1, 8, 30),
            (1, 16, 40),
            (2, 4, 50),
        ] {
            let key = normal_array(&[batch, rows, channels], seed + 1)?;
            let value = normal_array(&[batch, rows, hidden_size], seed + 2)?;
            let hidden = normal_array(&[batch, rows, channels], seed + 3)?;
            let norm_key_weight = normal_array(&[channels], seed + 4)?;
            let norm_query_weight = normal_array(&[channels], seed + 5)?;
            let norm_conv_weight = normal_array(&[channels], seed + 6)?;
            let conv_weight = normal_array(&[channels, kernel, 1], seed + 7)?;
            let state = normal_array(&[batch, state_len, channels], seed + 8)?;

            let gate_shape = [batch, rows, hc, hidden_size];
            let key_normed = group_norm(&key, &norm_key_weight, hidden_size, eps)?;
            let query_normed = group_norm(&hidden, &norm_query_weight, hidden_size, eps)?;
            let gate = sum_axis(
                &key_normed
                    .reshape(&gate_shape)?
                    .multiply(&query_normed.reshape(&gate_shape)?)?,
                -1,
                true,
            )?;
            let root = scalar_like(f64::from(hidden_size).sqrt(), &gate)?;
            let gate = gate.divide(&root)?;
            let gate = maximum(gate.abs()?, &scalar_like(1e-6, &gate)?)?
                .sqrt()?
                .multiply(&sign(&gate)?)?;
            let gated = value
                .expand_dims(-2)?
                .multiply(&sigmoid(&gate)?)?
                .reshape(&[batch, rows, channels])?;
            let normed = group_norm(&gated, &norm_conv_weight, hidden_size, eps)?;
            let window = concatenate(&[&state, &normed], 1)?;
            let conv = conv1d(&window, &conv_weight, 1, 0, dilation, channels)?;
            let len = conv.shape()[1];
            let tail = silu(&conv.index((.., len - rows..)))?;
            let want = hidden.add(&gated.add(&tail)?)?;

            let got = post_gather(
                &key,
                &value,
                &hidden,
                &norm_key_weight,
                &norm_query_weight,
                &norm_conv_weight,
                hc,
                hidden_size,
                eps,
            )?
            .ok_or_else(|| {
                Error::Config(format!("batch {batch}, rows {rows}: the PLE lane declined"))
            })?;
            let fused_window = concatenate(&[&state, &got.normed], 1)?;
            let fused_conv = conv1d(&fused_window, &conv_weight, 1, 0, dilation, channels)?;
            let fused_len = fused_conv.shape()[1];
            let fused_tail = silu(&fused_conv.index((.., fused_len - rows..)))?;
            let fused_out = hidden.add(&got.gated.add(&fused_tail)?)?;
            for (label, want, got) in [
                ("normed", &normed, &got.normed),
                ("gated", &gated, &got.gated),
                ("out", &want, &fused_out),
            ] {
                eval([want])?;
                eval([got])?;
                assert!(
                    want.eq_exact(got)?,
                    "batch {batch}, rows {rows}: {label} is not the stock chain's"
                );
            }
        }
        Ok(())
    }

    /// Every row of a verify is the one-row forward of that row, so a greedy
    /// verify under the stock row-stability law still matches its token's
    /// one-token decode.
    #[test]
    fn fused_post_gather_rows_are_one_row_bits() -> Result<()> {
        let (hidden_size, hc, eps) = (2048, 4, 1e-6);
        let channels = hc * hidden_size;
        for rows in [2, 3, 4, 8, 16] {
            let seed = 200 + rows as u64;
            let key = normal_array(&[1, rows, channels], seed + 1)?;
            let value = normal_array(&[1, rows, hidden_size], seed + 2)?;
            let hidden = normal_array(&[1, rows, channels], seed + 3)?;
            let norm_key_weight = normal_array(&[channels], seed + 4)?;
            let norm_query_weight = normal_array(&[channels], seed + 5)?;
            let norm_conv_weight = normal_array(&[channels], seed + 6)?;
            let got = post_gather(
                &key,
                &value,
                &hidden,
                &norm_key_weight,
                &norm_query_weight,
                &norm_conv_weight,
                hc,
                hidden_size,
                eps,
            )?
            .ok_or_else(|| Error::Config(format!("rows {rows}: the PLE lane declined")))?;
            for row in 0..rows {
                let one = post_gather(
                    &key.index((.., row..row + 1, ..)),
                    &value.index((.., row..row + 1, ..)),
                    &hidden.index((.., row..row + 1, ..)),
                    &norm_key_weight,
                    &norm_query_weight,
                    &norm_conv_weight,
                    hc,
                    hidden_size,
                    eps,
                )?
                .ok_or_else(|| {
                    Error::Config(format!("rows {rows}, row {row}: the PLE lane declined"))
                })?;
                let want_gated = got.gated.index((.., row..row + 1, ..));
                let want_normed = got.normed.index((.., row..row + 1, ..));
                for (label, want, got) in [
                    ("gated", &want_gated, &one.gated),
                    ("normed", &want_normed, &one.normed),
                ] {
                    eval([want])?;
                    eval([got])?;
                    assert!(
                        want.eq_exact(got)?,
                        "rows {rows}, row {row}: {label} is not the one-row forward's"
                    );
                }
            }
        }
        Ok(())
    }

    /// The production lane runs at every served bf16 geometry and its conv
    /// state is the production window's tail bit for bit. These inputs are
    /// N(0,1), so the stock-chain difference is a smoke bound here; the
    /// float32-reference test below is the bit-exact check.
    #[test]
    fn production_fast_decode_runs_on_every_served_geometry() -> Result<()> {
        let (hidden_size, hc, kernel, dilation) = (2048, 4, 4, 3);
        let channels = hc * hidden_size;
        let state_len = (kernel - 1) * dilation;
        let eps = 1e-6;
        for (batch, rows, seed) in [
            (1, 1, 10_u64),
            (1, 4, 20),
            (1, 8, 30),
            (1, 16, 40),
            (2, 4, 50),
        ] {
            let key = normal_array(&[batch, rows, channels], seed + 1)?;
            let value = normal_array(&[batch, rows, hidden_size], seed + 2)?;
            let hidden = normal_array(&[batch, rows, channels], seed + 3)?;
            let norm_key_weight = normal_array(&[channels], seed + 4)?;
            let norm_query_weight = normal_array(&[channels], seed + 5)?;
            let norm_conv_weight = normal_array(&[channels], seed + 6)?;
            let conv_weight = normal_array(&[channels, kernel, 1], seed + 7)?;
            let state = normal_array(&[batch, state_len, channels], seed + 8)?;

            // The stock chain the production lane is measured against.
            let gate_shape = [batch, rows, hc, hidden_size];
            let key_normed = group_norm(&key, &norm_key_weight, hidden_size, eps)?;
            let query_normed = group_norm(&hidden, &norm_query_weight, hidden_size, eps)?;
            let gate = sum_axis(
                &key_normed
                    .reshape(&gate_shape)?
                    .multiply(&query_normed.reshape(&gate_shape)?)?,
                -1,
                true,
            )?;
            let root = scalar_like(f64::from(hidden_size).sqrt(), &gate)?;
            let gate = gate.divide(&root)?;
            let gate = maximum(gate.abs()?, &scalar_like(1e-6, &gate)?)?
                .sqrt()?
                .multiply(&sign(&gate)?)?;
            let gated = value
                .expand_dims(-2)?
                .multiply(&sigmoid(&gate)?)?
                .reshape(&[batch, rows, channels])?;
            let normed = group_norm(&gated, &norm_conv_weight, hidden_size, eps)?;
            let window = concatenate(&[&state, &normed], 1)?;
            let conv = conv1d(&window, &conv_weight, 1, 0, dilation, channels)?;
            let len = conv.shape()[1];
            let tail = silu(&conv.index((.., len - rows..)))?;
            let stock = hidden.add(&gated.add(&tail)?)?;

            let got = production_post_gather(
                &key,
                &value,
                &hidden,
                &norm_key_weight,
                &norm_query_weight,
                &norm_conv_weight,
                hc,
                hidden_size,
                eps,
            )?
            .ok_or_else(|| {
                Error::Config(format!(
                    "batch {batch}, rows {rows}: the production lane declined"
                ))
            })?;
            let conv = conv_silu_add(
                &got.normed,
                &value,
                &got.gate_sig,
                Some(&state),
                &conv_weight,
                hc,
                hidden_size,
                kernel,
                dilation,
            )?
            .ok_or_else(|| {
                Error::Config(format!(
                    "batch {batch}, rows {rows}: the production conv declined"
                ))
            })?;
            let out = hidden.add(&conv.out)?;
            let diff = stock
                .subtract(&out)?
                .abs()?
                .max(None)?
                .as_dtype(Dtype::Float32)?;
            eval([&diff])?;
            let max = diff.as_slice::<f32>()[0];
            assert!(
                max <= 0.125,
                "batch {batch}, rows {rows}: production output differs from stock by {max}"
            );
            let production_window = concatenate(&[&state, &got.normed], 1)?;
            let want_state =
                production_window.index((.., production_window.shape()[1] - state_len..));
            eval([&want_state, &conv.new_state])?;
            assert!(
                want_state.eq_exact(&conv.new_state)?,
                "batch {batch}, rows {rows}: the conv state is not the stock window's tail"
            );
        }
        Ok(())
    }

    /// Against the same float32-summed MLX reference Python's own test uses,
    /// both production kernels must match output, gate and conv state bit for
    /// bit.
    #[test]
    fn production_fast_decode_matches_the_float32_reference_bits() -> Result<()> {
        let (hidden_size, hc, kernel, dilation) = (2048, 4, 4, 3);
        let channels = hc * hidden_size;
        let state_len = (kernel - 1) * dilation;
        let eps = 1e-6;
        for (rows, seed) in [(1_i32, 111_u64), (4, 121), (8, 131), (16, 141)] {
            let batch = 1;
            let key = normal_array(&[batch, rows, channels], seed + 1)?;
            let value = normal_array(&[batch, rows, hidden_size], seed + 2)?;
            let hidden = normal_array(&[batch, rows, channels], seed + 3)?;
            let norm_key_weight = normal_array(&[channels], seed + 4)?;
            let norm_query_weight = normal_array(&[channels], seed + 5)?;
            let norm_conv_weight = normal_array(&[channels], seed + 6)?;
            let conv_weight = normal_array(&[channels, kernel, 1], seed + 7)?;
            let state = normal_array(&[batch, state_len, channels], seed + 8)?;

            let gate_shape = [batch, rows, hc, hidden_size];
            let key_normed = group_norm(&key, &norm_key_weight, hidden_size, eps)?;
            let query_normed = group_norm(&hidden, &norm_query_weight, hidden_size, eps)?;
            let product = key_normed
                .reshape(&gate_shape)?
                .multiply(&query_normed.reshape(&gate_shape)?)?;
            let dot = sum_axis(&product.as_dtype(Dtype::Float32)?, -1, true)?
                .as_dtype(Dtype::Bfloat16)?;
            let dot_f32 = dot.as_dtype(Dtype::Float32)?;
            let inv = scalar_like(1.0 / f64::from(hidden_size).sqrt(), &dot_f32)?;
            let g0 = dot_f32.multiply(&inv)?.as_dtype(Dtype::Bfloat16)?;
            let abs_f32 = g0.as_dtype(Dtype::Float32)?.abs()?;
            let floor = scalar_like(1e-6, &abs_f32)?;
            let mag = maximum(&abs_f32, &floor)?
                .sqrt()?
                .as_dtype(Dtype::Bfloat16)?;
            let g_shaped = mag.multiply(&sign(&g0)?)?;
            let want_gate = sigmoid(&g_shaped)?.reshape(&[batch, rows, hc])?;
            let gated = value
                .expand_dims(-2)?
                .multiply(&sigmoid(&g_shaped)?)?
                .reshape(&[batch, rows, channels])?;
            let normed = group_norm(&gated, &norm_conv_weight, hidden_size, eps)?;
            let window = concatenate(&[&state, &normed], 1)?;
            let conv = conv1d(&window, &conv_weight, 1, 0, dilation, channels)?;
            let exact_out = gated.add(&conv.multiply(&sigmoid(&conv)?)?)?;
            let exact_state = window.index((.., window.shape()[1] - state_len..));

            let got = production_post_gather(
                &key,
                &value,
                &hidden,
                &norm_key_weight,
                &norm_query_weight,
                &norm_conv_weight,
                hc,
                hidden_size,
                eps,
            )?
            .ok_or_else(|| Error::Config(format!("rows {rows}: the production lane declined")))?;
            let conv = conv_silu_add(
                &got.normed,
                &value,
                &got.gate_sig,
                Some(&state),
                &conv_weight,
                hc,
                hidden_size,
                kernel,
                dilation,
            )?
            .ok_or_else(|| Error::Config(format!("rows {rows}: the production conv declined")))?;
            for (label, want, got) in [
                ("gate", &want_gate, &got.gate_sig),
                ("normed", &normed, &got.normed),
                ("out", &exact_out, &conv.out),
                ("state", &exact_state, &conv.new_state),
            ] {
                eval([want])?;
                eval([got])?;
                assert!(
                    want.eq_exact(got)?,
                    "rows {rows}: {label} is not the float32 reference's bits"
                );
            }
        }
        Ok(())
    }
}
