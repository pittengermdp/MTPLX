//! Production's 8-bit hyper-connection read v3 for one-row decode.
//!
//! `mtplx/kernels/hyper_connection_v3.py` replaces the one-row
//! hyper-connection read with two launches over an 8-bit affine pack:
//! `mtplx_hyper_v3_r1` computes the grouped-RMS scales, the down projection
//! with the inject rows folded in, and their gates; `mtplx_hyper_v3_r2`
//! computes the up projection and the stream mean. The pack quantizes
//! `[down; inject]` and `up` with `mx.quantize` (affine, groups of 64, 8
//! bits); the bf16 weights stay for prefill and wider reads.
//!
//! The kernel sources are production 3.0's, byte for byte (`hc_v3/*.metal`),
//! and the pack is the one [`crate::hc_q8::Pack`] builds for the same weights.
//! On M3 and later the one-row read uses 1024-thread groups; on earlier GPUs it
//! uses 512, as production 3.0 does. The output is class C against the bf16
//! chain: the weights carry 8 bits and the kernels sum in their own order.
//!
//! **Where it serves.** Production's `MTPLX_FUSED_HC_V3` family stamp enables
//! the one-row read for AR decode and for any one-row layer read outside
//! prefill; rows of two or more keep the bf16 verify read. The port builds each
//! layer's pack at load when the switch is on and serves a one-row read through
//! it before the stream-read lanes. The pending write is folded into R1 where
//! the previous block's inject weights are doubled, as production's
//! `hc_v3_pending` launch cut does.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::hc_q8;
use crate::{Error, Result};

const SWITCH: &str = "MTPLX_FUSED_HC_V3";
const GROUP_SIZE: i32 = 64;

const HEADER: &str = "\n#include <metal_stdlib>\nusing namespace metal;\n";
const R1_SOURCE: &str = include_str!("hc_v3/r1.metal");
const R2_SOURCE: &str = include_str!("hc_v3/r2.metal");
const R1_PENDING_SOURCE: &str = include_str!("hc_v3/r1_pending.metal");

thread_local! {
    static SUSPENDED: Cell<bool> = const { Cell::new(false) };
}

/// Keeps the one-row v3 read off for this thread until the guard drops.
///
/// The block drafter's one-row prefill finish stands in for a row of
/// production's wide prefill, where the one-row v3 lane never applies. Holding
/// this guard around that forward keeps the bf16 read, so the block prefill
/// follows production's prefill path; AR decode leaves the guard off.
#[must_use = "the suspension ends when the guard drops"]
pub struct Suspend {
    previous: bool,
}

impl Suspend {
    /// Suspend the v3 read until the guard drops.
    pub fn enter() -> Self {
        Self {
            previous: SUSPENDED.replace(true),
        }
    }
}

impl Drop for Suspend {
    fn drop(&mut self) {
        SUSPENDED.set(self.previous);
    }
}

pub(crate) fn suspended() -> bool {
    SUSPENDED.get()
}

/// Whether production's 8-bit one-row hyper-connection read is on.
#[must_use]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::recurrence::switch_on(std::env::var(SWITCH).ok().as_deref(), false))
}

/// A module's v3 pack: production's six quantized arrays and their geometry.
pub(crate) struct Pack {
    inner: hc_q8::Pack,
    hc: i32,
    hidden: i32,
    lowrank: i32,
}

impl Pack {
    /// Quantize `down` (`[lowrank, hc * hidden]`), `inject` (`[hc, hc * hidden]`)
    /// and `up` (`[hc * hidden, lowrank]`) into the v3 pack, or `None` when the
    /// switch is off or the geometry or dtype is not one the kernels serve.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the quantization.
    pub(crate) fn prepare(
        down: &Array,
        inject: &Array,
        up: &Array,
        hc: i32,
    ) -> Result<Option<Self>> {
        if !enabled() {
            return Ok(None);
        }
        Self::quantize_if_supported(down, inject, up, hc)
    }

    /// The pack for valid inputs, regardless of the switch: the test lane
    /// builds one to compare the kernels against production's own outputs.
    fn quantize_if_supported(
        down: &Array,
        inject: &Array,
        up: &Array,
        hc: i32,
    ) -> Result<Option<Self>> {
        let dtype = down.dtype();
        if !matches!(dtype, Dtype::Bfloat16 | Dtype::Float16) {
            return Ok(None);
        }
        let [lowrank, hcd] = *down.shape() else {
            return Ok(None);
        };
        if hc <= 0 || hcd % hc != 0 {
            return Ok(None);
        }
        let hidden = hcd / hc;
        if up.shape() != [hcd, lowrank]
            || inject.shape() != [hc, hcd]
            || up.dtype() != dtype
            || inject.dtype() != dtype
        {
            return Ok(None);
        }
        if !(2..=32).contains(&hc)
            || hidden <= 0
            || lowrank <= 0
            || hidden % GROUP_SIZE != 0
            || lowrank % GROUP_SIZE != 0
        {
            return Ok(None);
        }
        let geometry = hc_q8::Geometry {
            hc,
            hidden,
            lowrank,
        };
        if !hc_q8::Pack::admits(geometry, dtype) {
            return Ok(None);
        }
        let inner = hc_q8::Pack::quantize(down, Some(inject), up, hc)?;
        Ok(Some(Self {
            inner,
            hc,
            hidden,
            lowrank,
        }))
    }

    /// A pack built without reading the switch, for the kernel parity test.
    #[cfg(test)]
    pub(crate) fn for_test(
        down: &Array,
        inject: &Array,
        up: &Array,
        hc: i32,
    ) -> Result<Option<Self>> {
        Self::quantize_if_supported(down, inject, up, hc)
    }

    /// The pack's arrays, in production's order.
    pub(crate) fn arrays(&self) -> [&Array; 6] {
        self.inner.arrays()
    }
}

/// The two launches' outputs for one row.
pub(crate) struct ReadOut {
    /// The mixed block input `[.., hidden]`.
    pub(crate) mixed: Array,
    /// Per-stream write weights `[.., hc]`, `2 * sigmoid(..)`.
    pub(crate) inject: Array,
}

/// A pending write's outputs.
pub(crate) struct PendingOut {
    /// The mixed block input `[.., hidden]` of the written streams.
    pub(crate) mixed: Array,
    /// Per-stream write weights `[.., hc]`, `2 * sigmoid(..)`.
    pub(crate) inject: Array,
    /// The written streams `[.., hc * hidden]`.
    pub(crate) written: Array,
}

struct Kernels {
    r1: MetalKernel,
    r2: MetalKernel,
    pending: MetalKernel,
}

thread_local! {
    static KERNELS: RefCell<HashMap<(i32, i32, i32, i32), Kernels>> =
        RefCell::new(HashMap::new());
}

/// Python 3.0's `device_threadgroup_cap`: 1024 on M3 and later, 512 otherwise.
fn threadgroup_cap() -> i32 {
    if crate::ple_fast::gpu_generation() >= 15 {
        1024
    } else {
        512
    }
}

fn build() -> Result<Kernels> {
    let options = || MetalKernelOptions {
        header: HEADER.to_owned(),
        ensure_row_contiguous: true,
        atomic_outputs: false,
    };
    Ok(Kernels {
        r1: MetalKernel::new(
            "mtplx_hyper_v3_r1",
            &["x", "wn", "qw", "qs", "qb"],
            &["mix_out", "inject_out", "rms_out"],
            R1_SOURCE,
            options(),
        )?,
        r2: MetalKernel::new(
            "mtplx_hyper_v3_r2",
            &["x", "wn", "mixv", "rms_in", "qw", "qs", "qb"],
            &["y"],
            R2_SOURCE,
            options(),
        )?,
        pending: MetalKernel::new(
            "mtplx_hyper_v3_r1_pending",
            &["x", "wn", "qw", "qs", "qb", "block_out", "inject_in"],
            &["mix_out", "inject_out", "rms_out", "written_all"],
            R1_PENDING_SOURCE,
            options(),
        )?,
    })
}

fn r1_template(dtype: Dtype, pack: &Pack, tg: i32) -> Vec<(String, TemplateArg)> {
    vec![
        ("T".to_owned(), TemplateArg::Dtype(dtype)),
        ("HC".to_owned(), TemplateArg::Int(pack.hc)),
        ("GROUP".to_owned(), TemplateArg::Int(pack.hidden)),
        ("N_DOWN".to_owned(), TemplateArg::Int(pack.lowrank)),
        ("QGS".to_owned(), TemplateArg::Int(GROUP_SIZE)),
        ("TG".to_owned(), TemplateArg::Int(tg)),
    ]
}

fn r2_template(dtype: Dtype, pack: &Pack, tg: i32) -> Vec<(String, TemplateArg)> {
    vec![
        ("T".to_owned(), TemplateArg::Dtype(dtype)),
        ("HC".to_owned(), TemplateArg::Int(pack.hc)),
        ("GROUP".to_owned(), TemplateArg::Int(pack.hidden)),
        ("KUP".to_owned(), TemplateArg::Int(pack.lowrank)),
        ("QGS".to_owned(), TemplateArg::Int(GROUP_SIZE)),
        ("TG".to_owned(), TemplateArg::Int(tg)),
    ]
}

fn with_kernels<T>(pack: &Pack, f: impl FnOnce(&Kernels, i32) -> Result<T>) -> Result<T> {
    let tg = threadgroup_cap();
    let key = (pack.hc, pack.hidden, pack.lowrank, tg);
    KERNELS.with(|cell| {
        let mut map = cell.borrow_mut();
        let kernels = match map.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => entry.insert(build()?),
        };
        f(kernels, tg)
    })
}

fn rows_and_lead(shape: &[i32]) -> Option<(i32, &[i32])> {
    let lead = shape.get(..shape.len().checked_sub(1)?)?;
    let rows: i32 = lead.iter().product();
    Some((rows, lead))
}

/// The one-row read of `streams` (`[.., hc * hidden]`) through the v3 pack, or
/// `None` when the shape or dtype is not the one-row read's.
///
/// # Errors
///
/// Fails when MLX rejects a kernel.
pub(crate) fn read(streams: &Array, norm_weight: &Array, pack: &Pack) -> Result<Option<ReadOut>> {
    if suspended() {
        return Ok(None);
    }
    let shape = streams.shape();
    let Some((rows, lead)) = rows_and_lead(shape) else {
        return Ok(None);
    };
    let total = pack.hc * pack.hidden;
    let dtype = streams.dtype();
    if rows != 1
        || shape.last() != Some(&total)
        || norm_weight.shape() != [total]
        || norm_weight.dtype() != dtype
        || !matches!(dtype, Dtype::Bfloat16 | Dtype::Float16)
    {
        return Ok(None);
    }
    let x = streams.contiguous()?.reshape(&[total])?;
    let wn = norm_weight.contiguous()?;
    let (mixed, inject) = with_kernels(pack, |kernels, tg| {
        let num_sg = tg / 32;
        let n_tgs = (pack.lowrank + pack.hc + num_sg - 1) / num_sg;
        let d_tgs = (pack.hidden + num_sg - 1) / num_sg;
        let r1 = unsafe {
            kernels.r1.apply(
                &[
                    &x,
                    &wn,
                    &pack.inner.w1_q,
                    &pack.inner.w1_s,
                    &pack.inner.w1_b,
                ],
                &[
                    MetalKernelOutput {
                        shape: vec![pack.lowrank],
                        dtype,
                    },
                    MetalKernelOutput {
                        shape: vec![pack.hc],
                        dtype,
                    },
                    MetalKernelOutput {
                        shape: vec![pack.hc],
                        dtype: Dtype::Float32,
                    },
                ],
                (n_tgs * tg, 1, 1),
                (tg, 1, 1),
                MetalKernelApplyOptions {
                    template_args: r1_template(dtype, pack, tg),
                    ..Default::default()
                },
            )?
        };
        let [mix, inject, rms]: [Array; 3] = r1.try_into().map_err(|outputs: Vec<Array>| {
            Error::Config(format!(
                "the v3 r1 launch returned {} outputs",
                outputs.len()
            ))
        })?;
        let r2 = unsafe {
            kernels.r2.apply(
                &[
                    &x,
                    &wn,
                    &mix,
                    &rms,
                    &pack.inner.w2_q,
                    &pack.inner.w2_s,
                    &pack.inner.w2_b,
                ],
                &[MetalKernelOutput {
                    shape: vec![pack.hidden],
                    dtype,
                }],
                (d_tgs * tg, 1, 1),
                (tg, 1, 1),
                MetalKernelApplyOptions {
                    template_args: r2_template(dtype, pack, tg),
                    ..Default::default()
                },
            )?
        };
        let mixed = r2
            .into_iter()
            .next()
            .ok_or_else(|| Error::Config("the v3 r2 launch returned nothing".into()))?;
        Ok((mixed, inject))
    })?;
    let mut mshape = lead.to_vec();
    mshape.push(pack.hidden);
    let mut ishape = lead.to_vec();
    ishape.push(pack.hc);
    Ok(Some(ReadOut {
        mixed: mixed.reshape(&mshape)?,
        inject: inject.reshape(&ishape)?,
    }))
}

/// The one-row read of `streams + block * inject` through the v3 pending pack,
/// or `None` when the shapes or dtype are not the pending read's.
///
/// # Errors
///
/// Fails when MLX rejects a kernel.
pub(crate) fn read_pending(
    streams: &Array,
    norm_weight: &Array,
    pack: &Pack,
    block: &Array,
    inject_in: &Array,
) -> Result<Option<PendingOut>> {
    if suspended() {
        return Ok(None);
    }
    let shape = streams.shape();
    let Some((rows, lead)) = rows_and_lead(shape) else {
        return Ok(None);
    };
    let total = pack.hc * pack.hidden;
    let dtype = streams.dtype();
    let block_shape = block.shape();
    let inject_shape = inject_in.shape();
    if rows != 1
        || shape.last() != Some(&total)
        || norm_weight.shape() != [total]
        || norm_weight.dtype() != dtype
        || block_shape.last() != Some(&pack.hidden)
        || inject_shape.last() != Some(&pack.hc)
        || block_shape.get(..block_shape.len().saturating_sub(1)) != Some(lead)
        || inject_shape.get(..inject_shape.len().saturating_sub(1)) != Some(lead)
        || block.dtype() != dtype
        || inject_in.dtype() != dtype
        || !matches!(dtype, Dtype::Bfloat16 | Dtype::Float16)
    {
        return Ok(None);
    }
    let x = streams.contiguous()?.reshape(&[total])?;
    let wn = norm_weight.contiguous()?;
    let block = block.contiguous()?.reshape(&[pack.hidden])?;
    let inject_in = inject_in.contiguous()?.reshape(&[pack.hc])?;
    let (mixed, inject, written) = with_kernels(pack, |kernels, tg| {
        let num_sg = tg / 32;
        let n_tgs = (pack.lowrank + pack.hc + num_sg - 1) / num_sg;
        let d_tgs = (pack.hidden + num_sg - 1) / num_sg;
        let r1 = unsafe {
            kernels.pending.apply(
                &[
                    &x,
                    &wn,
                    &pack.inner.w1_q,
                    &pack.inner.w1_s,
                    &pack.inner.w1_b,
                    &block,
                    &inject_in,
                ],
                &[
                    MetalKernelOutput {
                        shape: vec![pack.lowrank],
                        dtype,
                    },
                    MetalKernelOutput {
                        shape: vec![pack.hc],
                        dtype,
                    },
                    MetalKernelOutput {
                        shape: vec![pack.hc],
                        dtype: Dtype::Float32,
                    },
                    MetalKernelOutput {
                        shape: vec![n_tgs, total],
                        dtype,
                    },
                ],
                (n_tgs * tg, 1, 1),
                (tg, 1, 1),
                MetalKernelApplyOptions {
                    template_args: r1_template(dtype, pack, tg),
                    ..Default::default()
                },
            )?
        };
        let [mix, inject, rms, written_all]: [Array; 4] =
            r1.try_into().map_err(|outputs: Vec<Array>| {
                Error::Config(format!(
                    "the v3 pending launch returned {} outputs",
                    outputs.len()
                ))
            })?;
        let written = written_all.index((0..1, ..)).reshape(&[total])?;
        let r2 = unsafe {
            kernels.r2.apply(
                &[
                    &written,
                    &wn,
                    &mix,
                    &rms,
                    &pack.inner.w2_q,
                    &pack.inner.w2_s,
                    &pack.inner.w2_b,
                ],
                &[MetalKernelOutput {
                    shape: vec![pack.hidden],
                    dtype,
                }],
                (d_tgs * tg, 1, 1),
                (tg, 1, 1),
                MetalKernelApplyOptions {
                    template_args: r2_template(dtype, pack, tg),
                    ..Default::default()
                },
            )?
        };
        let mixed = r2
            .into_iter()
            .next()
            .ok_or_else(|| Error::Config("the v3 r2 launch returned nothing".into()))?;
        Ok((mixed, inject, written))
    })?;
    let mut mshape = lead.to_vec();
    mshape.push(pack.hidden);
    let mut ishape = lead.to_vec();
    ishape.push(pack.hc);
    let mut wshape = lead.to_vec();
    wshape.push(total);
    Ok(Some(PendingOut {
        mixed: mixed.reshape(&mshape)?,
        inject: inject.reshape(&ishape)?,
        written: written.reshape(&wshape)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    use serde_json::Value;

    use crate::qsa::tests::bf16_normal;

    /// `rust/tools/parity/hc-v3-ref.json`, written by `hc_v3_ref.py` beside it
    /// from production 3.0's lane on this machine.
    fn reference() -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/parity/hc-v3-ref.json");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        serde_json::from_str(&text).expect("hc-v3-ref.json parses")
    }

    fn floats(x: &Array) -> Result<Vec<f32>> {
        let wide = x.reshape(&[-1])?.as_dtype(Dtype::Float32)?;
        wide.eval()?;
        Ok(wide.as_slice::<f32>().to_vec())
    }

    fn expected(value: &Value) -> Vec<f32> {
        value
            .as_array()
            .expect("a list of floats")
            .iter()
            .map(|v| v.as_f64().expect("a float") as f32)
            .collect()
    }

    #[test]
    fn the_missing_environment_leaves_v3_off() {
        // The switch is read once per process; the test binary does not set it.
        assert!(!enabled());
    }

    #[test]
    fn a_pack_declines_when_the_switch_is_off() -> Result<()> {
        let down = bf16_normal(&[256, 8192], 1)?;
        let inject = bf16_normal(&[4, 8192], 2)?;
        let up = bf16_normal(&[8192, 256], 3)?;
        assert!(Pack::prepare(&down, &inject, &up, 4)?.is_none());
        Ok(())
    }

    #[test]
    fn v3_outputs_equal_productions_bits() -> Result<()> {
        let doc = reference();
        let down = bf16_normal(&[256, 8192], 11)?;
        let inject = bf16_normal(&[4, 8192], 12)?;
        let up = bf16_normal(&[8192, 256], 13)?;
        let pack =
            Pack::for_test(&down, &inject, &up, 4)?.expect("the reference geometry has a pack");
        let x = bf16_normal(&[1, 1, 8192], 14)?;
        let wn = bf16_normal(&[8192], 15)?;

        let read_out = read(&x, &wn, &pack)?.expect("a one-row read");
        assert_eq!(read_out.mixed.shape(), [1, 1, 2048]);
        assert_eq!(read_out.inject.shape(), [1, 1, 4]);
        assert_eq!(
            floats(&read_out.mixed)?,
            expected(&doc["read"]["mixed"]),
            "the mixed input is production's"
        );
        assert_eq!(
            floats(&read_out.inject)?,
            expected(&doc["read"]["inject"]),
            "the inject weights are production's"
        );

        let block = bf16_normal(&[1, 1, 2048], 16)?;
        let inject_in = bf16_normal(&[1, 1, 4], 17)?;
        let pending =
            read_pending(&x, &wn, &pack, &block, &inject_in)?.expect("a one-row pending read");
        assert_eq!(pending.mixed.shape(), [1, 1, 2048]);
        assert_eq!(pending.inject.shape(), [1, 1, 4]);
        assert_eq!(pending.written.shape(), [1, 1, 8192]);
        assert_eq!(
            floats(&pending.mixed)?,
            expected(&doc["pending"]["mixed"]),
            "the pending read's mixed input is production's"
        );
        assert_eq!(
            floats(&pending.inject)?,
            expected(&doc["pending"]["inject"]),
            "the pending read's inject weights are production's"
        );
        assert_eq!(
            floats(&pending.written)?,
            expected(&doc["pending"]["written"]),
            "the pending read's written streams are production's"
        );
        Ok(())
    }
}
