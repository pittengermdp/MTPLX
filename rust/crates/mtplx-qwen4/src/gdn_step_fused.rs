//! Python's one-dispatch GDN **decode** step: `mtplx/kernels/gdn_step_fused.py`.
//!
//! Python's `MTPLX_FUSED_GDN_STEP=1` serves a one-row forward with
//! `gdn_step_fused.fused_gdn_step`, one Metal launch per value head over conv,
//! silu, both l2 norms, the decay/beta gates, the delta recurrence and the
//! gated-norm epilogue. Its arithmetic is **not** the stock chain's: the
//! kernel uses `metal::exp`/`metal::log` and its own reduction order, and
//! Python's test allows 5e-3 relative error against the shipping chain. The
//! port's [`crate::gdn_step::GdnStep`] is the stock-exact port of Python's
//! *verify-row* kernel `gdn_rows_fused.py` (used for S > 1), so at S = 1 it
//! cannot stand in for production's decode step: a few last bits differ on
//! every decode row, and greedily they flip a near-tie late in a target-only
//! AR run.
//!
//! This module launches Python's exact `_SRC` (see `gdn_step_fused/step.metal`,
//! copied from the live 3.0 overlay) with its template constants and its
//! threadgroup layout `(256, 1, num_v_heads)`. It serves exactly Python's
//! `_fused_step_applies` envelope: B=1, S=1, no mask, no capture, a live
//! float32 delta state, the family's geometry and the sigmoid output gate.
//! Anything else keeps [`GdnStep`] / the chain.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::fused::Fused;
use crate::gdn::contiguous;
use crate::gdn_step::{Inputs, Stepped, channels};
use crate::hc_q8::line_int;
use crate::recurrence::Geometry;
use crate::{Error, Result};

const HEADER: &str = "#include <metal_stdlib>\nusing namespace metal;\n";
const SOURCE: &str = include_str!("gdn_step_fused/step.metal");

// The Qwen4-35B geometry the reference fixture uses (the kernel itself reads
// the layer's `Geometry`; these name the fixture's shapes in the test).
#[cfg(test)]
const C: i32 = 8192;
#[cfg(test)]
const HK: i32 = 16;
#[cfg(test)]
const HV: i32 = 32;
#[cfg(test)]
const HD: i32 = 128;
#[cfg(test)]
const KSIZE: i32 = 4;
#[cfg(test)]
const VAL: i32 = HV * HD;

thread_local! {
    static KERNELS: RefCell<HashMap<String, std::result::Result<MetalKernel, String>>> =
        RefCell::new(HashMap::new());
    /// Set while a forward stands in for a row of Python's multi-row prefill
    /// (the block drafter's one-row prefill finish): Python's `gdn_step_fused`
    /// is an S = 1 fan-out and does not serve that row, so the stock-exact
    /// `GdnStep` keeps it.
    static SUSPENDED: Cell<bool> = const { Cell::new(false) };
}

/// Keeps [`GdnStepFused`] off for this thread until the guard drops.
#[must_use = "the suspension ends when the guard drops"]
pub struct Suspend {
    previous: bool,
}

impl Suspend {
    /// Suspend Python's one-row fused GDN step until the guard drops.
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

fn suspended() -> bool {
    SUSPENDED.get()
}

/// One layer's Python `fused_gdn_step` launch.
pub(crate) struct GdnStepFused {
    /// The conv's taps, flat (`[C, K]`), as Python's `conv_w.reshape(conv_dim, ksize)`.
    taps: Array,
    a_log: Array,
    dt_bias: Array,
    norm: Array,
    geometry: Geometry,
}

impl GdnStepFused {
    /// The launch for a layer whose weights and geometry Python's gate accepts.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub(crate) fn new(
        conv_weight: &Array,
        a_log: &Array,
        dt_bias: &Array,
        norm: &Array,
        geometry: Geometry,
    ) -> Result<Option<Self>> {
        let g = geometry;
        let c = channels(g);
        let fits = g.key_dim == g.value_dim
            && g.key_dim > 0
            && g.key_heads > 0
            && g.value_heads > 0
            && g.value_heads % g.key_heads == 0
            && conv_weight.shape() == [c, 4, 1]
            && a_log.shape() == [g.value_heads]
            && matches!(a_log.dtype(), Dtype::Float32 | Dtype::Bfloat16)
            && dt_bias.shape() == [g.value_heads]
            && norm.shape() == [g.value_dim]
            && [conv_weight, dt_bias, norm]
                .iter()
                .all(|weight| weight.dtype() == Dtype::Bfloat16);
        if !fits {
            return Ok(None);
        }
        Ok(Some(Self {
            taps: contiguous(&conv_weight.reshape(&[-1])?)?,
            a_log: contiguous(a_log)?,
            dt_bias: contiguous(dt_bias)?,
            norm: contiguous(norm)?,
            geometry,
        }))
    }

    fn refs(&self) -> [&Array; 4] {
        [&self.taps, &self.a_log, &self.dt_bias, &self.norm]
    }

    /// Whether Python's `_fused_step_applies` would serve this forward: B=1,
    /// S=1, one bf16 stream with a float32 state, the gate's geometry, the
    /// switch on and no capture.
    pub(crate) fn takes(&self, inputs: &Inputs) -> bool {
        inputs.projected.qkv.shape().first() == Some(&1)
            && inputs.projected.qkv.shape().get(1) == Some(&1)
            && inputs.projected.qkv.dtype() == Dtype::Bfloat16
            && inputs.conv.dtype() == Dtype::Bfloat16
            && inputs.state.dtype() == Dtype::Float32
            && Fused::Steps.enabled()
            && !suspended()
    }

    /// Run one decode row through Python's kernel.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot build or launch the kernel.
    pub(crate) fn run(&self, inputs: &Inputs) -> Result<Stepped> {
        let g = self.geometry;
        let c = channels(g);
        let qk = g.key_heads * g.key_dim;
        let hd = g.value_dim;
        let values = g.value_heads * g.value_dim;
        let p = &inputs.projected;
        let arrays = [
            contiguous(&p.qkv.reshape(&[c])?)?,
            contiguous(&p.gate.reshape(&[values])?)?,
            contiguous(&p.decay.reshape(&[g.value_heads])?)?,
            contiguous(&p.beta.reshape(&[g.value_heads])?)?,
            contiguous(&inputs.conv.reshape(&[3 * c])?)?,
            self.taps.clone(),
            self.a_log.clone(),
            self.dt_bias.clone(),
            contiguous(&inputs.state.reshape(&[values * g.key_dim])?)?,
            self.norm.clone(),
        ];
        let output = |shape: &[i32], dtype| MetalKernelOutput {
            shape: shape.to_vec(),
            dtype,
        };
        let outputs = [
            output(&[values], Dtype::Bfloat16),
            output(&[3, c], Dtype::Bfloat16),
            output(&[g.value_heads, hd, g.key_dim], Dtype::Float32),
        ];
        let options = MetalKernelApplyOptions {
            template_args: vec![
                ("T".to_owned(), TemplateArg::Dtype(Dtype::Bfloat16)),
                ("StT".to_owned(), TemplateArg::Dtype(Dtype::Float32)),
            ],
            ..Default::default()
        };
        let name = format!(
            "mtplx_gdn_step_fused_c{c}_qk{qk}_hd{hd}_hk{}_hv{}",
            g.key_heads, g.value_heads
        );
        let header = [
            HEADER.to_owned(),
            line_int("C", c),
            line_int("QK", qk),
            line_int("HD", hd),
            line_int("HV_PER_HK", g.value_heads / g.key_heads),
            line_int("KSIZE", 4),
            line_int("GATE_SILU", 0),
        ]
        .concat();
        mtplx_mlx::launches::note("gdn_step_fused");
        let made = KERNELS.with_borrow_mut(|kernels| {
            let kernel = kernels
                .entry(name.clone())
                .or_insert_with(|| {
                    MetalKernel::new(
                        &name,
                        &[
                            "xnew",
                            "z_row",
                            "a_row",
                            "b_row",
                            "state",
                            "cw",
                            "A_log",
                            "dt_bias",
                            "dstate",
                            "norm_w",
                        ],
                        &["y", "state_out", "dstate_out"],
                        SOURCE,
                        MetalKernelOptions {
                            header,
                            // Every input was made contiguous above; no strides are read.
                            ensure_row_contiguous: false,
                            atomic_outputs: false,
                        },
                    )
                    .map_err(|e| e.to_string())
                })
                .as_ref()
                .map_err(|e| Error::Config(format!("the GDN fused step's kernel: {e}")))?;
            // SAFETY: the header's geometry is the layer's, `takes` checked one
            // bf16 row and a float32 state, and every input is flat and
            // contiguous. Threadgroup g writes only head g of y and dstate_out
            // and its own channels of state_out.
            unsafe {
                kernel.apply(
                    &arrays,
                    &outputs,
                    (256, 1, g.value_heads),
                    (256, 1, 1),
                    options,
                )
            }
            .map_err(Error::from)
        })?;
        let [out, conv, state] = <[Array; 3]>::try_from(made)
            .map_err(|made| Error::Config(format!("{} outputs of a fused GDN step", made.len())))?;
        Ok(Stepped {
            out: out.reshape(&[1, 1, values])?,
            conv: conv.reshape(&[1, 3, c])?,
            state: state.reshape(&[1, g.value_heads, hd, g.key_dim])?,
        })
    }

    /// The arrays a decode forward reads beside its input and its cache.
    pub(crate) fn arrays(&self) -> [Array; 4] {
        self.refs().map(Clone::clone)
    }
}

#[cfg(test)]
mod tests {
    use super::{C, GdnStepFused, HD, HK, HV, KSIZE, VAL};
    use crate::gdn_step::{Inputs, Projected};
    use crate::recurrence::Geometry;
    use crate::Result;
    use mtplx_mlx::mlx_rs::{Array, Dtype};
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use std::fmt::Write as _;

    fn bf16(n: i32, mul: i64, add: i64, modulus: i64, shift: i64, denom: f32) -> Array {
        let values: Vec<f32> = (0..i64::from(n))
            .map(|i| (((i * mul + add) % modulus - shift) as f32) / denom)
            .collect();
        Array::from_slice(&values, &[n])
            .as_dtype(Dtype::Bfloat16)
            .expect("bf16")
    }

    fn f32(n: i32, mul: i64, add: i64, modulus: i64, shift: i64, denom: f32) -> Array {
        let values: Vec<f32> = (0..i64::from(n))
            .map(|i| (((i * mul + add) % modulus - shift) as f32) / denom)
            .collect();
        Array::from_slice(&values, &[n])
    }

    fn digest(array: &Array) -> Result<String> {
        let bits = match array.dtype() {
            Dtype::Bfloat16 => array
                .view_dtype(Dtype::Uint16)?
                .contiguous()?
                .as_slice::<u16>()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
            Dtype::Float32 => array
                .view_dtype(Dtype::Uint32)?
                .contiguous()?
                .as_slice::<u32>()
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>(),
            other => {
                return Err(crate::Error::Config(format!(
                    "a {other:?} output has no fixture digest"
                )));
            }
        };
        let mut hash = Sha256::new();
        hash.update(&bits);
        Ok(hash.finalize().iter().fold(String::new(), |mut hex, byte| {
            write!(hex, "{byte:02x}").expect("a string takes text");
            hex
        }))
    }

    /// The port's one-row kernel gives Python 3.0's `fused_gdn_step` bits for
    /// y, the conv tail and the delta state on the Qwen4-35B geometry
    /// (`rust/tools/parity/gdn-step-fused-ref.json`).
    #[test]
    fn fused_decode_step_matches_pythons_bits() -> Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/parity/gdn-step-fused-ref.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|error| crate::Error::Config(format!("{}: {error}", path.display())))?;
        let doc: Value = serde_json::from_str(&text)
            .map_err(|error| crate::Error::Config(format!("gdn-step-fused-ref.json: {error}")))?;
        let geometry = Geometry {
            key_heads: HK,
            key_dim: HD,
            value_heads: HV,
            value_dim: HD,
        };
        let qkv = bf16(C, 13, 7, 33, 16, 128.0).reshape(&[1, 1, C])?;
        let gate = bf16(VAL, 11, 3, 31, 15, 64.0).reshape(&[1, 1, VAL])?;
        let decay = bf16(HV, 7, 1, 13, 6, 32.0).reshape(&[1, 1, HV])?;
        let beta = bf16(HV, 5, 2, 11, 5, 32.0).reshape(&[1, 1, HV])?;
        let conv = bf16(3 * C, 5, 3, 17, 8, 128.0).reshape(&[1, 3, C])?;
        let conv_w = bf16(C * KSIZE, 3, 1, 11, 5, 32.0).reshape(&[C, KSIZE, 1])?;
        let a_log = bf16(HV, 5, 1, 7, 3, 4.0);
        let dt_bias = bf16(HV, 3, 1, 9, 4, 16.0);
        let state = f32(HV * HD * HD, 17, 5, 23, 11, 256.0).reshape(&[1, HV, HD, HD])?;
        let ones = Array::from_slice(&vec![1.0_f32; HD as usize], &[HD])
            .as_dtype(Dtype::Bfloat16)?;
        let norm_w = bf16(HD, 3, 1, 5, 2, 16.0).add(&ones)?;

        let step = GdnStepFused::new(&conv_w, &a_log, &dt_bias, &norm_w, geometry)?
            .ok_or_else(|| crate::Error::Config("the fixture's geometry is supported".into()))?;
        let inputs = Inputs {
            projected: Projected {
                qkv,
                gate,
                beta,
                decay,
            },
            conv,
            state,
        };
        assert!(step.takes(&inputs), "the fixture row is one bf16 decode row");
        let stepped = step.run(&inputs)?;
        let digest_of = |name: &str| -> Result<String> {
            doc["digest"][name]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| crate::Error::Config(format!("fixture lacks digest {name}")))
        };
        assert_eq!(digest(&stepped.out)?, digest_of("y")?, "y");
        assert_eq!(digest(&stepped.conv)?, digest_of("conv_state")?, "conv state");
        assert_eq!(
            digest(&stepped.state)?,
            digest_of("delta_state")?,
            "delta state"
        );
        assert_eq!(stepped.out.shape(), [1, 1, VAL]);
        assert_eq!(stepped.conv.shape(), [1, 3, C]);
        assert_eq!(stepped.state.shape(), [1, HV, HD, HD]);
        Ok(())
    }
}
