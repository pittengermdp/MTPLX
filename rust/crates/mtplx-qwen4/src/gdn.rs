//! Gated delta-rule (GDN) layer: `qwen4_exp.GatedDeltaNet` on its stock path, with
//! mlx-lm's `gated_delta_step` Metal kernel for the recurrence.

use std::cell::OnceCell;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    rms_norm,
};
use mtplx_mlx::mlx_rs::ops::{concatenate, conv1d, sigmoid, split_at_indices, sum_axis, zeros};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype, random};
use mtplx_mlx::{QuantizedLinear, gated_delta_g, scalar_like, silu};

use crate::fused::Fused;
use crate::gdn_step::{GdnStep, Inputs, Projected};
use crate::gdn_step_fused::GdnStepFused;
use crate::glue::{self, Projections};
use crate::weights::Weights;
use crate::{Error, Result};
use crate::{gdn_prefill, prefill_w4a8, recurrence};

/// The recurrent state a GDN layer carries between forwards.
#[derive(Default)]
pub struct GdnCache {
    /// The last `kernel - 1` rows of the conv input `[B, kernel - 1, conv_dim]`.
    pub conv: Option<Array>,
    /// The delta-rule state `[B, Hv, Dv, Dk]`, float32.
    pub state: Option<Array>,
    /// Keep what [`GatedDeltaNet::commit`] needs from each forward.
    pub(crate) capture: bool,
    /// The last forward's recurrence inputs, while `capture` is set.
    captured: Option<GdnCapture>,
}

impl GdnCache {
    /// One cache holding the lanes' caches, batch = lanes in order: their conv
    /// tails and states stacked along batch, for one forward over new rows of
    /// each. The recurrence kernel and the conv compute every batch element on
    /// its own, so each lane's rows come out as its own forward's would. When
    /// every lane captures for a commit, so does the stacked cache, and
    /// [`GdnCache::split_into`] gives each lane its part of the capture.
    ///
    /// # Errors
    ///
    /// Fails for no lanes, for a lane that has not run a forward yet (its
    /// state would be zeros, not its own), or for a mix of capturing and
    /// plain lanes.
    pub(crate) fn stack<'a>(caches: impl IntoIterator<Item = &'a GdnCache>) -> Result<Self> {
        let mut conv = Vec::new();
        let mut state = Vec::new();
        let mut capture = None;
        for cache in caches {
            if *capture.get_or_insert(cache.capture) != cache.capture {
                return Err(Error::Config(
                    "a lanes forward cannot mix capturing and plain lanes".into(),
                ));
            }
            let (Some(lane_conv), Some(lane_state)) = (cache.conv.as_ref(), cache.state.as_ref())
            else {
                return Err(Error::Config(
                    "a lane has no GDN state: it has not prefilled".into(),
                ));
            };
            conv.push(lane_conv);
            state.push(lane_state);
        }
        let Some(capture) = capture else {
            return Err(Error::Config("no lanes to stack".into()));
        };
        Ok(Self {
            conv: Some(concatenate(&conv, 0)?),
            state: Some(concatenate(&state, 0)?),
            capture,
            captured: None,
        })
    }

    /// Give each lane its batch row of this stacked cache's conv tail, state
    /// and capture, in the order [`GdnCache::stack`] took them.
    ///
    /// # Errors
    ///
    /// Fails when the lanes do not match the stacked batch.
    pub(crate) fn split_into<'a>(
        self,
        caches: impl ExactSizeIterator<Item = &'a mut GdnCache>,
    ) -> Result<()> {
        let (Some(conv), Some(state)) = (self.conv, self.state) else {
            return Err(Error::Config("the stacked GDN cache is empty".into()));
        };
        if usize::try_from(conv.shape()[0]).ok() != Some(caches.len()) {
            return Err(Error::Config(format!(
                "{} lanes for a batch of {}",
                caches.len(),
                conv.shape()[0]
            )));
        }
        for (row, cache) in (0i32..).zip(caches) {
            cache.conv = Some(batch_row(&conv, row));
            cache.state = Some(batch_row(&state, row));
            cache.captured = self
                .captured
                .as_ref()
                .map(|captured| captured.batch_row(row));
        }
        Ok(())
    }
}

/// A forward's cache as plain arrays, for a layer that replays ([`crate::replay`]).
impl GdnCache {
    /// A cache a forward left with this conv tail and state.
    pub(crate) fn holding(conv: Array, state: Array, capture: bool) -> Self {
        Self {
            conv: Some(conv),
            state: Some(state),
            capture,
            captured: None,
        }
    }

    /// What the last forward left: the conv tail, the state and, when it captured, the projected rows. `None`
    /// before a forward, and when the capture is the chain's.
    pub(crate) fn into_parts(self) -> Option<Vec<Array>> {
        let mut parts = vec![self.conv?, self.state?];
        match self.captured {
            None => {}
            Some(GdnCapture::Chain(_)) => return None,
            Some(GdnCapture::Launch(inputs)) => {
                let Projected {
                    qkv,
                    gate,
                    beta,
                    decay,
                } = inputs.projected;
                parts.extend([qkv, gate, beta, decay]);
            }
        }
        Some(parts)
    }

    /// Take the [`GdnCache::into_parts`] of a forward that started from the conv tail and state `before`.
    ///
    /// # Errors
    ///
    /// Fails for another number of parts than this cache's forwards leave.
    pub(crate) fn restore(
        &mut self,
        before: (Array, Array),
        parts: impl Iterator<Item = Array>,
    ) -> Result<()> {
        let parts: Vec<Array> = parts.collect();
        let count = parts.len();
        let wrong = || Error::Config(format!("{count} arrays for a GDN cache"));
        let mut parts = parts.into_iter();
        let (Some(conv), Some(state)) = (parts.next(), parts.next()) else {
            return Err(wrong());
        };
        self.captured = if self.capture {
            let [qkv, gate, beta, decay] =
                <[Array; 4]>::try_from(parts.collect::<Vec<_>>()).map_err(|_| wrong())?;
            Some(GdnCapture::Launch(Inputs {
                projected: Projected {
                    qkv,
                    gate,
                    beta,
                    decay,
                },
                conv: before.0,
                state: before.1,
            }))
        } else {
            None
        };
        self.conv = Some(conv);
        self.state = Some(state);
        Ok(())
    }
}

impl GdnCapture {
    /// The capture of batch row `row` alone.
    fn batch_row(&self, row: i32) -> Self {
        match self {
            // A launch serves one stream: row 0 is all of it.
            Self::Launch(inputs) => Self::Launch(inputs.clone()),
            Self::Chain(chain) => Self::Chain(ChainCapture {
                conv_input: batch_row(&chain.conv_input, row),
                queries: batch_row(&chain.queries, row),
                keys: batch_row(&chain.keys, row),
                values: batch_row(&chain.values, row),
                decay: batch_row(&chain.decay, row),
                beta: batch_row(&chain.beta, row),
                state: batch_row(&chain.state, row),
            }),
        }
    }
}

/// Row `row` of `x`'s batch axis, keeping the axis.
pub(crate) fn batch_row(x: &Array, row: i32) -> Array {
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    x.index(row..row + 1)
}

/// What a verify forward ran on, so that a commit can keep any prefix of its
/// rows: the captured rows of `commit_verified_window`.
enum GdnCapture {
    /// What the one launch started from ([`crate::gdn_step`]).
    Launch(Inputs),
    /// What the chain fed the recurrence.
    Chain(ChainCapture),
}

/// The recurrence's inputs in a forward of the chain.
struct ChainCapture {
    /// The conv input: the `kernel - 1` cached rows, then the forward's rows.
    conv_input: Array,
    queries: Array,
    keys: Array,
    values: Array,
    decay: Array,
    beta: Array,
    /// The state before the forward.
    state: Array,
}

/// One gated delta-rule block.
pub struct GatedDeltaNet {
    /// `in_proj_qkv`, `in_proj_z`, `in_proj_b` and `in_proj_a`, joined under
    /// the GDN glue or under `MTPLX_FUSED_GDN_INPROJ`.
    in_proj: Projections<QuantizedLinear>,
    /// Whether `MTPLX_FUSED_GDN_INPROJ` serves the input projections as one
    /// joined projection at every row count, as Python's `_FusedGDNInProj`.
    ///
    /// Opt-in only: the turbo profile does not set the switch. On the served
    /// Qwen4 pack it moved AR toward the "edge of every map" branch but broke
    /// block ocean/autumn/long parity (2026-12-29); see
    /// `rust/tools/parity/results/answer-parity-20261229.md`.
    fused_in_proj: bool,
    /// Whether the l2 norms and the gated norm's product run compiled.
    glue: bool,
    out_proj: QuantizedLinear,
    conv_weight: Array,
    a_log: Array,
    dt_bias: Array,
    norm_weight: Array,
    eps: f64,
    key_heads: i32,
    value_heads: i32,
    key_dim: i32,
    value_dim: i32,
    conv_kernel: i32,
    /// The launch in place of everything between the projections.
    step: Option<GdnStep>,
    /// Python's one-row decode step (`gdn_step_fused`), served before `step`
    /// at S = 1 when the cache already holds a state.
    step_fused: Option<GdnStepFused>,
}

impl GatedDeltaNet {
    /// Take the weights of the GDN block at `module` (`model.layers.N.linear_attn`),
    /// laid out for the exact glue when `glue` is set.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing.
    pub fn load(weights: &mut Weights, module: &str, glue: bool) -> Result<Self> {
        let text = weights.config().text.clone();
        let in_proj = ["qkv", "z", "b", "a"]
            .iter()
            .map(|part| weights.quantized(&format!("{module}.in_proj_{part}")))
            .collect::<Result<Vec<_>>>()?;
        let fused_in_proj = fused_in_proj_enabled();
        Self {
            in_proj: Projections::new(in_proj, glue || fused_in_proj)?,
            fused_in_proj,
            glue,
            out_proj: weights.quantized(&format!("{module}.out_proj"))?,
            conv_weight: weights.take(&format!("{module}.conv1d.weight"))?,
            a_log: weights.take(&format!("{module}.A_log"))?,
            dt_bias: weights.take(&format!("{module}.dt_bias"))?,
            norm_weight: weights.take(&format!("{module}.norm.weight"))?,
            eps: text.rms_norm_eps,
            key_heads: text.linear_num_key_heads,
            value_heads: text.linear_num_value_heads,
            key_dim: text.linear_key_head_dim,
            value_dim: text.linear_value_head_dim,
            conv_kernel: text.linear_conv_kernel_dim,
            step: None,
            step_fused: None,
        }
        .with_step()
    }

    /// The block with its launch, where its sizes and types allow one.
    fn with_step(mut self) -> Result<Self> {
        self.step = GdnStep::new(
            &self.conv_weight,
            &self.a_log,
            &self.dt_bias,
            &self.norm_weight,
            self.eps,
            self.recurrence_geometry().0,
        )?;
        self.step_fused = GdnStepFused::new(
            &self.conv_weight,
            &self.a_log,
            &self.dt_bias,
            &self.norm_weight,
            self.recurrence_geometry().0,
        )?;
        Ok(self)
    }

    /// The arrays a decode forward reads beside its input and its cache.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot build the launch's tables.
    pub(crate) fn arrays(&self) -> Result<Vec<Array>> {
        let mut arrays: Vec<Array> = self
            .in_proj
            .arrays()
            .into_iter()
            .chain(self.out_proj.arrays())
            .cloned()
            .collect();
        if let Some(step) = &self.step {
            arrays.extend(step.arrays()?);
        }
        if let Some(step) = &self.step_fused {
            arrays.extend(step.arrays());
        }
        Ok(arrays)
    }

    fn conv_dim(&self) -> i32 {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    /// The four GDN input projections of `input`: qkv, z, b and a.
    ///
    /// With `MTPLX_FUSED_GDN_INPROJ` on, Python's `_FusedGDNInProj` runs one
    /// affine projection over the joined 12,352-row weight for every call and
    /// splits at the cumulative output rows; that bypasses the S-Mode W4A8
    /// per-part path, as Python's fused module calls `_projection` directly.
    /// Off, or when the four parts cannot join, the per-part path is
    /// unchanged.
    fn project_in_proj(&self, input: &Array) -> Result<[Array; 4]> {
        let joined = if self.fused_in_proj {
            self.in_proj.forward_joined(input)?
        } else {
            None
        };
        let parts = match joined {
            Some(parts) => parts,
            // `in_proj_qkv` and `in_proj_z` are S-Mode's prefill W4A8
            // projections; `in_proj_b` and `in_proj_a` are not.
            None => self.in_proj.forward_with(input, |index, part| {
                if index < 2 {
                    prefill_w4a8::project(part, input)
                } else {
                    Ok(part.forward(input)?)
                }
            })?,
        };
        <[Array; 4]>::try_from(parts).map_err(|parts: Vec<Array>| {
            Error::Config(format!("{} GDN input projections", parts.len()))
        })
    }

    /// `GatedDeltaNet.__call__(inputs, mask=None, cache)`: the stock path's
    /// bits, everything between the projections in one launch for a decode
    /// step or a verify of one stream ([`crate::gdn_step`]).
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape or the kernel cannot be built.
    pub fn forward(&self, input: &Array, cache: &mut GdnCache) -> Result<Array> {
        let (batch, rows) = (input.shape()[0], input.shape()[1]);
        let [qkv, gate, beta, decay] = self.project_in_proj(input)?;
        let conv = match cache.conv.take() {
            Some(conv) => conv,
            None => zeros_of(
                &[batch, self.conv_kernel - 1, self.conv_dim()],
                input.dtype(),
            )?,
        };
        let had_state = cache.state.is_some();
        let state = match cache.state.take() {
            Some(state) => state,
            None => zeros::<f32>(&[batch, self.value_heads, self.value_dim, self.key_dim])?,
        };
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
        let gated = if let Some(stepped) = self.fused_decode(&inputs, had_state, cache)? {
            stepped
        } else {
            match self.launch(&inputs) {
            Some((step, layout)) => {
                let stepped = step.run(&inputs, layout)?;
                cache.conv = Some(stepped.conv);
                cache.state = Some(stepped.state);
                cache.captured = cache.capture.then_some(GdnCapture::Launch(inputs));
                stepped.out
            }
            None => self.chain(inputs, cache)?.reshape(&[
                batch,
                rows,
                self.value_heads * self.value_dim,
            ])?,
            }
        };
        prefill_w4a8::project(&self.out_proj, &gated)
    }

    /// Python's one-row `gdn_step_fused` at S = 1, when the cache already held
    /// so, with a state (the first prompt row of a cold forward is the chain's
    /// row: `_fused_step_applies` refuses an absent state).
    fn fused_decode(
        &self,
        inputs: &Inputs,
        had_state: bool,
        cache: &mut GdnCache,
    ) -> Result<Option<Array>> {
        if !had_state || cache.capture {
            return Ok(None);
        }
        let Some(step) = self.step_fused.as_ref().filter(|step| step.takes(inputs)) else {
            return Ok(None);
        };
        let stepped = step.run(inputs)?;
        cache.conv = Some(stepped.conv);
        cache.state = Some(stepped.state);
        cache.captured = None;
        Ok(Some(stepped.out))
    }

    /// The launch that serves `inputs` and the threadgroup it runs with, where the layer has one that gave its
    /// chain's bits.
    fn launch(&self, inputs: &Inputs) -> Option<(&GdnStep, i32)> {
        let step = self.step.as_ref().filter(|_| GdnStep::takes(inputs))?;
        let layout = step.layout(|threads| self.agrees(step, threads))?;
        Some((step, layout))
    }

    /// Whether `step` gives this layer's chain bit for bit on this GPU, over random rows and a random state.
    fn agrees(&self, step: &GdnStep, threads: i32) -> Result<bool> {
        let inputs = self.probe(8)?;
        let stepped = step.run(&inputs, threads)?;
        let _chain = Fused::Steps.force(false);
        let (out, conv, state) = self.chained(inputs)?;
        same_bits(&[
            (&stepped.out, &out),
            (&stepped.conv, &conv),
            (&stepped.state, &state),
        ])
    }

    /// Whether the prompt launches ([`crate::gdn_prefill`]) serve a forward of `qkv` that captures or not.
    fn preworks(&self, qkv: &Array, capture: bool) -> bool {
        !capture
            && qkv.shape()[0] == 1
            && qkv.shape()[1] >= gdn_prefill::MIN_ROWS
            && qkv.dtype() == Dtype::Bfloat16
            && self.step.is_some()
            && Fused::Prework.enabled()
            && gdn_prefill::proven(self.recurrence_geometry().0, || {
                let inputs = self.probe(gdn_prefill::MIN_ROWS + 1)?;
                let stock = {
                    let _chain = Fused::Prework.force(false);
                    self.chained(inputs.clone())?
                };
                let (rows, taps) = (gdn_prefill::MIN_ROWS + 1, self.taps()?);
                let g = self.recurrence_geometry().0;
                let [queries, keys, values] =
                    gdn_prefill::prework(&inputs.projected.qkv, &inputs.conv, taps, g)?;
                let (out, state) = self.recur(&inputs, &queries, &keys, &values)?;
                let gate = &inputs.projected.gate;
                let out = gdn_prefill::gated_norm(&out, gate, &self.norm_weight, self.eps, g)?
                    .reshape(&[1, rows, self.value_heads * self.value_dim])?;
                same_bits(&[(&out, &stock.0), (&state, &stock.2)])
            })
    }

    /// The recurrence over the normed queries and keys and the values of one stream's prompt rows.
    fn recur(
        &self,
        inputs: &Inputs,
        queries: &Array,
        keys: &Array,
        values: &Array,
    ) -> Result<(Array, Array)> {
        let beta = sigmoid(&inputs.projected.beta)?;
        let decay = gated_delta_g(&self.a_log, &inputs.projected.decay, &self.dt_bias)?;
        recurrence::run(
            &recurrence::Step {
                queries,
                keys,
                values,
                beta: &beta,
                decay: &decay,
                a_log: &self.a_log,
                decay_logits: &inputs.projected.decay,
                dt_bias: &self.dt_bias,
                state: &inputs.state,
            },
            true,
        )
    }

    fn taps(&self) -> Result<&Array> {
        self.step
            .as_ref()
            .map(GdnStep::taps)
            .ok_or_else(|| Error::Config("a GDN layer without a launch".into()))
    }

    /// Random inputs of `rows` rows, in the ranges a layer's projections give.
    fn probe(&self, rows: i32) -> Result<Inputs> {
        let wide = |shape: &[i32], seed: u64, scale: f32| -> Result<Array> {
            Ok(random::normal::<f32>(
                shape,
                None,
                Some(scale),
                &random::key(seed)?,
            )?)
        };
        let projected = |width: i32, seed: u64, scale: f32| -> Result<Array> {
            Ok(wide(&[1, rows, width], seed, scale)?.as_dtype(Dtype::Bfloat16)?)
        };
        Ok(Inputs {
            projected: Projected {
                qkv: projected(self.conv_dim(), 1, 1.0)?,
                gate: projected(self.value_heads * self.value_dim, 2, 2.0)?,
                beta: projected(self.value_heads, 3, 2.0)?,
                decay: projected(self.value_heads, 4, 4.0)?,
            },
            conv: wide(&[1, self.conv_kernel - 1, self.conv_dim()], 5, 1.0)?
                .as_dtype(Dtype::Bfloat16)?,
            state: wide(
                &[1, self.value_heads, self.value_dim, self.key_dim],
                6,
                0.05,
            )?,
        })
    }

    /// The chain's outputs `[batch, rows, Hv * Dv]`, conv tail and state from `inputs`.
    fn chained(&self, inputs: Inputs) -> Result<(Array, Array, Array)> {
        let shape = inputs.projected.gate.shape().to_vec();
        let mut cache = GdnCache::default();
        let out = self.chain(inputs, &mut cache)?.reshape(&shape)?;
        match (cache.conv, cache.state) {
            (Some(conv), Some(state)) => Ok((out, conv, state)),
            _ => Err(Error::Config("a chain without its state".into())),
        }
    }

    /// Everything between the projections, launch by launch: the gated norm of the recurrence's outputs
    /// `[batch, rows, Hv, Dv]`. `cache` takes the conv tail, the state and, when it captures, the rest.
    fn chain(&self, inputs: Inputs, cache: &mut GdnCache) -> Result<Array> {
        let qkv = &inputs.projected.qkv;
        let (batch, rows) = (qkv.shape()[0], qkv.shape()[1]);
        let keep = self.conv_kernel - 1;
        let g = self.recurrence_geometry().0;
        if self.preworks(qkv, cache.capture) {
            let [queries, keys, values] = gdn_prefill::prework(qkv, &inputs.conv, self.taps()?, g)?;
            cache.conv = Some(contiguous(&slice_rows(qkv, rows - keep, rows))?);
            let (out, state) = self.recur(&inputs, &queries, &keys, &values)?;
            cache.state = Some(state);
            let gate = &inputs.projected.gate;
            return gdn_prefill::gated_norm(&out, gate, &self.norm_weight, self.eps, g);
        }
        let conv_input = concatenate(&[&inputs.conv, qkv], 1)?;
        let total = conv_input.shape()[1];
        cache.conv = Some(contiguous(&slice_rows(&conv_input, total - keep, total))?);
        let conv_out = silu(&conv1d(
            &conv_input,
            &self.conv_weight,
            1,
            0,
            1,
            self.conv_dim(),
        )?)?;

        let key_width = self.key_heads * self.key_dim;
        let parts = split_at_indices(&conv_out, &[key_width, 2 * key_width], -1)?;
        let queries = parts[0].reshape(&[batch, rows, self.key_heads, self.key_dim])?;
        let keys = parts[1].reshape(&[batch, rows, self.key_heads, self.key_dim])?;
        let values = parts[2].reshape(&[batch, rows, self.value_heads, self.value_dim])?;
        let inv_scale = scalar_like(inv_sqrt(self.key_dim), &queries)?;
        let (queries, keys) = if self.glue {
            (
                glue::l2norm(&queries, Some(&inv_scale))?,
                glue::l2norm(&keys, None)?,
            )
        } else {
            (inv_scale.multiply(l2norm(&queries)?)?, l2norm(&keys)?)
        };
        let beta = sigmoid(&inputs.projected.beta)?;
        let decay = gated_delta_g(&self.a_log, &inputs.projected.decay, &self.dt_bias)?;
        let (out, next_state) = recurrence::run(
            &recurrence::Step {
                queries: &queries,
                keys: &keys,
                values: &values,
                beta: &beta,
                decay: &decay,
                a_log: &self.a_log,
                decay_logits: &inputs.projected.decay,
                dt_bias: &self.dt_bias,
                state: &inputs.state,
            },
            batch == 1 && !cache.capture,
        )?;
        let z_gate =
            inputs
                .projected
                .gate
                .reshape(&[batch, rows, self.value_heads, self.value_dim])?;
        cache.captured = cache.capture.then(|| {
            GdnCapture::Chain(ChainCapture {
                conv_input,
                queries,
                keys,
                values,
                decay,
                beta,
                state: inputs.state,
            })
        });
        cache.state = Some(next_state);

        let normed = rms_norm(&out, Some(&self.norm_weight), mtplx_mlx::narrow(self.eps))?;
        let gate = sigmoid(z_gate.as_dtype(Dtype::Float32)?)?;
        // `rms_norm` keeps `out`'s dtype, so the glue casts back to it too.
        if self.glue {
            glue::gated_product(&gate, &normed)
        } else {
            Ok(gate
                .multiply(normed.as_dtype(Dtype::Float32)?)?
                .as_dtype(out.dtype())?)
        }
    }
}

impl GatedDeltaNet {
    /// Keep the first `keep` rows of the last captured forward and forget the
    /// rest: the conv tail becomes the last `kernel - 1` rows of the cached
    /// rows and the kept ones, and the delta-rule state is run again from the
    /// state before the forward over the kept rows only (`replay_gdn` of
    /// `commit_verified_window`). The kernels step one row at a time, so the
    /// state after `keep` rows is the one the forward passed through.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub fn commit(&self, cache: &mut GdnCache, keep: i32) -> Result<()> {
        let captured = match cache.captured.take() {
            None => return Ok(()),
            Some(GdnCapture::Chain(captured)) => captured,
            Some(GdnCapture::Launch(inputs)) => {
                if keep >= inputs.rows() {
                    return Ok(());
                }
                let kept = inputs.first(keep);
                match self.launch(&kept) {
                    Some((step, layout)) => {
                        let stepped = step.run(&kept, layout)?;
                        cache.conv = Some(stepped.conv);
                        cache.state = Some(stepped.state);
                    }
                    // The lane went off after the forward: the chain passes through the same states.
                    None => {
                        self.chain(kept, cache)?;
                    }
                }
                return Ok(());
            }
        };
        let rows = captured.queries.shape()[1];
        if keep >= rows {
            return Ok(());
        }
        let tail = self.conv_kernel - 1;
        cache.conv = Some(contiguous(&slice_rows(
            &captured.conv_input,
            keep,
            keep + tail,
        ))?);
        let (_, state) = gated_delta_kernel(
            &slice_rows(&captured.queries, 0, keep),
            &slice_rows(&captured.keys, 0, keep),
            &slice_rows(&captured.values, 0, keep),
            &slice_rows(&captured.decay, 0, keep),
            &slice_rows(&captured.beta, 0, keep),
            &captured.state,
        )?;
        cache.state = Some(state);
        Ok(())
    }
}

impl GatedDeltaNet {
    /// The recurrence's head counts and widths, and the activations' type
    /// (the gated norm's weight is stored in it), for
    /// [`recurrence::warm_up`].
    pub(crate) fn recurrence_geometry(&self) -> (recurrence::Geometry, Dtype) {
        (
            recurrence::Geometry {
                key_heads: self.key_heads,
                key_dim: self.key_dim,
                value_heads: self.value_heads,
                value_dim: self.value_dim,
            },
            self.norm_weight.dtype(),
        )
    }
}

/// Whether every pair holds the same bits.
fn same_bits(pairs: &[(&Array, &Array)]) -> Result<bool> {
    let mut same = true;
    for (got, want) in pairs {
        let bits = match want.dtype() {
            Dtype::Float32 => Dtype::Uint32,
            _ => Dtype::Uint16,
        };
        eval([*got, *want])?;
        same &= got.dtype() == want.dtype()
            && got.view_dtype(bits)?.eq_values(&want.view_dtype(bits)?)?;
    }
    Ok(same)
}

/// `x.astype(f32) * rsqrt(sum(x.f32 ** 2, -1, keepdims) + 1e-6)`, cast back:
/// the exact FLA l2norm `GatedDeltaNet` uses for q and k.
fn l2norm(x: &Array) -> Result<Array> {
    let xf = x.as_dtype(Dtype::Float32)?;
    let sum = sum_axis(xf.multiply(&xf)?, -1, true)?;
    let eps = scalar_like(1e-6, &sum)?;
    let inv = mtplx_mlx::mlx_rs::ops::rsqrt(sum.add(&eps)?)?;
    Ok(xf.multiply(&inv)?.as_dtype(x.dtype())?)
}

/// `dim ** -0.5` as Python computes it, in double.
pub(crate) fn inv_sqrt(dim: i32) -> f64 {
    f64::from(dim).powf(-0.5)
}

/// `MTPLX_FUSED_GDN_INPROJ`, read as Python's `_fused_gdn_in_proj_enabled`:
/// on only for an on value, and off when unset.
fn fused_in_proj_enabled() -> bool {
    fused_in_proj_from(std::env::var("MTPLX_FUSED_GDN_INPROJ").ok().as_deref())
}

/// [`fused_in_proj_enabled`] for one raw value, split out for tests.
fn fused_in_proj_from(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        matches!(
            value.trim().to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

pub(crate) fn zeros_of(shape: &[i32], dtype: Dtype) -> Result<Array> {
    Ok(zeros::<f32>(shape)?.as_dtype(dtype)?)
}

pub(crate) fn slice_rows(x: &Array, start: i32, stop: i32) -> Array {
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    x.index((.., start..stop))
}

pub(crate) fn contiguous(x: &Array) -> Result<Array> {
    Ok(x.contiguous()?)
}

const GATED_DELTA_SOURCE: &str = r"
        auto n = thread_position_in_grid.z;
        auto b_idx = n / Hv;
        auto hv_idx = n % Hv;
        auto hk_idx = hv_idx / (Hv / Hk);
        constexpr int n_per_t = Dk / 32;

        // q, k: [B, T, Hk, Dk]
        auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
        auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;

        // v, y: [B, T, Hv, Dv]
        auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
        y += b_idx * T * Hv * Dv + hv_idx * Dv;

        auto dk_idx = thread_position_in_threadgroup.x;
        auto dv_idx = thread_position_in_grid.y;

        // state_in, state_out: [B, Hv, Dv, Dk]
        auto i_state = state_in + (n * Dv + dv_idx) * Dk;
        auto o_state = state_out + (n * Dv + dv_idx) * Dk;

        float state[n_per_t];
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          state[i] = static_cast<float>(i_state[s_idx]);
        }

        // g: [B, T, Hv]
        auto g_ = g + b_idx * T * Hv;
        auto beta_ = beta + b_idx * T * Hv;

        for (int t = 0; t < T; ++t) {
          if (true) {
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] * g_[hv_idx];
              kv_mem += state[i] * k_[s_idx];
            }
            kv_mem = simd_sum(kv_mem);

            auto delta = (v_[dv_idx] - kv_mem) * beta_[hv_idx];

            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) {
              auto s_idx = n_per_t * dk_idx + i;
              state[i] = state[i] + k_[s_idx] * delta;
              out += state[i] * q_[s_idx];
            }
            out = simd_sum(out);
            if (thread_index_in_simdgroup == 0) {
              y[dv_idx] = static_cast<InT>(out);
            }
          } else {
            y[dv_idx] = static_cast<InT>(0);
          }
          // Increment data pointers to next time step
          q_ += Hk * Dk;
          k_ += Hk * Dk;
          v_ += Hv * Dv;
          y += Hv * Dv;
          g_ += Hv;
          beta_ += Hv;
        }
        for (int i = 0; i < n_per_t; ++i) {
          auto s_idx = n_per_t * dk_idx + i;
          o_state[s_idx] = static_cast<StT>(state[i]);
        }
    ";

fn build_kernel() -> std::result::Result<MetalKernel, String> {
    MetalKernel::new(
        "gated_delta_step",
        &["q", "k", "v", "g", "beta", "state_in", "T"],
        &["y", "state_out"],
        GATED_DELTA_SOURCE,
        MetalKernelOptions {
            ensure_row_contiguous: true,
            ..Default::default()
        },
    )
    .map_err(|e| e.to_string())
}

thread_local! {
    /// The kernel handle is not `Send`; the engine runs every forward on one
    /// owner thread, which builds it once.
    static KERNEL: OnceCell<std::result::Result<MetalKernel, String>> = const { OnceCell::new() };
}

/// `mlx_lm.models.gated_delta.gated_delta_kernel` without a mask.
pub(crate) fn gated_delta_kernel(
    queries: &Array,
    keys: &Array,
    values: &Array,
    decay: &Array,
    beta: &Array,
    state: &Array,
) -> Result<(Array, Array)> {
    let [batch, rows, key_heads, key_dim] = dims4(keys)?;
    let [_, _, value_heads, value_dim] = dims4(values)?;
    let steps = Array::from_int(rows);
    let outputs = [
        MetalKernelOutput {
            shape: vec![batch, rows, value_heads, value_dim],
            dtype: queries.dtype(),
        },
        MetalKernelOutput {
            shape: state.shape().to_vec(),
            dtype: state.dtype(),
        },
    ];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("InT".to_owned(), TemplateArg::Dtype(queries.dtype())),
            ("StT".to_owned(), TemplateArg::Dtype(state.dtype())),
            ("Dk".to_owned(), TemplateArg::Int(key_dim)),
            ("Dv".to_owned(), TemplateArg::Int(value_dim)),
            ("Hk".to_owned(), TemplateArg::Int(key_heads)),
            ("Hv".to_owned(), TemplateArg::Int(value_heads)),
        ],
        ..Default::default()
    };
    let inputs = [queries, keys, values, decay, beta, state, &steps];
    // SAFETY: the source reads `queries`, `keys`, `values`, `decay`, `beta` and `state_in` only
    // inside the shapes given here and writes `y` and `state_out` only inside
    // the output shapes declared above, as the Python launch does.
    let mut out = KERNEL.with(|cell| {
        let kernel = cell
            .get_or_init(build_kernel)
            .as_ref()
            .map_err(|e| Error::Config(format!("gated_delta_step: {e}")))?;
        // SAFETY: see above.
        let out = unsafe {
            kernel.apply(
                &inputs,
                &outputs,
                (32, value_dim, batch * value_heads),
                (32, 4, 1),
                options,
            )
        };
        out.map_err(Error::from)
    })?;
    let state_out = out
        .pop()
        .ok_or_else(|| Error::Config("kernel output".into()))?;
    let y = out
        .pop()
        .ok_or_else(|| Error::Config("kernel output".into()))?;
    Ok((y, state_out))
}

pub(crate) fn dims4(x: &Array) -> Result<[i32; 4]> {
    <[i32; 4]>::try_from(x.shape())
        .map_err(|_| Error::Config(format!("expected a 4-d array, got {:?}", x.shape())))
}

#[cfg(test)]
mod tests {
    use super::{ChainCapture, GdnCache, GdnCapture};
    use crate::Result;
    use crate::fused::Fused;
    use mtplx_mlx::mlx_rs::Array;
    use mtplx_mlx::mlx_rs::ops::arange;
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;

    fn lane(seed: i32) -> Result<GdnCache> {
        Ok(GdnCache {
            conv: Some(arange::<_, f32>(seed, seed + 24, 1)?.reshape(&[1, 3, 8])?),
            state: Some(arange::<_, f32>(-seed, -seed + 32, 1)?.reshape(&[1, 2, 4, 4])?),
            ..GdnCache::default()
        })
    }

    #[test]
    fn stacking_then_splitting_gives_each_lane_its_own_state() -> Result<()> {
        let originals = [lane(0)?, lane(100)?, lane(200)?];
        let stacked = GdnCache::stack(&originals)?;
        assert_eq!(
            stacked.conv.as_ref().map(Array::shape),
            Some(&[3, 3, 8][..])
        );
        assert_eq!(
            stacked.state.as_ref().map(Array::shape),
            Some(&[3, 2, 4, 4][..])
        );
        let mut lanes = [
            GdnCache::default(),
            GdnCache::default(),
            GdnCache::default(),
        ];
        stacked.split_into(lanes.iter_mut())?;
        for (lane, original) in lanes.iter().zip(&originals) {
            for (got, want) in [(&lane.conv, &original.conv), (&lane.state, &original.state)] {
                let (Some(got), Some(want)) = (got, want) else {
                    panic!("a split lane lost its state");
                };
                assert_eq!(got.shape(), want.shape());
                assert!(got.eq_exact(want)?);
            }
        }
        Ok(())
    }

    /// `[shape]` of smooth bf16 values that differ in every element.
    fn wave(shape: &[i32], phase: f32) -> Result<Array> {
        let count: i32 = shape.iter().product();
        Ok(arange::<_, f32>(0, count, 1)?
            .multiply(Array::from_f32(0.618_034))?
            .add(Array::from_f32(phase))?
            .sin()?
            .as_dtype(mtplx_mlx::mlx_rs::Dtype::Bfloat16)?
            .reshape(shape)?)
    }

    /// A depthwise conv over a stack of lanes, each padded to the longest,
    /// gives each lane's real rows, bit for bit, what the lane gives alone:
    /// GDN's conv (kernel 4 over 8192 channels) and PLE's (kernel 4 dilated
    /// by 3 over 2048 channels), at 2, 5 and 16 lanes of 1 to 4 rows (a
    /// decode round has 1, an MTP verify `1 + k`).
    #[test]
    fn a_depthwise_conv_over_padded_stacked_lanes_equals_each_lanes_own() -> Result<()> {
        use mtplx_mlx::mlx_rs::ops::conv1d;
        let longest = 4;
        for (channels, dilation) in [(8192, 1), (2048, 3)] {
            let tail = 3 * dilation;
            let weight = wave(&[channels, 4, 1], 1.5)?;
            for lanes in [2, 5, 16] {
                let input = wave(&[lanes, tail + longest, channels], 0.25)?;
                let stacked = conv1d(&input, &weight, 1, 0, dilation, channels)?;
                for lane in 0..lanes {
                    let rows = 1 + lane % longest;
                    let own = conv1d(
                        input.index((lane..lane + 1, ..tail + rows)),
                        &weight,
                        1,
                        0,
                        dilation,
                        channels,
                    )?;
                    let got = stacked.index((lane..lane + 1, ..rows));
                    assert_eq!(got.shape(), own.shape());
                    assert!(
                        got.eq_exact(&own)?,
                        "lane {lane} of {lanes}, {rows} rows, {channels} channels"
                    );
                }
            }
        }
        Ok(())
    }

    /// `[shape]` of smooth f32 values `scale * (offset + sin(..))`.
    fn wave_f32(shape: &[i32], phase: f32, scale: f32, offset: f32) -> Result<Array> {
        let count: i32 = shape.iter().product();
        Ok(arange::<_, f32>(0, count, 1)?
            .multiply(Array::from_f32(0.618_034))?
            .add(Array::from_f32(phase))?
            .sin()?
            .add(Array::from_f32(offset))?
            .multiply(Array::from_f32(scale))?
            .reshape(shape)?)
    }

    /// The recurrence over lanes stacked and padded to the longest gives
    /// each lane's real rows what the lane gives alone, bit for bit, and a
    /// lane with no padding its final state; a padded lane's commit rebuilds
    /// its state with the very call the lane alone makes. Real head counts
    /// and sizes (16 key and 32 value heads of 128), lanes of 1 to 4 rows.
    #[test]
    fn the_recurrence_over_padded_stacked_lanes_equals_each_lanes_own() -> Result<()> {
        use mtplx_mlx::mlx_rs::Dtype;
        let (lanes, longest) = (4, 4);
        let bf16 = |x: Array| x.as_dtype(Dtype::Bfloat16);
        let queries = bf16(wave_f32(&[lanes, longest, 16, 128], 0.1, 0.088, 0.0)?)?;
        let keys = bf16(wave_f32(&[lanes, longest, 16, 128], 0.7, 0.088, 0.0)?)?;
        let values = bf16(wave_f32(&[lanes, longest, 32, 128], 1.3, 1.0, 0.0)?)?;
        let decay = wave_f32(&[lanes, longest, 32], 1.9, 0.45, 1.1)?;
        let beta = bf16(wave_f32(&[lanes, longest, 32], 2.3, 0.45, 1.1)?)?;
        let state = wave_f32(&[lanes, 32, 128, 128], 2.9, 0.01, 0.0)?;
        let (out, last) =
            super::gated_delta_kernel(&queries, &keys, &values, &decay, &beta, &state)?;
        for lane in 0..lanes {
            let rows = 1 + lane % longest;
            let own = |x: &Array| x.index((lane..lane + 1, ..rows));
            let (own_out, own_state) = super::gated_delta_kernel(
                &own(&queries),
                &own(&keys),
                &own(&values),
                &own(&decay),
                &own(&beta),
                &state.index(lane..lane + 1),
            )?;
            let got = out.index((lane..lane + 1, ..rows));
            assert_eq!(got.shape(), own_out.shape());
            assert!(got.eq_exact(&own_out)?, "lane {lane}, {rows} rows");
            if rows == longest {
                assert!(
                    last.index(lane..lane + 1).eq_exact(&own_state)?,
                    "lane {lane}'s final state"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_lane_without_state_or_a_mix_of_capturing_lanes_is_refused() -> Result<()> {
        assert!(GdnCache::stack(&[lane(0)?, GdnCache::default()]).is_err());
        let mut capturing = lane(0)?;
        capturing.capture = true;
        assert!(GdnCache::stack(&[capturing, lane(1)?]).is_err());
        assert!(GdnCache::stack(&[]).is_err());
        let mut wrong = [GdnCache::default()];
        assert!(
            GdnCache::stack(&[lane(0)?, lane(1)?])?
                .split_into(wrong.iter_mut())
                .is_err()
        );
        Ok(())
    }

    /// Capturing lanes stack into a capturing cache, and its capture splits
    /// back into each lane's own rows.
    #[test]
    fn a_stacked_capture_splits_into_each_lanes_rows() -> Result<()> {
        let mut originals = [lane(0)?, lane(100)?];
        for original in &mut originals {
            original.capture = true;
        }
        let mut stacked = GdnCache::stack(&originals)?;
        assert!(stacked.capture);
        let rows = |phase: f32, shape: &[i32]| wave(shape, phase);
        let whole = rows(2.0, &[2, 4, 2, 4])?;
        stacked.captured = Some(GdnCapture::Chain(ChainCapture {
            conv_input: rows(1.0, &[2, 7, 8])?,
            queries: whole.clone(),
            keys: rows(3.0, &[2, 4, 2, 4])?,
            values: rows(4.0, &[2, 4, 2, 4])?,
            decay: rows(5.0, &[2, 4, 2])?,
            beta: rows(6.0, &[2, 4, 2])?,
            state: rows(7.0, &[2, 2, 4, 4])?,
        }));
        let mut lanes = [GdnCache::default(), GdnCache::default()];
        stacked.split_into(lanes.iter_mut())?;
        for (row, lane) in (0i32..).zip(&lanes) {
            let Some(GdnCapture::Chain(captured)) = lane.captured.as_ref() else {
                panic!("lane {row} lost its capture");
            };
            assert_eq!(captured.queries.shape(), &[1, 4, 2, 4]);
            assert!(captured.queries.eq_exact(whole.index(row..row + 1))?);
            assert_eq!(captured.state.shape(), &[1, 2, 4, 4]);
        }
        Ok(())
    }

    /// A GDN block of the Quality pack's shapes (16 key heads and 32 value
    /// heads of 128, a 4-tap conv, 2048 wide), random weights; the same
    /// weights for any `glue`.
    fn quality(glue: bool) -> Result<super::GatedDeltaNet> {
        use crate::glue::Projections;
        use crate::glue::tests::{HIDDEN, norm, quantized, scaled};
        let parts = [8192, 4096, 32, 32]
            .into_iter()
            .zip(300u64..)
            .map(|(width, seed)| quantized(width, HIDDEN, seed))
            .collect::<Result<Vec<_>>>()?;
        super::GatedDeltaNet {
            in_proj: Projections::new(parts, glue)?,
            glue,
            out_proj: quantized(HIDDEN, 4096, 305)?,
            conv_weight: scaled(&[8192, 4, 1], 306, 0.3)?,
            a_log: scaled(&[32], 307, 0.5)?,
            dt_bias: scaled(&[32], 308, 0.5)?,
            norm_weight: norm(128, 309)?,
            eps: 1e-6,
            key_heads: 16,
            value_heads: 32,
            key_dim: 128,
            value_dim: 128,
            conv_kernel: 4,
            step: None,
            step_fused: None,
            fused_in_proj: false,
        }
        .with_step()
    }

    /// The launch gives the chain's outputs, conv tail and state bit for bit at every width it serves, over a
    /// state a prefill left, and so does a commit of any first rows; one launch a forward and one a commit.
    #[test]
    fn one_launch_equals_the_chain() -> Result<()> {
        use crate::gdn_step::MAX_ROWS;
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::launches;
        let block = quality(true)?;
        let run = |fused: bool, rows: i32, keep: i32| -> Result<(Array, GdnCache, u32)> {
            let mut cache = GdnCache::default();
            {
                let _chain = Fused::Steps.force(false);
                block.forward(&bf16_normal(&[1, 20, HIDDEN], 500)?, &mut cache)?;
            }
            let _arm = Fused::Steps.force(fused);
            cache.capture = true;
            let x = bf16_normal(&[1, rows, HIDDEN], 501 + u64::from(rows.unsigned_abs()))?;
            let _ = launches::take();
            let out = block.forward(&x, &mut cache)?;
            block.commit(&mut cache, keep)?;
            Ok((out, cache, launches::take().matching("gdn_step")))
        };
        // The first served forward also launches the layer's proof.
        run(true, 1, 1)?;
        for rows in 1..=MAX_ROWS + 1 {
            for keep in [1, rows / 2, rows - 1, rows] {
                let keep = keep.clamp(1, rows);
                let label = format!("{rows} rows, {keep} kept");
                let (want, want_cache, none) = run(false, rows, keep)?;
                let (got, got_cache, count) = run(true, rows, keep)?;
                let served = rows <= MAX_ROWS;
                assert_eq!(none, 0, "{label}");
                assert_eq!(
                    count,
                    u32::from(served) + u32::from(served && keep < rows),
                    "{label}"
                );
                assert!(same_bits(&got, &want)?, "outputs, {label}");
                for (got, want) in [
                    (&got_cache.conv, &want_cache.conv),
                    (&got_cache.state, &want_cache.state),
                ] {
                    let (Some(got), Some(want)) = (got, want) else {
                        panic!("a forward left no state");
                    };
                    assert!(same_bits(got, want)?, "state, {label}");
                }
            }
        }
        Ok(())
    }

    /// The prompt launches give the chain's outputs, conv tail and state bit for bit, from an empty layer and from
    /// one a chunk left, two launches a forward; fewer rows, and a forward that captures, keep the chain.
    #[test]
    fn the_prompt_launches_equal_the_chain() -> Result<()> {
        use crate::gdn_prefill::MIN_ROWS;
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::launches;
        let block = quality(true)?;
        let run = |fused: bool, rows: i32, capture: bool| -> Result<(Vec<Array>, u32)> {
            let mut cache = GdnCache {
                capture,
                ..GdnCache::default()
            };
            let _arm = Fused::Prework.force(fused);
            let mut made = Vec::new();
            let _ = launches::take();
            for step in 0..2_u64 {
                let x = bf16_normal(&[1, rows, HIDDEN], 700 + step)?;
                made.push(block.forward(&x, &mut cache)?);
                made.extend(cache.conv.clone());
                made.extend(cache.state.clone());
            }
            Ok((made, launches::take().matching("gdn_prefill")))
        };
        // The first served forward also launches the geometry's proof.
        run(true, MIN_ROWS, false)?;
        for rows in [MIN_ROWS - 1, MIN_ROWS, 33, 257, 2048] {
            for capture in [false, true] {
                let label = format!("{rows} rows, capture {capture}");
                let (want, none) = run(false, rows, capture)?;
                let (got, count) = run(true, rows, capture)?;
                assert_eq!(none, 0, "{label}");
                let served = rows >= MIN_ROWS && !capture;
                assert_eq!(count, if served { 4 } else { 0 }, "{label}");
                assert_eq!((got.len(), want.len()), (6, 6), "{label}");
                for (place, (got, want)) in got.iter().zip(&want).enumerate() {
                    assert!(same_bits(got, want)?, "output {place}, {label}");
                }
            }
        }
        Ok(())
    }

    /// The glued block (joined inputs, compiled l2 norms, the gated norm's
    /// product compiled around its sigmoid) gives the stock block's outputs
    /// bit for bit: a prefill, then a decode call on the state it left.
    #[test]
    fn glued_block_equals_the_stock_block() -> Result<()> {
        use crate::glue::tests::{HIDDEN, each_call, same_bits};
        use crate::qsa::tests::bf16_normal;
        let (stock, glued) = (quality(false)?, quality(true)?);
        each_call(|batch, rows, seed| {
            let (mut stock_cache, mut glued_cache) = (GdnCache::default(), GdnCache::default());
            for (step, step_rows) in [(0, 6), (1, rows)] {
                let x = bf16_normal(&[batch, step_rows, HIDDEN], seed + step)?;
                let want = stock.forward(&x, &mut stock_cache)?;
                let got = glued.forward(&x, &mut glued_cache)?;
                assert!(
                    same_bits(&got, &want)?,
                    "step {step}: {batch}x{step_rows}, row-stable {}",
                    mtplx_mlx::RowStable::active()
                );
            }
            Ok(())
        })
    }

    /// Inside a scope that is on, S-Mode's prefill W4A8 lane serves a
    /// prefill-wide forward's `in_proj_qkv`, `in_proj_z` and `out_proj`, and
    /// the block stays within the lane's error of the stock block; inside a
    /// scope that is off, the block is the stock block bit for bit. Joined
    /// and separate inputs alike.
    #[test]
    fn prefill_w4a8_serves_the_block_inside_its_scope() -> Result<()> {
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::prefill_w4a8::tests::{ON, relative_rms};
        use crate::prefill_w4a8::{Scope, counts};
        use crate::qsa::tests::bf16_normal;
        for glue in [false, true] {
            let block = quality(glue)?;
            let x = bf16_normal(&[1, 100, HIDDEN], 410)?;
            let stock = block.forward(&x, &mut GdnCache::default())?;
            let off = {
                let _off = Scope::enter_with(None, 4096);
                block.forward(&x, &mut GdnCache::default())?
            };
            assert!(same_bits(&off, &stock)?, "glue {glue}: lane off");
            let before = counts().calls;
            let lane = {
                let _on = Scope::enter_with(Some(ON), 4096);
                block.forward(&x, &mut GdnCache::default())?
            };
            assert!(
                counts().calls >= before + 3,
                "glue {glue}: three projections"
            );
            let error = relative_rms(&lane, &stock)?;
            println!("GDN glue {glue}: the lane's block output within {error:.5} rms of stock");
            assert!(error > 0.0 && error < 0.05, "glue {glue}: {error}");
        }
        Ok(())
    }

    /// The compiled l2 norm, with and without its scale, equals the stock
    /// one over wide-ranging values.
    #[test]
    fn compiled_l2norm_equals_the_stock_one() -> Result<()> {
        use crate::glue::tests::same_bits;
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::scalar_like;
        for (batch, rows) in crate::glue::tests::CALLS {
            let x = bf16_normal(&[batch, rows, 16, 128], 400)?
                .multiply(bf16_normal(&[batch, rows, 16, 1], 401)?.exp()?)?;
            let scale = scalar_like(super::inv_sqrt(128), &x)?;
            let want = scale.multiply(super::l2norm(&x)?)?;
            assert!(same_bits(&crate::glue::l2norm(&x, Some(&scale))?, &want)?);
            let want = super::l2norm(&x)?;
            assert!(same_bits(&crate::glue::l2norm(&x, None)?, &want)?);
        }
        Ok(())
    }

    #[test]
    fn tmp_m_dependence() -> Result<()> {
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
        let on = quality(true)?;
        for seed in [810u64, 811] {
            let x35 = bf16_normal(&[1, 35, HIDDEN], seed)?;
            let x34 = x35.index((.., ..34, ..));
            let m35 = on.in_proj.forward_joined(&x35)?.unwrap();
            let m34 = on.in_proj.forward_joined(&x34)?.unwrap();
            for (name, i) in [("qkv",0usize),("z",1),("b",2),("a",3)] {
                let a = m35[i].index((.., ..34, ..));
                let b = m34[i].clone();
                println!("seed {seed} {name}: joined M35 rows0..33 == joined M34: {}", same_bits(&a, &b)?);
            }
        }
        Ok(())
    }

    /// `MTPLX_FUSED_GDN_INPROJ` reads Python's `_fused_gdn_in_proj_enabled`
    /// spellings: truthy values only, unset off.
    #[test]
    fn fused_in_proj_reads_pythons_spellings() {
        for (raw, want) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("false"), false),
            (Some("no"), false),
            (Some("off"), false),
            (Some("disabled"), false),
            (Some("maybe"), false),
            (Some("1"), true),
            (Some("true"), true),
            (Some("YES"), true),
            (Some(" on "), true),
        ] {
            assert_eq!(super::fused_in_proj_from(raw), want, "{raw:?}");
        }
    }

    /// With the lane on, the four input projections are one joined call split
    /// at qkv|z|b|a; with it off, each part runs on its own rows at prefill
    /// widths (and one row still takes the joined call).
    #[test]
    fn fused_in_proj_projects_once_and_splits_like_python() -> Result<()> {
        use crate::glue::Joinable;
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::qsa::tests::bf16_normal;
        use mtplx_mlx::mlx_rs::ops::concatenate;
        use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;

        let mut on = quality(true)?;
        on.fused_in_proj = true;
        let off = quality(true)?;
        assert!(on.in_proj.is_joined() && off.in_proj.is_joined());
        let widths = [8192, 4096, 32, 32];
        for (rows, seed) in [(1, 700u64), (4, 701), (35, 702)] {
            let x = bf16_normal(&[1, rows, HIDDEN], seed)?;
            let whole = on
                .in_proj
                .whole()
                .ok_or_else(|| crate::Error::Config("a joined GDN in_proj".into()))?
                .project(&x)?;
            let parts = on.project_in_proj(&x)?;
            let mut start = 0;
            for (part, &width) in parts.iter().zip(widths.iter()) {
                assert_eq!(part.shape(), [1, rows, width], "{rows} rows");
                let want = whole.index((.., .., start..start + width));
                assert!(same_bits(part, &want)?, "{rows} rows, part {width}");
                start += width;
            }
            let rebuilt = concatenate(&parts.iter().collect::<Vec<_>>(), -1)?;
            assert!(same_bits(&rebuilt, &whole)?, "{rows} rows, concatenated");

            let off_parts = off.project_in_proj(&x)?;
            let want_off = off.in_proj.forward_with(&x, |index, part| {
                if index < 2 {
                    crate::prefill_w4a8::project(part, &x)
                } else {
                    Ok(part.forward(&x)?)
                }
            })?;
            assert_eq!(off_parts.len(), want_off.len());
            for (index, (got, want)) in off_parts.iter().zip(want_off.iter()).enumerate() {
                assert!(
                    same_bits(got, want)?,
                    "{rows} rows: off arm part {index} is the per-part path"
                );
            }
        }
        Ok(())
    }

    /// The lane reaches `GatedDeltaNet::forward` at one row and at prefill
    /// widths; the one-row path takes the joined call with the lane off too,
    /// and both arms run the layer's cache updates.
    #[test]
    fn fused_in_proj_forward_serves_one_row_and_prefill_rows() -> Result<()> {
        use crate::glue::tests::{HIDDEN, same_bits};
        use crate::qsa::tests::bf16_normal;

        let mut on = quality(true)?;
        on.fused_in_proj = true;
        let off = quality(true)?;
        for (rows, seed) in [(1, 800u64), (4, 801), (16, 802), (35, 803)] {
            let x = bf16_normal(&[1, rows, HIDDEN], seed)?;
            let mut cache_on = GdnCache::default();
            let mut cache_off = GdnCache::default();
            let out_on = on.forward(&x, &mut cache_on)?;
            let out_off = off.forward(&x, &mut cache_off)?;
            assert_eq!(out_on.shape(), [1, rows, HIDDEN]);
            assert_eq!(out_off.shape(), [1, rows, HIDDEN]);
            if rows == 1 {
                assert!(
                    same_bits(&out_on, &out_off)?,
                    "one row takes the joined call either way"
                );
            } else if rows >= 16 {
                // From 16 rows MLX's affine `quantized_matmul` rounds the
                // joined 12,352-row call differently from the four part calls
                // (the boundary the one-row projection rule guards), so the
                // lane must move this layer's output.
                assert!(
                    !same_bits(&out_on, &out_off)?,
                    "{rows} rows: the lane runs the joined projection"
                );
            }
            assert!(cache_on.state.is_some() && cache_off.state.is_some());
        }
        Ok(())
    }
}
