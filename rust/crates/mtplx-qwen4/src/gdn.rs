//! Gated delta-rule (GDN) layer: `qwen4_exp.GatedDeltaNet` on its stock path, with
//! mlx-lm's `gated_delta_step` Metal kernel for the recurrence.

use std::cell::OnceCell;

use mtplx_mlx::mlx_rs::fast::{
    MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    rms_norm,
};
use mtplx_mlx::mlx_rs::ops::{concatenate, conv1d, sigmoid, split_at_indices, sum_axis, zeros};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{QuantizedLinear, gated_delta_g, scalar_like, silu};

use crate::glue::{self, Projections};
use crate::weights::Weights;
use crate::{Error, Result};
use crate::{prefill_w4a8, recurrence};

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

impl GdnCapture {
    /// The capture of batch row `row` alone.
    fn batch_row(&self, row: i32) -> Self {
        Self {
            conv_input: batch_row(&self.conv_input, row),
            queries: batch_row(&self.queries, row),
            keys: batch_row(&self.keys, row),
            values: batch_row(&self.values, row),
            decay: batch_row(&self.decay, row),
            beta: batch_row(&self.beta, row),
            state: batch_row(&self.state, row),
        }
    }
}

/// Row `row` of `x`'s batch axis, keeping the axis.
pub(crate) fn batch_row(x: &Array, row: i32) -> Array {
    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    x.index(row..row + 1)
}

/// What a verify forward fed the recurrence, so that a commit can keep any
/// prefix of its rows: the captured rows of `commit_verified_window`.
struct GdnCapture {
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
    /// the GDN glue.
    in_proj: Projections<QuantizedLinear>,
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
        Ok(Self {
            in_proj: Projections::new(in_proj, glue)?,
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
        })
    }

    fn conv_dim(&self) -> i32 {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    /// `GatedDeltaNet.__call__(inputs, mask=None, cache)` on the stock path.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape or the kernel cannot be built.
    pub fn forward(&self, input: &Array, cache: &mut GdnCache) -> Result<Array> {
        let (batch, rows) = (input.shape()[0], input.shape()[1]);
        // `in_proj_qkv` and `in_proj_z` are S-Mode's prefill W4A8
        // projections; `in_proj_b` and `in_proj_a` are not.
        let parts = self.in_proj.forward_with(input, |index, part| {
            if index < 2 {
                prefill_w4a8::project(part, input)
            } else {
                Ok(part.forward(input)?)
            }
        })?;
        let [qkv, z, beta_logits, decay_logits] = <[Array; 4]>::try_from(parts)
            .map_err(|parts| Error::Config(format!("{} GDN input projections", parts.len())))?;
        let z_gate = z.reshape(&[batch, rows, self.value_heads, self.value_dim])?;

        let conv_state = match cache.conv.take() {
            Some(state) => state,
            None => zeros_of(
                &[batch, self.conv_kernel - 1, self.conv_dim()],
                input.dtype(),
            )?,
        };
        let conv_input = concatenate(&[&conv_state, &qkv], 1)?;
        let total = conv_input.shape()[1];
        let keep = self.conv_kernel - 1;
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

        let state = match cache.state.take() {
            Some(state) => state,
            None => zeros::<f32>(&[batch, self.value_heads, self.value_dim, self.key_dim])?,
        };
        let beta = sigmoid(&beta_logits)?;
        let decay = gated_delta_g(&self.a_log, &decay_logits, &self.dt_bias)?;
        let (out, next_state) = recurrence::run(
            &recurrence::Step {
                queries: &queries,
                keys: &keys,
                values: &values,
                beta: &beta,
                decay: &decay,
                a_log: &self.a_log,
                decay_logits: &decay_logits,
                dt_bias: &self.dt_bias,
                state: &state,
            },
            batch == 1 && !cache.capture,
        )?;
        cache.captured = cache.capture.then(|| GdnCapture {
            conv_input,
            queries,
            keys,
            values,
            decay,
            beta,
            state,
        });
        cache.state = Some(next_state);

        let normed = rms_norm(&out, Some(&self.norm_weight), mtplx_mlx::narrow(self.eps))?;
        let gate = sigmoid(z_gate.as_dtype(Dtype::Float32)?)?;
        // `rms_norm` keeps `out`'s dtype, so the glue casts back to it too.
        let gated = if self.glue {
            glue::gated_product(&gate, &normed)?
        } else {
            gate.multiply(normed.as_dtype(Dtype::Float32)?)?
                .as_dtype(out.dtype())?
        };
        prefill_w4a8::project(&self.out_proj, &gated.reshape(&[batch, rows, -1])?)
    }
}

impl GatedDeltaNet {
    /// Keep the first `keep` rows of the last captured forward and forget the
    /// rest: the conv tail becomes the last `kernel - 1` rows of the cached
    /// rows and the kept ones, and the delta-rule state is run again from the
    /// state before the forward over the kept rows only (`replay_gdn` of
    /// `commit_verified_window`). The kernel steps one row at a time, so the
    /// state after `keep` rows is the one the forward passed through.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects a shape.
    pub fn commit(&self, cache: &mut GdnCache, keep: i32) -> Result<()> {
        let Some(captured) = cache.captured.take() else {
            return Ok(());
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
    use super::GdnCache;
    use crate::Result;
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
        stacked.captured = Some(super::GdnCapture {
            conv_input: rows(1.0, &[2, 7, 8])?,
            queries: rows(2.0, &[2, 4, 2, 4])?,
            keys: rows(3.0, &[2, 4, 2, 4])?,
            values: rows(4.0, &[2, 4, 2, 4])?,
            decay: rows(5.0, &[2, 4, 2])?,
            beta: rows(6.0, &[2, 4, 2])?,
            state: rows(7.0, &[2, 2, 4, 4])?,
        });
        let whole = stacked
            .captured
            .as_ref()
            .map(|c| c.queries.clone())
            .ok_or_else(|| crate::Error::Config("no capture".into()))?;
        let mut lanes = [GdnCache::default(), GdnCache::default()];
        stacked.split_into(lanes.iter_mut())?;
        for (row, lane) in (0i32..).zip(&lanes) {
            let Some(captured) = lane.captured.as_ref() else {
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
        Ok(super::GatedDeltaNet {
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
        })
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
}
