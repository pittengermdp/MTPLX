//! Hyper-connections: the `GatedResidual` read and write of `qwen4_exp.py`.
//!
//! The residual is `hc_count` streams of `hidden_size`, stored flat as
//! `[.., hc_count * hidden_size]`. A layer reads one mixed `hidden_size` input
//! from them and writes its block output back into every stream with a
//! per-stream weight.

use mtplx_mlx::mlx_rs::fast::rms_norm;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{mean_axis, sigmoid, sum_axis};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype, random};
use mtplx_mlx::{DenseLinear, Inject, scalar_like, silu};
use std::sync::OnceLock;

use crate::fused::Fused;
use crate::glue::{Projections, hc_write};
use crate::hc_q8::{self, Pending};
use crate::hc_v3;
use crate::stream_read::StreamRead;
use crate::weights::Weights;
use crate::wide_read::WideRead;
use crate::{Error, Result};

/// `GroupedRMSNorm`: RMS norm over each `group` features, then a full-width weight.
#[derive(Debug, Clone)]
pub struct GroupedRmsNorm {
    /// `[groups * group]`, used as stored.
    pub weight: Array,
    /// Features per group.
    pub group: i32,
    /// Epsilon, as the Python float.
    pub eps: f64,
}

impl GroupedRmsNorm {
    /// `rms_norm(x.reshape(.., -1, group), None, eps).reshape(x.shape) * weight`.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let shape = x.shape().to_vec();
        let mut grouped = shape[..shape.len() - 1].to_vec();
        grouped.extend([-1, self.group]);
        let normed = rms_norm(x.reshape(&grouped)?, None, mtplx_mlx::narrow(self.eps))?;
        Ok(normed.reshape(&shape)?.multiply(&self.weight)?)
    }
}

/// One `GatedResidual`: the read of a layer, or (without `inject`) the final mixer.
pub struct GatedResidual {
    norm: GroupedRmsNorm,
    /// The down projection, then (for a read) the block-inject head: joined
    /// under the hyper-connection glue.
    heads: Projections<DenseLinear>,
    up: DenseLinear,
    with_inject: bool,
    /// Under the glue, the norm weight times 1/4 ([`GatedResidual::read`]).
    quarter_norm: Option<Array>,
    hc_count: i32,
    hc_scale: f64,
    hidden: i32,
    /// S-Mode's 8-bit verify read ([`crate::hc_q8`]): the pack, built at load
    /// when asked for and the module's sizes and dtype allow it.
    q8: Option<hc_q8::Pack>,
    /// Production's 8-bit one-row read v3 ([`crate::hc_v3`]): the pack, built
    /// on the first unsuspended one-row read when `MTPLX_FUSED_HC_V3` is on
    /// and the module's sizes allow it. A block-drafter run suspends the
    /// one-row read for its prefill finish ([`crate::HcV3Suspend`]) and never
    /// builds a pack; an AR run builds it during the startup warm-up.
    v3: OnceLock<std::result::Result<Option<hc_v3::Pack>, String>>,
    /// The read in three launches ([`crate::stream_read`]), under the glue.
    three: Option<StreamRead>,
    /// A prompt chunk's read in three launches ([`crate::wide_read`]), under the glue.
    wide: Option<WideRead>,
}

/// How a [`Read`]'s inject weights are spelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    /// `2 * sigmoid(..)`: the stock read's, the three-launch read's and the 8-bit verify read's.
    Doubled,
    /// The sigmoid alone: the glue's read, whose write doubles it.
    Sigmoid,
}

/// What a read with a block-inject head returns.
#[derive(Clone)]
pub struct Read {
    /// The mixed block input `[.., hidden]`.
    pub mixed: Array,
    /// The streams the read was taken from `[.., hc * hidden]`.
    pub streams: Array,
    /// Per-stream write weights `[.., hc]`: `2 * sigmoid(..)` on the stock
    /// path and from a kernel's read; the sigmoid alone from the glue's
    /// chain, whose write doubles it.
    pub inject: Array,
    gate: Gate,
}

impl Read {
    /// A kernel's read of `streams`, from its arrays.
    pub(crate) const fn doubled(mixed: Array, streams: Array, inject: Array) -> Self {
        Self {
            mixed,
            streams,
            inject,
            gate: Gate::Doubled,
        }
    }

    /// Whether the write weights came doubled, as every kernel's do.
    pub(crate) fn is_doubled(&self) -> bool {
        self.gate == Gate::Doubled
    }

    /// The write weights as this read spelled them, for the fused expert launches.
    pub(crate) const fn write_weights(&self) -> Inject<'_> {
        match self.gate {
            Gate::Doubled => Inject::Whole(&self.inject),
            Gate::Sigmoid => Inject::Half(&self.inject),
        }
    }
}

impl GatedResidual {
    /// Take the weights of the `GatedResidual` at `module` (with its
    /// block-inject head when `with_inject`), laid out for the exact glue
    /// when `glue` is set and with the 8-bit verify pack when `q8` is
    /// ([`GatedResidual::new`]).
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing.
    pub fn load(
        weights: &mut Weights,
        module: &str,
        with_inject: bool,
        glue: bool,
        q8: bool,
    ) -> Result<Self> {
        let text = &weights.config().text;
        let (hc_count, hidden, eps) = (text.hc_count, text.hidden_size, text.rms_norm_eps);
        let norm = GroupedRmsNorm {
            weight: weights.take(&format!("{module}.hc_norm.weight"))?,
            group: hidden,
            eps,
        };
        let down = weights.dense(&format!("{module}.input_mix_weight_down"))?;
        let up = weights.dense(&format!("{module}.input_mix_weight_up"))?;
        let inject = if with_inject {
            Some(weights.dense(&format!("{module}.block_inject_weight"))?)
        } else {
            None
        };
        Self::new(norm, down, inject, up, hc_count, glue, q8)
    }

    /// A `GatedResidual` of `hc_count` streams of `norm.group` features. With
    /// `glue`, four streams and bf16 or f32 weights (where scaling by 1/4 is
    /// exact), its weights are laid out for the fused read: the down and
    /// inject weights joined, the norm weight times 1/4. With `q8`, and
    /// sizes and a dtype the 8-bit verify read serves, its pack is built from
    /// the same weights, which stay ([`crate::hc_q8::Pack::quantize`]).
    ///
    /// # Errors
    ///
    /// Fails for an `hc_count` out of range, or when MLX cannot lay out the
    /// weights.
    pub(crate) fn new(
        norm: GroupedRmsNorm,
        down: DenseLinear,
        inject: Option<DenseLinear>,
        up: DenseLinear,
        hc_count: i32,
        glue: bool,
        q8: bool,
    ) -> Result<Self> {
        let hc_scale = i16::try_from(hc_count)
            .map(f64::from)
            .map_err(|_| crate::Error::Config(format!("hc_count {hc_count} out of range")))?;
        let with_inject = inject.is_some();
        let geometry = hc_q8::Geometry {
            hc: hc_count,
            hidden: norm.group,
            lowrank: down.weight.shape()[0],
        };
        let q8 = if q8 && hc_q8::Pack::admits(geometry, down.weight.dtype()) {
            Some(hc_q8::Pack::quantize(
                &down.weight,
                inject.as_ref().map(|inject| &inject.weight),
                &up.weight,
                hc_count,
            )?)
        } else {
            None
        };
        let heads: Vec<DenseLinear> = std::iter::once(down).chain(inject).collect();
        let exact_quarter = |a: &Array| matches!(a.dtype(), Dtype::Bfloat16 | Dtype::Float32);
        let fold = glue
            && hc_count == 4
            && exact_quarter(&norm.weight)
            && heads.iter().all(|head| exact_quarter(&head.weight));
        let quarter_norm = if fold {
            let quarter = norm.weight.multiply(scalar_like(0.25, &norm.weight)?)?;
            eval([&quarter])?;
            Some(quarter)
        } else {
            None
        };
        let hidden = norm.group;
        let heads = Projections::new(heads, fold)?;
        let rank = up.weight.shape().get(1).copied().unwrap_or(0);
        let wide = heads
            .whole()
            .filter(|whole| fold && whole.weight.shape()[0] >= rank)
            .map(|whole| WideRead {
                norm: norm.weight.clone(),
                down: whole.weight.index(..rank),
                up: up.weight.clone(),
                inject: with_inject.then(|| whole.weight.index(rank..)),
                eps: norm.eps,
                hc: hc_count,
                hidden,
            })
            .filter(WideRead::fits);
        let three = heads.whole().filter(|_| fold).and_then(|whole| {
            StreamRead::new(
                &norm.weight,
                &whole.weight,
                &up.weight,
                norm.eps,
                geometry,
                with_inject,
            )
        });
        Ok(Self {
            norm,
            heads,
            up,
            with_inject,
            quarter_norm,
            hc_count,
            hc_scale,
            hidden,
            q8,
            v3: OnceLock::new(),
            three,
            wide,
        })
    }

    /// Production's one-row v3 pack, quantized on first use. The source weights
    /// stay in `heads` and `up`; a run that never takes an unsuspended one-row
    /// read never pays the quantization or holds its arrays.
    fn v3_pack(&self) -> Result<Option<&hc_v3::Pack>> {
        if !self.with_inject || !hc_v3::enabled() {
            return Ok(None);
        }
        let built = self.v3.get_or_init(|| {
            let parts = self.heads.parts();
            let (Some(down), Some(inject)) = (parts.first(), parts.get(1)) else {
                return Ok(None);
            };
            hc_v3::Pack::prepare(&down.weight, &inject.weight, &self.up.weight, self.hc_count)
                .map_err(|error| error.to_string())
        });
        match built {
            Ok(pack) => Ok(pack.as_ref()),
            Err(error) => Err(Error::Config(format!("the HC v3 pack: {error}"))),
        }
    }

    /// Whether these streams are an unsuspended one-row read the v3 kernels
    /// could serve. Multi-row prefill and verify reads never build the pack,
    /// and the block drafter's suspended finish leaves it unbuilt as well.
    fn v3_serves(&self, streams: &Array, norm_weight: &Array) -> bool {
        if hc_v3::suspended() {
            return false;
        }
        let shape = streams.shape();
        let total = self.hc_count * self.hidden;
        let rows: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
        rows == 1
            && shape.last() == Some(&total)
            && norm_weight.shape() == [total]
            && norm_weight.dtype() == streams.dtype()
            && matches!(streams.dtype(), Dtype::Bfloat16 | Dtype::Float16)
    }

    /// `[.., hc, hidden]` for `x` of `[.., hc * hidden]`.
    fn split_streams(&self, x: &Array) -> Result<Array> {
        let lead = &x.shape()[..x.ndim() - 1];
        let mut split = lead.to_vec();
        split.extend([self.hc_count, self.hidden]);
        Ok(x.reshape(&split)?)
    }

    fn mix(&self, normed: &Array, down: &Array) -> Result<Array> {
        let hc = scalar_like(self.hc_scale, down)?;
        let mix = silu(&down.divide(&hc)?)?;
        let mix = sigmoid(self.up.forward(&mix)?)?;
        let mix = self.split_streams(&mix)?;
        let grouped = self.split_streams(normed)?;
        Ok(mean_axis(mix.multiply(&grouped)?, -2, false)?)
    }

    /// The read's projections of `normed` and their outputs (the down
    /// projection, then the inject logits).
    fn heads(&self, normed: &Array) -> Result<(Array, Option<Array>)> {
        let mut outputs = self.heads.forward(normed)?.into_iter();
        let down = outputs
            .next()
            .ok_or_else(|| crate::Error::Config("a read without a down projection".into()))?;
        Ok((down, outputs.next()))
    }

    /// The fused read of `streams` (`quarter_norm` is the norm weight / 4):
    /// the normed streams come out a quarter of the stock ones, so the joined
    /// projection gives the down output and inject logits already divided by
    /// `hc` = 4, and the sum over the streams of the gated quarter-streams is
    /// the stock mean. Every step scales exactly, so each value equals the
    /// stock read's bit for bit; the two sigmoids stay their own launches.
    fn fused(&self, streams: &Array, quarter_norm: &Array) -> Result<(Array, Option<Array>)> {
        let shape = streams.shape().to_vec();
        let grouped = self.split_streams(streams)?;
        let normed = rms_norm(&grouped, None, mtplx_mlx::narrow(self.norm.eps))?
            .reshape(&shape)?
            .multiply(quarter_norm)?;
        let (down, inject) = self.heads(&normed)?;
        let mix = sigmoid(self.up.forward(&silu(&down)?)?)?;
        let mixed = sum_axis(
            self.split_streams(&mix)?
                .multiply(self.split_streams(&normed)?)?,
            -2,
            false,
        )?;
        Ok((mixed, inject.map(|logits| sigmoid(&logits)).transpose()?))
    }

    /// The read of a layer: the mixed input and the inject weights.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes, or when called on the final mixer.
    pub fn read(&self, streams: Array) -> Result<Read> {
        if !self.with_inject {
            return Err(crate::Error::Config(
                "read on a mixer without inject".into(),
            ));
        }
        if self.v3_serves(&streams, &self.norm.weight)
            && let Some(v3) = self.v3_pack()?
            && let Some(out) = hc_v3::read(&streams, &self.norm.weight, v3)?
        {
            return Ok(Read {
                mixed: out.mixed,
                streams,
                inject: out.inject,
                gate: Gate::Doubled,
            });
        }
        if let Some(three) = self.three_launches(&streams) {
            return Self::short_read(three, streams, None);
        }
        if let Some(three) = self.free_launches(&streams) {
            let out = three.read_free(&streams, None)?;
            return Self::doubled(out, streams);
        }
        if let Some(wide) = self.wide_launches(&streams) {
            return Self::doubled(wide.read(&streams, None)?, streams);
        }
        if let Some(quarter_norm) = &self.quarter_norm {
            let (mixed, gate) = self.fused(&streams, quarter_norm)?;
            let inject =
                gate.ok_or_else(|| crate::Error::Config("a read without inject".into()))?;
            return Ok(Read {
                mixed,
                streams,
                inject,
                gate: Gate::Sigmoid,
            });
        }
        let normed = self.norm.forward(&streams)?;
        let (down, logits) = self.heads(&normed)?;
        let mixed = self.mix(&normed, &down)?;
        let logits = logits.ok_or_else(|| crate::Error::Config("a read without inject".into()))?;
        let hc = scalar_like(self.hc_scale, &logits)?;
        let two = scalar_like(2.0, &logits)?;
        let inject = two.multiply(sigmoid(logits.divide(&hc)?)?)?;
        Ok(Read {
            mixed,
            streams,
            inject,
            gate: Gate::Doubled,
        })
    }

    /// The read of the streams `previous` (`writer`'s read of the block before) leaves once `block`
    /// (`[.., hidden]`) is written into them: that write folded into the first of three launches where they
    /// serve, else [`GatedResidual::write`] and then [`GatedResidual::read`]. The bits are the same.
    ///
    /// # Errors
    ///
    /// As [`GatedResidual::read`].
    pub fn read_after(&self, writer: &Self, previous: &Read, block: &Array) -> Result<Read> {
        if self.folds(previous, block)
            && self.v3_serves(&previous.streams, &self.norm.weight)
            && let Some(v3) = self.v3_pack()?
            && let Some(out) = hc_v3::read_pending(
                &previous.streams,
                &self.norm.weight,
                v3,
                block,
                &previous.inject,
            )?
        {
            return Ok(Read {
                mixed: out.mixed,
                streams: out.written,
                inject: out.inject,
                gate: Gate::Doubled,
            });
        }
        if self.folds(previous, block)
            && let Some(three) = self.three_launches(&previous.streams)
        {
            let pending = Pending {
                block,
                inject: &previous.inject,
            };
            return Self::short_read(three, previous.streams.clone(), Some(pending));
        }
        if self.folds(previous, block)
            && let Some(three) = self.free_launches(&previous.streams)
        {
            let pending = Pending {
                block,
                inject: &previous.inject,
            };
            return Self::free_read(three, previous.streams.clone(), Some(pending));
        }
        if self.folds(previous, block)
            && let Some(wide) = self.wide_launches(&previous.streams)
        {
            let pending = Pending {
                block,
                inject: &previous.inject,
            };
            let read = wide.read(&previous.streams, Some(pending))?;
            return Self::doubled(read, previous.streams.clone());
        }
        self.read(writer.write(previous, block)?)
    }

    /// The prompt read of `x`, where this module has one and it takes `x`.
    fn wide_launches(&self, x: &Array) -> Option<&WideRead> {
        self.wide.as_ref().filter(|_| WideRead::takes(x))
    }

    /// The three-launch read of `x`, where this module has one, it takes `x`, and it gave the chain's bits.
    fn three_launches(&self, x: &Array) -> Option<&StreamRead> {
        self.three
            .as_ref()
            .filter(|three| StreamRead::takes(x) && three.proven(|| self.agrees(three)))
    }

    /// The wide verify launches of `x`, when a free-row verify may use them and they gave the chain's bits.
    fn free_launches(&self, x: &Array) -> Option<&StreamRead> {
        let shape = x.shape();
        let rows: i32 = shape[..shape.len().saturating_sub(1)].iter().product();
        self.three.as_ref().filter(|three| {
            three.takes_free(x) && three.proven_free(rows, || self.agrees_free(three, rows))
        })
    }

    /// Whether `three` gives the chain's bits on this GPU: one read of a random row, with a write pending.
    fn agrees(&self, three: &StreamRead) -> Result<bool> {
        let _chain = Fused::Reads.force(false);
        let row = |width: i32, seed: u64| -> Result<Array> {
            Ok(
                random::normal::<f32>(&[1, 1, width], None, None, &random::key(seed)?)?
                    .as_dtype(self.norm.weight.dtype())?,
            )
        };
        let (streams, block) = (row(self.hc_count * self.hidden, 1)?, row(self.hidden, 2)?);
        let inject = row(self.hc_count, 3)?;
        let pending = Pending {
            block: &block,
            inject: &inject,
        };
        let short = three.read(&streams, Some(pending))?;
        let written = hc_q8::write_doubled(&streams, &block, &inject)?;
        let mut pairs = vec![(short.written, written.clone())];
        if self.with_inject {
            let chain = self.read(written)?;
            pairs.push((short.inject, chain.inject.add(&chain.inject)?));
            pairs.push((Some(short.mixed), chain.mixed));
        } else {
            pairs.push((Some(short.mixed), self.mix_only(&written)?));
        }
        let mut same = true;
        for (short, chain) in pairs {
            same = same
                && match short {
                    Some(short) => short
                        .view_dtype(Dtype::Uint16)?
                        .eq_values(&chain.view_dtype(Dtype::Uint16)?)?,
                    None => false,
                };
        }
        Ok(same)
    }

    /// Whether the wide launches give the chain's bits at `rows` rows, with a write pending.
    fn agrees_free(&self, three: &StreamRead, rows: i32) -> Result<bool> {
        let _chain = Fused::Reads.force(false);
        let row = |width: i32, seed: u64| -> Result<Array> {
            Ok(
                random::normal::<f32>(&[1, rows, width], None, None, &random::key(seed)?)?
                    .as_dtype(self.norm.weight.dtype())?,
            )
        };
        let (streams, block) = (row(self.hc_count * self.hidden, 1)?, row(self.hidden, 2)?);
        let inject = row(self.hc_count, 3)?;
        let pending = Pending {
            block: &block,
            inject: &inject,
        };
        let short = three.read_free(&streams, Some(pending))?;
        let written = hc_q8::write_doubled(&streams, &block, &inject)?;
        let mut pairs = vec![(short.written, written.clone())];
        if self.with_inject {
            let chain = self.read(written)?;
            pairs.push((short.inject, chain.inject.add(&chain.inject)?));
            pairs.push((Some(short.mixed), chain.mixed));
        } else {
            pairs.push((Some(short.mixed), self.mix_only(&written)?));
        }
        let mut same = true;
        for (short, chain) in pairs {
            same = same
                && match short {
                    Some(short) => short
                        .view_dtype(Dtype::Uint16)?
                        .eq_values(&chain.view_dtype(Dtype::Uint16)?)?,
                    None => false,
                };
        }
        Ok(same)
    }

    /// The three-launch read of `streams`, with `pending` folded in.
    fn short_read(
        three: &StreamRead,
        streams: Array,
        pending: Option<Pending<'_>>,
    ) -> Result<Read> {
        Self::doubled(three.read(&streams, pending)?, streams)
    }

    /// The wide verify read of `streams`, with `pending` folded in.
    fn free_read(three: &StreamRead, streams: Array, pending: Option<Pending<'_>>) -> Result<Read> {
        Self::doubled(three.read_free(&streams, pending)?, streams)
    }

    /// A kernel's read of `streams`, whose inject weights come doubled.
    fn doubled(out: hc_q8::Output, streams: Array) -> Result<Read> {
        Ok(Read {
            mixed: out.mixed,
            streams: out.written.unwrap_or(streams),
            inject: out
                .inject
                .ok_or_else(|| Error::Config("a kernel's read without inject".into()))?,
            gate: Gate::Doubled,
        })
    }

    /// Whether the write of `block` after `previous` can go into this module's read: `previous`'s weights come
    /// doubled, and both are in the stream dtype and its rows.
    fn folds(&self, previous: &Read, block: &Array) -> bool {
        let lead = &previous.streams.shape()[..previous.streams.ndim().saturating_sub(1)];
        let fits = |array: &Array, last: i32| {
            array.dtype() == previous.streams.dtype()
                && array.shape().split_last() == Some((&last, lead))
        };
        self.with_inject
            && previous.gate == Gate::Doubled
            && fits(block, self.hidden)
            && fits(&previous.inject, self.hc_count)
    }

    /// The final mixer: the mixed `[.., hidden]` read without inject weights.
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn mix_only(&self, streams: &Array) -> Result<Array> {
        if let Some(three) = self.three_launches(streams) {
            return Ok(three.read(streams, None)?.mixed);
        }
        if let Some(three) = self.free_launches(streams) {
            return Ok(three.read_free(streams, None)?.mixed);
        }
        if let Some(wide) = self.wide_launches(streams) {
            return Ok(wide.read(streams, None)?.mixed);
        }
        if let Some(quarter_norm) = &self.quarter_norm {
            return Ok(self.fused(streams, quarter_norm)?.0);
        }
        let normed = self.norm.forward(streams)?;
        let (down, _) = self.heads(&normed)?;
        self.mix(&normed, &down)
    }

    /// The arrays a decode read of this module's kernels reads beside the streams.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot build the kernels' table.
    pub(crate) fn arrays(&self) -> Result<Vec<Array>> {
        let mut arrays = vec![self.norm.weight.clone()];
        if let Some(three) = &self.three {
            arrays.extend(three.arrays()?);
        }
        if let Some(q8) = &self.q8 {
            arrays.extend(
                [&q8.w1_q, &q8.w1_s, &q8.w1_b, &q8.w2_q, &q8.w2_s, &q8.w2_b].map(Clone::clone),
            );
        }
        if let Some(Ok(Some(v3))) = self.v3.get() {
            arrays.extend(v3.arrays().map(Clone::clone));
        }
        Ok(arrays)
    }

    /// Whether this module has an 8-bit verify pack: it was asked for at
    /// load, and the module's sizes and dtype allow it.
    #[must_use]
    pub const fn has_verify_pack(&self) -> bool {
        self.q8.is_some()
    }

    /// The pack, when it serves a read of the streams `x` (`[.., hc *
    /// hidden]`): rows and dtype the kernels take.
    fn verify_pack(&self, x: &Array) -> Option<&hc_q8::Pack> {
        let rows: i32 = x.shape()[..x.ndim().saturating_sub(1)].iter().product();
        let pack = self.q8.as_ref()?;
        if pack.serves(rows, x.dtype()) {
            Some(pack)
        } else {
            hc_q8::note_fallback();
            None
        }
    }

    /// The read of a layer in a verify forward: S-Mode's 8-bit read
    /// ([`crate::hc_q8::read`]) where this module has a pack that serves the
    /// rows, else [`GatedResidual::read`]. Not row-stable: see
    /// [`crate::hc_q8`].
    ///
    /// # Errors
    ///
    /// As [`GatedResidual::read`].
    pub fn verify_read(&self, streams: Array) -> Result<Read> {
        match self.verify_pack(&streams) {
            Some(pack) if self.with_inject => self.q8_read(pack, streams, None),
            _ => self.read(streams),
        }
    }

    /// In a verify forward, the read of the streams `previous` (`writer`'s
    /// read of the block before) leaves once `block` (`[.., hidden]`) is
    /// written into them. Where this module's 8-bit read serves, `previous`'s
    /// inject weights come doubled (an 8-bit or a stock read's) and `block`
    /// and they are in the stream dtype, the write is folded into the read's
    /// first pass (Python's `pending`), which writes the stock write's bits;
    /// otherwise `writer` writes ([`GatedResidual::write`]) and this module
    /// reads ([`GatedResidual::verify_read`]).
    ///
    /// # Errors
    ///
    /// As [`GatedResidual::read`].
    pub fn verify_read_after(&self, writer: &Self, previous: &Read, block: &Array) -> Result<Read> {
        if self.folds(previous, block)
            && let Some(pack) = self.verify_pack(&previous.streams)
        {
            let pending = Pending {
                block,
                inject: &previous.inject,
            };
            return self.q8_read(pack, previous.streams.clone(), Some(pending));
        }
        let streams = writer.write(previous, block)?;
        self.verify_read(streams)
    }

    /// The final mixer's read in a verify forward: the 8-bit read without
    /// inject (`hc_final_mix_q8`) where this module has a pack that serves
    /// the rows, else [`GatedResidual::mix_only`].
    ///
    /// # Errors
    ///
    /// As [`GatedResidual::mix_only`].
    pub fn verify_mix_only(&self, streams: &Array) -> Result<Array> {
        match self.verify_pack(streams) {
            Some(pack) => Ok(hc_q8::read(
                streams,
                &self.norm.weight,
                pack,
                self.norm.eps,
                None,
                false,
                &hc_q8::settings(),
            )?
            .mixed),
            None => self.mix_only(streams),
        }
    }

    /// The 8-bit read of `streams`, with `pending` folded in.
    fn q8_read(
        &self,
        pack: &hc_q8::Pack,
        streams: Array,
        pending: Option<Pending<'_>>,
    ) -> Result<Read> {
        let out = hc_q8::read(
            &streams,
            &self.norm.weight,
            pack,
            self.norm.eps,
            pending,
            true,
            &hc_q8::settings(),
        )?;
        Self::doubled(out, streams)
    }

    /// Write `block` (`[.., hidden]`) into the streams of `read`, each with
    /// its inject weight: [`residual_write`] on the stock path, one compiled
    /// launch under the glue (for an 8-bit verify read, whose weights come
    /// doubled, [`crate::hc_q8::write_doubled`]).
    ///
    /// # Errors
    ///
    /// Fails when MLX rejects the shapes.
    pub fn write(&self, read: &Read, block: &Array) -> Result<Array> {
        if read.gate == Gate::Doubled {
            return if self.quarter_norm.is_none() {
                residual_write(&read.streams, block, &read.inject)
            } else {
                hc_q8::write_doubled(&read.streams, block, &read.inject)
            };
        }
        let shape = read.streams.shape();
        let out = hc_write(
            &self.split_streams(&read.streams)?,
            &block.expand_dims(-2)?,
            &read.inject.expand_dims(-1)?,
        )?;
        Ok(out.reshape(shape)?)
    }
}

/// `_hyper_residual_write`, the stock spelling:
/// `streams + (block[.., None, :] * inject[.., :, None]).reshape(streams.shape)`.
///
/// # Errors
///
/// Fails when MLX rejects the shapes.
pub fn residual_write(streams: &Array, block: &Array, inject: &Array) -> Result<Array> {
    let block_rank = i32::try_from(block.ndim()).unwrap_or(3);
    let inject_rank = i32::try_from(inject.ndim()).unwrap_or(3);
    let spread = block
        .expand_dims(block_rank - 1)?
        .multiply(inject.expand_dims(inject_rank)?)?;
    Ok(streams.add(spread.reshape(streams.shape())?)?)
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::ops::{matmul, mean_axis, rsqrt, sigmoid};
    use mtplx_mlx::mlx_rs::transforms::eval;
    use mtplx_mlx::mlx_rs::{Array, Dtype, Stream, with_stream};

    use mtplx_mlx::{RowStable, launches};

    use super::{GatedResidual, GroupedRmsNorm, Inject, Read, residual_write};
    use crate::fused::{FreeRows, Fused};
    use crate::glue::tests::{HIDDEN, dense, each_call, norm, same_bits};
    use crate::glue::{Fusion, Glue};
    use crate::hc_q8::{self, Route};
    use crate::qsa::tests::bf16_normal;
    use crate::stream_read::MAX_ROWS;
    use crate::{Error, Result};

    /// A `GatedResidual` of the Quality pack's shapes (four streams of 2048,
    /// a 256-wide down projection), random bf16 weights; the same weights
    /// for any `glue`.
    fn residual(with_inject: bool, glue: bool) -> Result<GatedResidual> {
        residual_with(with_inject, glue, false)
    }

    /// [`residual`], with S-Mode's 8-bit verify pack when `q8`.
    fn residual_with(with_inject: bool, glue: bool, q8: bool) -> Result<GatedResidual> {
        let norm = GroupedRmsNorm {
            weight: norm(4 * HIDDEN, 1)?,
            group: HIDDEN,
            eps: 1e-6,
        };
        let inject = if with_inject {
            Some(dense(4, 4 * HIDDEN, 3, 0.02)?)
        } else {
            None
        };
        GatedResidual::new(
            norm,
            dense(256, 4 * HIDDEN, 2, 0.02)?,
            inject,
            dense(4 * HIDDEN, 256, 4, 0.05)?,
            4,
            glue,
            q8,
        )
    }

    /// The fused expert launches get a read's write weights with the spelling it used: the glue's sigmoid is
    /// half of the stock path's `2 * sigmoid`.
    #[test]
    fn write_weights_are_the_stock_ones_however_the_read_spelled_them() -> Result<()> {
        let (stock, fused) = (residual(true, false)?, residual(true, true)?);
        let streams = bf16_normal(&[1, 3, 4 * HIDDEN], 41)?;
        let (want, got) = (stock.read(streams.clone())?, fused.read(streams)?);
        let (Inject::Whole(whole), Inject::Half(half)) =
            (want.write_weights(), got.write_weights())
        else {
            panic!("the stock read doubles and the glue's does not");
        };
        assert!(same_bits(&half.add(half)?, whole)?);
        Ok(())
    }

    /// The fused read (joined heads, the 1/4 and the mean folded into the
    /// norm weight) and the compiled write give the stock read's mixed input
    /// and the stock write's streams, bit for bit; so does the final mixer.
    #[test]
    fn fused_read_and_write_equal_the_stock_ones() -> Result<()> {
        let (stock, fused) = (residual(true, false)?, residual(true, true)?);
        let (stock_mixer, fused_mixer) = (residual(false, false)?, residual(false, true)?);
        assert!(fused.quarter_norm.is_some() && fused.heads.is_joined());
        assert!(stock.quarter_norm.is_none() && !stock.heads.is_joined());
        each_call(|batch, rows, seed| {
            let streams = bf16_normal(&[batch, rows, 4 * HIDDEN], seed)?;
            let block = bf16_normal(&[batch, rows, HIDDEN], seed + 500)?;
            let (want, got) = (stock.read(streams.clone())?, fused.read(streams.clone())?);
            assert!(same_bits(&got.mixed, &want.mixed)?, "read {batch}x{rows}");
            let (want, got) = (stock.write(&want, &block)?, fused.write(&got, &block)?);
            assert!(same_bits(&got, &want)?, "write {batch}x{rows}");
            let (want, got) = (
                stock_mixer.mix_only(&streams)?,
                fused_mixer.mix_only(&streams)?,
            );
            assert!(same_bits(&got, &want)?, "mixer {batch}x{rows}");
            Ok(())
        })
    }

    /// The three launches give the chain's read, final mix and pending write bit for bit wherever every row
    /// wants its one-row bits, and only there: three launches a read, the write among them.
    #[test]
    fn three_launches_equal_the_chain() -> Result<()> {
        let (layer, last) = (residual(true, true)?, residual(false, true)?);
        // The first read of a geometry also launches its proof.
        let warm = bf16_normal(&[1, 1, 4 * HIDDEN], 7)?;
        layer.read(warm.clone())?;
        last.mix_only(&warm)?;
        each_call(|batch, rows, seed| {
            let served = batch * rows <= MAX_ROWS && (batch * rows == 1 || RowStable::active());
            let label = format!("{batch}x{rows}, served {served}");
            let streams = bf16_normal(&[batch, rows, 4 * HIDDEN], seed)?;
            let block = bf16_normal(&[batch, rows, HIDDEN], seed + 500)?;
            let chain = || -> Result<(Read, Read, Array)> {
                let _chain = Fused::Reads.force(false);
                let first = layer.read(streams.clone())?;
                let next = layer.read(layer.write(&first, &block)?)?;
                Ok((first, next, last.mix_only(&streams)?))
            };
            let (first, next, mixed) = chain()?;
            let _ = launches::take();
            let got = layer.read(streams.clone())?;
            let after = layer.read_after(&layer, &got, &block)?;
            let got_mixed = last.mix_only(&streams)?;
            let count = launches::take().matching("stream_read");
            assert_eq!(count, if served { 9 } else { 0 }, "{label}");
            for (got, want) in [(&got, &first), (&after, &next)] {
                assert!(same_bits(&got.mixed, &want.mixed)?, "mixed {label}");
                assert!(same_bits(&got.streams, &want.streams)?, "streams {label}");
                assert!(same_bits(&whole(got)?, &whole(want)?)?, "inject {label}");
            }
            assert!(same_bits(&got_mixed, &mixed)?, "final mix {label}");
            Ok(())
        })
    }

    /// The wide launches of a free-row verify give the chain's read, final
    /// mix and pending write bit for bit at 2, 4 and 8 rows.
    #[test]
    fn wide_free_reads_equal_the_chain() -> Result<()> {
        let (layer, last) = (residual(true, true)?, residual(false, true)?);
        let _free = FreeRows::enter();
        for (rows, seed) in [(2, 71_u64), (4, 72), (8, 73)] {
            let streams = bf16_normal(&[1, rows, 4 * HIDDEN], seed)?;
            let block = bf16_normal(&[1, rows, HIDDEN], seed + 500)?;
            let chain = || -> Result<(Read, Read, Array)> {
                let _chain = Fused::Reads.force(false);
                let first = layer.read(streams.clone())?;
                let next = layer.read(layer.write(&first, &block)?)?;
                Ok((first, next, last.mix_only(&streams)?))
            };
            let (first, next, mixed) = chain()?;
            let got = layer.read(streams.clone())?;
            let after = layer.read_after(&layer, &got, &block)?;
            let got_mixed = last.mix_only(&streams)?;
            for (got, want) in [(&got, &first), (&after, &next)] {
                assert!(same_bits(&got.mixed, &want.mixed)?, "mixed {rows} rows");
                assert!(
                    same_bits(&got.streams, &want.streams)?,
                    "streams {rows} rows"
                );
                assert!(
                    same_bits(&whole(got)?, &whole(want)?)?,
                    "inject {rows} rows"
                );
            }
            assert!(same_bits(&got_mixed, &mixed)?, "mixer {rows} rows");
        }
        Ok(())
    }

    /// A read's write weights as `2 * sigmoid`, however it spelled them.
    fn whole(read: &Read) -> Result<Array> {
        Ok(match read.write_weights() {
            Inject::Whole(whole) => whole.clone(),
            Inject::Half(half) => half.add(half)?,
        })
    }

    /// A prompt chunk's reads in three launches each stay within a rounding of the chain's, with and without a write
    /// pending and for the final mixer; fewer rows keep the chain.
    #[test]
    fn wide_reads_stay_within_a_rounding_of_the_chain() -> Result<()> {
        let (layer, last) = (residual(true, true)?, residual(false, true)?);
        for rows in [31, 32, 100, 600, 2100] {
            let streams = bf16_normal(&[1, rows, 4 * HIDDEN], 40)?;
            let block = bf16_normal(&[1, rows, HIDDEN], 41)?;
            let run = |wide: bool| -> Result<(Vec<Array>, u32)> {
                let _arm = Fused::WideReads.force(wide);
                let _ = launches::take();
                let first = layer.read(streams.clone())?;
                let next = layer.read_after(&layer, &first, &block)?;
                let made = vec![
                    first.mixed.clone(),
                    whole(&first)?,
                    next.mixed.clone(),
                    whole(&next)?,
                    next.streams.clone(),
                    last.mix_only(&streams)?,
                ];
                Ok((made, launches::take().matching("wide_read")))
            };
            let ((want, none), (got, count)) = (run(false)?, run(true)?);
            let served = rows >= 32 && mtplx_mlx::tensor_units();
            assert_eq!(
                (none, count),
                (0, if served { 9 } else { 0 }),
                "{rows} rows"
            );
            for (place, (got, want)) in got.iter().zip(&want).enumerate() {
                let (got, want) = (
                    got.as_dtype(Dtype::Float32)?,
                    want.as_dtype(Dtype::Float32)?,
                );
                let error = got.subtract(&want)?.square()?.sum(None)?.item_cast::<f32>();
                let size = want.square()?.sum(None)?.item_cast::<f32>();
                let share = (error / size).sqrt();
                eprintln!("{rows} rows, output {place}: relative error {share:.2e}");
                assert!(share < 5e-4, "output {place} of {rows} rows: {share}");
            }
        }
        Ok(())
    }

    /// Without the glue, or in another element type, a module has no launches of its own.
    #[test]
    fn a_stock_layout_keeps_the_chain() -> Result<()> {
        assert!(residual(true, false)?.three.is_none());
        assert!(residual(true, true)?.three.is_some());
        assert!(residual(false, true)?.three.is_some());
        Ok(())
    }

    /// Whether two reads have the same bits in every output.
    fn same_read(a: &Read, b: &Read) -> Result<bool> {
        Ok(a.gate == b.gate
            && same_bits(&a.mixed, &b.mixed)?
            && same_bits(&a.inject, &b.inject)?
            && same_bits(&a.streams, &b.streams)?)
    }

    /// With the switch off a module has no pack, and its verify reads are
    /// its stock reads; a module with a pack reads and writes as one without
    /// outside a verify. Plain and fused, at every decode call shape.
    #[test]
    fn without_the_switch_verify_reads_are_the_stock_ones() -> Result<()> {
        for glue in [false, true] {
            let (plain, packed) = (residual(true, glue)?, residual_with(true, glue, true)?);
            let (final_plain, final_packed) =
                (residual(false, glue)?, residual_with(false, glue, true)?);
            assert!(!plain.has_verify_pack() && !final_plain.has_verify_pack());
            assert!(packed.has_verify_pack() && final_packed.has_verify_pack());
            each_call(|batch, rows, seed| {
                let label = format!("glue {glue}, {batch}x{rows}");
                let streams = bf16_normal(&[batch, rows, 4 * HIDDEN], seed)?;
                let block = bf16_normal(&[batch, rows, HIDDEN], seed + 500)?;
                let stock = plain.read(streams.clone())?;
                let verify = plain.verify_read(streams.clone())?;
                assert!(same_read(&verify, &stock)?, "read {label}");
                assert!(
                    same_read(&packed.read(streams.clone())?, &stock)?,
                    "{label}"
                );
                let written = plain.write(&stock, &block)?;
                assert!(same_bits(&packed.write(&stock, &block)?, &written)?);
                let after = plain.verify_read_after(&plain, &verify, &block)?;
                assert!(same_read(&after, &plain.read(written)?)?, "after {label}");
                let mixed = final_plain.mix_only(&streams)?;
                assert!(same_bits(&final_plain.verify_mix_only(&streams)?, &mixed)?);
                assert!(same_bits(&final_packed.mix_only(&streams)?, &mixed)?);
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The lane's write is the stock write: the streams a pending read writes
    /// and the write after an 8-bit read (compiled under the glue) both equal
    /// `_hyper_residual_write` of the lane's gates, bit for bit; and the
    /// folded read equals the 8-bit read of those streams, so folding the
    /// write in changes no bit.
    #[test]
    fn the_lane_writes_the_stock_write() -> Result<()> {
        for glue in [false, true] {
            let lane = residual_with(true, glue, true)?;
            for (batch, rows) in
                (2..=16_i32)
                    .map(|rows| (1_i32, rows))
                    .chain([(2, 2), (2, 4), (4, 4)])
            {
                let label = format!("glue {glue}, {batch}x{rows}");
                let seed = 900 + u64::from((batch * 100 + rows).unsigned_abs());
                let streams = bf16_normal(&[batch, rows, 4 * HIDDEN], seed)?;
                let block = bf16_normal(&[batch, rows, HIDDEN], seed + 1)?;
                let first = lane.verify_read(streams)?;
                let want = residual_write(&first.streams, &block, &first.inject)?;
                assert!(same_bits(&lane.write(&first, &block)?, &want)?, "{label}");
                let folded = lane.verify_read_after(&lane, &first, &block)?;
                assert!(same_bits(&folded.streams, &want)?, "pending write {label}");
                let unfolded = lane.verify_read(want)?;
                assert!(same_read(&folded, &unfolded)?, "folded read {label}");
            }
        }
        Ok(())
    }

    /// A verify read wider than the kernels serve (17 or 32 rows) is the
    /// stock read, and counts as a fallback. (The model sends the lane only
    /// verify forwards of 2 to 16 rows; the kernels also serve one.)
    #[test]
    fn reads_the_lane_does_not_serve_stay_stock() -> Result<()> {
        let (plain, lane) = (residual(true, true)?, residual_with(true, true, true)?);
        let (final_plain, final_lane) = (residual(false, true)?, residual_with(false, true, true)?);
        for rows in [17, 32] {
            let streams = bf16_normal(&[1, rows, 4 * HIDDEN], 40 + u64::from(rows.unsigned_abs()))?;
            let before = hc_q8::counts().fallbacks;
            let got = lane.verify_read(streams.clone())?;
            assert!(
                same_read(&got, &plain.read(streams.clone())?)?,
                "{rows} rows"
            );
            let mixed = final_lane.verify_mix_only(&streams)?;
            assert!(same_bits(&mixed, &final_plain.mix_only(&streams)?)?);
            assert!(hc_q8::counts().fallbacks >= before + 2);
        }
        Ok(())
    }

    /// The float32 read of `streams` (`[.., 4 * HIDDEN]`) through the
    /// weights of [`residual_with`], on the CPU (the M5 GPU's float32 matmul
    /// of two or more rows is reduced precision): the mixed input and, for a
    /// layer's read, the doubled inject gates.
    fn float32_read(streams: &Array, with_inject: bool) -> Result<(Array, Option<Array>)> {
        let f32 = |a: Array| -> Result<Array> { Ok(a.as_dtype(Dtype::Float32)?) };
        let gamma = f32(norm(4 * HIDDEN, 1)?)?;
        let down = f32(dense(256, 4 * HIDDEN, 2, 0.02)?.weight)?;
        let inject = f32(dense(4, 4 * HIDDEN, 3, 0.02)?.weight)?;
        let up = f32(dense(4 * HIDDEN, 256, 4, 0.05)?.weight)?;
        let x = f32(streams.clone())?;
        eval([&gamma, &down, &inject, &up, &x])?;
        with_stream(&Stream::cpu(), || -> Result<(Array, Option<Array>)> {
            let shape = x.shape().to_vec();
            let mut grouped = shape[..shape.len() - 1].to_vec();
            grouped.extend([4, HIDDEN]);
            let x = x.reshape(&grouped)?;
            let ms = mean_axis(&x.multiply(&x)?, -1, true)?;
            let normed = x
                .multiply(rsqrt(&ms.add(Array::from_f32(1e-6))?)?)?
                .reshape(&shape)?
                .multiply(&gamma)?;
            let quarter = Array::from_f32(0.25);
            let down = matmul(&normed, down.t())?.multiply(&quarter)?;
            let silu = down.multiply(sigmoid(&down)?)?;
            let mix = sigmoid(matmul(&silu, up.t())?)?.reshape(&grouped)?;
            let mixed = mean_axis(&mix.multiply(normed.reshape(&grouped)?)?, -2, false)?;
            let gates = if with_inject {
                let logits = matmul(&normed, inject.t())?.multiply(&quarter)?;
                Some(sigmoid(&logits)?.multiply(Array::from_f32(2.0))?)
            } else {
                None
            };
            eval(std::iter::once(&mixed).chain(gates.as_ref()))?;
            Ok((mixed, gates))
        })
    }

    /// `got` against the float32 `want`: the relative RMS error
    /// (`rms(got - want) / rms(want)`, Python's probe measure) and the
    /// largest absolute error.
    fn error(got: &Array, want: &Array) -> Result<(f64, f64)> {
        let got = got.as_dtype(Dtype::Float32)?;
        got.eval()?;
        want.eval()?;
        if got.shape() != want.shape() {
            return Err(Error::Config(format!(
                "{:?} against {:?}",
                got.shape(),
                want.shape()
            )));
        }
        let (mut diff, mut base, mut max) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (&g, &w) in got.as_slice::<f32>().iter().zip(want.as_slice::<f32>()) {
            let d = f64::from(g) - f64::from(w);
            diff += d * d;
            base += f64::from(w) * f64::from(w);
            max = max.max(d.abs());
        }
        Ok(((diff / base.max(1e-30)).sqrt(), max))
    }

    /// Python's probe bound on the lane's relative RMS error
    /// (`_Q8_PROBE_REL_RMS_BOUND`).
    const REL_RMS_BOUND: f64 = 0.025;

    /// The lane's read against the float32 read, beside the bf16 read's
    /// error, at every verify width: mixed input, inject gates and the final
    /// mixer. The lane stays within Python's probe bound. Run with
    /// `--nocapture` for the table.
    #[test]
    fn the_lane_read_is_close_to_the_float32_read() -> Result<()> {
        let glue = Glue::measured(Dtype::Bfloat16).has(Fusion::Hyper);
        let (stock, lane) = (residual(true, glue)?, residual_with(true, glue, true)?);
        let (stock_mixer, lane_mixer) = (residual(false, glue)?, residual_with(false, glue, true)?);
        let route = hc_q8::settings();
        println!(
            "rows route    | mixed rel-rms q8 / bf16   max-abs q8 / bf16 | inject rel-rms q8 / bf16   max-abs q8 / bf16 | mixer rel-rms q8 / bf16"
        );
        let mut worst = [0.0_f64; 3];
        for rows in hc_q8::MIN_VERIFY_ROWS..=hc_q8::MAX_ROWS {
            let streams = bf16_normal(&[1, rows, 4 * HIDDEN], 60 + u64::from(rows.unsigned_abs()))?;
            let (want_mixed, want_inject) = float32_read(&streams, true)?;
            let want_inject = want_inject.ok_or_else(|| Error::Config("no gates".into()))?;
            let (q8, bf16) = (
                lane.verify_read(streams.clone())?,
                stock.read(streams.clone())?,
            );
            // The glue's read returns the sigmoid alone; its write doubles it.
            let bf16_inject = if glue {
                bf16.inject.multiply(Array::from_f32(2.0))?
            } else {
                bf16.inject.clone()
            };
            let mixed_err = (
                error(&q8.mixed, &want_mixed)?,
                error(&bf16.mixed, &want_mixed)?,
            );
            let inject_err = (
                error(&q8.inject, &want_inject)?,
                error(&bf16_inject, &want_inject)?,
            );
            let final_err = (
                error(&lane_mixer.verify_mix_only(&streams)?, &want_mixed)?,
                error(&stock_mixer.mix_only(&streams)?, &want_mixed)?,
            );
            let name = match route.route(rows) {
                Route::Fused => "fused",
                Route::Portable => "portable",
                Route::NaxUp => "nax-up",
                Route::Nax => "nax",
            };
            println!(
                "{rows:>4} {name:<8} | {:.2e} / {:.2e}   {:.2e} / {:.2e} | {:.2e} / {:.2e}   {:.2e} / {:.2e} | {:.2e} / {:.2e}",
                mixed_err.0.0,
                mixed_err.1.0,
                mixed_err.0.1,
                mixed_err.1.1,
                inject_err.0.0,
                inject_err.1.0,
                inject_err.0.1,
                inject_err.1.1,
                final_err.0.0,
                final_err.1.0
            );
            for (slot, value) in
                worst
                    .iter_mut()
                    .zip([mixed_err.0.0, inject_err.0.0, final_err.0.0])
            {
                *slot = slot.max(value);
            }
        }
        println!(
            "worst lane rel-rms: mixed {:.2e}, inject {:.2e}, mixer {:.2e}",
            worst[0], worst[1], worst[2]
        );
        assert!(worst.iter().all(|&e| e <= REL_RMS_BOUND), "{worst:?}");
        Ok(())
    }

    /// The lane's read against the port's stock bf16 read (glue as measured
    /// on this Mac), and the in-layer fold (the expert read with the
    /// attention write pending) against the stock write then read: 81 calls
    /// per evaluation, as a verify forward's 40 layers and final mixer have
    /// reads, arms interleaved, medians of seven, microseconds a call. Run
    /// with `cargo test --release -p mtplx-qwen4 hc_q8_read_timing --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "timing harness, not a check"]
    fn hc_q8_read_timing() -> Result<()> {
        use std::time::Instant;

        type Arm<'a> = Box<dyn Fn() -> Result<Vec<Array>> + 'a>;
        const CALLS: usize = 81;
        const ROUNDS: usize = 7;
        let glue = Glue::measured(Dtype::Bfloat16).has(Fusion::Hyper);
        let (stock, lane) = (residual(true, glue)?, residual_with(true, glue, true)?);
        println!("glue {glue}, tensor units {}", mtplx_mlx::tensor_units());
        let time = |arms: &[(&str, Arm<'_>)], rows: i32, what: &str| -> Result<()> {
            // Warm up: every kernel built, the GPU out of idle.
            for _ in 0..2 {
                for (_, arm) in arms {
                    let mut outputs = Vec::with_capacity(CALLS * 3);
                    for _ in 0..CALLS {
                        outputs.extend(arm()?);
                    }
                    eval(&outputs)?;
                }
            }
            let mut times = vec![Vec::new(); arms.len()];
            for round in 0..ROUNDS {
                for step in 0..arms.len() {
                    let index = if round % 2 == 0 {
                        step
                    } else {
                        arms.len() - 1 - step
                    };
                    let began = Instant::now();
                    let mut outputs = Vec::with_capacity(CALLS * 3);
                    for _ in 0..CALLS {
                        outputs.extend(arms[index].1()?);
                    }
                    eval(&outputs)?;
                    let calls = f64::from(u32::try_from(CALLS).unwrap_or(1));
                    times[index].push(began.elapsed().as_secs_f64() * 1e6 / calls);
                }
            }
            for ((name, _), slot) in arms.iter().zip(&mut times) {
                slot.sort_by(f64::total_cmp);
                println!(
                    "{what} rows {rows:>2} {name:<14}: median {:>6.1} us (min {:>6.1})",
                    slot[ROUNDS / 2],
                    slot[0]
                );
            }
            Ok(())
        };
        for rows in [2, 4, 8, 16] {
            let streams = bf16_normal(&[1, rows, 4 * HIDDEN], 70)?;
            let block = bf16_normal(&[1, rows, HIDDEN], 71)?;
            eval([&streams, &block])?;
            let arms: Vec<(&str, Arm<'_>)> = vec![
                (
                    "bf16 read",
                    Box::new(|| {
                        let read = stock.read(streams.clone())?;
                        Ok(vec![read.mixed, read.inject])
                    }),
                ),
                (
                    "q8 read",
                    Box::new(|| {
                        let read = lane.verify_read(streams.clone())?;
                        Ok(vec![read.mixed, read.inject])
                    }),
                ),
            ];
            time(&arms, rows, "read")?;
            let (stock_prev, lane_prev) = (
                stock.read(streams.clone())?,
                lane.verify_read(streams.clone())?,
            );
            eval([
                &stock_prev.mixed,
                &stock_prev.inject,
                &lane_prev.mixed,
                &lane_prev.inject,
            ])?;
            let arms: Vec<(&str, Arm<'_>)> = vec![
                (
                    "bf16 write+read",
                    Box::new(|| {
                        let written = stock.write(&stock_prev, &block)?;
                        let read = stock.read(written)?;
                        Ok(vec![read.mixed, read.inject, read.streams])
                    }),
                ),
                (
                    "q8 pending",
                    Box::new(|| {
                        let read = lane.verify_read_after(&lane, &lane_prev, &block)?;
                        Ok(vec![read.mixed, read.inject, read.streams])
                    }),
                ),
            ];
            time(&arms, rows, "fold")?;
        }
        Ok(())
    }
}
