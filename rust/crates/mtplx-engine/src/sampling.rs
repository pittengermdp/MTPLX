//! Token choice: greedy (`mx.argmax`, the parity path) or temperature
//! sampling on the host under Python's served law: softmax over the whole row,
//! the top-p nucleus measured on that mass, then top-k, renormalised over the
//! survivors (`mtplx.sampling.apply_top_p_top_k`).
//!
//! The sampled path is not bit-compatible with the Python sampler (its random
//! stream differs); greedy decoding is. The distribution it draws from is
//! matched exactly, and `rust/tools/parity/sampler-golden.json` is the
//! authority for it.

use std::time::{SystemTime, UNIX_EPOCH};

use mtplx_mlx::mlx_rs::ops::argpartition_axis;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis, take_along_axis};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::narrow;
use serde::{Deserialize, Serialize};

use crate::constrained::ConstraintRuntime;
use crate::policy::Overlay;
use crate::{Error, Result};
use mtplx_qwen4::DraftRow;
use mtplx_qwen4::ranked::{self, Law, Ranked};

/// The sampling settings of a request.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    /// 0 or less decodes greedily.
    pub temperature: f32,
    /// Nucleus mass, in (0, 1]; 1 keeps every token.
    pub top_p: f32,
    /// Keep the `top_k` best tokens; 0 keeps every token.
    pub top_k: usize,
    /// Seed of the random stream; `None` seeds from the clock.
    pub seed: Option<u64>,
}

impl SamplingParams {
    /// Greedy decoding.
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: None,
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::greedy()
    }
}

/// One logits row's processed sampling distribution: the ids that survive
/// temperature, top-p and top-k, in descending probability, with mass summing
/// to one. A chain-rejection round needs the probabilities themselves, not
/// only a draw, so the law lives here and the sampler draws from it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Distribution {
    ids: Vec<u32>,
    probs: Vec<f64>,
}

impl Distribution {
    /// The surviving ids, most likely first.
    #[must_use]
    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    /// Each surviving id's probability, `ids` in the same order.
    #[must_use]
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    /// `p(token)`, zero for an id the support does not hold — Python's
    /// `SparseDistribution.probability`.
    #[must_use]
    pub fn probability(&self, id: i64) -> f64 {
        let Ok(want) = u32::try_from(id) else {
            return 0.0;
        };
        self.ids
            .iter()
            .position(|&held| held == want)
            .map_or(0.0, |at| self.probs[at])
    }

    /// A distribution over `ids` with unnormalised `weights`, mass summing to
    /// one. An empty pair list is the caller's fault, not a silent uniform.
    #[must_use]
    pub fn from_rows(ids: &[u32], weights: &[f64]) -> Self {
        let total: f64 = weights.iter().sum();
        if total > 0.0 && total.is_finite() {
            return Self {
                ids: ids.to_vec(),
                probs: weights.iter().map(|&w| w / total).collect(),
            };
        }
        Self {
            ids: ids.first().copied().into_iter().collect(),
            probs: vec![1.0],
        }
    }

    /// A distribution whose mass already sums to one.
    #[must_use]
    fn from_normalized(ids: Vec<u32>, probs: Vec<f64>) -> Self {
        Self { ids, probs }
    }

    /// Draw one id with `uniform` as the unit interval.
    ///
    /// `uniform` is the stream's next value in [0, 1). An inverse-CDF walk,
    /// the same atom assignment as `numpy.random.Generator.choice` with `p`.
    pub(crate) fn draw(&self, uniform: f64) -> i64 {
        let mut cut = 0.0;
        for (&id, &p) in self.ids.iter().zip(&self.probs) {
            cut += p;
            if uniform < cut {
                return i64::from(id);
            }
        }
        i64::from(*self.ids.last().unwrap_or(&0))
    }
}

/// Chooses each token of one generation.
pub struct Sampler {
    params: SamplingParams,
    state: u64,
    /// Softmax mass of the row, kept between calls so a decode loop does not
    /// allocate two megabytes a token.
    mass: Vec<f64>,
    /// The id index `mass` is ranked through, kept for the same reason.
    rank: Vec<u32>,
    /// A `response_format` grammar, when the request is constrained. Every
    /// sampled row is masked by it before the greedy or sampled draw and the
    /// chosen token advances it.
    constraint: Option<ConstraintRuntime>,
}

impl Sampler {
    /// A sampler for `params`.
    #[must_use]
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0x9e37_79b9_7f4a_7c15, |d| {
                    d.as_secs() ^ u64::from(d.subsec_nanos()).rotate_left(32)
                })
        });
        Self {
            params,
            state: seed,
            mass: Vec::new(),
            rank: Vec::new(),
            constraint: None,
        }
    }

    /// A sampler for `params` bounded by `constraint`: each draw sees only
    /// the tokens the grammar allows and advances the grammar with the token
    /// it chose. A constrained request is a one-token (AR) lane; speculative
    /// rounds refuse a constrained sampler rather than verifying unmasked
    /// rows.
    #[must_use]
    pub(crate) fn with_constraint(mut self, constraint: ConstraintRuntime) -> Self {
        self.constraint = Some(constraint);
        self
    }

    /// Whether this sampler decodes greedily. A constrained sampler is not
    /// the plain argmax path: its mask must be applied before the draw, so
    /// callers must not use the fused unmasked pick.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0 && self.constraint.is_none()
    }

    /// Whether a `response_format` grammar bounds this sampler's draws.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_constrained(&self) -> bool {
        self.constraint.is_some()
    }

    /// splitmix64.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform draw in [0, 1). A speculative round draws its acceptance coins
    /// and its residual tokens from the same stream as its tokens.
    pub(crate) fn uniform(&mut self) -> f64 {
        let high = u32::try_from(self.next_u64() >> 32).unwrap_or(0);
        f64::from(high) / 4_294_967_296.0
    }

    /// Choose the next token from logits `[.., vocab]` (the last row).
    ///
    /// # Errors
    ///
    /// Fails when MLX fails or the logits are not finite.
    pub fn sample(&mut self, logits: &Array) -> Result<i64> {
        self.sample_with(logits, None)
    }

    /// Choose the next token from logits `[.., vocab]` (the last row), with
    /// `overlay` subtracted from the raw row first. Without one it runs
    /// exactly the path [`Sampler::sample`] always ran. With one, greedy reads
    /// the row to the host as f32, subtracts and takes the first maximum (the
    /// lowest id on a tie, as `argmax` does); sampled subtracts before the
    /// temperature step.
    ///
    /// # Errors
    ///
    /// Fails when MLX fails, the logits are not finite, or the overlay names
    /// an id outside the vocabulary.
    pub fn sample_with(&mut self, logits: &Array, overlay: Option<&Overlay>) -> Result<i64> {
        if self.constraint.is_some() {
            return self.sample_constrained(logits, overlay);
        }
        if self.is_greedy() {
            return match overlay {
                None => greedy(logits),
                Some(overlay) => greedy_overlaid(logits, overlay),
            };
        }
        let vocab = logits.shape()[logits.ndim() - 1];
        let rows = logits.reshape(&[-1, vocab])?;
        let last = rows
            .take_axis(Array::from_int(rows.shape()[0] - 1), 0)?
            .as_dtype(Dtype::Float32)?;
        last.eval()?;
        let raw: &[f32] = last.as_slice();
        let overlaid;
        let values: &[f32] = match overlay {
            None => raw,
            Some(overlay) => {
                overlaid = overlaid_row(raw, overlay)?;
                &overlaid
            }
        };
        let dist = self.distribution(values)?;
        Ok(dist.draw(self.uniform()))
    }

    /// A constrained draw: read the row to the host, apply the steering
    /// overlay and the grammar mask (illegal tokens become `-inf`, which
    /// survives every downstream shaping step), draw greedily or from the
    /// processed distribution, then advance the grammar with the token the
    /// draw chose. The mask hits before temperature/top-p/top-k, as Python's
    /// `GrammarConstraint.mask_logits_row` does.
    fn sample_constrained(&mut self, logits: &Array, overlay: Option<&Overlay>) -> Result<i64> {
        let vocab = logits.shape()[logits.ndim() - 1];
        let rows = logits.reshape(&[-1, vocab])?;
        let last = rows
            .take_axis(Array::from_int(rows.shape()[0] - 1), 0)?
            .as_dtype(Dtype::Float32)?;
        last.eval()?;
        let raw: &[f32] = last.as_slice();
        let overlaid;
        let values: &[f32] = match overlay {
            None => raw,
            Some(overlay) => {
                overlaid = overlaid_row(raw, overlay)?;
                &overlaid
            }
        };
        let masked = self
            .constraint
            .as_mut()
            .ok_or_else(|| Error::Request("no constrained grammar on this sampler".into()))?
            .mask(values)?;
        let token = if self.params.temperature <= 0.0 {
            if !masked.iter().any(|value| value.is_finite()) {
                return Err(Error::Request("non-finite logits".into()));
            }
            first_max(&masked)?
        } else {
            let dist = self.distribution(&masked)?;
            dist.draw(self.uniform())
        };
        self.constraint
            .as_mut()
            .ok_or_else(|| Error::Request("no constrained grammar on this sampler".into()))?
            .advance(token)?;
        Ok(token)
    }

    /// The processed distribution of a raw logits row: `mtplx.sampling`'s
    /// `softmax` followed by `apply_top_p_top_k`, which is the law the served
    /// sampler draws under and the one a speculative round's target `p` is.
    ///
    /// Order matters and is not interchangeable: the nucleus is measured on the
    /// whole row's mass, so a top-k cut changes which token crosses `top_p`.
    /// Python removed the alternative (nucleus on the `k` survivors' own
    /// renormalised mass) on 2026-09-08 after auditing 4-5% total variation a
    /// token at this family's 1.0/0.95/20 settings; the port had that one.
    ///
    /// # Errors
    ///
    /// Fails when the row has no finite maximum.
    pub fn distribution(&mut self, values: &[f32]) -> Result<Distribution> {
        processed(
            &mut self.mass,
            &mut self.rank,
            values,
            f64::from(self.params.temperature),
            f64::from(self.params.top_p),
            self.params.top_k,
        )
    }

    /// The processed distribution of the last row of `logits`, read to the host
    /// with `overlay` subtracted first. The overlaid position of a sampled lane
    /// is one row, so it does not need the device cut [`Sampler::row_distributions`]
    /// exists for, and it must see the same steering the one-token path applies.
    ///
    /// # Errors
    ///
    /// As [`Sampler::sample_with`].
    pub fn distribution_of_row(
        &mut self,
        logits: &Array,
        overlay: Option<&Overlay>,
    ) -> Result<Distribution> {
        if self.constraint.is_some() {
            return Err(Error::Request(
                "constrained decoding does not support speculative distribution reads".into(),
            ));
        }
        let vocab = logits.shape()[logits.ndim() - 1];
        let rows = logits.reshape(&[-1, vocab])?;
        let last = rows
            .take_axis(Array::from_int(rows.shape()[0] - 1), 0)?
            .as_dtype(Dtype::Float32)?;
        last.eval()?;
        let raw: &[f32] = last.as_slice();
        match overlay {
            None => self.distribution(raw),
            Some(overlay) => {
                let overlaid = overlaid_row(raw, overlay)?;
                self.distribution(&overlaid)
            }
        }
    }

    /// Whether a verify's rows can be read sparsely: only with a top-k.
    pub(crate) fn has_top_k(&self) -> bool {
        self.params.top_k > 0
    }

    /// The law a draft is drawn by: the request's nucleus and top-k at `temperature`.
    pub(crate) fn draft_law(&self, temperature: f64) -> Law {
        Law {
            temperature: narrow(temperature).max(f32::MIN_POSITIVE),
            top_p: self.params.top_p,
            top_k: i32::try_from(self.params.top_k)
                .unwrap_or(ranked::MAX_RANKS)
                .clamp(1, ranked::MAX_RANKS),
        }
    }

    /// The processed distribution of every row of a `[1, rows, vocab]` verify,
    /// for a chain round's target `p`.
    ///
    /// The top-k cut and the full-row log-normaliser are taken on the device, as
    /// `block_draft/chain.py::target_rows` takes them: a vocabulary row is
    /// 248,320 float32, and reading one per verified position costs more than
    /// the round saves. Only `rows * (k + 1)` values cross, and the mass is
    /// `exp(logit - logsumexp)` of the whole row — the same law
    /// [`Sampler::distribution`] computes from a host row.
    ///
    /// # Errors
    ///
    /// Fails when the request sets no top-k, which the sparse form needs as the
    /// reference does, or when MLX fails.
    pub fn row_distributions(&mut self, logits: &Array, rows: usize) -> Result<Vec<Distribution>> {
        self.row_reads(logits, rows)?.distributions()
    }

    /// What [`Sampler::row_distributions`] reads of `logits`, not evaluated.
    ///
    /// # Errors
    ///
    /// As [`Sampler::row_distributions`].
    pub(crate) fn row_reads(&self, logits: &Array, rows: usize) -> Result<RowReads> {
        if self.constraint.is_some() {
            return Err(Error::Request(
                "constrained decoding does not support speculative verify rows".into(),
            ));
        }
        let top_k = self.params.top_k;
        if top_k == 0 {
            return Err(Error::Request(
                "a speculative round needs the request's top-k".into(),
            ));
        }
        // The field is already `f32`, so the device scalar is that value and the
        // host walk widens it, rather than rounding a widened value back down.
        let temperature = self.params.temperature.max(f32::MIN_POSITIVE);
        let vocab = logits.shape()[logits.ndim() - 1];
        let rows = i32::try_from(rows).map_err(|_| Error::Request("verify rows".into()))?;
        let k = i32::try_from(top_k).map_err(|_| Error::Request("top-k".into()))?;
        let top_p = self.params.top_p;
        let flat = logits.reshape(&[rows, vocab])?;
        if ranked::serves(vocab, k) {
            let law = Law {
                temperature,
                top_p,
                top_k: k,
            };
            // The launch's own draws are not read: a verify's rows are drawn from after the chain's coins.
            let unread = vec![0.0; usize::try_from(rows).unwrap_or(0)];
            let read = ranked::rank(&flat, None, law, &unread)?;
            return Ok(RowReads::of(&read, top_p));
        }
        let scaled = flat
            .as_dtype(Dtype::Float32)?
            .divide(Array::from_f32(temperature))?;
        // The whole row's mass, so the nucleus is measured against it rather
        // than against the survivors' own.
        let log_total = scaled.logsumexp_axis(-1, false)?;
        let ids = argpartition_axis(scaled.negative()?, k - 1, -1)?.index((.., ..k));
        let log_w = take_along_axis(&scaled, &ids, -1)?;
        let ids = ids.as_dtype(Dtype::Uint32)?;
        // `as_slice` reads the buffer in order, so a sliced or gathered array
        // has to be laid out first; `index((.., ..k))` over an argpartition is
        // not contiguous, and mlx-rs panics the calling thread rather than
        // returning from it.
        let ids = ids.contiguous()?;
        let log_w = log_w.contiguous()?;
        let log_total = log_total.contiguous()?;
        Ok(RowReads {
            ids,
            log_w,
            log_total,
            top_p,
        })
    }
}

/// The best entries of each row and the log of its whole mass: what the served law needs of it.
pub(crate) struct RowReads {
    /// `[rows, held]`, uint32.
    ids: Array,
    /// Each entry's logit over the temperature, float32.
    log_w: Array,
    /// `[rows]`, float32.
    log_total: Array,
    top_p: f32,
}

impl RowReads {
    pub(crate) fn of(read: &Ranked, top_p: f32) -> Self {
        Self {
            ids: read.ids.clone(),
            log_w: read.scaled.clone(),
            log_total: read.totals.clone(),
            top_p,
        }
    }

    /// Every array, for the evaluation of the forward that gave the rows.
    pub(crate) fn arrays(&self) -> [&Array; 3] {
        [&self.ids, &self.log_w, &self.log_total]
    }

    /// Each row's processed distribution, waiting for the arrays.
    pub(crate) fn distributions(&self) -> Result<Vec<Distribution>> {
        eval(self.arrays())?;
        let held = usize::try_from(self.ids.shape()[1]).unwrap_or(0).max(1);
        let ids = self.ids.as_slice::<u32>().chunks_exact(held);
        let weights = self.log_w.as_slice::<f32>().chunks_exact(held);
        let totals = self.log_total.as_slice::<f32>();
        let top_p = f64::from(self.top_p);
        let mut out = Vec::with_capacity(totals.len());
        for ((row_ids, row_log_w), &log_total) in ids.zip(weights).zip(totals) {
            let log_total = f64::from(log_total);
            let mut pairs: Vec<(u32, f64)> = row_ids
                .iter()
                .copied()
                .zip(row_log_w.iter().map(|&w| (f64::from(w) - log_total).exp()))
                .collect();
            // The host law's total order: descending mass, exact ties to the
            // lower vocabulary id.
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let row_ids: Vec<u32> = pairs.iter().map(|(id, _)| *id).collect();
            let row_mass: Vec<f64> = pairs.iter().map(|(_, m)| *m).collect();
            out.push(nucleus(&row_ids, &row_mass, top_p));
        }
        Ok(out)
    }
}

/// Python's `softmax` followed by `apply_top_p_top_k` on a host row: the
/// served sampling law. `mass` and `rank` are scratch a decode loop reuses.
fn processed(
    mass: &mut Vec<f64>,
    rank: &mut Vec<u32>,
    values: &[f32],
    temperature: f64,
    top_p: f64,
    top_k: usize,
) -> Result<Distribution> {
    let width = values.len();
    if width == 0 {
        return Err(Error::Request("an empty logits row".into()));
    }
    // `softmax` divides by the temperature before it shifts by the maximum;
    // the other grouping rounds differently.
    mass.clear();
    mass.extend(values.iter().map(|&l| f64::from(l) / temperature));
    let max = mass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return Err(Error::Request("non-finite logits".into()));
    }
    for m in mass.iter_mut() {
        *m = (*m - max).exp();
    }
    let total: f64 = mass.iter().sum();
    let usable = total.is_finite() && total > 0.0;
    if !usable {
        return Err(Error::Request("non-finite logits".into()));
    }
    // Descending mass, exact ties by ascending id. That total order is what
    // `deterministic_top_k_order` produces, so the first `k` under it are the
    // `k` survivors Python picks, including which id wins at the cutoff.
    let mass_at = |id: &u32| mass[usize::try_from(*id).unwrap_or(0)];
    let by_mass_desc = |a: &u32, b: &u32| mass_at(b).total_cmp(&mass_at(a)).then_with(|| a.cmp(b));
    // A top-k at or past the row's width bounds nothing, as
    // `bounded_top_k = top_k if top_k and 0 < top_k < width else 0` reads it.
    let bounded = top_k > 0 && top_k < width;
    rank.clear();
    rank.extend((0..width).map(|i| u32::try_from(i).unwrap_or(u32::MAX)));
    let held = if bounded {
        rank.select_nth_unstable_by(top_k - 1, by_mass_desc);
        rank[..top_k].sort_unstable_by(by_mass_desc);
        top_k
    } else {
        rank.sort_unstable_by(by_mass_desc);
        width
    };
    let ranked_ids: Vec<u32> = rank[..held].to_vec();
    let raw: Vec<f64> = ranked_ids.iter().map(mass_at).map(|m| m / total).collect();
    Ok(nucleus(&ranked_ids, &raw, top_p))
}

/// The nucleus keep-rule and the renormalisation, shared by the host row's law
/// and a verify's device-cut rows.
///
/// `ids` and `mass` are the candidate's already-ranked `(id, probability)` pairs
/// in descending probability with ties to the lower id, and `mass` is measured
/// on the whole row rather than the candidate set's own — which is the whole
/// content of the law, since a renormalised candidate set moves the cut earlier.
/// A token is kept while the mass ahead of it is under `top_p`, so the first
/// token of any row is always kept.
fn nucleus(ids: &[u32], mass: &[f64], top_p: f64) -> Distribution {
    let held = ids.len();
    let mut keep = held;
    if top_p > 0.0 && top_p < 1.0 {
        keep = 0;
        let mut before = 0.0;
        for &p in mass.iter().take(held) {
            if before >= top_p {
                break;
            }
            keep += 1;
            before += p;
        }
    }
    // A survivor of a masked row has no mass at all. Python's dense row keeps
    // it as a zero and every reader takes its support from `probs > 0`, so a
    // zero here is not a token the law offers — and a chain round would price
    // a residual against a `q` that can never be drawn from.
    let mut ids_kept: Vec<u32> = Vec::with_capacity(keep);
    let mut mass_kept: Vec<f64> = Vec::with_capacity(keep);
    for (&id, &p) in ids.iter().take(keep).zip(mass.iter().take(keep)) {
        if p > 0.0 {
            ids_kept.push(id);
            mass_kept.push(p);
        }
    }
    let total: f64 = mass_kept.iter().sum();
    let renormalisable = total.is_finite() && total > 0.0;
    if !renormalisable {
        // The reference's fallback for a row with no mass: the argmax alone,
        // `np.argmax`'s lowest such id — which the rank's own order puts first.
        return Distribution {
            ids: ids.first().copied().into_iter().collect(),
            probs: vec![1.0],
        };
    }
    Distribution::from_normalized(ids_kept, mass_kept.iter().map(|&p| p / total).collect())
}

/// A sparse distribution over token ids — enough to price an acceptance ratio
/// and build a residual. Both sides of a speculative round are one: the
/// target's processed `p` ([`Distribution`]) and the drafter's `q` row
/// ([`mtplx_qwen4::DraftRow`]).
pub trait Support {
    /// The ids the support holds.
    fn support_ids(&self) -> &[u32];
    /// Each id's probability, `support_ids` in the same order.
    fn support_probs(&self) -> &[f64];
    /// `probability(token)`, zero for an id the support does not hold.
    fn probability(&self, id: i64) -> f64;
}

impl Support for Distribution {
    fn support_ids(&self) -> &[u32] {
        self.ids()
    }

    fn support_probs(&self) -> &[f64] {
        self.probs()
    }

    fn probability(&self, id: i64) -> f64 {
        Distribution::probability(self, id)
    }
}

impl Support for DraftRow {
    fn support_ids(&self) -> &[u32] {
        self.ids()
    }

    fn support_probs(&self) -> &[f64] {
        self.probs()
    }

    fn probability(&self, id: i64) -> f64 {
        DraftRow::probability(self, id)
    }
}

/// `mtplx.sampling.acceptance_probability`: the chance a drafted token is
/// kept, `min(1, p/q)`.
///
/// The `q <= 0` arm is not zero: the reference returns 1.0 when the target
/// offers the token anyway, because a draft the proposal never priced cannot be
/// held against the target for having been drawn.
#[must_use]
pub fn acceptance_probability(p: &dyn Support, q: &dyn Support, token: i64) -> f64 {
    let p = p.probability(token);
    let q = q.probability(token);
    if q <= 0.0 {
        return if p > 0.0 { 1.0 } else { 0.0 };
    }
    (p / q).min(1.0)
}

/// `mtplx.sampling.residual_distribution` for two sparse rows: the target's
/// mass the draft did not already claim, `max(p - q, 0)` renormalised.
///
/// A row whose residual has no mass falls back to `p` itself, as the reference
/// does — the rejection token then comes from the target alone, which is still
/// a legal draw.
#[must_use]
pub fn residual_distribution(p: &dyn Support, q: &dyn Support) -> Distribution {
    let mut ids = Vec::with_capacity(p.support_ids().len());
    let mut mass = Vec::with_capacity(p.support_ids().len());
    for (&id, &pv) in p.support_ids().iter().zip(p.support_probs()) {
        let leftover = pv - q.probability(i64::from(id));
        if leftover > 0.0 && leftover.is_finite() {
            ids.push(id);
            mass.push(leftover);
        }
    }
    let total: f64 = mass.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        return Distribution::from_rows(p.support_ids(), p.support_probs());
    }
    Distribution::from_normalized(ids, mass.iter().map(|&m| m / total).collect())
}

/// What one chain round committed, mirroring `ChainOutcome`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainOutcome {
    /// Drafts the target accepted, from the left.
    pub accepted: usize,
    /// The replacement for the first rejected draft, or the token after the
    /// last accepted one: the next anchor.
    pub next_token: i64,
    /// `min(1, p/q)` of every drafted token along the drafted chain.
    pub accept_probabilities: Vec<f64>,
}

/// `mtplx/block_draft/chain.py::accept_chain`: check a drafted chain against
/// the target's rows, one more row than there are drafts.
///
/// Accepting with probability `min(1, p/q)` and replacing the first rejection
/// with a draw from `max(p - q, 0)` leaves the committed token with exactly the
/// target's distribution, which is why the round can be gated distributionally
/// instead of token for token.
///
/// # Panics
///
/// Panics when `p_rows` does not hold one more row than `tokens`, the same
/// caller error Python raises.
pub fn accept_chain(
    tokens: &[i64],
    q_rows: &[DraftRow],
    p_rows: &[Distribution],
    uniform: &mut dyn FnMut() -> f64,
) -> ChainOutcome {
    assert_eq!(
        p_rows.len(),
        tokens.len() + 1,
        "{} drafts need {} target rows",
        tokens.len(),
        p_rows.len()
    );
    let accepts: Vec<f64> = tokens
        .iter()
        .zip(q_rows)
        .zip(p_rows)
        .map(|((&token, q), p)| acceptance_probability(p, q, token))
        .collect();
    for row in 0..tokens.len() {
        if uniform() >= accepts[row] {
            let replacement = residual_distribution(&p_rows[row], &q_rows[row]);
            return ChainOutcome {
                accepted: row,
                next_token: replacement.draw(uniform()),
                accept_probabilities: accepts,
            };
        }
    }
    ChainOutcome {
        accepted: tokens.len(),
        next_token: p_rows[tokens.len()].draw(uniform()),
        accept_probabilities: accepts,
    }
}

/// A host copy of `row` with `overlay` subtracted.
fn overlaid_row(row: &[f32], overlay: &Overlay) -> Result<Vec<f32>> {
    let mut row = row.to_vec();
    overlay.apply(&mut row).map_err(Error::Request)?;
    Ok(row)
}

/// The first maximum of the last row of `logits` after `overlay`, in f32.
pub(crate) fn greedy_overlaid(logits: &Array, overlay: &Overlay) -> Result<i64> {
    let vocab = logits.shape()[logits.ndim() - 1];
    let rows = logits.reshape(&[-1, vocab])?;
    let last = rows
        .take_axis(Array::from_int(rows.shape()[0] - 1), 0)?
        .as_dtype(Dtype::Float32)?;
    last.eval()?;
    let row = overlaid_row(last.as_slice(), overlay)?;
    first_max(&row)
}

/// The id of the first largest value, as `argmax` picks it.
fn first_max(row: &[f32]) -> Result<i64> {
    let Some(&first) = row.first() else {
        return Err(Error::Request("an empty logits row".into()));
    };
    let mut best = (0, first);
    for (id, &value) in row.iter().enumerate().skip(1) {
        if value > best.1 {
            best = (id, value);
        }
    }
    i64::try_from(best.0).map_err(|e| Error::Request(format!("token id: {e}")))
}

/// The id of an argmax that has already been evaluated.
///
/// The same checks [`greedy`] makes, on an array whose wait already happened inside the forward's
/// evaluation: reading a scalar costs microseconds, where evaluating a fresh node costs a round trip.
pub(crate) fn pick_id(chosen: &Array) -> Result<i64> {
    if chosen.size() != 1 {
        return Err(Error::Request(format!(
            "greedy over {} rows",
            chosen.size()
        )));
    }
    let id = chosen
        .try_item_exact::<u32>()
        .map_err(|e| Error::Request(format!("argmax: {e}")))?;
    Ok(i64::from(id))
}

/// `mx.argmax(logits, axis=-1)` of a `[1, 1, vocab]` row.
pub(crate) fn greedy(logits: &Array) -> Result<i64> {
    // Three spans, because the round already waited once for the logits and a second wait here would
    // otherwise look like "the sampler is slow" rather than what it may be: another launch and sync.
    let chosen = crate::phases::phase("engine.argmax_build", || argmax_axis(logits, -1, None))?;
    if chosen.size() != 1 {
        return Err(Error::Request(format!(
            "greedy over {} rows",
            chosen.size()
        )));
    }
    crate::phases::phase("engine.argmax_eval", || chosen.eval())?;
    let id =
        crate::phases::phase_infallible("engine.argmax_read", || chosen.try_item_exact::<u32>())
            .map_err(|e| Error::Request(format!("argmax: {e}")))?;
    Ok(i64::from(id))
}

#[cfg(test)]
mod tests {
    use super::{Sampler, SamplingParams};
    use crate::policy::Overlay;
    use mtplx_mlx::mlx_rs::{Array, Dtype};

    fn greedy() -> Sampler {
        Sampler::new(SamplingParams::greedy())
    }

    #[test]
    fn greedy_with_no_overlay_is_argmax() {
        let logits = Array::from_slice(&[0.5f32, 3.0, 3.0, -1.0], &[1, 1, 4]);
        assert_eq!(greedy().sample_with(&logits, None).ok(), Some(1));
        assert_eq!(greedy().sample(&logits).ok(), Some(1));
    }

    #[test]
    fn an_overlay_forces_and_bans_greedy_picks() {
        let logits = Array::from_slice(&[0.5f32, 3.0, 2.0, -1.0], &[1, 1, 4]);
        let force = Overlay(vec![(3, -1e4)]);
        assert_eq!(greedy().sample_with(&logits, Some(&force)).ok(), Some(3));
        let ban = Overlay(vec![(1, 1e4)]);
        assert_eq!(greedy().sample_with(&logits, Some(&ban)).ok(), Some(2));
        // A tie after the overlay goes to the lower id, as argmax does.
        let tie = Overlay(vec![(2, -1.0)]);
        assert_eq!(greedy().sample_with(&logits, Some(&tie)).ok(), Some(1));
        let outside = Overlay(vec![(4, 1.0)]);
        assert!(greedy().sample_with(&logits, Some(&outside)).is_err());
        // An infinite boost forces too, as argmax would take it.
        let infinite = Overlay(vec![(0, f32::NEG_INFINITY)]);
        assert_eq!(greedy().sample_with(&logits, Some(&infinite)).ok(), Some(0));
    }

    #[test]
    fn an_overlay_reads_the_last_row_in_bfloat16_too() {
        let logits = Array::from_slice(&[9.0f32, 0.0, 1.0, 5.0, 2.0, 0.0], &[1, 2, 3])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        // The last row is [5, 2, 0]; banning 0 of it leaves 1.
        let ban = Overlay(vec![(0, 1e4)]);
        assert_eq!(greedy().sample_with(&logits, Some(&ban)).ok(), Some(1));
    }

    #[test]
    fn a_sampled_overlay_applies_before_temperature_and_top_k() {
        let logits = Array::from_slice(&[10.0f32, 9.0, 0.0, -5.0], &[1, 1, 4]);
        let params = SamplingParams {
            temperature: 0.7,
            top_p: 1.0,
            top_k: 1,
            seed: Some(11),
        };
        let force = Overlay(vec![(3, -1e4)]);
        let ban = Overlay(vec![(0, 1e4)]);
        let mut sampler = Sampler::new(params);
        for _ in 0..8 {
            assert_eq!(sampler.sample_with(&logits, Some(&force)).ok(), Some(3));
            assert_eq!(sampler.sample_with(&logits, Some(&ban)).ok(), Some(1));
        }
        // With top-p and no top-k a forced token holds all the mass.
        let mut nucleus = Sampler::new(SamplingParams {
            top_k: 0,
            top_p: 0.9,
            ..params
        });
        for _ in 0..8 {
            assert_eq!(nucleus.sample_with(&logits, Some(&force)).ok(), Some(3));
        }
    }

    #[test]
    fn top_k_one_is_greedy_and_seed_repeats() {
        let logits = Array::from_slice(&[0.1f32, 2.0, 1.5, -3.0], &[1, 1, 4]);
        let params = SamplingParams {
            temperature: 0.8,
            top_p: 1.0,
            top_k: 1,
            seed: Some(7),
        };
        let mut sampler = Sampler::new(params);
        for _ in 0..8 {
            assert_eq!(sampler.sample(&logits).ok(), Some(1));
        }
        let draw = |seed| {
            let mut s = Sampler::new(SamplingParams {
                top_k: 0,
                seed: Some(seed),
                ..params
            });
            (0..16)
                .filter_map(|_| s.sample(&logits).ok())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(3), draw(3));
        assert!(draw(3).iter().all(|&t| (0..4).contains(&t)));
    }

    #[test]
    fn top_p_keeps_the_nucleus() {
        let logits = Array::from_slice(&[10.0f32, 0.0, 0.0, 0.0], &[4]);
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            top_k: 0,
            seed: Some(1),
        });
        for _ in 0..8 {
            assert_eq!(sampler.sample(&logits).ok(), Some(0));
        }
    }

    /// The device-to-host read of a chain round's target rows, exercised for
    /// real rather than asserted from configuration.
    ///
    /// `row_distributions` slices an `argpartition` result, and that slice is
    /// not contiguous: reading it without laying it out first panics inside
    /// mlx-rs and takes the engine thread with it, which on a server looks
    /// exactly like a slow arm. The pure law above cannot see that at all, so
    /// this goes through MLX and checks what a round needs — one distribution
    /// per row, each holding its mass on ids the row actually offers.
    #[test]
    fn a_verify_read_gives_every_row_a_distribution_it_can_draw() {
        // Four rows over a small vocabulary, each peaked on a different id.
        let rows = 4usize;
        let vocab = 7usize;
        let mut values = vec![0.0f32; rows * vocab];
        for row in 0..rows {
            values[row * vocab + row] = 6.0;
            values[row * vocab + (row + 1) % vocab] = 2.0;
        }
        let logits = Array::from_slice(&values, &[1, rows_i32(rows), vocab_i32(vocab)]);
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 3,
            seed: Some(5),
        });
        let got = sampler
            .row_distributions(&logits, rows)
            .expect("a verify's target rows");
        assert_eq!(got.len(), rows);
        for (row, dist) in got.iter().enumerate() {
            let mass: f64 = dist.probs().iter().sum();
            assert!((mass - 1.0).abs() < 1e-9, "row {row} mass {mass}");
            let offered: Vec<i64> = dist.ids().iter().map(|&id| i64::from(id)).collect();
            let peaked = i64::try_from(row).unwrap_or(-1);
            assert!(
                offered.contains(&peaked),
                "row {row} should hold its peaked id {peaked}, offers {offered:?}"
            );
            for id in dist.ids() {
                assert!(
                    dist.probability(i64::from(*id)) > 0.0,
                    "a zero in the support"
                );
            }
            // A draw from each row lands inside that row's support.
            for &coin in &[0.0, 0.5, 0.9] {
                assert!(
                    offered.contains(&dist.draw(coin)),
                    "row {row} drew outside its support at coin {coin}"
                );
            }
        }
        // And the top-k the sparse form needs is the one thing it cannot do
        // without, so a request that omits it is refused rather than guessed at.
        let mut unbounded = Sampler::new(SamplingParams {
            top_k: 0,
            ..sampler.params
        });
        assert!(unbounded.row_distributions(&logits, rows).is_err());
    }

    fn rows_i32(n: usize) -> i32 {
        i32::try_from(n).unwrap_or(1)
    }

    fn vocab_i32(n: usize) -> i32 {
        i32::try_from(n).unwrap_or(1)
    }

    /// Tokens for the constrained sampler tests: `{`, `}`, `"a"`, `:`, `1`
    /// and a special stop token.
    fn constraint_tokens() -> Vec<(&'static [u8], bool)> {
        vec![
            (b"{".as_slice(), false),
            (b"}".as_slice(), false),
            (b"\"a\"".as_slice(), false),
            (b":".as_slice(), false),
            (b"1".as_slice(), false),
            (b"<end>".as_slice(), true),
        ]
    }

    fn constrained_sampler(greedy: bool) -> Sampler {
        let spec = mtplx_api::constrained::parse_response_format(Some(
            &serde_json::json!({"type": "json_object"}),
        ))
        .expect("parses")
        .expect("a constraint");
        let runtime =
            crate::constrained::ConstraintRuntime::for_test(&spec, &constraint_tokens(), &[5]);
        Sampler::new(SamplingParams {
            temperature: if greedy { 0.0 } else { 1.0 },
            top_p: 1.0,
            top_k: 0,
            seed: Some(17),
        })
        .with_constraint(runtime)
    }

    #[test]
    fn constrained_greedy_ignores_illegal_logits_and_walks_the_grammar() {
        let mut sampler = constrained_sampler(true);
        assert!(!sampler.is_greedy());
        assert!(sampler.is_constrained());
        // Each row's biggest logit belongs to an illegal token; only the
        // grammar-legal token may be chosen.
        let rows: [[f32; 6]; 6] = [
            [0.1, 9.0, 8.0, 7.0, 6.0, 5.0], // only `{`
            [0.0, 1.0, 8.0, 9.0, 6.0, 5.0], // `}` or `"a"`
            [9.0, 9.0, 9.0, 1.0, 9.0, 9.0], // only `:`
            [0.0, 9.0, 0.0, 9.0, 5.0, 9.0], // `{`, `"a"` or `1`; `1` wins
            // `}` closes the value; `1` is still legal because it extends
            // the number, so the mask must allow both and greedy takes `}`.
            [9.0, 2.0, 9.0, 9.0, 0.5, 9.0],
            [9.0, 9.0, 9.0, 9.0, 9.0, 1.0], // only the stop token
        ];
        let expected = [0i64, 2, 3, 4, 1, 5];
        for (row, want) in rows.iter().zip(expected) {
            let logits = Array::from_slice(row, &[1, 1, 6]);
            assert_eq!(
                sampler.sample(&logits).ok(),
                Some(want),
                "row {row:?} should choose token {want}"
            );
        }
        // After the stop token the grammar is finished and refuses another
        // draw rather than emitting free text.
        let logits = Array::from_slice(&[0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0], &[1, 1, 6]);
        assert!(sampler.sample(&logits).is_err());
    }

    #[test]
    fn constrained_sampled_draws_only_legal_tokens() {
        for seed in 0..16u64 {
            let spec = mtplx_api::constrained::parse_response_format(Some(
                &serde_json::json!({"type": "json_object"}),
            ))
            .expect("parses")
            .expect("a constraint");
            let runtime =
                crate::constrained::ConstraintRuntime::for_test(&spec, &constraint_tokens(), &[5]);
            let mut sampler = Sampler::new(SamplingParams {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                seed: Some(seed),
            })
            .with_constraint(runtime);
            // Illegal tokens hold nearly all the mass; only `{` is legal.
            let start = Array::from_slice(&[0.1f32, 20.0, 19.0, 18.0, 17.0, 16.0], &[1, 1, 6]);
            assert_eq!(sampler.sample(&start).ok(), Some(0), "seed {seed} start");
            // After `{`, `}` and `"a"` are both legal and neither is `:`.
            let after = Array::from_slice(&[0.0f32, 1.0, 8.0, 30.0, 6.0, 5.0], &[1, 1, 6]);
            let picked = sampler.sample(&after).ok().expect("a legal token");
            assert!(picked == 1 || picked == 2, "seed {seed} picked {picked}");
        }
    }

    #[test]
    fn constrained_sampler_refuses_speculative_reads_and_counts() {
        let mut sampler = constrained_sampler(false);
        let row = Array::from_slice(&[0.0f32; 12], &[1, 2, 6]);
        assert!(sampler.distribution_of_row(&row, None).is_err());
        assert!(sampler.row_distributions(&row, 2).is_err());
        assert!(sampler.row_reads(&row, 2).is_err());
    }
}
