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

use mtplx_mlx::mlx_rs::ops::indexing::argmax_axis;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use serde::{Deserialize, Serialize};

use crate::policy::Overlay;
use crate::{Error, Result};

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

    /// Draw one id with `uniform` as the unit interval.
    ///
    /// `uniform` is the stream's next value in [0, 1). An inverse-CDF walk,
    /// the same atom assignment as `numpy.random.Generator.choice` with `p`.
    fn draw(&self, uniform: f64) -> i64 {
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
        }
    }

    /// Whether this sampler decodes greedily.
    #[must_use]
    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0
    }

    /// splitmix64.
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform draw in [0, 1).
    fn uniform(&mut self) -> f64 {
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
    // The nucleus keep-rule, on the whole row's mass rather than the
    // survivors' renormalised mass: a token is kept while the mass ahead of it
    // is under `top_p`, which keeps the first token of any row.
    let mut keep = held;
    if top_p > 0.0 && top_p < 1.0 {
        keep = 0;
        let mut before = 0.0;
        for &id in rank.iter().take(held) {
            if before >= top_p {
                break;
            }
            keep += 1;
            before += mass_at(&id) / total;
        }
    }
    let ranked_ids: Vec<u32> = rank[..keep].to_vec();
    let raw: Vec<f64> = ranked_ids.iter().map(mass_at).map(|m| m / total).collect();
    // A survivor of a masked row has no mass at all. Python's dense row keeps
    // it as a zero and every reader takes its support from `probs > 0`, so a
    // zero here is not a token the law offers — and a chain round would price
    // a residual against a `q` that can never be drawn from.
    let mut ids: Vec<u32> = Vec::with_capacity(keep);
    let mut mass_kept: Vec<f64> = Vec::with_capacity(keep);
    for (&id, &p) in ranked_ids.iter().zip(&raw) {
        if p > 0.0 {
            ids.push(id);
            mass_kept.push(p);
        }
    }
    if ids.is_empty() {
        return Err(Error::Request("no ranked token has mass".into()));
    }
    let kept: f64 = mass_kept.iter().sum();
    let renormalisable = kept.is_finite() && kept > 0.0;
    if !renormalisable {
        // The reference's fallback for a row with no mass: the argmax alone,
        // `np.argmax`'s lowest such id — which the rank's own order puts first.
        return Ok(Distribution {
            ids: vec![ranked_ids[0]],
            probs: vec![1.0],
        });
    }
    Ok(Distribution {
        ids,
        probs: mass_kept.iter().map(|&p| p / kept).collect(),
    })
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

/// `mx.argmax(logits, axis=-1)` of a `[1, 1, vocab]` row.
pub(crate) fn greedy(logits: &Array) -> Result<i64> {
    let chosen = argmax_axis(logits, -1, None)?;
    if chosen.size() != 1 {
        return Err(Error::Request(format!(
            "greedy over {} rows",
            chosen.size()
        )));
    }
    chosen.eval()?;
    let id = chosen
        .try_item_exact::<u32>()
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
}
