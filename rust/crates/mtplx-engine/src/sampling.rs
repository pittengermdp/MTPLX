//! Token choice: greedy (`mx.argmax`, the parity path) or temperature
//! sampling with top-k and top-p on the host.
//!
//! The sampled path is not bit-compatible with the Python sampler (its random
//! stream differs); greedy decoding is.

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

/// Chooses each token of one generation.
pub struct Sampler {
    params: SamplingParams,
    state: u64,
    probs: Vec<(u32, f32)>,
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
            probs: Vec::new(),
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
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return Err(Error::Request("non-finite logits".into()));
        }
        let inv_temp = 1.0 / self.params.temperature;
        self.probs.clear();
        self.probs.extend(
            values
                .iter()
                .zip(0u32..)
                .map(|(&l, i)| (i, ((l - max) * inv_temp).exp())),
        );
        let by_prob_desc = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
        if self.params.top_k > 0 && self.params.top_k < self.probs.len() {
            self.probs
                .select_nth_unstable_by(self.params.top_k - 1, by_prob_desc);
            self.probs.truncate(self.params.top_k);
        }
        if self.params.top_p < 1.0 {
            self.probs.sort_unstable_by(by_prob_desc);
            let total: f64 = self.probs.iter().map(|p| f64::from(p.1)).sum();
            let top_p = f64::from(self.params.top_p);
            let mut mass = 0.0;
            let mut keep = self.probs.len();
            for (n, p) in self.probs.iter().enumerate() {
                mass += f64::from(p.1) / total;
                if mass >= top_p {
                    keep = n + 1;
                    break;
                }
            }
            self.probs.truncate(keep);
        }
        let total: f64 = self.probs.iter().map(|p| f64::from(p.1)).sum();
        let mut target = self.uniform() * total;
        for &(id, p) in &self.probs {
            let p = f64::from(p);
            if target < p {
                return Ok(i64::from(id));
            }
            target -= p;
        }
        Ok(self.probs.last().map_or(0, |p| i64::from(p.0)))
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
