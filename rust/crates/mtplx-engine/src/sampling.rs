//! Token choice: greedy (`mx.argmax`, the parity path) or temperature
//! sampling with top-k and top-p on the host.
//!
//! The sampled path is not bit-compatible with the Python sampler (its random
//! stream differs); greedy decoding is.

use std::time::{SystemTime, UNIX_EPOCH};

use mtplx_mlx::mlx_rs::ops::indexing::argmax_axis;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use serde::{Deserialize, Serialize};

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
        if self.is_greedy() {
            return greedy(logits);
        }
        let vocab = logits.shape()[logits.ndim() - 1];
        let rows = logits.reshape(&[-1, vocab])?;
        let last = rows
            .take_axis(Array::from_int(rows.shape()[0] - 1), 0)?
            .as_dtype(Dtype::Float32)?;
        last.eval()?;
        let values: &[f32] = last.as_slice();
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
    use mtplx_mlx::mlx_rs::Array;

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
