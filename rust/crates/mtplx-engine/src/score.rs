//! Prompt scoring: the logprob of every prompt token given the ones before
//! it, and the top-K alternatives at each position, as Python's
//! `score_prompt_logprobs` (`mtplx/generation.py:13957-14185`) computes
//! them for `/v1/completions` with `echo` and `logprobs`.
//!
//! The prompt is scored in chunks of [`PROMPT_SCORING_CHUNK_ROWS`] rows from
//! a cold cache, and each chunk's logits are reduced on the device to
//! `[rows, K]` ids and logprobs before the next forward, so one chunk's
//! logits are resident at a time.

use std::time::Instant;

use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{argpartition_axis, broadcast_to, concatenate};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use serde::{Deserialize, Serialize};

use crate::Result;

/// Rows per scoring forward: Python's `PROMPT_SCORING_CHUNK_SIZE`, kept for
/// numeric parity (the same GEMM shapes) and the bounded logits buffer.
pub const PROMPT_SCORING_CHUNK_ROWS: usize = 256;

/// The top-K prefilter's block width: Python's `_TOP_K_PREFILTER_BLOCK`.
const TOP_K_BLOCK: i32 = 64;

/// One prompt position `i`: the distribution after `prompt[..=i]`, which
/// predicts `prompt[i + 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredRow {
    /// `f32(logit(prompt[i + 1])) - logsumexp(f32(row))`.
    pub logprob: f32,
    /// The top-K ids and logprobs, by descending logprob then ascending
    /// id; empty when K is 0.
    pub top: Vec<(i64, f32)>,
}

/// A scored prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptScores {
    /// `n - 1` rows: every prompt position but the last.
    pub rows: Vec<ScoredRow>,
    /// Rows per forward (`mtplx_stats.prefill_chunk_tokens`).
    pub chunk_rows: usize,
    /// Wall seconds of the forwards and reductions (`prompt_eval_time_s`).
    pub seconds: f64,
}

/// A prompt being scored from a cold cache, one chunk of
/// [`PROMPT_SCORING_CHUNK_ROWS`] rows per step, so other lanes run between
/// chunks and only one chunk's logits exist at a time.
pub(crate) struct Scorer {
    top_k: usize,
    next_row: usize,
    rows: Vec<ScoredRow>,
    seconds: f64,
}

impl Scorer {
    /// A scorer reporting the top `top_k` alternatives at each position.
    pub(crate) fn new(top_k: usize) -> Self {
        Self {
            top_k,
            next_row: 0,
            rows: Vec::new(),
            seconds: 0.0,
        }
    }

    /// Prompt positions run so far.
    pub(crate) fn rows_done(&self) -> usize {
        self.next_row
    }

    /// Run the next chunk of `prompt` through `forward`, which returns the
    /// logits of every row it is given (and leaves the cache evaluated or
    /// evaluating), score it and drop its logits. Returns whether the whole
    /// prompt is scored. A one-token prompt still runs its one forward, as
    /// Python does, and yields no row.
    ///
    /// # Errors
    ///
    /// Fails when `forward` or MLX fails.
    pub(crate) fn step(
        &mut self,
        prompt: &[i64],
        forward: impl FnOnce(&[i64]) -> Result<Array>,
    ) -> Result<bool> {
        let started = Instant::now();
        let n = prompt.len();
        let start = self.next_row;
        let end = (start + PROMPT_SCORING_CHUNK_ROWS).min(n);
        let logits = forward(&prompt[start..end])?;
        // Positions start..end predict prompt[start + 1..=end]; the
        // prompt's last position has no target inside the prompt.
        let target_end = end.min(n.saturating_sub(1));
        let targets = if target_end > start {
            &prompt[start + 1..=target_end]
        } else {
            &[]
        };
        let rows = score_chunk(&logits, targets, self.top_k)?;
        drop(logits);
        self.rows.extend(rows);
        self.next_row = end;
        self.seconds += started.elapsed().as_secs_f64();
        Ok(end >= n)
    }

    /// The scores of every position run.
    pub(crate) fn into_scores(self) -> PromptScores {
        PromptScores {
            rows: self.rows,
            chunk_rows: PROMPT_SCORING_CHUNK_ROWS,
            seconds: self.seconds,
        }
    }
}

/// `argpartition(-values, kth=k-1, axis=-1)[..., :k]`, Python's
/// `_argpartition_top_k`.
fn argpartition_top_k(values: &Array, k: i32) -> Result<Array> {
    let ids = argpartition_axis(values.negative()?, k - 1, -1)?;
    Ok(ids.index((.., ..k)))
}

/// Ids of the `k` largest values per row of `[rows, vocab]`, without a
/// full-vocabulary sort: Python's `_exact_top_k_ids`. Only the `k` blocks
/// of [`TOP_K_BLOCK`] with the highest maxima can hold the top `k`, so the
/// final selection runs over those blocks plus the vocabulary's ragged
/// tail. Which of several exactly tied values fills the last slot is
/// unspecified, as with a full-vocabulary `argpartition`.
fn exact_top_k_ids(row: &Array, k: i32) -> Result<Array> {
    let (rows, vocab) = (row.shape()[0], row.shape()[1]);
    let full_blocks = vocab / TOP_K_BLOCK;
    if k >= full_blocks {
        return argpartition_top_k(row, k);
    }
    let blocked =
        row.index((.., ..full_blocks * TOP_K_BLOCK))
            .reshape(&[rows, full_blocks, TOP_K_BLOCK])?;
    let block_ids = argpartition_top_k(&blocked.max_axis(-1, None)?, k)?.as_dtype(Dtype::Int32)?;
    let offsets = Array::arange::<_, i32>(None, TOP_K_BLOCK, None)?;
    let candidate_ids = block_ids
        .reshape(&[rows, k, 1])?
        .multiply(Array::from_int(TOP_K_BLOCK))?
        .add(&offsets)?
        .reshape(&[rows, k * TOP_K_BLOCK])?;
    let tail = vocab - full_blocks * TOP_K_BLOCK;
    let candidate_ids = if tail > 0 {
        let tail_ids = broadcast_to(
            Array::arange::<_, i32>(full_blocks * TOP_K_BLOCK, vocab, None)?,
            &[rows, tail],
        )?;
        concatenate(&[&candidate_ids, &tail_ids], -1)?
    } else {
        candidate_ids
    };
    let candidates = row.take_along_axis(&candidate_ids, -1)?;
    let chosen = argpartition_top_k(&candidates, k)?;
    Ok(candidate_ids.take_along_axis(&chosen, -1)?)
}

/// Scores one chunk: `logits` holds the rows `[1, rows, vocab]` (or
/// `[rows, vocab]`) of prompt positions `start..start + rows`, and
/// `targets` the next prompt token of each position that has one (all of
/// them but, in the last chunk, the prompt's last position). Returns one row
/// per target, with the top `top_k` alternatives (none for 0).
///
/// # Errors
///
/// Fails when MLX fails or there are more targets than rows.
pub fn score_chunk(logits: &Array, targets: &[i64], top_k: usize) -> Result<Vec<ScoredRow>> {
    let vocab = logits.shape()[logits.ndim() - 1];
    let row = logits.reshape(&[-1, vocab])?;
    let rows = row.shape()[0];
    let wanted = i32::try_from(targets.len()).unwrap_or(i32::MAX);
    if wanted > rows {
        return Err(crate::Error::Request(format!(
            "{wanted} scoring targets for {rows} rows"
        )));
    }
    if wanted == 0 {
        return Ok(Vec::new());
    }
    let lse = row.as_dtype(Dtype::Float32)?.logsumexp_axis(-1, true)?;
    // Rows past the targets (only the prompt's last position) get id 0 and
    // are dropped below.
    let mut padded: Vec<i32> = targets
        .iter()
        .map(|&id| i32::try_from(id).unwrap_or(0))
        .collect();
    padded.resize(usize::try_from(rows).unwrap_or(0), 0);
    let target_ids = Array::from_slice(&padded, &[rows, 1]);
    let target_lp = row
        .take_along_axis(&target_ids, -1)?
        .as_dtype(Dtype::Float32)?
        .subtract(&lse)?;
    let k = i32::try_from(top_k.min(usize::try_from(vocab).unwrap_or(0))).unwrap_or(0);
    let top = if k > 0 {
        let ids = exact_top_k_ids(&row, k)?;
        let values = row
            .take_along_axis(&ids, -1)?
            .as_dtype(Dtype::Float32)?
            .subtract(&lse)?;
        let ids = ids.as_dtype(Dtype::Int32)?;
        eval([&ids, &values, &target_lp])?;
        Some((ids, values))
    } else {
        eval([&target_lp])?;
        None
    };
    let target_lp: &[f32] = target_lp.as_slice();
    let width = usize::try_from(k).unwrap_or(0);
    let mut out = Vec::with_capacity(targets.len());
    for (r, &logprob) in target_lp.iter().take(targets.len()).enumerate() {
        let top = match &top {
            None => Vec::new(),
            Some((ids, values)) => {
                let ids: &[i32] = ids.as_slice();
                let values: &[f32] = values.as_slice();
                let mut entries: Vec<(i64, f32)> = ids[r * width..(r + 1) * width]
                    .iter()
                    .zip(&values[r * width..(r + 1) * width])
                    .map(|(&id, &value)| (i64::from(id), value))
                    .collect();
                // Python's `_sorted_top_k`: descending logprob, then
                // ascending id (equal values, -0.0 included, tie).
                entries.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.0.cmp(&b.0))
                });
                entries
            }
        };
        out.push(ScoredRow { logprob, top });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::{Array, Dtype, memory, random};

    use super::{PROMPT_SCORING_CHUNK_ROWS, Scorer, exact_top_k_ids, score_chunk};

    #[test]
    fn a_scorer_covers_every_position_one_chunk_at_a_time() {
        let vocab = 200;
        let prompt: Vec<i64> = (0..600).map(|i| (i * 7) % 200).collect();
        let mut scorer = Scorer::new(2);
        let mut chunks = Vec::new();
        loop {
            let done = scorer
                .step(&prompt, |chunk| {
                    chunks.push(chunk.len());
                    let rows = i32::try_from(chunk.len()).unwrap();
                    Ok(Array::from_slice(
                        &table(chunk.len(), vocab),
                        &[1, rows, i32::try_from(vocab).unwrap()],
                    ))
                })
                .unwrap();
            if done {
                break;
            }
        }
        assert_eq!(chunks, [256, 256, 88]);
        assert_eq!(scorer.rows_done(), 600);
        let result = scorer.into_scores();
        assert_eq!(result.rows.len(), 599);
        assert_eq!(result.chunk_rows, PROMPT_SCORING_CHUNK_ROWS);
        // Position 300 sits in the second chunk at row 44 and predicts
        // prompt[301].
        let host = log_softmax(&table(256, vocab)[44 * vocab..45 * vocab]);
        let target = usize::try_from(prompt[301]).unwrap();
        assert!((f64::from(result.rows[300].logprob) - host[target]).abs() < 1e-4);
        assert_eq!(result.rows[300].top.len(), 2);

        let mut single = Scorer::new(5);
        let mut ran = 0;
        assert!(
            single
                .step(&[3], |chunk| {
                    ran += chunk.len();
                    Ok(Array::from_slice(&table(1, vocab), &[1, 1, 200]))
                })
                .unwrap()
        );
        assert_eq!(ran, 1);
        assert!(single.into_scores().rows.is_empty());
    }

    /// 8,192 rows in 32 chunks: if a chunk's logits (or its f32 cast)
    /// outlived its step, the peak would grow by about 32 MB a chunk, past
    /// 1 GB; it stays within a few chunks' worth.
    #[test]
    fn scoring_holds_one_chunks_logits_at_a_time() {
        let vocab = 32_768;
        let prompt: Vec<i64> = (0..8_192).map(|i| (i * 31) % 32_768).collect();
        let chunk_f32 = PROMPT_SCORING_CHUNK_ROWS * vocab * 4;
        let mut scorer = Scorer::new(20);
        let mut steps = 0;
        memory::reset_peak_memory().unwrap();
        let before = memory::active_memory().unwrap();
        loop {
            steps += 1;
            let done = scorer
                .step(&prompt, |chunk| {
                    let rows = i32::try_from(chunk.len()).unwrap();
                    Ok(random::normal::<f32>(&[1, rows, 32_768], None, None, None)?
                        .as_dtype(Dtype::Bfloat16)?)
                })
                .unwrap();
            if done {
                break;
            }
        }
        let peak = memory::peak_memory().unwrap().saturating_sub(before);
        assert_eq!(steps, 32);
        let result = scorer.into_scores();
        assert_eq!(result.rows.len(), 8_191);
        assert!(result.rows.iter().all(|row| row.top.len() == 20));
        assert!(
            peak < 8 * chunk_f32,
            "peak grew by {peak} bytes; one chunk's f32 logits are {chunk_f32}"
        );
    }

    /// A deterministic `[rows, vocab]` table whose rows each hold distinct
    /// values (a permutation of `0..vocab`, scaled), so the top-K has no
    /// boundary ties. `vocab` must not be a multiple of 37.
    fn table(rows: usize, vocab: usize) -> Vec<f32> {
        (0..rows)
            .flat_map(|r| {
                (0..vocab).map(move |j| {
                    let rank = u16::try_from((j * 37 + r * 11) % vocab).unwrap();
                    f32::from(rank) * 0.1 - 10.0
                })
            })
            .collect()
    }

    /// The host's log-softmax of one row, in f64.
    fn log_softmax(row: &[f32]) -> Vec<f64> {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
        row.iter().map(|&v| f64::from(v - max) - sum.ln()).collect()
    }

    /// The top `k` of a row by descending value then ascending id.
    fn host_top(row: &[f32], k: usize) -> Vec<i64> {
        let mut ids: Vec<usize> = (0..row.len()).collect();
        ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        ids.into_iter()
            .take(k)
            .map(|i| i64::try_from(i).unwrap())
            .collect()
    }

    #[test]
    fn the_prefilter_finds_the_exact_top_k_with_and_without_a_tail() {
        for (vocab, k) in [(200usize, 2i32), (256, 3), (200, 5), (130, 1)] {
            let values = table(4, vocab);
            let row = Array::from_slice(&values, &[4, i32::try_from(vocab).unwrap()]);
            let ids = exact_top_k_ids(&row, k)
                .unwrap()
                .as_dtype(Dtype::Int32)
                .unwrap();
            ids.eval().unwrap();
            let ids: &[i32] = ids.as_slice();
            let k = usize::try_from(k).unwrap();
            for r in 0..4 {
                let mut got: Vec<i64> = ids[r * k..(r + 1) * k]
                    .iter()
                    .map(|&i| i64::from(i))
                    .collect();
                let want = host_top(&values[r * vocab..(r + 1) * vocab], k);
                got.sort_unstable();
                let mut sorted = want.clone();
                sorted.sort_unstable();
                assert_eq!(got, sorted, "vocab {vocab} k {k} row {r}");
            }
        }
    }

    #[test]
    fn rows_hold_target_logprobs_and_sorted_alternatives() {
        let (rows, vocab) = (5usize, 200usize);
        let values = table(rows, vocab);
        let logits = Array::from_slice(&values, &[1, 5, 200]);
        // Four targets: the last position has none and is dropped.
        let targets = [7i64, 199, 0, 64];
        let scored = score_chunk(&logits, &targets, 3).unwrap();
        assert_eq!(scored.len(), 4);
        for (r, row) in scored.iter().enumerate() {
            let host = log_softmax(&values[r * vocab..(r + 1) * vocab]);
            let target = usize::try_from(targets[r]).unwrap();
            assert!((f64::from(row.logprob) - host[target]).abs() < 1e-4);
            let want = host_top(&values[r * vocab..(r + 1) * vocab], 3);
            let got: Vec<i64> = row.top.iter().map(|e| e.0).collect();
            assert_eq!(got, want, "row {r}");
            for &(id, lp) in &row.top {
                let id = usize::try_from(id).unwrap();
                assert!((f64::from(lp) - host[id]).abs() < 1e-4);
            }
        }
        let bare = score_chunk(&logits, &targets, 0).unwrap();
        assert!(bare.iter().all(|row| row.top.is_empty()));
        assert_eq!(bare[2].logprob.to_bits(), scored[2].logprob.to_bits());
        assert!(score_chunk(&logits, &[1; 6], 1).is_err());
        assert!(score_chunk(&logits, &[], 1).unwrap().is_empty());
    }

    #[test]
    fn ties_sort_by_ascending_id() {
        let logits = Array::from_slice(&[1.0f32, 3.0, 3.0, 0.0, 3.0], &[1, 1, 5]);
        let scored = score_chunk(&logits, &[4], 3).unwrap();
        let ids: Vec<i64> = scored[0].top.iter().map(|e| e.0).collect();
        assert_eq!(ids, [1, 2, 4]);
    }

    #[test]
    fn bfloat16_logits_score_in_f32() {
        let values = table(2, 130);
        let logits = Array::from_slice(&values, &[1, 2, 130])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let rounded = logits.as_dtype(Dtype::Float32).unwrap();
        rounded.eval().unwrap();
        let rounded: &[f32] = rounded.as_slice();
        let scored = score_chunk(&logits, &[5], 2).unwrap();
        let host = log_softmax(&rounded[..130]);
        assert!((f64::from(scored[0].logprob) - host[5]).abs() < 1e-4);
    }
}
