//! Greedy speculative decoding with the pack's MTP head: `generate_mtpk` of
//! `mtplx/generation.py` at temperature 0 on its batched lane, with the
//! committed MTP history and capture-commit rollback.
//!
//! Each round drafts up to `depth` tokens with the head (each depth feeding
//! the head its own previous output), runs the trunk once over the round's
//! first token and the drafts, accepts the drafts while each equals the
//! argmax of the row before it, and keeps the trunk state of the accepted
//! rows only. The argmax of the last kept row (the correction, or the bonus
//! when every draft held) is the next round's first token. Every emitted token
//! is a trunk argmax, so the output is the greedy output, provided the
//! trunk's multi-row verify rows match its one-row decode rows.

use std::time::Instant;

use mtplx_mlx::RowStable;
use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::concatenate;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis};
use mtplx_mlx::mlx_rs::transforms::eval;
use serde::{Deserialize, Serialize};

use mtplx_qwen4::{Cache, MtpCache};

use crate::{
    Engine, Error, FinishReason, GenerateOptions, Generation, PREFILL_CHUNK_ROWS, Result,
    row_top_logits, top_logits,
};

/// What the speculation of one generation did (`GenerationStats` fields).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpecStats {
    /// Most drafts per round.
    pub depth: usize,
    /// Drafts made.
    pub drafted_tokens: u64,
    /// Drafts the trunk agreed with.
    pub accepted_drafts: u64,
    /// Trunk forwards over a round's first token and its drafts.
    pub verify_calls: u64,
    /// Drafts made at each depth.
    pub drafted_by_depth: Vec<u64>,
    /// Drafts accepted at each depth.
    pub accepted_by_depth: Vec<u64>,
    /// Seconds spent drafting, waiting for the drafts (`propose_ms` over all
    /// rounds).
    #[serde(default)]
    pub draft_seconds: f64,
    /// Seconds from the drafts to the verify's argmaxes on the host, with the
    /// previous round's lazy commit evaluated inside it.
    #[serde(default)]
    pub verify_seconds: f64,
    /// With a trace: each round's verify input (the round's first token, then
    /// its drafts), to line rounds up with another decoder's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verify_inputs: Vec<Vec<i64>>,
}

impl SpecStats {
    /// `accepted_drafts / drafted_tokens`, when anything was drafted.
    #[must_use]
    pub fn acceptance_rate(&self) -> Option<f64> {
        (self.drafted_tokens > 0).then(|| count(self.accepted_drafts) / count(self.drafted_tokens))
    }
}

/// A count as a float, saturating far past any real count.
fn count(n: u64) -> f64 {
    u32::try_from(n).map_or(f64::from(u32::MAX), f64::from)
}

/// Token ids as the `[1, n]` int32 array the model's embedding takes.
pub(crate) fn id_array(ids: &[i64]) -> Result<Array> {
    let ids: Vec<i32> = ids
        .iter()
        .map(|&id| i32::try_from(id).map_err(|_| Error::Request(format!("token id {id}"))))
        .collect::<Result<_>>()?;
    let len = i32::try_from(ids.len()).map_err(|_| Error::Request("too many ids".into()))?;
    Ok(Array::from_slice(&ids, &[1, len]))
}

/// Evaluated argmax ids of an int array.
pub(crate) fn host_ids(ids: &Array) -> Vec<i64> {
    ids.as_slice::<u32>()
        .iter()
        .map(|&id| i64::from(id))
        .collect()
}

pub(crate) fn rows_i32(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::Request(format!("{n} rows")))
}

impl Engine {
    /// Load the pack's MTP head, for [`Engine::generate_mtp`]; return the
    /// names of the head's tensors it does not read.
    ///
    /// # Errors
    ///
    /// Fails when the pack has no MTP head this port can serve.
    pub fn enable_mtp(&mut self) -> Result<Vec<String>> {
        Ok(self.model.attach_mtp(&self.pack)?)
    }

    /// Whether [`Engine::enable_mtp`] loaded the head.
    #[must_use]
    pub fn mtp_enabled(&self) -> bool {
        self.model.has_mtp()
    }

    /// Greedy generation from `prompt` with MTP drafts of up to `depth`
    /// tokens a round, calling `on_token` with each new id as
    /// [`Engine::generate`] does. The tokens are the greedy ones; the
    /// returned [`Generation`] carries the round statistics.
    ///
    /// # Errors
    ///
    /// Fails without the head, for an empty prompt, a prompt longer than the
    /// context, or when MLX fails.
    pub fn generate_mtp(
        &self,
        prompt: &[i64],
        options: &GenerateOptions<'_>,
        depth: usize,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<Generation> {
        self.generate_mtp_observed(prompt, options, depth, on_token, &mut |_, _| {})
    }

    /// [`Engine::generate_mtp`], handing `observe` what
    /// `Model::forward_observed` hands out, trunk forward after trunk forward
    /// (prefill and verify; the head's forwards are not observed).
    ///
    /// # Errors
    ///
    /// As [`Engine::generate_mtp`].
    pub fn generate_mtp_observed(
        &self,
        prompt: &[i64],
        options: &GenerateOptions<'_>,
        depth: usize,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Generation> {
        let GenerateOptions {
            max_tokens,
            stop_ids,
            trace,
        } = *options;
        if !self.model.has_mtp() {
            return Err(Error::Request("the MTP head is not loaded".into()));
        }
        let started = Instant::now();
        let limit = self.context_limit();
        if prompt.is_empty() || prompt.len() > limit {
            return Err(Error::Request(format!(
                "the prompt has {} tokens; this build serves 1 to {limit}",
                prompt.len()
            )));
        }
        let budget = max_tokens.min(limit + 1 - prompt.len());
        let mut stats = SpecStats {
            depth,
            drafted_by_depth: vec![0; depth],
            accepted_by_depth: vec![0; depth],
            ..SpecStats::default()
        };
        let mut round = RoundState {
            cache: self.model.new_cache(),
            mtp_cache: MtpCache::default(),
            hidden: Array::from_int(0),
        };
        let (mut primary, first_logits) = self.mtp_prefill(prompt, &mut round, observe)?;
        let mut tokens = vec![primary];
        let mut tops = Vec::new();
        if trace {
            tops.push(top_logits(&first_logits)?);
        }
        let first_token_at = Instant::now();
        let finish_reason = 'rounds: loop {
            if !on_token(primary) {
                break FinishReason::Cancelled;
            }
            if stop_ids.contains(&primary) {
                break FinishReason::Stop;
            }
            if tokens.len() >= budget {
                break FinishReason::Length;
            }
            // As many drafts as the budget can still emit and the context can
            // verify (a round writes `1 + k` rows).
            let cached = usize::try_from(round.cache.offset()).unwrap_or(limit);
            let room = limit.saturating_sub(cached).saturating_sub(1);
            let k = depth.min(budget - tokens.len()).min(room);
            let cycle_offset = round.mtp_cache.offset();
            let drafting = Instant::now();
            let drafts = self.draft(primary, k, &mut round)?;
            let verifying = Instant::now();
            let (targets, accepted, logits) =
                self.verify(primary, &drafts, stop_ids, &mut round, observe)?;
            stats.draft_seconds += verifying.duration_since(drafting).as_secs_f64();
            stats.verify_seconds += verifying.elapsed().as_secs_f64();
            if k > 0 {
                stats.record(k, accepted);
            }
            if trace {
                tops.extend(row_top_logits(&logits, accepted)?);
                stats.verify_inputs.push(
                    std::iter::once(primary)
                        .chain(drafts.iter().copied())
                        .collect(),
                );
            }
            self.commit_round(&drafts[..accepted], cycle_offset, k > 0, &mut round)?;
            for &draft in &drafts[..accepted] {
                tokens.push(draft);
                if !on_token(draft) {
                    break 'rounds FinishReason::Cancelled;
                }
                if stop_ids.contains(&draft) {
                    break 'rounds FinishReason::Stop;
                }
            }
            if tokens.len() >= budget {
                break FinishReason::Length;
            }
            primary = targets[accepted];
            tokens.push(primary);
        };
        tops.truncate(tokens.len());
        Ok(Generation {
            tokens,
            finish_reason,
            prefill_seconds: first_token_at.duration_since(started).as_secs_f64(),
            decode_seconds: first_token_at.elapsed().as_secs_f64(),
            trace: tops,
            speculation: Some(stats),
        })
    }

    /// Prefill the trunk (the body in chunks, then the last token alone, as
    /// the one-token path does) and the head's history rows `(hidden_t,
    /// prompt[t + 1])` of the body's positions; return the first token and
    /// the logits it came from.
    fn mtp_prefill(
        &self,
        prompt: &[i64],
        state: &mut RoundState,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(i64, Array)> {
        let (&last, body) = prompt
            .split_last()
            .ok_or_else(|| Error::Request("the prompt is empty".into()))?;
        let mut body_hidden = Vec::new();
        for chunk in body.chunks(PREFILL_CHUNK_ROWS) {
            let (_, hidden) = self.model.forward_hidden_observed(
                &[chunk.to_vec()],
                &mut state.cache,
                None,
                observe,
            )?;
            state.cache.async_eval_with([&hidden])?;
            body_hidden.push(hidden);
        }
        let (logits, hidden) = self.model.forward_hidden_observed(
            &[vec![last]],
            &mut state.cache,
            Some(1),
            observe,
        )?;
        let logits = logits.ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        if !body_hidden.is_empty() {
            let history = concatenate(&body_hidden.iter().collect::<Vec<_>>(), 1)?;
            self.model.mtp_forward(
                &history,
                &id_array(&prompt[1..])?,
                &mut state.mtp_cache,
                false,
            )?;
        }
        let first = argmax_axis(&logits, -1, None)?;
        state.cache.async_eval_with(
            [&first, &hidden]
                .into_iter()
                .chain(state.mtp_cache.arrays()),
        )?;
        first.eval()?;
        state.hidden = hidden;
        let first = host_ids(&first)
            .first()
            .copied()
            .ok_or_else(|| Error::Request("no first token".into()))?;
        Ok((first, logits))
    }

    /// Draft `k` tokens after `primary` with the head, each depth reading
    /// the head's own output of the depth before, and wait for them.
    fn draft(&self, primary: i64, k: usize, state: &mut RoundState) -> Result<Vec<i64>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let mut chain_hidden = state.hidden.clone();
        let mut chain_token = id_array(&[primary])?;
        let mut draft_arrays = Vec::with_capacity(k);
        for _ in 0..k {
            let (logits, next_hidden) =
                self.model
                    .mtp_forward(&chain_hidden, &chain_token, &mut state.mtp_cache, true)?;
            let logits =
                logits.ok_or_else(|| Error::Request("the head returned no logits".into()))?;
            let token = argmax_axis(&logits, -1, None)?;
            draft_arrays.push(token.clone());
            chain_token = token;
            chain_hidden = next_hidden;
        }
        eval(draft_arrays.iter().chain(state.mtp_cache.arrays()))?;
        Ok(draft_arrays.iter().flat_map(host_ids).collect())
    }

    /// Run the trunk once over `primary` and `drafts`, capturing what a
    /// commit needs; return the argmax of every row, how many drafts held
    /// (each equal to the argmax of the row before it, an accepted stop id
    /// ending the count) and the rows' logits. Leaves the verify rows' hidden
    /// in `state.hidden` until the round's commit picks the kept one.
    fn verify(
        &self,
        primary: i64,
        drafts: &[i64],
        stop_ids: &std::collections::BTreeSet<i64>,
        state: &mut RoundState,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(Vec<i64>, usize, Array)> {
        let mut ids = Vec::with_capacity(drafts.len() + 1);
        ids.push(primary);
        ids.extend_from_slice(drafts);
        let rows = rows_i32(ids.len())?;
        state.cache.set_capture(true);
        let (logits, hidden) = {
            let _row_stable = row_stable_verify();
            self.model
                .forward_hidden_observed(&[ids], &mut state.cache, Some(rows), observe)?
        };
        let logits = logits.ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        let targets = argmax_axis(&logits, -1, None)?;
        state.cache.async_eval_with([&targets, &hidden])?;
        targets.eval()?;
        state.hidden = hidden;
        let targets = host_ids(&targets);
        let accepted = accept(drafts, &targets, stop_ids);
        Ok((targets, accepted, logits))
    }

    /// Keep the trunk rows of the round's first token and its `accepted`
    /// drafts, and give the head its history: its authoritative row of the
    /// round (when it drafted) and the trunk hidden of each accepted draft's
    /// position. `state.hidden` becomes the last kept row's.
    fn commit_round(
        &self,
        accepted: &[i64],
        cycle_offset: i32,
        drafted: bool,
        state: &mut RoundState,
    ) -> Result<()> {
        let verified = state.hidden.shape()[1];
        let keep = rows_i32(accepted.len() + 1)?;
        self.model.commit(&mut state.cache, keep, verified)?;
        if drafted {
            state.mtp_cache.trim_to(cycle_offset + 1);
        }
        if !accepted.is_empty() {
            let rows = state.hidden.index((.., ..keep - 1));
            self.model
                .mtp_forward(&rows, &id_array(accepted)?, &mut state.mtp_cache, false)?;
        }
        state.hidden = state.hidden.index((.., keep - 1..keep));
        Ok(())
    }
}

/// The row-stable mode for a greedy verify forward, as Python's
/// `row_stable_verify(temperature <= 0)` scope enters it: on unless
/// `MTPLX_ROW_STABLE_GREEDY_VERIFY` is `0`, `false`, `no` or `off` (Python's
/// switch for diagnostics).
pub(crate) fn row_stable_verify() -> Option<RowStable> {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("MTPLX_ROW_STABLE_GREEDY_VERIFY").map_or(true, |raw| {
            let raw = raw.trim().to_lowercase();
            raw.is_empty() || !["0", "false", "no", "off"].contains(&raw.as_str())
        })
    });
    ENABLED.then(RowStable::enter)
}

/// How many of `drafts` hold: each must equal the trunk's argmax of the row
/// before it (`targets`), and an accepted stop id ends the count.
pub(crate) fn accept(
    drafts: &[i64],
    targets: &[i64],
    stop_ids: &std::collections::BTreeSet<i64>,
) -> usize {
    let mut accepted = 0;
    for (draft, target) in drafts.iter().zip(targets) {
        if draft != target {
            break;
        }
        accepted += 1;
        if stop_ids.contains(draft) {
            break;
        }
    }
    accepted
}

/// The trunk and head caches of a generation, and the trunk hidden the next
/// draft reads.
struct RoundState {
    cache: Cache,
    mtp_cache: MtpCache,
    hidden: Array,
}

impl SpecStats {
    /// Count a round that drafted `drafted` tokens and accepted `accepted`.
    pub(crate) fn record(&mut self, drafted: usize, accepted: usize) {
        self.verify_calls += 1;
        self.drafted_tokens += u64::try_from(drafted).unwrap_or(u64::MAX);
        self.accepted_drafts += u64::try_from(accepted).unwrap_or(u64::MAX);
        for slot in self.drafted_by_depth.iter_mut().take(drafted) {
            *slot += 1;
        }
        for slot in self.accepted_by_depth.iter_mut().take(accepted) {
            *slot += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpecStats;

    #[test]
    fn acceptance_rate_is_accepted_over_drafted() {
        let mut stats = SpecStats::default();
        assert_eq!(stats.acceptance_rate(), None);
        stats.drafted_tokens = 8;
        stats.accepted_drafts = 6;
        assert_eq!(stats.acceptance_rate(), Some(0.75));
    }
}
