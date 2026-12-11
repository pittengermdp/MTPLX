//! Greedy speculative decoding with the pack's `DFlash2` block drafter:
//! `generate_block_draft` of `mtplx/block_draft/serve_loop.py` at temperature
//! 0 on its non-fused round, verifying a fixed `width` of rows a round (8 on
//! M5-class Macs, 4 on others, as the Python server picks without adaptive
//! width).
//!
//! The drafter proposes `block_size - 1` tokens after the anchor (the token
//! emitted last, not yet in the trunk). The trunk runs once over the anchor and
//! the first `width - 1` drafts, the drafts are accepted while each equals the
//! argmax of the row before it, the trunk keeps the accepted rows only, and
//! the drafter observes the taps of those rows. The argmax of the last kept
//! row is the next anchor. Every emitted token is a trunk argmax, so the
//! output is the greedy output, provided the trunk's multi-row verify rows
//! match its one-row decode rows.

use std::time::Instant;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::concatenate;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis};

use mtplx_qwen4::{Cache, DraftRing};

use crate::mtp::{accept, host_ids, row_stable_verify, rows_i32};
use crate::{
    Engine, Error, FinishReason, GenerateOptions, Generation, PREFILL_CHUNK_ROWS, Result,
    SpecStats, row_top_logits, top_logits,
};

impl Engine {
    /// Load the pack's block drafter, for [`Engine::generate_block`].
    ///
    /// # Errors
    ///
    /// Fails when the pack has no drafter this port can serve.
    pub fn enable_block_drafter(&mut self) -> Result<()> {
        Ok(self.model.attach_block_drafter(&self.pack)?)
    }

    /// The loaded drafter's block size: the widest verify a round can run.
    #[must_use]
    pub fn block_size(&self) -> Option<usize> {
        self.model.block_size()
    }

    /// Greedy generation from `prompt` with block-drafter rounds that verify
    /// `width` rows (the anchor and `width - 1` drafts), calling `on_token`
    /// with each new id as [`Engine::generate`] does. The tokens are the
    /// greedy ones; the returned [`Generation`] carries the round statistics.
    ///
    /// # Errors
    ///
    /// Fails without the drafter, for a width outside `2..=block_size`, an
    /// empty prompt, a prompt longer than the context, or when MLX fails.
    pub fn generate_block(
        &self,
        prompt: &[i64],
        options: &GenerateOptions<'_>,
        width: usize,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<Generation> {
        let GenerateOptions {
            max_tokens,
            stop_ids,
            trace,
        } = *options;
        let block_size = self
            .model
            .block_size()
            .ok_or_else(|| Error::Request("the block drafter is not loaded".into()))?;
        if !(2..=block_size).contains(&width) {
            return Err(Error::Request(format!(
                "a verify width of {width}; the drafter serves 2 to {block_size}"
            )));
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
        let depth = width - 1;
        let mut stats = SpecStats {
            depth,
            drafted_by_depth: vec![0; depth],
            accepted_by_depth: vec![0; depth],
            ..SpecStats::default()
        };
        let mut cache = self.model.new_cache();
        let mut ring = self.model.new_draft_ring()?;
        let (mut anchor, first_logits) = self.block_prefill(prompt, &mut cache, &mut ring)?;
        let mut tokens = vec![anchor];
        let mut tops = Vec::new();
        if trace {
            tops.push(top_logits(&first_logits)?);
        }
        let first_token_at = Instant::now();
        let finish_reason = 'rounds: loop {
            if !on_token(anchor) {
                break FinishReason::Cancelled;
            }
            if stop_ids.contains(&anchor) {
                break FinishReason::Stop;
            }
            if tokens.len() >= budget {
                break FinishReason::Length;
            }
            // As many drafts as the budget can still emit and the context can
            // verify (a round writes `1 + k` rows).
            let cached = usize::try_from(cache.offset()).unwrap_or(limit);
            let room = limit.saturating_sub(cached).saturating_sub(1);
            let k = depth.min(budget - tokens.len()).min(room);
            let drafting = Instant::now();
            let mut drafts = if k > 0 {
                self.model.block_propose(&ring, anchor)?
            } else {
                Vec::new()
            };
            drafts.truncate(k);
            let verifying = Instant::now();
            let (targets, accepted, logits) =
                self.block_verify(anchor, &drafts, stop_ids, &mut cache, &mut ring)?;
            stats.draft_seconds += verifying.duration_since(drafting).as_secs_f64();
            stats.verify_seconds += verifying.elapsed().as_secs_f64();
            if k > 0 {
                stats.record(k, accepted);
            }
            if trace {
                tops.extend(row_top_logits(&logits, accepted)?);
                stats.verify_inputs.push(
                    std::iter::once(anchor)
                        .chain(drafts.iter().copied())
                        .collect(),
                );
            }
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
            anchor = targets[accepted];
            tokens.push(anchor);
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
    /// the one-token path does), give the drafter the taps of every prompt
    /// position, and return the first token and the logits it came from.
    fn block_prefill(
        &self,
        prompt: &[i64],
        cache: &mut Cache,
        ring: &mut DraftRing,
    ) -> Result<(i64, Array)> {
        let (&last, body) = prompt
            .split_last()
            .ok_or_else(|| Error::Request("the prompt is empty".into()))?;
        let mut taps = Vec::new();
        for chunk in body.chunks(PREFILL_CHUNK_ROWS) {
            let (_, chunk_taps) = self.model.forward_tapped(&[chunk.to_vec()], cache, None)?;
            cache.async_eval_with([&chunk_taps])?;
            taps.push(chunk_taps);
        }
        let (logits, last_taps) = self.model.forward_tapped(&[vec![last]], cache, Some(1))?;
        let logits = logits.ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        taps.push(last_taps);
        let taps = concatenate(&taps.iter().collect::<Vec<&Array>>(), 1)?;
        self.model.block_observe(ring, &taps, 0)?;
        let first = argmax_axis(&logits, -1, None)?;
        cache.async_eval_with([&first].into_iter().chain(ring.arrays()))?;
        first.eval()?;
        let first = host_ids(&first)
            .first()
            .copied()
            .ok_or_else(|| Error::Request("no first token".into()))?;
        Ok((first, logits))
    }

    /// Run the trunk once over `anchor` and `drafts`, keep the rows of the
    /// anchor and the accepted drafts, and give the drafter their taps; return
    /// the argmax of every verified row, how many drafts held and the rows'
    /// logits.
    fn block_verify(
        &self,
        anchor: i64,
        drafts: &[i64],
        stop_ids: &std::collections::BTreeSet<i64>,
        cache: &mut Cache,
        ring: &mut DraftRing,
    ) -> Result<(Vec<i64>, usize, Array)> {
        let position = cache.offset();
        let mut ids = Vec::with_capacity(drafts.len() + 1);
        ids.push(anchor);
        ids.extend_from_slice(drafts);
        let rows = rows_i32(ids.len())?;
        cache.set_capture(true);
        let (logits, taps) = {
            let _row_stable = row_stable_verify();
            self.model.forward_tapped(&[ids], cache, Some(rows))?
        };
        let logits = logits.ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        let targets = argmax_axis(&logits, -1, None)?;
        cache.async_eval_with([&targets, &taps])?;
        targets.eval()?;
        let targets = host_ids(&targets);
        let accepted = accept(drafts, &targets, stop_ids);
        let keep = rows_i32(accepted + 1)?;
        self.model.commit(cache, keep, rows)?;
        self.model
            .block_observe(ring, &taps.index((.., ..keep)), position)?;
        Ok((targets, accepted, logits))
    }
}
