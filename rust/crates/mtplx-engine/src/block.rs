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

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::concatenate;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis};

use mtplx_qwen4::{Cache, DraftRing};

use crate::mtp::{VerifyRows, accept, host_ids, rows_i32};
use crate::{Engine, Error, GenerateOptions, Generation, LaneMode, Result};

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

    /// The loaded block drafter's live parameter bytes, weights only.
    #[must_use]
    pub fn block_drafter_resident_bytes(&self) -> Option<u64> {
        self.model.block_drafter_resident_bytes()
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
        let mut lane = self.start_lane(
            prompt,
            options.max_tokens,
            options.stop_ids.clone(),
            options.trace,
            LaneMode::Block {
                width,
                sampler: None,
                draft_temperature: 1.0,
            },
        )?;
        self.run_lane(&mut lane, on_token, &mut |_, _| {})?;
        Ok(lane.into_generation())
    }

    /// One chunk of the prompt but its last token through the trunk, keeping
    /// its taps for the drafter.
    pub(crate) fn block_prefill_chunk(
        &self,
        chunk: Vec<i64>,
        cache: &mut Cache,
        taps: &mut Vec<Array>,
        keep_logits: bool,
    ) -> Result<Option<Array>> {
        let (logits, chunk_taps) =
            self.model
                .forward_tapped(&[chunk], cache, keep_logits.then_some(1))?;
        cache.async_eval_with([&chunk_taps])?;
        taps.push(chunk_taps);
        Ok(logits)
    }

    /// After the prompt but its last token is in the trunk (in chunks, as the
    /// one-token path prefills it): run `last` alone, give the drafter the
    /// taps of every prompt position, and return the first token and its
    /// logits.
    pub(crate) fn block_prefill_finish(
        &self,
        last: i64,
        cache: &mut Cache,
        ring: &mut DraftRing,
        mut taps: Vec<Array>,
    ) -> Result<(i64, Array)> {
        let _v3 = mtplx_qwen4::HcV3Suspend::enter();
        // Python's block prefill is one multi-row forward; this one-row finish
        // stands in for the last row of that forward, not for an S = 1 decode.
        let _no_fused_gdn = mtplx_qwen4::GdnStepFusedSuspend::enter();
        let (logits, last_taps) = self.model.forward_tapped(&[vec![last]], cache, Some(1))?;
        let logits = logits.ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        taps.push(last_taps);
        let taps = concatenate(&taps.iter().collect::<Vec<&Array>>(), 1)?;
        // The ring ends where the prefill started: 0, or a restore's position.
        let start = ring.end();
        self.model.block_observe(ring, &taps, start)?;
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
    pub(crate) fn block_verify(
        &self,
        anchor: i64,
        drafts: &[i64],
        stop_ids: &std::collections::BTreeSet<i64>,
        cache: &mut Cache,
        ring: &mut DraftRing,
    ) -> Result<(Vec<i64>, usize, Array)> {
        let (logits, taps, rows, position) =
            self.block_forward(anchor, drafts, VerifyRows::OneRow, cache)?;
        let targets = argmax_axis(&logits, -1, None)?;
        cache.async_eval_with([&targets, &taps])?;
        targets.eval()?;
        let targets = host_ids(&targets);
        let accepted = accept(drafts, &targets, stop_ids);
        self.block_commit(accepted, rows, &taps, position, cache, ring)?;
        Ok((targets, accepted, logits))
    }

    /// Run the trunk once over `anchor` and `drafts` and hand back what a
    /// commit needs, keeping nothing; `verify` says how its rows are computed. A greedy round decides its accepted
    /// count from the rows' argmaxes; a chain round decides it from the target
    /// and draft distributions, so the forward has to come apart from the
    /// decision.
    pub(crate) fn block_forward(
        &self,
        anchor: i64,
        drafts: &[i64],
        verify: VerifyRows,
        cache: &mut Cache,
    ) -> Result<(Array, Array, i32, i32)> {
        let position = cache.offset();
        let mut ids = Vec::with_capacity(drafts.len() + 1);
        ids.push(anchor);
        ids.extend_from_slice(drafts);
        let rows = rows_i32(ids.len())?;
        cache.set_capture(true);
        let (logits, taps) = {
            let _rows = verify.enter();
            self.model.forward_tapped(&[ids], cache, Some(rows))?
        };
        let logits = logits.ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        Ok((logits, taps, rows, position))
    }

    /// Keep the anchor's row and `accepted` drafts, and give the drafter their
    /// taps. As [`Engine::block_verify`] has always done it.
    pub(crate) fn block_commit(
        &self,
        accepted: usize,
        rows: i32,
        taps: &Array,
        position: i32,
        cache: &mut Cache,
        ring: &mut DraftRing,
    ) -> Result<()> {
        let keep = rows_i32(accepted + 1)?;
        self.model.commit(cache, keep, rows)?;
        self.model
            .block_observe(ring, &taps.index((.., ..keep)), position)?;
        Ok(())
    }
}

/// Whether a block lane prefills its whole prompt, including its last token,
/// as production's block-drafter `prefill` does. A port-only switch until the
/// block lane's prompt split is aligned everywhere.
pub(crate) fn prefill_all() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        crate::switch_set("MTPLX_RS_BLOCK_PREFILL_ALL").unwrap_or(false)
    });
    *ENABLED
}
