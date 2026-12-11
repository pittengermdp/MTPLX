//! A generation as steps the scheduler can interleave with other requests'.
//!
//! Every path of [`Engine`] (one token at a time, MTP drafts, block drafts)
//! runs as a [`Lane`]. A step is one prefill chunk of the prompt but its last
//! token, then (once) the last prompt token with the first emitted token, then
//! one decode step: one token, or one speculative round. A lane runs the
//! forwards its path runs as one loop, in the same order and on its own cache,
//! so its tokens do not depend on what other lanes run between its steps.

use std::collections::BTreeSet;
use std::time::Instant;

use mtplx_mlx::RowStable;
use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::transforms::async_eval;
use mtplx_qwen4::{Cache, DraftRing, MtpCache};

use crate::mtp::RoundState;
use crate::{
    Engine, Error, FinishReason, Generation, PREFILL_CHUNK_ROWS, Result, Sampler, SpecStats,
    TopLogits, row_top_logits, top_logits,
};

/// How a decode round runs the forwards of its one-token lanes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeBatching {
    /// Each lane runs its own forward, one lane after another (phase 3a
    /// stage 1).
    Interleave,
    /// One forward over every lane that goes on, built under [`RowStable`]:
    /// every projection one row at a time, so that each lane's logits equal
    /// its own forward's, bit for bit.
    #[default]
    RowStable,
    /// One forward over every lane that goes on, with MLX's multi-row
    /// kernels: each weight is read once for all lanes, but a row can round
    /// otherwise than alone and flip a near-tie.
    Stock,
}

impl DecodeBatching {
    /// The batching the switches ask for: `MTPLX_BATCHED_DECODE=0`
    /// interleaves, else `MTPLX_ROW_STABLE_BATCHED_DECODE=0` runs the stock
    /// kernels, else row-stable.
    #[must_use]
    pub fn from_env() -> Self {
        if !crate::switch_on("MTPLX_BATCHED_DECODE") {
            Self::Interleave
        } else if !crate::switch_on("MTPLX_ROW_STABLE_BATCHED_DECODE") {
            Self::Stock
        } else {
            Self::RowStable
        }
    }

    /// `interleave`, `row-stable` or `stock`.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "interleave" => Some(Self::Interleave),
            "row-stable" | "row_stable" => Some(Self::RowStable),
            "stock" => Some(Self::Stock),
            _ => None,
        }
    }
}

/// How a lane chooses its tokens.
pub enum LaneMode {
    /// One token a forward, chosen by the sampler.
    OneToken(Sampler),
    /// Greedy, with MTP drafts of up to this many tokens a round.
    Mtp(usize),
    /// Greedy, with block-drafter rounds that verify this many rows.
    Block(usize),
}

/// One generation in progress.
pub struct Lane {
    prompt: Vec<i64>,
    stop_ids: BTreeSet<i64>,
    budget: usize,
    trace: bool,
    started: Instant,
    first_token_at: Option<Instant>,
    /// Rows of the prompt but its last token in the cache.
    prefilled: usize,
    tokens: Vec<i64>,
    tops: Vec<TopLogits>,
    finish: Option<FinishReason>,
    path: Path,
}

enum Path {
    OneToken {
        sampler: Sampler,
        cache: Cache,
        /// The logits of the forward in flight, which the next step samples.
        logits: Option<Array>,
    },
    Mtp {
        depth: usize,
        stats: SpecStats,
        round: Box<RoundState>,
        body_hidden: Vec<Array>,
        primary: i64,
    },
    Block {
        depth: usize,
        stats: SpecStats,
        cache: Cache,
        ring: DraftRing,
        taps: Vec<Array>,
        anchor: i64,
    },
}

impl Lane {
    /// Why the lane ended, once it has.
    #[must_use]
    pub fn finished(&self) -> Option<FinishReason> {
        self.finish
    }

    /// Prompt tokens in the cache: all of them once the first token is out.
    #[must_use]
    pub fn prompt_tokens_done(&self) -> usize {
        if self.tokens.is_empty() && self.finish.is_none() {
            self.prefilled
        } else {
            self.prompt.len()
        }
    }

    /// The prompt's length.
    #[must_use]
    pub fn prompt_len(&self) -> usize {
        self.prompt.len()
    }

    /// Tokens generated so far.
    #[must_use]
    pub fn generated(&self) -> usize {
        self.tokens.len()
    }

    /// End the lane now, unless it has ended.
    pub fn cancel(&mut self) {
        self.finish.get_or_insert(FinishReason::Cancelled);
    }

    /// The finished generation (a lane ended early reads as cancelled).
    #[must_use]
    pub fn into_generation(self) -> Generation {
        let first = self.first_token_at.unwrap_or_else(Instant::now);
        let mut tops = self.tops;
        tops.truncate(self.tokens.len());
        let speculation = match self.path {
            Path::OneToken { .. } => None,
            Path::Mtp { stats, .. } | Path::Block { stats, .. } => Some(stats),
        };
        Generation {
            tokens: self.tokens,
            finish_reason: self.finish.unwrap_or(FinishReason::Cancelled),
            prefill_seconds: first.duration_since(self.started).as_secs_f64(),
            decode_seconds: first.elapsed().as_secs_f64(),
            trace: tops,
            speculation,
        }
    }

    /// Whether the lane can join [`Engine::one_token_round`]: a one-token
    /// lane past its first token with its next forward in flight.
    #[must_use]
    pub fn batchable(&self) -> bool {
        self.finish.is_none()
            && self.prefill_done()
            && matches!(
                &self.path,
                Path::OneToken {
                    logits: Some(_),
                    ..
                }
            )
    }

    /// Whether the last prompt token has run: the lane decodes from now on.
    fn prefill_done(&self) -> bool {
        !self.tokens.is_empty()
    }

    /// `on_token` for a token just pushed, then the ends the speculative
    /// loops check at the top of a round: a cancel, a stop id, the budget.
    fn emit(&mut self, token: i64, on_token: &mut dyn FnMut(i64) -> bool) {
        if !on_token(token) {
            self.finish = Some(FinishReason::Cancelled);
        } else if self.stop_ids.contains(&token) {
            self.finish = Some(FinishReason::Stop);
        } else if self.tokens.len() >= self.budget {
            self.finish = Some(FinishReason::Length);
        }
    }
}

fn speculative_stats(depth: usize) -> SpecStats {
    SpecStats {
        depth,
        drafted_by_depth: vec![0; depth],
        accepted_by_depth: vec![0; depth],
        ..SpecStats::default()
    }
}

impl Engine {
    /// A lane for `prompt`, generating at most `max_tokens` (and never more
    /// than the context has room for), ending on `stop_ids`.
    ///
    /// # Errors
    ///
    /// Fails for an empty prompt, a prompt longer than the context, or a
    /// drafter that is not loaded or cannot verify `width` rows.
    pub fn start_lane(
        &self,
        prompt: &[i64],
        max_tokens: usize,
        stop_ids: BTreeSet<i64>,
        trace: bool,
        mode: LaneMode,
    ) -> Result<Lane> {
        let limit = self.context_limit();
        if prompt.is_empty() {
            return Err(Error::Request("the prompt is empty".into()));
        }
        if prompt.len() > limit {
            return Err(Error::Request(format!(
                "the prompt has {} tokens; this build serves contexts up to {limit}",
                prompt.len()
            )));
        }
        let path = match mode {
            LaneMode::OneToken(sampler) => Path::OneToken {
                sampler,
                cache: self.model.new_cache(),
                logits: None,
            },
            LaneMode::Mtp(depth) => {
                if !self.model.has_mtp() {
                    return Err(Error::Request("the MTP head is not loaded".into()));
                }
                Path::Mtp {
                    depth,
                    stats: speculative_stats(depth),
                    round: Box::new(RoundState::new(self.model.new_cache())),
                    body_hidden: Vec::new(),
                    primary: 0,
                }
            }
            LaneMode::Block(width) => {
                let block_size = self
                    .model
                    .block_size()
                    .ok_or_else(|| Error::Request("the block drafter is not loaded".into()))?;
                if !(2..=block_size).contains(&width) {
                    return Err(Error::Request(format!(
                        "a verify width of {width}; the drafter serves 2 to {block_size}"
                    )));
                }
                Path::Block {
                    depth: width - 1,
                    stats: speculative_stats(width - 1),
                    cache: self.model.new_cache(),
                    ring: self.model.new_draft_ring()?,
                    taps: Vec::new(),
                    anchor: 0,
                }
            }
        };
        Ok(Lane {
            prompt: prompt.to_vec(),
            stop_ids,
            // The last token is never fed back, so the context holds one more.
            budget: max_tokens.min(limit + 1 - prompt.len()),
            trace,
            started: Instant::now(),
            first_token_at: None,
            prefilled: 0,
            tokens: Vec::new(),
            tops: Vec::new(),
            finish: None,
            path,
        })
    }

    /// Run `lane` to its end, as the one-loop paths did.
    ///
    /// # Errors
    ///
    /// Fails when MLX fails.
    pub fn run_lane(
        &self,
        lane: &mut Lane,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<()> {
        while lane.finished().is_none() {
            self.lane_step(lane, on_token, observe)?;
        }
        Ok(())
    }

    /// One step of `lane`: a prefill chunk, the last prompt token with the
    /// first token, or a decode step. `on_token` gets each new id; returning
    /// `false` ends the lane as cancelled. A finished lane does nothing.
    ///
    /// # Errors
    ///
    /// Fails when MLX fails.
    pub fn lane_step(
        &self,
        lane: &mut Lane,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<()> {
        if lane.finish.is_some() {
            return Ok(());
        }
        let body = lane.prompt.len() - 1;
        if lane.prefilled < body {
            let end = (lane.prefilled + PREFILL_CHUNK_ROWS).min(body);
            let chunk = lane.prompt[lane.prefilled..end].to_vec();
            match &mut lane.path {
                Path::OneToken { cache, .. } => self.prefill_chunk(chunk, cache, observe)?,
                Path::Mtp {
                    round, body_hidden, ..
                } => self.mtp_prefill_chunk(chunk, round, body_hidden, observe)?,
                Path::Block { cache, taps, .. } => self.block_prefill_chunk(chunk, cache, taps)?,
            }
            lane.prefilled = end;
            return Ok(());
        }
        let first = !lane.prefill_done();
        match lane.path {
            Path::OneToken { .. } => self.one_token_step(lane, first, on_token, observe),
            Path::Mtp { .. } => self.mtp_step(lane, first, on_token, observe),
            Path::Block { .. } => self.block_step(lane, first, on_token),
        }
    }

    /// The one-token loop's body: sample the logits in flight, start the
    /// next forward unless the generation ends here, then stream the token
    /// (so the callback runs while the GPU works; a cancel costs that step).
    /// The first step runs the last prompt token first.
    fn one_token_step(
        &self,
        lane: &mut Lane,
        first: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<()> {
        let last = lane.prompt[lane.prompt.len() - 1];
        let Path::OneToken {
            sampler,
            cache,
            logits,
        } = &mut lane.path
        else {
            return Err(Error::Request("not a one-token lane".into()));
        };
        let current = if first {
            self.step(last, cache, observe)?
        } else {
            logits
                .take()
                .ok_or_else(|| Error::Request("no forward in flight".into()))?
        };
        if lane.trace {
            lane.tops.push(top_logits(&current)?);
        }
        let token = sampler.sample(&current)?;
        lane.tokens.push(token);
        lane.first_token_at.get_or_insert_with(Instant::now);
        let stop = lane.stop_ids.contains(&token);
        let full = lane.tokens.len() >= lane.budget;
        if !stop && !full {
            *logits = Some(self.step(token, cache, observe)?);
        }
        if !on_token(token) {
            lane.finish = Some(FinishReason::Cancelled);
        } else if stop {
            lane.finish = Some(FinishReason::Stop);
        } else if full {
            lane.finish = Some(FinishReason::Length);
        }
        Ok(())
    }

    /// The first step: the last prompt token and the head's history, then
    /// the first token. Later steps: one round of drafts and their verify,
    /// then the next round's first token.
    fn mtp_step(
        &self,
        lane: &mut Lane,
        first: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<()> {
        let limit = self.context_limit();
        let (tokens_len, budget) = (lane.tokens.len(), lane.budget);
        let Path::Mtp {
            depth,
            stats,
            round,
            body_hidden,
            primary,
        } = &mut lane.path
        else {
            return Err(Error::Request("not an MTP lane".into()));
        };
        if first {
            let (token, first_logits) = self.mtp_prefill_finish(
                &lane.prompt,
                round,
                &std::mem::take(body_hidden),
                observe,
            )?;
            *primary = token;
            if lane.trace {
                lane.tops.push(top_logits(&first_logits)?);
            }
            lane.first_token_at = Some(Instant::now());
            lane.tokens.push(token);
            lane.emit(token, on_token);
            return Ok(());
        }
        // As many drafts as the budget can still emit and the context can
        // verify (a round writes `1 + k` rows).
        let cached = usize::try_from(round.cache.offset()).unwrap_or(limit);
        let room = limit.saturating_sub(cached).saturating_sub(1);
        let k = (*depth).min(budget - tokens_len).min(room);
        let cycle_offset = round.mtp_cache.offset();
        let drafting = Instant::now();
        let drafts = self.draft(*primary, k, round)?;
        let verifying = Instant::now();
        let (targets, accepted, logits) =
            self.verify(*primary, &drafts, &lane.stop_ids, round, observe)?;
        stats.draft_seconds += verifying.duration_since(drafting).as_secs_f64();
        stats.verify_seconds += verifying.elapsed().as_secs_f64();
        if k > 0 {
            stats.record(k, accepted);
        }
        if lane.trace {
            lane.tops.extend(row_top_logits(&logits, accepted)?);
            stats.verify_inputs.push(
                std::iter::once(*primary)
                    .chain(drafts.iter().copied())
                    .collect(),
            );
        }
        self.commit_round(&drafts[..accepted], cycle_offset, k > 0, round)?;
        let next = targets[accepted];
        *primary = next;
        finish_round(lane, &drafts[..accepted], next, on_token);
        Ok(())
    }

    /// As [`Engine::mtp_step`], with the block drafter.
    fn block_step(
        &self,
        lane: &mut Lane,
        first: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<()> {
        let limit = self.context_limit();
        let last = lane.prompt[lane.prompt.len() - 1];
        let (tokens_len, budget) = (lane.tokens.len(), lane.budget);
        let Path::Block {
            depth,
            stats,
            cache,
            ring,
            taps,
            anchor,
        } = &mut lane.path
        else {
            return Err(Error::Request("not a block lane".into()));
        };
        if first {
            let (token, first_logits) =
                self.block_prefill_finish(last, cache, ring, std::mem::take(taps))?;
            *anchor = token;
            if lane.trace {
                lane.tops.push(top_logits(&first_logits)?);
            }
            lane.first_token_at = Some(Instant::now());
            lane.tokens.push(token);
            lane.emit(token, on_token);
            return Ok(());
        }
        let cached = usize::try_from(cache.offset()).unwrap_or(limit);
        let room = limit.saturating_sub(cached).saturating_sub(1);
        let k = (*depth).min(budget - tokens_len).min(room);
        let drafting = Instant::now();
        let mut drafts = if k > 0 {
            self.model.block_propose(ring, *anchor)?
        } else {
            Vec::new()
        };
        drafts.truncate(k);
        let verifying = Instant::now();
        let (targets, accepted, logits) =
            self.block_verify(*anchor, &drafts, &lane.stop_ids, cache, ring)?;
        stats.draft_seconds += verifying.duration_since(drafting).as_secs_f64();
        stats.verify_seconds += verifying.elapsed().as_secs_f64();
        if k > 0 {
            stats.record(k, accepted);
        }
        if lane.trace {
            lane.tops.extend(row_top_logits(&logits, accepted)?);
            stats.verify_inputs.push(
                std::iter::once(*anchor)
                    .chain(drafts.iter().copied())
                    .collect(),
            );
        }
        let next = targets[accepted];
        *anchor = next;
        finish_round(lane, &drafts[..accepted], next, on_token);
        Ok(())
    }
}

/// What [`Engine::one_token_round`] did.
#[derive(Debug, Default)]
pub struct RoundOutcome {
    /// The most lanes one of the round's forwards ran: 0 when no lane went
    /// on, 1 when they ran alone.
    pub batch: usize,
    /// Lanes (indices into the round's lanes) whose own sampling failed,
    /// with the error. They got no token and no forward; the other lanes
    /// went on.
    pub failed: Vec<(usize, Error)>,
}

impl Engine {
    /// One decode step of each of `lanes` (each [`Lane::batchable`]), as the
    /// one-token loop runs it: sample every lane's logits in flight, start
    /// the next forward of each lane that goes on, then stream the tokens
    /// (`on_token` gets the lane's index in `lanes`; `false` cancels it).
    /// With two or more lanes going on and `batching` other than
    /// [`DecodeBatching::Interleave`], those forwards are one
    /// [`mtplx_qwen4::Model::forward_lanes`]. A lane whose own sampling
    /// fails (non-finite logits, say) is left out and reported in the
    /// outcome, as it would fail alone.
    ///
    /// # Errors
    ///
    /// Fails for a lane that is not batchable, or when a forward fails; the
    /// lanes' state is then undefined and their requests should fail.
    pub fn one_token_round(
        &self,
        lanes: &mut [&mut Lane],
        batching: DecodeBatching,
        on_token: &mut dyn FnMut(usize, i64) -> bool,
    ) -> Result<RoundOutcome> {
        if let Some(lane) = lanes.iter().find(|lane| !lane.batchable()) {
            return Err(Error::Request(format!(
                "a lane at token {} cannot join a one-token round",
                lane.tokens.len()
            )));
        }
        let mut outcome = RoundOutcome::default();
        // (token, stop, full) of each lane, `None` for one whose sampling
        // failed.
        let mut sampled = Vec::with_capacity(lanes.len());
        for (index, lane) in lanes.iter_mut().enumerate() {
            match sample_lane(lane) {
                Ok(next) => sampled.push(Some(next)),
                Err(error) => {
                    outcome.failed.push((index, error));
                    sampled.push(None);
                }
            }
        }
        let going: Vec<usize> = sampled
            .iter()
            .enumerate()
            .filter(|(_, next)| next.is_some_and(|(_, stop, full)| !stop && !full))
            .map(|(index, _)| index)
            .collect();
        let token_of = |index: usize| sampled[index].map_or(0, |(token, _, _)| token);
        if going.len() < 2 || batching == DecodeBatching::Interleave {
            for &index in &going {
                let Path::OneToken { cache, logits, .. } = &mut lanes[index].path else {
                    return Err(Error::Request("not a one-token lane".into()));
                };
                *logits = Some(self.step(token_of(index), cache, &mut |_, _| {})?);
            }
        } else {
            let ids: Vec<i64> = going.iter().map(|&index| token_of(index)).collect();
            let batched = {
                let mut caches: Vec<&mut Cache> = lanes
                    .iter_mut()
                    .enumerate()
                    .filter(|(index, _)| going.contains(index))
                    .filter_map(|(_, lane)| match &mut lane.path {
                        Path::OneToken { cache, .. } => Some(cache),
                        _ => None,
                    })
                    .collect();
                let batched = {
                    let _row_stable =
                        (batching == DecodeBatching::RowStable).then(RowStable::enter);
                    self.model.forward_lanes(&ids, &mut caches)?
                };
                async_eval(
                    std::iter::once(&batched).chain(caches.iter().flat_map(|cache| cache.arrays())),
                )?;
                batched
            };
            for (row, &index) in (0i32..).zip(&going) {
                if let Path::OneToken { logits, .. } = &mut lanes[index].path {
                    *logits = Some(batched.index(row..row + 1));
                }
            }
        }
        for ((index, lane), next) in lanes.iter_mut().enumerate().zip(&sampled) {
            let Some((token, stop, full)) = *next else {
                continue;
            };
            if !on_token(index, token) {
                lane.finish = Some(FinishReason::Cancelled);
            } else if stop {
                lane.finish = Some(FinishReason::Stop);
            } else if full {
                lane.finish = Some(FinishReason::Length);
            }
        }
        outcome.batch = if going.len() < 2 || batching == DecodeBatching::Interleave {
            usize::from(!going.is_empty())
        } else {
            going.len()
        };
        Ok(outcome)
    }
}

/// Take a one-token lane's logits in flight and sample its next token, as
/// [`Engine::one_token_round`] does for each lane: `(token, stop, full)`.
fn sample_lane(lane: &mut Lane) -> Result<(i64, bool, bool)> {
    let Path::OneToken {
        sampler, logits, ..
    } = &mut lane.path
    else {
        return Err(Error::Request("not a one-token lane".into()));
    };
    let current = logits
        .take()
        .ok_or_else(|| Error::Request("no forward in flight".into()))?;
    if lane.trace {
        lane.tops.push(top_logits(&current)?);
    }
    let token = sampler.sample(&current)?;
    lane.tokens.push(token);
    lane.first_token_at.get_or_insert_with(Instant::now);
    let stop = lane.stop_ids.contains(&token);
    let full = lane.tokens.len() >= lane.budget;
    Ok((token, stop, full))
}

/// The end of a speculative round, as the round loops ran it: stream the
/// accepted drafts (a cancel or stop id ends the lane there), stop at the
/// budget, else push the next round's first token and stream it.
fn finish_round(
    lane: &mut Lane,
    accepted: &[i64],
    next: i64,
    on_token: &mut dyn FnMut(i64) -> bool,
) {
    for &draft in accepted {
        lane.tokens.push(draft);
        if !on_token(draft) {
            lane.finish = Some(FinishReason::Cancelled);
            return;
        }
        if lane.stop_ids.contains(&draft) {
            lane.finish = Some(FinishReason::Stop);
            return;
        }
    }
    if lane.tokens.len() >= lane.budget {
        lane.finish = Some(FinishReason::Length);
        return;
    }
    lane.tokens.push(next);
    lane.emit(next, on_token);
}

impl RoundState {
    fn new(cache: Cache) -> Self {
        Self {
            cache,
            mtp_cache: MtpCache::default(),
            hidden: Array::from_int(0),
        }
    }
}
