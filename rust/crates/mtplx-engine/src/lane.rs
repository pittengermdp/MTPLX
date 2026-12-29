//! A generation as steps the scheduler can interleave with other requests'.
//!
//! Every path of [`Engine`] (one token at a time, MTP drafts, block drafts)
//! runs as a [`Lane`]. A step is one prefill chunk of the prompt but its last
//! token, then (once) the last prompt token with the first emitted token, then
//! one decode step: one token, or one speculative round. A lane runs the
//! forwards its path runs as one loop, in the same order and on its own cache,
//! so its tokens do not depend on what other lanes run between its steps.
//!
//! A scoring lane ([`LaneMode::Score`]) is prefill only: each step runs one
//! [`crate::PROMPT_SCORING_CHUNK_ROWS`]-row chunk of the whole prompt for its
//! logits and reduces them, and the lane ends after the last chunk.

use std::collections::BTreeSet;
use std::rc::Rc;
use std::time::Instant;

use mtplx_bank::spans::{PrefillWidth, RanPlan, next_end};
use mtplx_mlx::RowStable;
use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis};
use mtplx_mlx::mlx_rs::ops::{concatenate, multiply};
use mtplx_mlx::mlx_rs::transforms::{async_eval, eval};
use mtplx_qwen4::{Cache, DraftRing, DraftRow, FIXED_DENSE_KEYS, MtpCache, VisionPrompt};

use crate::bank::{Commit, Restore, Saved, checkpoint_budget, retain};
use crate::copy::{ContextCopy, PromptCopy, WIDE_DRAFTS};
use crate::depth::DepthController;
use crate::mtp::{
    RoundState, Sampled, VerifyRows, accept, host_ids, id_array, row_laws, row_stable_kernels,
    row_stable_verify,
};
use crate::policy::{Overlay, Steer, TokenPolicy};
use crate::sampling::{accept_chain, greedy_overlaid, pick_id};
use crate::score::Scorer;
use crate::{
    Engine, Error, FinishReason, FirstLogprobs, Generation, Result, Sampler, SpecStats, TopLogits,
    first_logprobs, merge_fits, row_top_logits, top_logits,
};

/// How a decode round runs the forwards of its one-token lanes and its MTP
/// lanes' draft and verify forwards (block lanes always step alone).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeBatching {
    /// Each lane runs its own forward, one lane after another (phase 3a
    /// stage 1).
    Interleave,
    /// One forward over every lane that goes on, built under [`RowStable`]:
    /// every projection one row at a time, so that each lane's logits equal
    /// its own forward's, bit for bit. MTP lanes share each depth's draft
    /// forward and one verify forward, built the same way.
    #[default]
    RowStable,
    /// The same shared forwards on MLX's multi-row kernels: each weight is
    /// read once for all lanes, but a row can round otherwise than alone and
    /// flip a near-tie. That holds for an MTP round's shared verify too,
    /// which then is not row-stable as a solo verify is, so an MTP lane's
    /// tokens can leave greedy decoding's; a baseline to measure against.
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

impl LaneMode {
    /// Greedy block-drafter rounds verifying `width` rows.
    #[must_use]
    pub fn block_greedy(width: usize) -> Self {
        Self::Block {
            width,
            sampler: None,
            draft_temperature: 1.0,
        }
    }
}

/// How a lane chooses its tokens.
pub enum LaneMode {
    /// One token a forward, chosen by the sampler.
    OneToken(Sampler),
    /// Greedy, with MTP drafts of up to this many tokens a round.
    Mtp(usize),
    /// MTP rounds for a sampled request: each draft is drawn from the head's
    /// row and chain-rejected against the target's.
    MtpSampled {
        depth: usize,
        sampler: Sampler,
        draft_temperature: f64,
    },
    /// Block-drafter rounds that verify this many rows. Greedy when `sampler`
    /// is none; otherwise each round drafts by sampling the proposal's
    /// transition rows and chain-rejects them against the target.
    Block {
        width: usize,
        sampler: Option<Sampler>,
        draft_temperature: f64,
    },
    /// Score the prompt, reporting this many alternatives at each position;
    /// generates nothing. It starts cold, never restores or banks, and never
    /// batches.
    Score(usize),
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
    /// The width this request's prefill runs at: the base plan or the
    /// per-request wide grant, re-priced at each chunk boundary.
    prefill_width: PrefillWidth,
    /// Whether this lane's cold prefill includes the prompt's last token in
    /// its final chunk: a block lane under `MTPLX_RS_BLOCK_PREFILL_ALL`, or a
    /// cold block lane whose request got the wide grant (production's
    /// block-drafter prefill slices the whole prompt at its per-request
    /// width). Restored lanes keep the old split.
    prefill_all: bool,
    tokens: Vec<i64>,
    tops: Vec<TopLogits>,
    /// The top-K of the first token's logprobs, for a request that asked.
    logprobs: Option<usize>,
    first_logprobs: Option<FirstLogprobs>,
    finish: Option<FinishReason>,
    path: Path,
    /// The checkpoints the lane keeps for the session bank (those it
    /// restored from, then one after each prefill chunk), when it banks.
    saved: Option<Vec<Saved>>,
    /// Whether the checkpoints the lane takes hold a cold prefill's state:
    /// not after an inexact restore.
    exact_prefill: bool,
    /// Add a checkpoint at the cache's end when the lane commits.
    turn_end: bool,
    /// The request's sampling policy, asked before each sampled position.
    policy: Option<Box<dyn TokenPolicy>>,
    /// The policy's last answer and the position it answered for, so each
    /// position is asked once.
    steered: Option<(usize, Steer)>,
    /// The greedy argmax of the forward in flight, evaluated together with its logits. `None` when
    /// the step was taken without it, in which case the sampler does its own as before.
    pick: Option<Array>,
}

/// How a lane takes part in the session bank.
#[derive(Default)]
pub(crate) struct Banking {
    /// The state to start from instead of a cold prefill.
    pub(crate) restore: Option<Restore>,
    /// Keep checkpoints, and hand the state over when the lane ends.
    pub(crate) keep: bool,
    /// Add a checkpoint at the end of the turn when the lane commits (the
    /// bank restores inexactly too).
    pub(crate) inexact: bool,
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
        /// The trunk's hidden row before the first chunk after a restore,
        /// where the head's history starts.
        seed_hidden: Option<Array>,
        /// A sampled request's sampler; none drafts greedily.
        sampled: Option<Box<Sampled>>,
    },
    Block {
        depth: usize,
        stats: SpecStats,
        cache: Cache,
        ring: DraftRing,
        taps: Vec<Array>,
        /// The last prompt row's logits when the whole prompt was prefilled;
        /// `None` when the last prompt token still runs alone.
        first_logits: Option<Array>,
        anchor: i64,
        /// The sampled round's request sampler; none drafts greedily.
        sampler: Option<Sampler>,
        /// The draft sampler's temperature, which shapes each `q` row.
        draft_temperature: f64,
        /// The lane's context copy: drafts the prompt's continuation when the
        /// generated tail occurs in it, in place of the drafter's.
        copy: Box<PromptCopy>,
        /// The shared cost and acceptance width controller, when the lane's
        /// switch asks for one; `None` keeps the fixed width.
        depth_control: Option<Box<DepthController>>,
    },
    Score {
        cache: Cache,
        scorer: Scorer,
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

    /// Record the first token's logprobs and their `top_k` best alternatives
    /// (0: the sampled token alone). Only a one-token lane samples its first
    /// token from its own solo row, so only one records them.
    #[must_use]
    pub fn with_first_logprobs(mut self, top_k: Option<usize>) -> Self {
        self.logprobs = top_k;
        self
    }

    /// Ask `policy` before each sampled position (each round, on a
    /// speculative lane). A one-token lane hands the overlay to the sampler.
    /// A speculative round drafts at most `n - 1` tokens after `Free(n)`, so
    /// every row it verifies is free; after `Overlay` it drafts nothing and
    /// takes the overlaid argmax of its one row, which is the token a
    /// one-token lane picks. Greedy output is the same on every lane.
    #[must_use]
    pub fn with_policy(mut self, policy: Option<Box<dyn TokenPolicy>>) -> Self {
        self.policy = policy;
        self
    }

    /// Set a block lane's context-copy mode; any other lane is left as it is.
    /// The default comes from the two switches `MTPLX_CONTEXT_COPY` and
    /// `MTPLX_CONTEXT_COPY_BATCHED`, which [`ContextCopy::from_env`] reads
    /// once per process.
    #[must_use]
    pub fn with_context_copy(mut self, mode: ContextCopy) -> Self {
        if let Path::Block { copy, .. } = &mut self.path {
            copy.set_mode(mode);
        }
        self
    }

    /// This lane as an image request's (`None` leaves it text): its trunk
    /// cache takes `vision` ([`Cache::set_vision`]), so every trunk forward
    /// of the lane embeds the tower rows for the image pads and rotates its
    /// rows at the request's positions. The MTP head takes it for its
    /// prefill history only; the block drafter rotates at sequence indices.
    ///
    /// # Errors
    ///
    /// Fails when the image's position table does not cover the prompt row
    /// for row.
    pub fn with_vision(mut self, vision: Option<Rc<VisionPrompt>>) -> Result<Self> {
        let Some(vision) = vision else {
            return Ok(self);
        };
        if usize::try_from(vision.table_len()).ok() != Some(self.prompt.len()) {
            return Err(Error::Request(format!(
                "an M-RoPE table of {} rows for a prompt of {}",
                vision.table_len(),
                self.prompt.len()
            )));
        }
        let cache = match &mut self.path {
            Path::OneToken { cache, .. }
            | Path::Block { cache, .. }
            | Path::Score { cache, .. } => cache,
            Path::Mtp { round, .. } => &mut round.cache,
        };
        cache.set_vision(Some(vision));
        Ok(self)
    }

    /// Set the rows per prefill forward this lane runs (the memory
    /// admission's chosen chunk), pinned so a tail merge does not widen past
    /// it. The lane's wide/narrow grant was computed before the admission;
    /// this is the server's settled width for the request.
    pub(crate) fn set_prefill_width(&mut self, chunk: usize) {
        self.prefill_width = PrefillWidth {
            chunk: chunk.max(1),
            pinned: true,
            coalesce: self.prefill_width.coalesce,
        };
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
        let finish_reason = self.finish.unwrap_or(FinishReason::Cancelled);
        let speculation = match self.path {
            Path::OneToken { .. } => None,
            Path::Mtp { stats, .. } => Some(Box::new(stats)),
            Path::Block {
                mut stats, copy, ..
            } => {
                stats.context_copy = copy.into_stats();
                Some(Box::new(stats))
            }
            Path::Score { scorer, .. } => {
                // Only a scoring lane that ran every chunk has scores.
                let scores = scorer.into_scores();
                return Generation {
                    tokens: Vec::new(),
                    finish_reason,
                    prefill_seconds: scores.seconds,
                    decode_seconds: 0.0,
                    trace: Vec::new(),
                    speculation: None,
                    first_token_logprobs: None,
                    session: None,
                    prompt_scores: (finish_reason == FinishReason::Length)
                        .then(|| Box::new(scores)),
                };
            }
        };
        Generation {
            tokens: self.tokens,
            finish_reason,
            prefill_seconds: first.duration_since(self.started).as_secs_f64(),
            decode_seconds: first.elapsed().as_secs_f64(),
            trace: tops,
            speculation,
            first_token_logprobs: self.first_logprobs.map(Box::new),
            session: None,
            prompt_scores: None,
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

    /// Whether the lane can join [`Engine::mtp_round`]: a greedy MTP lane past
    /// its first token, with no policy, or one that answered `Free` for its next
    /// position ([`Lane::steer_next`]). A lane whose next position is
    /// overlaid runs its round alone.
    #[must_use]
    pub fn mtp_batchable(&self) -> bool {
        self.finish.is_none()
            && self.prefill_done()
            && matches!(&self.path, Path::Mtp { sampled: None, .. })
            && (self.policy.is_none() || matches!(self.kept_steer(), Some(Steer::Free(_))))
    }

    /// Ask the lane's policy about its next position, unless it has
    /// answered for it already.
    pub fn steer_next(&mut self) {
        steer_at(&mut self.policy, &mut self.steered, &self.tokens);
    }

    /// The policy's answer for the next position, when it has given one.
    fn kept_steer(&self) -> Option<&Steer> {
        self.steered
            .as_ref()
            .filter(|(position, _)| *position == self.tokens.len())
            .map(|(_, steer)| steer)
    }

    /// The positions from the next one that need no overlay, from the kept
    /// answer: every one without a policy, none when the policy has not
    /// answered for the next position.
    fn free(&self) -> usize {
        if self.policy.is_none() {
            return usize::MAX;
        }
        match self.kept_steer() {
            Some(Steer::Free(n)) => (*n).max(1),
            _ => 0,
        }
    }

    /// Whether the last prompt token has run: the lane decodes from now on.
    fn prefill_done(&self) -> bool {
        !self.tokens.is_empty()
    }

    /// Whether the guard's sustained-critical abort may stop this lane at a
    /// step boundary: while it is still prefilling, or during a
    /// block-drafter decode round (Python's block-drafter serve loop checks
    /// the abort between rounds). A one-token or MTP decode lane is left
    /// alone, as Python leaves it.
    pub(crate) fn abortable_by_pressure(&self) -> bool {
        self.prefilled < self.prompt.len().saturating_sub(1)
            || matches!(self.path, Path::Block { .. })
    }

    /// The state the session bank stores once the lane ended with a stop or
    /// its budget: the prompt and generated ids, the checkpoints, and handles
    /// to the caches. `None` for a lane that does not bank, ended otherwise,
    /// or was taken already. With inexact restores on, the last checkpoint is
    /// at the end of the turn.
    pub(crate) fn take_commit(&mut self) -> Option<Commit> {
        if !matches!(self.finish, Some(FinishReason::Stop | FinishReason::Length)) {
            return None;
        }
        let mut checkpoints = self.saved.take()?;
        if self.turn_end {
            let committed = self.prompt.len() + self.tokens.len();
            if let Some(end) = turn_end_of(&self.path, committed)
                && checkpoints
                    .last()
                    .is_none_or(|last| end.position() > last.position())
            {
                checkpoints.push(end);
            }
        }
        let (positional, head, ring) = match &self.path {
            Path::Score { .. } => return None,
            Path::OneToken { cache, .. } => (cache.positional(), None, None),
            Path::Mtp { round, .. } => (
                round.cache.positional(),
                Some(round.mtp_cache.positional()),
                None,
            ),
            Path::Block { cache, ring, .. } => (cache.positional(), None, Some(ring.shared())),
        };
        let mut tokens = self.prompt.clone();
        tokens.extend_from_slice(&self.tokens);
        Some(Commit {
            tokens,
            prompt_len: self.prompt.len(),
            checkpoints,
            positional,
            head,
            ring,
        })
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

/// Whether a lane's cold prefill includes the prompt's last token in its
/// final chunk (Python's block-drafter `prefill`, which slices the whole
/// prompt at its per-request width). A restored lane, a non-block lane and a
/// base-width cold block lane keep the port's prompt-minus-last split unless
/// `MTPLX_RS_BLOCK_PREFILL_ALL` asks for the whole prompt. A wide grant is
/// production's full-prompt prefill, so it opts the cold block lane in.
fn prefill_whole_prompt(
    mode: &LaneMode,
    restored: bool,
    width: PrefillWidth,
    base: PrefillWidth,
    prefill_all: bool,
) -> bool {
    !restored
        && matches!(mode, LaneMode::Block { .. })
        && (prefill_all || width.chunk > base.chunk)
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
        self.start_lane_banked(
            prompt,
            max_tokens,
            stop_ids,
            trace,
            mode,
            Banking::default(),
        )
    }

    /// [`Engine::start_lane`], from a restored state and keeping checkpoints
    /// for the session bank as `banking` says.
    ///
    /// # Errors
    ///
    /// As [`Engine::start_lane`], and for a restore past the prompt's body
    /// or without what the lane's mode needs (the head's cache and hidden
    /// row, the drafter's ring).
    pub(crate) fn start_lane_banked(
        &self,
        prompt: &[i64],
        max_tokens: usize,
        stop_ids: BTreeSet<i64>,
        trace: bool,
        mode: LaneMode,
        banking: Banking,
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
        let Banking {
            restore,
            keep,
            inexact,
        } = banking;
        if restore
            .as_ref()
            .is_some_and(|restore| restore.position == 0 || restore.position >= prompt.len())
        {
            return Err(Error::Request("a restore outside the prompt's body".into()));
        }
        let prefilled = restore.as_ref().map_or(0, |restore| restore.position);
        let prefill_width = self.prefill_width_for(prompt.len());
        // A restored lane starts at `prefilled > 0`, so `lane_step` never
        // prefetches its first chunk's PLE rows: issue that here.
        if prefilled > 0 && ple_lookahead() {
            let first_end =
                next_end(prefilled, prompt.len() - 1, prefill_width, |_| true).end;
            self.model
                .prefetch_ple(&prompt[..prefilled], &prompt[prefilled..first_end]);
        }
        let exact_prefill = restore.as_ref().is_none_or(|restore| restore.exact);
        let prefill_all = prefill_whole_prompt(
            &mode,
            restore.is_some(),
            prefill_width,
            self.prefill_width,
            crate::block::prefill_all(),
        );
        let (path, inherited) = self.lane_path(mode, restore)?;
        Ok(Lane {
            prompt: prompt.to_vec(),
            stop_ids,
            // The last token is never fed back, so the context holds one more.
            budget: max_tokens.min(limit + 1 - prompt.len()),
            trace,
            started: Instant::now(),
            first_token_at: None,
            prefilled,
            prefill_width,
            prefill_all,
            tokens: Vec::new(),
            tops: Vec::new(),
            logprobs: None,
            first_logprobs: None,
            finish: None,
            path,
            saved: keep.then_some(inherited),
            exact_prefill,
            turn_end: keep && inexact,
            policy: None,
            steered: None,
            pick: None,
        })
    }

    /// The path a lane of `mode` starts on: cold, or from `restore` (the
    /// trunk's cache, plus the head's cache and hidden row for MTP, the
    /// drafter's ring for block), with the restore's inherited checkpoints.
    fn lane_path(&self, mode: LaneMode, restore: Option<Restore>) -> Result<(Path, Vec<Saved>)> {
        let (cache, hidden, head, ring, inherited) = match restore {
            Some(restore) => (
                Some(restore.cache),
                restore.hidden,
                restore.head,
                restore.ring,
                restore.inherited,
            ),
            None => (None, None, None, None, Vec::new()),
        };
        let restored = cache.is_some();
        let cache = cache.unwrap_or_else(|| self.model.new_cache());
        let path = match mode {
            LaneMode::OneToken(sampler) => Path::OneToken {
                sampler,
                cache,
                logits: None,
            },
            LaneMode::Mtp(depth) => self.mtp_path(depth, None, cache, restored, head, hidden)?,
            LaneMode::MtpSampled {
                depth,
                sampler,
                draft_temperature,
            } => {
                let sampled = Sampled {
                    sampler,
                    draft_temperature,
                };
                self.mtp_path(depth, Some(sampled), cache, restored, head, hidden)?
            }
            LaneMode::Block {
                width,
                sampler,
                draft_temperature,
            } => {
                let block_size = self
                    .model
                    .block_size()
                    .ok_or_else(|| Error::Request("the block drafter is not loaded".into()))?;
                if !(2..=block_size).contains(&width) {
                    return Err(Error::Request(format!(
                        "a verify width of {width}; the drafter serves 2 to {block_size}"
                    )));
                }
                let ring = match (restored, ring) {
                    (false, _) => self.model.new_draft_ring()?,
                    (true, Some(ring)) => ring,
                    (true, None) => {
                        return Err(Error::Request(
                            "a restore without the drafter's ring".into(),
                        ));
                    }
                };
                let depth_control = if sampler.is_some() && crate::depth::enabled() {
                    DepthController::new(block_size, width).map(Box::new)
                } else {
                    None
                };
                Path::Block {
                    depth: width - 1,
                    stats: speculative_stats(width - 1),
                    cache,
                    ring,
                    taps: Vec::new(),
                    first_logits: None,
                    anchor: 0,
                    sampler,
                    draft_temperature,
                    copy: Box::new(PromptCopy::new(
                        ContextCopy::from_env(),
                        self.model.config().text.eos_id()?,
                        block_size > WIDE_DRAFTS && mtplx_mlx::tensor_units(),
                    )),
                    depth_control,
                }
            }
            LaneMode::Score(top_k) => {
                if restored {
                    return Err(Error::Request("a scoring lane starts cold".into()));
                }
                Path::Score {
                    cache,
                    scorer: Scorer::new(top_k),
                }
            }
        };
        Ok((path, inherited))
    }

    /// The start of an MTP lane of `depth` drafts a round, greedy or `sampled`, over the trunk's `cache`: when that
    /// is `restored`, with the head's cache and the trunk's hidden row.
    fn mtp_path(
        &self,
        depth: usize,
        sampled: Option<Sampled>,
        cache: Cache,
        restored: bool,
        head: Option<MtpCache>,
        hidden: Option<Array>,
    ) -> Result<Path> {
        if !self.model.has_mtp() {
            return Err(Error::Request("the MTP head is not loaded".into()));
        }
        let mut round = RoundState::new(cache);
        if restored {
            round.mtp_cache =
                head.ok_or_else(|| Error::Request("a restore without the head's cache".into()))?;
            if hidden.is_none() {
                return Err(Error::Request(
                    "a restore without the trunk's hidden row".into(),
                ));
            }
        }
        Ok(Path::Mtp {
            depth,
            stats: speculative_stats(depth),
            round: Box::new(round),
            body_hidden: Vec::new(),
            primary: 0,
            seed_hidden: hidden,
            sampled: sampled.map(Box::new),
        })
    }

    /// Run `lane` to its end, as the one-loop paths did. Every decode step's
    /// tail passes the thermal pacing hook, as Python's generation loops do;
    /// prefill chunks and scoring passes are not paced.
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
            let decode = !matches!(lane.path, Path::Score { .. })
                && lane.prompt_tokens_done() >= lane.prompt_len().saturating_sub(1);
            self.lane_step(lane, on_token, observe)?;
            if decode && lane.finished().is_none() {
                crate::phases::phase_infallible("engine.pacing", || {
                    crate::pacing::pace_decode_round(None)
                });
            }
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
        if let Path::Score { .. } = lane.path {
            return self.score_step(lane, observe);
        }
        let total = lane.prompt.len();
        let block_all = lane.prefill_all;
        let body = if block_all {
            total
        } else {
            total.saturating_sub(1)
        };
        if lane.prefilled < body {
            let width = self.step_prefill_width_for(lane.prefill_width, total);
            lane.prefill_width = width;
            // A small final remainder merges into the chunk before it, if the headroom fits.
            let next = next_end(lane.prefilled, body, width, merge_fits);
            let end = next.end;
            if ple_lookahead() {
                if lane.prefilled == 0 {
                    self.model.prefetch_ple(&[], &lane.prompt[..end]);
                }
                // The next chunk's rows load while this chunk runs on the GPU.
                let ahead = next_end(end, body, width, |_| true).end;
                let ahead = if ahead == body {
                    lane.prompt.len()
                } else {
                    ahead
                };
                self.model
                    .prefetch_ple(&lane.prompt[..end], &lane.prompt[end..ahead]);
            }
            let chunk = lane.prompt[lane.prefilled..end].to_vec();
            // S-Mode's dense prefill W4A8 lane, when it is on, serves this
            // chunk's trunk projections (`prefill_w4a8_scope`); the last
            // prompt token, the MTP head and the drafter stay off it.
            let w4a8 = mtplx_qwen4::prefill_w4a8::Scope::enter(lane.prompt.len());
            match &mut lane.path {
                Path::OneToken { cache, .. } => self.prefill_chunk(chunk, cache, observe)?,
                Path::Mtp {
                    round, body_hidden, ..
                } => self.mtp_prefill_chunk(chunk, round, body_hidden, observe)?,
                Path::Block {
                    cache,
                    taps,
                    first_logits,
                    ..
                } => {
                    let keep = block_all && end == total;
                    let logits = self.block_prefill_chunk(chunk, cache, taps, keep)?;
                    if keep {
                        *first_logits = logits;
                    }
                }
                Path::Score { .. } => return Err(Error::Request("a scoring lane".into())),
            }
            drop(w4a8);
            lane.prefilled = end;
            if let Some(saved) = lane.saved.as_mut() {
                let ran = RanPlan {
                    chunk: width.chunk.max(1),
                    merged: next.merged,
                };
                saved.push(checkpoint_of(&lane.path, lane.exact_prefill, ran)?);
                retain(saved, body, checkpoint_budget(), width.chunk.max(1));
            }
            return Ok(());
        }
        let first = !lane.prefill_done();
        match lane.path {
            Path::OneToken { .. } => self.one_token_step(lane, first, on_token, observe),
            Path::Mtp { .. } => self.mtp_step(lane, first, on_token, observe),
            Path::Block { .. } => self.block_step(lane, first, on_token),
            Path::Score { .. } => Err(Error::Request("a scoring lane".into())),
        }
    }

    /// A scoring lane's step: the next chunk of the prompt, every row's
    /// logits reduced to its scores, then the lane ends after the last
    /// chunk, before any decode. The next chunk's PLE rows load meanwhile,
    /// as a prefill's do.
    fn score_step(&self, lane: &mut Lane, observe: &mut dyn FnMut(&str, &Array)) -> Result<()> {
        let Path::Score { cache, scorer } = &mut lane.path else {
            return Err(Error::Request("not a scoring lane".into()));
        };
        let prompt = &lane.prompt;
        let start = scorer.rows_done();
        let done = scorer.step(prompt, |chunk| {
            let end = start + chunk.len();
            if ple_lookahead() {
                if start == 0 {
                    self.model.prefetch_ple(&[], &prompt[..end]);
                }
                let ahead = (end + crate::PROMPT_SCORING_CHUNK_ROWS).min(prompt.len());
                self.model.prefetch_ple(&prompt[..end], &prompt[end..ahead]);
            }
            let rows = i32::try_from(chunk.len())
                .map_err(|_| Error::Request("a scoring chunk's rows".into()))?;
            let logits = self
                .model
                .forward_observed(&[chunk.to_vec()], cache, Some(rows), observe)?
                .ok_or_else(|| Error::Request("the model returned no logits".into()))?;
            cache.async_eval_with([&logits])?;
            Ok(logits)
        })?;
        lane.prefilled = scorer.rows_done();
        if done {
            lane.finish = Some(FinishReason::Length);
        }
        Ok(())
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
            let (logits_now, pick_now) = self.step_with_pick(last, cache, observe)?;
            lane.pick = Some(pick_now);
            logits_now
        } else {
            logits
                .take()
                .ok_or_else(|| Error::Request("no forward in flight".into()))?
        };
        if lane.trace {
            let tops = crate::phases::phase("engine.trace_tops", || top_logits(&current))?;
            lane.tops.push(tops);
        }
        let (_, overlay) = crate::phases::phase_infallible("engine.steer", || {
            steer_at(&mut lane.policy, &mut lane.steered, &lane.tokens)
        });
        // The fused pick is only usable where the sampler would otherwise have taken a plain argmax:
        // a sampled request draws from the row, a steering overlay changes it first, and those paths
        // stay as they were.
        let token = match (overlay.as_ref(), lane.pick.take()) {
            (None, Some(picked)) if sampler.is_greedy() => {
                crate::phases::phase("engine.sample", || pick_id(&picked))?
            }
            // A steered position answers from the overlaid row, so the pick goes unused; it cost a
            // node build and no extra wait, because it was evaluated with the logits.
            (overlay, _) => {
                crate::phases::phase("engine.sample", || sampler.sample_with(&current, overlay))?
            }
        };
        if let Some(first) = crate::phases::phase("engine.logprobs", || {
            first_logprobs_at(lane.logprobs, &lane.tokens, &current, token)
        })? {
            lane.first_logprobs = Some(first);
        }
        lane.tokens.push(token);
        lane.first_token_at.get_or_insert_with(Instant::now);
        let stop = lane.stop_ids.contains(&token);
        let full = lane.tokens.len() >= lane.budget;
        if !stop && !full {
            let (next_logits, next_pick) = self.step_with_pick(token, cache, observe)?;
            *logits = Some(next_logits);
            lane.pick = Some(next_pick);
        }
        let accepted = crate::phases::phase_infallible("engine.on_token", || on_token(token));
        if !accepted {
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
        let (free, overlay) = steer_at(&mut lane.policy, &mut lane.steered, &lane.tokens);
        let Path::Mtp {
            depth,
            stats,
            round,
            body_hidden,
            primary,
            seed_hidden,
            sampled,
        } = &mut lane.path
        else {
            return Err(Error::Request("not an MTP lane".into()));
        };
        if first {
            let (mut token, first_logits) = self.mtp_prefill_finish(
                &lane.prompt,
                round,
                seed_hidden.take().as_ref(),
                &std::mem::take(body_hidden),
                observe,
            )?;
            if let Some(sampled) = sampled {
                token = sampled
                    .sampler
                    .sample_with(&first_logits, overlay.as_ref())?;
            } else if let Some(overlay) = &overlay {
                token = greedy_overlaid(&first_logits, overlay)?;
            }
            *primary = token;
            if lane.trace {
                lane.tops.push(top_logits(&first_logits)?);
            }
            lane.first_token_at = Some(Instant::now());
            lane.tokens.push(token);
            lane.emit(token, on_token);
            return Ok(());
        }
        // As many drafts as the budget can still emit, the context can
        // verify (a round writes `1 + k` rows) and the policy leaves free:
        // row `r` verifies position `tokens_len + r`, so `k < free` keeps
        // every row free, and an overlaid position runs alone.
        let cached = usize::try_from(round.cache.offset()).unwrap_or(limit);
        let room = limit.saturating_sub(cached).saturating_sub(1);
        let k = (*depth)
            .min(budget - tokens_len)
            .min(room)
            .min(free.saturating_sub(1));
        let cycle_offset = round.mtp_cache.offset();
        let drafting = Instant::now();
        let (drafts, q_rows) = match sampled.as_mut() {
            Some(sampled) => self.draft_sampled(*primary, k, round, sampled)?,
            None => (self.draft(*primary, k, round)?, Vec::new()),
        };
        // A sampled chain may end before its depth.
        let k = drafts.len();
        let verifying = Instant::now();
        let (accepted, next, logits) = if let Some(sampled) = sampled {
            let logits = self.verify_rows(*primary, &drafts, VerifyRows::Free, round, observe)?;
            let sampler = &mut sampled.sampler;
            let left = (&round.cache, &round.hidden);
            let p_rows = row_laws(sampler, (&logits, k + 1), left, overlay.as_ref(), stats)?;
            let outcome = accept_chain(&drafts, &q_rows, &p_rows, &mut || sampler.uniform());
            // An accepted stop id ends the lane: the caches keep nothing after it.
            let stop = drafts[..outcome.accepted]
                .iter()
                .position(|draft| lane.stop_ids.contains(draft));
            let accepted = stop.map_or(outcome.accepted, |at| at + 1);
            (accepted, outcome.next_token, logits)
        } else {
            let (mut targets, accepted, logits) =
                self.verify(*primary, &drafts, &lane.stop_ids, round, observe)?;
            if let Some(overlay) = &overlay {
                // No draft: the verify ran row 0 alone, the overlaid position.
                targets[0] = greedy_overlaid(&logits, overlay)?;
            }
            (accepted, targets[accepted], logits)
        };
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
        *primary = next;
        finish_round(lane, &drafts[..accepted], next, on_token);
        Ok(())
    }

    /// A block lane's first token: the prompt's last id finishes the prefill,
    /// and the token its logits give becomes the first round's anchor.
    fn block_first(
        &self,
        lane: &mut Lane,
        overlay: Option<&Overlay>,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<()> {
        let last = lane.prompt[lane.prompt.len() - 1];
        let Path::Block {
            cache,
            ring,
            taps,
            first_logits,
            anchor,
            sampler,
            ..
        } = &mut lane.path
        else {
            return Err(Error::Request("not a block lane".into()));
        };
        let (mut token, first_logits) = if let Some(first_logits) = first_logits.take() {
            let taps = concatenate(&taps.iter().collect::<Vec<&Array>>(), 1)?;
            let start = ring.end();
            self.model.block_observe(ring, &taps, start)?;
            let first = argmax_axis(&first_logits, -1, None)?;
            cache.async_eval_with([&first].into_iter().chain(ring.arrays()))?;
            first.eval()?;
            let first = host_ids(&first)
                .first()
                .copied()
                .ok_or_else(|| Error::Request("no first token".into()))?;
            (first, first_logits)
        } else {
            self.block_prefill_finish(last, cache, ring, std::mem::take(taps))?
        };
        if let Some(sampler) = sampler.as_mut() {
            // The round's anchor comes from the request's own distribution,
            // not from the argmax, or the chain would be seeded with a token
            // the sampled lane would not have drawn.
            token = match overlay {
                None => sampler.sample(&first_logits)?,
                Some(overlay) => sampler
                    .distribution_of_row(&first_logits, Some(overlay))?
                    .draw(sampler.uniform()),
            };
        } else if let Some(overlay) = overlay {
            token = greedy_overlaid(&first_logits, overlay)?;
        }
        *anchor = token;
        if lane.trace {
            lane.tops.push(top_logits(&first_logits)?);
        }
        lane.first_token_at = Some(Instant::now());
        lane.tokens.push(token);
        lane.emit(token, on_token);
        Ok(())
    }

    /// As [`Engine::mtp_step`], with the block drafter: the round's drafts
    /// come from [`Engine::block_drafts`], the lane's context copy first and
    /// the drafter else, and verify, accept, commit and the round's end run
    /// over them unchanged. A copied round leaves the draft counts out of
    /// [`SpecStats`]; its verify counts in `verify_calls`.
    fn block_step(
        &self,
        lane: &mut Lane,
        first: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<()> {
        let limit = self.context_limit();
        let (tokens_len, budget) = (lane.tokens.len(), lane.budget);
        let (free, overlay) = steer_at(&mut lane.policy, &mut lane.steered, &lane.tokens);
        if first {
            return self.block_first(lane, overlay.as_ref(), on_token);
        }
        // A request whose whole context fits the dense verify window reserves
        // one fixed capacity; the whole-verify site replays it when loaded,
        // else the fixed dense path runs. Greedy block verify takes it only
        // under the whole-verify switch together with production's verify
        // scope (`MTPLX_RS_PRODUCTION_VERIFY`), where its rows are free and
        // quantized projections row-stable; the full RowStable identity mode
        // keeps its own path.
        let greedy_whole = crate::switch_set("MTPLX_RS_WHOLE_VERIFY").unwrap_or(false)
            && crate::switch_set("MTPLX_RS_PRODUCTION_VERIFY").unwrap_or(false);
        if {
            let Path::Block { cache, sampler, .. } = &lane.path else {
                return Err(Error::Request("not a block lane".into()));
            };
            (sampler.is_some() || greedy_whole)
                && !cache.fixed_dense()
                && self.model.fixed_dense_supported()
                && i64::from(cache.offset())
                    .saturating_add(i64::try_from(budget).unwrap_or(i64::MAX))
                    .saturating_add(4)
                    <= i64::from(FIXED_DENSE_KEYS)
        } {
            let Path::Block { cache, .. } = &mut lane.path else {
                return Err(Error::Request("not a block lane".into()));
            };
            self.model.prepare_fixed_dense(cache, FIXED_DENSE_KEYS)?;
        }
        let mut is_depth_probe = false;
        let round_context;
        {
            let Path::Block {
                depth,
                cache,
                depth_control,
                ..
            } = &mut lane.path
            else {
                return Err(Error::Request("not a block lane".into()));
            };
            round_context = usize::try_from(cache.offset()).unwrap_or(usize::MAX);
            if let Some(controller) = depth_control.as_mut() {
                let remaining = budget.saturating_sub(tokens_len);
                let (width, probe) = controller.choose_width(round_context, remaining);
                *depth = width.saturating_sub(1);
                is_depth_probe = probe;
            }
        }
        // As many drafts as the budget can still emit, the context can verify
        // (a round writes `1 + k` rows) and the policy leaves free: `most` is
        // what the round may hold at all, `k` the drafter's cut of it. A
        // copied round may widen past `k` up to the context's room.
        let (k, most) = {
            let Path::Block { depth, cache, .. } = &lane.path else {
                return Err(Error::Request("not a block lane".into()));
            };
            let cached = usize::try_from(cache.offset()).unwrap_or(limit);
            let room = limit.saturating_sub(cached).saturating_sub(1);
            let most = (budget - tokens_len).min(room).min(free.saturating_sub(1));
            ((*depth).min(most), most)
        };
        let drafting = Instant::now();
        let BlockDrafts {
            drafts,
            q_rows,
            copied,
        } = self.block_drafts(lane, k, most)?;
        let verifying = Instant::now();
        let Path::Block {
            stats,
            cache,
            ring,
            anchor,
            sampler,
            depth_control,
            ..
        } = &mut lane.path
        else {
            return Err(Error::Request("not a block lane".into()));
        };
        let (accepted, next, logits) = match sampler.as_mut() {
            None => {
                let (mut targets, accepted, logits) =
                    self.block_verify(*anchor, &drafts, &lane.stop_ids, cache, ring)?;
                if let Some(overlay) = &overlay {
                    // No draft: the width-1 verify ran row 0 alone, the overlaid
                    // position, and still observed the anchor's taps.
                    targets[0] = greedy_overlaid(&logits, overlay)?;
                }
                (accepted, targets[accepted], logits)
            }
            Some(sampler) => {
                let (logits, taps, rows, position) =
                    self.block_forward(*anchor, &drafts, VerifyRows::Free, cache)?;
                // `block_commit` stays outside the chain's span: the greedy arm pays that too.
                let verified = (&logits, drafts.len() + 1);
                let read_at = Instant::now();
                let p_rows =
                    row_laws(sampler, verified, (&*cache, &taps), overlay.as_ref(), stats)?;
                stats.row_read_seconds += read_at.elapsed().as_secs_f64();
                let chain_at = Instant::now();
                let outcome = accept_chain(&drafts, &q_rows, &p_rows, &mut || sampler.uniform());
                stats.chain_seconds += chain_at.elapsed().as_secs_f64();
                let commit_at = Instant::now();
                self.block_commit(outcome.accepted, rows, &taps, position, cache, ring)?;
                stats.commit_seconds += commit_at.elapsed().as_secs_f64();
                (outcome.accepted, outcome.next_token, logits)
            }
        };
        let verify_seconds = verifying.elapsed().as_secs_f64();
        let verified_width = drafts.len() + 1;
        stats.draft_seconds += verifying.duration_since(drafting).as_secs_f64();
        stats.verify_seconds += verify_seconds;
        *stats.verify_width_counts.entry(verified_width).or_insert(0) += 1;
        if copied {
            // A copied round's drafts leave the draft counts out; the trunk
            // forward that verified them still counts.
            stats.verify_calls += 1;
        } else if k > 0 {
            stats.record(k, accepted);
        }
        if !copied && k > 0 {
            if let Some(controller) = depth_control.as_mut() {
                controller.observe(
                    verified_width,
                    accepted,
                    verify_seconds * 1000.0,
                    round_context,
                    is_depth_probe,
                );
            }
        }
        if lane.trace {
            lane.tops.extend(row_top_logits(&logits, accepted)?);
            stats.verify_inputs.push(
                std::iter::once(*anchor)
                    .chain(drafts.iter().copied())
                    .collect(),
            );
        }
        *anchor = next;
        finish_round(lane, &drafts[..accepted], next, on_token);
        if copied && let Path::Block { copy, .. } = &mut lane.path {
            // The drafts actually emitted: a stop id or a cancel can cut the
            // round's accepted drafts short.
            let kept = accepted.min(lane.tokens.len() - tokens_len);
            copy.record(drafts.len(), kept, lane.tokens.len());
        }
        Ok(())
    }

    /// One block round's drafts: the lane's [`PromptCopy`] is asked before the
    /// drafter, and a copied block replaces the drafter's drafts — a sampled
    /// round gives each of them a proposal row that holds that one token with
    /// mass 1.0, which [`accept_chain`] divides by. Without a block the
    /// drafter proposes as it always has, cut to `k`.
    fn block_drafts(&self, lane: &mut Lane, k: usize, most: usize) -> Result<BlockDrafts> {
        let (prompt, tokens) = (&lane.prompt, &lane.tokens);
        let Path::Block {
            copy,
            ring,
            anchor,
            sampler,
            draft_temperature,
            ..
        } = &mut lane.path
        else {
            return Err(Error::Request("not a block lane".into()));
        };
        if let Some(block) = copy.propose(prompt, tokens, k, most) {
            let q_rows = if sampler.is_some() {
                block
                    .iter()
                    .map(|&id| {
                        let id = u32::try_from(id)
                            .map_err(|_| Error::Request(format!("token id {id}")))?;
                        Ok(DraftRow::from_probs(vec![id], vec![1.0]))
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            return Ok(BlockDrafts {
                drafts: block,
                q_rows,
                copied: true,
            });
        }
        if k == 0 {
            return Ok(BlockDrafts {
                drafts: Vec::new(),
                q_rows: Vec::new(),
                copied: false,
            });
        }
        if let Some(sampler) = sampler.as_mut() {
            // `k`, not the drafter's whole block: the proposal is scored for the
            // drafts this round can actually use.
            let (mut drafts, mut q_rows) = self.model.block_propose_sampled(
                ring,
                *anchor,
                k,
                *draft_temperature,
                &mut || sampler.uniform(),
            )?;
            drafts.truncate(k);
            q_rows.truncate(k);
            return Ok(BlockDrafts {
                drafts,
                q_rows,
                copied: false,
            });
        }
        let drafts = self.model.block_propose(ring, *anchor, k)?;
        Ok(BlockDrafts {
            drafts,
            q_rows: Vec::new(),
            copied: false,
        })
    }
}

/// One block round's drafts and how they were made.
struct BlockDrafts {
    /// The drafts the round verifies after its anchor.
    drafts: Vec<i64>,
    /// One proposal row per draft for a sampled round; empty for a greedy one.
    q_rows: Vec<DraftRow>,
    /// Whether the lane's context copy proposed the drafts, not the drafter.
    copied: bool,
}

/// The PLE prefetch lookahead, under Python's name for it:
/// `MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD`, on unless `0`, `false`, `no` or
/// `off`.
fn ple_lookahead() -> bool {
    static LOOKAHEAD: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switch_on("MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD"));
    *LOOKAHEAD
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
                    let _row_stable = (batching == DecodeBatching::RowStable)
                        .then(|| RowStable::enter_with(row_stable_kernels()));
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

/// One MTP lane's round, as its solo round plans it.
struct MtpPlan {
    /// Drafts: the depth, cut to the budget left and the context's room.
    k: usize,
    /// The head cache's rows before the round's drafts.
    cycle_offset: i32,
    /// The round's first token, which the drafts follow.
    primary: i64,
    /// The trunk cache's rows before the round.
    cached: usize,
}

impl Engine {
    /// One MTP round of each of `lanes` (each [`Lane::mtp_batchable`]),
    /// as its solo round runs it, with the forwards shared: each depth's
    /// drafts of the lanes that draft that deep in one head forward, one wait
    /// for every lane's drafts, then one trunk forward verifying every lane,
    /// each lane's rows padded to the longest with its first token. Each lane
    /// then accepts over its own drafts, commits its accepted rows (the
    /// padded ones are dropped) and streams its tokens; `on_token` gets the
    /// lane's index in `lanes`, and `false` cancels it. Under
    /// [`DecodeBatching::RowStable`] the shared forwards are built under
    /// [`RowStable`] (unless `MTPLX_ROW_STABLE_GREEDY_VERIFY` turns greedy
    /// verify row-stable off), so that each lane's tokens are its solo
    /// tokens. With [`DecodeBatching::Interleave`], fewer than two lanes, or
    /// for a lane whose context has no room for the padded rows, the lanes
    /// run their solo rounds.
    ///
    /// A lane whose solo round or commit fails, and every lane of a shared
    /// forward that fails, is in [`RoundOutcome::failed`]: its state is
    /// undefined and its request should fail. The other lanes go on.
    ///
    /// # Errors
    ///
    /// Fails, before any lane runs, for a lane that is not batchable.
    pub fn mtp_round(
        &self,
        lanes: &mut [&mut Lane],
        batching: DecodeBatching,
        on_token: &mut dyn FnMut(usize, i64) -> bool,
    ) -> Result<RoundOutcome> {
        for lane in lanes.iter_mut() {
            lane.steer_next();
        }
        if let Some(lane) = lanes.iter().find(|lane| !lane.mtp_batchable()) {
            return Err(Error::Request(format!(
                "a lane at token {} cannot join an MTP round",
                lane.tokens.len()
            )));
        }
        let limit = self.context_limit();
        let plans = lanes
            .iter()
            .map(|lane| mtp_plan(lane, limit))
            .collect::<Result<Vec<_>>>()?;
        let rows = plans.iter().map(|plan| plan.k + 1).max().unwrap_or(1);
        let together: Vec<usize> = if batching == DecodeBatching::Interleave {
            Vec::new()
        } else {
            (0..lanes.len())
                .filter(|&index| plans[index].cached + rows <= limit)
                .collect()
        };
        let together = if together.len() >= 2 {
            together
        } else {
            Vec::new()
        };
        let mut failed = Vec::new();
        for (index, lane) in lanes.iter_mut().enumerate() {
            if !together.contains(&index)
                && let Err(error) = self.mtp_step(
                    lane,
                    false,
                    &mut |token| on_token(index, token),
                    &mut |_, _| {},
                )
            {
                failed.push((index, error));
            }
        }
        if together.is_empty() {
            return Ok(RoundOutcome {
                batch: usize::from(!lanes.is_empty()),
                failed,
            });
        }
        let mut members: Vec<&mut Lane> = lanes
            .iter_mut()
            .enumerate()
            .filter(|(index, _)| together.contains(index))
            .map(|(_, lane)| &mut **lane)
            .collect();
        let member_plans: Vec<&MtpPlan> = together.iter().map(|&index| &plans[index]).collect();
        match self.mtp_batch(
            &mut members,
            &member_plans,
            batching,
            &mut |member, token| on_token(together[member], token),
        ) {
            Ok(settled) => failed.extend(
                settled
                    .into_iter()
                    .map(|(member, error)| (together[member], error)),
            ),
            Err(error) => {
                let message = error.to_string();
                failed.extend(
                    together
                        .iter()
                        .map(|&index| (index, Error::Request(message.clone()))),
                );
            }
        }
        Ok(RoundOutcome {
            batch: together.len(),
            failed,
        })
    }

    /// The shared part of [`Engine::mtp_round`]: `lanes` with their `plans`,
    /// two or more, every lane with room for the padded rows. Return the
    /// lanes (by index in `lanes`) whose own commit failed.
    ///
    /// # Errors
    ///
    /// Fails when a shared forward fails, before any lane commits.
    fn mtp_batch(
        &self,
        lanes: &mut [&mut Lane],
        plans: &[&MtpPlan],
        batching: DecodeBatching,
        on_token: &mut dyn FnMut(usize, i64) -> bool,
    ) -> Result<Vec<(usize, Error)>> {
        let drafting = Instant::now();
        let drafts = self.batched_drafts(lanes, plans, batching)?;
        let verifying = Instant::now();
        let mut verified = self.batched_verify(lanes, plans, &drafts, batching)?;
        verified.draft_seconds = verifying.duration_since(drafting).as_secs_f64();
        verified.verify_seconds = verifying.elapsed().as_secs_f64();
        let mut failed = Vec::new();
        for (member, (lane, plan)) in lanes.iter_mut().zip(plans).enumerate() {
            if let Err(error) = self.settle(
                lane,
                plan,
                &drafts[member],
                member,
                &verified,
                &mut |token| on_token(member, token),
            ) {
                failed.push((member, error));
            }
        }
        Ok(failed)
    }

    /// The rest of lane `member`'s round after the shared verify, as its
    /// solo round runs it: accept over its drafts, record, commit its
    /// accepted rows, stream.
    fn settle(
        &self,
        lane: &mut Lane,
        plan: &MtpPlan,
        drafts: &[i64],
        member: usize,
        verified: &Verified,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<()> {
        let start = member * verified.rows;
        let targets = verified
            .targets
            .get(start..=start + plan.k)
            .ok_or_else(|| Error::Request("the verify returned too few rows".into()))?;
        let accepted = accept(drafts, targets, &lane.stop_ids);
        let row = i32::try_from(member).map_err(|_| Error::Request("lane index".into()))?;
        let Path::Mtp {
            stats,
            round,
            primary,
            ..
        } = &mut lane.path
        else {
            return Err(Error::Request("not an MTP lane".into()));
        };
        stats.draft_seconds += verified.draft_seconds;
        stats.verify_seconds += verified.verify_seconds;
        if plan.k > 0 {
            stats.record(plan.k, accepted);
        }
        if lane.trace {
            lane.tops.extend(row_top_logits(
                &verified.logits.index(row..row + 1),
                accepted,
            )?);
            stats.verify_inputs.push(
                std::iter::once(plan.primary)
                    .chain(drafts.iter().copied())
                    .collect(),
            );
        }
        round.hidden = verified.hidden.index(row..row + 1);
        self.commit_round(&drafts[..accepted], plan.cycle_offset, plan.k > 0, round)?;
        let next = targets[accepted];
        *primary = next;
        finish_round(lane, &drafts[..accepted], next, on_token);
        Ok(())
    }

    /// Each lane's `k` drafts, depth by depth: the lanes that draft at a
    /// depth share one head forward (a lone one runs its head alone), and
    /// one wait covers every lane's drafts.
    fn batched_drafts(
        &self,
        lanes: &mut [&mut Lane],
        plans: &[&MtpPlan],
        batching: DecodeBatching,
    ) -> Result<Vec<Vec<i64>>> {
        let count = lanes.len();
        // The head's input row and token of each lane, and (the lanes, their
        // drafts `[lanes, 1]`) of each depth.
        let mut chain_hidden = lanes
            .iter()
            .map(|lane| round_of(lane).map(|round| round.hidden.clone()))
            .collect::<Result<Vec<_>>>()?;
        let mut chain_token = plans
            .iter()
            .map(|plan| id_array(&[plan.primary]))
            .collect::<Result<Vec<_>>>()?;
        // A lane that drafts nothing this round still gives its head the
        // round's row, as its solo round does; the wait below covers it.
        for (lane, plan) in lanes.iter_mut().zip(plans) {
            if plan.k == 0 {
                self.head_row(plan.primary, round_of_mut(lane)?)?;
            }
        }
        let mut depths: Vec<(Vec<usize>, Array)> = Vec::new();
        let deepest = plans.iter().map(|plan| plan.k).max().unwrap_or(0);
        for depth in 0..deepest {
            let active: Vec<usize> = (0..count).filter(|&index| plans[index].k > depth).collect();
            let stream = if let [only] = active[..] {
                let round = round_of_mut(lanes[only])?;
                self.model.mtp_forward(
                    &chain_hidden[only],
                    &chain_token[only],
                    &mut round.mtp_cache,
                )?
            } else {
                let pick = |arrays: &[Array]| {
                    concatenate(
                        &active
                            .iter()
                            .map(|&index| &arrays[index])
                            .collect::<Vec<_>>(),
                        0,
                    )
                };
                let (widened, tokens) = (pick(&chain_hidden)?, pick(&chain_token)?);
                let mut caches = lanes
                    .iter_mut()
                    .enumerate()
                    .filter(|(index, _)| active.contains(index))
                    .map(|(_, lane)| round_of_mut(lane).map(|round| &mut round.mtp_cache))
                    .collect::<Result<Vec<_>>>()?;
                let _row_stable = batched_row_stable(batching);
                self.model
                    .mtp_forward_lanes(&widened, &tokens, &mut caches)?
            };
            let drafted = self.model.mtp_pick(&stream)?;
            for (row, &index) in (0i32..).zip(&active) {
                chain_token[index] = drafted.index(row..row + 1);
                chain_hidden[index] = stream.index(row..row + 1);
            }
            depths.push((active, drafted));
        }
        let mut arrays: Vec<&Array> = depths.iter().map(|(_, drafted)| drafted).collect();
        for lane in lanes.iter() {
            arrays.extend(round_of(lane)?.mtp_cache.arrays());
        }
        eval(arrays)?;
        let mut drafts: Vec<Vec<i64>> = vec![Vec::new(); count];
        for (active, drafted) in &depths {
            for (&index, token) in active.iter().zip(host_ids(drafted)) {
                drafts[index].push(token);
            }
        }
        Ok(drafts)
    }

    /// One trunk forward verifying every lane's first token and drafts,
    /// each lane's rows padded to the longest with its first token and
    /// captured for its commit.
    fn batched_verify(
        &self,
        lanes: &mut [&mut Lane],
        plans: &[&MtpPlan],
        drafts: &[Vec<i64>],
        batching: DecodeBatching,
    ) -> Result<Verified> {
        let rows = plans.iter().map(|plan| plan.k + 1).max().unwrap_or(1);
        let verify_rows: Vec<Vec<i64>> = plans
            .iter()
            .zip(drafts)
            .map(|(plan, lane_drafts)| {
                let mut ids = Vec::with_capacity(rows);
                ids.push(plan.primary);
                ids.extend_from_slice(lane_drafts);
                ids.resize(rows, plan.primary);
                ids
            })
            .collect();
        let (logits, hidden) = {
            let mut caches = lanes
                .iter_mut()
                .map(|lane| round_of_mut(lane).map(|round| &mut round.cache))
                .collect::<Result<Vec<_>>>()?;
            for cache in &mut caches {
                cache.set_capture(true);
            }
            let _row_stable = batched_row_stable(batching);
            self.model.verify_lanes(&verify_rows, &mut caches)?
        };
        let targets = argmax_axis(&logits, -1, None)?;
        let mut arrays: Vec<&Array> = vec![&targets, &hidden];
        for lane in lanes.iter() {
            arrays.extend(round_of(lane)?.cache.arrays());
        }
        async_eval(arrays)?;
        targets.eval()?;
        Ok(Verified {
            targets: host_ids(&targets),
            logits,
            hidden,
            rows,
            draft_seconds: 0.0,
            verify_seconds: 0.0,
        })
    }
}

/// The row-stable mode for an MTP round's shared forwards: on under
/// [`DecodeBatching::RowStable`] unless `MTPLX_ROW_STABLE_GREEDY_VERIFY`
/// turns greedy verify row-stable off, as it does for a solo verify.
fn batched_row_stable(batching: DecodeBatching) -> Option<RowStable> {
    if batching == DecodeBatching::RowStable {
        row_stable_verify()
    } else {
        None
    }
}

/// A batched MTP round's shared verify.
struct Verified {
    /// The argmax of every row: `rows` per lane, lane after lane.
    targets: Vec<i64>,
    /// `[lanes, rows, vocab]`.
    logits: Array,
    /// The trunk's stream `[lanes, rows, ..]`, the head's next input.
    hidden: Array,
    /// Each lane's rows, padded: the longest lane's first token and drafts.
    rows: usize,
    /// The shared drafts' and verify's seconds, which every lane waited.
    draft_seconds: f64,
    verify_seconds: f64,
}

/// The round `lane`'s solo round would run now.
fn mtp_plan(lane: &Lane, limit: usize) -> Result<MtpPlan> {
    let round = round_of(lane)?;
    let Path::Mtp { depth, primary, .. } = &lane.path else {
        return Err(Error::Request("not an MTP lane".into()));
    };
    let cached = usize::try_from(round.cache.offset()).unwrap_or(limit);
    let room = limit.saturating_sub(cached).saturating_sub(1);
    Ok(MtpPlan {
        k: (*depth)
            .min(lane.budget.saturating_sub(lane.tokens.len()))
            .min(room)
            .min(lane.free().saturating_sub(1)),
        cycle_offset: round.mtp_cache.offset(),
        primary: *primary,
        cached,
    })
}

/// A checkpoint of the trunk right after a prefill chunk, with the chunk's
/// last hidden row on an MTP lane. `exact` says whether the state is a cold
/// prefill's; `ran`, how the prefill that produced it chunked.
fn checkpoint_of(path: &Path, exact: bool, ran: RanPlan) -> Result<Saved> {
    Ok(match path {
        Path::Score { .. } => return Err(Error::Request("a scoring lane".into())),
        Path::OneToken { cache, .. } | Path::Block { cache, .. } => Saved {
            checkpoint: cache.checkpoint()?,
            hidden: None,
            exact,
            ran,
        },
        Path::Mtp {
            round, body_hidden, ..
        } => {
            let hidden = body_hidden
                .last()
                .ok_or_else(|| Error::Request("a prefill chunk without hidden rows".into()))?;
            Saved {
                checkpoint: round.cache.checkpoint()?,
                hidden: Some(own_last_row(hidden)?),
                exact,
                ran,
            }
        }
    })
}

/// A checkpoint at the end of a finished lane's cache, for an inexact
/// restore of the next turn: the cache holds every committed token but the
/// last (all of them when a speculative round accepted the stop id). `None`
/// when it holds no row or more rows than `committed`, when an MTP lane's
/// head lacks the rows before the end or its hidden row, when a block lane's
/// ring lacks the rows up to the end, or when MLX fails.
fn turn_end_of(path: &Path, committed: usize) -> Option<Saved> {
    let (trunk, hidden) = match path {
        Path::Score { .. } => return None,
        Path::OneToken { cache, .. } => (cache, None),
        Path::Block { cache, ring, .. } => {
            if ring.end() < cache.offset() {
                return None;
            }
            (cache, None)
        }
        Path::Mtp { round, .. } => {
            if round.mtp_cache.offset() + 1 < round.cache.offset()
                || round.hidden.shape().get(1).copied().unwrap_or(0) < 1
            {
                return None;
            }
            (&round.cache, Some(own_last_row(&round.hidden).ok()?))
        }
    };
    let end = usize::try_from(trunk.offset()).ok()?;
    if end == 0 || end > committed {
        return None;
    }
    Some(Saved {
        checkpoint: trunk.checkpoint().ok()?,
        hidden,
        exact: false,
        // A turn's end is never an exact restore; the default plan keeps
        // its restore layout as it is today.
        ran: RanPlan::default(),
    })
}

/// The last row of `hidden` in a buffer of its own: a slice shares its
/// parent's buffer, so a checkpoint holding one would keep the chunk's whole
/// hidden states alive. `x * 1` is exact, signed zeros included.
fn own_last_row(hidden: &Array) -> Result<Array> {
    let rows = hidden.shape()[1];
    let row = hidden.index((.., rows - 1.., ..));
    let one = Array::from_f32(1.0).as_dtype(row.dtype())?;
    let owned = multiply(&row, &one)?;
    owned.eval()?;
    Ok(owned)
}

fn round_of(lane: &Lane) -> Result<&RoundState> {
    match &lane.path {
        Path::Mtp { round, .. } => Ok(round),
        _ => Err(Error::Request("not an MTP lane".into())),
    }
}

fn round_of_mut(lane: &mut Lane) -> Result<&mut RoundState> {
    match &mut lane.path {
        Path::Mtp { round, .. } => Ok(round),
        _ => Err(Error::Request("not an MTP lane".into())),
    }
}

/// Take a one-token lane's logits in flight and sample its next token, as
/// [`Engine::one_token_round`] does for each lane: `(token, stop, full)`.
fn sample_lane(lane: &mut Lane) -> Result<(i64, bool, bool)> {
    // A pick belongs to the logits its forward gave. The round's own forward gives none, so one kept here would
    // choose the lane's token at the next step it takes alone.
    lane.pick = None;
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
    let (_, overlay) = steer_at(&mut lane.policy, &mut lane.steered, &lane.tokens);
    let token = sampler.sample_with(&current, overlay.as_ref())?;
    if let Some(first) = first_logprobs_at(lane.logprobs, &lane.tokens, &current, token)? {
        lane.first_logprobs = Some(first);
    }
    lane.tokens.push(token);
    lane.first_token_at.get_or_insert_with(Instant::now);
    let stop = lane.stop_ids.contains(&token);
    let full = lane.tokens.len() >= lane.budget;
    Ok((token, stop, full))
}

/// The policy's answer for position `tokens.len()`, asked at most once a
/// position (`steered` keeps the last answer and its position), as
/// `(free, overlay)`: `free` counts the positions from this one that need
/// no overlay (`usize::MAX` without a policy, which is then never called;
/// at least 1 after `Free`), and `overlay` is this position's when it needs
/// one (then `free` is 0).
fn steer_at(
    policy: &mut Option<Box<dyn TokenPolicy>>,
    steered: &mut Option<(usize, Steer)>,
    tokens: &[i64],
) -> (usize, Option<Overlay>) {
    let Some(policy) = policy.as_mut() else {
        return (usize::MAX, None);
    };
    let at = tokens.len();
    let answer = match steered.take() {
        Some((position, answer)) if position == at => answer,
        _ => policy.steer(tokens),
    };
    let steering = match &answer {
        Steer::Free(n) => ((*n).max(1), None),
        Steer::Overlay(overlay) => (0, Some(overlay.clone())),
    };
    *steered = Some((at, answer));
    steering
}

/// At a lane's first sample (`tokens` still empty), the logprobs of `token`
/// in the row it came from, when the request asked for them (`top_k`); only
/// then is the row read back. It takes the lane's fields, not the lane, so a
/// caller can hold its path's cache meanwhile.
fn first_logprobs_at(
    top_k: Option<usize>,
    tokens: &[i64],
    row: &Array,
    token: i64,
) -> Result<Option<FirstLogprobs>> {
    match top_k {
        Some(top_k) if tokens.is_empty() => first_logprobs(row, top_k, token).map(Some),
        _ => Ok(None),
    }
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

    use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
    use mtplx_mlx::mlx_rs::{Array, Dtype, memory};
    use mtplx_bank::spans::PrefillWidth;

    use super::{
        ContextCopy, DecodeBatching, Lane, LaneMode, Path, prefill_whole_prompt, steer_at,
        turn_end_of,
    };
    use crate::mtp::VerifyRows;
    use crate::policy::{Overlay, Steer, TokenPolicy};
    use crate::score::{PromptScores, ScoredRow, score_chunk};
    use crate::{Engine, Sampler, SamplingParams};

    /// Held by each real-model test, so two never load the model at once.
    static ONE_MODEL: Mutex<()> = Mutex::new(());

    fn one_model() -> MutexGuard<'static, ()> {
        ONE_MODEL.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pack the real-model tests load: `MTPLX_PARITY_PACK`, else the
    /// default Qwen4 pack.
    fn pack() -> PathBuf {
        std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            PathBuf::from,
        )
    }

    /// The model for a real-model test, with the memory caps a served copy
    /// gets (`MTPLX_MEMORY_LIMIT_BYTES`, `MTPLX_WIRED_LIMIT_BYTES`) set first.
    fn load_engine() -> Engine {
        let _caps = crate::memory::apply();
        Engine::load(&pack()).expect("the model loads")
    }

    /// The wide grant is production's full-prompt block prefill: a cold block
    /// lane includes its last token, while a restored lane, a base-width
    /// request and a non-block lane keep the old split.
    #[test]
    fn wide_grants_prefill_the_whole_prompt_on_cold_block_lanes() {
        let base = PrefillWidth::default();
        let wide = PrefillWidth {
            chunk: 4096,
            pinned: true,
            coalesce: base.coalesce,
        };
        let block = LaneMode::Block {
            width: 8,
            sampler: None,
            draft_temperature: 1.0,
        };
        assert!(prefill_whole_prompt(&block, false, wide, base, false));
        assert!(!prefill_whole_prompt(&block, false, base, base, false));
        assert!(!prefill_whole_prompt(&block, true, wide, base, false));
        assert!(!prefill_whole_prompt(
            &LaneMode::Score(1),
            false,
            wide,
            base,
            false
        ));
        assert!(prefill_whole_prompt(&block, false, base, base, true));
    }

    /// How many rows the head's cache trails the trunk's on an MTP lane.
    fn head_lag(lane: &Lane) -> i32 {
        let Path::Mtp { round, .. } = &lane.path else {
            panic!("not an MTP lane");
        };
        round.cache.offset() - round.mtp_cache.offset()
    }

    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_round_that_drafts_nothing_keeps_the_head_one_row_behind() {
        let _one = one_model();
        let mut engine = load_engine();
        engine.enable_mtp().expect("the head loads");
        let prompt: Vec<i64> = (1_000..1_040).collect();
        let stops = BTreeSet::new();
        let mut lane = engine
            .start_lane(&prompt, 16, stops.clone(), false, LaneMode::Mtp(3))
            .expect("a lane");
        let mut sink = |_| true;
        let mut observe = |_: &str, _: &Array| {};
        while lane.generated() == 0 {
            engine
                .lane_step(&mut lane, &mut sink, &mut observe)
                .expect("a step");
        }
        assert_eq!(head_lag(&lane), 1, "after the first token");
        // A round with no draft, as at the context's end or before an
        // overlaid position.
        let next = {
            let Path::Mtp { round, primary, .. } = &mut lane.path else {
                panic!("not an MTP lane");
            };
            let cycle = round.mtp_cache.offset();
            let drafts = engine.draft(*primary, 0, round).expect("no draft");
            assert!(drafts.is_empty());
            let (targets, accepted, _) = engine
                .verify(*primary, &drafts, &stops, round, &mut observe)
                .expect("a verify");
            engine
                .commit_round(&[], cycle, false, round)
                .expect("a commit");
            *primary = targets[accepted];
            targets[accepted]
        };
        lane.tokens.push(next);
        assert_eq!(head_lag(&lane), 1, "after a round with no draft");
        engine
            .lane_step(&mut lane, &mut sink, &mut observe)
            .expect("a drafting round");
        assert_eq!(head_lag(&lane), 1, "after a drafting round");
        let committed = lane.prompt.len() + lane.tokens.len();
        assert!(
            turn_end_of(&lane.path, committed).is_some(),
            "the bank can publish the turn's end"
        );
    }

    /// Frees the first two positions, then forces id 9, recording the
    /// position of each call.
    struct Stub(Arc<Mutex<Vec<usize>>>);

    impl TokenPolicy for Stub {
        fn steer(&mut self, tokens: &[i64]) -> Steer {
            self.0.lock().unwrap().push(tokens.len());
            if tokens.len() < 2 {
                Steer::Free(2 - tokens.len())
            } else {
                Steer::Overlay(Overlay(vec![(9, -1e9)]))
            }
        }
    }

    #[test]
    fn a_policy_answers_once_per_position() {
        assert_eq!(
            steer_at(&mut None, &mut None, &[1, 2, 3]),
            (usize::MAX, None)
        );
        let calls = Arc::new(Mutex::new(Vec::new()));
        let mut policy: Option<Box<dyn TokenPolicy>> = Some(Box::new(Stub(Arc::clone(&calls))));
        let mut steered = None;
        let mut tokens = Vec::new();
        let mut answers = Vec::new();
        for token in 0..4 {
            // Asked twice for one position, as a decode step and its lane
            // ask: the policy answers once.
            steer_at(&mut policy, &mut steered, &tokens);
            answers.push(steer_at(&mut policy, &mut steered, &tokens));
            tokens.push(token);
        }
        let force = Some(Overlay(vec![(9, -1e9)]));
        assert_eq!(
            answers,
            [(2, None), (1, None), (0, force.clone()), (0, force)]
        );
        assert_eq!(*calls.lock().unwrap(), [0, 1, 2, 3]);
    }

    /// MTP rounds of up to three drafts for a sampled request of `params`.
    fn drafted(params: SamplingParams) -> LaneMode {
        LaneMode::MtpSampled {
            depth: 3,
            sampler: Sampler::new(params),
            draft_temperature: 1.0,
        }
    }

    /// The same request in rounds of the block drafter.
    fn block_drafted(params: SamplingParams) -> LaneMode {
        LaneMode::Block {
            width: 4,
            sampler: Some(Sampler::new(params)),
            draft_temperature: 1.0,
        }
    }

    /// With one survivor a row, no coin can change a token: a sampled
    /// request's rounds give the greedy tokens, whatever is drafted.
    /// An overlaid position runs alone and keeps its overlay.
    ///
    /// The rows are held to one-token decode's: a sampled round's own
    /// ([`VerifyRows::Free`]) round differently, which turns near ties over.
    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_sampled_drafted_lane_with_one_survivor_a_row_is_the_greedy_lane() {
        let _one = one_model();
        let _rows = VerifyRows::OneRow.enter();
        let mut engine = load_engine();
        engine.enable_mtp().expect("the head loads");
        engine.enable_block_drafter().expect("the drafter loads");
        let prompt: Vec<i64> = (2_000..2_032).collect();
        let forced = vec![
            (0, Overlay(vec![(4_242, -1e4)])),
            (7, Overlay(vec![(1_234, -1e4)])),
        ];
        for overlays in [Vec::new(), forced] {
            let policy = scripted(overlays);
            let greedy = run(
                &engine,
                lane(&engine, &prompt, LaneMode::Mtp(3), Some(&policy)),
            );
            let plain = LaneMode::OneToken(Sampler::new(SamplingParams::greedy()));
            assert_eq!(
                run(&engine, lane(&engine, &prompt, plain, Some(&policy))),
                greedy
            );
            for seed in 1..4 {
                let one = SamplingParams {
                    temperature: 0.7,
                    top_p: 0.95,
                    top_k: 1,
                    seed: Some(seed),
                };
                for mode in [drafted, block_drafted] {
                    let sampled = lane(&engine, &prompt, mode(one), Some(&policy));
                    assert_eq!(run(&engine, sampled), greedy, "seed {seed}");
                }
            }
        }
    }

    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_sampled_mtp_lane_draws_from_the_one_token_distribution() {
        let _one = one_model();
        let mut engine = load_engine();
        engine.enable_mtp().expect("the head loads");
        draws_from_the_one_token_distribution(&engine, drafted);
    }

    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_sampled_block_lane_draws_from_the_one_token_distribution() {
        let _one = one_model();
        let mut engine = load_engine();
        engine.enable_block_drafter().expect("the drafter loads");
        draws_from_the_one_token_distribution(&engine, block_drafted);
    }

    /// Sampled rounds draw from the same distribution as one-token
    /// decode: the counts of the three-token continuations of one prompt over
    /// many seeds, compared with a two-sample chi-square. A proposal row that
    /// is not the one its token was drawn from shows here and nowhere else.
    ///
    /// The rows are held to one-token decode's here too: a near tie at the
    /// top-k's edge, turned over by rounding, trades one survivor for another,
    /// and 4,000 draws a side saw that and nothing else.
    fn draws_from_the_one_token_distribution(
        engine: &Engine,
        rounds: fn(SamplingParams) -> LaneMode,
    ) {
        use std::collections::BTreeMap;
        const RUNS: u64 = 500;
        let _rows = VerifyRows::OneRow.enter();
        let prompt: Vec<i64> = (2_000..2_008).collect();
        let mut seen: BTreeMap<Vec<i64>, [f64; 2]> = BTreeMap::new();
        let mut accepted = 0;
        for run in 0..RUNS {
            for (arm, seed) in [(0, run), (1, RUNS + run)] {
                let params = SamplingParams {
                    temperature: 1.0,
                    top_p: 0.95,
                    top_k: 3,
                    seed: Some(seed),
                };
                let mode = if arm == 0 {
                    LaneMode::OneToken(Sampler::new(params))
                } else {
                    rounds(params)
                };
                let mut lane = engine
                    .start_lane(&prompt, 3, BTreeSet::new(), false, mode)
                    .expect("a lane");
                engine
                    .run_lane(&mut lane, &mut |_| true, &mut |_, _| {})
                    .expect("the lane runs");
                let generation = lane.into_generation();
                accepted += generation
                    .speculation
                    .map_or(0, |stats| stats.accepted_drafts);
                seen.entry(generation.tokens).or_default()[arm] += 1.0;
            }
        }
        // Continuations too rare for the statistic share one cell.
        let mut cells = vec![[0.0; 2]];
        for counts in seen.values() {
            if counts[0] + counts[1] >= 10.0 {
                cells.push(*counts);
            } else {
                cells[0][0] += counts[0];
                cells[0][1] += counts[1];
            }
        }
        cells.retain(|cell| cell[0] + cell[1] > 0.0);
        let statistic: f64 = cells
            .iter()
            .map(|[plain, drafted]| (plain - drafted).powi(2) / (plain + drafted))
            .sum();
        let freedom = f64::from(u32::try_from(cells.len() - 1).expect("cells"));
        println!("chi-square {statistic:.1} over {freedom} degrees, {accepted} drafts accepted");
        assert!(freedom >= 5.0, "the continuations hardly vary");
        if accepted == 0 {
            // A few layers of a trunk agree with the head on nothing.
            println!("no draft was accepted: this pack tests rejections only");
        }
        // Five standard deviations above the statistic's mean.
        assert!(statistic < freedom + 5.0 * (2.0 * freedom).sqrt());
    }

    /// A sampled round's rows are computed together, but each reads only what
    /// comes before it: the anchor's row is the same whatever is drafted.
    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_free_row_does_not_read_the_drafts_after_it() {
        let _one = one_model();
        let mut engine = load_engine();
        engine.enable_block_drafter().expect("the drafter loads");
        let row = |drafts: &[i64]| -> Vec<f32> {
            let mut cache = engine.model().new_cache();
            engine
                .model()
                .forward(&[(2_000..2_040).collect()], &mut cache, None)
                .expect("a prefill");
            let (logits, ..) = engine
                .block_forward(77, drafts, VerifyRows::Free, &mut cache)
                .expect("a verify");
            let first = logits
                .index((0, 0, ..))
                .as_dtype(Dtype::Float32)
                .expect("a row");
            first.eval().expect("the row");
            first.as_slice().to_vec()
        };
        for drafts in [[5, 6, 7], [90_000, 5, 400]] {
            assert_eq!(row(&[7, 9, 11]), row(&drafts), "{drafts:?}");
        }
        assert_eq!(row(&[5]), row(&[90_000]));
    }

    /// A lane that goes from steps of its own to shared rounds and back gives
    /// the tokens it gives alone, wherever it changes over.
    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_lane_that_leaves_a_batch_gives_its_own_tokens() {
        let _one = one_model();
        let engine = load_engine();
        let greedy = || LaneMode::OneToken(Sampler::new(SamplingParams::greedy()));
        let prompts: Vec<Vec<i64>> = vec![(2_000..2_032).collect(), (3_000..3_020).collect()];
        let alone: Vec<Vec<i64>> = prompts
            .iter()
            .map(|prompt| run(&engine, lane(&engine, prompt, greedy(), None)))
            .collect();
        let mut lanes: Vec<Lane> = prompts
            .iter()
            .map(|prompt| lane(&engine, prompt, greedy(), None))
            .collect();
        for lane in &mut lanes {
            while !lane.batchable() {
                engine
                    .lane_step(lane, &mut |_| true, &mut |_, _| {})
                    .expect("a step");
            }
        }
        for turn in 0..6 {
            if turn % 2 == 0 {
                for _ in 0..3 {
                    let mut both: Vec<&mut Lane> = lanes.iter_mut().collect();
                    let outcome = engine
                        .one_token_round(&mut both, DecodeBatching::default(), &mut |_, _| true)
                        .expect("a round");
                    assert!(outcome.failed.is_empty());
                }
            } else {
                for lane in &mut lanes {
                    engine
                        .lane_step(lane, &mut |_| true, &mut |_, _| {})
                        .expect("a step");
                }
            }
        }
        for (lane, alone) in lanes.iter().zip(&alone) {
            assert_eq!(lane.tokens, alone[..lane.tokens.len()]);
        }
    }

    /// Forces and bans ids at given positions, leaving the rest free, and
    /// records the position of each call.
    struct Scripted {
        overlays: Vec<(usize, Overlay)>,
        calls: Vec<usize>,
    }

    impl TokenPolicy for Scripted {
        fn steer(&mut self, tokens: &[i64]) -> Steer {
            let at = tokens.len();
            self.calls.push(at);
            if let Some((_, overlay)) = self.overlays.iter().find(|(p, _)| *p == at) {
                return Steer::Overlay(overlay.clone());
            }
            let next = self
                .overlays
                .iter()
                .map(|(p, _)| *p)
                .filter(|&p| p > at)
                .min();
            Steer::Free(next.map_or(usize::MAX, |p| p - at))
        }
    }

    /// A policy shared with the test, so its calls can be read after the
    /// lane drops it.
    struct Shared(Arc<Mutex<Scripted>>);

    impl TokenPolicy for Shared {
        fn steer(&mut self, tokens: &[i64]) -> Steer {
            self.0.lock().unwrap().steer(tokens)
        }
    }

    /// A greedy lane of `mode` over `prompt`, with `policy`.
    fn lane(
        engine: &Engine,
        prompt: &[i64],
        mode: LaneMode,
        policy: Option<&Arc<Mutex<Scripted>>>,
    ) -> Lane {
        engine
            .start_lane(prompt, 48, BTreeSet::new(), false, mode)
            .expect("a lane")
            .with_policy(policy.map(|p| Box::new(Shared(Arc::clone(p))) as Box<dyn TokenPolicy>))
    }

    /// The tokens of `lane`, run alone to its end.
    fn run(engine: &Engine, mut lane: Lane) -> Vec<i64> {
        engine
            .run_lane(&mut lane, &mut |_| true, &mut |_, _| {})
            .expect("the lane runs");
        lane.tokens
    }

    fn scripted(overlays: Vec<(usize, Overlay)>) -> Arc<Mutex<Scripted>> {
        Arc::new(Mutex::new(Scripted {
            overlays,
            calls: Vec::new(),
        }))
    }

    /// Each overlaid position was asked exactly once.
    fn asked_once(policy: &Arc<Mutex<Scripted>>) {
        let policy = policy.lock().unwrap();
        for (position, _) in &policy.overlays {
            let asked = policy.calls.iter().filter(|&&p| p == *position).count();
            assert_eq!(asked, 1, "position {position} asked {asked} times");
        }
    }

    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_policy_gives_every_greedy_lane_the_one_token_tokens() {
        let _one = one_model();
        let mut engine = load_engine();
        engine.enable_mtp().expect("the head loads");
        engine.enable_block_drafter().expect("the drafter loads");
        let greedy = || LaneMode::OneToken(Sampler::new(SamplingParams::greedy()));
        let prompt: Vec<i64> = (2_000..2_064).collect();

        // No policy: MTP and block lanes match the one-token lane, as before.
        let plain = run(&engine, lane(&engine, &prompt, greedy(), None));
        assert_eq!(
            run(&engine, lane(&engine, &prompt, LaneMode::Mtp(3), None)),
            plain
        );
        assert_eq!(
            run(
                &engine,
                lane(&engine, &prompt, LaneMode::block_greedy(8), None),
            ),
            plain
        );

        // Force a token at the first position and at 7, and ban, at 20, the
        // token the forced run picks there.
        let forced = vec![
            (0, Overlay(vec![(4_242, -1e4)])),
            (7, Overlay(vec![(1_234, -1e4)])),
        ];
        let first = run(
            &engine,
            lane(&engine, &prompt, greedy(), Some(&scripted(forced.clone()))),
        );
        assert_eq!((first[0], first[7]), (4_242, 1_234));
        let mut overlays = forced;
        overlays.push((20, Overlay(vec![(first[20], 1e4)])));
        let reference = scripted(overlays.clone());
        let expected = run(&engine, lane(&engine, &prompt, greedy(), Some(&reference)));
        assert_ne!(expected[20], first[20], "the ban changed position 20");
        asked_once(&reference);

        for mode in [LaneMode::Mtp(3), LaneMode::block_greedy(8)] {
            let policy = scripted(overlays.clone());
            assert_eq!(
                run(&engine, lane(&engine, &prompt, mode, Some(&policy))),
                expected
            );
            asked_once(&policy);
        }

        // Two MTP lanes stepped as the handle steps them: batched while both
        // are free, the overlaid one alone.
        let policies = [scripted(overlays.clone()), scripted(Vec::new())];
        let mut lanes = [
            lane(&engine, &prompt, LaneMode::Mtp(3), Some(&policies[0])),
            lane(&engine, &prompt, LaneMode::Mtp(3), Some(&policies[1])),
        ];
        let mut batched = 0;
        while lanes.iter().any(|lane| lane.finished().is_none()) {
            for lane in &mut lanes {
                lane.steer_next();
            }
            let both = lanes.iter().all(Lane::mtp_batchable);
            if both {
                let [a, b] = &mut lanes;
                let outcome = engine
                    .mtp_round(&mut [a, b], DecodeBatching::RowStable, &mut |_, _| true)
                    .expect("a batched round");
                assert!(outcome.failed.is_empty(), "{:?}", outcome.failed);
                assert_eq!(outcome.batch, 2, "both lanes shared the round");
                batched += 1;
            } else {
                for lane in lanes.iter_mut().filter(|lane| lane.finished().is_none()) {
                    engine
                        .lane_step(lane, &mut |_| true, &mut |_, _| {})
                        .expect("a step");
                }
            }
        }
        assert!(batched > 0, "some rounds ran batched");
        let [a, b] = lanes;
        assert_eq!(a.tokens, expected);
        assert_eq!(b.tokens, plain);
        asked_once(&policies[0]);
    }

    /// A copying block lane gives the one-token lane's tokens: a copied block
    /// verifies to the tokens the greedy lane draws anyway, at widths 4 and 8,
    /// with the copies on and off.
    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn a_copying_block_lane_gives_the_one_token_tokens() {
        let _one = one_model();
        let mut engine = load_engine();
        engine.enable_block_drafter().expect("the drafter loads");
        let seed: Vec<i64> = (0..60).map(|i| 2_000 + (i * 37) % 911).collect();
        let prompt: Vec<i64> = seed.iter().cycle().take(300).copied().collect();
        let generation = |mode: LaneMode, copy: Option<ContextCopy>| {
            let mut lane = engine
                .start_lane(&prompt, 160, BTreeSet::new(), false, mode)
                .expect("a lane");
            if let Some(copy) = copy {
                lane = lane.with_context_copy(copy);
            }
            engine
                .run_lane(&mut lane, &mut |_| true, &mut |_, _| {})
                .expect("the lane runs");
            lane.into_generation()
        };
        let plain = generation(
            LaneMode::OneToken(Sampler::new(SamplingParams::greedy())),
            None,
        );
        for width in [4, 8] {
            let copied = generation(LaneMode::block_greedy(width), Some(ContextCopy::On));
            assert_eq!(copied.tokens, plain.tokens, "width {width}");
            let stats = copied.speculation.expect("a block lane has stats");
            assert!(
                stats.context_copy.is_some_and(|copy| copy.rounds > 0),
                "width {width} copied some rounds"
            );
            let off = generation(LaneMode::block_greedy(width), Some(ContextCopy::Off));
            assert_eq!(off.tokens, plain.tokens, "width {width}");
            assert!(
                off.speculation.expect("stats").context_copy.is_none(),
                "width {width} reports no copies"
            );
        }
    }

    /// A prompt of `n` ordinary ids, the same every run.
    fn prompt_of(n: usize) -> Vec<i64> {
        (0..n)
            .map(|i| 1_000 + i64::try_from((i * 7_919 + 13) % 90_000).unwrap_or(0))
            .collect()
    }

    /// The peak MLX memory above what was active before `run`, and its
    /// result.
    fn peak_of<T>(run: impl FnOnce() -> T) -> (T, usize) {
        memory::clear_cache().unwrap();
        memory::reset_peak_memory().unwrap();
        let before = memory::active_memory().unwrap();
        let result = run();
        let peak = memory::peak_memory().unwrap().saturating_sub(before);
        (result, peak)
    }

    /// A scoring lane's scores for `prompt` at `top_k`.
    fn scored(engine: &Engine, prompt: &[i64], top_k: usize) -> PromptScores {
        let mut lane = engine
            .start_lane(prompt, 1, BTreeSet::new(), false, LaneMode::Score(top_k))
            .expect("a scoring lane");
        engine
            .run_lane(&mut lane, &mut |_| true, &mut |_, _| {})
            .expect("the lane scores");
        *lane
            .into_generation()
            .prompt_scores
            .expect("a lane that ran every chunk has scores")
    }

    /// How far `rows` are from `reference`: the largest and the mean
    /// difference of the target logprobs, the share of rows whose top id
    /// agrees, and the largest difference of a top entry both rows hold.
    fn distance(rows: &[ScoredRow], reference: &[ScoredRow]) -> (f32, f32, f32, f32) {
        assert_eq!(rows.len(), reference.len());
        let (mut max, mut sum, mut agree, mut top_max) = (0_f32, 0_f32, 0_u32, 0_f32);
        for (row, want) in rows.iter().zip(reference) {
            let gap = (row.logprob - want.logprob).abs();
            max = max.max(gap);
            sum += gap;
            if row.top.first().map(|t| t.0) == want.top.first().map(|t| t.0) {
                agree += 1;
            }
            for (id, value) in &row.top {
                if let Some((_, other)) = want.top.iter().find(|(o, _)| o == id) {
                    top_max = top_max.max((value - other).abs());
                }
            }
        }
        let count = u16::try_from(rows.len()).map_or(f32::MAX, f32::from);
        (
            max,
            sum / count,
            f32::from(u16::try_from(agree).unwrap_or(0)) / count,
            top_max,
        )
    }

    /// `prompt`'s scores from the forwards a scoring lane runs, called here
    /// directly: its chunks in turn on one cache, each evaluated before the
    /// next and scored by the same reduction.
    fn chunk_forward_rows(engine: &Engine, prompt: &[i64], top_k: usize) -> Vec<ScoredRow> {
        let mut cache = engine.model.new_cache();
        let mut rows = Vec::new();
        for start in (0..prompt.len()).step_by(crate::PROMPT_SCORING_CHUNK_ROWS) {
            let end = (start + crate::PROMPT_SCORING_CHUNK_ROWS).min(prompt.len());
            let logits = engine
                .model
                .forward_observed(
                    &[prompt[start..end].to_vec()],
                    &mut cache,
                    Some(i32::try_from(end - start).unwrap()),
                    &mut |_, _| {},
                )
                .expect("a chunk's forward")
                .expect("its logits");
            cache.async_eval_with([&logits]).expect("the chunk runs");
            let last = end.min(prompt.len() - 1);
            rows.extend(
                score_chunk(&logits, &prompt[start + 1..=last], top_k).expect("the chunk's rows"),
            );
        }
        rows
    }

    /// `prompt`'s scores from one forward over the whole prompt.
    fn one_forward_rows(engine: &Engine, prompt: &[i64], top_k: usize) -> Vec<ScoredRow> {
        let mut cache = engine.model.new_cache();
        let logits = engine
            .model
            .forward_observed(
                &[prompt.to_vec()],
                &mut cache,
                Some(i32::try_from(prompt.len()).unwrap()),
                &mut |_, _| {},
            )
            .expect("one forward")
            .expect("its logits");
        score_chunk(&logits, &prompt[1..], top_k).expect("the rows")
    }

    #[test]
    #[ignore = "loads the Qwen4 model: run by hand on MP-M5 under the model-load lock"]
    fn the_score_lane_matches_its_chunk_forwards_and_holds_one_chunk() {
        let _one = one_model();
        let engine = load_engine();

        // 600 positions score in chunks of 256, 256 and 88. The same three
        // forwards called directly on one cache are the reference, so the
        // lane's rows equal theirs bit for bit.
        let prompt = prompt_of(600);
        let lane = scored(&engine, &prompt, 8);
        assert_eq!(lane.rows.len(), 599);
        assert_eq!(lane.chunk_rows, 256);
        let reference = chunk_forward_rows(&engine, &prompt, 8);
        let (max, mean, agree, top_max) = distance(&lane.rows, &reference);
        assert!(
            lane.rows == reference,
            "the lane scores as its chunks' forwards do: target logprob max {max} mean {mean}, \
             top-1 agreement {agree}, shared top entries max {top_max}"
        );
        // One forward over the whole prompt is no oracle on this model: its
        // 600 rows and the chunks' 256, 256 and 88 take different GDN
        // recurrence lanes and GEMM shapes, and rounding-size differences
        // move a synthetic prompt's scores past any fixed bound (the KL gate
        // past the first chunk, plan phase 5). Reported, not gated, chunk by
        // chunk: a state lost at a chunk boundary would leave the later
        // chunks far from it and the first close.
        let whole = one_forward_rows(&engine, &prompt, 8);
        for (chunk, rows) in [(1, 0..256), (2, 256..512), (3, 512..599)] {
            let (max, mean, agree, top_max) = distance(&lane.rows[rows.clone()], &whole[rows]);
            eprintln!(
                "chunk {chunk} vs one forward (reported): target logprob max {max:.5} mean {mean:.6}, top-1 agreement {agree:.4}, shared top entries max {top_max:.5}"
            );
        }
        for (row, at) in lane.rows.iter().zip(1..) {
            assert_eq!(row.top.len(), 8, "row {at}");
            assert!(
                row.top.windows(2).all(|w| w[0].1 >= w[1].1),
                "row {at} sorted"
            );
        }

        // 8,192 positions at K = 128 cross the 2,048-row attention boundary
        // and peak no higher than a plain prefill of the same prompt plus
        // 0.8 GB: never the 8 GB of the whole prompt's f32 logits.
        let long = prompt_of(8_192);
        let (prefill, prefill_peak) = peak_of(|| {
            let mut lane = engine
                .start_lane(
                    &long,
                    1,
                    BTreeSet::new(),
                    false,
                    LaneMode::OneToken(Sampler::new(SamplingParams::greedy())),
                )
                .expect("a lane");
            engine
                .run_lane(&mut lane, &mut |_| true, &mut |_, _| {})
                .expect("the prefill");
            lane.tokens
        });
        assert_eq!(prefill.len(), 1);
        let (long_scores, score_peak) = peak_of(|| scored(&engine, &long, 128));
        eprintln!(
            "8192 rows at K 128: score peak {score_peak} bytes, prefill peak {prefill_peak} bytes, {:.1} s",
            long_scores.seconds
        );
        assert_eq!(long_scores.rows.len(), 8_191);
        assert!(long_scores.rows.iter().all(|row| row.top.len() == 128));
        assert!(
            long_scores
                .rows
                .iter()
                .all(|row| row.logprob.is_finite() && row.logprob <= 0.0),
            "every target logprob is a log probability"
        );
        assert!(
            score_peak <= prefill_peak + 800_000_000,
            "scoring peaked {score_peak} bytes against the prefill's {prefill_peak}"
        );
    }
}
