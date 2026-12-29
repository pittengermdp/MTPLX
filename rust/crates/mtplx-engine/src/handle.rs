//! The engine's owner thread and the handle other threads talk to it through.
//!
//! The thread serves up to [`SchedulerConfig::max_lanes`] requests at once:
//! each holds a [`Lane`], and between steps the thread takes new requests,
//! drops cancelled ones and asks the [`Policy`] what to run next (one prefill
//! chunk of one lane, or one step of every decoding lane), as Python's V3
//! scheduler interleaves its lanes. Each lane runs the forwards its request
//! would run alone, so its tokens are its solo tokens.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use mtplx_api::constrained::ConstraintSpec;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokenizers::Tokenizer;

use mtplx_mlx::mlx_rs;
use mtplx_vision::keys::image_safe_restore_len;

use crate::bank::{
    Bank, BankOptions, BankReport, BankStats, BankTrimReason, CommitCeiling, LastLookup, Needs,
    RamCleared, SessionKey, SessionOutcome, key_images,
};
use crate::lane::Banking;
use crate::memory;
use crate::memory_plan;
use crate::scheduler::{Action, LaneId, Policy, SchedulerConfig, SchedulerStats};
use crate::ssd::{SsdAdmin, SsdArchived, SsdDescription};
use crate::{
    DecodeBatching, Engine, Error, FinishReason, GenerateOptions, Generation, Lane, LaneMode,
    Priority, Result, Sampler, SamplingParams, load_tokenizer,
};

/// The failure message a lane aborted by the guard's sustained-critical
/// pressure flag reports; the server turns it into Python's 507.
pub const PRESSURE_ABORT_SENTINEL: &str = "mtplx_pressure_abort";

/// What the engine reports while it serves a request.
#[derive(Debug, Clone)]
pub enum Event {
    /// A new token id.
    Token(i64),
    /// The generation finished.
    Done(Generation),
    /// The generation failed; the message says why.
    Failed(String),
}

/// One generation request.
pub struct Request {
    /// The prompt's token ids.
    pub prompt: Vec<i64>,
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// Stop ids; `None` for the pack's defaults.
    pub stop_ids: Option<BTreeSet<i64>>,
    /// How to choose each token.
    pub sampling: SamplingParams,
    /// Where the scheduler places it among concurrent requests.
    pub priority: Priority,
    /// For a request that asked for logprobs, the alternatives to report
    /// with the first token (0: the sampled token alone). Such a request
    /// decodes one token at a time, never drafting, as in Python.
    pub logprobs_top_k: Option<usize>,
    /// Receives the events of this request, on the engine thread. Returning
    /// `false` (the listener went away) cancels the generation.
    pub sink: Box<dyn FnMut(Event) -> bool + Send>,
    /// Asked before every scheduler step; `true` (the listener went away)
    /// cancels the request, also while it waits or prefills and has sent no
    /// token that could find out.
    pub cancelled: Box<dyn Fn() -> bool + Send>,
    /// The guard's sustained-critical abort flag: set while three
    /// consecutive CRITICAL pressure ticks found the engine busy. A lane
    /// that is still prefilling, or decoding under the block drafter, fails
    /// with [`PRESSURE_ABORT_SENTINEL`] before its next step; a one-token or
    /// MTP decode lane runs on, as Python's does.
    pub pressure_abort: Option<Arc<AtomicBool>>,
    /// The request's session, for the session bank; `None` leaves the bank
    /// out (no lookup, no commit, no [`Generation::session`]).
    pub session: Option<SessionKey>,
    /// The request's sampling policy (the thinking-budget guard), asked
    /// before each sampling point; `None` samples the raw logits, exactly as
    /// before policies existed.
    pub policy: Option<Box<dyn crate::TokenPolicy>>,
    /// Score the prompt instead of generating: the logprob of every prompt
    /// token after the first and the top `K` alternatives at each position
    /// (`Some(0)`: the logprobs alone). No token is sent, and the result is
    /// [`Generation::prompt_scores`]. `max_tokens`, `sampling`, `stop_ids`,
    /// `logprobs_top_k`, `policy` and `session` are ignored: scoring starts
    /// from a cold cache and banks nothing.
    pub score_top_k: Option<usize>,
    /// An image request's preprocessed images, in prompt order (`None`:
    /// text); `prompt` holds each image's pads, one per tower row. The
    /// engine runs the tower (or its row cache) and the lane's forwards
    /// take the rows for the pads and rotate every row at the prompt's
    /// M-RoPE positions. The bank looks the prompt up, and keeps it, in its
    /// keyed view, where each image's pads stand for the image's content.
    pub vision: Option<Arc<mtplx_vision::VisionInput>>,
    /// `response_format` constrained decoding, when the request asked for a
    /// JSON grammar. A constrained request runs on the serial one-token AR
    /// lane (still batched with other one-token lanes); MTP and block
    /// speculation are bypassed because their verify rows are not masked.
    pub constraint: Option<ConstraintSpec>,
    /// The per-chunk prefill guard the memory admission built for this
    /// request, when the server wired one. Checked before every prefill
    /// chunk (its own interval throttles the Mac reads); a trip fails the
    /// request with [`crate::admission::PREFILL_SYSTEM_ABORT_PREFIX`] and the
    /// tripped receipt's JSON, which the server answers with a structured 507.
    pub prefill_guard: Option<crate::admission::PrefillGuard>,
    /// The prefill chunk width the admission settled on, when it differs
    /// from the engine's own per-request grant. Applied to the lane after it
    /// starts so the request runs at the width its guard was priced for.
    pub prefill_chunk_tokens: Option<usize>,
}

/// Where the engine thread is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "state", content = "detail")]
pub enum EngineState {
    /// Loading the model.
    Loading,
    /// Waiting for a request.
    Ready,
    /// Generating.
    Busy,
    /// The model failed to load; requests are refused.
    Failed(String),
    /// The thread has exited.
    Stopped,
}

/// A snapshot of the engine for status endpoints and the app window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineStatus {
    /// Where the engine thread is.
    #[serde(flatten)]
    pub state: EngineState,
    /// The pack directory.
    pub pack: String,
    /// Seconds the model took to load, once loaded.
    #[serde(default)]
    pub load_seconds: Option<f64>,
    /// Requests finished since start.
    #[serde(default)]
    pub requests_served: u64,
    /// Tokens generated since start.
    #[serde(default)]
    pub tokens_generated: u64,
    /// Prompt tokens of the request admitted last.
    #[serde(default)]
    pub last_prompt_tokens: Option<usize>,
    /// Decode tokens per second of the last finished request.
    #[serde(default)]
    pub last_decode_tokens_per_second: Option<f64>,
    /// Prompt tokens per second of the last finished request's prefill.
    #[serde(default)]
    pub last_prefill_tokens_per_second: Option<f64>,
    /// Tokens generated so far by all the requests holding a lane together,
    /// as of the last scheduler step.
    #[serde(default)]
    pub active_generated_tokens: Option<usize>,
    /// Requests waiting for a lane.
    #[serde(default)]
    pub queued_requests: usize,
    /// Requests holding a lane.
    #[serde(default)]
    pub active_requests: usize,
    /// What the scheduler has done since start.
    #[serde(default)]
    pub scheduler: SchedulerStats,
    /// Decode forwards that ran two or more one-token lanes at once.
    #[serde(default)]
    pub batched_forwards: u64,
    /// MTP rounds that ran two or more lanes' drafts and verify at once.
    #[serde(default)]
    pub batched_mtp_rounds: u64,
    /// The most lanes one decode round has run together, one-token or MTP.
    #[serde(default)]
    pub largest_batch: usize,
    /// The most tokens a context may hold.
    #[serde(default)]
    pub context_limit: Option<usize>,
    /// Whether `MTPLX_CONTEXT_LIMIT` requested the window explicitly, rather
    /// than the startup memory plan selecting it from the machine fit.
    /// Statuses written before this field existed reported a fixed window
    /// that the server passed to the plan as the requested context, so
    /// deserialization keeps that reading.
    #[serde(default = "context_explicit_default")]
    pub context_explicit: bool,
    /// The width the engine's prefill runs at; `/health` shows it under
    /// `engine`.
    #[serde(default)]
    pub prefill_width: Option<mtplx_bank::spans::PrefillWidth>,
    /// Bytes MLX holds in arrays now.
    #[serde(default)]
    pub mlx_active_bytes: Option<usize>,
    /// Bytes MLX's allocator holds in its recycled-buffer pool now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlx_cache_bytes: Option<usize>,
    /// The most bytes MLX has held since start.
    #[serde(default)]
    pub mlx_peak_bytes: Option<usize>,
    /// Bytes the image path holds (the vision tower's weights and its
    /// cached rows), once an image request has loaded the tower.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_resident_bytes: Option<u64>,
    /// Most MTP drafts per round of a greedy request, when the head is loaded.
    #[serde(default)]
    pub mtp_depth: Option<usize>,
    /// Rows a greedy request's block-drafter round verifies, when the drafter
    /// is loaded.
    #[serde(default)]
    pub block_width: Option<usize>,
    /// Live parameter bytes of the loaded block drafter, weights only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block_drafter_resident_bytes: Option<u64>,
    /// The widths the block drafter's policy may verify: production's
    /// `[4, 8]` at width 8, the context-capped pair under
    /// `--adaptive-block-width`, or the single fixed width.
    #[serde(default)]
    pub block_draft_candidates: Vec<usize>,
    /// Verify rounds by width of the last block-drafting request, Python's
    /// `last_verify_width_counts`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub last_verify_width_counts: BTreeMap<usize, u64>,
    /// The width the last block-drafting request verified most often, Python's
    /// `active_block_width` (`block_draft_width` in settings). The wider width
    /// wins a count tie, as in `_dominant_block_width`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_block_width: Option<usize>,
    /// Whether `--allow-swap` / `MTPLX_ALLOW_SWAP` accepted serving past the
    /// machine's memory fit for the default window and final plan.
    #[serde(default)]
    pub allow_swap: bool,
    /// The planning-RAM budget from `--memory-budget` / `MTPLX_MEMORY_BUDGET`,
    /// when one was set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_budget_bytes: Option<u64>,
    /// The machine-aware memory plan this engine started with.
    #[serde(skip)]
    pub memory_plan: Option<crate::memory_plan::MemoryPlan>,
    /// The active generation mode the settings select.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_mode: Option<String>,
    /// Whether the drafted width is capped by context length. Reported so an arm's configuration can
    /// be read back from the served response rather than trusted from its command line.
    #[serde(default)]
    pub adaptive_block_width: bool,
    /// Whether sampled requests draft too, by chain rejection, rather than
    /// decoding one token at a time. A gate reads this to prove the arm it
    /// meant to measure is the arm the server is on.
    #[serde(default)]
    pub sampled_speculation: bool,
    /// The draft sampler's temperature a chain round shapes each `q` row with.
    #[serde(default)]
    pub draft_temperature: Option<f64>,
    /// Python's `/health` `draft_lm_head`: the target head's layout, the
    /// draft-only layout the `--draft-lm-head-*` flags select, and the FRSPEC
    /// compact vocabulary installed. `None` until a drafter cuts one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_lm_head: Option<mtplx_qwen4::draft_head::DraftHeadReceipt>,
    /// `sha256` prefix over the draft-head arrays the port installed; see
    /// [`mtplx_qwen4::draft_head::DraftHeadReceipt::identity`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_head_identity: Option<String>,
    /// The pack's MTP head modules by storage format, Python's
    /// `draft_head_formats`.
    #[serde(default)]
    pub draft_head_formats: BTreeMap<String, usize>,
    /// Draft-head gains the load restored (Python's
    /// `_mtplx_draft_head_norm_repairs`); empty on the production pack and
    /// until the port implements the repair.
    #[serde(default)]
    pub draft_head_norm_repairs: Vec<serde_json::Value>,
    /// Drafts accepted over drafts made in the last speculative request.
    #[serde(default)]
    pub last_acceptance_rate: Option<f64>,
    /// The session bank's numbers, when it is on.
    #[serde(default)]
    pub session_bank: Option<BankStats>,
    /// The session bank's report as of its last change, when it is on.
    #[serde(default)]
    pub bank_report: Option<BankReport>,
    /// Whether the RAM bank restores at stored block boundaries inside the
    /// shared prefix (Python's `ram_session_block_prefix_restore`).
    #[serde(default)]
    pub block_prefix_restore: bool,
    /// The Metal memory caps the engine applied before the load.
    #[serde(default)]
    pub memory_caps: Option<crate::memory::MemoryCaps>,
    /// What the startup warm-up generation did, when the engine ran one.
    #[serde(default)]
    pub warmup: Option<WarmupReport>,
}

/// The default for [`EngineStatus::context_explicit`] when a status predates
/// the field.
const fn context_explicit_default() -> bool {
    true
}

/// What the server asks the engine's session bank to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BankCommand {
    /// Report the bank's state.
    Report,
    /// Clear one session's entries, in RAM and on the SSD tier.
    ClearSession(String),
    /// Clear every entry, and the MLX cache with them.
    ClearAll,
    /// Give memory back: evict least-recently-used entries until the bank
    /// holds at most `target_bytes`, leaving entries of currently generating
    /// sessions in RAM. Mirrors Python's `SessionBank.shrink_to_bytes`.
    Trim {
        /// Bytes the bank should hold at most; it may stay above this when
        /// every remaining entry belongs to a running session.
        target_bytes: u64,
        /// Why the trim was asked for, recorded in the eviction log and
        /// receipt.
        reason: BankTrimReason,
        /// Clear MLX's recycled-buffer cache after the trim.
        clear_mlx_cache: bool,
    },
    /// Move the SSD store aside and start an empty one.
    ArchiveSsd,
}

/// What clearing the MLX cache did.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MlxCacheCleanup {
    /// Whether the cache was cleared.
    pub cleared: bool,
    /// Why not, or what ran: `admin_cache_clear`, `live_decoders_active` or
    /// `clear_cache_error`.
    pub reason: String,
    /// How many requests held a lane when the command ran.
    pub live_decoding_count: usize,
    /// Whether the peak memory counter was reset.
    pub peak_memory_reset: bool,
}

/// What the engine did with a [`BankCommand`], finished on the caller's
/// thread: the SSD store's own work runs there, never on the engine thread.
#[derive(Debug, Clone, PartialEq)]
pub enum BankAnswer {
    /// The engine has no session bank.
    NoBank,
    /// The bank's report, and the SSD tier's description when it is on.
    Report {
        /// The bank as of now.
        report: Box<BankReport>,
        /// What the SSD tier holds, when it is on.
        ssd: Option<SsdDescription>,
    },
    /// One session's entries are gone.
    SessionCleared {
        /// Entries the RAM bank gave up.
        ram_entries: usize,
        /// Rows the SSD store deleted, when it is on; `None` without a store.
        ssd_entries: Option<usize>,
        /// SSD writes the tier dropped for them.
        ssd_writes_cancelled: usize,
        /// Why the store refused, when it did.
        ssd_error: Option<String>,
    },
    /// Every entry is gone, and the MLX cache was dealt with.
    CacheCleared {
        /// Entries the RAM bank gave up.
        ram_entries: usize,
        /// SSD writes the tier dropped for them.
        ssd_writes_cancelled: usize,
        /// What clearing the MLX cache did.
        mlx_cache: MlxCacheCleanup,
    },
    /// The bank gave memory back; the receipt says what it dropped.
    Trimmed {
        /// Why the bank was trimmed.
        reason: BankTrimReason,
        /// Entries dropped from RAM.
        entries: usize,
        /// Bytes the bank held before the trim.
        bytes_before: u64,
        /// Bytes the bank holds after the trim.
        bytes_after: u64,
        /// Entries left in RAM because their session was generating.
        protected_entries: usize,
        /// Queued SSD writes cancelled for the dropped entries.
        ssd_writes_cancelled: usize,
        /// Why the SSD tier could not cancel a queued write, when it could
        /// not; the tier's in-memory queue cancellation cannot fail, so this
        /// is `None`.
        ssd_error: Option<String>,
        /// Whether MLX's recycled-buffer cache was cleared.
        cache_cleared: bool,
        /// Why clearing the MLX cache failed, when it did.
        cache_error: Option<String>,
    },
    /// Where the SSD store went, or why it could not.
    Archived(std::result::Result<SsdArchived, String>),
}

/// What the startup warm-up did: the generation's tokens and time, or why it
/// failed (the engine reports ready either way).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WarmupReport {
    /// The token budget the warm-up asked for.
    pub tokens: usize,
    /// Tokens the warm-up generation produced.
    pub completion_tokens: usize,
    /// Seconds the warm-up took.
    pub seconds: f64,
    /// Why the warm-up failed, when it did.
    pub error: Option<String>,
}

/// How the engine thread sets up the model.
#[derive(Debug, Clone, Copy, Default)]
pub struct EngineConfig {
    /// Load the pack's MTP head and draft up to this many tokens a round for
    /// greedy requests, and for sampled ones under `sampled_speculation`; 0
    /// decodes one token at a time.
    pub mtp_depth: usize,
    /// Load the pack's block drafter and verify this many rows a round (the
    /// anchor and `block_width - 1` drafts) for greedy requests; 0 leaves it
    /// off. Both drafters can be loaded; [`DraftMode`] selects the active one.
    pub block_width: usize,
    /// Which loaded drafter a forward uses; `Auto` keeps the old preference
    /// for the block drafter when both are loaded.
    pub mode: DraftMode,
    /// The startup warm-up generation's token budget, run before the engine
    /// reports ready; 0 skips the warm-up.
    pub warmup_tokens: usize,
    /// How a decode round runs its one-token lanes' forwards.
    pub batching: DecodeBatching,
    /// Speculate sampled requests with chain rejection sampling, at the block
    /// drafter's width or the MTP head's depth. Off by default: it is distribution-preserving rather
    /// than token-identical, so its gate is a KL one, not the token table.
    pub sampled_speculation: bool,
    /// The draft sampler's temperature, which is all a pairwise drafter's `q`
    /// rows see. Python reads `--draft-temperature`; production runs 1.0.
    pub draft_temperature: f64,
    /// Cap the drafted width once the prompt is long. Off by default.
    ///
    /// Measured on the Optimized-Speed pack (`proposal_rows_probe.sh`): greedy ms/token is 12.445 at
    /// width 6 and 12.457 at width 4 on a ~40-token prompt -- a tie -- but at ~10K tokens width 4
    /// gives 12.686 against width 6's 15.224, so the wide setting is 20% worse where production
    /// actually serves (its own log shows 116,508-122,895-token prompts). The added verify cost
    /// tracks rows-per-round (+1.66 ms at width 2, +3.17 at 4, +6.70 at 6), which is what per-row
    /// key-value re-reads predict. No single constant is right at both ends, so the width follows
    /// the context instead.
    ///
    /// Only narrows, never widens: a request already at or below
    /// [`LONG_CONTEXT_ROWS`] keeps it.
    pub adaptive_block_width: bool,
    /// The scheduling policy's numbers.
    pub scheduler: SchedulerConfig,
}

/// Which drafter the engine uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftMode {
    /// The block drafter when both are loaded, else MTP, else no draft.
    #[default]
    Auto,
    /// One token at a time, even when drafters are loaded.
    Ar,
    /// The MTP head, when loaded.
    Mtp,
    /// The block drafter, when loaded.
    BlockDrafter,
}

impl DraftMode {
    /// The wire name Python's settings and health carry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ar => "ar",
            Self::Mtp => "mtp",
            Self::BlockDrafter => "block-drafter",
        }
    }

    /// The mode to run with, given whether each drafter is loaded.
    #[must_use]
    pub const fn resolve(self, mtp: bool, block: bool) -> Self {
        match self {
            Self::Auto => {
                if block {
                    Self::BlockDrafter
                } else if mtp {
                    Self::Mtp
                } else {
                    Self::Ar
                }
            }
            Self::Mtp if mtp => Self::Mtp,
            Self::BlockDrafter if block => Self::BlockDrafter,
            _ => Self::Ar,
        }
    }
}

/// Prompt length at or above which a drafted round is capped to [`LONG_CONTEXT_ROWS`]. Measured
/// between the ~40-token arm, where wide and narrow tie, and the ~10K-token arm, where narrow wins
/// by 20%; the verify cost grows smoothly with context per row, so the switch is placed well below
/// the length where it pays.
pub const LONG_CONTEXT_TOKENS: usize = 2048;

impl EngineConfig {
    /// The rows a round verifies for a prompt of `prompt_tokens`.
    ///
    /// `self.block_width` unless adaptive capping is on and the prompt is long, in which case it
    /// narrows to [`LONG_CONTEXT_ROWS`]. It never widens, and the result stays inside the drafter's
    /// own maximum because `Lane::new` rejects a width outside `2..=block_size`.
    #[must_use]
    pub fn drafted_width(&self, prompt_tokens: usize) -> usize {
        if self.adaptive_block_width && prompt_tokens >= LONG_CONTEXT_TOKENS {
            self.block_width.min(LONG_CONTEXT_ROWS)
        } else {
            self.block_width
        }
    }

    /// The mode this config runs in, given the drafters the model carries.
    #[must_use]
    pub fn effective_mode(&self, mtp: bool, block: bool) -> DraftMode {
        self.mode
            .resolve(mtp && self.mtp_depth > 0, block && self.block_width > 0)
    }

    /// How a generating request of `prompt_tokens` chooses its tokens, given
    /// the `drafters` the loaded pack carries.
    ///
    /// A greedy request drafts: with the block drafter when a width is set,
    /// else with the MTP head. A sampled one drafts the same way, but only
    /// under `sampled_speculation`, in rounds that chain-reject against the
    /// request's own sampler; with the MTP head it needs a top-k too, which
    /// is how a verify's rows are read. The rest, and any request that asked
    /// for logprobs, decode one token at a time.
    fn lane_mode(
        &self,
        sampler: Sampler,
        prompt_tokens: usize,
        logprobs: bool,
        drafters: Drafters,
    ) -> LaneMode {
        let greedy = sampler.is_greedy();
        let drafted = greedy || self.sampled_speculation;
        if drafted && !logprobs {
            match self.effective_mode(drafters.mtp, drafters.block) {
                DraftMode::BlockDrafter => {
                    return LaneMode::Block {
                        // The width is chosen per request, so a long prompt drafts fewer rows than a
                        // short one; see `LONG_CONTEXT_ROWS`.
                        width: self.drafted_width(prompt_tokens),
                        // A greedy request keeps the argmax chain it always ran; a
                        // sampled one drafts and verifies by chain rejection, which
                        // needs the request's own sampler to price `p`.
                        sampler: (!greedy).then_some(sampler),
                        draft_temperature: self.proposal_temperature(),
                    };
                }
                DraftMode::Mtp => {
                    if greedy {
                        return LaneMode::Mtp(self.mtp_depth);
                    }
                    if sampler.has_top_k() {
                        return LaneMode::MtpSampled {
                            depth: self.mtp_depth,
                            sampler,
                            draft_temperature: self.proposal_temperature(),
                        };
                    }
                }
                DraftMode::Auto | DraftMode::Ar => {}
            }
        }
        LaneMode::OneToken(sampler)
    }

    /// The temperature a sampled round's drafts are drawn at.
    fn proposal_temperature(&self) -> f64 {
        if self.draft_temperature > 0.0 {
            self.draft_temperature
        } else {
            1.0
        }
    }
}

/// The drafters the loaded pack carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Drafters {
    /// A block drafter is loaded.
    block: bool,
    /// An MTP head is loaded.
    mtp: bool,
}

/// The drafted width used once a prompt is long. Chosen from the measurement, not from the pack's
/// `block_size`: at ~10K tokens width 4 beat width 6 and width 2 (14.139) both.
pub const LONG_CONTEXT_ROWS: usize = 4;

enum Job {
    /// Boxed: a request is several times the size of a bank command.
    Generate(Box<Request>),
    Bank(BankCommand, mpsc::SyncSender<BankWork>),
    /// Change the active drafter or MTP depth between requests.
    Configure {
        mode: DraftMode,
        mtp_depth: usize,
        reply: mpsc::SyncSender<std::result::Result<(), String>>,
    },
}

/// What the engine thread did with a [`BankCommand`], for the caller's thread
/// to finish: the SSD store's own work runs on the caller's thread, so the
/// engine thread hands its handle over instead.
enum BankWork {
    /// Done; the answer stands as it is.
    Done(BankAnswer),
    /// The report, and the store's handle for its description.
    Report(Box<BankReport>, Option<SsdAdmin>),
    /// The RAM side of one session is cleared; `session` names what the store
    /// must drop.
    ClearSession {
        /// What the RAM bank gave up.
        ram: RamCleared,
        /// The session the command named.
        session: String,
        /// The store's handle, when the tier is on.
        ssd: Option<SsdAdmin>,
    },
    /// The store's handle for an archive, when the tier is on.
    Archive(Option<SsdAdmin>),
}

/// Finish a bank command's work on the caller's thread.
fn answer(work: BankWork) -> BankAnswer {
    match work {
        BankWork::Done(answer) => answer,
        BankWork::Report(report, ssd) => BankAnswer::Report {
            report,
            ssd: ssd.map(|ssd| ssd.describe()),
        },
        BankWork::ClearSession { ram, session, ssd } => {
            let (ssd_entries, ssd_error) =
                ssd.map_or((None, None), |ssd| match ssd.remove_session(&session) {
                    Ok(count) => (Some(count), None),
                    Err(error) => (Some(0), Some(error)),
                });
            BankAnswer::SessionCleared {
                ram_entries: ram.entries,
                ssd_entries,
                ssd_writes_cancelled: ram.ssd_writes_cancelled,
                ssd_error,
            }
        }
        BankWork::Archive(ssd) => BankAnswer::Archived(
            ssd.map_or_else(|| Err("ssd_cache_disabled".to_owned()), |ssd| ssd.archive()),
        ),
    }
}

/// The handle to the engine thread. Dropping every clone ends the thread once
/// the requests it holds finish.
#[derive(Clone)]
pub struct EngineHandle {
    jobs: Sender<Job>,
    status: Arc<RwLock<EngineStatus>>,
    tokenizer: Arc<Tokenizer>,
    thread: Arc<Option<JoinHandle<()>>>,
}

impl EngineHandle {
    /// Load the tokenizer here and start the engine thread, which loads the
    /// model. The handle is usable at once; requests wait for the load.
    ///
    /// # Errors
    ///
    /// Fails when the tokenizer cannot be loaded or the thread cannot start.
    pub fn spawn(pack: PathBuf) -> Result<Self> {
        Self::spawn_with(
            pack,
            EngineConfig {
                batching: DecodeBatching::from_env(),
                ..EngineConfig::default()
            },
        )
    }

    /// [`EngineHandle::spawn`] with `config`.
    ///
    /// # Errors
    ///
    /// As [`EngineHandle::spawn`].
    pub fn spawn_with(pack: PathBuf, config: EngineConfig) -> Result<Self> {
        Self::spawn_banked(pack, config, BankOptions::default())
    }

    /// [`EngineHandle::spawn_with`], with the session bank `bank` describes.
    ///
    /// # Errors
    ///
    /// As [`EngineHandle::spawn`].
    pub fn spawn_banked(pack: PathBuf, config: EngineConfig, bank: BankOptions) -> Result<Self> {
        let tokenizer = Arc::new(load_tokenizer(&pack)?);
        let allow_swap = memory_plan::allow_swap_from_env();
        let memory_budget_bytes = memory_plan::memory_budget_from_env();
        let context_explicit =
            crate::context_limit_requested(std::env::var("MTPLX_CONTEXT_LIMIT").ok().as_deref());
        let status = Arc::new(RwLock::new(EngineStatus {
            state: EngineState::Loading,
            pack: pack.display().to_string(),
            load_seconds: None,
            requests_served: 0,
            tokens_generated: 0,
            last_prompt_tokens: None,
            last_decode_tokens_per_second: None,
            last_prefill_tokens_per_second: None,
            active_generated_tokens: None,
            queued_requests: 0,
            active_requests: 0,
            scheduler: SchedulerStats::default(),
            batched_forwards: 0,
            batched_mtp_rounds: 0,
            largest_batch: 0,
            context_limit: None,
            context_explicit,
            prefill_width: None,
            mlx_active_bytes: None,
            mlx_cache_bytes: None,
            mlx_peak_bytes: None,
            vision_resident_bytes: None,
            mtp_depth: None,
            block_width: None,
            block_drafter_resident_bytes: None,
            block_draft_candidates: Vec::new(),
            last_verify_width_counts: BTreeMap::new(),
            active_block_width: None,
            allow_swap,
            memory_budget_bytes,
            memory_plan: None,
            generation_mode: None,
            adaptive_block_width: false,
            sampled_speculation: false,
            draft_temperature: None,
            draft_lm_head: None,
            draft_head_identity: None,
            draft_head_formats: BTreeMap::new(),
            draft_head_norm_repairs: Vec::new(),
            last_acceptance_rate: None,
            session_bank: None,
            bank_report: None,
            block_prefix_restore: false,
            memory_caps: None,
            warmup: None,
        }));
        let (jobs, receiver) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("mtplx-engine".into())
            .spawn({
                let status = Arc::clone(&status);
                let tokenizer = Arc::clone(&tokenizer);
                move || {
                    run(
                        &pack,
                        tokenizer,
                        config,
                        &bank,
                        &status,
                        &receiver,
                        allow_swap,
                        memory_budget_bytes,
                    )
                }
            })
            .map_err(|e| Error::Request(format!("starting the engine thread: {e}")))?;
        Ok(Self {
            jobs,
            status,
            tokenizer,
            thread: Arc::new(Some(thread)),
        })
    }

    /// Queue a request. Its events go to `request.sink`.
    ///
    /// # Errors
    ///
    /// Fails when the engine thread has exited.
    pub fn submit(&self, request: Request) -> Result<()> {
        update(&self.status, |s| s.queued_requests += 1);
        self.jobs
            .send(Job::Generate(Box::new(request)))
            .map_err(|_| {
                update(&self.status, |s| {
                    s.queued_requests = s.queued_requests.saturating_sub(1);
                });
                Error::Stopped
            })
    }

    /// Run `command` against the engine's session bank, between its scheduler
    /// steps, and wait for the answer. The SSD store's own work runs here, on
    /// this thread, once the engine thread has replied.
    ///
    /// # Errors
    ///
    /// [`Error::Stopped`] when the engine thread is gone; [`Error::Request`]
    /// when no answer came within `timeout`.
    pub fn bank(&self, command: BankCommand, timeout: Duration) -> Result<BankAnswer> {
        let (sender, receiver) = mpsc::sync_channel(1);
        self.jobs
            .send(Job::Bank(command, sender))
            .map_err(|_| Error::Stopped)?;
        let work = match receiver.recv_timeout(timeout) {
            Ok(work) => work,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                return Err(Error::Request(
                    "the engine did not answer the session bank command in time".into(),
                ));
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(Error::Stopped),
        };
        Ok(answer(work))
    }

    /// Change the active drafter and MTP depth on the engine thread, between
    /// scheduler steps, and wait for the answer.
    ///
    /// # Errors
    ///
    /// Fails for a mode or depth the loaded drafters cannot serve, when no
    /// answer comes in time, or when the engine thread has stopped.
    pub fn configure(&self, mode: DraftMode, mtp_depth: usize) -> Result<()> {
        let (sender, receiver) = mpsc::sync_channel(1);
        self.jobs
            .send(Job::Configure {
                mode,
                mtp_depth,
                reply: sender,
            })
            .map_err(|_| Error::Stopped)?;
        match receiver.recv_timeout(Duration::from_secs(5)) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(message)) => Err(Error::Request(message)),
            Err(mpsc::RecvTimeoutError::Timeout) => Err(Error::Request(
                "the engine did not answer the settings change in time".into(),
            )),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(Error::Stopped),
        }
    }

    /// A snapshot of the engine's status.
    #[must_use]
    pub fn status(&self) -> EngineStatus {
        let mut status = match self.status.read() {
            Ok(status) => status.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        status.mlx_active_bytes = mlx_rs::memory::active_memory().ok();
        status.mlx_cache_bytes = mlx_rs::memory::cache_memory().ok();
        status.mlx_peak_bytes = mlx_rs::memory::peak_memory().ok();
        status
    }

    /// The pack's tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// Stop the engine once its queued requests are done and wait for its
    /// thread, which drops the model and writes what the SSD writer holds.
    /// Other clones of the handle keep the thread alive, and then this
    /// returns at once.
    ///
    /// # Errors
    ///
    /// When the engine thread panicked.
    pub fn shutdown(self) -> Result<()> {
        let Self { jobs, thread, .. } = self;
        drop(jobs);
        match Arc::try_unwrap(thread) {
            Ok(Some(thread)) => thread.join().map_err(|_| Error::Stopped),
            _ => Ok(()),
        }
    }

    /// Whether the engine thread is still running.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.thread
            .as_ref()
            .as_ref()
            .is_some_and(|t| !t.is_finished())
    }
}

fn update(status: &RwLock<EngineStatus>, change: impl FnOnce(&mut EngineStatus)) {
    match status.write() {
        Ok(mut guard) => change(&mut guard),
        Err(poisoned) => change(&mut poisoned.into_inner()),
    }
}

/// The widths a block lane's policy may verify: the cost controller's
/// candidates when it is armed (production's `[4, 8]` at width 8), else the
/// context-capped pair under `--adaptive-block-width`, else the single
/// configured width.
fn block_width_candidates(width: usize, adaptive_cap: bool, controller: bool) -> Vec<usize> {
    if width == 0 {
        return Vec::new();
    }
    if controller {
        return crate::depth::candidates_for_width(width);
    }
    if adaptive_cap && width > 4 {
        return vec![4, width];
    }
    vec![width]
}

/// The most-verified width of one request. A count tie goes to the wider
/// width, matching Python's `_dominant_block_width`.
fn dominant_width(counts: &BTreeMap<usize, u64>) -> Option<usize> {
    counts
        .iter()
        .filter(|(_, count)| **count > 0)
        .max_by_key(|(width, count)| (**count, **width))
        .map(|(width, _)| *width)
}

impl EngineStatus {
    /// Python's `/health` draft-head fields, taken from this status:
    /// `draft_lm_head`, `draft_head_identity`, `draft_head_norm_repairs` and
    /// `draft_head_formats`. The server's health builder inserts them at the
    /// top level, where Python publishes them.
    #[must_use]
    pub fn draft_head_health_fields(&self) -> serde_json::Map<String, serde_json::Value> {
        let mut fields = serde_json::Map::new();
        let head = match &self.draft_lm_head {
            Some(receipt) => serde_json::to_value(receipt).unwrap_or(serde_json::Value::Null),
            None if matches!(&self.state, EngineState::Loading) => serde_json::Value::Null,
            None => serde_json::json!({"installed": false, "reason": "mtp_disabled"}),
        };
        fields.insert("draft_lm_head".into(), head);
        fields.insert(
            "draft_head_identity".into(),
            serde_json::json!(self.draft_head_identity),
        );
        fields.insert(
            "draft_head_norm_repairs".into(),
            serde_json::json!(self.draft_head_norm_repairs),
        );
        fields.insert(
            "draft_head_formats".into(),
            serde_json::json!(self.draft_head_formats),
        );
        fields
    }
}

/// Whether every lane records its top-5 logits (`Generation::trace`): the
/// `MTPLX_RS_LANE_TRACE` switch, for diagnostics.
fn lane_trace() -> bool {
    static TRACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        trace_switch(std::env::var("MTPLX_RS_LANE_TRACE").ok().as_deref())
    });
    *TRACE
}

/// On only for `1`, `true`, `yes` or `on` (any case, spaces trimmed).
fn trace_switch(raw: Option<&str>) -> bool {
    raw.is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn run(
    pack: &std::path::Path,
    tokenizer: Arc<Tokenizer>,
    config: EngineConfig,
    bank: &BankOptions,
    status: &RwLock<EngineStatus>,
    jobs: &Receiver<Job>,
    allow_swap: bool,
    memory_budget_bytes: Option<u64>,
) {
    // The caps before the load: the driver wires the weights under them.
    let caps = memory::apply();
    update(status, |s| s.memory_caps = Some(caps.clone()));
    // Armed only under a wired limit, as Python's `_arm_gpu_keepalive`: without
    // one, eviction is per page and a tiny kernel holds nothing.
    let keepalive = memory::Keepalive::from_env(caps.applied && caps.wired_limit_bytes > 0);
    let started = Instant::now();
    let mut engine = match load_engine(pack, tokenizer, &config) {
        Ok(engine) => engine,
        Err(error) => {
            let message = error.to_string();
            update(status, |s| s.state = EngineState::Failed(message.clone()));
            fail_queued(jobs, status, &message);
            return;
        }
    };
    // The load's own seconds, before the warm-up: the warm-up's time is in
    // its own report, not in the load's.
    let load_seconds = started.elapsed().as_secs_f64();
    // The plan shapes the default serving window before the warm-up and
    // before Ready, so every report of the context window and memory plan
    // already agrees with what requests are served.
    let (fit_plan, plan, context_window) =
        startup_plan(pack, &engine, &caps, allow_swap, memory_budget_bytes);
    if fit_plan.available && !fit_plan.model_fits && !allow_swap {
        tracing::warn!(
            context_window,
            "the model does not fit this machine's memory; the default context window is the floor"
        );
    }
    if allow_swap && plan.context_overcommitted {
        tracing::warn!(
            fit = plan.context_window_fit,
            window = plan.context_window_resolved,
            "memory plan: --allow-swap selected a window past the machine fit; expect swap past the fit"
        );
    }
    if engine.context_limit() != context_window {
        engine.set_context_limit(context_window);
    }
    if config.warmup_tokens > 0 {
        let report = warmup(&engine, &config);
        update(status, |s| s.warmup = Some(report));
    }
    // The draft head installed for drafting, as `/health` reports it: the
    // layouts and FRSPEC table the flags selected, the port's identity over
    // those rows, and the pack's MTP head formats.
    let draft_lm_head = engine.model().draft_head_receipt().cloned();
    let draft_head_identity = draft_lm_head
        .as_ref()
        .map(|receipt| receipt.identity.clone());
    let draft_head_formats = mtplx_qwen4::draft_head::formats(pack);
    let block_draft_candidates = block_width_candidates(
        config.block_width,
        config.adaptive_block_width,
        crate::depth::enabled(),
    );
    update(status, |s| {
        s.state = EngineState::Ready;
        s.load_seconds = Some(load_seconds);
        s.context_limit = Some(engine.context_limit());
        s.context_explicit = engine.context_explicit();
        s.allow_swap = allow_swap;
        s.memory_budget_bytes = memory_budget_bytes;
        s.memory_plan = Some(plan.clone());
        s.prefill_width = Some(engine.prefill_width());
        s.mtp_depth = (config.mtp_depth > 0).then_some(config.mtp_depth);
        s.block_width = (config.block_width > 0).then_some(config.block_width);
        s.block_drafter_resident_bytes = engine.block_drafter_resident_bytes();
        s.block_draft_candidates = block_draft_candidates;
        s.generation_mode = Some(
            config
                .effective_mode(config.mtp_depth > 0, config.block_width > 0)
                .as_str()
                .to_owned(),
        );
        s.adaptive_block_width = config.adaptive_block_width;
        s.sampled_speculation = config.sampled_speculation;
        s.draft_temperature = (config.draft_temperature > 0.0).then_some(config.draft_temperature);
        s.draft_lm_head = draft_lm_head;
        s.draft_head_identity = draft_head_identity;
        s.draft_head_formats = draft_head_formats;
        s.draft_head_norm_repairs = Vec::new();
        s.block_prefix_restore = bank.enabled && bank.inexact;
    });
    let mut serving = Serving::new(&engine, config, status);
    if bank.enabled {
        serving.bank = Some(bank.bank(
            pack.display().to_string(),
            pack,
            caps.memory_limit_bytes,
            Some(&plan),
        ));
        serving.bank_dirty.set(true);
        serving.publish();
    }
    let mut open = true;
    loop {
        if serving.idle() {
            if let Some(bank) = serving.bank.as_ref() {
                bank.set_busy(false);
            }
            if !open {
                break;
            }
            // Stage SSD writes one array at a time while nothing waits.
            let mut waiting = None;
            while waiting.is_none() && serving.bank.as_ref().is_some_and(Bank::has_staging) {
                if let Some(bank) = serving.bank.as_mut() {
                    bank.stage_step(&engine);
                }
                match jobs.try_recv() {
                    Ok(job) => waiting = Some(job),
                    Err(TryRecvError::Empty) => {}
                    Err(TryRecvError::Disconnected) => {
                        open = false;
                        break;
                    }
                }
            }
            if !open && waiting.is_none() {
                break;
            }
            if waiting.is_none() && serving.bank.is_some() {
                serving.publish();
            }
            // Wait for the next job, beating the GPU while the keepalive is
            // armed and a request finished within its attentive window, so
            // macOS keeps the caps' residency set resident.
            let job = next_job(
                waiting,
                &keepalive,
                serving.last_done,
                jobs,
                &mut memory::beat,
            );
            match job {
                Ok(job) => serving.accept(job),
                Err(_) => break,
            }
            if let Some(bank) = serving.bank.as_ref() {
                bank.set_busy(true);
            }
        }
        loop {
            match jobs.try_recv() {
                Ok(job) => serving.accept(job),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            }
        }
        serving.step();
    }
    update(status, |s| s.state = EngineState::Stopped);
}

/// Solve the startup memory plan the way Python's server does: the fit plan
/// shapes the default serving window (the model's own maximum when it fits),
/// then the final plan is solved against the resolved window, which carries
/// the overcommit and machine-bound verdicts.
fn startup_plan(
    pack: &std::path::Path,
    engine: &Engine,
    caps: &memory::MemoryCaps,
    allow_swap: bool,
    memory_budget_bytes: Option<u64>,
) -> (memory_plan::MemoryPlan, memory_plan::MemoryPlan, usize) {
    let options = memory_plan::PackPlanOptions {
        total_ram_bytes: (caps.total_ram_bytes > 0).then_some(caps.total_ram_bytes),
        memory_budget_bytes,
        usable_bytes_override: (caps.memory_limit_bytes > 0).then_some(caps.memory_limit_bytes),
        usable_bytes_explicit: caps.memory_limit_source == "env",
        requested_context: None,
        block_drafter_weight_bytes: engine.block_drafter_resident_bytes(),
        sparse_prefill: memory_plan::sparse_prefill_enabled(),
        wired_limit_bytes: None,
    };
    let fit = memory_plan::plan_pack(pack, &options);
    let machine_fit = memory_plan::machine_fit_for_default_window(&fit);
    let explicit = engine.context_explicit();
    let context_window = crate::select_context_limit(
        engine.model_max_context(),
        explicit.then(|| engine.context_limit()),
        if allow_swap { None } else { machine_fit },
    );
    let requested_context = memory_plan::final_requested_context(
        u64::try_from(context_window).unwrap_or(u64::MAX),
        explicit,
        allow_swap,
    );
    let plan = memory_plan::plan_pack(
        pack,
        &memory_plan::PackPlanOptions {
            requested_context,
            ..options
        },
    );
    (fit, plan, context_window)
}

/// Load the pack with `config`'s drafters, inside the `engine.load` span.
fn load_engine(
    pack: &std::path::Path,
    tokenizer: Arc<Tokenizer>,
    config: &EngineConfig,
) -> Result<Engine> {
    let _span = tracing::debug_span!("engine.load").entered();
    let mut engine = Engine::load_with(pack, tokenizer)?;
    if config.mtp_depth > 0 {
        engine.enable_mtp()?;
    }
    if config.block_width > 0 {
        engine.enable_block_drafter()?;
    }
    Ok(engine)
}

/// Refuse every request the queue holds after a failed load. A bank
/// command's caller gets `NoBank`; a dropped receiver is fine, its caller gave
/// up.
fn fail_queued(jobs: &Receiver<Job>, status: &RwLock<EngineStatus>, message: &str) {
    for job in jobs {
        match job {
            Job::Generate(mut request) => {
                update(status, |s| {
                    s.queued_requests = s.queued_requests.saturating_sub(1);
                });
                (request.sink)(Event::Failed(format!(
                    "the model failed to load: {message}"
                )));
            }
            Job::Bank(_, reply) => {
                let _ = reply.send(BankWork::Done(BankAnswer::NoBank));
            }
            Job::Configure { reply, .. } => {
                let _ = reply.send(Err(format!("the model failed to load: {message}")));
            }
        }
    }
}

/// The next job: the one already taken, else the queue's, beating the GPU
/// between timeouts while the keepalive is armed and a request finished
/// within its attentive window. The policy is re-read before every wait, so
/// once no request has finished within the window the beats stop and the
/// wait becomes the blocking [`Receiver::recv`]. `beat` runs on every
/// timeout; [`run`] passes [`memory::beat`].
fn next_job(
    waiting: Option<Job>,
    keepalive: &memory::Keepalive,
    last_done: Option<Instant>,
    jobs: &Receiver<Job>,
    beat: &mut dyn FnMut(),
) -> std::result::Result<Job, RecvTimeoutError> {
    match waiting {
        Some(job) => Ok(job),
        None => loop {
            match keepalive.wait(last_done, Instant::now()) {
                Some(timeout) => match jobs.recv_timeout(timeout) {
                    Ok(job) => break Ok(job),
                    Err(RecvTimeoutError::Timeout) => beat(),
                    Err(RecvTimeoutError::Disconnected) => {
                        break Err(RecvTimeoutError::Disconnected);
                    }
                },
                None => break jobs.recv().map_err(|_| RecvTimeoutError::Disconnected),
            }
        },
    }
}

/// The startup warm-up: a greedy generation of the budget's tokens that wires
/// the weights before the first request, as Python's `_run_startup_warmup`
/// does. A failure is reported, not fatal: the engine still reports ready
/// (Python only re-raises with `--strict-warmup`, which this port has not).
/// It runs before `Serving` and the bank exist, so it touches no session
/// bank and no request count.
fn warmup(engine: &Engine, config: &EngineConfig) -> WarmupReport {
    let started = Instant::now();
    let outcome = warmup_generation(engine, config);
    let seconds = started.elapsed().as_secs_f64();
    match outcome {
        Ok(generation) => WarmupReport {
            tokens: config.warmup_tokens,
            completion_tokens: generation.tokens.len(),
            seconds,
            error: None,
        },
        Err(error) => {
            let message = error.to_string();
            tracing::warn!(error = %message, "the startup warm-up failed");
            WarmupReport {
                tokens: config.warmup_tokens,
                completion_tokens: 0,
                seconds,
                error: Some(message),
            }
        }
    }
}

/// The warm-up generation itself: `MTPLX warmup.` encoded without special
/// tokens, greedy, in the run's decoding mode.
fn warmup_generation(engine: &Engine, config: &EngineConfig) -> Result<Generation> {
    let ids: Vec<i64> = engine
        .tokenizer()
        .encode("MTPLX warmup.", false)
        .map_err(|error| Error::Tokenizer(error.to_string()))?
        .get_ids()
        .iter()
        .map(|&id| i64::from(id))
        .collect();
    let options = GenerateOptions {
        max_tokens: config.warmup_tokens,
        stop_ids: engine.stop_ids(),
        trace: false,
    };
    if config.mtp_depth > 0 {
        engine.generate_mtp(&ids, &options, config.mtp_depth, &mut |_| true)
    } else if config.block_width > 0 {
        engine.generate_block(&ids, &options, config.block_width, &mut |_| true)
    } else {
        engine.generate(
            &ids,
            &options,
            Sampler::new(SamplingParams::greedy()),
            &mut |_| true,
            &mut |_, _| {},
        )
    }
}

/// A request that holds a lane.
struct Running {
    lane: Lane,
    sink: Box<dyn FnMut(Event) -> bool + Send>,
    cancelled: Box<dyn Fn() -> bool + Send>,
    pressure_abort: Option<Arc<AtomicBool>>,
    /// The per-chunk prefill guard, checked before each prefill chunk.
    prefill_guard: Option<crate::admission::PrefillGuard>,
    /// The request's session and what the bank did for it.
    session: Option<(SessionKey, SessionOutcome)>,
    /// An image request's prompt in the bank's keyed view; `None` for text.
    keyed: Option<Vec<i64>>,
}

/// The engine thread's requests and the policy that orders their steps.
struct Serving<'a> {
    engine: &'a Engine,
    config: EngineConfig,
    status: &'a RwLock<EngineStatus>,
    policy: Policy,
    epoch: Instant,
    next_id: u64,
    waiting: BTreeMap<LaneId, Request>,
    running: BTreeMap<LaneId, Running>,
    batched_forwards: u64,
    batched_mtp_rounds: u64,
    largest_batch: usize,
    /// When a request last finished, or when the engine became ready if none
    /// has yet, for the GPU residency keepalive: its attentive window starts
    /// at arming, as Python's `arm_idle_keepalive` does, so the weights the
    /// warm-up wired stay resident until the first request.
    last_done: Option<Instant>,
    bank: Option<Bank>,
    /// What the last bank lookup did, for the next report.
    last_lookup: Option<LastLookup>,
    /// Whether the bank changed since the last report was published.
    bank_dirty: std::cell::Cell<bool>,
    /// The last queued/postcommit memory reading (at most every 0.2 s) and
    /// when it was taken.
    abort_reading: Option<(Instant, crate::admission::GuardReading)>,
}

impl<'a> Serving<'a> {
    fn new(engine: &'a Engine, config: EngineConfig, status: &'a RwLock<EngineStatus>) -> Self {
        Self {
            engine,
            config,
            status,
            policy: Policy::new(config.scheduler),
            epoch: Instant::now(),
            next_id: 0,
            waiting: BTreeMap::new(),
            running: BTreeMap::new(),
            batched_forwards: 0,
            batched_mtp_rounds: 0,
            largest_batch: 0,
            last_done: Some(Instant::now()),
            bank: None,
            last_lookup: None,
            bank_dirty: std::cell::Cell::new(false),
            abort_reading: None,
        }
    }

    fn now(&self) -> Duration {
        self.epoch.elapsed()
    }

    fn idle(&self) -> bool {
        self.waiting.is_empty() && self.running.is_empty()
    }

    fn accept(&mut self, job: Job) {
        match job {
            Job::Generate(request) => {
                let id = LaneId(self.next_id);
                self.next_id += 1;
                self.policy
                    .submit(id, request.priority, request.prompt.len(), self.now());
                self.waiting.insert(id, *request);
            }
            Job::Bank(command, reply) => {
                let work = self.bank_command(command);
                self.bank_dirty.set(true);
                self.publish();
                let _ = reply.send(work);
            }
            Job::Configure {
                mode,
                mtp_depth,
                reply,
            } => {
                let result = self.configure(mode, mtp_depth);
                let _ = reply.send(result);
            }
        }
    }

    /// Change the active drafter and MTP depth between scheduler steps.
    fn configure(&mut self, mode: DraftMode, mtp_depth: usize) -> std::result::Result<(), String> {
        let mtp_loaded = self.engine.mtp_enabled();
        let block_loaded = self.engine.block_size().is_some() && self.config.block_width > 0;
        let resolved = match mode {
            DraftMode::Auto => DraftMode::Auto.resolve(mtp_loaded, block_loaded),
            DraftMode::Ar => DraftMode::Ar,
            DraftMode::Mtp => {
                if !mtp_loaded {
                    return Err("generation_mode 'mtp' requires a runtime loaded with MTP".into());
                }
                if mtp_depth == 0 {
                    return Err("depth must be at least 1".into());
                }
                DraftMode::Mtp
            }
            DraftMode::BlockDrafter => {
                if !block_loaded {
                    return Err(
                        "generation_mode 'block-drafter' requires a runtime loaded with the block drafter"
                            .into(),
                    );
                }
                DraftMode::BlockDrafter
            }
        };
        self.config.mode = resolved;
        if mtp_loaded {
            self.config.mtp_depth = mtp_depth;
        }
        update(self.status, |status| {
            status.generation_mode = Some(resolved.as_str().to_owned());
            if mtp_loaded {
                status.mtp_depth = Some(mtp_depth);
            }
        });
        Ok(())
    }

    /// Run `command` against the bank, between scheduler steps. The store's
    /// own work waits for the caller's thread: the engine thread hands its
    /// handle over instead of locking it.
    fn bank_command(&mut self, command: BankCommand) -> BankWork {
        let last_lookup = self.last_lookup.clone();
        let live = self.running.len();
        // A trim never evicts a conversation that is in flight: its entries
        // are what its next turn restores from, and a lease's entry holds the
        // cache the request is writing (Python's `_in_flight_session_ids`).
        // A waiting request that named its session is protected too; one
        // that will infer its id has no outcome to protect yet.
        let protected: BTreeSet<String> = if matches!(&command, BankCommand::Trim { .. }) {
            self.running
                .values()
                .filter_map(|running| running.session.as_ref())
                .map(|(_, outcome)| outcome.session_id.clone())
                .chain(self.waiting.values().filter_map(|request| {
                    request
                        .session
                        .as_ref()?
                        .named
                        .as_ref()
                        .map(|(session, _)| session.clone())
                }))
                .filter(|session| !session.is_empty())
                .collect()
        } else {
            BTreeSet::new()
        };
        let clear_cache = |clear_mlx_cache: bool| -> (bool, Option<String>) {
            if !clear_mlx_cache {
                return (false, None);
            }
            match mlx_rs::memory::clear_cache() {
                Ok(()) => (true, None),
                Err(error) => (false, Some(error.to_string())),
            }
        };
        let Some(bank) = self.bank.as_mut() else {
            return match command {
                // With no bank to trim, a critical-pressure trim still clears
                // the MLX cache, as Python's memory-pressure loop does.
                BankCommand::Trim {
                    reason,
                    clear_mlx_cache,
                    ..
                } => {
                    let (cache_cleared, cache_error) = clear_cache(clear_mlx_cache);
                    BankWork::Done(BankAnswer::Trimmed {
                        reason,
                        entries: 0,
                        bytes_before: 0,
                        bytes_after: 0,
                        protected_entries: 0,
                        ssd_writes_cancelled: 0,
                        ssd_error: None,
                        cache_cleared,
                        cache_error,
                    })
                }
                _ => BankWork::Done(BankAnswer::NoBank),
            };
        };
        match command {
            BankCommand::Report => {
                bank.refresh_dynamic_ceiling();
                BankWork::Report(Box::new(bank.report(last_lookup)), bank.ssd_admin())
            }
            BankCommand::ClearSession(session) => {
                let ram = bank.clear_session(&session);
                BankWork::ClearSession {
                    ram,
                    session,
                    ssd: bank.ssd_admin(),
                }
            }
            BankCommand::ClearAll => {
                let ram = bank.clear_all();
                BankWork::Done(BankAnswer::CacheCleared {
                    ram_entries: ram.entries,
                    ssd_writes_cancelled: ram.ssd_writes_cancelled,
                    mlx_cache: clear_mlx_cache(live),
                })
            }
            BankCommand::Trim {
                target_bytes,
                reason,
                clear_mlx_cache,
            } => {
                let receipt = bank.trim_to_bytes(target_bytes, reason, &protected);
                let (cache_cleared, cache_error) = clear_cache(clear_mlx_cache);
                BankWork::Done(BankAnswer::Trimmed {
                    reason,
                    entries: receipt.entries,
                    bytes_before: receipt.bytes_before,
                    bytes_after: receipt.bytes_after,
                    protected_entries: receipt.protected_entries,
                    ssd_writes_cancelled: receipt.ssd_writes_cancelled,
                    ssd_error: receipt.ssd_error,
                    cache_cleared,
                    cache_error,
                })
            }
            BankCommand::ArchiveSsd => BankWork::Archive(bank.ssd_admin()),
        }
    }

    /// Drop cancelled requests, give free lanes to waiting ones, then run
    /// what the policy picks.
    fn step(&mut self) {
        // Re-stamp the sessions of live requests each step, Python's guard
        // tick calling `touch_sessions` with the in-flight session ids: a
        // single generation longer than the active-pin TTL keeps its bank
        // entries ahead of idle sessions when a put evicts across sessions.
        let now = Instant::now();
        let live_sessions: BTreeSet<String> = self
            .running
            .values()
            .filter_map(|running| {
                running
                    .session
                    .as_ref()
                    .map(|(_, outcome)| outcome.session_id.clone())
            })
            .chain(self.waiting.values().filter_map(|request| {
                request
                    .session
                    .as_ref()?
                    .named
                    .as_ref()
                    .map(|(session, _)| session.clone())
            }))
            .filter(|session| !session.is_empty())
            .collect();
        if let Some(bank) = self.bank.as_mut() {
            bank.touch_sessions(live_sessions.iter().map(String::as_str), now);
        }
        self.drop_cancelled();
        self.admit();
        self.check_queued_aborts();
        self.check_prefill_guards();
        self.check_postcommit_aborts();
        match self.policy.next_action(self.now()) {
            Action::Idle => {}
            Action::Prefill(id) => {
                let span = tracing::debug_span!(
                    "engine.prefill",
                    lane = id.0,
                    tokens = tracing::field::Empty
                )
                .entered();
                let started = Instant::now();
                if let Some(ran) = self.step_lane(id) {
                    span.record("tokens", ran);
                    self.policy
                        .prefill_ran(id, ran, started.elapsed(), self.now());
                }
            }
            Action::Decode(ids) => {
                let _span = tracing::debug_span!("engine.decode", lanes = ids.len()).entered();
                let started = Instant::now();
                // Each policy answers for its lane's next position first, so
                // a lane whose next position is overlaid runs its round alone.
                for id in &ids {
                    if let Some(running) = self.running.get_mut(id) {
                        running.lane.steer_next();
                    }
                }
                let one_token = self.batch_of(&ids, Lane::batchable);
                let mtp = self.batch_of(&ids, Lane::mtp_batchable);
                if !one_token.is_empty() {
                    self.step_batch(&one_token, BatchKind::OneToken);
                }
                if !mtp.is_empty() {
                    self.step_batch(&mtp, BatchKind::Mtp);
                }
                for &id in ids
                    .iter()
                    .filter(|id| !one_token.contains(id) && !mtp.contains(id))
                {
                    self.step_lane(id);
                }
                self.policy.decode_ran(&ids, started.elapsed(), self.now());
                // Python paces each request's round tail: after a round's
                // tokens go out, before the next round (`generation.py` calls
                // `_apply_thermal_pacing_delay` there). This step's tail is
                // the round tail here, and it paces only while a lane the
                // step decoded still runs. The abort check wakes the pause
                // when every running lane is cancelled; the pause is inert
                // unless a governor publishes a delay.
                if ids.iter().any(|id| self.running.contains_key(id)) {
                    let running = &self.running;
                    let abort = || running.values().all(|r| (r.cancelled)());
                    crate::pacing::pace_decode_round(Some(&abort));
                }
            }
        }
        self.publish();
    }

    /// The seat's host-memory allowance from the status the guard carries.
    fn status_allowance(&self) -> u64 {
        let status = self.status.read().ok();
        let Some(status) = status.as_deref() else {
            return 0;
        };
        let plan = status.memory_plan.as_ref();
        let ram = plan
            .map(|plan| plan.total_ram_bytes)
            .filter(|ram| *ram > 0)
            .or_else(|| {
                status
                    .memory_caps
                    .as_ref()
                    .map(|caps| caps.total_ram_bytes)
                    .filter(|ram| *ram > 0)
            });
        let limit = status
            .memory_caps
            .as_ref()
            .map(|caps| caps.memory_limit_bytes);
        let source = status
            .memory_caps
            .as_ref()
            .map(|caps| caps.memory_limit_source.as_str());
        crate::admission::host_memory_allowance_bytes(ram, limit, source)
    }

    /// One reading for the queued/postcommit checks, at most every 0.2 s.
    fn slow_abort_reading(&mut self, now: Instant) -> crate::admission::GuardReading {
        if let Some((taken, reading)) = self.abort_reading.as_ref()
            && now.saturating_duration_since(*taken) < Duration::from_millis(200)
        {
            return reading.clone();
        }
        let allowance = self.status_allowance();
        let bank_bytes = self.bank.as_ref().map_or(0, |bank| bank.stats().bytes);
        let reading = crate::admission::read_guard_reading(allowance, bank_bytes, 0, 0);
        self.abort_reading = Some((now, reading.clone()));
        reading
    }

    /// The limit and `allow_swap` the queued/postcommit abort lines use.
    fn abort_lines(&self) -> (u64, bool) {
        let status = self.status.read().ok();
        let limit = status
            .as_ref()
            .and_then(|status| status.memory_caps.as_ref())
            .map_or(0, |caps| caps.memory_limit_bytes);
        let allow_swap = status.as_ref().is_some_and(|status| status.allow_swap);
        (limit, allow_swap)
    }

    /// Fail `id` with a queued/postcommit memory abort receipt for the server
    /// to map to its structured 507.
    fn fail_with_abort(&mut self, id: LaneId, verdict: &crate::admission::AbortVerdict) {
        let message = serde_json::to_string(&verdict.receipt).unwrap_or_default();
        if let Some(mut running) = self.running.remove(&id) {
            self.policy.remove(id, true);
            (running.sink)(Event::Failed(format!(
                "{}{message}",
                crate::admission::ADMISSION_ABORT_PREFIX
            )));
        }
    }

    /// Queued abort: a request waiting for a lane stops before its prefill
    /// when the engine or the Mac is already over its hard line (the pressure
    /// abort flag and client cancels are handled in `drop_cancelled`).
    fn check_queued_aborts(&mut self) {
        if self.waiting.is_empty() {
            return;
        }
        let (limit, allow_swap) = self.abort_lines();
        if allow_swap || limit == 0 {
            return;
        }
        let reading = self.slow_abort_reading(Instant::now());
        let ids: Vec<LaneId> = self
            .waiting
            .keys()
            .copied()
            .filter(|id| {
                let Some(request) = self.waiting.get(id) else {
                    return false;
                };
                let input = crate::admission::AbortInput {
                    reading: reading.clone(),
                    reserve_bytes: 0,
                    limit_bytes: limit,
                    allow_swap: false,
                    client_cancelled: false,
                    pressure_abort: false,
                };
                let _ = request;
                matches!(
                    crate::admission::queued_abort(&input).map(|verdict| verdict.reason),
                    Some(
                        crate::admission::AbortReason::EngineLimit
                            | crate::admission::AbortReason::SystemAbortFloor
                    )
                )
            })
            .collect();
        let input = crate::admission::AbortInput {
            reading,
            reserve_bytes: 0,
            limit_bytes: limit,
            allow_swap: false,
            client_cancelled: false,
            pressure_abort: false,
        };
        let Some(verdict) = crate::admission::queued_abort(&input) else {
            return;
        };
        for id in ids {
            if let Some(mut request) = self.waiting.remove(&id) {
                self.policy.remove(id, true);
                update(self.status, |s| {
                    s.queued_requests = s.queued_requests.saturating_sub(1);
                });
                let message = serde_json::to_string(&verdict.receipt).unwrap_or_default();
                (request.sink)(Event::Failed(format!(
                    "{}{message}",
                    crate::admission::ADMISSION_ABORT_PREFIX
                )));
            }
        }
    }

    /// Per-chunk prefill guard: before each prefill step of a lane that has a
    /// guard, read the engine and the Mac and stop the request if a line is
    /// crossed (after one shed of the allocator pool and idle bank entries).
    /// The engine thread never sends itself a bank command: the shed trims
    /// the bank directly and clears MLX's pool itself.
    fn check_prefill_guards(&mut self) {
        let ids: Vec<LaneId> = self
            .running
            .iter()
            .filter(|(_, running)| {
                running.prefill_guard.is_some() && running.lane.abortable_by_pressure()
            })
            .map(|(&id, _)| id)
            .collect();
        if ids.is_empty() {
            return;
        }
        let now = Instant::now();
        let now_s = self.now().as_secs_f64();
        let protected: BTreeSet<String> = self
            .running
            .values()
            .filter_map(|running| {
                running
                    .session
                    .as_ref()
                    .map(|(_, outcome)| outcome.session_id.clone())
            })
            .chain(self.waiting.values().filter_map(|request| {
                request
                    .session
                    .as_ref()?
                    .named
                    .as_ref()
                    .map(|(session, _)| session.clone())
            }))
            .filter(|session| !session.is_empty())
            .collect();
        for id in ids {
            let Some(mut guard) = self
                .running
                .get_mut(&id)
                .and_then(|running| running.prefill_guard.take())
            else {
                continue;
            };
            let allowance = guard.host_allowance_bytes();
            let mut read = || crate::admission::read_guard_reading(allowance, 0, 0, 0);
            let bank = &mut self.bank;
            let protected = protected.clone();
            let mut shed = |verdict: &crate::admission::GuardVerdict| -> crate::admission::ShedOutcome {
                let mut receipt = serde_json::Map::new();
                let mut released = 0_u64;
                let mut pool_bytes = 0_u64;
                if let Ok((pool, cleared)) = crate::admission::release_allocator_pool() {
                    pool_bytes = cleared;
                    receipt.insert("pool_bytes".to_owned(), json!(pool));
                    receipt.insert("pool_released_bytes".to_owned(), json!(cleared));
                }
                let target = match verdict.reason {
                    Some(crate::admission::GuardReason::EngineLimit) => verdict
                        .engine
                        .map(|engine| engine.saturating_add(verdict.reserve).saturating_sub(verdict.limit)),
                    Some(crate::admission::GuardReason::UnderAbortFloor) => {
                        verdict.reading.as_ref().map(|reading| {
                            verdict
                                .abort_floor
                                .unwrap_or(0)
                                .saturating_add(verdict.reserve)
                                .saturating_sub(reading.available_bytes)
                                .saturating_sub(verdict.pool)
                        })
                    }
                    _ => None,
                };
                receipt.insert("target_bytes".to_owned(), json!(target));
                if let Some(engine_bank) = bank.as_mut() {
                    let bank_bytes = engine_bank.stats().bytes;
                    let wanted = target.unwrap_or(bank_bytes);
                    if wanted > 0 && bank_bytes > 0 {
                        let trim = engine_bank.trim_to_bytes(
                            bank_bytes.saturating_sub(wanted),
                            BankTrimReason::MemoryPressureCritical,
                            &protected,
                        );
                        released = trim.bytes_before.saturating_sub(trim.bytes_after);
                        receipt.insert("bank_entries".to_owned(), json!(trim.entries));
                        receipt.insert(
                            "bank_protected_entries".to_owned(),
                            json!(trim.protected_entries),
                        );
                        receipt.insert("bank_freed_bytes".to_owned(), json!(released));
                    }
                }
                crate::admission::ShedOutcome {
                    released_bytes: released,
                    pool_bytes,
                    receipt: serde_json::Value::Object(receipt),
                }
            };
            let tripped = guard.check(now_s, &mut read, &mut shed);
            if let Some(tripped) = tripped {
                let message = serde_json::to_string(&tripped).unwrap_or_default();
                if let Some(mut running) = self.running.remove(&id) {
                    self.policy.remove(id, true);
                    (running.sink)(Event::Failed(format!(
                        "{}{message}",
                        crate::admission::PREFILL_SYSTEM_ABORT_PREFIX
                    )));
                }
            } else if let Some(running) = self.running.get_mut(&id) {
                running.prefill_guard = Some(guard);
            }
        }
        let _ = now;
    }

    /// Postcommit abort: a running lane stops at its next step when the engine
    /// or the Mac is past its hard line. The sustained-pressure flag keeps its
    /// existing lane rules (only prefilling/block lanes stop); this covers the
    /// hard engine limit and the Mac's abort floor for decode lanes too.
    fn check_postcommit_aborts(&mut self) {
        if self.running.is_empty() {
            return;
        }
        let (limit, allow_swap) = self.abort_lines();
        if allow_swap || limit == 0 {
            return;
        }
        let reading = self.slow_abort_reading(Instant::now());
        let input = crate::admission::AbortInput {
            reading,
            reserve_bytes: 0,
            limit_bytes: limit,
            allow_swap: false,
            client_cancelled: false,
            pressure_abort: false,
        };
        let Some(verdict) = crate::admission::postcommit_abort(&input) else {
            return;
        };
        if !matches!(
            verdict.reason,
            crate::admission::AbortReason::EngineLimit
                | crate::admission::AbortReason::SystemAbortFloor
        ) {
            return;
        }
        let ids: Vec<LaneId> = self.running.keys().copied().collect();
        for id in ids {
            self.fail_with_abort(id, &verdict);
        }
    }

    fn drop_cancelled(&mut self) {
        // The guard's sustained-critical abort arms a flag every request
        // carries. It stops prefill chunks and block-drafter decode rounds
        // before their next step; one-token and MTP decode lanes keep
        // running, as Python's do. The aborted listener receives a failure
        // sentinel, which the server answers with 507 rather than a silent
        // client cancellation.
        let pressure: Vec<LaneId> = self
            .running
            .iter()
            .filter(|(_, running)| {
                running.lane.abortable_by_pressure()
                    && running
                        .pressure_abort
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::Relaxed))
            })
            .map(|(&id, _)| id)
            .collect();
        for id in pressure {
            if let Some(mut running) = self.running.remove(&id) {
                self.policy.remove(id, true);
                (running.sink)(Event::Failed(PRESSURE_ABORT_SENTINEL.to_owned()));
            }
        }
        let waiting: Vec<LaneId> = self
            .waiting
            .iter()
            .filter(|(_, request)| (request.cancelled)())
            .map(|(&id, _)| id)
            .collect();
        for id in waiting {
            if let Some(mut request) = self.waiting.remove(&id) {
                self.policy.remove(id, true);
                update(self.status, |s| {
                    s.queued_requests = s.queued_requests.saturating_sub(1);
                });
                (request.sink)(Event::Done(cancelled_before_start()));
            }
        }
        // A request waiting for a lane whose pressure abort is armed stops
        // here, before it ever prefills, with the same 507 sentinel a running
        // prefill gets (the queued abort check).
        let waiting_pressure: Vec<LaneId> = self
            .waiting
            .iter()
            .filter(|(_, request)| {
                request
                    .pressure_abort
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::Relaxed))
            })
            .map(|(&id, _)| id)
            .collect();
        for id in waiting_pressure {
            if let Some(mut request) = self.waiting.remove(&id) {
                self.policy.remove(id, true);
                update(self.status, |s| {
                    s.queued_requests = s.queued_requests.saturating_sub(1);
                });
                (request.sink)(Event::Failed(PRESSURE_ABORT_SENTINEL.to_owned()));
            }
        }
        let running: Vec<LaneId> = self
            .running
            .iter()
            .filter(|(_, running)| (running.cancelled)())
            .map(|(&id, _)| id)
            .collect();
        for id in running {
            if let Some(running) = self.running.get_mut(&id) {
                running.lane.cancel();
            }
            self.finish(id);
        }
    }

    fn admit(&mut self) {
        for id in self.policy.admit() {
            let Some(mut request) = self.waiting.remove(&id) else {
                // Never happens: the policy and the loop add and remove ids
                // together. Were it to, the policy would pick a lane nothing
                // can step, forever.
                self.policy.remove(id, true);
                continue;
            };
            update(self.status, |s| {
                s.queued_requests = s.queued_requests.saturating_sub(1);
                s.last_prompt_tokens = Some(request.prompt.len());
            });
            let stop_ids = request
                .stop_ids
                .take()
                .unwrap_or_else(|| self.engine.stop_ids().clone());
            let mode = match self.mode(&request, &stop_ids) {
                Ok(mode) => mode,
                Err(error) => {
                    self.policy.remove(id, true);
                    (request.sink)(Event::Failed(error.to_string()));
                    continue;
                }
            };
            let vision = request
                .vision
                .take()
                .map(|input| self.engine.vision_prompt(&request.prompt, &input))
                .transpose();
            let (vision, keyed) = match vision {
                Ok(Some(lane)) => {
                    let resident = self.engine.vision_resident_bytes();
                    update(self.status, |s| s.vision_resident_bytes = Some(resident));
                    (Ok(Some(lane.prompt)), Some(lane.keyed))
                }
                Ok(None) => (Ok(None), None),
                Err(error) => (Err(error), None),
            };
            // Every image pad has one id, so the bank matches an image prompt
            // in its keyed view, by the images' content.
            let (banking, session) = if request.score_top_k.is_some() || vision.is_err() {
                (Banking::default(), None)
            } else {
                let lookup = keyed.as_deref().unwrap_or(&request.prompt);
                self.bank_lookup(lookup, request.session.take(), &mode)
            };
            let policy = request.policy.take();
            let prefill_guard = request.prefill_guard.take();
            let prefill_chunk = request.prefill_chunk_tokens;
            let started = vision
                .and_then(|vision| {
                    self.engine
                        .start_lane_banked(
                            &request.prompt,
                            request.max_tokens,
                            stop_ids,
                            lane_trace(),
                            mode,
                            banking,
                        )
                        .and_then(|lane| lane.with_vision(vision))
                })
                .map(|mut lane| {
                    if let Some(chunk) = prefill_chunk {
                        lane.set_prefill_width(chunk);
                    }
                    lane.with_first_logprobs(request.logprobs_top_k)
                        .with_policy(policy)
                });
            match started {
                Ok(lane) => {
                    // The policy counted the whole prompt at submit; a lane
                    // restored from the bank has its prefix in the cache
                    // already (none for a cold lane).
                    self.policy.prefill_restored(id, lane.prompt_tokens_done());
                    self.running.insert(
                        id,
                        Running {
                            lane,
                            sink: request.sink,
                            cancelled: request.cancelled,
                            pressure_abort: request.pressure_abort,
                            prefill_guard,
                            session,
                            keyed,
                        },
                    );
                }
                Err(error) => {
                    self.policy.remove(id, true);
                    (request.sink)(Event::Failed(error.to_string()));
                }
            }
        }
    }

    /// The session bank's part in a new lane for `prompt`: what to restore
    /// and whether to keep checkpoints, and the session with the bank's
    /// outcome. No bank, or no session, leaves the bank out; a bypass
    /// reports its reason and neither restores nor commits.
    fn bank_lookup(
        &mut self,
        prompt: &[i64],
        session: Option<SessionKey>,
        mode: &LaneMode,
    ) -> (Banking, Option<(SessionKey, SessionOutcome)>) {
        let (Some(bank), Some(key)) = (self.bank.as_mut(), session) else {
            return (Banking::default(), None);
        };
        if let Some(reason) = key.bypass {
            let (session_id, session_source) = key
                .named
                .clone()
                .unwrap_or_else(|| (String::new(), "none".to_owned()));
            let outcome = SessionOutcome {
                session_id,
                session_source,
                hit: false,
                miss_reason: Some(reason.as_str().to_owned()),
                cached_tokens: 0,
                new_prefill_tokens: prompt.len(),
                source: "none".to_owned(),
                restore_seconds: 0.0,
                precision: None,
            };
            return (Banking::default(), Some((key, outcome)));
        }
        let needs = match mode {
            LaneMode::OneToken(_) => Needs::Trunk,
            LaneMode::Mtp(_) | LaneMode::MtpSampled { .. } => Needs::Head,
            LaneMode::Block { .. } => Needs::Ring,
            // Scoring starts cold and banks nothing.
            LaneMode::Score(_) => return (Banking::default(), None),
        };
        let inexact = bank.inexact_for(&key);
        let (restore, outcome) = bank.lookup(self.engine, prompt, &key, needs);
        // The bank keeps no checkpoint inside an image (`key_images`), so no
        // restore cuts one. A checkpoint holds the recurrent state, so the
        // restored lane re-forwards nothing.
        debug_assert!(restore.as_ref().is_none_or(|restore| {
            image_safe_restore_len(prompt, restore.position, false) == restore.position
        }));
        self.last_lookup = self
            .bank
            .as_ref()
            .map(|bank| bank.diagnose(prompt, &key, &outcome));
        self.bank_dirty.set(true);
        (
            Banking {
                restore,
                keep: true,
                inexact,
            },
            Some((key, outcome)),
        )
    }

    /// A scoring request scores; greedy requests draft with the loaded
    /// drafter (a sampling policy caps their drafts); sampled ones draft
    /// only under sampled speculation; the rest, and
    /// any that asked for logprobs, decode one token at a time
    /// (`EngineConfig::lane_mode`). A `response_format`-constrained request
    /// always takes the one-token AR lane, with the grammar bound to its
    /// sampler; its verify rows would otherwise go unmasked.
    ///
    /// # Errors
    ///
    /// Fails when the constraint cannot be bound (a non-ByteLevel
    /// tokenizer) or is combined with a combination this server refuses
    /// (scoring, or first-token logprobs).
    fn mode(&self, request: &Request, stop_ids: &BTreeSet<i64>) -> Result<LaneMode> {
        if let Some(top_k) = request.score_top_k {
            if request.constraint.is_some() {
                return Err(Error::Request(
                    "response_format constrained decoding cannot be combined with prompt scoring"
                        .into(),
                ));
            }
            return Ok(LaneMode::Score(top_k));
        }
        let sampler = Sampler::new(request.sampling);
        if let Some(spec) = &request.constraint {
            if request.logprobs_top_k.is_some() {
                return Err(Error::Request(
                    "response_format constrained decoding cannot be combined with logprobs".into(),
                ));
            }
            let constraint = crate::constrained::ConstraintRuntime::new(
                spec,
                self.engine.tokenizer(),
                &request.prompt,
                stop_ids,
            )?;
            return Ok(LaneMode::OneToken(sampler.with_constraint(constraint)));
        }
        Ok(self.config.lane_mode(
            sampler,
            request.prompt.len(),
            request.logprobs_top_k.is_some(),
            Drafters {
                block: self.engine.block_size().is_some(),
                mtp: self.engine.mtp_enabled(),
            },
        ))
    }

    /// One step of lane `id`; the prompt tokens it ran, unless it failed.
    fn step_lane(&mut self, id: LaneId) -> Option<usize> {
        let engine = self.engine;
        let Some(running) = self.running.get_mut(&id) else {
            self.policy.remove(id, true);
            return None;
        };
        let Running { lane, sink, .. } = running;
        let before = lane.prompt_tokens_done();
        let stepped =
            engine.lane_step(lane, &mut |token| sink(Event::Token(token)), &mut |_, _| {});
        match stepped {
            Ok(()) => {
                let ran = lane.prompt_tokens_done().saturating_sub(before);
                if lane.finished().is_some() {
                    self.finish(id);
                }
                Some(ran)
            }
            Err(error) => {
                if let Some(mut running) = self.running.remove(&id) {
                    self.policy.remove(id, true);
                    (running.sink)(Event::Failed(error.to_string()));
                }
                None
            }
        }
    }

    /// The lanes of `ids` that `fits` and that can step as one batch: two
    /// or more, unless batching is off.
    fn batch_of(&self, ids: &[LaneId], fits: fn(&Lane) -> bool) -> Vec<LaneId> {
        if self.config.batching == DecodeBatching::Interleave {
            return Vec::new();
        }
        let batch: Vec<LaneId> = ids
            .iter()
            .copied()
            .filter(|id| self.running.get(id).is_some_and(|r| fits(&r.lane)))
            .collect();
        if batch.len() >= 2 { batch } else { Vec::new() }
    }

    /// One decode step of the lanes `ids` together: a one-token round with
    /// one forward for the lanes that go on, or an MTP round with shared
    /// draft and verify forwards. A lane whose own sampling fails fails
    /// alone; a failed forward fails every request in it.
    fn step_batch(&mut self, ids: &[LaneId], kind: BatchKind) {
        let engine = self.engine;
        let batching = self.config.batching;
        let mut order = Vec::with_capacity(ids.len());
        let mut lanes = Vec::with_capacity(ids.len());
        let mut sinks = Vec::with_capacity(ids.len());
        for (id, running) in &mut self.running {
            if ids.contains(id) {
                let Running { lane, sink, .. } = running;
                order.push(*id);
                lanes.push(lane);
                sinks.push(sink);
            }
        }
        let mut on_token = |index: usize, token| {
            sinks
                .get_mut(index)
                .is_some_and(|sink| sink(Event::Token(token)))
        };
        let stepped = match kind {
            BatchKind::OneToken => engine.one_token_round(&mut lanes, batching, &mut on_token),
            BatchKind::Mtp => engine.mtp_round(&mut lanes, batching, &mut on_token),
        };
        drop(lanes);
        match stepped {
            Ok(outcome) => {
                if outcome.batch >= 2 {
                    match kind {
                        BatchKind::OneToken => self.batched_forwards += 1,
                        BatchKind::Mtp => self.batched_mtp_rounds += 1,
                    }
                }
                self.largest_batch = self.largest_batch.max(outcome.batch);
                for (index, error) in outcome.failed {
                    let Some(&id) = order.get(index) else {
                        continue;
                    };
                    if let Some(mut running) = self.running.remove(&id) {
                        self.policy.remove(id, true);
                        (running.sink)(Event::Failed(error.to_string()));
                    }
                }
                for id in order {
                    if self
                        .running
                        .get(&id)
                        .is_some_and(|running| running.lane.finished().is_some())
                    {
                        self.finish(id);
                    }
                }
            }
            Err(error) => {
                let message = error.to_string();
                for id in order {
                    if let Some(mut running) = self.running.remove(&id) {
                        self.policy.remove(id, true);
                        (running.sink)(Event::Failed(message.clone()));
                    }
                }
            }
        }
    }

    /// Hand a finished or cancelled lane's generation to its listener.
    fn finish(&mut self, id: LaneId) {
        let Some(running) = self.running.remove(&id) else {
            return;
        };
        // The keepalive watches this: a request finishing restarts the
        // attentive window.
        self.last_done = Some(Instant::now());
        let Running {
            mut lane,
            mut sink,
            session,
            keyed,
            ..
        } = running;
        let prompt_len = lane.prompt_len();
        let commit_ceiling = self
            .bank
            .as_ref()
            .is_some_and(Bank::dynamic_ceiling_enabled)
            .then(|| {
                let plan = self.status.read().ok()?.memory_plan.clone()?;
                if !plan.available {
                    return None;
                }
                let active = mlx_rs::memory::active_memory()
                    .ok()
                    .and_then(|bytes| u64::try_from(bytes).ok());
                let peak = mlx_rs::memory::peak_memory()
                    .ok()
                    .and_then(|bytes| u64::try_from(bytes).ok());
                Some(CommitCeiling {
                    plan,
                    readings: active.zip(peak),
                })
            })
            .flatten();
        // The commit moves handles only, so no stream waits behind it.
        if let (Some(bank), Some((key, outcome))) = (self.bank.as_mut(), session.as_ref())
            && let Some(mut commit) = lane.take_commit()
        {
            if let Some(keyed) = &keyed {
                key_images(&mut commit, keyed);
            }
            bank.commit(commit, key, &outcome.session_id, commit_ceiling.as_ref());
            self.bank_dirty.set(true);
        }
        let mut generation = lane.into_generation();
        generation.session = session.map(|(_, outcome)| Box::new(outcome));
        self.policy
            .remove(id, generation.finish_reason == FinishReason::Cancelled);
        let count = generation.tokens.len();
        let per_second = |n: usize, seconds: f64| {
            (n > 0 && seconds > 0.0)
                .then(|| u32::try_from(n).map_or(f64::from(u32::MAX), f64::from) / seconds)
        };
        let decode = per_second(count.saturating_sub(1), generation.decode_seconds);
        let prefill = per_second(prompt_len, generation.prefill_seconds);
        let acceptance = generation
            .speculation
            .as_ref()
            .and_then(|stats| stats.acceptance_rate());
        // A block request's widths: Python's settings report the last
        // request's dominant width as `block_draft_width` and its counts in
        // `smode_runtime.last_verify_width_counts`. MTP rounds carry no
        // verify-width counts and leave the last block request's readings.
        let width_counts = generation
            .speculation
            .as_ref()
            .map(|stats| stats.verify_width_counts.clone())
            .filter(|counts| !counts.is_empty());
        update(self.status, |s| {
            s.requests_served += 1;
            if acceptance.is_some() {
                s.last_acceptance_rate = acceptance;
            }
            s.tokens_generated += u64::try_from(count).unwrap_or(u64::MAX);
            s.last_decode_tokens_per_second = decode;
            s.last_prefill_tokens_per_second = prefill;
            if let Some(counts) = width_counts {
                s.active_block_width = dominant_width(&counts);
                s.last_verify_width_counts = counts;
            }
        });
        sink(Event::Done(generation));
    }

    /// Put the scheduler's state where status readers see it.
    fn publish(&mut self) {
        let active: usize = self.running.values().map(|r| r.lane.generated()).sum();
        let busy = !self.idle();
        let report = self.bank_dirty.replace(false).then(|| {
            self.bank.as_mut().map(|bank| {
                bank.refresh_dynamic_ceiling();
                bank.report(self.last_lookup.clone())
            })
        });
        update(self.status, |s| {
            s.state = if busy {
                EngineState::Busy
            } else {
                EngineState::Ready
            };
            s.active_requests = self.running.len();
            s.active_generated_tokens = busy.then_some(active);
            s.scheduler = self.policy.stats();
            s.batched_forwards = self.batched_forwards;
            s.batched_mtp_rounds = self.batched_mtp_rounds;
            s.largest_batch = self.largest_batch;
            s.session_bank = self.bank.as_ref().map(Bank::stats);
            if let Some(report) = report {
                s.bank_report = report;
            }
        });
    }
}

/// Clear the MLX cache, unless a lane is decoding: the cache holds only
/// buffers no array uses, but a running lane would have to allocate them
/// again on its next forward (the Python server skips it then too).
fn clear_mlx_cache(live: usize) -> MlxCacheCleanup {
    let (cleared, reason) = if live > 0 {
        (false, "live_decoders_active".to_owned())
    } else {
        match mlx_rs::memory::clear_cache() {
            Ok(()) => (true, "admin_cache_clear".to_owned()),
            Err(_) => (false, "clear_cache_error".to_owned()),
        }
    };
    MlxCacheCleanup {
        cleared,
        reason,
        live_decoding_count: live,
        peak_memory_reset: mlx_rs::memory::reset_peak_memory().is_ok(),
    }
}

/// Which round [`Serving::step_batch`] runs.
#[derive(Debug, Clone, Copy)]
enum BatchKind {
    OneToken,
    Mtp,
}

/// The generation of a request cancelled before it got a lane.
fn cancelled_before_start() -> Generation {
    Generation {
        tokens: Vec::new(),
        finish_reason: FinishReason::Cancelled,
        prefill_seconds: 0.0,
        decode_seconds: 0.0,
        trace: Vec::new(),
        speculation: None,
        first_token_logprobs: None,
        session: None,
        prompt_scores: None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{
        BTreeMap, DraftMode, Drafters, EngineConfig, EngineStatus, Job, LONG_CONTEXT_ROWS,
        LONG_CONTEXT_TOKENS, RecvTimeoutError, block_width_candidates, dominant_width, next_job,
        trace_switch,
    };
    use crate::memory::Keepalive;
    use crate::{LaneMode, Sampler, SamplingParams};

    /// Once no request has finished within the attentive window the beats
    /// stop and the wait becomes the blocking one: dropping the sender ends
    /// it with a disconnect, and the beat count stays near the window's share
    /// of the interval (30 ms at 5 ms beats, so 6, plus slack for scheduling)
    /// instead of running for the whole idle wait.
    #[test]
    fn next_job_stops_beating_when_the_attentive_window_ends() {
        let keepalive = Keepalive::new(
            true,
            true,
            Duration::from_millis(5),
            Duration::from_millis(30),
        );
        let (sender, receiver) = mpsc::channel::<Job>();
        let last_done = Some(Instant::now());
        let helper = thread::spawn(move || {
            let mut beats = 0usize;
            let outcome = next_job(None, &keepalive, last_done, &receiver, &mut || beats += 1);
            (outcome, beats, Instant::now())
        });
        thread::sleep(Duration::from_millis(200));
        let dropped_at = Instant::now();
        drop(sender);
        let (outcome, beats, returned_at) = helper.join().expect("the helper thread panicked");
        assert!(matches!(outcome, Err(RecvTimeoutError::Disconnected)));
        // The wait only ended when the sender went away.
        assert!(returned_at >= dropped_at);
        assert!(
            beats <= 8,
            "the keepalive beat {beats} times, past its window"
        );
    }

    #[test]
    fn trace_switch_is_off_unless_set_on() {
        assert!(!trace_switch(None));
        assert!(!trace_switch(Some("")));
        assert!(!trace_switch(Some("0")));
        assert!(!trace_switch(Some("off")));
        assert!(!trace_switch(Some("no")));
        assert!(trace_switch(Some("1")));
        assert!(trace_switch(Some(" TRUE ")));
        assert!(trace_switch(Some("yes")));
        assert!(trace_switch(Some("on")));
    }

    fn config(width: usize, adaptive: bool) -> EngineConfig {
        EngineConfig {
            block_width: width,
            adaptive_block_width: adaptive,
            ..EngineConfig::default()
        }
    }

    #[test]
    fn adaptive_capping_is_off_unless_asked() {
        // Without the flag a server must behave exactly as before it existed; the short-context
        // numbers stay valid only if the default path is inert.
        let c = config(6, false);
        assert_eq!(c.drafted_width(0), 6);
        assert_eq!(c.drafted_width(LONG_CONTEXT_TOKENS), 6);
        assert_eq!(c.drafted_width(1_000_000), 6);
    }

    #[test]
    fn adaptive_narrows_only_at_long_context() {
        let c = config(6, true);
        assert_eq!(
            c.drafted_width(LONG_CONTEXT_TOKENS - 1),
            6,
            "short keeps the width"
        );
        assert_eq!(
            c.drafted_width(LONG_CONTEXT_TOKENS),
            LONG_CONTEXT_ROWS,
            "the threshold itself caps"
        );
        assert_eq!(
            c.drafted_width(120_000),
            LONG_CONTEXT_ROWS,
            "served context caps"
        );
    }

    #[test]
    fn adaptive_never_widens_a_narrow_setting() {
        // The cap is a ceiling, not a target: a server tuned to width 2 must not be pushed to 4 by
        // turning the feature on, or "adaptive" would silently make it draft more.
        let c = config(2, true);
        assert_eq!(c.drafted_width(0), 2);
        assert_eq!(c.drafted_width(99_999), 2);
        assert_eq!(config(3, true).drafted_width(99_999), 3);
    }

    #[test]
    fn a_capped_width_still_passes_the_drafter_validation() {
        // Lane::new rejects a width outside 2..=block_size, so the cap must land inside it for the
        // smallest pack block as well as this one's 8.
        for block_size in 2..=16 {
            for requested in 2..=block_size {
                let capped = config(requested, true).drafted_width(LONG_CONTEXT_TOKENS);
                assert!(
                    (2..=block_size).contains(&capped),
                    "block_size {block_size}: {requested} capped to {capped}"
                );
            }
        }
    }

    #[test]
    fn the_default_config_leaves_drafting_alone() {
        let c = EngineConfig::default();
        assert!(
            !c.adaptive_block_width,
            "adaptive must not be on by default"
        );
        assert_eq!(c.drafted_width(500_000), 0, "no drafter, so no width");
    }

    const MTP_ONLY: Drafters = Drafters {
        block: false,
        mtp: true,
    };
    const BLOCK_ONLY: Drafters = Drafters {
        block: true,
        mtp: false,
    };

    fn greedy() -> Sampler {
        Sampler::new(SamplingParams::greedy())
    }

    fn sampled() -> Sampler {
        Sampler::new(SamplingParams {
            temperature: 0.7,
            seed: Some(7),
            ..SamplingParams::greedy()
        })
    }

    /// Whether `mode` decodes one token at a time with the request's own
    /// sampler, its temperature kept.
    fn keeps_its_sampler(mode: &LaneMode) -> bool {
        matches!(mode, LaneMode::OneToken(sampler) if !sampler.is_greedy())
    }

    #[test]
    fn a_sampled_request_drafts_with_the_mtp_head_only_when_on_and_never_greedily() {
        let with_top_k = || {
            Sampler::new(SamplingParams {
                temperature: 0.7,
                top_k: 20,
                ..SamplingParams::greedy()
            })
        };
        let on = EngineConfig {
            mtp_depth: 3,
            sampled_speculation: true,
            draft_temperature: 0.9,
            ..EngineConfig::default()
        };
        // A block width on a pack without a block drafter falls through to the same place.
        let wide = EngineConfig {
            block_width: 4,
            ..on
        };
        for c in [&on, &wide] {
            let LaneMode::MtpSampled {
                depth: 3,
                sampler,
                draft_temperature,
            } = c.lane_mode(with_top_k(), 100, false, MTP_ONLY)
            else {
                panic!("a sampled request did not draft");
            };
            assert!(!sampler.is_greedy());
            assert!((draft_temperature - 0.9).abs() < f64::EPSILON);
            // Without a top-k a verify's rows cannot be read sparsely.
            assert!(keeps_its_sampler(&c.lane_mode(
                sampled(),
                100,
                false,
                MTP_ONLY
            )));
            assert!(keeps_its_sampler(&c.lane_mode(
                with_top_k(),
                100,
                true,
                MTP_ONLY
            )));
        }
        let off = EngineConfig {
            sampled_speculation: false,
            ..on
        };
        assert!(keeps_its_sampler(&off.lane_mode(
            with_top_k(),
            100,
            false,
            MTP_ONLY
        )));
    }

    #[test]
    fn a_greedy_request_still_drafts_with_the_mtp_head() {
        for sampled_speculation in [false, true] {
            let c = EngineConfig {
                mtp_depth: 3,
                sampled_speculation,
                ..EngineConfig::default()
            };
            assert!(matches!(
                c.lane_mode(greedy(), 100, false, MTP_ONLY),
                LaneMode::Mtp(3)
            ));
        }
        // Without the head there is nothing to draft with.
        let c = EngineConfig {
            mtp_depth: 3,
            ..EngineConfig::default()
        };
        assert!(matches!(
            c.lane_mode(greedy(), 100, false, BLOCK_ONLY),
            LaneMode::OneToken(_)
        ));
    }

    #[test]
    fn sampled_speculation_drafts_with_the_block_drafter_only_when_on() {
        let off = config(4, false);
        let mode = off.lane_mode(sampled(), 100, false, BLOCK_ONLY);
        assert!(keeps_its_sampler(&mode));
        let on = EngineConfig {
            sampled_speculation: true,
            ..off
        };
        // The round chain-rejects against the request's own sampler.
        assert!(matches!(
            on.lane_mode(sampled(), 100, false, BLOCK_ONLY),
            LaneMode::Block {
                width: 4,
                sampler: Some(_),
                ..
            }
        ));
        // A greedy request keeps its argmax chain either way.
        for c in [off, on] {
            assert!(matches!(
                c.lane_mode(greedy(), 100, false, BLOCK_ONLY),
                LaneMode::Block {
                    width: 4,
                    sampler: None,
                    ..
                }
            ));
        }
    }

    #[test]
    fn a_request_for_logprobs_decodes_one_token_at_a_time() {
        let c = EngineConfig {
            sampled_speculation: true,
            ..config(4, false)
        };
        assert!(matches!(
            c.lane_mode(greedy(), 100, true, BLOCK_ONLY),
            LaneMode::OneToken(_)
        ));
        let mode = c.lane_mode(sampled(), 100, true, BLOCK_ONLY);
        assert!(keeps_its_sampler(&mode));
    }

    /// With both drafters loaded, the explicit mode chooses the lane and
    /// `Auto` keeps the block drafter preference; a mode whose drafter is not
    /// loaded falls back to one-token decoding.
    #[test]
    fn both_drafters_load_and_the_mode_selects_the_lane() {
        let both = Drafters {
            block: true,
            mtp: true,
        };
        let base = EngineConfig {
            mtp_depth: 2,
            block_width: 8,
            ..EngineConfig::default()
        };
        assert!(matches!(
            base.lane_mode(greedy(), 100, false, both),
            LaneMode::Block { width: 8, .. }
        ));
        let mtp = EngineConfig {
            mode: DraftMode::Mtp,
            ..base
        };
        assert!(matches!(
            mtp.lane_mode(greedy(), 100, false, both),
            LaneMode::Mtp(2)
        ));
        let block = EngineConfig {
            mode: DraftMode::BlockDrafter,
            ..base
        };
        assert!(matches!(
            block.lane_mode(greedy(), 100, false, both),
            LaneMode::Block { width: 8, .. }
        ));
        let ar = EngineConfig {
            mode: DraftMode::Ar,
            ..base
        };
        assert!(matches!(
            ar.lane_mode(greedy(), 100, false, both),
            LaneMode::OneToken(_)
        ));
        assert!(matches!(
            mtp.lane_mode(greedy(), 100, false, BLOCK_ONLY),
            LaneMode::OneToken(_)
        ));
        assert!(matches!(
            block.lane_mode(greedy(), 100, false, MTP_ONLY),
            LaneMode::OneToken(_)
        ));
        assert_eq!(base.effective_mode(true, true), DraftMode::BlockDrafter);
        assert_eq!(base.effective_mode(true, false), DraftMode::Mtp);
        assert_eq!(base.effective_mode(false, false), DraftMode::Ar);
        assert_eq!(ar.effective_mode(true, true), DraftMode::Ar);
    }

    /// The production width policy reports the cost controller's pair at
    /// width 8, while an explicit fixed width keeps its single candidate and
    /// `--adaptive-block-width` keeps its capped pair.
    #[test]
    fn the_block_width_policy_reports_its_candidates() {
        assert_eq!(block_width_candidates(8, false, true), vec![4, 8]);
        assert_eq!(block_width_candidates(8, false, false), vec![8]);
        assert_eq!(block_width_candidates(8, true, false), vec![4, 8]);
        assert_eq!(block_width_candidates(6, true, false), vec![4, 6]);
        assert_eq!(block_width_candidates(4, false, true), vec![4]);
        assert!(block_width_candidates(0, false, true).is_empty());
    }

    #[test]
    fn a_requests_dominant_width_breaks_ties_to_the_wider() {
        let mut counts = BTreeMap::new();
        assert_eq!(dominant_width(&counts), None);
        counts.insert(4, 1);
        counts.insert(8, 2);
        assert_eq!(dominant_width(&counts), Some(8));
        counts.insert(4, 2);
        assert_eq!(dominant_width(&counts), Some(8), "a tie goes to the wider");
        counts.insert(4, 3);
        assert_eq!(dominant_width(&counts), Some(4));
    }

    /// `/health` carries Python's draft-head receipt fields at the top level,
    /// including the not-installed shape a runtime with no drafter reports.
    #[test]
    fn draft_head_health_fields_follow_pythons_health() {
        let installed: EngineStatus = serde_json::from_value(serde_json::json!({
            "state": "ready",
            "pack": "/packs/q",
            "draft_lm_head": {
                "original": {"bits": 8, "group_size": 64, "mode": "affine",
                             "weight_shape": [248320, 512], "scales_shape": [248320, 32]},
                "draft_only": {"bits": 4, "group_size": 64, "mode": "affine",
                               "weight_shape": [248320, 256], "scales_shape": [248320, 32]},
                "frspec": {"installed": true, "n": 65536}
            },
            "draft_head_identity": "dc350fd786120c26",
            "draft_head_formats": {"bfloat16": 10, "8-bit affine, group 64": 8},
            "draft_head_norm_repairs": []
        }))
        .expect("a status with the draft-head receipt");
        let fields = installed.draft_head_health_fields();
        assert_eq!(fields["draft_lm_head"]["frspec"]["n"], 65_536);
        assert_eq!(fields["draft_head_identity"], "dc350fd786120c26");
        assert_eq!(fields["draft_head_formats"]["8-bit affine, group 64"], 8);
        assert_eq!(fields["draft_head_norm_repairs"], serde_json::json!([]));
        let empty: EngineStatus =
            serde_json::from_value(serde_json::json!({"state": "ready", "pack": "/packs/q"}))
                .expect("a status without a drafter");
        assert_eq!(
            empty.draft_head_health_fields()["draft_lm_head"]["installed"],
            false
        );
        assert_eq!(
            empty.draft_head_health_fields()["draft_lm_head"]["reason"],
            "mtp_disabled"
        );
        let loading: EngineStatus = serde_json::from_value(serde_json::json!({
            "state": "loading", "pack": "/packs/q"
        }))
        .expect("a loading status");
        assert_eq!(
            loading.draft_head_health_fields()["draft_lm_head"],
            serde_json::Value::Null
        );
    }
}
