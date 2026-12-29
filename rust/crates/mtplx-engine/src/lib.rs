//! Generation over the MTPLX Rust model.
//!
//! [`Engine`] is `generate_ar` of `mtplx/generation.py` for temperature 0:
//! the prompt but its last token is prefilled cache-only in chunks of the
//! engine's prefill width ([`Engine::prefill_width`]), a final remainder of
//! up to a quarter chunk merged into the chunk before it, as Python's
//! `_build_prefill_chunk_spans` cuts them; the last prompt token is run for
//! its logits, and then one token at a time is decoded until a stop id or the
//! token budget.
//!
//! MLX arrays are not `Send`, so a model lives on the thread that loaded it.
//! [`EngineHandle`] owns that thread (as the Python `ModelWorkScheduler` owns
//! its worker) and takes requests over a channel. Every decode round ends at
//! the thermal pacing hook ([`pace_decode_round`]), inert unless an Overdrive
//! governor publishes a delay.

mod bank;
mod block;
mod constrained;
mod copy;
mod depth;
mod handle;
mod lane;
pub mod admission;
pub mod memory;
pub mod memory_plan;
mod mtp;
mod pacing;
pub mod phases;
pub mod policy;
mod sampling;
pub mod scheduler;
pub mod score;
mod ssd;
mod vision;

pub use bank::{
    BankEntryReport, BankLimits, BankOptions, BankReport, BankStats, BankTrimReason,
    BankTrimReceipt, EntryBytes, LastLookup, RamCleared, SessionKey, SessionOutcome,
};
pub use copy::{ContextCopy, CopyStats};
pub use handle::{
    BankAnswer, BankCommand, DraftMode, EngineConfig, EngineHandle, EngineState, EngineStatus,
    Event, MlxCacheCleanup, PRESSURE_ABORT_SENTINEL, Request,
};
pub use lane::{DecodeBatching, Lane, LaneMode, RoundOutcome};
pub use mtp::SpecStats;
/// The span rule's chunk end, for tools that cut prompts the way the
/// engine's lanes do.
pub use mtplx_bank::spans::next_end;
pub use mtplx_bank::{Identity, MissReason};
/// The GDN recurrence lanes' first-use verdicts and the forwards each lane
/// has served, on the calling thread (the engine's owner thread runs them).
pub use mtplx_qwen4::recurrence::{
    RecurrenceStats, Verdict as RecurrenceVerdict, stats as recurrence_stats,
    verdicts as recurrence_verdicts,
};
/// The decode round's thermal pacing hook and its caps: Python's
/// `_apply_thermal_pacing_delay` over the delay
/// [`mtplx_thermal::active_pacing_delay_ms`] publishes.
pub use pacing::{
    MAX_THERMAL_PACING_DELAY_MS, THERMAL_PACING_ABORT_SLICE_S, apply_thermal_pacing_delay,
    pace_decode_round,
};
pub use policy::{Overlay, Steer, TokenPolicy};
pub use sampling::{
    ChainOutcome, Distribution, Sampler, SamplingParams, Support, accept_chain,
    acceptance_probability, residual_distribution,
};
pub use scheduler::Priority;
pub use score::{PROMPT_SCORING_CHUNK_ROWS, PromptScores, ScoredRow};
pub use ssd::{SsdAdmin, SsdArchived, SsdDescription, SsdOptions, SsdStats};
pub use vision::{bank_view, pack_rotates_image_rows};

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use mtplx_bank::spans::{
    CHUNK_SIZE_ENV, DENSE_ENV, PrefillWidth, REPAGE_ENV, TAIL_COALESCE_ENV, WIDE_BILL_ENV,
    WIDE_CHUNK_ENV, WIDE_MID_RUNG_ENV, WIDE_PRESSURE_ENV, WideBillGeometry, WidePrefill,
    resolve_prefill_width as resolve_wide_prefill_width,
    step_prefill_width as step_wide_prefill_width, tail_headroom_ok,
};
use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_qwen4::{Cache, Glue, Model};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

/// Rows per cache-only prefill forward's default width:
/// [`mtplx_bank::spans::DEFAULT_CHUNK_ROWS`]. The engine's prefill runs at
/// [`Engine::prefill_width`], which the environment may pin elsewhere; this
/// is the default the CLI's parity tools size prompts with.
pub const PREFILL_CHUNK_ROWS: usize = mtplx_bank::spans::DEFAULT_CHUNK_ROWS;

/// The prefill width the environment asks for, read the way Python reads the
/// four knobs (the `mtplx_bank::spans` constants): the single chunk-size knob
/// pins the width or asks for `auto` (then the dense layout's width), the
/// repage knob gives the repage layout's width, and the tail-coalesce knob
/// decides whether tiny tails merge into the chunk before them. Unset, they
/// resolve like the production profile's `auto`.
#[must_use]
pub fn prefill_width_from_env() -> PrefillWidth {
    PrefillWidth::from_vars(
        std::env::var(CHUNK_SIZE_ENV).ok().as_deref(),
        std::env::var(DENSE_ENV).ok().as_deref(),
        std::env::var(REPAGE_ENV).ok().as_deref(),
        std::env::var(TAIL_COALESCE_ENV).ok().as_deref(),
    )
}

/// The wide-prefill knobs the environment asks for, read the way Python's
/// production profile resolves them. An unset `MTPLX_QWEN4_PREFILL_WIDE_CHUNK`
/// resolves to the production 4,096 under `--profile turbo` (which publishes
/// `MTPLX_RS_PROFILE=turbo`); Python's bare environment reads 0 because its
/// profile stamps the variable, so a non-turbo launch stays at the 2,048 base.
#[must_use]
pub fn wide_prefill_from_env() -> WidePrefill {
    WidePrefill::from_env_vars(
        std::env::var(WIDE_CHUNK_ENV).ok().as_deref(),
        std::env::var("MTPLX_RS_PROFILE").ok().as_deref(),
        std::env::var(WIDE_MID_RUNG_ENV).ok().as_deref(),
        std::env::var(WIDE_PRESSURE_ENV).ok().as_deref(),
    )
}

/// The itemized wide-prefill bill's geometry for a loaded Qwen4 model:
/// Python's `_qwen4_fixed_m4_promotion_bytes_per_token` KV terms, the dense
/// score plane per row-key, the forward's own transient, the pre-conv stream
/// bytes when the mid-loop eval is off, and whether the sparse prefill lane
/// bounds the dense score plane.
fn wide_bill_geometry(model: &Model) -> WideBillGeometry {
    let text = &model.config().text;
    let n_qsa = text
        .layer_types
        .iter()
        .filter(|kind| **kind == mtplx_qwen4::config::LayerType::FullAttention)
        .count() as u64;
    let n_gdn = text.layer_types.len() as u64 - n_qsa;
    let kv_heads = u64::try_from(text.num_key_value_heads).unwrap_or(0);
    let head_dim = u64::try_from(text.head_dim).unwrap_or(0);
    // Python's `_qwen4_text_args` defaults: indexer head width 128 and
    // compress ratio 4 when the config omits them.
    let indexer_dim = u64::try_from(text.indexer_head_dim)
        .ok()
        .filter(|&dim| dim > 0)
        .unwrap_or(128);
    let ratio = u64::try_from(text.indexer_compress_ratio)
        .ok()
        .filter(|&ratio| ratio > 0)
        .unwrap_or(4);
    let kv_bytes_per_token = n_qsa.saturating_mul(
        2 * kv_heads * head_dim * 2 + indexer_dim * 2 + (indexer_dim * 2) / ratio,
    );
    let dense_bytes_per_row_key =
        2 * u64::try_from(text.num_attention_heads).unwrap_or(0) + 7;
    let hidden = u64::try_from(text.hidden_size).unwrap_or(0);
    let streams = u64::try_from(text.hc_count).unwrap_or(1);
    let conv_dim = 2
        * u64::try_from(text.linear_num_key_heads).unwrap_or(0)
        * u64::try_from(text.linear_key_head_dim).unwrap_or(0)
        + u64::try_from(text.linear_num_value_heads).unwrap_or(0)
            * u64::try_from(text.linear_value_head_dim).unwrap_or(0);
    let ple_layers = text.ple_layer_ids.len() as u64;
    let pinned_bytes_per_row = 2 * n_gdn.saturating_mul(conv_dim)
        + 2 * ple_layers.saturating_mul(hidden.saturating_mul(streams));
    // Python's `prefill_midloop_eval_setting() > 0`: unset or empty takes the
    // 4-layer default (armed), explicit `off`/`false`/`no` or a non-positive
    // interval disarms it, and an unparseable value takes the default.
    let midloop_armed = std::env::var("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL")
        .ok()
        .map_or(true, |raw| {
            let text = raw.trim().to_ascii_lowercase();
            if text.is_empty() {
                true
            } else if matches!(text.as_str(), "off" | "false" | "no") {
                false
            } else {
                text.parse::<i64>().map_or(true, |layers| layers > 0)
            }
        });
    let flat_rollback = std::env::var(WIDE_BILL_ENV)
        .ok()
        .is_some_and(|value| value.trim().eq_ignore_ascii_case("flat"));
    // Python's `_qwen4_prefill_geometry` returns `None` (the flat bill) when
    // the pack exposes no QSA layer or no recurrent conv geometry.
    let flat_bill = flat_rollback || n_qsa == 0 || conv_dim == 0;
    WideBillGeometry {
        kv_bytes_per_token,
        dense_bytes_per_row_key,
        forward_bytes_per_row: 512 * 1024,
        fixed_bytes: 1 << 30,
        pinned_bytes_per_row,
        sparse_prefill: mtplx_qwen4::qsa_lanes::sparse_prefill_enabled(),
        midloop_armed,
        flat_bill,
    }
}

/// Whether a tail merge of `extra_rows` into the final chunk fits the
/// machine's headroom (Python's `_tail_coalesce_headroom_ok`): unknown RAM
/// merges, else the merge needs the room Python's rule asks for.
pub(crate) fn merge_fits(extra_rows: usize) -> bool {
    let (ram, active) = crate::bank::memory();
    memory::merge_headroom(ram, active).is_none_or(|bytes| tail_headroom_ok(extra_rows, bytes))
}

/// The live MLX allocator bytes and the configured memory limit, in bytes.
/// A zero limit means the allocator has no readable limit: the wide gate
/// then grants the widest rung, as Python does when the Metal limit is
/// unknown.
fn wide_memory() -> (u64, u64) {
    let read = |value: std::result::Result<usize, mtplx_mlx::mlx_rs::error::Exception>| {
        value
            .ok()
            .and_then(|bytes| u64::try_from(bytes).ok())
            .unwrap_or(0)
    };
    (
        read(mtplx_mlx::mlx_rs::memory::active_memory()),
        read(mtplx_mlx::mlx_rs::memory::memory_limit()),
    )
}

/// Errors of the engine.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The model failed.
    #[error(transparent)]
    Model(#[from] mtplx_qwen4::Error),
    /// An MLX operation failed.
    #[error(transparent)]
    Mlx(#[from] mtplx_mlx::mlx_rs::error::Exception),
    /// The tokenizer could not be loaded or failed.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// The request cannot be served.
    #[error("{0}")]
    Request(String),
    /// The engine thread is gone.
    #[error("the engine thread stopped")]
    Stopped,
}

/// Result alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// A stop token was produced.
    Stop,
    /// The token budget ran out.
    Length,
    /// The caller stopped it.
    Cancelled,
}

/// A finished generation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Generation {
    /// The generated ids, the stop token included when there was one.
    pub tokens: Vec<i64>,
    /// Why it ended.
    pub finish_reason: FinishReason,
    /// Seconds from the request to the first token.
    pub prefill_seconds: f64,
    /// Seconds spent decoding after the first token.
    pub decode_seconds: f64,
    /// For each generated token, the five best ids and their logits, when asked for.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub trace: Vec<TopLogits>,
    /// What the speculation did, for a speculative generation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculation: Option<Box<SpecStats>>,
    /// The first token's log-probability and its best alternatives, for a
    /// request that asked for logprobs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_token_logprobs: Option<Box<FirstLogprobs>>,
    /// What the session bank did, for a request that named a session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<Box<SessionOutcome>>,
    /// The scores of a scoring request ([`Request::score_top_k`]) that ran
    /// to its end (`finish_reason` length).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_scores: Option<Box<PromptScores>>,
}

/// The raw distribution behind a generation's first token (Python's
/// `FirstTokenLogprobs`): a float32 log-softmax of the logits row the token
/// was sampled from, before temperature, top-k or top-p, so it describes the
/// model, not the sampler.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FirstLogprobs {
    /// The sampled token.
    pub id: i64,
    /// Its log-probability.
    pub logprob: f32,
    /// The most likely ids, best first (as many as asked for, at most the
    /// vocabulary).
    pub top_ids: Vec<i64>,
    /// Their log-probabilities.
    pub top_logprobs: Vec<f32>,
}

/// The five highest logits of one step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopLogits {
    /// Token ids, best first.
    pub top_ids: Vec<i64>,
    /// Their logits as float32.
    pub top_logits: Vec<f32>,
    /// The row's logsumexp, so that `top_logits - logsumexp` are the five
    /// log-probabilities (`compare_kl.py`). Python's traces leave it out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logsumexp: Option<f32>,
}

/// The limits of one generation.
#[derive(Debug, Clone, Copy)]
pub struct GenerateOptions<'a> {
    /// Most tokens to generate.
    pub max_tokens: usize,
    /// Token ids that end the generation (the stop id is kept).
    pub stop_ids: &'a BTreeSet<i64>,
    /// Record the top-5 logits of each emitted token's row (the speculative
    /// paths record the verify row that produced it).
    pub trace: bool,
}

/// A loaded model and tokenizer.
pub struct Engine {
    model: Model,
    tokenizer: Arc<Tokenizer>,
    stop_ids: BTreeSet<i64>,
    pack: PathBuf,
    context_limit: usize,
    model_max_context: usize,
    context_explicit: bool,
    prefill_width: PrefillWidth,
    wide_prefill: WidePrefill,
    wide_geometry: WideBillGeometry,
    unread: Vec<String>,
    /// The image path: the vision contract, the lazy tower and its row cache.
    vision: std::cell::RefCell<vision::Vision>,
}

/// The serving context floor, Python's `CONTEXT_FLOOR_TOKENS`.
const CONTEXT_FLOOR_TOKENS: usize = 4_096;

/// The context limit when neither `MTPLX_CONTEXT_LIMIT` nor the pack's
/// `max_position_embeddings` is known and no memory plan can select a
/// window: room for the long-prompt parity cases. Python's server falls back
/// to its 262,144-token config default there; this port keeps its own
/// default when the pack can say nothing, and otherwise uses the model max
/// (then the startup memory plan's fit).
pub const DEFAULT_CONTEXT_LIMIT: usize = 32_768;

/// Whether a `MTPLX_CONTEXT_LIMIT` value names an explicit serving window.
#[must_use]
pub fn context_limit_requested(setting: Option<&str>) -> bool {
    setting.is_some_and(|value| !value.trim().is_empty())
}

/// The serving window Python's `_select_backend_context_window` selects: an
/// explicit request wins over the machine fit, which shapes only the
/// default, and the default is the pack's own maximum. The result is never
/// below 4096 tokens (Python's `CONTEXT_FLOOR_TOKENS`), never above the
/// model maximum when known (`model_max > 0`), and never past the `i32`
/// positions the caches count in.
///
/// `machine_fit` is the fit plan's `context_window_fit`; `None` or a zero
/// fit leaves the default unclamped, as Python's `machine_fit=0` does. A
/// zero `model_max` means the pack's maximum is unknown: the requested or
/// fitted window is then used unclamped, where Python's server falls back
/// to its 262,144-token config default; [`DEFAULT_CONTEXT_LIMIT`] covers
/// only the case where the fit is unknown too. A pack that declares fewer
/// than 4096 tokens still serves the 4096 floor, as Python does.
#[must_use]
pub fn select_context_limit(
    model_max: usize,
    requested: Option<usize>,
    machine_fit: Option<u64>,
) -> usize {
    let requested = requested.filter(|tokens| *tokens > 0);
    let fit = machine_fit
        .filter(|tokens| *tokens > 0)
        .map(|tokens| usize::try_from(tokens).unwrap_or(usize::MAX));
    let model_cap = (model_max > 0).then_some(model_max);
    let mut default_value = match model_cap {
        Some(max) => max,
        None => fit.unwrap_or(DEFAULT_CONTEXT_LIMIT),
    };
    if requested.is_none()
        && let Some(fit) = fit
    {
        default_value = default_value.min(fit);
    }
    let candidate = requested.unwrap_or(default_value);
    let capped = model_cap.map_or(candidate, |max| candidate.min(max));
    let positions = usize::try_from(i32::MAX).unwrap_or(usize::MAX);
    capped.max(CONTEXT_FLOOR_TOKENS).min(positions)
}

/// The context limit `MTPLX_CONTEXT_LIMIT` asks for, else the pack's
/// `model_max`, else [`DEFAULT_CONTEXT_LIMIT`] (see
/// [`select_context_limit`]).
///
/// This is the limit the engine loads with; the engine handle replaces a
/// non-explicit limit with the startup memory plan's selected window once
/// the model and drafter are loaded.
///
/// # Errors
///
/// Fails for a value that is not a positive whole number.
pub fn context_limit_from(setting: Option<&str>, model_max: usize) -> Result<usize> {
    let asked = match setting.map(str::trim).filter(|value| !value.is_empty()) {
        Some(value) => Some(
            value
                .parse::<usize>()
                .ok()
                .filter(|&tokens| tokens > 0)
                .ok_or_else(|| {
                    Error::Request(format!(
                        "MTPLX_CONTEXT_LIMIT={value:?} is not a positive token count"
                    ))
                })?,
        ),
        None => None,
    };
    Ok(select_context_limit(model_max, asked, None))
}

impl Engine {
    /// Load the pack at `pack`: the model, the tokenizer and the default stop ids.
    ///
    /// # Errors
    ///
    /// Fails when the model or the tokenizer cannot be loaded.
    pub fn load(pack: &Path) -> Result<Self> {
        Self::load_with(pack, Arc::new(load_tokenizer(pack)?))
    }

    /// Load the model of the pack at `pack` with an already loaded tokenizer.
    ///
    /// # Errors
    ///
    /// Fails when the model cannot be loaded.
    pub fn load_with(pack: &Path, tokenizer: Arc<Tokenizer>) -> Result<Self> {
        // The exact decode fusions (`MTPLX_QWEN4_EXACT_HC_GLUE`, `_GDN_GLUE`,
        // `_ATTN_GLUE`, `_MOE_JOIN_GLUE`, `_MOE_RENORM_GLUE`, and `_MOE_GLUE`
        // for both expert pieces): a set switch turns its group on or off, a
        // piece's own over the shared one; unset, a group is on where it was
        // measured exact and faster (an M5-class GPU and bf16 weights; not
        // the expert join).
        let (mut model, report) =
            Model::load_with(pack, |dtype| Glue::measured(dtype).switched(switch_set))?;
        // Decode steps and verifies ask for their table rows before the
        // forward gathers them; `MTPLX_QWEN4_PLE_DECODE_PREFETCH=0` turns it off.
        model.set_decode_prefetch(switch_on("MTPLX_QWEN4_PLE_DECODE_PREFETCH"));
        // The chunked-WY recurrence lane's first-use check, at load rather
        // than in the first long prompt's time to first token, as Python's
        // prefill warm-up runs it (`wide` is checked on its first forward). A failed check, or a warm-up that cannot run,
        // leaves the stock kernel serving; it does not fail the load.
        match model.warm_recurrence() {
            Ok(verdicts) => {
                for verdict in verdicts {
                    if verdict.passed {
                        tracing::info!("{verdict}");
                    } else {
                        tracing::warn!("{verdict}");
                    }
                }
            }
            Err(error) => tracing::warn!(%error, "the GDN recurrence warm-up failed"),
        }
        let stop_ids = default_stop_ids(pack, &tokenizer)?;
        let model_max = usize::try_from(model.config().text.max_position_embeddings).unwrap_or(0);
        let setting = std::env::var("MTPLX_CONTEXT_LIMIT").ok();
        let context_explicit = context_limit_requested(setting.as_deref());
        let context_limit = context_limit_from(setting.as_deref(), model_max)?;
        let prefill_width = prefill_width_from_env();
        let wide_prefill = wide_prefill_from_env();
        let wide_geometry = wide_bill_geometry(&model);
        Ok(Self {
            model,
            tokenizer,
            stop_ids,
            pack: pack.to_path_buf(),
            context_limit,
            model_max_context: model_max,
            context_explicit,
            prefill_width,
            wide_prefill,
            wide_geometry,
            unread: report.unused,
            vision: std::cell::RefCell::default(),
        })
    }

    /// The tensors of the pack's shards the model does not read.
    #[must_use]
    pub fn unread_tensors(&self) -> &[String] {
        &self.unread
    }

    /// The QSA indexers loaded: the trunk's full-attention layers with one,
    /// how many full-attention layers there are, and whether the MTP head's
    /// attention has one (`None` while no head is loaded).
    #[must_use]
    pub fn qsa_indexers(&self) -> (usize, usize, Option<bool>) {
        self.model.qsa_indexers()
    }

    /// The pack directory.
    #[must_use]
    pub fn pack(&self) -> &Path {
        &self.pack
    }

    /// The model.
    #[must_use]
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// The ids a generation stops on by default.
    #[must_use]
    pub fn stop_ids(&self) -> &BTreeSet<i64> {
        &self.stop_ids
    }

    /// Decode `ids` to text, special tokens kept.
    ///
    /// # Errors
    ///
    /// Fails when an id is out of the vocabulary.
    pub fn decode(&self, ids: &[i64]) -> Result<String> {
        let ids: Vec<u32> = ids
            .iter()
            .map(|&id| u32::try_from(id).map_err(|_| Error::Request(format!("token id {id}"))))
            .collect::<Result<_>>()?;
        self.tokenizer
            .decode(&ids, false)
            .map_err(|e| Error::Tokenizer(e.to_string()))
    }

    /// Greedy generation from `prompt`, calling `on_token` with each new id;
    /// `on_token` returning `false` stops it.
    ///
    /// # Errors
    ///
    /// Fails for an empty prompt, a context past what the model serves, or
    /// when MLX fails.
    pub fn generate_greedy(
        &self,
        prompt: &[i64],
        max_tokens: usize,
        stop_ids: &BTreeSet<i64>,
        trace: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<Generation> {
        self.generate_greedy_observed(
            prompt,
            max_tokens,
            stop_ids,
            trace,
            on_token,
            &mut |_, _| {},
        )
    }

    /// [`Engine::generate_greedy`], handing `observe` what
    /// [`Model::forward_observed`] hands out, forward after forward.
    ///
    /// # Errors
    ///
    /// As [`Engine::generate_greedy`].
    pub fn generate_greedy_observed(
        &self,
        prompt: &[i64],
        max_tokens: usize,
        stop_ids: &BTreeSet<i64>,
        trace: bool,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Generation> {
        let options = GenerateOptions {
            max_tokens,
            stop_ids,
            trace,
        };
        let sampler = Sampler::new(SamplingParams::greedy());
        self.generate(prompt, &options, sampler, on_token, observe)
    }

    /// The most tokens a context may hold: `MTPLX_CONTEXT_LIMIT` when set,
    /// else the startup memory plan's window, at most the pack's own
    /// maximum.
    #[must_use]
    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    /// The pack's declared context maximum (`max_position_embeddings`), 0
    /// when unknown.
    #[must_use]
    pub fn model_max_context(&self) -> usize {
        self.model_max_context
    }

    /// Whether `MTPLX_CONTEXT_LIMIT` asked for an explicit serving window.
    #[must_use]
    pub fn context_explicit(&self) -> bool {
        self.context_explicit
    }

    /// Replace the serving context limit selected from the memory plan.
    ///
    /// The limit is a serving bound checked when a lane starts and when a
    /// round plans its rows; caches grow with the tokens actually used, so
    /// setting it after the model and drafter load is safe.
    pub fn set_context_limit(&mut self, limit: usize) {
        self.context_limit = limit;
    }

    /// The base width the engine's prefill would run at: the environment's
    /// width knobs, resolved once at load ([`prefill_width_from_env`]). A
    /// request longer than 2,048 tokens may run wider through
    /// [`Engine::prefill_width_for`].
    #[must_use]
    pub fn prefill_width(&self) -> PrefillWidth {
        self.prefill_width
    }

    /// The wide-prefill knobs resolved at load.
    #[must_use]
    pub fn wide_prefill(&self) -> WidePrefill {
        self.wide_prefill
    }

    /// The wide bill's geometry for this engine: the load-time geometry plus
    /// Python's MTP term when the draft head is attached (it may be loaded
    /// after the engine, as `enable_mtp` does).
    fn wide_bill_for(&self) -> WideBillGeometry {
        if !self.model.has_mtp() {
            return self.wide_geometry;
        }
        let text = &self.model.config().text;
        let n_qsa = text
            .layer_types
            .iter()
            .filter(|kind| **kind == mtplx_qwen4::config::LayerType::FullAttention)
            .count() as u64;
        let hidden = u64::try_from(text.hidden_size).unwrap_or(0);
        self.wide_geometry.with_mtp(n_qsa, hidden)
    }

    /// The prefill width a request of `prompt_tokens` runs at: the base plan,
    /// or the widest wide rung its memory bill fits (Python's per-request
    /// `qwen4_wide_prefill_chunk_tokens`, 4,096 rows on the production
    /// profile above 2,048 tokens). The allocator cache is released once and
    /// the bill retried, as Python does, when memory first says no.
    #[must_use]
    pub fn prefill_width_for(&self, prompt_tokens: usize) -> PrefillWidth {
        let base = self.prefill_width;
        if self
            .wide_prefill
            .prompt_rungs(prompt_tokens, base.pinned)
            .is_empty()
        {
            return base;
        }
        let geometry = self.wide_bill_for();
        let (live, limit) = wide_memory();
        let resolved = resolve_wide_prefill_width(
            base,
            prompt_tokens,
            self.wide_prefill,
            &geometry,
            live,
            limit,
        );
        if resolved.chunk > base.chunk || limit == 0 || live == 0 {
            return resolved;
        }
        if mtplx_mlx::mlx_rs::memory::clear_cache().is_ok() {
            let (live, _) = wide_memory();
            return resolve_wide_prefill_width(
                base,
                prompt_tokens,
                self.wide_prefill,
                &geometry,
                live,
                limit,
            );
        }
        resolved
    }

    /// Re-prices a granted wide width at a chunk boundary
    /// (Python's `PrefillWidthSteps`): stays at `current` while it fits,
    /// steps down to a narrower rung or the pinned base when it does not.
    #[must_use]
    pub(crate) fn step_prefill_width_for(
        &self,
        current: PrefillWidth,
        prompt_tokens: usize,
    ) -> PrefillWidth {
        let base = self.prefill_width;
        if current.chunk <= base.chunk {
            return current;
        }
        let geometry = self.wide_bill_for();
        let (live, limit) = wide_memory();
        let stepped = step_wide_prefill_width(
            current,
            base,
            prompt_tokens,
            self.wide_prefill,
            &geometry,
            live,
            limit,
        );
        if stepped.chunk == current.chunk || limit == 0 || live == 0 {
            return stepped;
        }
        if mtplx_mlx::mlx_rs::memory::clear_cache().is_ok() {
            let (live, _) = wide_memory();
            return step_wide_prefill_width(
                current,
                base,
                prompt_tokens,
                self.wide_prefill,
                &geometry,
                live,
                limit,
            );
        }
        stepped
    }

    /// Generate from `prompt` with `sampler`, calling `on_token` with each new
    /// id; `on_token` returning `false` stops it. At most `max_tokens` come,
    /// and never more than the context has room for.
    ///
    /// # Errors
    ///
    /// Fails for an empty prompt, a prompt longer than the context, or when
    /// MLX fails.
    pub fn generate(
        &self,
        prompt: &[i64],
        options: &GenerateOptions<'_>,
        sampler: Sampler,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Generation> {
        let mut lane = self.start_lane(
            prompt,
            options.max_tokens,
            options.stop_ids.clone(),
            options.trace,
            LaneMode::OneToken(sampler),
        )?;
        self.run_lane(&mut lane, on_token, observe)?;
        Ok(lane.into_generation())
    }

    /// One cache-only prefill forward over `chunk` (at most the engine's
    /// prefill width, [`Engine::prefill_width`], rows), evaluated before it
    /// returns.
    pub(crate) fn prefill_chunk(
        &self,
        chunk: Vec<i64>,
        cache: &mut Cache,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<()> {
        self.model
            .forward_observed(&[chunk], cache, None, observe)?;
        cache.eval()?;
        Ok(())
    }

    /// Build one token's forward and start it on the GPU with the cache, as
    /// Python's decode loop does (`mx.async_eval`); return its logits
    /// `[1, 1, vocab]`, which the sampler waits for when it reads them.
    pub(crate) fn step(
        &self,
        token: i64,
        cache: &mut Cache,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Array> {
        let built = crate::phases::phase("engine.forward", || {
            self.model
                .forward_observed(&[vec![token]], cache, Some(1), observe)
        })?
        .ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        crate::phases::phase("engine.cache_eval", || cache.async_eval_with([&built]))?;
        Ok(built)
    }

    /// [`Engine::step`] with the greedy argmax folded into the same evaluation.
    ///
    /// A decode round reads its logits for one thing: the next token. Building that node after
    /// `async_eval_with` returns makes the round wait for the GPU twice, which the phase instrument
    /// measured at 1.85-1.97 ms of a ~19 ms token -- nearly all of `engine.sample`, and none of it
    /// kernel work. Here the node is built from the same array over the same axis *before* the wait,
    /// and one `async_eval_with` covers both, so the round launches and syncs once.
    ///
    /// The computation is untouched -- same op, same input, same axis, same dtype path -- so the
    /// returned id must be identical, and `mtplx-rs compare` over the parity cases is what holds this
    /// to that. A lane that cannot use the pick (a steering overlay, or a step taken through
    /// [`Engine::step`]) simply samples the logits as before.
    pub(crate) fn step_with_pick(
        &self,
        token: i64,
        cache: &mut Cache,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(Array, Array)> {
        let built = crate::phases::phase("engine.forward", || {
            self.model
                .forward_observed(&[vec![token]], cache, Some(1), observe)
        })?
        .ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        let picked = crate::phases::phase("engine.argmax_build", || {
            mtplx_mlx::mlx_rs::ops::indexing::argmax_axis(&built, -1, None)
        })?;
        crate::phases::phase("engine.cache_eval", || {
            cache.async_eval_with([&built, &picked])
        })?;
        Ok((built, picked))
    }
}

/// Whether the switch `name` is on: unset, empty or anything but `0`,
/// `false`, `no` or `off` (any case) is on, as Python reads its switches.
pub(crate) fn switch_on(name: &str) -> bool {
    switch_set(name).unwrap_or(true)
}

/// The switch `name` when it is set: `None` when unset or empty, otherwise on
/// unless it is `0`, `false`, `no` or `off` (any case).
pub(crate) fn switch_set(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?.trim().to_lowercase();
    (!raw.is_empty()).then(|| !["0", "false", "no", "off"].contains(&raw.as_str()))
}

/// The top-5 trace entries of rows `0..=last` of a verify's `[1, rows, vocab]`
/// logits, in row order.
pub(crate) fn row_top_logits(logits: &Array, last: usize) -> Result<Vec<TopLogits>> {
    (0..=last)
        .map(|row| {
            let row = i32::try_from(row).map_err(|_| Error::Request("row index".into()))?;
            top_logits(&logits.index((.., row..row + 1)))
        })
        .collect()
}

/// The five best ids and logits of the last row, as the reference trace has them.
pub(crate) fn top_logits(logits: &Array) -> Result<TopLogits> {
    use mtplx_mlx::mlx_rs::Dtype;
    use mtplx_mlx::mlx_rs::ops::argsort_axis;
    let vocab = logits.shape()[logits.ndim() - 1];
    let row = logits.reshape(&[-1, vocab])?;
    let rows = row.shape()[0];
    let last = row
        .take_axis(Array::from_int(rows - 1), 0)?
        .as_dtype(Dtype::Float32)?;
    let order = argsort_axis(&last.negative()?, -1)?;
    let mut top_ids = Vec::with_capacity(5);
    let mut top = Vec::with_capacity(5);
    let logsumexp = last.logsumexp_axis(-1, false)?;
    mtplx_mlx::mlx_rs::transforms::eval([&order, &last, &logsumexp])?;
    let order_values: &[u32] = order.as_slice();
    let logit_values: &[f32] = last.as_slice();
    for &id in order_values.iter().take(5) {
        top_ids.push(i64::from(id));
        let index = usize::try_from(id).map_err(|_| Error::Request("token id".into()))?;
        top.push(logit_values[index]);
    }
    Ok(TopLogits {
        top_ids,
        top_logits: top,
        logsumexp: logsumexp.try_item_exact::<f32>().ok(),
    })
}

/// The logprobs of `token` and the `top_k` most likely ids in the last row
/// of `logits`, as Python's `first_token_logprobs` takes them: the row as
/// float32 minus its logsumexp, the best `top_k` (clamped to the vocabulary)
/// sorted descending. The row is evaluated and copied to the host here, so
/// only a request that asked for logprobs pays for the copy.
///
/// # Errors
///
/// Fails when `token` is outside the vocabulary or MLX fails.
pub(crate) fn first_logprobs(logits: &Array, top_k: usize, token: i64) -> Result<FirstLogprobs> {
    use mtplx_mlx::mlx_rs::Dtype;
    let vocab = logits.shape()[logits.ndim() - 1];
    let rows = logits.reshape(&[-1, vocab])?;
    let last = rows
        .take_axis(Array::from_int(rows.shape()[0] - 1), 0)?
        .as_dtype(Dtype::Float32)?;
    let logprobs = last.subtract(last.logsumexp_axis(-1, true)?)?;
    logprobs.eval()?;
    let values: &[f32] = logprobs.as_slice();
    let chosen = usize::try_from(token)
        .ok()
        .and_then(|index| values.get(index))
        .copied()
        .ok_or_else(|| Error::Request(format!("token {token} is outside the vocabulary")))?;
    let best_first = |a: &usize, b: &usize| values[*b].total_cmp(&values[*a]);
    let k = top_k.min(values.len());
    let mut order: Vec<usize> = (0..values.len()).collect();
    if k > 0 && k < order.len() {
        order.select_nth_unstable_by(k - 1, best_first);
    }
    order.truncate(k);
    order.sort_by(best_first);
    let top_ids = order
        .iter()
        .map(|&index| i64::try_from(index).map_err(|_| Error::Request("token id".into())))
        .collect::<Result<Vec<i64>>>()?;
    let top_logprobs = order.iter().map(|&index| values[index]).collect();
    Ok(FirstLogprobs {
        id: token,
        logprob: chosen,
        top_ids,
        top_logprobs,
    })
}

/// The pack's tokenizer: `tokenizer.json`, or `tokenizer-compat/tokenizer.json`
/// for a native Qwen4 checkpoint, as `mtplx.runtime` looks for it.
///
/// # Errors
///
/// Fails when neither file exists or the file does not parse.
pub fn load_tokenizer(pack: &Path) -> Result<Tokenizer> {
    let candidates = [
        pack.join("tokenizer.json"),
        pack.join("tokenizer-compat").join("tokenizer.json"),
    ];
    let path = candidates
        .iter()
        .find(|p| p.is_file())
        .ok_or_else(|| Error::Tokenizer(format!("no tokenizer.json under {}", pack.display())))?;
    Tokenizer::from_file(path).map_err(|e| Error::Tokenizer(format!("{}: {e}", path.display())))
}

/// `_default_stop_tokens`: the tokenizer's EOS and pad ids and the
/// generation config's EOS list.
///
/// # Errors
///
/// Fails when `generation_config.json` exists but does not parse.
pub fn default_stop_ids(pack: &Path, tokenizer: &Tokenizer) -> Result<BTreeSet<i64>> {
    let mut ids = BTreeSet::new();
    let generation = pack.join("generation_config.json");
    if let Ok(text) = std::fs::read_to_string(&generation) {
        let value: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| Error::Tokenizer(format!("{}: {e}", generation.display())))?;
        for key in ["eos_token_id", "pad_token_id"] {
            match value.get(key) {
                Some(serde_json::Value::Array(items)) => {
                    ids.extend(items.iter().filter_map(serde_json::Value::as_i64));
                }
                Some(item) => ids.extend(item.as_i64()),
                None => {}
            }
        }
    }
    for token in ["<|endoftext|>", "<|im_end|>"] {
        if let Some(id) = tokenizer.token_to_id(token) {
            ids.insert(i64::from(id));
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_CONTEXT_LIMIT, context_limit_from, context_limit_requested, first_logprobs,
        select_context_limit,
    };
    use mtplx_mlx::mlx_rs::Array;

    /// A synthetic row: the logprobs sum to one as probabilities, come best
    /// first, start with the greedy id, and K clamps to the vocabulary; K 0
    /// gives the sampled token alone.
    #[test]
    fn first_logprobs_are_a_sorted_log_softmax_of_the_last_row() -> super::Result<()> {
        let row = [0.5_f32, 3.0, -1.0, 2.0, 3.0, 0.0];
        let logits = Array::from_slice(&[[0.0_f32; 6], row].concat(), &[1, 2, 6]);
        let all = first_logprobs(&logits, 64, 1)?;
        assert_eq!(all.top_ids.len(), 6);
        let total: f32 = all.top_logprobs.iter().map(|value| value.exp()).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
        assert!(all.top_logprobs.windows(2).all(|pair| pair[0] >= pair[1]));
        assert!(matches!(all.top_ids[0], 1 | 4), "{:?}", all.top_ids);
        assert_eq!(all.top_ids[2], 3);
        assert!((all.logprob - all.top_logprobs[0]).abs() < 1e-6);
        let two = first_logprobs(&logits, 2, 3)?;
        assert_eq!(two.top_ids.len(), 2);
        assert!((two.logprob - all.top_logprobs[2]).abs() < 1e-6);
        let none = first_logprobs(&logits, 0, 0)?;
        assert!(none.top_ids.is_empty() && none.top_logprobs.is_empty());
        assert!(first_logprobs(&logits, 1, 6).is_err());
        Ok(())
    }

    /// No setting gives the pack's maximum (the startup memory plan then
    /// selects the fit), a setting replaces it, and the pack's maximum caps
    /// both; a pack that gives none leaves the setting unclamped.
    #[test]
    fn the_context_limit_follows_the_setting_under_the_packs_maximum() -> super::Result<()> {
        assert_eq!(context_limit_from(None, 1_048_576)?, 1_048_576);
        assert_eq!(context_limit_from(Some(" "), 1_048_576)?, 1_048_576);
        assert_eq!(context_limit_from(Some("131072"), 1_048_576)?, 131_072);
        assert_eq!(context_limit_from(Some("2000000"), 1_048_576)?, 1_048_576);
        assert_eq!(context_limit_from(None, 4096)?, 4096);
        assert_eq!(context_limit_from(None, 0)?, DEFAULT_CONTEXT_LIMIT);
        assert_eq!(context_limit_from(Some("65536"), 0)?, 65_536);
        assert!(context_limit_requested(Some("262144")));
        assert!(!context_limit_requested(None));
        assert!(!context_limit_requested(Some(" ")));
        let positions = usize::try_from(i32::MAX).unwrap_or(usize::MAX);
        assert_eq!(
            context_limit_from(Some(&usize::MAX.to_string()), 0)?,
            positions
        );
        Ok(())
    }

    /// The plan-shaped default: explicit request > machine fit > model max,
    /// with Python's 4096-token floor and `--allow-swap` lifting the fit.
    #[test]
    fn the_default_window_follows_the_machine_fit_under_the_model_maximum() {
        // A fit below the model max is the default serving window.
        assert_eq!(
            select_context_limit(1_048_576, None, Some(303_104)),
            303_104
        );
        // A fit above the model max cannot widen past the model max.
        assert_eq!(
            select_context_limit(1_048_576, None, Some(2_000_000)),
            1_048_576
        );
        // No fit plan (or --allow-swap passing no fit): the model max.
        assert_eq!(select_context_limit(1_048_576, None, None), 1_048_576);
        assert_eq!(select_context_limit(1_048_576, None, Some(0)), 1_048_576);
        // An unknown model max does not cap the fit; only the floor and
        // DEFAULT_CONTEXT_LIMIT remain when everything is unknown.
        assert_eq!(select_context_limit(0, None, Some(303_104)), 303_104);
        assert_eq!(select_context_limit(0, None, None), DEFAULT_CONTEXT_LIMIT);
        // The 4096 floor applies to a small fit and to an explicit request.
        assert_eq!(select_context_limit(1_048_576, None, Some(2048)), 4_096);
        assert_eq!(
            select_context_limit(1_048_576, Some(2048), Some(303_104)),
            4_096
        );
        // An explicit window always wins over the fit (inside it, past it,
        // and capped only by the model max).
        assert_eq!(
            select_context_limit(1_048_576, Some(262_144), Some(303_104)),
            262_144
        );
        assert_eq!(
            select_context_limit(1_048_576, Some(500_000), Some(303_104)),
            500_000
        );
        assert_eq!(
            select_context_limit(1_048_576, Some(4_000_000), Some(303_104)),
            1_048_576
        );
        // Python's floor is outside its model-max min: a pack declaring fewer
        // than 4096 tokens still serves the floor.
        assert_eq!(select_context_limit(2048, None, Some(4096)), 4_096);
    }

    /// A setting that is not a positive whole number is refused, not ignored.
    #[test]
    fn a_malformed_context_limit_is_refused() {
        for bad in ["0", "-5", "32k", "1.5"] {
            assert!(context_limit_from(Some(bad), 1_048_576).is_err(), "{bad}");
        }
    }
}
