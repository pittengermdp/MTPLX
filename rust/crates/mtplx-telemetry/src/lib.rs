//! The native telemetry contract between the MTPLX server and its dashboards.
//!
//! A snapshot describes both server accounting and model-internal work:
//! scheduler state, speculation depth and verify widths, accepted drafts by
//! depth, per-request draft/verify timing, cache restoration and the session
//! bank's RAM/SSD tiers, MLX memory attribution and the memory-pressure
//! guard's readings, recent actions and health. The exact Rust types travel as
//! a compact binary frame, either from `GET /v1/mtplx/telemetry` or from the
//! server's atomic local telemetry file. No JSON boundary is involved.
//!
//! The frame is:
//!
//! ```text
//! 8 bytes  magic "MTPLXTLM"
//! 2 bytes  little-endian schema version
//! n bytes  bincode-encoded TelemetrySnapshot
//! ```
//!
//! A schema change is a protocol change: [`SCHEMA_VERSION`] is bumped and both
//! sides reject a frame they do not understand instead of misreading it.
//! Schema 3 adds the cache and attribution fields of [`MemoryTelemetry`] and
//! the typed [`MemoryPressureTelemetry`] guard block with its events and
//! health.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use bincode::Options as _;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Bytes at the start of every native telemetry frame.
pub const MAGIC: [u8; 8] = *b"MTPLXTLM";
/// The schema version this crate writes and the only one it reads.
pub const SCHEMA_VERSION: u16 = 3;
/// Media type of a native telemetry response.
pub const CONTENT_TYPE: &str = "application/vnd.mtplx.telemetry";
/// Header naming the schema version of a native telemetry response.
pub const VERSION_HEADER: &str = "x-mtplx-telemetry-schema";
/// Largest frame accepted for encoding or decoding.
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// The name of the local telemetry file a server writes by default.
pub const DEFAULT_FILE_NAME: &str = "rs-telemetry.bin";

/// Monotonic suffix for atomic write temporary files.
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Why a native telemetry frame could not be encoded or decoded.
#[derive(Debug, Error)]
pub enum Error {
    /// The snapshot could not be serialized.
    #[error("encoding telemetry: {0}")]
    Encode(bincode::Error),
    /// The frame's payload was not a valid snapshot.
    #[error("decoding telemetry: {0}")]
    Decode(bincode::Error),
    /// The frame does not begin with [`MAGIC`].
    #[error("not an MTPLX telemetry frame")]
    BadMagic,
    /// The envelope carries a version this reader does not understand.
    #[error("unsupported telemetry schema version {found} (expected {expected})")]
    Version {
        /// Version found in the frame.
        found: u16,
        /// Version this crate understands.
        expected: u16,
    },
    /// The snapshot itself carries a different version from the envelope.
    #[error("telemetry snapshot schema version {found} (expected {expected})")]
    SnapshotVersion {
        /// Version found in the snapshot.
        found: u16,
        /// Version this crate understands.
        expected: u16,
    },
    /// The frame is larger than [`MAX_FRAME_BYTES`].
    #[error("telemetry frame is {size} bytes, above the {limit}-byte limit")]
    TooLarge {
        /// Size of the payload or frame.
        size: usize,
        /// Maximum accepted size.
        limit: usize,
    },
    /// Reading or atomically replacing the telemetry file failed.
    #[error("telemetry file: {0}")]
    Io(#[from] std::io::Error),
}

/// Stage of the engine thread.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnginePhase {
    /// Loading the model.
    #[default]
    Loading,
    /// Waiting for work.
    Ready,
    /// Generating.
    Busy,
    /// The model failed to load.
    Failed,
    /// The engine thread exited.
    Stopped,
}

impl EnginePhase {
    /// Lowercase label for display.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Busy => "busy",
            Self::Failed => "failed",
            Self::Stopped => "stopped",
        }
    }
}

impl fmt::Display for EnginePhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One complete, self-contained view of a Rust MTPLX server.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    /// Schema version; must equal [`SCHEMA_VERSION`].
    pub schema_version: u16,
    /// When this snapshot was assembled, as Unix seconds.
    pub captured_at_s: f64,
    /// Server process uptime in seconds.
    pub uptime_s: f64,
    /// Server identity and launch facts.
    pub server: ServerTelemetry,
    /// The active serving profile and sampler.
    pub profile: ProfileTelemetry,
    /// Geometry read from the loaded model and optional drafters.
    pub model: ModelTelemetry,
    /// Engine thread state and runtime controls.
    pub engine: EngineTelemetry,
    /// Queue, batch and scheduler counters.
    pub scheduler: SchedulerTelemetry,
    /// Requests currently running, recently finished and lifetime totals.
    pub requests: RequestTelemetry,
    /// MLX memory use and the caps applied at startup.
    pub memory: MemoryTelemetry,
    /// The machine-aware memory plan, when the server can compute it.
    pub memory_plan: Option<MemoryPlanTelemetry>,
    /// The memory-pressure guard's readings, recent actions and health.
    pub memory_pressure: MemoryPressureTelemetry,
    /// The session bank's RAM and SSD tiers, when one is enabled.
    pub session_bank: Option<SessionBankTelemetry>,
    /// The latest fan poll and boost state, when fan polling is enabled.
    pub thermal: Option<ThermalTelemetry>,
    /// The server's current settings, in their reported order.
    pub settings: Vec<SettingTelemetry>,
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            captured_at_s: 0.0,
            uptime_s: 0.0,
            server: ServerTelemetry::default(),
            profile: ProfileTelemetry::default(),
            model: ModelTelemetry::default(),
            engine: EngineTelemetry::default(),
            scheduler: SchedulerTelemetry::default(),
            requests: RequestTelemetry::default(),
            memory: MemoryTelemetry::default(),
            memory_plan: None,
            memory_pressure: MemoryPressureTelemetry::default(),
            session_bank: None,
            thermal: None,
            settings: Vec::new(),
        }
    }
}

/// Identity and readiness facts for the serving process.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerTelemetry {
    /// Implementation name, `mtplx-rs`.
    pub implementation: String,
    /// Server binary version.
    pub version: String,
    /// The loaded pack directory.
    pub pack: String,
    /// Public model id.
    pub model_id: String,
    /// Pack path as reported by health.
    pub model_path: String,
    /// When the server started, as Unix seconds.
    pub started_at_s: f64,
    /// Digest of the serving profile and precision contract.
    pub profile_digest: String,
    /// Whether health currently reports the server as usable.
    pub healthy: bool,
    /// Generation modes the loaded engine offers.
    pub available_generation_modes: Vec<String>,
}

/// The serving profile and its effective sampler.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileTelemetry {
    /// Profile name.
    pub name: String,
    /// Runtime profile identifier.
    pub runtime_profile: String,
    /// Human-readable description.
    pub summary: String,
    /// Resolved reasoning effort.
    pub resolved_reasoning_effort: String,
    /// Effective sampler defaults.
    pub sampler: SamplerTelemetry,
}

/// Effective sampler controls.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SamplerTelemetry {
    /// Temperature.
    pub temperature: f64,
    /// Nucleus threshold.
    pub top_p: f64,
    /// Top-k cutoff.
    pub top_k: i64,
}

/// Runtime manifest facts that identify the model recipe.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RuntimeManifestTelemetry {
    /// Architecture id from `mtplx_runtime.json`.
    pub arch_id: Option<String>,
    /// Model family.
    pub model_family: Option<String>,
    /// Upstream base model.
    pub base_trunk: Option<String>,
    /// Forge version that produced the pack.
    pub mtplx_version: Option<String>,
    /// Recommended serving profile.
    pub recommended_profile: Option<String>,
    /// Maximum MTP depth described by the manifest.
    pub mtp_depth_max: Option<usize>,
    /// Public model id.
    pub public_model_id: Option<String>,
}

/// Geometry of the loaded model and optional drafters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelTelemetry {
    /// Text model type.
    pub model_type: Option<String>,
    /// First architecture named by the pack.
    pub architecture: Option<String>,
    /// Stored weight dtype.
    pub precision: Option<String>,
    /// Hidden width.
    pub hidden_size: Option<usize>,
    /// Transformer layers in the trunk.
    pub layers: Option<usize>,
    /// Query heads.
    pub attention_heads: Option<usize>,
    /// Key/value heads.
    pub kv_heads: Option<usize>,
    /// Per-head dimension.
    pub head_dim: Option<usize>,
    /// Full-attention layer count.
    pub full_attention_layers: Option<usize>,
    /// Recurrent/linear-attention layer count.
    pub linear_attention_layers: Option<usize>,
    /// Full-attention interval.
    pub full_attention_interval: Option<usize>,
    /// Vocabulary size.
    pub vocab_size: Option<usize>,
    /// Largest supported context.
    pub max_position_embeddings: Option<usize>,
    /// N-gram table order.
    pub ngram_size: Option<usize>,
    /// Routed experts per mixture-of-experts layer.
    pub experts: Option<usize>,
    /// Routed experts active per token.
    pub experts_per_token: Option<usize>,
    /// Width of each routed expert's intermediate projection.
    pub moe_intermediate_size: Option<usize>,
    /// Width of each shared expert's intermediate projection.
    pub shared_expert_intermediate_size: Option<usize>,
    /// Indexer query heads for QSA layers.
    pub indexer_heads: Option<usize>,
    /// Indexer key/value heads.
    pub indexer_kv_heads: Option<usize>,
    /// Indexer key head dimension.
    pub indexer_head_dim: Option<usize>,
    /// Indexer pooling ratio.
    pub indexer_compress_ratio: Option<usize>,
    /// Indexer token budget.
    pub indexer_budget: Option<usize>,
    /// MTP head layers.
    pub mtp_layers: Option<usize>,
    /// Layers carrying PLE caching.
    pub ple_layers: Vec<usize>,
    /// Recipe and provenance from the runtime manifest.
    pub manifest: Option<RuntimeManifestTelemetry>,
    /// Block-drafter geometry, when a drafter is packed.
    pub block_drafter: Option<BlockDrafterTelemetry>,
}

/// Geometry of the optional block drafter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BlockDrafterTelemetry {
    /// Drafter layers.
    pub layers: Option<usize>,
    /// Rows verified per block round.
    pub block_size: Option<usize>,
    /// Trunk layers whose hidden states feed the drafter.
    pub target_layers: Vec<usize>,
    /// Drafter vocabulary.
    pub draft_vocab_size: Option<usize>,
    /// Sliding attention window.
    pub sliding_window: Option<usize>,
    /// Drafter attention heads.
    pub attention_heads: Option<usize>,
    /// Drafter key/value heads.
    pub kv_heads: Option<usize>,
    /// Drafter head dimension.
    pub head_dim: Option<usize>,
    /// Drafter intermediate width.
    pub intermediate_size: Option<usize>,
    /// Quantization bits used by the loaded drafter projections.
    pub quant_bits: Option<u32>,
    /// Quantization group size used by the loaded drafter projections.
    pub quant_group_size: Option<u32>,
}

/// Engine thread state and the knobs that shape its work.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineTelemetry {
    /// Engine phase.
    pub phase: EnginePhase,
    /// The load/runtime failure, when the phase is failed.
    pub error: Option<String>,
    /// Seconds the model took to load.
    pub load_seconds: Option<f64>,
    /// Requests finished since start.
    pub requests_served: u64,
    /// Tokens generated since start.
    pub tokens_generated: u64,
    /// Prompt tokens of the last admitted request.
    pub last_prompt_tokens: Option<usize>,
    /// Decode tokens per second of the last finished request.
    pub last_decode_tokens_per_second: Option<f64>,
    /// Prefill tokens per second of the last finished request.
    pub last_prefill_tokens_per_second: Option<f64>,
    /// Active generation mode (`ar`, `mtp` or `block-drafter`).
    pub generation_mode: String,
    /// Active MTP depth, when the MTP head is loaded.
    pub mtp_depth: Option<usize>,
    /// Active block width, when the block drafter is loaded.
    pub block_width: Option<usize>,
    /// Whether the block width narrows on long contexts.
    pub adaptive_block_width: bool,
    /// Whether sampled requests use the speculative lane.
    pub sampled_speculation: bool,
    /// Draft sampler temperature.
    pub draft_temperature: Option<f64>,
    /// Acceptance rate of the last speculative request.
    pub last_acceptance_rate: Option<f64>,
    /// Whether RAM restores at stored block boundaries.
    pub block_prefix_restore: bool,
    /// The window the engine serves.
    pub context_limit: Option<usize>,
    /// Prefill chunk width and its policy flags.
    pub prefill_width: Option<PrefillWidthTelemetry>,
    /// Startup warm-up receipt.
    pub warmup: Option<WarmupTelemetry>,
    /// Metal memory caps applied by the engine.
    pub memory_caps: Option<MemoryCapsTelemetry>,
}

/// How the engine schedules prefill rows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefillWidthTelemetry {
    /// Rows per prefill forward.
    pub chunk: usize,
    /// Whether the chunk was pinned by an operator value.
    pub pinned: bool,
    /// Whether tiny tails coalesce into the preceding chunk.
    pub coalesce: bool,
}

/// Startup warm-up receipt.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct WarmupTelemetry {
    /// Token budget requested.
    pub tokens: usize,
    /// Tokens actually generated.
    pub completion_tokens: usize,
    /// Seconds taken.
    pub seconds: f64,
    /// Failure, when the warm-up failed.
    pub error: Option<String>,
}

/// Metal limits applied before loading the model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryCapsTelemetry {
    /// Whether the limits were applied.
    pub applied: bool,
    /// Physical RAM.
    pub total_ram_bytes: u64,
    /// MLX allocator limit.
    pub memory_limit_bytes: u64,
    /// Where the allocator limit came from.
    pub memory_limit_source: String,
    /// Wired-memory limit applied.
    pub wired_limit_bytes: u64,
    /// Wired limit requested when macOS substituted a lower one.
    pub wired_limit_requested_bytes: Option<u64>,
    /// macOS's recommended working set, when it substituted one.
    pub system_wired_limit_bytes: Option<u64>,
    /// Why no cap was applied.
    pub error: Option<String>,
    /// MLX command-buffer rule in force.
    pub command_buffer: Option<CommandBufferTelemetry>,
}

/// MLX command-buffer rule applied by the process.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CommandBufferTelemetry {
    /// Size limit in MiB, when one is set.
    pub value_mb: Option<u64>,
    /// Where the rule came from.
    pub source: String,
}

/// Queue, batching and scheduler counters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SchedulerTelemetry {
    /// Requests waiting for a lane.
    pub queued_requests: usize,
    /// Requests currently holding a lane.
    pub active_requests: usize,
    /// Tokens generated so far by all active lanes.
    pub active_generated_tokens: Option<usize>,
    /// Requests admitted since start.
    pub admitted: u64,
    /// Requests cancelled before finishing.
    pub cancelled: u64,
    /// Prefill chunks chosen.
    pub prefill_chunks: u64,
    /// Decode rounds chosen.
    pub decode_rounds: u64,
    /// Prefills that preempted another lane's unfinished work.
    pub prefill_preemptions: u64,
    /// Decode forwards that ran at least two lanes together.
    pub batched_forwards: u64,
    /// Batched speculative rounds.
    pub batched_mtp_rounds: u64,
    /// Largest batch observed.
    pub largest_batch: usize,
}

/// Request history, in-flight work and throughput aggregates.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestTelemetry {
    /// Requests currently running.
    pub in_flight: Vec<InFlightTelemetry>,
    /// The most recent completed requests, oldest first.
    pub recent: Vec<RequestSummaryTelemetry>,
    /// Rolling decode throughput.
    pub rolling: RollingTelemetry,
    /// Aggregate prefill rates.
    pub prefill_rates: PrefillRatesTelemetry,
    /// Lifetime request totals.
    pub lifetime: LifetimeTelemetry,
}

/// One request currently holding a lane.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct InFlightTelemetry {
    /// Request id.
    pub request_id: String,
    /// Endpoint that admitted it.
    pub endpoint: String,
    /// Session id, when known.
    pub session_id: Option<String>,
    /// Model id.
    pub model: String,
    /// When it started, as Unix seconds.
    pub started_s: f64,
    /// Seconds since it started.
    pub age_s: f64,
    /// Start of the prompt, for recognition only.
    pub prompt_preview: String,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Whether cancellation was requested.
    pub cancelled: bool,
    /// Tokens generated so far.
    pub generated_tokens: usize,
    /// Seconds spent decoding.
    pub decode_elapsed_s: f64,
    /// Current decode rate.
    pub decode_tok_s: Option<f64>,
}

/// One completed request's timeline, cache and speculation facts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RequestSummaryTelemetry {
    /// Request id.
    pub request_id: String,
    /// Endpoint that admitted it.
    pub endpoint: String,
    /// Session id, when the request used one.
    pub session_id: Option<String>,
    /// Model id.
    pub model: String,
    /// Prompt token count.
    pub prompt_tokens: usize,
    /// Prompt tokens restored from the session bank.
    pub cached_tokens: usize,
    /// Prompt tokens actually prefilled.
    pub new_prefill_tokens: usize,
    /// Where the restored state came from (`ram`, `ssd` or `none`).
    pub cache_source: Option<String>,
    /// Whether the session bank restored a prefix.
    pub session_cache_hit: bool,
    /// Why the lookup missed.
    pub cache_miss_reason: Option<String>,
    /// Completion token count.
    pub completion_tokens: usize,
    /// Generated token count reported by the engine.
    pub generated_tokens: usize,
    /// Prompt evaluation time in seconds.
    pub prompt_eval_time_s: f64,
    /// Prefill tokens per second.
    pub prefill_tok_s: Option<f64>,
    /// Prefill compute rate, excluding cache reads.
    pub prefill_compute_tok_s: Option<f64>,
    /// Time to first token.
    pub ttft_s: f64,
    /// Decode time after first token.
    pub decode_elapsed_s: f64,
    /// Decode tokens per second.
    pub decode_tok_s: Option<f64>,
    /// Total request time.
    pub request_elapsed_s: f64,
    /// Total request rate.
    pub request_tok_s: Option<f64>,
    /// Drafted tokens.
    pub drafted_tokens: usize,
    /// Accepted drafts.
    pub accepted_drafts: usize,
    /// Finish reason.
    pub finish_reason: String,
    /// Whether cancellation was requested.
    pub request_cancelled: bool,
    /// When it finished, as Unix seconds.
    pub completed_at_s: f64,
    /// Context length at completion.
    pub context_len: usize,
    /// Whether this was a warm-up request.
    pub warmup: bool,
    /// Restore mode (`cold`, `clone`, `reference_lease`, ...).
    pub session_restore_mode: Option<String>,
    /// Where the request's session identity came from.
    pub request_session_source: Option<String>,
    /// Seconds spent restoring from RAM or SSD.
    pub session_restore_seconds: Option<f64>,
    /// Restore precision (`exact` or `inexact`).
    pub session_restore_precision: Option<String>,
    /// Per-request speculation breakdown.
    pub speculation: Option<SpeculationTelemetry>,
    /// Thinking-guard summary for the request.
    pub thinking_guard: Option<ThinkingGuardTelemetry>,
    /// Client-requested thinking budget, when sent.
    pub request_thinking_budget: Option<usize>,
    /// Field that carried the client thinking budget.
    pub request_thinking_budget_field: Option<String>,
}

/// What one speculative request did, including verify width and depth.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeculationTelemetry {
    /// Maximum drafts per round.
    pub depth: usize,
    /// Drafts made.
    pub drafted_tokens: u64,
    /// Drafts accepted.
    pub accepted_drafts: u64,
    /// Trunk forwards used to verify drafts.
    pub verify_calls: u64,
    /// Drafts made at each depth.
    pub drafted_by_depth: Vec<u64>,
    /// Drafts accepted at each depth.
    pub accepted_by_depth: Vec<u64>,
    /// Verify calls grouped by round width, ascending.
    pub verify_widths: Vec<VerifyWidthTelemetry>,
    /// Drafting time.
    pub draft_seconds: f64,
    /// Verification time.
    pub verify_seconds: f64,
    /// Distribution/chain work inside verification.
    pub chain_seconds: f64,
    /// Row-reading work inside verification.
    pub row_read_seconds: f64,
    /// Cache commit work inside verification.
    pub commit_seconds: f64,
    /// Copied-context statistics, when the lane used them.
    pub context_copy: Option<ContextCopyTelemetry>,
}

impl SpeculationTelemetry {
    /// Accepted drafts divided by drafts made.
    #[must_use]
    pub fn acceptance_rate(&self) -> Option<f64> {
        (self.drafted_tokens > 0).then(|| count(self.accepted_drafts) / count(self.drafted_tokens))
    }

    /// Average tokens produced per verify call, when any round was verified.
    #[must_use]
    pub fn tokens_per_verify(&self) -> Option<f64> {
        (self.verify_calls > 0).then(|| {
            count(self.accepted_drafts.saturating_add(self.verify_calls)) / count(self.verify_calls)
        })
    }
}

/// A count as an `f64`, saturating far past any real token count.
fn count(value: u64) -> f64 {
    u32::try_from(value).map_or(f64::from(u32::MAX), f64::from)
}

/// Verify calls that used one width.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VerifyWidthTelemetry {
    /// This many drafts plus the anchor were verified together.
    pub width: usize,
    /// Calls at that width.
    pub calls: u64,
}

/// Context-copy or block-lookup lane statistics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ContextCopyTelemetry {
    /// Rounds that looked for a matching block.
    pub probes: u64,
    /// Probes that found a block.
    pub hits: u64,
    /// Rounds that verified a copied block.
    pub rounds: u64,
    /// Drafts held by copied blocks.
    pub drafted_tokens: u64,
    /// Copied drafts accepted by the trunk.
    pub accepted_drafts: u64,
    /// Rounds whose copied token sequence was entirely accepted.
    pub full_blocks: u64,
    /// Rounds widened to seven drafts.
    pub promotions: u64,
    /// Times a poor copied run suspended the lane.
    pub suspensions: u64,
}

/// Thinking-budget steering summary for one request.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThinkingGuardTelemetry {
    /// Whether the guard was enabled.
    pub enabled: bool,
    /// Configured thinking budget.
    pub budget_tokens: usize,
    /// Thinking tokens observed.
    pub think_tokens: usize,
    /// Which trigger engaged the guard.
    pub engaged: Option<String>,
    /// Tokens forced by the guard.
    pub forced_emitted: usize,
    /// Position at which thinking closed.
    pub closed_at: Option<usize>,
    /// Whether the guard went dormant.
    pub dormant: bool,
    /// Natural closes observed.
    pub natural_closes: usize,
    /// Reopen events.
    pub reopens: usize,
    /// Whether novelty closed the guard.
    pub novelty_close: bool,
    /// Positions where re-entry was banned.
    pub reentry_banned_positions: usize,
}

/// Rolling decode throughput.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RollingTelemetry {
    /// Window length in seconds.
    pub window_s: f64,
    /// Samples in the window.
    pub count: usize,
    /// Slowest sample.
    pub min: Option<f64>,
    /// Fastest sample.
    pub max: Option<f64>,
    /// Mean sample.
    pub mean: Option<f64>,
    /// Median sample.
    pub p50: Option<f64>,
    /// 95th percentile sample.
    pub p95: Option<f64>,
    /// Highest decode rate seen since start.
    pub sticky_all_time_max: f64,
    /// When the highest rate was seen.
    pub sticky_all_time_when_s: f64,
    /// Lowest decode rate seen since start.
    pub all_time_min: Option<f64>,
    /// Individual samples.
    pub history: Vec<ThroughputPointTelemetry>,
}

/// One throughput sample.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThroughputPointTelemetry {
    /// Sample time, as Unix seconds.
    pub t: f64,
    /// Decode rate.
    pub tok_s: f64,
    /// Session id, when known.
    pub session_id: Option<String>,
}

/// Aggregate prefill history.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefillRatesTelemetry {
    /// Prompt tokens sampled.
    pub tokens: u64,
    /// Time spent prefilling them.
    pub compute_time_s: f64,
    /// Fastest sampled prefill rate.
    pub peak_tok_s: Option<f64>,
    /// Samples retained.
    pub samples: usize,
    /// Capacity of the retained history.
    pub capacity: usize,
}

/// Lifetime request totals for the serving process.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LifetimeTelemetry {
    /// Server start, as Unix seconds.
    pub started_at_s: f64,
    /// Uptime at snapshot time.
    pub uptime_s: f64,
    /// Prompt tokens since start.
    pub prompt_tokens_total: usize,
    /// Completion tokens since start.
    pub completion_tokens_total: usize,
    /// Cached prompt tokens since start.
    pub cached_tokens_total: usize,
    /// Prompt plus completion tokens.
    pub tokens_total: usize,
    /// Finished requests since start.
    pub requests_total: usize,
    /// Cancelled requests since start.
    pub cancelled_total: usize,
}

/// Current MLX allocation and limits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryTelemetry {
    /// Bytes currently held by MLX arrays.
    pub active_bytes: Option<u64>,
    /// Bytes held by MLX's recycled-buffer pool.
    pub cache_bytes: Option<u64>,
    /// Peak bytes held by MLX since start.
    pub peak_bytes: Option<u64>,
    /// Bytes held by the vision tower, when it is loaded.
    pub vision_resident_bytes: Option<u64>,
    /// Root model weights counted by the memory plan.
    pub model_weights_bytes: Option<u64>,
    /// Bytes held by the session bank in RAM.
    pub session_bank_bytes: Option<u64>,
    /// Active bytes not attributed to weights or the session bank.
    pub generation_working_bytes: Option<u64>,
    /// Process physical footprint, when the probe succeeded.
    pub phys_footprint_bytes: Option<u64>,
    /// Process footprint outside MLX's active and cache bytes.
    pub host_overhang_bytes: Option<u64>,
    /// Startup caps and limits.
    pub caps: Option<MemoryCapsTelemetry>,
}

/// The memory-pressure guard's readings, recent actions and health.
///
/// Mirrors the JSON snapshot's `memory_pressure_level`,
/// `memory_pressure_source`, `allocator_fraction`,
/// `system_available_bytes`, `memory_guard_events` and `memory_guard` fields.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryPressureTelemetry {
    /// macOS/allocator/system pressure: 0 unknown, 1 normal, 2 warning, 4 critical.
    pub level: u8,
    /// `macos`, `allocator`, `system_available` or `unknown`.
    pub source: String,
    /// MLX's active+cache (plus charged host overhang) over the Metal limit.
    pub allocator_fraction: f64,
    /// The kernel's supply figure from the last check.
    pub system_available_bytes: Option<u64>,
    /// Whether a guard step is currently degraded.
    pub guard_degraded: bool,
    /// Degraded guard steps, oldest first.
    pub degraded: Vec<GuardDegradedStepTelemetry>,
    /// Lifetime guard error count.
    pub guard_errors: u64,
    /// The most recent guard error, retained after the step recovers.
    pub guard_last_error: Option<GuardDegradedStepTelemetry>,
    /// The last eight guard actions, oldest first.
    pub events: Vec<GuardEventTelemetry>,
}

impl Default for MemoryPressureTelemetry {
    fn default() -> Self {
        Self {
            level: 0,
            source: "macos".to_owned(),
            allocator_fraction: 0.0,
            system_available_bytes: None,
            guard_degraded: false,
            degraded: Vec::new(),
            guard_errors: 0,
            guard_last_error: None,
            events: Vec::new(),
        }
    }
}

/// One degraded guard step: Python's `_memory_guard_health` error record.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GuardDegradedStepTelemetry {
    /// Guard step that failed, Python's `where` (for example `pressure_trim`).
    pub location: String,
    /// Error text Python recorded for the failure.
    pub error: String,
    /// When the failure happened, as Unix seconds.
    pub ts: f64,
}

/// One guard action from Python's `memory_guard_events` ring.
///
/// A `pressure_trim` receipt fills the typed fields. A future action, or a
/// value whose type this schema does not model, still travels in
/// [`Self::detail`] as a JSON-shaped [`SettingValue`] object, so no field of
/// an event is lost on the wire.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GuardEventTelemetry {
    /// When the action was recorded, as Unix seconds.
    pub ts: f64,
    /// Action name, for example `pressure_trim`.
    pub action: String,
    /// Pressure level the action saw.
    pub level: Option<u8>,
    /// Where the pressure level came from (`macos`, `allocator`, ...).
    pub level_source: Option<String>,
    /// Allocator fraction the action saw.
    pub allocator_fraction: Option<f64>,
    /// Kernel supply the action saw.
    pub system_available_bytes: Option<u64>,
    /// Whether the machine read as thrashing.
    pub system_thrashing: Option<bool>,
    /// Whether the compressor read as full.
    pub system_compressor_full: Option<bool>,
    /// The whole-machine reading the action saw, when one was available.
    pub system_memory: Option<SystemMemoryTelemetry>,
    /// Process physical footprint the action saw.
    pub phys_footprint_bytes: Option<u64>,
    /// Session-bank entries the action evicted.
    pub bank_entries_evicted: Option<usize>,
    /// Session-bank bytes after the action.
    pub bank_bytes_after: Option<u64>,
    /// Seconds a busy warning was deferred.
    pub deferred_s: Option<f64>,
    /// Why the trim failed, when it did.
    pub trim_error: Option<String>,
    /// Whether the action left the guard degraded.
    pub guard_degraded: Option<bool>,
    /// Event fields this schema does not model, keyed by their Python names.
    pub detail: Option<SettingValue>,
}

/// One whole-machine memory reading carried by a guard event.
///
/// Mirrors `mtplx_thermal::system_memory::SystemMemory::to_json`: the supply
/// fields are always present, and a breakdown field is `None` when the kernel
/// did not report it or, for the reclaimable credit, when none was credited.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SystemMemoryTelemetry {
    /// Kernel supply in bytes: `min(total, free + file-backed)`.
    pub available_bytes: u64,
    /// Physical RAM in bytes.
    pub total_bytes: u64,
    /// `kern.memorystatus_level` in `0..=100`, or `-1` when unreadable.
    pub memorystatus_level: i32,
    /// Free plus purgeable bytes.
    pub free_bytes: Option<u64>,
    /// Clean file-backed bytes excluding speculative pages.
    pub file_backed_bytes: Option<u64>,
    /// Wired bytes.
    pub wired_bytes: Option<u64>,
    /// Compressor bytes.
    pub compressor_bytes: Option<u64>,
    /// Swap in use.
    pub swap_used_bytes: Option<u64>,
    /// Inactive pages in bytes.
    pub inactive_bytes: Option<u64>,
    /// Purgeable pages in bytes.
    pub purgeable_bytes: Option<u64>,
    /// Speculative pages in bytes.
    pub speculative_bytes: Option<u64>,
    /// Internal (anonymous) pages in bytes.
    pub internal_bytes: Option<u64>,
    /// Inactive bytes credited as reclaimable supply, when any.
    pub reclaimable_inactive_credit_bytes: Option<u64>,
}

/// Python's `MemoryPlan.to_dict`, carried natively for dashboards.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MemoryPlanTelemetry {
    /// Whether the plan could be computed.
    pub available: bool,
    /// Why it could not be computed.
    pub unavailable_reason: Option<String>,
    /// Physical RAM.
    pub total_ram_bytes: u64,
    /// Simulated machine budget, when present.
    pub memory_budget_bytes: Option<u64>,
    /// Engine envelope after the OS reserve.
    pub usable_bytes: u64,
    /// Root weights, excluding a streamed n-gram table.
    pub model_weights_bytes: u64,
    /// Bytes of the n-gram table streamed from SSD.
    pub ngram_table_streamed_bytes: u64,
    /// Dense-attention KV bytes per token.
    pub kv_bytes_per_token: u64,
    /// KV storage mode.
    pub kv_quantization: String,
    /// Compute mode.
    pub compute_mode: String,
    /// Effective KV mode.
    pub kv_mode: String,
    /// Concurrent lanes priced.
    pub lanes: u64,
    /// Effective KV bytes per token.
    pub kv_bytes_per_token_effective: u64,
    /// QSA state and MTP-head KV beyond dense KV.
    pub aux_bytes_per_token: u64,
    /// Fixed cache outside the per-token streams.
    pub fixed_cache_bytes: u64,
    /// QSA prefill transient per token.
    pub prefill_transient_bytes_per_token: u64,
    /// One active forward's KV copy per token.
    pub attention_kv_copy_bytes_per_token: u64,
    /// MTP history KV per token.
    pub mtp_history_bytes_per_token: u64,
    /// Coarse draft vocabulary.
    pub coarse_draft_vocab_bytes: u64,
    /// Loaded block-drafter weights plus ring.
    pub block_drafter_bytes: u64,
    /// GDN undo snapshots.
    pub gdn_undo_snapshot_bytes: u64,
    /// Physical RAM outside the engine envelope.
    pub os_headroom_bytes: u64,
    /// Whether at least the context floor fits.
    pub model_fits: bool,
    /// Largest window the machine can commit to.
    pub context_window_fit: u64,
    /// Window the server should serve.
    pub context_window_resolved: u64,
    /// Whether the machine bound the window.
    pub context_machine_bound: bool,
    /// Whether the requested window exceeds the fit.
    pub context_overcommitted: bool,
    /// Tokens reserved for a full-window conversation.
    pub kv_reserve_tokens: u64,
    /// Bytes reserved for a full-window conversation.
    pub kv_reserve_bytes: u64,
    /// Configured bank budget when live KV is idle.
    pub bank_idle_max_bytes: u64,
    /// Bank budget safe under load.
    pub bank_steady_bytes: u64,
    /// Runtime transient reserve used.
    pub runtime_transients_bytes: u64,
    /// Bank floor used.
    pub bank_floor_bytes: u64,
    /// Whether the tight-machine rule was used.
    pub tight_machine: bool,
    /// Memory left after all commitments.
    pub headroom_bytes: u64,
    /// Where the engine envelope came from.
    pub usable_source: String,
    /// Explanatory notes for the operator.
    pub notes: Vec<String>,
}

/// The session bank's current numbers and internals.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SessionBankTelemetry {
    /// Current RAM and SSD counters.
    pub stats: BankStatsTelemetry,
    /// Budgets the bank enforces.
    pub limits: Option<BankLimitsTelemetry>,
    /// Entries currently held, most recently used first.
    pub entries: Vec<BankEntryTelemetry>,
    /// Diagnosis of the most recent lookup.
    pub last_lookup: Option<LastLookupTelemetry>,
    /// SSD tier directory.
    pub ssd_dir: Option<String>,
    /// Whether the tier writes but never restores.
    pub ssd_write_only: bool,
}

/// RAM and SSD counters for the bank.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BankStatsTelemetry {
    /// Entries held in RAM.
    pub entries: usize,
    /// Bytes held in RAM.
    pub bytes: u64,
    /// Restore hits.
    pub hits: u64,
    /// Lookup misses.
    pub misses: u64,
    /// Entries evicted by budget or idle time.
    pub evicted: u64,
    /// The SSD tier's counters.
    pub ssd: Option<SsdTelemetry>,
    /// Why the SSD tier did not open.
    pub ssd_error: Option<String>,
    /// Bytes of the most recently committed entry, by part.
    pub last_entry: Option<BankEntryBytesTelemetry>,
}

/// RAM entry composition.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BankEntryBytesTelemetry {
    /// Tokens covered.
    pub tokens: usize,
    /// Checkpoints retained.
    pub checkpoints: usize,
    /// Bytes of each checkpoint's recurrent state.
    pub checkpoint_bytes: u64,
    /// Bytes of trunk KV/QSA buffers.
    pub positional_bytes: u64,
    /// Bytes of MTP-head buffers.
    pub head_bytes: u64,
    /// Bytes of the block drafter's ring.
    pub ring_bytes: u64,
}

/// SSD tier counters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SsdTelemetry {
    /// Entries on disk.
    pub entries: usize,
    /// Bytes of entry blobs.
    pub bytes: u64,
    /// Disk budget.
    pub cap: u64,
    /// Entries waiting to be staged.
    pub pending: usize,
    /// Entries handed to the writer.
    pub staged: u64,
    /// Entries written.
    pub written: u64,
    /// Entries dropped.
    pub dropped: u64,
    /// Entries skipped for being below the minimum prefix.
    pub skipped_short: u64,
    /// Minimum stored prefix length.
    pub min_prefix_tokens: usize,
    /// Writes that failed.
    pub failed: u64,
    /// SSD restore hits.
    pub hits: u64,
    /// Lookups skipped while the writer held the store.
    pub busy_skips: u64,
    /// Most recent tier error.
    pub last_error: Option<String>,
}

/// Budgets enforced by the bank.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BankLimitsTelemetry {
    /// Maximum entries.
    pub max_entries: usize,
    /// Maximum bytes.
    pub max_bytes: u64,
    /// Maximum bytes for one session.
    pub per_session_max_bytes: u64,
    /// Maximum entries for one session.
    pub per_session_max_entries: usize,
    /// Idle lifetime in seconds.
    pub idle_ttl_s: Option<f64>,
}

/// One bank entry.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BankEntryTelemetry {
    /// Session that owns it.
    pub session_id: Option<String>,
    /// Tokens covered.
    pub tokens: usize,
    /// Prompt length at commit.
    pub prompt_len: usize,
    /// Stored checkpoint positions.
    pub checkpoints: Vec<usize>,
    /// Bytes held.
    pub bytes: u64,
    /// Creation time, as Unix seconds.
    pub created_unix_s: f64,
    /// Last access, as Unix seconds.
    pub last_access_unix_s: f64,
}

/// Diagnosis of the last bank lookup.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LastLookupTelemetry {
    /// Prompt length.
    pub prompt_len: usize,
    /// Session id.
    pub session_id: String,
    /// Whether the lookup restored.
    pub hit: bool,
    /// Why it missed.
    pub miss_reason: Option<String>,
    /// Prompt tokens restored.
    pub cached_tokens: usize,
    /// Prompt tokens actually prefilled.
    pub new_prefill_tokens: usize,
    /// Restore source.
    pub source: String,
    /// Restore time in seconds.
    pub restore_seconds: f64,
    /// Session that matched the prompt furthest.
    pub best_session_id: Option<String>,
    /// Tokens in that best entry.
    pub best_prefix_len: usize,
    /// Shared prefix tokens.
    pub common_prefix_tokens: usize,
    /// Position where prompt and entry diverge.
    pub divergence_at_token: Option<usize>,
    /// Whether the prompt covers the entire stored entry.
    pub exact_prefix_match: bool,
}

/// Latest fan and boost state.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ThermalTelemetry {
    /// Current fan mode.
    pub fan_mode: String,
    /// Whether fans are boosted.
    pub fan_boost_active: bool,
    /// Whether a max-fan lease was requested.
    pub max_requested: bool,
    /// Whether max fans were verified.
    pub max_verified: bool,
    /// Whether the actual fan ramp was verified.
    pub actual_ramp_verified: bool,
    /// Whether the smart controller is active.
    pub smart_active: bool,
    /// Whether the smart controller commanded max fans.
    pub smart_commanded_max: bool,
    /// When the fan summary was sampled, as Unix seconds.
    pub sampled_at_s: Option<f64>,
    /// Slowest fan in the sample.
    pub fan_min_rpm: Option<i64>,
    /// Fastest fan in the sample.
    pub fan_max_rpm: Option<i64>,
    /// Individual fans in the sample.
    pub fans: Vec<FanTelemetry>,
}

/// One fan reading.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FanTelemetry {
    /// Reported RPM.
    pub rpm: Option<i64>,
    /// Requested RPM.
    pub target_rpm: Option<i64>,
    /// Measured RPM.
    pub actual_rpm: Option<i64>,
    /// Fan capacity.
    pub max_capacity_rpm: Option<i64>,
    /// Fan mode.
    pub mode: Option<String>,
}

/// One settings value, preserving the setting's type through the binary wire.
///
/// This is also the JSON-shaped carrier for guard-event fields that
/// [`GuardEventTelemetry`] does not model, so consumers need only one
/// recursive value decoder.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SettingValue {
    /// An unset value.
    Null,
    /// A boolean.
    Bool(bool),
    /// An integer.
    Integer(i64),
    /// A floating-point value.
    Float(f64),
    /// A string.
    String(String),
    /// An array.
    Array(Vec<Self>),
    /// An object, in reported key order.
    Object(Vec<(String, Self)>),
}

impl fmt::Display for SettingValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("null"),
            Self::Bool(value) => write!(f, "{value}"),
            Self::Integer(value) => write!(f, "{value}"),
            Self::Float(value) => write!(f, "{value}"),
            Self::String(value) => f.write_str(value),
            Self::Array(values) => {
                f.write_str("[")?;
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{value}")?;
                }
                f.write_str("]")
            }
            Self::Object(values) => {
                f.write_str("{")?;
                for (index, (key, value)) in values.iter().enumerate() {
                    if index > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{key}: {value}")?;
                }
                f.write_str("}")
            }
        }
    }
}

/// One named setting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SettingTelemetry {
    /// Setting key.
    pub key: String,
    /// Setting value.
    pub value: SettingValue,
}

fn options() -> impl bincode::Options {
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
}

/// Encode a snapshot into the versioned native telemetry frame.
///
/// # Errors
///
/// Returns [`Error::SnapshotVersion`] when the snapshot does not carry
/// [`SCHEMA_VERSION`], [`Error::TooLarge`] when the frame exceeds the limit,
/// and [`Error::Encode`] when bincode rejects a value.
pub fn encode(snapshot: &TelemetrySnapshot) -> Result<Vec<u8>, Error> {
    if snapshot.schema_version != SCHEMA_VERSION {
        return Err(Error::SnapshotVersion {
            found: snapshot.schema_version,
            expected: SCHEMA_VERSION,
        });
    }
    let payload = options().serialize(snapshot).map_err(Error::Encode)?;
    let size = MAGIC.len().saturating_add(2).saturating_add(payload.len());
    if size > MAX_FRAME_BYTES {
        return Err(Error::TooLarge {
            size,
            limit: MAX_FRAME_BYTES,
        });
    }
    let mut frame = Vec::with_capacity(size);
    frame.extend_from_slice(&MAGIC);
    frame.extend_from_slice(&SCHEMA_VERSION.to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decode a versioned native telemetry frame.
///
/// # Errors
///
/// Returns [`Error::BadMagic`] or [`Error::Version`] for a foreign or newer
/// frame, [`Error::TooLarge`] for an oversized frame, and
/// [`Error::SnapshotVersion`] or [`Error::Decode`] when the payload does not
/// match this schema.
pub fn decode(bytes: &[u8]) -> Result<TelemetrySnapshot, Error> {
    if bytes.len() > MAX_FRAME_BYTES {
        return Err(Error::TooLarge {
            size: bytes.len(),
            limit: MAX_FRAME_BYTES,
        });
    }
    if bytes.len() < MAGIC.len() + 2 {
        return Err(Error::BadMagic);
    }
    if bytes[..MAGIC.len()] != MAGIC {
        return Err(Error::BadMagic);
    }
    let found = u16::from_le_bytes([bytes[MAGIC.len()], bytes[MAGIC.len() + 1]]);
    if found != SCHEMA_VERSION {
        return Err(Error::Version {
            found,
            expected: SCHEMA_VERSION,
        });
    }
    let snapshot: TelemetrySnapshot = options()
        .deserialize(&bytes[MAGIC.len() + 2..])
        .map_err(Error::Decode)?;
    if snapshot.schema_version != SCHEMA_VERSION {
        return Err(Error::SnapshotVersion {
            found: snapshot.schema_version,
            expected: SCHEMA_VERSION,
        });
    }
    Ok(snapshot)
}

/// Read and decode an atomic telemetry file.
///
/// # Errors
///
/// Returns [`Error::Io`] when the file cannot be read and any [`Error`] from
/// [`decode`] when its frame is invalid.
pub fn read_file(path: &Path) -> Result<TelemetrySnapshot, Error> {
    decode(&fs::read(path)?)
}

/// Atomically replace `path` with an encoded snapshot.
///
/// The file is written beside its destination, synced, and renamed into
/// place, so a reader never observes a partial frame. On Unix the new file is
/// mode `0600` because telemetry can contain prompt previews and session ids.
///
/// # Errors
///
/// Returns [`Error::Io`] for filesystem failures and any [`Error`] from
/// [`encode`].
pub fn write_file(path: &Path, snapshot: &TelemetrySnapshot) -> Result<(), Error> {
    let bytes = encode(snapshot)?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    if let Some(parent) = parent {
        fs::create_dir_all(parent)?;
    }
    let name = path.file_name().map_or_else(
        || "telemetry.bin".into(),
        |name| name.to_string_lossy().into_owned(),
    );
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let temporary: PathBuf = parent.unwrap_or_else(|| Path::new(".")).join(format!(
        ".{name}.{}.{nonce}.{}.tmp",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> Result<(), Error> {
        let mut open = OpenOptions::new();
        open.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            open.mode(0o600);
        }
        let mut file = open.open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_pressure() -> MemoryPressureTelemetry {
        MemoryPressureTelemetry {
            level: 2,
            source: "allocator".into(),
            allocator_fraction: 0.977,
            system_available_bytes: Some(3_000_000_000),
            guard_degraded: true,
            degraded: vec![GuardDegradedStepTelemetry {
                location: "pressure_trim".into(),
                error: "the bank refused".into(),
                ts: 1_900_000_000.5,
            }],
            guard_errors: 2,
            guard_last_error: Some(GuardDegradedStepTelemetry {
                location: "pressure_trim".into(),
                error: "the bank refused".into(),
                ts: 1_900_000_000.5,
            }),
            events: vec![
                GuardEventTelemetry {
                    ts: 1_900_000_000.25,
                    action: "pressure_trim".into(),
                    level: Some(2),
                    level_source: Some("allocator".into()),
                    allocator_fraction: Some(0.977),
                    system_available_bytes: Some(3_000_000_000),
                    system_thrashing: Some(false),
                    system_compressor_full: Some(false),
                    system_memory: Some(SystemMemoryTelemetry {
                        available_bytes: 3_000_000_000,
                        total_bytes: 137_438_953_472,
                        memorystatus_level: 1,
                        free_bytes: Some(1_000_000_000),
                        file_backed_bytes: Some(2_000_000_000),
                        wired_bytes: Some(10_000_000_000),
                        compressor_bytes: Some(500_000_000),
                        swap_used_bytes: Some(0),
                        inactive_bytes: Some(4_000_000_000),
                        purgeable_bytes: Some(1_500_000_000),
                        speculative_bytes: Some(200_000_000),
                        internal_bytes: Some(60_000_000_000),
                        reclaimable_inactive_credit_bytes: Some(2_000_000_000),
                    }),
                    phys_footprint_bytes: Some(80_000_000_000),
                    bank_entries_evicted: Some(2),
                    bank_bytes_after: Some(1_000_000_000),
                    deferred_s: Some(12.5),
                    trim_error: Some("the bank refused".into()),
                    guard_degraded: Some(true),
                    detail: Some(SettingValue::Object(vec![(
                        "future_field".into(),
                        SettingValue::Bool(true),
                    )])),
                },
                GuardEventTelemetry {
                    ts: 1_900_000_001.0,
                    action: "pressure_abort_armed".into(),
                    level: Some(4),
                    detail: Some(SettingValue::Object(vec![(
                        "streak".into(),
                        SettingValue::Integer(3),
                    )])),
                    ..GuardEventTelemetry::default()
                },
            ],
        }
    }

    fn sample() -> TelemetrySnapshot {
        let mut snapshot = TelemetrySnapshot::default();
        snapshot.captured_at_s = 1_900_000_000.25;
        snapshot.server.implementation = "mtplx-rs".into();
        snapshot.engine.phase = EnginePhase::Busy;
        snapshot.engine.mtp_depth = Some(2);
        snapshot.engine.block_width = Some(8);
        snapshot.memory_plan = Some(MemoryPlanTelemetry {
            available: true,
            total_ram_bytes: 137_438_953_472,
            model_weights_bytes: 25_487_067_249,
            context_window_fit: 1_048_576,
            context_window_resolved: 262_144,
            bank_idle_max_bytes: 51_539_607_552,
            headroom_bytes: 8_703_307_151,
            notes: vec!["a note".to_owned()],
            ..MemoryPlanTelemetry::default()
        });
        snapshot.memory.active_bytes = Some(30 << 30);
        snapshot.memory.cache_bytes = Some(2 << 30);
        snapshot.memory.peak_bytes = Some(36 << 30);
        snapshot.memory.vision_resident_bytes = Some(1 << 30);
        snapshot.memory.model_weights_bytes = Some(20 << 30);
        snapshot.memory.session_bank_bytes = Some(3 << 30);
        snapshot.memory.generation_working_bytes = Some(7 << 30);
        snapshot.memory.phys_footprint_bytes = Some(40 << 30);
        snapshot.memory.host_overhang_bytes = Some(8 << 30);
        snapshot.memory_pressure = sample_pressure();
        snapshot.requests.recent.push(RequestSummaryTelemetry {
            request_id: "req-1".into(),
            prompt_tokens: 4096,
            completion_tokens: 64,
            speculation: Some(SpeculationTelemetry {
                depth: 2,
                drafted_tokens: 120,
                accepted_drafts: 90,
                verify_calls: 60,
                drafted_by_depth: vec![60, 60],
                accepted_by_depth: vec![50, 40],
                verify_widths: vec![
                    VerifyWidthTelemetry {
                        width: 2,
                        calls: 40,
                    },
                    VerifyWidthTelemetry {
                        width: 3,
                        calls: 20,
                    },
                ],
                draft_seconds: 0.015,
                verify_seconds: 0.04,
                ..SpeculationTelemetry::default()
            }),
            ..RequestSummaryTelemetry::default()
        });
        snapshot
    }

    #[test]
    fn frame_round_trips_the_full_snapshot() {
        let snapshot = sample();
        let frame = encode(&snapshot).expect("encodes");
        assert_eq!(&frame[..MAGIC.len()], &MAGIC);
        assert_eq!(
            u16::from_le_bytes([frame[MAGIC.len()], frame[MAGIC.len() + 1]]),
            SCHEMA_VERSION
        );
        let decoded = decode(&frame).expect("decodes");
        assert_eq!(decoded, snapshot);
        let spec = decoded.requests.recent[0]
            .speculation
            .as_ref()
            .expect("speculation");
        assert_eq!(spec.acceptance_rate(), Some(0.75));
        assert_eq!(spec.tokens_per_verify(), Some(2.5));
        assert_eq!(decoded.memory.cache_bytes, Some(2 << 30));
        assert_eq!(decoded.memory.model_weights_bytes, Some(20 << 30));
        assert_eq!(decoded.memory.session_bank_bytes, Some(3 << 30));
        assert_eq!(decoded.memory.generation_working_bytes, Some(7 << 30));
        assert_eq!(decoded.memory.phys_footprint_bytes, Some(40 << 30));
        assert_eq!(decoded.memory.host_overhang_bytes, Some(8 << 30));
        let pressure = &decoded.memory_pressure;
        assert_eq!(pressure.level, 2);
        assert_eq!(pressure.source, "allocator");
        assert!((pressure.allocator_fraction - 0.977).abs() < f64::EPSILON);
        assert_eq!(pressure.system_available_bytes, Some(3_000_000_000));
        assert!(pressure.guard_degraded);
        assert_eq!(pressure.guard_errors, 2);
        assert_eq!(pressure.degraded.len(), 1);
        assert_eq!(
            pressure
                .guard_last_error
                .as_ref()
                .map(|step| step.location.as_str()),
            Some("pressure_trim")
        );
        let trim = &pressure.events[0];
        assert_eq!(trim.action, "pressure_trim");
        assert_eq!(trim.level, Some(2));
        assert_eq!(trim.level_source.as_deref(), Some("allocator"));
        assert_eq!(trim.system_thrashing, Some(false));
        assert_eq!(trim.bank_entries_evicted, Some(2));
        assert_eq!(trim.bank_bytes_after, Some(1_000_000_000));
        assert_eq!(trim.deferred_s, Some(12.5));
        assert_eq!(trim.trim_error.as_deref(), Some("the bank refused"));
        assert_eq!(trim.guard_degraded, Some(true));
        let memory = trim.system_memory.as_ref().expect("system memory reading");
        assert_eq!(memory.available_bytes, 3_000_000_000);
        assert_eq!(memory.total_bytes, 137_438_953_472);
        assert_eq!(memory.memorystatus_level, 1);
        assert_eq!(
            memory.reclaimable_inactive_credit_bytes,
            Some(2_000_000_000)
        );
        assert_eq!(
            trim.detail,
            Some(SettingValue::Object(vec![(
                "future_field".into(),
                SettingValue::Bool(true)
            )]))
        );
        assert_eq!(pressure.events[1].action, "pressure_abort_armed");
        assert_eq!(
            pressure.events[1].detail,
            Some(SettingValue::Object(vec![(
                "streak".into(),
                SettingValue::Integer(3)
            )]))
        );
    }

    #[test]
    fn a_foreign_frame_is_rejected_before_deserializing() {
        let error = decode(b"HTTP/1.1 200 OK\r\n").expect_err("not telemetry");
        assert!(matches!(error, Error::BadMagic));
    }

    #[test]
    fn a_newer_schema_is_rejected_with_both_versions() {
        let mut frame = encode(&sample()).expect("encodes");
        let newer = SCHEMA_VERSION + 1;
        frame[MAGIC.len()..MAGIC.len() + 2].copy_from_slice(&newer.to_le_bytes());
        let error = decode(&frame).expect_err("newer schema");
        assert!(matches!(
            error,
            Error::Version {
                found,
                expected
            } if found == newer && expected == SCHEMA_VERSION
        ));
    }

    #[test]
    fn a_schema_two_frame_is_rejected_as_a_previous_version() {
        let mut frame = encode(&sample()).expect("encodes");
        frame[MAGIC.len()..MAGIC.len() + 2].copy_from_slice(&2_u16.to_le_bytes());
        let error = decode(&frame).expect_err("schema 2 is not readable");
        assert!(matches!(
            error,
            Error::Version {
                found: 2,
                expected
            } if expected == SCHEMA_VERSION
        ));
        let mut snapshot = sample();
        snapshot.schema_version = 2;
        let error = encode(&snapshot).expect_err("schema 2 cannot be written");
        assert!(matches!(
            error,
            Error::SnapshotVersion {
                found: 2,
                expected
            } if expected == SCHEMA_VERSION
        ));
    }

    #[test]
    fn a_mismatched_snapshot_version_cannot_be_encoded() {
        let mut snapshot = sample();
        snapshot.schema_version = 99;
        let error = encode(&snapshot).expect_err("bad snapshot version");
        assert!(matches!(
            error,
            Error::SnapshotVersion {
                found: 99,
                expected
            } if expected == SCHEMA_VERSION
        ));
    }

    #[test]
    fn settings_values_keep_their_types_and_render() {
        let value = SettingValue::Object(vec![
            ("enabled".into(), SettingValue::Bool(true)),
            (
                "depths".into(),
                SettingValue::Array(vec![SettingValue::Integer(1), SettingValue::Float(2.5)]),
            ),
        ]);
        let snapshot = TelemetrySnapshot {
            settings: vec![SettingTelemetry {
                key: "adaptive_policy".into(),
                value: value.clone(),
            }],
            ..sample()
        };
        let decoded = decode(&encode(&snapshot).expect("encodes")).expect("decodes");
        assert_eq!(decoded.settings[0].value, value);
        assert_eq!(value.to_string(), "{enabled: true, depths: [1, 2.5]}");
    }

    #[test]
    fn file_round_trip_is_atomic_and_private() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "mtplx-telemetry-test-{}-{unique}",
            std::process::id()
        ));
        let path = dir.join(DEFAULT_FILE_NAME);
        let snapshot = sample();
        write_file(&path, &snapshot).expect("writes");
        assert_eq!(read_file(&path).expect("reads"), snapshot);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = fs::metadata(&path).expect("metadata").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
        let leftovers: Vec<_> = fs::read_dir(&dir)
            .expect("directory")
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
        fs::remove_dir_all(&dir).expect("cleanup");
    }

    #[test]
    fn defaults_carry_the_current_schema() {
        assert_eq!(SCHEMA_VERSION, 3);
        assert_eq!(TelemetrySnapshot::default().schema_version, SCHEMA_VERSION);
        assert_eq!(EnginePhase::default(), EnginePhase::Loading);
        assert_eq!(EnginePhase::Busy.to_string(), "busy");
    }

    #[test]
    fn empty_pressure_and_attribution_fields_round_trip_as_defaults() {
        let snapshot = TelemetrySnapshot::default();
        let decoded = decode(&encode(&snapshot).expect("encodes")).expect("decodes");
        assert_eq!(decoded, snapshot);
        assert_eq!(decoded.memory.active_bytes, None);
        assert_eq!(decoded.memory.cache_bytes, None);
        assert_eq!(decoded.memory.model_weights_bytes, None);
        assert_eq!(decoded.memory_pressure.level, 0);
        assert_eq!(decoded.memory_pressure.source, "macos");
        assert!(decoded.memory_pressure.allocator_fraction.abs() < f64::EPSILON);
        assert_eq!(decoded.memory_pressure.system_available_bytes, None);
        assert!(!decoded.memory_pressure.guard_degraded);
        assert!(decoded.memory_pressure.degraded.is_empty());
        assert_eq!(decoded.memory_pressure.guard_errors, 0);
        assert_eq!(decoded.memory_pressure.guard_last_error, None);
        assert!(decoded.memory_pressure.events.is_empty());
    }
}
