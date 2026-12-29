//! The machine-aware memory plan: the pure projection of what fits.
//!
//! This is the production Qwen4 planner from Python `mtplx/memory_plan.py`:
//! it prices committed weights, full-window KV, QSA auxiliary state and the
//! block drafter against the engine envelope, then derives the context fit,
//! bank budgets and headroom. It is arithmetic only and never allocates.
//!
//! The port does not serve S-Mode or quantized KV, so those inputs stay at
//! their lossless values (`compute_mode = kv_mode = lossless`, `off`).

use std::path::Path;

use serde::Serialize;
use serde_json::Value;

use crate::memory::usable_engine_bytes;

/// One gibibyte.
const GIB: u64 = 1 << 30;
/// The session bank's floor (Python `BANK_FLOOR_BYTES`).
const BANK_FLOOR_BYTES: u64 = GIB;
/// The session bank's cap (Python `BANK_CAP_BYTES`).
const BANK_CAP_BYTES: u64 = 48 * GIB;
/// Decode/prefill working memory outside weights, KV and the bank.
/// Python's `RUNTIME_TRANSIENTS_BYTES`, the static spike reserve floor.
pub const RUNTIME_TRANSIENTS_BYTES: u64 = 3 * GIB;
/// Python's `TRANSIENT_RESERVE_CAP_BYTES`, the observed-spike reserve cap.
pub const TRANSIENT_RESERVE_CAP_BYTES: u64 = 16 * GIB;
/// Margin over the runtime reserve used by the tight-machine rule.
const TIGHT_MACHINE_MARGIN_BYTES: u64 = 256 << 20;
/// The heaviest pack the tight-machine rule was measured on.
const TIGHT_MACHINE_MAX_WEIGHTS_BYTES: u64 = 8_834_412_216;
/// The context alignment and floor, in tokens.
const CONTEXT_ALIGN_TOKENS: u64 = 4096;
/// Smallest context the machine can fit.
const CONTEXT_FLOOR_TOKENS: u64 = 4096;
/// The default dense-attention KV geometry when no config is understood.
const DEFAULT_DENSE_KV_BYTES_PER_TOKEN: u64 = 65_536;
/// A default block drafter's ring KV, matching Python's blend of weights and
/// per-layer ring buffers.
pub const BLOCK_DRAFTER_RING_KV_BYTES: u64 = 64 << 20;
/// Lazy indexer intermediates priced per live layer.
const QSA_TRANSIENT_LIVE_LAYERS: u64 = 4;
/// The QSA prefill transient's fixed bytes-per-element term.
const QSA_TRANSIENT_BYTES_PER_ELEM: f64 = 4.75;

/// The environment variable the CLI publishes `--memory-budget` through.
pub const MEMORY_BUDGET_ENV: &str = "MTPLX_MEMORY_BUDGET";
/// The environment variable the CLI publishes `--allow-swap` through.
pub const ALLOW_SWAP_ENV: &str = "MTPLX_ALLOW_SWAP";

/// Byte-size suffixes from Python's server `_parse_byte_limit`, longest
/// first so `kib` wins over `b` and `gb` wins over `b`. Every multiplier is
/// a binary power (`1024**n`); `b` is bytes.
const BYTE_LIMIT_SUFFIXES: [(&str, f64); 13] = [
    ("tib", 1_099_511_627_776.0),
    ("gib", 1_073_741_824.0),
    ("mib", 1_048_576.0),
    ("kib", 1024.0),
    ("tb", 1_099_511_627_776.0),
    ("gb", 1_073_741_824.0),
    ("mb", 1_048_576.0),
    ("kb", 1024.0),
    ("t", 1_099_511_627_776.0),
    ("g", 1_073_741_824.0),
    ("m", 1_048_576.0),
    ("k", 1024.0),
    ("b", 1.0),
];

/// Parse a byte size with Python's server `_parse_byte_limit`.
///
/// This is the parser behind `--memory-budget` / `MTPLX_MEMORY_BUDGET` and
/// the host-allowance override, not the planner's internal
/// `parse_memory_limit_bytes` ([`crate::memory::parse_size`], which reads
/// `MTPLX_MEMORY_LIMIT_BYTES`): this one strips underscores, accepts a bare
/// `b` suffix and a unitless float or exponent (`1e3`), and truncates toward
/// zero. Suffixes are tried longest first, so `kib` wins over `b`, and every
/// unit is a binary power (`1024**n`). An empty or blank string is
/// `Ok(None)`; text Python's `float` or `int` would refuse (including
/// non-finite values) is `Err`; a value outside `i128` is `Err` where
/// Python's arbitrary-precision integer would answer. Negative and zero
/// values are returned; [`parse_memory_budget`] rejects them.
///
/// # Errors
///
/// Fails for text that is not a byte size or does not fit `i128`.
pub fn parse_byte_limit(raw: &str) -> std::result::Result<Option<i128>, String> {
    let text = raw.trim().to_lowercase().replace('_', "");
    if text.is_empty() {
        return Ok(None);
    }
    let (number, multiplier) = BYTE_LIMIT_SUFFIXES
        .iter()
        .find_map(|(suffix, multiplier)| {
            text.strip_suffix(suffix)
                .map(|number| (number, *multiplier))
        })
        .unwrap_or((text.as_str(), 1.0));
    let number = number.trim();
    let parsed = number
        .parse::<f64>()
        .map_err(|_| format!("{raw:?} is not a byte size"))?;
    let scaled = parsed * multiplier;
    if !scaled.is_finite() {
        return Err(format!("{raw:?} is not a finite byte size"));
    }
    let truncated = scaled.trunc();
    // `i128::MAX as f64` rounds up to 2^127, so any finite double at or
    // above it is past the integer range; the cast saturates otherwise.
    if truncated < i128::MIN as f64 || truncated >= i128::MAX as f64 {
        return Err(format!("{raw:?} does not fit a byte count"));
    }
    Ok(Some(truncated as i128))
}

/// `--memory-budget` / `MTPLX_MEMORY_BUDGET` as Python's
/// `_memory_budget_bytes` reads it: a positive byte count from
/// `_parse_byte_limit`, else `None` (empty, zero, negative, unparseable, or
/// too large for `u64`).
#[must_use]
pub fn parse_memory_budget(raw: &str) -> Option<u64> {
    match parse_byte_limit(raw) {
        Ok(Some(bytes)) if bytes > 0 => u64::try_from(bytes).ok(),
        _ => None,
    }
}

/// The positive budget `MTPLX_MEMORY_BUDGET` names, if any.
#[must_use]
pub fn memory_budget_from_env() -> Option<u64> {
    std::env::var(MEMORY_BUDGET_ENV)
        .ok()
        .and_then(|raw| parse_memory_budget(&raw))
}

/// The budget to plan with: an explicit positive value wins, `None` falls
/// back to `MTPLX_MEMORY_BUDGET`, and `Some(0)` means no budget (as Python's
/// explicit `memory_budget_bytes=0` does).
fn resolve_memory_budget(explicit: Option<u64>, env_raw: Option<&str>) -> Option<u64> {
    match explicit {
        Some(bytes) => (bytes > 0).then_some(bytes),
        None => env_raw.and_then(parse_memory_budget),
    }
}

/// The planning-RAM budget from an explicit option, else
/// `MTPLX_MEMORY_BUDGET`. `None` means unset, so the engine startup plan and
/// the server's recomputed plan apply the same flag/environment precedence.
#[must_use]
pub fn effective_memory_budget_bytes(explicit: Option<u64>) -> Option<u64> {
    let env = if explicit.is_none() {
        std::env::var(MEMORY_BUDGET_ENV).ok()
    } else {
        None
    };
    resolve_memory_budget(explicit, env.as_deref())
}

/// Python's `_planning_ram_bytes`: the host RAM the engine plans for, clamped
/// by the memory budget. When RAM is unknown the budget is still usable.
#[must_use]
pub fn planning_ram_bytes(
    total_ram_bytes: Option<u64>,
    memory_budget_bytes: Option<u64>,
) -> Option<u64> {
    let total = total_ram_bytes.filter(|bytes| *bytes > 0);
    let budget = memory_budget_bytes.filter(|bytes| *bytes > 0);
    match (total, budget) {
        (Some(total), Some(budget)) => Some(total.min(budget)),
        (Some(total), None) => Some(total),
        (None, Some(budget)) => Some(budget),
        (None, None) => None,
    }
}

/// Python's `effective_planning_ram_bytes`: planning RAM with an explicit
/// budget, else `MTPLX_MEMORY_BUDGET` parsed with the server's
/// `_parse_byte_limit`.
#[must_use]
pub fn effective_planning_ram_bytes(
    total_ram_bytes: Option<u64>,
    memory_budget_bytes: Option<u64>,
) -> Option<u64> {
    let env = if memory_budget_bytes.is_none() {
        std::env::var(MEMORY_BUDGET_ENV).ok()
    } else {
        None
    };
    planning_ram_bytes(
        total_ram_bytes,
        resolve_memory_budget(memory_budget_bytes, env.as_deref()),
    )
}

/// Python's `_allow_swap_enabled`: `--allow-swap` publishes `MTPLX_ALLOW_SWAP=1`,
/// or an inherited value of `1`, `true`, `yes` or `on` (any case, trimmed)
/// turns it on. Every other value is off.
#[must_use]
pub fn allow_swap_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Whether `MTPLX_ALLOW_SWAP` turns `--allow-swap` on.
#[must_use]
pub fn allow_swap_from_env() -> bool {
    allow_swap_enabled(std::env::var(ALLOW_SWAP_ENV).ok().as_deref())
}

/// Qwen4 family defaults when a released checkpoint omits class fields.
#[derive(Clone, Copy, Default)]
struct FamilyDefaults {
    layers: Option<u64>,
    interval: Option<u64>,
    kv_heads: Option<u64>,
    head_dim: Option<u64>,
    hidden_size: Option<u64>,
    heads: Option<u64>,
    indexer_heads: Option<u64>,
    indexer_head_dim: Option<u64>,
    indexer_ratio: Option<u64>,
    has_mtp_default: bool,
}

/// The complete memory plan, in Python's `MemoryPlan.to_dict` shape.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct MemoryPlan {
    /// Whether the plan could be computed.
    pub available: bool,
    /// Why it could not be computed.
    pub unavailable_reason: Option<String>,
    /// Physical RAM.
    pub total_ram_bytes: u64,
    /// Simulated machine budget, when present.
    pub memory_budget_bytes: Option<u64>,
    /// The engine envelope after the machine's OS reserve.
    pub usable_bytes: u64,
    /// Root safetensors, excluding the streamed n-gram table.
    pub model_weights_bytes: u64,
    /// Bytes of the n-gram table streamed from SSD.
    pub ngram_table_streamed_bytes: u64,
    /// Dense-attention KV bytes per token.
    pub kv_bytes_per_token: u64,
    /// KV storage mode (`off` on this port).
    pub kv_quantization: String,
    /// Compute mode (`lossless` on this port).
    pub compute_mode: String,
    /// KV storage mode (`lossless` on this port).
    pub kv_mode: String,
    /// Concurrent lanes priced.
    pub lanes: u64,
    /// KV bytes per token after the compute mode's factor.
    pub kv_bytes_per_token_effective: u64,
    /// QSA state and MTP-head KV beyond dense KV.
    pub aux_bytes_per_token: u64,
    /// Fixed cache outside the per-token streams.
    pub fixed_cache_bytes: u64,
    /// QSA prefill transient per token.
    pub prefill_transient_bytes_per_token: u64,
    /// One active forward's KV copy per token; omitted at zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub attention_kv_copy_bytes_per_token: u64,
    /// MTP history KV per token.
    pub mtp_history_bytes_per_token: u64,
    /// Coarse draft vocabulary; omitted at zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub coarse_draft_vocab_bytes: u64,
    /// Loaded block-drafter weights plus ring; omitted when absent.
    #[serde(skip_serializing_if = "is_zero")]
    pub block_drafter_bytes: u64,
    /// GDN undo snapshot; omitted at zero.
    #[serde(skip_serializing_if = "is_zero")]
    pub gdn_undo_snapshot_bytes: u64,
    /// Physical RAM outside the engine envelope.
    pub os_headroom_bytes: u64,
    /// Whether at least the context floor fits.
    pub model_fits: bool,
    /// Largest window the machine can commit to.
    pub context_window_fit: u64,
    /// Window the server should serve.
    pub context_window_resolved: u64,
    /// Whether the machine, not the model, bound the window.
    pub context_machine_bound: bool,
    /// Whether an explicit request exceeds the machine fit.
    pub context_overcommitted: bool,
    /// Tokens reserved for a full-window conversation.
    pub kv_reserve_tokens: u64,
    /// Bytes reserved for a full-window conversation.
    pub kv_reserve_bytes: u64,
    /// Configured bank budget when live KV is idle.
    pub bank_idle_max_bytes: u64,
    /// Bank budget the plan says is safe under load.
    pub bank_steady_bytes: u64,
    /// Runtime transient reserve this plan used.
    pub runtime_transients_bytes: u64,
    /// Bank floor this plan used.
    pub bank_floor_bytes: u64,
    /// Whether the tight-machine rule was used.
    pub tight_machine: bool,
    /// Memory left after all commitments.
    pub headroom_bytes: u64,
    /// Where the engine envelope came from; Python omits this from to_dict.
    #[serde(skip)]
    pub usable_source: String,
    /// Explanatory notes for the operator.
    pub notes: Vec<String>,
}

impl Default for MemoryPlan {
    fn default() -> Self {
        Self {
            available: false,
            unavailable_reason: None,
            total_ram_bytes: 0,
            memory_budget_bytes: None,
            usable_bytes: 0,
            model_weights_bytes: 0,
            ngram_table_streamed_bytes: 0,
            kv_bytes_per_token: DEFAULT_DENSE_KV_BYTES_PER_TOKEN,
            kv_quantization: "off".to_owned(),
            compute_mode: "lossless".to_owned(),
            kv_mode: "lossless".to_owned(),
            lanes: 1,
            kv_bytes_per_token_effective: DEFAULT_DENSE_KV_BYTES_PER_TOKEN,
            aux_bytes_per_token: 0,
            fixed_cache_bytes: 0,
            prefill_transient_bytes_per_token: 0,
            attention_kv_copy_bytes_per_token: 0,
            mtp_history_bytes_per_token: 0,
            coarse_draft_vocab_bytes: 0,
            block_drafter_bytes: 0,
            gdn_undo_snapshot_bytes: 0,
            os_headroom_bytes: 0,
            model_fits: true,
            context_window_fit: 0,
            context_window_resolved: 0,
            context_machine_bound: false,
            context_overcommitted: false,
            kv_reserve_tokens: 0,
            kv_reserve_bytes: 0,
            bank_idle_max_bytes: BANK_FLOOR_BYTES,
            bank_steady_bytes: BANK_FLOOR_BYTES,
            runtime_transients_bytes: RUNTIME_TRANSIENTS_BYTES,
            bank_floor_bytes: BANK_FLOOR_BYTES,
            tight_machine: false,
            headroom_bytes: 0,
            usable_source: "formula".to_owned(),
            notes: Vec::new(),
        }
    }
}

impl MemoryPlan {
    /// An unavailable plan with Python's default field values and `reason`.
    #[must_use]
    pub fn unavailable(reason: &str) -> Self {
        Self {
            available: false,
            unavailable_reason: Some(reason.to_owned()),
            ..Self::default()
        }
    }

    /// Python's `per_session_play_ceiling_bytes`: the largest snapshot one
    /// conversation can restore beside its banked copy, or `None` without a
    /// usable plan.
    #[must_use]
    pub fn per_session_play_ceiling_bytes(&self) -> Option<u64> {
        if !self.available || self.usable_bytes == 0 || self.model_weights_bytes == 0 {
            return None;
        }
        let play = self
            .usable_bytes
            .saturating_sub(self.model_weights_bytes)
            .saturating_sub(self.runtime_transients_bytes);
        Some((play / 2).max(GIB))
    }
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Inputs to [`plan`]. The optional fields preserve Python's distinctions
/// between a detector failing and a measured zero.
#[derive(Clone, Debug)]
pub struct PlanInputs {
    /// Physical RAM, detected by the caller.
    pub total_ram_bytes: Option<u64>,
    /// Root weights, excluding a streamed n-gram table.
    pub model_weights_bytes: Option<u64>,
    /// Dense-attention KV bytes per token.
    pub kv_bytes_per_token: u64,
    /// Model context ceiling.
    pub model_max_context: Option<u64>,
    /// Operator-requested context window.
    pub requested_context: Option<u64>,
    /// Simulated total-RAM budget.
    pub memory_budget_bytes: Option<u64>,
    /// Metal allocator limit the server actually configured.
    pub usable_bytes_override: Option<u64>,
    /// Whether the operator set that limit explicitly.
    pub usable_bytes_explicit: bool,
    /// Streamed n-gram table bytes.
    pub ngram_table_streamed_bytes: u64,
    /// QSA state and MTP-head KV beyond dense KV.
    pub aux_bytes_per_token: u64,
    /// QSA prefill transient per token.
    pub prefill_transient_bytes_per_token: u64,
    /// MTP history KV per token.
    pub mtp_history_bytes_per_token: u64,
    /// Loaded block drafter's weights plus ring.
    pub block_drafter_bytes: u64,
    /// Concurrent lanes priced.
    pub lanes: u64,
    /// Fixed cache outside the per-token streams.
    pub fixed_cache_bytes: u64,
    /// One active forward's KV copy per token.
    pub attention_kv_copy_bytes_per_token: u64,
    /// Coarse draft vocabulary.
    pub coarse_draft_vocab_bytes: u64,
    /// GDN undo snapshots.
    pub gdn_undo_snapshot_bytes: u64,
    /// A family's wired floor above the 75% rule.
    pub resident_floor_bytes: Option<u64>,
    /// Whether a pack's own measured peaks were supplied.
    pub tight_machine_measured: bool,
    /// Runtime transient reserve.
    pub runtime_transients_bytes: Option<u64>,
    /// Extra reserve for the next turn of a full-window conversation.
    pub turn_reserve_bytes: u64,
    /// System wired limit, when known.
    pub wired_limit_bytes: Option<u64>,
    /// Whether MTP history is charged in the context fit.
    pub include_mtp_history_in_fit: bool,
}

impl Default for PlanInputs {
    fn default() -> Self {
        Self {
            total_ram_bytes: None,
            model_weights_bytes: None,
            kv_bytes_per_token: DEFAULT_DENSE_KV_BYTES_PER_TOKEN,
            model_max_context: None,
            requested_context: None,
            memory_budget_bytes: None,
            usable_bytes_override: None,
            usable_bytes_explicit: false,
            ngram_table_streamed_bytes: 0,
            aux_bytes_per_token: 0,
            prefill_transient_bytes_per_token: 0,
            mtp_history_bytes_per_token: 0,
            block_drafter_bytes: 0,
            lanes: 1,
            fixed_cache_bytes: 0,
            attention_kv_copy_bytes_per_token: 0,
            coarse_draft_vocab_bytes: 0,
            gdn_undo_snapshot_bytes: 0,
            resident_floor_bytes: None,
            tight_machine_measured: false,
            runtime_transients_bytes: None,
            turn_reserve_bytes: 0,
            wired_limit_bytes: None,
            include_mtp_history_in_fit: false,
        }
    }
}

/// Inputs for [`plan_pack`]'s machine and serving window.
#[derive(Clone, Debug, Default)]
pub struct PackPlanOptions {
    /// Physical RAM.
    pub total_ram_bytes: Option<u64>,
    /// Simulated total-RAM budget (`--memory-budget` / `MTPLX_MEMORY_BUDGET`).
    /// `None` reads the environment; `Some(0)` means no budget.
    pub memory_budget_bytes: Option<u64>,
    /// Metal allocator limit.
    pub usable_bytes_override: Option<u64>,
    /// Whether the operator set the allocator limit.
    pub usable_bytes_explicit: bool,
    /// Window the server is about to serve, when one is requested.
    pub requested_context: Option<u64>,
    /// Loaded block drafter's weight bytes, before its ring KV.
    pub block_drafter_weight_bytes: Option<u64>,
    /// Whether this machine's sparse QSA prefill lane is enabled.
    pub sparse_prefill: bool,
    /// System wired limit, when known.
    pub wired_limit_bytes: Option<u64>,
}

/// Solve Python's memory geometry for `inputs`.
///
/// This is the lossless port: S-Mode and quantized KV are not represented.
/// All sizes are bytes and all context counts tokens.
#[must_use]
pub fn plan(inputs: &PlanInputs) -> MemoryPlan {
    let Some(total_ram) = inputs.total_ram_bytes.filter(|bytes| *bytes > 0) else {
        return MemoryPlan::unavailable("total_ram_unknown");
    };
    let Some(weights) = inputs.model_weights_bytes.filter(|bytes| *bytes > 0) else {
        return MemoryPlan::unavailable("model_weights_unknown");
    };
    let mut inputs = inputs.clone();
    inputs.total_ram_bytes = Some(total_ram);
    inputs.model_weights_bytes = Some(weights);
    plan_available(&inputs, total_ram, weights)
}

/// Python's `transient_reserve_bytes`: the headroom the dynamic ceiling
/// holds back for the next allocation spike.
#[must_use]
pub fn transient_reserve_bytes(peak_bytes: u64, active_bytes: u64, play_bytes: Option<u64>) -> u64 {
    let spike = peak_bytes.saturating_sub(active_bytes);
    let mut cap = TRANSIENT_RESERVE_CAP_BYTES;
    if let Some(play) = play_bytes.filter(|bytes| *bytes > 0) {
        cap = cap.min(RUNTIME_TRANSIENTS_BYTES.max(play / 2));
    }
    RUNTIME_TRANSIENTS_BYTES.max(cap.min(spike))
}

/// Python's `bank_dynamic_ceiling`: the bank budget right now, given what
/// live requests hold. An unavailable plan keeps the bank's full cap.
#[must_use]
pub fn bank_dynamic_ceiling(
    plan: &MemoryPlan,
    working_set_bytes: u64,
    transient_bytes: Option<u64>,
) -> u64 {
    if !plan.available {
        return BANK_CAP_BYTES;
    }
    let reserve = transient_bytes.map_or(plan.runtime_transients_bytes, |transient| {
        plan.runtime_transients_bytes.max(transient)
    });
    let ceiling = plan
        .usable_bytes
        .saturating_sub(plan.model_weights_bytes)
        .saturating_sub(plan.block_drafter_bytes)
        .saturating_sub(reserve)
        .saturating_sub(working_set_bytes);
    ceiling
        .min(plan.bank_idle_max_bytes)
        .max(plan.bank_floor_bytes)
}

/// Build the planner's inputs from a pack and machine facts, then solve them.
///
/// The pack contributes its root weights, streamed n-gram table and
/// config-derived KV/QSA/MTP terms. A block drafter's actual loaded weight
/// bytes must come from the engine; this function adds its ring KV.
#[must_use]
pub fn plan_pack(pack: &Path, options: &PackPlanOptions) -> MemoryPlan {
    let Some(config) = std::fs::read_to_string(pack.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    else {
        return MemoryPlan::unavailable("model_config_unknown");
    };
    let text = text_config(&config);
    let kv = dense_kv_bytes_per_token(&config).unwrap_or(DEFAULT_DENSE_KV_BYTES_PER_TOKEN);
    let aux = qsa_aux_bytes_per_token(&config);
    let prefill = if options.sparse_prefill {
        0
    } else {
        qsa_prefill_transient_bytes_per_token(&config)
    };
    let history = mtp_history_bytes_per_token(&config);
    let block_drafter_bytes = options
        .block_drafter_weight_bytes
        .map_or(0, |bytes| bytes.saturating_add(BLOCK_DRAFTER_RING_KV_BYTES));
    let memory_budget_bytes = effective_memory_budget_bytes(options.memory_budget_bytes);
    let plan_inputs = PlanInputs {
        total_ram_bytes: options.total_ram_bytes,
        model_weights_bytes: Some(model_weights_bytes(pack)).filter(|bytes| *bytes > 0),
        kv_bytes_per_token: kv,
        model_max_context: usize_value(text, "max_position_embeddings"),
        requested_context: options.requested_context,
        memory_budget_bytes,
        usable_bytes_override: options.usable_bytes_override,
        usable_bytes_explicit: options.usable_bytes_explicit,
        ngram_table_streamed_bytes: ngram_table_bytes(pack),
        aux_bytes_per_token: aux,
        prefill_transient_bytes_per_token: prefill,
        mtp_history_bytes_per_token: history,
        block_drafter_bytes,
        wired_limit_bytes: options.wired_limit_bytes,
        ..PlanInputs::default()
    };
    plan(&plan_inputs)
}

/// Python's `_machine_fit_for_default_window`: the fit that shapes the
/// default serving window. `None` (no clamp) when the fit plan is
/// unavailable or reports no fit, mirroring Python's `machine_fit = 0`.
#[must_use]
pub fn machine_fit_for_default_window(fit_plan: &MemoryPlan) -> Option<u64> {
    if !fit_plan.available {
        return None;
    }
    (fit_plan.context_window_fit > 0).then_some(fit_plan.context_window_fit)
}

/// The `requested_context` input for the final plan. Python passes the
/// served window only when the operator explicitly requested one or
/// `--allow-swap` is on; otherwise the final plan resolves the default from
/// the fit. `context_explicit` is the engine's record of whether
/// `MTPLX_CONTEXT_LIMIT` set the window.
#[must_use]
pub fn final_requested_context(
    context_window: u64,
    context_explicit: bool,
    allow_swap: bool,
) -> Option<u64> {
    (context_explicit || allow_swap).then_some(context_window)
}

/// Whether the current machine serves the block-sparse Qwen4 prefill lane, in
/// which case the plan prices no context-linear indexer transient.
#[must_use]
pub fn sparse_prefill_enabled() -> bool {
    mtplx_qwen4::qsa_lanes::sparse_prefill_enabled()
}

fn plan_available(inputs: &PlanInputs, total_ram: u64, weights: u64) -> MemoryPlan {
    let kv_per_token = inputs.kv_bytes_per_token.max(1);
    let kv_effective = kv_per_token;
    let lanes = inputs.lanes.max(1);
    let shared_resident = weights
        .saturating_add(inputs.coarse_draft_vocab_bytes)
        .saturating_add(inputs.block_drafter_bytes);
    let per_slot_fixed_total = lanes.saturating_mul(
        inputs
            .fixed_cache_bytes
            .saturating_add(inputs.gdn_undo_snapshot_bytes),
    );
    let budget = inputs.memory_budget_bytes.filter(|bytes| *bytes > 0);
    let planning_ram = planning_ram_bytes(Some(total_ram), budget).unwrap_or(total_ram);
    let effective_wired =
        if inputs.wired_limit_bytes.is_none() && budget.is_some() && planning_ram < total_ram {
            Some(0)
        } else {
            inputs.wired_limit_bytes
        };
    let mut usable_source = "formula";
    let usable = if let Some(limit) = inputs.usable_bytes_override.filter(|limit| *limit > 0) {
        let envelope =
            engine_envelope_bytes(planning_ram, inputs.resident_floor_bytes, effective_wired);
        let usable = if inputs.usable_bytes_explicit && planning_ram >= total_ram {
            limit.min(total_ram)
        } else {
            limit.min(envelope)
        };
        if usable == limit && (inputs.usable_bytes_explicit || limit < envelope) {
            usable_source = "metal_limit";
        }
        usable
    } else {
        engine_envelope_bytes(planning_ram, inputs.resident_floor_bytes, effective_wired)
    };
    let os_headroom = planning_ram.saturating_sub(usable);
    if usable_source == "formula" {
        let base_usable = usable_engine_bytes(planning_ram, effective_wired);
        if usable > base_usable {
            usable_source = "resident_floor";
        } else if usable > ram_share_bytes(planning_ram) {
            usable_source = "wired_limit";
        }
    }
    let runtime_transients = inputs
        .runtime_transients_bytes
        .unwrap_or(RUNTIME_TRANSIENTS_BYTES);
    let aux_pt = inputs.aux_bytes_per_token;
    let mtp_hist_pt = inputs.mtp_history_bytes_per_token;
    let mtp_fit_pt = if inputs.include_mtp_history_in_fit {
        mtp_hist_pt
    } else {
        0
    };
    let transient_pt = inputs.prefill_transient_bytes_per_token;
    let kv_copy_pt = inputs.attention_kv_copy_bytes_per_token;
    let per_slot_committed_pt = kv_effective
        .saturating_add(aux_pt)
        .saturating_add(mtp_fit_pt);
    let per_token = lanes
        .saturating_mul(per_slot_committed_pt)
        .saturating_add(transient_pt)
        .saturating_add(kv_copy_pt);
    let mut notes = Vec::new();
    let kv_budget = usable
        .saturating_sub(shared_resident)
        .saturating_sub(per_slot_fixed_total)
        .saturating_sub(runtime_transients)
        .saturating_sub(BANK_FLOOR_BYTES);
    let mut fit_raw = align_down(kv_budget / per_token.max(1));
    let turn_reserve = inputs.turn_reserve_bytes;
    let mut turn_bound = false;
    if turn_reserve > 0 {
        let turn_fit = align_down(
            usable
                .saturating_sub(shared_resident)
                .saturating_sub(per_slot_fixed_total)
                .saturating_sub(runtime_transients)
                .saturating_sub(turn_reserve)
                / per_token.max(1),
        );
        if turn_fit < fit_raw {
            fit_raw = turn_fit;
            turn_bound = true;
        }
    }
    let mut model_fits = fit_raw >= CONTEXT_FLOOR_TOKENS;
    let model_cap = inputs.model_max_context.filter(|context| *context > 0);
    let mut transients = runtime_transients;
    let mut bank_floor = BANK_FLOOR_BYTES;
    let mut tight_machine = false;
    if lanes == 1 && (inputs.tight_machine_measured || weights <= TIGHT_MACHINE_MAX_WEIGHTS_BYTES) {
        let tight_transients = runtime_transients.saturating_add(TIGHT_MACHINE_MARGIN_BYTES);
        let tight_per_token = kv_effective
            .saturating_add(aux_pt)
            .saturating_add(mtp_fit_pt)
            .saturating_add(transient_pt)
            .saturating_add(kv_copy_pt);
        let tight_budget = usable
            .saturating_sub(shared_resident)
            .saturating_sub(per_slot_fixed_total)
            .saturating_sub(tight_transients);
        let tight_ceiling = align_down(
            (CONTEXT_FLOOR_TOKENS
                .saturating_mul(per_token)
                .saturating_sub(1)
                .saturating_add(BANK_FLOOR_BYTES)
                .saturating_sub(TIGHT_MACHINE_MARGIN_BYTES))
                / tight_per_token.max(1),
        );
        let tight_own = align_down(tight_budget / tight_per_token.max(1));
        let tight_fit = tight_own.min(tight_ceiling);
        if tight_fit >= CONTEXT_FLOOR_TOKENS
            && tight_fit > fit_raw
            && model_cap.is_none_or(|cap| fit_raw < cap)
        {
            model_fits = true;
            tight_machine = true;
            fit_raw = tight_fit;
            turn_bound = false;
            transients = tight_transients;
            bank_floor = 0;
            notes.push(format!(
                "tight machine: no session-bank floor; weights {:.1} GiB + runtime {:.2} GiB leave {:.2} GiB for KV under the {:.1} GiB engine budget",
                weights as f64 / GIB as f64,
                tight_transients as f64 / GIB as f64,
                tight_budget as f64 / GIB as f64,
                usable as f64 / GIB as f64
            ));
        }
    }
    if turn_bound && model_fits && model_cap.is_none_or(|cap| fit_raw < cap) {
        notes.push(format!(
            "context window {fit_raw} reserves room for the next turn of a full-window conversation ({:.2} GiB)",
            turn_reserve as f64 / GIB as f64
        ));
    }
    if !model_fits {
        notes.push(format!(
            "model does not fit: weights plus minimum runtime need {:.1} GiB but the engine budget is {:.1} GiB",
            (shared_resident
                .saturating_add(per_slot_fixed_total)
                .saturating_add(runtime_transients)
                .saturating_add(BANK_FLOOR_BYTES)
                .saturating_add(per_token.saturating_mul(CONTEXT_FLOOR_TOKENS)))
                as f64
                / GIB as f64,
            usable as f64 / GIB as f64
        ));
        fit_raw = CONTEXT_FLOOR_TOKENS;
    }
    let context_fit = model_cap.map_or(fit_raw, |cap| fit_raw.min(cap));
    let machine_bound = model_cap.is_some_and(|cap| fit_raw < cap);
    let (resolved, overcommitted) =
        if let Some(requested) = inputs.requested_context.filter(|context| *context > 0) {
            (requested, requested > fit_raw)
        } else {
            (context_fit, false)
        };
    if machine_bound && !overcommitted {
        notes.push(format!(
            "context window {resolved} is machine-bound (model supports {}); larger windows would swap on {:.0} GiB",
            model_cap.unwrap_or(0),
            planning_ram as f64 / GIB as f64
        ));
    }
    if overcommitted {
        notes.push(format!(
            "requested context {resolved} exceeds the machine fit {fit_raw}: full-window KV needs {:.1} GiB",
            resolved.saturating_mul(kv_effective) as f64 / GIB as f64
        ));
    }
    let reserve_tokens = resolved;
    let kv_reserve = per_slot_fixed_total.saturating_add(
        lanes.saturating_mul(reserve_tokens).saturating_mul(
            kv_effective
                .saturating_add(aux_pt)
                .saturating_add(mtp_fit_pt),
        ),
    );
    let bank_idle = usable
        .saturating_sub(shared_resident)
        .saturating_sub(transients)
        .clamp(bank_floor, BANK_CAP_BYTES);
    let bank_steady = usable
        .saturating_sub(shared_resident)
        .saturating_sub(transients)
        .saturating_sub(kv_reserve)
        .clamp(bank_floor, BANK_CAP_BYTES);
    let headroom = usable
        .saturating_sub(shared_resident)
        .saturating_sub(transients)
        .saturating_sub(kv_reserve)
        .saturating_sub(bank_steady);
    MemoryPlan {
        available: true,
        unavailable_reason: None,
        total_ram_bytes: total_ram,
        memory_budget_bytes: budget,
        usable_bytes: usable,
        model_weights_bytes: weights,
        ngram_table_streamed_bytes: inputs.ngram_table_streamed_bytes,
        kv_bytes_per_token: kv_per_token,
        kv_quantization: "off".to_owned(),
        compute_mode: "lossless".to_owned(),
        kv_mode: "lossless".to_owned(),
        lanes,
        kv_bytes_per_token_effective: kv_effective,
        aux_bytes_per_token: aux_pt,
        fixed_cache_bytes: inputs.fixed_cache_bytes,
        prefill_transient_bytes_per_token: transient_pt,
        attention_kv_copy_bytes_per_token: kv_copy_pt,
        mtp_history_bytes_per_token: mtp_hist_pt,
        coarse_draft_vocab_bytes: inputs.coarse_draft_vocab_bytes,
        block_drafter_bytes: inputs.block_drafter_bytes,
        gdn_undo_snapshot_bytes: inputs.gdn_undo_snapshot_bytes,
        os_headroom_bytes: os_headroom,
        model_fits,
        context_window_fit: context_fit,
        context_window_resolved: resolved,
        context_machine_bound: machine_bound,
        context_overcommitted: overcommitted,
        kv_reserve_tokens: reserve_tokens,
        kv_reserve_bytes: kv_reserve,
        bank_idle_max_bytes: bank_idle,
        bank_steady_bytes: bank_steady,
        runtime_transients_bytes: transients,
        bank_floor_bytes: bank_floor,
        tight_machine,
        headroom_bytes: headroom,
        usable_source: usable_source.to_owned(),
        notes,
    }
}

fn align_down(tokens: u64) -> u64 {
    (tokens / CONTEXT_ALIGN_TOKENS) * CONTEXT_ALIGN_TOKENS
}

fn ram_share_bytes(total_ram: u64) -> u64 {
    total_ram
        .min((8 * GIB).max(total_ram / 4 * 3))
        .min(192 * GIB)
}

fn system_reserve_bytes(total_ram: u64) -> u64 {
    (16 * GIB).min((8 * GIB).max(total_ram / 8))
}

fn engine_envelope_bytes(
    total_ram: u64,
    resident_floor_bytes: Option<u64>,
    wired_limit_bytes: Option<u64>,
) -> u64 {
    let base = usable_engine_bytes(total_ram, wired_limit_bytes);
    let floor = resident_floor_bytes.unwrap_or(0);
    if floor <= base {
        return base;
    }
    let share = ram_share_bytes(total_ram);
    if floor <= share {
        return share;
    }
    total_ram.min(floor.max(total_ram.saturating_sub(system_reserve_bytes(total_ram))))
}

/// The root `.safetensors` bytes minus the streamed n-gram table, as Python
/// `engine_session.model_weights_bytes` prices them.
#[must_use]
pub fn model_weights_bytes(pack: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(pack) else {
        return 0;
    };
    entries
        .filter_map(std::result::Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.ends_with(".safetensors") || is_ngram_table_filename(&name) {
                return None;
            }
            entry.metadata().ok().map(|meta| meta.len())
        })
        .sum()
}

/// Size of the n-gram sidecar files next to the weights, streamed from SSD.
#[must_use]
pub fn ngram_table_bytes(pack: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(pack) else {
        return 0;
    };
    entries
        .filter_map(std::result::Result::ok)
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
        .filter_map(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !is_ngram_table_filename(&name) {
                return None;
            }
            entry.metadata().ok().map(|meta| meta.len())
        })
        .sum()
}

fn is_ngram_table_filename(name: &str) -> bool {
    name == "ngram-table.safetensors"
        || (name.ends_with(".safetensors")
            && (name.starts_with("ngram-table-shard-") || name.starts_with("ngram-table-layer-")))
}

fn text_config(config: &Value) -> &Value {
    config.get("text_config").unwrap_or(config)
}

fn default_for(model_type: &str) -> FamilyDefaults {
    match model_type {
        "qwen4_exp" | "qwen4_exp_text" => FamilyDefaults {
            layers: Some(48),
            interval: Some(4),
            kv_heads: Some(2),
            head_dim: Some(256),
            hidden_size: Some(2560),
            heads: Some(24),
            indexer_heads: Some(4),
            indexer_head_dim: Some(128),
            indexer_ratio: Some(4),
            has_mtp_default: true,
        },
        "qwen4" | "qwen4_text" => FamilyDefaults {
            layers: Some(40),
            interval: Some(4),
            kv_heads: Some(2),
            head_dim: Some(256),
            hidden_size: Some(2048),
            heads: Some(16),
            indexer_heads: Some(4),
            indexer_head_dim: Some(256),
            indexer_ratio: Some(4),
            has_mtp_default: false,
        },
        "qwen4_moe" | "qwen4_moe_text" => FamilyDefaults {
            layers: Some(40),
            interval: Some(4),
            kv_heads: Some(2),
            head_dim: Some(256),
            hidden_size: Some(2048),
            heads: Some(16),
            indexer_heads: Some(4),
            indexer_head_dim: Some(256),
            indexer_ratio: Some(4),
            has_mtp_default: false,
        },
        _ => FamilyDefaults::default(),
    }
}

fn model_type(config: &Value) -> String {
    let text = text_config(config);
    text.get("model_type")
        .or_else(|| config.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn value_u64(value: &Value) -> Option<u64> {
    value
        .as_u64()
        .or_else(|| value.as_f64().filter(|n| *n >= 0.0).map(|n| n as u64))
}

fn usize_value(value: &Value, key: &str) -> Option<u64> {
    value.get(key).and_then(value_u64)
}

fn first_value(value: &Value, key: &str, fallback: Option<u64>) -> Option<u64> {
    usize_value(value, key).or(fallback)
}

/// Dense-attention KV bytes per token from a config, Python's
/// `dense_kv_bytes_per_token_from_config`.
#[must_use]
pub fn dense_kv_bytes_per_token(config: &Value) -> Option<u64> {
    let text = text_config(config);
    let defaults = default_for(&model_type(config));
    let layer_types = text.get("layer_types").and_then(Value::as_array);
    let n_full = if let Some(types) = layer_types.filter(|types| !types.is_empty()) {
        Some(
            types
                .iter()
                .filter(|layer| layer.as_str() != Some("linear_attention"))
                .count() as u64,
        )
    } else {
        let layers = first_value(text, "num_hidden_layers", defaults.layers);
        let interval = first_value(text, "full_attention_interval", defaults.interval);
        match (layers, interval) {
            (Some(layers), Some(interval)) if interval > 0 => Some(layers / interval),
            (Some(layers), None) => Some(layers),
            _ => None,
        }
    }?;
    if n_full == 0 {
        return None;
    }
    let kv_heads = first_value(text, "num_key_value_heads", defaults.kv_heads)?;
    if kv_heads == 0 {
        return None;
    }
    let head_dim = usize_value(text, "head_dim")
        .or(defaults.head_dim)
        .or_else(|| {
            let hidden = first_value(text, "hidden_size", defaults.hidden_size)?;
            let heads = first_value(text, "num_attention_heads", defaults.heads)?;
            (heads > 0).then(|| hidden / heads)
        })?;
    if head_dim == 0 {
        return None;
    }
    Some(n_full * 2 * kv_heads * head_dim * 2)
}

/// QSA geometry: `(n_qsa, indexer_dim, ratio, kv_heads, head_dim)`.
fn qsa_geometry(config: &Value) -> Option<(u64, u64, u64, u64, u64)> {
    let text = text_config(config);
    let defaults = default_for(&model_type(config));
    let heads = first_value(text, "indexer_n_heads", defaults.indexer_heads)?;
    if heads == 0 {
        return None;
    }
    let n_qsa = if let Some(types) = text
        .get("layer_types")
        .and_then(Value::as_array)
        .filter(|types| !types.is_empty())
    {
        types
            .iter()
            .filter(|layer| layer.as_str() != Some("linear_attention"))
            .count() as u64
    } else {
        let layers = first_value(text, "num_hidden_layers", defaults.layers)?;
        let interval = first_value(text, "full_attention_interval", defaults.interval)?;
        if interval == 0 {
            return None;
        }
        layers / interval
    };
    let indexer_dim = first_value(text, "indexer_head_dim", defaults.indexer_head_dim)?;
    let ratio = first_value(text, "indexer_compress_ratio", defaults.indexer_ratio)
        .unwrap_or(4)
        .max(1);
    let kv_heads = first_value(text, "num_key_value_heads", defaults.kv_heads)?;
    let head_dim = first_value(text, "head_dim", defaults.head_dim)?;
    (n_qsa > 0 && kv_heads > 0 && head_dim > 0 && ratio > 0).then_some((
        n_qsa,
        indexer_dim,
        ratio,
        kv_heads,
        head_dim,
    ))
}

/// The number of QSA MTP head layers active, Python's
/// `_qsa_mtp_head_layers(config, has_mtp=None)`.
fn qsa_mtp_head_layers(config: &Value) -> u64 {
    let text = text_config(config);
    let defaults = default_for(&model_type(config));
    if let Some(mtp) = text.get("mtp").or_else(|| config.get("mtp")) {
        if mtp.as_bool() == Some(false) {
            return 0;
        }
        if let Some(mtp) = mtp.as_object() {
            return mtp
                .get("num_hidden_layers")
                .and_then(value_u64)
                .filter(|layers| *layers > 0)
                .unwrap_or(1);
        }
    }
    if let Some(layers) = usize_value(text, "mtp_num_hidden_layers")
        .or_else(|| usize_value(config, "mtp_num_hidden_layers"))
    {
        return layers;
    }
    u64::from(defaults.has_mtp_default)
}

/// QSA working-set bytes per token, Python's
/// `qsa_aux_bytes_per_token_from_config` in lossless mode.
#[must_use]
pub fn qsa_aux_bytes_per_token(config: &Value) -> u64 {
    let Some((n_qsa, indexer_dim, ratio, kv_heads, head_dim)) = qsa_geometry(config) else {
        return 0;
    };
    let per_layer = indexer_dim
        .saturating_mul(2)
        .saturating_add(indexer_dim.saturating_mul(2) / ratio)
        .saturating_add(indexer_dim.saturating_mul(4) / ratio);
    let mtp_layers = qsa_mtp_head_layers(config);
    let mtp_head_kv = if mtp_layers > 0 {
        2 * kv_heads * head_dim * 2
    } else {
        0
    };
    n_qsa
        .saturating_add(mtp_layers)
        .saturating_mul(per_layer)
        .saturating_add(mtp_layers.saturating_mul(mtp_head_kv))
}

/// QSA dense-prefill transient bytes per token, Python's
/// `qsa_prefill_transient_bytes_per_token_from_config` at its default chunk.
#[must_use]
pub fn qsa_prefill_transient_bytes_per_token(config: &Value) -> u64 {
    let Some((_n_qsa, _indexer_dim, ratio, _kv_heads, _head_dim)) = qsa_geometry(config) else {
        return 0;
    };
    let text = text_config(config);
    let defaults = default_for(&model_type(config));
    let heads = first_value(text, "indexer_n_heads", defaults.indexer_heads).unwrap_or(4);
    let bytes_per_elem = 8.0 * (heads as f64 / ratio.max(1) as f64) + QSA_TRANSIENT_BYTES_PER_ELEM;
    (bytes_per_elem * 2048.0 * QSA_TRANSIENT_LIVE_LAYERS as f64) as u64
}

/// The MTP history KV per token for non-QSA families. QSA families' aux
/// term already covers the head.
#[must_use]
pub fn mtp_history_bytes_per_token(config: &Value) -> u64 {
    if qsa_geometry(config).is_some() {
        return 0;
    }
    let text = text_config(config);
    let layers = usize_value(text, "mtp_num_hidden_layers")
        .or_else(|| usize_value(config, "mtp_num_hidden_layers"))
        .unwrap_or(0);
    let kv_heads = usize_value(text, "num_key_value_heads").unwrap_or(0);
    let head_dim = usize_value(text, "head_dim").unwrap_or(0);
    if layers == 0 || kv_heads == 0 || head_dim == 0 {
        return 0;
    }
    layers * 2 * kv_heads * head_dim * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn production_qwen4_inputs_reproduce_the_live_plan() {
        let inputs = PlanInputs {
            total_ram_bytes: Some(137_438_953_472),
            model_weights_bytes: Some(25_487_067_249),
            kv_bytes_per_token: 20_480,
            model_max_context: Some(1_048_576),
            requested_context: Some(262_144),
            usable_bytes_override: Some(96_636_764_160),
            ngram_table_streamed_bytes: 12_800_287_096,
            aux_bytes_per_token: 6_976,
            block_drafter_bytes: 488_131_072,
            ..PlanInputs::default()
        };
        let plan = plan(&inputs);
        assert!(plan.available);
        assert_eq!(plan.usable_bytes, 96_636_764_160);
        assert_eq!(plan.os_headroom_bytes, 40_802_189_312);
        assert_eq!(plan.context_window_fit, 1_048_576);
        assert_eq!(plan.context_window_resolved, 262_144);
        assert_eq!(plan.kv_reserve_bytes, 7_197_425_664);
        assert_eq!(plan.bank_idle_max_bytes, 51_539_607_552);
        assert_eq!(plan.bank_steady_bytes, 51_539_607_552);
        assert_eq!(plan.headroom_bytes, 8_703_307_151);
        assert!(!plan.tight_machine);
        assert!(plan.notes.is_empty());
        let json = serde_json::to_value(&plan).expect("serializes");
        let object = json.as_object().expect("an object");
        assert_eq!(object.len(), 33);
        assert_eq!(json["block_drafter_bytes"], 488_131_072_u64);
        assert!(json.get("usable_source").is_none());
        assert!(json.get("attention_kv_copy_bytes_per_token").is_none());
        assert!(json.get("coarse_draft_vocab_bytes").is_none());
    }

    #[test]
    fn unavailable_inputs_keep_pythons_defaults() {
        let plan = plan(&PlanInputs::default());
        assert!(!plan.available);
        assert_eq!(
            plan.unavailable_reason.as_deref(),
            Some("total_ram_unknown")
        );
        assert_eq!(plan.kv_bytes_per_token, 65_536);
        assert_eq!(plan.bank_idle_max_bytes, GIB);
    }

    #[test]
    fn byte_limits_follow_the_servers_parser() {
        let gib = 1_073_741_824_i128;
        assert_eq!(parse_byte_limit("48G"), Ok(Some(48 * gib)));
        assert_eq!(parse_byte_limit("48GB"), Ok(Some(48 * gib)));
        assert_eq!(parse_byte_limit("48GiB"), Ok(Some(48 * gib)));
        assert_eq!(parse_byte_limit(" 48 g "), Ok(Some(48 * gib)));
        assert_eq!(parse_byte_limit("48_000_000_000"), Ok(Some(48_000_000_000)));
        assert_eq!(parse_byte_limit("1.5gib"), Ok(Some(1_610_612_736)));
        assert_eq!(parse_byte_limit("1.9"), Ok(Some(1)));
        assert_eq!(parse_byte_limit("-0.4"), Ok(Some(0)));
        assert_eq!(parse_byte_limit("512MB"), Ok(Some(512 * 1_048_576)));
        assert_eq!(parse_byte_limit("2_048k"), Ok(Some(2 * 1_048_576)));
        assert_eq!(parse_byte_limit("1e3"), Ok(Some(1000)));
        assert_eq!(parse_byte_limit("10b"), Ok(Some(10)));
        assert_eq!(parse_byte_limit(""), Ok(None));
        assert_eq!(parse_byte_limit("   "), Ok(None));
        for bad in ["x", "g", "48XB", "inf", "nan", "1e40"] {
            assert!(parse_byte_limit(bad).is_err(), "{bad}");
        }
        // The planner's internal parser is deliberately narrower: it reads
        // MTPLX_MEMORY_LIMIT_BYTES and accepts neither `b` nor a bare float.
        assert_eq!(crate::memory::parse_size("10b"), None);
        assert_eq!(crate::memory::parse_size("1e3"), None);
        assert_eq!(parse_memory_budget("48G"), Some(48 * gib as u64));
        assert_eq!(parse_memory_budget("0"), None);
        assert_eq!(parse_memory_budget("-5G"), None);
        assert_eq!(parse_memory_budget(""), None);
        assert_eq!(parse_memory_budget("nonsense"), None);
        assert_eq!(parse_memory_budget("200000000000000000000"), None);
        assert_eq!(
            effective_memory_budget_bytes(Some(48 * gib as u64)),
            Some(48 * gib as u64)
        );
        assert_eq!(effective_memory_budget_bytes(Some(0)), None);
    }

    #[test]
    fn allow_swap_matches_pythons_truthy_values() {
        for raw in ["1", "true", " TRUE ", "yes", "On"] {
            assert!(allow_swap_enabled(Some(raw)), "{raw}");
        }
        for raw in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("no"),
            Some("2"),
        ] {
            assert!(!allow_swap_enabled(raw), "{raw:?}");
        }
    }

    #[test]
    fn planning_ram_is_clamped_by_the_budget_and_usable_without_ram() {
        let gib = GIB;
        assert_eq!(
            planning_ram_bytes(Some(137_438_953_472), Some(48 * gib)),
            Some(48 * gib)
        );
        assert_eq!(
            planning_ram_bytes(Some(137_438_953_472), None),
            Some(137_438_953_472)
        );
        assert_eq!(planning_ram_bytes(Some(0), Some(48 * gib)), Some(48 * gib));
        assert_eq!(planning_ram_bytes(None, Some(48 * gib)), Some(48 * gib));
        assert_eq!(planning_ram_bytes(None, None), None);
        assert_eq!(planning_ram_bytes(Some(100), Some(200)), Some(100));
        assert_eq!(
            effective_planning_ram_bytes(Some(137_438_953_472), Some(48 * gib)),
            Some(48 * gib)
        );
        assert_eq!(
            effective_planning_ram_bytes(None, Some(48 * gib)),
            Some(48 * gib)
        );
    }

    #[test]
    fn a_memory_budget_clamps_the_plan_and_its_bank_budgets() {
        let gib = GIB;
        let live = PlanInputs {
            total_ram_bytes: Some(137_438_953_472),
            model_weights_bytes: Some(25_487_067_249),
            kv_bytes_per_token: 20_480,
            model_max_context: Some(1_048_576),
            usable_bytes_override: Some(96_636_764_160),
            ngram_table_streamed_bytes: 12_800_287_096,
            aux_bytes_per_token: 6_976,
            block_drafter_bytes: 488_131_072,
            ..PlanInputs::default()
        };
        let expensive = plan(&PlanInputs {
            memory_budget_bytes: Some(200 * gib),
            ..live.clone()
        });
        assert_eq!(expensive.memory_budget_bytes, Some(200 * gib));
        assert_eq!(expensive.usable_bytes, 96_636_764_160);
        assert_eq!(expensive.context_window_fit, 1_048_576);
        assert!(!expensive.context_machine_bound);

        let plan = plan(&PlanInputs {
            memory_budget_bytes: Some(48 * gib),
            ..live
        });
        assert!(plan.available);
        assert_eq!(plan.total_ram_bytes, 137_438_953_472);
        assert_eq!(plan.memory_budget_bytes, Some(48 * gib));
        assert_eq!(plan.usable_bytes, 38_654_705_664);
        assert_eq!(plan.os_headroom_bytes, 12_884_901_888);
        assert_eq!(plan.context_window_fit, 303_104);
        assert_eq!(plan.context_window_resolved, 303_104);
        assert!(plan.context_machine_bound);
        assert!(!plan.context_overcommitted);
        assert!(plan.model_fits);
        assert_eq!(plan.bank_idle_max_bytes, 9_458_281_871);
        assert_eq!(plan.bank_steady_bytes, 1_136_258_447);
        assert_eq!(plan.headroom_bytes, 0);
        assert!(
            plan.notes
                .iter()
                .any(|note| note.contains("machine-bound") && note.contains("303104")),
            "{:?}",
            plan.notes
        );
    }

    #[test]
    fn fit_and_final_plans_follow_pythons_requested_context_semantics() {
        let gib = GIB;
        let live = PlanInputs {
            total_ram_bytes: Some(137_438_953_472),
            model_weights_bytes: Some(25_487_067_249),
            kv_bytes_per_token: 20_480,
            model_max_context: Some(1_048_576),
            memory_budget_bytes: Some(48 * gib),
            usable_bytes_override: Some(96_636_764_160),
            aux_bytes_per_token: 6_976,
            block_drafter_bytes: 488_131_072,
            ..PlanInputs::default()
        };
        let fit = plan(&live);
        assert!(fit.available);
        assert_eq!(fit.context_window_fit, 303_104);
        assert_eq!(fit.context_window_resolved, 303_104);
        assert_eq!(machine_fit_for_default_window(&fit), Some(303_104));
        assert_eq!(
            machine_fit_for_default_window(&MemoryPlan::unavailable("total_ram_unknown")),
            None
        );

        // No explicit setting, no swap: the final plan resolves the default
        // from the fit (same plan as the fit plan).
        assert_eq!(final_requested_context(303_104, false, false), None);
        let default_final = plan(&live);
        assert_eq!(default_final, fit);

        // An explicit window inside the fit: resolved to the request.
        assert_eq!(final_requested_context(262_144, true, false), Some(262_144));
        let explicit = plan(&PlanInputs {
            requested_context: Some(262_144),
            ..live.clone()
        });
        assert_eq!(explicit.context_window_resolved, 262_144);
        assert_eq!(explicit.context_window_fit, 303_104);
        assert!(explicit.context_machine_bound);
        assert!(!explicit.context_overcommitted);

        // An explicit window over the fit: resolved to the request and
        // flagged overcommitted, the verdict riding the final plan.
        assert_eq!(
            final_requested_context(1_048_576, true, false),
            Some(1_048_576)
        );
        let over = plan(&PlanInputs {
            requested_context: Some(1_048_576),
            ..live.clone()
        });
        assert_eq!(over.context_window_resolved, 1_048_576);
        assert_eq!(over.context_window_fit, 303_104);
        assert!(over.context_overcommitted);
        assert!(over.context_machine_bound);
        assert!(
            over.notes
                .iter()
                .any(|note| note.contains("exceeds the machine fit 303104")),
            "{:?}",
            over.notes
        );

        // --allow-swap lifts the fit from the default window: the final plan
        // gets the model-maximum window as an explicit request and reports
        // the overcommit honestly.
        assert_eq!(
            final_requested_context(1_048_576, false, true),
            Some(1_048_576)
        );
        let swap = plan(&PlanInputs {
            requested_context: Some(1_048_576),
            ..live
        });
        assert_eq!(swap.context_window_resolved, 1_048_576);
        assert!(swap.context_overcommitted);
        assert!(swap.context_machine_bound);
    }

    #[test]
    fn qwen4_geometry_prices_qsa_and_mtp_heads() {
        let config = serde_json::json!({
            "text_config": {
                "model_type": "qwen4_moe_text",
                "num_hidden_layers": 40,
                "full_attention_interval": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 4,
                "mtp_num_hidden_layers": 1,
                "max_position_embeddings": 1_048_576
            }
        });
        assert_eq!(dense_kv_bytes_per_token(&config), Some(20_480));
        assert_eq!(qsa_aux_bytes_per_token(&config), 6_976);
        assert_eq!(qsa_prefill_transient_bytes_per_token(&config), 104_448);
        assert_eq!(mtp_history_bytes_per_token(&config), 0);
    }

    #[test]
    fn a_request_over_the_fit_reports_overcommit() {
        let inputs = PlanInputs {
            total_ram_bytes: Some(137_438_953_472),
            model_weights_bytes: Some(25_487_067_249),
            kv_bytes_per_token: 20_480,
            model_max_context: Some(1_048_576),
            requested_context: Some(3_000_000),
            usable_bytes_override: Some(96_636_764_160),
            aux_bytes_per_token: 6_976,
            ..PlanInputs::default()
        };
        let plan = plan(&inputs);
        assert!(plan.context_overcommitted);
        assert!(plan.context_window_resolved > plan.context_window_fit);
        assert!(!plan.notes.is_empty());
    }

    #[test]
    fn the_installed_qwen4_pack_matches_the_captured_plan() {
        let pack = std::env::var_os("MTPLX_MEMORY_PLAN_PACK")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_default()
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed")
            });
        if !pack.join("config.json").is_file() {
            return;
        }
        let plan = plan_pack(
            &pack,
            &PackPlanOptions {
                total_ram_bytes: Some(137_438_953_472),
                memory_budget_bytes: Some(0),
                usable_bytes_override: Some(96_636_764_160),
                requested_context: Some(262_144),
                block_drafter_weight_bytes: Some(421_022_208),
                sparse_prefill: true,
                ..PackPlanOptions::default()
            },
        );
        assert!(plan.available, "{:?}", plan.unavailable_reason);
        assert_eq!(plan.model_weights_bytes, 25_487_067_249);
        assert_eq!(plan.ngram_table_streamed_bytes, 12_800_287_096);
        assert_eq!(plan.kv_bytes_per_token, 20_480);
        assert_eq!(plan.aux_bytes_per_token, 6_976);
        assert_eq!(plan.block_drafter_bytes, 488_131_072);
        assert_eq!(plan.context_window_fit, 1_048_576);
        assert_eq!(plan.context_window_resolved, 262_144);
        assert_eq!(plan.bank_idle_max_bytes, 51_539_607_552);
        assert_eq!(plan.headroom_bytes, 8_703_307_151);
        assert!(plan.notes.is_empty());
    }

    #[test]
    fn the_installed_qwen4_pack_honours_a_memory_budget() {
        let pack = std::env::var_os("MTPLX_MEMORY_PLAN_PACK")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("HOME")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_default()
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed")
            });
        if !pack.join("config.json").is_file() {
            return;
        }
        let budget = 48 * GIB;
        let base = PackPlanOptions {
            total_ram_bytes: Some(137_438_953_472),
            memory_budget_bytes: Some(budget),
            usable_bytes_override: Some(96_636_764_160),
            requested_context: None,
            block_drafter_weight_bytes: Some(421_022_208),
            sparse_prefill: true,
            ..PackPlanOptions::default()
        };
        let fit = plan_pack(&pack, &base);
        assert!(fit.available, "{:?}", fit.unavailable_reason);
        assert_eq!(fit.memory_budget_bytes, Some(budget));
        assert_eq!(fit.usable_bytes, 38_654_705_664);
        assert_eq!(fit.os_headroom_bytes, 12_884_901_888);
        assert_eq!(fit.context_window_fit, 303_104);
        assert_eq!(fit.context_window_resolved, 303_104);
        assert!(fit.context_machine_bound);
        assert!(!fit.context_overcommitted);
        assert_eq!(fit.bank_idle_max_bytes, 9_458_281_871);
        assert_eq!(fit.bank_steady_bytes, 1_136_258_447);
        assert_eq!(fit.headroom_bytes, 0);
        assert!(!fit.notes.is_empty());

        let explicit = plan_pack(
            &pack,
            &PackPlanOptions {
                requested_context: final_requested_context(262_144, true, false),
                ..base.clone()
            },
        );
        assert_eq!(explicit.context_window_resolved, 262_144);
        assert_eq!(explicit.bank_steady_bytes, 2_260_856_207);
        assert!(explicit.context_machine_bound);
        assert!(!explicit.context_overcommitted);

        let swapped = plan_pack(
            &pack,
            &PackPlanOptions {
                requested_context: final_requested_context(1_048_576, false, true),
                ..base
            },
        );
        assert_eq!(swapped.context_window_resolved, 1_048_576);
        assert_eq!(swapped.bank_steady_bytes, 1_073_741_824);
        assert!(swapped.context_overcommitted);
        assert!(swapped.context_machine_bound);
    }

    #[test]
    fn dynamic_ceiling_helpers_match_python() {
        let gib = 1_u64 << 30;
        assert_eq!(transient_reserve_bytes(50 * gib, 40 * gib, None), 10 * gib);
        assert_eq!(
            transient_reserve_bytes(50 * gib, 40 * gib, Some(100 * gib)),
            10 * gib
        );
        assert_eq!(
            transient_reserve_bytes(50 * gib, 40 * gib, Some(10 * gib)),
            5 * gib
        );
        assert_eq!(
            transient_reserve_bytes(50 * gib, 55 * gib, Some(100 * gib)),
            3 * gib
        );
        assert_eq!(
            transient_reserve_bytes(20 * gib, 10 * gib, Some(4 * gib)),
            3 * gib
        );

        let plan = MemoryPlan {
            available: true,
            usable_bytes: 96_636_764_160,
            model_weights_bytes: 25_487_067_249,
            block_drafter_bytes: 488_131_072,
            runtime_transients_bytes: 3 * gib,
            bank_floor_bytes: gib,
            bank_idle_max_bytes: 48 * gib,
            ..MemoryPlan::default()
        };
        assert_eq!(bank_dynamic_ceiling(&plan, 0, None), 51_539_607_552);
        assert_eq!(bank_dynamic_ceiling(&plan, 4 * gib, None), 51_539_607_552);
        assert_eq!(bank_dynamic_ceiling(&plan, 20 * gib, None), 45_965_503_887);
        assert_eq!(bank_dynamic_ceiling(&plan, 70 * gib, None), gib);
        assert_eq!(bank_dynamic_ceiling(&plan, 100 * gib, None), gib);
        let observed = transient_reserve_bytes(50 * gib, 40 * gib, Some(70 * gib));
        assert_eq!(
            bank_dynamic_ceiling(&plan, 10 * gib, Some(observed)),
            49_186_729_359
        );
        let unavailable = MemoryPlan {
            available: false,
            ..plan
        };
        assert_eq!(bank_dynamic_ceiling(&unavailable, 0, None), 51_539_607_552);
    }
}
