//! Python's in-generation memory admission arithmetic and guard state machines.
//!
//! This is the pure part of the production admission stack (`server/openai.py`
//! `_admission_growth`, `_admission_scratch_bytes`, `_prefill_forward_bill`,
//! `_PrefillSystemGuard`, `_answer_room`, `prompt_scoring_growth`, and the
//! queued/postcommit abort predicates), lifted out of the server so it can be
//! tested with representative 128 GiB-class numbers and synthetic readings.
//!
//! Nothing here allocates MLX memory, reads the OS or touches a bank: the
//! server gathers the readings and performs the reclamation steps; this module
//! prices the request and decides whether a reading crosses a line.
//!
//! The production geometry is the Qwen4 35B-A3B pack on a 128 GiB Mac
//! (137,438,953,472 bytes of RAM, a 96,636,764,160 byte Metal limit,
//! 25,487,067,249 weight bytes, 20,480 KV bytes/token, 6,976 QSA aux bytes/token,
//! 488,131,072 drafter bytes and a 262,144-token window). The QSA itemized
//! scratch bill in [`admission_scratch_bytes`] reproduces `generation.
//! _qwen4_wide_prefill_need`: the pre-conv streams the recurrent layers pin,
//! the dense score matrix below the sparse crossover (in query-row slices,
//! as the M5 Max runs it), the forward's own transient and the fixed anchor
//! bytes.
//!
//! Deliberate differences from the live Python stack, all documented at the
//! fields that carry them:
//!
//! * The Rust port has no fixed-M4 one-copy bank, paged KV or lease lane yet,
//!   so [`GrowthParams`] prices those lanes only when a caller supplies the
//!   geometry (a `lease`, a paged layout, quantized KV). The production
//!   contiguous-dense path is exact.
//! * `growth_bytes` includes explicit fixed contributors (`drafter_ring_bytes`,
//!   `vision_bytes`, `queued_persistence_bytes`, `extra_fixed_bytes`) that
//!   Python leaves to the measured reading or to its holders/answer-room
//!   paths. They default to zero, so the Python-parity numbers do not move.
//! * The per-chunk guard has no macOS footprint settle wait (Python's
//!   `_settle_released_memory`, up to 250 ms): the server's caller passes
//!   current readings and may poll outside it. Every line the production guard
//!   checks is here.

use std::path::Path;

use mtplx_thermal::system_memory::{
    self, CompressorEpisode, ReadingWindow, SystemMemory, reading_floors,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::memory_plan::MemoryPlan;

/// Event-message prefix for a per-chunk prefill guard abort. The engine
/// sends `Event::Failed` carrying this prefix and the tripped receipt's JSON;
/// the server maps it to the structured 507 (`prefill_system_abort_error`).
pub const PREFILL_SYSTEM_ABORT_PREFIX: &str = "mtplx_prefill_system_abort:";

/// Event-message prefix for a queued/postcommit memory-line abort. The engine
/// sends `Event::Failed` carrying this prefix and the abort receipt's JSON;
/// the server maps it to a structured 507 before any output token (queued) or
/// at the current step (postcommit).
pub const ADMISSION_ABORT_PREFIX: &str = "mtplx_admission_abort:";

/// One gibibyte in bytes.
pub const GIB: u64 = 1 << 30;
/// One mebibyte in bytes.
pub const MIB: u64 = 1 << 20;
/// Python's `_PREFILL_ADMISSION_PRESSURE_FRACTION`: 0.97 of the Metal limit.
pub const ADMISSION_PRESSURE_FRACTION: f64 = 0.97;
/// Python's `_ANSWER_ROOM_FLOOR_TOKENS`: fewer answer tokens than this and a
/// request is refused before its prefill instead of capped.
pub const ANSWER_ROOM_FLOOR_TOKENS: usize = 1024;
/// Python's `_PREFILL_GROWTH_OVER_PRICE_BYTES`: how far a prefill may grow past
/// its admission price before the guard records `prefill_grew_past_price`.
pub const PREFILL_GROWTH_OVER_PRICE_BYTES: u64 = 2 * GIB;
/// Python's `_PREFILL_SYSTEM_CHECK_INTERVAL_S`: the guard reads the machine at
/// most this often.
pub const PREFILL_SYSTEM_CHECK_INTERVAL_S: f64 = 0.2;
/// Python's `PROMPT_SCORING_CHUNK_SIZE`.
pub const PROMPT_SCORING_CHUNK_ROWS: usize = 256;
/// Python's `_ADMISSION_FLAT_TRANSIENT_ROWS`.
const ADMISSION_FLAT_TRANSIENT_ROWS: u64 = 2048;
/// Python's `_ADMISSION_PLANNER_TRANSIENT_ROWS`.
const ADMISSION_PLANNER_TRANSIENT_ROWS: u64 = 2048;
/// Python's `_ADMISSION_LIVE_LAYERS`.
const ADMISSION_LIVE_LAYERS: u64 = 4;
/// Python's `_ADMISSION_FIXED_FLOOR_BYTES`: 1 GiB.
const ADMISSION_FIXED_FLOOR_BYTES: u64 = GIB;
/// Python's `_WIDE_PREFILL_FORWARD_BYTES_PER_ROW`: 0.5 MiB a row.
const WIDE_PREFILL_FORWARD_BYTES_PER_ROW: u64 = 512 * 1024;
/// Python's `_WIDE_PREFILL_FIXED_BYTES`: 1 GiB.
const WIDE_PREFILL_FIXED_BYTES: u64 = GIB;
/// Python's `_WIDE_PREFILL_DENSE_INDEXER_BYTES_PER_ROW_KEY`: 7.
const WIDE_PREFILL_DENSE_INDEXER_BYTES_PER_ROW_KEY: u64 = 7;
/// Python's `_WIDE_PREFILL_TRANSIENT_BYTES_PER_4096_ROWS` fallback: 8 GiB.
const WIDE_PREFILL_TRANSIENT_BYTES_PER_4096_ROWS: u64 = 8 * GIB;
/// Python's `_QSA_PREFILL_WIDE_ROWS`.
const QSA_WIDE_ROWS: u64 = 2048;
/// Python's `_DENSE_PREFILL_SHORT_FIXED_BYTES`.
const DENSE_PREFILL_SHORT_FIXED_BYTES: u64 = 256 * MIB;
/// Python's `_DENSE_PREFILL_SHORT_MLP_ROWS`.
const DENSE_PREFILL_SHORT_MLP_ROWS: u64 = 36;
/// Python's `_DENSE_PREFILL_FIXED_BYTES`.
const DENSE_PREFILL_FIXED_BYTES: u64 = 768 * MIB;
/// Python's `_DENSE_PREFILL_MLP_ROWS`.
const DENSE_PREFILL_MLP_ROWS: u64 = 10;
/// Python's `_ADMISSION_NARROW_PREFILL_WIDTHS`.
pub const NARROW_PREFILL_WIDTHS: [u64; 2] = [1024, 512];
/// Python's `_DENSE_PREFILL_FLAT_WIDTH`.
const DENSE_PREFILL_FLAT_WIDTH: u64 = 1024;
/// Python's `_NARROW_CHUNK_MIN_SAVING_BYTES`.
pub const NARROW_CHUNK_MIN_SAVING_BYTES: u64 = 128 * MIB;
/// Python's `prefill_dense_rows.AUTO_SLICE_ROWS`.
const DENSE_SLICE_AUTO_ROWS: u64 = 1024;
/// Python's `prefill_dense_rows.AUTO_MEMORY_LEFT_BYTES`.
const DENSE_SLICE_AUTO_MEMORY_LEFT: u64 = 64 * GIB;
/// Python's `prefill_dense_rows.MIN_SLICE_ROWS`.
const DENSE_SLICE_MIN_ROWS: u64 = 64;
/// The QSA ratio and indexer dim fallbacks `_admission_scratch_bytes` and
/// `_qwen4_fixed_m4_promotion_bytes_per_token` use.
const DEFAULT_INDEXER_DIM: u64 = 128;
const DEFAULT_INDEXER_RATIO: u64 = 4;

fn sat_mul(a: u64, b: u64) -> u64 {
    a.saturating_mul(b)
}

fn gib_text(value: u64) -> String {
    format!("{:.1} GiB", value as f64 / GIB as f64)
}

/// The process's footprint floor: `allocator_bytes + charged overhang`.
///
/// `footprint_bytes` is `None` when the OS probe failed; `allowance_bytes` is
/// the seat's host-memory allowance. Python's `_footprint_floor`.
#[must_use]
pub fn footprint_floor(
    allocator_bytes: u64,
    footprint_bytes: Option<u64>,
    allowance_bytes: u64,
) -> (u64, Option<u64>, Option<u64>) {
    let Some(footprint) = footprint_bytes.filter(|bytes| *bytes > 0) else {
        return (allocator_bytes, None, None);
    };
    let overhang = footprint.saturating_sub(allocator_bytes);
    let charged = overhang.saturating_sub(allowance_bytes);
    (allocator_bytes.saturating_add(charged), Some(overhang), Some(charged))
}

/// The host-memory allowance formula (`_host_memory_allowance_bytes`) for a
/// seat: `RAM / 16` clamped to `[4 GiB, 8 GiB]`, lowered to
/// `max(4 GiB, limit / 12)` when the operator set the limit through the
/// environment. `MTPLX_HOST_MEMORY_ALLOWANCE_BYTES` is the server's override
/// and is applied by the server before it calls this (the engine has no
/// business parsing the server's env here).
#[must_use]
pub fn host_memory_allowance_bytes(
    ram_bytes: Option<u64>,
    memory_limit_bytes: Option<u64>,
    memory_limit_source: Option<&str>,
) -> u64 {
    let mut allowance = match ram_bytes {
        Some(ram) if ram > 0 => (ram / 16).clamp(4 * GIB, 8 * GIB),
        _ => 8 * GIB,
    };
    if memory_limit_source == Some("env")
        && let Some(limit) = memory_limit_bytes.filter(|limit| *limit > 0)
    {
        allowance = allowance.min((limit / 12).max(4 * GIB));
    }
    allowance
}

/// `(query heads, KV heads, key head dim, value head dim)` of the attention
/// layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionShape {
    /// Query heads.
    pub query_heads: u64,
    /// KV heads.
    pub kv_heads: u64,
    /// Key head width.
    pub key_dim: u64,
    /// Value head width.
    pub value_dim: u64,
}

/// The QSA hybrid's bill geometry (`generation._qwen4_prefill_geometry`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QsaGeometry {
    /// Attention query heads (`heads` in the bill).
    pub heads: u64,
    /// Full-attention (QSA) layers (`n_qsa`).
    pub n_qsa: u64,
    /// Linear-attention (GDN) layers (`n_gdn`).
    pub n_gdn: u64,
    /// Hidden width.
    pub hidden: u64,
    /// bf16 bytes of pre-conv stream one row keeps alive across all the
    /// recurrent layers when the chunk eval does not name their states.
    pub pinned_bytes_per_row: u64,
    /// Query heads of the QSA indexer.
    pub indexer_heads: u64,
    /// Indexer head width.
    pub indexer_head_dim: u64,
    /// Keys per pooled block.
    pub indexer_compress_ratio: u64,
}

/// The pack's model geometry, the few dimensions the admission bills are made
/// of. Parsed from `config.json`; `None` when the pack is not a Qwen4-style
/// text config (the geometry fallbacks in [`admission_scratch_bytes`] then
/// apply).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelGeometry {
    /// Attention shape, when the config names one.
    pub attention_shape: Option<AttentionShape>,
    /// Hidden width.
    pub hidden: u64,
    /// Dense MLP intermediate width (0 for an MoE-only config).
    pub intermediate: u64,
    /// Experts per token (0 for a dense config).
    pub experts_per_token: u64,
    /// Routed expert intermediate width.
    pub expert_intermediate: u64,
    /// Routed expert count.
    pub num_experts: u64,
    /// Shared expert intermediate width.
    pub shared_expert_intermediate: u64,
    /// Shared expert count.
    pub n_shared_experts: u64,
    /// Gemma 4's global attention head width, when present.
    pub global_head_dim: u64,
    /// Gemma 4's global KV head count.
    pub num_global_kv_heads: u64,
    /// Gemma 4's `attention_k_eq_v`.
    pub attention_k_eq_v: bool,
    /// Gemma 4's `use_double_wide_mlp`.
    pub use_double_wide_mlp: bool,
    /// Gemma 4's `num_kv_shared_layers`.
    pub num_kv_shared_layers: u64,
    /// GDN key heads.
    pub linear_num_key_heads: u64,
    /// GDN key head width.
    pub linear_key_head_dim: u64,
    /// GDN value heads.
    pub linear_num_value_heads: u64,
    /// GDN value head width.
    pub linear_value_head_dim: u64,
    /// Vocabulary size (the prompt-scoring logits buffer).
    pub vocab_size: u64,
    /// QSA bill geometry, when the config has an indexer and a QSA geometry.
    pub qsa: Option<QsaGeometry>,
    /// Whether the runtime has QSA layers and a bill geometry. The itemized
    /// bill needs both; a config with an indexer but no readable geometry
    /// falls back to the flat wide-chunk bill.
    pub has_prefill_geometry: bool,
}

impl ModelGeometry {
    /// Read the geometry from a pack's `config.json`.
    #[must_use]
    pub fn from_pack(pack: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(pack.join("config.json")).ok()?;
        let value: Value = serde_json::from_str(&text).ok()?;
        Self::from_json(&value)
    }

    /// Parse the geometry from a pack `config.json` value.
    #[must_use]
    pub fn from_json(config: &Value) -> Option<Self> {
        let text = config.get("text_config").unwrap_or(config);
        let get_u64 = |key: &str| -> u64 {
            text.get(key)
                .and_then(Value::as_u64)
                .or_else(|| {
                    text.get(key)
                        .and_then(Value::as_i64)
                        .and_then(|value| u64::try_from(value).ok())
                })
                .unwrap_or(0)
        };
        let get_bool = |key: &str| text.get(key).and_then(Value::as_bool).unwrap_or(false);
        let hidden = get_u64("hidden_size");
        let heads = get_u64("num_attention_heads");
        if hidden == 0 {
            return None;
        }
        let kv_heads = match get_u64("num_key_value_heads") {
            0 => heads,
            value => value,
        };
        let head_dim = match get_u64("head_dim") {
            0 if heads > 0 => hidden / heads,
            value => value,
        };
        let attention_shape = (heads > 0 && kv_heads > 0 && head_dim > 0).then_some(AttentionShape {
            query_heads: heads,
            kv_heads,
            key_dim: head_dim,
            value_dim: head_dim,
        });
        let layer_types: Vec<&str> = text
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|rows| rows.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let n_gdn = layer_types
            .iter()
            .filter(|kind| **kind == "linear_attention")
            .count() as u64;
        let n_qsa = layer_types.len() as u64 - n_gdn;
        let linear_num_key_heads = get_u64("linear_num_key_heads");
        let linear_key_head_dim = get_u64("linear_key_head_dim");
        let linear_num_value_heads = get_u64("linear_num_value_heads");
        let linear_value_head_dim = get_u64("linear_value_head_dim");
        let conv_dim = 2 * linear_num_key_heads * linear_key_head_dim
            + linear_num_value_heads * linear_value_head_dim;
        let hc_count = match get_u64("hc_count") {
            0 => 1,
            value => value,
        };
        let ple_layers = text
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map_or(0, |rows| rows.len() as u64);
        let stream = sat_mul(hidden, hc_count);
        let pinned_bytes_per_row = sat_mul(2, sat_mul(n_gdn, conv_dim).saturating_add(sat_mul(ple_layers, stream)));
        let indexer_heads = get_u64("indexer_n_heads");
        let indexer_head_dim = match get_u64("indexer_head_dim") {
            0 => DEFAULT_INDEXER_DIM,
            value => value,
        };
        let indexer_compress_ratio = match get_u64("indexer_compress_ratio") {
            0 => DEFAULT_INDEXER_RATIO,
            value => value,
        };
        let has_prefill_geometry = n_qsa > 0 && conv_dim > 0;
        let qsa = (indexer_heads > 0 && has_prefill_geometry).then_some(QsaGeometry {
            heads,
            n_qsa,
            n_gdn,
            hidden,
            pinned_bytes_per_row,
            indexer_heads,
            indexer_head_dim,
            indexer_compress_ratio,
        });
        let experts_per_token = first_nonzero(&[
            get_u64("num_experts_per_tok"),
            get_u64("top_k_experts"),
            get_u64("moe_topk"),
        ]);
        let expert_intermediate = first_nonzero(&[
            get_u64("moe_intermediate_size"),
            get_u64("expert_intermediate_size"),
        ]);
        let num_experts = first_nonzero(&[
            get_u64("num_experts"),
            get_u64("n_routed_experts"),
            get_u64("num_local_experts"),
        ]);
        let n_shared_experts = get_u64("n_shared_experts");
        let shared_expert_intermediate = first_nonzero(&[
            get_u64("shared_expert_intermediate_size"),
            sat_mul(n_shared_experts, expert_intermediate),
        ]);
        Some(Self {
            attention_shape,
            hidden,
            intermediate: get_u64("intermediate_size"),
            experts_per_token,
            expert_intermediate,
            num_experts,
            shared_expert_intermediate,
            n_shared_experts,
            global_head_dim: get_u64("global_head_dim"),
            num_global_kv_heads: get_u64("num_global_key_value_heads"),
            attention_k_eq_v: get_bool("attention_k_eq_v"),
            use_double_wide_mlp: get_bool("use_double_wide_mlp"),
            num_kv_shared_layers: get_u64("num_kv_shared_layers"),
            linear_num_key_heads,
            linear_key_head_dim,
            linear_num_value_heads,
            linear_value_head_dim,
            vocab_size: get_u64("vocab_size"),
            qsa,
            has_prefill_geometry,
        })
    }

    /// Whether the runtime has a QSA indexer (`_runtime_has_qsa_indexer`).
    #[must_use]
    pub fn has_qsa_indexer(&self) -> bool {
        self.qsa.is_some()
    }

    /// Whether the config describes a dense MLP family (no routed experts), as
    /// `_dense_prefill_bill` reads it.
    #[must_use]
    pub fn is_dense_family(&self) -> bool {
        self.experts_per_token == 0
            && self.num_experts == 0
            && self.expert_intermediate == 0
            && self.intermediate > 0
    }

    /// Python's `_dense_prefill_bill`: measured dense-family prefill scratch,
    /// `None` for an MoE or unreadable config.
    #[must_use]
    pub fn dense_prefill_bill(&self, rows: u64) -> Option<u64> {
        if !self.is_dense_family() {
            return None;
        }
        let mlp_row = 2 * (self.hidden + 3 * self.intermediate);
        let rows = rows.max(1);
        let short = DENSE_PREFILL_SHORT_FIXED_BYTES.saturating_add(sat_mul(
            sat_mul(DENSE_PREFILL_SHORT_MLP_ROWS, mlp_row),
            rows,
        ));
        let long = DENSE_PREFILL_FIXED_BYTES.saturating_add(sat_mul(
            sat_mul(DENSE_PREFILL_MLP_ROWS, mlp_row),
            rows,
        ));
        Some(short.min(long))
    }

    /// Python's `_forward_row_bytes`: bytes one row holds at the peak of one
    /// layer's forward, for the largest of the layer kinds the config has.
    #[must_use]
    pub fn forward_row_bytes(&self) -> Option<u64> {
        let hidden = self.hidden;
        if hidden == 0 || self.attention_shape.is_none() {
            return None;
        }
        let shape = self.attention_shape?;
        let heads = shape.query_heads;
        let kv_heads = shape.kv_heads;
        let head_dim = shape.key_dim;
        let attention = |head_size: u64, kv: u64, kv_arrays: u64| -> u64 {
            let queries = sat_mul(heads, head_size);
            sat_mul(
                2,
                hidden
                    .saturating_add(sat_mul(2, queries))
                    .saturating_add(sat_mul(sat_mul(kv_arrays, kv), head_size))
                    .saturating_add(queries)
                    .saturating_add(hidden),
            )
        };
        let mut rows = vec![attention(head_dim, kv_heads, 2)];
        if self.global_head_dim > 0 {
            let global_kv = if self.attention_k_eq_v && self.num_global_kv_heads > 0 {
                self.num_global_kv_heads
            } else {
                kv_heads
            };
            rows.push(attention(
                self.global_head_dim,
                global_kv,
                if self.attention_k_eq_v { 1 } else { 2 },
            ));
        }
        if self.intermediate > 0 {
            let intermediate = if self.use_double_wide_mlp && self.num_kv_shared_layers > 0 {
                self.intermediate.saturating_mul(2)
            } else {
                self.intermediate
            };
            rows.push(sat_mul(2, hidden.saturating_add(sat_mul(3, intermediate))));
        }
        if self.experts_per_token > 0 && self.expert_intermediate > 0 {
            let experts = self.experts_per_token;
            let expert_intermediate = self.expert_intermediate;
            let shared = self.shared_expert_intermediate;
            let routed = sat_mul(
                experts,
                sat_mul(3, expert_intermediate).saturating_add(hidden),
            );
            rows.push(
                sat_mul(2, hidden.saturating_add(routed).saturating_add(sat_mul(3, shared)))
                    .saturating_add(sat_mul(sat_mul(4, 3), self.num_experts)),
            );
        }
        let qk = sat_mul(
            sat_mul(2, self.linear_num_key_heads),
            self.linear_key_head_dim,
        );
        let v = sat_mul(self.linear_num_value_heads, self.linear_value_head_dim);
        if qk > 0 && v > 0 {
            rows.push(
                sat_mul(
                    2,
                    hidden
                        .saturating_add(qk)
                        .saturating_add(sat_mul(2, v))
                        .saturating_add(qk)
                        .saturating_add(v)
                        .saturating_add(hidden),
                )
                .saturating_add(sat_mul(4, qk.saturating_add(sat_mul(2, v)))),
            );
        }
        rows.into_iter().max()
    }

    /// Python's `_qwen4_fixed_m4_promotion_bytes_per_token`: bytes a fixed-M4
    /// promotion re-materializes per context token (0 when no QSA geometry).
    #[must_use]
    pub fn fixed_m4_promotion_bytes_per_token(&self) -> u64 {
        let (Some(qsa), Some(shape)) = (self.qsa.as_ref(), self.attention_shape) else {
            return 0;
        };
        let idx_dim = qsa.indexer_head_dim.max(1);
        let ratio = qsa.indexer_compress_ratio.max(1);
        sat_mul(
            qsa.n_qsa,
            sat_mul(2, sat_mul(shape.kv_heads, shape.key_dim))
                .saturating_mul(2)
                .saturating_add(sat_mul(idx_dim, 2))
                .saturating_add(sat_mul(sat_mul(idx_dim, 2), 1) / ratio),
        )
    }

    /// The number of QSA layers (`_qwen4_qsa_layer_count`).
    #[must_use]
    pub fn qsa_layer_count(&self) -> usize {
        self.qsa.as_ref().map_or(0, |qsa| {
            usize::try_from(qsa.n_qsa).unwrap_or(usize::MAX)
        })
    }
}

fn first_nonzero(values: &[u64]) -> u64 {
    values
        .iter()
        .copied()
        .find(|value| *value > 0)
        .unwrap_or(0)
}

/// The policy knobs of the QSA itemized prefill bill and the dense row-slice
/// rule, read from the process environment like Python's `generation` and
/// `prefill_dense_rows` modules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScratchPolicy {
    /// The sparse prefill lane is on (`MTPLX_QSA_PREFILL` / the profile's
    /// switch). Off, a dense forward sees the whole prompt's keys.
    pub qsa_prefill: bool,
    /// `_qsa_prefill_flash_min_context`: 32,768 by default.
    pub flash_min_context: u64,
    /// `MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT`: 4,096 in production.
    pub wide_min_context: u64,
    /// `_qsa_prefill_lowered_min_rows`: 2,048.
    pub wide_rows: u64,
    /// `MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL`: off, so the recurrent pre-conv
    /// streams are pinned for the whole forward.
    pub midloop_eval: bool,
    /// `MTPLX_QWEN4_PREFILL_WIDE_BILL=flat`: the rollback to a flat bill.
    pub flat_bill: bool,
    /// Query-row slice height for the dense score plane, `None`/0 for the
    /// single call. Auto is 1,024 rows while less than 64 GiB of RAM is left
    /// beside what MLX holds, as `prefill_dense_rows` decides on an M5 Max.
    pub dense_slice_rows: Option<u64>,
}

impl Default for ScratchPolicy {
    fn default() -> Self {
        Self {
            qsa_prefill: true,
            flash_min_context: 32_768,
            wide_min_context: 4096,
            wide_rows: QSA_WIDE_ROWS,
            midloop_eval: false,
            flat_bill: false,
            dense_slice_rows: Some(DENSE_SLICE_AUTO_ROWS),
        }
    }
}

impl ScratchPolicy {
    /// Read the policy from the process environment. `ram_bytes` and
    /// `active_bytes` decide the auto dense-row slice rule (the same rule
    /// Python's `prefill_dense_rows.memory_left` applies); `None` leaves the
    /// slices on, the M5 Max production case.
    #[must_use]
    pub fn from_env(ram_bytes: Option<u64>, active_bytes: Option<u64>) -> Self {
        let env = |key: &str| std::env::var(key).ok();
        let truthy = |key: &str, default: bool| -> bool {
            match env(key) {
                Some(raw) => !matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off"
                ),
                None => default,
            }
        };
        let int = |key: &str, default: u64| -> u64 {
            env(key)
                .and_then(|raw| raw.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let flash_min_context = int("MTPLX_QSA_PREFILL_FLASH_MIN_CONTEXT", 32_768).max(2049);
        let wide_min_context = int("MTPLX_QSA_PREFILL_WIDE_MIN_CONTEXT", 4096);
        let dense_slice_rows = match env("MTPLX_QWEN4_PREFILL_DENSE_ROW_SLICE") {
            Some(raw) if !raw.trim().is_empty() => raw
                .trim()
                .parse::<u64>()
                .ok()
                .filter(|rows| *rows >= DENSE_SLICE_MIN_ROWS),
            _ => match (ram_bytes, active_bytes) {
                (Some(ram), Some(active)) => {
                    (ram.saturating_sub(active) < DENSE_SLICE_AUTO_MEMORY_LEFT)
                        .then_some(DENSE_SLICE_AUTO_ROWS)
                }
                _ => Some(DENSE_SLICE_AUTO_ROWS),
            },
        };
        let qsa_prefill = match env("MTPLX_QSA_PREFILL") {
            Some(raw) => !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            ),
            None => crate::memory_plan::sparse_prefill_enabled(),
        };
        Self {
            qsa_prefill,
            flash_min_context,
            wide_min_context,
            wide_rows: QSA_WIDE_ROWS,
            midloop_eval: truthy("MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL", false),
            flat_bill: env("MTPLX_QWEN4_PREFILL_WIDE_BILL")
                .is_some_and(|raw| raw.trim().eq_ignore_ascii_case("flat")),
            dense_slice_rows,
        }
    }

    /// The dense score plane's billed query rows: `billed_rows(rows)` with the
    /// policy's slice height.
    #[must_use]
    pub fn billed_rows(&self, rows: u64) -> u64 {
        let rows = rows.max(1);
        let Some(height) = self.dense_slice_rows.filter(|height| *height > 0) else {
            return rows;
        };
        if rows < 2 * height {
            return rows;
        }
        let count = rows / height;
        let mut tallest = height;
        for index in 0..count {
            let start = index * height;
            let stop = if index + 1 == count { rows } else { (index + 1) * height };
            tallest = tallest.max(stop - start);
        }
        rows.min(tallest + height)
    }

    /// The dense attention crossover for a forward of `rows` rows.
    #[must_use]
    pub fn flash_floor(&self, rows: u64) -> u64 {
        if self.wide_min_context >= 2049 && rows >= self.wide_rows {
            self.flash_min_context.min(self.wide_min_context)
        } else {
            self.flash_min_context
        }
    }

    /// The longest key length a DENSE forward of `rows` rows can see
    /// (`_qwen4_dense_attention_keys`).
    #[must_use]
    pub fn dense_attention_keys(&self, rows: u64, prompt_tokens: u64) -> u64 {
        if !self.qsa_prefill {
            return prompt_tokens;
        }
        prompt_tokens.min(self.flash_floor(rows).saturating_add(rows))
    }
}

/// The per-token and fixed costs of one request's KV, read from the memory
/// plan and the pack's geometry: Python's `_AdmissionGeometry`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionGeometry {
    /// What a prefill writes and a dense decode keeps per token: full-width
    /// KV plus the family's per-token working set (QSA streams, the MTP
    /// head's KV or committed history).
    pub live_bytes_per_token: u64,
    /// The paged layout's width per token.
    pub paged_bytes_per_token: u64,
    /// The planner's context transient per token (QSA dense-lane chain).
    pub context_transient_bytes_per_token: u64,
    /// The planner's flat runtime transient reserve.
    pub flat_transient_bytes: u64,
    /// Model weight bytes (resident; used in refusal receipts and retry
    /// verdicts, never added to growth because the measured active includes
    /// them).
    pub weights_bytes: u64,
    /// The QSA/MTP auxiliary term per token.
    pub aux_bytes_per_token: u64,
    /// The MTP head's committed history per token.
    pub mtp_history_bytes_per_token: u64,
    /// The planner's KV quantization mode (`off` on this port).
    pub kv_quantization: String,
    /// Attention geometry for the quantized-KV working-copy bill.
    pub attention_shape: Option<AttentionShape>,
    /// One active forward's KV copy per token.
    pub attention_kv_copy_bytes_per_token: u64,
    /// Loaded block drafter weights plus ring (resident; holders only).
    pub block_drafter_bytes: u64,
    /// The part a contiguous cache keeps whatever the prompt's length (Gemma
    /// 4's sliding windows); 0 for Qwen4.
    pub resident_fixed_bytes: u64,
    /// What a prefill forward leaves for those windows; 0 for Qwen4.
    pub prefill_fixed_bytes: u64,
    /// A backend's own per-token resident width, when smaller than live.
    pub resident_bytes_per_token: Option<u64>,
}

impl AdmissionGeometry {
    /// Build the geometry from the startup memory plan (`_admission_geometry`
    /// for the lossless Qwen4 path).
    #[must_use]
    pub fn from_plan(plan: &MemoryPlan) -> Self {
        let kv_paged = plan.kv_bytes_per_token_effective;
        let kv_live = kv_paged.max(plan.kv_bytes_per_token);
        let aux = plan
            .aux_bytes_per_token
            .saturating_add(plan.mtp_history_bytes_per_token);
        Self {
            live_bytes_per_token: kv_live.saturating_add(aux),
            paged_bytes_per_token: kv_paged.saturating_add(aux),
            context_transient_bytes_per_token: plan.prefill_transient_bytes_per_token,
            flat_transient_bytes: if plan.runtime_transients_bytes > 0 {
                plan.runtime_transients_bytes
            } else {
                crate::memory_plan::RUNTIME_TRANSIENTS_BYTES
            },
            weights_bytes: plan.model_weights_bytes,
            aux_bytes_per_token: aux,
            mtp_history_bytes_per_token: plan.mtp_history_bytes_per_token,
            kv_quantization: plan.kv_quantization.clone(),
            attention_shape: None,
            attention_kv_copy_bytes_per_token: plan.attention_kv_copy_bytes_per_token,
            block_drafter_bytes: plan.block_drafter_bytes,
            resident_fixed_bytes: 0,
            prefill_fixed_bytes: 0,
            resident_bytes_per_token: None,
        }
    }

    /// Fill the attention shape from the pack's model geometry.
    #[must_use]
    pub fn with_model(mut self, model: Option<&ModelGeometry>) -> Self {
        self.attention_shape = model.and_then(|model| model.attention_shape);
        self
    }

    /// The width a contiguous cache keeps per token once decode runs.
    #[must_use]
    pub fn resident_width(&self) -> u64 {
        self.resident_bytes_per_token
            .unwrap_or(self.live_bytes_per_token)
    }
}

/// The cache layout a prefill runs (Python's `prefill_cache_layout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefillLayout {
    /// Contiguous dense decode for the whole prompt (the production Qwen4
    /// path at the 262,144-token window).
    ContiguousDenseDecode,
    /// Contiguous prefill followed by a repage into a paged cache.
    ContiguousThenRepage,
    /// Paged from the first token.
    Paged,
}

impl PrefillLayout {
    /// The Python name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ContiguousDenseDecode => "contiguous_dense_decode",
            Self::ContiguousThenRepage => "contiguous_then_repage",
            Self::Paged => "paged",
        }
    }

    /// The layout the auto rule picks for a prompt of `prompt_tokens`:
    /// `contiguous_then_repage` when the paged KV layout quantizes (off on
    /// this port), else `contiguous_dense_decode` while the prompt fits the
    /// dense decode ceiling, else `contiguous_then_repage`. The dense ceiling
    /// is Python's auto budget: 15% of RAM (capped by `--memory-budget`) over
    /// the dense KV bytes per token, bounded by the served window.
    #[must_use]
    pub fn auto(
        prompt_tokens: usize,
        kv_quantization: &str,
        total_ram_bytes: Option<u64>,
        kv_bytes_per_token: u64,
        requested_window: usize,
    ) -> Self {
        if !matches!(kv_quantization.to_ascii_lowercase().as_str(), "off" | "") {
            return Self::ContiguousThenRepage;
        }
        let dense_max = dense_decode_max_context(total_ram_bytes, kv_bytes_per_token, requested_window);
        if prompt_tokens > 0 && prompt_tokens as u64 <= dense_max {
            Self::ContiguousDenseDecode
        } else {
            Self::ContiguousThenRepage
        }
    }
}

/// Python's `_dense_decode_max_context` for the auto rule: a dense KV slab
/// capped at 15% of (budgeted) RAM, never past the served window. With
/// unknown RAM it returns the historical 131,072 ceiling.
#[must_use]
pub fn dense_decode_max_context(
    total_ram_bytes: Option<u64>,
    kv_bytes_per_token: u64,
    requested_window: usize,
) -> u64 {
    let bytes_per_token = kv_bytes_per_token.max(1);
    let budget = total_ram_bytes.unwrap_or(0);
    let raw = if budget > 0 {
        (u128::from(budget) * 15 / 100) / u128::from(bytes_per_token)
    } else {
        131_072
    };
    let mut ceiling = u64::try_from(raw).unwrap_or(u64::MAX);
    if requested_window > 0 {
        ceiling = ceiling.min(requested_window as u64);
    }
    ceiling.max(4096)
}

/// A leased paged cache's shape, for the growth bill of a lease-continuation
/// request. `None` for the contiguous-dense production path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseShape {
    /// Whether the leased cache is paged.
    pub paged: bool,
    /// Capacity in tokens, when paged.
    pub capacity_tokens: Option<u64>,
    /// Number of paged layers.
    pub paged_layers: u64,
    /// Block size in tokens.
    pub block_size: u64,
    /// Rows the decode working copy already holds.
    pub working_rows: u64,
}

/// The parameters of [`admission_growth`].
#[derive(Debug, Clone, PartialEq)]
pub struct GrowthParams {
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Tokens the restore reuses (a prefix of the prompt).
    pub reused_tokens: usize,
    /// Whether restoring the prefix copies it (clone / aliased lease).
    pub restore_copies_prefix: bool,
    /// The cache layout of this request.
    pub layout: PrefillLayout,
    /// The layout the restored source was banked in, when a lease extends it.
    pub source_layout: Option<PrefillLayout>,
    /// Answer rows priced at decode start when the cache is paged.
    pub output_tokens: usize,
    /// Whether decode's first write copies a banked prompt snapshot.
    pub publish: bool,
    /// The prefill forward's scratch bytes (the forward bill's peak).
    pub scratch_bytes: u64,
    /// A paged lease's shape.
    pub lease: Option<LeaseShape>,
    /// The context transient per token; `None` takes the geometry's.
    pub context_transient_bytes_per_token: Option<u64>,
    /// The chunk width this bill was priced for.
    pub prefill_chunk_tokens: Option<usize>,
    /// Rows verified at once (MTP depth + 1).
    pub verify_tokens: usize,
    /// The restored source's own fixed windows, when wider than this request's.
    pub restore_fixed_bytes: Option<u64>,
    /// The prompt publication's copy bytes (`one_copy.anchor_nbytes`).
    pub publish_bytes: Option<u64>,
    /// Answer-reserve rows `slack_rows` past the prompt (one-copy store).
    pub slack_rows: u64,
    /// A ring hook's measured leased bytes, when applicable.
    pub leased_ring_bytes: Option<u64>,
    /// Fixed new memory for arming a block-drafter ring not already resident.
    /// Default 0 (the loaded drafter's ring is in the measured active).
    pub drafter_ring_bytes: u64,
    /// Vision tower bytes this request loads (0 when already resident).
    pub vision_bytes: u64,
    /// Queued SSD persistence bytes the request adds (0 unless the caller
    /// knows a commit is queued; Python counts the bank's queued jobs in the
    /// measured holders instead).
    pub queued_persistence_bytes: u64,
    /// Any other fixed new-memory term.
    pub extra_fixed_bytes: u64,
}

impl Default for GrowthParams {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            reused_tokens: 0,
            restore_copies_prefix: true,
            layout: PrefillLayout::ContiguousDenseDecode,
            source_layout: None,
            output_tokens: 0,
            publish: false,
            scratch_bytes: 0,
            lease: None,
            context_transient_bytes_per_token: None,
            prefill_chunk_tokens: None,
            verify_tokens: 1,
            restore_fixed_bytes: None,
            publish_bytes: None,
            slack_rows: 0,
            leased_ring_bytes: None,
            drafter_ring_bytes: 0,
            vision_bytes: 0,
            queued_persistence_bytes: 0,
            extra_fixed_bytes: 0,
        }
    }
}

/// The growth model's receipt (`_admission_growth`'s returned mapping plus the
/// server's `chunk_bytes`, scratch and logits fields).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GrowthModel {
    /// Python's `layout`.
    pub layout: String,
    /// Python's `reused_tokens`.
    pub reused_tokens: usize,
    /// Python's `miss_tokens`.
    pub miss_tokens: usize,
    /// The copy a restore makes of its prefix (and fixed windows).
    pub restore_copy_bytes: u64,
    /// Rows the prefill writes: reuse copy, miss rows, fixed windows, slack.
    pub live_prefill_bytes: u64,
    /// The QSA context transient (zero for the itemized bill).
    pub context_transient_bytes: u64,
    /// The prefill forward's scratch and fixed bytes.
    pub scratch_bytes: u64,
    /// One active forward's KV copy (prefill).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub prefill_kv_copy_bytes: u64,
    /// One active forward's KV copy (decode).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub decode_kv_copy_bytes: u64,
    /// The paged copy a repage fills.
    pub repage_copy_bytes: u64,
    /// The paged answer reservation.
    pub output_reserve_bytes: u64,
    /// Decode's working copy beside quantized pages.
    pub quant_working_bytes: u64,
    /// The copy decode's first write makes of a banked prompt snapshot.
    pub publish_copy_bytes: u64,
    /// Answer-reserve rows allocated with the prompt.
    pub slack_bytes: u64,
    /// The transient of growing a leased paged cache layer by layer.
    pub lease_grow_transient_bytes: u64,
    /// Peak at the end of prefill.
    pub prefill_end_bytes: u64,
    /// Peak at the repage.
    pub repage_bytes: u64,
    /// Peak at the start of decode.
    pub decode_start_bytes: u64,
    /// `max(prefill_end, repage, decode_start)`.
    pub growth_bytes: u64,
    /// The forward bill's per-chunk reserve (`_admission_chunk_bytes`).
    pub chunk_bytes: u64,
    /// The chunk width the bill is for.
    pub prefill_chunk_tokens: Option<usize>,
    /// Rows the forward bill priced.
    pub scratch_rows: u64,
    /// Where the scratch bill came from (`qsa_itemized`, `geometry_measured`,
    /// ...).
    pub scratch_source: String,
    /// Fixed contributors folded into `prefill_end_bytes` (all zero unless
    /// supplied in [`GrowthParams`]).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub drafter_ring_bytes: u64,
    /// Vision tower bytes folded into `prefill_end_bytes`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub vision_bytes: u64,
    /// Queued SSD persistence bytes folded into `prefill_end_bytes`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub queued_persistence_bytes: u64,
    /// Other fixed bytes folded into `prefill_end_bytes`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub extra_fixed_bytes: u64,
    /// `prompt_scoring` for a scoring request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workload: Option<String>,
    /// Prompt-scoring logits rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits_rows: Option<usize>,
    /// Prompt-scoring logits bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits_bytes: Option<u64>,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// Python's `_admission_chunk_bytes`: one prefill forward's rows at full width
/// plus its scratch.
#[must_use]
pub fn admission_chunk_bytes(geometry: &AdmissionGeometry, rows: u64, scratch: u64) -> u64 {
    sat_mul(rows, geometry.live_bytes_per_token).saturating_add(scratch)
}

/// Python's `_prefill_last_chunk_rows`.
#[must_use]
pub fn prefill_last_chunk_rows(new_tokens: usize, width: Option<usize>) -> usize {
    let Some(width) = width else {
        return 0;
    };
    let body = new_tokens.saturating_sub(1);
    let width = width.max(1);
    if body > width { body % width } else { 0 }
}

/// Python's `prefill_max_coalesced_chunk_rows`: the widest span the engine's
/// tail-coalescing span plan may run for `new_tokens` at `width`. `width=None`
/// means the whole prompt in one forward. The spans are the engine's own
/// (`mtplx_bank::spans`), so the bill and the prefill agree.
#[must_use]
pub fn prefill_max_coalesced_chunk_rows(
    new_tokens: usize,
    width: Option<usize>,
    explicit_cap: bool,
) -> usize {
    let Some(width) = width else {
        return new_tokens.max(1);
    };
    let width = width.max(1);
    let body = new_tokens.saturating_sub(1);
    if body == 0 {
        return 1;
    }
    let prefill_width = mtplx_bank::spans::PrefillWidth {
        chunk: width,
        pinned: explicit_cap,
        coalesce: true,
    };
    let mut widest = 0;
    let mut start = 0;
    while start < body {
        let next = mtplx_bank::spans::next_end(start, body, prefill_width, |_| true);
        let end = next.end.min(body);
        if end <= start {
            break;
        }
        widest = widest.max(end - start);
        start = end;
    }
    widest.max(1)
}

/// The QSA itemized wide-prefill bill, Python's
/// `generation._qwen4_wide_prefill_need`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QsaWideNeed {
    /// Prompt KV bytes (at the geometry's per-token width, plus the MTP head
    /// cache when the head is loaded).
    pub kv_bytes: u64,
    /// The forward's own intermediates.
    pub forward_bytes: u64,
    /// The dense score plane (and indexer plane) below the sparse crossover.
    pub dense_attention_bytes: u64,
    /// The keys the last dense forward can see.
    pub dense_attention_keys: u64,
    /// The recurrent pre-conv streams pinned for the forward.
    pub pinned_stream_bytes: u64,
    /// The fixed anchor and slack bytes.
    pub fixed_bytes: u64,
    /// The scratch: `need - kv`.
    pub transient_bytes: u64,
    /// `max(at_last_dense_forward, at_last_forward) + pinned + fixed`.
    pub need_bytes: u64,
}

/// Python's `_qwen4_wide_prefill_need`.
#[must_use]
pub fn qwen4_wide_prefill_need(
    qsa: &QsaGeometry,
    policy: &ScratchPolicy,
    rows: u64,
    prompt_tokens: u64,
    per_token: u64,
    mtp_enabled: bool,
) -> QsaWideNeed {
    let rows = rows.max(1);
    let prompt_tokens = prompt_tokens;
    let mut per_token = per_token;
    if policy.flat_bill {
        let kv = sat_mul(prompt_tokens, per_token);
        let transient = sat_mul(WIDE_PREFILL_TRANSIENT_BYTES_PER_4096_ROWS, rows) / 4096;
        return QsaWideNeed {
            kv_bytes: kv,
            forward_bytes: 0,
            dense_attention_bytes: 0,
            dense_attention_keys: 0,
            pinned_stream_bytes: 0,
            fixed_bytes: 0,
            transient_bytes: transient,
            need_bytes: kv.saturating_add(transient),
        };
    }
    if mtp_enabled {
        // The draft head's own cache (one more layer of the same geometry)
        // and the committed history's hidden row.
        per_token = per_token
            .saturating_add(per_token / qsa.n_qsa.max(1))
            .saturating_add(sat_mul(2, qsa.hidden));
    }
    let kv = sat_mul(prompt_tokens, per_token);
    let forward = sat_mul(WIDE_PREFILL_FORWARD_BYTES_PER_ROW, rows);
    let keys = policy.dense_attention_keys(rows, prompt_tokens);
    let dense_rows = policy.billed_rows(rows);
    let dense = sat_mul(
        keys,
        sat_mul(sat_mul(2, qsa.heads), dense_rows)
            .saturating_add(sat_mul(WIDE_PREFILL_DENSE_INDEXER_BYTES_PER_ROW_KEY, rows)),
    );
    let at_last_dense_forward = sat_mul(keys, per_token)
        .saturating_add(dense)
        .saturating_add(forward / 2);
    let at_last_forward = kv.saturating_add(forward);
    let pinned = if policy.midloop_eval {
        0
    } else {
        sat_mul(qsa.pinned_bytes_per_row, rows)
    };
    let need = at_last_dense_forward
        .max(at_last_forward)
        .saturating_add(pinned)
        .saturating_add(WIDE_PREFILL_FIXED_BYTES);
    QsaWideNeed {
        kv_bytes: kv,
        forward_bytes: forward,
        dense_attention_bytes: dense,
        dense_attention_keys: keys,
        pinned_stream_bytes: pinned,
        fixed_bytes: WIDE_PREFILL_FIXED_BYTES,
        transient_bytes: need.saturating_sub(kv).max(1),
        need_bytes: need,
    }
}

/// Python's `_admission_scratch_bytes`: the prefill's working memory beyond
/// the KV it writes; never zero. Returns `(bytes, source)`.
///
/// The production generation path has the MTP head loaded, so this prices its
/// per-token cache in the QSA bill; prompt scoring's target-only bill calls
/// [`admission_scratch_bytes_mtp`] with `mtp_enabled = false`.
#[must_use]
pub fn admission_scratch_bytes(
    geometry: &AdmissionGeometry,
    model: Option<&ModelGeometry>,
    policy: &ScratchPolicy,
    rows: u64,
    prompt_tokens: u64,
) -> (u64, String) {
    let source = scratch_source_for(model);
    (
        admission_scratch_bytes_mtp(geometry, model, policy, rows, prompt_tokens, true),
        source.to_owned(),
    )
}

/// [`admission_scratch_bytes`] with the MTP-head flag the QSA bill prices.
#[must_use]
pub fn admission_scratch_bytes_mtp(
    geometry: &AdmissionGeometry,
    model: Option<&ModelGeometry>,
    policy: &ScratchPolicy,
    rows: u64,
    prompt_tokens: u64,
    mtp_enabled: bool,
) -> u64 {
    let rows = rows.max(1);
    if model.is_some_and(ModelGeometry::has_qsa_indexer) {
        if let Some(qsa) = model
            .filter(|model| model.has_prefill_geometry)
            .and_then(|model| model.qsa.as_ref())
        {
            return qwen4_wide_prefill_need(
                qsa,
                policy,
                rows,
                prompt_tokens.max(1),
                geometry.live_bytes_per_token,
                mtp_enabled,
            )
            .transient_bytes
            .max(1);
        }
        // A QSA indexer whose geometry could not be read: the flat wide bill.
        let flat = sat_mul(WIDE_PREFILL_TRANSIENT_BYTES_PER_4096_ROWS, rows) / 4096;
        return flat.max(1);
    }
    let flat = geometry.flat_transient_bytes;
    let flat_share = u64::try_from(
        u128::from(flat) * u128::from(rows) / u128::from(ADMISSION_FLAT_TRANSIENT_ROWS),
    )
    .unwrap_or(u64::MAX)
    .max(1);
    let Some(model) = model else {
        return flat_share;
    };
    if model.is_dense_family()
        && let Some(dense) = model.dense_prefill_bill(rows)
    {
        return dense.max(1);
    }
    let Some(row_bytes) = model.forward_row_bytes() else {
        return flat_share;
    };
    let per_row = sat_mul(ADMISSION_LIVE_LAYERS, row_bytes);
    let fixed = ADMISSION_FIXED_FLOOR_BYTES.max(
        flat.saturating_sub(sat_mul(per_row, ADMISSION_FLAT_TRANSIENT_ROWS)),
    );
    fixed
        .saturating_add(sat_mul(per_row, rows))
        .max(flat_share)
        .max(1)
}

/// Python's `_admission_context_transient_per_token`.
#[must_use]
pub fn admission_context_transient_per_token(
    geometry: &AdmissionGeometry,
    rows: u64,
    scratch_source: &str,
) -> u64 {
    if scratch_source == "qsa_itemized" || scratch_source == "qsa_flat_bill" {
        return 0;
    }
    let rows = rows.max(1);
    let total = u128::from(geometry.context_transient_bytes_per_token) * u128::from(rows);
    u64::try_from(total / u128::from(ADMISSION_PLANNER_TRANSIENT_ROWS)).unwrap_or(u64::MAX)
}

/// What a prefill forward bill holds: Python's `_prefill_forward_bill` result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardBill {
    /// The rows the billed forward runs.
    pub rows: u64,
    /// The full chunk's rows (after coalescing).
    pub full_rows: u64,
    /// The forward's scratch.
    pub scratch: u64,
    /// Where the scratch bill came from.
    pub source: String,
    /// `rows * live_bytes_per_token + scratch`.
    pub chunk_bytes: u64,
}

/// Python's `_prefill_forward_bill`: the costliest forward of a prefill of
/// `new_tokens` at `width` rows. A narrower last chunk can cost more than a
/// full one, and a coalesced tail can run wider than the width; all are
/// priced and the largest stands. `mtp_enabled` selects the QSA bill's draft
/// head charge.
#[must_use]
pub fn prefill_forward_bill(
    geometry: &AdmissionGeometry,
    model: Option<&ModelGeometry>,
    policy: &ScratchPolicy,
    new_tokens: usize,
    width: Option<usize>,
    prompt_tokens: usize,
    explicit_cap: bool,
    mtp_enabled: bool,
) -> ForwardBill {
    let priced = |rows: u64| -> (u64, String, u64) {
        let mut scratch = admission_scratch_bytes_mtp(
            geometry,
            model,
            policy,
            rows,
            prompt_tokens.max(1) as u64,
            mtp_enabled,
        );
        let mut source = scratch_source_for(model).to_owned();
        if source.starts_with("geometry_measured")
            && width.is_some_and(|width| (width as u64) < DENSE_PREFILL_FLAT_WIDTH)
        {
            // Under 1,024 rows a dense family's chunks also hold about a live
            // row per token of context.
            scratch = scratch.saturating_add(sat_mul(
                prompt_tokens.max(1) as u64,
                geometry.live_bytes_per_token,
            ));
            source.push_str("+context");
        }
        let chunk = admission_chunk_bytes(geometry, rows, scratch);
        (chunk, source, scratch)
    };
    let width_u64 = width.map(|width| width as u64);
    let full = match width_u64 {
        None => (new_tokens as u64).max(1),
        Some(width) => (new_tokens as u64).max(1).min(width),
    };
    let coalesced = prefill_max_coalesced_chunk_rows(new_tokens, width, explicit_cap) as u64;
    let effective_full = full.max(coalesced);
    let (mut best_chunk, mut best_source, mut best_scratch) = priced(effective_full);
    let mut best_rows = effective_full;
    if coalesced <= full {
        let last = prefill_last_chunk_rows(new_tokens, width) as u64;
        if last > 0 {
            let (chunk, source, scratch) = priced(last);
            if chunk > best_chunk {
                best_chunk = chunk;
                best_source = source;
                best_scratch = scratch;
                best_rows = last;
            }
        }
    }
    ForwardBill {
        rows: best_rows,
        full_rows: effective_full,
        scratch: best_scratch,
        source: best_source,
        chunk_bytes: best_chunk,
    }
}

/// The scratch source label for a model geometry.
fn scratch_source_for(model: Option<&ModelGeometry>) -> &'static str {
    match model {
        Some(model) if model.has_qsa_indexer() => {
            if model.has_prefill_geometry {
                "qsa_itemized"
            } else {
                "qsa_flat_bill"
            }
        }
        Some(model) if model.is_dense_family() => "geometry_measured",
        Some(model) if model.forward_row_bytes().is_some() => "geometry",
        _ => "flat_per_row",
    }
}

/// Python's `paged_grown_blocks`: what a paged cache grows to when
/// `required_tokens` do not fit.
#[must_use]
pub fn paged_grown_blocks(current_blocks: u64, required_tokens: u64, block_size: u64) -> u64 {
    let block_size = block_size.max(1);
    let current = current_blocks;
    let required = required_tokens.div_ceil(block_size);
    required.max((current * 3 + 1) / 2).max(current + 1)
}

/// Python's `paged_lease_capacity_after`: the capacity a leased paged cache
/// ends a prefill with. The dynamic-growth branch is an approximation of
/// `_dynamic_paged_num_blocks`: the required blocks rounded up by the
/// geometric rule (the paged KV lane is off on this port).
#[must_use]
pub fn paged_lease_capacity_after(
    capacity_tokens: u64,
    block_size: u64,
    prompt_tokens: u64,
    reserved_tokens: u64,
    repages: bool,
) -> u64 {
    let block_size = block_size.max(1);
    let mut capacity = capacity_tokens;
    if prompt_tokens > capacity {
        capacity = sat_mul(
            block_size,
            paged_grown_blocks(capacity / block_size, prompt_tokens, block_size),
        );
    }
    let dynamic = matches!(
        std::env::var("MTPLX_DYNAMIC_PAGED_KV")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    );
    if repages && dynamic {
        let wanted = sat_mul(
            block_size,
            paged_grown_blocks(0, reserved_tokens, block_size),
        );
        if wanted > capacity {
            capacity = sat_mul(
                block_size,
                paged_grown_blocks(capacity / block_size, wanted, block_size),
            );
        }
    }
    capacity
}

/// Python's `kv_quant_working_copy_peak_rows`.
#[must_use]
pub fn kv_quant_working_copy_peak_rows(
    existing_rows: u64,
    first_offset: u64,
    last_offset: u64,
    capacity_rows: u64,
    block_size: u64,
) -> u64 {
    let mut rows = existing_rows;
    let base = existing_rows;
    let capacity = capacity_rows;
    let last = last_offset;
    let mut offset = first_offset.max(1);
    let mut peak = 0;
    while offset <= last {
        if offset > rows {
            let grown = capacity.min(offset.max((rows * 3) / 2).max(block_size));
            if grown <= rows {
                break;
            }
            peak = peak.max(rows + grown - base);
            rows = grown;
        }
        offset = rows + 1;
    }
    peak
}

/// The quantized-KV working copy's bytes and detail. This port runs lossless
/// KV (`kv_quantization = "off"`), so the production path never reaches it;
/// the arithmetic keeps a q8 mirror's and a q4 head-major bank's growth for a
/// caller that enables quantized KV, with the q8 route priced as the dequant
/// mirror (the port has no q8 kernel route).
fn admission_quant_working(
    geometry: &AdmissionGeometry,
    bits: u64,
    prompt_tokens: u64,
    reused_tokens: u64,
    out_rows: u64,
    leased_paged: bool,
    repages: bool,
    capacity_tokens: u64,
    existing_rows: u64,
    block_size: u64,
    prefill_chunk_tokens: Option<usize>,
    verify_tokens: u64,
) -> (u64, Value) {
    let prompt = prompt_tokens;
    let reused = reused_tokens.min(prompt);
    let miss = prompt - reused;
    let aux_w = geometry.aux_bytes_per_token;
    let width = if bits == 8 {
        geometry.live_bytes_per_token.saturating_sub(aux_w)
    } else {
        geometry.paged_bytes_per_token.saturating_sub(aux_w)
    };
    let verify = verify_tokens.max(1);
    let chunk = match prefill_chunk_tokens {
        Some(width) if width > 0 => width as u64,
        _ => miss.max(1),
    };
    let reach = sat_mul(prompt, 1).saturating_add(out_rows);
    let body_q = if leased_paged {
        miss.saturating_sub(1).min(chunk)
    } else if repages {
        0
    } else {
        prompt.saturating_sub(1).min(chunk)
    };
    let route = if bits == 4 { "kernel" } else { "dequant" };
    let kernel_q = if bits == 8 { 4 } else { 0 };
    let prefill_offset: Option<u64> = if leased_paged {
        Some(sat_mul(reused, 1).saturating_add(body_q.max(1)))
    } else if repages {
        None
    } else {
        Some(body_q.max(1))
    };
    let (existing, first, last, builds);
    if bits == 4 {
        if route != "kernel" {
            return (
                0,
                json!({"route": route, "kernel_q_len": kernel_q, "builds": null, "rows": 0}),
            );
        }
        existing = existing_rows;
        first = prompt;
        last = reach;
        builds = "q4_head_major_bank";
    } else if route == "dequant" {
        existing = existing_rows;
        first = prefill_offset.unwrap_or(prompt.saturating_add(verify));
        last = reach;
        builds = "q8_bf16_mirror";
    } else {
        let prefill_declined = body_q > kernel_q;
        let decode_declined = verify > kernel_q;
        if !(prefill_declined || decode_declined) {
            return (
                0,
                json!({"route": route, "kernel_q_len": kernel_q, "builds": null, "rows": 0}),
            );
        }
        existing = 0;
        first = if prefill_declined && prefill_offset.is_some() {
            prefill_offset.unwrap_or(0)
        } else {
            prompt.saturating_add(verify)
        };
        last = if decode_declined {
            reach
        } else {
            prompt
        };
        builds = "q8_bf16_mirror";
    }
    let rows = kv_quant_working_copy_peak_rows(
        existing,
        first,
        last,
        capacity_tokens,
        block_size.max(1),
    );
    (
        sat_mul(rows, width),
        json!({
            "route": route, "kernel_q_len": kernel_q, "builds": builds,
            "rows": rows, "existing_rows": existing,
        }),
    )
}

/// Python's `_admission_growth`: new memory one request needs at its peak, on
/// top of what is measured.
///
/// The three moments (prefill end, repage, decode start) do not overlap, and
/// the largest is the request's growth. The full fixed contributors from
/// [`GrowthParams`] are folded into the prefill moment.
#[must_use]
pub fn admission_growth(
    geometry: &AdmissionGeometry,
    model: Option<&ModelGeometry>,
    policy: &ScratchPolicy,
    params: &GrowthParams,
    mtp_enabled: bool,
) -> GrowthModel {
    let _ = (model, policy, mtp_enabled);
    let p = params.prompt_tokens as u64;
    let r = (params.reused_tokens as u64).min(p);
    let m = p - r;
    let live_w = geometry.live_bytes_per_token;
    let paged_w = geometry.paged_bytes_per_token;
    let restore_rows = if params.restore_copies_prefix { r } else { 0 };
    let new_rows = restore_rows + m;
    let contiguous = matches!(
        params.layout,
        PrefillLayout::ContiguousDenseDecode | PrefillLayout::ContiguousThenRepage
    );
    let lease = if r > 0 && !params.restore_copies_prefix {
        params.lease.as_ref()
    } else {
        None
    };
    let leased_paged = match lease {
        Some(lease) => lease.paged,
        None => {
            r > 0
                && !params.restore_copies_prefix
                && params.source_layout == Some(PrefillLayout::ContiguousThenRepage)
        }
    };
    let repages = params.layout == PrefillLayout::ContiguousThenRepage && !leased_paged;
    let paged_live = repages || leased_paged || !contiguous;
    let out_rows = if paged_live {
        params.output_tokens as u64
    } else {
        0
    };
    let mut lease_transient = 0_u64;
    let mut lease_capacity_after = None;
    let mut restore_fixed = 0_u64;
    let row_width;
    let mut live_prefill;
    if leased_paged && lease.is_some_and(|lease| lease.capacity_tokens.is_some()) {
        let lease = lease.expect("checked");
        let aux_w = geometry.aux_bytes_per_token;
        let page_w = paged_w.saturating_sub(aux_w);
        let capacity = lease.capacity_tokens.unwrap_or(0);
        let after = paged_lease_capacity_after(
            capacity,
            lease.block_size,
            p,
            p.saturating_add(out_rows),
            repages,
        );
        lease_capacity_after = Some(after);
        let grown = after.saturating_sub(capacity);
        if grown > 0 {
            lease_transient = sat_mul(after, page_w) / lease.paged_layers.max(1);
        }
        row_width = paged_w;
        live_prefill = sat_mul(grown, page_w)
            .saturating_add(sat_mul(m.saturating_add(out_rows), aux_w));
        let _ = row_width;
    } else if contiguous && !leased_paged {
        row_width = geometry.resident_width();
        let restore_fixed_bytes = if restore_rows > 0 {
            let fixed = params
                .restore_fixed_bytes
                .unwrap_or(geometry.resident_fixed_bytes);
            restore_fixed = fixed;
            fixed
        } else {
            0
        };
        let held_fixed = if restore_rows > 0 {
            restore_fixed_bytes
        } else if m > 0 {
            geometry.prefill_fixed_bytes
        } else {
            0
        };
        live_prefill = sat_mul(restore_rows, row_width)
            .saturating_add(held_fixed)
            .saturating_add(sat_mul(m, live_w));
    } else {
        row_width = paged_w;
        restore_fixed = 0;
        live_prefill = sat_mul(new_rows.saturating_add(out_rows), paged_w);
    }
    let slack = if m > 0 {
        sat_mul(params.slack_rows, live_w)
    } else {
        0
    };
    live_prefill = live_prefill.saturating_add(slack);
    let transient_per_token = params
        .context_transient_bytes_per_token
        .unwrap_or(geometry.context_transient_bytes_per_token);
    let context_transient = if m > 0 {
        sat_mul(p, transient_per_token)
    } else {
        0
    };
    let kv_copy = if m > 0 {
        sat_mul(p, geometry.attention_kv_copy_bytes_per_token)
    } else {
        0
    };
    let scratch = params.scratch_bytes;
    let prefill_end = live_prefill
        .saturating_add(context_transient)
        .saturating_add(kv_copy)
        .saturating_add(scratch)
        .saturating_add(lease_transient)
        .saturating_add(params.drafter_ring_bytes)
        .saturating_add(params.vision_bytes)
        .saturating_add(params.queued_persistence_bytes)
        .saturating_add(params.extra_fixed_bytes);
    let paged_copy = if repages {
        sat_mul(p.saturating_add(out_rows), paged_w)
    } else {
        0
    };
    let repage = if repages {
        live_prefill.saturating_add(paged_copy)
    } else {
        0
    };
    let quant = geometry.kv_quantization.to_ascii_lowercase();
    let quantized = paged_live && matches!(quant.as_str(), "q4" | "q8");
    let mut quant_working = 0_u64;
    if quantized {
        let capacity = if leased_paged && lease_capacity_after.is_some() {
            lease_capacity_after.unwrap_or(0)
        } else if leased_paged {
            lease.and_then(|lease| lease.capacity_tokens).unwrap_or(0)
        } else {
            p.saturating_add(out_rows)
        };
        let existing_rows = if leased_paged {
            lease.map_or(0, |lease| lease.working_rows)
        } else {
            0
        };
        let block_size = lease.map_or(16, |lease| lease.block_size.max(1));
        let (bytes, _detail) = admission_quant_working(
            geometry,
            if quant == "q8" { 8 } else { 4 },
            p,
            r,
            out_rows,
            leased_paged,
            repages,
            capacity,
            existing_rows,
            block_size,
            params.prefill_chunk_tokens,
            params.verify_tokens.max(1) as u64,
        );
        quant_working = bytes;
    }
    let (live_decode, mut live_total) = if repages {
        (paged_copy.saturating_add(quant_working), paged_copy)
    } else if paged_live {
        (
            live_prefill.saturating_add(quant_working),
            sat_mul(p.saturating_add(out_rows), paged_w),
        )
    } else {
        let windows_after = if restore_rows > 0 {
            params
                .restore_fixed_bytes
                .unwrap_or(geometry.resident_fixed_bytes)
        } else {
            geometry.resident_fixed_bytes
        };
        (
            live_prefill,
            sat_mul(p, geometry.resident_width()).saturating_add(windows_after),
        )
    };
    if quantized {
        live_total = sat_mul(p, live_w);
    }
    let publish_copy = if !params.publish {
        0
    } else if let Some(bytes) = params.publish_bytes {
        bytes
    } else {
        live_total
    };
    let decode_kv_copy = if params.output_tokens > 0 {
        sat_mul(p, geometry.attention_kv_copy_bytes_per_token)
    } else {
        0
    };
    let decode_start = live_decode
        .saturating_add(publish_copy)
        .saturating_add(decode_kv_copy);
    let growth = prefill_end.max(repage).max(decode_start);
    GrowthModel {
        layout: params.layout.as_str().to_owned(),
        reused_tokens: r as usize,
        miss_tokens: m as usize,
        restore_copy_bytes: sat_mul(restore_rows, row_width).saturating_add(restore_fixed),
        live_prefill_bytes: live_prefill,
        context_transient_bytes: context_transient,
        prefill_kv_copy_bytes: kv_copy,
        decode_kv_copy_bytes: decode_kv_copy,
        scratch_bytes: scratch,
        repage_copy_bytes: paged_copy,
        output_reserve_bytes: sat_mul(out_rows, paged_w),
        quant_working_bytes: quant_working,
        publish_copy_bytes: publish_copy,
        slack_bytes: slack,
        lease_grow_transient_bytes: lease_transient,
        prefill_end_bytes: prefill_end,
        repage_bytes: repage,
        decode_start_bytes: decode_start,
        growth_bytes: growth,
        chunk_bytes: 0,
        prefill_chunk_tokens: params.prefill_chunk_tokens,
        scratch_rows: 0,
        scratch_source: String::new(),
        drafter_ring_bytes: params.drafter_ring_bytes,
        vision_bytes: params.vision_bytes,
        queued_persistence_bytes: params.queued_persistence_bytes,
        extra_fixed_bytes: params.extra_fixed_bytes,
        workload: None,
        logits_rows: None,
        logits_bytes: None,
    }
}

/// Python's `prompt_scoring_growth`: a fresh target cache and bounded logits;
/// no draft, publish, repage or decode.
#[must_use]
pub fn prompt_scoring_growth(
    geometry: &AdmissionGeometry,
    model: Option<&ModelGeometry>,
    policy: &ScratchPolicy,
    prompt_tokens: usize,
    width: Option<usize>,
    mtp_enabled: bool,
) -> GrowthModel {
    let _ = mtp_enabled;
    let mut adjusted = geometry.clone();
    let mut draft_bytes = geometry.mtp_history_bytes_per_token;
    if let Some(model) = model
        && let Some(qsa) = model.qsa.as_ref()
    {
        let dim = qsa.indexer_head_dim.max(1);
        let ratio = qsa.indexer_compress_ratio.max(1);
        draft_bytes = draft_bytes
            .saturating_add(sat_mul(dim, 2))
            .saturating_add(sat_mul(dim, 2) / ratio)
            .saturating_add(sat_mul(dim, 4) / ratio);
        if let Some(shape) = geometry.attention_shape {
            draft_bytes = draft_bytes.saturating_add(sat_mul(
                sat_mul(2, sat_mul(shape.kv_heads, shape.key_dim)),
                2,
            ));
        }
    }
    let draft_bytes = draft_bytes.min(geometry.aux_bytes_per_token);
    adjusted.live_bytes_per_token = adjusted.live_bytes_per_token.saturating_sub(draft_bytes);
    adjusted.paged_bytes_per_token = adjusted.paged_bytes_per_token.saturating_sub(draft_bytes);
    adjusted.aux_bytes_per_token = adjusted.aux_bytes_per_token.saturating_sub(draft_bytes);
    let rows = match width {
        Some(width) => (prompt_tokens as u64).min(width as u64).max(1),
        None => (prompt_tokens as u64).max(1),
    };
    let source = scratch_source_for(model).to_owned();
    let forward_scratch = admission_scratch_bytes_mtp(
        &adjusted,
        model,
        policy,
        rows,
        prompt_tokens as u64,
        false,
    );
    let logits_rows = rows.min(PROMPT_SCORING_CHUNK_ROWS as u64) as usize;
    let vocab = model.map_or(0, |model| model.vocab_size);
    let logits_bytes = sat_mul(sat_mul(logits_rows as u64, vocab), 4);
    let scratch = forward_scratch
        .saturating_add(logits_bytes)
        .max(sat_mul(3, logits_bytes));
    let context_transient =
        admission_context_transient_per_token(&adjusted, rows, &source);
    let params = GrowthParams {
        prompt_tokens,
        reused_tokens: 0,
        restore_copies_prefix: false,
        layout: PrefillLayout::ContiguousDenseDecode,
        source_layout: None,
        output_tokens: 0,
        publish: false,
        scratch_bytes: scratch,
        lease: None,
        context_transient_bytes_per_token: Some(context_transient),
        prefill_chunk_tokens: width,
        verify_tokens: 1,
        restore_fixed_bytes: None,
        publish_bytes: None,
        slack_rows: 0,
        leased_ring_bytes: None,
        drafter_ring_bytes: 0,
        vision_bytes: 0,
        queued_persistence_bytes: 0,
        extra_fixed_bytes: 0,
    };
    let mut model_out = admission_growth(&adjusted, model, policy, &params, false);
    model_out.workload = Some("prompt_scoring".to_owned());
    model_out.repage_bytes = 0;
    model_out.decode_start_bytes = 0;
    model_out.prefill_end_bytes = model_out
        .prefill_end_bytes
        .saturating_add(model_out.quant_working_bytes);
    model_out.growth_bytes = model_out.prefill_end_bytes;
    model_out.scratch_rows = rows;
    model_out.scratch_source = source;
    model_out.prefill_chunk_tokens = width;
    model_out.chunk_bytes = admission_chunk_bytes(&adjusted, rows, scratch);
    model_out.logits_rows = Some(logits_rows);
    model_out.logits_bytes = Some(logits_bytes);
    model_out
}

// ---------------------------------------------------------------------------
// Per-chunk prefill guard
// ---------------------------------------------------------------------------

/// The line the per-chunk guard crossed (`_PrefillSystemGuard._evaluate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardReason {
    /// The engine's active memory plus charged host overhang plus the chunk
    /// reserve is past the Metal limit.
    EngineLimit,
    /// Free pages fell under the abort floor while the compressor or swap grew
    /// fast since an earlier reading (`death_signature`).
    DeathSignature,
    /// macOS compressed past an eighth of RAM since the run of prefills began.
    CompressorRunaway,
    /// A quarter of RAM is compressed with free pages under the abort floor.
    CompressorFull,
    /// Free supply plus the allocator pool, less the chunk, is under the Mac's
    /// abort floor.
    UnderAbortFloor,
}

impl GuardReason {
    /// The Python reason name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EngineLimit => "engine_limit",
            Self::DeathSignature => "death_signature",
            Self::CompressorRunaway => "compressor_runaway",
            Self::CompressorFull => "compressor_full",
            Self::UnderAbortFloor => "under_abort_floor",
        }
    }
}

impl std::fmt::Display for GuardReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One reading of the engine and the Mac for the per-chunk guard. The server
/// computes the footprint floor (host overhang charged) and the bank's held
/// bytes; the guard compares them with the limit and the Mac's floors.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GuardReading {
    /// MLX active memory (arrays in use).
    pub allocator_active_bytes: u64,
    /// MLX allocator pool (recycled buffers).
    pub allocator_pool_bytes: u64,
    /// Host overhang past the seat's allowance (`_footprint_floor`'s charged
    /// bytes).
    pub host_overhang_charged_bytes: u64,
    /// The seat's host-memory allowance, for the receipt fields.
    pub host_allowance_bytes: u64,
    /// Process footprint, for the receipt.
    pub phys_footprint_bytes: Option<u64>,
    /// Raw host overhang beyond MLX's account, for `_settle`/receipt.
    pub host_overhang_bytes: Option<u64>,
    /// The kernel memory reading, when the Mac could be read.
    pub system: Option<SystemMemory>,
    /// Bytes the bank's durable entries hold.
    pub bank_bytes: u64,
    /// The part of `bank_bytes` a live request holds as a lease (counted as
    /// the request's own memory).
    pub bank_lease_bytes: u64,
    /// Bytes queued persistence still holds (a budget or supersede eviction
    /// keeps the encode).
    pub queued_persistence_bytes: u64,
}

impl GuardReading {
    /// What the request itself holds before its restore and prefill: MLX's
    /// active memory less the bank's durable entries and queued jobs.
    /// Python's `_PrefillSystemGuard._request_held`.
    #[must_use]
    pub fn request_held(&self) -> u64 {
        let held = self
            .bank_bytes
            .saturating_sub(self.bank_lease_bytes)
            .saturating_add(self.queued_persistence_bytes);
        self.allocator_active_bytes.saturating_sub(held)
    }

    /// The engine line's reading: active plus charged host overhang, and the
    /// pool separately (`engine_reading`).
    #[must_use]
    pub fn engine_reading(&self, limit_bytes: u64) -> Option<(u64, u64)> {
        if limit_bytes == 0 || self.allocator_active_bytes == 0 {
            return None;
        }
        Some((
            self.allocator_active_bytes
                .saturating_add(self.host_overhang_charged_bytes),
            limit_bytes,
        ))
    }
}

/// What the guard reserves and what it learned before the prefill.
#[derive(Debug, Clone, PartialEq)]
pub struct GuardConfig {
    /// The Metal allocator limit.
    pub limit_bytes: u64,
    /// `--allow-swap`: skip every line.
    pub allow_swap: bool,
    /// The costliest forward's rows and scratch, reserved before each chunk.
    pub chunk_reserve_bytes: u64,
    /// What the request still allocates once the forwards are done (repage,
    /// decode start's copies).
    pub after_prefill_reserve_bytes: u64,
    /// The rows a one-forward backend leaves resident, for the progress
    /// witness.
    pub forward_rows_bytes: Option<u64>,
    /// The restore copy the witness counts.
    pub restore_bytes: u64,
    /// The admission's price, to record growth past it.
    pub priced_growth_bytes: Option<u64>,
    /// Seconds between two readings on one request.
    pub check_interval_s: f64,
    /// The seat's host-memory allowance, so the engine's guard reading can
    /// compute the footprint floor (`_footprint_floor`) without the server's
    /// module state.
    pub host_allowance_bytes: u64,
}

impl GuardConfig {
    /// A config for a request whose prefill forwards cost
    /// `chunk_reserve_bytes`; the after-forward reserve defaults to it.
    #[must_use]
    pub fn new(limit_bytes: u64, chunk_reserve_bytes: u64) -> Self {
        Self {
            limit_bytes,
            allow_swap: false,
            chunk_reserve_bytes,
            after_prefill_reserve_bytes: chunk_reserve_bytes,
            forward_rows_bytes: None,
            restore_bytes: 0,
            priced_growth_bytes: None,
            check_interval_s: PREFILL_SYSTEM_CHECK_INTERVAL_S,
            host_allowance_bytes: 0,
        }
    }
}

/// What one guard check read and decided (`GuardVerdict` is internal to the
/// verdict; the server records the receipt).
#[derive(Debug, Clone)]
pub struct GuardVerdict {
    /// The line crossed, if any.
    pub reason: Option<GuardReason>,
    /// The reserve this check applied.
    pub reserve: u64,
    /// The engine's line reading (active + charged overhang), when the
    /// allocator could be read.
    pub engine: Option<u64>,
    /// The allocator pool.
    pub pool: u64,
    /// The Metal limit this verdict was evaluated against.
    pub limit: u64,
    /// The Mac reading.
    pub reading: Option<SystemMemory>,
    /// The earlier reading the death signature or runaway was measured from.
    pub base: Option<SystemMemory>,
    /// The Mac's abort floor.
    pub abort_floor: Option<u64>,
    /// `_footprint_floor`'s explanatory fields.
    pub fields: Map<String, Value>,
}

/// What the guard's one-time shed gave back. The server performs the shed
/// (clear the allocator pool, release idle bank state) and reports the bytes.
#[derive(Debug, Clone, Default)]
pub struct ShedOutcome {
    /// Bytes released from the bank / conversations.
    pub released_bytes: u64,
    /// The allocator pool's bytes handed back.
    pub pool_bytes: u64,
    /// The shed's own receipt fields (the guard adds `action`,
    /// `reason_before`, `request_continued` and `released_bytes`).
    pub receipt: Value,
}

/// The per-chunk prefill guard: Python's `_PrefillSystemGuard`.
///
/// Call [`PrefillGuard::check`] before each chunk with a closure that reads
/// the engine and the Mac, and a closure that performs the one-time shed.
/// `check` returns the tripped receipt when the chunk must not run.
#[derive(Debug)]
pub struct PrefillGuard {
    config: GuardConfig,
    chunk_reserve_bytes: u64,
    after_prefill_reserve_bytes: u64,
    forward_rows_bytes: Option<u64>,
    restore_bytes: u64,
    priced_growth_bytes: Option<u64>,
    prefill_done_by: Option<String>,
    tokens_done: Option<usize>,
    checks: u64,
    last_read_s: Option<f64>,
    window: ReadingWindow,
    episode: CompressorEpisode,
    baseline_reading: Option<SystemMemory>,
    last_reading: Option<SystemMemory>,
    steady_overhang: Option<u64>,
    base_held: Option<u64>,
    grew_now: Option<i64>,
    grew_max: Option<Map<String, Value>>,
    grew_past_price: Option<Map<String, Value>>,
    engine_margin_min: Option<Map<String, Value>>,
    free_min: Option<u64>,
    rate_5s_max: Option<f64>,
    episode_growth_max: Option<i64>,
    tripped: Option<Value>,
    shed: Option<Value>,
    footprint_settles: u64,
}

impl PrefillGuard {
    /// A guard for `config`, with no baseline yet. The first check sets the
    /// baseline; pass a reading to [`PrefillGuard::prime`] to measure growth
    /// from before the restore as Python does at construction.
    #[must_use]
    pub fn new(config: GuardConfig) -> Self {
        let chunk_reserve_bytes = config.chunk_reserve_bytes;
        let after_prefill_reserve_bytes = config.after_prefill_reserve_bytes;
        Self {
            chunk_reserve_bytes,
            after_prefill_reserve_bytes,
            forward_rows_bytes: config.forward_rows_bytes,
            restore_bytes: config.restore_bytes,
            priced_growth_bytes: config.priced_growth_bytes,
            config,
            prefill_done_by: None,
            tokens_done: None,
            checks: 0,
            last_read_s: None,
            window: ReadingWindow::new(10.0),
            episode: CompressorEpisode::default(),
            baseline_reading: None,
            last_reading: None,
            steady_overhang: None,
            base_held: None,
            grew_now: None,
            grew_max: None,
            grew_past_price: None,
            engine_margin_min: None,
            free_min: None,
            rate_5s_max: None,
            episode_growth_max: None,
            tripped: None,
            shed: None,
            footprint_settles: 0,
        }
    }

    /// Prime the guard with the reading taken before the restore and prefill:
    /// Python's constructor sets `base_held` and the steady overhang there.
    pub fn prime(&mut self, reading: &GuardReading) {
        self.base_held = Some(reading.request_held());
        if let Some(overhang) = reading.host_overhang_bytes {
            self.steady_overhang = Some(overhang);
        }
    }

    /// The seat's host-memory allowance the guard's readings use.
    #[must_use]
    pub fn host_allowance_bytes(&self) -> u64 {
        self.config.host_allowance_bytes
    }

    /// The chunk reserve the guard applies before the next chunk.
    #[must_use]
    pub fn chunk_reserve_bytes(&self) -> u64 {
        self.chunk_reserve_bytes
    }

    /// Change the chunk reserve (a width step-down hands the guard the
    /// narrower reserve).
    pub fn set_chunk_reserve_bytes(&mut self, reserve: u64) {
        self.chunk_reserve_bytes = reserve;
    }

    /// The request's prefill progress: its last chunk, or its end
    /// (`note_prefill_progress`).
    pub fn note_prefill_progress(&mut self, phase: &str, tokens_done: usize, tokens_total: usize) {
        if phase == "chunk" {
            self.tokens_done = Some(tokens_done);
        }
        if phase == "completed" || (phase == "chunk" && tokens_total > 0 && tokens_done >= tokens_total) {
            self.prefill_done_by.get_or_insert_with(|| "prefill_progress".to_owned());
        }
    }

    /// Mark the forwards done by the one-forward rows witness.
    pub fn mark_prefill_done(&mut self, by: &str) {
        self.prefill_done_by.get_or_insert_with(|| by.to_owned());
    }

    /// The tripped receipt, once a check has stopped the request.
    #[must_use]
    pub fn tripped(&self) -> Option<&Value> {
        self.tripped.as_ref()
    }

    /// What the one-time shed gave back.
    #[must_use]
    pub fn shed(&self) -> Option<&Value> {
        self.shed.as_ref()
    }

    /// The engines's reading: `(engine bytes, limit)`, or None without a
    /// limit or allocator reading (`engine_reading`).
    #[must_use]
    pub fn engine_reading(&self, reading: &GuardReading) -> Option<(u64, u64)> {
        reading.engine_reading(self.config.limit_bytes)
    }

    /// The trajectory the request receipt carries (`trajectory`).
    #[must_use]
    pub fn trajectory(&self) -> Option<Value> {
        let first = self.baseline_reading.as_ref()?;
        let last = self.last_reading.as_ref()?;
        let delta = |name: &str| -> Option<i64> {
            let a = field_i64(first, name)?;
            let b = field_i64(last, name)?;
            Some(b - a)
        };
        Some(json!({
            "checks": self.checks,
            "interval_s": round3(last.monotonic_s - first.monotonic_s),
            "compressor_start_bytes": first.compressor_bytes,
            "compressor_end_bytes": last.compressor_bytes,
            "compressor_growth_bytes": delta("compressor_bytes"),
            "compressor_growth_5s_max_bytes_per_s": self.rate_5s_max.map(|rate| rate as i64),
            "episode_growth_max_bytes": self.episode_growth_max,
            "free_min_bytes": self.free_min,
            "swap_growth_bytes": delta("swap_used_bytes"),
            "engine_margin_min": self.engine_margin_min,
            "request_grew_max": self.grew_max,
            "priced_growth_bytes": self.priced_growth_bytes,
            "grew_past_price": self.grew_past_price,
            "footprint_settles": self.footprint_settles,
        }))
    }

    fn reserve(&self) -> u64 {
        if self.prefill_done_by.is_some() {
            self.after_prefill_reserve_bytes
        } else {
            self.chunk_reserve_bytes
        }
    }

    fn evaluate(&mut self, reading: &GuardReading) -> GuardVerdict {
        let active = reading.allocator_active_bytes;
        let pool = reading.allocator_pool_bytes;
        let mut grown = None;
        if let Some(base) = self.base_held {
            let now = reading.request_held();
            let value = i64::try_from(now).unwrap_or(i64::MAX)
                - i64::try_from(base).unwrap_or(i64::MAX);
            grown = Some(value);
            self.grew_now = Some(value);
            if self
                .grew_max
                .as_ref()
                .and_then(|max| max.get("grew_bytes").and_then(Value::as_i64))
                .is_none_or(|max| value > max)
            {
                let mut max = Map::new();
                max.insert("grew_bytes".to_owned(), json!(value));
                max.insert("tokens_done".to_owned(), json!(self.tokens_done));
                max.insert("check".to_owned(), json!(self.checks));
                self.grew_max = Some(max);
            }
            if let Some(priced) = self.priced_growth_bytes
                && self.grew_past_price.is_none()
                && value > 0
                && value.saturating_sub(i64::try_from(priced).unwrap_or(i64::MAX))
                    > i64::try_from(PREFILL_GROWTH_OVER_PRICE_BYTES).unwrap_or(i64::MAX)
            {
                let mut past = Map::new();
                past.insert("action".to_owned(), json!("prefill_grew_past_price"));
                past.insert("grew_bytes".to_owned(), json!(value));
                past.insert("priced_growth_bytes".to_owned(), json!(priced));
                past.insert(
                    "over_bytes".to_owned(),
                    json!(value - i64::try_from(priced).unwrap_or(i64::MAX)),
                );
                past.insert("tokens_done".to_owned(), json!(self.tokens_done));
                past.insert("check".to_owned(), json!(self.checks));
                self.grew_past_price = Some(past);
            }
        }
        if self.prefill_done_by.is_none()
            && let (Some(forward_rows), Some(grown)) = (self.forward_rows_bytes, grown)
            && grown >= 0
        {
            let threshold = i64::try_from(self.restore_bytes)
                .unwrap_or(i64::MAX)
                .saturating_add(i64::try_from(forward_rows / 2).unwrap_or(i64::MAX));
            if grown >= threshold {
                self.prefill_done_by = Some("forward_rows_resident".to_owned());
            }
        }
        let reserve = self.reserve();
        let mut reason = None;
        let mut engine = None;
        let mut fields = Map::new();
        fields.insert(
            "phys_footprint_bytes".to_owned(),
            reading
                .phys_footprint_bytes
                .map_or(Value::Null, Value::from),
        );
        if let Some(overhang) = reading.host_overhang_bytes {
            fields.insert("host_overhang_bytes".to_owned(), json!(overhang));
            fields.insert(
                "host_allowance_bytes".to_owned(),
                json!(reading.host_allowance_bytes),
            );
            fields.insert(
                "host_overhang_charged_bytes".to_owned(),
                json!(reading.host_overhang_charged_bytes),
            );
        }
        if self.config.limit_bytes > 0 && active > 0 {
            let live = active
                .saturating_add(pool)
                .saturating_add(reading.host_overhang_charged_bytes);
            engine = Some(live.saturating_sub(pool));
            if engine.unwrap_or(0).saturating_add(reserve) > self.config.limit_bytes {
                reason = Some(GuardReason::EngineLimit);
            }
            if let Some(overhang) = reading.host_overhang_bytes
                && self.steady_overhang.is_none_or(|steady| overhang < steady)
            {
                self.steady_overhang = Some(overhang);
            }
        }
        let earlier = self.window.readings();
        let mut base = None;
        let mut abort_floor = None;
        if let Some(system) = reading.system.as_ref() {
            if self.baseline_reading.is_none() {
                self.baseline_reading = Some(system.clone());
            }
            self.window.add(Some(system));
            let episode_base = self.episode.note(Some(system));
            self.note_trajectory(system, &earlier, episode_base.as_ref());
            let (_shed_floor, floor) = reading_floors(system);
            abort_floor = Some(floor);
            if reason.is_none() {
                base = system_memory::thrashing_base(Some(system), &earlier);
                if base.is_some() {
                    reason = Some(GuardReason::DeathSignature);
                } else if system_memory::compressor_runaway(Some(system), episode_base.as_ref()) {
                    reason = Some(GuardReason::CompressorRunaway);
                    base = episode_base;
                } else if system_memory::compressor_full(Some(system), &earlier) {
                    reason = Some(GuardReason::CompressorFull);
                } else {
                    let supply = system
                        .available_bytes
                        .saturating_add(pool)
                        .saturating_sub(reserve);
                    if supply < floor {
                        reason = Some(GuardReason::UnderAbortFloor);
                    }
                }
            }
        }
        let verdict = GuardVerdict {
            reason,
            reserve,
            engine,
            pool,
            limit: self.config.limit_bytes,
            reading: reading.system.clone(),
            base,
            abort_floor,
            fields,
        };
        self.note_engine_margin(&verdict);
        verdict
    }

    fn note_trajectory(
        &mut self,
        reading: &SystemMemory,
        earlier: &[SystemMemory],
        episode_base: Option<&SystemMemory>,
    ) {
        self.last_reading = Some(reading.clone());
        if let Some(free) = reading.free_bytes {
            self.free_min = Some(self.free_min.map_or(free, |min| min.min(free)));
        }
        if let Some(compressor) = reading.compressor_bytes {
            if let Some(base) = episode_base.and_then(|base| base.compressor_bytes) {
                let grown = i64::try_from(compressor).unwrap_or(i64::MAX)
                    - i64::try_from(base).unwrap_or(i64::MAX);
                self.episode_growth_max = Some(self.episode_growth_max.map_or(grown, |max| max.max(grown)));
            }
            for base in earlier.iter().rev() {
                let Some(base_compressor) = base.compressor_bytes else {
                    continue;
                };
                let elapsed = reading.monotonic_s - base.monotonic_s;
                if elapsed >= 5.0 {
                    let rate = (compressor as i64 - base_compressor as i64) as f64 / elapsed;
                    self.rate_5s_max = Some(self.rate_5s_max.map_or(rate, |max| max.max(rate)));
                    break;
                }
            }
        }
    }

    fn note_engine_margin(&mut self, verdict: &GuardVerdict) {
        let (Some(engine), limit) = (verdict.engine, self.config.limit_bytes) else {
            return;
        };
        if limit == 0 {
            return;
        }
        let margin = limit
            .saturating_sub(engine)
            .saturating_sub(verdict.reserve);
        if self
            .engine_margin_min
            .as_ref()
            .and_then(|min| min.get("margin_bytes").and_then(Value::as_u64))
            .is_some_and(|min| margin >= min)
        {
            return;
        }
        let mut row = Map::new();
        row.insert("margin_bytes".to_owned(), json!(margin));
        row.insert("engine_bytes".to_owned(), json!(engine));
        row.insert("reserve_bytes".to_owned(), json!(verdict.reserve));
        row.insert("pool_bytes".to_owned(), json!(verdict.pool));
        row.insert("tokens_done".to_owned(), json!(self.tokens_done));
        row.insert(
            "after_prefill".to_owned(),
            json!(self.prefill_done_by.is_some()),
        );
        row.insert("check".to_owned(), json!(self.checks));
        self.engine_margin_min = Some(row);
    }

    /// One per-chunk check: Python's `_PrefillSystemGuard.__call__`.
    ///
    /// `read` reads the engine and the Mac now; `shed` is called at most once
    /// per request, when a line is first crossed, and gives reusable memory
    /// back before the request is refused. Returns the tripped receipt when
    /// the chunk must not run. `now_s` is the caller's monotonic seconds.
    pub fn check(
        &mut self,
        now_s: f64,
        read: &mut dyn FnMut() -> GuardReading,
        shed: &mut dyn FnMut(&GuardVerdict) -> ShedOutcome,
    ) -> Option<Value> {
        if self.tripped.is_some() {
            return self.tripped.clone();
        }
        if self.config.allow_swap {
            return None;
        }
        if let Some(last) = self.last_read_s
            && now_s - last < self.config.check_interval_s
        {
            return None;
        }
        self.last_read_s = Some(now_s);
        self.checks += 1;
        let reading = read();
        let mut verdict = self.evaluate(&reading);
        if verdict.reason.is_some() && self.shed.is_none() {
            let outcome = shed(&verdict);
            let mut receipt = Map::new();
            receipt.insert("action".to_owned(), json!("prefill_shed_before_abort"));
            receipt.insert(
                "reason_before".to_owned(),
                json!(verdict.reason.map(GuardReason::as_str)),
            );
            receipt.insert("pool_bytes".to_owned(), json!(verdict.pool));
            receipt.insert("released_bytes".to_owned(), json!(outcome.released_bytes));
            receipt.insert("released_sessions".to_owned(), json!([]));
            receipt.insert(
                "target_bytes".to_owned(),
                json!(shed_target(&verdict)),
            );
            if let Value::Object(extra) = outcome.receipt {
                for (key, value) in extra {
                    receipt.insert(key, value);
                }
            }
            let released = outcome.released_bytes.saturating_add(outcome.pool_bytes);
            if released > 0 {
                let after = read();
                verdict = self.evaluate(&after);
            }
            receipt.insert("request_continued".to_owned(), json!(verdict.reason.is_none()));
            let receipt_value = Value::Object(receipt);
            self.shed = Some(receipt_value);
        }
        let Some(reason) = verdict.reason else {
            return None;
        };
        if reason == GuardReason::CompressorRunaway {
            self.episode.restart(verdict.reading.as_ref());
        }
        let system = verdict.reading.as_ref();
        let base = verdict.base.as_ref();
        let mut tripped = Map::new();
        tripped.insert("action".to_owned(), json!("prefill_system_abort"));
        tripped.insert("reason".to_owned(), json!(reason.as_str()));
        tripped.insert("chunk_reserve_bytes".to_owned(), json!(verdict.reserve));
        tripped.insert(
            "reserve_after_prefill".to_owned(),
            json!(self.prefill_done_by.is_some()),
        );
        tripped.insert("prefill_done_by".to_owned(), json!(self.prefill_done_by));
        tripped.insert("engine_bytes".to_owned(), json!(verdict.engine));
        tripped.insert(
            "limit_bytes".to_owned(),
            json!((self.config.limit_bytes > 0).then_some(self.config.limit_bytes)),
        );
        for (key, value) in &verdict.fields {
            tripped.insert(key.clone(), value.clone());
        }
        tripped.insert("allocator_pool_bytes".to_owned(), json!(verdict.pool));
        tripped.insert(
            "system_available_bytes".to_owned(),
            json!(system.map(|reading| reading.available_bytes)),
        );
        tripped.insert(
            "system_free_bytes".to_owned(),
            json!(system.and_then(|reading| reading.free_bytes)),
        );
        tripped.insert("abort_floor_bytes".to_owned(), json!(verdict.abort_floor));
        tripped.insert(
            "system_memory".to_owned(),
            system.map_or(Value::Null, SystemMemory::to_json),
        );
        tripped.insert(
            "previous_system_memory".to_owned(),
            base.map_or(Value::Null, SystemMemory::to_json),
        );
        tripped.insert(
            "interval_s".to_owned(),
            json!(system
                .zip(base)
                .map(|(reading, base)| round3(reading.monotonic_s - base.monotonic_s))),
        );
        tripped.insert("checks".to_owned(), json!(self.checks));
        tripped.insert(
            "footprint_settles".to_owned(),
            json!(self.footprint_settles),
        );
        tripped.insert(
            "footprint_settle_last".to_owned(),
            Value::Null,
        );
        tripped.insert("shed_before_abort".to_owned(), self.shed.clone().unwrap_or(Value::Null));
        tripped.insert("request_grew_bytes".to_owned(), json!(self.grew_now));
        tripped.insert(
            "priced_growth_bytes".to_owned(),
            json!(self.priced_growth_bytes),
        );
        tripped.insert(
            "trajectory".to_owned(),
            self.trajectory().unwrap_or(Value::Null),
        );
        let value = Value::Object(tripped);
        self.tripped = Some(value.clone());
        Some(value)
    }
}

fn shed_target(verdict: &GuardVerdict) -> Option<u64> {
    match verdict.reason? {
        GuardReason::EngineLimit => {
            let engine = verdict.engine?;
            Some(
                engine
                    .saturating_add(verdict.reserve)
                    .saturating_sub(verdict.limit),
            )
        }
        GuardReason::UnderAbortFloor => {
            let reading = verdict.reading.as_ref()?;
            let floor = verdict.abort_floor?;
            Some(
                floor
                    .saturating_add(verdict.reserve)
                    .saturating_sub(reading.available_bytes)
                    .saturating_sub(verdict.pool),
            )
        }
        _ => None,
    }
}

fn field_i64(reading: &SystemMemory, name: &str) -> Option<i64> {
    match name {
        "compressor_bytes" => reading
            .compressor_bytes
            .and_then(|value| i64::try_from(value).ok()),
        "swap_used_bytes" => reading
            .swap_used_bytes
            .and_then(|value| i64::try_from(value).ok()),
        _ => None,
    }
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

// ---------------------------------------------------------------------------
// Answer room
// ---------------------------------------------------------------------------

/// The inputs of the answer-room bill (`_answer_room`).
#[derive(Debug, Clone, PartialEq)]
pub struct AnswerRoomInput {
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// The answer length the request asked for.
    pub max_new_tokens: usize,
    /// Speculative depth added to the answer rows.
    pub mtp_depth: usize,
    /// Bytes per token of the answer KV (the geometry's live width).
    pub live_bytes_per_token: u64,
    /// The served window in tokens.
    pub window_tokens: usize,
    /// The growth model's answer reserve (`slack_bytes`).
    pub slack_bytes: u64,
    /// The growth model's decode-start bytes.
    pub decode_start_bytes: u64,
    /// The engine's held bytes (active + charged overhang), and any stream
    /// reservations.
    pub engine_bytes: u64,
    /// Growth the other open streams may still take.
    pub reserved_for_streams_bytes: u64,
    /// The Metal limit.
    pub limit_bytes: u64,
    /// Bytes the session bank would give back for this answer.
    pub reclaimable_bytes: u64,
    /// Bytes per context token the fixed-M4 promotion re-materializes (0 for
    /// the contiguous-dense Rust lane).
    pub promotion_bytes_per_token: u64,
    /// QSA layers the promotion grows one at a time.
    pub qsa_layers: usize,
    /// `--allow-swap`.
    pub allow_swap: bool,
}

impl Default for AnswerRoomInput {
    fn default() -> Self {
        Self {
            prompt_tokens: 0,
            max_new_tokens: 0,
            mtp_depth: 0,
            live_bytes_per_token: 0,
            window_tokens: 0,
            slack_bytes: 0,
            decode_start_bytes: 0,
            engine_bytes: 0,
            reserved_for_streams_bytes: 0,
            limit_bytes: 0,
            reclaimable_bytes: 0,
            promotion_bytes_per_token: 0,
            qsa_layers: 0,
            allow_swap: false,
        }
    }
}

/// What the answer room decided.
#[derive(Debug, Clone, PartialEq)]
pub enum AnswerRoomOutcome {
    /// The whole answer fits.
    Fits,
    /// A shorter answer fits: run with `answer_token_cap`.
    Cap {
        /// The cap on answer tokens.
        answer_token_cap: usize,
        /// The receipt.
        receipt: Value,
    },
    /// Not even the answer floor fits: refuse before prefill.
    Refuse {
        /// The receipt.
        receipt: Value,
    },
}

/// Python's `_answer_room`: room for the whole answer, checked before the
/// prefill.
///
/// Unlike Python (which only runs it on the fixed-M4 one-copy lane), the
/// Rust port runs it on every request with a Metal limit: its contiguous
/// dense growth model prices the prompt and decode start, and the answer's
/// KV rows are priced here. `promotion_bytes_per_token = 0` leaves only the
/// answer rows. The streaming-company wait/refusal is the server's decision
/// from the receipt.
#[must_use]
pub fn answer_room(input: &AnswerRoomInput) -> AnswerRoomOutcome {
    if input.allow_swap || input.limit_bytes == 0 || input.live_bytes_per_token == 0 {
        return AnswerRoomOutcome::Fits;
    }
    let live_w = input.live_bytes_per_token;
    let depth = input.mtp_depth as u128;
    let requested = input.max_new_tokens as u128;
    let prompt = input.prompt_tokens as u128;
    let mut answer_rows = requested + depth;
    if input.window_tokens > 0 {
        answer_rows = answer_rows.min((input.window_tokens as u128).saturating_sub(prompt));
    }
    let slack_rows = u128::from(input.slack_bytes) / u128::from(live_w);
    let extra_rows = answer_rows.saturating_sub(slack_rows);
    if extra_rows == 0 {
        return AnswerRoomOutcome::Fits;
    }
    let layers = u128::try_from(input.qsa_layers.max(1)).unwrap_or(1);
    let transient = (prompt + answer_rows) * u128::from(input.promotion_bytes_per_token) / layers;
    let need = extra_rows * u128::from(live_w) + transient;
    let engine = u128::from(input.engine_bytes) + u128::from(input.reserved_for_streams_bytes);
    let line = u128::from(input.limit_bytes) * 97 / 100;
    let after_prefill = engine + u128::from(input.decode_start_bytes);
    let room = i128::try_from(line.saturating_sub(after_prefill)).unwrap_or(i128::MAX)
        + i128::try_from(input.reclaimable_bytes).unwrap_or(i128::MAX);
    let need_i = i128::try_from(need).unwrap_or(i128::MAX);
    if need_i <= room {
        return AnswerRoomOutcome::Fits;
    }
    let receipt = json!({
        "action": "answer_room",
        "prompt_tokens": input.prompt_tokens,
        "requested_answer_tokens": input.max_new_tokens,
        "window_tokens": (input.window_tokens > 0).then_some(input.window_tokens),
        "answer_rows": u64::try_from(answer_rows).unwrap_or(u64::MAX),
        "slack_rows": u64::try_from(slack_rows).unwrap_or(u64::MAX),
        "need_bytes": u64::try_from(need).unwrap_or(u64::MAX),
        "room_bytes": i64::try_from(room).unwrap_or(if room < 0 { i64::MIN } else { i64::MAX }),
        "reclaimable_bytes": input.reclaimable_bytes,
        "engine_bytes": input.engine_bytes,
        "after_prefill_bytes": u64::try_from(after_prefill).unwrap_or(u64::MAX),
        "line_bytes": u64::try_from(line).unwrap_or(u64::MAX),
        "limit_bytes": input.limit_bytes,
    });
    let cap: i128 = i128::try_from(slack_rows).unwrap_or(i128::MAX)
        + ((room - i128::try_from(transient).unwrap_or(i128::MAX))
            / i128::try_from(live_w).unwrap_or(1))
            .max(0)
        - i128::try_from(depth).unwrap_or(i128::MAX);
    let floor = requested.min(ANSWER_ROOM_FLOOR_TOKENS as u128);
    if cap >= i128::try_from(floor).unwrap_or(i128::MAX) {
        let cap = cap.min(i128::try_from(requested).unwrap_or(i128::MAX));
        let mut receipt = receipt;
        receipt["answer_token_cap"] = json!(u64::try_from(cap).unwrap_or(0));
        AnswerRoomOutcome::Cap {
            answer_token_cap: usize::try_from(cap).unwrap_or(0),
            receipt,
        }
    } else {
        let mut receipt = receipt;
        receipt["refused"] = json!(true);
        AnswerRoomOutcome::Refuse { receipt }
    }
}

/// Python's `_answer_room_refusal` message, returned as `(message, memory)`.
#[must_use]
pub fn answer_room_refusal_message(receipt: &Value) -> (String, Value) {
    let gib = GIB as f64;
    let need = receipt.get("need_bytes").and_then(Value::as_u64).unwrap_or(0);
    let room = receipt.get("room_bytes").and_then(Value::as_i64).unwrap_or(0);
    let short = (need as i128 - room as i128).max(0);
    let prompt = receipt
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let message = format!(
        "insufficient memory: this conversation ({prompt} tokens) leaves no room for an answer; \
         it needs about {:.1} GiB more than the engine can give it after releasing the other \
         conversations' caches. The request was refused before prefill. Start a new conversation, \
         or close other apps and try again.",
        short as f64 / gib
    );
    (message, receipt.clone())
}

// ---------------------------------------------------------------------------
// Queued and postcommit abort
// ---------------------------------------------------------------------------

/// Why a queued or postcommit check stopped a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbortReason {
    /// The client went away.
    ClientCancelled,
    /// The guard loop's sustained-critical pressure abort is armed.
    PressureAbort,
    /// The engine's active memory plus the chunk reserve is past its limit.
    EngineLimit,
    /// The Mac's free supply plus the pool, less the reserve, is under its
    /// abort floor.
    SystemAbortFloor,
}

impl AbortReason {
    /// The reason name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClientCancelled => "client_cancelled",
            Self::PressureAbort => "pressure_abort",
            Self::EngineLimit => "engine_limit",
            Self::SystemAbortFloor => "system_abort_floor",
        }
    }
}

/// The verdict of a queued or postcommit abort check.
#[derive(Debug, Clone, PartialEq)]
pub struct AbortVerdict {
    /// Why the request stopped.
    pub reason: AbortReason,
    /// The structured receipt the server records and answers with.
    pub receipt: Value,
}

/// The inputs of a queued/postcommit abort check.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AbortInput {
    /// The current engine/Mac reading.
    pub reading: GuardReading,
    /// What the request's next step reserves (its chunk or decode step).
    pub reserve_bytes: u64,
    /// The Metal limit.
    pub limit_bytes: u64,
    /// `--allow-swap` skips the memory lines.
    pub allow_swap: bool,
    /// The client went away.
    pub client_cancelled: bool,
    /// The sustained-critical pressure abort is armed.
    pub pressure_abort: bool,
}

/// No memory line crossed; only the client/pressure checks can stop it.
fn memory_abort_reason(input: &AbortInput) -> Option<AbortReason> {
    if input.allow_swap {
        return None;
    }
    if input.limit_bytes > 0
        && input.reading.allocator_active_bytes > 0
        && input
            .reading
            .allocator_active_bytes
            .saturating_add(input.reading.host_overhang_charged_bytes)
            .saturating_add(input.reserve_bytes)
            > input.limit_bytes
    {
        return Some(AbortReason::EngineLimit);
    }
    if let Some(system) = input.reading.system.as_ref() {
        let (_shed_floor, abort_floor) = reading_floors(system);
        let supply = system
            .available_bytes
            .saturating_add(input.reading.allocator_pool_bytes)
            .saturating_sub(input.reserve_bytes);
        if supply < abort_floor {
            return Some(AbortReason::SystemAbortFloor);
        }
    }
    None
}

fn abort_verdict(reason: AbortReason, input: &AbortInput, stage: &str) -> AbortVerdict {
    let reading = &input.reading;
    let mut receipt = Map::new();
    receipt.insert(
        "action".to_owned(),
        json!(format!("{stage}_abort")),
    );
    receipt.insert("reason".to_owned(), json!(reason.as_str()));
    receipt.insert("stage".to_owned(), json!(stage));
    receipt.insert("reserve_bytes".to_owned(), json!(input.reserve_bytes));
    receipt.insert("limit_bytes".to_owned(), json!(input.limit_bytes));
    receipt.insert(
        "engine_bytes".to_owned(),
        json!(reading
            .allocator_active_bytes
            .saturating_add(reading.host_overhang_charged_bytes)),
    );
    receipt.insert(
        "allocator_pool_bytes".to_owned(),
        json!(reading.allocator_pool_bytes),
    );
    receipt.insert(
        "system_available_bytes".to_owned(),
        json!(reading.system.as_ref().map(|system| system.available_bytes)),
    );
    receipt.insert(
        "system_free_bytes".to_owned(),
        json!(reading.system.as_ref().and_then(|system| system.free_bytes)),
    );
    receipt.insert("allow_swap".to_owned(), json!(input.allow_swap));
    AbortVerdict {
        reason,
        receipt: Value::Object(receipt),
    }
}

/// The queued abort check: whether a request waiting for a lane must stop
/// before it starts (Python's postcommit abort checks have no Rust
/// counterpart yet; this is the predicate an engine `drop_cancelled`/waiting
/// hook calls each step).
#[must_use]
pub fn queued_abort(input: &AbortInput) -> Option<AbortVerdict> {
    if input.client_cancelled {
        return Some(abort_verdict(AbortReason::ClientCancelled, input, "queued"));
    }
    if input.pressure_abort {
        return Some(abort_verdict(AbortReason::PressureAbort, input, "queued"));
    }
    memory_abort_reason(input).map(|reason| abort_verdict(reason, input, "queued"))
}

/// The postcommit abort check: whether a request already generating must stop
/// at its next step (the server's equivalent of Python's
/// `_check_postcommit_abort` reading the pressure flag, client cancellation
/// and the engine/Mac lines).
#[must_use]
pub fn postcommit_abort(input: &AbortInput) -> Option<AbortVerdict> {
    if input.client_cancelled {
        return Some(abort_verdict(AbortReason::ClientCancelled, input, "postcommit"));
    }
    if input.pressure_abort {
        return Some(abort_verdict(AbortReason::PressureAbort, input, "postcommit"));
    }
    memory_abort_reason(input).map(|reason| abort_verdict(reason, input, "postcommit"))
}

// ---------------------------------------------------------------------------
// MLX helpers the server's admission orchestrator calls
// ---------------------------------------------------------------------------

/// Give MLX's recycled-buffer pool back to the Mac; returns the bytes released
/// and the pool's bytes before the clear. Python's `_release_allocator_pool`
/// without the footprint settle wait.
///
/// # Errors
///
/// Fails when MLX's cache-memory reading or `clear_cache` fails.
pub fn release_allocator_pool() -> Result<(u64, u64), String> {
    let pool = u64::try_from(
        mtplx_mlx::mlx_rs::memory::cache_memory().map_err(|error| error.to_string())?,
    )
    .unwrap_or(0);
    if pool == 0 {
        return Ok((pool, 0));
    }
    mtplx_mlx::mlx_rs::memory::clear_cache().map_err(|error| error.to_string())?;
    let after = u64::try_from(
        mtplx_mlx::mlx_rs::memory::cache_memory().map_err(|error| error.to_string())?,
    )
    .unwrap_or(0);
    Ok((pool, pool.saturating_sub(after)))
}

/// Read the current engine/Mac reading, with the host allowance and footprint
/// floor applied. `allowance_bytes` is the server's seat allowance (it reads
/// the override); `bank` fields come from the session bank's report.
#[must_use]
pub fn read_guard_reading(
    allowance_bytes: u64,
    bank_bytes: u64,
    bank_lease_bytes: u64,
    queued_persistence_bytes: u64,
) -> GuardReading {
    let active = mtplx_mlx::mlx_rs::memory::active_memory()
        .ok()
        .and_then(|value| u64::try_from(value).ok())
        .unwrap_or(0);
    let pool = mtplx_mlx::mlx_rs::memory::cache_memory()
        .ok()
        .and_then(|value| u64::try_from(value).ok())
        .unwrap_or(0);
    let footprint = mtplx_thermal::os_memory::phys_footprint_bytes(None);
    let (_evaluated, overhang, charged) =
        footprint_floor(active.saturating_add(pool), footprint, allowance_bytes);
    GuardReading {
        allocator_active_bytes: active,
        allocator_pool_bytes: pool,
        host_overhang_charged_bytes: charged.unwrap_or(0),
        host_allowance_bytes: allowance_bytes,
        phys_footprint_bytes: footprint,
        host_overhang_bytes: overhang,
        system: mtplx_thermal::system_memory::read_system_memory(),
        bank_bytes,
        bank_lease_bytes,
        queued_persistence_bytes,
    }
}

/// The message and memory detail of a per-chunk prefill abort, Python's
/// `_prefill_system_abort_exception` body (`returns (message, memory)`).
#[must_use]
pub fn prefill_system_abort_message(tripped: &Value) -> (String, Value) {
    let available = tripped
        .get("system_available_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let pool = tripped
        .get("allocator_pool_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let floor = tripped
        .get("abort_floor_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reserve = tripped
        .get("chunk_reserve_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reason = tripped
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or("under_abort_floor");
    let cause = match reason {
        "engine_limit" => format!(
            "the engine held {} and its next prefill chunk needs {}, past its {} limit",
            gib_text(
                tripped
                    .get("engine_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ),
            gib_text(reserve),
            gib_text(
                tripped
                    .get("limit_bytes")
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
            ),
        ),
        "compressor_runaway" => {
            let current = tripped.get("system_memory").cloned().unwrap_or(Value::Null);
            let before = tripped
                .get("previous_system_memory")
                .cloned()
                .unwrap_or(Value::Null);
            let grown = current
                .get("compressor_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0)
                .saturating_sub(
                    before
                        .get("compressor_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0),
                );
            format!(
                "macOS compressed {} more of other apps' memory over the last {} s of prefills",
                gib_text(grown),
                tripped
                    .get("interval_s")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
            )
        }
        "compressor_full" => {
            let current = tripped.get("system_memory").cloned().unwrap_or(Value::Null);
            let total = current
                .get("total_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            format!(
                "macOS already holds {} of other apps' memory compressed (the line is {}) with \
                 free pages at {}, under the {} floor",
                gib_text(
                    current
                        .get("compressor_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                ),
                gib_text(system_memory::compressor_full_bytes(total)),
                gib_text(
                    tripped
                        .get("system_free_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                ),
                gib_text(floor),
            )
        }
        "death_signature" => {
            let current = tripped.get("system_memory").cloned().unwrap_or(Value::Null);
            let before = tripped
                .get("previous_system_memory")
                .cloned()
                .unwrap_or(Value::Null);
            let mut grew = Vec::new();
            if let (Some(now), Some(then)) = (
                current.get("compressor_bytes").and_then(Value::as_u64),
                before.get("compressor_bytes").and_then(Value::as_u64),
            ) {
                grew.push(format!(
                    "the compressor grew {}",
                    gib_text(now.saturating_sub(then))
                ));
            }
            if let (Some(now), Some(then)) = (
                current.get("swap_used_bytes").and_then(Value::as_u64),
                before.get("swap_used_bytes").and_then(Value::as_u64),
            ) && now > then
            {
                grew.push(format!("swap grew {}", gib_text(now - then)));
            }
            format!(
                "free pages fell to {} under the {} floor while {} in {} s",
                gib_text(
                    tripped
                        .get("system_free_bytes")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                ),
                gib_text(floor),
                if grew.is_empty() {
                    "the Mac started compressing".to_owned()
                } else {
                    grew.join(" and ")
                },
                tripped
                    .get("interval_s")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
            )
        }
        _ => format!(
            "{} was left free and reclaimable and the next prefill chunk needs {}, which would \
             leave less than the {} floor",
            gib_text(available.saturating_add(pool)),
            gib_text(reserve),
            gib_text(floor),
        ),
    };
    let message = if reason == "engine_limit" {
        let shed = tripped.get("shed_before_abort").cloned().unwrap_or(Value::Null);
        let released = shed
            .get("released_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let gave_back = if released > 0 {
            format!(
                "after giving back {} of saved conversation state",
                gib_text(released)
            )
        } else {
            "after finding nothing else it could give back".to_owned()
        };
        format!(
            "insufficient memory: this request needs more memory than the engine may use ({cause}). \
             The prefill stopped before that chunk, {gave_back}. The engine is still running. A \
             retry is priced again before it starts, so it either fits or is refused at once; a new \
             chat or a shorter prompt needs less."
        )
    } else {
        format!(
            "insufficient memory: the Mac ran out of memory it can hand out without compressing \
             during this prefill ({cause}). The prefill stopped before its next chunk; the engine \
             shed its caches and stays up. A retry can succeed once other apps give memory back: \
             close some apps and try again, or shorten the prompt."
        )
    };
    let mut memory = tripped.as_object().cloned().unwrap_or_default();
    memory.insert("retry_can_succeed".to_owned(), json!(true));
    memory.insert(
        "retry_when".to_owned(),
        json!(if reason == "engine_limit" {
            "after_background_work_finishes"
        } else {
            "after_other_apps_free_memory"
        }),
    );
    (message, Value::Object(memory))
}

/// Admission refusal retry sentences, Python's `_RETRY_SENTENCES`.
pub const RETRY_SENTENCES: [(&str, &str); 8] = [
    (
        "after_in_flight_requests_finish",
        "A retry can succeed once the requests in flight finish and give their memory back.",
    ),
    (
        "after_background_work_finishes",
        "A retry can succeed once the requests in flight finish and the engine's queued SSD \
         writes run, which gives their memory back.",
    ),
    (
        "after_host_memory_returns",
        "A retry is unlikely to succeed until the engine's memory outside MLX comes down: it is \
         past its allowance. It shrinks as queued SSD writes finish, and restarting the engine \
         returns all of it.",
    ),
    (
        "never_at_this_limit",
        "A retry cannot succeed at this memory limit: the model's weights plus this prompt alone \
         exceed it. Shorten the prompt or start a new conversation.",
    ),
    (
        "not_without_a_shorter_prompt",
        "A retry cannot succeed as is: what the engine still holds is the model, the cached state \
         this prompt restores from, and requests in flight, and none of it can go without making \
         this prompt larger or stopping another request. Shorten the prompt, start a new \
         conversation, or use q8 KV quantization.",
    ),
    (
        "after_other_apps_free_memory",
        "A retry can succeed once other apps give memory back: close some apps and try again, or \
         shorten the prompt.",
    ),
    (
        "after_the_conversation_cache_reaches_ssd",
        "A retry can succeed in a few seconds: this conversation's cached context is being written \
         to the SSD cache, and once it is on disk the engine moves it out of memory instead of \
         deleting it.",
    ),
    (
        "not_while_the_conversation_stays_in_memory",
        "A retry cannot succeed as is: this conversation's cached context cannot move to the SSD \
         cache (it is off, full, or did not take it), and the engine keeps it rather than delete \
         it. Free disk space for the SSD cache, start a new conversation, or raise the memory \
         limit.",
    ),
];

/// The retry sentence for a verdict's `retry_when`.
#[must_use]
pub fn retry_sentence(when: &str) -> Option<&'static str> {
    RETRY_SENTENCES
        .iter()
        .find(|(key, _)| *key == when)
        .map(|(_, sentence)| *sentence)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRODUCTION_RAM: u64 = 137_438_953_472;
    const PRODUCTION_LIMIT: u64 = 96_636_764_160;
    const PRODUCTION_WEIGHTS: u64 = 25_487_067_249;
    const PRODUCTION_KV: u64 = 20_480;
    const PRODUCTION_AUX: u64 = 6_976;
    const PRODUCTION_DRAFTER: u64 = 488_131_072;

    fn production_plan() -> MemoryPlan {
        MemoryPlan {
            available: true,
            total_ram_bytes: PRODUCTION_RAM,
            usable_bytes: PRODUCTION_LIMIT,
            model_weights_bytes: PRODUCTION_WEIGHTS,
            kv_bytes_per_token: PRODUCTION_KV,
            kv_bytes_per_token_effective: PRODUCTION_KV,
            aux_bytes_per_token: PRODUCTION_AUX,
            mtp_history_bytes_per_token: 0,
            block_drafter_bytes: PRODUCTION_DRAFTER,
            prefill_transient_bytes_per_token: 0,
            runtime_transients_bytes: 3_221_225_472,
            context_window_resolved: 262_144,
            context_window_fit: 1_048_576,
            bank_idle_max_bytes: 51_539_607_552,
            ..MemoryPlan::default()
        }
    }

    fn production_model() -> ModelGeometry {
        ModelGeometry::from_json(&json!({
            "text_config": {
                "hidden_size": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "moe_intermediate_size": 512,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "shared_expert_intermediate_size": 512,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "hc_count": 4,
                "ple_layer_ids": [2],
                "layer_types": [
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention",
                    "linear_attention","linear_attention","linear_attention","full_attention"
                ],
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_compress_ratio": 4,
                "vocab_size": 248320,
                "max_position_embeddings": 1048576
            }
        }))
        .expect("the production config parses")
    }

    fn policy() -> ScratchPolicy {
        ScratchPolicy::default()
    }

    #[test]
    fn production_geometry_matches_the_live_memory_plan() {
        let geometry = AdmissionGeometry::from_plan(&production_plan()).with_model(Some(&production_model()));
        assert_eq!(geometry.live_bytes_per_token, 27_456);
        assert_eq!(geometry.paged_bytes_per_token, 27_456);
        assert_eq!(geometry.aux_bytes_per_token, 6_976);
        assert_eq!(geometry.weights_bytes, 25_487_067_249);
        assert_eq!(geometry.flat_transient_bytes, 3_221_225_472);
        assert_eq!(geometry.block_drafter_bytes, 488_131_072);
        assert_eq!(geometry.resident_width(), 27_456);
        let shape = geometry.attention_shape.expect("shape");
        assert_eq!(shape.query_heads, 16);
        assert_eq!(shape.kv_heads, 2);
        assert_eq!(shape.key_dim, 256);
    }

    #[test]
    fn qsa_geometry_reads_the_production_layer_types() {
        let model = production_model();
        let qsa = model.qsa.as_ref().expect("QSA geometry");
        assert!(model.has_prefill_geometry);
        assert_eq!(qsa.n_qsa, 10);
        assert_eq!(qsa.n_gdn, 30);
        assert_eq!(qsa.heads, 16);
        assert_eq!(qsa.hidden, 2048);
        // 2 * (30 * 8192 + 1 * 8192)
        assert_eq!(qsa.pinned_bytes_per_row, 507_904);
        assert_eq!(model.qsa_layer_count(), 10);
    }

    #[test]
    fn dense_row_slices_bill_the_tallest_slice_plus_one() {
        let policy = policy();
        assert_eq!(policy.billed_rows(512), 512);
        assert_eq!(policy.billed_rows(2048), 2048);
        assert_eq!(policy.billed_rows(4096), 2048);
        assert_eq!(policy.billed_rows(3072), 2048);
        let none = ScratchPolicy {
            dense_slice_rows: None,
            ..policy
        };
        assert_eq!(none.billed_rows(4096), 4096);
    }

    #[test]
    fn wide_prefill_need_matches_the_production_arithmetic() {
        let model = production_model();
        let qsa = model.qsa.as_ref().unwrap();
        let policy = policy();
        let geometry = AdmissionGeometry::from_plan(&production_plan()).with_model(Some(&model));
        // 8K prompt at the 2,048-row plan, with the MTP head loaded.
        let bill = qwen4_wide_prefill_need(qsa, &policy, 2048, 8192, geometry.live_bytes_per_token, true);
        assert_eq!(bill.dense_attention_keys, 6144);
        assert_eq!(bill.forward_bytes, 1_073_741_824);
        assert_eq!(bill.dense_attention_bytes, 490_733_568);
        assert_eq!(bill.pinned_stream_bytes, 1_040_187_392);
        assert_eq!(bill.need_bytes, 3_468_632_064);
        assert_eq!(bill.transient_bytes, 3_187_671_040);
        // The 4,096-row rung is about 2.1 GiB more expensive.
        let wide = qwen4_wide_prefill_need(qsa, &policy, 4096, 8192, geometry.live_bytes_per_token, true);
        assert_eq!(wide.dense_attention_keys, 8192);
        assert_eq!(wide.dense_attention_bytes, 771_751_936);
        assert_eq!(wide.pinned_stream_bytes, 2_080_374_784);
        assert_eq!(wide.need_bytes, 5_582_561_280);
        assert_eq!(wide.transient_bytes, 5_301_600_256);
        // At 8K the last forward dominates, so the MTP head charge does not
        // change the scratch; it enters the dense moment on longer prompts.
        let target_only = qwen4_wide_prefill_need(qsa, &policy, 2048, 8192, geometry.live_bytes_per_token, false);
        assert_eq!(target_only.transient_bytes, bill.transient_bytes);
        // On long prompts the KV term dominates both moments and the same
        // forward/pinned/fixed bytes remain.
        let long_with_mtp = qwen4_wide_prefill_need(qsa, &policy, 2048, 131_072, geometry.live_bytes_per_token, true);
        let long_target = qwen4_wide_prefill_need(qsa, &policy, 2048, 131_072, geometry.live_bytes_per_token, false);
        assert_eq!(long_with_mtp.transient_bytes, long_target.transient_bytes);
        assert!(long_with_mtp.kv_bytes > bill.kv_bytes);
    }

    #[test]
    fn scratch_source_is_qsa_itemized_and_never_zero() {
        let model = production_model();
        let geometry = AdmissionGeometry::from_plan(&production_plan()).with_model(Some(&model));
        let (scratch, source) = admission_scratch_bytes(&geometry, Some(&model), &policy(), 2048, 8192);
        assert_eq!(scratch, 3_187_671_040);
        assert_eq!(source, "qsa_itemized");
        let (scratch, source) = admission_scratch_bytes(&geometry, Some(&model), &policy(), 1, 1);
        assert!(scratch > 0);
        assert_eq!(source, "qsa_itemized");
        // A dense family gets the measured MLP bill; an unreadable config the
        // flat per-row share.
        let dense = ModelGeometry::from_json(&json!({
            "text_config": {"hidden_size": 5120, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256, "intermediate_size": 17408,
                "layer_types": ["full_attention"], "vocab_size": 248320}
        }))
        .unwrap();
        let (scratch, source) = admission_scratch_bytes(&geometry, Some(&dense), &policy(), 2048, 4096);
        assert_eq!(source, "geometry_measured");
        assert_eq!(scratch, dense.dense_prefill_bill(2048).unwrap());
        let (scratch, source) = admission_scratch_bytes(&geometry, None, &policy(), 2048, 4096);
        assert_eq!(source, "flat_per_row");
        assert_eq!(scratch, 3_221_225_472);
    }

    #[test]
    fn forward_bill_prices_the_costliest_forward_and_narrow_tail() {
        let model = production_model();
        let geometry = AdmissionGeometry::from_plan(&production_plan()).with_model(Some(&model));
        // The last, narrower chunk of the 8,192-token forward is 2,047 rows,
        // and its 2,047-row key floor (the wide crossover starts at 2,048)
        // makes it costlier than a full chunk: the bill takes it, as Python's
        // `_prefill_forward_bill` does.
        let bill = prefill_forward_bill(&geometry, Some(&model), &policy(), 8192, Some(2048), 8192, false, true);
        assert_eq!(bill.full_rows, 2048);
        assert_eq!(bill.rows, 2047);
        assert_eq!(bill.scratch, 3_304_022_016);
        assert_eq!(bill.chunk_bytes, 2047 * 27_456 + 3_304_022_016);
        // A single-token prompt at 2,048 rows is one 1-row forward.
        let tiny = prefill_forward_bill(&geometry, Some(&model), &policy(), 1, Some(2048), 1, false, true);
        assert_eq!(tiny.rows, 1);
        // The wide rung costs more per forward.
        let wide = prefill_forward_bill(&geometry, Some(&model), &policy(), 8192, Some(4096), 8192, true, true);
        assert_eq!(wide.full_rows, 4096);
        assert_eq!(wide.rows, 4096);
        assert_eq!(wide.scratch, 5_301_600_256);
        assert!(wide.chunk_bytes > bill.chunk_bytes);
    }

    #[test]
    fn cold_8k_growth_is_the_prefill_bill() {
        let model = production_model();
        let geometry = AdmissionGeometry::from_plan(&production_plan()).with_model(Some(&model));
        let forward = prefill_forward_bill(&geometry, Some(&model), &policy(), 8192, Some(2048), 8192, false, true);
        let params = GrowthParams {
            prompt_tokens: 8192,
            reused_tokens: 0,
            restore_copies_prefix: true,
            layout: PrefillLayout::ContiguousDenseDecode,
            scratch_bytes: forward.scratch,
            prefill_chunk_tokens: Some(2048),
            ..GrowthParams::default()
        };
        let growth = admission_growth(&geometry, Some(&model), &policy(), &params, true);
        assert_eq!(growth.miss_tokens, 8192);
        assert_eq!(growth.live_prefill_bytes, 8192 * 27_456);
        assert_eq!(growth.scratch_bytes, 3_304_022_016);
        assert_eq!(growth.prefill_end_bytes, 8192 * 27_456 + 3_304_022_016);
        assert_eq!(growth.decode_start_bytes, 8192 * 27_456);
        assert_eq!(growth.growth_bytes, growth.prefill_end_bytes);
        assert_eq!(growth.growth_bytes, 3_528_941_568);
        assert_eq!(growth.layout, "contiguous_dense_decode");
    }

    #[test]
    fn a_clone_restore_charges_a_second_copy_of_the_reused_prefix() {
        let model = production_model();
        let geometry = AdmissionGeometry::from_plan(&production_plan()).with_model(Some(&model));
        let params = GrowthParams {
            prompt_tokens: 8192,
            reused_tokens: 4096,
            restore_copies_prefix: true,
            layout: PrefillLayout::ContiguousDenseDecode,
            scratch_bytes: 1_000_000,
            ..GrowthParams::default()
        };
        let growth = admission_growth(&geometry, Some(&model), &policy(), &params, true);
        assert_eq!(growth.reused_tokens, 4096);
        assert_eq!(growth.miss_tokens, 4096);
        assert_eq!(growth.restore_copy_bytes, 4096 * 27_456);
        // The prefill writes the reused prefix again plus the miss rows: the
        // full prompt's rows.
        assert_eq!(growth.live_prefill_bytes, 8192 * 27_456);
        // A zero-copy lease (no copy) writes only the miss rows.
        let lease = admission_growth(
            &geometry,
            Some(&model),
            &policy(),
            &GrowthParams {
                reused_tokens: 4096,
                restore_copies_prefix: false,
                ..params.clone()
            },
            true,
        );
        assert_eq!(lease.restore_copy_bytes, 0);
        assert_eq!(lease.live_prefill_bytes, 4096 * 27_456);
    }

    #[test]
    fn fixed_contributors_are_priced_and_default_to_zero() {
        let geometry = AdmissionGeometry::from_plan(&production_plan());
        let base = admission_growth(
            &geometry,
            None,
            &policy(),
            &GrowthParams {
                prompt_tokens: 100,
                scratch_bytes: 10,
                ..GrowthParams::default()
            },
            false,
        );
        let with = admission_growth(
            &geometry,
            None,
            &policy(),
            &GrowthParams {
                prompt_tokens: 100,
                scratch_bytes: 10,
                drafter_ring_bytes: 64 << 20,
                vision_bytes: 600 << 20,
                queued_persistence_bytes: 16 << 20,
                extra_fixed_bytes: 1 << 20,
                ..GrowthParams::default()
            },
            false,
        );
        let extra = (64 << 20) + (600 << 20) + (16 << 20) + (1 << 20);
        assert_eq!(with.growth_bytes, base.growth_bytes + extra);
        assert_eq!(with.drafter_ring_bytes, 64 << 20);
        assert_eq!(with.vision_bytes, 600 << 20);
    }

    #[test]
    fn prompt_scoring_prices_logits_and_no_decode() {
        let model = production_model();
        let geometry = AdmissionGeometry::from_plan(&production_plan()).with_model(Some(&model));
        let growth = prompt_scoring_growth(&geometry, Some(&model), &policy(), 8192, Some(256), true);
        assert_eq!(growth.workload.as_deref(), Some("prompt_scoring"));
        assert_eq!(growth.decode_start_bytes, 0);
        assert_eq!(growth.repage_bytes, 0);
        assert_eq!(growth.growth_bytes, growth.prefill_end_bytes);
        assert_eq!(growth.scratch_rows, 256);
        assert_eq!(growth.logits_rows, Some(256));
        assert_eq!(growth.logits_bytes, Some(256 * 248_320 * 4));
        assert_eq!(growth.prefill_chunk_tokens, Some(256));
        assert!(growth.scratch_bytes >= 3 * (256 * 248_320 * 4));
        // The target-only bill removes the MTP head's per-token charge from
        // the geometry, so the scratch is smaller than a full generation
        // forward that carries the head.
        let full_generation = prefill_forward_bill(&geometry, Some(&model), &policy(), 8192, Some(256), 8192, true, true);
        let scoring_forward = admission_scratch_bytes_mtp(&geometry, Some(&model), &policy(), 256, 8192, false);
        assert!(scoring_forward > 0);
        assert!(full_generation.scratch > 0);
    }

    #[test]
    fn answer_room_fits_caps_and_refuses() {
        let base = AnswerRoomInput {
            prompt_tokens: 8192,
            max_new_tokens: 4096,
            mtp_depth: 2,
            live_bytes_per_token: 27_456,
            window_tokens: 262_144,
            slack_bytes: 0,
            decode_start_bytes: 224_919_552,
            engine_bytes: 40_000_000_000,
            reserved_for_streams_bytes: 0,
            limit_bytes: PRODUCTION_LIMIT,
            reclaimable_bytes: 0,
            promotion_bytes_per_token: 0,
            qsa_layers: 10,
            allow_swap: false,
        };
        assert_eq!(answer_room(&base), AnswerRoomOutcome::Fits);
        // A request already near the line: the answer is capped to the room.
        let tight = AnswerRoomInput {
            engine_bytes: 87_000_000_000,
            prompt_tokens: 200_000,
            decode_start_bytes: 200_000 * 27_456,
            max_new_tokens: 60_000,
            ..base.clone()
        };
        match answer_room(&tight) {
            AnswerRoomOutcome::Cap { answer_token_cap, receipt } => {
                assert!(answer_token_cap >= ANSWER_ROOM_FLOOR_TOKENS);
                assert!(answer_token_cap <= 60_000);
                assert_eq!(receipt["action"], "answer_room");
                assert!(receipt["answer_token_cap"].is_number());
            }
            other => panic!("expected a cap, got {other:?}"),
        }
        // Somewhere between the shed and abort lines: no room for the floor.
        let none = AnswerRoomInput {
            engine_bytes: 94_000_000_000,
            decode_start_bytes: 0,
            prompt_tokens: 262_000,
            max_new_tokens: 4096,
            ..base.clone()
        };
        match answer_room(&none) {
            AnswerRoomOutcome::Refuse { receipt } => {
                assert_eq!(receipt["refused"], true);
                let (message, memory) = answer_room_refusal_message(&receipt);
                assert_eq!(memory["refused"], true);
                assert!(message.starts_with("insufficient memory: this conversation (262000 tokens)"));
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
        // allow_swap bypasses the answer-room bill.
        let swap = AnswerRoomInput {
            allow_swap: true,
            ..none.clone()
        };
        assert_eq!(answer_room(&swap), AnswerRoomOutcome::Fits);
        // A window cap shrinks the answer rows.
        let capped_window = AnswerRoomInput {
            prompt_tokens: 262_100,
            max_new_tokens: 4096,
            ..base.clone()
        };
        assert_eq!(answer_room(&capped_window), AnswerRoomOutcome::Fits);
    }

    #[test]
    fn answer_room_reclaims_the_bank_before_capping() {
        let input = AnswerRoomInput {
            prompt_tokens: 200_000,
            max_new_tokens: 60_000,
            mtp_depth: 2,
            live_bytes_per_token: 27_456,
            window_tokens: 262_144,
            decode_start_bytes: 200_000 * 27_456,
            engine_bytes: 93_000_000_000,
            limit_bytes: PRODUCTION_LIMIT,
            ..AnswerRoomInput::default()
        };
        let without = answer_room(&input);
        let with_bank = answer_room(&AnswerRoomInput {
            reclaimable_bytes: 8 * GIB,
            ..input
        });
        let cap = |outcome: AnswerRoomOutcome| match outcome {
            AnswerRoomOutcome::Cap { answer_token_cap, .. } => answer_token_cap,
            AnswerRoomOutcome::Fits => usize::MAX,
            AnswerRoomOutcome::Refuse { .. } => 0,
        };
        assert_eq!(cap(without), 0, "no room without reclaiming the bank");
        assert!(cap(with_bank) >= ANSWER_ROOM_FLOOR_TOKENS);
    }

    fn large_reading(available: u64, compressor: u64, free: u64, t: f64) -> SystemMemory {
        SystemMemory {
            available_bytes: available,
            total_bytes: 128 * GIB,
            level_percent: 50,
            free_bytes: Some(free),
            file_backed_bytes: Some(available.saturating_sub(free)),
            wired_bytes: Some(30 * GIB),
            compressor_bytes: Some(compressor),
            swap_used_bytes: Some(0),
            monotonic_s: t,
            ..SystemMemory::default()
        }
    }

    fn engine_ok_reading(system: SystemMemory) -> GuardReading {
        GuardReading {
            allocator_active_bytes: 40 * GIB,
            allocator_pool_bytes: 2 * GIB,
            host_overhang_charged_bytes: 0,
            host_allowance_bytes: 8 * GIB,
            phys_footprint_bytes: Some(42 * GIB),
            host_overhang_bytes: Some(0),
            system: Some(system),
            bank_bytes: 0,
            bank_lease_bytes: 0,
            queued_persistence_bytes: 0,
        }
    }

    #[test]
    fn guard_clears_when_the_chunk_fits() {
        let mut guard = PrefillGuard::new(GuardConfig::new(PRODUCTION_LIMIT, 4 * GIB));
        let reading = engine_ok_reading(large_reading(60 * GIB, 0, 40 * GIB, 0.0));
        let mut read = || reading.clone();
        let mut shed = |_verdict: &GuardVerdict| ShedOutcome::default();
        assert!(guard.check(1.0, &mut read, &mut shed).is_none());
        assert_eq!(guard.tripped(), None);
        assert!(guard.engine_reading(&reading).is_some());
    }

    #[test]
    fn guard_trips_on_the_engine_limit_before_the_chunk() {
        let mut guard = PrefillGuard::new(GuardConfig::new(PRODUCTION_LIMIT, 4 * GIB));
        let mut reading = engine_ok_reading(large_reading(60 * GIB, 0, 40 * GIB, 0.0));
        reading.allocator_active_bytes = 94 * GIB;
        reading.allocator_pool_bytes = 2 * GIB;
        reading.host_overhang_charged_bytes = 0;
        let mut read = || reading.clone();
        let mut shed = |_verdict: &GuardVerdict| ShedOutcome::default();
        let tripped = guard.check(1.0, &mut read, &mut shed).expect("tripped");
        assert_eq!(tripped["action"], "prefill_system_abort");
        assert_eq!(tripped["reason"], "engine_limit");
        assert_eq!(tripped["engine_bytes"], 94 * GIB);
        assert_eq!(tripped["chunk_reserve_bytes"], 4 * GIB);
        assert_eq!(tripped["limit_bytes"], PRODUCTION_LIMIT);
        let (message, memory) = prefill_system_abort_message(&tripped);
        assert!(message.contains("past its 90.0 GiB limit"));
        assert_eq!(memory["retry_can_succeed"], true);
        assert_eq!(memory["retry_when"], "after_background_work_finishes");
    }

    #[test]
    fn guard_sheds_reusable_memory_once_before_tripping() {
        let shared = std::cell::RefCell::new(engine_ok_reading(large_reading(
            60 * GIB,
            0,
            40 * GIB,
            0.0,
        )));
        shared.borrow_mut().allocator_active_bytes = 94 * GIB;
        let mut guard = PrefillGuard::new(GuardConfig::new(PRODUCTION_LIMIT, 4 * GIB));
        let mut read = || shared.borrow().clone();
        let sheds = std::cell::Cell::new(0);
        let mut shed = |_verdict: &GuardVerdict| {
            sheds.set(sheds.get() + 1);
            // Releasing the bank brings the request under the line.
            shared.borrow_mut().allocator_active_bytes = 86 * GIB;
            ShedOutcome {
                released_bytes: 8 * GIB,
                pool_bytes: 0,
                receipt: json!({"bank_entries": 2}),
            }
        };
        assert!(guard.check(1.0, &mut read, &mut shed).is_none());
        assert_eq!(sheds.get(), 1);
        let shed_receipt = guard.shed().expect("shed receipt");
        assert_eq!(shed_receipt["action"], "prefill_shed_before_abort");
        assert_eq!(shed_receipt["reason_before"], "engine_limit");
        assert_eq!(shed_receipt["released_bytes"], 8 * GIB);
        assert_eq!(shed_receipt["request_continued"], true);
        // A second check does not shed again and stays clear.
        assert!(guard.check(2.0, &mut read, &mut shed).is_none());
        assert_eq!(sheds.get(), 1);
    }

    #[test]
    fn guard_trips_on_the_macs_abort_floor() {
        let mut guard = PrefillGuard::new(GuardConfig::new(PRODUCTION_LIMIT, 512 * MIB));
        let system = large_reading(1 * GIB, 0, 512 * MIB, 0.0);
        let reading = GuardReading {
            allocator_active_bytes: 40 * GIB,
            allocator_pool_bytes: 0,
            system: Some(system),
            ..GuardReading::default()
        };
        let mut read = || reading.clone();
        let mut shed = |_verdict: &GuardVerdict| ShedOutcome {
            released_bytes: 0,
            pool_bytes: 0,
            receipt: json!({}),
        };
        let tripped = guard.check(1.0, &mut read, &mut shed).expect("tripped");
        assert_eq!(tripped["reason"], "under_abort_floor");
        assert!(tripped["abort_floor_bytes"].as_u64().unwrap() > 3 * GIB);
        let (message, _memory) = prefill_system_abort_message(&tripped);
        assert!(message.contains("the Mac ran out of memory it can hand out"));
    }

    #[test]
    fn guard_trips_on_compressor_runaway() {
        let mut guard = PrefillGuard::new(GuardConfig::new(PRODUCTION_LIMIT, 512 * MIB));
        // First reading: quiet. Second: the compressor grew past 1/8 of RAM.
        let readings = std::cell::RefCell::new(vec![
            engine_ok_reading(large_reading(60 * GIB, 0, 40 * GIB, 0.0)),
            engine_ok_reading(large_reading(60 * GIB, 20 * GIB, 40 * GIB, 1.0)),
        ]);
        let mut read = || readings.borrow_mut().remove(0);
        let mut shed = |_verdict: &GuardVerdict| ShedOutcome::default();
        assert!(guard.check(1.0, &mut read, &mut shed).is_none());
        let tripped = guard.check(2.0, &mut read, &mut shed).expect("tripped");
        assert_eq!(tripped["reason"], "compressor_runaway");
        assert_eq!(tripped["system_memory"]["compressor_bytes"], 20 * GIB);
        let (message, _) = prefill_system_abort_message(&tripped);
        assert!(message.contains("macOS compressed"));
    }

    #[test]
    fn guard_allows_swap_and_respects_the_check_interval() {
        let mut config = GuardConfig::new(PRODUCTION_LIMIT, 4 * GIB);
        config.allow_swap = true;
        let mut guard = PrefillGuard::new(config);
        let mut reading = engine_ok_reading(large_reading(1 * GIB, 0, 512 * MIB, 0.0));
        reading.allocator_active_bytes = 100 * GIB;
        let mut read = || reading.clone();
        let mut shed = |_verdict: &GuardVerdict| ShedOutcome::default();
        assert!(guard.check(1.0, &mut read, &mut shed).is_none());
        assert_eq!(guard.tripped(), None);

        // Interval: two checks 0.05 s apart read once.
        let reads = std::cell::Cell::new(0);
        let mut guard = PrefillGuard::new(GuardConfig::new(PRODUCTION_LIMIT, 4 * GIB));
        let mut read = || {
            reads.set(reads.get() + 1);
            engine_ok_reading(large_reading(60 * GIB, 0, 40 * GIB, 0.0))
        };
        assert!(guard.check(1.0, &mut read, &mut shed).is_none());
        assert!(guard.check(1.05, &mut read, &mut shed).is_none());
        assert_eq!(reads.get(), 1);
        assert!(guard.check(1.3, &mut read, &mut shed).is_none());
        assert_eq!(reads.get(), 2);
    }

    #[test]
    fn guard_reserves_the_after_prefill_plan_once_forwards_finish() {
        let mut guard = PrefillGuard::new(GuardConfig {
            chunk_reserve_bytes: 4 * GIB,
            after_prefill_reserve_bytes: 512 * MIB,
            ..GuardConfig::new(PRODUCTION_LIMIT, 4 * GIB)
        });
        let mut reading = engine_ok_reading(large_reading(60 * GIB, 0, 40 * GIB, 0.0));
        reading.allocator_active_bytes = 89 * GIB;
        // Before the forwards: 89 + 4 > 90 GiB, tripped.
        let mut read = || reading.clone();
        let mut shed = |_verdict: &GuardVerdict| ShedOutcome::default();
        let tripped = guard.check(1.0, &mut read, &mut shed).expect("tripped");
        assert_eq!(tripped["reason"], "engine_limit");
        assert_eq!(tripped["chunk_reserve_bytes"], 4 * GIB);
        assert_eq!(tripped["reserve_after_prefill"], false);

        // Once progress says the forwards are done only the after-plan is
        // reserved, and the same reading clears.
        let mut guard = PrefillGuard::new(GuardConfig {
            chunk_reserve_bytes: 4 * GIB,
            after_prefill_reserve_bytes: 512 * MIB,
            ..GuardConfig::new(PRODUCTION_LIMIT, 4 * GIB)
        });
        guard.note_prefill_progress("completed", 8192, 8192);
        let mut read = || reading.clone();
        assert!(guard.check(1.0, &mut read, &mut shed).is_none());
    }

    #[test]
    fn queued_and_postcommit_aborts_cover_cancel_pressure_and_memory() {
        let mut input = AbortInput {
            reading: engine_ok_reading(large_reading(60 * GIB, 0, 40 * GIB, 0.0)),
            reserve_bytes: 1 * GIB,
            limit_bytes: PRODUCTION_LIMIT,
            ..AbortInput::default()
        };
        assert!(queued_abort(&input).is_none());
        assert!(postcommit_abort(&input).is_none());

        input.client_cancelled = true;
        let verdict = queued_abort(&input).expect("cancelled");
        assert_eq!(verdict.reason, AbortReason::ClientCancelled);
        assert_eq!(verdict.receipt["action"], "queued_abort");
        input.client_cancelled = false;

        input.pressure_abort = true;
        let verdict = postcommit_abort(&input).expect("pressure");
        assert_eq!(verdict.reason, AbortReason::PressureAbort);
        assert_eq!(verdict.receipt["action"], "postcommit_abort");
        input.pressure_abort = false;

        input.reading.allocator_active_bytes = 96 * GIB;
        let verdict = queued_abort(&input).expect("engine limit");
        assert_eq!(verdict.reason, AbortReason::EngineLimit);
        assert_eq!(verdict.receipt["stage"], "queued");

        // allow_swap bypasses the memory lines but not a client cancel or the
        // armed pressure abort.
        input.allow_swap = true;
        assert!(queued_abort(&input).is_none());
        input.pressure_abort = true;
        assert_eq!(queued_abort(&input).unwrap().reason, AbortReason::PressureAbort);
        input.pressure_abort = false;
        input.client_cancelled = true;
        assert_eq!(postcommit_abort(&input).unwrap().reason, AbortReason::ClientCancelled);
        input.client_cancelled = false;
        input.reading = engine_ok_reading(large_reading(1 * GIB, 0, 512 * MIB, 0.0));
        input.allow_swap = false;
        assert_eq!(queued_abort(&input).unwrap().reason, AbortReason::SystemAbortFloor);
    }

    #[test]
    fn footprint_floor_charges_only_the_overhang_past_the_allowance() {
        let (evaluated, overhang, charged) = footprint_floor(40 * GIB, Some(47 * GIB), 4 * GIB);
        assert_eq!(evaluated, 43 * GIB);
        assert_eq!(overhang, Some(7 * GIB));
        assert_eq!(charged, Some(3 * GIB));
        let (evaluated, overhang, charged) = footprint_floor(40 * GIB, Some(42 * GIB), 4 * GIB);
        assert_eq!(evaluated, 40 * GIB);
        assert_eq!(overhang, Some(2 * GIB));
        assert_eq!(charged, Some(0));
        let (evaluated, overhang, charged) = footprint_floor(40 * GIB, None, 4 * GIB);
        assert_eq!(evaluated, 40 * GIB);
        assert_eq!(overhang, None);
        assert_eq!(charged, None);
    }

    #[test]
    fn host_allowance_follows_ram_and_an_env_limit() {
        assert_eq!(host_memory_allowance_bytes(Some(128 * GIB), Some(90 * GIB), Some("default")), 8 * GIB);
        assert_eq!(host_memory_allowance_bytes(Some(48 * GIB), None, None), 4 * GIB);
        assert_eq!(host_memory_allowance_bytes(Some(128 * GIB), Some(48 * GIB), Some("env")), 4 * GIB);
        assert_eq!(host_memory_allowance_bytes(None, None, None), 8 * GIB);
    }

    #[test]
    fn auto_layout_picks_contiguous_dense_for_a_262k_window() {
        // 15% of 128 GiB over 20,480 B/token is ~944K tokens, past the
        // configured 262,144 window.
        assert_eq!(
            PrefillLayout::auto(262_144, "off", Some(PRODUCTION_RAM), PRODUCTION_KV, 262_144),
            PrefillLayout::ContiguousDenseDecode
        );
        assert_eq!(
            PrefillLayout::auto(8192, "q8", Some(PRODUCTION_RAM), PRODUCTION_KV, 262_144),
            PrefillLayout::ContiguousThenRepage
        );
        assert_eq!(dense_decode_max_context(Some(16 * GIB), PRODUCTION_KV, 262_144), 125_829);
    }

    #[test]
    fn paged_lease_growth_uses_the_geometric_step() {
        // Required blocks past 1.5x current: the requirement wins.
        assert_eq!(paged_grown_blocks(10, 2000, 16), 125);
        // A requirement inside 1.5x current: the geometric step wins.
        assert_eq!(paged_grown_blocks(100, 300, 16), 150);
        // One block past the current count: at least one more block.
        assert_eq!(paged_grown_blocks(1, 32, 16), 2);
        assert!(paged_lease_capacity_after(100 * 16, 16, 2000, 2000, false) >= 2000);
    }

    #[test]
    fn quant_working_peak_rows_matches_the_growth_rule() {
        assert_eq!(kv_quant_working_copy_peak_rows(0, 100, 100, 100, 16), 100);
        assert_eq!(kv_quant_working_copy_peak_rows(100, 101, 100, 1000, 16), 0);
        let peak = kv_quant_working_copy_peak_rows(0, 1000, 3000, 4000, 16);
        assert!(peak >= 3000);
    }
}
