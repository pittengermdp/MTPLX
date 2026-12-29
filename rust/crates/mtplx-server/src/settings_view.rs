//! The settings record, as Python builds it: `_mtplx_current_settings` (54
//! keys, which the snapshot carries) and `_server_settings_payload` (63
//! keys, which `GET /v1/mtplx/settings` answers).
//!
//! Each value is what this server does, in the words Python uses for it.
//! Where the Rust port has no such lane, the value says so: compute mode
//! `lossless`, tool prompt mode `native` (the pack's own template, with no
//! hybrid tool contract), no quantized KV, no adaptive depth policy.

use std::fmt::Write as _;
use std::path::Path;

use mtplx_api::compute_mode;
use mtplx_api::settings::LiveSettings;
use mtplx_engine::EngineStatus;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::AppState;
use crate::info::{generation_mode, memory_caps_receipt, wide};

/// The draft depth Python's Qwen4 mixture-of-experts descriptor defaults to.
const DEFAULT_DEPTH: usize = 2;
/// The deepest draft Python's `qwen3_next` descriptor allows.
const DESCRIPTOR_MAX_DEPTH: usize = 5;
/// The window Python's descriptor defaults to.
const DEFAULT_CONTEXT_WINDOW: usize = 262_144;
/// The smallest window Python's descriptor allows.
const MIN_CONTEXT_WINDOW: usize = 4_096;
/// The SSD tier's directory when `serve` names none.
const DEFAULT_SSD_DIR: &str = "~/.mtplx/rust-session-bank";
/// Python's default SSD session-cache minimum prefix.
const DEFAULT_SSD_MIN_PREFIX_TOKENS: usize = 512;
/// Python's `--prefill-chunk-tokens` default.
const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 4096;
/// Python's tool-policy labels for the launch modes.
const HYBRID_TOOL_POLICY_VERSION: &str = "soft_schema_contract:native_xml:whole_file_reads:no_content_echo:edit_oldstring:post_tool_continue:agent_tail:dated:v13";
/// The native-template label.
const NATIVE_TOOL_POLICY_VERSION: &str = "native_template_tools:agent_tail:v7";
/// The compact label.
const COMPACT_TOOL_POLICY_VERSION: &str = "compact_tool_contract:schema_free:v1";

/// `_tool_prompt_policy_version` with tools active.
fn tool_policy_version(mode: &str) -> &'static str {
    match mode {
        "native" => NATIVE_TOOL_POLICY_VERSION,
        "compact" => COMPACT_TOOL_POLICY_VERSION,
        _ => HYBRID_TOOL_POLICY_VERSION,
    }
}
/// The settings a POST refuses until the server restarts.
const RESTART_REQUIRED: [&str; 5] = [
    "model",
    "backend_id",
    "context_window",
    "paged_kv_quantization",
    "ssd_session_cache",
];

/// What the server reads from the pack once, at start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackFacts {
    /// `config.json`'s `text_config.max_position_embeddings`.
    pub(crate) max_position_embeddings: Option<usize>,
    /// The first 16 hex digits of the SHA-256 of the pack's chat template,
    /// its line ends read as Python's text mode reads them.
    pub(crate) chat_template_hash: Option<String>,
    /// The pack's absolute path, as Python's `--model` argument names it.
    pub(crate) model_ref: String,
    /// The Python catalog's display name for the pack.
    pub(crate) display_name: String,
    /// The Python catalog's description for the pack.
    pub(crate) description: String,
}

impl PackFacts {
    /// Read the facts of the pack at `pack`; a file that is missing or does
    /// not parse leaves its fact at the default.
    pub(crate) fn read(pack: &Path) -> Self {
        let json = |name: &str| -> Option<Value> {
            let text = std::fs::read_to_string(pack.join(name)).ok()?;
            serde_json::from_str(&text).ok()
        };
        let runtime = json("mtplx_runtime.json");
        let runtime_public_id = runtime
            .as_ref()
            .and_then(|runtime| runtime.get("public_model_id")?.as_str())
            .map(str::to_owned);
        let max_position_embeddings = json("config.json")
            .and_then(|config| {
                config
                    .pointer("/text_config/max_position_embeddings")
                    .or_else(|| config.get("max_position_embeddings"))?
                    .as_u64()
            })
            .and_then(|tokens| usize::try_from(tokens).ok());
        // Python's `_template_hash` hashes `tokenizer.chat_template`; when
        // that is unset it hashes `repr(type(tokenizer))`. Under the live
        // `--chat-template-profile tokenizer` the Qwen4 wrapper's template
        // is unset, so the production service reports the wrapper class
        // repr's hash, not the tokenizer-compat file's.
        let chat_template_hash = Some(template_hash(PYTHON_TOKENIZER_WRAPPER_REPR.as_bytes()));
        let model_ref = pack.display().to_string();
        let (display_name, description) = catalog_display(pack, runtime_public_id.as_deref());
        Self {
            max_position_embeddings,
            chat_template_hash,
            model_ref,
            display_name,
            description,
        }
    }
}

/// Lowercase hex of `bytes`.
fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Python's `sha256(str(template))[:16]` for a template file read in text
/// mode, which turns `\r\n` and `\r` into `\n`.
fn template_hash(bytes: &[u8]) -> String {
    let mut text = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == b'\r' {
            text.push(b'\n');
            if bytes.get(at + 1) == Some(&b'\n') {
                at += 1;
            }
        } else {
            text.push(bytes[at]);
        }
        at += 1;
    }
    hex(&Sha256::digest(&text))[..16].to_owned()
}

/// `repr(type(tokenizer))` of the runtime's loaded tokenizer wrapper.
const PYTHON_TOKENIZER_WRAPPER_REPR: &str = "<class 'mlx_lm.tokenizer_utils.TokenizerWrapper'>";

/// Python's Qwen4 catalog display name and detail for this pack, or the
/// pack's own name and the fallback detail.
fn catalog_display(pack: &Path, public_model_id: Option<&str>) -> (String, String) {
    let folder = pack
        .file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().to_lowercase())
        .replace("mtplx-", "");
    let public = public_model_id
        .map_or_else(String::new, |id| id.to_lowercase())
        .replace("mtplx-", "");
    let matches = |needle: &str| folder.contains(needle) || public.contains(needle);
    let entries: [(&str, &str, &str); 6] = [
        (
            "qwen4-35b-a3b-bare-speed-fp16",
            "Qwen 4 35B-A3B Bare Speed FP16",
            "Quickest burst chat speeds. Lower quality and slower on long coding tasks. FP16 build for M1 and M2 Macs.",
        ),
        (
            "qwen4-35b-a3b-optimized-speed-fp16",
            "Qwen 4 35B-A3B Optimized Speed FP16",
            "4-bit dynamic quant. Great coding speeds and good quality. FP16 build for M1 and M2 Macs.",
        ),
        (
            "qwen4-35b-a3b-optimized-quality-fp16",
            "Qwen 4 35B-A3B Optimized Quality FP16",
            "8-bit dynamic quant. Good coding speeds, closest to the original weights. FP16 build for M1 and M2 Macs.",
        ),
        (
            "qwen4-35b-a3b-bare-speed",
            "Qwen 4 35B-A3B Bare Speed",
            "Quickest burst chat speeds. Lower quality and slower on long coding tasks.",
        ),
        (
            "qwen4-35b-a3b-optimized-speed",
            "Qwen 4 35B-A3B Optimized Speed",
            "4-bit dynamic quant. Great coding speeds and good quality.",
        ),
        (
            "qwen4-35b-a3b-optimized-quality",
            "Qwen 4 35B-A3B Optimized Quality",
            "8-bit dynamic quant. Good coding speeds, closest to the original weights.",
        ),
    ];
    for (needle, display_name, description) in entries {
        if matches(needle) {
            return (display_name.to_owned(), description.to_owned());
        }
    }
    let name = std::fs::read_to_string(pack.join("mtplx-pack.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|stamp| stamp.get("display_name")?.as_str().map(str::to_owned))
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| {
            pack.file_name()
                .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
        });
    (name, "Local model served by MTPLX.".to_owned())
}

/// Bytes as Python's `f"{bytes / 2**30:.1f}G"`: the quotient is exact in
/// a double and Python rounds it to the nearest tenth, which this does in
/// integers (a whole byte count never falls exactly half way).
fn gibibytes(bytes: u64) -> String {
    let scaled = u128::from(bytes) * 10;
    let unit = 1u128 << 30;
    let (mut tenths, rest) = (scaled / unit, scaled % unit);
    if rest * 2 > unit {
        tenths += 1;
    }
    format!("{}.{}G", tenths / 10, tenths % 10)
}

/// The draft depth the server serves: the live setting, else the depth the
/// engine runs at, else the descriptor's default.
fn depth(status: &EngineStatus, live: &LiveSettings) -> Value {
    live.depth.map_or_else(
        || json!(status.mtp_depth.unwrap_or(DEFAULT_DEPTH)),
        |depth| json!(depth),
    )
}

/// `DraftSemantics.to_dict` for the depth control: the descriptor's static
/// default, not the live depth, as Python reports it.
fn draft_control() -> Value {
    let labels: Vec<String> = (1..=DESCRIPTOR_MAX_DEPTH)
        .map(|n| format!("D{n}"))
        .collect();
    json!({
        "supported": true,
        "request_field": "depth",
        "display_label": "Draft depth",
        "default": DEFAULT_DEPTH,
        "minimum": 1,
        "maximum": DESCRIPTOR_MAX_DEPTH,
        "unit": "depth",
        "value_labels": labels,
    })
}

/// `ContextWindowPolicy.with_resolved_max`.
fn context_window_policy(facts: &PackFacts, requested: usize) -> Value {
    let (maximum, source) = facts
        .max_position_embeddings
        .map_or((DEFAULT_CONTEXT_WINDOW, "descriptor"), |tokens| {
            (tokens.max(MIN_CONTEXT_WINDOW), "runtime")
        });
    let default = requested.max(MIN_CONTEXT_WINDOW).min(maximum);
    json!({
        "supported": true,
        "minimum": MIN_CONTEXT_WINDOW,
        "maximum": maximum,
        "default": default,
        "step": 1024,
        "source": source,
        "unit": "tokens",
    })
}

/// The reasoning policy of the Qwen4 template.
fn reasoning_policy() -> Value {
    json!({
        "supported": true,
        "parser": "qwen4",
        "display_name": "Qwen4 compact think tags",
        "modes": ["auto", "on", "off"],
        "default_mode": "auto",
        "default": "auto",
        "history_policy": "preserve_when_enabled",
        "effort_levels": ["xhigh", "high", "low", "off"],
        "default_effort": mtplx_pack::DEFAULT_EFFORT,
    })
}

/// Python's Qwen4 mixture-of-experts tune policy: the model drafts adaptively, so static
/// depth tuning does not apply.
fn tune_policy() -> Value {
    json!({
        "supported": false,
        "supported_families": ["qwen3_5", "qwen3_6", "qwen3_8", "gemma4"],
        "control_field": "depth",
        "candidates": [],
        "unsupported_reason": "This model uses adaptive speculation (DFlash2 / expected-value MTP) and does not require static D1-D3 depth tuning.",
    })
}

/// Python's Qwen4 KV quantization policy, which holds for this server too.
fn kv_quant_policy() -> Value {
    json!({
        "supported": false,
        "modes": ["off"],
        "restart_required": true,
        "proof_level": "not_validated",
        "disabled_reason": "Flash-Next keeps KV on 12 of 48 layers (~24 KB/token), and its QSA attention has no validated quantized-cache lane yet.",
    })
}

/// The sampler the pack's `generation_config.json` names.
fn sampling_defaults(state: &AppState) -> Value {
    let defaults = state.defaults;
    json!({
        "temperature": wide(defaults.temperature),
        "top_p": wide(defaults.top_p),
        "top_k": defaults.top_k,
        "family_default_reason": "Native MTP sampler",
    })
}

/// `model_controls_for_descriptor`: the model's controls in one object,
/// whose parts the settings also carry at the top level.
pub(crate) fn model_controls(state: &AppState) -> Value {
    let facts = &state.pack_facts;
    json!({
        "schema_version": 1,
        "model_ref": facts.model_ref,
        "model_family": "qwen4_moe",
        "backend_id": "native_mtp",
        "architecture_id": "native-contract-mtp",
        "support_level": "experimental_contract_gated",
        "display_name": "Native MTP",
        "draft_control": draft_control(),
        "sampling": sampling_defaults(state),
        "reasoning": reasoning_policy(),
        "tune": tune_policy(),
        "kv_quant": kv_quant_policy(),
        "context_window": context_window_policy(facts, crate::info::context_window(state)),
    })
}

/// The effort the live settings resolve to, or nothing while thinking is
/// off (Python's `_resolved_reasoning_effort_for_state`).
fn resolved_effort(live: &LiveSettings) -> Value {
    if live.enable_thinking == Some(false) {
        return Value::Null;
    }
    let effort = live
        .reasoning_effort
        .as_deref()
        .unwrap_or(mtplx_pack::DEFAULT_EFFORT);
    json!(
        mtplx_pack::resolve_effort(Some(effort), live.enable_thinking)
            .map_or(mtplx_pack::DEFAULT_EFFORT, |resolved| resolved.level)
    )
}

/// `_mtplx_current_settings`: the 54 keys, in Python's order.
pub(crate) fn current(state: &AppState) -> Map<String, Value> {
    let mut out = Map::new();
    put_model(&mut out, state);
    put_sampler(&mut out, state);
    put_caches(&mut out, state);
    out
}

/// Set `key` in `out`.
fn put(out: &mut Map<String, Value>, key: &str, value: Value) {
    out.insert(key.to_owned(), value);
}

/// Python's settings `block_draft_width` and `block_draft_candidates`, from
/// the engine's width policy and the last block request's verify widths.
///
/// The last block request's dominant width wins once one has run (Python's
/// `_last_block_draft_active_width` cache); before that a single-candidate
/// policy reports its one width and the configured width is the fallback. The
/// candidates come from the status when the engine published its policy, and
/// otherwise from the old adaptive-cap/fixed-width derivation for statuses
/// written before the policy field existed.
fn block_draft_fields(status: &EngineStatus) -> (Option<usize>, Vec<usize>) {
    let candidates = if !status.block_draft_candidates.is_empty() {
        status.block_draft_candidates.clone()
    } else {
        match status.block_width {
            Some(width) if status.adaptive_block_width && width > 4 => vec![4, width],
            Some(width) => vec![width],
            None => Vec::new(),
        }
    };
    let width = status
        .active_block_width
        .or_else(|| (candidates.len() == 1).then_some(candidates[0]))
        .or(status.block_width);
    (width, candidates)
}

/// The current settings from `reasoning` to `model_controls`: the model,
/// its template and its draft control.
fn put_model(out: &mut Map<String, Value>, state: &AppState) {
    let status = state.backend.status();
    let live = state.live_settings();
    let facts = &state.pack_facts;
    let controls = model_controls(state);
    let running = generation_mode(state);
    put(
        out,
        "reasoning",
        json!(live.reasoning.as_deref().unwrap_or("auto")),
    );
    let tool_prompt_mode = state.tool_prompt_mode();
    put(out, "tool_prompt_mode", json!(tool_prompt_mode));
    put(
        out,
        "tool_contract_active",
        json!(tool_prompt_mode != "native"),
    );
    put(
        out,
        "tool_contract_policy_version",
        json!(tool_policy_version(&tool_prompt_mode)),
    );
    put(out, "chat_template_profile", json!("tokenizer"));
    put(out, "chat_template_hash", json!(facts.chat_template_hash));
    put(
        out,
        "generation_mode",
        json!(if running == "block-drafter" {
            "block-drafter"
        } else {
            live.generation_mode.as_deref().unwrap_or(running)
        }),
    );
    put(out, "depth", depth(&status, &live));
    put(out, "depth_max", json!(DESCRIPTOR_MAX_DEPTH));
    put(
        out,
        "adaptive_policy",
        json!(live.adaptive_policy.as_deref().unwrap_or("none")),
    );
    put(out, "adaptive_policy_effective", json!("none"));
    put(out, "adaptive_policy_reason", Value::Null);
    put(out, "adaptive_depth_supported", json!(false));
    if running == "block-drafter" {
        put(out, "draft_control", Value::Null);
    } else {
        put(out, "draft_control", controls["draft_control"].clone());
    }
    if status.block_width.is_some() {
        let (width, candidates) = block_draft_fields(&status);
        put(out, "block_draft_width", json!(width));
        put(out, "block_draft_candidates", json!(candidates));
    }
    put(out, "backend_id", json!("native_mtp"));
    put(out, "architecture_id", json!("native-contract-mtp"));
    put(out, "model_family", json!("qwen4_moe"));
    put(out, "support_level", json!("experimental_contract_gated"));
    let parts = [
        ("reasoning_policy", controls["reasoning"].clone()),
        ("kv_quant_policy", controls["kv_quant"].clone()),
        ("tune_policy", controls["tune"].clone()),
        ("context_window_policy", controls["context_window"].clone()),
        ("sampling_defaults", controls["sampling"].clone()),
    ];
    put(out, "model_controls", controls);
    for (key, value) in parts {
        put(out, key, value);
    }
}

/// The current settings from `temperature` to
/// `prefill_chunk_tokens_default`: the sampler, thinking and access.
fn put_sampler(out: &mut Map<String, Value>, state: &AppState) {
    let live = state.live_settings();
    let defaults = state.defaults;
    let temperature = live
        .temperature
        .map_or(json!(wide(defaults.temperature)), |t| json!(t));
    put(out, "temperature", temperature);
    let top_p = live.top_p.map_or(json!(wide(defaults.top_p)), |p| json!(p));
    put(out, "top_p", top_p);
    put(
        out,
        "top_k",
        live.top_k.map_or(json!(defaults.top_k), |k| json!(k)),
    );
    put(
        out,
        "presence_penalty",
        json!(live.presence_penalty.unwrap_or(0.0)),
    );
    put(
        out,
        "frequency_penalty",
        json!(live.frequency_penalty.unwrap_or(0.0)),
    );
    put(out, "max_response_tokens", json!(live.max_response_tokens));
    put(
        out,
        "stream_interval",
        json!(live.stream_interval.unwrap_or(1)),
    );
    put(
        out,
        "enable_thinking",
        json!(live.enable_thinking.unwrap_or(true)),
    );
    let gate = state.gate();
    put(
        out,
        "api_key_required",
        json!(gate.config().api_key.is_some()),
    );
    put(out, "api_key_source", json!(gate.config().api_key_source));
    put(
        out,
        "reasoning_parser",
        json!(live.reasoning_parser.as_deref().unwrap_or("qwen4")),
    );
    let effort = live
        .reasoning_effort
        .as_deref()
        .unwrap_or(mtplx_pack::DEFAULT_EFFORT);
    put(out, "reasoning_effort", json!(effort));
    put(out, "resolved_reasoning_effort", resolved_effort(&live));
    put(
        out,
        "managed_client_controls",
        json!(state.managed_client_controls()),
    );
    put(out, "draft_temperature", json!(live.draft_temperature));
    put(out, "draft_top_p", json!(live.draft_top_p));
    put(out, "draft_top_k", json!(live.draft_top_k));
    put(
        out,
        "prefill_chunk_tokens",
        json!(live.prefill_chunk_tokens),
    );
    put(
        out,
        "prefill_chunk_tokens_default",
        json!(DEFAULT_PREFILL_CHUNK_TOKENS),
    );
}

/// The current settings from `ssd_session_cache` to the end: the session
/// bank's tiers and limits.
fn put_caches(out: &mut Map<String, Value>, state: &AppState) {
    let status = state.backend.status();
    let report = status.bank_report.as_ref();
    let ssd = report.and_then(|report| {
        report
            .ssd_dir
            .as_ref()
            .map(|dir| (dir.as_str(), report.ssd_write_only))
    });
    let tier = match ssd {
        Some((_, true)) => "write-only",
        Some((_, false)) => "on",
        None => "off",
    };
    put(out, "ssd_session_cache", json!(tier));
    let dir = ssd.map_or(DEFAULT_SSD_DIR, |(dir, _)| dir);
    put(out, "ssd_session_cache_dir", json!(dir));
    put(out, "ssd_session_cache_max_size", json!("auto"));
    let min_prefix = status
        .session_bank
        .as_ref()
        .and_then(|bank| bank.ssd.as_ref())
        .map_or_else(
            || {
                std::env::var("MTPLX_RS_SSD_MIN_PREFIX_TOKENS")
                    .ok()
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(DEFAULT_SSD_MIN_PREFIX_TOKENS)
            },
            |stats| stats.min_prefix_tokens,
        );
    put(
        out,
        "ssd_session_cache_min_prefix_tokens",
        json!(min_prefix),
    );
    put(out, "paged_kv_quantization", json!("off"));
    put(out, "restart_required_settings", json!(RESTART_REQUIRED));
    let policy = if state.banked {
        "target-default"
    } else {
        "off"
    };
    put(out, "ram_session_cache_policy", json!(policy));
    put(
        out,
        "ram_session_block_prefix_restore",
        json!(status.block_prefix_restore),
    );
    let limits = report.map(|report| &report.limits);
    let entries = limits.map_or(0, |limits| limits.max_entries);
    put(out, "ram_session_cache_max_entries", json!(entries));
    let total = limits.map_or(0, |limits| limits.max_bytes);
    put(out, "ram_session_cache_max_size", json!(gibibytes(total)));
    let per_session = limits.map_or(0, |limits| limits.per_session_max_bytes);
    put(
        out,
        "ram_session_cache_per_session_max_size",
        json!(gibibytes(per_session)),
    );
}

/// `_server_settings_payload`: 14 header keys, then the current settings;
/// a key both name keeps the header's place and takes the current value,
/// as Python's `dict.update` does.
pub(crate) fn body(state: &AppState) -> Map<String, Value> {
    let status = state.backend.status();
    let mut out = Map::new();
    for key in [
        "ok",
        "reasoning",
        "enable_thinking",
        "preserve_thinking",
        "preserve_thinking_effective",
        "reasoning_history_mode",
        "reasoning_parser",
        "generation_mode",
        "depth",
        "model",
        "compute_mode",
        "compute_mode_immutable",
        "profile_digest",
        "metal_memory_caps",
    ] {
        out.insert(key.to_owned(), Value::Null);
    }
    out.insert("ok".into(), json!(true));
    out.insert("preserve_thinking".into(), json!("auto"));
    out.insert("preserve_thinking_effective".into(), json!(true));
    out.insert("reasoning_history_mode".into(), json!("preserve"));
    out.insert("model".into(), json!(state.model_id));
    out.insert(
        "compute_mode".into(),
        json!(compute_mode::SERVED.wire_name()),
    );
    out.insert("compute_mode_immutable".into(), json!(true));
    // Python's digest, the one `/health` and the text routes' receipts carry.
    out.insert(
        "profile_digest".into(),
        json!(state.telemetry.profile_digest),
    );
    out.insert("metal_memory_caps".into(), memory_caps_receipt(&status));
    for (key, value) in current(state) {
        out.insert(key, value);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use mtplx_engine::EngineStatus;
    use serde_json::json;

    use super::{
        PYTHON_TOKENIZER_WRAPPER_REPR, block_draft_fields, catalog_display, gibibytes,
        template_hash, tool_policy_version,
    };

    #[test]
    fn template_hashes_read_line_ends_as_python_text_mode_does() {
        assert_eq!(template_hash(b"a\r\nb\rc\n"), template_hash(b"a\nb\nc\n"));
        assert_eq!(template_hash(b"").len(), 16);
    }

    #[test]
    fn sizes_use_pythons_formats() {
        assert_eq!(gibibytes(48 << 30), "48.0G");
        assert_eq!(gibibytes(27_058_293_964), "25.2G");
        assert_eq!(gibibytes(0), "0.0G");
        // Values Python's format gives just under a rounding edge.
        assert_eq!(gibibytes((1 << 30) / 20), "0.0G");
        assert_eq!(gibibytes((3 << 30) / 20), "0.1G");
    }

    #[test]
    fn qwen4_pack_names_match_the_production_catalog() {
        let speed = Path::new("/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed");
        assert_eq!(
            catalog_display(speed, None).0,
            "Qwen 4 35B-A3B Optimized Speed"
        );
        assert!(
            catalog_display(speed, None)
                .1
                .contains("4-bit dynamic quant")
        );
        assert_eq!(
            catalog_display(
                Path::new("/models/other"),
                Some("Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            )
            .0,
            "Qwen 4 35B-A3B Optimized Quality"
        );
        assert_eq!(
            catalog_display(Path::new("/models/custom"), None).0,
            "custom"
        );
    }

    #[test]
    fn tool_policy_labels_match_python_each_mode() {
        assert_eq!(
            tool_policy_version("hybrid"),
            "soft_schema_contract:native_xml:whole_file_reads:no_content_echo:edit_oldstring:post_tool_continue:agent_tail:dated:v13"
        );
        assert_eq!(
            tool_policy_version("native"),
            "native_template_tools:agent_tail:v7"
        );
        assert_eq!(
            tool_policy_version("compact"),
            "compact_tool_contract:schema_free:v1"
        );
    }

    #[test]
    fn the_live_tokenizer_template_hash_is_the_wrapper_repr_hash() {
        assert_eq!(
            template_hash(PYTHON_TOKENIZER_WRAPPER_REPR.as_bytes()),
            "cc5863be073b0194"
        );
    }

    /// Settings report production's candidate pair `[4, 8]` and the last
    /// block request's dominant width, while an explicit fixed width or the
    /// context-capped flag keeps their existing report shape.
    #[test]
    fn block_draft_settings_report_the_width_policy_and_last_width() {
        let status = |extra: serde_json::Value| -> EngineStatus {
            let mut body = json!({"state": "ready", "pack": "/packs/q"});
            body.as_object_mut()
                .expect("object")
                .extend(extra.as_object().expect("object").clone());
            serde_json::from_value(body).expect("a status")
        };
        let production = status(json!({
            "block_width": 8,
            "block_draft_candidates": [4, 8],
            "active_block_width": 8,
            "last_verify_width_counts": {"8": 2},
        }));
        assert_eq!(block_draft_fields(&production), (Some(8), vec![4, 8]));
        let sampled = status(json!({
            "block_width": 8,
            "block_draft_candidates": [4, 8],
            "active_block_width": 4,
            "last_verify_width_counts": {"4": 9, "8": 1},
        }));
        assert_eq!(block_draft_fields(&sampled), (Some(4), vec![4, 8]));
        let fixed = status(json!({"block_width": 8}));
        assert_eq!(block_draft_fields(&fixed), (Some(8), vec![8]));
        let capped = status(json!({"block_width": 8, "adaptive_block_width": true}));
        assert_eq!(block_draft_fields(&capped), (Some(8), vec![4, 8]));
    }
}
