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
/// The tool contract this server renders: the pack's own template.
const TOOL_POLICY_VERSION: &str = "native_template_tools:rust:v1";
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
    /// `mtplx_runtime.json`'s `mtp_depth_max`, capped at the descriptor's 5.
    pub(crate) depth_max: usize,
    /// `config.json`'s `text_config.max_position_embeddings`.
    pub(crate) max_position_embeddings: Option<usize>,
    /// The first 16 hex digits of the SHA-256 of the pack's chat template,
    /// its line ends read as Python's text mode reads them.
    pub(crate) chat_template_hash: Option<String>,
    /// The pack's path, with the home directory written `~`.
    pub(crate) model_ref: String,
    /// The SHA-256 of this server's execution profile.
    pub(crate) profile_digest: String,
}

impl PackFacts {
    /// Read the facts of the pack at `pack`; a file that is missing or does
    /// not parse leaves its fact at the default.
    pub(crate) fn read(pack: &Path) -> Self {
        let json = |name: &str| -> Option<Value> {
            let text = std::fs::read_to_string(pack.join(name)).ok()?;
            serde_json::from_str(&text).ok()
        };
        let depth_max = json("mtplx_runtime.json")
            .and_then(|runtime| runtime.get("mtp_depth_max")?.as_u64())
            .and_then(|depth| usize::try_from(depth).ok())
            .map_or(DEFAULT_DEPTH, |depth| depth.clamp(1, DESCRIPTOR_MAX_DEPTH));
        let max_position_embeddings = json("config.json")
            .and_then(|config| {
                config
                    .pointer("/text_config/max_position_embeddings")
                    .or_else(|| config.get("max_position_embeddings"))?
                    .as_u64()
            })
            .and_then(|tokens| usize::try_from(tokens).ok());
        let chat_template_hash = std::fs::read(pack.join("tokenizer-compat/chat_template.jinja"))
            .ok()
            .map(|bytes| template_hash(&bytes));
        let model_ref = tilde(pack);
        let profile_digest = profile_digest(&pack.display().to_string());
        Self {
            depth_max,
            max_position_embeddings,
            chat_template_hash,
            model_ref,
            profile_digest,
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

/// The SHA-256 of this server's execution profile, over compact JSON with
/// sorted keys. It names the Rust engine, so it never equals a Python
/// digest, whose profile names other things.
fn profile_digest(model_path: &str) -> String {
    let profile = json!({
        "backend_id": "qwen3_next",
        "compute_mode": "lossless",
        "engine": "mtplx-rs",
        "model_path": model_path,
        "paged_kv_quantization": "off",
        "version": env!("CARGO_PKG_VERSION"),
    });
    hex(&Sha256::digest(profile.to_string().as_bytes()))
}

/// `path` with the home directory written `~`, as Python's model refs are.
fn tilde(path: &Path) -> String {
    let text = path.display().to_string();
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() && text.starts_with(&home) => {
            let rest = &text[home.len()..];
            if rest.is_empty() || rest.starts_with('/') {
                format!("~{rest}")
            } else {
                text
            }
        }
        _ => text,
    }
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

/// `DraftSemantics.to_dict` for the depth control.
fn draft_control(status: &EngineStatus, facts: &PackFacts) -> Value {
    let labels: Vec<String> = (1..=facts.depth_max).map(|n| format!("D{n}")).collect();
    json!({
        "supported": true,
        "request_field": "depth",
        "display_label": "Draft depth",
        "default": status.mtp_depth.unwrap_or(DEFAULT_DEPTH),
        "minimum": 1,
        "maximum": facts.depth_max,
        "unit": "depth",
        "value_labels": labels,
    })
}

/// `ContextWindowPolicy.with_resolved_max`.
fn context_window(status: &EngineStatus, facts: &PackFacts) -> Value {
    let (maximum, source) = facts
        .max_position_embeddings
        .map_or((DEFAULT_CONTEXT_WINDOW, "descriptor"), |tokens| {
            (tokens.max(MIN_CONTEXT_WINDOW), "runtime")
        });
    let default = status
        .context_limit
        .unwrap_or(DEFAULT_CONTEXT_WINDOW)
        .max(MIN_CONTEXT_WINDOW)
        .min(maximum);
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
        "family_default_reason": "the pack's generation_config.json",
    })
}

/// `model_controls_for_descriptor`: the model's controls in one object,
/// whose parts the settings also carry at the top level.
pub(crate) fn model_controls(state: &AppState) -> Value {
    let status = state.backend.status();
    let facts = &state.pack_facts;
    json!({
        "schema_version": 1,
        "model_ref": facts.model_ref,
        "model_family": "qwen4_moe",
        "backend_id": "qwen3_next",
        "architecture_id": "qwen3-next-mtp",
        "support_level": "rust_port",
        "display_name": "Qwen native MTP",
        "draft_control": draft_control(&status, facts),
        "sampling": sampling_defaults(state),
        "reasoning": reasoning_policy(),
        "tune": tune_policy(),
        "kv_quant": kv_quant_policy(),
        "context_window": context_window(&status, facts),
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
    put(out, "tool_prompt_mode", json!("native"));
    put(out, "tool_contract_active", json!(false));
    put(
        out,
        "tool_contract_policy_version",
        json!(TOOL_POLICY_VERSION),
    );
    put(out, "chat_template_profile", json!("tokenizer"));
    put(out, "chat_template_hash", json!(facts.chat_template_hash));
    put(
        out,
        "generation_mode",
        json!(live.generation_mode.as_deref().unwrap_or(running)),
    );
    put(out, "depth", depth(&status, &live));
    put(out, "depth_max", json!(facts.depth_max));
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
        put(out, "block_draft_width", json!(status.block_width));
        let candidates: Vec<usize> = status.block_width.into_iter().collect();
        put(out, "block_draft_candidates", json!(candidates));
    } else {
        put(out, "draft_control", controls["draft_control"].clone());
    }
    put(out, "backend_id", json!("qwen3_next"));
    put(out, "architecture_id", json!("qwen3-next-mtp"));
    put(out, "model_family", json!("qwen4_moe"));
    put(out, "support_level", json!("rust_port"));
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
        json!(mtplx_engine::PREFILL_CHUNK_ROWS),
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
    put(out, "ssd_session_cache_min_prefix_tokens", json!(0));
    put(out, "paged_kv_quantization", json!("off"));
    put(out, "restart_required_settings", json!(RESTART_REQUIRED));
    let policy = if state.banked {
        "target-default"
    } else {
        "off"
    };
    put(out, "ram_session_cache_policy", json!(policy));
    put(out, "ram_session_block_prefix_restore", json!(false));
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
    let facts = &state.pack_facts;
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
    out.insert("compute_mode".into(), json!("lossless"));
    out.insert("compute_mode_immutable".into(), json!(true));
    out.insert("profile_digest".into(), json!(facts.profile_digest));
    out.insert("metal_memory_caps".into(), memory_caps_receipt(&status));
    for (key, value) in current(state) {
        out.insert(key, value);
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{gibibytes, profile_digest, template_hash, tilde};

    #[test]
    fn template_hashes_read_line_ends_as_python_text_mode_does() {
        assert_eq!(template_hash(b"a\r\nb\rc\n"), template_hash(b"a\nb\nc\n"));
        assert_eq!(template_hash(b"").len(), 16);
    }

    #[test]
    fn sizes_and_refs_use_pythons_formats() {
        assert_eq!(gibibytes(48 << 30), "48.0G");
        assert_eq!(gibibytes(27_058_293_964), "25.2G");
        assert_eq!(gibibytes(0), "0.0G");
        // Values Python's format gives just under a rounding edge.
        assert_eq!(gibibytes((1 << 30) / 20), "0.0G");
        assert_eq!(gibibytes((3 << 30) / 20), "0.1G");
        let home = std::env::var("HOME").unwrap_or_default();
        if !home.is_empty() {
            assert_eq!(
                tilde(&Path::new(&home).join(".mtplx/models/x")),
                "~/.mtplx/models/x"
            );
        }
        assert_eq!(tilde(Path::new("/opt/x")), "/opt/x");
        assert_eq!(profile_digest("/p").len(), 64);
        assert_ne!(profile_digest("/p"), profile_digest("/q"));
    }
}
