//! Diagnostics receipts shared by `/health`, `/metrics`, the snapshot and
//! capabilities.
//!
//! Python's server publishes a wide set of receipts: profile environment
//! switches, native-engine/runtime counters, n-gram prewarm, flat smart-fan
//! fields, vLLM/paged KV knobs and the draft-head report. The Rust port has
//! no C6 native engine, replay stack, startup n-gram prewarm or paged KV, so
//! these builders report what the port actually has and say so explicitly:
//! native counters are zero (and their percentages `null` before any round),
//! the profile environment lists only switches the port reads, and paged-KV
//! fields are `null` with `paged_kv_quantization_detail.mode = "off"`. No
//! native dispatch or decline count is invented.

use serde_json::{Map, Value, json};

/// Counters the port can publish honestly for the runtime receipt and the
/// top-level round fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counters {
    /// Prefill steps the scheduler chose (`SchedulerStats.prefill_chunks`).
    pub prefill_total_steps: u64,
    /// Speculative verify rounds over finished requests
    /// (`SpecStats.verify_calls`).
    pub verify_total_rounds: u64,
    /// Speculative draft rounds: every verify round is preceded by one draft
    /// proposal round, so the port reports the same measured count.
    pub draft_total_rounds: u64,
}

/// Why the port has no native engine, reported beside `native_engine_active`.
pub(crate) const NATIVE_ENGINE_REASON: &str =
    "not implemented: the Rust port serves MLX eager/compiled forwards and has no C6 native engine";

/// Round the Python receipt writes with four decimals.
fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

/// A native/total percentage: `null` when no round happened, else the ratio
/// in whole percent rounded to four decimals. The port has zero native
/// rounds, so a non-zero total is always `0.0`.
fn native_pct(total: u64) -> Value {
    if total == 0 {
        Value::Null
    } else {
        json!(round4(0.0))
    }
}

/// Python's top-level and receipt round fields. The port's native counts are
/// structurally zero; the scheduler/speculation totals are real.
pub(crate) fn round_fields(counters: &Counters) -> Map<String, Value> {
    let verify_total = counters.verify_total_rounds;
    let draft_total = counters.draft_total_rounds;
    let native_round_pct = if verify_total == 0 && draft_total == 0 {
        Value::Null
    } else {
        json!(round4(0.0))
    };
    let mut fields = Map::new();
    fields.insert(
        "prefill_total_steps".into(),
        json!(counters.prefill_total_steps),
    );
    fields.insert("prefill_native_steps".into(), json!(0));
    fields.insert(
        "prefill_native_pct".into(),
        native_pct(counters.prefill_total_steps),
    );
    fields.insert("verify_total_rounds".into(), json!(verify_total));
    fields.insert("verify_native_rounds".into(), json!(0));
    fields.insert("verify_native_pct".into(), native_pct(verify_total));
    fields.insert("draft_total_rounds".into(), json!(draft_total));
    fields.insert("draft_native_rounds".into(), json!(0));
    fields.insert("draft_native_pct".into(), native_pct(draft_total));
    fields.insert("native_round_pct".into(), native_round_pct.clone());
    fields.insert("session_native_round_pct_weighted".into(), native_round_pct);
    fields.insert("decline_counters".into(), json!({}));
    fields.insert("top_decline_reason".into(), Value::Null);
    fields
}

/// The `native_engine` object and the flat `native_engine_*` fields.
pub(crate) fn native_engine_fields(reason: &str) -> Map<String, Value> {
    let mut fields = Map::new();
    fields.insert(
        "native_engine".into(),
        json!({
            "mode": "off",
            "replay": false,
            "available": false,
            "reason": reason,
            "sites": {},
            "switches_set": {},
        }),
    );
    fields.insert("native_engine_active".into(), json!(false));
    fields.insert("native_engine_api".into(), Value::Null);
    fields.insert("native_engine_version".into(), Value::Null);
    fields.insert("native_engine_reason".into(), json!(reason));
    fields
}

/// What the C6 runtime receipt can say about the Rust port. The shape follows
/// Python's receipt; native fields are zero/`null` and the implementation is
/// named so a reader can tell the receipt came from the port.
pub(crate) struct RuntimeReceipt<'a> {
    /// The server crate's version (not a native-engine version; that is
    /// reported as `null` beside `native_engine_active: false`).
    pub engine_version: &'a str,
    /// The served compute mode's wire name (`lossless`).
    pub compute_mode: &'a str,
    /// The detected chip tier, when known. The port does not detect one.
    pub chip_tier: Option<&'a str>,
    /// The execution profile digest.
    pub profile_digest: &'a str,
    /// Python's `smode_runtime` object.
    pub smode_runtime: &'a Value,
    /// Backends that served requests.
    pub served_backends: &'a [&'a str],
    /// Round counters.
    pub counters: &'a Counters,
    /// Memory plan `usable_bytes`.
    pub admitted_bytes: u64,
    /// MLX peak bytes.
    pub actual_peak_bytes: u64,
    /// Prompt tokens restored/matched from the session bank.
    pub prefix_matched_tokens: u64,
    /// Prompt tokens restored from the session bank.
    pub prefix_restored_tokens: u64,
    /// Prompt tokens recomputed instead of restored.
    pub prefix_recomputed_tokens: u64,
}

/// Build Python's `runtime_receipt` shape from the port's facts.
pub(crate) fn runtime_receipt(input: &RuntimeReceipt<'_>) -> Value {
    let counters = input.counters;
    let prefill_total = counters.prefill_total_steps;
    let verify_total = counters.verify_total_rounds;
    let draft_total = counters.draft_total_rounds;
    let native_round_pct = if verify_total == 0 && draft_total == 0 {
        Value::Null
    } else {
        json!(round4(0.0))
    };
    json!({
        "abi_version": 1,
        "engine_active": false,
        "engine_version": input.engine_version,
        "engine_api_version": 0,
        "engine_implementation": "mtplx-rs",
        "compute_mode": input.compute_mode,
        "chip_tier": input.chip_tier,
        "profile_digest": input.profile_digest,
        "phase_operators": [],
        "prefill_native_steps": 0,
        "prefill_total_steps": prefill_total,
        "prefill_native_pct": native_pct(prefill_total),
        "draft_native_rounds": 0,
        "draft_total_rounds": draft_total,
        "draft_native_pct": native_pct(draft_total),
        "verify_native_rounds": 0,
        "verify_total_rounds": verify_total,
        "verify_native_pct": native_pct(verify_total),
        "native_round_pct": native_round_pct,
        "total_rounds": verify_total,
        "native_rounds": 0,
        "decline_count": 0,
        "decline_counters": {},
        "smode_runtime": input.smode_runtime,
        "served_backends": input.served_backends,
        "top_decline_reason": null,
        "top_decline_reason_count": null,
        "admitted_bytes": input.admitted_bytes,
        "actual_peak_bytes": input.actual_peak_bytes,
        "prefix_matched_tokens": input.prefix_matched_tokens,
        "prefix_restored_tokens": input.prefix_restored_tokens,
        "prefix_recomputed_tokens": input.prefix_recomputed_tokens,
        "compile_count": 0,
        "rerecord_count": 0,
        "pipelines_created_while_serving": 0,
        "custom_metal_dispatches": 0,
        "mlx_recorded_dispatches": 0,
        "python_crossings": 0,
        "energy_source": null,
        "energy_joules": null,
        "native_program_launches": 0,
        "native_command_buffers": 0,
        "native_site_dispatches": {},
    })
}

/// One switch the Rust port's profile wiring reads.
struct ProfileSwitch {
    key: &'static str,
    /// The value the port's turbo profile asks for.
    turbo: Option<&'static str>,
    /// The port's effective value when the environment leaves it unset.
    default: Option<&'static str>,
    /// Whether an operator environment value beats the profile value, as the
    /// CLI's `apply_environment` does (`var_os` unset check).
    override_allowed: bool,
}

/// The switches the Rust port reads for its profile, draft head, FRSPEC and
/// production lanes. Python-only profile switches that the port never reads
/// are deliberately absent: reporting an expectation for a switch that does
/// nothing would be a receipt for a lane that is not armed.
const PROFILE_SWITCHES: &[ProfileSwitch] = &[
    ProfileSwitch {
        key: "MTPLX_RS_PROFILE",
        turbo: Some("turbo"),
        default: None,
        override_allowed: false,
    },
    // The turbo profile's production lanes (`production_flags.rs`).
    ProfileSwitch {
        key: "MTPLX_RS_FREE_QPRODUCT",
        turbo: Some("1"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_QSA_ROWS_ATTEND",
        turbo: Some("1"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_QSA_DENSE_VERIFY",
        turbo: Some("1"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_PRODUCTION_VERIFY",
        turbo: Some("1"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FUSED_HC_V3",
        turbo: Some("1"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FUSED_GDN_INPROJ",
        turbo: Some("1"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_QWEN4_HC_VERIFY_READ",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_PLE_FAST_DECODE",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_PLE_PRODUCTION",
        turbo: Some("1"),
        default: Some("0"),
        override_allowed: true,
    },
    // Lanes default off in the port, left off by turbo as well.
    ProfileSwitch {
        key: "MTPLX_RS_BLOCK_PREFILL_ALL",
        turbo: Some("0"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_WHOLE_VERIFY",
        turbo: Some("0"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_DEPTH_CONTROLLER",
        turbo: Some("0"),
        default: Some("0"),
        override_allowed: true,
    },
    // Draft-head and FRSPEC selection (`draft_head.rs`).
    ProfileSwitch {
        key: "MTPLX_RS_DRAFT_LM_HEAD_BITS",
        turbo: Some("4"),
        default: Some("4"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE",
        turbo: Some("64"),
        default: Some("64"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_RS_DRAFT_LM_HEAD_MODE",
        turbo: Some("affine"),
        default: Some("affine"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FRSPEC_DRAFT",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FRSPEC_VOCAB",
        turbo: Some("builtin:qwen38-code-64k"),
        default: Some("builtin:qwen38-code-64k"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FRSPEC_N",
        turbo: Some("65536"),
        default: Some("65536"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FRSPEC_PACK_BITS",
        turbo: Some("4"),
        default: Some("4"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FRSPEC_LEGACY",
        turbo: Some("0"),
        default: Some("0"),
        override_allowed: true,
    },
    // Lanes the port's runtime switches on by default (`switch_on`).
    ProfileSwitch {
        key: "MTPLX_BATCHED_DECODE",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_ROW_STABLE_BATCHED_DECODE",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_ROW_STABLE_QPRODUCT",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_ROW_STABLE_QMV",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_ROW_STABLE_DENSE_GEMV",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_ROW_STABLE_GREEDY_VERIFY",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_ROW_STABLE_ATTENTION_GROUPS",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_ROW_STABLE_SAMPLED_VERIFY",
        turbo: Some("0"),
        default: Some("0"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_QWEN4_PLE_PREFILL_LOOKAHEAD",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_QWEN4_PLE_DECODE_PREFETCH",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
    ProfileSwitch {
        key: "MTPLX_FUSED_GATE_UP",
        turbo: Some("1"),
        default: Some("1"),
        override_allowed: true,
    },
];

/// Python's `/health` `profile_env` and `profile.env`: for each switch the
/// port reads, the expectation of the active profile and the effective
/// observed value (the environment's setting, or the port default when
/// unset), plus whether an operator override is allowed and differs.
///
/// The status entry keeps Python's five keys: `expected`, `observed`,
/// `override_allowed`, `overridden`, `ok`. As in Python, `ok` stays
/// permissive for an allowed operator override; `overridden` is the truth
/// bit that the environment replaced the profile value.
pub(crate) fn profile_env(
    profile_name: &str,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> (Value, Value) {
    let turbo = profile_name.eq_ignore_ascii_case("turbo");
    let mut env = Map::new();
    let mut status = Map::new();
    for switch in PROFILE_SWITCHES {
        let explicit = lookup(switch.key);
        let expected = if switch.key == "MTPLX_RS_PROFILE" {
            if turbo {
                Some("turbo".to_owned())
            } else {
                Some(profile_name.to_owned())
            }
        } else if turbo {
            switch
                .turbo
                .map(str::to_owned)
                .or_else(|| switch.default.map(str::to_owned))
        } else {
            switch.default.map(str::to_owned)
        };
        let observed = explicit.clone().or_else(|| {
            if switch.key == "MTPLX_RS_PROFILE" {
                Some(profile_name.to_owned())
            } else {
                switch.default.map(str::to_owned)
            }
        });
        let explicit_set = explicit.as_deref().is_some_and(|value| !value.is_empty());
        let overridden = switch.override_allowed && explicit_set && explicit != expected;
        let ok = observed == expected || (switch.override_allowed && explicit_set);
        if let Some(expected) = &expected {
            env.insert(switch.key.to_owned(), json!(expected));
        }
        status.insert(
            switch.key.to_owned(),
            json!({
                "expected": expected,
                "observed": observed,
                "override_allowed": switch.override_allowed,
                "overridden": overridden,
                "ok": ok,
            }),
        );
    }
    (Value::Object(status), Value::Object(env))
}

/// The active profile's name, as `/health` reports it.
pub(crate) fn profile_name() -> String {
    std::env::var("MTPLX_RS_PROFILE")
        .ok()
        .filter(|name| !name.trim().is_empty())
        .unwrap_or_else(|| "rust".to_owned())
}

/// Truthful caveats for the active profile. They name what the port does not
/// share with Python's profile, so an operator does not read a Python receipt
/// into the Rust health body.
pub(crate) fn profile_caveats(profile_name: &str) -> Vec<&'static str> {
    let turbo = profile_name.eq_ignore_ascii_case("turbo");
    let mut caveats = Vec::new();
    if !turbo {
        caveats.push(
            "The Rust port wires a switch preset only for the turbo profile; other profile names report their name without a Python profile environment.",
        );
    }
    caveats.extend([
        "The Rust port serves MLX eager/compiled forwards; it has no C6 native engine or replay stack, so native_engine is inactive and native round counters are zero.",
        "Prefill, verify and draft round counters report the Rust scheduler's prefill chunks and the port's speculative rounds, not native-engine dispatches.",
        "Compiled verify, replay and Python-only profile switches are not armed by the port; its turbo preset uses MTPLX_RS_* lanes instead.",
        "The n-gram table is memory-mapped and touched lazily; no startup n-gram prewarm runs.",
        "Paged KV quantization and vLLM paged attention are not implemented; paged_kv_quantization is always off.",
        "The draft head is draft-only and target verification decides emitted tokens.",
    ]);
    caveats
}

/// Python's `/health` `ngram_prewarm`, reporting the port's lazy mapping.
/// The port has no startup prewarm: the table is mmap'd and
/// `madvise(MADV_WILLNEED)`ed per row run on first touch.
pub(crate) fn ngram_prewarm(table_bytes: u64) -> Value {
    let (mode, skipped_reason) = if table_bytes > 0 {
        (
            "lazy_mmap",
            "startup n-gram prewarm is not implemented in the Rust port; rows are madvise(MADV_WILLNEED)ed lazily",
        )
    } else {
        ("off", "the pack has no ngram-table.safetensors")
    };
    json!({
        "enabled": false,
        "mode": mode,
        "order": "row_runs",
        "table_bytes": table_bytes,
        "budget_bytes": null,
        "warmed_bytes": 0,
        "seconds": 0.0,
        "gib_per_s": null,
        "free_bytes": null,
        "reserved_bytes": null,
        "margin_bytes": null,
        "source": "rust_lazy_mmap",
        "skipped_reason": skipped_reason,
    })
}

/// The vLLM/paged-KV fields Python's `/health` publishes. The Rust port does
/// not implement paged attention or paged KV quantization, so the computed
/// fields are absent (`null`), `kv_quant` is `off`, and the detail says so.
pub(crate) fn vllm_paged_fields() -> Map<String, Value> {
    let mut fields = Map::new();
    fields.insert(
        "paged_kv_quantization_detail".into(),
        json!({"mode": "off", "implemented": false}),
    );
    for key in [
        "vllm_metal_paged_attn",
        "vllm_metal_paged_block_size",
        "vllm_metal_paged_num_blocks",
        "vllm_metal_paged_sliding_window",
        "vllm_metal_paged_partitioned_attn",
        "vllm_metal_paged_partition_threshold",
        "vllm_metal_paged_partition_size",
        "vllm_metal_paged_mtp_attn",
        "vllm_metal_paged_mtp_block_size",
        "vllm_metal_paged_mtp_num_blocks",
        "vllm_metal_paged_turboquant",
        "vllm_metal_paged_turboquant_k_quant",
        "vllm_metal_paged_turboquant_v_quant",
    ] {
        fields.insert(key.into(), Value::Null);
    }
    fields.insert("vllm_metal_paged_kv_quant".into(), json!("off"));
    fields
}

/// Python's flat `smart_fan_*` health fields, copied out of the nested
/// `thermal.smart` object.
pub(crate) fn smart_fan_fields(thermal: &Value) -> Map<String, Value> {
    let smart = thermal.get("smart");
    let field = |key: &str| smart.and_then(|smart| smart.get(key)).cloned();
    let mut fields = Map::new();
    for (out, source) in [
        ("smart_fan_active_count", "active_count"),
        ("smart_fan_last_transition_at", "last_transition_at"),
        ("smart_fan_last_error", "last_error"),
        ("smart_fan_target_verified", "target_verified"),
        ("smart_fan_actual_ramp_verified", "actual_ramp_verified"),
        ("smart_fan_ramp_latency_s", "ramp_latency_s"),
        ("smart_fan_actual_ramp_latency_s", "actual_ramp_latency_s"),
    ] {
        fields.insert(out.into(), field(source).unwrap_or(Value::Null));
    }
    fields
}

/// `aime_process_isolation` and `parent_runtime_released_for_aime`.
///
/// The Python server can launch a per-question worker process and release
/// the parent runtime. The Rust port serves AIME runs in-process against its
/// own server, so the parent runtime is never released and a per-question
/// isolation request is refused rather than silently ignored. The raw
/// environment value is still reported as Python reports it, so an operator
/// can see that isolation was requested.
pub(crate) fn aime_health_fields(lookup: &dyn Fn(&str) -> Option<String>) -> Map<String, Value> {
    let mut fields = Map::new();
    fields.insert(
        "aime_process_isolation".into(),
        lookup("MTPLX_AIME_PROCESS_ISOLATION").map_or(Value::Null, Value::String),
    );
    fields.insert("parent_runtime_released_for_aime".into(), json!(false));
    fields
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{
        Counters, NATIVE_ENGINE_REASON, aime_health_fields, native_engine_fields, ngram_prewarm,
        profile_env, round_fields, runtime_receipt, smart_fan_fields, vllm_paged_fields,
    };

    #[test]
    fn round_fields_are_zero_native_with_null_percentages_before_any_round() {
        let fields = round_fields(&Counters::default());
        assert_eq!(fields["prefill_total_steps"], 0);
        assert_eq!(fields["prefill_native_steps"], 0);
        assert_eq!(fields["prefill_native_pct"], Value::Null);
        assert_eq!(fields["verify_total_rounds"], 0);
        assert_eq!(fields["verify_native_pct"], Value::Null);
        assert_eq!(fields["native_round_pct"], Value::Null);
        assert_eq!(fields["decline_counters"], json!({}));
        assert_eq!(fields["top_decline_reason"], Value::Null);

        let fields = round_fields(&Counters {
            prefill_total_steps: 4,
            verify_total_rounds: 6,
            draft_total_rounds: 6,
        });
        assert_eq!(fields["prefill_total_steps"], 4);
        assert_eq!(fields["prefill_native_pct"], 0.0);
        assert_eq!(fields["verify_native_pct"], 0.0);
        assert_eq!(fields["draft_native_pct"], 0.0);
        assert_eq!(fields["native_round_pct"], 0.0);
        assert_eq!(fields["session_native_round_pct_weighted"], 0.0);
    }

    #[test]
    fn native_engine_says_why_it_is_inactive() {
        let fields = native_engine_fields(NATIVE_ENGINE_REASON);
        assert_eq!(fields["native_engine_active"], false);
        assert_eq!(fields["native_engine_api"], Value::Null);
        assert_eq!(fields["native_engine_version"], Value::Null);
        assert_eq!(fields["native_engine_reason"], NATIVE_ENGINE_REASON);
        assert_eq!(fields["native_engine"]["replay"], false);
        assert_eq!(fields["native_engine"]["sites"], json!({}));
    }

    #[test]
    fn runtime_receipt_reports_zero_native_rounds_and_real_totals() {
        let counters = Counters {
            prefill_total_steps: 3,
            verify_total_rounds: 5,
            draft_total_rounds: 5,
        };
        let smode = json!({"mode": "lossless", "speculation_active": "block-drafter"});
        let receipt = runtime_receipt(&super::RuntimeReceipt {
            engine_version: "0.1.0",
            compute_mode: "lossless",
            chip_tier: None,
            profile_digest: "abc",
            smode_runtime: &smode,
            served_backends: &["mtplx-rs"],
            counters: &counters,
            admitted_bytes: 100,
            actual_peak_bytes: 50,
            prefix_matched_tokens: 7,
            prefix_restored_tokens: 7,
            prefix_recomputed_tokens: 3,
        });
        assert_eq!(receipt["abi_version"], 1);
        assert_eq!(receipt["engine_active"], false);
        assert_eq!(receipt["engine_version"], "0.1.0");
        assert_eq!(receipt["engine_api_version"], 0);
        assert_eq!(receipt["engine_implementation"], "mtplx-rs");
        assert_eq!(receipt["compute_mode"], "lossless");
        assert_eq!(receipt["chip_tier"], Value::Null);
        assert_eq!(receipt["prefill_total_steps"], 3);
        assert_eq!(receipt["prefill_native_pct"], 0.0);
        assert_eq!(receipt["verify_total_rounds"], 5);
        assert_eq!(receipt["verify_native_pct"], 0.0);
        assert_eq!(receipt["draft_total_rounds"], 5);
        assert_eq!(receipt["draft_native_pct"], 0.0);
        assert_eq!(receipt["native_round_pct"], 0.0);
        assert_eq!(receipt["total_rounds"], 5);
        assert_eq!(receipt["native_rounds"], 0);
        assert_eq!(receipt["decline_count"], 0);
        assert_eq!(receipt["decline_counters"], json!({}));
        assert_eq!(receipt["smode_runtime"], smode);
        assert_eq!(receipt["served_backends"], json!(["mtplx-rs"]));
        assert_eq!(receipt["top_decline_reason"], Value::Null);
        assert_eq!(receipt["admitted_bytes"], 100);
        assert_eq!(receipt["actual_peak_bytes"], 50);
        assert_eq!(receipt["prefix_matched_tokens"], 7);
        assert_eq!(receipt["prefix_restored_tokens"], 7);
        assert_eq!(receipt["prefix_recomputed_tokens"], 3);
        assert_eq!(receipt["energy_source"], Value::Null);
        assert_eq!(receipt["native_site_dispatches"], json!({}));
    }

    #[test]
    fn profile_env_marks_turbo_switches_and_allowed_overrides() {
        let env = |key: &str| match key {
            "MTPLX_RS_PROFILE" => Some("turbo".to_owned()),
            "MTPLX_FUSED_HC_V3" => Some("1".to_owned()),
            "MTPLX_FUSED_GATE_UP" => Some("0".to_owned()),
            _ => None,
        };
        let (status, profile) = profile_env("turbo", &env);
        assert_eq!(profile["MTPLX_RS_PROFILE"], "turbo");
        assert_eq!(profile["MTPLX_RS_FREE_QPRODUCT"], "1");
        assert_eq!(profile["MTPLX_FRSPEC_VOCAB"], "builtin:qwen38-code-64k");
        assert_eq!(profile["MTPLX_FRSPEC_N"], "65536");

        let hc = &status["MTPLX_FUSED_HC_V3"];
        assert_eq!(hc["expected"], "1");
        assert_eq!(hc["observed"], "1");
        assert_eq!(hc["override_allowed"], true);
        assert_eq!(hc["overridden"], false);
        assert_eq!(hc["ok"], true);

        let in_proj = &status["MTPLX_FUSED_GDN_INPROJ"];
        assert_eq!(in_proj["expected"], "1");
        assert_eq!(in_proj["observed"], "0");
        assert_eq!(in_proj["override_allowed"], true);
        assert_eq!(in_proj["overridden"], false);
        assert_eq!(in_proj["ok"], false);

        let gate = &status["MTPLX_FUSED_GATE_UP"];
        assert_eq!(gate["expected"], "1");
        assert_eq!(gate["observed"], "0");
        assert_eq!(gate["overridden"], true);
        // An allowed override stays ok, as Python's profile_env_status does.
        assert_eq!(gate["ok"], true);

        // Unset switches report the port default.
        let free = &status["MTPLX_RS_FREE_QPRODUCT"];
        assert_eq!(free["expected"], "1");
        assert_eq!(free["observed"], "0");
        assert_eq!(free["overridden"], false);
        assert_eq!(free["ok"], false);
    }

    #[test]
    fn profile_env_without_turbo_uses_the_port_defaults() {
        let none = |_: &str| None;
        let (status, _) = profile_env("rust", &none);
        assert_eq!(status["MTPLX_RS_PROFILE"]["expected"], "rust");
        assert_eq!(status["MTPLX_RS_PROFILE"]["observed"], "rust");
        assert_eq!(status["MTPLX_RS_PROFILE"]["ok"], true);
        assert_eq!(status["MTPLX_RS_FREE_QPRODUCT"]["expected"], "0");
        assert_eq!(status["MTPLX_RS_FREE_QPRODUCT"]["ok"], true);
        assert_eq!(status["MTPLX_FUSED_HC_V3"]["expected"], "0");
        assert_eq!(status["MTPLX_FUSED_GDN_INPROJ"]["expected"], "0");
    }

    #[test]
    fn ngram_prewarm_reports_lazy_mapping_not_a_fake_warm() {
        let receipt = ngram_prewarm(12_800_287_096);
        assert_eq!(receipt["enabled"], false);
        assert_eq!(receipt["mode"], "lazy_mmap");
        assert_eq!(receipt["table_bytes"], 12_800_287_096_u64);
        assert_eq!(receipt["warmed_bytes"], 0);
        assert_eq!(receipt["seconds"], 0.0);
        assert_eq!(receipt["source"], "rust_lazy_mmap");
        assert!(
            receipt["skipped_reason"]
                .as_str()
                .is_some_and(|reason| reason.contains("lazily"))
        );
        let off = ngram_prewarm(0);
        assert_eq!(off["mode"], "off");
        assert_eq!(off["table_bytes"], 0);
    }

    #[test]
    fn vllm_paged_fields_are_null_and_off() {
        let fields = vllm_paged_fields();
        assert_eq!(fields["vllm_metal_paged_attn"], Value::Null);
        assert_eq!(fields["vllm_metal_paged_turboquant"], Value::Null);
        assert_eq!(fields["vllm_metal_paged_kv_quant"], "off");
        assert_eq!(
            fields["paged_kv_quantization_detail"],
            json!({"mode": "off", "implemented": false})
        );
    }

    #[test]
    fn smart_fan_fields_flatten_the_nested_thermal_payload() {
        let thermal = json!({
            "smart": {
                "active_count": 2,
                "last_transition_at": 12.5,
                "last_error": "boom",
                "target_verified": true,
                "actual_ramp_verified": false,
                "ramp_latency_s": 1.5,
                "actual_ramp_latency_s": 2.5
            }
        });
        let fields = smart_fan_fields(&thermal);
        assert_eq!(fields["smart_fan_active_count"], 2);
        assert_eq!(fields["smart_fan_last_transition_at"], 12.5);
        assert_eq!(fields["smart_fan_last_error"], "boom");
        assert_eq!(fields["smart_fan_target_verified"], true);
        assert_eq!(fields["smart_fan_actual_ramp_verified"], false);
        assert_eq!(fields["smart_fan_ramp_latency_s"], 1.5);
        assert_eq!(fields["smart_fan_actual_ramp_latency_s"], 2.5);
        let missing = smart_fan_fields(&json!({}));
        assert_eq!(missing["smart_fan_active_count"], Value::Null);
    }

    #[test]
    fn aime_fields_report_the_environment_and_never_claim_a_release() {
        let fields = aime_health_fields(&|key| {
            (key == "MTPLX_AIME_PROCESS_ISOLATION").then(|| "per_question".to_owned())
        });
        assert_eq!(fields["aime_process_isolation"], "per_question");
        assert_eq!(fields["parent_runtime_released_for_aime"], false);
        let unset = aime_health_fields(&|_| None);
        assert_eq!(unset["aime_process_isolation"], Value::Null);
    }
}
