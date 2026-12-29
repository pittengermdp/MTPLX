//! Native telemetry: the server's own state mapped onto the shared typed
//! schema, exported as one versioned binary frame.
//!
//! The JSON routes remain the compatibility surface. This module is the direct
//! Rust-to-Rust path: it reads the same counters and model facts without
//! flattening them through `serde_json::Value` on the consumer side.

use std::path::Path;
use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};
use mtplx_api::ApiError;
use mtplx_engine::EngineState;
use mtplx_telemetry::{
    BankEntryBytesTelemetry, BankEntryTelemetry, BankLimitsTelemetry, BankStatsTelemetry,
    BlockDrafterTelemetry, CommandBufferTelemetry, ContextCopyTelemetry, EnginePhase,
    EngineTelemetry, FanTelemetry, GuardDegradedStepTelemetry, GuardEventTelemetry,
    InFlightTelemetry, LastLookupTelemetry, LifetimeTelemetry, MemoryCapsTelemetry,
    MemoryPlanTelemetry, MemoryPressureTelemetry, MemoryTelemetry, ModelTelemetry,
    PrefillRatesTelemetry, PrefillWidthTelemetry, ProfileTelemetry, RequestSummaryTelemetry,
    RequestTelemetry, RollingTelemetry, RuntimeManifestTelemetry, SamplerTelemetry,
    SchedulerTelemetry, ServerTelemetry, SessionBankTelemetry, SettingTelemetry, SettingValue,
    SpeculationTelemetry, SsdTelemetry, SystemMemoryTelemetry, TelemetrySnapshot, ThermalTelemetry,
    ThinkingGuardTelemetry, ThroughputPointTelemetry, VerifyWidthTelemetry, WarmupTelemetry,
};
use serde_json::{Map, Value};

use crate::AppState;

/// The current Rust block drafter's compiled projection quantization. These
/// mirror `QUANT_BITS` and `QUANT_GROUP` in `mtplx-qwen4/src/block.rs`.
const BLOCK_DRAFTER_QUANT_BITS: u32 = 4;
const BLOCK_DRAFTER_QUANT_GROUP: u32 = 64;

/// `GET /v1/mtplx/telemetry`: one snapshot in the shared binary format.
///
/// # Errors
///
/// Encoding is infallible for a snapshot this module builds; if it ever fails,
/// the route answers with the server's normal JSON error shape.
pub(crate) async fn telemetry(State(state): State<Arc<AppState>>) -> Response {
    match mtplx_telemetry::encode(&snapshot(&state)) {
        Ok(bytes) => {
            let mut response = Response::new(Body::from(bytes));
            let headers = response.headers_mut();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static(mtplx_telemetry::CONTENT_TYPE),
            );
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            headers.insert(
                header::HeaderName::from_static(mtplx_telemetry::VERSION_HEADER),
                HeaderValue::from_str(&mtplx_telemetry::SCHEMA_VERSION.to_string())
                    .unwrap_or_else(|_| HeaderValue::from_static("0")),
            );
            response.into_response()
        }
        Err(error) => crate::http::error_response(&ApiError::server(error.to_string())),
    }
}

/// Read the model geometry and runtime manifest from a pack.
pub(super) fn model_telemetry(pack: &Path) -> ModelTelemetry {
    let root = json_file(&pack.join("config.json")).unwrap_or(Value::Null);
    let text = root.get("text_config").unwrap_or(&root);
    let layer_types = text.get("layer_types").and_then(Value::as_array);
    let layer_count = usize_at(text, "num_hidden_layers");
    let interval = usize_at(text, "full_attention_interval");
    let (full_layers, linear_layers) = if let Some(types) = layer_types {
        let count = |name: &str| {
            types
                .iter()
                .filter(|entry| entry.as_str() == Some(name))
                .count()
        };
        (
            Some(count("full_attention")),
            Some(count("linear_attention")),
        )
    } else if let (Some(layers), Some(interval)) = (layer_count, interval)
        && interval > 0
    {
        let full = layers / interval;
        (Some(full), Some(layers.saturating_sub(full)))
    } else {
        (None, None)
    };
    let manifest =
        json_file(&pack.join("mtplx_runtime.json")).map(|runtime| RuntimeManifestTelemetry {
            arch_id: string_at(&runtime, "arch_id"),
            model_family: string_at(&runtime, "model_family"),
            base_trunk: string_at(&runtime, "base_trunk"),
            mtplx_version: string_at(&runtime, "mtplx_version"),
            recommended_profile: string_at(&runtime, "recommended_profile"),
            mtp_depth_max: usize_at(&runtime, "mtp_depth_max"),
            public_model_id: string_at(&runtime, "public_model_id"),
        });
    let block_drafter = json_file(&pack.join("block_drafter/config.json")).map(|drafter| {
        let dflash = drafter.get("dflash_config").unwrap_or(&Value::Null);
        BlockDrafterTelemetry {
            layers: usize_at(&drafter, "num_hidden_layers"),
            block_size: usize_at(&drafter, "block_size").or_else(|| usize_at(dflash, "block_size")),
            target_layers: drafter
                .get("dflash_config")
                .and_then(|config| config.get("target_layer_ids"))
                .and_then(Value::as_array)
                .map(|layers| {
                    layers
                        .iter()
                        .filter_map(Value::as_u64)
                        .filter_map(|layer| usize::try_from(layer).ok())
                        .collect()
                })
                .unwrap_or_default(),
            draft_vocab_size: usize_at(&drafter, "draft_vocab_size")
                .or_else(|| usize_at(&drafter, "vocab_size")),
            sliding_window: usize_at(&drafter, "sliding_window"),
            attention_heads: usize_at(&drafter, "num_attention_heads"),
            kv_heads: usize_at(&drafter, "num_key_value_heads"),
            head_dim: usize_at(&drafter, "head_dim"),
            intermediate_size: usize_at(&drafter, "intermediate_size"),
            quant_bits: Some(BLOCK_DRAFTER_QUANT_BITS),
            quant_group_size: Some(BLOCK_DRAFTER_QUANT_GROUP),
        }
    });
    ModelTelemetry {
        model_type: string_at(text, "model_type").or_else(|| string_at(&root, "model_type")),
        architecture: root
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|architectures| architectures.first())
            .and_then(Value::as_str)
            .map(str::to_owned),
        precision: string_at(text, "dtype")
            .or_else(|| string_at(text, "torch_dtype"))
            .or_else(|| string_at(&root, "dtype"))
            .or_else(|| string_at(&root, "torch_dtype")),
        hidden_size: usize_at(text, "hidden_size"),
        layers: layer_count,
        attention_heads: usize_at(text, "num_attention_heads"),
        kv_heads: usize_at(text, "num_key_value_heads"),
        head_dim: usize_at(text, "head_dim"),
        full_attention_layers: full_layers,
        linear_attention_layers: linear_layers,
        full_attention_interval: interval,
        vocab_size: usize_at(text, "vocab_size"),
        max_position_embeddings: usize_at(text, "max_position_embeddings"),
        ngram_size: usize_at(text, "ngram_size"),
        experts: usize_at(text, "num_experts"),
        experts_per_token: usize_at(text, "num_experts_per_tok"),
        moe_intermediate_size: usize_at(text, "moe_intermediate_size"),
        shared_expert_intermediate_size: usize_at(text, "shared_expert_intermediate_size"),
        indexer_heads: usize_at(text, "indexer_n_heads"),
        indexer_kv_heads: usize_at(text, "indexer_kv_heads"),
        indexer_head_dim: usize_at(text, "indexer_head_dim"),
        indexer_compress_ratio: usize_at(text, "indexer_compress_ratio"),
        indexer_budget: usize_at(text, "indexer_budget"),
        mtp_layers: usize_at(text, "mtp_num_hidden_layers"),
        ple_layers: text
            .get("ple_layer_ids")
            .and_then(Value::as_array)
            .map(|layers| {
                layers
                    .iter()
                    .filter_map(Value::as_u64)
                    .filter_map(|layer| usize::try_from(layer).ok())
                    .collect()
            })
            .unwrap_or_default(),
        manifest,
        block_drafter,
    }
}

/// Build the current native snapshot from the same state the JSON routes read.
pub(super) fn snapshot(state: &AppState) -> TelemetrySnapshot {
    let status = state.backend.status();
    let now = super::unix_seconds();
    let uptime = state.started.elapsed().as_secs_f64();
    let telemetry = &state.telemetry;
    let inner = super::lock(&telemetry.inner);
    let prefill_samples = inner.prefill.len();
    let in_flight = inner
        .in_flight
        .iter()
        .map(|(id, request)| {
            let row = request.row(id, &state.model_id);
            in_flight_telemetry(&row)
        })
        .collect();
    let recent = inner.recent.iter().filter_map(request_telemetry).collect();
    let rolling = rolling_telemetry(&super::rolling(&inner));
    let mut prefill_tokens = 0_u64;
    let mut prefill_time = 0.0_f64;
    let mut prefill_peak: Option<f64> = None;
    for row in &inner.prefill {
        prefill_tokens += row
            .get("new_prefill_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        prefill_time += row
            .get("prompt_eval_time_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if let Some(rate) = row.get("prefill_tok_s").and_then(Value::as_f64) {
            prefill_peak = Some(prefill_peak.map_or(rate, |peak| peak.max(rate)));
        }
    }
    let lifetime = LifetimeTelemetry {
        started_at_s: telemetry.started_s,
        uptime_s: uptime,
        prompt_tokens_total: inner.lifetime.prompt_tokens,
        completion_tokens_total: inner.lifetime.completion_tokens,
        cached_tokens_total: inner.lifetime.cached_tokens,
        tokens_total: inner.lifetime.prompt_tokens + inner.lifetime.completion_tokens,
        requests_total: inner.lifetime.requests,
        cancelled_total: inner.lifetime.cancelled,
    };
    drop(inner);
    let prefill_rates = PrefillRatesTelemetry {
        tokens: prefill_tokens,
        compute_time_s: prefill_time,
        peak_tok_s: prefill_peak,
        samples: prefill_samples,
        capacity: super::PREFILL_CAPACITY,
    };
    let profile = super::profile(state);
    let phase = engine_phase(&status.state);
    let generation = generation_mode(&status, phase);
    let available_generation_modes = available_modes(&status);
    let engine = EngineTelemetry {
        phase,
        error: match &status.state {
            EngineState::Failed(message) => Some(message.clone()),
            EngineState::Loading
            | EngineState::Ready
            | EngineState::Busy
            | EngineState::Stopped => None,
        },
        load_seconds: status.load_seconds,
        requests_served: status.requests_served,
        tokens_generated: status.tokens_generated,
        last_prompt_tokens: status.last_prompt_tokens,
        last_decode_tokens_per_second: status.last_decode_tokens_per_second,
        last_prefill_tokens_per_second: status.last_prefill_tokens_per_second,
        generation_mode: generation.to_owned(),
        mtp_depth: status.mtp_depth,
        block_width: status.block_width,
        adaptive_block_width: status.adaptive_block_width,
        sampled_speculation: status.sampled_speculation,
        draft_temperature: status.draft_temperature,
        last_acceptance_rate: status.last_acceptance_rate,
        block_prefix_restore: status.block_prefix_restore,
        context_limit: status.context_limit,
        prefill_width: status.prefill_width.map(|width| PrefillWidthTelemetry {
            chunk: width.chunk,
            pinned: width.pinned,
            coalesce: width.coalesce,
        }),
        warmup: status.warmup.as_ref().map(|warmup| WarmupTelemetry {
            tokens: warmup.tokens,
            completion_tokens: warmup.completion_tokens,
            seconds: warmup.seconds,
            error: warmup.error.clone(),
        }),
        memory_caps: status.memory_caps.as_ref().map(memory_caps_telemetry),
    };
    let scheduler = SchedulerTelemetry {
        queued_requests: status.queued_requests,
        active_requests: status.active_requests,
        active_generated_tokens: status.active_generated_tokens,
        admitted: status.scheduler.admitted,
        cancelled: status.scheduler.cancelled,
        prefill_chunks: status.scheduler.prefill_chunks,
        decode_rounds: status.scheduler.decode_rounds,
        prefill_preemptions: status.scheduler.prefill_preemptions,
        batched_forwards: status.batched_forwards,
        batched_mtp_rounds: status.batched_mtp_rounds,
        largest_batch: status.largest_batch,
    };
    let plan = super::memory_plan_typed(state);
    let memory = memory_telemetry(
        &status,
        &plan,
        mtplx_thermal::os_memory::phys_footprint_bytes(None),
    );
    let memory_pressure = memory_pressure_telemetry(&state.pressure.snapshot());
    TelemetrySnapshot {
        schema_version: mtplx_telemetry::SCHEMA_VERSION,
        captured_at_s: now,
        uptime_s: uptime,
        server: ServerTelemetry {
            implementation: "mtplx-rs".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
            pack: status.pack.clone(),
            model_id: state.model_id.clone(),
            model_path: telemetry.model_path.clone(),
            started_at_s: telemetry.started_s,
            profile_digest: telemetry.profile_digest.clone(),
            healthy: phase != EnginePhase::Failed && phase != EnginePhase::Stopped,
            available_generation_modes,
        },
        profile: profile_telemetry(&profile),
        model: telemetry.model.clone(),
        engine,
        scheduler,
        requests: RequestTelemetry {
            in_flight,
            recent,
            rolling,
            prefill_rates,
            lifetime,
        },
        memory,
        memory_plan: Some(memory_plan_telemetry(&plan)),
        memory_pressure,
        session_bank: session_bank(status.session_bank.as_ref(), status.bank_report.as_ref()),
        thermal: Some(thermal_telemetry(state)),
        settings: crate::settings_view::current(state)
            .iter()
            .map(|(key, value)| SettingTelemetry {
                key: key.clone(),
                value: setting_value(value),
            })
            .collect(),
    }
}

fn json_file(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn usize_at(value: &Value, key: &str) -> Option<usize> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

fn string_at(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn engine_phase(state: &EngineState) -> EnginePhase {
    match state {
        EngineState::Loading => EnginePhase::Loading,
        EngineState::Ready => EnginePhase::Ready,
        EngineState::Busy => EnginePhase::Busy,
        EngineState::Failed(_) => EnginePhase::Failed,
        EngineState::Stopped => EnginePhase::Stopped,
    }
}

fn generation_mode(status: &mtplx_engine::EngineStatus, phase: EnginePhase) -> &'static str {
    if phase == EnginePhase::Failed || phase == EnginePhase::Stopped {
        return "ar";
    }
    if let Some(mode) = status.generation_mode.as_deref() {
        return match mode {
            "mtp" => "mtp",
            "block-drafter" => "block-drafter",
            _ => "ar",
        };
    }
    if status.block_width.is_some() && status.mtp_depth.is_none() {
        "block-drafter"
    } else if status.mtp_depth.is_some() {
        "mtp"
    } else {
        "ar"
    }
}

fn available_modes(status: &mtplx_engine::EngineStatus) -> Vec<String> {
    let mut modes = vec!["ar".to_owned()];
    if status.mtp_depth.is_some() {
        modes.push("mtp".to_owned());
    }
    if status.block_width.is_some() {
        modes.push("block-drafter".to_owned());
    }
    modes
}

fn memory_caps_telemetry(caps: &mtplx_engine::memory::MemoryCaps) -> MemoryCapsTelemetry {
    MemoryCapsTelemetry {
        applied: caps.applied,
        total_ram_bytes: caps.total_ram_bytes,
        memory_limit_bytes: caps.memory_limit_bytes,
        memory_limit_source: caps.memory_limit_source.clone(),
        wired_limit_bytes: caps.wired_limit_bytes,
        wired_limit_requested_bytes: caps.wired_limit_requested_bytes,
        system_wired_limit_bytes: caps.system_wired_limit_bytes,
        error: caps.error.clone(),
        command_buffer: caps
            .command_buffer
            .as_ref()
            .map(|rule| CommandBufferTelemetry {
                value_mb: rule.value_mb,
                source: rule.source.clone(),
            }),
    }
}

/// The memory block: MLX use, startup caps and the attribution fields of
/// `/v1/mtplx/snapshot`'s `mem`.
fn memory_telemetry(
    status: &mtplx_engine::EngineStatus,
    plan: &mtplx_engine::memory_plan::MemoryPlan,
    footprint_bytes: Option<u64>,
) -> MemoryTelemetry {
    let weights = if plan.available {
        plan.model_weights_bytes
    } else {
        0
    };
    let bank_bytes = status.session_bank.as_ref().map_or(0, |bank| bank.bytes);
    let attribution = crate::memory_footprint::memory_attribution(
        status.mlx_active_bytes.map(usize_to_u64),
        status.mlx_cache_bytes.map(usize_to_u64),
        weights,
        bank_bytes,
        footprint_bytes,
    );
    MemoryTelemetry {
        active_bytes: status.mlx_active_bytes.map(usize_to_u64),
        cache_bytes: status.mlx_cache_bytes.map(usize_to_u64),
        peak_bytes: status.mlx_peak_bytes.map(usize_to_u64),
        vision_resident_bytes: status.vision_resident_bytes,
        model_weights_bytes: attribution_u64(&attribution, "model_weights_bytes"),
        session_bank_bytes: attribution_u64(&attribution, "session_bank_bytes"),
        generation_working_bytes: attribution_u64(&attribution, "generation_working_bytes"),
        phys_footprint_bytes: attribution_u64(&attribution, "phys_footprint_bytes"),
        host_overhang_bytes: attribution_u64(&attribution, "host_overhang_bytes"),
        caps: status.memory_caps.as_ref().map(memory_caps_telemetry),
    }
}

fn attribution_u64(attribution: &Value, key: &str) -> Option<u64> {
    attribution.get(key).and_then(Value::as_u64)
}

/// The pressure-guard block: live readings, guard health and the last eight
/// events, in the typed schema.
fn memory_pressure_telemetry(
    snapshot: &crate::memory_guard::PressureSnapshot,
) -> MemoryPressureTelemetry {
    let health = &snapshot.health;
    MemoryPressureTelemetry {
        level: snapshot.level,
        source: snapshot.source.clone(),
        allocator_fraction: snapshot.allocator_fraction,
        system_available_bytes: snapshot.system_available_bytes,
        guard_degraded: health
            .get("guard_degraded")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        degraded: health
            .get("degraded")
            .and_then(Value::as_array)
            .map(|steps| {
                steps
                    .iter()
                    .filter_map(guard_degraded_step_telemetry)
                    .collect()
            })
            .unwrap_or_default(),
        guard_errors: health.get("errors").and_then(Value::as_u64).unwrap_or(0),
        guard_last_error: health
            .get("last_error")
            .and_then(guard_degraded_step_telemetry),
        events: snapshot.events.iter().map(guard_event_telemetry).collect(),
    }
}

fn guard_degraded_step_telemetry(value: &Value) -> Option<GuardDegradedStepTelemetry> {
    value.as_object()?;
    Some(GuardDegradedStepTelemetry {
        location: string_at(value, "where").unwrap_or_default(),
        error: string_at(value, "error").unwrap_or_default(),
        ts: f64_at(value, "ts").unwrap_or(0.0),
    })
}

/// Parse one guard event. Known `pressure_trim` fields become typed values;
/// every other field, or a value whose type does not fit, is carried in
/// [`GuardEventTelemetry::detail`] so a future action is never truncated.
fn guard_event_telemetry(value: &Value) -> GuardEventTelemetry {
    let Some(object) = value.as_object() else {
        return GuardEventTelemetry {
            detail: Some(setting_value(value)),
            ..GuardEventTelemetry::default()
        };
    };
    let mut event = GuardEventTelemetry::default();
    let mut detail = Vec::new();
    for (key, value) in object {
        let modeled = match key.as_str() {
            "ts" => {
                if value.is_null() {
                    true
                } else if let Some(ts) = value.as_f64() {
                    event.ts = ts;
                    true
                } else {
                    false
                }
            }
            "action" => {
                if value.is_null() {
                    true
                } else if let Some(action) = value.as_str() {
                    action.clone_into(&mut event.action);
                    true
                } else {
                    false
                }
            }
            "level" => parse_optional(
                value,
                |value| value.as_u64().and_then(|raw| u8::try_from(raw).ok()),
                &mut event.level,
            ),
            "level_source" => parse_optional(
                value,
                |value| value.as_str().map(str::to_owned),
                &mut event.level_source,
            ),
            "allocator_fraction" => {
                parse_optional(value, Value::as_f64, &mut event.allocator_fraction)
            }
            "system_available_bytes" => {
                parse_optional(value, Value::as_u64, &mut event.system_available_bytes)
            }
            "system_thrashing" => {
                parse_optional(value, Value::as_bool, &mut event.system_thrashing)
            }
            "system_compressor_full" => {
                parse_optional(value, Value::as_bool, &mut event.system_compressor_full)
            }
            "system_memory" => {
                parse_optional(value, system_memory_telemetry, &mut event.system_memory)
            }
            "phys_footprint_bytes" => {
                parse_optional(value, Value::as_u64, &mut event.phys_footprint_bytes)
            }
            "bank_entries_evicted" => parse_optional(
                value,
                |value| value.as_u64().and_then(|raw| usize::try_from(raw).ok()),
                &mut event.bank_entries_evicted,
            ),
            "bank_bytes_after" => parse_optional(value, Value::as_u64, &mut event.bank_bytes_after),
            "deferred_s" => parse_optional(value, Value::as_f64, &mut event.deferred_s),
            "trim_error" => parse_optional(
                value,
                |value| value.as_str().map(str::to_owned),
                &mut event.trim_error,
            ),
            "guard_degraded" => parse_optional(value, Value::as_bool, &mut event.guard_degraded),
            _ => false,
        };
        if !modeled {
            detail.push((key.clone(), setting_value(value)));
        }
    }
    if !detail.is_empty() {
        event.detail = Some(SettingValue::Object(detail));
    }
    event
}

/// Bind an optional typed field. A `null` value is modeled as `None`; a value
/// of the wrong type leaves the slot empty and returns `false` so the caller
/// keeps the raw value in the event's detail object.
fn parse_optional<T>(
    value: &Value,
    parse: impl FnOnce(&Value) -> Option<T>,
    slot: &mut Option<T>,
) -> bool {
    if value.is_null() {
        return true;
    }
    let Some(parsed) = parse(value) else {
        return false;
    };
    *slot = Some(parsed);
    true
}

/// One event's `system_memory` reading, in the probe's JSON shape.
fn system_memory_telemetry(value: &Value) -> Option<SystemMemoryTelemetry> {
    value.as_object()?;
    Some(SystemMemoryTelemetry {
        available_bytes: u64_at(value, "available_bytes").unwrap_or(0),
        total_bytes: u64_at(value, "total_bytes").unwrap_or(0),
        memorystatus_level: i64_at(value, "memorystatus_level")
            .and_then(|level| i32::try_from(level).ok())
            .unwrap_or(0),
        free_bytes: u64_at(value, "free_bytes"),
        file_backed_bytes: u64_at(value, "file_backed_bytes"),
        wired_bytes: u64_at(value, "wired_bytes"),
        compressor_bytes: u64_at(value, "compressor_bytes"),
        swap_used_bytes: u64_at(value, "swap_used_bytes"),
        inactive_bytes: u64_at(value, "inactive_bytes"),
        purgeable_bytes: u64_at(value, "purgeable_bytes"),
        speculative_bytes: u64_at(value, "speculative_bytes"),
        internal_bytes: u64_at(value, "internal_bytes"),
        reclaimable_inactive_credit_bytes: u64_at(value, "reclaimable_inactive_credit_bytes"),
    })
}

fn memory_plan_telemetry(plan: &mtplx_engine::memory_plan::MemoryPlan) -> MemoryPlanTelemetry {
    MemoryPlanTelemetry {
        available: plan.available,
        unavailable_reason: plan.unavailable_reason.clone(),
        total_ram_bytes: plan.total_ram_bytes,
        memory_budget_bytes: plan.memory_budget_bytes,
        usable_bytes: plan.usable_bytes,
        model_weights_bytes: plan.model_weights_bytes,
        ngram_table_streamed_bytes: plan.ngram_table_streamed_bytes,
        kv_bytes_per_token: plan.kv_bytes_per_token,
        kv_quantization: plan.kv_quantization.clone(),
        compute_mode: plan.compute_mode.clone(),
        kv_mode: plan.kv_mode.clone(),
        lanes: plan.lanes,
        kv_bytes_per_token_effective: plan.kv_bytes_per_token_effective,
        aux_bytes_per_token: plan.aux_bytes_per_token,
        fixed_cache_bytes: plan.fixed_cache_bytes,
        prefill_transient_bytes_per_token: plan.prefill_transient_bytes_per_token,
        attention_kv_copy_bytes_per_token: plan.attention_kv_copy_bytes_per_token,
        mtp_history_bytes_per_token: plan.mtp_history_bytes_per_token,
        coarse_draft_vocab_bytes: plan.coarse_draft_vocab_bytes,
        block_drafter_bytes: plan.block_drafter_bytes,
        gdn_undo_snapshot_bytes: plan.gdn_undo_snapshot_bytes,
        os_headroom_bytes: plan.os_headroom_bytes,
        model_fits: plan.model_fits,
        context_window_fit: plan.context_window_fit,
        context_window_resolved: plan.context_window_resolved,
        context_machine_bound: plan.context_machine_bound,
        context_overcommitted: plan.context_overcommitted,
        kv_reserve_tokens: plan.kv_reserve_tokens,
        kv_reserve_bytes: plan.kv_reserve_bytes,
        bank_idle_max_bytes: plan.bank_idle_max_bytes,
        bank_steady_bytes: plan.bank_steady_bytes,
        runtime_transients_bytes: plan.runtime_transients_bytes,
        bank_floor_bytes: plan.bank_floor_bytes,
        tight_machine: plan.tight_machine,
        headroom_bytes: plan.headroom_bytes,
        usable_source: plan.usable_source.clone(),
        notes: plan.notes.clone(),
    }
}

fn profile_telemetry(profile: &Value) -> ProfileTelemetry {
    let sampler = profile.get("sampler").unwrap_or(&Value::Null);
    ProfileTelemetry {
        name: string_at(profile, "name").unwrap_or_default(),
        runtime_profile: string_at(profile, "runtime_profile").unwrap_or_default(),
        summary: string_at(profile, "summary").unwrap_or_default(),
        resolved_reasoning_effort: string_at(profile, "resolved_reasoning_effort")
            .unwrap_or_default(),
        sampler: SamplerTelemetry {
            temperature: sampler
                .get("temperature")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            top_p: sampler.get("top_p").and_then(Value::as_f64).unwrap_or(1.0),
            top_k: sampler.get("top_k").and_then(Value::as_i64).unwrap_or(0),
        },
    }
}

fn in_flight_telemetry(row: &Value) -> InFlightTelemetry {
    let progress = row.get("last_progress").unwrap_or(&Value::Null);
    InFlightTelemetry {
        request_id: string_at(row, "request_id").unwrap_or_default(),
        endpoint: string_at(row, "endpoint").unwrap_or_default(),
        session_id: string_at(row, "session_id"),
        model: string_at(row, "model").unwrap_or_default(),
        started_s: f64_at(row, "started_s").unwrap_or(0.0),
        age_s: f64_at(row, "age_s").unwrap_or(0.0),
        prompt_preview: string_at(row, "prompt_preview").unwrap_or_default(),
        prompt_tokens: usize_at(row, "prompt_tokens").unwrap_or(0),
        cancelled: row
            .get("cancelled")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        generated_tokens: usize_at(progress, "generated_tokens")
            .or_else(|| usize_at(progress, "completion_tokens"))
            .unwrap_or(0),
        decode_elapsed_s: f64_at(progress, "decode_elapsed_s").unwrap_or(0.0),
        decode_tok_s: f64_at(progress, "decode_tok_s"),
    }
}

fn request_telemetry(row: &Value) -> Option<RequestSummaryTelemetry> {
    let prompt_tokens = usize_at(row, "prompt_tokens")?;
    let completion_tokens = usize_at(row, "completion_tokens").unwrap_or(0);
    Some(RequestSummaryTelemetry {
        request_id: string_at(row, "request_id").unwrap_or_default(),
        endpoint: string_at(row, "endpoint").unwrap_or_default(),
        session_id: string_at(row, "session_id"),
        model: string_at(row, "model").unwrap_or_default(),
        prompt_tokens,
        cached_tokens: usize_at(row, "cached_tokens").unwrap_or(0),
        new_prefill_tokens: usize_at(row, "new_prefill_tokens").unwrap_or(prompt_tokens),
        cache_source: string_at(row, "cache_source"),
        session_cache_hit: row
            .get("session_cache_hit")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        cache_miss_reason: string_at(row, "cache_miss_reason"),
        completion_tokens,
        generated_tokens: usize_at(row, "generated_tokens").unwrap_or(completion_tokens),
        prompt_eval_time_s: f64_at(row, "prompt_eval_time_s").unwrap_or(0.0),
        prefill_tok_s: f64_at(row, "prefill_tok_s"),
        prefill_compute_tok_s: f64_at(row, "prefill_compute_tok_s"),
        ttft_s: f64_at(row, "ttft_s").unwrap_or(0.0),
        decode_elapsed_s: f64_at(row, "decode_elapsed_s").unwrap_or(0.0),
        decode_tok_s: f64_at(row, "decode_tok_s"),
        request_elapsed_s: f64_at(row, "request_elapsed_s").unwrap_or(0.0),
        request_tok_s: f64_at(row, "request_tok_s"),
        drafted_tokens: usize_at(row, "drafted_tokens").unwrap_or(0),
        accepted_drafts: usize_at(row, "accepted_drafts").unwrap_or(0),
        finish_reason: string_at(row, "finish_reason").unwrap_or_default(),
        request_cancelled: row
            .get("request_cancelled")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        completed_at_s: f64_at(row, "completed_at_s").unwrap_or(0.0),
        context_len: usize_at(row, "context_len").unwrap_or(0),
        warmup: row.get("warmup").and_then(Value::as_bool).unwrap_or(false),
        session_restore_mode: string_at(row, "session_restore_mode"),
        request_session_source: string_at(row, "request_session_source"),
        session_restore_seconds: f64_at(row, "session_restore_seconds"),
        session_restore_precision: string_at(row, "session_restore_precision"),
        speculation: row.get("speculation").and_then(speculation_telemetry),
        thinking_guard: row
            .get("thinking_guard")
            .and_then(Value::as_object)
            .and_then(thinking_guard_telemetry),
        request_thinking_budget: usize_at(row, "request_thinking_budget"),
        request_thinking_budget_field: string_at(row, "request_thinking_budget_field"),
    })
}

fn speculation_telemetry(value: &Value) -> Option<SpeculationTelemetry> {
    let value = value.as_object()?;
    Some(SpeculationTelemetry {
        depth: value
            .get("depth")
            .and_then(Value::as_u64)
            .map_or(0, |value| usize::try_from(value).unwrap_or(usize::MAX)),
        drafted_tokens: value.get("drafted_tokens").and_then(Value::as_u64)?,
        accepted_drafts: value
            .get("accepted_drafts")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        verify_calls: value
            .get("verify_calls")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        drafted_by_depth: u64_array(value.get("drafted_by_depth")),
        accepted_by_depth: u64_array(value.get("accepted_by_depth")),
        verify_widths: value
            .get("verify_width_counts")
            .and_then(Value::as_object)
            .map(|widths| {
                widths
                    .iter()
                    .filter_map(|(width, calls)| {
                        Some(VerifyWidthTelemetry {
                            width: width.parse().ok()?,
                            calls: calls.as_u64()?,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default(),
        draft_seconds: value
            .get("draft_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        verify_seconds: value
            .get("verify_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        chain_seconds: value
            .get("chain_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        row_read_seconds: value
            .get("row_read_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        commit_seconds: value
            .get("commit_seconds")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        context_copy: value.get("context_copy").and_then(context_copy_telemetry),
    })
}

fn u64_array(value: Option<&Value>) -> Vec<u64> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_u64).collect())
        .unwrap_or_default()
}

fn context_copy_telemetry(value: &Value) -> Option<ContextCopyTelemetry> {
    let value = value.as_object()?;
    Some(ContextCopyTelemetry {
        probes: value.get("probes").and_then(Value::as_u64).unwrap_or(0),
        hits: value.get("hits").and_then(Value::as_u64).unwrap_or(0),
        rounds: value.get("rounds").and_then(Value::as_u64).unwrap_or(0),
        drafted_tokens: value
            .get("drafted_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        accepted_drafts: value
            .get("accepted_drafts")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        full_blocks: value
            .get("full_blocks")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        promotions: value.get("promotions").and_then(Value::as_u64).unwrap_or(0),
        suspensions: value
            .get("suspensions")
            .and_then(Value::as_u64)
            .unwrap_or(0),
    })
}

fn thinking_guard_telemetry(value: &Map<String, Value>) -> Option<ThinkingGuardTelemetry> {
    if value.is_empty() {
        return None;
    }
    Some(ThinkingGuardTelemetry {
        enabled: value
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        budget_tokens: usize_value(value.get("budget_tokens")).unwrap_or(0),
        think_tokens: usize_value(value.get("think_tokens")).unwrap_or(0),
        engaged: value
            .get("engaged")
            .and_then(Value::as_str)
            .map(str::to_owned),
        forced_emitted: usize_value(value.get("forced_emitted")).unwrap_or(0),
        closed_at: usize_value(value.get("closed_at")),
        dormant: value
            .get("dormant")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        natural_closes: usize_value(value.get("natural_closes")).unwrap_or(0),
        reopens: usize_value(value.get("reopens")).unwrap_or(0),
        novelty_close: value
            .get("novelty_close")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        reentry_banned_positions: usize_value(value.get("reentry_banned_positions")).unwrap_or(0),
    })
}

fn rolling_telemetry(value: &Value) -> RollingTelemetry {
    RollingTelemetry {
        window_s: f64_at(value, "window_s").unwrap_or(0.0),
        count: usize_at(value, "count").unwrap_or(0),
        min: f64_at(value, "min"),
        max: f64_at(value, "max"),
        mean: f64_at(value, "mean"),
        p50: f64_at(value, "p50"),
        p95: f64_at(value, "p95"),
        sticky_all_time_max: f64_at(value, "sticky_all_time_max").unwrap_or(0.0),
        sticky_all_time_when_s: f64_at(value, "sticky_all_time_when_s").unwrap_or(0.0),
        all_time_min: f64_at(value, "all_time_min"),
        history: value
            .get("history")
            .and_then(Value::as_array)
            .map(|history| {
                history
                    .iter()
                    .filter_map(|point| {
                        Some(ThroughputPointTelemetry {
                            t: f64_at(point, "t")?,
                            tok_s: f64_at(point, "tok_s")?,
                            session_id: string_at(point, "session_id"),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default(),
    }
}

fn session_bank(
    stats: Option<&mtplx_engine::BankStats>,
    report: Option<&mtplx_engine::BankReport>,
) -> Option<SessionBankTelemetry> {
    let stats = stats.or_else(|| report.map(|report| &report.stats))?;
    Some(SessionBankTelemetry {
        stats: BankStatsTelemetry {
            entries: stats.entries,
            bytes: stats.bytes,
            hits: stats.hits,
            misses: stats.misses,
            evicted: stats.evicted,
            ssd: stats.ssd.as_ref().map(|ssd| SsdTelemetry {
                entries: ssd.entries,
                bytes: ssd.bytes,
                cap: ssd.cap,
                pending: ssd.pending,
                staged: ssd.staged,
                written: ssd.written,
                dropped: ssd.dropped,
                skipped_short: ssd.skipped_short,
                min_prefix_tokens: ssd.min_prefix_tokens,
                failed: ssd.failed,
                hits: ssd.hits,
                busy_skips: ssd.busy_skips,
                last_error: ssd.last_error.clone(),
            }),
            ssd_error: stats.ssd_error.clone(),
            last_entry: stats
                .last_entry
                .as_ref()
                .map(|entry| BankEntryBytesTelemetry {
                    tokens: entry.tokens,
                    checkpoints: entry.checkpoints,
                    checkpoint_bytes: entry.checkpoint_bytes,
                    positional_bytes: entry.positional_bytes,
                    head_bytes: entry.head_bytes,
                    ring_bytes: entry.ring_bytes,
                }),
        },
        limits: report.map(|report| BankLimitsTelemetry {
            max_entries: report.limits.max_entries,
            max_bytes: report.limits.max_bytes,
            per_session_max_bytes: report.limits.per_session_max_bytes,
            per_session_max_entries: report.limits.per_session_max_entries,
            idle_ttl_s: report.limits.idle_ttl_s,
        }),
        entries: report
            .map(|report| {
                report
                    .entries
                    .iter()
                    .map(|entry| BankEntryTelemetry {
                        session_id: entry.session_id.clone(),
                        tokens: entry.tokens,
                        prompt_len: entry.prompt_len,
                        checkpoints: entry.checkpoints.clone(),
                        bytes: entry.bytes,
                        created_unix_s: entry.created_unix_s,
                        last_access_unix_s: entry.last_access_unix_s,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        last_lookup: report
            .and_then(|report| report.last_lookup.as_ref())
            .map(|lookup| LastLookupTelemetry {
                prompt_len: lookup.prompt_len,
                session_id: lookup.session_id.clone(),
                hit: lookup.hit,
                miss_reason: lookup.miss_reason.clone(),
                cached_tokens: lookup.cached_tokens,
                new_prefill_tokens: lookup.new_prefill_tokens,
                source: lookup.source.clone(),
                restore_seconds: lookup.restore_seconds,
                best_session_id: lookup.best_session_id.clone(),
                best_prefix_len: lookup.best_prefix_len,
                common_prefix_tokens: lookup.common_prefix_tokens,
                divergence_at_token: lookup.divergence_at_token,
                exact_prefix_match: lookup.exact_prefix_match,
            }),
        ssd_dir: report.and_then(|report| report.ssd_dir.clone()),
        ssd_write_only: report.is_some_and(|report| report.ssd_write_only),
    })
}

fn thermal_telemetry(state: &AppState) -> ThermalTelemetry {
    let fans = state.fans();
    let health = fans.health_payload();
    let smart = health.get("smart").unwrap_or(&Value::Null);
    let sample = fans.last_sample();
    let summary = sample
        .as_ref()
        .and_then(|sample| sample.get("thermal"))
        .unwrap_or(&Value::Null);
    let readings = summary
        .get("fans")
        .and_then(Value::as_array)
        .map(|fans| fans.iter().filter_map(fan_telemetry).collect::<Vec<_>>())
        .unwrap_or_default();
    ThermalTelemetry {
        fan_mode: fans.mode().as_str().to_owned(),
        fan_boost_active: fans.boost_active(),
        max_requested: health
            .get("max_requested")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        max_verified: health
            .get("max_verified")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        actual_ramp_verified: health
            .get("actual_ramp_verified")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        smart_active: smart
            .get("active")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        smart_commanded_max: smart
            .get("commanded_max")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        sampled_at_s: sample
            .as_ref()
            .and_then(|sample| sample.get("when_s"))
            .and_then(Value::as_f64),
        fan_min_rpm: i64_at(summary, "min_rpm"),
        fan_max_rpm: i64_at(summary, "max_rpm"),
        fans: readings,
    }
}

fn fan_telemetry(value: &Value) -> Option<FanTelemetry> {
    value.as_object()?;
    Some(FanTelemetry {
        rpm: i64_at(value, "rpm"),
        target_rpm: i64_at(value, "target_rpm"),
        actual_rpm: i64_at(value, "actual_rpm"),
        max_capacity_rpm: i64_at(value, "max_capacity_rpm"),
        mode: string_at(value, "mode"),
    })
}

fn setting_value(value: &Value) -> SettingValue {
    match value {
        Value::Null => SettingValue::Null,
        Value::Bool(value) => SettingValue::Bool(*value),
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                SettingValue::Integer(value)
            } else if let Some(value) = number.as_u64() {
                i64::try_from(value)
                    .map_or_else(|_| SettingValue::Float(value as f64), SettingValue::Integer)
            } else {
                SettingValue::Float(number.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(value) => SettingValue::String(value.clone()),
        Value::Array(values) => SettingValue::Array(values.iter().map(setting_value).collect()),
        Value::Object(values) => SettingValue::Object(
            values
                .iter()
                .map(|(key, value)| (key.clone(), setting_value(value)))
                .collect(),
        ),
    }
}

fn f64_at(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64)
}

fn u64_at(value: &Value, key: &str) -> Option<u64> {
    value.get(key).and_then(Value::as_u64)
}

fn i64_at(value: &Value, key: &str) -> Option<i64> {
    value.get(key).and_then(Value::as_i64)
}

fn usize_value(value: Option<&Value>) -> Option<usize> {
    value
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_geometry_reads_the_text_config_and_drafter() {
        let pack = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            pack.path().join("config.json"),
            serde_json::json!({
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "full_attention_interval": 4,
                    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "mtp_num_hidden_layers": 1,
                    "ple_layer_ids": [2],
                    "max_position_embeddings": 1_048_576
                }
            })
            .to_string(),
        )
        .expect("config");
        std::fs::write(
            pack.path().join("mtplx_runtime.json"),
            serde_json::json!({
                "arch_id": "qwen4-next",
                "model_family": "qwen4_moe",
                "recommended_profile": "turbo"
            })
            .to_string(),
        )
        .expect("manifest");
        std::fs::create_dir_all(pack.path().join("block_drafter")).expect("drafter dir");
        std::fs::write(
            pack.path().join("block_drafter/config.json"),
            serde_json::json!({
                "num_hidden_layers": 5,
                "block_size": 8,
                "draft_vocab_size": 248_320,
                "sliding_window": 2048,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "dflash_config": {"target_layer_ids": [19, 23, 27, 31, 35]}
            })
            .to_string(),
        )
        .expect("drafter config");

        let model = model_telemetry(pack.path());
        assert_eq!(model.model_type.as_deref(), Some("qwen4_moe_text"));
        assert_eq!(
            model.architecture.as_deref(),
            Some("Qwen4MoeForConditionalGeneration")
        );
        assert_eq!(model.hidden_size, Some(2048));
        assert_eq!(model.full_attention_layers, Some(1));
        assert_eq!(model.linear_attention_layers, Some(3));
        assert_eq!(model.experts_per_token, Some(8));
        assert_eq!(model.ple_layers, vec![2]);
        let manifest = model.manifest.expect("manifest");
        assert_eq!(manifest.arch_id.as_deref(), Some("qwen4-next"));
        let drafter = model.block_drafter.expect("drafter");
        assert_eq!(drafter.layers, Some(5));
        assert_eq!(drafter.target_layers, vec![19, 23, 27, 31, 35]);
        assert_eq!(drafter.quant_bits, Some(4));
        assert_eq!(drafter.quant_group_size, Some(64));
    }

    #[test]
    fn a_recent_requests_speculation_keeps_widths_and_copy_stats() {
        let row = serde_json::json!({
            "request_id": "r1",
            "endpoint": "/v1/chat/completions",
            "prompt_tokens": 4096,
            "completion_tokens": 96,
            "cache_source": "ram",
            "session_cache_hit": true,
            "speculation": {
                "depth": 2,
                "drafted_tokens": 180,
                "accepted_drafts": 126,
                "verify_calls": 60,
                "drafted_by_depth": [90, 90],
                "accepted_by_depth": [72, 54],
                "verify_width_counts": {"2": 30, "3": 30},
                "draft_seconds": 0.012,
                "verify_seconds": 0.03,
                "chain_seconds": 0.004,
                "row_read_seconds": 0.006,
                "commit_seconds": 0.002,
                "context_copy": {"probes": 4, "hits": 3, "rounds": 3, "drafted_tokens": 18,
                                 "accepted_drafts": 12, "full_blocks": 2, "promotions": 1,
                                 "suspensions": 0}
            }
        });
        let summary = request_telemetry(&row).expect("row parses");
        assert!(summary.session_cache_hit);
        assert_eq!(summary.cache_source.as_deref(), Some("ram"));
        let spec = summary.speculation.expect("speculation");
        assert_eq!(spec.acceptance_rate(), Some(0.7));
        assert_eq!(spec.verify_widths.len(), 2);
        assert!(spec.verify_widths.iter().any(|width| width.width == 3));
        let copy = spec.context_copy.expect("copy stats");
        assert_eq!(copy.hits, 3);
        assert_eq!(row["speculation"]["verify_width_counts"]["3"], 30);
    }

    fn engine_status(active: Option<u64>, cache: Option<u64>) -> mtplx_engine::EngineStatus {
        serde_json::from_value(serde_json::json!({
            "state": "ready",
            "pack": "/packs/q",
            "mlx_active_bytes": active,
            "mlx_cache_bytes": cache,
            "mlx_peak_bytes": 36_u64 << 30,
            "vision_resident_bytes": 1_u64 << 30,
            "session_bank": {
                "entries": 1,
                "bytes": 3_u64 << 30,
                "hits": 0,
                "misses": 0,
                "evicted": 0,
            },
            "memory_caps": {
                "applied": true,
                "total_ram_bytes": 128_u64 << 30,
                "memory_limit_bytes": 96_u64 << 30,
                "memory_limit_source": "default",
                "wired_limit_bytes": 82_u64 << 30,
                "wired_limit_requested_bytes": null,
                "system_wired_limit_bytes": null,
                "error": null,
                "command_buffer": {"value_mb": 50, "source": "default:mlx_default"},
            },
        }))
        .expect("a status with memory figures parses")
    }

    fn plan(available: bool) -> mtplx_engine::memory_plan::MemoryPlan {
        mtplx_engine::memory_plan::MemoryPlan {
            available,
            model_weights_bytes: 20 << 30,
            ..mtplx_engine::memory_plan::MemoryPlan::default()
        }
    }

    #[test]
    fn memory_telemetry_mirrors_the_snapshot_attribution() {
        let status = engine_status(Some(30 << 30), Some(2 << 30));
        let memory = memory_telemetry(&status, &plan(true), Some(40 << 30));
        assert_eq!(memory.active_bytes, Some(30 << 30));
        assert_eq!(memory.cache_bytes, Some(2 << 30));
        assert_eq!(memory.peak_bytes, Some(36 << 30));
        assert_eq!(memory.vision_resident_bytes, Some(1 << 30));
        assert_eq!(memory.model_weights_bytes, Some(20 << 30));
        assert_eq!(memory.session_bank_bytes, Some(3 << 30));
        assert_eq!(memory.generation_working_bytes, Some(7 << 30));
        assert_eq!(memory.phys_footprint_bytes, Some(40 << 30));
        assert_eq!(memory.host_overhang_bytes, Some(8 << 30));
        let caps = memory.caps.expect("caps");
        assert_eq!(
            caps.command_buffer.as_ref().map(|rule| rule.value_mb),
            Some(Some(50))
        );
        let attribution = crate::memory_footprint::memory_attribution(
            Some(30 << 30),
            Some(2 << 30),
            20 << 30,
            3 << 30,
            Some(40 << 30),
        );
        assert_eq!(attribution["model_weights_bytes"], 20_u64 << 30);
        assert_eq!(attribution["session_bank_bytes"], 3_u64 << 30);
        assert_eq!(attribution["generation_working_bytes"], 7_u64 << 30);
        assert_eq!(attribution["phys_footprint_bytes"], 40_u64 << 30);
        assert_eq!(attribution["host_overhang_bytes"], 8_u64 << 30);
    }

    #[test]
    fn memory_telemetry_keeps_absent_attribution_values_empty() {
        let without_active = memory_telemetry(
            &engine_status(None, Some(2 << 30)),
            &plan(false),
            Some(40 << 30),
        );
        assert_eq!(without_active.active_bytes, None);
        assert_eq!(without_active.cache_bytes, Some(2 << 30));
        assert_eq!(without_active.model_weights_bytes, Some(0));
        assert_eq!(without_active.session_bank_bytes, Some(3 << 30));
        assert_eq!(without_active.generation_working_bytes, None);
        assert_eq!(without_active.phys_footprint_bytes, None);
        assert_eq!(without_active.host_overhang_bytes, None);

        let without_cache = memory_telemetry(
            &engine_status(Some(30 << 30), None),
            &plan(true),
            Some(40 << 30),
        );
        assert_eq!(without_cache.cache_bytes, None);
        assert_eq!(without_cache.generation_working_bytes, None);
        assert_eq!(without_cache.phys_footprint_bytes, Some(40 << 30));
        assert_eq!(without_cache.host_overhang_bytes, None);

        let without_footprint = memory_telemetry(
            &engine_status(Some(30 << 30), Some(2 << 30)),
            &plan(true),
            None,
        );
        assert_eq!(without_footprint.generation_working_bytes, Some(7 << 30));
        assert_eq!(without_footprint.phys_footprint_bytes, None);
        assert_eq!(without_footprint.host_overhang_bytes, None);
    }

    fn pressure_trim_event() -> Value {
        serde_json::json!({
            "ts": 1_900_000_000.5,
            "action": "pressure_trim",
            "level": 2,
            "level_source": "allocator",
            "allocator_fraction": 0.977,
            "system_available_bytes": 3_000_000_000_u64,
            "system_thrashing": false,
            "system_compressor_full": false,
            "system_memory": {
                "available_bytes": 3_000_000_000_u64,
                "free_bytes": 1_000_000_000_u64,
                "file_backed_bytes": 2_000_000_000_u64,
                "wired_bytes": 10_000_000_000_u64,
                "compressor_bytes": 500_000_000_u64,
                "swap_used_bytes": 0_u64,
                "total_bytes": 137_438_953_472_u64,
                "memorystatus_level": 1,
                "inactive_bytes": 4_000_000_000_u64,
                "purgeable_bytes": 1_500_000_000_u64,
                "speculative_bytes": 200_000_000_u64,
                "internal_bytes": 60_000_000_000_u64,
                "reclaimable_inactive_credit_bytes": 2_000_000_000_u64
            },
            "phys_footprint_bytes": 80_000_000_000_u64,
            "bank_entries_evicted": 2,
            "bank_bytes_after": 1_000_000_000_u64,
            "deferred_s": 12.5,
            "trim_error": "the bank refused",
            "guard_degraded": true,
            "future_field": {"nested": true}
        })
    }

    fn armed_event() -> Value {
        serde_json::json!({
            "ts": 1_900_000_001.0,
            "action": "pressure_abort_armed",
            "level": 4,
            "streak": 3
        })
    }

    fn shed_event() -> Value {
        serde_json::json!({
            "ts": 1_900_000_002.0,
            "action": "prefill_shed_before_abort",
            "level": "critical",
            "pool_bytes": 5_u64,
            "system_memory": null,
            "trim_error": null,
            "future_null": null
        })
    }

    fn assert_pressure_trim_event(event: &GuardEventTelemetry) {
        assert_eq!(event.action, "pressure_trim");
        assert_eq!(event.level, Some(2));
        assert_eq!(event.level_source.as_deref(), Some("allocator"));
        assert_eq!(event.allocator_fraction, Some(0.977));
        assert_eq!(event.system_available_bytes, Some(3_000_000_000));
        assert_eq!(event.system_thrashing, Some(false));
        assert_eq!(event.system_compressor_full, Some(false));
        assert_eq!(event.phys_footprint_bytes, Some(80_000_000_000));
        assert_eq!(event.bank_entries_evicted, Some(2));
        assert_eq!(event.bank_bytes_after, Some(1_000_000_000));
        assert_eq!(event.deferred_s, Some(12.5));
        assert_eq!(event.trim_error.as_deref(), Some("the bank refused"));
        assert_eq!(event.guard_degraded, Some(true));
        let memory = event.system_memory.as_ref().expect("system memory");
        assert_eq!(memory.available_bytes, 3_000_000_000);
        assert_eq!(memory.total_bytes, 137_438_953_472);
        assert_eq!(memory.memorystatus_level, 1);
        assert_eq!(memory.free_bytes, Some(1_000_000_000));
        assert_eq!(memory.file_backed_bytes, Some(2_000_000_000));
        assert_eq!(memory.wired_bytes, Some(10_000_000_000));
        assert_eq!(memory.compressor_bytes, Some(500_000_000));
        assert_eq!(memory.swap_used_bytes, Some(0));
        assert_eq!(memory.inactive_bytes, Some(4_000_000_000));
        assert_eq!(memory.purgeable_bytes, Some(1_500_000_000));
        assert_eq!(memory.speculative_bytes, Some(200_000_000));
        assert_eq!(memory.internal_bytes, Some(60_000_000_000));
        assert_eq!(
            memory.reclaimable_inactive_credit_bytes,
            Some(2_000_000_000)
        );
        assert_eq!(
            event.detail,
            Some(SettingValue::Object(vec![(
                "future_field".into(),
                SettingValue::Object(vec![("nested".into(), SettingValue::Bool(true))])
            )]))
        );
    }

    #[test]
    fn pressure_readings_health_and_events_parse_into_typed_fields() {
        let snapshot = crate::memory_guard::PressureSnapshot {
            level: 2,
            source: "allocator".to_owned(),
            allocator_fraction: 0.977,
            system_available_bytes: Some(3_000_000_000),
            events: vec![pressure_trim_event(), armed_event(), shed_event()],
            health: serde_json::json!({
                "guard_degraded": true,
                "degraded": [
                    {"where": "pressure_trim", "error": "the bank refused", "ts": 1_900_000_000.5},
                    {"where": "dynamic_ceiling", "error": "no room", "ts": 1_900_000_001.5}
                ],
                "errors": 3,
                "last_error": {"where": "dynamic_ceiling", "error": "no room", "ts": 1_900_000_001.5}
            }),
        };
        let pressure = memory_pressure_telemetry(&snapshot);
        assert_eq!(pressure.level, 2);
        assert_eq!(pressure.source, "allocator");
        assert!((pressure.allocator_fraction - 0.977).abs() < f64::EPSILON);
        assert_eq!(pressure.system_available_bytes, Some(3_000_000_000));
        assert!(pressure.guard_degraded);
        assert_eq!(pressure.guard_errors, 3);
        assert_eq!(pressure.degraded.len(), 2);
        assert_eq!(pressure.degraded[1].location, "dynamic_ceiling");
        let last = pressure.guard_last_error.as_ref().expect("last error");
        assert_eq!(last.location, "dynamic_ceiling");
        assert_eq!(last.error, "no room");
        assert!((last.ts - 1_900_000_001.5).abs() < f64::EPSILON);

        let trim = &pressure.events[0];
        assert!((trim.ts - 1_900_000_000.5).abs() < f64::EPSILON);
        assert_pressure_trim_event(trim);

        let armed = &pressure.events[1];
        assert_eq!(armed.action, "pressure_abort_armed");
        assert_eq!(armed.level, Some(4));
        assert_eq!(armed.system_memory, None);
        assert_eq!(
            armed.detail,
            Some(SettingValue::Object(vec![(
                "streak".into(),
                SettingValue::Integer(3)
            )]))
        );

        let shed = &pressure.events[2];
        assert_eq!(shed.action, "prefill_shed_before_abort");
        assert_eq!(shed.level, None);
        assert_eq!(shed.system_memory, None);
        assert_eq!(shed.trim_error, None);
        assert_eq!(
            shed.detail,
            Some(SettingValue::Object(vec![
                ("level".into(), SettingValue::String("critical".into())),
                ("pool_bytes".into(), SettingValue::Integer(5)),
                ("future_null".into(), SettingValue::Null),
            ]))
        );
    }

    #[test]
    fn a_non_object_guard_event_keeps_its_payload_as_detail() {
        let snapshot = crate::memory_guard::PressureSnapshot {
            level: 0,
            source: "macos".to_owned(),
            allocator_fraction: 0.0,
            system_available_bytes: None,
            events: vec![serde_json::json!("unexpected")],
            health: serde_json::json!({}),
        };
        let pressure = memory_pressure_telemetry(&snapshot);
        assert_eq!(pressure.events.len(), 1);
        assert_eq!(pressure.events[0].action, "");
        assert_eq!(
            pressure.events[0].detail,
            Some(SettingValue::String("unexpected".into()))
        );
        assert!(!pressure.guard_degraded);
        assert!(pressure.degraded.is_empty());
        assert_eq!(pressure.guard_errors, 0);
        assert_eq!(pressure.guard_last_error, None);
    }

    #[test]
    fn guard_health_degrades_clears_and_keeps_the_last_error() {
        let state = crate::memory_guard::PressureState::new();
        let fresh = memory_pressure_telemetry(&state.snapshot());
        assert_eq!(fresh.level, 0);
        assert_eq!(fresh.source, "macos");
        assert!(fresh.allocator_fraction.abs() < f64::EPSILON);
        assert_eq!(fresh.system_available_bytes, None);
        assert!(!fresh.guard_degraded);
        assert_eq!(fresh.guard_errors, 0);
        assert_eq!(fresh.guard_last_error, None);
        assert!(fresh.events.is_empty());

        state.set_reading(2, "allocator", 0.977, Some(3_000_000_000));
        state.note_error("pressure_trim", "the bank refused");
        let degraded = memory_pressure_telemetry(&state.snapshot());
        assert_eq!(degraded.level, 2);
        assert!(degraded.guard_degraded);
        assert_eq!(degraded.guard_errors, 1);
        assert_eq!(degraded.degraded.len(), 1);
        assert_eq!(degraded.degraded[0].location, "pressure_trim");
        assert_eq!(degraded.degraded[0].error, "the bank refused");
        let last = degraded.guard_last_error.as_ref().expect("last error");
        assert_eq!(last.location, "pressure_trim");

        state.note_ok("pressure_trim");
        let recovered = memory_pressure_telemetry(&state.snapshot());
        assert!(!recovered.guard_degraded);
        assert_eq!(recovered.guard_errors, 1);
        assert!(recovered.degraded.is_empty());
        assert_eq!(
            recovered
                .guard_last_error
                .as_ref()
                .map(|step| step.error.as_str()),
            Some("the bank refused")
        );
    }

    fn route_state() -> Option<std::sync::Arc<crate::AppState>> {
        let pack = std::env::var_os("MTPLX_PARITY_PACK").map_or_else(
            || {
                std::path::Path::new(&std::env::var_os("HOME").unwrap_or_default())
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            },
            std::path::PathBuf::from,
        );
        if mtplx_pack::tokenizer_json_path(&pack).is_err() {
            eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
            return None;
        }
        let tokenizer =
            std::sync::Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the tokenizer loads"));
        let backend = std::sync::Arc::new(crate::FakeBackend::new(tokenizer, &pack));
        let state = crate::AppState::with_backend(&pack, None, backend).expect("the state builds");
        state.set_fans(crate::thermal::Fans::from_lookup(|key| match key {
            "HOME" => Some("/nonexistent".to_owned()),
            "PATH" => Some(String::new()),
            "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
            _ => None,
        }));
        Some(state)
    }

    #[tokio::test]
    async fn a_seeded_pressure_guard_reaches_the_native_route() {
        let Some(state) = route_state() else { return };
        state
            .pressure
            .set_reading(2, "allocator", 0.977, Some(3_000_000_000));
        state
            .pressure
            .note_error("pressure_trim", "the bank refused");
        state.pressure.record_event(pressure_trim_event());
        state.pressure.record_event(armed_event());

        let response = super::telemetry(axum::extract::State(std::sync::Arc::clone(&state))).await;
        assert_eq!(
            response
                .headers()
                .get(axum::http::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some(mtplx_telemetry::CONTENT_TYPE)
        );
        assert_eq!(
            response
                .headers()
                .get(mtplx_telemetry::VERSION_HEADER)
                .and_then(|value| value.to_str().ok())
                .and_then(|value| value.parse::<u16>().ok()),
            Some(mtplx_telemetry::SCHEMA_VERSION)
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the native frame");
        let snapshot = mtplx_telemetry::decode(&bytes).expect("a schema-3 snapshot");
        assert_eq!(snapshot.schema_version, mtplx_telemetry::SCHEMA_VERSION);
        assert_eq!(mtplx_telemetry::SCHEMA_VERSION, 3);
        assert_eq!(snapshot.server.implementation, "mtplx-rs");
        assert!(snapshot.memory_plan.is_some());
        assert!(
            snapshot
                .memory
                .model_weights_bytes
                .is_some_and(|bytes| bytes > 0)
        );
        assert_eq!(snapshot.memory.session_bank_bytes, Some(0));
        assert_eq!(snapshot.memory.active_bytes, None);
        assert_eq!(snapshot.memory.cache_bytes, None);
        assert_eq!(snapshot.memory.generation_working_bytes, None);
        assert_eq!(snapshot.memory.phys_footprint_bytes, None);
        assert_eq!(snapshot.memory.host_overhang_bytes, None);

        let pressure = &snapshot.memory_pressure;
        assert_eq!(pressure.level, 2);
        assert_eq!(pressure.source, "allocator");
        assert!((pressure.allocator_fraction - 0.977).abs() < f64::EPSILON);
        assert_eq!(pressure.system_available_bytes, Some(3_000_000_000));
        assert!(pressure.guard_degraded);
        assert_eq!(pressure.guard_errors, 1);
        assert_eq!(pressure.degraded.len(), 1);
        assert_eq!(pressure.degraded[0].location, "pressure_trim");
        assert_eq!(pressure.degraded[0].error, "the bank refused");
        assert!(pressure.degraded[0].ts > 0.0);
        assert_eq!(
            pressure
                .guard_last_error
                .as_ref()
                .map(|step| step.location.as_str()),
            Some("pressure_trim")
        );
        assert_eq!(pressure.events.len(), 2);
        let trim = &pressure.events[0];
        assert!(trim.ts > 0.0);
        assert_pressure_trim_event(trim);
        let armed = &pressure.events[1];
        assert_eq!(armed.action, "pressure_abort_armed");
        assert_eq!(armed.level, Some(4));
        assert_eq!(
            armed.detail,
            Some(SettingValue::Object(vec![(
                "streak".into(),
                SettingValue::Integer(3)
            )]))
        );
    }
}
