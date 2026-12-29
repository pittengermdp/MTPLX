//! The HTTP contract: the Rust server against the Python server's recorded
//! answers.
//!
//! `tests/fixtures/python/` holds Python's answer to every case of
//! `rust/tools/contract/cases.json` (see that folder's README). Each case is
//! sent to the Rust server, backed by a [`FakeBackend`] that replays the
//! case's recorded raw generation, keyed by the prompt ids Python ran, so a
//! request the Rust route encodes differently fails with "no script".
//!
//! Text routes are compared whole, with ids, times, timings, `mtplx_stats`
//! and prompt-cache splits masked, and stream deltas of one kind merged (the
//! segmentation of a text into deltas is not part of the contract). The info
//! routes, whose bodies are mostly Python's engine internals, are compared by
//! a list of the keys clients read ([`KEYED`]).
//!
//! A second test drives the session admin routes on a server that keeps a
//! session bank and checks each answer against
//! `rust/tools/contract/admin-shapes.json`.
//!
//! A third replays `tests/fixtures/scoring/`, Python's prompt-scoring
//! answers to fixed engine scores (`rust/tools/contract/record_scoring.py`):
//! the fake backend returns the same scores, and the Rust body must match
//! key for key.
//!
//! A fourth runs the thinking-budget guard through the chat route on the
//! fake backend, which writes a forced token in place of the script's.
//!
//! A fifth sends every request that Python's compute-mode check refuses
//! (`rust/tools/contract/smode/fixtures/smode.json`, recorded without a model)
//! to each text route, and checks the server's lossless receipts.
//!
//! The tests need a Qwen4 pack's tokenizer and chat template:
//! `MTPLX_PARITY_PACK`, or the Optimized-Quality pack under `~/.mtplx/models`.
//! Without one it says so and passes.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use mtplx_engine::{FinishReason, FirstLogprobs, PromptScores, SessionOutcome};
use mtplx_server::{AppState, FakeBackend, Script, SecurityConfig, Steered};
use serde_json::{Map, Value, json};
use tokenizers::Tokenizer;

/// Cases the Rust server does not answer as Python does yet. The test fails
/// when one of them passes, so the list only shrinks.
const KNOWN_GAPS: &[&str] = &[];

/// The settings keys clients read (`MutableSettings` in the Swift app, the
/// dashboard's controls, the CLI and the Pi extension), plus `extra`.
macro_rules! settings_keys {
    ($($extra:literal),*) => {
        &[
            "/ok",
            "/reasoning",
            "/enable_thinking",
            "/reasoning_parser",
            "/generation_mode",
            "/depth",
            "/model",
            "/depth_max",
            "/adaptive_policy",
            "/adaptive_depth_supported",
            "/backend_id",
            "/architecture_id",
            "/model_family",
            "/support_level",
            "/reasoning_policy/supported",
            "/reasoning_policy/modes",
            "/sampling_defaults/temperature",
            "/sampling_defaults/top_p",
            "/sampling_defaults/top_k",
            "/temperature",
            "/top_p",
            "/top_k",
            "/presence_penalty",
            "/frequency_penalty",
            "/max_response_tokens",
            "/stream_interval",
            "/api_key_required",
            "/reasoning_effort",
            "/resolved_reasoning_effort",
            "/managed_client_controls",
            "/draft_temperature",
            "/draft_top_p",
            "/draft_top_k",
            "/prefill_chunk_tokens",
            "/prefill_chunk_tokens_default",
            "/restart_required_settings",
            "/restart_required_settings/4",
            "/preserve_thinking",
            "/preserve_thinking_effective",
            "/reasoning_history_mode",
            "/compute_mode",
            "/compute_mode_immutable",
            "/profile_digest",
            "/metal_memory_caps/applied",
            "/tool_prompt_mode",
            "/tool_contract_active",
            "/tool_contract_policy_version",
            "/chat_template_profile",
            "/chat_template_hash",
            "/adaptive_policy_effective",
            "/adaptive_policy_reason",
            "/draft_control/supported",
            "/draft_control/request_field",
            "/draft_control/display_label",
            "/draft_control/default",
            "/draft_control/minimum",
            "/draft_control/maximum",
            "/draft_control/unit",
            "/draft_control/value_labels/0",
            "/model_controls/schema_version",
            "/model_controls/model_ref",
            "/model_controls/model_family",
            "/model_controls/backend_id",
            "/model_controls/architecture_id",
            "/model_controls/support_level",
            "/model_controls/display_name",
            "/model_controls/draft_control/maximum",
            "/model_controls/sampling/temperature",
            "/model_controls/reasoning/effort_levels",
            "/model_controls/tune/supported",
            "/model_controls/kv_quant/modes",
            "/model_controls/context_window/maximum",
            "/kv_quant_policy/supported",
            "/kv_quant_policy/modes",
            "/kv_quant_policy/restart_required",
            "/kv_quant_policy/proof_level",
            "/kv_quant_policy/disabled_reason",
            "/tune_policy/supported",
            "/tune_policy/supported_families",
            "/tune_policy/control_field",
            "/tune_policy/candidates",
            "/tune_policy/unsupported_reason",
            "/context_window_policy/supported",
            "/context_window_policy/minimum",
            "/context_window_policy/maximum",
            "/context_window_policy/default",
            "/context_window_policy/step",
            "/context_window_policy/source",
            "/context_window_policy/unit",
            "/api_key_source",
            "/ssd_session_cache",
            "/ssd_session_cache_dir",
            "/ssd_session_cache_max_size",
            "/ssd_session_cache_min_prefix_tokens",
            "/paged_kv_quantization",
            "/ram_session_cache_policy",
            "/ram_session_block_prefix_restore",
            "/ram_session_cache_max_entries",
            "/ram_session_cache_max_size",
            "/ram_session_cache_per_session_max_size",
            $($extra),*
        ]
    };
}

const SETTINGS_KEYS: &[&str] = settings_keys!();
const SETTINGS_APPLIED_KEYS: &[&str] = settings_keys!(
    "/applied",
    "/applied/reasoning",
    "/applied/temperature",
    "/applied/top_k",
    "/applied/prefill_chunk_tokens"
);

/// Point the server's fans at a sandbox: no home, no `PATH`, live
/// `ThermalForge` forbidden, so serving neither reads nor changes the real
/// fans or `pmset` state.
fn sandbox_fans(state: &AppState) {
    state.set_fans(mtplx_server::thermal::Fans::from_lookup(|key| match key {
        "HOME" => Some("/nonexistent".to_owned()),
        "PATH" => Some(String::new()),
        "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
        _ => None,
    }));
}

/// The objects whose keys must come in Python's order: the settings body
/// (63 keys) and the snapshot's settings (54).
const ORDERED: &[(&str, &str)] = &[
    ("settings-get", ""),
    ("settings-get-after", ""),
    ("settings-read-only-echo", ""),
    ("snapshot", "/settings"),
];

/// The info routes, compared by the JSON pointers clients read: each must be
/// present in both answers with the same JSON type.
const KEYED: &[(&str, &[&str])] = &[
    ("settings-get", SETTINGS_KEYS),
    ("settings-read-only-echo", SETTINGS_KEYS),
    ("settings-get-after", SETTINGS_KEYS),
    ("settings-apply", SETTINGS_APPLIED_KEYS),
    (
        "health",
        &[
            "/ok",
            "/model",
            "/model_path",
            "/generation_mode",
            "/load_mtp",
            "/mtp_enabled",
            "/depth",
            "/profile",
            "/context_window",
            "/active_requests",
            "/reasoning_parser",
            "/execution_window/tokens",
            "/max_response_tokens",
            "/vision/enabled",
            "/startup/pid",
            "/startup/launch_id",
            "/startup/started_at",
            "/startup/model_id",
            "/startup/model_controls/schema_version",
            "/startup/model_controls/model_family",
            "/startup/model_controls/draft_control/maximum",
            "/startup/model_controls/reasoning/effort_levels",
            "/startup/model_controls/context_window/maximum",
            "/chip",
            "/machine_model",
            "/unified_memory_bytes",
            "/anthropic_tool_search",
            "/fan_mode",
            "/thermal",
            "/thermal_pressure/level",
            "/thermal_pressure/available",
            "/thermal_pressure/interval_s",
            "/thermal_pressure/read_errors",
            "/overdrive/mode",
            "/overdrive/active_tier",
            "/overdrive/thermal_guard_state",
            "/overdrive/guard_level",
            "/overdrive/guard_status_label",
            "/overdrive/clock_control",
            "/overdrive/control_mode",
            "/overdrive/chassis_class",
            "/overdrive/supported",
            "/overdrive/transition_count",
            "/overdrive/pacing_enabled",
            "/overdrive/pacing_delay_ms",
            "/enable_thinking",
            "/warmup/enabled",
            "/warmup/ran",
            "/warmup/tokens",
            "/warmup/elapsed_s",
            "/warmup/error",
            "/metal_memory_caps/applied",
            "/compute_mode",
            "/profile_digest",
            "/smode_runtime/mode",
            "/smode_runtime/speculation_active",
            "/smode_runtime/attention_quant_active",
            "/smode_runtime/kv_quant_active",
            "/smode_runtime/ngram_table_active",
            "/smode_pipelines_built",
        ],
    ),
    (
        "models",
        &[
            "/object",
            "/data/0/id",
            "/data/0/object",
            "/data/0/owned_by",
            "/data/0/created",
        ],
    ),
    (
        "v1-root",
        &[
            "/ok",
            "/name",
            "/model",
            "/mtplx_api_base_url",
            "/endpoints/models",
            "/endpoints/chat_completions",
            "/endpoints/responses",
            "/endpoints/health",
        ],
    ),
    (
        "capabilities",
        &[
            "/ok",
            "/name",
            "/api_version",
            "/endpoints",
            "/mutable_settings",
            "/restart_required_settings",
            "/snapshot_interval/default_ms",
            "/snapshot_interval/min_ms",
            "/snapshot_interval/max_ms",
            "/snapshot_interval/native_default_ms",
            "/snapshot_interval/performance_lock_ms",
            "/features/request_cancel",
            "/features/cache_clear",
            "/features/session_clear",
            "/features/s_mode_toggle",
            "/features/compute_mode_immutable",
        ],
    ),
    (
        "snapshot",
        &[
            "/ts",
            "/uptime_s",
            "/model_id",
            "/profile",
            "/context_window",
            "/active_requests",
            "/in_flight",
            "/recent",
            "/latest",
            "/rolling/window_s",
            "/rolling/count",
            "/rolling/history",
            "/rolling/live_history",
            "/rolling/sticky_all_time_max",
            "/lifetime/started_at_s",
            "/lifetime/uptime_s",
            "/lifetime/prompt_tokens_total",
            "/lifetime/completion_tokens_total",
            "/lifetime/cached_tokens_total",
            "/lifetime/tokens_total",
            "/lifetime/requests_total",
            "/lifetime/cancelled_total",
            "/sessions/sessions",
            "/sessions/count",
            "/session_bank",
            "/mem/ok",
            "/settings",
            "/settings/managed_client_controls",
            "/settings/model_controls/draft_control/maximum",
            "/settings/context_window_policy/maximum",
            "/settings/restart_required_settings/4",
            "/machine/chip",
            "/machine/machine_model",
            "/machine/unified_memory_bytes",
        ],
    ),
    (
        "metrics",
        &[
            "/latest",
            "/recent",
            "/recent/0/request_id",
            "/recent/0/prompt_tokens",
            "/recent/0/cached_tokens",
            "/recent/0/completion_tokens",
            "/recent/0/completed_at_s",
            "/recent/0/session_cache_hit",
            "/recent/0/request_elapsed_s",
        ],
    ),
    (
        "prefill-history",
        &["/capacity", "/history", "/history/0/t"],
    ),
    ("flight", &["/enabled", "/active", "/recent", "/scheduler"]),
    (
        "thermal-status",
        &[
            "/ok",
            "/current_mode",
            "/fan_summary",
            "/detection/available",
        ],
    ),
    ("admin-sessions", &["/sessions", "/count", "/session_bank"]),
    (
        "metrics-stream",
        &[
            "/0/event",
            "/0/data/ts",
            "/0/data/model_id",
            "/0/data/context_window",
            "/0/data/in_flight",
            "/0/data/recent",
            "/0/data/rolling/history",
            "/0/data/lifetime/requests_total",
            "/0/data/sessions/sessions",
            "/0/data/mem/ok",
            "/0/data/settings",
            "/0/data/machine",
            "/2/event",
        ],
    ),
];

/// Per-case pointers masked on both sides, for differences that come from the
/// recording rather than the contract.
const MASKS: &[(&str, &[&str])] = &[
    // Python counts the tokens it generated past a stop string before it
    // saw it; the fake backend stops at once.
    (
        "cmpl-stop",
        &["/usage/completion_tokens", "/usage/total_tokens"],
    ),
];

fn pack() -> Option<PathBuf> {
    let path = std::env::var_os("MTPLX_PARITY_PACK")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME").map(|home| {
                Path::new(&home)
                    .join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            })
        })?;
    mtplx_pack::tokenizer_json_path(&path)
        .is_ok()
        .then_some(path)
}

fn read(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// One case: its name and recorded fixture.
struct Case {
    name: String,
    fixture: Value,
}

/// The cases in `cases.json` order, each with its fixture.
fn cases() -> Vec<Case> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let spec = read(&manifest.join("../../tools/contract/cases.json"));
    let fixtures = manifest.join("tests/fixtures/python");
    let names: Vec<String> = spec["cases"]
        .as_array()
        .expect("cases.json has a cases array")
        .iter()
        .map(|case| case["name"].as_str().expect("a case has a name").to_owned())
        .collect();
    let recorded = read(&fixtures.join("index.json"));
    let mut listed: Vec<&str> = recorded["cases"]
        .as_array()
        .expect("index.json lists the cases")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    listed.sort_unstable();
    let mut sorted: Vec<&str> = names.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    assert_eq!(
        listed, sorted,
        "fixtures and cases.json disagree; re-record"
    );
    names
        .into_iter()
        .map(|name| Case {
            fixture: read(&fixtures.join(format!("{name}.json"))),
            name,
        })
        .collect()
}

/// The raw generation a case replays: its own, or the one it shares.
fn raw<'a>(case: &'a Case, by_name: &'a HashMap<&str, &Case>) -> Option<&'a Value> {
    case.fixture.get("raw").or_else(|| {
        let from = case.fixture.get("raw_from")?.as_str()?;
        by_name.get(from)?.fixture.get("raw")
    })
}

/// The text a 200 chat body says the model generated, for a case recorded
/// without a raw generation (Python's thinking is open by default).
fn text_of_chat_body(body: &Value) -> Option<(String, String)> {
    let choice = body.get("choices")?.get(0)?;
    let message = choice.get("message")?;
    let content = message.get("content")?.as_str().unwrap_or_default();
    let text = match message.get("reasoning_content").and_then(Value::as_str) {
        Some(reasoning) => format!("{reasoning}</think>{content}"),
        None => content.to_owned(),
    };
    Some((text, choice.get("finish_reason")?.as_str()?.to_owned()))
}

/// The script a case replays and the prompt it is keyed on (`None`: the
/// fallback, for routes whose prompt the recording does not hold).
fn script(
    case: &Case,
    by_name: &HashMap<&str, &Case>,
    tokenizer: &Tokenizer,
    stop_id: i64,
) -> Option<(Option<Vec<i64>>, Script)> {
    let (text, finish, prompt) = if let Some(raw) = raw(case, by_name) {
        let prompt = raw.get("prompt_ids").and_then(Value::as_array).map(|ids| {
            ids.iter()
                .map(|id| id.as_i64().expect("prompt ids are integers"))
                .collect()
        });
        (
            raw.get("text")?.as_str()?.to_owned(),
            raw.get("finish_reason")?.as_str()?.to_owned(),
            prompt,
        )
    } else {
        let response = &case.fixture["response"];
        if response["status"] != 200 {
            return None;
        }
        let (text, finish) = text_of_chat_body(response.get("body")?)?;
        (text, finish, None)
    };
    // A case whose own answer Python cut at a stop string replays with the
    // stop string after it, so the route finds it as Python did.
    let stop = case.fixture["request"]["body"]["stop"]
        .as_array()
        .and_then(|stops| stops.first())
        .and_then(Value::as_str)
        .filter(|stop| finish == "stop" && !text.contains(stop));
    let text = stop.map_or(text.clone(), |stop| format!("{text}{stop}"));
    let encoding = tokenizer
        .encode(text.as_str(), false)
        .expect("the raw text tokenizes");
    let mut tokens: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
    let finish = if finish == "length" {
        FinishReason::Length
    } else {
        if stop.is_none() {
            tokens.push(stop_id);
        }
        FinishReason::Stop
    };
    let mut script = Script::new(tokens, finish);
    script.first_logprobs = first_logprobs(case, tokenizer);
    Some((prompt, script))
}

/// GPT-2's `bytes_to_unicode`: the character a byte-level vocabulary
/// writes `byte` as.
fn gpt2_char(byte: u8) -> char {
    let printable =
        |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let code = u32::from(byte);
    if printable(code) {
        return char::from(byte);
    }
    let index = (0..code).filter(|&b| !printable(b)).count();
    char::from_u32(256 + u32::try_from(index).expect("under 68")).expect("a character")
}

/// The id of the token whose bytes are `bytes`.
fn id_of(tokenizer: &Tokenizer, bytes: &[u8]) -> i64 {
    let piece: String = bytes.iter().map(|&byte| gpt2_char(byte)).collect();
    let id = tokenizer
        .token_to_id(&piece)
        .unwrap_or_else(|| panic!("no single token is {piece:?}"));
    i64::from(id)
}

/// The first-token logprobs behind a logprobs case's recorded answer, as
/// the engine reports them for the request's K. The answer names tokens by
/// their bytes (chat) or text (completions), which give back their ids.
fn first_logprobs(case: &Case, tokenizer: &Tokenizer) -> Option<FirstLogprobs> {
    let logprobs = &case.fixture["response"]["body"]["choices"][0]["logprobs"];
    let logprob = |value: &Value| serde_json::from_value::<f32>(value.clone()).expect("a number");
    if let Some(sampled) = logprobs.get("content").and_then(|content| content.get(0)) {
        let bytes = |entry: &Value| -> Vec<u8> {
            serde_json::from_value(entry["bytes"].clone()).expect("the token's bytes")
        };
        let top = sampled["top_logprobs"].as_array()?;
        return Some(FirstLogprobs {
            id: id_of(tokenizer, &bytes(sampled)),
            logprob: logprob(&sampled["logprob"]),
            top_ids: top
                .iter()
                .map(|entry| id_of(tokenizer, &bytes(entry)))
                .collect(),
            top_logprobs: top.iter().map(|entry| logprob(&entry["logprob"])).collect(),
        });
    }
    let k = usize::try_from(case.fixture["request"]["body"].get("logprobs")?.as_i64()?).ok()?;
    let top = logprobs["top_logprobs"][0].as_object()?;
    Some(FirstLogprobs {
        id: logprobs["token_ids"][0].as_i64()?,
        logprob: logprob(&logprobs["token_logprobs"][0]),
        top_ids: top
            .keys()
            .take(k)
            .map(|text| id_of(tokenizer, text.as_bytes()))
            .collect(),
        top_logprobs: top.values().take(k).map(logprob).collect(),
    })
}

/// What the Rust server answered.
struct Answer {
    status: u16,
    content_type: String,
    body: Option<Value>,
    text: Option<String>,
    frames: Option<Vec<Value>>,
}

/// Parse server-sent events: `{"event"?, "data"}` and `{"comment"}` frames.
fn parse_sse(text: &str, limit: Option<usize>) -> Vec<Value> {
    let mut frames = Vec::new();
    let mut event: Option<String> = None;
    let mut data: Vec<&str> = Vec::new();
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() {
            if !data.is_empty() {
                let joined = data.join("\n");
                let parsed = serde_json::from_str(&joined).unwrap_or(Value::String(joined));
                let mut frame = Map::new();
                if let Some(name) = event.take() {
                    frame.insert("event".into(), Value::String(name));
                }
                frame.insert("data".into(), parsed);
                frames.push(Value::Object(frame));
                data.clear();
                if limit
                    .is_some_and(|n| frames.iter().filter(|f| f.get("data").is_some()).count() >= n)
                {
                    break;
                }
            }
            event = None;
        } else if let Some(comment) = line.strip_prefix(':') {
            frames.push(json!({"comment": comment.trim()}));
        } else if let Some(name) = line.strip_prefix("event:") {
            event = Some(name.trim().to_owned());
        } else if let Some(value) = line.strip_prefix("data:") {
            data.push(value.strip_prefix(' ').unwrap_or(value));
        }
    }
    frames
}

async fn send(
    client: &reqwest::Client,
    base: &str,
    request: &Value,
    limit: Option<usize>,
) -> Answer {
    let method = request["method"].as_str().expect("a request has a method");
    let url = format!(
        "{base}{}",
        request["path"].as_str().expect("a request has a path")
    );
    let mut builder = match method {
        "GET" => client.get(&url),
        "POST" => client.post(&url),
        other => panic!("unexpected method {other}"),
    };
    if let Some(raw) = request.get("raw_body").and_then(Value::as_str) {
        builder = builder
            .header("content-type", "application/json")
            .body(raw.to_owned());
    } else if let Some(body) = request.get("body") {
        builder = builder.json(body);
    }
    let mut response = builder.send().await.expect("the server answers");
    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    if content_type.starts_with("text/event-stream") {
        let mut text = String::new();
        while let Some(chunk) = response.chunk().await.expect("the stream reads") {
            text.push_str(&String::from_utf8_lossy(&chunk));
            if let Some(n) = limit
                && parse_sse(&text, None)
                    .iter()
                    .filter(|f| f.get("data").is_some())
                    .count()
                    >= n
            {
                break;
            }
        }
        return Answer {
            status,
            content_type,
            body: None,
            text: None,
            frames: Some(parse_sse(&text, limit)),
        };
    }
    let text = response.text().await.expect("the body reads");
    match serde_json::from_str(&text) {
        Ok(body) => Answer {
            status,
            content_type,
            body: Some(body),
            text: None,
            frames: None,
        },
        Err(_) => Answer {
            status,
            content_type,
            body: None,
            text: Some(text),
            frames: None,
        },
    }
}

/// Labels the ids of one answer in order of first appearance, keeping their
/// prefix and length: `chatcmpl-<id1:32>`.
#[derive(Default)]
struct Ids(HashMap<String, usize>);

const ID_PREFIXES: &[&str] = &[
    "chatcmpl-",
    "cmpl-",
    "resp_",
    "msg_",
    "call_",
    "fc_",
    "rs_",
    "toolu_",
    "req_",
];

impl Ids {
    fn label(&mut self, text: &str) -> Option<String> {
        let prefix = ID_PREFIXES.iter().find(|p| text.starts_with(**p))?;
        let rest = &text[prefix.len()..];
        if rest.len() < 6 || !rest.chars().all(|c| c.is_ascii_alphanumeric()) {
            return None;
        }
        let next = self.0.len() + 1;
        let n = *self.0.entry(text.to_owned()).or_insert(next);
        Some(format!("{prefix}<id{n}:{}>", rest.len()))
    }
}

/// The answer with its volatile parts masked.
fn normalize(value: &Value, ids: &mut Ids) -> Value {
    match value {
        Value::Object(object) => {
            let mut out = Map::new();
            for (key, item) in object {
                let masked = match key.as_str() {
                    "mtplx_stats" | "mtplx_progress" => json!("<stats>"),
                    "created" | "created_at" | "completed_at" | "ts" if item.is_number() => {
                        json!("<time>")
                    }
                    "timings" if item.is_object() => {
                        let keys: Map<String, Value> = item
                            .as_object()
                            .into_iter()
                            .flatten()
                            .map(|(k, _)| (k.clone(), json!("<num>")))
                            .collect();
                        Value::Object(keys)
                    }
                    "cached_tokens" => json!("<cached>"),
                    _ => normalize(item, ids),
                };
                out.insert(key.clone(), masked);
            }
            // Anthropic usage: the prompt total, not its cache split.
            if let (Some(input), Some(cached)) = (
                object.get("input_tokens").and_then(Value::as_u64),
                object
                    .get("cache_read_input_tokens")
                    .and_then(Value::as_u64),
            ) {
                out.insert("input_tokens".into(), json!(input + cached));
                out.insert("cache_read_input_tokens".into(), json!("<cached>"));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(|v| normalize(v, ids)).collect()),
        Value::String(text) => ids.label(text).map_or_else(|| value.clone(), Value::String),
        other => other.clone(),
    }
}

/// The kind of text a stream frame adds, and the text, when it only adds
/// text: consecutive frames of one kind merge.
fn delta_kind(frame: &Value) -> Option<(String, String)> {
    let data = frame.get("data")?;
    if let Some(choice) = data.get("choices").and_then(|c| c.get(0)) {
        if !choice.get("finish_reason").is_none_or(Value::is_null) || data.get("usage").is_some() {
            return None;
        }
        let delta = choice.get("delta")?.as_object()?;
        if let Some(text) = choice.get("text").and_then(Value::as_str) {
            return Some(("text".into(), text.to_owned()));
        }
        if delta.len() != 1 {
            return None;
        }
        let (key, value) = delta.iter().next()?;
        return Some((key.clone(), value.as_str()?.to_owned()));
    }
    match data.get("type")?.as_str()? {
        "response.output_text.delta"
        | "response.reasoning_text.delta"
        | "response.reasoning_summary_text.delta"
        | "response.function_call_arguments.delta" => Some((
            format!(
                "{}#{}#{}",
                data["type"],
                data.get("item_id")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                data.get("content_index")
                    .map(ToString::to_string)
                    .unwrap_or_default()
            ),
            data.get("delta")?.as_str()?.to_owned(),
        )),
        "content_block_delta" => {
            let delta = data.get("delta")?;
            let kind = delta.get("type")?.as_str()?;
            let field = match kind {
                "text_delta" => "text",
                "thinking_delta" => "thinking",
                "input_json_delta" => "partial_json",
                _ => return None,
            };
            Some((
                format!("{kind}#{}", data.get("index")?),
                delta.get(field)?.as_str()?.to_owned(),
            ))
        }
        _ => None,
    }
}

/// Write `text` back as the frame's delta.
fn set_delta(frame: &mut Value, text: String) {
    let data = &mut frame["data"];
    if let Some(choice) = data.get_mut("choices").and_then(|c| c.get_mut(0)) {
        if choice.get("text").is_some() {
            choice["text"] = Value::String(text);
        } else if let Some(delta) = choice.get_mut("delta").and_then(Value::as_object_mut)
            && let Some((_, value)) = delta.iter_mut().next()
        {
            *value = Value::String(text);
        }
        return;
    }
    if data.get("type").and_then(Value::as_str) == Some("content_block_delta") {
        let delta = &mut data["delta"];
        let field = match delta["type"].as_str() {
            Some("text_delta") => "text",
            Some("thinking_delta") => "thinking",
            _ => "partial_json",
        };
        delta[field] = Value::String(text);
    } else {
        data["delta"] = Value::String(text);
    }
}

/// The frames that carry the contract: comments and progress chunks dropped,
/// consecutive deltas of one kind merged, sequence numbers renumbered.
fn contract_frames(frames: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut last_kind: Option<String> = None;
    for frame in frames {
        let Some(data) = frame.get("data") else {
            continue;
        };
        if data.get("mtplx_progress").is_some() {
            continue;
        }
        let kind = delta_kind(frame);
        match (&kind, &last_kind, out.last_mut()) {
            (Some((kind, text)), Some(previous), Some(last)) if kind == previous => {
                let merged = format!(
                    "{}{text}",
                    delta_kind(last).map(|(_, t)| t).unwrap_or_default()
                );
                set_delta(last, merged);
            }
            _ => out.push(frame.clone()),
        }
        last_kind = kind.map(|(kind, _)| kind);
    }
    for (index, frame) in out.iter_mut().enumerate() {
        if let Some(sequence) = frame
            .get_mut("data")
            .and_then(|d| d.get_mut("sequence_number"))
            && sequence.is_number()
        {
            *sequence = json!(index + 1);
        }
    }
    out
}

/// The first place two values differ, as a JSON pointer and both values.
fn first_diff(expected: &Value, actual: &Value, path: &str) -> Option<String> {
    let brief = |value: &Value| {
        let text = value.to_string();
        match text.char_indices().nth(160) {
            Some((at, _)) => format!("{}…", &text[..at]),
            None => text,
        }
    };
    match (expected, actual) {
        (Value::Object(a), Value::Object(b)) => {
            for (key, value) in a {
                let here = format!("{path}/{key}");
                match b.get(key) {
                    None => return Some(format!("{here}: missing (Python: {})", brief(value))),
                    Some(other) => {
                        if let Some(diff) = first_diff(value, other, &here) {
                            return Some(diff);
                        }
                    }
                }
            }
            b.keys()
                .find(|key| !a.contains_key(*key))
                .map(|key| format!("{path}/{key}: extra (Rust: {})", brief(&b[key])))
        }
        (Value::Array(a), Value::Array(b)) => {
            for (index, (x, y)) in a.iter().zip(b).enumerate() {
                if let Some(diff) = first_diff(x, y, &format!("{path}/{index}")) {
                    return Some(diff);
                }
            }
            (a.len() != b.len()).then(|| {
                format!(
                    "{path}: {} items in Python, {} in Rust (next: {})",
                    a.len(),
                    b.len(),
                    brief(
                        a.get(b.len())
                            .or_else(|| b.get(a.len()))
                            .unwrap_or(&Value::Null)
                    )
                )
            })
        }
        (Value::Number(a), Value::Number(b)) if a.as_f64() == b.as_f64() => None,
        _ => (expected != actual).then(|| {
            format!(
                "{path}: Python {} | Rust {}",
                brief(expected),
                brief(actual)
            )
        }),
    }
}

/// A JSON value's type name.
const fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn masked(value: &Value, pointers: &[&str]) -> Value {
    let mut value = value.clone();
    for pointer in pointers {
        if let Some(slot) = value.pointer_mut(pointer) {
            *slot = json!("<masked>");
        }
    }
    value
}

/// Compare one case's answers.
fn compare(case: &Case, answer: &Answer) -> Result<(), String> {
    let expected = &case.fixture["response"];
    let status = u16::try_from(expected["status"].as_u64().unwrap_or_default()).unwrap_or_default();
    if status != answer.status {
        let body = answer.body.as_ref().map_or_else(
            || answer.text.clone().unwrap_or_default(),
            ToString::to_string,
        );
        return Err(format!(
            "status: Python {status} | Rust {} ({body:.200})",
            answer.status
        ));
    }
    let python_type = expected["headers"]["content-type"]
        .as_str()
        .unwrap_or_default();
    let base = |t: &str| t.split(';').next().unwrap_or_default().trim().to_owned();
    if base(python_type) != base(&answer.content_type) {
        return Err(format!(
            "content-type: Python {python_type} | Rust {}",
            answer.content_type
        ));
    }
    let masks = MASKS
        .iter()
        .find(|(name, _)| *name == case.name)
        .map_or(&[][..], |(_, pointers)| pointers);
    let (python, rust) = if let Some(frames) = expected.get("frames").and_then(Value::as_array) {
        let mine = answer.frames.as_deref().unwrap_or_default();
        let mut python_ids = Ids::default();
        let mut rust_ids = Ids::default();
        (
            Value::Array(
                contract_frames(frames)
                    .iter()
                    .map(|f| normalize(f, &mut python_ids))
                    .collect(),
            ),
            Value::Array(
                contract_frames(mine)
                    .iter()
                    .map(|f| normalize(f, &mut rust_ids))
                    .collect(),
            ),
        )
    } else if let Some(body) = expected.get("body") {
        let mine = answer.body.clone().unwrap_or(Value::Null);
        (
            normalize(body, &mut Ids::default()),
            normalize(&mine, &mut Ids::default()),
        )
    } else {
        (
            expected.get("text").cloned().unwrap_or(Value::Null),
            answer.text.clone().map_or(Value::Null, Value::String),
        )
    };
    if let Some((_, pointer)) = ORDERED.iter().find(|(name, _)| *name == case.name) {
        let keys = |value: &Value| {
            value
                .pointer(pointer)
                .and_then(Value::as_object)
                .map(|object| object.keys().cloned().collect::<Vec<_>>())
        };
        if keys(&python) != keys(&rust) {
            return Err(format!(
                "{pointer}: keys differ in name or order: Python {:?} | Rust {:?}",
                keys(&python),
                keys(&rust)
            ));
        }
    }
    if let Some((_, pointers)) = KEYED.iter().find(|(name, _)| *name == case.name) {
        for pointer in *pointers {
            let theirs = python
                .pointer(pointer)
                .ok_or_else(|| format!("{pointer}: not in Python's answer (fix KEYED)"))?;
            let ours = rust
                .pointer(pointer)
                .ok_or_else(|| format!("{pointer}: missing"))?;
            if type_name(theirs) != type_name(ours) {
                return Err(format!(
                    "{pointer}: Python {} | Rust {}",
                    type_name(theirs),
                    type_name(ours)
                ));
            }
        }
        return Ok(());
    }
    first_diff(&masked(&python, masks), &masked(&rust, masks), "").map_or(Ok(()), Err)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_rust_server_answers_like_python() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let cases = cases();
    let by_name: HashMap<&str, &Case> = cases.iter().map(|c| (c.name.as_str(), c)).collect();
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let stop_id = mtplx_engine::default_stop_ids(&pack, &tokenizer)
        .expect("the pack names its stop ids")
        .into_iter()
        .next()
        .expect("the pack has a stop id");
    let backend = Arc::new(FakeBackend::new(Arc::clone(&tokenizer), &pack));
    let model_id = by_name["models"].fixture["response"]["body"]["data"][0]["id"]
        .as_str()
        .map(str::to_owned);
    let state = AppState::with_backend(&pack, model_id, Arc::clone(&backend) as Arc<_>)
        .expect("the server state builds");
    // The thermal routes read a sandbox: an empty home and PATH, and live
    // ThermalForge forbidden, so no case reads or changes the real fans.
    let fan_home = tempfile::tempdir().expect("a fan sandbox");
    let fan_home_text = fan_home.path().to_string_lossy().into_owned();
    state.set_fans(mtplx_server::thermal::Fans::from_lookup(|key| match key {
        "HOME" => Some(fan_home_text.clone()),
        "PATH" => Some(String::new()),
        "MTPLX_THERMALFORGE_FORBID_LIVE" => Some("1".to_owned()),
        _ => None,
    }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();

    let mut results: BTreeMap<usize, (String, Result<(), String>)> = BTreeMap::new();
    for (index, case) in cases.iter().enumerate() {
        match script(case, &by_name, &tokenizer, stop_id) {
            Some((Some(prompt), script)) => backend.script(prompt, script),
            Some((None, script)) => backend.fallback(script),
            None => {}
        }
        let limit = case.fixture["response"]
            .get("frames")
            .and_then(Value::as_array)
            .filter(|_| {
                case.fixture["request"]["path"]
                    .as_str()
                    .is_some_and(|p| p.contains("metrics/stream"))
            })
            .map(Vec::len);
        let answer = send(&client, &base, &case.fixture["request"], limit).await;
        results.insert(index, (case.name.clone(), compare(case, &answer)));
    }

    let mut report = String::new();
    let mut unexpected_failures = Vec::new();
    let mut unexpected_passes = Vec::new();
    for (name, result) in results.values() {
        let gap = KNOWN_GAPS.contains(&name.as_str());
        match (result, gap) {
            (Ok(()), true) => unexpected_passes.push(name.clone()),
            (Err(why), false) => unexpected_failures.push(format!("{name}: {why}")),
            (Ok(()), false) | (Err(_), true) => {}
        }
        let mark = match (result, gap) {
            (Ok(()), false) => "pass",
            (Ok(()), true) => "PASS (listed as a gap)",
            (Err(_), true) => "gap",
            (Err(_), false) => "FAIL",
        };
        let why = result
            .as_ref()
            .err()
            .map(String::as_str)
            .unwrap_or_default();
        let _ = writeln!(report, "{mark:>6}  {name}  {why}");
    }
    let passed = results.values().filter(|(_, r)| r.is_ok()).count();
    eprintln!(
        "{report}{passed} of {} cases answer like Python",
        results.len()
    );
    assert!(
        unexpected_failures.is_empty() && unexpected_passes.is_empty(),
        "contract: {} new failures, {} gaps that now pass (remove them from KNOWN_GAPS)\n{}\n{}",
        unexpected_failures.len(),
        unexpected_passes.len(),
        unexpected_failures.join("\n"),
        unexpected_passes.join("\n"),
    );
}

/// Every `pointer -> types` of `shape` checked against `value`: a pointer
/// that resolves to nothing, or to a JSON type the shape does not allow
/// (`"string|null"` allows either).
fn shape_errors(value: &Value, shape: &Map<String, Value>) -> Vec<String> {
    shape
        .iter()
        .filter_map(|(pointer, types)| {
            let types = types.as_str().unwrap_or_default();
            let Some(found) = value.pointer(pointer) else {
                return Some(format!("{pointer}: missing"));
            };
            let actual = match found {
                Value::Null => "null",
                Value::Bool(_) => "boolean",
                Value::Number(_) => "number",
                Value::String(_) => "string",
                Value::Array(_) => "array",
                Value::Object(_) => "object",
            };
            (!types.split('|').any(|allowed| allowed == actual))
                .then(|| format!("{pointer}: {actual} not {types}"))
        })
        .collect()
}

/// The shapes `rust/tools/contract/admin-shapes.json` gives each admin
/// answer, by name.
fn admin_shapes() -> Map<String, Value> {
    read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/contract/admin-shapes.json"))
        ["shapes"]
        .as_object()
        .cloned()
        .expect("admin-shapes.json has a shapes object")
}

/// A GET's status and JSON body.
async fn get_json(client: &reqwest::Client, url: &str) -> (u16, Value) {
    let response = client.get(url).send().await.expect("the GET answers");
    let status = response.status().as_u16();
    (status, response.json().await.expect("a JSON body"))
}

/// A POST's status and JSON body, with `headers` and an optional JSON body.
async fn post_json(
    client: &reqwest::Client,
    url: &str,
    headers: &[(&str, &str)],
    body: Option<&Value>,
) -> (u16, Value) {
    let mut builder = client.post(url);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    if let Some(body) = body {
        builder = builder.json(body);
    }
    let response = builder.send().await.expect("the POST answers");
    let status = response.status().as_u16();
    (status, response.json().await.expect("a JSON body"))
}

/// The session the banked contract test commits turns in.
const ADMIN_SESSION: &str = "contract-admin";

/// Serve the pack at `pack` from a [`FakeBackend::banked`] whose every turn
/// answers "Hello." and commits in [`ADMIN_SESSION`]; the server's base URL.
async fn serve_banked(pack: &Path) -> String {
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(pack).expect("the pack's tokenizer loads"));
    let stop_id = mtplx_engine::default_stop_ids(pack, &tokenizer)
        .expect("the pack names its stop ids")
        .into_iter()
        .next()
        .expect("the pack has a stop id");
    let mut tokens: Vec<i64> = tokenizer
        .encode("Hello.", false)
        .expect("encodes")
        .get_ids()
        .iter()
        .map(|&id| i64::from(id))
        .collect();
    tokens.push(stop_id);
    let mut script = Script::new(tokens, FinishReason::Stop);
    script.session = Some(SessionOutcome {
        session_id: ADMIN_SESSION.to_owned(),
        session_source: "header.x-mtplx-session-id".to_owned(),
        hit: false,
        miss_reason: Some("new_session".to_owned()),
        cached_tokens: 0,
        new_prefill_tokens: 9,
        source: "none".to_owned(),
        restore_seconds: 0.0,
        precision: None,
    });
    let backend = Arc::new(FakeBackend::banked(Arc::clone(&tokenizer), pack));
    backend.fallback(script);
    let state = AppState::with_banked_backend(pack, None, backend as Arc<_>)
        .expect("the server state builds");
    sandbox_fans(&state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    base
}

/// One chat turn in [`ADMIN_SESSION`], which commits.
async fn commit_turn(client: &reqwest::Client, base: &str) {
    let chat = json!({
        "model": "x",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 8,
        "temperature": 0,
        "stream": false,
    });
    let (status, _) = post_json(
        client,
        &format!("{base}/v1/chat/completions"),
        &[("x-mtplx-session-id", ADMIN_SESSION)],
        Some(&chat),
    )
    .await;
    assert_eq!(status, 200);
}

/// `GET /admin/sessions` after one committed turn: every shape holds, the
/// session is listed with its bytes, the bank holds its one prefix, and the
/// snapshot (built from the bank's published report) lists it too.
async fn check_listing(client: &reqwest::Client, base: &str, shapes: &Map<String, Value>) {
    let shape = |name: &str| {
        shapes[name]
            .as_object()
            .unwrap_or_else(|| panic!("admin-shapes.json has the shape {name}"))
    };
    let (status, listed) = get_json(client, &format!("{base}/admin/sessions")).await;
    assert_eq!(status, 200);
    let mut errors = shape_errors(&listed, shape("sessions"));
    errors.extend(shape_errors(&listed["session_bank"], shape("session_bank")));
    for (index, row) in listed["sessions"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        errors.extend(
            shape_errors(row, shape("session_row"))
                .into_iter()
                .map(|error| format!("sessions/{index} {error}")),
        );
    }
    let prefixes = listed["session_bank"]["prefixes"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    for (index, row) in prefixes.iter().enumerate() {
        errors.extend(
            shape_errors(row, shape("prefix_row"))
                .into_iter()
                .map(|error| format!("prefixes/{index} {error}")),
        );
    }
    if !listed["last_prefix_diagnostic"].is_null() {
        errors.extend(shape_errors(
            &listed["last_prefix_diagnostic"],
            shape("prefix_diagnostic"),
        ));
    }
    assert!(errors.is_empty(), "shape errors: {errors:#?}");
    assert_eq!(listed["count"], 1);
    assert_eq!(listed["sessions"][0]["session_id"], ADMIN_SESSION);
    assert!(
        listed["sessions"][0]["bytes"]
            .as_u64()
            .is_some_and(|bytes| bytes > 0)
    );
    assert_eq!(prefixes.len(), 1);
    assert_eq!(prefixes[0]["session_id"], ADMIN_SESSION);
    let (status, snapshot) = get_json(client, &format!("{base}/v1/mtplx/snapshot")).await;
    assert_eq!(status, 200);
    assert_eq!(snapshot["sessions"]["count"], 1);
}

/// `POST {path}` with no body answers 200 with no `shape_errors` against
/// the shape `name`; its body.
async fn post_shaped(
    client: &reqwest::Client,
    base: &str,
    path: &str,
    shapes: &Map<String, Value>,
    name: &str,
) -> Value {
    let (status, body) = post_json(client, &format!("{base}{path}"), &[], None).await;
    assert_eq!(status, 200, "{path}");
    let shape = shapes[name].as_object().expect("a shape is an object");
    let errors = shape_errors(&body, shape);
    assert!(errors.is_empty(), "{path} shape errors: {errors:#?}");
    body
}

/// The session admin routes of a server that keeps a session bank answer
/// with the keys and types `admin-shapes.json` takes from the Python server:
/// a session is listed once its turn commits, a clear of one session or of
/// everything empties the list, and without an SSD tier the archive is
/// refused as Python refuses it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_banked_admin_routes_answer_with_pythons_shapes() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let shapes = admin_shapes();
    let base = serve_banked(&pack).await;
    let client = reqwest::Client::new();

    // An unknown session clears as Python's recorded answer.
    let python = read(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/python/admin-session-clear-unknown.json"),
    );
    let (status, cleared) = post_json(
        &client,
        &format!("{base}/admin/sessions/unknown/clear"),
        &[],
        None,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(cleared, python["response"]["body"]);

    commit_turn(&client, &base).await;
    check_listing(&client, &base, &shapes).await;

    // Clearing the session removes its row and its entry.
    let path = format!("/admin/sessions/{ADMIN_SESSION}/clear");
    let cleared = post_shaped(&client, &base, &path, &shapes, "clear_known").await;
    assert_eq!(cleared["existed"], true);
    assert_eq!(cleared["bank_entries_cleared"], 1);
    let (_, listed) = get_json(&client, &format!("{base}/admin/sessions")).await;
    assert_eq!(listed["count"], 0);
    assert_eq!(listed["session_bank"]["prefixes"], json!([]));

    // Clearing the cache forgets every session and entry.
    commit_turn(&client, &base).await;
    let cleared = post_shaped(&client, &base, "/admin/cache/clear", &shapes, "cache_clear").await;
    assert_eq!(cleared["bank_entries_cleared"], 1);
    assert_eq!(cleared["sessions_cleared"], 1);
    let (_, listed) = get_json(&client, &format!("{base}/admin/sessions")).await;
    assert_eq!(listed["count"], 0);
    assert_eq!(listed["session_bank"]["entries"], 0);

    // Without an SSD tier: disabled stats and a refused archive.
    let (status, ssd) = get_json(&client, &format!("{base}/admin/cache/ssd")).await;
    assert_eq!(status, 200);
    let errors = shape_errors(&ssd, shapes["ssd_disabled"].as_object().expect("a shape"));
    assert!(errors.is_empty(), "shape errors: {errors:#?}");
    assert_eq!(ssd["enabled"], false);
    let path = "/admin/cache/ssd/archive";
    let archived = post_shaped(&client, &base, path, &shapes, "archive_refused").await;
    assert_eq!(archived["archived"], false);
    assert_eq!(archived["reason"], "ssd_cache_disabled");
    assert_eq!(archived["ram_cache_unchanged"], true);

    // Capabilities name the SSD routes, and the tier is off.
    let (status, capabilities) =
        get_json(&client, &format!("{base}/v1/mtplx/app/capabilities")).await;
    assert_eq!(status, 200);
    assert_eq!(capabilities["endpoints"]["ssd_cache"], "/admin/cache/ssd");
    assert_eq!(
        capabilities["endpoints"]["ssd_cache_archive"],
        "/admin/cache/ssd/archive"
    );
    assert_eq!(capabilities["features"]["ssd_session_cache"], false);
}

/// `GET /` serves Python's chat page with this server's values, and `HEAD /`
/// answers 200 with no body and no content type, as Python does. The page's
/// bytes are checked against Python's own render in `chat_ui`'s unit tests.
#[tokio::test]
async fn the_chat_page_is_served_at_the_root() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let backend = Arc::new(FakeBackend::new(tokenizer, &pack));
    let state = AppState::with_backend(&pack, Some("qwen4-page".to_owned()), backend)
        .expect("the server state builds");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();

    let response = client.get(format!("{base}/")).send().await.expect("GET /");
    assert_eq!(response.status(), 200);
    assert_eq!(
        response.headers()["content-type"],
        "text/html; charset=utf-8"
    );
    let page = response.text().await.expect("the page");
    assert!(page.contains(r#"const MODEL_ID = "qwen4-page";"#));
    assert!(page.contains(r#"<div class="mp-model">qwen4-page</div>"#));
    assert!(page.contains("<span class=\"dim\">local · no API key</span>"));
    assert!(page.contains(&format!("<span class=\"dim\">{base}/v1</span>")));
    assert!(!page.contains("__"), "every placeholder is filled");

    // The controls start from what the settings route reports.
    let (_, settings) = get_json(&client, &format!("{base}/v1/mtplx/settings")).await;
    let defaults = page
        .lines()
        .find_map(|line| line.trim().strip_prefix("const DEFAULTS = "))
        .and_then(|rest| rest.strip_suffix(';'))
        .expect("the page names its defaults");
    let defaults: Value = serde_json::from_str(defaults).expect("the defaults are JSON");
    for key in ["temperature", "top_p", "top_k", "depth"] {
        assert_eq!(defaults[key], settings[key], "{key}");
    }
    assert_eq!(defaults["reasoning"], "auto");
    assert_eq!(
        defaults["mtp_enabled"],
        json!(settings["generation_mode"] == "mtp")
    );

    let response = client
        .head(format!("{base}/"))
        .send()
        .await
        .expect("HEAD /");
    assert_eq!(response.status(), 200);
    assert!(response.headers().get("content-type").is_none());
    assert_eq!(response.text().await.expect("no body"), "");
}

/// What `/health`, the settings, `/v1` and the chat page report about the
/// API key, read with `bearer` (when given).
async fn auth_report(
    client: &reqwest::Client,
    base: &str,
    bearer: Option<&str>,
) -> (Value, Value, Value, String) {
    let get = |path: &str| {
        let request = client.get(format!("{base}{path}"));
        match bearer {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    };
    let health = get("/health").send().await.expect("GET /health");
    assert_eq!(health.status(), 200);
    let health: Value = health.json().await.expect("the health JSON");
    let settings = get("/v1/mtplx/settings")
        .send()
        .await
        .expect("the settings");
    assert_eq!(settings.status(), 200);
    let settings: Value = settings.json().await.expect("the settings JSON");
    let root = get("/v1").send().await.expect("GET /v1");
    assert_eq!(root.status(), 200);
    let root: Value = root.json().await.expect("the /v1 JSON");
    let page = get("/").send().await.expect("GET /");
    assert_eq!(page.status(), 200);
    let page = page.text().await.expect("the page");
    (health, settings, root, page)
}

/// `/health`, the settings, `/v1` and the chat page report the gate's
/// policy as Python reports its flags: whether a key is required and where
/// it came from, and `/health` the rate limit. The key itself never shows.
#[tokio::test]
async fn the_answers_report_the_api_key_policy() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let backend = Arc::new(FakeBackend::new(tokenizer, &pack));
    let state = AppState::with_backend(&pack, Some("qwen4-auth".to_owned()), backend)
        .expect("the server state builds");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(
        listener,
        Arc::clone(&state),
        std::future::pending(),
    ));
    let client = reqwest::Client::new();

    let (health, settings, root, page) = auth_report(&client, &base, None).await;
    assert_eq!(health["api_key_required"], false);
    assert_eq!(health["api_key_source"], "none");
    assert_eq!(health["rate_limit_per_minute"], 0);
    assert_eq!(health["startup"]["api_key_required"], false);
    assert_eq!(health["startup"]["api_key_source"], "none");
    assert!(health["session_bank"].is_object());
    assert_eq!(health["session_bank"]["dynamic_ceiling_errors"], 0);
    assert_eq!(health["session_bank"]["dynamic_ceiling_bytes"], Value::Null);
    assert_eq!(health["requests_cancelled"], 0);
    assert_eq!(health["dashboard_active_requests"], 0);
    assert!(health.get("idle_seconds").is_some());
    assert_eq!(health["stream_interval"], 1);
    assert_eq!(health["paged_kv_quantization"], "off");
    assert_eq!(settings["api_key_required"], false);
    assert_eq!(settings["api_key_source"], "none");
    assert_eq!(root["openwebui"]["api_key"], "leave blank for localhost");
    assert!(page.contains("<span class=\"dim\">local · no API key</span>"));
    let keys: Vec<&str> = health
        .as_object()
        .expect("an object")
        .keys()
        .map(String::as_str)
        .collect();
    let at = keys
        .iter()
        .position(|&key| key == "max_response_tokens")
        .expect("max_response_tokens");
    assert_eq!(
        keys[at..at + 4],
        [
            "max_response_tokens",
            "api_key_required",
            "api_key_source",
            "rate_limit_per_minute"
        ]
    );

    let secret = "k1-never-shown";
    state.set_security(SecurityConfig {
        api_key: Some(secret.to_owned()),
        api_key_source: "flag".to_owned(),
        rate_limit_per_minute: 7,
        cors_origins: Vec::new(),
    });
    let (health, settings, root, page) = auth_report(&client, &base, Some(secret)).await;
    assert_eq!(health["api_key_required"], true);
    assert_eq!(health["api_key_source"], "flag");
    assert_eq!(health["rate_limit_per_minute"], 7);
    assert_eq!(health["startup"]["api_key_required"], true);
    assert_eq!(health["startup"]["api_key_source"], "flag");
    assert!(health["startup"].get("rate_limit_per_minute").is_none());
    assert_eq!(settings["api_key_required"], true);
    assert_eq!(settings["api_key_source"], "flag");
    assert_eq!(
        root["openwebui"]["api_key"],
        "use the API key you started MTPLX with"
    );
    assert!(page.contains("<span class=\"dim\">API key required</span>"));
    assert!(!page.contains("local · no API key"));
    for answer in [
        &health.to_string(),
        &settings.to_string(),
        &root.to_string(),
        &page,
    ] {
        assert!(
            !answer.contains(secret),
            "the key stays out of every answer"
        );
    }
}

/// The prompt-scoring cases `record_scoring.py` recorded, in its order.
fn scoring_cases() -> Vec<Value> {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/scoring");
    read(&fixtures.join("index.json"))["cases"]
        .as_array()
        .expect("the index lists the cases")
        .iter()
        .map(|name| {
            let name = name.as_str().expect("a case name");
            read(&fixtures.join(format!("{name}.json")))
        })
        .collect()
}

/// A body as text, its key order kept, with the id and creation time a
/// fresh request draws set to `reference`'s.
fn scoring_text(body: &Value, reference: &Value) -> String {
    let mut body = body.clone();
    for key in ["id", "created"] {
        body[key] = reference[key].clone();
    }
    serde_json::to_string(&body).expect("JSON")
}

/// Python's `_prompt_scoring_response`, given fixed scores, against the
/// Rust route given the same scores: the same body key for key (the id and
/// time aside), and the same two 400s in Python's words and envelope.
/// `stream` and an absent `max_tokens` change nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prompt_scoring_answers_like_python() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let cases = scoring_cases();
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let backend = Arc::new(FakeBackend::new(tokenizer, &pack));
    let model = cases
        .iter()
        .find_map(|case| case["response"]["body"]["model"].as_str())
        .map(str::to_owned);
    let state = AppState::with_backend(&pack, model, Arc::clone(&backend) as Arc<_>)
        .expect("the server state builds");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let url = format!(
        "http://{}/v1/completions",
        listener.local_addr().expect("an address")
    );
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let envelope = read(&manifest.join("tests/fixtures/python/cmpl-negative-logprobs.json"))
        ["response"]["body"]["error"]
        .clone();

    assert!(cases.len() >= 9, "every recorded case is listed");
    for case in &cases {
        let name = case["name"].as_str().expect("a case name");
        let request = &case["request"]["body"];
        let prompt: Vec<i64> = request["prompt"]
            .as_array()
            .expect("a token-id prompt")
            .iter()
            .map(|id| id.as_i64().expect("an id"))
            .collect();
        if let Some(scores) = case.get("scores") {
            let scores: PromptScores =
                serde_json::from_value(scores.clone()).expect("the scores read");
            let mut script = Script::new(Vec::new(), FinishReason::Length);
            script.prompt_scores = Some(scores);
            backend.script(prompt, script);
        }
        let (status, body) = post_json(&client, &url, &[], Some(request)).await;
        let expected = &case["response"];
        assert_eq!(json!(status), expected["status"], "{name}: {body}");
        if let Some(detail) = expected.get("detail") {
            let mut error = envelope.clone();
            error["message"] = detail.clone();
            assert_eq!(body, json!({ "error": error }), "{name}");
        } else {
            let expected = &expected["body"];
            assert!(
                body["id"]
                    .as_str()
                    .is_some_and(|id| id.starts_with("cmpl-")),
                "{name}: {body}"
            );
            assert_eq!(
                scoring_text(&body, expected),
                scoring_text(expected, expected),
                "{name}"
            );
            let mut streamed = request.clone();
            streamed["stream"] = json!(true);
            streamed
                .as_object_mut()
                .expect("an object body")
                .remove("max_tokens");
            let (status, again) = post_json(&client, &url, &[], Some(&streamed)).await;
            assert_eq!(status, 200, "{name} streamed: {again}");
            assert_eq!(
                scoring_text(&again, expected),
                scoring_text(expected, expected),
                "{name} streamed"
            );
        }
    }
}

/// The ids `text` encodes to, without special tokens.
fn ids_of(tokenizer: &Tokenizer, text: &str) -> Vec<i64> {
    tokenizer
        .encode(text, false)
        .expect("the text encodes")
        .get_ids()
        .iter()
        .map(|&id| i64::from(id))
        .collect()
}

/// The guard test's chat request, with `extra`'s fields.
fn guard_chat(extra: &Value) -> Value {
    let mut body = json!({
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "max_tokens": 200,
        "temperature": 0,
        "reasoning_effort": "high",
    });
    body.as_object_mut()
        .expect("an object")
        .extend(extra.as_object().expect("an object").clone());
    body
}

/// The positions one guarded request overlays: `forced` (the bridge and
/// `</think>`) from `budget` on, then `<think>` banned for three positions,
/// where the script's thought goes on.
fn guard_steps(forced: &[i64], open: i64, thought: &[i64], budget: usize) -> Vec<Steered> {
    let mut steps: Vec<Steered> = forced
        .iter()
        .enumerate()
        .map(|(i, &id)| Steered {
            position: budget + i,
            overlay: vec![(id, mtplx_api::thinking_guard::FORCE_BOOST)],
            emitted: id,
        })
        .collect();
    for i in 0..3 {
        steps.push(Steered {
            position: budget + forced.len() + i,
            overlay: vec![(open, mtplx_api::thinking_guard::REENTRY_BAN)],
            emitted: thought[budget + i],
        });
    }
    steps
}

/// A chat request's thinking budget through the route: the guard forces
/// its bridge and `</think>` where the budget runs out, bans `<think>` for
/// its re-entry window, and the recent row carries its summary and the
/// client's cap. An operator budget applies to a request with tools, and a
/// request with neither runs unguarded.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_thinking_budget_closes_the_thought_where_it_runs_out() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let stop_id = mtplx_engine::default_stop_ids(&pack, &tokenizer)
        .expect("the pack names its stop ids")
        .into_iter()
        .next()
        .expect("a stop id");
    let backend = Arc::new(FakeBackend::new(Arc::clone(&tokenizer), &pack));
    let state = AppState::with_backend(
        &pack,
        Some("qwen4-guard".to_owned()),
        Arc::clone(&backend) as Arc<_>,
    )
    .expect("the server state builds");
    state.set_guard_env(Arc::new(|name: &str| {
        (name == "MTPLX_THINKING_REENTRY_BAN").then(|| "3".to_owned())
    }));
    state.set_agent_thinking_budget("4");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();

    let thought =
        "Let me think about this carefully, one small step after another, before I answer.";
    let answer = " The answer is four.";
    let mut script_ids = ids_of(&tokenizer, thought);
    script_ids.extend(ids_of(&tokenizer, answer));
    script_ids.push(stop_id);
    backend.fallback(Script::new(script_ids, FinishReason::Stop));
    let bridge = ids_of(&tokenizer, mtplx_api::thinking_guard::DEFAULT_BRIDGE);
    let open = ids_of(&tokenizer, "<think>")[0];
    let close = ids_of(&tokenizer, "</think>")[0];
    let mut forced = bridge.clone();
    forced.push(close);

    let thought_ids = ids_of(&tokenizer, thought);
    let expected_steps = |budget: usize| guard_steps(&forced, open, &thought_ids, budget);
    let latest = |client: reqwest::Client, base: String| async move {
        get_json(&client, &format!("{base}/metrics")).await.1["latest"].clone()
    };

    // A client cap of 6.
    let url = format!("{base}/v1/chat/completions");
    let (status, body) = post_json(
        &client,
        &url,
        &[],
        Some(&guard_chat(&json!({"thinking_budget": 6}))),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let message = &body["choices"][0]["message"];
    let reasoning = message["reasoning_content"].as_str().expect("reasoning");
    let content = message["content"].as_str().expect("content");
    let bridge_text = mtplx_api::thinking_guard::DEFAULT_BRIDGE.trim();
    assert!(reasoning.contains(bridge_text), "{reasoning:?}");
    assert!(!content.contains(bridge_text), "{content:?}");
    assert!(content.ends_with("The answer is four."), "{content:?}");
    assert_eq!(backend.steered(), expected_steps(6));
    let row = latest(client.clone(), base.clone()).await;
    assert_eq!(
        row["thinking_guard"],
        json!({"enabled": true, "budget_tokens": 6, "think_tokens": 6 + bridge.len(),
               "engaged": "budget", "forced_emitted": forced.len(), "closed_at": 6 + forced.len(),
               "dormant": true, "natural_closes": 1, "reopens": 0, "novelty_close": false,
               "reentry_banned_positions": 3})
    );
    assert_eq!(row["request_thinking_budget"], 6);
    assert_eq!(row["request_thinking_budget_field"], "thinking_budget");

    // No cap and no tools: no guard, an empty summary, no cap keys.
    let before = backend.steered().len();
    let (status, body) = post_json(&client, &url, &[], Some(&guard_chat(&json!({})))).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(backend.steered().len(), before);
    let row = latest(client.clone(), base.clone()).await;
    assert_eq!(row["thinking_guard"], json!({}));
    assert!(row.get("request_thinking_budget").is_none(), "{row}");

    // Tools and no cap: the operator's budget of 4.
    let tools = json!({"tools": [{"type": "function", "function": {
        "name": "get_weather", "description": "Weather by city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]});
    let (status, body) = post_json(&client, &url, &[], Some(&guard_chat(&tools))).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(backend.steered()[before..], expected_steps(4)[..]);
    let row = latest(client, base).await;
    assert_eq!(row["thinking_guard"]["budget_tokens"], 4);
    assert!(row.get("request_thinking_budget").is_none(), "{row}");
}

/// A valid body for each text route, to carry the compute-mode fields.
fn route_bodies() -> [(&'static str, Value); 5] {
    let messages = json!([{"role": "user", "content": "hi"}]);
    [
        (
            "/v1/chat/completions",
            json!({"messages": messages, "max_tokens": 1}),
        ),
        ("/v1/completions", json!({"prompt": "hi", "max_tokens": 1})),
        (
            "/v1/messages",
            json!({"model": "m", "max_tokens": 1, "messages": messages}),
        ),
        (
            "/v1/messages/count_tokens",
            json!({"model": "m", "messages": messages}),
        ),
        (
            "/v1/responses",
            json!({"input": "hi", "max_output_tokens": 1}),
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compute_mode_answers_like_python() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let backend = Arc::new(FakeBackend::new(Arc::clone(&tokenizer), &pack));
    let state = AppState::with_backend(&pack, None, backend as Arc<_>).expect("the state builds");
    sandbox_fans(&state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();

    // Every refusal Python records for a lossless load, on every text route.
    // The fixture's case with an empty `messages` checks the order below.
    let fixture = read(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tools/contract/smode/fixtures/smode.json"),
    );
    let refused: Vec<&Value> = fixture["requests"]
        .as_array()
        .expect("request cases")
        .iter()
        .filter(|case| case["loaded"] == "lossless" && case["status"] == 400)
        .filter(|case| case["body"].get("messages").is_none())
        .collect();
    assert!(refused.len() >= 10, "{} refused cases", refused.len());
    let mut sent = 0;
    for case in &refused {
        for (path, base_body) in route_bodies() {
            let mut body = base_body;
            for (key, value) in case["body"].as_object().expect("an object body") {
                body[key.as_str()] = value.clone();
            }
            let (status, answer) =
                post_json(&client, &format!("{base}{path}"), &[], Some(&body)).await;
            assert_eq!((status, &answer), (400, &case["response"]), "{path} {body}");
            sent += 1;
        }
    }
    eprintln!("compute mode: {sent} refusals answered like Python");

    // Python checks the compute mode after `messages must not be empty`, and
    // before the Responses route refuses fields it does not declare.
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let body = json!({"model": "m", "max_tokens": 1, "messages": [], "s_mode": true});
        let (status, answer) = post_json(&client, &format!("{base}{path}"), &[], Some(&body)).await;
        assert_eq!(status, 400, "{path}");
        assert_eq!(
            answer["error"]["message"], "messages must not be empty",
            "{path}"
        );
    }
    let body = json!({"input": "hi", "compute_mode": "lossless"});
    let (status, answer) =
        post_json(&client, &format!("{base}/v1/responses"), &[], Some(&body)).await;
    assert_eq!(status, 400);
    let message = answer["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains("unsupported field(s): compute_mode"),
        "{answer}"
    );

    // The receipts: lossless, and Python's profile digest when Python's
    // recording served this same pack.
    let (_, health) = get_json(&client, &format!("{base}/health")).await;
    assert_eq!(health["compute_mode"], "lossless");
    assert_eq!(health["smode_runtime"]["mode"], "lossless");
    assert_eq!(health["smode_runtime"]["attention_quant_active"], "exact");
    let python =
        read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/python/health.json"));
    let python = &python["response"]["body"];
    let python_path = python["model_path"].as_str().unwrap_or_default();
    let home = std::env::var("HOME").unwrap_or_default();
    let python_path = python_path
        .strip_prefix('~')
        .map_or_else(|| python_path.to_owned(), |rest| format!("{home}{rest}"));
    if Path::new(&python_path) == pack {
        assert_eq!(health["profile_digest"], python["profile_digest"]);
        assert_eq!(health["smode_runtime"], python["smode_runtime"]);
        assert_eq!(health["vision"], python["vision"]);
    } else {
        eprintln!("profile digest: Python recorded another pack ({python_path}), not compared");
    }
    let (_, settings) = get_json(&client, &format!("{base}/v1/mtplx/settings")).await;
    assert_eq!(settings["compute_mode"], "lossless");
    assert_eq!(settings["compute_mode_immutable"], true);
    assert_eq!(settings["profile_digest"], health["profile_digest"]);
    let (_, capabilities) = get_json(&client, &format!("{base}/v1/mtplx/app/capabilities")).await;
    assert_eq!(capabilities["features"]["s_mode_toggle"], false);
    assert_eq!(capabilities["features"]["compute_mode_immutable"], true);
}

/// An engine allocation failure answers Python's structured 507 after a
/// shed: a JSON 507 for a one-body request, a chunk-enveloped error frame
/// plus `[DONE]` for an open stream, and the same contract on completions.
/// Metal's live-buffer limit is a separate 507 that releases idle saved
/// state first.
#[tokio::test]
async fn allocation_and_resource_count_failures_answer_507() {
    const SESSION: &str = "shed-session";
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let backend = Arc::new(FakeBackend::banked(tokenizer, &pack));
    let mut success = Script::new(Vec::new(), FinishReason::Stop);
    success.session = Some(SessionOutcome {
        session_id: SESSION.to_owned(),
        session_source: "header.x-mtplx-session-id".to_owned(),
        hit: false,
        miss_reason: Some("new_session".to_owned()),
        cached_tokens: 0,
        new_prefill_tokens: 0,
        source: "none".to_owned(),
        restore_seconds: 0.0,
        precision: None,
    });
    backend.fallback(success);
    let state = AppState::with_banked_backend(
        &pack,
        Some("qwen4-shed".to_owned()),
        Arc::clone(&backend) as Arc<dyn mtplx_server::Backend>,
    )
    .expect("the server state builds");
    sandbox_fans(&state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();
    let chat = json!({
        "model": "x",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 8,
        "temperature": 0,
        "stream": false,
    });

    // Seed one saved conversation for the resource-count shed to release.
    let (status, _) = post_json(
        &client,
        &format!("{base}/v1/chat/completions"),
        &[("x-mtplx-session-id", SESSION)],
        Some(&chat),
    )
    .await;
    assert_eq!(status, 200);

    // A one-body allocation failure answers 507 with Python's message and
    // records the shed.
    backend.fallback(Script::failing("[metal::malloc] out of memory"));
    let (status, body) = post_json(
        &client,
        &format!("{base}/v1/chat/completions"),
        &[],
        Some(&chat),
    )
    .await;
    assert_eq!(status, 507);
    assert_eq!(body["error"]["code"], "insufficient_memory");
    assert_eq!(body["error"]["type"], "server_error");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.starts_with(
            "insufficient memory: the request exceeded available GPU memory \
             ([metal::malloc] out of memory)."
        ),
        "{message}"
    );
    assert!(
        message.ends_with("Reduce --context-window, close other apps, or try q8 KV quantization.")
    );
    let (_, snapshot) = get_json(&client, &format!("{base}/v1/mtplx/snapshot")).await;
    let events = snapshot["memory_guard_events"]
        .as_array()
        .expect("guard events");
    assert!(
        events
            .iter()
            .any(|event| event["action"] == "allocation_failure_shed"),
        "{events:?}"
    );

    // An open chat stream answers HTTP 200 with the error in a chunk
    // envelope and a final `[DONE]`.
    let request = json!({
        "method": "POST",
        "path": "/v1/chat/completions",
        "body": {
            "model": "x",
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 8,
            "temperature": 0,
            "stream": true,
        },
    });
    let answer = send(&client, &base, &request, None).await;
    assert_eq!(answer.status, 200);
    assert!(answer.content_type.starts_with("text/event-stream"));
    let frames = answer.frames.expect("SSE frames");
    let error = frames
        .iter()
        .find(|frame| frame["data"]["error"].is_object())
        .expect("an error frame");
    assert_eq!(error["data"]["object"], "chat.completion.chunk");
    assert_eq!(error["data"]["choices"][0]["delta"], json!({}));
    assert_eq!(error["data"]["choices"][0]["finish_reason"], "error");
    assert_eq!(error["data"]["error"]["code"], "insufficient_memory");
    assert_eq!(error["data"]["error"]["type"], "server_error");
    assert!(
        error["data"]["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .starts_with("insufficient memory:")
    );
    assert_eq!(frames.last().expect("a last frame")["data"], "[DONE]");

    // The completions stream keeps its own `text_completion` envelope.
    let request = json!({
        "method": "POST",
        "path": "/v1/completions",
        "body": {"model": "x", "prompt": "Hello.", "max_tokens": 4, "stream": true},
    });
    let answer = send(&client, &base, &request, None).await;
    assert_eq!(answer.status, 200);
    let frames = answer.frames.expect("SSE frames");
    let error = frames
        .iter()
        .find(|frame| frame["data"]["error"].is_object())
        .expect("an error frame");
    assert_eq!(error["data"]["object"], "text_completion");
    assert_eq!(error["data"]["choices"][0]["text"], "");
    assert_eq!(error["data"]["choices"][0]["finish_reason"], "error");
    assert_eq!(error["data"]["error"]["code"], "insufficient_memory");
    assert_eq!(frames.last().expect("a last frame")["data"], "[DONE]");

    // Live-buffer exhaustion releases the idle conversation and says so.
    backend.fallback(Script::failing(
        "[metal::malloc] Resource limit (499000) exceeded.",
    ));
    let (status, body) = post_json(
        &client,
        &format!("{base}/v1/chat/completions"),
        &[],
        Some(&chat),
    )
    .await;
    assert_eq!(status, 507);
    assert_eq!(body["error"]["code"], "insufficient_memory");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.starts_with(
            "the request reached the GPU's limit on live buffers \
             ([metal::malloc] Resource limit (499000) exceeded.). This limit counts buffer \
             objects, and it is not a shortage of memory. The engine released the saved state \
             of 1 idle conversation"
        ),
        "{message}"
    );
    let (_, snapshot) = get_json(&client, &format!("{base}/v1/mtplx/snapshot")).await;
    let events = snapshot["memory_guard_events"]
        .as_array()
        .expect("guard events");
    let shed = events
        .iter()
        .find(|event| event["action"] == "resource_count_shed")
        .expect("a resource-count shed event");
    assert_eq!(shed["released_entries"], 1);
    assert_eq!(shed["bank_entries_after"], 0);
    assert_eq!(shed["cache_cleared"], true);
}

/// A prompt that fills the served window gets Python's 400 with
/// `context_length_exceeded`; a prompt at the memory plan's fit on an
/// overcommitted window gets Python's 507 with `insufficient_memory`; a
/// prompt below the fit still runs.
#[tokio::test]
async fn prompt_context_refusals_match_pythons_400_and_507() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let plan = mtplx_engine::memory_plan::MemoryPlan {
        available: true,
        context_window_fit: 8,
        context_window_resolved: 16,
        context_overcommitted: true,
        context_machine_bound: false,
        ..mtplx_engine::memory_plan::MemoryPlan::default()
    };
    let backend = Arc::new(
        FakeBackend::new(tokenizer, &pack)
            .with_context_limit(16)
            .with_memory_plan(plan),
    );
    backend.fallback(Script::new(Vec::new(), FinishReason::Stop));
    let state = AppState::with_backend(
        &pack,
        Some("qwen4-context".to_owned()),
        Arc::clone(&backend) as Arc<dyn mtplx_server::Backend>,
    )
    .expect("the server state builds");
    sandbox_fans(&state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();
    let body = |tokens: usize, stream: bool| {
        json!({
            "model": "x",
            "prompt": vec![1_i64; tokens],
            "max_tokens": 1,
            "temperature": 0,
            "stream": stream,
        })
    };

    // At the served window: the 400 with both numbers and the advice.
    let (status, answer) = post_json(
        &client,
        &format!("{base}/v1/completions"),
        &[],
        Some(&body(16, false)),
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(answer["error"]["code"], "context_length_exceeded");
    assert_eq!(answer["error"]["type"], "invalid_request_error");
    let message = answer["error"]["message"].as_str().unwrap_or_default();
    assert_eq!(
        message,
        "This model's maximum context length is 16 tokens, but the prompt alone has 16 \
         tokens, leaving no room to generate. Reduce the prompt."
    );
    assert_eq!(answer["error"]["detail"]["message"], message);
    assert_eq!(answer["error"]["detail"]["code"], "context_length_exceeded");

    // At the plan's fit on an overcommitted window: the 507 before any stream.
    let (status, answer) = post_json(
        &client,
        &format!("{base}/v1/completions"),
        &[],
        Some(&body(8, true)),
    )
    .await;
    assert_eq!(status, 507);
    assert_eq!(answer["error"]["code"], "insufficient_memory");
    assert_eq!(answer["error"]["type"], "server_error");
    let message = answer["error"]["message"].as_str().unwrap_or_default();
    assert_eq!(
        message,
        "--context-window 16 exceeds this machine's memory-plan fit of 8 tokens, and this \
         prompt (8 tokens) does not fit in memory. Prompts below the fit still serve; reduce \
         the prompt, serve at or below --context-window 8, or use q8 KV quantization."
    );
    assert_eq!(answer["error"]["detail"]["message"], message);
    assert_eq!(answer["error"]["detail"]["code"], "insufficient_memory");

    // Below the fit: the request is admitted and runs.
    let (status, answer) = post_json(
        &client,
        &format!("{base}/v1/completions"),
        &[],
        Some(&body(7, false)),
    )
    .await;
    assert_eq!(status, 200, "{answer}");
}

/// The app-capabilities contract keeps Python's keys and values, with the
/// port's documented support differences: no paged KV quantization, no
/// S-Mode, no working batching presets, no experimental cohorts, no
/// startup ownership and no C6 runtime receipt. The Qwen XML bridge and the
/// lane scheduler are named honestly.
#[tokio::test]
async fn capabilities_keep_pythons_shape_with_truthful_support_flags() {
    let Some(pack) = pack() else {
        eprintln!("skipped: no Qwen4 pack (set MTPLX_PARITY_PACK)");
        return;
    };
    let tokenizer =
        Arc::new(mtplx_engine::load_tokenizer(&pack).expect("the pack's tokenizer loads"));
    let backend = Arc::new(FakeBackend::new(tokenizer, &pack));
    let state = AppState::with_backend(
        &pack,
        Some("qwen4-caps".to_owned()),
        Arc::clone(&backend) as Arc<dyn mtplx_server::Backend>,
    )
    .expect("the server state builds");
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a port");
    let base = format!("http://{}", listener.local_addr().expect("an address"));
    tokio::spawn(mtplx_server::serve(listener, state, std::future::pending()));
    let client = reqwest::Client::new();
    let (status, caps) = get_json(&client, &format!("{base}/v1/mtplx/app/capabilities")).await;
    assert_eq!(status, 200);
    let python = read(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/python/capabilities.json"),
    )["response"]["body"]
        .clone();

    assert_eq!(caps["ok"], python["ok"]);
    assert_eq!(caps["name"], python["name"]);
    assert_eq!(caps["api_version"], python["api_version"]);
    for key in python["endpoints"].as_object().expect("endpoints").keys() {
        assert_eq!(caps["endpoints"][key], python["endpoints"][key], "{key}");
    }
    assert_eq!(caps["mutable_settings"], python["mutable_settings"]);
    assert_eq!(
        caps["restart_required_settings"],
        python["restart_required_settings"]
    );
    assert_eq!(caps["snapshot_interval"], python["snapshot_interval"]);

    let port_differences = [
        "ssd_session_cache",
        "ssd_cache_archive",
        "paged_kv_quantization",
        "batching_policy",
        "mtp_cohorts_experimental",
        "startup_ownership",
        "s_mode_toggle",
        "runtime_receipt_c6",
    ];
    for (key, expected) in python["features"].as_object().expect("features") {
        let actual = caps["features"]
            .get(key.as_str())
            .unwrap_or_else(|| panic!("capabilities lacks feature {key}"));
        if !port_differences.contains(&key.as_str()) {
            assert_eq!(actual, expected, "feature {key}");
        }
    }
    assert_eq!(caps["features"]["ssd_session_cache"], false);
    assert_eq!(caps["features"]["ssd_cache_archive"], false);
    for key in [
        "paged_kv_quantization",
        "batching_policy",
        "mtp_cohorts_experimental",
        "startup_ownership",
        "s_mode_toggle",
        "runtime_receipt_c6",
    ] {
        assert_eq!(caps["features"][key], false, "feature {key}");
    }
    assert_eq!(caps["features"]["native_telemetry"], true);

    let bridge = python["openai_bridge"].as_object().expect("openai_bridge");
    for (key, expected) in bridge {
        let actual = caps["openai_bridge"]
            .get(key.as_str())
            .unwrap_or_else(|| panic!("capabilities lacks openai_bridge.{key}"));
        if key != "parse_order" {
            assert_eq!(actual, expected, "openai_bridge.{key}");
        }
    }
    assert_eq!(caps["openai_bridge"]["parse_order"], json!(["qwen_xml"]));

    let scheduler = python["scheduler"].as_object().expect("scheduler");
    for (key, expected) in scheduler {
        let actual = caps["scheduler"]
            .get(key.as_str())
            .unwrap_or_else(|| panic!("capabilities lacks scheduler.{key}"));
        if key != "modes" {
            assert_eq!(actual, expected, "scheduler.{key}");
        }
    }
    assert_eq!(
        caps["scheduler"]["modes"],
        json!(["serial", "cooperative", "ar_batch", "mtp_batch"])
    );
}
