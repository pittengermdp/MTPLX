//! `forge probe` for local Qwen4 sources: [`probe_source`], the directory
//! size and peak-memory helpers it reads, and the exit code `_cmd_probe`
//! returns.
//!
//! Hub sources are not ported: every branch Python serves from the Hugging
//! Face Hub fails closed with a message naming the gap.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::plan::{
    SOURCE_AUTOAWQ, SOURCE_BF16_NATIVE, SOURCE_COMPRESSED_TENSORS_AWQ,
    SOURCE_COMPRESSED_TENSORS_NVFP4, SOURCE_HF_SAFETENSORS, SOURCE_MLX_AFFINE,
    SOURCE_MLX_AFFINE_WITH_MTP, SOURCE_UNKNOWN,
};
use crate::pyjson;
use crate::recipes::py_str;
use crate::safetensors::Header;

/// `GGUF_UNSUPPORTED_MESSAGE`.
const GGUF_UNSUPPORTED_MESSAGE: &str =
    "GGUF sources are detected but Forge V1 builds MLX/safetensors artifacts only.";

/// The Qwen4 `model_type`s this port serves.
const QWEN4_MODEL_TYPES: [&str; 6] = [
    "qwen4_exp",
    "qwen4",
    "qwen4_moe",
    "qwen4_exp_text",
    "qwen4_text",
    "qwen4_moe_text",
];

/// `text_config`: the config's `text_config` when it is an object.
fn text_config(config: &Value) -> &Value {
    config
        .get("text_config")
        .filter(|value| value.is_object())
        .unwrap_or(config)
}

/// Python's truthiness of a JSON value, as the config checks read it.
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|float| float != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Truthiness of an optional config value.
fn py_truthy_value(value: Option<&Value>) -> bool {
    value.is_some_and(py_truthy)
}

/// `urlsplit(...).path` of a `file://` URL's remainder (no scheme).
fn url_path(rest: &str) -> String {
    let head = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (netloc, tail) = rest.split_at(head);
    let path = tail.split(['?', '#']).next().unwrap_or(tail);
    if netloc.is_empty() || tail.starts_with('/') {
        path.to_string()
    } else {
        String::new()
    }
}

/// Two hex digits as one byte.
fn hex_value(high: Option<&u8>, low: Option<&u8>) -> Option<u8> {
    let digit = |byte: &u8| match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    };
    let high = digit(high?)?;
    let low = digit(low?)?;
    Some(high << 4 | low)
}

/// Python's `unquote`: `%XX` escapes decoded as UTF-8 (invalid bytes replaced).
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && let Some(decoded) = hex_value(bytes.get(index + 1), bytes.get(index + 2))
        {
            out.push(decoded);
            index += 3;
            continue;
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `Path.expanduser` for `~` and `~/…` (the cases a checkpoint path uses).
fn expand_tilde(path: &str) -> String {
    if (path == "~" || path.starts_with("~/"))
        && let Ok(home) = std::env::var("HOME")
    {
        return format!("{}{}", home, &path[1..]);
    }
    path.to_string()
}

/// `_normalize_source`: a `file://` URL decoded and `~` expanded, or the
/// trimmed source as a Hub id candidate. Hub ids are not ported, so the second
/// element only marks "not a local path".
#[must_use]
pub fn normalize_source(source: &str) -> (Option<PathBuf>, Option<String>) {
    let raw = source.trim();
    if raw.is_empty() {
        return (None, None);
    }
    let decoded = if let Some(rest) = raw.strip_prefix("file://") {
        percent_decode(&url_path(rest))
    } else {
        raw.to_string()
    };
    let path = PathBuf::from(expand_tilde(&decoded));
    if path.exists() {
        return (Some(path), None);
    }
    (None, hub_ref(&decoded))
}

/// `_hf_repo_id_from_ref` without the catalog: the `owner/name` a Hub
/// reference names, `None` for anything that cannot be one (a local-looking
/// path, another URL scheme, three or more path parts). A bare name counts
/// as a Hub reference: Python resolves it through its model catalog, which
/// the Rust port does not carry.
fn hub_ref(text: &str) -> Option<String> {
    let text = text.trim();
    let first = text.split('/').next().unwrap_or_default();
    if text.is_empty()
        || text.starts_with(['/', '~'])
        || text.starts_with("./")
        || text.starts_with("../")
        || matches!(
            first,
            "models" | "outputs" | "RESEARCH:PLANS" | "REFERENCES:TOOLS"
        )
    {
        return None;
    }
    let scheme = text
        .split_once(':')
        .map(|(scheme, _)| scheme)
        .filter(|scheme| {
            scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        });
    if let Some(scheme) = scheme {
        let scheme = scheme.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return None;
        }
        let rest = text.split_once("://").map_or("", |(_, rest)| rest);
        let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
        let host = host.to_ascii_lowercase();
        if host != "huggingface.co" && host != "www.huggingface.co" {
            return None;
        }
        let path = path.split(['?', '#']).next().unwrap_or_default();
        let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
        let (Some(owner), Some(repo)) = (parts.first(), parts.get(1)) else {
            return None;
        };
        let repo = repo.strip_suffix(".git").unwrap_or(repo);
        return (!repo.is_empty()).then(|| format!("{owner}/{repo}"));
    }
    if text.contains('\\') {
        return None;
    }
    if !text.contains('/') {
        return Some(text.to_string());
    }
    let parts: Vec<&str> = text.split('/').filter(|part| !part.is_empty()).collect();
    (parts.len() == 2 && parts.iter().all(|part| *part != "." && *part != ".."))
        .then(|| parts.join("/"))
}

/// `directory_size_bytes`: every file under `path`, `stat` following symlinks,
/// unreadable entries skipped.
#[must_use]
pub fn directory_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if !path.exists() {
        return total;
    }
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let child = entry.path();
            let is_link = fs::symlink_metadata(&child).is_ok_and(|meta| meta.is_symlink());
            match fs::metadata(&child) {
                Ok(metadata) if metadata.is_file() => {
                    total = total.saturating_add(metadata.len());
                }
                // A symlink reads as its target: a link to a directory counts
                // the directory's own size, as Python's `stat()` does.
                Ok(metadata) if is_link => {
                    total = total.saturating_add(metadata.len());
                }
                Ok(_) if !is_link => stack.push(child),
                // A broken symlink: `stat` fails, Python skips it.
                _ => {}
            }
        }
    }
    total
}

/// `_estimated_peak_gib`: null for None/0, else `round(size * 1.35 / 2^30, 2)`.
#[must_use]
pub fn estimated_peak_gib(size: Option<u64>) -> Value {
    match size {
        Some(size) if size > 0 => Value::from(pyjson::round2(
            pyjson::float(size) * 1.35 / (1024.0 * 1024.0 * 1024.0),
        )),
        _ => Value::Null,
    }
}

/// Every file under `root` as a root-relative path (symlinks count as files,
/// as Python's `rglob` filter does).
fn source_files(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let is_link = fs::symlink_metadata(&path).is_ok_and(|meta| meta.is_symlink());
            let target = fs::metadata(&path).ok();
            if target.as_ref().is_some_and(std::fs::Metadata::is_dir) && !is_link {
                stack.push(path);
            } else if (is_link || target.as_ref().is_some_and(std::fs::Metadata::is_file))
                && let Ok(relative) = path.strip_prefix(root)
            {
                files.push(relative.to_string_lossy().into_owned());
            }
        }
    }
    files.sort();
    files
}

/// Whether a path (or a listed file name) is a GGUF file.
fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

/// `read_source_marker`: best-effort read of `.mtplx-source.json`.
fn read_source_marker(path: &Path) -> Option<Value> {
    let text = fs::read_to_string(path.join(".mtplx-source.json")).ok()?;
    let parsed: Value = serde_json::from_str(&text).ok()?;
    parsed.is_object().then_some(parsed)
}

/// The source's commit sha: the marker's `resolved_sha`, else the directory
/// name when its parent is named `snapshots`, else null.
fn source_sha(path: &Path) -> Option<String> {
    let resolved = read_source_marker(path)
        .as_ref()
        .and_then(|marker| marker.get("resolved_sha"))
        .filter(|value| !value.is_null())
        .map(|value| py_str(Some(value)))
        .filter(|sha| !sha.is_empty());
    if let Some(sha) = resolved {
        return Some(sha);
    }
    if path
        .parent()
        .and_then(|parent| parent.file_name())
        .is_some_and(|name| name == "snapshots")
    {
        return path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned());
    }
    None
}

/// Whether a config is a Qwen4 hyper-connection trunk: a Qwen4 `model_type`
/// on the config or its text config, or a text config with `hc_count`.
fn is_qwen4(config: &Value) -> bool {
    let model_type = |value: &Value| {
        value
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|name| QWEN4_MODEL_TYPES.contains(&name))
    };
    model_type(config)
        || model_type(text_config(config))
        || text_config(config).get("hc_count").is_some()
}

/// `_quantization`: the config's (or text config's) quantization object.
fn quantization(config: &Value) -> Value {
    let pick = |scope: &Value| -> Option<Value> {
        [scope.get("quantization_config"), scope.get("quantization")]
            .into_iter()
            .flatten()
            .find(|value| py_truthy(value))
            .cloned()
    };
    match pick(config).or_else(|| pick(text_config(config))) {
        Some(quant @ Value::Object(_)) => quant,
        _ => Value::Object(serde_json::Map::new()),
    }
}

/// `_quant_text`: the quantization object's identifying words, lower-cased.
fn quant_text(quant: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    for key in [
        "quant_method",
        "format",
        "bits",
        "group_size",
        "desc_act",
        "scheme",
    ] {
        if let Some(value) = quant.get(key) {
            parts.push(py_str(Some(value)));
        }
    }
    if let Some(map) = quant.as_object() {
        for value in map.values() {
            if let Value::String(text) = value {
                parts.push(text.clone());
            }
        }
    }
    parts.join(" ").to_lowercase()
}

/// The config's `architectures` as strings.
fn architectures(config: &Value) -> Vec<String> {
    config
        .get("architectures")
        .and_then(Value::as_array)
        .map(|items| items.iter().map(|item| py_str(Some(item))).collect())
        .unwrap_or_default()
}

/// `_declares_mtp`: the config's MTP declarations.
fn declares_mtp(config: &Value) -> bool {
    let text = text_config(config);
    [
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
        "num_mtp_modules",
    ]
    .iter()
    .any(|key| py_truthy_value(text.get(key)))
        || ["num_nextn_predict_layers", "num_mtp_modules"]
            .iter()
            .any(|key| py_truthy_value(config.get(key)))
        || architectures(config).iter().any(|name| {
            let name = name.to_lowercase();
            name.contains("mtp") || name.contains("nextn")
        })
}

/// `_is_autoawq_quantization`.
fn is_autoawq_quantization(quant: &Value, quant_text: &str) -> bool {
    let method = py_str(quant.get("quant_method")).to_lowercase();
    method == "awq" || quant_text.contains("autoawq")
}

/// One `config_groups` object's weights check.
fn config_groups_hold(groups: &Value, kind: &str) -> bool {
    groups.as_object().is_some_and(|groups| {
        groups
            .values()
            .filter(|group| group.is_object())
            .any(|group| {
                group.get("weights").is_some_and(|weights| {
                    weights.is_object() && py_str(weights.get("type")).to_lowercase() == kind
                })
            })
    })
}

/// `_is_compressed_tensors_nvfp4`.
fn is_compressed_tensors_nvfp4(quant: &Value, quant_text: &str) -> bool {
    if quant_text.contains("nvfp4") {
        return true;
    }
    if py_str(quant.get("quant_method")).to_lowercase() != "compressed-tensors" {
        return false;
    }
    quant
        .get("config_groups")
        .is_some_and(|groups| config_groups_hold(groups, "float"))
}

/// `_is_compressed_tensors_awq`.
fn is_compressed_tensors_awq(quant: &Value, quant_text: &str) -> bool {
    if !quant_text.contains("compressed") && !quant_text.contains("awq") {
        return false;
    }
    if quant_text.contains("awq") {
        return true;
    }
    let Some(groups) = quant.get("config_groups").filter(|value| value.is_object()) else {
        return quant_text.contains("compressed");
    };
    config_groups_hold(groups, "int")
}

/// `_source_format_from_config`, ported whole.
fn source_format_from_config(
    config: &Value,
    files: &[String],
    runtime_metadata: Option<&Value>,
) -> &'static str {
    let quant = quantization(config);
    let quant_text = quant_text(&quant);
    let mtp_file = config
        .get("mlx_lm_extra_tensors")
        .filter(|value| value.is_object())
        .and_then(|extra| extra.get("mtp_file"))
        .map(|value| py_str(Some(value)))
        .filter(|name| !name.is_empty())
        .unwrap_or_default();
    let has_mlx_quant = py_truthy_value(config.get("quantization"))
        || py_truthy_value(text_config(config).get("quantization"));
    if runtime_metadata.is_some() {
        return SOURCE_MLX_AFFINE_WITH_MTP;
    }
    if !mtp_file.is_empty()
        || files
            .iter()
            .any(|name| file_name(name) == "mtp.safetensors")
    {
        if py_truthy(&quant) || has_mlx_quant {
            return SOURCE_MLX_AFFINE_WITH_MTP;
        }
        return SOURCE_BF16_NATIVE;
    }
    if is_autoawq_quantization(&quant, &quant_text) {
        return SOURCE_AUTOAWQ;
    }
    if is_compressed_tensors_nvfp4(&quant, &quant_text) {
        return SOURCE_COMPRESSED_TENSORS_NVFP4;
    }
    if is_compressed_tensors_awq(&quant, &quant_text) {
        return SOURCE_COMPRESSED_TENSORS_AWQ;
    }
    if py_truthy(&quant) || has_mlx_quant {
        return SOURCE_MLX_AFFINE;
    }
    if declares_mtp(config) {
        return SOURCE_BF16_NATIVE;
    }
    let has_safetensors = files.iter().any(|name| {
        name.ends_with(".safetensors") || file_name(name) == "model.safetensors.index.json"
    });
    if has_safetensors {
        SOURCE_HF_SAFETENSORS
    } else {
        SOURCE_UNKNOWN
    }
}

/// `Path(name).name`, `None` without a file name.
fn file_name(name: &str) -> &str {
    Path::new(name)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(name)
}

/// `_unsupported_mtp_source_message`: Python's set of formats needing a
/// dedicated converter is empty, so this never fires; the check is ported as
/// written.
fn unsupported_mtp_source_message(source_format: &str) -> Option<&'static str> {
    const UNSUPPORTED_MTP_SOURCE_FORMATS: [&str; 0] = [];
    if !UNSUPPORTED_MTP_SOURCE_FORMATS.contains(&source_format) {
        return None;
    }
    if source_format == SOURCE_COMPRESSED_TENSORS_NVFP4 {
        return Some(
            "Source has real MTP weights, but its compressed-tensors NVFP4 format needs a \
             dedicated float4 converter; Forge will not treat it as AWQ.",
        );
    }
    None
}

/// `_no_mtp_probe_message`: the default refusal, and the config-only variant.
fn no_mtp_probe_message(config_only: bool) -> &'static str {
    if config_only {
        "Source is config-only — no model weights (*.safetensors) are present, so there is \
         nothing to forge. Download or point Forge at the full checkpoint."
    } else {
        "Source has no MTP head, and Forge currently builds speculative MTP artifacts only; it \
         cannot create missing trained MTP weights. AR-only Forge conversion/quantization is not \
         supported yet. For runtime-compatible checkpoints, use `mtplx serve --generation-mode \
         ar` (or `--no-mtp`)."
    }
}

/// Whether the source carries MTP weights: an `mtp.` tensor name in
/// `model.safetensors.index.json`'s `weight_map`, else in
/// `model.safetensors`'s header.
fn has_mtp_weights(path: &Path) -> bool {
    let index = path.join("model.safetensors.index.json");
    if index.exists() {
        return fs::read_to_string(&index)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|parsed| parsed.get("weight_map").cloned())
            .and_then(|map| map.as_object().cloned())
            .is_some_and(|map| map.keys().any(|key| key.starts_with("mtp.")));
    }
    let single = path.join("model.safetensors");
    if single.exists() {
        return Header::read(&single).is_ok_and(|header| {
            header
                .entries
                .iter()
                .any(|entry| entry.key.starts_with("mtp."))
        });
    }
    false
}

/// An optional size as a JSON number or null.
fn json_size(size: Option<u64>) -> Value {
    size.map_or(Value::Null, |size| json!(size))
}

/// An optional sha as a JSON string or null.
fn json_sha(sha: Option<String>) -> Value {
    sha.map_or(Value::Null, |sha| json!(sha))
}

/// A payload with Python's keys, in order.
fn payload(pairs: Vec<(&'static str, Value)>) -> Value {
    Value::Object(
        pairs
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect(),
    )
}

/// The Qwen4 compatibility fields the port states outright.
/// The registry's Qwen4 verdict for a source without an MTPLX runtime file:
/// `native-ar-only-mtp-unsupported` when trunk weights are present, else
/// `needs-contract` (nothing to construct).
fn qwen4_compatibility(has_weights: bool) -> &'static str {
    if has_weights {
        "native-ar-only-mtp-unsupported"
    } else {
        "needs-contract"
    }
}

fn compatibility_fields(runtime: &str) -> Vec<(&'static str, Value)> {
    vec![
        ("architecture_id", json!("qwen4-next")),
        ("recommended_backend", json!("qwen4_exp")),
        ("runtime_compatibility", json!(runtime)),
        ("support_level", json!("experimental-native-contract-gated")),
        ("architecture_recognized", json!(true)),
        ("backend_status", json!(runtime)),
    ]
}

/// What the registry reports for a folder it recognizes nothing in.
fn unrecognized_fields() -> Vec<(&'static str, Value)> {
    vec![
        ("architecture_id", Value::Null),
        ("recommended_backend", Value::Null),
        ("runtime_compatibility", json!("unsupported")),
        ("support_level", json!("unsupported")),
        ("architecture_recognized", json!(false)),
        ("backend_status", json!("unsupported")),
    ]
}

/// `message_by_format` of the forgeable payload.
fn forgeable_message(source_format: &str) -> &'static str {
    match source_format {
        SOURCE_BF16_NATIVE => {
            "BF16/native MTP source detected; Forge will convert the body and preserve MTP."
        }
        SOURCE_MLX_AFFINE => {
            "MLX affine source detected; Forge will package and verify MTP metadata."
        }
        SOURCE_MLX_AFFINE_WITH_MTP => {
            "MLX affine source with MTP sidecar detected; Forge can verify and brand it."
        }
        SOURCE_AUTOAWQ => {
            "AutoAWQ MTP source detected; Forge will convert packed INT4 weights to MLX affine."
        }
        SOURCE_COMPRESSED_TENSORS_AWQ => {
            "Compressed-tensors/AWQ source detected; Forge will attempt MLX conversion."
        }
        SOURCE_COMPRESSED_TENSORS_NVFP4 => {
            "Compressed-tensors NVFP4 MTP source detected; Forge will convert FP4 weights to MLX \
             affine and verify."
        }
        SOURCE_HF_SAFETENSORS => {
            "Hugging Face safetensors MTP source detected; Forge will attempt MLX conversion."
        }
        _ => {
            "MTP source detected but format is unfamiliar; Forge will attempt the conservative \
             path."
        }
    }
}

/// The refusal shape every non-ported branch returns, with Python's
/// `probe_failed` keys.
fn refused(
    source: &str,
    verdict: &str,
    message: &str,
    diagnostic: &str,
    size: Option<u64>,
) -> Value {
    payload(vec![
        ("verdict", json!(verdict)),
        ("forgeable", json!(false)),
        ("supported", json!(false)),
        ("source", json!(source)),
        ("hf_repo", json!(source)),
        ("source_format", json!(SOURCE_UNKNOWN)),
        ("has_mtp_weights", json!(false)),
        ("estimated_size_bytes", json_size(size)),
        ("estimated_peak_gib", estimated_peak_gib(size)),
        ("message", json!(message)),
        ("diagnostic", json!(diagnostic)),
    ])
}

/// The GGUF payload, shared by file and directory sources.
fn gguf_payload(source: &str, size: Option<u64>, sha: Option<String>) -> Value {
    let mut plan = refused(
        source,
        "unsupported_source",
        GGUF_UNSUPPORTED_MESSAGE,
        "gguf_unsupported_v1",
        size,
    );
    plan["source_sha"] = json_sha(sha);
    plan
}

/// `probe_source` for local sources: the payload Python's probe returns, with
/// every non-ported branch failing closed.
#[must_use]
pub fn probe_source(source: &str) -> Value {
    let (local, repo_id) = normalize_source(source);
    // `normalize_source` never returns both: a local path or a Hub id.
    let Some(path) = local else {
        return if repo_id.is_some() {
            refused(
                source,
                "probe_failed",
                "Hugging Face sources are not supported by mtplx-rs forge yet; download the \
                 checkpoint and pass its local path.",
                "rust_port_gap:hub_source",
                None,
            )
        } else {
            refused(
                source,
                "probe_failed",
                "Source must be a local path, Hugging Face repo id, or Hugging Face URL.",
                "unrecognized_source_ref",
                None,
            )
        };
    };
    if path.is_dir() {
        probe_directory(source, &path)
    } else {
        probe_file(source, &path)
    }
}

/// The file branch: a `.gguf` file reports what Python reports; any other
/// checkpoint file is refused (this port reads directories only).
fn probe_file(source: &str, path: &Path) -> Value {
    let size = fs::metadata(path).map_or(0, |metadata| metadata.len());
    if is_gguf(path) {
        return gguf_payload(source, Some(size), None);
    }
    refused(
        source,
        "unsupported_source",
        "mtplx-rs forge reads local checkpoint directories only.",
        "rust_port_gap:file_source",
        Some(size),
    )
}

/// The directory branch: files, size and sha first (as Python computes them
/// before any metadata read), then the ported Qwen4 checks.
fn probe_directory(source: &str, path: &Path) -> Value {
    let files = source_files(path);
    let size = directory_size_bytes(path);
    let sha = source_sha(path);
    if files.iter().any(|name| is_gguf(Path::new(name))) {
        return gguf_payload(source, Some(size), sha);
    }
    if path.join("mtplx_runtime.json").exists() {
        return already_mtplx_refusal(source, Some(size), sha);
    }
    let config_path = path.join("config.json");
    let config = if config_path.exists() {
        match fs::read_to_string(&config_path)
            .map_err(|error| error.to_string())
            .and_then(|text| {
                serde_json::from_str::<Value>(&text).map_err(|error| error.to_string())
            }) {
            Ok(config) => config,
            Err(error) => return metadata_unreadable(source, &error, Some(size), sha),
        }
    } else {
        Value::Object(Map::default())
    };
    if !config_path.exists() && !files.iter().any(|name| name.ends_with(".safetensors")) {
        return weightless_payload(source, &files, size, sha);
    }
    if !is_qwen4(&config) {
        return architecture_refusal(source, &config, &files, Some(size), sha);
    }
    qwen4_probe(source, path, &config, &files, size, sha)
}

/// The `rust_port_gap:already_mtplx` refusal: an `mtplx_runtime.json` marks an
/// already-branded artifact, which this port does not touch.
fn already_mtplx_refusal(source: &str, size: Option<u64>, sha: Option<String>) -> Value {
    payload(vec![
        ("verdict", json!("unsupported_source")),
        ("forgeable", json!(false)),
        ("supported", json!(false)),
        ("already_mtplx", json!(true)),
        ("source", json!(source)),
        ("hf_repo", json!(source)),
        ("source_format", json!(SOURCE_MLX_AFFINE_WITH_MTP)),
        ("has_mtp_weights", json!(true)),
        ("estimated_size_bytes", json_size(size)),
        ("estimated_peak_gib", estimated_peak_gib(size)),
        (
            "message",
            json!(
                "mtplx-rs forge ports Qwen4 bf16 sources only; use the Python forge for this \
                    checkpoint."
            ),
        ),
        ("diagnostic", json!("rust_port_gap:already_mtplx")),
        ("source_sha", json_sha(sha)),
    ])
}

/// The `rust_port_gap:architecture` refusal: a non-Qwen4 config.
/// A folder with neither `config.json` nor weights: Python's config-only
/// `no_mtp_heads` payload, with nothing recognized.
fn weightless_payload(source: &str, files: &[String], size: u64, sha: Option<String>) -> Value {
    let mut pairs = vec![
        ("verdict", json!("no_mtp_heads")),
        ("forgeable", json!(false)),
        ("supported", json!(false)),
        ("source", json!(source)),
        ("hf_repo", json!(source)),
        (
            "source_format",
            json!(source_format_from_config(
                &Value::Object(Map::default()),
                files,
                None
            )),
        ),
        ("has_mtp_weights", json!(false)),
        ("estimated_size_bytes", json!(size)),
        ("estimated_peak_gib", estimated_peak_gib(Some(size))),
        ("message", json!(no_mtp_probe_message(true))),
        ("diagnostic", json!("unsupported")),
        ("source_sha", json_sha(sha)),
    ];
    pairs.extend(unrecognized_fields());
    payload(pairs)
}

/// Whether the MTP head lives in a sidecar file: an MLX pack, which the Rust
/// port does not verify or restamp.
fn has_mtp_sidecar(config: &Value, files: &[String]) -> bool {
    let declared = config
        .get("mlx_lm_extra_tensors")
        .and_then(|extra| extra.get("mtp_file"))
        .is_some_and(py_truthy);
    declared
        || files
            .iter()
            .any(|name| file_name(name) == "mtp.safetensors")
}

/// A Qwen4 MLX pack with its MTP head in a sidecar: refused as a gap.
fn sidecar_refusal(
    source: &str,
    source_format: &str,
    size: Option<u64>,
    sha: Option<String>,
) -> Value {
    payload(vec![
        ("verdict", json!("unsupported_source")),
        ("forgeable", json!(false)),
        ("supported", json!(false)),
        ("already_mtplx", json!(false)),
        ("source", json!(source)),
        ("hf_repo", json!(source)),
        ("source_format", json!(source_format)),
        ("has_mtp_weights", json!(true)),
        ("estimated_size_bytes", json_size(size)),
        ("estimated_peak_gib", estimated_peak_gib(size)),
        (
            "message",
            json!(
                "mtplx-rs forge ports Qwen4 bf16 sources only; use the Python forge for this \
                    checkpoint."
            ),
        ),
        ("diagnostic", json!("rust_port_gap:mtp_sidecar")),
        ("source_sha", json_sha(sha)),
    ])
}

fn architecture_refusal(
    source: &str,
    config: &Value,
    files: &[String],
    size: Option<u64>,
    sha: Option<String>,
) -> Value {
    payload(vec![
        ("verdict", json!("unsupported_source")),
        ("forgeable", json!(false)),
        ("supported", json!(false)),
        ("already_mtplx", json!(false)),
        ("source", json!(source)),
        ("hf_repo", json!(source)),
        (
            "source_format",
            json!(source_format_from_config(config, files, None)),
        ),
        ("has_mtp_weights", json!(false)),
        ("estimated_size_bytes", json_size(size)),
        ("estimated_peak_gib", estimated_peak_gib(size)),
        (
            "message",
            json!(
                "mtplx-rs forge ports Qwen4 bf16 sources only; use the Python forge for this \
                    checkpoint."
            ),
        ),
        ("diagnostic", json!("rust_port_gap:architecture")),
        ("source_sha", json_sha(sha)),
    ])
}

/// Python's "Source metadata is not readable." payload.
fn metadata_unreadable(
    source: &str,
    diagnostic: &str,
    size: Option<u64>,
    sha: Option<String>,
) -> Value {
    let mut plan = refused(
        source,
        "probe_failed",
        "Source metadata is not readable.",
        diagnostic,
        size,
    );
    plan["source_sha"] = json_sha(sha);
    plan
}

/// The Qwen4 branch: the source format, the MTP evidence, and either the
/// `no_mtp_heads` or the `forgeable` payload.
fn qwen4_probe(
    source: &str,
    path: &Path,
    config: &Value,
    files: &[String],
    size: u64,
    sha: Option<String>,
) -> Value {
    let source_format = source_format_from_config(config, files, None);
    if has_mtp_sidecar(config, files) {
        return sidecar_refusal(source, source_format, Some(size), sha);
    }
    let has_mtp = has_mtp_weights(path);
    let config_only = !files.iter().any(|name| name.ends_with(".safetensors"));
    let runtime = qwen4_compatibility(!config_only);
    if !has_mtp {
        let mut pairs = vec![
            ("verdict", json!("no_mtp_heads")),
            ("forgeable", json!(false)),
            ("supported", json!(false)),
            ("source", json!(source)),
            ("hf_repo", json!(source)),
            ("source_format", json!(source_format)),
            ("has_mtp_weights", json!(false)),
            ("estimated_size_bytes", json!(size)),
            ("estimated_peak_gib", estimated_peak_gib(Some(size))),
            ("message", json!(no_mtp_probe_message(config_only))),
            ("diagnostic", json!(runtime)),
            ("source_sha", json_sha(sha)),
        ];
        pairs.extend(compatibility_fields(runtime));
        return payload(pairs);
    }
    if let Some(message) = unsupported_mtp_source_message(source_format) {
        let mut pairs = vec![
            ("verdict", json!("unsupported_source")),
            ("forgeable", json!(false)),
            ("supported", json!(false)),
            ("already_mtplx", json!(false)),
            ("source", json!(source)),
            ("hf_repo", json!(source)),
            ("source_format", json!(source_format)),
            ("has_mtp_weights", json!(true)),
            ("estimated_size_bytes", json!(size)),
            ("estimated_peak_gib", estimated_peak_gib(Some(size))),
            ("message", json!(message)),
            (
                "diagnostic",
                json!(format!("unsupported_quantization:{}", source_format)),
            ),
            ("source_sha", json_sha(sha)),
        ];
        pairs.extend(compatibility_fields(runtime));
        return payload(pairs);
    }
    let mut pairs = vec![
        ("verdict", json!("forgeable")),
        ("forgeable", json!(true)),
        ("supported", json!(true)),
        ("already_mtplx", json!(false)),
        ("source", json!(source)),
        ("hf_repo", json!(source)),
        ("source_format", json!(source_format)),
        ("has_mtp_weights", json!(true)),
        ("estimated_size_bytes", json!(size)),
        ("estimated_peak_gib", estimated_peak_gib(Some(size))),
        ("message", json!(forgeable_message(source_format))),
        ("diagnostic", Value::Null),
        ("source_sha", json_sha(sha)),
    ];
    pairs.extend(compatibility_fields(runtime));
    payload(pairs)
}

/// `_cmd_probe`'s exit code: 1 when the probe failed, else 0.
#[must_use]
pub fn probe_exit_code(payload: &Value) -> i32 {
    i32::from(payload.get("verdict").and_then(Value::as_str) == Some("probe_failed"))
}

#[cfg(test)]
mod tests {
    use super::hub_ref;

    #[test]
    fn hub_refs_parse_as_python_reads_them() {
        assert_eq!(
            hub_ref("Qwen/Qwen4-35B-A3B").as_deref(),
            Some("Qwen/Qwen4-35B-A3B")
        );
        assert_eq!(
            hub_ref("https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main").as_deref(),
            Some("Qwen/Qwen4-35B-A3B")
        );
        assert_eq!(
            hub_ref("https://www.huggingface.co/org/repo.git").as_deref(),
            Some("org/repo")
        );
        assert_eq!(hub_ref("bare-name").as_deref(), Some("bare-name"));
        for not_hub in [
            "",
            "/abs/missing",
            "./rel",
            "../up",
            "~/models/x",
            "models/x",
            "https://example.com/org/repo",
            "https://huggingface.co/org",
            "s3://bucket/key",
            "a/b/c",
            "org/..",
            "a\\b",
        ] {
            assert_eq!(hub_ref(not_hub), None, "{not_hub}");
        }
    }
}
