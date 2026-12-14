//! What a finished pull reports: Python's `pull_model` result payload and
//! the `validation` block inside it (`hf_loader.validate_mtplx_model_files`).

use std::path::Path;

use serde_json::{Value, json};

/// `hf_loader.REQUIRED_MTPLX_MODEL_FILES`.
const REQUIRED_FILES: [&str; 4] = [
    "config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "mtplx_runtime.json",
];
/// `hf_loader.MTP_SIDECAR_FALLBACKS`.
const MTP_SIDECAR_FALLBACKS: [&str; 3] = [
    "mtp.safetensors",
    "mtp/weights.safetensors",
    "model-mtp.safetensors",
];

/// A regular file with at least one byte (`_is_nonzero_file`).
pub fn is_nonzero_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

/// The JSON object in `path`, when it parses to one.
pub fn read_json_object(path: &Path) -> Option<serde_json::Map<String, Value>> {
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str::<Value>(&text).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// The bytes of every regular file under `path` (`directory_size_bytes`).
pub fn directory_size(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| match entry.file_type() {
            Ok(kind) if kind.is_dir() => directory_size(&entry.path()),
            Ok(_) => entry.metadata().map_or(0, |metadata| metadata.len()),
            Err(_) => 0,
        })
        .fold(0, u64::saturating_add)
}

/// The leftovers of earlier transfers under `path` as (bytes, files): the
/// `.part` files Rust's pull resumes from (`stale_transient_bytes`).
pub fn stale_transients(path: &Path) -> (u64, u64) {
    let Ok(entries) = std::fs::read_dir(path) else {
        return (0, 0);
    };
    let mut total = (0u64, 0u64);
    for entry in entries.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let (bytes, files) = if kind.is_dir() {
            stale_transients(&entry.path())
        } else if entry.file_name().to_string_lossy().ends_with(".part") {
            (entry.metadata().map_or(0, |metadata| metadata.len()), 1)
        } else {
            (0, 0)
        };
        total = (total.0.saturating_add(bytes), total.1.saturating_add(files));
    }
    total
}

/// `_configured_mtp_file`: the sidecar `config.json` or the contract names.
fn configured_mtp_file(
    contract: Option<&serde_json::Map<String, Value>>,
    config: Option<&serde_json::Map<String, Value>>,
) -> Option<String> {
    for source in [config, contract].into_iter().flatten() {
        let named = source
            .get("mlx_lm_extra_tensors")
            .and_then(Value::as_object)
            .and_then(|extra| extra.get("mtp_file"))
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty());
        if let Some(name) = named {
            return Some(name.to_owned());
        }
    }
    let contract = contract?;
    ["mtp_file", "mtp_sidecar_file"].iter().find_map(|key| {
        contract
            .get(*key)
            .and_then(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .map(str::to_owned)
    })
}

/// `declared_ngram_sidecar_paths`: the declared table's path and whether
/// one is required.
fn declared_ngram(path: &Path) -> (Option<String>, bool) {
    let mut declared: Option<String> = None;
    let mut required = false;
    for name in ["config.json", "mtplx_runtime.json"] {
        let Some(data) = read_json_object(&path.join(name)) else {
            continue;
        };
        let file = data
            .get("mlx_lm_extra_tensors")
            .and_then(Value::as_object)
            .and_then(|extra| extra.get("ngram_file"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|file| !file.is_empty());
        if declared.is_none() {
            declared = file.map(str::to_owned);
        }
        let in_text = data
            .get("text_config")
            .and_then(Value::as_object)
            .and_then(|text| text.get("ngram_sidecar"))
            == Some(&Value::Bool(true));
        if in_text || data.get("ngram_sidecar") == Some(&Value::Bool(true)) {
            required = true;
        }
    }
    (declared, required)
}

/// The n-gram table files a declared sidecar lacks. Split tables
/// (`ngram-table-shard-*`, `ngram-table-layer-*`) count as present when
/// each listed file is non-empty; Python also checks the shard sets for
/// completeness, which this does not.
fn missing_ngram(path: &Path) -> Vec<String> {
    let (declared, required) = declared_ngram(path);
    if declared.is_none() && !required {
        return Vec::new();
    }
    let primary = declared.unwrap_or_else(|| "ngram-table.safetensors".to_owned());
    let Ok(entries) = std::fs::read_dir(path) else {
        return vec![primary];
    };
    let mut split: Vec<String> = entries
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| {
            (name.starts_with("ngram-table-shard-") || name.starts_with("ngram-table-layer-"))
                && name.ends_with(".safetensors")
        })
        .collect();
    split.sort();
    if split.is_empty() {
        return if is_nonzero_file(&path.join(&primary)) {
            Vec::new()
        } else {
            vec![primary]
        };
    }
    split
        .into_iter()
        .filter(|name| !is_nonzero_file(&path.join(name)))
        .collect()
}

/// `validate_mtplx_model_files`: the required files, the runtime contract
/// and the MTP sidecar.
pub fn validation(path: &Path) -> Value {
    let mut missing: Vec<String> = Vec::new();
    for name in REQUIRED_FILES {
        let present = if name == "tokenizer.json" {
            is_nonzero_file(&path.join("tokenizer.json"))
                || is_nonzero_file(&path.join("tokenizer-compat").join("tokenizer.json"))
        } else {
            is_nonzero_file(&path.join(name))
        };
        if !present {
            missing.push(name.to_owned());
        }
    }
    let contract_path = path.join("mtplx_runtime.json");
    let mut contract = None;
    let mut contract_error: Option<String> = None;
    if contract_path.exists() {
        match std::fs::read_to_string(&contract_path)
            .map_err(|error| error.to_string())
            .and_then(|text| serde_json::from_str::<Value>(&text).map_err(|e| e.to_string()))
        {
            Ok(Value::Object(map)) => contract = Some(map),
            Ok(_) => {}
            Err(message) => contract_error = Some(message),
        }
    }
    let config = read_json_object(&path.join("config.json"));
    let mut candidates: Vec<String> = Vec::new();
    for name in configured_mtp_file(contract.as_ref(), config.as_ref())
        .into_iter()
        .chain(MTP_SIDECAR_FALLBACKS.iter().map(|name| (*name).to_owned()))
    {
        if !candidates.contains(&name) {
            candidates.push(name);
        }
    }
    if !candidates
        .iter()
        .any(|name| is_nonzero_file(&path.join(name)))
    {
        missing.push("mtp sidecar".to_owned());
    }
    for name in missing_ngram(path) {
        if !missing.contains(&name) {
            missing.push(name);
        }
    }
    let mut required: Vec<String> = REQUIRED_FILES
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    required.push(candidates[0].clone());
    let (declared, ngram_required) = declared_ngram(path);
    if declared.is_some() || ngram_required {
        let primary = declared.unwrap_or_else(|| "ngram-table.safetensors".to_owned());
        if !required.contains(&primary) {
            required.push(primary);
        }
    }
    json!({
        "ok": missing.is_empty() && contract_error.is_none(),
        "required_files": required,
        "mtp_sidecar_candidates": candidates,
        "missing_files": missing,
        "contract_present": contract_path.exists(),
        "contract_arch_id": contract.as_ref().and_then(|map| map.get("arch_id")).cloned(),
        "contract_error": contract_error,
    })
}

/// What a pull's result payload needs beyond the folder itself.
pub struct PullFacts<'a> {
    /// The repository pulled.
    pub repo_id: &'a str,
    /// The pack's folder.
    pub dest: &'a Path,
    /// The model root.
    pub root: &'a Path,
    /// The revision asked for.
    pub revision: &'a str,
    /// The commit the pull resolved the revision to, when the Hub said.
    pub resolved_sha: Option<&'a str>,
    /// Whether every file was already present.
    pub reused: bool,
    /// The bytes present before the pull.
    pub started_bytes: u64,
    /// The repository's total bytes.
    pub model_bytes: u64,
}

/// Python's `pull_model` result, key for key.
pub fn pull_result(facts: &PullFacts<'_>) -> Value {
    let (stale_bytes, stale_files) = stale_transients(facts.dest);
    json!({
        "repo_id": facts.repo_id,
        "path": facts.dest.display().to_string(),
        "cache_dir": facts.root.display().to_string(),
        "revision": facts.revision,
        "resolved_sha": facts.resolved_sha,
        "reused_existing": facts.reused,
        "resumed_existing": !facts.reused && facts.started_bytes > 0,
        "started_size_bytes": facts.started_bytes,
        "size_bytes": facts.model_bytes,
        "disk_bytes": directory_size(facts.dest),
        "stale_bytes": stale_bytes,
        "stale_files": stale_files,
        "has_runtime_contract": facts.dest.join("mtplx_runtime.json").exists(),
        "has_config": facts.dest.join("config.json").exists(),
        "validation": validation(facts.dest),
    })
}
