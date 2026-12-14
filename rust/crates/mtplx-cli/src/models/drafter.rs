//! The optional block drafter a pull fetches after the pack, as Python's
//! `_maybe_auto_fetch_optional_drafter` does: best effort, never a failure,
//! skipped by `--no-drafter`.

use std::path::{Path, PathBuf};

use mtplx_models::pull::{Progress, PullOptions, pull_to};
use serde_json::{Value, json};

use super::events::{Events, Transfer};
use super::report::{is_nonzero_file, read_json_object};

const GIB: u64 = 1 << 30;

/// One registered drafter (`model_updates._OPTIONAL_DRAFTER_REGISTRY`).
struct Spec {
    family: &'static str,
    repo_id: &'static str,
    target_subdir: &'static str,
    revision: &'static str,
    default_in_lossless: bool,
}

const REGISTRY: [Spec; 3] = [
    Spec {
        family: "inkling2_loop",
        repo_id: "incoai/Inkling-2-Mini-DFlash2",
        target_subdir: "drafter",
        revision: "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
        default_in_lossless: true,
    },
    Spec {
        family: "qwen4_moe",
        repo_id: "RadixArk/Qwen4-35B-A3B-Dflash2",
        target_subdir: "block_drafter",
        revision: "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
        default_in_lossless: true,
    },
    Spec {
        family: "qwen3_8",
        repo_id: "incoai/Qwen3.8-27B-DFlash2",
        target_subdir: "block_drafter",
        revision: "015e795645c74b1a0eeef3b570031fb62e769bc5",
        default_in_lossless: false,
    },
];

/// What `optional_drafter_status` decides about a pack.
struct Status {
    family: Option<&'static str>,
    repo_id: String,
    target_subdir: String,
    revision: Option<String>,
    installed: bool,
    default_in_lossless: bool,
}

fn normalize(value: &str) -> String {
    value.trim().to_lowercase().replace('-', "_")
}

/// `_detect_optional_drafter_family`, from the pack's config, runtime
/// contract, names and source marker.
fn detect_family(pack: &Path, repo_id: Option<&str>) -> Option<&'static str> {
    let mut candidates: Vec<String> = Vec::new();
    let mut layers: Option<i64> = None;
    if let Some(config) = read_json_object(&pack.join("config.json")) {
        candidates.push(normalize(
            config
                .get("model_type")
                .and_then(Value::as_str)
                .unwrap_or(""),
        ));
        let text = config.get("text_config").and_then(Value::as_object);
        if let Some(text) = text {
            candidates.push(normalize(
                text.get("model_type").and_then(Value::as_str).unwrap_or(""),
            ));
        }
        layers = text
            .and_then(|text| text.get("num_hidden_layers"))
            .or_else(|| config.get("num_hidden_layers"))
            .and_then(Value::as_i64);
    }
    if let Some(runtime) = read_json_object(&pack.join("mtplx_runtime.json")) {
        for key in ["model_family", "arch_id", "backend_id", "model_type"] {
            candidates.push(normalize(
                runtime.get(key).and_then(Value::as_str).unwrap_or(""),
            ));
        }
    }
    for candidate in &candidates {
        match candidate.as_str() {
            "inkling2_loop" | "inkling2" | "inkling2_loop_text" => return Some("inkling2_loop"),
            "qwen4_moe" | "qwen4_moe_text" | "qwen4_35b_a3b" => return Some("qwen4_moe"),
            _ => {}
        }
    }
    let hints = name_hints(pack, repo_id);
    for hint in &hints {
        if hint.contains("inkling-2-mini") || hint.contains("inkling2") {
            return Some("inkling2_loop");
        }
        if hint.contains("qwen4-35b-a3b") || hint.contains("qwen4_35b_a3b") {
            return Some("qwen4_moe");
        }
    }
    let excluded_markers = [
        "bonsai", "qwen3.6", "qwen3_6", "qwen36", "qwen3.5", "qwen3_5", "qwen35",
    ];
    let excluded = candidates
        .iter()
        .any(|cand| cand.contains("prism_hadamard") || cand.contains("bonsai"))
        || hints
            .iter()
            .any(|hint| excluded_markers.iter().any(|marker| hint.contains(marker)));
    if excluded {
        return None;
    }
    let sized = layers.is_none() || layers == Some(64);
    for candidate in &candidates {
        if (candidate == "qwen3_8_27b" && sized) || (candidate == "qwen3_8" && layers == Some(64)) {
            return Some("qwen3_8");
        }
    }
    let markers = [
        "qwen3.8-27b",
        "qwen3_8_27b",
        "qwen3.8_27b",
        "qwen38-27b",
        "qwen-3.8-27b",
    ];
    (sized
        && hints
            .iter()
            .any(|hint| markers.iter().any(|m| hint.contains(m))))
    .then_some("qwen3_8")
}

/// The lower-cased names that can identify the pack's family.
fn name_hints(pack: &Path, repo_id: Option<&str>) -> Vec<String> {
    let mut hints: Vec<String> = Vec::new();
    hints.extend(repo_id.map(str::to_owned));
    hints.extend(
        pack.file_name()
            .map(|name| name.to_string_lossy().into_owned()),
    );
    if let Some(parent) = pack.parent()
        && parent.file_name().is_some_and(|name| name == "snapshots")
    {
        hints.extend(
            parent
                .parent()
                .and_then(Path::file_name)
                .map(|name| name.to_string_lossy().into_owned()),
        );
    }
    let marker = read_json_object(&pack.join(mtplx_models::local::SOURCE_MARKER_FILE));
    hints.extend(marker.and_then(|marker| {
        marker
            .get("repo_id")
            .and_then(Value::as_str)
            .map(str::to_owned)
    }));
    hints.into_iter().map(|hint| hint.to_lowercase()).collect()
}

/// `_dir_has_nonzero_safetensors`.
fn has_weights(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        let Some(map) = read_json_object(&index) else {
            return false;
        };
        let Some(weights) = map.get("weight_map").and_then(Value::as_object) else {
            return false;
        };
        let shards: Vec<&str> = weights
            .values()
            .filter_map(Value::as_str)
            .filter(|name| !name.trim().is_empty())
            .collect();
        return !shards.is_empty() && shards.iter().all(|name| is_nonzero_file(&dir.join(name)));
    }
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .ends_with(".safetensors")
                && is_nonzero_file(&entry.path())
        })
    })
}

/// `optional_drafter_status`: the registered drafter for the pack, with the
/// overrides its config or runtime contract may carry. The Hugging Face
/// cache is not consulted.
fn status(pack: &Path, repo_id: Option<&str>) -> Option<Status> {
    let family = detect_family(pack, repo_id);
    let base = REGISTRY.iter().find(|spec| Some(spec.family) == family);
    let mut overrides = serde_json::Map::new();
    for name in ["config.json", "mtplx_runtime.json"] {
        let found = read_json_object(&pack.join(name)).and_then(|map| {
            map.get("optional_drafter")
                .and_then(Value::as_object)
                .cloned()
        });
        for (key, value) in found.into_iter().flatten().filter(|(_, v)| !v.is_null()) {
            overrides.insert(key, value);
        }
    }
    if base.is_none() && overrides.is_empty() {
        return None;
    }
    let text = |key: &str| {
        overrides
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    };
    let repo = text("repo_id").or_else(|| base.map(|spec| spec.repo_id.to_owned()))?;
    let kind_dflash2 = text("kind").as_deref() == Some("dflash2");
    let target_subdir = text("target_subdir")
        .or_else(|| base.map(|spec| spec.target_subdir.to_owned()))
        .unwrap_or_else(|| {
            if kind_dflash2 {
                "drafter"
            } else {
                "block_drafter"
            }
            .to_owned()
        })
        .trim_matches('/')
        .to_owned();
    // A pack's own JSON names this folder, so it must stay inside the pack:
    // Python joins it unchecked, and `..` would land the drafter elsewhere.
    if !is_inside_pack(&target_subdir) {
        return None;
    }
    let subdir = pack.join(&target_subdir);
    Some(Status {
        family: base.map(|spec| spec.family),
        repo_id: repo,
        installed: is_nonzero_file(&subdir.join("config.json")) && has_weights(&subdir),
        target_subdir,
        revision: text("revision").or_else(|| base.map(|spec| spec.revision.to_owned())),
        default_in_lossless: overrides
            .get("default_in_lossless")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| base.is_some_and(|spec| spec.default_in_lossless)),
    })
}

/// Whether `subdir` names a folder strictly inside the pack: not empty,
/// and only plain names (no `..`, no root).
fn is_inside_pack(subdir: &str) -> bool {
    let path = Path::new(subdir);
    path.components().next().is_some()
        && path
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)))
}

/// `parse_memory_limit_bytes`.
fn parse_memory_limit(raw: &str) -> Option<u64> {
    let text = raw.trim().to_lowercase();
    if let Ok(value) = text.parse::<u64>() {
        return (value > 0).then_some(value);
    }
    let suffixes: [(&str, u64); 12] = [
        ("tib", 1 << 40),
        ("tb", 1 << 40),
        ("t", 1 << 40),
        ("gib", GIB),
        ("gb", GIB),
        ("g", GIB),
        ("mib", 1 << 20),
        ("mb", 1 << 20),
        ("m", 1 << 20),
        ("kib", 1 << 10),
        ("kb", 1 << 10),
        ("k", 1 << 10),
    ];
    let (number, scale) = suffixes
        .iter()
        .find_map(|(suffix, scale)| text.strip_suffix(suffix).map(|number| (number, *scale)))?;
    // `float(number) * scale`, truncated, in integer arithmetic.
    let number = number.trim();
    let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
    let digits_only = |part: &str| part.chars().all(|c| c.is_ascii_digit());
    if !digits_only(whole) || !digits_only(fraction) || (whole.is_empty() && fraction.is_empty()) {
        return None;
    }
    let whole = if whole.is_empty() {
        0
    } else {
        whole.parse::<u64>().ok()?
    };
    let whole = u128::from(whole);
    let fraction_digits = u32::try_from(fraction.len()).ok().filter(|n| *n <= 18)?;
    let fraction_value: u128 = if fraction.is_empty() {
        0
    } else {
        fraction.parse().ok()?
    };
    let scale = u128::from(scale);
    let bytes = whole * scale + fraction_value * scale / 10u128.pow(fraction_digits);
    let bytes = u64::try_from(bytes).ok()?;
    (bytes > 0).then_some(bytes)
}

/// The host's memory clamped by `MTPLX_MEMORY_BUDGET`
/// (`effective_planning_ram_bytes`).
fn effective_ram() -> Option<u64> {
    let total = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse::<u64>().ok())
        .filter(|total| *total > 0);
    let budget = std::env::var("MTPLX_MEMORY_BUDGET")
        .ok()
        .and_then(|raw| parse_memory_limit(&raw));
    match (total, budget) {
        (Some(total), Some(budget)) => Some(total.min(budget)),
        (total, budget) => total.or(budget),
    }
}

/// `lossless_default_dflash2_eligible` for `ram`.
fn ram_eligible(family: Option<&str>, ram: Option<u64>) -> bool {
    let floor = match family.map(normalize).as_deref() {
        None | Some("qwen4_moe" | "qwen4_moe_text") => 36 * GIB,
        Some("inkling2_loop" | "inkling2" | "inkling") => 32 * GIB,
        Some(_) => return false,
    };
    ram.is_some_and(|ram| ram >= floor)
}

fn env_truthy(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| {
        matches!(
            value.trim().to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Whether the environment turns the automatic fetch off.
fn disabled_by_env() -> bool {
    env_truthy("HF_HUB_OFFLINE")
        || env_truthy("MTPLX_OFFLINE")
        || std::env::var("MTPLX_AUTO_FETCH_DRAFTER").is_ok_and(|value| {
            matches!(
                value.trim().to_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        })
}

/// What `auto_fetch` needs to know.
pub struct Request<'a> {
    pub pack: &'a Path,
    pub repo_id: &'a str,
    pub endpoint: &'a str,
    /// Print Python's `[mtplx] ...` notes on stderr.
    pub notes: bool,
}

/// Fetch the pack's registered drafter into `<pack>/<target_subdir>` when
/// it has one, is not installed, is on by default and the host has the
/// memory for it. The result is Python's `optional_drafter` payload, and
/// `None` when nothing was attempted (as Python's, which then leaves it
/// out of the result). The drafter's events go through `emit`.
pub async fn auto_fetch(
    request: &Request<'_>,
    emit: &mut (impl FnMut(Value) + Send),
) -> Option<Value> {
    if disabled_by_env() || !request.pack.is_dir() {
        return None;
    }
    let status = status(request.pack, Some(request.repo_id))?;
    if status.installed || !status.default_in_lossless {
        return None;
    }
    if !ram_eligible(status.family, effective_ram()) {
        return None;
    }
    let dest: PathBuf = request.pack.join(&status.target_subdir);
    let options = PullOptions {
        endpoint: request.endpoint.to_owned(),
        revision: status.revision.clone().unwrap_or_else(|| "main".to_owned()),
        ..PullOptions::default()
    };
    let mut events = Events::new(Transfer::Drafter, &status.repo_id, &dest);
    let notes = request.notes;
    let label = status.repo_id.clone();
    let outcome = pull_to(&status.repo_id, &dest, &options, |progress| {
        if notes && matches!(progress, Progress::Planned { .. }) {
            eprintln!(
                "[mtplx] fetching block drafter ({label}, one time; skip with --no-drafter)..."
            );
        }
        for event in events.on_progress(progress) {
            emit(event);
        }
    })
    .await;
    let failure = match outcome {
        // Python probes the Hub first; a listing that fails is the same
        // "unreachable" and attempts nothing.
        Err(failure) if failure.phase == "metadata" => {
            if notes {
                eprintln!(
                    "[mtplx] block drafter not fetched (model hub unreachable); using native MTP"
                );
            }
            return None;
        }
        Ok(summary) => match verify(&dest) {
            Ok(()) => {
                return Some(json!({
                    "attempted": true,
                    "installed": true,
                    "drafter_repo_id": status.repo_id,
                    "destination": dest.display().to_string(),
                    "size_bytes": summary.total_bytes,
                }));
            }
            Err(message) => message,
        },
        Err(failure) => failure.error.to_string(),
    };
    if notes {
        eprintln!(
            "[mtplx] block drafter unavailable offline ({failure}); falling back to native MTP"
        );
    }
    Some(json!({
        "attempted": true,
        "installed": false,
        "fallback": "mtp",
        "error": failure,
    }))
}

/// The check Python makes before it swaps a drafter in.
fn verify(dest: &Path) -> Result<(), String> {
    if is_nonzero_file(&dest.join("config.json")) && has_weights(dest) {
        Ok(())
    } else {
        Err(
            "downloaded optional drafter is incomplete: missing config.json or .safetensors \
             weight file"
                .to_owned(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{GIB, is_inside_pack, parse_memory_limit, ram_eligible};

    #[test]
    fn ram_floors_follow_the_family() {
        assert!(ram_eligible(Some("qwen4_moe"), Some(36 * GIB)));
        assert!(!ram_eligible(Some("qwen4_moe"), Some(35 * GIB)));
        assert!(ram_eligible(Some("inkling2_loop"), Some(32 * GIB)));
        assert!(!ram_eligible(Some("qwen3_8"), Some(512 * GIB)));
        assert!(!ram_eligible(None, None));
    }

    #[test]
    fn the_drafter_folder_stays_inside_the_pack() {
        assert!(is_inside_pack("block_drafter"));
        assert!(is_inside_pack("drafters/block"));
        assert!(!is_inside_pack(""));
        assert!(!is_inside_pack(".."));
        assert!(!is_inside_pack("../../elsewhere"));
        assert!(!is_inside_pack("a/../../b"));
        assert!(!is_inside_pack("/etc"));
    }

    #[test]
    fn memory_limits_parse_like_python() {
        assert_eq!(parse_memory_limit("1024"), Some(1024));
        assert_eq!(parse_memory_limit("2GiB"), Some(2 * GIB));
        assert_eq!(parse_memory_limit("0"), None);
        assert_eq!(parse_memory_limit("x"), None);
    }
}
