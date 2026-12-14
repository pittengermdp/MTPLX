//! The optional block drafter a pull fetches after the pack, as Python's
//! `_maybe_auto_fetch_optional_drafter` does: best effort, never a failure,
//! skipped by `--no-drafter`; and the explicit install `models
//! --install-drafter` runs ([`install_optional_drafter`]). Which drafter,
//! and whether it is installed (in the pack or a local cache), is
//! `mtplx_models::drafter::status`.

use std::path::{Path, PathBuf};

use mtplx_models::drafter::{has_weights, status};
use mtplx_models::pull::{Progress, PullOptions, env_token, pull_to};
use mtplx_models::updates::{
    ComponentRequest, UpdateFailure, component_destination, fetch_models_manifest, manifest_entry,
    pull_optional_component,
};
use serde_json::{Map, Value, json};

use super::events::{Events, Transfer};
use super::report::is_nonzero_file;

const GIB: u64 = 1 << 30;

fn normalize(value: &str) -> String {
    value.trim().to_lowercase().replace('-', "_")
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
    // As Python's, a drafter already in the Hugging Face cache counts as
    // installed.
    let status = status(request.pack, Some(request.repo_id), None, true)?;
    let drafter_repo = status.repo_id.clone()?;
    // A pack's own JSON names this folder, so it must stay inside the pack:
    // Python joins it unchecked, and `..` would land the drafter elsewhere.
    if status.installed || !status.default_in_lossless || !is_inside_pack(&status.target_subdir) {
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
    let mut events = Events::new(Transfer::Drafter, &drafter_repo, &dest);
    let notes = request.notes;
    let label = drafter_repo.clone();
    let outcome = pull_to(&drafter_repo, &dest, &options, |progress| {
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
                    "drafter_repo_id": drafter_repo,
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

/// A refusal before any transfer: Python's default phase, `download`.
fn refusal(message: String) -> UpdateFailure {
    UpdateFailure {
        message,
        phase: "download",
        file: None,
        http_status: None,
    }
}

/// `install_optional_drafter` (`mtplx/model_updates.py:390-490`): fetch
/// only the optional drafter of the pack at `pack` into its folder inside
/// the pack (the trunk is never downloaded or changed), staged and swapped
/// in as a whole. `model_ref` is what the caller named (`model_ref` in the
/// result) and `model_repo_id` the pack's repository, when known. With
/// `dry_run`, nothing is fetched (not even the models manifest) and the
/// result is the plan. The drafter's events go through `progress`.
///
/// # Errors
///
/// Python's refusals (no drafter registered for the pack, none published,
/// a folder that would leave the pack) and the transfer's failure, with its
/// phase, file and HTTP status.
pub async fn install_optional_drafter(
    pack: &Path,
    model_ref: &str,
    model_repo_id: Option<&str>,
    endpoint: &str,
    dry_run: bool,
    progress: &mut (impl FnMut(Value) + Send),
) -> Result<Map<String, Value>, UpdateFailure> {
    let manifest = if dry_run {
        None
    } else {
        fetch_models_manifest(None).await
    };
    let entry = model_repo_id.and_then(|repo| manifest_entry(manifest.as_ref(), repo));
    let Some(found) = status(pack, model_repo_id, entry, true) else {
        let suffix = model_repo_id
            .map(|repo| format!(" ({repo})"))
            .unwrap_or_default();
        return Err(refusal(format!(
            "No optional drafter is registered for model at {}{suffix}.",
            pack.display()
        )));
    };
    let Some(drafter_repo) = found.repo_id.clone() else {
        return Err(refusal(format!(
            "No published optional {} repository is registered yet for {}.",
            found.kind,
            model_repo_id.map_or_else(|| pack.display().to_string(), str::to_owned)
        )));
    };
    if !is_inside_pack(&found.target_subdir) {
        return Err(refusal(format!(
            "unsafe file path in Hugging Face repo: {}",
            found.target_subdir
        )));
    }
    let dest = component_destination(pack, &found.target_subdir)?;
    let mut result = Map::new();
    result.insert("action".into(), json!("install_drafter"));
    result.insert("dry_run".into(), json!(dry_run));
    result.insert("model_ref".into(), json!(model_ref));
    result.insert("model_repo_id".into(), json!(model_repo_id));
    result.insert("model_path".into(), json!(pack.display().to_string()));
    result.insert("kind".into(), json!(found.kind));
    result.insert("revision".into(), json!(found.revision));
    result.insert("target_subdir".into(), json!(found.target_subdir));
    result.insert("trunk_redownload".into(), json!(false));
    if dry_run {
        result.insert("drafter_repo_id".into(), json!(drafter_repo));
        result.insert("destination".into(), json!(dest.display().to_string()));
        result.insert("approx_bytes".into(), json!(found.approx_bytes));
        result.insert(
            "already_installed".into(),
            json!(found.location == Some("pack_subdir")),
        );
        result.insert("config_only".into(), json!(found.config_only));
        return Ok(result);
    }
    let token = env_token();
    let request = ComponentRequest {
        repo_id: &drafter_repo,
        destination: &dest,
        endpoint,
        token: token.as_deref(),
        revision: found.revision.as_deref(),
    };
    let pulled = pull_optional_component(&request, progress).await?;
    for (from, to) in [
        ("repo_id", "drafter_repo_id"),
        ("resolved_sha", "resolved_sha"),
        ("path", "destination"),
        ("size_bytes", "size_bytes"),
        ("delta_bytes", "delta_bytes"),
        ("resumed_existing", "resumed_existing"),
    ] {
        result.insert(to.into(), pulled.get(from).cloned().unwrap_or(Value::Null));
    }
    let after = status(pack, model_repo_id, entry, true);
    result.insert(
        "optional_drafter".into(),
        after.map_or(Value::Null, |after| after.to_value()),
    );
    Ok(result)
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
