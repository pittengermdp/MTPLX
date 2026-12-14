//! The optional block drafter a pull fetches after the pack, as Python's
//! `_maybe_auto_fetch_optional_drafter` does: best effort, never a failure,
//! skipped by `--no-drafter`. Which drafter, and whether it is installed
//! (in the pack or a local cache), is `mtplx_models::drafter::status`.

use std::path::{Path, PathBuf};

use mtplx_models::drafter::{has_weights, status};
use mtplx_models::pull::{Progress, PullOptions, pull_to};
use serde_json::{Value, json};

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
