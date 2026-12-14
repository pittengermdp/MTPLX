//! Python's pull events (`--progress-json`), one JSON object per line,
//! built from a pull's [`Progress`]. `mtplx-rs pull`, `models --update`
//! and `models --install-drafter` all stream them.
//!
//! Python's emit sites, the contract (`mtplx/hf_loader.py`):
//!
//! - `resolving` (`commands/public.py:7418`): `event`, `repo_id`.
//! - `start` / `resume` (`pull_model`, 4683): `event`, `repo_id`, `path`,
//!   `size_bytes`, `total_bytes`, `disk_bytes`, `stale_bytes`,
//!   `stale_files`.
//! - `progress` (`_emit_current_download_size`, 2999): `event`,
//!   `repo_id`, `path`, `file`, `size_bytes`, `total_bytes`,
//!   `delta_bytes`, `rate_bps`, `elapsed_s`, `interval_s`, `stalled_s`,
//!   `message`.
//! - `retrying` (3409): `event`, `repo_id`, `path`, `phase`, `file`,
//!   `attempt`, `max_attempts`, `byte_offset`, `http_status`, `reason`,
//!   `next_delay_s`, `stalled_s`, `elapsed_s`.
//! - `verifying` (4732): `event`, `repo_id`, `path`, `size_bytes`,
//!   `total_bytes`.
//! - `complete` (4768): `event`, `repo_id`, `path`, `size_bytes`,
//!   `total_bytes`, `disk_bytes`, `stale_bytes`, `stale_files`,
//!   `delta_bytes`; a reused pack (4588) adds `reused_existing`.
//! - `result` (`public.py:7540`): `event` and the result payload.
//! - `failed` (7482), `cancelled` (7440).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

use regex::Regex;
use serde_json::{Value, json};

use super::Progress;

/// Which transfer the events describe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    /// A pack pull: a pack whose files are all present is reused (no
    /// `start`, no `verifying`, and a `complete` with `reused_existing`).
    Pack,
    /// A pack pull that never reuses (`pull_model(force_sync=True)`, as an
    /// update runs it): `start` or `resume`, `verifying` and `complete`
    /// even when every file is present.
    Sync,
    /// The drafter pulled into a pack: no `verifying` event and a shorter
    /// `start` and `complete` (`pull_optional_component`, 4147 and 4216).
    Drafter,
}

/// Turns one transfer's [`Progress`] into Python's events.
#[derive(Debug)]
pub struct Events {
    kind: Transfer,
    repo_id: String,
    dest: PathBuf,
    began: Instant,
    last_emit: Instant,
    last_size: u64,
    total_bytes: u64,
    present_bytes: u64,
    reused: bool,
    files: BTreeMap<String, u64>,
    landed: u64,
}

impl Events {
    /// The events of `repo_id`'s transfer into `dest` (the `path` every
    /// event names, and the folder a pack's disk keys measure).
    #[must_use]
    pub fn new(kind: Transfer, repo_id: &str, dest: &Path) -> Self {
        let now = Instant::now();
        Self {
            kind,
            repo_id: repo_id.to_owned(),
            dest: dest.to_path_buf(),
            began: now,
            last_emit: now,
            last_size: 0,
            total_bytes: 0,
            present_bytes: 0,
            reused: false,
            files: BTreeMap::new(),
            landed: 0,
        }
    }

    /// Whether the plan found every file already present (a [`Transfer::Pack`]
    /// only).
    #[must_use]
    pub fn reused(&self) -> bool {
        self.reused
    }

    /// The bytes on disk right now: those present at the start and those
    /// landed since.
    fn size_now(&self) -> u64 {
        self.present_bytes.saturating_add(self.landed)
    }

    /// The events `progress` produces, in order.
    pub fn on_progress(&mut self, progress: Progress) -> Vec<Value> {
        match progress {
            Progress::Planned {
                files,
                total_bytes,
                present_bytes,
            } => self.planned(files, total_bytes, present_bytes),
            Progress::File { path, done, .. } => self.file(&path, done),
            Progress::Retrying {
                path,
                attempt,
                max_attempts,
                byte_offset,
                reason,
            } => vec![json!({
                "event": "retrying",
                "repo_id": self.repo_id,
                "path": self.dest.display().to_string(),
                "phase": "download",
                "file": path,
                "attempt": attempt,
                "max_attempts": max_attempts,
                "byte_offset": byte_offset,
                "http_status": Value::Null,
                "reason": sanitize(&reason),
                "next_delay_s": 0.0,
                "stalled_s": 0.0,
                "elapsed_s": round3(self.began.elapsed().as_secs_f64()),
            })],
            Progress::Verifying if self.reused || self.kind == Transfer::Drafter => Vec::new(),
            Progress::Verifying => vec![json!({
                "event": "verifying",
                "repo_id": self.repo_id,
                "path": self.dest.display().to_string(),
                "size_bytes": self.size_now(),
                "total_bytes": self.total_or_null(),
            })],
            Progress::Done { .. } => vec![self.complete()],
        }
    }

    fn total_or_null(&self) -> Value {
        if self.total_bytes > 0 {
            json!(self.total_bytes)
        } else {
            Value::Null
        }
    }

    fn planned(&mut self, files: usize, total_bytes: u64, present_bytes: u64) -> Vec<Value> {
        self.total_bytes = total_bytes;
        self.present_bytes = present_bytes;
        self.last_size = present_bytes;
        self.reused = self.kind == Transfer::Pack && files > 0 && present_bytes >= total_bytes;
        if self.reused {
            return Vec::new();
        }
        let name = if present_bytes > 0 { "resume" } else { "start" };
        let mut event = json!({
            "event": name,
            "repo_id": self.repo_id,
            "path": self.dest.display().to_string(),
            "size_bytes": present_bytes,
            "total_bytes": self.total_or_null(),
        });
        if self.kind != Transfer::Drafter {
            let (stale_bytes, stale_files) = stale_transients(&self.dest);
            event["disk_bytes"] = json!(directory_size(&self.dest));
            event["stale_bytes"] = json!(stale_bytes);
            event["stale_files"] = json!(stale_files);
        }
        vec![event]
    }

    fn file(&mut self, path: &str, done: u64) -> Vec<Value> {
        let previous = self.files.insert(path.to_owned(), done).unwrap_or(0);
        self.landed = self.landed.saturating_sub(previous).saturating_add(done);
        let now = Instant::now();
        let interval = now.duration_since(self.last_emit).as_secs_f64().max(0.001);
        let current = self.size_now();
        let delta = i128::from(current) - i128::from(self.last_size);
        let reported = if self.total_bytes > 0 {
            current.min(self.total_bytes)
        } else {
            current
        };
        let rate = to_f64(u64::try_from(delta.max(0)).unwrap_or(0)) / interval;
        self.last_emit = now;
        self.last_size = current;
        vec![json!({
            "event": "progress",
            "repo_id": self.repo_id,
            "path": self.dest.display().to_string(),
            "file": path,
            "size_bytes": reported,
            "total_bytes": self.total_or_null(),
            "delta_bytes": i64::try_from(delta).unwrap_or(i64::MAX),
            "rate_bps": rate,
            "elapsed_s": now.duration_since(self.began).as_secs_f64(),
            "interval_s": interval,
            "stalled_s": 0,
            "message": "Downloading model files",
        })]
    }

    fn complete(&self) -> Value {
        let final_size = self.total_bytes;
        let delta = if self.reused {
            0
        } else {
            final_size.saturating_sub(self.present_bytes)
        };
        let mut event = json!({
            "event": "complete",
            "repo_id": self.repo_id,
            "path": self.dest.display().to_string(),
            "size_bytes": final_size,
            "total_bytes": final_size,
            "delta_bytes": delta,
        });
        if self.kind != Transfer::Drafter {
            let (stale_bytes, stale_files) = stale_transients(&self.dest);
            event["disk_bytes"] = json!(directory_size(&self.dest));
            event["stale_bytes"] = json!(stale_bytes);
            event["stale_files"] = json!(stale_files);
            if self.reused {
                event["reused_existing"] = json!(true);
            }
        }
        event
    }
}

/// `value` as a float, exact up to 2^53.
fn to_f64(value: u64) -> f64 {
    let high = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    let low = u32::try_from(value & 0xffff_ffff).unwrap_or(0);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// The bytes of every regular file under `path` (`directory_size_bytes`).
#[must_use]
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
#[must_use]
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

static URL_WITH_QUERY: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(https?://[^\s"'<>?#]+)\?[^\s"'<>#]*"#).expect("a valid regex"));
static URL_USERINFO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(https?://)[^\s/@"'<>]+@"#).expect("a valid regex"));
static BEARER: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(authorization\s*[:=]\s*bearer\s+|bearer\s+)[A-Za-z0-9._\-~+/]+=*")
        .expect("a valid regex")
});
static HF_TOKEN: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\bhf_[A-Za-z0-9]{8,}\b").expect("a valid regex"));

/// `sanitize_download_text`: no signed-URL queries, URL credentials,
/// bearer tokens or Hub tokens in text that is printed.
#[must_use]
pub fn sanitize(text: &str) -> String {
    let text = URL_WITH_QUERY.replace_all(text, "$1");
    let text = URL_USERINFO.replace_all(&text, "${1}<redacted>@");
    let text = BEARER.replace_all(&text, "${1}<redacted>");
    HF_TOKEN.replace_all(&text, "hf_<redacted>").into_owned()
}

/// `_classify_pull_error`'s text for a failure: the Hub's 401, 403 and
/// 404 get Python's sentences, anything else its own message.
#[must_use]
pub fn failure_detail(repo_id: &str, status: Option<u16>, message: &str) -> String {
    match status {
        Some(401 | 403) => format!(
            "Hugging Face denied access to {repo_id}. \
             Sign in with an access token or request access, then retry."
        ),
        Some(404) => {
            format!("Hugging Face could not find {repo_id}. Check the model name, then retry.")
        }
        _ => sanitize(message),
    }
}

#[cfg(test)]
mod tests {
    use super::{Events, Transfer, failure_detail, sanitize};
    use crate::pull::Progress;

    #[test]
    fn sanitize_strips_queries_credentials_and_tokens() {
        let text = "GET https://u:p@host/x?sig=1 failed; Bearer abc.def hf_ABCDEFGH12";
        assert_eq!(
            sanitize(text),
            "GET https://<redacted>@host/x failed; Bearer <redacted> hf_<redacted>"
        );
    }

    #[test]
    fn failures_use_python_sentences() {
        assert_eq!(
            failure_detail("A/B", Some(404), "x"),
            "Hugging Face could not find A/B. Check the model name, then retry."
        );
        assert!(failure_detail("A/B", Some(401), "x").starts_with("Hugging Face denied access"));
    }

    #[test]
    fn a_sync_transfer_never_reuses() {
        let dest = std::path::Path::new("/nonexistent/pack");
        let planned = || Progress::Planned {
            files: 2,
            total_bytes: 10,
            present_bytes: 10,
        };
        let mut pack = Events::new(Transfer::Pack, "A/B", dest);
        assert!(pack.on_progress(planned()).is_empty());
        assert!(pack.on_progress(Progress::Verifying).is_empty());
        assert_eq!(
            pack.on_progress(Progress::Done {
                downloaded_bytes: 0
            })[0]["reused_existing"],
            true
        );

        let mut sync = Events::new(Transfer::Sync, "A/B", dest);
        let start = sync.on_progress(planned());
        assert_eq!(start[0]["event"], "resume");
        assert_eq!(start[0]["disk_bytes"], 0);
        assert_eq!(
            sync.on_progress(Progress::Verifying)[0]["event"],
            "verifying"
        );
        let complete = sync.on_progress(Progress::Done {
            downloaded_bytes: 0,
        });
        assert_eq!(complete[0]["delta_bytes"], 0);
        assert!(complete[0].get("reused_existing").is_none());
        assert!(!sync.reused());
    }
}
