//! `mtplx-rs pull --progress-json`: Python's pull events, one JSON object
//! per line, built from the pull's [`Progress`].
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

use mtplx_models::pull::Progress;
use regex::Regex;
use serde_json::{Map, Value, json};

use super::report::{directory_size, stale_transients};

/// Which transfer the events describe: the pack, or the drafter pulled
/// into it. The drafter has no `verifying` event and a shorter `start`
/// and `complete` (`pull_optional_component`, 4147 and 4216).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    Pack,
    Drafter,
}

/// Turns one transfer's [`Progress`] into Python's events.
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

    /// Whether the plan found every file already present.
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
        if self.kind == Transfer::Pack {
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
        if self.kind == Transfer::Pack {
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
pub fn sanitize(text: &str) -> String {
    let text = URL_WITH_QUERY.replace_all(text, "$1");
    let text = URL_USERINFO.replace_all(&text, "${1}<redacted>@");
    let text = BEARER.replace_all(&text, "${1}<redacted>");
    HF_TOKEN.replace_all(&text, "hf_<redacted>").into_owned()
}

/// `_classify_pull_error`'s text for a failure: the Hub's 401, 403 and
/// 404 get Python's sentences, anything else its own message.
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

/// `_PULL_NETWORK_FAILURE_MARKERS`.
const NETWORK_MARKERS: [&str; 8] = [
    "timed out",
    "timeout",
    "connection",
    "network",
    "name resolution",
    "unreachable",
    "max retries",
    "cannot find the requested files in the local cache",
];

/// `_pull_failure_hint`: the mirror hint for a network-shaped failure,
/// unless `HF_ENDPOINT` is already set.
pub fn failure_hint(detail: &str) -> Option<String> {
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_default();
    if !endpoint.trim().is_empty() {
        return None;
    }
    let lower = detail.to_lowercase();
    NETWORK_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
        .then(|| {
            "Hugging Face was unreachable. If huggingface.co is blocked on your network, set \
         HF_ENDPOINT=https://hf-mirror.com and rerun (in the app: Settings -> Advanced -> \
         HF download mirror)."
                .to_owned()
        })
}

/// A failure's diagnostics, as `pull_error_metadata` returns them.
pub struct Failure {
    pub detail: String,
    pub phase: String,
    pub file: Option<String>,
    pub http_status: Option<u16>,
}

impl Failure {
    /// The `failed` event for `--progress-json`.
    pub fn event(&self, model: &str) -> Value {
        json!({
            "event": "failed",
            "error": "pull_failed",
            "model": model,
            "message": self.detail,
            "detail": self.detail,
            "phase": self.phase,
            "file": self.file,
            "elapsed_since_last_bytes_s": Value::Null,
            "http_status": self.http_status,
            "cancel_origin": Value::Null,
        })
    }

    /// The error document for `--json`.
    pub fn document(&self, model: &str) -> Value {
        let mut payload = json!({
            "error": "pull failed",
            "model": model,
            "detail": self.detail,
            "phase": self.phase,
            "file": self.file,
            "elapsed_since_last_bytes_s": Value::Null,
            "http_status": self.http_status,
            "cancel_origin": Value::Null,
        });
        if let (Some(hint), Some(map)) = (failure_hint(&self.detail), payload.as_object_mut()) {
            map.insert("hint".to_owned(), Value::String(hint));
        }
        payload
    }
}

/// The metadata a cancelled pull reports: Python's `KeyboardInterrupt` case.
fn cancelled_fields() -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("phase".to_owned(), json!("download"));
    map.insert("file".to_owned(), Value::Null);
    map.insert("elapsed_since_last_bytes_s".to_owned(), Value::Null);
    map.insert("http_status".to_owned(), Value::Null);
    map.insert("cancel_origin".to_owned(), json!("signal_or_interrupt"));
    map
}

/// The `cancelled` event for `--progress-json`.
pub fn cancelled_event(model: &str) -> Value {
    let mut map = cancelled_fields();
    map.insert("event".to_owned(), json!("cancelled"));
    map.insert("model".to_owned(), json!(model));
    Value::Object(map)
}

/// The cancelled document for `--json`.
pub fn cancelled_document(model: &str) -> Value {
    let mut map = cancelled_fields();
    map.insert("error".to_owned(), json!("cancelled"));
    map.insert("model".to_owned(), json!(model));
    map.insert("detail".to_owned(), json!("download cancelled"));
    Value::Object(map)
}

#[cfg(test)]
mod tests {
    use super::{failure_detail, sanitize};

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
}
