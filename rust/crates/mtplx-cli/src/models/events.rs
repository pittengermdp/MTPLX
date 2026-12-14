//! `mtplx-rs pull --progress-json`: Python's pull events, one JSON object
//! per line, and its failure and cancellation payloads.
//!
//! The transfer events themselves (`start` / `resume`, `progress`,
//! `retrying`, `verifying`, `complete`) are built by
//! [`mtplx_models::pull::events`], which `models --update` shares; the
//! contract is documented there.

use serde_json::{Map, Value, json};

pub use mtplx_models::pull::events::{Events, Transfer, failure_detail, sanitize};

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
pub fn cancelled_fields() -> Map<String, Value> {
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
