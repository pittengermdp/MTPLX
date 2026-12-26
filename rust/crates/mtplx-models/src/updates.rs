//! Model-pack update checks (`mtplx/model_updates.py`): each cached pack's
//! pull marker (`.mtplx-source.json`: the commit and per-file blob map a
//! pull recorded) against the published models manifest, with the Hub as
//! the fallback for packs the manifest does not name.
//!
//! Offline-first, as Python's: a manifest or Hub failure is "no update
//! information", never an error. `mtplx-rs models --check` prints the rows
//! [`check_model_updates`] returns.
//!
//! The actions that change installed packs stage, verify and swap
//! (`apply`: [`update_cached_model`] for `models --update`; `component`:
//! [`pull_optional_component`] for `models --install-drafter`), so a
//! failure never leaves a half-updated pack.

mod apply;
mod component;
mod hub;
mod required;
pub(crate) mod stage;

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Map, Value};

pub use apply::{
    UpdateFailure, UpdateRequest, recover_stale_copies, update_cached_model, update_destination,
    update_target_revision,
};
pub use component::{ComponentRequest, component_destination, pull_optional_component};
pub use hub::{Hub, Snapshot, SnapshotFile, SnapshotFiles, query_repo_snapshot};
pub(crate) use hub::{commits, file_version};
pub(crate) use required::safe_destination;
pub use required::{Required, inspect as inspect_required_pack_files};

use crate::catalog::catalog;
use crate::drafter::{DrafterStatus, status as optional_drafter_status};
use crate::library::{
    model_library_roots, pack_identity_ok, read_json_dict, repo_folder_identity_ok, sorted_children,
};
use crate::local::SOURCE_MARKER_FILE;
use crate::resolve::repo_id_from_ref;

/// The Python engine version the port matches (`mtplx/version.py`): the
/// marker's and the check's `engine_version`, and what a manifest entry's
/// `min_engine_version` is compared with. `CARGO_PKG_VERSION` is the port's
/// own and is not used here.
pub const PYTHON_ENGINE_VERSION: &str = "3.1.0";
/// Where the manifest is published.
pub const DEFAULT_MANIFEST_URL: &str = "https://mtplx.com/releases/models.json";
/// The variable that overrides [`DEFAULT_MANIFEST_URL`].
pub const MANIFEST_URL_ENV: &str = "MTPLX_MODELS_MANIFEST_URL";
/// How long the manifest fetch may take.
pub const MANIFEST_TIMEOUT: Duration = Duration::from_secs(5);
/// How long one Hub call of the check may take (Python sets none).
pub const HUB_TIMEOUT: Duration = Duration::from_secs(30);

/// The pack matches the published revision.
pub const STATE_CURRENT: &str = "current";
/// A newer revision is published.
pub const STATE_UPDATE_AVAILABLE: &str = "update-available";
/// The pack lacks files (or has wrong-size ones) of its own revision.
pub const STATE_REPAIR_NEEDED: &str = "repair-needed";
/// The published revision needs a newer engine.
pub const STATE_ENGINE_UPDATE_REQUIRED: &str = "engine-update-required";
/// Nothing is known.
pub const STATE_UNKNOWN: &str = "unknown";

/// `models_manifest_url`: `MTPLX_MODELS_MANIFEST_URL` unless empty, else
/// [`DEFAULT_MANIFEST_URL`].
#[must_use]
pub fn models_manifest_url() -> String {
    std::env::var(MANIFEST_URL_ENV)
        .ok()
        .filter(|url| !url.is_empty())
        .unwrap_or_else(|| DEFAULT_MANIFEST_URL.to_owned())
}

/// Python's `value == 1` for a JSON value (`1`, `1.0` and `true` are equal).
fn equals_one(value: &Value) -> bool {
    match value {
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() == Some(1.0),
        _ => false,
    }
}

/// `fetch_models_manifest`: the manifest at `url` (else
/// [`models_manifest_url`]) when it answers 2xx within [`MANIFEST_TIMEOUT`]
/// with a JSON object whose `schema` is 1 and whose `models` is an object;
/// `None` on any failure.
pub async fn fetch_models_manifest(url: Option<&str>) -> Option<Map<String, Value>> {
    let target = url.map_or_else(models_manifest_url, str::to_owned);
    let client = reqwest::Client::builder()
        .timeout(MANIFEST_TIMEOUT)
        .build()
        .ok()?;
    let response = client
        .get(&target)
        .header("User-Agent", format!("mtplx/{PYTHON_ENGINE_VERSION}"))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let body = response.bytes().await.ok()?;
    let text = std::str::from_utf8(&body).ok()?;
    let Value::Object(payload) = serde_json::from_str::<Value>(text).ok()? else {
        return None;
    };
    let schema_ok = payload.get("schema").is_some_and(equals_one);
    let models_ok = matches!(payload.get("models"), Some(Value::Object(_)));
    (schema_ok && models_ok).then_some(payload)
}

/// `_version_tuple`: each `.`-separated chunk's digits as a number (0 when
/// it has none), as digit strings without leading zeros so any length
/// compares exactly.
fn version_tuple(value: &str) -> Vec<String> {
    value
        .split('.')
        .map(|chunk| {
            let digits: String = chunk.chars().filter(char::is_ascii_digit).collect();
            let trimmed = digits.trim_start_matches('0');
            if trimmed.is_empty() {
                "0".to_owned()
            } else {
                trimmed.to_owned()
            }
        })
        .collect()
}

/// Two `version_tuple`s compared as Python compares tuples of ints.
fn compare_versions(left: &[String], right: &[String]) -> Ordering {
    for (a, b) in left.iter().zip(right) {
        let order = a.len().cmp(&b.len()).then_with(|| a.cmp(b));
        if order != Ordering::Equal {
            return order;
        }
    }
    left.len().cmp(&right.len())
}

/// `engine_satisfies`: no minimum, or [`PYTHON_ENGINE_VERSION`] at least it.
#[must_use]
pub fn engine_satisfies(min_version: Option<&str>) -> bool {
    match min_version.filter(|min| !min.is_empty()) {
        None => true,
        Some(min) => {
            compare_versions(&version_tuple(PYTHON_ENGINE_VERSION), &version_tuple(min))
                != Ordering::Less
        }
    }
}

/// One row of the check (`ModelUpdateStatus`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelUpdateStatus {
    /// The pack's repository.
    pub repo_id: String,
    /// The pack's folder.
    pub path: PathBuf,
    /// One of the `STATE_*` values.
    pub state: &'static str,
    /// The commit the pull recorded.
    pub local_revision: Option<String>,
    /// The commit the manifest or the Hub publishes.
    pub remote_revision: Option<String>,
    /// `manifest`, `hub` or `none`.
    pub source: &'static str,
    /// The manifest entry's note.
    pub note: Option<String>,
    /// The manifest entry's `min_engine_version`.
    pub min_engine_version: Option<String>,
    /// The bytes an update or repair downloads, when known.
    pub update_bytes: Option<i64>,
    /// The files an update or repair downloads, sorted.
    pub changed_files: Vec<String>,
    /// The library root the pack is in.
    pub root: PathBuf,
    /// The root's position among the library roots.
    pub root_index: usize,
    /// Whether the root is the download root (the one updates write to).
    pub is_primary: bool,
    /// Files a repair restores because they are missing.
    pub missing_files: Vec<String>,
    /// Files a repair restores because their size is wrong.
    pub wrong_size_files: Vec<String>,
    /// The pack's optional drafter, when its family has one.
    pub optional_drafter: Option<DrafterStatus>,
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

impl ModelUpdateStatus {
    /// `to_dict`, key for key.
    #[must_use]
    pub fn to_dict(&self) -> Map<String, Value> {
        let mut map = Map::new();
        map.insert("repo_id".into(), Value::from(self.repo_id.clone()));
        map.insert("path".into(), Value::from(path_text(&self.path)));
        map.insert("state".into(), Value::from(self.state));
        map.insert("local_revision".into(), self.local_revision.clone().into());
        map.insert(
            "remote_revision".into(),
            self.remote_revision.clone().into(),
        );
        map.insert("source".into(), Value::from(self.source));
        map.insert("note".into(), self.note.clone().into());
        map.insert(
            "min_engine_version".into(),
            self.min_engine_version.clone().into(),
        );
        map.insert("update_bytes".into(), self.update_bytes.into());
        map.insert("changed_files".into(), self.changed_files.clone().into());
        map.insert("missing_files".into(), self.missing_files.clone().into());
        map.insert(
            "wrong_size_files".into(),
            self.wrong_size_files.clone().into(),
        );
        map.insert(
            "optional_drafter".into(),
            self.optional_drafter
                .as_ref()
                .map_or(Value::Null, DrafterStatus::to_value),
        );
        map.insert("root".into(), Value::from(path_text(&self.root)));
        map.insert("root_index".into(), Value::from(self.root_index));
        map.insert("is_primary".into(), Value::Bool(self.is_primary));
        map
    }
}

/// `_manifest_entry`: the entry whose key equals `repo_id` ignoring case
/// (the first such key decides; an entry that is not an object is none).
#[must_use]
pub fn manifest_entry<'a>(
    manifest: Option<&'a Map<String, Value>>,
    repo_id: &str,
) -> Option<&'a Map<String, Value>> {
    let models = manifest
        .filter(|manifest| !manifest.is_empty())?
        .get("models")?
        .as_object()?;
    let wanted = repo_id.to_lowercase();
    models
        .iter()
        .find(|(key, _)| key.to_lowercase() == wanted)
        .and_then(|(_, value)| value.as_object())
}

/// Python's `remote_size == local_size` for a known remote size and a
/// recorded integer (or boolean) size. A float size, which no pull
/// records, never matches.
fn same_size(remote: i64, local: Option<&Value>) -> bool {
    match local {
        Some(Value::Number(number)) => number.as_i64() == Some(remote),
        Some(Value::Bool(flag)) => i64::from(*flag) == remote,
        _ => false,
    }
}

/// Python's truthiness, for the marker's `blob_id`.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// The changed files' total size when every one is known, and the sorted
/// list.
fn delta(changed: Vec<(String, Option<i64>)>) -> (Option<i64>, Vec<String>) {
    let total = if changed.is_empty() {
        None
    } else {
        changed.iter().try_fold(0i64, |total, (_, size)| {
            size.map(|size| total.saturating_add(size))
        })
    };
    let mut names: Vec<String> = changed.into_iter().map(|(name, _)| name).collect();
    names.sort();
    (total, names)
}

/// `_diff_against_remote`: the remote files whose blob id (or, without one,
/// size) differs from what the marker recorded, and their total size.
#[must_use]
pub fn diff_against_remote(
    marker: Option<&Map<String, Value>>,
    remote_files: Option<&SnapshotFiles>,
) -> (Option<i64>, Vec<String>) {
    let Some(remote_files) = remote_files.filter(|files| !files.is_empty()) else {
        return (None, Vec::new());
    };
    let Some(local_files) = marker
        .and_then(|marker| marker.get("files"))
        .and_then(Value::as_object)
    else {
        return (None, Vec::new());
    };
    let mut changed = Vec::new();
    for (path, entry) in remote_files {
        if let Some(Value::Object(local)) = local_files.get(path) {
            let local_blob = local.get("blob_id");
            match &entry.blob_id {
                Some(remote_blob)
                    if truthy(local_blob)
                        && local_blob == Some(&Value::from(remote_blob.clone())) =>
                {
                    continue;
                }
                None if entry
                    .size
                    .is_some_and(|size| same_size(size, local.get("size"))) =>
                {
                    continue;
                }
                _ => {}
            }
        }
        changed.push((path.clone(), entry.size));
    }
    delta(changed)
}

/// `_diff_against_local_dir`: for a pack without a marker, the remote files
/// that are missing locally or differ in size (git plumbing such as
/// `.gitattributes` aside), and their total size. A path that is unsafe to
/// join counts as missing (Python raises there).
#[must_use]
pub fn diff_against_local_dir(
    pack: &Path,
    remote_files: Option<&SnapshotFiles>,
) -> (Option<i64>, Vec<String>) {
    let Some(remote_files) = remote_files.filter(|files| !files.is_empty()) else {
        return (None, Vec::new());
    };
    let mut changed = Vec::new();
    for (path, entry) in remote_files {
        if path.starts_with('.') || path.contains("/.") {
            continue;
        }
        let local_size = required::safe_destination(pack, path, false)
            .and_then(|local| std::fs::metadata(local).ok())
            .map(|metadata| i64::try_from(metadata.len()).unwrap_or(i64::MAX));
        if local_size.is_some() && local_size == entry.size {
            continue;
        }
        changed.push((path.clone(), entry.size));
    }
    delta(changed)
}

/// `read_source_marker`: the pack's `.mtplx-source.json` object.
#[must_use]
pub fn read_source_marker(pack: &Path) -> Option<Map<String, Value>> {
    read_json_dict(&pack.join(SOURCE_MARKER_FILE))
}

/// `_cached_pack_repo_id`: the marker's `repo_id` (with a `/`), else the
/// folder's `Owner--Repo` name, else the catalog model whose repository
/// ends in the folder's name. A name counts only when the folder is not
/// another build of the pack it names.
#[must_use]
pub fn cached_pack_repo_id(pack: &Path) -> Option<String> {
    let marker = read_source_marker(pack);
    if let Some(repo_id) = marker
        .as_ref()
        .and_then(|marker| marker.get("repo_id"))
        .and_then(Value::as_str)
        .filter(|repo_id| repo_id.contains('/'))
    {
        return Some(repo_id.to_owned());
    }
    let name = pack.file_name()?.to_string_lossy().into_owned();
    if name.contains("--") {
        let candidate = name.replace("--", "/");
        if repo_id_from_ref(&candidate).is_some() {
            return (!pack.is_dir() || repo_folder_identity_ok(pack, &candidate))
                .then_some(candidate);
        }
    }
    let lower = name.to_lowercase();
    catalog()
        .models
        .iter()
        .find(|model| {
            let tail = model
                .hf_model_id
                .split_once('/')
                .map_or(model.hf_model_id.as_str(), |(_, tail)| tail);
            tail.to_lowercase() == lower && (!pack.is_dir() || pack_identity_ok(pack, model))
        })
        .map(|model| model.hf_model_id.clone())
}

/// Where [`check_model_updates`] looks and asks.
#[derive(Debug, Clone)]
pub struct CheckOptions<'a> {
    /// The download root (`--cache-dir`), else the default one.
    pub cache_dir: Option<&'a Path>,
    /// Extra read-only roots.
    pub search_dirs: &'a [PathBuf],
    /// The Hub's base URL, without a trailing `/`.
    pub endpoint: &'a str,
    /// The Hub token, when set.
    pub token: Option<&'a str>,
}

/// `check_model_updates(cache_dir=…, search_dirs=…, manifest=manifest)`:
/// one row per cached pack with a repository id, root by root, folders in
/// name order (hidden ones and symlinks skipped).
pub async fn check_model_updates(
    options: &CheckOptions<'_>,
    manifest: Option<&Map<String, Value>>,
) -> Vec<ModelUpdateStatus> {
    let Ok(client) = reqwest::Client::builder().timeout(HUB_TIMEOUT).build() else {
        return Vec::new();
    };
    let hub = Hub {
        client: &client,
        endpoint: options.endpoint,
        token: options.token,
    };
    let mut rows = Vec::new();
    for (root_index, root) in model_library_roots(options.cache_dir, options.search_dirs)
        .into_iter()
        .enumerate()
    {
        if !root.is_dir() {
            continue;
        }
        for child in sorted_children(&root) {
            let hidden = child
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'));
            if !child.is_dir() || hidden || child.is_symlink() {
                continue;
            }
            let Some(repo_id) = cached_pack_repo_id(&child) else {
                continue;
            };
            let pack = Pack {
                path: child,
                root: &root,
                root_index,
                repo_id,
            };
            rows.push(check_pack(&hub, pack, manifest).await);
        }
    }
    rows
}

/// One pack the check looks at.
struct Pack<'a> {
    path: PathBuf,
    root: &'a Path,
    root_index: usize,
    repo_id: String,
}

/// What the published side says about a pack.
#[derive(Default)]
struct Published {
    source: &'static str,
    remote_sha: Option<String>,
    remote_files: Option<SnapshotFiles>,
    note: Option<String>,
    min_engine: Option<String>,
}

/// The state, the delta and the repair lists of one row.
struct Verdict {
    state: &'static str,
    update_bytes: Option<i64>,
    changed: Vec<String>,
    missing: Vec<String>,
    wrong_size: Vec<String>,
}

impl Verdict {
    fn plain(state: &'static str) -> Self {
        Self::delta(state, (None, Vec::new()))
    }

    fn delta(state: &'static str, (update_bytes, changed): (Option<i64>, Vec<String>)) -> Self {
        Self {
            state,
            update_bytes,
            changed,
            missing: Vec::new(),
            wrong_size: Vec::new(),
        }
    }

    fn repair(required: Required) -> Self {
        Self {
            state: STATE_REPAIR_NEEDED,
            update_bytes: required.repair_bytes,
            changed: required.repair_files,
            missing: required.missing_files,
            wrong_size: required.wrong_size_files,
        }
    }
}

/// The manifest entry's revision, note and minimum engine; else, for a
/// pack whose pull recorded a commit, the Hub's default branch.
async fn published(
    hub: &Hub<'_>,
    entry: Option<&Map<String, Value>>,
    repo_id: &str,
    local_sha: Option<&str>,
) -> Published {
    let text = |entry: &Map<String, Value>, key: &str| {
        entry.get(key).and_then(Value::as_str).map(str::to_owned)
    };
    if let Some(entry) = entry.filter(|entry| !entry.is_empty()) {
        return Published {
            source: "manifest",
            remote_sha: text(entry, "revision").filter(|sha| !sha.is_empty()),
            remote_files: None,
            note: text(entry, "note"),
            min_engine: text(entry, "min_engine_version"),
        };
    }
    if local_sha.is_none() {
        // Untracked packs would report unknown anyway: no Hub round trip.
        return Published {
            source: "none",
            ..Published::default()
        };
    }
    let snapshot = query_repo_snapshot(hub, repo_id, None).await;
    Published {
        source: if snapshot.sha.is_some() {
            "hub"
        } else {
            "none"
        },
        remote_sha: snapshot.sha,
        remote_files: snapshot.files,
        note: None,
        min_engine: None,
    }
}

/// The row of one pack: the state Python's `check_model_updates` decides,
/// asking the Hub for the published files when a delta or repair needs
/// them.
async fn check_pack(
    hub: &Hub<'_>,
    pack: Pack<'_>,
    manifest: Option<&Map<String, Value>>,
) -> ModelUpdateStatus {
    let marker = read_source_marker(&pack.path);
    let local_sha = marker
        .as_ref()
        .and_then(|marker| marker.get("resolved_sha"))
        .and_then(Value::as_str)
        .filter(|sha| !sha.is_empty())
        .map(str::to_owned);
    let entry = manifest_entry(manifest, &pack.repo_id);
    let mut published = published(hub, entry, &pack.repo_id, local_sha.as_deref()).await;
    let entry_given = entry.is_some_and(|entry| !entry.is_empty());
    let verdict = if entry_given && !engine_satisfies(published.min_engine.as_deref()) {
        Verdict::plain(STATE_ENGINE_UPDATE_REQUIRED)
    } else if let (Some(remote_sha), Some(local_sha)) = (&published.remote_sha, &local_sha) {
        if remote_sha == local_sha {
            same_revision(hub, &pack, marker.as_ref(), &mut published).await
        } else {
            if published.remote_files.is_none() {
                published.remote_files = query_repo_snapshot(hub, &pack.repo_id, Some(remote_sha))
                    .await
                    .files;
            }
            Verdict::delta(
                STATE_UPDATE_AVAILABLE,
                diff_against_remote(marker.as_ref(), published.remote_files.as_ref()),
            )
        }
    } else if let (Some(remote_sha), None) = (&published.remote_sha, &marker) {
        // A pack pulled before markers: a size difference proves it stale;
        // equal sizes prove nothing.
        if published.remote_files.is_none() {
            published.remote_files = query_repo_snapshot(hub, &pack.repo_id, Some(remote_sha))
                .await
                .files;
        }
        let (bytes, changed) = diff_against_local_dir(&pack.path, published.remote_files.as_ref());
        let state = if changed.is_empty() {
            STATE_UNKNOWN
        } else {
            STATE_UPDATE_AVAILABLE
        };
        Verdict::delta(state, (bytes, changed))
    } else {
        let required = inspect_required_pack_files(&pack.path, marker.as_ref(), None);
        if required.ok {
            Verdict::plain(STATE_UNKNOWN)
        } else {
            Verdict::repair(required)
        }
    };
    ModelUpdateStatus {
        optional_drafter: optional_drafter_status(&pack.path, Some(&pack.repo_id), entry, true),
        repo_id: pack.repo_id,
        path: pack.path,
        state: verdict.state,
        local_revision: local_sha,
        remote_revision: published.remote_sha,
        source: published.source,
        note: published.note,
        min_engine_version: published.min_engine,
        update_bytes: verdict.update_bytes,
        changed_files: verdict.changed,
        root: pack.root.to_path_buf(),
        root_index: pack.root_index,
        is_primary: pack.root_index == 0,
        missing_files: verdict.missing,
        wrong_size_files: verdict.wrong_size,
    }
}

/// A pack at the published commit: current unless a required file is
/// missing or the wrong size. Sizes the marker lacks come from the Hub at
/// that commit.
async fn same_revision(
    hub: &Hub<'_>,
    pack: &Pack<'_>,
    marker: Option<&Map<String, Value>>,
    published: &mut Published,
) -> Verdict {
    let mut required =
        inspect_required_pack_files(&pack.path, marker, published.remote_files.as_ref());
    if required.ok {
        return Verdict::plain(STATE_CURRENT);
    }
    if required.repair_bytes.is_none() && published.remote_files.is_none() {
        published.remote_files =
            query_repo_snapshot(hub, &pack.repo_id, published.remote_sha.as_deref())
                .await
                .files;
        if published.remote_files.is_some() {
            required =
                inspect_required_pack_files(&pack.path, marker, published.remote_files.as_ref());
        }
    }
    Verdict::repair(required)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        SnapshotFile, SnapshotFiles, diff_against_remote, engine_satisfies, manifest_entry,
        version_tuple,
    };

    #[test]
    fn versions_compare_as_python_tuples() {
        assert_eq!(version_tuple("3.0.0rc1"), ["3", "0", "1"]);
        assert_eq!(version_tuple("v.x"), ["0", "0"]);
        assert!(engine_satisfies(None));
        assert!(engine_satisfies(Some("")));
        assert!(engine_satisfies(Some("3.0")));
        assert!(engine_satisfies(Some("2.99.99")));
        assert!(engine_satisfies(Some("3.1")));
        assert!(engine_satisfies(Some("3.1.0")));
        assert!(!engine_satisfies(Some("3.1.0.1")));
        assert!(!engine_satisfies(Some("3.2")));
        assert!(!engine_satisfies(Some("10.0")));
        assert!(!engine_satisfies(Some(
            "3.1.100000000000000000000000000000000000000000"
        )));
    }

    #[test]
    fn manifest_keys_match_ignoring_case() {
        let manifest =
            json!({"schema": 1, "models": {"Owner/Repo": {"revision": "x"}, "Owner/List": [1]}});
        let manifest = manifest.as_object();
        assert!(manifest_entry(manifest, "owner/REPO").is_some());
        assert!(manifest_entry(manifest, "Owner/List").is_none());
        assert!(manifest_entry(manifest, "Owner/Other").is_none());
        assert!(manifest_entry(None, "Owner/Repo").is_none());
    }

    #[test]
    fn remote_diffs_use_blob_ids_then_sizes() {
        let marker = json!({"files": {
            "same.json": {"size": 3, "blob_id": "b1"},
            "moved.bin": {"size": 5, "blob_id": "b2"},
            "sized.txt": {"size": 4},
        }});
        let mut remote = SnapshotFiles::new();
        let file = |size: i64, blob: Option<&str>| SnapshotFile {
            size: Some(size),
            blob_id: blob.map(str::to_owned),
            sha256: None,
        };
        remote.insert("same.json".into(), file(3, Some("b1")));
        remote.insert("moved.bin".into(), file(5, Some("b9")));
        remote.insert("sized.txt".into(), file(4, None));
        remote.insert("new.json".into(), file(7, Some("b3")));
        assert_eq!(
            diff_against_remote(marker.as_object(), Some(&remote)),
            (
                Some(12),
                vec!["moved.bin".to_owned(), "new.json".to_owned()]
            )
        );
        remote.insert("unsized".into(), SnapshotFile::default());
        assert_eq!(
            diff_against_remote(marker.as_object(), Some(&remote)).0,
            None
        );
        assert_eq!(diff_against_remote(None, Some(&remote)), (None, Vec::new()));
    }
}
