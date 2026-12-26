//! `update_cached_model` (`mtplx/model_updates.py:832-1130`): sync one
//! installed pack to its published revision without ever leaving it half
//! updated.
//!
//! The update stages the new revision beside the pack in
//! `.<name>.update-staging`: unchanged files are hard links to the pack's
//! own, changed and new files download into the staging folder only, and
//! the live pack is never written. Under the `.<name>.update.lock` swap
//! lock the staged pack is verified (every file's size and digest, the
//! required files, completeness), and only then the pack moves aside to
//! `.<name>.update-backup`, the staging folder takes its place and the
//! backup goes. Any failure before the swap leaves the pack as it was;
//! a swap that died half way is undone by the next run.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use super::required::safe_destination;
use super::stage::{
    DirLock, Staging, atomic_swap, exists_here, hardlink_or_copy, is_commit_sha, is_real_dir,
    is_symlink, matches_remote, parent_and_name, recover_interrupted_swap, regular_files,
    relative_posix, remove_tree, verify_staged,
};
use super::{
    HUB_TIMEOUT, Hub, PYTHON_ENGINE_VERSION, Snapshot, SnapshotFiles, cached_pack_repo_id,
    diff_against_remote, engine_satisfies, inspect_required_pack_files, manifest_entry,
    query_repo_snapshot, read_source_marker,
};
use crate::library::{
    cached_model_is_complete, read_json_dict, repo_folder_identity_ok, resolve_lenient,
};
use crate::local::{
    SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE, expand_user, model_root, safe_model_name,
};
use crate::pull::events::{
    Events, Transfer, directory_size, failure_detail, sanitize, stale_transients,
};
use crate::pull::{PullFailure, PullOptions, PullSummary, pull_to, unpublished_files};

/// `STALE_SUFFIX`: a file an interrupted update set aside.
const STALE_SUFFIX: &str = ".stale";
/// The optional drafters that live inside a pack and survive its update.
const SIDECARS: [&str; 2] = ["drafter", "block_drafter"];

/// The pack to update and where its new revision comes from.
#[derive(Debug, Clone, Copy)]
pub struct UpdateRequest<'a> {
    /// The repository (`Owner/Name`).
    pub repo_id: &'a str,
    /// The installed pack (see [`update_destination`]); absent, the update
    /// is a plain pull into it.
    pub destination: &'a Path,
    /// The Hub's base URL, without a trailing `/`.
    pub endpoint: &'a str,
    /// The Hub token, when set.
    pub token: Option<&'a str>,
    /// The revision the models manifest publishes; `None` for the Hub's
    /// default branch.
    pub revision: Option<&'a str>,
    /// Files to download again even when the installed copy looks right
    /// (`--repair-file`), by their path within the repository.
    pub repair_files: &'a [String],
}

/// Why an update (or a drafter install) failed, with Python's
/// `pull_error_metadata`: the phase (`metadata`, `download` or `verify`),
/// the file being fetched and the Hub's HTTP status, when known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateFailure {
    /// What went wrong, as Python words it (sanitized).
    pub message: String,
    /// `metadata`, `download` or `verify`.
    pub phase: &'static str,
    /// The file the failure belongs to, when one.
    pub file: Option<String>,
    /// The Hub's answer, when the failure is one.
    pub http_status: Option<u16>,
}

impl UpdateFailure {
    /// A failure outside a transfer: Python's default phase, `download`.
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            phase: "download",
            file: None,
            http_status: None,
        }
    }

    /// A staged file that did not verify.
    pub(crate) fn verify(message: impl Into<String>, file: &str) -> Self {
        Self {
            message: message.into(),
            phase: "verify",
            file: Some(sanitize(file)),
            http_status: None,
        }
    }

    /// A pull of `repo_id` that failed, worded as `_classify_pull_error`.
    pub(crate) fn from_pull(repo_id: &str, failure: &PullFailure) -> Self {
        let http_status = failure.http_status();
        Self {
            message: failure_detail(repo_id, http_status, &failure.error.to_string()),
            phase: failure.phase,
            file: failure.file.as_deref().map(sanitize),
            http_status,
        }
    }

    pub(crate) fn io(error: &std::io::Error) -> Self {
        Self::new(sanitize(&error.to_string()))
    }
}

impl std::fmt::Display for UpdateFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for UpdateFailure {}

/// The revision the models manifest publishes for `repo_id` (`None` when
/// it names none), or Python's refusal when the entry needs a newer engine.
///
/// # Errors
///
/// `"{repo} requires MTPLX >= {min} (this is {version}); update MTPLX first."`
pub fn update_target_revision(
    repo_id: &str,
    manifest: Option<&Map<String, Value>>,
) -> Result<Option<String>, UpdateFailure> {
    let Some(entry) = manifest_entry(manifest, repo_id) else {
        return Ok(None);
    };
    let min = entry.get("min_engine_version");
    if !engine_satisfies(min.and_then(Value::as_str)) {
        let min = match min {
            Some(Value::String(text)) => text.clone(),
            Some(other) => other.to_string(),
            None => "None".to_owned(),
        };
        return Err(UpdateFailure::new(format!(
            "{repo_id} requires MTPLX >= {min} (this is {PYTHON_ENGINE_VERSION}); update MTPLX first."
        )));
    }
    Ok(entry
        .get("revision")
        .and_then(Value::as_str)
        .filter(|revision| !revision.is_empty())
        .map(str::to_owned))
}

/// The pack an update of `repo_id` replaces (the first half of Python's
/// `update_cached_model`), after undoing a swap an earlier run left half
/// done.
///
/// With `installed` (`--installed-path`) it is that folder, which must be
/// a real folder directly inside the download root whose pack is
/// `repo_id`. Without, it is `<root>/<Owner--Name>`, or — when that is
/// missing or empty — the bare `<root>/<Name>` a forge build uses, when
/// that exists and is not another build of the pack.
///
/// # Errors
///
/// Python's refusals: a symlinked pack, lock or backup path, a path outside
/// the download root, a missing folder, or a pack of another repository.
pub fn update_destination(
    repo_id: &str,
    cache_dir: Option<&Path>,
    installed: Option<&Path>,
) -> Result<PathBuf, UpdateFailure> {
    let root = model_root(cache_dir.filter(|path| !path.as_os_str().is_empty()));
    let cache_root = resolve_lenient(&root);
    match installed {
        Some(installed) => installed_destination(repo_id, &cache_root, installed),
        None => default_destination(repo_id, &root, &cache_root),
    }
}

fn installed_destination(
    repo_id: &str,
    cache_root: &Path,
    installed: &Path,
) -> Result<PathBuf, UpdateFailure> {
    let expanded = expand_user(installed);
    let destination = if expanded.is_absolute() {
        expanded
    } else {
        std::env::current_dir()
            .map_err(|error| UpdateFailure::io(&error))?
            .join(expanded)
    };
    if is_symlink(&destination) {
        return Err(UpdateFailure::new(format!(
            "refusing to update through top-level symlink: {}",
            destination.display()
        )));
    }
    let resolved = resolve_lenient(&destination);
    if resolved.parent() != Some(cache_root) {
        return Err(UpdateFailure::new(format!(
            "update path must be a directory directly inside {} (resolved to {})",
            cache_root.display(),
            resolved.display()
        )));
    }
    guard_and_recover(&destination, cache_root)?;
    if !destination.is_dir() {
        return Err(UpdateFailure::new(format!(
            "installed model path does not exist: {}",
            destination.display()
        )));
    }
    let installed_repo = cached_pack_repo_id(&destination);
    if installed_repo.is_none_or(|installed| installed.to_lowercase() != repo_id.to_lowercase()) {
        return Err(UpdateFailure::new(format!(
            "installed model path {} does not match {repo_id}",
            destination.display()
        )));
    }
    Ok(destination)
}

fn default_destination(
    repo_id: &str,
    root: &Path,
    cache_root: &Path,
) -> Result<PathBuf, UpdateFailure> {
    let name = safe_model_name(repo_id);
    let mut destination = root.join(&name);
    let populated = std::fs::read_dir(&destination)
        .is_ok_and(|mut entries| entries.next().is_some())
        || is_real_dir(&cache_root.join(format!(".{name}.update-backup")));
    if !populated {
        // An empty canonical folder counts as absent: a forge-built pack
        // under its bare name is the one to update, not a second copy.
        let bare_name = name.rsplit("--").next().unwrap_or(&name);
        let bare = cache_root.join(bare_name);
        let backup = cache_root.join(format!(".{bare_name}.update-backup"));
        let existing = if bare.exists() {
            Some(&bare)
        } else {
            is_real_dir(&backup).then_some(&backup)
        };
        if existing.is_some_and(|existing| repo_folder_identity_ok(existing, repo_id)) {
            destination = bare;
        }
    }
    if is_symlink(&destination) {
        return Err(UpdateFailure::new(format!(
            "refusing to update through top-level symlink: {}",
            destination.display()
        )));
    }
    guard_and_recover(&destination, cache_root)?;
    Ok(destination)
}

/// Refuse a symlinked backup or lock path, then undo a swap an earlier run
/// left half done, under the swap lock.
fn guard_and_recover(destination: &Path, cache_root: &Path) -> Result<(), UpdateFailure> {
    let (_, name) = parent_and_name(destination).map_err(|error| UpdateFailure::io(&error))?;
    let backup = cache_root.join(format!(".{name}.update-backup"));
    let lock = cache_root.join(format!(".{name}.update.lock"));
    if is_symlink(&backup) || is_symlink(&lock) {
        return Err(UpdateFailure::new(format!(
            "refusing to stage model update through symlink: {}",
            backup.display()
        )));
    }
    if cache_root.is_dir() {
        let _held = DirLock::acquire(&lock).map_err(|error| UpdateFailure::io(&error))?;
        recover_interrupted_swap(destination, &backup)
            .map_err(|error| UpdateFailure::io(&error))?;
    }
    Ok(())
}

/// The paths an update keeps beside its pack.
struct Beside {
    backup: PathBuf,
    lock: PathBuf,
}

impl Beside {
    /// `.<name>.update-backup` and `.<name>.update.lock` beside
    /// `destination`, refusing symlinks there and at the pack and its
    /// staging folder.
    fn of(destination: &Path) -> Result<Self, UpdateFailure> {
        let (parent, name) =
            parent_and_name(destination).map_err(|error| UpdateFailure::io(&error))?;
        if is_symlink(destination) {
            return Err(UpdateFailure::new(format!(
                "refusing to update through top-level symlink: {}",
                destination.display()
            )));
        }
        let beside = Self {
            backup: parent.join(format!(".{name}.update-backup")),
            lock: parent.join(format!(".{name}.update.lock")),
        };
        if is_symlink(&beside.backup) || is_symlink(&beside.lock) {
            return Err(UpdateFailure::new(format!(
                "refusing to stage model update through symlink: {}",
                beside.backup.display()
            )));
        }
        let staging = parent.join(format!(".{name}.update-staging"));
        if is_symlink(&staging) {
            return Err(UpdateFailure::new(format!(
                "refusing to stage model update through symlink: {}",
                staging.display()
            )));
        }
        if parent.is_dir() {
            let _held =
                DirLock::acquire(&beside.lock).map_err(|error| UpdateFailure::io(&error))?;
            recover_interrupted_swap(destination, &beside.backup)
                .map_err(|error| UpdateFailure::io(&error))?;
        }
        Ok(beside)
    }
}

/// `update_cached_model`: sync the pack at `request.destination` to
/// `request.revision` (the Hub's default branch when `None`) through a
/// staged delta download, streaming Python's pull events (`path` the pack,
/// `complete` only once the new revision is in place) through `progress`.
/// The result is Python's `pull_model` dict (without `validation`), its
/// `path` the pack.
///
/// # Errors
///
/// An [`UpdateFailure`]: a refusal (a symlink where the pack, its staging,
/// backup or lock belong), the pull's failure, or a staged pack that does
/// not verify. The installed pack is then as it was.
pub async fn update_cached_model(
    request: &UpdateRequest<'_>,
    progress: &mut (impl FnMut(Value) + Send),
) -> Result<Map<String, Value>, UpdateFailure> {
    let destination = request.destination;
    let beside = Beside::of(destination)?;
    if !exists_here(destination) {
        return fresh_pull(request, progress).await;
    }
    recover_stale_copies(destination);
    let marker = read_source_marker(destination);
    let snapshot = snapshot(request).await;
    let remote = snapshot.files.as_ref().filter(|files| !files.is_empty());
    check_repairs(request, snapshot.sha.as_deref(), remote)?;
    let plan = SeedPlan::new(request, marker.as_ref(), remote)?;
    let revision = request.revision.map(str::to_owned).or(snapshot.sha.clone());
    let staging = Staging::acquire(destination, "update-staging")
        .map_err(|error| UpdateFailure::io(&error))?;
    staging
        .prepare(request.repo_id, revision.as_deref())
        .map_err(|error| UpdateFailure::io(&error))?;
    plan.seed(destination, &staging.dir)?;
    let mut deferred = Vec::new();
    let summary = pull_staged(
        request,
        &staging.dir,
        revision.as_deref().unwrap_or("main"),
        progress,
        &mut deferred,
    )
    .await?;
    if request.revision.is_none() {
        unpin_marker_revision(&staging.dir);
    }
    swap_in(request.repo_id, destination, &staging.dir, &beside, remote)?;
    staging.finish();
    for event in deferred {
        progress(event);
    }
    Ok(result(request, &summary))
}

/// `_query_repo_snapshot(repo, revision)`; no answer on any failure.
async fn snapshot(request: &UpdateRequest<'_>) -> Snapshot {
    let Ok(client) = reqwest::Client::builder().timeout(HUB_TIMEOUT).build() else {
        return Snapshot::default();
    };
    let hub = Hub {
        client: &client,
        endpoint: request.endpoint,
        token: request.token,
    };
    query_repo_snapshot(&hub, request.repo_id, request.revision).await
}

/// Refuse to repair a file the snapshot (at `sha`) does not list, or any
/// file when the Hub gave no listing, before anything is staged.
fn check_repairs(
    request: &UpdateRequest<'_>,
    sha: Option<&str>,
    remote: Option<&SnapshotFiles>,
) -> Result<(), UpdateFailure> {
    let (repo_id, repairs) = (request.repo_id, request.repair_files);
    let Some(first) = repairs.first() else {
        return Ok(());
    };
    let refusal = match remote {
        None => Some((
            format!(
                "{repo_id}: cannot verify --repair-file target(s) ({}): remote revision file \
                 listing is unavailable",
                repairs.join(", ")
            ),
            first.clone(),
        )),
        Some(remote) => unpublished_files(repo_id, request.revision.or(sha), repairs, |name| {
            remote.contains_key(name)
        }),
    };
    match refusal {
        None => Ok(()),
        Some((message, file)) => Err(UpdateFailure {
            message: sanitize(&message),
            phase: "metadata",
            file: Some(sanitize(&file)),
            http_status: None,
        }),
    }
}

fn pull_options(request: &UpdateRequest<'_>, revision: &str) -> PullOptions {
    PullOptions {
        endpoint: request.endpoint.to_owned(),
        revision: revision.to_owned(),
        token: request.token.map(str::to_owned),
        repair_files: request.repair_files.to_vec(),
    }
}

/// No pack installed yet: Python's `pull_model(force_sync=True)` straight
/// into the destination, its events as they come.
async fn fresh_pull(
    request: &UpdateRequest<'_>,
    progress: &mut (impl FnMut(Value) + Send),
) -> Result<Map<String, Value>, UpdateFailure> {
    let options = pull_options(request, request.revision.unwrap_or("main"));
    let mut events = Events::new(Transfer::Sync, request.repo_id, request.destination);
    let summary = pull_to(request.repo_id, request.destination, &options, |step| {
        for event in events.on_progress(step) {
            progress(event);
        }
    })
    .await
    .map_err(|failure| UpdateFailure::from_pull(request.repo_id, &failure))?;
    if request.revision.is_none() {
        unpin_marker_revision(request.destination);
    }
    Ok(result(request, &summary))
}

/// A pull the manifest pinned no revision for records `"revision": null`
/// in its marker, as Python's `pull_model(revision=None)`; the port's pull
/// names the commit it fetched (the update pins it so the staged files are
/// the snapshot's). Best effort: a marker left naming the commit is still
/// a true record. The marker is the pull's own file, never a link into the
/// live pack (markers are not seeded).
fn unpin_marker_revision(pack: &Path) {
    let path = pack.join(SOURCE_MARKER_FILE);
    let Some(mut marker) = read_json_dict(&path) else {
        return;
    };
    marker.insert("revision".into(), Value::Null);
    let mut text = crate::pyjson::compact(&Value::Object(marker));
    text.push('\n');
    let temporary = pack.join(format!(".{SOURCE_MARKER_FILE}.{}.tmp", std::process::id()));
    if std::fs::write(&temporary, text).is_err() || std::fs::rename(&temporary, &path).is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
}

/// The pull into `staging` (`_rewritten_progress`): events name the pack,
/// not the staging folder, and `complete` waits in `deferred` for the swap.
async fn pull_staged(
    request: &UpdateRequest<'_>,
    staging: &Path,
    revision: &str,
    progress: &mut (impl FnMut(Value) + Send),
    deferred: &mut Vec<Value>,
) -> Result<PullSummary, UpdateFailure> {
    let options = pull_options(request, revision);
    let mut events = Events::new(Transfer::Sync, request.repo_id, staging);
    let staged = staging.display().to_string();
    let destination = request.destination.display().to_string();
    pull_to(request.repo_id, staging, &options, |step| {
        for mut event in events.on_progress(step) {
            if event.get("path").and_then(Value::as_str) == Some(staged.as_str()) {
                event["path"] = Value::from(destination.clone());
            }
            if event.get("event").and_then(Value::as_str) == Some("complete") {
                deferred.push(event);
            } else {
                progress(event);
            }
        }
    })
    .await
    .map_err(|failure| UpdateFailure::from_pull(request.repo_id, &failure))
}

/// Under the swap lock: undo a half-done swap, carry the live pack's
/// optional drafters over, verify the staged pack and swap it in.
fn swap_in(
    repo_id: &str,
    destination: &Path,
    staging: &Path,
    beside: &Beside,
    remote: Option<&SnapshotFiles>,
) -> Result<(), UpdateFailure> {
    let _held = DirLock::acquire(&beside.lock).map_err(|error| UpdateFailure::io(&error))?;
    recover_interrupted_swap(destination, &beside.backup)
        .map_err(|error| UpdateFailure::io(&error))?;
    carry_sidecars(destination, staging, remote)?;
    if let Some(remote) = remote {
        verify_staged(staging, remote)?;
    }
    let marker = read_source_marker(staging);
    let required = inspect_required_pack_files(staging, marker.as_ref(), remote);
    if !cached_model_is_complete(staging) || !required.ok {
        return Err(UpdateFailure::new(format!(
            "{repo_id}: the update did not produce a complete model; the previously installed \
             files were preserved"
        )));
    }
    atomic_swap(staging, destination, &beside.backup).map_err(|error| UpdateFailure::io(&error))
}

/// The live pack's optional drafter folders the revision does not ship
/// (installed beside the trunk, perhaps while the update ran) replace the
/// staged copies, so the swap never drops them.
fn carry_sidecars(
    destination: &Path,
    staging: &Path,
    remote: Option<&SnapshotFiles>,
) -> Result<(), UpdateFailure> {
    for sidecar in SIDECARS {
        let live = destination.join(sidecar);
        if !is_real_dir(&live) {
            continue;
        }
        let prefix = format!("{sidecar}/");
        if remote.is_some_and(|remote| remote.keys().any(|name| name.starts_with(&prefix))) {
            continue;
        }
        let _ = remove_tree(&staging.join(sidecar));
        for file in regular_files(&live) {
            if is_lock_file(&file) {
                continue;
            }
            let Some(relative) = relative_posix(&file, destination) else {
                continue;
            };
            let target = staged_path(staging, &relative)?;
            hardlink_or_copy(&file, &target).map_err(|error| UpdateFailure::io(&error))?;
        }
    }
    Ok(())
}

/// A hidden `.<name>.lock` file.
fn is_lock_file(path: &Path) -> bool {
    path.file_name()
        .map(|name| name.to_string_lossy())
        .is_some_and(|name| name.starts_with('.') && name.ends_with(".lock"))
}

/// `staging/<relative>`, refusing a path that would leave it.
fn staged_path(staging: &Path, relative: &str) -> Result<PathBuf, UpdateFailure> {
    safe_destination(staging, relative, false).ok_or_else(|| {
        UpdateFailure::new(format!("unsafe file path in Hugging Face repo: {relative}"))
    })
}

/// What the staging folder starts with: the pack's files the new revision
/// keeps unchanged.
struct SeedPlan<'a> {
    repo_id: &'a str,
    /// The pack's marker.
    marker: Option<&'a Map<String, Value>>,
    /// The files the revision changed, and those to repair.
    changed: BTreeSet<String>,
    recorded: BTreeSet<String>,
    remote: Option<&'a SnapshotFiles>,
}

impl<'a> SeedPlan<'a> {
    fn new(
        request: &UpdateRequest<'a>,
        marker: Option<&'a Map<String, Value>>,
        remote: Option<&'a SnapshotFiles>,
    ) -> Result<Self, UpdateFailure> {
        let recorded: BTreeSet<String> = marker
            .and_then(|marker| marker.get("files"))
            .and_then(Value::as_object)
            .map(|files| files.keys().cloned().collect())
            .unwrap_or_default();
        if let Some(remote) = remote {
            for name in remote.keys() {
                staged_path(request.destination, name)?;
            }
        }
        let mut changed: BTreeSet<String> = request.repair_files.iter().cloned().collect();
        if remote.is_some() && !recorded.is_empty() {
            changed.extend(diff_against_remote(marker, remote).1);
        }
        Ok(Self {
            repo_id: request.repo_id,
            marker,
            changed,
            recorded,
            remote,
        })
    }

    /// Whether the pack's file at `relative` starts the staging folder.
    fn keeps(&self, file: &Path, relative: &str) -> bool {
        if is_lock_file(file)
            || relative == SOURCE_MARKER_FILE
            || relative == TRANSFER_MARKER_FILE
            || [".incomplete", STALE_SUFFIX, ".aria2", ".part"]
                .iter()
                .any(|suffix| relative.ends_with(suffix))
            || self.changed.contains(relative)
        {
            return false;
        }
        let Some(remote) = self.remote else {
            return true;
        };
        match remote.get(relative) {
            // A file the old revision had and the new one dropped.
            None => !self.recorded.contains(relative),
            // No recorded identity: a plain file must still be the Hub's
            // (the pull would replace it).
            Some(entry) if !self.recorded.contains(relative) && entry.sha256.is_none() => {
                entry
                    .blob_id
                    .as_deref()
                    .is_none_or(|blob| !is_commit_sha(blob))
                    || matches_remote(file, entry, false)
            }
            Some(_) => true,
        }
    }

    /// Link the kept files into `staging` (never the markers, partials or
    /// lock files: the pull writes those, and must not write through a
    /// link into the live pack), with a marker of its own that records them
    /// as the pack's does. Without it the pull would replace a file the user
    /// edited; with it the staged pack fails its check, as in Python.
    fn seed(&self, destination: &Path, staging: &Path) -> Result<(), UpdateFailure> {
        let entries = self
            .marker
            .and_then(|marker| marker.get("files"))
            .and_then(Value::as_object);
        let mut seeded = Map::new();
        for file in regular_files(destination) {
            let Some(relative) = relative_posix(&file, destination) else {
                continue;
            };
            if !self.keeps(&file, &relative) {
                continue;
            }
            let target = staged_path(staging, &relative)?;
            if !exists_here(&target) {
                hardlink_or_copy(&file, &target).map_err(|error| UpdateFailure::io(&error))?;
            }
            let entry = entries.and_then(|entries| entries.get(&relative));
            if let Some(entry) = entry.filter(|entry| entry.is_object()) {
                seeded.insert(relative, entry.clone());
            }
        }
        let Some(marker) = self.marker.filter(|_| !seeded.is_empty()) else {
            return Ok(());
        };
        let mut marker = marker.clone();
        marker.insert("repo_id".into(), Value::from(self.repo_id));
        marker.insert("files".into(), Value::Object(seeded));
        let mut text = crate::pyjson::compact(&Value::Object(marker));
        text.push('\n');
        std::fs::write(staging.join(SOURCE_MARKER_FILE), text)
            .map_err(|error| UpdateFailure::io(&error))
    }
}

/// Python's `pull_model` result for the update, `path` the pack.
fn result(request: &UpdateRequest<'_>, summary: &PullSummary) -> Map<String, Value> {
    let destination = request.destination;
    let (stale_bytes, stale_files) = stale_transients(destination);
    let mut map = Map::new();
    map.insert("repo_id".into(), Value::from(request.repo_id));
    map.insert(
        "path".into(),
        Value::from(destination.display().to_string()),
    );
    map.insert(
        "cache_dir".into(),
        destination
            .parent()
            .map_or(Value::Null, |root| Value::from(root.display().to_string())),
    );
    map.insert("revision".into(), request.revision.into());
    map.insert("resolved_sha".into(), summary.resolved_sha.clone().into());
    map.insert("reused_existing".into(), Value::Bool(false));
    map.insert(
        "resumed_existing".into(),
        Value::Bool(summary.present_bytes > 0),
    );
    map.insert(
        "started_size_bytes".into(),
        Value::from(summary.present_bytes),
    );
    map.insert("size_bytes".into(), Value::from(summary.total_bytes));
    map.insert(
        "disk_bytes".into(),
        Value::from(directory_size(destination)),
    );
    map.insert("stale_bytes".into(), Value::from(stale_bytes));
    map.insert("stale_files".into(), Value::from(stale_files));
    map
}

/// `_restore_stale_copies`: rename each set-aside copy back over its
/// original, then scrub the restored files from the pack's transfer
/// marker.
fn restore_stale_copies(destination: &Path, asides: &[(PathBuf, PathBuf)]) {
    let mut restored = Vec::new();
    for (original, aside) in asides {
        if exists_here(aside) && std::fs::rename(aside, original).is_ok() {
            let relative = relative_posix(original, destination).unwrap_or_else(|| {
                original
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_default()
            });
            restored.push(relative);
        }
    }
    if !restored.is_empty() {
        scrub_transfer_marker_for_restored(destination, &restored);
    }
}

/// `_recover_stale_copies`: undo the set-asides of an update killed before
/// it could roll back. A `<name>.stale` whose original is missing is that
/// original and is renamed back; one whose original is present again is
/// superseded and removed. Only regular files are touched.
pub fn recover_stale_copies(destination: &Path) {
    let mut asides = Vec::new();
    for aside in regular_files(destination) {
        let name = aside
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let Some(original_name) = name.strip_suffix(STALE_SUFFIX) else {
            continue;
        };
        let original = aside.with_file_name(original_name);
        if original.exists() {
            let _ = std::fs::remove_file(&aside);
        } else {
            asides.push((original, aside));
        }
    }
    restore_stale_copies(destination, &asides);
}

/// `scrub_transfer_marker_for_restored`: the restored files leave the
/// transfer marker's `files` (unless a partial of theirs is waiting) and
/// `landed`; a marker left with neither is removed.
fn scrub_transfer_marker_for_restored(destination: &Path, restored: &[String]) {
    let path = destination.join(TRANSFER_MARKER_FILE);
    let Some(mut payload) = read_json_dict(&path) else {
        return;
    };
    let restored: BTreeSet<&str> = restored
        .iter()
        .map(String::as_str)
        .filter(|relative| !relative.trim().is_empty())
        .collect();
    if restored.is_empty() {
        return;
    }
    let mut files = payload
        .get("files")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let landed: BTreeSet<String> = payload
        .get("landed")
        .and_then(Value::as_array)
        .map(|landed| {
            landed
                .iter()
                .filter_map(Value::as_str)
                .filter(|relative| !restored.contains(relative))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    for relative in &restored {
        let waiting = safe_destination(destination, relative, false).is_some_and(|target| {
            let mut partial = target.into_os_string();
            partial.push(".part");
            PathBuf::from(partial).is_file()
        });
        if !waiting {
            files.remove(*relative);
        }
    }
    if files.is_empty() && landed.is_empty() {
        let _ = std::fs::remove_file(&path);
        return;
    }
    payload.insert("schema".into(), Value::from(2));
    payload.insert("files".into(), Value::Object(files));
    payload.insert(
        "landed".into(),
        Value::Array(landed.into_iter().map(Value::from).collect()),
    );
    let temporary = destination.join(format!(
        ".{TRANSFER_MARKER_FILE}.{}.tmp",
        std::process::id()
    ));
    let mut text = crate::pyjson::compact(&Value::Object(payload));
    text.push('\n');
    if std::fs::write(&temporary, text).is_ok() && std::fs::rename(&temporary, &path).is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
}

#[cfg(test)]
mod tests {
    use super::{TRANSFER_MARKER_FILE, recover_stale_copies, update_target_revision};
    use serde_json::json;

    #[test]
    fn stale_copies_come_back_or_go() {
        let dir = std::env::temp_dir().join(format!("mtplx-apply-stale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).expect("a pack");
        std::fs::write(dir.join("w.safetensors.stale"), "old").expect("write");
        std::fs::write(dir.join("sub/t.json"), "new").expect("write");
        std::fs::write(dir.join("sub/t.json.stale"), "old").expect("write");
        std::fs::write(
            dir.join(TRANSFER_MARKER_FILE),
            r#"{"files": {"w.safetensors": {"size": 3}}, "landed": ["w.safetensors"]}"#,
        )
        .expect("write");
        recover_stale_copies(&dir);
        assert_eq!(
            std::fs::read_to_string(dir.join("w.safetensors")).expect("read"),
            "old"
        );
        assert!(!dir.join("w.safetensors.stale").exists());
        assert_eq!(
            std::fs::read_to_string(dir.join("sub/t.json")).expect("read"),
            "new"
        );
        assert!(!dir.join("sub/t.json.stale").exists());
        assert!(
            !dir.join(TRANSFER_MARKER_FILE).exists(),
            "a marker that vouched only for the restored file goes"
        );
        std::fs::remove_dir_all(&dir).expect("clean up");
    }

    #[test]
    fn the_manifest_names_the_revision_and_the_engine() {
        let manifest = json!({"models": {
            "Owner/Pinned": {"revision": "c0ffee"},
            "Owner/Future": {"revision": "c0ffee", "min_engine_version": "9.1.0"},
        }});
        let manifest = manifest.as_object();
        assert_eq!(
            update_target_revision("Owner/Pinned", manifest).expect("an entry"),
            Some("c0ffee".to_owned())
        );
        assert_eq!(
            update_target_revision("Owner/Other", manifest).expect("no entry"),
            None
        );
        assert_eq!(
            update_target_revision("Owner/Future", manifest)
                .expect_err("a newer engine")
                .message,
            "Owner/Future requires MTPLX >= 9.1.0 (this is 3.1.0); update MTPLX first."
        );
    }
}
