//! `pull_optional_component` (`mtplx/hf_loader.py:4014-4240`): an optional
//! drafter pulled into its folder inside a pack, staged and swapped in as a
//! whole so an interrupted install never leaves a config without weights.
//!
//! The drafter stages in `<pack>/.<subdir>.staging` (files the installed
//! drafter already has, readable and at the Hub's size and digest, are hard
//! links), and
//! under both the pack's `.<name>.update.lock` and the drafter's
//! `<pack>/.<subdir>.lock` the staged folder is verified and swapped in
//! through `<pack>/.<subdir>.backup`. The trunk's files are never touched.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use super::required::safe_destination;
use super::stage::{
    DirLock, Staging, atomic_swap, exists_here, hardlink_or_copy, is_commit_sha, is_symlink,
    matches_remote, parent_and_name, recover_interrupted_swap, verify_staged,
};
use super::{HUB_TIMEOUT, Hub, SnapshotFiles, UpdateFailure, query_repo_snapshot};
use crate::drafter::{has_valid_config, has_valid_weights, is_healthy_to_seed};
use crate::pull::events::{Events, Transfer};
use crate::pull::{PullOptions, PullSummary, pull_to};

/// The drafter to install and where it goes.
#[derive(Debug, Clone, Copy)]
pub struct ComponentRequest<'a> {
    /// The drafter's repository.
    pub repo_id: &'a str,
    /// Its folder inside the pack (see [`component_destination`]).
    pub destination: &'a Path,
    /// The Hub's base URL, without a trailing `/`.
    pub endpoint: &'a str,
    /// The Hub token, when set.
    pub token: Option<&'a str>,
    /// The revision to install (the registry pins a commit).
    pub revision: Option<&'a str>,
}

/// `_safe_destination_for_repo_file(pack, subdir)`: `<pack>/<subdir>`
/// when `subdir` stays inside the pack and crosses no symlink.
///
/// # Errors
///
/// `"unsafe file path in Hugging Face repo: {subdir}"` otherwise.
pub fn component_destination(pack: &Path, subdir: &str) -> Result<PathBuf, UpdateFailure> {
    safe_destination(pack, subdir, false).ok_or_else(|| {
        UpdateFailure::new(format!("unsafe file path in Hugging Face repo: {subdir}"))
    })
}

/// The lock and backup paths beside the drafter's folder, and the pack's
/// own update lock.
struct Beside {
    backup: PathBuf,
    lock: PathBuf,
    trunk_lock: PathBuf,
}

impl Beside {
    fn of(destination: &Path) -> Result<Self, UpdateFailure> {
        if is_symlink(destination) {
            return Err(UpdateFailure::new(format!(
                "refusing to write optional drafter through symlink: {}",
                destination.display()
            )));
        }
        let (pack, name) =
            parent_and_name(destination).map_err(|error| UpdateFailure::io(&error))?;
        let (root, pack_name) = parent_and_name(pack).map_err(|error| UpdateFailure::io(&error))?;
        let beside = Self {
            backup: pack.join(format!(".{name}.backup")),
            lock: pack.join(format!(".{name}.lock")),
            trunk_lock: root.join(format!(".{pack_name}.update.lock")),
        };
        if is_symlink(&beside.backup) || is_symlink(&beside.lock) {
            return Err(UpdateFailure::new(format!(
                "refusing to stage optional drafter through symlink: {}",
                beside.backup.display()
            )));
        }
        if pack.exists() {
            let _held =
                DirLock::acquire(&beside.lock).map_err(|error| UpdateFailure::io(&error))?;
            recover_interrupted_swap(destination, &beside.backup)
                .map_err(|error| UpdateFailure::io(&error))?;
        }
        Ok(beside)
    }
}

/// `pull_optional_component`: sync the drafter `request.repo_id` into
/// `request.destination` through a staged download, streaming Python's
/// drafter events (`start` or `resume`, `progress`, and `complete` once it
/// is in place) through `progress`. The result is Python's dict:
/// `repo_id`, `path`, `revision`, `resolved_sha`, `resumed_existing`,
/// `started_size_bytes`, `size_bytes`, `delta_bytes`.
///
/// # Errors
///
/// An [`UpdateFailure`]: a symlink where the drafter, its backup or lock
/// belong, the pull's failure, or a staged drafter that does not verify
/// or whose `config.json` or weights are not readable. The installed
/// drafter, if any, is then as it was.
pub async fn pull_optional_component(
    request: &ComponentRequest<'_>,
    progress: &mut (impl FnMut(Value) + Send),
) -> Result<Map<String, Value>, UpdateFailure> {
    let destination = request.destination;
    let beside = Beside::of(destination)?;
    let remote = snapshot(request).await;
    let revision = match request.revision {
        Some(revision) if is_commit_sha(revision) => Some(revision.to_owned()),
        other => remote.sha.clone().or(other.map(str::to_owned)),
    };
    let files = remote.files.as_ref().filter(|files| !files.is_empty());
    let staging =
        Staging::acquire(destination, "staging").map_err(|error| UpdateFailure::io(&error))?;
    staging
        .prepare(request.repo_id, revision.as_deref())
        .map_err(|error| UpdateFailure::io(&error))?;
    if let Some(files) = files {
        drop_unverified(&staging.dir, files)?;
        seed(destination, &staging.dir, files)?;
    }
    let options = PullOptions {
        endpoint: request.endpoint.to_owned(),
        revision: revision.clone().unwrap_or_else(|| "main".to_owned()),
        token: request.token.map(str::to_owned),
        repair_files: Vec::new(),
    };
    let mut events = Events::new(Transfer::Drafter, request.repo_id, destination);
    let mut deferred = Vec::new();
    let summary = pull_to(request.repo_id, &staging.dir, &options, |step| {
        for event in events.on_progress(step) {
            if event.get("event").and_then(Value::as_str) == Some("complete") {
                deferred.push(event);
            } else {
                progress(event);
            }
        }
    })
    .await
    .map_err(|failure| UpdateFailure::from_pull(request.repo_id, &failure))?;
    swap_in(request.repo_id, destination, &staging.dir, &beside, files)?;
    staging.finish();
    for event in deferred {
        progress(event);
    }
    Ok(result(request, &summary))
}

async fn snapshot(request: &ComponentRequest<'_>) -> super::Snapshot {
    let Ok(client) = reqwest::Client::builder().timeout(HUB_TIMEOUT).build() else {
        return super::Snapshot::default();
    };
    let hub = Hub {
        client: &client,
        endpoint: request.endpoint,
        token: request.token,
    };
    query_repo_snapshot(&hub, request.repo_id, request.revision).await
}

/// Remove the files an earlier attempt left in `staging` that are not the
/// Hub's, so the pull fetches them again: it takes a file without an LFS
/// digest at its size alone.
fn drop_unverified(staging: &Path, files: &SnapshotFiles) -> Result<(), UpdateFailure> {
    for (name, entry) in files {
        let Some(staged) = safe_destination(staging, name, false) else {
            return Err(UpdateFailure::new(format!(
                "unsafe file path in Hugging Face repo: {name}"
            )));
        };
        if staged.is_file() && !matches_remote(&staged, entry, true) {
            std::fs::remove_file(&staged).map_err(|error| UpdateFailure::io(&error))?;
        }
    }
    Ok(())
}

/// Link the installed drafter's files that are the Hub's (size and digest;
/// a file the Hub gives no digest for is fetched again) and readable into
/// `staging`.
fn seed(destination: &Path, staging: &Path, files: &SnapshotFiles) -> Result<(), UpdateFailure> {
    if !destination.is_dir() {
        return Ok(());
    }
    for (name, entry) in files {
        let source = safe_destination(destination, name, false);
        let target = safe_destination(staging, name, false);
        let (Some(source), Some(target)) = (source, target) else {
            return Err(UpdateFailure::new(format!(
                "unsafe file path in Hugging Face repo: {name}"
            )));
        };
        if !exists_here(&target)
            && matches_remote(&source, entry, false)
            && is_healthy_to_seed(destination, name)
        {
            hardlink_or_copy(&source, &target).map_err(|error| UpdateFailure::io(&error))?;
        }
    }
    Ok(())
}

/// Under the pack's and the drafter's locks: undo a half-done swap, verify
/// the staged drafter and swap it in.
fn swap_in(
    repo_id: &str,
    destination: &Path,
    staging: &Path,
    beside: &Beside,
    files: Option<&SnapshotFiles>,
) -> Result<(), UpdateFailure> {
    let _trunk = DirLock::acquire(&beside.trunk_lock).map_err(|error| UpdateFailure::io(&error))?;
    let _held = DirLock::acquire(&beside.lock).map_err(|error| UpdateFailure::io(&error))?;
    recover_interrupted_swap(destination, &beside.backup)
        .map_err(|error| UpdateFailure::io(&error))?;
    if let Some(files) = files {
        verify_staged(staging, files)?;
    }
    if !has_valid_config(staging) || !has_valid_weights(staging) {
        return Err(UpdateFailure {
            phase: "verify",
            ..UpdateFailure::new(format!(
                "downloaded optional drafter {repo_id} is incomplete or corrupt: invalid \
                 config.json or .safetensors weight file"
            ))
        });
    }
    atomic_swap(staging, destination, &beside.backup).map_err(|error| UpdateFailure::io(&error))
}

fn result(request: &ComponentRequest<'_>, summary: &PullSummary) -> Map<String, Value> {
    let started = summary.present_bytes;
    let size = summary.total_bytes;
    let mut map = Map::new();
    map.insert("repo_id".into(), Value::from(request.repo_id));
    map.insert(
        "path".into(),
        Value::from(request.destination.display().to_string()),
    );
    map.insert("revision".into(), request.revision.into());
    map.insert("resolved_sha".into(), summary.resolved_sha.clone().into());
    map.insert("resumed_existing".into(), Value::Bool(started > 0));
    map.insert("started_size_bytes".into(), Value::from(started));
    map.insert("size_bytes".into(), Value::from(size));
    map.insert(
        "delta_bytes".into(),
        Value::from(size.saturating_sub(started)),
    );
    map
}
