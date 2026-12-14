//! What an update and a drafter install share (`mtplx/hf_loader.py`
//! 3827-4012): the lock files beside a pack, the staging folder a transfer
//! lands in, the swap that puts a verified staging folder in place of the
//! pack, and the checks a staged file must pass first.
//!
//! Nothing here follows a symlink when it moves or deletes: a symlink in
//! a lock, staging, backup or pack position is refused, and a tree is
//! removed with [`std::fs::remove_dir_all`], which unlinks the symlinks
//! inside instead of descending into them.
//!
//! The lock files stay after release, as Python's do: every process, Rust
//! or Python, locks the same file at a path, and that one file is what
//! serializes them. Removing it would let a process that creates a new
//! file at the path run beside one still waiting on the old file.

use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher as _, Hasher as _};
use std::io::{self, Read as _};
use std::os::unix::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha1::Sha1;
use sha2::{Digest, Sha256};

use super::required::safe_destination;
use super::{SnapshotFiles, UpdateFailure};
use crate::library::read_json_dict;
use crate::local::TRANSFER_MARKER_FILE;

/// A symlink at `path` (not followed).
pub(crate) fn is_symlink(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
}

/// Anything at `path`, a dangling symlink included (not followed).
pub(crate) fn exists_here(path: &Path) -> bool {
    path.symlink_metadata().is_ok()
}

/// A real folder at `path`, not a symlink to one.
pub(crate) fn is_real_dir(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|metadata| metadata.file_type().is_dir())
}

fn refused(message: String) -> io::Error {
    io::Error::other(message)
}

/// The folder `path` sits in and its name.
pub(crate) fn parent_and_name(path: &Path) -> io::Result<(&Path, String)> {
    match (path.parent(), path.file_name()) {
        (Some(parent), Some(name)) => Ok((parent, name.to_string_lossy().into_owned())),
        _ => Err(refused(format!(
            "not a folder inside a root: {}",
            path.display()
        ))),
    }
}

/// An exclusive `flock` on a lock file beside a pack (Python's
/// `_directory_update_lock`), taken without following a symlink. Released,
/// it is unlocked and closed; the file stays, as Python's does.
#[derive(Debug)]
pub(crate) struct DirLock {
    file: File,
}

impl DirLock {
    /// Wait for the lock at `path`, creating its file.
    pub(crate) fn acquire(path: &Path) -> io::Result<Self> {
        let file = open_lock_file(path)?;
        file.lock()?;
        Ok(Self { file })
    }

    /// The lock at `path` when nobody holds it; `None` when somebody does
    /// (Python's `LOCK_EX | LOCK_NB`).
    pub(crate) fn try_acquire(path: &Path) -> io::Result<Option<Self>> {
        let file = open_lock_file(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(Self { file })),
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(error)) => Err(error),
        }
    }
}

impl Drop for DirLock {
    fn drop(&mut self) {
        // Closing the file releases the lock too; unlock first, as Python's
        // `finally` does.
        let _ = self.file.unlock();
    }
}

/// `_open_lockfile_fd`: create or open `path` for locking, refusing a
/// symlink (also when one appears between the check and the open).
fn open_lock_file(path: &Path) -> io::Result<File> {
    if is_symlink(path) {
        return Err(refused(format!(
            "refusing to lock through symlink: {}",
            path.display()
        )));
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

/// Remove the file or folder tree at `path` without following a symlink:
/// a symlink there is refused, and one inside a tree is unlinked, not
/// descended into. Nothing there is fine.
pub(crate) fn remove_tree(path: &Path) -> io::Result<()> {
    match path.symlink_metadata() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
        Ok(metadata) if metadata.file_type().is_symlink() => Err(refused(format!(
            "refusing to remove through symlink: {}",
            path.display()
        ))),
        Ok(metadata) if metadata.is_dir() => std::fs::remove_dir_all(path),
        Ok(_) => std::fs::remove_file(path),
    }
}

/// Every regular file under `dir`, sorted, without following a symlink (a
/// symlink is neither listed nor descended into).
pub(crate) fn regular_files(dir: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => walk(&entry.path(), out),
                Ok(kind) if kind.is_file() => out.push(entry.path()),
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, &mut out);
    out.sort();
    out
}

/// `path` relative to `base` with `/` separators.
pub(crate) fn relative_posix(path: &Path, base: &Path) -> Option<String> {
    let relative = path.strip_prefix(base).ok()?;
    let parts: Vec<String> = relative
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    Some(parts.join("/"))
}

/// `_directory_has_resumable_partials`: a non-empty `.part` file (Rust's
/// partial download; Python's is `.incomplete`) anywhere under `dir`.
pub(crate) fn has_resumable_partials(dir: &Path) -> bool {
    is_real_dir(dir)
        && regular_files(dir).iter().any(|file| {
            file.to_string_lossy().ends_with(".part")
                && file
                    .symlink_metadata()
                    .is_ok_and(|metadata| metadata.len() > 0)
        })
}

/// `_hardlink_or_copy_file`: link `src` as `dst` (copy when a link cannot
/// be made), replacing what `dst` held; a symlink on either side is
/// refused.
pub(crate) fn hardlink_or_copy(src: &Path, dst: &Path) -> io::Result<()> {
    if is_symlink(src) || is_symlink(dst) {
        return Err(refused(format!(
            "refusing to stage through symlink: {} -> {}",
            src.display(),
            dst.display()
        )));
    }
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)?;
    }
    if exists_here(dst) {
        std::fs::remove_file(dst)?;
    }
    if std::fs::hard_link(src, dst).is_err() {
        std::fs::copy(src, dst)?;
    }
    Ok(())
}

/// `_recover_interrupted_directory_swap`: a swap that died after moving the
/// pack aside left only `backup`; move it back.
pub(crate) fn recover_interrupted_swap(destination: &Path, backup: &Path) -> io::Result<()> {
    if !exists_here(destination) && is_real_dir(backup) {
        std::fs::rename(backup, destination)?;
    }
    Ok(())
}

/// `_atomic_swap_directory`: the pack moves aside to `backup`, `staging`
/// takes its place, and the backup is removed; when the second rename
/// fails the pack moves back.
pub(crate) fn atomic_swap(staging: &Path, destination: &Path, backup: &Path) -> io::Result<()> {
    if is_symlink(destination) || is_symlink(staging) || is_symlink(backup) {
        return Err(refused(format!(
            "refusing atomic directory swap involving symlink: {}",
            destination.display()
        )));
    }
    let moved_old = exists_here(destination);
    if moved_old {
        remove_tree(backup)?;
        std::fs::rename(destination, backup)?;
    }
    if let Err(error) = std::fs::rename(staging, destination) {
        if moved_old && !exists_here(destination) && exists_here(backup) {
            let _ = std::fs::rename(backup, destination);
        }
        return Err(error);
    }
    if moved_old {
        let _ = remove_tree(backup);
    }
    Ok(())
}

/// A staging folder beside a pack (`_acquire_staging_dir`): the primary
/// `.<name>.<suffix>` (resumable, held through its lock file) when free,
/// else a unique sibling. Dropped without [`Staging::finish`], it is
/// removed — unless it is the primary and holds partial downloads a later
/// run resumes.
#[derive(Debug)]
pub(crate) struct Staging {
    pub(crate) dir: PathBuf,
    lock: Option<DirLock>,
    finished: bool,
}

impl Staging {
    /// Claim the staging folder for `destination`.
    pub(crate) fn acquire(destination: &Path, suffix: &str) -> io::Result<Self> {
        let (parent, name) = parent_and_name(destination)?;
        std::fs::create_dir_all(parent)?;
        let primary = parent.join(format!(".{name}.{suffix}"));
        if is_symlink(&primary) {
            return Err(refused(format!(
                "refusing to stage through symlink: {}",
                primary.display()
            )));
        }
        if let Some(lock) = DirLock::try_acquire(&parent.join(format!(".{name}.{suffix}.lock")))? {
            return Ok(Self {
                dir: primary,
                lock: Some(lock),
                finished: false,
            });
        }
        let unique = parent.join(format!(
            ".{name}.{suffix}.{}.{}",
            std::process::id(),
            random_hex()
        ));
        Ok(Self {
            dir: unique,
            lock: None,
            finished: false,
        })
    }

    /// Keep the folder for a resume only when it is the primary, its
    /// transfer marker is this transfer's (the same repository, and the
    /// revision when one is expected) and it holds partial downloads;
    /// otherwise start it empty.
    pub(crate) fn prepare(&self, repo_id: &str, revision: Option<&str>) -> io::Result<()> {
        if exists_here(&self.dir) {
            let marker = read_json_dict(&self.dir.join(TRANSFER_MARKER_FILE));
            let field = |key: &str| {
                marker
                    .as_ref()
                    .and_then(|marker| marker.get(key))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            };
            let same = field("repo_id")
                .is_some_and(|stage| stage.to_lowercase() == repo_id.to_lowercase())
                && revision.is_none_or(|revision| field("revision").as_deref() == Some(revision));
            if !self.is_primary() || !same || !has_resumable_partials(&self.dir) {
                remove_tree(&self.dir)?;
            }
        }
        std::fs::create_dir_all(&self.dir)
    }

    fn is_primary(&self) -> bool {
        self.lock.is_some()
    }

    /// The staging folder became the pack: nothing to remove.
    pub(crate) fn finish(mut self) {
        self.finished = true;
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if self.finished || (self.is_primary() && has_resumable_partials(&self.dir)) {
            return;
        }
        let _ = remove_tree(&self.dir);
    }
}

/// Twelve hex digits from the process's random hasher keys.
fn random_hex() -> String {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u128(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_nanos()),
    );
    format!("{:012x}", hasher.finish() & 0xffff_ffff_ffff)
}

/// `_is_commit_sha`: 40 hex digits.
pub(crate) fn is_commit_sha(value: &str) -> bool {
    let value = value.trim();
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// The hex digest of `header` followed by the file at `path`.
fn file_digest<D: Digest>(path: &Path, header: &[u8]) -> Option<String> {
    let mut digest = D::new();
    digest.update(header);
    let mut file = File::open(path).ok()?;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let mut hex = String::new();
    for byte in digest.finalize() {
        // Writing to a String cannot fail.
        let _ = write!(hex, "{byte:02x}");
    }
    Some(hex)
}

/// `_file_sha256`.
pub(crate) fn sha256_hex(path: &Path) -> Option<String> {
    file_digest::<Sha256>(path, b"")
}

/// `_file_git_blob_sha1`: the git blob id of the file's bytes.
pub(crate) fn git_blob_sha1(path: &Path) -> Option<String> {
    let size = path.symlink_metadata().ok()?.len();
    file_digest::<Sha1>(path, format!("blob {size}\0").as_bytes())
}

/// Whether the file at `path` is the Hub's: its size, and its LFS `sha256`
/// or (for a plain file) its git blob id. A file the Hub gives no digest
/// for counts only when `allow_unvouched` (`_landed_file_matches_repo_file`).
pub(crate) fn matches_remote(
    path: &Path,
    entry: &super::SnapshotFile,
    allow_unvouched: bool,
) -> bool {
    let Ok(metadata) = path.symlink_metadata() else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    let size = i64::try_from(metadata.len()).unwrap_or(i64::MAX);
    match entry.size {
        Some(expected) if expected != size => return false,
        None if size <= 0 => return false,
        _ => {}
    }
    if let Some(sha256) = entry.sha256.as_deref().filter(|sha| !sha.trim().is_empty()) {
        return sha256_hex(path).is_some_and(|actual| actual == sha256.trim().to_lowercase());
    }
    match entry.blob_id.as_deref().filter(|blob| is_commit_sha(blob)) {
        Some(blob) => {
            git_blob_sha1(path).is_some_and(|actual| actual == blob.trim().to_lowercase())
        }
        None => allow_unvouched,
    }
}

/// `_verify_staged_manifest_files`: every file of the snapshot landed in
/// `staging` at its size, with its `sha256` (LFS) or git blob id.
pub(crate) fn verify_staged(staging: &Path, remote: &SnapshotFiles) -> Result<(), UpdateFailure> {
    for (name, entry) in remote {
        let Some(target) = safe_destination(staging, name, false) else {
            return Err(UpdateFailure::new(format!(
                "unsafe file path in Hugging Face repo: {name}"
            )));
        };
        let fail = |message: String| Err(UpdateFailure::verify(message, name));
        let Ok(metadata) = target
            .symlink_metadata()
            .map(|metadata| (metadata.is_file(), metadata.len()))
        else {
            return fail(format!("staged download is incomplete: missing {name}"));
        };
        if !metadata.0 {
            return fail(format!("staged download is incomplete: missing {name}"));
        }
        let actual = i64::try_from(metadata.1).unwrap_or(i64::MAX);
        if let Some(expected) = entry.size.filter(|expected| *expected != actual) {
            return fail(format!(
                "staged download size mismatch for {name}: expected {expected}, got {actual}"
            ));
        }
        if let Some(sha256) = entry.sha256.as_deref().filter(|sha| !sha.is_empty()) {
            if sha256_hex(&target).is_none_or(|actual| actual != sha256.trim().to_lowercase()) {
                return fail(format!("staged download digest mismatch for {name}"));
            }
        } else if let Some(blob) = entry.blob_id.as_deref().filter(|blob| is_commit_sha(blob))
            && git_blob_sha1(&target).is_none_or(|actual| actual != blob.trim().to_lowercase())
        {
            return fail(format!(
                "staged download Git blob digest mismatch for {name}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        DirLock, Staging, atomic_swap, git_blob_sha1, has_resumable_partials, is_commit_sha,
        recover_interrupted_swap, remove_tree,
    };

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mtplx-stage-{name}-{}-{}",
            std::process::id(),
            super::random_hex()
        ));
        std::fs::create_dir_all(&dir).expect("a temp dir");
        dir
    }

    #[test]
    fn git_blob_ids_match_git() {
        let dir = temp_dir("blob");
        let file = dir.join("hello");
        std::fs::write(&file, "hello\n").expect("write");
        // `printf 'hello\n' | git hash-object --stdin`
        assert_eq!(
            git_blob_sha1(&file).as_deref(),
            Some("ce013625030ba8dba906f756967f9e9ca394464a")
        );
        assert!(is_commit_sha("ce013625030ba8dba906f756967f9e9ca394464a"));
        assert!(!is_commit_sha("ce01"));
        remove_tree(&dir).expect("clean up");
    }

    #[test]
    fn locks_exclude_and_keep_their_file() {
        use std::os::unix::fs::MetadataExt as _;

        let dir = temp_dir("lock");
        let path = dir.join(".pack.update.lock");
        let held = DirLock::acquire(&path).expect("the lock");
        let inode = std::fs::symlink_metadata(&path)
            .expect("the lock file")
            .ino();
        assert!(DirLock::try_acquire(&path).expect("a try").is_none());
        drop(held);
        let kept = std::fs::symlink_metadata(&path).expect("a released lock keeps its file");
        assert_eq!(kept.ino(), inode);
        let again = DirLock::try_acquire(&path).expect("a try");
        assert!(again.is_some(), "the released lock is free again");
        assert_eq!(
            std::fs::symlink_metadata(&path)
                .expect("the lock file")
                .ino(),
            inode,
            "the second holder locks the same file"
        );
        assert!(DirLock::try_acquire(&path).expect("a try").is_none());
        drop(again);
        DirLock::acquire(&path).expect("a blocking acquire of the free lock");
        std::fs::remove_file(&path).expect("make room for the symlink");
        std::os::unix::fs::symlink("elsewhere", &path).expect("a symlink");
        assert!(
            DirLock::acquire(&path).is_err(),
            "a symlinked lock is refused"
        );
        remove_tree(&dir).expect("clean up");
    }

    #[test]
    fn swaps_restore_and_never_follow_symlinks() {
        let dir = temp_dir("swap");
        let pack = dir.join("pack");
        let staging = dir.join(".pack.update-staging");
        let backup = dir.join(".pack.update-backup");
        std::fs::create_dir_all(&pack).expect("pack");
        std::fs::write(pack.join("old"), "old").expect("write");
        std::fs::create_dir_all(&staging).expect("staging");
        std::fs::write(staging.join("new"), "new").expect("write");
        atomic_swap(&staging, &pack, &backup).expect("the swap");
        assert!(pack.join("new").is_file() && !pack.join("old").exists());
        assert!(!backup.exists() && !staging.exists());

        // A swap killed after the move aside: the backup comes back.
        std::fs::rename(&pack, &backup).expect("move aside");
        recover_interrupted_swap(&pack, &backup).expect("recover");
        assert!(pack.join("new").is_file() && !backup.exists());

        // A symlinked tree is refused, and its target survives.
        let target = dir.join("target");
        std::fs::create_dir_all(&target).expect("target");
        std::fs::write(target.join("keep"), "keep").expect("write");
        let link = dir.join("link");
        std::os::unix::fs::symlink(&target, &link).expect("a symlink");
        assert!(remove_tree(&link).is_err());
        assert!(atomic_swap(&link, &pack, &backup).is_err());
        std::os::unix::fs::symlink(&target, pack.join("inner")).expect("a symlink");
        remove_tree(&pack).expect("remove the pack");
        assert!(
            target.join("keep").is_file(),
            "a symlink inside is not followed"
        );
        remove_tree(&dir).expect("clean up");
    }

    #[test]
    fn a_staging_folder_is_removed_unless_it_can_resume() {
        let dir = temp_dir("staging");
        let pack = dir.join("pack");
        let staging = Staging::acquire(&pack, "update-staging").expect("staging");
        staging.prepare("A/B", Some("c0ffee")).expect("prepare");
        let path = staging.dir.clone();
        assert_eq!(path, dir.join(".pack.update-staging"));
        // A second claim while the first is held gets a unique sibling.
        let other = Staging::acquire(&pack, "update-staging").expect("staging");
        assert_ne!(other.dir, path);
        drop(other);
        std::fs::write(path.join("w.safetensors.part"), "partial").expect("write");
        assert!(has_resumable_partials(&path));
        drop(staging);
        assert!(path.is_dir(), "the primary keeps its partials");
        assert!(
            dir.join(".pack.update-staging.lock").is_file(),
            "the lock file stays, as Python's"
        );
        // A different transfer starts it empty; dropped, it goes.
        let staging = Staging::acquire(&pack, "update-staging").expect("staging");
        staging.prepare("A/B", Some("other")).expect("prepare");
        assert!(!path.join("w.safetensors.part").exists());
        drop(staging);
        assert!(!path.exists());
        remove_tree(&dir).expect("clean up");
    }
}
