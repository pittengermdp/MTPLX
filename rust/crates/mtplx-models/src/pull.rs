//! Hugging Face downloads with resume and verification (`mtplx pull`).
//!
//! A pull first resolves the revision to its commit (the Hub's model-info
//! route, as Python's `_query_repo_snapshot`), then lists the repository's
//! file tree at that commit, downloads every file that is not already
//! present into `root/<safe name>` behind a [`TRANSFER_MARKER_FILE`] (every
//! file from the one commit), verifies each download's length and its
//! `sha256` (LFS files) or git blob id (plain files), and writes Python's
//! [`SOURCE_MARKER_FILE`] when every file has landed. When the commit cannot
//! be resolved the pull goes on at the named revision and the marker records
//! no commit, as Python's. A failed request or body retries — resuming from
//! the `.part` file — up to three attempts in all.
//!
//! An LFS file on disk is present when it hashes to the published `sha256`.
//! A plain file of the published size is judged by what the markers recorded
//! (`recorded`): it stays while the Hub publishes the blob they name, so an
//! edit of the user's survives, and is downloaded when the Hub published it
//! again. One no marker names must have the published git blob id. One that
//! is not what its marker records, but another version the repository
//! published, is no edit and is downloaded (`history`). While a pull is
//! unfinished its [`TRANSFER_MARKER_FILE`] lists the files it has replaced
//! and those it fetches, and the source marker stays the last finished
//! pull's. A `.part` of another version is discarded.
//!
//! A file named in [`PullOptions::repair_files`] is downloaded again even
//! when it is present, from its first byte, and renamed over the old copy
//! once it verifies.

pub mod events;
mod history;
mod recorded;

use std::fmt::Write as _;
use std::io::ErrorKind::{NotADirectory, NotFound};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use tokio::time::{Instant, timeout_at};

use self::recorded::Recorded;
use crate::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE, safe_model_name};
use crate::updates::stage::{git_blob_sha1, is_commit_sha};
use crate::updates::{
    HUB_TIMEOUT, Hub, PYTHON_ENGINE_VERSION, query_repo_snapshot, safe_destination,
};
use crate::{Error, Result};

/// One file the Hub's tree route lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
    /// The file's path within the repository.
    pub path: String,
    /// Its size in bytes.
    pub size: u64,
    /// Its `sha256`, for LFS files; `None` for plain files.
    pub sha256: Option<String>,
    /// Its git blob id (the tree entry's `oid`), when the Hub gives one.
    pub blob_id: Option<String>,
}

/// Where a pull reads from.
#[derive(Debug, Clone)]
pub struct PullOptions {
    /// The Hub's base URL.
    pub endpoint: String,
    /// The revision (branch, tag or commit) to pull.
    pub revision: String,
    /// The token to send as `Authorization: Bearer`, when set.
    pub token: Option<String>,
    /// Files to download again and replace even when they are present, by
    /// their path within the repository (`--repair-file`). The pull fails
    /// before it writes anything when one of them is not published.
    pub repair_files: Vec<String>,
}

impl PullOptions {
    /// Whether `file` is to be downloaded again whatever is on disk.
    fn repairs(&self, file: &RemoteFile) -> bool {
        self.repair_files.contains(&file.path)
    }
}

impl Default for PullOptions {
    fn default() -> Self {
        Self {
            endpoint: "https://huggingface.co".to_string(),
            revision: "main".to_string(),
            token: env_token(),
            repair_files: Vec::new(),
        }
    }
}

/// The token from `HF_TOKEN`, else `HUGGING_FACE_HUB_TOKEN`, else `None`.
#[must_use]
pub fn env_token() -> Option<String> {
    ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|value| !value.is_empty()))
}

/// What a pull reports as it runs.
#[derive(Debug, Clone, PartialEq)]
pub enum Progress {
    /// The plan: how many files, how many bytes in total, and how many
    /// bytes are already present.
    Planned {
        /// The number of files in the repository.
        files: usize,
        /// Their total size in bytes.
        total_bytes: u64,
        /// The bytes already present and verified.
        present_bytes: u64,
    },
    /// One file's progress: bytes on disk of its total.
    File {
        /// The file's path within the repository.
        path: String,
        /// Bytes on disk for the file, including any resumed prefix.
        done: u64,
        /// The file's total size in bytes.
        total: u64,
    },
    /// A file's request or body failed and the pull will try it again,
    /// resuming from the bytes already in its `.part` file.
    Retrying {
        /// The file's path within the repository.
        path: String,
        /// The attempt that just failed, counting from 1.
        attempt: u32,
        /// The attempts the file gets in all.
        max_attempts: u32,
        /// The bytes in the `.part` file the retry resumes from.
        byte_offset: u64,
        /// What went wrong.
        reason: String,
    },
    /// Every file has landed; the pull is writing the source marker.
    Verifying,
    /// Every file has landed and the source marker is written.
    Done {
        /// Bytes downloaded during this pull.
        downloaded_bytes: u64,
    },
}

/// Why a pull failed, with where it failed: the phase Python's failed
/// events name (`metadata`, `download` or `verify`) and the file, when one
/// was being fetched.
#[derive(Debug)]
pub struct PullFailure {
    /// The error itself.
    pub error: Error,
    /// `metadata` for the tree request, `download` for a file's request or
    /// body, `verify` for a length or `sha256` mismatch.
    pub phase: &'static str,
    /// The file being fetched, when the failure belongs to one.
    pub file: Option<String>,
}

impl PullFailure {
    /// The HTTP status the Hub answered with, when the error is one.
    #[must_use]
    pub fn http_status(&self) -> Option<u16> {
        match &self.error {
            Error::Http { status, .. } => Some(*status),
            _ => None,
        }
    }
}

/// What a finished pull landed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PullSummary {
    /// The folder the files landed in.
    pub dest: PathBuf,
    /// The total size of the repository's files in bytes.
    pub total_bytes: u64,
    /// The bytes already present and verified before the pull.
    pub present_bytes: u64,
    /// Bytes downloaded during this pull.
    pub downloaded_bytes: u64,
    /// The commit every file came from, when the Hub resolved the revision.
    pub resolved_sha: Option<String>,
}

/// The number of attempts a file's request and body get in all.
const ATTEMPTS: u32 = 3;
/// Report a file's progress at most every this many bytes.
const PROGRESS_STEP: u64 = 8 * 1024 * 1024;

/// The Hub's `GET /api/models/{repo}/tree/{revision}?recursive=true`
/// answer: its `"file"` entries, with their size and, for LFS files, their
/// `sha256`.
///
/// # Errors
///
/// [`Error::Parse`] when `tree` is not an array, an entry is malformed, or
/// a path is absolute, holds a `..` segment or a `\`.
pub fn parse_tree(tree: &serde_json::Value) -> Result<Vec<RemoteFile>> {
    let serde_json::Value::Array(items) = tree else {
        return Err(Error::Parse {
            path: "tree".to_string(),
            message: "expected a JSON array".to_string(),
        });
    };
    let mut files = Vec::new();
    for item in items {
        let serde_json::Value::Object(entry) = item else {
            return Err(Error::Parse {
                path: "tree".to_string(),
                message: "tree entry is not an object".to_string(),
            });
        };
        if entry.get("type").and_then(serde_json::Value::as_str) != Some("file") {
            continue;
        }
        let Some(path) = entry.get("path").and_then(serde_json::Value::as_str) else {
            return Err(Error::Parse {
                path: "tree".to_string(),
                message: "file entry has no path".to_string(),
            });
        };
        if path.starts_with('/')
            || path.contains('\\')
            || path.split('/').any(|segment| segment == "..")
        {
            return Err(Error::Parse {
                path: path.to_string(),
                message: "unsafe path".to_string(),
            });
        }
        let Some(size) = entry.get("size").and_then(serde_json::Value::as_u64) else {
            return Err(Error::Parse {
                path: path.to_string(),
                message: "file entry has no size".to_string(),
            });
        };
        let sha256 = entry
            .get("lfs")
            .and_then(|lfs| lfs.get("oid"))
            .and_then(serde_json::Value::as_str)
            .map(|oid| match oid.strip_prefix("sha256:") {
                Some(stripped) => stripped.to_string(),
                None => oid.to_string(),
            });
        let blob_id = entry
            .get("oid")
            .and_then(serde_json::Value::as_str)
            .filter(|oid| !oid.is_empty())
            .map(str::to_string);
        files.push(RemoteFile {
            path: path.to_string(),
            size,
            sha256,
            blob_id,
        });
    }
    Ok(files)
}

/// Pull `repo_id` into `root/<safe name>`, resuming partial files and
/// verifying every download, and report progress through `progress`.
///
/// # Errors
///
/// [`Error::Http`] when the Hub answers with an error status,
/// [`Error::Network`] when a file's request or body fails after
/// `ATTEMPTS` attempts, [`Error::Verify`] when a download's length,
/// `sha256` or git blob id does not match, [`Error::Parse`] for a malformed
/// tree, [`Error::Unpublished`] when a file to repair is not in it, and
/// [`Error::Io`] for a local read or write failure.
pub async fn pull(
    repo_id: &str,
    root: &Path,
    options: &PullOptions,
    progress: impl FnMut(Progress) + Send,
) -> Result<PathBuf> {
    let dest = root.join(safe_model_name(repo_id));
    pull_to(repo_id, &dest, options, progress)
        .await
        .map(|summary| summary.dest)
        .map_err(|failure| failure.error)
}

/// [`pull`] into an explicit folder `dest` (created with its parents), with
/// the failure's phase and file kept. A pack's optional drafter lands
/// inside the pack this way.
///
/// # Errors
///
/// A [`PullFailure`] holding one of the errors [`pull`] lists.
pub async fn pull_to(
    repo_id: &str,
    dest: &Path,
    options: &PullOptions,
    mut progress: impl FnMut(Progress) + Send,
) -> std::result::Result<PullSummary, PullFailure> {
    let phase_only = |phase: &'static str| {
        move |error: Error| PullFailure {
            error,
            phase,
            file: None,
        }
    };
    let client = reqwest::Client::builder()
        .build()
        .map_err(|error| Error::Network(error.to_string()))
        .map_err(phase_only("metadata"))?;
    // Every file comes from the commit the revision resolves to now; when
    // the Hub does not say, from the revision itself.
    let named_revision = options.revision.as_str();
    let resolved_sha = resolve_commit(repo_id, options).await;
    let pinned = PullOptions {
        revision: resolved_sha
            .clone()
            .unwrap_or_else(|| options.revision.clone()),
        ..options.clone()
    };
    let options = &pinned;
    let files = list_remote(&client, repo_id, options)
        .await
        .map_err(phase_only("metadata"))?;
    require_published(repo_id, options, &files)?;
    std::fs::create_dir_all(dest)
        .map_err(|error| io_error(dest, error))
        .map_err(phase_only("download"))?;
    let mut recorded = Recorded::read(dest, repo_id);
    write_transfer_marker(dest, &recorded.transfer_marker(repo_id, named_revision))
        .map_err(phase_only("download"))?;
    let present = find_present(repo_id, dest, &files, options, &recorded).await;
    discard_partials(dest, &files, &present, options, &mut recorded)
        .map_err(phase_only("download"))?;
    write_transfer_marker(dest, &recorded.transfer_marker(repo_id, named_revision))
        .map_err(phase_only("download"))?;
    let (total_bytes, present_bytes) = report_planned(&files, &present, &mut progress);
    let mut downloaded_bytes = 0u64;
    for (file, &is_here) in files.iter().zip(&present) {
        if is_here {
            continue;
        }
        let failed = |error: Error| PullFailure {
            phase: if matches!(error, Error::Verify { .. }) {
                "verify"
            } else {
                "download"
            },
            error,
            file: Some(file.path.clone()),
        };
        let streamed = download_file(&client, repo_id, dest, file, options, &mut progress)
            .await
            .map_err(failed)?;
        // No await since the rename: a cancelled pull has recorded the file.
        recorded.land(file);
        write_transfer_marker(dest, &recorded.transfer_marker(repo_id, named_revision))
            .map_err(phase_only("download"))?;
        downloaded_bytes = downloaded_bytes
            .checked_add(streamed)
            .ok_or_else(|| Error::Network("downloaded byte count overflowed".to_string()))
            .map_err(phase_only("download"))?;
    }
    progress(Progress::Verifying);
    let marker = SourceMarker {
        repo_id,
        revision: named_revision,
        resolved_sha: resolved_sha.as_deref(),
        files: &files,
    };
    write_source_marker(dest, &marker, unix_now()).map_err(phase_only("verify"))?;
    std::fs::remove_file(dest.join(TRANSFER_MARKER_FILE))
        .map_err(|error| io_error(dest, error))
        .map_err(phase_only("verify"))?;
    progress(Progress::Done { downloaded_bytes });
    Ok(PullSummary {
        dest: dest.to_path_buf(),
        total_bytes,
        present_bytes,
        downloaded_bytes,
        resolved_sha,
    })
}

/// The commit `options.revision` names now, from the Hub's model-info
/// route (`_query_repo_snapshot`); `None` on any failure, including no
/// answer within [`HUB_TIMEOUT`] (Python sets no limit).
async fn resolve_commit(repo_id: &str, options: &PullOptions) -> Option<String> {
    let client = reqwest::Client::builder()
        .timeout(HUB_TIMEOUT)
        .build()
        .ok()?;
    let hub = Hub {
        client: &client,
        endpoint: &options.endpoint,
        token: options.token.as_deref(),
    };
    query_repo_snapshot(&hub, repo_id, Some(&options.revision))
        .await
        .sha
}

/// The tree route's file list for `repo_id`.
async fn list_remote(
    client: &reqwest::Client,
    repo_id: &str,
    options: &PullOptions,
) -> Result<Vec<RemoteFile>> {
    let url = format!(
        "{}/api/models/{}/tree/{}?recursive=true",
        options.endpoint, repo_id, options.revision
    );
    let mut request = client.get(&url);
    if let Some(token) = &options.token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response = request
        .send()
        .await
        .map_err(|error| Error::Network(error.to_string()))?;
    let status = response.status();
    if !status.is_success() {
        return Err(Error::Http {
            url,
            status: status.as_u16(),
        });
    }
    let tree: serde_json::Value = response.json().await.map_err(|error| Error::Parse {
        path: url,
        message: error.to_string(),
    })?;
    parse_tree(&tree)
}

/// Which of `wanted` the Hub does not publish at `revision`: Python's
/// `_validate_repair_files_published` message and the first such file;
/// `None` when every one is `published`.
pub(crate) fn unpublished_files(
    repo_id: &str,
    revision: Option<&str>,
    wanted: &[String],
    published: impl Fn(&str) -> bool,
) -> Option<(String, String)> {
    let missing: Vec<&str> = wanted
        .iter()
        .map(String::as_str)
        .filter(|name| !published(name))
        .collect();
    let first = *missing.first()?;
    let note = revision.map_or_else(String::new, |revision| format!(" (revision {revision})"));
    let message = format!(
        "{repo_id}{note}: requested --repair-file target(s) are not published in the remote \
         revision: {}",
        missing.join(", ")
    );
    Some((message, first.to_owned()))
}

/// Refuse a pull that is to repair a file `files` does not list.
fn require_published(
    repo_id: &str,
    options: &PullOptions,
    files: &[RemoteFile],
) -> std::result::Result<(), PullFailure> {
    let published = |name: &str| files.iter().any(|file| file.path == name);
    let missing = unpublished_files(
        repo_id,
        Some(&options.revision),
        &options.repair_files,
        published,
    );
    match missing {
        None => Ok(()),
        Some((message, file)) => Err(PullFailure {
            error: Error::Unpublished(message),
            phase: "metadata",
            file: Some(file),
        }),
    }
}

/// Which of `files` the pack has. One to repair counts as missing. The
/// questions about its files' history share one [`HUB_TIMEOUT`].
async fn find_present(
    repo_id: &str,
    dest: &Path,
    files: &[RemoteFile],
    options: &PullOptions,
    recorded: &Recorded,
) -> Vec<bool> {
    let mut present: Vec<bool> = files
        .iter()
        .map(|file| !options.repairs(file) && is_present(dest, file, recorded))
        .collect();
    let deadline = Instant::now() + HUB_TIMEOUT;
    for (file, here) in files.iter().zip(&mut present) {
        if *here && let Some(on_disk) = differing_blob(dest, file) {
            let stale = history::was_published(repo_id, options, &file.path, &on_disk);
            *here = !timeout_at(deadline, stale).await.unwrap_or(false);
        }
    }
    present
}

/// The git blob id of the plain file on disk when it is not the published
/// one: it stayed because a marker says it was fetched.
fn differing_blob(dest: &Path, file: &RemoteFile) -> Option<String> {
    let published = file.blob_id.as_deref().filter(|blob| is_commit_sha(blob))?;
    if file.sha256.is_some() {
        return None;
    }
    git_blob_sha1(&dest.join(&file.path))
        .filter(|actual| *actual != published.trim().to_lowercase())
}

/// Remove the `.part` files earlier runs left that this pull does not go on
/// with (`_discard_superseded_transfers`), and record the files it fetches.
/// A repair starts over.
fn discard_partials(
    dest: &Path,
    files: &[RemoteFile],
    present: &[bool],
    options: &PullOptions,
    recorded: &mut Recorded,
) -> Result<()> {
    let wanted = files
        .iter()
        .zip(present)
        .filter(|(_, is_here)| !**is_here)
        .map(|(file, _)| file);
    let mut superseded = recorded.set_out(files, wanted);
    superseded.extend(options.repair_files.iter().cloned());
    for path in superseded {
        // The listing's paths are checked; one only a marker names is not.
        let target = if files.iter().any(|file| file.path == path) {
            dest.join(&path)
        } else if let Some(target) = safe_destination(dest, &path, false) {
            target
        } else {
            continue;
        };
        let part = part_path(&target);
        // The repository may publish a file of that name.
        if files.iter().any(|file| dest.join(&file.path) == part) {
            continue;
        }
        match std::fs::remove_file(&part) {
            Err(error) if !matches!(error.kind(), NotFound | NotADirectory) => {
                return Err(io_error(&part, error));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Report the plan: file count, total bytes, bytes already present. Returns
/// the total and the present bytes.
fn report_planned(
    files: &[RemoteFile],
    present: &[bool],
    progress: &mut impl FnMut(Progress),
) -> (u64, u64) {
    let mut total_bytes = 0u64;
    let mut present_bytes = 0u64;
    for (file, &is_here) in files.iter().zip(present) {
        total_bytes = total_bytes.saturating_add(file.size);
        if is_here {
            present_bytes = present_bytes.saturating_add(file.size);
        }
    }
    progress(Progress::Planned {
        files: files.len(),
        total_bytes,
        present_bytes,
    });
    (total_bytes, present_bytes)
}

/// Download one file, retrying request and body failures — resuming from
/// the `.part` file — up to `ATTEMPTS` attempts. Returns the bytes this
/// pull acquired for the file.
async fn download_file(
    client: &reqwest::Client,
    repo_id: &str,
    dest: &Path,
    file: &RemoteFile,
    options: &PullOptions,
    progress: &mut impl FnMut(Progress),
) -> Result<u64> {
    let final_path = dest.join(&file.path);
    let part_path = part_path(&final_path);
    let mut last_error = String::new();
    for attempt in 1..=ATTEMPTS {
        match try_download(
            client,
            repo_id,
            &final_path,
            &part_path,
            file,
            options,
            progress,
        )
        .await
        {
            Ok(streamed) => return Ok(streamed),
            Err(error) => {
                // A verification failure or an HTTP status will not fix
                // itself on a retry; a request or body failure resumes.
                if matches!(error, Error::Verify { .. } | Error::Http { .. }) {
                    return Err(error);
                }
                last_error = error.to_string();
                if attempt < ATTEMPTS {
                    progress(Progress::Retrying {
                        path: file.path.clone(),
                        attempt,
                        max_attempts: ATTEMPTS,
                        byte_offset: std::fs::metadata(&part_path)
                            .map_or(0, |metadata| metadata.len()),
                        reason: last_error.clone(),
                    });
                }
            }
        }
    }
    Err(Error::Network(format!(
        "{repo_id}/{}: giving up after {ATTEMPTS} attempts: {last_error}",
        file.path
    )))
}

/// One download attempt: fetch `file` into `part_path`, verify it, and
/// rename it to `final_path`. Returns the bytes this attempt's `.part`
/// lacked at its start.
async fn try_download(
    client: &reqwest::Client,
    repo_id: &str,
    final_path: &Path,
    part_path: &Path,
    file: &RemoteFile,
    options: &PullOptions,
    progress: &mut impl FnMut(Progress),
) -> Result<u64> {
    if let Some(parent) = final_path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
    }
    let start_len = std::fs::metadata(part_path).map_or(0, |metadata| metadata.len());
    let response = fetch_response(client, repo_id, file, options, start_len).await?;
    // A 206 continues the `.part`; anything else starts it over.
    let appending = response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    // Hash the resumed prefix before the writer can truncate it away.
    let mut hasher = if file.sha256.is_some() {
        let mut hasher = Sha256::new();
        if appending && start_len > 0 {
            hash_prefix(part_path, start_len, &mut hasher)?;
        }
        Some(hasher)
    } else {
        None
    };
    let mut writer = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .append(appending)
        .truncate(!appending)
        .open(part_path)
        .map_err(|error| io_error(part_path, error))?;
    // A restart truncates the `.part`, so its old length is not progress.
    let mut done = if appending { start_len } else { 0 };
    stream_body(
        response,
        &mut writer,
        &mut hasher,
        part_path,
        file,
        &mut done,
        progress,
    )
    .await?;
    drop(writer);
    let actual_len = std::fs::metadata(part_path)
        .map(|metadata| metadata.len())
        .map_err(|error| io_error(part_path, error))?;
    if actual_len != file.size {
        return Err(Error::Verify {
            path: final_path.display().to_string(),
            message: format!("expected {} bytes, got {actual_len}", file.size),
        });
    }
    if let Some(expected) = &file.sha256 {
        let actual = hasher.map_or_else(String::new, |hasher| hex_encode(&hasher.finalize()));
        if actual != *expected {
            let _ = std::fs::remove_file(part_path);
            return Err(Error::Verify {
                path: final_path.display().to_string(),
                message: "sha256 mismatch".to_string(),
            });
        }
    } else if let Some(blob) = file.blob_id.as_deref().filter(|blob| is_commit_sha(blob))
        && git_blob_sha1(part_path).is_none_or(|actual| actual != blob.trim().to_lowercase())
    {
        let _ = std::fs::remove_file(part_path);
        return Err(Error::Verify {
            path: final_path.display().to_string(),
            message: "git blob digest mismatch".to_string(),
        });
    }
    std::fs::rename(part_path, final_path).map_err(|error| io_error(part_path, error))?;
    Ok(file.size.saturating_sub(start_len))
}

/// The resolve response for `file`: a `Range: bytes=<start_len>-` request
/// when the `.part` is shorter than the file, a bearer token when set.
async fn fetch_response(
    client: &reqwest::Client,
    repo_id: &str,
    file: &RemoteFile,
    options: &PullOptions,
    start_len: u64,
) -> Result<reqwest::Response> {
    let resuming = start_len > 0 && start_len < file.size;
    let url = format!(
        "{}/{}/resolve/{}/{}",
        options.endpoint, repo_id, options.revision, file.path
    );
    let mut request = client.get(&url);
    if resuming {
        request = request.header("Range", format!("bytes={start_len}-"));
    }
    if let Some(token) = &options.token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response = request
        .send()
        .await
        .map_err(|error| Error::Network(error.to_string()))?;
    let status = response.status();
    if !status.is_success() {
        return Err(Error::Http {
            url,
            status: status.as_u16(),
        });
    }
    Ok(response)
}

/// Stream `response`'s body into `writer`, hashing every chunk and
/// reporting `File` at most every [`PROGRESS_STEP`] bytes and once at the
/// end. `done` counts the bytes on disk, the resumed prefix included.
async fn stream_body(
    response: reqwest::Response,
    writer: &mut std::fs::File,
    hasher: &mut Option<Sha256>,
    part_path: &Path,
    file: &RemoteFile,
    done: &mut u64,
    progress: &mut impl FnMut(Progress),
) -> Result<()> {
    let mut stream = response.bytes_stream();
    let mut last_reported = *done;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|error| Error::Network(error.to_string()))?;
        writer
            .write_all(&chunk)
            .map_err(|error| io_error(part_path, error))?;
        if let Some(hasher) = hasher.as_mut() {
            hasher.update(&chunk);
        }
        *done = done.saturating_add(chunk.len() as u64);
        if done.saturating_sub(last_reported) >= PROGRESS_STEP {
            progress(Progress::File {
                path: file.path.clone(),
                done: *done,
                total: file.size,
            });
            last_reported = *done;
        }
    }
    progress(Progress::File {
        path: file.path.clone(),
        done: *done,
        total: file.size,
    });
    Ok(())
}

/// The `.part` name of `final_path`: its name with `.part` appended.
fn part_path(final_path: &Path) -> PathBuf {
    let mut part = final_path.as_os_str().to_os_string();
    part.push(".part");
    PathBuf::from(part)
}

/// Whether `dest` holds `file` at its declared size and, for an LFS file,
/// with the declared `sha256`; a plain file as [`Recorded::keeps`] judges it.
fn is_present(dest: &Path, file: &RemoteFile, recorded: &Recorded) -> bool {
    let path = dest.join(&file.path);
    let Ok(metadata) = std::fs::metadata(&path) else {
        return false;
    };
    if !metadata.is_file() || metadata.len() != file.size {
        return false;
    }
    match &file.sha256 {
        Some(expected) => sha256_of(&path).is_some_and(|actual| actual == *expected),
        None => recorded.keeps(&path, file),
    }
}

/// The sha256 of the first `len` bytes of `path`, fed into `hasher`.
fn hash_prefix(path: &Path, len: u64, hasher: &mut Sha256) -> Result<()> {
    let file = std::fs::File::open(path).map_err(|error| io_error(path, error))?;
    let mut reader = file.take(len);
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|error| io_error(path, error))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(())
}

/// The sha256 of the whole file at `path`, hex-encoded; `None` when it
/// cannot be read.
fn sha256_of(path: &Path) -> Option<String> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Some(hex_encode(&hasher.finalize()))
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        // Writing to a String cannot fail.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// What a finished pull records in its [`SOURCE_MARKER_FILE`].
#[derive(Debug, Clone, Copy)]
pub struct SourceMarker<'a> {
    /// The repository pulled.
    pub repo_id: &'a str,
    /// The revision asked for (a branch, tag or commit).
    pub revision: &'a str,
    /// The commit every file came from, when the Hub resolved it.
    pub resolved_sha: Option<&'a str>,
    /// The files pulled.
    pub files: &'a [RemoteFile],
}

impl SourceMarker<'_> {
    /// Python's `_write_source_marker` payload at `now` (Unix seconds):
    /// `repo_id` and `revision`, and with a commit also `resolved_sha`,
    /// `pulled_at`, `engine_version` and (when there are files) `files`,
    /// each `{size, blob_id, sha256}` with only the known keys.
    #[must_use]
    pub fn payload(&self, now: u64) -> serde_json::Value {
        use serde_json::Value;
        let mut payload = serde_json::Map::new();
        payload.insert("repo_id".into(), Value::from(self.repo_id));
        payload.insert("revision".into(), Value::from(self.revision));
        if let Some(sha) = self.resolved_sha.filter(|sha| !sha.is_empty()) {
            payload.insert("resolved_sha".into(), Value::from(sha));
            payload.insert("pulled_at".into(), Value::from(utc_timestamp(now)));
            payload.insert("engine_version".into(), Value::from(PYTHON_ENGINE_VERSION));
            let mut files = serde_json::Map::new();
            for file in self.files {
                let mut entry = serde_json::Map::new();
                entry.insert("size".into(), Value::from(file.size));
                if let Some(blob_id) = &file.blob_id {
                    entry.insert("blob_id".into(), Value::from(blob_id.clone()));
                }
                if let Some(sha256) = &file.sha256 {
                    entry.insert("sha256".into(), Value::from(sha256.clone()));
                }
                files.insert(file.path.clone(), Value::Object(entry));
            }
            if !files.is_empty() {
                payload.insert("files".into(), Value::Object(files));
            }
        }
        Value::Object(payload)
    }
}

/// The seconds since the Unix epoch.
fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// `time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(secs))`.
#[must_use]
pub fn utc_timestamp(secs: u64) -> String {
    let (days, rest) = (secs / 86_400, secs % 86_400);
    // Howard Hinnant's civil-from-days, for days after 1970-01-01.
    let shifted = days + 719_468;
    let era = shifted / 146_097;
    let day_of_era = shifted % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// Python's `json.dumps(payload, sort_keys=True) + "\n"` of the marker.
fn write_source_marker(dest: &Path, marker: &SourceMarker<'_>, now: u64) -> Result<()> {
    let path = dest.join(SOURCE_MARKER_FILE);
    let mut text = crate::pyjson::compact(&marker.payload(now));
    text.push('\n');
    std::fs::write(&path, text).map_err(|error| io_error(&path, error))
}

/// Replace the transfer marker in `dest` with `marker` in one step
/// (`_write_json_atomic`): a torn one would lose which files landed.
fn write_transfer_marker(dest: &Path, marker: &serde_json::Value) -> Result<()> {
    let path = dest.join(TRANSFER_MARKER_FILE);
    let temporary = dest.join(format!(
        ".{TRANSFER_MARKER_FILE}.{}.tmp",
        std::process::id()
    ));
    let mut text = crate::pyjson::compact(marker);
    text.push('\n');
    std::fs::write(&temporary, text)
        .and_then(|()| std::fs::rename(&temporary, &path))
        .map_err(|error| {
            let _ = std::fs::remove_file(&temporary);
            io_error(&path, error)
        })
}

fn io_error(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.display().to_string(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::{RemoteFile, SourceMarker, parse_tree, utc_timestamp};
    use crate::Error;
    use serde_json::json;

    #[test]
    fn parse_tree_keeps_files_and_strips_the_lfs_prefix() {
        let tree = json!([
            { "type": "file", "path": "config.json", "size": 2, "oid": "b1" },
            { "type": "directory", "path": "sub", "size": 0 },
            { "type": "file", "path": "sub/x.bin", "size": 4, "oid": "", "lfs": { "oid": "sha256:abc" } },
        ]);
        let files = parse_tree(&tree).expect("the tree parses");
        assert_eq!(
            files,
            vec![
                RemoteFile {
                    path: "config.json".to_string(),
                    size: 2,
                    sha256: None,
                    blob_id: Some("b1".to_string()),
                },
                RemoteFile {
                    path: "sub/x.bin".to_string(),
                    size: 4,
                    sha256: Some("abc".to_string()),
                    blob_id: None,
                },
            ]
        );
    }

    #[test]
    fn timestamps_match_strftime_on_gmtime() {
        assert_eq!(utc_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_timestamp(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(utc_timestamp(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(utc_timestamp(4_107_542_399), "2100-02-28T23:59:59Z");
    }

    #[test]
    fn the_marker_records_a_commit_only_when_known() {
        let files = [RemoteFile {
            path: "w.safetensors".to_string(),
            size: 3,
            sha256: Some("s".to_string()),
            blob_id: Some("b".to_string()),
        }];
        let marker = SourceMarker {
            repo_id: "A/B",
            revision: "main",
            resolved_sha: None,
            files: &files,
        };
        assert_eq!(
            crate::pyjson::compact(&marker.payload(0)),
            r#"{"repo_id": "A/B", "revision": "main"}"#
        );
        let pinned = SourceMarker {
            resolved_sha: Some("c0ffee"),
            ..marker
        };
        assert_eq!(
            crate::pyjson::compact(&pinned.payload(0)),
            concat!(
                r#"{"engine_version": "3.1.0", "files": {"w.safetensors": "#,
                r#"{"blob_id": "b", "sha256": "s", "size": 3}}, "pulled_at": "1970-01-01T00:00:00Z", "#,
                r#""repo_id": "A/B", "resolved_sha": "c0ffee", "revision": "main"}"#
            )
        );
    }

    #[test]
    fn parse_tree_rejects_unsafe_shapes() {
        assert!(matches!(parse_tree(&json!({})), Err(Error::Parse { .. })));
        for path in ["../x", "/etc/passwd", "a\\b", "sub/../../x"] {
            let tree = json!([
                { "type": "file", "path": path, "size": 1 },
            ]);
            match parse_tree(&tree) {
                Err(Error::Parse {
                    path: reported,
                    message,
                }) => {
                    assert_eq!(reported, path);
                    assert_eq!(message, "unsafe path");
                }
                other => panic!("expected Error::Parse for {path:?}, got {other:?}"),
            }
        }
    }
}
