//! Hugging Face downloads with resume and verification (`mtplx pull`).
//!
//! A pull lists the repository's file tree, downloads every file that is
//! not already present into `root/<safe name>` behind a
//! [`TRANSFER_MARKER_FILE`], verifies each download's length and, for LFS
//! files, its `sha256`, and writes a [`SOURCE_MARKER_FILE`] when every file
//! has landed. A failed request or body retries — resuming from the `.part`
//! file — up to three attempts in all.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use futures_util::StreamExt;
use sha2::{Digest, Sha256};

use crate::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE, safe_model_name};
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
}

impl Default for PullOptions {
    fn default() -> Self {
        Self {
            endpoint: "https://huggingface.co".to_string(),
            revision: "main".to_string(),
            token: env_token(),
        }
    }
}

/// The token from `HF_TOKEN`, else `HUGGING_FACE_HUB_TOKEN`, else `None`.
fn env_token() -> Option<String> {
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
        files.push(RemoteFile {
            path: path.to_string(),
            size,
            sha256,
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
/// `ATTEMPTS` attempts, [`Error::Verify`] when a download's length or
/// `sha256` does not match, [`Error::Parse`] for a malformed tree, and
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
    let files = list_remote(&client, repo_id, options)
        .await
        .map_err(phase_only("metadata"))?;
    std::fs::create_dir_all(dest)
        .map_err(|error| io_error(dest, error))
        .map_err(phase_only("download"))?;
    let transfer = serde_json::json!({ "repo_id": repo_id, "revision": options.revision });
    write_json(&dest.join(TRANSFER_MARKER_FILE), &transfer, false)
        .map_err(phase_only("download"))?;
    let present: Vec<bool> = files.iter().map(|file| is_present(dest, file)).collect();
    let (total_bytes, present_bytes) = report_planned(&files, &present, &mut progress);
    let mut downloaded_bytes = 0u64;
    for (file, &is_here) in files.iter().zip(&present) {
        if is_here {
            continue;
        }
        let streamed = download_file(&client, repo_id, dest, file, options, &mut progress)
            .await
            .map_err(|error| PullFailure {
                phase: if matches!(error, Error::Verify { .. }) {
                    "verify"
                } else {
                    "download"
                },
                error,
                file: Some(file.path.clone()),
            })?;
        downloaded_bytes = downloaded_bytes
            .checked_add(streamed)
            .ok_or_else(|| Error::Network("downloaded byte count overflowed".to_string()))
            .map_err(phase_only("download"))?;
    }
    progress(Progress::Verifying);
    write_source_marker(dest, repo_id, &options.revision, &files).map_err(phase_only("verify"))?;
    std::fs::remove_file(dest.join(TRANSFER_MARKER_FILE))
        .map_err(|error| io_error(dest, error))
        .map_err(phase_only("verify"))?;
    progress(Progress::Done { downloaded_bytes });
    Ok(PullSummary {
        dest: dest.to_path_buf(),
        total_bytes,
        present_bytes,
        downloaded_bytes,
    })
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

/// Whether `file` has landed in `dest` at its declared size — and, for an
/// LFS file, with the declared `sha256`.
fn is_present(dest: &Path, file: &RemoteFile) -> bool {
    let path = dest.join(&file.path);
    let Ok(metadata) = std::fs::metadata(&path) else {
        return false;
    };
    if !metadata.is_file() || metadata.len() != file.size {
        return false;
    }
    match &file.sha256 {
        Some(expected) => sha256_of(&path).is_some_and(|actual| actual == *expected),
        None => true,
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

/// The `{"files": …, "repo_id": …, "revision": …}` document a finished
/// pull leaves: every file's `sha256` (LFS) or size as a string, keys
/// sorted, with a trailing newline.
fn write_source_marker(
    dest: &Path,
    repo_id: &str,
    revision: &str,
    files: &[RemoteFile],
) -> Result<()> {
    let mut sorted = BTreeMap::new();
    for file in files {
        let value = match &file.sha256 {
            Some(sha256) => sha256.clone(),
            None => file.size.to_string(),
        };
        sorted.insert(file.path.clone(), value);
    }
    let mut file_entries = serde_json::Map::new();
    for (path, value) in sorted {
        file_entries.insert(path, serde_json::Value::String(value));
    }
    let mut document = serde_json::Map::new();
    document.insert("files".to_string(), serde_json::Value::Object(file_entries));
    document.insert(
        "repo_id".to_string(),
        serde_json::Value::String(repo_id.to_string()),
    );
    document.insert(
        "revision".to_string(),
        serde_json::Value::String(revision.to_string()),
    );
    write_json(
        &dest.join(SOURCE_MARKER_FILE),
        &serde_json::Value::Object(document),
        true,
    )
}

/// `value` as compact JSON at `path`, with a trailing newline when asked.
fn write_json(path: &Path, value: &serde_json::Value, newline: bool) -> Result<()> {
    let mut text = serde_json::to_string(value).map_err(|error| Error::Io {
        path: path.display().to_string(),
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string()),
    })?;
    if newline {
        text.push('\n');
    }
    std::fs::write(path, text).map_err(|error| io_error(path, error))
}

fn io_error(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.display().to_string(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::{RemoteFile, parse_tree};
    use crate::Error;
    use serde_json::json;

    #[test]
    fn parse_tree_keeps_files_and_strips_the_lfs_prefix() {
        let tree = json!([
            { "type": "file", "path": "config.json", "size": 2 },
            { "type": "directory", "path": "sub", "size": 0 },
            { "type": "file", "path": "sub/x.bin", "size": 4, "lfs": { "oid": "sha256:abc" } },
        ]);
        let files = parse_tree(&tree).expect("the tree parses");
        assert_eq!(
            files,
            vec![
                RemoteFile {
                    path: "config.json".to_string(),
                    size: 2,
                    sha256: None,
                },
                RemoteFile {
                    path: "sub/x.bin".to_string(),
                    size: 4,
                    sha256: Some("abc".to_string()),
                },
            ]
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
