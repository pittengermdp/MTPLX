//! `inspect_required_pack_files` (`mtplx/hf_loader.py`): a stat of every
//! file a local pack needs — `config.json`, the indexed shards, a declared
//! MTP sidecar, out-of-index n-gram sidecars and the files its source
//! marker records — without hashing any of them.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};

use super::SnapshotFiles;
use crate::library::{
    INDEX_NAMES, NGRAM_TABLE, PAIR_FILE, configured_mtp_file, declared_ngram_sidecar_paths,
    gemma4_pair_paths, index_contains_embedded_mtp, indexed_weight_files, is_nonzero_file,
    missing_ngram_sidecar_files, mtp_sidecar_candidates, pack_declares_mtp_sidecar, read_json_dict,
    resolve_lenient,
};

/// What the inspection found: the files a repair would fetch, split into
/// missing and wrong-size (an empty weight counts as wrong-size), and their
/// total expected bytes when every one has a known size.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Required {
    /// No file needs a repair.
    pub ok: bool,
    /// Files that are not there, sorted.
    pub missing_files: Vec<String>,
    /// Files with the wrong size (or empty), sorted.
    pub wrong_size_files: Vec<String>,
    /// Every file a repair fetches, sorted.
    pub repair_files: Vec<String>,
    /// Their expected bytes, when every one is known.
    pub repair_bytes: Option<i64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reason {
    Missing,
    WrongSize,
    Empty,
}

#[derive(Debug, Clone, Copy)]
struct Issue {
    reason: Reason,
    expected: Option<i64>,
}

/// One inspection's state: the expected sizes and the issues so far.
struct Inspector<'a> {
    path: &'a Path,
    marker_files: Option<&'a Map<String, Value>>,
    remote: Option<&'a SnapshotFiles>,
    details: BTreeMap<String, Issue>,
    missing: Vec<String>,
    wrong_size: Vec<String>,
}

impl Inspector<'_> {
    /// The size the Hub listing, else the marker, records for `rel`.
    fn expected_size(&self, rel: &str) -> Option<i64> {
        if let Some(size) = self
            .remote
            .and_then(|remote| remote.get(rel))
            .and_then(|file| file.size)
        {
            return Some(size);
        }
        self.marker_files
            .and_then(|files| files.get(rel))
            .and_then(Value::as_object)
            .and_then(|entry| entry.get("size"))
            .and_then(Value::as_i64)
    }

    /// `_record_issue`: the first issue for a file wins; a later one only
    /// fills in an unknown expected size.
    fn record(&mut self, rel: &str, reason: Reason, expected: Option<i64>) {
        if let Some(issue) = self.details.get_mut(rel) {
            if issue.expected.is_none() && expected.is_some() {
                issue.expected = expected;
            }
            return;
        }
        self.details
            .insert(rel.to_owned(), Issue { reason, expected });
        if reason == Reason::Missing {
            self.missing.push(rel.to_owned());
        } else {
            self.wrong_size.push(rel.to_owned());
        }
    }

    /// `_check_file`: `rel` is a file of the expected size, and not empty
    /// when `require_nonzero`.
    fn check(&mut self, rel: &str, require_nonzero: bool) {
        let expected = self.expected_size(rel);
        let Some(target) = safe_destination(self.path, rel, true) else {
            self.record(rel, Reason::Missing, expected);
            return;
        };
        let actual = match std::fs::metadata(&target) {
            Ok(metadata) if metadata.is_file() => i64::try_from(metadata.len()).unwrap_or(i64::MAX),
            _ => {
                self.record(rel, Reason::Missing, expected);
                return;
            }
        };
        if expected.is_some_and(|expected| expected != actual) {
            self.record(rel, Reason::WrongSize, expected);
        } else if require_nonzero && actual <= 0 {
            self.record(rel, Reason::Empty, expected);
        }
    }

    /// The pack's own required files: config, indexed shards, the MTP
    /// sidecar and the n-gram tables.
    fn check_components(&mut self) {
        self.check("config.json", true);
        match indexed_weight_files(self.path) {
            Some(indexed) if indexed.is_empty() => {
                for name in INDEX_NAMES {
                    if self.path.join(name).is_file() {
                        let expected = self.expected_size(name);
                        self.record(name, Reason::WrongSize, expected);
                    }
                }
            }
            Some(indexed) => {
                let mut names: Vec<String> = indexed.into_iter().collect();
                names.sort();
                for name in names {
                    self.check(&name, true);
                }
            }
            None => {}
        }
        if pack_declares_mtp_sidecar(self.path) && !index_contains_embedded_mtp(self.path) {
            let config = read_json_dict(&self.path.join("config.json"));
            let contract = read_json_dict(&self.path.join("mtplx_runtime.json"));
            let sidecar = configured_mtp_file(contract.as_ref(), config.as_ref()).or_else(|| {
                let candidates = mtp_sidecar_candidates(self.path, contract.as_ref());
                candidates
                    .iter()
                    .find(|rel| is_nonzero_file(&self.path.join(rel)))
                    .or(candidates.first())
                    .cloned()
            });
            if let Some(sidecar) = sidecar {
                self.check(&sidecar, true);
            }
        }
        for rel in missing_ngram_sidecar_files(self.path) {
            self.check(&rel, true);
        }
        let (declared, required) = declared_ngram_sidecar_paths(self.path);
        if declared.is_some() || required {
            let primary = declared.unwrap_or_else(|| NGRAM_TABLE.to_owned());
            if self.path.join(&primary).is_file() {
                self.check(&primary, true);
            }
        }
    }

    /// An assistant-pair bundle: each half inspected on its own, its issues
    /// under the half's folder. `false` when the pair does not resolve.
    fn check_pair_halves(&mut self) -> bool {
        let Some((target, assistant)) = gemma4_pair_paths(self.path) else {
            return false;
        };
        for (key, half) in [("target_model", target), ("assistant_model", assistant)] {
            let prefix = half
                .strip_prefix(self.path)
                .map_or_else(|_| key.to_owned(), |rel| rel.to_string_lossy().into_owned());
            let sub = inspect_required_pack_files(&half, None, None);
            for (rel, issue) in sub.details {
                let rel = if prefix.is_empty() || prefix == "." {
                    rel
                } else {
                    format!("{prefix}/{rel}")
                };
                if issue.reason == Reason::Missing {
                    self.missing.push(rel.clone());
                } else {
                    self.wrong_size.push(rel.clone());
                }
                self.details.insert(rel, issue);
            }
        }
        true
    }

    /// Every file the marker records (not git plumbing), weights required
    /// to be non-empty.
    fn check_marker_files(&mut self) {
        let Some(files) = self.marker_files else {
            return;
        };
        let mut names: Vec<&String> = files.keys().collect();
        names.sort();
        for rel in names {
            if rel.trim().is_empty() || rel.starts_with('.') || rel.contains("/.") {
                continue;
            }
            let lower = rel.to_lowercase();
            let is_weight = [".safetensors", ".bin", ".gguf"]
                .iter()
                .any(|suffix| lower.ends_with(suffix));
            self.check(rel, is_weight);
        }
    }

    fn finish(self) -> Inspection {
        let repair_files: Vec<String> = self.details.keys().cloned().collect();
        let repair_bytes = if repair_files.is_empty() {
            None
        } else {
            self.details
                .values()
                .map(|issue| issue.expected.filter(|bytes| *bytes >= 0))
                .try_fold(0i64, |total, bytes| {
                    bytes.map(|bytes| total.saturating_add(bytes))
                })
        };
        let sorted_unique = |mut names: Vec<String>| {
            names.sort();
            names.dedup();
            names
        };
        Inspection {
            required: Required {
                ok: repair_files.is_empty(),
                missing_files: sorted_unique(self.missing),
                wrong_size_files: sorted_unique(self.wrong_size),
                repair_files,
                repair_bytes,
            },
            details: self.details,
        }
    }
}

/// The result and the per-file issues (a pair bundle folds its halves').
struct Inspection {
    required: Required,
    details: BTreeMap<String, Issue>,
}

/// `inspect_required_pack_files(path, marker=…, remote_files=…)`.
#[must_use]
pub fn inspect(
    path: &Path,
    marker: Option<&Map<String, Value>>,
    remote: Option<&SnapshotFiles>,
) -> Required {
    inspect_required_pack_files(path, marker, remote).required
}

fn inspect_required_pack_files(
    path: &Path,
    marker: Option<&Map<String, Value>>,
    remote: Option<&SnapshotFiles>,
) -> Inspection {
    let mut inspector = Inspector {
        path,
        marker_files: marker
            .and_then(|marker| marker.get("files"))
            .and_then(Value::as_object),
        remote,
        details: BTreeMap::new(),
        missing: Vec::new(),
        wrong_size: Vec::new(),
    };
    if !path.is_dir() {
        inspector.record("config.json", Reason::Missing, None);
        return inspector.finish();
    }
    let is_pair = path.join(PAIR_FILE).is_file();
    if is_pair && !inspector.check_pair_halves() {
        // The pair does not resolve: only its marker is reported.
        inspector.record(PAIR_FILE, Reason::Missing, None);
        return inspector.finish();
    }
    if !is_pair {
        inspector.check_components();
    }
    inspector.check_marker_files();
    inspector.finish()
}

/// `PureWindowsPath(raw).is_absolute()`, near enough: a drive with a root,
/// or a UNC prefix.
fn windows_absolute(raw: &str) -> bool {
    let bytes = raw.as_bytes();
    let separator = |byte: u8| byte == b'/' || byte == b'\\';
    (bytes.len() >= 3 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && separator(bytes[2]))
        || (bytes.len() >= 2 && separator(bytes[0]) && separator(bytes[1]))
}

/// `_safe_destination_for_repo_file`: `destination/<raw>` when `raw` is a
/// relative path without `..` that crosses no symlink (an HF-cache blob
/// symlink as the last part is allowed when `allow_hf_cache_symlinks`) and
/// whose folder resolves inside `destination`; `None` (Python raises)
/// otherwise.
pub(crate) fn safe_destination(
    destination: &Path,
    raw: &str,
    allow_hf_cache_symlinks: bool,
) -> Option<PathBuf> {
    if raw.trim().is_empty()
        || raw.starts_with('/')
        || windows_absolute(raw)
        || raw.split(['/', '\\']).any(|part| part == "..")
    {
        return None;
    }
    let parts: Vec<&str> = raw
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    let target = parts
        .iter()
        .fold(destination.to_path_buf(), |path, part| path.join(part));
    if destination.is_symlink() {
        return None;
    }
    let canonical = resolve_lenient(destination);
    let mut cursor = destination.to_path_buf();
    for (index, part) in parts.iter().enumerate() {
        cursor.push(part);
        if cursor.is_symlink() {
            let last = index + 1 == parts.len();
            if allow_hf_cache_symlinks && last && is_hf_cache_blob_symlink(&cursor, &canonical) {
                continue;
            }
            return None;
        }
    }
    let parent = resolve_lenient(target.parent()?);
    parent.strip_prefix(&canonical).ok()?;
    Some(target)
}

/// `_hf_cache_blobs_root`: the outermost `<models--…>/blobs` folder whose
/// `snapshots` holds `canonical`.
fn hf_cache_blobs_root(canonical: &Path) -> Option<PathBuf> {
    let mut found = None;
    for candidate in canonical.ancestors() {
        let Some(snapshots) = candidate.parent() else {
            continue;
        };
        if snapshots.file_name().is_none_or(|name| name != "snapshots") {
            continue;
        }
        let Some(repo_root) = snapshots.parent() else {
            continue;
        };
        if !repo_root
            .file_name()
            .is_some_and(|name| name.to_string_lossy().starts_with("models--"))
        {
            continue;
        }
        let raw_blobs = repo_root.join("blobs");
        if raw_blobs.is_symlink() {
            continue;
        }
        let blobs = resolve_lenient(&raw_blobs);
        if blobs.is_dir() {
            found = Some(blobs);
        }
    }
    found
}

/// `_is_valid_hf_cache_blob_symlink`: `link` resolves strictly inside the
/// repository cache's `blobs`.
fn is_hf_cache_blob_symlink(link: &Path, canonical: &Path) -> bool {
    let Some(blobs) = hf_cache_blobs_root(canonical) else {
        return false;
    };
    let resolved = resolve_lenient(link);
    resolved != blobs
        && resolved.strip_prefix(&blobs).is_ok_and(|rest| {
            rest.components()
                .all(|part| matches!(part, Component::Normal(_)))
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{inspect, safe_destination};

    fn temp(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mtplx-required-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create the pack");
        dir
    }

    #[test]
    fn unsafe_names_have_no_destination() {
        let dir = temp("safe");
        for raw in [
            "",
            " ",
            "/etc/passwd",
            "../x",
            "a/../b",
            "C:\\x",
            "\\\\server\\share",
        ] {
            assert_eq!(safe_destination(&dir, raw, false), None, "{raw:?}");
        }
        assert_eq!(
            safe_destination(&dir, "a/./b//c", false),
            Some(dir.join("a").join("b").join("c"))
        );
        std::os::unix::fs::symlink("/tmp", dir.join("link")).expect("make a symlink");
        assert_eq!(safe_destination(&dir, "link/x", true), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_and_wrong_size_files_are_repairs() {
        let dir = temp("repair");
        std::fs::write(dir.join("config.json"), "{}").expect("write config");
        std::fs::write(dir.join("tokenizer.json"), "toolong").expect("write tokenizer");
        let marker = json!({"files": {
            ".gitattributes": {"size": 9},
            "tokenizer.json": {"size": 2},
            "model.safetensors": {"size": 5},
        }});
        let found = inspect(&dir, marker.as_object(), None);
        assert!(!found.ok);
        assert_eq!(found.missing_files, ["model.safetensors"]);
        assert_eq!(found.wrong_size_files, ["tokenizer.json"]);
        assert_eq!(found.repair_files, ["model.safetensors", "tokenizer.json"]);
        assert_eq!(found.repair_bytes, Some(7));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_folder_needs_its_config() {
        let found = inspect(std::path::Path::new("/nonexistent/mtplx/pack"), None, None);
        assert_eq!(found.missing_files, ["config.json"]);
        assert_eq!(found.repair_bytes, None);
    }
}
