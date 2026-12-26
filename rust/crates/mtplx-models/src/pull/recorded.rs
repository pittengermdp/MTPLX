//! What earlier pulls recorded each file of a pack to be
//! (`_recorded_file_identities`, `mtplx/hf_loader.py`).
//!
//! Two markers in the pack's folder say it. [`SOURCE_MARKER_FILE`] lists
//! every file of the last finished pull. [`TRANSFER_MARKER_FILE`] is there
//! while a pull is unfinished and lists the files it has replaced since
//! (`landed`), whose identities override the source marker's.
//!
//! A pull carries over every file an earlier unfinished one landed, also a
//! file its own revision publishes differently: until it is replaced, the
//! bytes on disk are that earlier pull's and not the source marker's. A
//! return to the source marker's commit would otherwise keep them. (Python
//! carries over only the files its revision publishes the same.)

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value, json};

use super::RemoteFile;
use crate::library::read_json_dict;
use crate::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE};
use crate::updates::stage::{git_blob_sha1, is_commit_sha};

/// The digests a marker records for a file, at least one of them.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Identity {
    blob_id: Option<String>,
    sha256: Option<String>,
}

impl Identity {
    fn new(blob_id: Option<&str>, sha256: Option<&str>) -> Option<Self> {
        let known = |digest: Option<&str>| {
            digest
                .map(str::trim)
                .filter(|digest| !digest.is_empty())
                .map(str::to_owned)
        };
        let identity = Self {
            blob_id: known(blob_id),
            sha256: known(sha256).map(|sha256| sha256.to_lowercase()),
        };
        (identity.blob_id.is_some() || identity.sha256.is_some()).then_some(identity)
    }

    fn entry(&self) -> Value {
        let mut entry = Map::new();
        if let Some(blob_id) = &self.blob_id {
            entry.insert("blob_id".into(), Value::from(blob_id.clone()));
        }
        if let Some(sha256) = &self.sha256 {
            entry.insert("sha256".into(), Value::from(sha256.clone()));
        }
        Value::Object(entry)
    }
}

/// The recorded files of one pack, by their path within the repository.
#[derive(Debug, Default)]
pub(super) struct Recorded {
    /// The last finished pull's.
    finished: BTreeMap<String, Identity>,
    /// Those unfinished pulls have replaced since.
    landed: BTreeMap<String, Identity>,
}

impl Recorded {
    /// What the markers in `dest` record for `repo_id`; nothing where a
    /// marker is missing, unreadable or another repository's.
    pub(super) fn read(dest: &Path, repo_id: &str) -> Self {
        let marker = |name: &str| {
            read_json_dict(&dest.join(name)).filter(|marker| {
                marker
                    .get("repo_id")
                    .and_then(Value::as_str)
                    .is_some_and(|recorded| recorded.to_lowercase() == repo_id.to_lowercase())
            })
        };
        let finished = marker(SOURCE_MARKER_FILE)
            .map(|marker| identities(&marker))
            .unwrap_or_default();
        let landed = marker(TRANSFER_MARKER_FILE)
            .map(|marker| {
                let mut files = identities(&marker);
                // Python's first transfer markers had no `landed`: they
                // vouch for every file they list.
                if let Some(landed) = marker.get("landed") {
                    let landed = landed.as_array().map(Vec::as_slice).unwrap_or_default();
                    files.retain(|path, _| landed.iter().any(|name| name == path.as_str()));
                }
                files
            })
            .unwrap_or_default();
        Self { finished, landed }
    }

    /// Whether the plain file at `path`, which has `file`'s size, stays. A
    /// recorded file stays when the Hub still publishes what was recorded,
    /// unread: an edit of the user's is kept. One no marker names must have
    /// the published git blob id.
    pub(super) fn keeps(&self, path: &Path, file: &RemoteFile) -> bool {
        let published = file.blob_id.as_deref().map(str::trim);
        let Some(published) = published.filter(|blob_id| !blob_id.is_empty()) else {
            return true;
        };
        let recorded = self
            .landed
            .get(&file.path)
            .or_else(|| self.finished.get(&file.path));
        match recorded {
            Some(identity) => identity.blob_id.as_deref() == Some(published),
            None => {
                is_commit_sha(published)
                    && git_blob_sha1(path).is_some_and(|actual| actual == published.to_lowercase())
            }
        }
    }

    /// `file` has just replaced what the pack held at its path.
    pub(super) fn land(&mut self, file: &RemoteFile) {
        match Identity::new(file.blob_id.as_deref(), file.sha256.as_deref()) {
            Some(identity) => {
                self.landed.insert(file.path.clone(), identity);
            }
            None => {
                self.landed.remove(&file.path);
            }
        }
    }

    /// The transfer marker of an unfinished pull of `repo_id` at `revision`,
    /// in Python's shape. Its `files` are the landed ones only, so that it
    /// vouches for no partial download of Python's.
    pub(super) fn transfer_marker(&self, repo_id: &str, revision: &str) -> Value {
        let files: Map<String, Value> = self
            .landed
            .iter()
            .map(|(path, identity)| (path.clone(), identity.entry()))
            .collect();
        let landed: Vec<&String> = self.landed.keys().collect();
        json!({
            "schema": 2,
            "repo_id": repo_id,
            "revision": revision,
            "files": files,
            "landed": landed,
        })
    }
}

/// A marker's `files` that have a digest (`_recorded_marker_file_identities`).
fn identities(marker: &Map<String, Value>) -> BTreeMap<String, Identity> {
    let Some(files) = marker.get("files").and_then(Value::as_object) else {
        return BTreeMap::new();
    };
    files
        .iter()
        .filter_map(|(path, entry)| {
            let entry = entry.as_object()?;
            let digest = |key: &str| entry.get(key).and_then(Value::as_str);
            let identity = Identity::new(digest("blob_id"), digest("sha256"))?;
            Some((path.clone(), identity))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use serde_json::{Value, json};

    use super::{Recorded, RemoteFile};
    use crate::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE};

    /// A folder with these markers, removed when the guard drops.
    struct Pack(PathBuf);

    impl Pack {
        fn new(name: &str, source: &Value, transfer: &Value) -> Self {
            let dir =
                std::env::temp_dir().join(format!("mtplx-recorded-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir).expect("create the folder");
            write(&dir, SOURCE_MARKER_FILE, source);
            write(&dir, TRANSFER_MARKER_FILE, transfer);
            Self(dir)
        }
    }

    impl Drop for Pack {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write(dir: &Path, name: &str, marker: &Value) {
        std::fs::write(dir.join(name), marker.to_string()).expect("write a marker");
    }

    fn file(path: &str, blob_id: &str) -> RemoteFile {
        RemoteFile {
            path: path.to_owned(),
            size: 1,
            sha256: None,
            blob_id: Some(blob_id.to_owned()),
        }
    }

    /// The markers alone decide here: there is no such file to hash.
    fn keeps(recorded: &Recorded, path: &str, blob_id: &str) -> bool {
        recorded.keeps(Path::new("/nonexistent"), &file(path, blob_id))
    }

    #[test]
    fn a_landed_file_overrides_the_finished_pull() {
        let pack = Pack::new(
            "landed",
            &json!({"repo_id": "A/B", "files": {
                "a": {"blob_id": "a1"}, "b": {"blob_id": " b1 "}, "c": {"size": 3},
            }}),
            &json!({"repo_id": "a/b", "landed": ["a", 7], "files": {
                "a": {"blob_id": "a2"}, "b": {"blob_id": "b2"},
            }}),
        );
        let recorded = Recorded::read(&pack.0, "A/b");
        assert!(keeps(&recorded, "a", "a2") && !keeps(&recorded, "a", "a1"));
        assert!(keeps(&recorded, "b", "b1") && !keeps(&recorded, "b", "b2"));
        assert!(!keeps(&recorded, "c", "c1"), "an entry without a digest");
        assert!(!keeps(&recorded, "d", "d1"), "a file no marker names");
    }

    #[test]
    fn a_transfer_marker_without_landed_vouches_for_its_files() {
        let pack = Pack::new(
            "schema-1",
            &json!({"repo_id": "A/B", "files": {"a": {"blob_id": "a1"}}}),
            &json!({"repo_id": "A/B", "files": {"a": {"blob_id": "a2"}}}),
        );
        assert!(keeps(&Recorded::read(&pack.0, "A/B"), "a", "a2"));
        // `landed` that is no list names no file.
        write(
            &pack.0,
            TRANSFER_MARKER_FILE,
            &json!({"repo_id": "A/B", "landed": null, "files": {"a": {"blob_id": "a2"}}}),
        );
        assert!(keeps(&Recorded::read(&pack.0, "A/B"), "a", "a1"));
    }

    #[test]
    fn another_repositorys_markers_record_nothing() {
        let marker = json!({"repo_id": "A/Other", "files": {"a": {"blob_id": "a1"}}});
        let pack = Pack::new("other", &marker, &marker);
        assert!(!keeps(&Recorded::read(&pack.0, "A/B"), "a", "a1"));
    }

    #[test]
    fn a_transfer_marker_reads_back() {
        let pack = Pack::new("round-trip", &json!({}), &json!({}));
        let mut recorded = Recorded::read(&pack.0, "A/B");
        recorded.land(&file("b", "b1"));
        recorded.land(&RemoteFile {
            sha256: Some("AB".to_owned()),
            ..file("a", "a1")
        });
        recorded.land(&file("gone", "g1"));
        recorded.land(&RemoteFile {
            blob_id: None,
            ..file("gone", "")
        });
        let marker = recorded.transfer_marker("A/B", "main");
        assert_eq!(
            marker,
            json!({
                "schema": 2,
                "repo_id": "A/B",
                "revision": "main",
                "files": {"a": {"blob_id": "a1", "sha256": "ab"}, "b": {"blob_id": "b1"}},
                "landed": ["a", "b"],
            })
        );
        write(&pack.0, TRANSFER_MARKER_FILE, &marker);
        assert_eq!(Recorded::read(&pack.0, "A/B").landed, recorded.landed);
    }
}
