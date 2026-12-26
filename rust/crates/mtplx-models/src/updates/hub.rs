//! `_query_repo_snapshot` (`mtplx/hf_loader.py`): one Hub call that answers
//! a repository's commit and every file's size, blob id and LFS `sha256`.
//!
//! The request is `huggingface_hub`'s `model_info(files_metadata=True)`:
//! `GET {endpoint}/api/models/{repo}` (or `.../revision/{revision}`, the
//! revision percent-encoded) with `?blobs=true`. Any failure — the network,
//! an error status, a body `ModelInfo` would not take — is "no answer", as
//! Python's `(None, None)`.
//!
//! [`commits`] and [`file_version`] ask for a repository's history, which
//! Python does not.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde_json::{Map, Value, json};

/// One file of a snapshot: what the Hub said about it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SnapshotFile {
    /// Its size in bytes.
    pub size: Option<i64>,
    /// Its git blob id (`blobId`).
    pub blob_id: Option<String>,
    /// Its LFS `sha256`, for LFS files.
    pub sha256: Option<String>,
}

/// A snapshot's files by path.
pub type SnapshotFiles = BTreeMap<String, SnapshotFile>;

/// What `_query_repo_snapshot` answers: the commit and the files, each
/// `None` when unknown (the files also when the listing is empty).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Snapshot {
    /// The commit the revision resolves to.
    pub sha: Option<String>,
    /// Every file of that commit.
    pub files: Option<SnapshotFiles>,
}

/// Where Hub calls go and with which credential.
#[derive(Debug, Clone)]
pub struct Hub<'a> {
    /// The HTTP client (its timeout applies).
    pub client: &'a reqwest::Client,
    /// The Hub's base URL, without a trailing `/`.
    pub endpoint: &'a str,
    /// The token sent as `Authorization: Bearer`, when set.
    pub token: Option<&'a str>,
}

/// `urllib.parse.quote(text, safe="")`.
pub(crate) fn quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || b"_.-~".contains(&byte) {
            out.push(char::from(byte));
        } else {
            // Writing to a String cannot fail.
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

/// The model-info URL for `repo_id` at `revision` (the default branch
/// when `None`), with `?blobs=true`.
fn model_info_url(endpoint: &str, repo_id: &str, revision: Option<&str>) -> String {
    match revision {
        None => format!("{endpoint}/api/models/{repo_id}?blobs=true"),
        Some(revision) => format!(
            "{endpoint}/api/models/{repo_id}/revision/{}?blobs=true",
            quote(revision)
        ),
    }
}

/// `_query_repo_snapshot(repo_id, revision=revision)`. With a token the Hub
/// refuses (401 or 403), the call is repeated anonymously
/// (`_call_hub_with_anonymous_fallback`).
pub async fn query_repo_snapshot(hub: &Hub<'_>, repo_id: &str, revision: Option<&str>) -> Snapshot {
    let url = model_info_url(hub.endpoint, repo_id, revision);
    ask(hub, || hub.client.get(&url))
        .await
        .and_then(|body| parse_model_info(&body))
        .unwrap_or_default()
}

/// The commits of `repo_id` up to `revision`, newest first; `None` when the
/// Hub does not say.
pub(crate) async fn commits(hub: &Hub<'_>, repo_id: &str, revision: &str) -> Option<Vec<String>> {
    let url = format!(
        "{}/api/models/{repo_id}/commits/{}?limit=1000",
        hub.endpoint,
        quote(revision)
    );
    let body = ask(hub, || hub.client.get(&url)).await?;
    body.as_array()?
        .iter()
        .map(|commit| commit.get("id")?.as_str().map(str::to_owned))
        .collect()
}

/// A file as one commit has it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FileVersion {
    /// Its git blob id.
    pub(crate) blob_id: String,
    /// The commit that last changed it.
    pub(crate) commit: String,
}

/// `path` as `commit` of `repo_id` has it; `None` when that commit does not
/// have the file or the Hub does not say.
pub(crate) async fn file_version(
    hub: &Hub<'_>,
    repo_id: &str,
    commit: &str,
    path: &str,
) -> Option<FileVersion> {
    let url = format!(
        "{}/api/models/{repo_id}/paths-info/{}",
        hub.endpoint,
        quote(commit)
    );
    let wanted = json!({ "paths": [path], "expand": true });
    let body = ask(hub, || hub.client.post(&url).json(&wanted)).await?;
    let file = body
        .as_array()?
        .iter()
        .find(|entry| entry["type"] == "file" && entry["path"] == path)?;
    Some(FileVersion {
        blob_id: file["oid"].as_str()?.to_owned(),
        commit: file["lastCommit"]["id"].as_str()?.to_owned(),
    })
}

/// The Hub's answer to `request`, sent again without the token when the Hub
/// refuses it (401 or 403); `None` on any failure.
async fn ask(hub: &Hub<'_>, request: impl Fn() -> reqwest::RequestBuilder) -> Option<Value> {
    match fetch(request(), hub.token).await {
        Err(Some(401 | 403)) if hub.token.is_some() => fetch(request(), None).await.ok(),
        other => other.ok(),
    }
}

/// The body of a 2xx answer as JSON; `Err(Some(status))` for an error
/// status, `Err(None)` for anything else.
async fn fetch(
    mut request: reqwest::RequestBuilder,
    token: Option<&str>,
) -> Result<Value, Option<u16>> {
    if let Some(token) = token {
        request = request.header("Authorization", format!("Bearer {token}"));
    }
    let response = request.send().await.map_err(|_| None)?;
    let status = response.status();
    if !status.is_success() {
        return Err(Some(status.as_u16()));
    }
    response.json::<Value>().await.map_err(|_| None)
}

/// `ModelInfo(**data)` and the snapshot `_query_repo_snapshot` builds from
/// it; `None` where `ModelInfo` raises (no `id`, a sibling without
/// `rfilename`, an `lfs` without `size`, `sha256` and `pointerSize`).
fn parse_model_info(data: &Value) -> Option<Snapshot> {
    let info = data.as_object()?;
    info.get("id")?;
    // Python iterates whatever `siblings` is: an empty object or string is
    // no siblings, anything else but a list raises.
    let siblings: &[Value] = match info.get("siblings") {
        None | Some(Value::Null) => &[],
        Some(Value::Array(items)) => items,
        Some(Value::Object(map)) if map.is_empty() => &[],
        Some(Value::String(text)) if text.is_empty() => &[],
        Some(_) => return None,
    };
    let mut files = SnapshotFiles::new();
    for sibling in siblings {
        let sibling = sibling.as_object()?;
        let name = sibling.get("rfilename")?;
        let lfs = match lfs_info(sibling) {
            Lfs::Absent => None,
            Lfs::Present(lfs) => Some(lfs),
            Lfs::Invalid => return None,
        };
        let Some(name) = name.as_str().filter(|name| !name.trim().is_empty()) else {
            continue;
        };
        let text = |value: Option<&Value>| {
            value
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        files.insert(
            name.to_owned(),
            SnapshotFile {
                size: sibling.get("size").and_then(Value::as_i64),
                blob_id: text(sibling.get("blobId")),
                sha256: text(lfs.and_then(|lfs| lfs.get("sha256"))),
            },
        );
    }
    let sha = info
        .get("sha")
        .and_then(Value::as_str)
        .filter(|sha| !sha.is_empty())
        .map(str::to_owned);
    Some(Snapshot {
        sha,
        files: (!files.is_empty()).then_some(files),
    })
}

/// A sibling's `lfs`, as `ModelInfo` reads it.
enum Lfs<'a> {
    /// None, or a falsy value.
    Absent,
    /// An object with the three keys `BlobLfsInfo` takes.
    Present(&'a Map<String, Value>),
    /// Anything else: `ModelInfo` raises.
    Invalid,
}

/// `BlobLfsInfo(size=lfs["size"], sha256=lfs["sha256"],
/// pointer_size=lfs["pointerSize"]) if sibling.get("lfs") else None`.
fn lfs_info(sibling: &Map<String, Value>) -> Lfs<'_> {
    match sibling.get("lfs") {
        None | Some(Value::Null | Value::Bool(false)) => Lfs::Absent,
        Some(Value::Object(map)) if map.is_empty() => Lfs::Absent,
        Some(Value::Array(items)) if items.is_empty() => Lfs::Absent,
        Some(Value::String(text)) if text.is_empty() => Lfs::Absent,
        Some(Value::Number(number)) if number.as_f64() == Some(0.0) => Lfs::Absent,
        Some(Value::Object(map))
            if ["size", "sha256", "pointerSize"]
                .iter()
                .all(|key| map.contains_key(*key)) =>
        {
            Lfs::Present(map)
        }
        Some(_) => Lfs::Invalid,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{SnapshotFile, model_info_url, parse_model_info, quote};

    #[test]
    fn urls_match_huggingface_hub() {
        assert_eq!(
            model_info_url("http://h", "A/B", None),
            "http://h/api/models/A/B?blobs=true"
        );
        assert_eq!(
            model_info_url("http://h", "A/B", Some("refs/pr/1")),
            "http://h/api/models/A/B/revision/refs%2Fpr%2F1?blobs=true"
        );
        assert_eq!(quote("main-1.0_~x"), "main-1.0_~x");
        assert_eq!(quote("é"), "%C3%A9");
    }

    #[test]
    fn siblings_become_the_files_map() {
        let info = json!({
            "id": "A/B",
            "sha": "abc",
            "siblings": [
                {"rfilename": "config.json", "size": 2, "blobId": "b1"},
                {"rfilename": "w.safetensors", "size": 9, "blobId": "b2",
                 "lfs": {"size": 9, "sha256": "s2", "pointerSize": 134}},
                {"rfilename": " ", "size": 1},
                {"rfilename": "x", "blobId": ""},
            ],
        });
        let snapshot = parse_model_info(&info).expect("a snapshot");
        assert_eq!(snapshot.sha.as_deref(), Some("abc"));
        let files = snapshot.files.expect("files");
        assert_eq!(files.len(), 3);
        assert_eq!(
            files["w.safetensors"],
            SnapshotFile {
                size: Some(9),
                blob_id: Some("b2".to_owned()),
                sha256: Some("s2".to_owned()),
            }
        );
        assert_eq!(files["x"], SnapshotFile::default());
    }

    #[test]
    fn shapes_model_info_refuses_are_no_answer() {
        assert_eq!(parse_model_info(&json!({"sha": "abc"})), None);
        assert_eq!(parse_model_info(&json!([])), None);
        assert_eq!(
            parse_model_info(&json!({"id": "A/B", "siblings": [{"size": 1}]})),
            None
        );
        assert_eq!(
            parse_model_info(
                &json!({"id": "A/B", "siblings": [{"rfilename": "w", "lfs": {"size": 1}}]})
            ),
            None
        );
        let empty =
            parse_model_info(&json!({"id": "A/B", "sha": "", "siblings": []})).expect("an answer");
        assert_eq!(empty.sha, None);
        assert_eq!(empty.files, None);
    }
}
