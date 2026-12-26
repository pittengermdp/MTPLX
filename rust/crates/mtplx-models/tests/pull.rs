//! `pull` against a local axum server that speaks the Hub's model-info,
//! tree and resolve routes: a fresh pull pinned to the commit the Hub
//! names, one the Hub names no commit for, a resume, a verification failure
//! and an unsafe tree path. The server binds 127.0.0.1:0; nothing leaves
//! the machine.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use mtplx_models::Error;
use mtplx_models::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE};
use mtplx_models::pull::{Progress, PullOptions, pull, pull_to};

/// The fake Hub: file contents by path, LFS oids by path, the commit the
/// model-info route names (none: that route answers 404), the revisions
/// the tree and resolve requests named, and whether a resolve request ever
/// carried a `Range` header.
struct Hub {
    files: BTreeMap<String, Vec<u8>>,
    oids: BTreeMap<String, String>,
    commit: Option<String>,
    revisions: Mutex<Vec<String>>,
    saw_range: AtomicBool,
}

impl Hub {
    fn new(files: Vec<(String, Vec<u8>)>, oids: Vec<(String, String)>) -> Arc<Self> {
        Self::at_commit(files, oids, None)
    }

    fn at_commit(
        files: Vec<(String, Vec<u8>)>,
        oids: Vec<(String, String)>,
        commit: Option<&str>,
    ) -> Arc<Self> {
        Arc::new(Self {
            files: files.into_iter().collect(),
            oids: oids.into_iter().collect(),
            commit: commit.map(str::to_string),
            revisions: Mutex::new(Vec::new()),
            saw_range: AtomicBool::new(false),
        })
    }

    /// A made-up git blob id for `file` (the tree's `oid`).
    fn blob_id(file: &str) -> String {
        format!("blob-{file}")
    }

    fn saw(&self, revision: &str) {
        self.revisions
            .lock()
            .expect("the revision log")
            .push(revision.to_string());
    }

    fn revisions(&self) -> Vec<String> {
        self.revisions.lock().expect("the revision log").clone()
    }
}

/// Spawn the fake Hub on 127.0.0.1:0; returns its base URL.
async fn spawn_hub(hub: Arc<Hub>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the test server");
    let addr = listener.local_addr().expect("the local address");
    let app = Router::new().route("/{*path}", get(handle)).with_state(hub);
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("the test server serves");
    });
    format!("http://{addr}")
}

/// Dispatch on the request path: `api/models/{owner}/{repo}/revision/{rev}`
/// names the commit, `api/models/{owner}/{repo}/tree/{rev}` lists,
/// `{owner}/{repo}/resolve/{rev}/{file}` downloads.
async fn handle(State(hub): State<Arc<Hub>>, request: Request) -> Response {
    let path = request.uri().path().trim_start_matches('/').to_string();
    let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
    if parts.len() == 6 && parts[0] == "api" && parts[1] == "models" && parts[4] == "revision" {
        let Some(commit) = &hub.commit else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let siblings: Vec<Value> = hub
            .files
            .keys()
            .map(|file| json!({ "rfilename": file, "blobId": Hub::blob_id(file) }))
            .collect();
        return axum::Json(json!({ "id": "A/B", "sha": commit, "siblings": siblings }))
            .into_response();
    }
    if parts.len() >= 6 && parts[0] == "api" && parts[1] == "models" && parts[4] == "tree" {
        hub.saw(parts[5]);
        let entries: Vec<Value> = hub
            .files
            .iter()
            .map(|(file, content)| {
                let mut entry = json!({
                    "type": "file",
                    "path": file,
                    "size": content.len(),
                    "oid": Hub::blob_id(file),
                });
                if let Some(oid) = hub.oids.get(file) {
                    entry["lfs"] = json!({ "oid": oid });
                }
                entry
            })
            .collect();
        return axum::Json(entries).into_response();
    }
    if parts.len() >= 5 && parts[2] == "resolve" {
        hub.saw(parts[3]);
        let file = parts[4..].join("/");
        return resolve_response(&hub, &file, request.headers());
    }
    StatusCode::NOT_FOUND.into_response()
}

/// The file's bytes, honouring a `Range: bytes=<start>-` request with a
/// `206` of the tail.
fn resolve_response(hub: &Hub, file: &str, headers: &HeaderMap) -> Response {
    let Some(content) = hub.files.get(file) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if let Some(range) = headers.get("range").and_then(|value| value.to_str().ok()) {
        hub.saw_range.store(true, Ordering::SeqCst);
        if let Some(start) = parse_range_start(range) {
            let start = std::cmp::min(start, content.len());
            return (StatusCode::PARTIAL_CONTENT, content[start..].to_vec()).into_response();
        }
    }
    (StatusCode::OK, content.clone()).into_response()
}

/// The start byte of `bytes=<start>-`.
fn parse_range_start(range: &str) -> Option<usize> {
    let spec = range.strip_prefix("bytes=")?;
    let end = spec.find('-')?;
    spec[..end].trim().parse().ok()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in &digest {
        // Writing to a String cannot fail.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// A temporary test root, removed when the guard drops.
struct TempRoot(PathBuf);

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_root(name: &str) -> TempRoot {
    let path =
        std::env::temp_dir().join(format!("mtplx-models-test-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&path).expect("create the temporary root");
    TempRoot(path)
}

fn options(endpoint: String) -> PullOptions {
    PullOptions {
        endpoint,
        revision: "main".to_string(),
        token: None,
    }
}

const COMMIT: &str = "c0ffee0000000000000000000000000000000001";

#[tokio::test]
async fn a_fresh_pull_writes_files_and_markers() {
    let config = b"{\"model_type\": \"test\"}".to_vec();
    let weights = b"the quick brown fox".to_vec();
    let weights_sha = sha256_hex(&weights);
    let hub = Hub::at_commit(
        vec![
            ("config.json".to_string(), config.clone()),
            ("model.safetensors".to_string(), weights.clone()),
        ],
        vec![("model.safetensors".to_string(), weights_sha.clone())],
        Some(COMMIT),
    );
    let endpoint = spawn_hub(Arc::clone(&hub)).await;
    let root = temp_root("pull-fresh");
    let total = (config.len() + weights.len()) as u64;

    let mut events = Vec::new();
    let dest = pull("A/B", &root.0, &options(endpoint), |event| {
        events.push(event);
    })
    .await
    .expect("the pull succeeds");

    assert_eq!(dest, root.0.join("A--B"));
    // The listing and every download name the commit, not the branch.
    assert_eq!(hub.revisions(), vec![COMMIT.to_string(); 3]);
    assert_eq!(
        std::fs::read(dest.join("config.json")).expect("read config"),
        config
    );
    assert_eq!(
        std::fs::read(dest.join("model.safetensors")).expect("read weights"),
        weights
    );
    let marker: Value = serde_json::from_str(
        &std::fs::read_to_string(dest.join(SOURCE_MARKER_FILE)).expect("read the marker"),
    )
    .expect("the marker parses");
    // Python's `_write_source_marker` payload.
    let keys: Vec<&String> = marker.as_object().expect("an object").keys().collect();
    assert_eq!(
        keys,
        [
            "engine_version",
            "files",
            "pulled_at",
            "repo_id",
            "resolved_sha",
            "revision"
        ]
    );
    assert_eq!(marker["repo_id"], json!("A/B"));
    assert_eq!(marker["revision"], json!("main"));
    assert_eq!(marker["resolved_sha"], json!(COMMIT));
    assert_eq!(marker["engine_version"], json!("3.1.0"));
    assert_eq!(
        marker["files"],
        json!({
            "config.json": { "size": config.len(), "blob_id": "blob-config.json" },
            "model.safetensors": {
                "size": weights.len(),
                "blob_id": "blob-model.safetensors",
                "sha256": weights_sha,
            },
        })
    );
    let text = std::fs::read_to_string(dest.join(SOURCE_MARKER_FILE)).expect("read the marker");
    assert!(text.ends_with("}\n"), "the marker ends with a newline");
    assert!(
        text.contains(r#""blob_id": "blob-config.json", "size": "#),
        "Python's separators and sorted keys: {text}"
    );
    assert!(
        !dest.join(TRANSFER_MARKER_FILE).exists(),
        "the transfer marker is gone"
    );

    assert!(
        matches!(
            events.first(),
            Some(Progress::Planned {
                files: 2,
                total_bytes,
                present_bytes: 0
            }) if *total_bytes == total
        ),
        "the plan comes first: {events:?}"
    );
    assert!(
        matches!(
            events.last(),
            Some(Progress::Done { downloaded_bytes }) if *downloaded_bytes == total
        ),
        "the pull ends with Done: {events:?}"
    );
    assert!(
        events.iter().any(
            |event| matches!(event, Progress::File { path, .. } if path == "model.safetensors")
        ),
        "each download reports File: {events:?}"
    );
}

#[tokio::test]
async fn without_a_commit_the_pull_goes_on_at_the_revision() {
    let hub = Hub::new(
        vec![("config.json".to_string(), b"{}".to_vec())],
        Vec::new(),
    );
    let endpoint = spawn_hub(Arc::clone(&hub)).await;
    let root = temp_root("pull-no-commit");
    let dest = root.0.join("A--B");

    let summary = pull_to("A/B", &dest, &options(endpoint), |_| {})
        .await
        .expect("the pull succeeds");

    assert_eq!(summary.resolved_sha, None);
    assert_eq!(hub.revisions(), vec!["main".to_string(); 2]);
    assert_eq!(
        std::fs::read_to_string(dest.join(SOURCE_MARKER_FILE)).expect("read the marker"),
        "{\"repo_id\": \"A/B\", \"revision\": \"main\"}\n"
    );
}

#[tokio::test]
async fn a_half_part_resumes_and_lands_byte_identical() {
    let config = b"{}".to_vec();
    let weights = b"0123456789abcdef".to_vec();
    let hub = Hub::new(
        vec![
            ("config.json".to_string(), config),
            ("model.safetensors".to_string(), weights.clone()),
        ],
        vec![("model.safetensors".to_string(), sha256_hex(&weights))],
    );
    let endpoint = spawn_hub(Arc::clone(&hub)).await;
    let root = temp_root("pull-resume");
    // Half of the weights already on disk as a `.part`.
    let dest = root.0.join("A--B");
    std::fs::create_dir_all(&dest).expect("create the destination");
    std::fs::write(dest.join("model.safetensors.part"), &weights[..8]).expect("write the part");

    let result = pull("A/B", &root.0, &options(endpoint), |_| {}).await;
    assert!(result.is_ok(), "the resumed pull succeeds: {result:?}");

    assert_eq!(
        std::fs::read(dest.join("model.safetensors")).expect("read weights"),
        weights,
        "the file lands byte-identical"
    );
    assert!(
        !dest.join("model.safetensors.part").exists(),
        "the part is renamed away"
    );
    assert!(
        hub.saw_range.load(Ordering::SeqCst),
        "the server saw a Range header"
    );
}

#[tokio::test]
async fn a_wrong_lfs_oid_fails_verification_and_leaves_no_part() {
    let config = b"{}".to_vec();
    let weights = b"the real weights".to_vec();
    let hub = Hub::new(
        vec![
            ("config.json".to_string(), config),
            ("model.safetensors".to_string(), weights),
        ],
        vec![("model.safetensors".to_string(), "0".repeat(64))],
    );
    let endpoint = spawn_hub(hub).await;
    let root = temp_root("pull-verify");
    let dest = root.0.join("A--B");

    let error = pull("A/B", &root.0, &options(endpoint), |_| {})
        .await
        .expect_err("the wrong oid fails");
    match error {
        Error::Verify { path, message } => {
            assert!(
                path.ends_with("model.safetensors"),
                "the path names the file: {path}"
            );
            assert_eq!(message, "sha256 mismatch");
        }
        other => panic!("expected Error::Verify, got {other:?}"),
    }
    assert!(
        !dest.join("model.safetensors.part").exists(),
        "the failed part is deleted"
    );
    assert!(
        !dest.join(SOURCE_MARKER_FILE).exists(),
        "no source marker on failure"
    );
}

#[tokio::test]
async fn an_unsafe_tree_path_is_a_parse_error() {
    let hub = Hub::new(vec![("../x".to_string(), b"escape".to_vec())], vec![]);
    let endpoint = spawn_hub(hub).await;
    let root = temp_root("pull-unsafe");

    let error = pull("A/B", &root.0, &options(endpoint), |_| {})
        .await
        .expect_err("the unsafe path fails");
    match error {
        Error::Parse { path, message } => {
            assert_eq!(path, "../x");
            assert_eq!(message, "unsafe path");
        }
        other => panic!("expected Error::Parse, got {other:?}"),
    }
    assert!(
        !root.0.join("A--B").exists(),
        "nothing was created before the tree parsed"
    );
}
