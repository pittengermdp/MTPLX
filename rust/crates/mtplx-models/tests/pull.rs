//! `pull` against a local axum server that speaks the Hub's model-info,
//! tree and resolve routes: a fresh pull pinned to the commit the Hub
//! names, one the Hub names no commit for, a resume, a verification failure,
//! an unsafe tree path, the repair of named files, and what a second pull
//! keeps and replaces, also after an unfinished one and in a pack that holds
//! another version than its marker says. The server binds 127.0.0.1:0;
//! nothing leaves the machine.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::{Body, Bytes, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::{StreamExt, stream};
use serde_json::{Value, json};
use sha1::Sha1;
use sha2::{Digest, Sha256};

use mtplx_models::Error;
use mtplx_models::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE};
use mtplx_models::pull::{Progress, PullOptions, pull, pull_to};

/// The fake Hub: file contents by path, LFS oids by path, real git blob ids
/// by path (a file without one gets a made-up id), the commit the
/// model-info route names (none: that route answers 404), the revisions
/// the tree and resolve requests named, and whether a resolve request ever
/// carried a `Range` header; the versions of its files, newest first (none:
/// it does not answer for its history), and a file whose body breaks off.
struct Hub {
    files: BTreeMap<String, Vec<u8>>,
    oids: BTreeMap<String, String>,
    blobs: BTreeMap<String, String>,
    commit: Option<String>,
    revisions: Mutex<Vec<String>>,
    saw_range: AtomicBool,
    history: Vec<Version>,
    torn: Option<String>,
}

/// A commit and its files' contents by path.
type Version = (String, BTreeMap<String, String>);

impl Hub {
    fn new(files: Vec<(String, Vec<u8>)>, oids: Vec<(String, String)>) -> Arc<Self> {
        Self::at_commit(files, oids, None)
    }

    fn at_commit(
        files: Vec<(String, Vec<u8>)>,
        oids: Vec<(String, String)>,
        commit: Option<&str>,
    ) -> Arc<Self> {
        Arc::new(Self::with_blobs(files, oids, Vec::new(), commit))
    }

    fn with_blobs(
        files: Vec<(String, Vec<u8>)>,
        oids: Vec<(String, String)>,
        blobs: Vec<(String, String)>,
        commit: Option<&str>,
    ) -> Self {
        Self {
            files: files.into_iter().collect(),
            oids: oids.into_iter().collect(),
            blobs: blobs.into_iter().collect(),
            commit: commit.map(str::to_string),
            revisions: Mutex::new(Vec::new()),
            saw_range: AtomicBool::new(false),
            history: Vec::new(),
            torn: None,
        }
    }

    /// `commits/{revision}`: the commits from `revision` back.
    fn commits(&self, revision: &str) -> Response {
        let from = self
            .history
            .iter()
            .position(|(commit, _)| revision == "main" || commit == revision);
        let Some(from) = from else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let commits: Vec<Value> = self.history[from..]
            .iter()
            .map(|(commit, _)| json!({ "id": commit, "title": "a commit" }))
            .collect();
        axum::Json(commits).into_response()
    }

    /// `paths-info/{commit}` for the one path `wanted` asks for, with the
    /// commit that last changed it.
    fn paths_info(&self, commit: &str, wanted: &Value) -> Response {
        assert_eq!(wanted["expand"], true, "{wanted}");
        let path = wanted["paths"][0].as_str().expect("a path");
        let from = self.history.iter().position(|(id, _)| id == commit);
        let Some(from) = from else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let Some(text) = self.history[from].1.get(path) else {
            return axum::Json(json!([])).into_response();
        };
        let (changed, _) = self.history[from..]
            .iter()
            .take_while(|(_, files)| files.get(path) == Some(text))
            .last()
            .expect("the commit itself has it");
        axum::Json(json!([{
            "type": "file",
            "path": path,
            "size": text.len(),
            "oid": git_blob(text.as_bytes()),
            "lastCommit": { "id": changed, "title": "a commit" },
        }]))
        .into_response()
    }

    /// The git blob id of `file` (the tree's `oid`): the real one the Hub
    /// was given, or a made-up one.
    fn blob_id(&self, file: &str) -> String {
        self.blobs
            .get(file)
            .cloned()
            .unwrap_or_else(|| format!("blob-{file}"))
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
    let app = Router::new().fallback(handle).with_state(hub);
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("the test server serves");
    });
    format!("http://{addr}")
}

/// Dispatch on the request path: `api/models/{owner}/{repo}/revision/{rev}`
/// names the commit, `api/models/{owner}/{repo}/tree/{rev}` lists,
/// `commits/{rev}` and `paths-info/{commit}` beside it tell the history,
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
            .map(|file| json!({ "rfilename": file, "blobId": hub.blob_id(file) }))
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
                    "oid": hub.blob_id(file),
                });
                if let Some(oid) = hub.oids.get(file) {
                    entry["lfs"] = json!({ "oid": oid });
                }
                entry
            })
            .collect();
        return axum::Json(entries).into_response();
    }
    if parts.len() == 6 && parts[4] == "commits" {
        return hub.commits(parts[5]);
    }
    if parts.len() == 6 && parts[4] == "paths-info" {
        let body = to_bytes(request.into_body(), 4096).await.expect("a body");
        let wanted = serde_json::from_slice(&body).expect("a JSON body");
        return hub.paths_info(parts[5], &wanted);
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
    if hub.torn.as_deref() == Some(file) {
        // Four bytes, a pause (so they reach the client), then a broken
        // body; whoever asks for more gets nothing more.
        let first = Bytes::copy_from_slice(&content[..4]);
        if headers.contains_key("range") {
            return StatusCode::BAD_GATEWAY.into_response();
        }
        let body = stream::once(async move { Ok(first) }).chain(stream::once(async {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            Err(std::io::Error::other("the fake Hub broke the body"))
        }));
        return (StatusCode::OK, Body::from_stream(body)).into_response();
    }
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

fn hex(digest: &[u8]) -> String {
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        // Writing to a String cannot fail.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// `git hash-object` of `bytes`.
fn git_blob(bytes: &[u8]) -> String {
    let mut digest = Sha1::new();
    digest.update(format!("blob {}\0", bytes.len()));
    digest.update(bytes);
    hex(&digest.finalize())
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
        repair_files: Vec::new(),
    }
}

/// [`options`] that repair `files`.
fn repairing(endpoint: String, files: &[&str]) -> PullOptions {
    PullOptions {
        repair_files: files.iter().map(|file| (*file).to_string()).collect(),
        ..options(endpoint)
    }
}

/// The marker of a finished pull that recorded these `(path, blob id)`s.
fn write_marker(dest: &Path, files: &[(&str, &str)]) {
    let files: BTreeMap<&str, Value> = files
        .iter()
        .map(|(path, blob_id)| (*path, json!({ "blob_id": blob_id })))
        .collect();
    let marker = json!({ "repo_id": "A/B", "files": files });
    std::fs::write(dest.join(SOURCE_MARKER_FILE), marker.to_string()).expect("write the marker");
}

/// `git hash-object` of `{}`.
const EMPTY_OBJECT_BLOB: &str = "9e26dfeeb6e641a33dae4961196235bdb965b21b";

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
    let identity = json!({ "blob_id": "blob-model.safetensors", "sha256": sha256_hex(&weights) });
    let marker = json!({ "repo_id": "A/B", "parts": { "model.safetensors": identity } });
    std::fs::write(dest.join(TRANSFER_MARKER_FILE), marker.to_string()).expect("write the marker");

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

#[tokio::test]
async fn a_repair_file_is_fetched_again_and_only_it() {
    let hub = Hub::new(
        vec![
            ("config.json".to_string(), b"{\"a\": 1}".to_vec()),
            ("notes.md".to_string(), b"published".to_vec()),
        ],
        vec![],
    );
    let endpoint = spawn_hub(Arc::clone(&hub)).await;
    let root = temp_root("pull-repair");
    let dest = root.0.join("A--B");
    std::fs::create_dir_all(&dest).expect("create the destination");
    // Both have the published size, and the marker names the published ids.
    std::fs::write(dest.join("config.json"), b"{\"a\": 9}").expect("write a damaged file");
    std::fs::write(dest.join("notes.md"), b"my edits!").expect("write an edited file");
    write_marker(
        &dest,
        &[
            ("config.json", "blob-config.json"),
            ("notes.md", "blob-notes.md"),
        ],
    );

    let summary = pull_to("A/B", &dest, &repairing(endpoint, &["config.json"]), |_| {})
        .await
        .expect("the repair succeeds");

    let read = |name: &str| std::fs::read(dest.join(name)).expect("read a file");
    assert_eq!(read("config.json"), b"{\"a\": 1}");
    assert_eq!(read("notes.md"), b"my edits!", "no other file is touched");
    assert_eq!(summary.present_bytes, 9);
    assert_eq!(summary.downloaded_bytes, 8);
    assert_eq!(summary.total_bytes, 17);
}

#[tokio::test]
async fn a_repair_starts_over_from_an_old_partial() {
    let weights = b"0123456789abcdef".to_vec();
    let hub = Hub::new(
        vec![("model.safetensors".to_string(), weights.clone())],
        vec![("model.safetensors".to_string(), sha256_hex(&weights))],
    );
    let endpoint = spawn_hub(Arc::clone(&hub)).await;
    let root = temp_root("pull-repair-part");
    let dest = root.0.join("A--B");
    std::fs::create_dir_all(&dest).expect("create the destination");
    std::fs::write(dest.join("model.safetensors.part"), b"damaged").expect("write the part");

    let options = repairing(endpoint, &["model.safetensors"]);
    pull_to("A/B", &dest, &options, |_| {})
        .await
        .expect("the repair succeeds");

    assert_eq!(
        std::fs::read(dest.join("model.safetensors")).expect("read weights"),
        weights
    );
    assert!(
        !hub.saw_range.load(Ordering::SeqCst),
        "the old partial is not resumed"
    );
}

#[tokio::test]
async fn an_unpublished_repair_file_fails_before_anything_is_written() {
    let hub = Hub::at_commit(
        vec![("config.json".to_string(), b"{}".to_vec())],
        vec![],
        Some(COMMIT),
    );
    let endpoint = spawn_hub(hub).await;
    let root = temp_root("pull-repair-unpublished");
    let dest = root.0.join("A--B");

    let mut events = 0;
    let options = repairing(endpoint, &["config.json", "nope.bin", "gone.bin"]);
    let failure = pull_to("A/B", &dest, &options, |_| events += 1)
        .await
        .expect_err("two files are not published");

    assert_eq!(
        failure.error.to_string(),
        format!(
            "A/B (revision {COMMIT}): requested --repair-file target(s) are not published in \
             the remote revision: nope.bin, gone.bin"
        )
    );
    assert_eq!(failure.phase, "metadata");
    assert_eq!(failure.file.as_deref(), Some("nope.bin"));
    assert_eq!(failure.http_status(), None);
    assert_eq!(events, 0, "nothing is announced");
    assert!(!dest.exists(), "nothing is written");
}

#[tokio::test]
async fn a_repair_that_does_not_verify_keeps_the_old_file() {
    let hub = Arc::new(Hub::with_blobs(
        vec![
            ("config.json".to_string(), b"[]".to_vec()),
            ("good.json".to_string(), b"{}".to_vec()),
            ("model.safetensors".to_string(), b"weights".to_vec()),
        ],
        vec![("model.safetensors".to_string(), "0".repeat(64))],
        // The id of `{}`: what the Hub sends for `config.json` is not it.
        vec![
            ("config.json".to_string(), EMPTY_OBJECT_BLOB.to_string()),
            ("good.json".to_string(), EMPTY_OBJECT_BLOB.to_string()),
        ],
        None,
    ));
    let endpoint = spawn_hub(hub).await;
    let root = temp_root("pull-repair-verify");
    for (file, message) in [
        ("config.json", "git blob digest mismatch"),
        ("model.safetensors", "sha256 mismatch"),
    ] {
        // A folder where only `file` is left to fetch.
        let dest = root.0.join(format!("only-{file}"));
        std::fs::create_dir_all(&dest).expect("create the destination");
        std::fs::write(dest.join("config.json"), b"()").expect("write");
        std::fs::write(dest.join("good.json"), b"()").expect("write");
        std::fs::write(dest.join("model.safetensors"), b"WEIGHTS").expect("write");
        write_marker(&dest, &[("config.json", EMPTY_OBJECT_BLOB)]);
        let before = std::fs::read(dest.join(file)).expect("read the old file");

        let options = repairing(endpoint.clone(), &["good.json", file]);
        let failure = pull_to("A/B", &dest, &options, |_| {})
            .await
            .expect_err("the download does not verify");

        assert_eq!(failure.phase, "verify");
        assert_eq!(failure.file.as_deref(), Some(file));
        assert!(
            failure.error.to_string().ends_with(message),
            "{}",
            failure.error
        );
        assert_eq!(
            std::fs::read(dest.join(file)).expect("read the file"),
            before,
            "the old file stays"
        );
        assert!(!dest.join(format!("{file}.part")).exists());
        assert_eq!(
            std::fs::read(dest.join("good.json")).expect("read the good file"),
            if file == "config.json" { b"()" } else { b"{}" },
            "files land in the Hub's order"
        );
    }
}

// ---- A second pull --------------------------------------------------------

const COMMIT_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const COMMIT_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
const COMMIT_C: &str = "cccccccccccccccccccccccccccccccccccccccc";

/// The repository at `commit`, whose head it is: these plain files with
/// their git blob ids, and their pull. A file in `refused` gets another id,
/// so that a pull stops there (files land in name order).
struct Published {
    endpoint: String,
    hub: Arc<Hub>,
}

impl Published {
    async fn at(commit: &str, files: &[(&str, &str)], refused: &[&str]) -> Self {
        Self::serve(Self::hub(commit, files, refused)).await
    }

    /// The repository at `commit`, with the `history` of its main branch,
    /// newest first.
    async fn with_history(commit: &str, history: &[(&str, &[(&str, &str)])]) -> Self {
        let (_, files) = history
            .iter()
            .find(|(id, _)| *id == commit)
            .expect("the commit is in the history");
        let mut hub = Self::hub(commit, files, &[]);
        hub.history = history
            .iter()
            .map(|(commit, files)| {
                let files = files
                    .iter()
                    .map(|(path, text)| ((*path).to_string(), (*text).to_string()))
                    .collect();
                ((*commit).to_string(), files)
            })
            .collect();
        Self::serve(hub).await
    }

    /// The repository at `commit`, where the body of `torn` breaks off.
    async fn torn_at(commit: &str, files: &[(&str, &str)], torn: &str) -> Self {
        let mut hub = Self::hub(commit, files, &[]);
        hub.torn = Some(torn.to_string());
        Self::serve(hub).await
    }

    async fn serve(hub: Hub) -> Self {
        let hub = Arc::new(hub);
        Self {
            endpoint: spawn_hub(Arc::clone(&hub)).await,
            hub,
        }
    }

    /// Whether a request asked for the rest of a file.
    fn resumed(&self) -> bool {
        self.hub.saw_range.load(Ordering::SeqCst)
    }

    fn hub(commit: &str, files: &[(&str, &str)], refused: &[&str]) -> Hub {
        let contents = files
            .iter()
            .map(|(path, text)| ((*path).to_string(), text.as_bytes().to_vec()))
            .collect();
        let blobs = files
            .iter()
            .map(|(path, text)| {
                let blob = if refused.contains(path) {
                    "0".repeat(40)
                } else {
                    git_blob(text.as_bytes())
                };
                ((*path).to_string(), blob)
            })
            .collect();
        Hub::with_blobs(contents, Vec::new(), blobs, Some(commit))
    }

    /// Pull into `dest`; the files fetched, in order.
    async fn pull(&self, dest: &Path) -> Vec<String> {
        let mut fetched = Vec::new();
        pull_to("A/B", dest, &options(self.endpoint.clone()), |event| {
            if let Progress::File { path, .. } = event {
                fetched.push(path);
            }
        })
        .await
        .expect("the pull succeeds");
        fetched
    }

    /// Pull into `dest`, which stops at the refused file.
    async fn pull_unfinished(&self, dest: &Path, stops_at: &str) {
        let failure = pull_to("A/B", dest, &options(self.endpoint.clone()), |_| {})
            .await
            .expect_err("the pull stops at the refused file");
        assert_eq!(failure.file.as_deref(), Some(stops_at));
        assert_eq!(failure.phase, "verify");
    }
}

fn read_text(dest: &Path, name: &str) -> String {
    std::fs::read_to_string(dest.join(name)).expect("read a file")
}

fn read_marker(dest: &Path, name: &str) -> Value {
    serde_json::from_str(&read_text(dest, name)).expect("a marker is JSON")
}

#[tokio::test]
async fn a_file_republished_at_the_same_size_is_fetched() {
    let old = Published::at(COMMIT_A, &[("a.json", "one"), ("b.json", "same")], &[]).await;
    let new = Published::at(COMMIT_B, &[("a.json", "two"), ("b.json", "same")], &[]).await;
    let root = temp_root("pull-republished");
    let dest = root.0.join("A--B");
    old.pull(&dest).await;

    assert_eq!(new.pull(&dest).await, ["a.json"]);

    assert_eq!(read_text(&dest, "a.json"), "two");
    let marker = read_marker(&dest, SOURCE_MARKER_FILE);
    assert_eq!(marker["resolved_sha"], COMMIT_B);
    assert_eq!(marker["files"]["a.json"]["blob_id"], git_blob(b"two"));
    assert!(!dest.join(TRANSFER_MARKER_FILE).exists());
    assert!(new.pull(&dest).await.is_empty(), "the pack is current");
}

#[tokio::test]
async fn a_local_edit_stays_while_the_published_file_is_the_same() {
    let old = Published::at(COMMIT_A, &[("a.json", "one"), ("b.json", "same")], &[]).await;
    let new = Published::at(COMMIT_B, &[("a.json", "two"), ("b.json", "same")], &[]).await;
    let newest = Published::at(COMMIT_C, &[("a.json", "two"), ("b.json", "else")], &[]).await;
    let root = temp_root("pull-edited");
    let dest = root.0.join("A--B");
    old.pull(&dest).await;
    std::fs::write(dest.join("b.json"), "mine").expect("edit a file");

    assert_eq!(new.pull(&dest).await, ["a.json"]);
    assert_eq!(read_text(&dest, "b.json"), "mine");
    assert!(new.pull(&dest).await.is_empty());
    assert_eq!(read_text(&dest, "b.json"), "mine");

    // Once the Hub publishes that file again, the published one lands.
    assert_eq!(newest.pull(&dest).await, ["b.json"]);
    assert_eq!(read_text(&dest, "b.json"), "else");
}

#[tokio::test]
async fn a_plain_file_no_marker_names_is_checked_by_its_blob_id() {
    let hub = Published::at(COMMIT_A, &[("a.json", "one"), ("b.json", "same")], &[]).await;
    let root = temp_root("pull-unmarked");
    let dest = root.0.join("A--B");
    std::fs::create_dir_all(&dest).expect("create the destination");
    std::fs::write(dest.join("a.json"), "one").expect("write");
    std::fs::write(dest.join("b.json"), "diff").expect("write");

    assert_eq!(hub.pull(&dest).await, ["b.json"]);
    assert_eq!(read_text(&dest, "b.json"), "same");
}

#[cfg(unix)]
#[tokio::test]
async fn a_linked_plain_file_no_marker_names_is_checked_by_its_content() {
    let hub = Published::at(COMMIT_A, &[("a.json", "one")], &[]).await;
    let root = temp_root("pull-linked");
    let dest = root.0.join("A--B");
    std::fs::create_dir_all(&dest).expect("create the destination");
    let elsewhere = root.0.join("elsewhere.json");
    std::fs::write(&elsewhere, "one").expect("write");
    std::os::unix::fs::symlink(&elsewhere, dest.join("a.json")).expect("link");

    assert!(hub.pull(&dest).await.is_empty());
    assert!(dest.join("a.json").is_symlink(), "the link stays");
}

#[tokio::test]
async fn an_unfinished_pull_claims_only_what_it_fetched() {
    let old = Published::at(COMMIT_A, &[("a.json", "one"), ("b.json", "1st")], &[]).await;
    let files = [("a.json", "two"), ("b.json", "2nd")];
    let stopped = Published::at(COMMIT_B, &files, &["b.json"]).await;
    let new = Published::at(COMMIT_B, &files, &[]).await;
    let root = temp_root("pull-unfinished");
    for name in ["forward", "back"] {
        let dest = root.0.join(name);
        old.pull(&dest).await;
        let before = read_text(&dest, SOURCE_MARKER_FILE);

        stopped.pull_unfinished(&dest, "b.json").await;

        assert_eq!(read_text(&dest, SOURCE_MARKER_FILE), before);
        let transfer = read_marker(&dest, TRANSFER_MARKER_FILE);
        assert_eq!(transfer["landed"], json!(["a.json"]));
        assert_eq!(
            transfer["files"],
            json!({ "a.json": { "blob_id": git_blob(b"two") } })
        );
        assert_eq!(read_text(&dest, "a.json"), "two");
        assert_eq!(read_text(&dest, "b.json"), "1st");
    }

    let forward = root.0.join("forward");
    assert_eq!(new.pull(&forward).await, ["b.json"], "a.json has landed");
    assert_eq!(read_text(&forward, "b.json"), "2nd");
    assert_eq!(
        read_marker(&forward, SOURCE_MARKER_FILE)["resolved_sha"],
        COMMIT_B
    );

    // The source marker names commit A's `a.json`, which is gone.
    let back = root.0.join("back");
    assert_eq!(old.pull(&back).await, ["a.json"]);
    assert_eq!(read_text(&back, "a.json"), "one");
    assert!(!back.join(TRANSFER_MARKER_FILE).exists());
}

#[tokio::test]
async fn a_second_unfinished_pull_keeps_the_first_ones_record() {
    let old = Published::at(COMMIT_A, &[("a.json", "one"), ("b.json", "1st")], &[]).await;
    let second = Published::at(
        COMMIT_B,
        &[("a.json", "two"), ("b.json", "2nd")],
        &["b.json"],
    )
    .await;
    // Stops before it reaches `a.json`, which is new again.
    let third = Published::at(
        COMMIT_C,
        &[("0.json", "new"), ("a.json", "six"), ("b.json", "3rd")],
        &["0.json"],
    )
    .await;
    let root = temp_root("pull-unfinished-twice");
    let dest = root.0.join("A--B");
    old.pull(&dest).await;
    second.pull_unfinished(&dest, "b.json").await;
    third.pull_unfinished(&dest, "0.json").await;
    assert_eq!(read_text(&dest, "a.json"), "two");

    assert_eq!(old.pull(&dest).await, ["a.json"]);
    assert_eq!(read_text(&dest, "a.json"), "one");
}

// ---- A `.part` of another version -----------------------------------------

/// A pack of commit A with a pull of commit B cut off in `a.json`.
async fn cut_off(dest: &Path) {
    Published::at(COMMIT_A, &[("a.json", "one-one"), ("b.json", "same")], &[])
        .await
        .pull(dest)
        .await;
    let torn = [("a.json", "two-two"), ("b.json", "same")];
    let torn = Published::torn_at(COMMIT_B, &torn, "a.json").await;
    pull_to("A/B", dest, &options(torn.endpoint.clone()), |_| {})
        .await
        .expect_err("the body breaks off");
    assert_eq!(read_text(dest, "a.json.part"), "two-");
    assert_eq!(read_text(dest, "a.json"), "one-one");
}

#[tokio::test]
async fn a_cut_off_download_goes_on() {
    let root = temp_root("part-same");
    let dest = root.0.join("A--B");
    cut_off(&dest).await;
    let hub = [("a.json", "two-two"), ("b.json", "same")];
    let hub = Published::at(COMMIT_B, &hub, &[]).await;

    assert_eq!(hub.pull(&dest).await, ["a.json"]);
    assert!(hub.resumed(), "only the rest is fetched");
    assert_eq!(read_text(&dest, "a.json"), "two-two");
}

#[tokio::test]
async fn a_part_of_an_older_revision_is_discarded() {
    let root = temp_root("part-older");
    let dest = root.0.join("A--B");
    cut_off(&dest).await;
    let hub = [("a.json", "six-six"), ("b.json", "same")];
    let hub = Published::at(COMMIT_C, &hub, &[]).await;

    assert_eq!(hub.pull(&dest).await, ["a.json"]);
    assert!(!hub.resumed(), "the file is fetched from its first byte");
    assert_eq!(read_text(&dest, "a.json"), "six-six");
    assert!(!dest.join("a.json.part").exists());
}

#[tokio::test]
async fn no_part_is_left_of_a_file_the_pull_does_not_fetch() {
    // Commit A again, whose `a.json` is still there; and a commit without.
    let there: &[(&str, &str)] = &[("a.json", "one-one"), ("b.json", "same")];
    let dropped: &[(&str, &str)] = &[("b.json", "same")];
    for (name, commit, files) in [
        ("part-there", COMMIT_A, there),
        ("part-dropped", COMMIT_C, dropped),
    ] {
        let root = temp_root(name);
        let dest = root.0.join("A--B");
        cut_off(&dest).await;
        let hub = Published::at(commit, files, &[]).await;
        assert!(hub.pull(&dest).await.is_empty(), "{name}");
        assert!(!dest.join("a.json.part").exists(), "{name}");
        assert_eq!(read_text(&dest, "a.json"), "one-one", "{name}");
    }
}

#[tokio::test]
async fn a_part_no_marker_names_is_discarded() {
    let hub = Published::at(COMMIT_A, &[("a.json", "one-one")], &[]).await;
    let root = temp_root("part-unknown");
    let dest = root.0.join("A--B");
    std::fs::create_dir_all(&dest).expect("create the destination");
    std::fs::write(dest.join("a.json.part"), "???").expect("write a part");

    assert_eq!(hub.pull(&dest).await, ["a.json"]);
    assert!(!hub.resumed());
    assert_eq!(read_text(&dest, "a.json"), "one-one");
}

// ---- A pack that is not what its marker says ------------------------------

/// `a.json` in three versions, the oldest commit without it, and a commit
/// that changed only `b.json`.
const HISTORY: &[(&str, &[(&str, &str)])] = &[
    (COMMIT_C, &[("a.json", "six"), ("b.json", "new!")]),
    (COMMIT_B, &[("a.json", "six"), ("b.json", "same")]),
    (
        "dddddddddddddddddddddddddddddddddddddddd",
        &[("a.json", "two"), ("b.json", "same")],
    ),
    (COMMIT_A, &[("a.json", "one"), ("b.json", "same")]),
    (
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
        &[("b.json", "same")],
    ),
];

#[tokio::test]
async fn a_stale_file_the_marker_calls_current_is_fetched() {
    let root = temp_root("pull-damaged");
    // Older than the marker says, and newer.
    for (commit, on_disk, published) in [
        (COMMIT_C, "two", "six"),
        (COMMIT_C, "one", "six"),
        (COMMIT_A, "six", "one"),
    ] {
        let hub = Published::with_history(commit, HISTORY).await;
        let dest = root.0.join(format!("{on_disk}-{published}"));
        hub.pull(&dest).await;
        std::fs::write(dest.join("a.json"), on_disk).expect("write the stale file");

        assert_eq!(hub.pull(&dest).await, ["a.json"], "{on_disk}");
        assert_eq!(read_text(&dest, "a.json"), published);
        assert!(hub.pull(&dest).await.is_empty(), "the pack is current");
    }
}

#[tokio::test]
async fn an_edit_the_repository_never_published_stays() {
    let root = temp_root("pull-edit-history");
    let told = Published::with_history(COMMIT_C, HISTORY).await;
    let silent = Published::at(COMMIT_C, HISTORY[0].1, &[]).await;
    // The second Hub does not answer for its history: `one` was published,
    // but nothing says so.
    for (hub, on_disk) in [(told, "me!"), (silent, "one")] {
        let dest = root.0.join(on_disk);
        hub.pull(&dest).await;
        std::fs::write(dest.join("a.json"), on_disk).expect("edit the file");
        assert!(hub.pull(&dest).await.is_empty(), "{on_disk}");
        assert_eq!(read_text(&dest, "a.json"), on_disk);
    }
}

#[tokio::test]
async fn a_published_file_named_like_a_part_stays() {
    let files = [("a.json", "one-one"), ("a.json.part", "a file")];
    let hub = Published::at(COMMIT_A, &files, &[]).await;
    let root = temp_root("part-published");
    let dest = root.0.join("A--B");
    assert_eq!(hub.pull(&dest).await, ["a.json", "a.json.part"]);
    assert!(hub.pull(&dest).await.is_empty());
    assert_eq!(read_text(&dest, "a.json.part"), "a file");
}

#[tokio::test]
async fn a_recorded_part_whose_folder_is_gone_is_no_error() {
    let hub = Published::at(COMMIT_A, &[("a", "one")], &[]).await;
    let root = temp_root("part-folder");
    let dest = root.0.join("A--B");
    hub.pull(&dest).await;
    // `a` was a folder at the revision an earlier pull went for.
    let marker = json!({ "repo_id": "A/B", "parts": { "a/b.json": { "blob_id": "b1" } } });
    std::fs::write(dest.join(TRANSFER_MARKER_FILE), marker.to_string()).expect("write the marker");
    assert!(hub.pull(&dest).await.is_empty());
    assert!(!dest.join(TRANSFER_MARKER_FILE).exists());
}
