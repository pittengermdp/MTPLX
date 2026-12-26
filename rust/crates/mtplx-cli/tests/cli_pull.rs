//! `mtplx-rs pull --json`, `--progress-json` and `--no-drafter`, run as the
//! built binary against a fake Hub on 127.0.0.1 (nothing leaves the
//! machine). The binary runs with a cleared environment and a temporary
//! `HOME`, so no real path is read or written.
//!
//! Python's event kinds and keys are pinned below as constants copied from
//! its emit sites; the Rust stream is checked against them and against the
//! keys the app's Swift reader takes from each event.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use serde_json::{Value, json};

// ---- Python's contract, copied from the emit sites -----------------------

/// `mtplx/commands/public.py:7418`.
const RESOLVING: &[&str] = &["event", "repo_id"];
/// `mtplx/hf_loader.py:4683-4694` (`start` and `resume`).
const START: &[&str] = &[
    "event",
    "repo_id",
    "path",
    "size_bytes",
    "total_bytes",
    "disk_bytes",
    "stale_bytes",
    "stale_files",
];
/// `mtplx/hf_loader.py:2999-3013` (`_emit_current_download_size`).
const PROGRESS: &[&str] = &[
    "event",
    "repo_id",
    "path",
    "file",
    "size_bytes",
    "total_bytes",
    "delta_bytes",
    "rate_bps",
    "elapsed_s",
    "interval_s",
    "stalled_s",
    "message",
];
/// `mtplx/hf_loader.py:3409-3426`.
const RETRYING: &[&str] = &[
    "event",
    "repo_id",
    "path",
    "phase",
    "file",
    "attempt",
    "max_attempts",
    "byte_offset",
    "http_status",
    "reason",
    "next_delay_s",
    "stalled_s",
    "elapsed_s",
];
/// `mtplx/hf_loader.py:4732-4741`.
const VERIFYING: &[&str] = &["event", "repo_id", "path", "size_bytes", "total_bytes"];
/// `mtplx/hf_loader.py:4768-4782`.
const COMPLETE: &[&str] = &[
    "event",
    "repo_id",
    "path",
    "size_bytes",
    "total_bytes",
    "disk_bytes",
    "stale_bytes",
    "stale_files",
    "delta_bytes",
];
/// `mtplx/hf_loader.py:4588-4602`: a reused pack's `complete`.
const COMPLETE_REUSED: &[&str] = &[
    "event",
    "repo_id",
    "path",
    "size_bytes",
    "total_bytes",
    "disk_bytes",
    "stale_bytes",
    "stale_files",
    "delta_bytes",
    "reused_existing",
];
/// `mtplx/hf_loader.py:4216-4226`: the drafter's `complete`.
const COMPLETE_DRAFTER: &[&str] = &[
    "event",
    "repo_id",
    "path",
    "size_bytes",
    "total_bytes",
    "delta_bytes",
];
/// `mtplx/hf_loader.py:4147-4157`: the drafter's `start`.
const START_DRAFTER: &[&str] = &["event", "repo_id", "path", "size_bytes", "total_bytes"];
/// `mtplx/hf_loader.py:4799-4817` (the result), plus `event`
/// (`mtplx/commands/public.py:7540`).
const RESULT: &[&str] = &[
    "cache_dir",
    "disk_bytes",
    "event",
    "has_config",
    "has_runtime_contract",
    "path",
    "repo_id",
    "resolved_sha",
    "resumed_existing",
    "reused_existing",
    "revision",
    "size_bytes",
    "stale_bytes",
    "stale_files",
    "started_size_bytes",
    "validation",
];
/// `mtplx/hf_loader.py:2101-2109` (`validate_mtplx_model_files`).
const VALIDATION: &[&str] = &[
    "contract_arch_id",
    "contract_error",
    "contract_present",
    "missing_files",
    "mtp_sidecar_candidates",
    "ok",
    "required_files",
];
/// `mtplx/commands/public.py:7482-7497` (`failed`).
const FAILED: &[&str] = &[
    "event",
    "error",
    "model",
    "message",
    "detail",
    "phase",
    "file",
    "elapsed_since_last_bytes_s",
    "http_status",
    "cancel_origin",
];
/// `mtplx/commands/public.py:7498-7513` (the `--json` error).
const FAILED_DOCUMENT: &[&str] = &[
    "error",
    "model",
    "detail",
    "phase",
    "file",
    "elapsed_since_last_bytes_s",
    "http_status",
    "cancel_origin",
];

/// How the Swift reader takes a key's value (`int64` and `double` in
/// `ModelDownloader.swift:620-645` take numbers and numeric strings).
#[derive(Clone, Copy)]
enum Swift {
    Text,
    Number,
}

/// Every key `ModelDownloader.swift:495-610` reads from an event of this
/// kind. Keys the reader tries as fallbacks and Python never emits
/// (`downloaded_bytes`, `bytes_on_disk`, `bytes`, `ok`) are listed too:
/// the test checks they stay absent, exactly as in Python's stream.
fn swift_reads(kind: &str) -> Vec<(&'static str, Swift)> {
    let mut reads = vec![
        ("path", Swift::Text),
        ("downloaded_bytes", Swift::Number),
        ("size_bytes", Swift::Number),
        ("bytes_on_disk", Swift::Number),
        ("bytes", Swift::Number),
        ("total_bytes", Swift::Number),
    ];
    match kind {
        "progress" => {
            reads.push(("rate_bps", Swift::Number));
            reads.push(("stalled_s", Swift::Number));
        }
        "retrying" => {
            reads.push(("attempt", Swift::Number));
            reads.push(("max_attempts", Swift::Number));
            reads.push(("next_delay_s", Swift::Number));
        }
        "result" => reads.push(("ok", Swift::Number)),
        "failed" => {
            reads.push(("message", Swift::Text));
            reads.push(("detail", Swift::Text));
            reads.push(("error", Swift::Text));
        }
        _ => {}
    }
    reads
}

fn keys_of(event: &Value) -> BTreeSet<String> {
    event
        .as_object()
        .expect("an event is an object")
        .keys()
        .cloned()
        .collect()
}

fn expect_keys(event: &Value, expected: &[&str], what: &str) {
    let want: BTreeSet<String> = expected.iter().map(|key| (*key).to_string()).collect();
    assert_eq!(keys_of(event), want, "{what}: {event}");
}

/// Assert `event` against Python's keys and the Swift reader's reads.
fn check_swift(event: &Value, python_keys: &[&str]) {
    let kind = event["event"].as_str().expect("an event names its kind");
    for (key, how) in swift_reads(kind) {
        let emitted = python_keys.contains(&key);
        match event.get(key) {
            Some(value) if emitted => match how {
                Swift::Text => assert!(
                    value.as_str().is_some_and(|text| !text.is_empty()),
                    "{kind}.{key} must be a non-empty string: {event}"
                ),
                Swift::Number => assert!(
                    value.is_number() || value.is_null(),
                    "{kind}.{key} must be a number (or null, which Swift skips): {event}"
                ),
            },
            None if !emitted => {}
            other => panic!("{kind}.{key}: Python emits it = {emitted}, got {other:?}"),
        }
    }
}

// ---- The fake Hub ---------------------------------------------------------

type Files = Vec<(&'static str, Vec<u8>)>;

struct Hub {
    repos: BTreeMap<String, BTreeMap<String, Vec<u8>>>,
    /// Files whose first download dies after three bytes.
    flaky: BTreeSet<String>,
    flaked: AtomicUsize,
    /// Files the tree lists but the resolve route refuses.
    hidden: BTreeSet<String>,
    /// Files whose resolve route stalls for a minute.
    slow: BTreeSet<String>,
}

fn hub(repos: Vec<(&str, Files)>, flaky: &[&str]) -> Arc<Hub> {
    Arc::new(Hub {
        repos: repos
            .into_iter()
            .map(|(repo, files)| {
                (
                    repo.to_string(),
                    files
                        .into_iter()
                        .map(|(name, bytes)| (name.to_string(), bytes))
                        .collect(),
                )
            })
            .collect(),
        flaky: flaky.iter().map(|name| (*name).to_string()).collect(),
        flaked: AtomicUsize::new(0),
        hidden: BTreeSet::new(),
        slow: BTreeSet::new(),
    })
}

async fn spawn_hub(hub: Arc<Hub>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the fake Hub");
    let addr = listener.local_addr().expect("the local address");
    let app = Router::new().route("/{*path}", get(handle)).with_state(hub);
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the Hub serves");
    });
    format!("http://{addr}")
}

async fn handle(State(hub): State<Arc<Hub>>, request: Request) -> Response {
    let path = request.uri().path().trim_start_matches('/').to_string();
    let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
    if parts.len() >= 6 && parts[0] == "api" && parts[1] == "models" && parts[4] == "tree" {
        let repo = format!("{}/{}", parts[2], parts[3]);
        let Some(files) = hub.repos.get(&repo) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        let entries: Vec<Value> = files
            .iter()
            .map(|(name, bytes)| json!({"type": "file", "path": name, "size": bytes.len()}))
            .collect();
        return axum::Json(entries).into_response();
    }
    if parts.len() >= 5 && parts[2] == "resolve" {
        let repo = format!("{}/{}", parts[0], parts[1]);
        let file = parts[4..].join("/");
        let Some(content) = hub.repos.get(&repo).and_then(|files| files.get(&file)) else {
            return StatusCode::NOT_FOUND.into_response();
        };
        if hub.hidden.contains(&file) {
            return StatusCode::NOT_FOUND.into_response();
        }
        if hub.slow.contains(&file) {
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        }
        return resolve(&hub, &file, content, request.headers());
    }
    StatusCode::NOT_FOUND.into_response()
}

fn resolve(hub: &Hub, file: &str, content: &[u8], headers: &HeaderMap) -> Response {
    let start = headers
        .get("range")
        .and_then(|value| value.to_str().ok())
        .and_then(|range| range.strip_prefix("bytes="))
        .and_then(|spec| spec.split('-').next())
        .and_then(|start| start.parse::<usize>().ok());
    if let Some(start) = start {
        return (
            StatusCode::PARTIAL_CONTENT,
            content[start.min(content.len())..].to_vec(),
        )
            .into_response();
    }
    if hub.flaky.contains(file) && hub.flaked.fetch_add(1, Ordering::SeqCst) == 0 {
        // Three bytes, then the connection breaks: a body error.
        let chunks: Vec<std::io::Result<Bytes>> = vec![
            Ok(Bytes::copy_from_slice(&content[..3])),
            Err(std::io::Error::other("the fake Hub broke the body")),
        ];
        return Body::from_stream(futures_util::stream::iter(chunks)).into_response();
    }
    (StatusCode::OK, content.to_vec()).into_response()
}

// ---- Running the binary ---------------------------------------------------

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Run {
    fn lines(&self) -> Vec<Value> {
        self.stdout
            .lines()
            .map(|line| serde_json::from_str(line).expect("every stdout line is JSON"))
            .collect()
    }
}

/// Run `mtplx-rs pull <args>` with nothing from the real environment.
async fn pull(home: &Path, endpoint: &str, args: &[&str]) -> Run {
    let home = home.to_path_buf();
    let endpoint = endpoint.to_string();
    let args: Vec<String> = args.iter().map(|arg| (*arg).to_string()).collect();
    tokio::task::spawn_blocking(move || {
        let output = Command::new(env!("CARGO_BIN_EXE_mtplx-rs"))
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &home)
            .env("MTPLX_MODEL_DIR", home.join("unused-models"))
            .arg("pull")
            .args(&args)
            .args(["--endpoint", &endpoint])
            .output()
            .expect("run mtplx-rs");
        Run {
            code: output.status.code().expect("exited normally"),
            stdout: String::from_utf8(output.stdout).expect("UTF-8 stdout"),
            stderr: String::from_utf8(output.stderr).expect("UTF-8 stderr"),
        }
    })
    .await
    .expect("the pull thread finishes")
}

fn plain_repo() -> Files {
    vec![
        ("config.json", br#"{"model_type": "plain"}"#.to_vec()),
        ("tokenizer.json", b"{}".to_vec()),
        (
            "model.safetensors.index.json",
            br#"{"weight_map": {"a": "model-00001.safetensors"}}"#.to_vec(),
        ),
        ("model-00001.safetensors", vec![7u8; 2000]),
        ("mtplx_runtime.json", br#"{"arch_id": "plain"}"#.to_vec()),
        ("mtp.safetensors", vec![9u8; 100]),
    ]
}

fn total(files: &Files) -> u64 {
    files.iter().map(|(_, bytes)| bytes.len() as u64).sum()
}

fn kinds(events: &[Value]) -> Vec<&str> {
    events
        .iter()
        .map(|event| event["event"].as_str().expect("an event kind"))
        .collect()
}

// ---- Tests ----------------------------------------------------------------

#[tokio::test(flavor = "multi_thread")]
async fn progress_json_streams_python_events_the_swift_reader_takes() {
    let endpoint = spawn_hub(hub(vec![("Acme/Plain-Model", plain_repo())], &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let root_arg = root.to_str().expect("UTF-8 path");
    let run = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Plain-Model",
            "--progress-json",
            "--model-dir",
            root_arg,
        ],
    )
    .await;
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert_eq!(run.stderr, "", "--progress-json writes nothing to stderr");
    // Python's bytes: sort_keys, `, ` and `: ` separators.
    assert_eq!(
        run.stdout.lines().next(),
        Some(r#"{"event": "resolving", "repo_id": "Acme/Plain-Model"}"#)
    );
    let events = run.lines();
    let mut expected = vec!["resolving", "start"];
    expected.extend(std::iter::repeat_n("progress", 6));
    expected.extend(["verifying", "complete", "result"]);
    assert_eq!(kinds(&events), expected);

    let dest = root.join("Acme--Plain-Model");
    let dest_text = dest.to_str().expect("UTF-8 path");
    expect_keys(&events[0], RESOLVING, "resolving");
    expect_keys(&events[1], START, "start");
    assert_eq!(events[1]["size_bytes"], 0);
    assert_eq!(events[1]["total_bytes"], total(&plain_repo()));
    for event in &events[2..8] {
        expect_keys(event, PROGRESS, "progress");
        assert_eq!(event["path"], dest_text);
        assert_eq!(event["stalled_s"], 0);
        assert_eq!(event["message"], "Downloading model files");
    }
    expect_keys(&events[8], VERIFYING, "verifying");
    expect_keys(&events[9], COMPLETE, "complete");
    assert_eq!(events[9]["size_bytes"], events[1]["total_bytes"]);
    assert_eq!(events[9]["delta_bytes"], events[1]["total_bytes"]);
    let result = &events[10];
    expect_keys(result, RESULT, "result");
    expect_keys(&result["validation"], VALIDATION, "validation");
    assert_eq!(result["validation"]["ok"], true);
    assert_eq!(result["path"], dest_text);
    assert_eq!(result["cache_dir"], root_arg);
    assert_eq!(result["reused_existing"], false);

    for event in &events {
        let python: &[&str] = match event["event"].as_str().expect("a kind") {
            "resolving" => RESOLVING,
            "start" => START,
            "progress" => PROGRESS,
            "verifying" => VERIFYING,
            "complete" => COMPLETE,
            _ => RESULT,
        };
        check_swift(event, python);
    }
    // The size grows to the total and the last progress reaches it.
    assert_eq!(events[7]["size_bytes"], events[1]["total_bytes"]);

    // A second pull finds every file in place: Python's reused `complete`.
    let again = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Plain-Model",
            "--progress-json",
            "--model-dir",
            root_arg,
        ],
    )
    .await;
    assert_eq!(again.code, 0, "{}", again.stderr);
    let events = again.lines();
    assert_eq!(kinds(&events), ["resolving", "complete", "result"]);
    expect_keys(&events[1], COMPLETE_REUSED, "reused complete");
    assert_eq!(events[1]["reused_existing"], true);
    assert_eq!(events[1]["delta_bytes"], 0);
    assert_eq!(events[2]["reused_existing"], true);
    check_swift(&events[1], COMPLETE_REUSED);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_broken_body_announces_a_retry_and_still_lands() {
    let endpoint = spawn_hub(hub(
        vec![("Acme/Plain-Model", plain_repo())],
        &["model-00001.safetensors"],
    ))
    .await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let run = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Plain-Model",
            "--progress-json",
            // Python's name for the model root.
            "--cache-dir",
            root.to_str().expect("UTF-8 path"),
        ],
    )
    .await;
    assert_eq!(run.code, 0, "{}", run.stderr);
    let events = run.lines();
    let retrying: Vec<&Value> = events
        .iter()
        .filter(|event| event["event"] == "retrying")
        .collect();
    assert_eq!(retrying.len(), 1, "{events:?}");
    expect_keys(retrying[0], RETRYING, "retrying");
    check_swift(retrying[0], RETRYING);
    assert_eq!(retrying[0]["attempt"], 1);
    assert_eq!(retrying[0]["max_attempts"], 3);
    // The body broke after three bytes; how many reached the `.part`
    // depends on the transport, but never more than three.
    assert!(retrying[0]["byte_offset"].as_u64().is_some_and(|n| n <= 3));
    assert_eq!(retrying[0]["phase"], "download");
    assert_eq!(retrying[0]["file"], "model-00001.safetensors");
    assert_eq!(events.last().expect("a last event")["event"], "result");
    let landed = std::fs::read(root.join("Acme--Plain-Model/model-00001.safetensors"))
        .expect("the file landed");
    assert_eq!(landed, vec![7u8; 2000]);
}

#[tokio::test(flavor = "multi_thread")]
async fn json_prints_one_pretty_result_and_nothing_else() {
    let endpoint = spawn_hub(hub(vec![("Acme/Plain-Model", plain_repo())], &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let run = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Plain-Model",
            "--json",
            "--model-dir",
            root.to_str().expect("UTF-8 path"),
        ],
    )
    .await;
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert_eq!(run.stderr, "", "--json writes nothing to stderr");
    // indent=2, sort_keys=True: the first keys, in order, one per line.
    assert!(
        run.stdout.starts_with("{\n  \"cache_dir\": \"")
            && run.stdout.contains("\n  \"disk_bytes\": ")
            && run
                .stdout
                .contains("\n  \"validation\": {\n    \"contract_arch_id\": \"plain\","),
        "{}",
        run.stdout
    );
    assert!(run.stdout.ends_with("}\n"));
    let result: Value = serde_json::from_str(&run.stdout).expect("one JSON document");
    let mut keys: Vec<&str> = RESULT.to_vec();
    keys.retain(|key| *key != "event");
    expect_keys(&result, &keys, "--json result");
    expect_keys(&result["validation"], VALIDATION, "validation");
    assert_eq!(result["repo_id"], "Acme/Plain-Model");
    assert_eq!(result["size_bytes"], total(&plain_repo()));
    assert_eq!(result["has_config"], true);
    assert_eq!(result["has_runtime_contract"], true);
    assert_eq!(result["started_size_bytes"], 0);
    assert!(result.get("optional_drafter").is_none());
}

#[tokio::test(flavor = "multi_thread")]
async fn progress_json_wins_when_both_flags_are_given() {
    let endpoint = spawn_hub(hub(vec![("Acme/Plain-Model", plain_repo())], &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let run = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Plain-Model",
            "--json",
            "--progress-json",
            "--model-dir",
            root.to_str().expect("UTF-8 path"),
        ],
    )
    .await;
    assert_eq!(run.code, 0, "{}", run.stderr);
    let events = run.lines();
    assert_eq!(events.first().expect("lines")["event"], "resolving");
    assert_eq!(events.last().expect("lines")["event"], "result");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_repository_fails_in_both_modes() {
    let endpoint = spawn_hub(hub(vec![("Acme/Plain-Model", plain_repo())], &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let root_arg = root.to_str().expect("UTF-8 path");

    let run = pull(
        home.path(),
        &endpoint,
        &["Acme/Missing", "--progress-json", "--model-dir", root_arg],
    )
    .await;
    assert_eq!(run.code, 1);
    assert_eq!(run.stderr, "");
    let events = run.lines();
    assert_eq!(kinds(&events), ["resolving", "failed"]);
    let failed = &events[1];
    expect_keys(failed, FAILED, "failed");
    check_swift(failed, FAILED);
    assert_eq!(failed["error"], "pull_failed");
    assert_eq!(failed["model"], "Acme/Missing");
    assert_eq!(
        failed["message"],
        "Hugging Face could not find Acme/Missing. Check the model name, then retry."
    );
    assert_eq!(failed["message"], failed["detail"]);
    assert_eq!(failed["phase"], "metadata");
    assert_eq!(failed["http_status"], 404);
    assert_eq!(failed["file"], Value::Null);

    let run = pull(
        home.path(),
        &endpoint,
        &["Acme/Missing", "--json", "--model-dir", root_arg],
    )
    .await;
    assert_eq!(run.code, 1);
    assert_eq!(run.stderr, "");
    let document: Value = serde_json::from_str(&run.stdout).expect("one JSON document");
    expect_keys(&document, FAILED_DOCUMENT, "--json failure");
    assert_eq!(document["error"], "pull failed");
    assert_eq!(document["http_status"], 404);
    assert_eq!(document["phase"], "metadata");
    assert!(run.stdout.starts_with("{\n  \"cancel_origin\": null,"));
    assert!(!root.exists(), "a missing repository leaves no folder");
}

/// A `models/Foo` argument is a folder in the working tree, not a repository:
/// Python's `pull_model` refuses it before it makes any request at all
/// (`mtplx/hf_loader.py:4400-4402`).
#[tokio::test(flavor = "multi_thread")]
async fn a_local_folder_refuses_to_pull_in_every_mode() {
    let endpoint = spawn_hub(hub(vec![("Acme/Plain-Model", plain_repo())], &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let root_arg = root.to_str().expect("UTF-8 path");
    let detail = "pull requires a Hugging Face repo id or URL, got: models/Foo";

    let run = pull(
        home.path(),
        &endpoint,
        &["models/Foo", "--model-dir", root_arg],
    )
    .await;
    assert_eq!(run.code, 1, "a refusal is a failed pull");
    assert_eq!(run.stdout, "");
    assert!(
        run.stderr.contains(detail),
        "the human path says what Python says: {}",
        run.stderr
    );
    assert!(
        !run.stderr.contains("pulling "),
        "the refusal comes before any transfer note: {}",
        run.stderr
    );

    let run = pull(
        home.path(),
        &endpoint,
        &["models/Foo", "--json", "--model-dir", root_arg],
    )
    .await;
    assert_eq!(run.code, 1);
    assert_eq!(run.stderr, "");
    let document: Value = serde_json::from_str(&run.stdout).expect("one JSON document");
    expect_keys(&document, FAILED_DOCUMENT, "--json refusal");
    assert_eq!(document["error"], "pull failed");
    assert_eq!(document["model"], "models/Foo");
    assert_eq!(document["detail"], detail);
    assert_eq!(document["phase"], "download");
    assert_eq!(document["http_status"], Value::Null);
    assert!(
        document.get("hint").is_none(),
        "a refusal is not a network failure"
    );

    let run = pull(
        home.path(),
        &endpoint,
        &["models/Foo", "--progress-json", "--model-dir", root_arg],
    )
    .await;
    assert_eq!(run.code, 1);
    assert_eq!(run.stderr, "");
    let events = run.lines();
    assert_eq!(kinds(&events), ["resolving", "failed"]);
    assert_eq!(events[0]["repo_id"], "models/Foo");
    expect_keys(&events[1], FAILED, "failed");
    assert_eq!(events[1]["error"], "pull_failed");
    assert_eq!(events[1]["message"], detail);
    assert_eq!(events[1]["detail"], detail);

    assert!(!root.exists(), "a refused pull creates no model root");
    assert!(
        !home.path().join("unused-models").exists(),
        "and writes nothing through the default one"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_file_names_its_phase_and_file() {
    // The tree lists a file the resolve route then refuses.
    let mut repo = plain_repo();
    repo.push(("zzz-missing.bin", vec![1u8; 4]));
    let mut fake = hub(vec![("Acme/Plain-Model", repo)], &[]);
    Arc::get_mut(&mut fake)
        .expect("the Hub is not shared yet")
        .hidden
        .insert("zzz-missing.bin".to_string());
    let endpoint = spawn_hub(fake).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let run = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Plain-Model",
            "--progress-json",
            "--model-dir",
            root.to_str().expect("UTF-8 path"),
        ],
    )
    .await;
    assert_eq!(run.code, 1);
    let events = run.lines();
    let failed = events.last().expect("a last event");
    assert_eq!(failed["event"], "failed");
    assert_eq!(failed["phase"], "download");
    assert_eq!(failed["file"], "zzz-missing.bin");
    assert_eq!(failed["http_status"], 404);
}

fn qwen4_repo() -> Files {
    plain_repo()
}

/// A safetensors file of one 300-byte tensor.
fn safetensors() -> Vec<u8> {
    let header = br#"{"w":{"dtype":"U8","shape":[300],"data_offsets":[0,300]}}"#;
    let length = u64::try_from(header.len()).expect("a short header");
    let mut file = length.to_le_bytes().to_vec();
    file.extend_from_slice(header);
    file.extend_from_slice(&[5; 300]);
    file
}

fn drafter_repo() -> Files {
    vec![
        ("config.json", br#"{"model_type": "drafter"}"#.to_vec()),
        ("model.safetensors", safetensors()),
    ]
}

/// The host's memory, as Python's drafter check reads it.
fn host_ram() -> u64 {
    let output = Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .expect("sysctl runs");
    String::from_utf8(output.stdout)
        .expect("UTF-8")
        .trim()
        .parse()
        .expect("a byte count")
}

#[tokio::test(flavor = "multi_thread")]
async fn no_drafter_skips_the_fetch_and_the_default_makes_it() {
    let repos = vec![
        ("Acme/Qwen4-35B-A3B-Fake", qwen4_repo()),
        ("RadixArk/Qwen4-35B-A3B-Dflash2", drafter_repo()),
    ];
    let endpoint = spawn_hub(hub(repos, &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let root_arg = root.to_str().expect("UTF-8 path");
    let drafter_dir = root.join("Acme--Qwen4-35B-A3B-Fake/block_drafter");

    let skipped = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Qwen4-35B-A3B-Fake",
            "--json",
            "--no-drafter",
            "--model-dir",
            root_arg,
        ],
    )
    .await;
    assert_eq!(skipped.code, 0, "{}", skipped.stderr);
    let result: Value = serde_json::from_str(&skipped.stdout).expect("one JSON document");
    assert!(result.get("optional_drafter").is_none());
    assert!(!drafter_dir.exists());

    let fetched = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Qwen4-35B-A3B-Fake",
            "--progress-json",
            "--model-dir",
            root_arg,
        ],
    )
    .await;
    assert_eq!(fetched.code, 0, "{}", fetched.stderr);
    let events = fetched.lines();
    let result = events.last().expect("a result");
    assert_eq!(result["event"], "result");
    // Python fetches only on hosts with the drafter's memory floor (36 GiB
    // for this family); a smaller host skips it silently.
    if host_ram() >= 36 << 30 {
        assert_eq!(result["optional_drafter"]["attempted"], true);
        assert_eq!(result["optional_drafter"]["installed"], true);
        assert_eq!(
            result["optional_drafter"]["drafter_repo_id"],
            "RadixArk/Qwen4-35B-A3B-Dflash2"
        );
        assert_eq!(
            result["optional_drafter"]["size_bytes"],
            total(&drafter_repo())
        );
        assert_eq!(
            result["optional_drafter"]["destination"],
            drafter_dir.to_str().expect("UTF-8 path")
        );
        assert!(drafter_dir.join("config.json").is_file());
        let drafter_events: Vec<&Value> = events
            .iter()
            .filter(|event| event["repo_id"] == "RadixArk/Qwen4-35B-A3B-Dflash2")
            .collect();
        assert_eq!(
            drafter_events
                .iter()
                .map(|event| event["event"].as_str().expect("a kind"))
                .collect::<Vec<_>>(),
            ["start", "progress", "progress", "complete"]
        );
        expect_keys(drafter_events[0], START_DRAFTER, "drafter start");
        expect_keys(drafter_events[1], PROGRESS, "drafter progress");
        expect_keys(drafter_events[3], COMPLETE_DRAFTER, "drafter complete");
        // The pack's own `complete` comes first, then the drafter's lines.
        let order = kinds(&events);
        let pack_complete = order
            .iter()
            .position(|kind| *kind == "complete")
            .expect("complete");
        assert_eq!(events[pack_complete]["repo_id"], "Acme/Qwen4-35B-A3B-Fake");
        assert!(pack_complete < events.len() - 2);
        assert_eq!(order.last(), Some(&"result"));
    } else {
        assert!(result.get("optional_drafter").is_none());
    }
}

/// A drafter that does not verify is not left in the pack, and the pull of
/// the pack still succeeds.
#[tokio::test(flavor = "multi_thread")]
async fn a_drafter_with_unreadable_weights_is_refused_and_the_pack_kept() {
    let drafter = vec![
        ("config.json", br#"{"model_type": "drafter"}"#.to_vec()),
        ("model.safetensors", vec![5u8; 300]),
    ];
    let repos = vec![
        ("Acme/Qwen4-35B-A3B-Fake", qwen4_repo()),
        ("RadixArk/Qwen4-35B-A3B-Dflash2", drafter),
    ];
    let endpoint = spawn_hub(hub(repos, &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let root_arg = root.to_str().expect("UTF-8 path");
    let pulled = pull(
        home.path(),
        &endpoint,
        &["Acme/Qwen4-35B-A3B-Fake", "--json", "--model-dir", root_arg],
    )
    .await;
    assert_eq!(pulled.code, 0, "{}", pulled.stderr);
    let result: Value = serde_json::from_str(&pulled.stdout).expect("one JSON document");
    let pack = root.join("Acme--Qwen4-35B-A3B-Fake");
    assert!(pack.join("config.json").is_file());
    assert!(!pack.join("block_drafter").exists());
    assert!(!pack.join(".block_drafter.staging").exists());
    if host_ram() >= 36 << 30 {
        assert_eq!(
            result["optional_drafter"],
            serde_json::json!({
                "attempted": true,
                "installed": false,
                "fallback": "mtp",
                "error": "downloaded optional drafter RadixArk/Qwen4-35B-A3B-Dflash2 is \
                          incomplete or corrupt: invalid config.json or .safetensors weight file",
            })
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn the_default_output_is_unchanged() {
    let endpoint = spawn_hub(hub(vec![("Acme/Plain-Model", plain_repo())], &[])).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let run = pull(
        home.path(),
        &endpoint,
        &[
            "Acme/Plain-Model",
            "--model-dir",
            root.to_str().expect("UTF-8 path"),
        ],
    )
    .await;
    assert_eq!(run.code, 0, "{}", run.stderr);
    assert_eq!(
        run.stdout,
        format!("{}\n", root.join("Acme--Plain-Model").display())
    );
    assert!(run.stderr.starts_with("pulling Acme/Plain-Model into "));
    assert!(run.stderr.contains("6 files, "));
    assert!(run.stderr.contains("downloaded "));
}

#[tokio::test(flavor = "multi_thread")]
async fn sigint_during_a_pull_ends_with_cancelled_and_exit_130() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    let mut fake = hub(vec![("Acme/Plain-Model", plain_repo())], &[]);
    Arc::get_mut(&mut fake)
        .expect("the Hub is not shared yet")
        .slow
        .insert("model-00001.safetensors".to_string());
    let endpoint = spawn_hub(fake).await;
    let home = tempfile::tempdir().expect("a temporary HOME");
    let root = home.path().join("models");
    let lines = tokio::task::spawn_blocking(move || {
        let mut child = Command::new(env!("CARGO_BIN_EXE_mtplx-rs"))
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", home.path())
            .args(["pull", "Acme/Plain-Model", "--progress-json", "--endpoint"])
            .arg(&endpoint)
            .arg("--model-dir")
            .arg(&root)
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn mtplx-rs");
        let mut reader = BufReader::new(child.stdout.take().expect("piped stdout"));
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            assert!(
                reader.read_line(&mut line).expect("read a line") > 0,
                "{lines:?}"
            );
            let started = line.contains("\"event\": \"start\"");
            lines.push(line);
            if started {
                break;
            }
        }
        let pid = i32::try_from(child.id()).expect("a pid");
        // SAFETY: `kill` takes a pid and a signal number and touches no memory.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGINT) }, 0);
        for line in reader.lines() {
            lines.push(line.expect("read a line"));
        }
        let status = child.wait().expect("the child exits");
        (status.code(), lines)
    })
    .await
    .expect("the pull thread finishes");
    assert_eq!(lines.0, Some(130));
    let last: Value = serde_json::from_str(lines.1.last().expect("a last line")).expect("JSON");
    assert_eq!(last["event"], "cancelled");
    assert_eq!(last["cancel_origin"], "signal_or_interrupt");
    assert_eq!(last["model"], "Acme/Plain-Model");
    assert_eq!(last["http_status"], Value::Null);
}
