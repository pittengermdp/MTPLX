//! `mtplx-rs models --update`, `--install-drafter` and `--repair-file`, and
//! `pull` of stale packs, its `--repair-file` and vision shard check, against
//! Python's answers, recorded by `rust/tools/contract/record_cli_update.py`, plus the
//! safety the port must keep: an update that fails or is interrupted leaves
//! the installed pack byte-identical.
//!
//! Each case builds the recorder's setup (stored whole in `index.json`) in a
//! fresh temporary directory, serves the same manifest and Hub routes from a
//! fake server on 127.0.0.1, runs the built `mtplx-rs` there with the
//! recorder's environment (and nothing else from the real one), and
//! compares the exit code, stdout, stderr, the files fetched and the files
//! left behind.
//!
//! Where the port differs from Python on purpose, the comparison says so
//! (see [`Deviations`]): it takes no Hub metadata request into account,
//! drops a `start` event's `disk_bytes` and Python's progress bar, and for
//! `--json` updates (which Python runs through
//! `huggingface_hub.snapshot_download`) checks that the port fetched only
//! files Python fetched, with the failure Python's structured path reports.
//! A `pull` says and records the revision it asked for (`main`), where
//! Python says `null`, and has its own text output. With `--json` it does
//! what Python's `--progress-json` does: Python's `--json` pull goes through
//! `snapshot_download`, which fetches every file again, overwrites a file the
//! user edited, and succeeds when the Hub refuses a file.
//! The lock files left behind are compared as they are: both keep theirs,
//! at the same names.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt as _;
use serde_json::{Map, Value, json};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cli/update");
/// The timing fields the recorder writes as `"$TIME"`.
const TIMING_KEYS: [&str; 3] = ["rate_bps", "elapsed_s", "interval_s"];

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).expect("read the fixture");
    serde_json::from_str(&text).expect("the fixture is JSON")
}

fn index() -> Value {
    read_json(&Path::new(FIXTURES).join("index.json"))
}

fn fixture(name: &str) -> Value {
    read_json(&Path::new(FIXTURES).join(format!("{name}.json")))
}

fn text<'a>(value: &'a Value, what: &str) -> &'a str {
    value
        .as_str()
        .unwrap_or_else(|| panic!("{what} is a string"))
}

// ---- The fake server ------------------------------------------------------

/// The recorder's `FakeServer`: the manifest and the Hub's model-info, tree
/// and resolve routes, with a request log.
struct Fake {
    setup: Value,
    manifest_path: String,
    /// `(method, path, range)` per request.
    requests: Mutex<Vec<(String, String, Option<String>)>>,
    /// `Owner/Name/file`s whose body breaks after three bytes, every time.
    torn: BTreeSet<String>,
    /// `Owner/Name/file`s whose resolve route stalls for a minute.
    slow: BTreeSet<String>,
}

impl Fake {
    fn json(status: u16, body: String) -> Response {
        let status = StatusCode::from_u16(status).expect("a valid status");
        (status, [("Content-Type", "application/json")], body).into_response()
    }

    fn missing() -> Response {
        Self::json(404, r#"{"error": "Repository not found"}"#.to_owned())
    }

    /// `main` names the repository's head; any other revision must be one.
    fn revision<'a>(repo: &'a Value, revision: &'a str) -> Option<&'a str> {
        let sha = if revision == "main" {
            text(&repo["main"], "main")
        } else {
            revision
        };
        repo["revisions"].get(sha).map(|_| sha)
    }

    async fn answer(&self, path: &str, range: Option<&str>) -> Response {
        if path == self.manifest_path {
            let status = self.setup["manifest_status"]
                .as_u64()
                .and_then(|status| u16::try_from(status).ok())
                .expect("a manifest status");
            return Self::json(status, self.setup["manifest"].to_string());
        }
        let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
        if parts.len() >= 4 && parts[..2] == ["api", "models"] {
            return self.api(&parts);
        }
        if parts.len() >= 5 && parts[2] == "resolve" {
            return self.resolve(&parts, range).await;
        }
        Self::missing()
    }

    /// The commits of `repo` from `revision` back, newest first: the setups
    /// number them in order.
    fn commits(repo: &Value, revision: &str) -> Vec<String> {
        let from = Self::revision(repo, revision).unwrap_or_default();
        let mut commits: Vec<String> = repo["revisions"]
            .as_object()
            .expect("revisions")
            .keys()
            .filter(|commit| commit.as_str() <= from)
            .cloned()
            .collect();
        commits.sort();
        commits.reverse();
        commits
    }

    /// `api/models/{repo}/paths-info/{commit}` for the one path asked for,
    /// with the commit that last changed it. (Python does not ask.)
    fn paths_info(&self, path: &str, wanted: &Value) -> Response {
        let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
        let Some(repo) = self.setup["hub"].get(format!("{}/{}", parts[2], parts[3])) else {
            return Self::missing();
        };
        let blob = |commit: &str| {
            repo["revisions"][commit]
                .as_array()
                .expect("siblings")
                .iter()
                .find(|sibling| sibling["rfilename"] == wanted["paths"][0])
                .map(|sibling| sibling["blobId"].clone())
        };
        let commits = Self::commits(repo, parts[5]);
        let Some(now) = commits.first().and_then(|commit| blob(commit)) else {
            return Self::json(200, "[]".to_owned());
        };
        let changed = commits
            .iter()
            .take_while(|commit| blob(commit).as_ref() == Some(&now))
            .last();
        let entry = json!([{
            "type": "file",
            "path": wanted["paths"][0],
            "oid": now,
            "lastCommit": { "id": changed },
        }]);
        Self::json(200, entry.to_string())
    }

    /// `api/models/{repo}[/revision/{rev}]`, `api/models/{repo}/tree/{rev}`
    /// and `api/models/{repo}/commits/{rev}`.
    fn api(&self, parts: &[&str]) -> Response {
        let repo_id = format!("{}/{}", parts[2], parts[3]);
        let Some(repo) = self.setup["hub"].get(&repo_id) else {
            return Self::missing();
        };
        if parts.len() == 4 || (parts.len() == 6 && parts[4] == "revision") {
            let Some(sha) = Self::revision(repo, parts.get(5).copied().unwrap_or("main")) else {
                return Self::missing();
            };
            let info = json!({"id": repo_id, "sha": sha, "siblings": repo["revisions"][sha]});
            return Self::json(200, info.to_string());
        }
        if parts.len() == 6 && parts[4] == "commits" {
            let commits: Vec<Value> = Self::commits(repo, parts[5])
                .into_iter()
                .map(|commit| json!({ "id": commit }))
                .collect();
            return Self::json(200, Value::from(commits).to_string());
        }
        if parts.len() == 6 && parts[4] == "tree" {
            let Some(sha) = Self::revision(repo, parts[5]) else {
                return Self::missing();
            };
            let entries: Vec<Value> = repo["revisions"][sha]
                .as_array()
                .expect("siblings")
                .iter()
                .map(|sibling| {
                    let mut entry = json!({
                        "type": "file",
                        "path": sibling["rfilename"],
                        "size": sibling["size"],
                        "oid": sibling["blobId"],
                    });
                    if let Some(lfs) = sibling.get("lfs") {
                        entry["lfs"] = json!({
                            "oid": lfs["sha256"],
                            "size": lfs["size"],
                            "pointerSize": lfs["pointerSize"],
                        });
                    }
                    entry
                })
                .collect();
            return Self::json(200, Value::from(entries).to_string());
        }
        Self::missing()
    }

    /// `{repo}/resolve/{rev}/{file}`: the file's bytes, or the recorder's
    /// "Entry not found" for a broken one.
    async fn resolve(&self, parts: &[&str], range: Option<&str>) -> Response {
        let repo_id = format!("{}/{}", parts[0], parts[1]);
        let Some(repo) = self.setup["hub"].get(&repo_id) else {
            return Self::missing();
        };
        let Some(sha) = Self::revision(repo, parts[3]) else {
            return Self::missing();
        };
        let name = parts[4..].join("/");
        let key = format!("{repo_id}/{name}");
        let broken = self.setup["broken"]
            .as_array()
            .is_some_and(|broken| broken.iter().any(|entry| entry == key.as_str()));
        let Some(content) = repo["contents"][sha].get(&name).and_then(Value::as_str) else {
            return Self::json(404, r#"{"error": "Entry not found"}"#.to_owned());
        };
        if broken {
            return Self::json(404, r#"{"error": "Entry not found"}"#.to_owned());
        }
        if self.slow.contains(&key) {
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        }
        let bytes = content.as_bytes();
        let start = range
            .and_then(|range| range.strip_prefix("bytes="))
            .and_then(|spec| spec.split('-').next())
            .and_then(|start| start.parse::<usize>().ok());
        let status = if start.is_some() {
            StatusCode::PARTIAL_CONTENT
        } else {
            StatusCode::OK
        };
        let body = &bytes[start.unwrap_or(0).min(bytes.len())..];
        if self.torn.contains(&key) {
            // Three bytes, a pause (so they reach the client), then the
            // connection breaks: a body error.
            let first = Bytes::copy_from_slice(&body[..body.len().min(3)]);
            let chunks = futures_util::stream::once(async move { Ok(first) }).chain(
                futures_util::stream::once(async {
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    Err(std::io::Error::other("the fake Hub broke the body"))
                }),
            );
            return (status, Body::from_stream(chunks)).into_response();
        }
        (status, body.to_vec()).into_response()
    }

    /// The files fetched: `GET` resolve paths, sorted.
    fn fetched(&self) -> Vec<String> {
        let mut fetched: Vec<String> = self
            .requests
            .lock()
            .expect("the request log")
            .iter()
            .filter(|(method, path, _)| method == "GET" && path.contains("/resolve/"))
            .map(|(_, path, _)| path.clone())
            .collect();
        fetched.sort();
        fetched
    }

    /// The ranges each resolve request asked for.
    fn ranges(&self) -> Vec<(String, Option<String>)> {
        self.requests
            .lock()
            .expect("the request log")
            .iter()
            .filter(|(_, path, _)| path.contains("/resolve/"))
            .map(|(_, path, range)| (path.clone(), range.clone()))
            .collect()
    }

    fn manifest_requests(&self) -> usize {
        self.requests
            .lock()
            .expect("the request log")
            .iter()
            .filter(|(_, path, _)| *path == self.manifest_path)
            .count()
    }
}

async fn handle(State(fake): State<Arc<Fake>>, request: Request) -> Response {
    let path = request.uri().path().to_owned();
    let range = request
        .headers()
        .get("range")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    fake.requests.lock().expect("the request log").push((
        request.method().as_str().to_owned(),
        path.clone(),
        range.clone(),
    ));
    if path.contains("/paths-info/") {
        let body = axum::body::to_bytes(request.into_body(), 4096)
            .await
            .expect("a body");
        let wanted = serde_json::from_slice(&body).expect("a JSON body");
        return fake.paths_info(&path, &wanted);
    }
    fake.answer(&path, range.as_deref()).await
}

/// What a test changes about the recorder's server.
#[derive(Default)]
struct Faults {
    torn: &'static [&'static str],
    slow: &'static [&'static str],
}

/// Serve `setup` on 127.0.0.1; the base URL and the shared state.
async fn serve(setup: &Value, faults: &Faults) -> (String, Arc<Fake>) {
    let fake = Arc::new(Fake {
        setup: setup.clone(),
        manifest_path: text(&index()["manifest_path"], "manifest_path").to_owned(),
        requests: Mutex::new(Vec::new()),
        torn: faults.torn.iter().map(|key| (*key).to_owned()).collect(),
        slow: faults.slow.iter().map(|key| (*key).to_owned()).collect(),
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the fake server");
    let addr = listener.local_addr().expect("the local address");
    let app = Router::new().fallback(handle).with_state(Arc::clone(&fake));
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("the fake server serves");
    });
    (format!("http://{addr}"), fake)
}

// ---- The setup and the run ------------------------------------------------

/// The recorder's `build`: the setup's files and symlinks under `tmp`.
fn build(tmp: &Path, setup: &Value) {
    for (rel, content) in setup["files"].as_object().expect("files") {
        let path = tmp.join(rel);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("create the parent");
        std::fs::write(&path, text(content, rel)).expect("write the file");
    }
    for (rel, target) in setup["symlinks"].as_object().expect("symlinks") {
        let path = tmp.join(rel);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("create the parent");
        std::os::unix::fs::symlink(text(target, rel), &path).expect("make the symlink");
    }
}

/// A fresh temporary directory, by its real path (as the recorder's
/// `Path.resolve()`).
fn temp_dir() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let real = dir.path().canonicalize().expect("the real path");
    (dir, real)
}

/// The run's environment: the recorder's, and nothing from the real one.
fn command(tmp: &Path, server: &str) -> Command {
    let manifest_url = format!(
        "{server}{}",
        text(&index()["manifest_path"], "manifest_path")
    );
    let mut command = Command::new(env!("CARGO_BIN_EXE_mtplx-rs"));
    command
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .env("HOME", tmp)
        .env("MTPLX_APP_SETTINGS_PATH", tmp.join("settings.json"))
        .env("MTPLX_MODEL_DIR", tmp.join("models"))
        .env("HF_ENDPOINT", server)
        .env("MTPLX_MODELS_MANIFEST_URL", manifest_url)
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .env("COLUMNS", "100")
        .current_dir(tmp);
    command
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

impl Run {
    fn events(&self) -> Vec<Value> {
        self.stdout
            .lines()
            .map(|line| serde_json::from_str(line).expect("every stdout line is JSON"))
            .collect()
    }
}

/// Run `mtplx-rs <argv>` (`$TMP` replaced by `tmp`) against `server`.
async fn run(tmp: &Path, server: &str, argv: &[&str]) -> Run {
    let tmp_text = tmp.to_string_lossy().into_owned();
    let argv: Vec<String> = argv
        .iter()
        .map(|arg| arg.replace("$TMP", &tmp_text))
        .collect();
    let mut command = command(tmp, server);
    tokio::task::spawn_blocking(move || {
        let output = command.args(&argv).output().expect("run mtplx-rs");
        Run {
            code: output.status.code().expect("exited normally"),
            stdout: String::from_utf8(output.stdout).expect("UTF-8 stdout"),
            stderr: String::from_utf8(output.stderr).expect("UTF-8 stderr"),
        }
    })
    .await
    .expect("the run finishes")
}

/// The recorder's `snapshot`: every file (its text, `pulled_at` as
/// `$TIME`) and symlink under `models` and `extra`, by its path in `tmp`.
fn snapshot(tmp: &Path) -> BTreeMap<String, String> {
    fn walk(tmp: &Path, dir: &Path, out: &mut BTreeMap<String, String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries {
            let path = entry.expect("a directory entry").path();
            let rel = path
                .strip_prefix(tmp)
                .expect("inside tmp")
                .to_string_lossy()
                .into_owned();
            let kind = std::fs::symlink_metadata(&path).expect("metadata");
            if kind.file_type().is_symlink() {
                let target = std::fs::read_link(&path).expect("a link target");
                out.insert(rel, format!("-> {}", target.display()));
            } else if kind.is_dir() {
                walk(tmp, &path, out);
            } else {
                let bytes = std::fs::read(&path).expect("read a file");
                out.insert(rel, scrub_pulled_at(&String::from_utf8_lossy(&bytes)));
            }
        }
    }
    let mut out = BTreeMap::new();
    for top in ["models", "extra"] {
        walk(tmp, &tmp.join(top), &mut out);
    }
    out
}

fn scrub_pulled_at(text: &str) -> String {
    match text.find("\"pulled_at\": \"") {
        Some(start) => {
            let value = start + "\"pulled_at\": \"".len();
            let end = text[value..]
                .find('"')
                .map_or(text.len(), |end| value + end);
            format!("{}$TIME{}", &text[..value], &text[end..])
        }
        None => text.to_owned(),
    }
}

/// A hidden `.<name>.lock` file.
fn is_lock(rel: &str) -> bool {
    let name = Path::new(rel);
    name.file_name()
        .is_some_and(|name| name.to_string_lossy().starts_with('.'))
        && name
            .extension()
            .is_some_and(|extension| extension == "lock")
}

// ---- The comparison -------------------------------------------------------

/// Where the port differs from Python on purpose, per case.
struct Deviations {
    /// A `--json` update: Python fetches through `snapshot_download`, the
    /// port through the staged delta. With `--repair-file` Python stages a
    /// delta too.
    snapshot_download: bool,
    /// A `pull`: see [`pull_stdout`] and [`pull_tree_text`].
    pull: bool,
    /// A `pull` that prints text: the port's own, except a refusal's.
    own_text: bool,
}

impl Deviations {
    fn of(argv: &[&str]) -> Self {
        let structured = argv.contains(&"--json") || argv.contains(&"--progress-json");
        Self {
            snapshot_download: argv.contains(&"--update")
                && argv.contains(&"--json")
                && !argv.contains(&"--repair-file"),
            pull: argv[0] == "pull",
            own_text: argv[0] == "pull" && !structured,
        }
    }
}

/// The cases where Python takes a pack without a pull marker as it is. The
/// port verifies every file of such a pack and records its marker, so these
/// have their own test, with the files it fetches.
const PYTHON_REUSES: [(&str, &[&str]); 3] = [
    ("pull_vision_same_progress", &[]),
    (
        "pull_vision_other_owner_progress",
        &["model-vision.safetensors"],
    ),
    ("pull_unmarked_plain_progress", &["tokenizer.json"]),
];

/// The `--json` update where Python's `snapshot_download` overwrites the
/// file the user edited. The port fails as Python's `--progress-json` update
/// does, so it has its own test.
const PYTHON_OVERWRITES: &str = "update_edited_json";

/// The recording a case is compared with: its own, but for a `pull --json`
/// that repairs nothing its `--progress-json` twin's.
fn answer_name(name: &str, argv: &[&str]) -> String {
    if argv[0] == "pull" && argv.contains(&"--json") && !argv.contains(&"--repair-file") {
        name.replace("_json", "_progress")
    } else {
        name.to_owned()
    }
}

/// The document a `pull --json` prints for what the `--progress-json` run
/// `events` ended with: its `result`, or its `failed` event as
/// `pull_repair_broken_json` words one.
fn pull_document(events: &str) -> Value {
    let last = events.lines().last().expect("a last event");
    let mut document: Value = serde_json::from_str(last).expect("the last line is JSON");
    let map = document.as_object_mut().expect("an event is an object");
    if map.remove("event").is_some_and(|event| event == "failed") {
        map.remove("message");
        map.insert("error".to_owned(), json!("pull failed"));
        map.insert("elapsed_since_last_bytes_s".to_owned(), Value::Null);
    } else {
        map.insert("revision".to_owned(), json!("main"));
        map.remove("disk_bytes");
    }
    document
}

/// A `pull`'s stdout as compared, on top of [`comparable_stdout`]: Python's
/// `"revision": null` as the `main` the port names, no `disk_bytes` once the
/// marker (which holds that revision) is written.
fn pull_stdout(stdout: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for line in comparable_stdout(&stdout.replace("\"revision\": null", "\"revision\": \"main\"")) {
        let Ok(Value::Object(mut event)) = serde_json::from_str::<Value>(&line) else {
            if !line.trim_start().starts_with("\"disk_bytes\": ") {
                lines.push(line);
            }
            continue;
        };
        event.remove("disk_bytes");
        lines.push(Value::Object(event).to_string());
    }
    lines
}

/// Whether Python's events count a file being replaced as already there: a
/// `progress` that ends a file with no new bytes. The port counts the bytes
/// it fetched.
fn counts_replaced_files(stdout: &str) -> bool {
    stdout
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .any(|event| event["event"] == "progress" && event["delta_bytes"] == 0)
}

/// Whether Python's events count a stale file of the published size as
/// already there: the first `progress` is further along than the bytes kept
/// and the new ones. The port counts such a file once it is fetched
/// (`a_stale_pull_counts_the_bytes_it_has`).
fn counts_stale_files(stdout: &str) -> bool {
    let mut kept = None;
    for line in stdout.lines() {
        let Ok(event) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if event["event"] == "start" || event["event"] == "resume" {
            kept = event["size_bytes"].as_u64();
        } else if event["event"] == "progress" {
            let new = event["delta_bytes"].as_u64().unwrap_or(0);
            return new > 0
                && kept.is_some_and(|kept| event["size_bytes"].as_u64() != Some(kept + new));
        }
    }
    false
}

/// Compared lines without what [`counts_stale_files`] changes: a `progress`
/// event's `size_bytes`.
fn without_sizes_so_far(lines: Vec<String>) -> Vec<String> {
    lines
        .into_iter()
        .map(|line| match serde_json::from_str::<Value>(&line) {
            Ok(Value::Object(mut event)) if event["event"] == "progress" => {
                event.remove("size_bytes");
                Value::Object(event).to_string()
            }
            _ => line,
        })
        .collect()
}

/// Compared lines without what [`counts_replaced_files`] changes: a
/// `progress` event's `delta_bytes`, and `downloaded_bytes`, their sum.
fn without_new_bytes(lines: Vec<String>) -> Vec<String> {
    lines
        .into_iter()
        .map(|line| match serde_json::from_str::<Value>(&line) {
            Ok(Value::Object(mut event)) => {
                event.remove("downloaded_bytes");
                if event["event"] == "progress" {
                    event.remove("delta_bytes");
                }
                Value::Object(event).to_string()
            }
            _ => line,
        })
        .collect()
}

/// A file a `pull` left, as compared: a source marker's `null` revision as
/// `main`, and the transfer marker of a failed pull (the port's own) by its
/// presence. When Python `reused` the pack its marker stayed as it was; the
/// port writes it again, with its own engine version and revision.
fn pull_tree_text(rel: &str, content: &str, reused: bool) -> String {
    if rel.ends_with("/.mtplx-transfer.json") {
        return "$TRANSFER".to_owned();
    }
    if reused && rel.ends_with("/.mtplx-source.json") {
        let mut marker: Value = serde_json::from_str(content).expect("a marker is JSON");
        let map = marker.as_object_mut().expect("a marker is an object");
        map.remove("engine_version");
        map.remove("revision");
        return marker.to_string();
    }
    content.replace("\"revision\": null", "\"revision\": \"main\"")
}

/// One `--progress-json` line as compared: the timing fields as `$TIME`,
/// a failure's `elapsed_since_last_bytes_s` (Python's seconds, the port's
/// `null`) as `null`, and no `disk_bytes` on `start`/`resume` (the staging
/// folder's transfer marker is the port's own).
fn comparable_event(mut event: Value) -> Value {
    let Some(map) = event.as_object_mut() else {
        return event;
    };
    for key in TIMING_KEYS {
        if map.contains_key(key) {
            map.insert(key.to_owned(), json!("$TIME"));
        }
    }
    if map.contains_key("elapsed_since_last_bytes_s") {
        map.insert("elapsed_since_last_bytes_s".to_owned(), Value::Null);
    }
    if matches!(
        map.get("event").and_then(Value::as_str),
        Some("start" | "resume")
    ) {
        map.remove("disk_bytes");
    }
    event
}

/// Stdout as compared: events through [`comparable_event`] (Python's
/// `start` or `resume` before the Hub answered, `total_bytes` `null`,
/// dropped: the port's pull announces nothing it has not listed), Python's
/// progress bar line (`$PROGRESS`) dropped, a pretty document's elapsed
/// seconds `null`.
fn comparable_stdout(stdout: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for line in stdout.lines() {
        if line == "$PROGRESS" {
            continue;
        }
        if line.starts_with('{')
            && line.ends_with('}')
            && let Ok(event) = serde_json::from_str::<Value>(line)
        {
            let begins = event["event"] == "start" || event["event"] == "resume";
            if !begins || !event["total_bytes"].is_null() {
                lines.push(comparable_event(event).to_string());
            }
            continue;
        }
        match line.split_once("\"elapsed_since_last_bytes_s\": ") {
            Some((head, _)) if !line.ends_with("null,") && !line.ends_with("null") => {
                lines.push(format!("{head}\"elapsed_since_last_bytes_s\": null,"));
            }
            _ => lines.push(line.to_owned()),
        }
    }
    lines
}

/// Python's `snapshot_download` progress (`Fetching N files: $TQDM`) is
/// not the port's.
fn comparable_stderr(stderr: &str) -> String {
    if !stderr.contains("$TQDM") {
        return stderr.to_owned();
    }
    let mut kept = String::new();
    for line in stderr.lines() {
        if !line.is_empty() && !line.contains("$TQDM") {
            kept.push_str(line);
            kept.push('\n');
        }
    }
    kept
}

/// The `--json` update failure the port reports: the `failed` event of
/// Python's structured path (the `_progress` twin of the case), when the
/// recorder has one. A refusal before any transfer has none: Python's
/// `--json` row is the port's.
fn structured_failure(name: &str) -> Option<Value> {
    let twin_name = name.replace("_json", "_progress");
    if !Path::new(FIXTURES)
        .join(format!("{twin_name}.json"))
        .is_file()
    {
        return None;
    }
    let twin = fixture(&twin_name);
    let events = text(&twin["stdout"], "stdout");
    let failed = events
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|event| event["event"] == "failed")?;
    Some(json!({
        "repo_id": failed["model"],
        "error": failed["detail"],
        "phase": failed["phase"],
        "file": failed["file"],
        "elapsed_since_last_bytes_s": null,
        "http_status": failed["http_status"],
        "cancel_origin": failed["cancel_origin"],
    }))
}

/// The differences of a `--json` update's document from Python's: the
/// successes as Python's, a failure as Python's structured path words it.
fn snapshot_download_document(name: &str, expected: &str, actual: &str) -> Vec<String> {
    let expected: Value = serde_json::from_str(expected).expect("Python's document");
    let actual: Value = serde_json::from_str(actual).expect("the port's document");
    let mut want = expected.clone();
    if let (Some(rows), Some(failure)) = (want["updated"].as_array_mut(), structured_failure(name))
    {
        for row in rows.iter_mut().filter(|row| row.get("error").is_some()) {
            row.clone_from(&failure);
        }
    }
    if want == actual {
        Vec::new()
    } else {
        vec![format!(
            "{name}: the --json document\n--- want\n{want:#}\n--- got\n{actual:#}"
        )]
    }
}

/// One recorded case, run; the differences from Python's answer.
async fn check_case(index: &Value, case: &Value) -> Vec<String> {
    let name = text(&case["name"], "name");
    let setup = &index["setups"][text(&case["setup"], "setup")];
    let argv: Vec<&str> = case["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|arg| text(arg, "an argument"))
        .collect();
    let answer = answer_name(name, &argv);
    let expected = fixture(&answer);
    let deviations = Deviations::of(&argv);
    let (_dir, tmp) = temp_dir();
    build(&tmp, setup);
    let (server, fake) = serve(setup, &Faults::default()).await;
    let done = run(&tmp, &server, &argv).await;
    let tmp_text = tmp.to_string_lossy().into_owned();
    let scrub = |out: &str| out.replace(&tmp_text, "$TMP").replace(&server, "$SERVER");
    let differ = |what: &str, want: String, got: String| {
        (want != got).then(|| format!("{name}: {what}\n--- Python\n{want}\n--- Rust\n{got}"))
    };
    let mut differences: Vec<String> = Vec::new();
    differences.extend(differ(
        "exit code",
        expected["exit_code"].to_string(),
        done.code.to_string(),
    ));
    let (want_out, got_out) = (text(&expected["stdout"], "stdout"), scrub(&done.stdout));
    let refused = expected["exit_code"] == 2;
    if deviations.snapshot_download && want_out.contains("\"error\"") {
        differences.extend(snapshot_download_document(name, want_out, &got_out));
    } else if deviations.own_text && !refused {
        // The port's own text.
    } else if answer != name {
        let mut got: Value = serde_json::from_str(&got_out).expect("the port's document");
        if let Some(map) = got.as_object_mut() {
            map.remove("disk_bytes");
        }
        // As values: an event's keys are in another order.
        let want = pull_document(want_out);
        if want != got {
            differences.extend(differ("document", want.to_string(), got.to_string()));
        }
    } else {
        let comparable = |out: &str| {
            let mut lines = if deviations.pull {
                pull_stdout(out)
            } else {
                comparable_stdout(out)
            };
            if deviations.pull && counts_stale_files(want_out) {
                lines = without_sizes_so_far(lines);
            }
            if counts_replaced_files(want_out) {
                without_new_bytes(lines).join("\n")
            } else {
                lines.join("\n")
            }
        };
        differences.extend(differ("stdout", comparable(want_out), comparable(&got_out)));
    }
    if !deviations.own_text || refused {
        differences.extend(differ(
            "stderr",
            comparable_stderr(text(&expected["stderr"], "stderr")),
            scrub(&done.stderr),
        ));
    }
    differences.extend(compare_requests(name, &expected, &fake, &deviations));
    differences.extend(compare_tree(name, &expected, &tmp, &scrub, &deviations));
    differences
}

/// The manifest fetches, and the files fetched: Python's exactly, or for a
/// `--json` update only files Python fetched too.
fn compare_requests(
    name: &str,
    expected: &Value,
    fake: &Fake,
    deviations: &Deviations,
) -> Vec<String> {
    let recorded = expected["requests"].as_array().expect("requests");
    let manifest = recorded
        .iter()
        .filter(|request| request["path"] == fake.manifest_path.as_str())
        .count();
    // `snapshot_download` asks (`HEAD`) for every file before it fetches;
    // a file it was refused, it never fetches.
    let mut want: Vec<String> = recorded
        .iter()
        .filter(|request| deviations.snapshot_download || request["method"] == "GET")
        .map(|request| text(&request["path"], "path").to_owned())
        .filter(|path| path.contains("/resolve/"))
        .collect();
    want.sort();
    let got = fake.fetched();
    let mut differences = Vec::new();
    if fake.manifest_requests() != manifest {
        differences.push(format!(
            "{name}: {} manifest requests, Python made {manifest}",
            fake.manifest_requests()
        ));
    }
    let fetched_ok = if deviations.snapshot_download {
        got.iter().all(|path| want.contains(path))
    } else {
        got == want
    };
    if !fetched_ok {
        differences.push(format!(
            "{name}: files fetched\n--- Python\n{}\n--- Rust\n{}",
            want.join("\n"),
            got.join("\n")
        ));
    }
    differences
}

/// The files left behind, lock files included: Python's, without its
/// `snapshot_download` cache.
fn compare_tree(
    name: &str,
    expected: &Value,
    tmp: &Path,
    scrub: &impl Fn(&str) -> String,
    deviations: &Deviations,
) -> Vec<String> {
    let fetched = expected["requests"]
        .as_array()
        .expect("requests")
        .iter()
        .any(|request| text(&request["path"], "path").contains("/resolve/"));
    let reused = expected["exit_code"] == 0 && !fetched;
    let comparable = |rel: &str, content: String| {
        if deviations.pull {
            pull_tree_text(rel, &content, reused)
        } else {
            content
        }
    };
    let want: BTreeMap<String, String> = expected["tree"]
        .as_object()
        .expect("tree")
        .iter()
        .filter(|(_, content)| *content != "$HF_CACHE")
        .map(|(rel, content)| {
            let content = comparable(rel, text(content, rel).to_owned());
            (rel.clone(), content)
        })
        .collect();
    let got: BTreeMap<String, String> = snapshot(tmp)
        .into_iter()
        .map(|(rel, content)| {
            let content = comparable(&rel, scrub(&content));
            (rel, content)
        })
        .collect();
    if want == got {
        Vec::new()
    } else {
        vec![format!(
            "{name}: tree\n--- Python\n{want:#?}\n--- Rust\n{got:#?}"
        )]
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn recorded_cases_match_python() {
    let index = index();
    assert_eq!(index["python_package"], "mtplx (this checkout)");
    let cases = index["cases"].as_array().expect("cases");
    assert!(cases.len() >= 123, "the recorder's cases are all there");
    let mut differences = Vec::new();
    for case in cases {
        if case["name"] == PYTHON_OVERWRITES
            || PYTHON_REUSES.iter().any(|(name, _)| case["name"] == *name)
        {
            continue;
        }
        differences.extend(check_case(&index, case).await);
    }
    assert!(differences.is_empty(), "{}", differences.join("\n\n"));
}

/// A pack without a pull marker, where Python reuses what is there: the
/// port leaves every file as the Hub publishes it, and fetches only a file
/// that is not.
#[tokio::test(flavor = "multi_thread")]
async fn a_pull_verifies_a_pack_without_a_marker() {
    let index = index();
    for (name, fetched) in PYTHON_REUSES {
        let case = index["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|case| case["name"] == name)
            .expect("a recorded case");
        assert!(
            text(&fixture(name)["stdout"], "stdout").contains("\"reused_existing\": true"),
            "{name}: Python reuses the pack"
        );
        let argv: Vec<&str> = case["argv"]
            .as_array()
            .expect("argv")
            .iter()
            .map(|arg| text(arg, "an argument"))
            .collect();
        let repo_id = argv[1];
        let setup = &index["setups"][text(&case["setup"], "setup")];
        let (_dir, tmp) = temp_dir();
        build(&tmp, setup);
        let (server, fake) = serve(setup, &Faults::default()).await;
        let done = run(&tmp, &server, &argv).await;
        assert_eq!(done.code, 0, "{name}: {}{}", done.stdout, done.stderr);
        let hub = &setup["hub"][repo_id];
        let sha = text(&hub["main"], "main");
        let want: Vec<String> = fetched
            .iter()
            .map(|file| format!("/{repo_id}/resolve/{sha}/{file}"))
            .collect();
        assert_eq!(fake.fetched(), want, "{name}: the files fetched");
        let folder = format!("models/{}/", repo_id.replace('/', "--"));
        let mut left = snapshot(&tmp);
        let marker = left
            .remove(&format!("{folder}.mtplx-source.json"))
            .expect("the port records the pull");
        assert!(marker.contains(sha), "{name}: {marker}");
        let published: BTreeMap<String, String> = hub["contents"][sha]
            .as_object()
            .expect("contents")
            .iter()
            .map(|(file, content)| (format!("{folder}{file}"), text(content, file).to_owned()))
            .collect();
        assert_eq!(left, published, "{name}: the pack");
    }
}

/// Why `pull --json` is held to Python's `--progress-json` answers: through
/// `snapshot_download` Python overwrites the user's edit, and records a file
/// the Hub refused as fetched.
#[test]
fn pythons_json_pull_loses_edits_and_hides_a_refused_file() {
    let config = "models/Owner--Stale/config.json";
    let left = |case: &str, file: &str| text(&fixture(case)["tree"][file], file).to_owned();
    assert!(left("pull_stale_edited_progress", config).contains("QWEN3_5"));
    assert!(left("pull_stale_edited_text", config).contains("QWEN3_5"));
    assert!(left("pull_stale_edited_json", config).contains("qwen3_5"));

    let refused = fixture("pull_stale_broken_json");
    assert_eq!(refused["exit_code"], 0);
    let tokenizer = left(
        "pull_stale_broken_json",
        "models/Owner--Stale/tokenizer.json",
    );
    assert!(tokenizer.contains("1.0"), "the old file: {tokenizer}");
    let marker = left(
        "pull_stale_broken_json",
        "models/Owner--Stale/.mtplx-source.json",
    );
    assert!(marker.contains(&"b".repeat(40)), "{marker}");
}

/// `models --update --json` of a pack with an edited file: Python overwrites
/// the edit. The port fails as Python's other two outputs do, and leaves the
/// pack as it was.
#[tokio::test(flavor = "multi_thread")]
async fn a_json_update_refuses_a_pack_with_an_edited_file() {
    let index = index();
    let setup = &index["setups"]["damaged_stale"];
    let python = fixture(PYTHON_OVERWRITES);
    assert_eq!(python["exit_code"], 0);
    let (_dir, tmp) = temp_dir();
    build(&tmp, setup);
    let (server, _fake) = serve(setup, &Faults::default()).await;
    let argv: Vec<&str> = python["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|arg| text(arg, "an argument"))
        .collect();
    let done = run(&tmp, &server, &argv).await;
    assert_eq!(done.code, 1, "{}{}", done.stdout, done.stderr);
    let document: Value = serde_json::from_str(&done.stdout).expect("the port's document");
    let failure = structured_failure(PYTHON_OVERWRITES).expect("Python's failure");
    assert_eq!(document["updated"], json!([failure]));
    assert_eq!(
        disk_pack(&tmp.join("models/Owner--Stale")),
        setup_pack(setup, "Owner--Stale")
    );
}

/// A pull of a stale pack leaves one that is current: `models --check` says
/// so, and `models --update` finds every file as its marker says.
#[tokio::test(flavor = "multi_thread")]
async fn a_pulled_stale_pack_is_current_and_updates() {
    let setup = stale_setup();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, fake) = serve(&setup, &Faults::default()).await;
    let done = run(&tmp, &server, &["pull", "Owner/Stale"]).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    let fetched = fake.fetched();
    assert_eq!(fetched.len(), 4, "{fetched:?}");

    let done = run(&tmp, &server, &["models", "--check", "--json"]).await;
    let checked: Value = serde_json::from_str(&done.stdout).expect("the check's document");
    let row = checked["models"]
        .as_array()
        .expect("rows")
        .iter()
        .find(|row| row["repo_id"] == "Owner/Stale")
        .expect("the pack's row");
    assert_eq!(row["state"], "current", "{row}");

    let update = ["models", "--update", "Owner/Stale", "--json"];
    let done = run(&tmp, &server, &update).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    assert_eq!(fake.fetched(), fetched, "the update fetches nothing");
}

/// A pack the port's earlier pull left: the marker names the new revision,
/// `tokenizer.json` is still the old one. `pull` and `models --update` fetch
/// it, for it was published before; a file nobody published is an edit.
#[tokio::test(flavor = "multi_thread")]
async fn a_pack_with_an_old_file_under_a_new_marker_is_mended() {
    let setup = stale_setup();
    let old = text(
        &setup["files"]["models/Owner--Stale/tokenizer.json"],
        "the old file",
    );
    let edited = old.replace("1.0", "9.9");
    let commands: [&[&str]; 2] = [
        &["pull", "Owner/Stale", "--json"],
        &["models", "--update", "Owner/Stale", "--json"],
    ];
    for argv in commands {
        let (_dir, tmp) = temp_dir();
        build(&tmp, &setup);
        let (server, fake) = serve(&setup, &Faults::default()).await;
        let done = run(&tmp, &server, &["pull", "Owner/Stale"]).await;
        assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
        let file = tmp.join("models/Owner--Stale/tokenizer.json");
        let current = std::fs::read_to_string(&file).expect("the new file");
        let before = fake.fetched().len();

        std::fs::write(&file, old).expect("put the old file back");
        let done = run(&tmp, &server, argv).await;
        assert_eq!(done.code, 0, "{argv:?} {}{}", done.stdout, done.stderr);
        assert_eq!(std::fs::read_to_string(&file).expect("the file"), current);
        assert_eq!(fake.fetched().len(), before + 1, "{:?}", fake.fetched());

        std::fs::write(&file, &edited).expect("edit the file");
        let done = run(&tmp, &server, argv).await;
        // An update still refuses the edit, as Python's does.
        assert_eq!(done.code, i32::from(argv[0] == "models"), "{argv:?}");
        assert_eq!(std::fs::read_to_string(&file).expect("the file"), edited);
        assert_eq!(fake.fetched().len(), before + 1, "{:?}", fake.fetched());
    }
}

/// The port's `size_bytes` goes from the bytes it kept to the whole pack,
/// the republished file counted when it lands.
#[tokio::test(flavor = "multi_thread")]
async fn a_stale_pull_counts_the_bytes_it_has() {
    let setup = stale_setup();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, _fake) = serve(&setup, &Faults::default()).await;
    let done = run(&tmp, &server, &["pull", "Owner/Stale", "--progress-json"]).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    let sizes: Vec<(String, u64)> = done
        .events()
        .iter()
        .filter_map(|event| {
            let kind = event["event"].as_str()?.to_owned();
            Some((kind, event["size_bytes"].as_u64()?))
        })
        .collect();
    let want = [
        ("resume", 155),
        ("progress", 176),
        ("progress", 187),
        ("progress", 194),
        ("progress", 213),
        ("verifying", 213),
        ("complete", 213),
        ("result", 213),
    ];
    let want: Vec<(String, u64)> = want
        .iter()
        .map(|(kind, size)| ((*kind).to_owned(), *size))
        .collect();
    assert_eq!(sizes, want);
}

/// A pull the Hub stopped at `tokenizer.json` leaves the old marker. The next
/// one fetches only that file, and only then records the new revision.
#[tokio::test(flavor = "multi_thread")]
async fn a_pull_that_failed_goes_on_with_the_missing_file() {
    let index = index();
    let broken = &index["setups"]["stale_broken"];
    let (_dir, tmp) = temp_dir();
    build(&tmp, broken);
    let marker = tmp.join("models/Owner--Stale/.mtplx-source.json");
    let before = std::fs::read(&marker).expect("the marker");
    let (server, _fake) = serve(broken, &Faults::default()).await;
    let done = run(&tmp, &server, &["pull", "Owner/Stale", "--json"]).await;
    assert_eq!(done.code, 1, "{}{}", done.stdout, done.stderr);
    assert_eq!(std::fs::read(&marker).expect("the marker"), before);

    let (server, fake) = serve(&stale_setup(), &Faults::default()).await;
    let done = run(&tmp, &server, &["pull", "Owner/Stale", "--json"]).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    let head = "b".repeat(40);
    assert_eq!(
        fake.fetched(),
        [format!("/Owner/Stale/resolve/{head}/tokenizer.json")]
    );
    let pack = tmp.join("models/Owner--Stale");
    let tokenizer = std::fs::read_to_string(pack.join("tokenizer.json")).expect("the file");
    assert!(tokenizer.contains("2.0"), "{tokenizer}");
    let marker = std::fs::read_to_string(&marker).expect("the marker");
    assert!(marker.contains(&head), "{marker}");
    assert!(!pack.join(".mtplx-transfer.json").exists());
}

/// `pull` in text mode says why a `--repair-file` cannot be fetched, in
/// Python's words.
#[tokio::test(flavor = "multi_thread")]
async fn a_text_pull_names_the_files_the_hub_does_not_publish() {
    let index = index();
    let expected = fixture("pull_repair_unpublished_text");
    let detail = text(&expected["stdout"], "stdout")
        .lines()
        .find_map(|line| line.strip_prefix("detail: "))
        .expect("Python's detail")
        .to_owned();
    let argv: Vec<&str> = expected["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|arg| text(arg, "an argument"))
        .collect();
    let (_dir, tmp) = temp_dir();
    let setup = &index["setups"]["damaged"];
    build(&tmp, setup);
    let (server, _fake) = serve(setup, &Faults::default()).await;
    let done = run(&tmp, &server, &argv).await;
    assert_eq!(done.code, 1);
    assert!(done.stderr.contains(&detail), "{}", done.stderr);
}

/// Every `--repair-file` value `normalize_repair_files` refuses is refused
/// by `pull` in the same words, before any request.
#[tokio::test(flavor = "multi_thread")]
async fn bad_repair_paths_are_refused_in_pythons_words() {
    let setup = &index()["setups"]["damaged"];
    let (_dir, tmp) = temp_dir();
    build(&tmp, setup);
    let (server, fake) = serve(setup, &Faults::default()).await;
    let rows = fixture("repair_paths");
    let mut refused = 0;
    for row in rows.as_array().expect("rows") {
        let given: Vec<&str> = row["given"]
            .as_array()
            .expect("given")
            .iter()
            .map(|path| text(path, "a path"))
            .collect();
        // No argument can hold a NUL: the unit test has that row.
        if row["error"].is_null() || given.iter().any(|path| path.contains('\0')) {
            continue;
        }
        let mut argv = vec!["pull", "Owner/Current"];
        for path in given {
            argv.extend(["--repair-file", path]);
        }
        let done = run(&tmp, &server, &argv).await;
        let error = text(&row["error"], "error");
        assert_eq!(done.code, 2, "{argv:?}: {}", done.stderr);
        assert_eq!(done.stderr, format!("error: {error}\n"), "{argv:?}");
        assert_eq!(done.stdout, "", "{argv:?}");
        refused += 1;
    }
    assert!(refused >= 20, "the recorder's refusals are all there");
    assert!(fake.requests.lock().expect("the request log").is_empty());
}

// ---- The Swift reader -----------------------------------------------------

/// How the Swift reader takes a key's value (`int64` and `double` in
/// `ModelDownloader.swift:620-645` take numbers and numeric strings).
#[derive(Clone, Copy)]
enum Swift {
    Text,
    Number,
}

/// Every key `ModelDownloader.swift:495-610` reads from an event of this
/// kind (as `tests/cli_pull.rs`).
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

/// Assert the port's `event` has exactly the keys of Python's, and that
/// each key the Swift reader takes has the type it takes.
fn check_swift(event: &Value, python: &Value) {
    let keys = |value: &Value| -> BTreeSet<String> {
        value
            .as_object()
            .expect("an event is an object")
            .keys()
            .cloned()
            .collect()
    };
    assert_eq!(keys(event), keys(python), "the keys of {event}");
    let kind = event["event"].as_str().expect("an event names its kind");
    for (key, how) in swift_reads(kind) {
        let Some(value) = event.get(key) else {
            continue;
        };
        match how {
            Swift::Text => assert!(
                value.as_str().is_some_and(|text| !text.is_empty()),
                "{kind}.{key} must be a non-empty string: {event}"
            ),
            Swift::Number => assert!(
                value.is_number() || value.is_null(),
                "{kind}.{key} must be a number (or null, which Swift skips): {event}"
            ),
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn progress_json_keys_are_pythons_and_the_swift_reader_takes_them() {
    let index = index();
    for name in [
        "update_stale_progress",
        "update_current_progress",
        "update_broken_progress",
        "update_none_progress",
        "drafter_install_progress",
        "drafter_broken_progress",
        "repair_progress",
        "repair_unpublished_progress",
        "repair_bad_path_progress",
        "pull_repair_progress",
        "pull_repair_bad_path_progress",
        "pull_stale_progress",
        "pull_stale_broken_progress",
    ] {
        let case = index["cases"]
            .as_array()
            .expect("cases")
            .iter()
            .find(|case| case["name"] == name)
            .expect("a recorded case");
        let argv: Vec<&str> = case["argv"]
            .as_array()
            .expect("argv")
            .iter()
            .map(|arg| text(arg, "an argument"))
            .collect();
        let setup = &index["setups"][text(&case["setup"], "setup")];
        let (_dir, tmp) = temp_dir();
        build(&tmp, setup);
        let (server, _fake) = serve(setup, &Faults::default()).await;
        let done = run(&tmp, &server, &argv).await;
        let python: Vec<Value> = text(&fixture(name)["stdout"], "stdout")
            .lines()
            .map(|line| serde_json::from_str(line).expect("Python's line is JSON"))
            .collect();
        let events = done.events();
        assert_eq!(events.len(), python.len(), "{name}: {}", done.stdout);
        for (event, python) in events.iter().zip(&python) {
            check_swift(event, python);
        }
    }
}

// ---- The pack's safety ----------------------------------------------------

/// The setup's files of the pack `folder` (under `models/`), as bytes.
fn setup_pack(setup: &Value, folder: &str) -> BTreeMap<String, Vec<u8>> {
    let prefix = format!("models/{folder}/");
    setup["files"]
        .as_object()
        .expect("files")
        .iter()
        .filter_map(|(rel, content)| {
            let rel = rel.strip_prefix(&prefix)?;
            Some((rel.to_owned(), text(content, rel).as_bytes().to_vec()))
        })
        .collect()
}

/// The pack's files on disk, as bytes (it holds no symlinks or folders in
/// these setups).
fn disk_pack(pack: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(pack).expect("the pack") {
        let path = entry.expect("an entry").path();
        let name = path
            .file_name()
            .expect("a name")
            .to_string_lossy()
            .into_owned();
        assert!(path.is_file(), "{name} is a plain file");
        files.insert(name, std::fs::read(&path).expect("read"));
    }
    files
}

/// The hidden entries of `dir`, sorted.
fn hidden(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .expect("a folder")
        .map(|entry| {
            entry
                .expect("an entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .filter(|name| name.starts_with('.'))
        .collect();
    names.sort();
    names
}

/// The entries of `models/` beside the packs other than lock files: the
/// staging and backup folders.
fn beside(tmp: &Path) -> Vec<String> {
    hidden(&tmp.join("models"))
        .into_iter()
        .filter(|name| !is_lock(name))
        .collect()
}

/// Assert the lock files in `tmp/<folder>` are ones Python's run of `case`
/// left there too (both keep their lock files, at the same names).
fn assert_locks_as_python(tmp: &Path, folder: &str, case: &str) {
    let prefix = format!("{folder}/");
    let python: BTreeSet<String> = fixture(case)["tree"]
        .as_object()
        .expect("tree")
        .keys()
        .filter_map(|rel| rel.strip_prefix(&prefix))
        .filter(|name| !name.contains('/') && is_lock(name))
        .map(str::to_owned)
        .collect();
    assert!(!python.is_empty(), "{case}: Python left lock files");
    let locks: Vec<String> = hidden(&tmp.join(folder))
        .into_iter()
        .filter(|name| is_lock(name))
        .collect();
    assert!(
        locks.iter().all(|lock| python.contains(lock)),
        "{folder}: lock files {locks:?}, Python's {python:?}"
    );
}

fn stale_setup() -> Value {
    index()["setups"]["stale"].clone()
}

const STALE_ARGS: [&str; 4] = ["models", "--update", "Owner/Stale", "--progress-json"];

#[tokio::test(flavor = "multi_thread")]
async fn updating_a_current_pack_fetches_nothing_and_changes_nothing() {
    let setup = index()["setups"]["current"].clone();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, fake) = serve(&setup, &Faults::default()).await;
    let done = run(
        &tmp,
        &server,
        &["models", "--update", "Owner/Current", "--json"],
    )
    .await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    assert!(fake.fetched().is_empty(), "{:?}", fake.fetched());
    let mut before = setup_pack(&setup, "Owner--Current");
    let after = disk_pack(&tmp.join("models/Owner--Current"));
    // The marker is rewritten (its `pulled_at`); every other byte stays.
    before.remove(".mtplx-source.json");
    let after: BTreeMap<_, _> = after
        .into_iter()
        .filter(|(name, _)| name != ".mtplx-source.json")
        .collect();
    assert_eq!(after, before);
    assert!(beside(&tmp).is_empty(), "{:?}", beside(&tmp));
    assert_locks_as_python(&tmp, "models", "update_current_json");
}

#[tokio::test(flavor = "multi_thread")]
async fn updating_a_stale_pack_fetches_only_the_changed_files() {
    let setup = stale_setup();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, fake) = serve(&setup, &Faults::default()).await;
    let done = run(&tmp, &server, &STALE_ARGS).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    let head = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let changed = [
        "generation_config.json",
        "model.safetensors",
        "mtp.safetensors",
        "tokenizer.json",
    ];
    let want: Vec<String> = changed
        .iter()
        .map(|file| format!("/Owner/Stale/resolve/{head}/{file}"))
        .collect();
    assert_eq!(fake.fetched(), want);
    let contents = setup["hub"]["Owner/Stale"]["contents"][head]
        .as_object()
        .expect("the new revision");
    let pack = disk_pack(&tmp.join("models/Owner--Stale"));
    for (file, content) in contents {
        assert_eq!(pack[file], text(content, file).as_bytes(), "{file}");
    }
    assert!(
        !pack.contains_key("notes.md"),
        "a file the revision dropped goes"
    );
    let last = done.events().pop().expect("a result");
    assert_eq!(last["event"], "result");
    assert_eq!(last["delta_bytes"], 58);
    assert_eq!(last["downloaded_bytes"], 58);
    assert!(beside(&tmp).is_empty(), "{:?}", beside(&tmp));
    assert_locks_as_python(&tmp, "models", "update_stale_progress");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_the_hub_refuses_mid_update_leaves_the_pack_byte_identical() {
    let setup = index()["setups"]["stale_broken"].clone();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, fake) = serve(&setup, &Faults::default()).await;
    let done = run(&tmp, &server, &STALE_ARGS).await;
    assert_eq!(done.code, 1, "{}{}", done.stdout, done.stderr);
    let failed = done.events().pop().expect("a failure");
    assert_eq!(failed["event"], "failed");
    assert_eq!(failed["file"], "tokenizer.json");
    assert_eq!(failed["http_status"], 404);
    assert_eq!(
        fake.fetched().len(),
        4,
        "three files landed in staging before the fourth failed"
    );
    assert_eq!(
        disk_pack(&tmp.join("models/Owner--Stale")),
        setup_pack(&setup, "Owner--Stale")
    );
    assert!(
        beside(&tmp).is_empty(),
        "no staging or backup: {:?}",
        beside(&tmp)
    );
    assert_locks_as_python(&tmp, "models", "update_broken_progress");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_body_that_breaks_mid_update_leaves_the_pack_and_a_resumable_stage() {
    let setup = stale_setup();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let faults = Faults {
        torn: &["Owner/Stale/tokenizer.json"],
        slow: &[],
    };
    let (server, _fake) = serve(&setup, &faults).await;
    let done = run(&tmp, &server, &STALE_ARGS).await;
    assert_eq!(done.code, 1, "{}{}", done.stdout, done.stderr);
    let failed = done.events().pop().expect("a failure");
    assert_eq!(failed["event"], "failed");
    assert_eq!(failed["file"], "tokenizer.json");
    assert_eq!(
        disk_pack(&tmp.join("models/Owner--Stale")),
        setup_pack(&setup, "Owner--Stale")
    );
    // As Python keeps a staging folder with a partial download: the next
    // update resumes it. No backup stays; the lock files are Python's.
    assert_eq!(
        beside(&tmp),
        [".Owner--Stale.update-staging"],
        "{}",
        done.stdout
    );
    assert_locks_as_python(&tmp, "models", "update_broken_progress");
    let partial = tmp.join("models/.Owner--Stale.update-staging/tokenizer.json.part");
    assert!(std::fs::metadata(&partial).is_ok_and(|meta| meta.len() > 0));

    let (server, fake) = serve(&setup, &Faults::default()).await;
    let done = run(&tmp, &server, &STALE_ARGS).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    let ranges = fake.ranges();
    assert_eq!(
        ranges.len(),
        1,
        "only the partial file is fetched: {ranges:?}"
    );
    assert!(ranges[0].0.ends_with("/tokenizer.json"));
    assert!(
        ranges[0]
            .1
            .as_deref()
            .is_some_and(|range| range.starts_with("bytes="))
    );
    assert!(beside(&tmp).is_empty(), "{:?}", beside(&tmp));
    assert_locks_as_python(&tmp, "models", "update_stale_progress");
}

#[tokio::test(flavor = "multi_thread")]
async fn sigint_mid_update_ends_cancelled_with_the_pack_byte_identical() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    let setup = stale_setup();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let faults = Faults {
        torn: &[],
        slow: &["Owner/Stale/tokenizer.json"],
    };
    let (server, _fake) = serve(&setup, &faults).await;
    let mut command = command(&tmp, &server);
    let (code, lines) = tokio::task::spawn_blocking(move || {
        let mut child = command
            .args(STALE_ARGS)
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
            let third = line.contains("\"file\": \"mtp.safetensors\"");
            lines.push(line);
            if third {
                break;
            }
        }
        let pid = i32::try_from(child.id()).expect("a pid");
        // SAFETY: `kill` takes a pid and a signal number and touches no memory.
        assert_eq!(unsafe { libc::kill(pid, libc::SIGINT) }, 0);
        for line in reader.lines() {
            lines.push(line.expect("read a line"));
        }
        (child.wait().expect("the child exits").code(), lines)
    })
    .await
    .expect("the run finishes");
    assert_eq!(code, Some(130));
    let last: Value = serde_json::from_str(lines.last().expect("a last line")).expect("JSON");
    let want: Map<String, Value> = serde_json::from_value(json!({
        "event": "cancelled",
        "model": "Owner/Stale",
        "phase": "download",
        "file": null,
        "elapsed_since_last_bytes_s": null,
        "http_status": null,
        "cancel_origin": "signal_or_interrupt",
    }))
    .expect("an object");
    assert_eq!(last, Value::Object(want));
    assert_eq!(
        disk_pack(&tmp.join("models/Owner--Stale")),
        setup_pack(&setup, "Owner--Stale")
    );
    assert!(beside(&tmp).is_empty(), "{:?}", beside(&tmp));
    assert_locks_as_python(&tmp, "models", "update_stale_progress");
}

#[tokio::test(flavor = "multi_thread")]
async fn installed_path_updates_that_folder() {
    let setup = stale_setup();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, fake) = serve(&setup, &Faults::default()).await;
    let argv = [
        "models",
        "--update",
        "Owner/Stale",
        "--installed-path",
        "$TMP/models/Owner--Stale",
        "--json",
    ];
    let done = run(&tmp, &server, &argv).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    let document: Value = serde_json::from_str(&done.stdout).expect("a document");
    let pack = tmp.join("models/Owner--Stale");
    assert_eq!(
        document["updated"][0]["path"],
        pack.to_string_lossy().as_ref()
    );
    assert_eq!(fake.fetched().len(), 4, "the delta only");
    assert!(disk_pack(&pack).contains_key("generation_config.json"));
}

const DRAFTER_PACK: &str = "models/Owner--Qwen4-35B-A3B-Test";

#[tokio::test(flavor = "multi_thread")]
async fn install_drafter_fetches_only_the_drafter_and_keeps_the_trunk() {
    let setup = index()["setups"]["drafter"].clone();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, fake) = serve(&setup, &Faults::default()).await;
    let argv = [
        "models",
        "--install-drafter",
        "Owner/Qwen4-35B-A3B-Test",
        "--json",
    ];
    let done = run(&tmp, &server, &argv).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    let fetched = fake.fetched();
    assert!(!fetched.is_empty());
    assert!(
        fetched
            .iter()
            .all(|path| path.starts_with("/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/")),
        "only the drafter's files: {fetched:?}"
    );
    let trunk = setup_pack(&setup, "Owner--Qwen4-35B-A3B-Test");
    let pack = tmp.join(DRAFTER_PACK);
    for (name, bytes) in &trunk {
        assert_eq!(
            &std::fs::read(pack.join(name)).expect("read"),
            bytes,
            "{name}"
        );
    }
    assert!(pack.join("block_drafter/config.json").is_file());
    assert!(pack.join("block_drafter/model.safetensors").is_file());
    let left: Vec<String> = hidden(&pack)
        .into_iter()
        .filter(|name| name.starts_with(".block_drafter") && !is_lock(name))
        .collect();
    assert!(left.is_empty(), "no staging or backup: {left:?}");
    assert_locks_as_python(&tmp, DRAFTER_PACK, "drafter_install_json");
    assert_locks_as_python(&tmp, "models", "drafter_install_json");
}

#[tokio::test(flavor = "multi_thread")]
async fn install_drafter_dry_run_fetches_nothing() {
    let setup = index()["setups"]["drafter"].clone();
    let (_dir, tmp) = temp_dir();
    build(&tmp, &setup);
    let (server, fake) = serve(&setup, &Faults::default()).await;
    let argv = [
        "models",
        "--install-drafter",
        "Owner/Qwen4-35B-A3B-Test",
        "--dry-run",
        "--json",
    ];
    let done = run(&tmp, &server, &argv).await;
    assert_eq!(done.code, 0, "{}{}", done.stdout, done.stderr);
    assert!(
        fake.requests.lock().expect("the log").is_empty(),
        "not even the manifest"
    );
    let plan: Value = serde_json::from_str(&done.stdout).expect("a plan");
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["trunk_redownload"], false);
    assert!(!tmp.join(DRAFTER_PACK).join("block_drafter").exists());
}
