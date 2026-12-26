//! `mtplx-rs models --check` against Python's answers, recorded by
//! `rust/tools/contract/record_cli_check.py`, and a Rust pull's
//! `.mtplx-source.json` against what Python's `_write_source_marker` writes.
//!
//! Each case builds the recorder's setup (stored whole in `index.json`) in a
//! fresh temporary directory, serves the same manifest and Hub model-info
//! answers from a fake server on 127.0.0.1, runs the built `mtplx-rs` there
//! with the recorder's environment (and nothing else from the real one),
//! writes that directory as `$TMP` and the server as `$SERVER`, and compares
//! the exit code, stdout, stderr and the requests the server saw.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/cli/check");

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).expect("read the fixture");
    serde_json::from_str(&text).expect("the fixture is JSON")
}

fn index() -> Value {
    read_json(&Path::new(FIXTURES).join("index.json"))
}

fn text<'a>(value: &'a Value, what: &str) -> &'a str {
    value
        .as_str()
        .unwrap_or_else(|| panic!("{what} is a string"))
}

// ---- The fake server ------------------------------------------------------

/// The manifest route and the Hub's model-info route, as the recorder's
/// `FakeServer`, plus the tree and resolve routes a pull uses (answered
/// only at a commit, so a pull that does not pin its files fails).
struct Fake {
    setup: Value,
    manifest_path: String,
    requests: Mutex<Vec<Value>>,
}

impl Fake {
    /// The recorder's `FakeServer.answer`.
    fn answer(&self, path: &str) -> (u16, String) {
        if path == self.manifest_path {
            let status = self.setup["manifest_status"]
                .as_u64()
                .and_then(|status| u16::try_from(status).ok())
                .expect("a manifest status");
            let manifest = &self.setup["manifest"];
            if manifest.is_null() {
                return (status, r#"{"error": "no manifest"}"#.to_owned());
            }
            return (status, manifest.to_string());
        }
        let parts: Vec<&str> = path.split('/').filter(|part| !part.is_empty()).collect();
        if (parts.len() == 4 || parts.len() == 6) && parts[..2] == ["api", "models"] {
            let repo_id = format!("{}/{}", parts[2], parts[3]);
            if let Some(repo) = self.setup["hub"].get(&repo_id)
                && (parts.len() == 4 || parts[4] == "revision")
            {
                let revision = if parts.len() == 6 { parts[5] } else { "main" };
                let sha = if revision == "main" {
                    text(&repo["main"], "main")
                } else {
                    revision
                };
                if let Some(listed) = repo["revisions"].get(sha) {
                    let info = json!({"id": repo_id, "sha": sha, "siblings": listed});
                    return (200, info.to_string());
                }
            }
        }
        if let Some(answer) = self.pull_answer(&parts) {
            return answer;
        }
        (404, r#"{"error": "Repository not found"}"#.to_owned())
    }

    /// The siblings of `repo` at commit `sha`.
    fn siblings(&self, repo: &str, sha: &str) -> Option<&Vec<Value>> {
        self.setup["hub"].get(repo)?["revisions"]
            .get(sha)?
            .as_array()
    }

    /// `api/models/{repo}/tree/{sha}` and `{repo}/resolve/{sha}/{path}`:
    /// the tree entries the siblings describe, and the setup's copy of each
    /// file under `models/<Owner--Repo>/`.
    fn pull_answer(&self, parts: &[&str]) -> Option<(u16, String)> {
        if parts.len() == 6 && parts[..2] == ["api", "models"] && parts[4] == "tree" {
            let repo = format!("{}/{}", parts[2], parts[3]);
            let entries: Vec<Value> = self
                .siblings(&repo, parts[5])?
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
            return Some((200, Value::from(entries).to_string()));
        }
        if parts.len() >= 5 && parts[2] == "resolve" {
            let repo = format!("{}/{}", parts[0], parts[1]);
            self.siblings(&repo, parts[3])?;
            let file = parts[4..].join("/");
            let key = format!("models/{}/{file}", repo.replace('/', "--"));
            let content = self.setup["files"].get(&key)?.as_str()?;
            return Some((200, content.to_owned()));
        }
        None
    }

    fn requests(&self) -> Vec<Value> {
        self.requests.lock().expect("the request log").clone()
    }
}

async fn handle(State(fake): State<Arc<Fake>>, request: Request) -> Response {
    let path = request.uri().path().to_owned();
    let query = request.uri().query().unwrap_or("").to_owned();
    fake.requests
        .lock()
        .expect("the request log")
        .push(json!({"method": request.method().as_str(), "path": path, "query": query}));
    let (status, body) = fake.answer(&path);
    let status = StatusCode::from_u16(status).expect("a valid status");
    (status, [("Content-Type", "application/json")], body).into_response()
}

/// Serve `setup` on 127.0.0.1; the base URL and the shared state.
async fn serve(setup: &Value, manifest_path: &str) -> (String, Arc<Fake>) {
    let fake = Arc::new(Fake {
        setup: setup.clone(),
        manifest_path: manifest_path.to_owned(),
        requests: Mutex::new(Vec::new()),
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
    let files = setup["files"].as_object().expect("files");
    for (rel, content) in files {
        let path = tmp.join(rel);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("create the parent");
        std::fs::write(&path, text(content, rel)).expect("write the file");
    }
    let links = setup["symlinks"].as_object().expect("symlinks");
    for (rel, target) in links {
        let path = tmp.join(rel);
        std::fs::create_dir_all(path.parent().expect("a parent")).expect("create the parent");
        std::os::unix::fs::symlink(text(target, rel), &path).expect("make the symlink");
    }
}

struct Run {
    code: i32,
    stdout: String,
    stderr: String,
}

/// Run `mtplx-rs <argv>` in `tmp` with the recorder's environment and
/// nothing else: `HOME`, the settings path and the model folder in `tmp`,
/// the Hub and the manifest on the fake server.
async fn run(tmp: &Path, server: &str, manifest_path: &str, argv: Vec<String>) -> Run {
    let tmp = tmp.to_path_buf();
    let server = server.to_owned();
    let manifest_url = format!("{server}{manifest_path}");
    tokio::task::spawn_blocking(move || {
        let output = Command::new(env!("CARGO_BIN_EXE_mtplx-rs"))
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &tmp)
            .env("MTPLX_APP_SETTINGS_PATH", tmp.join("settings.json"))
            .env("MTPLX_MODEL_DIR", tmp.join("models"))
            .env("HF_ENDPOINT", &server)
            .env("MTPLX_MODELS_MANIFEST_URL", &manifest_url)
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("NO_PROXY", "127.0.0.1,localhost")
            .env("no_proxy", "127.0.0.1,localhost")
            .current_dir(&tmp)
            .args(&argv)
            .output()
            .expect("run mtplx-rs");
        Run {
            code: output.status.code().expect("exited normally"),
            stdout: String::from_utf8(output.stdout).expect("UTF-8 stdout"),
            stderr: String::from_utf8(output.stderr).expect("UTF-8 stderr"),
        }
    })
    .await
    .expect("the run finishes")
}

/// A fresh temporary directory, by its real path (as the recorder's
/// `Path.resolve()`).
fn temp_dir() -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let real = dir.path().canonicalize().expect("the real path");
    (dir, real)
}

/// One recorded case, run; the differences from Python's answer.
async fn check_case(index: &Value, case: &Value) -> Vec<String> {
    let name = text(&case["name"], "name");
    let setup = &index["setups"][text(&case["setup"], "setup")];
    let manifest_path = text(&index["manifest_path"], "manifest_path");
    let expected = read_json(&Path::new(FIXTURES).join(text(&case["file"], "file")));
    assert!(
        expected["stdout"].is_string() && expected["requests"].is_array(),
        "{name}: a recorded answer"
    );
    let (_dir, tmp) = temp_dir();
    build(&tmp, setup);
    let (server, fake) = serve(setup, manifest_path).await;
    let tmp_text = tmp.to_string_lossy().into_owned();
    let argv: Vec<String> = case["argv"]
        .as_array()
        .expect("argv")
        .iter()
        .map(|arg| text(arg, "an argument").replace("$TMP", &tmp_text))
        .collect();
    let done = run(&tmp, &server, manifest_path, argv).await;
    let scrub = |out: &str| out.replace(&tmp_text, "$TMP").replace(&server, "$SERVER");
    let actual = [
        ("exit_code", Value::from(done.code)),
        ("stdout", Value::from(scrub(&done.stdout))),
        ("stderr", Value::from(scrub(&done.stderr))),
        ("requests", Value::from(fake.requests())),
    ];
    let mut differences = Vec::new();
    for (key, value) in actual {
        if expected[key] != value {
            differences.push(format!(
                "{name}: {key} differs\n--- Python\n{}\n--- Rust\n{}",
                render(&expected[key]),
                render(&value)
            ));
        }
    }
    differences
}

fn render(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => serde_json::to_string_pretty(other).unwrap_or_default(),
    }
}

#[tokio::test]
async fn models_check_matches_python() {
    let index = index();
    let cases = index["cases"].as_array().expect("cases");
    assert!(cases.len() >= 14, "the recorder's cases are all there");
    let mut differences = Vec::new();
    for case in cases {
        differences.extend(check_case(&index, case).await);
    }
    assert!(differences.is_empty(), "{}", differences.join("\n\n"));
}

#[test]
fn the_fixtures_record_the_engine_version_the_port_matches() {
    assert_eq!(
        index()["engine_version"],
        mtplx_models::updates::PYTHON_ENGINE_VERSION
    );
}

// ---- A Rust pull's marker -------------------------------------------------

/// Python's `json.dumps(_write_source_marker's payload, sort_keys=True)`
/// for a pull of `repo_id` at `revision` that resolved `sha`, whose
/// `_query_repo_snapshot` listed `siblings`: every sibling's `size`,
/// `blob_id` and LFS `sha256`, keys sorted, `", "` and `": "` separators.
/// `pulled_at` is left as `$TIME`.
fn python_marker(repo_id: &str, revision: &str, sha: &str, siblings: &[Value]) -> String {
    let mut files = BTreeMap::new();
    for sibling in siblings {
        let mut entry = Vec::new();
        if let Some(blob_id) = sibling["blobId"].as_str() {
            entry.push(format!(r#""blob_id": "{blob_id}""#));
        }
        if let Some(sha256) = sibling["lfs"]["sha256"].as_str() {
            entry.push(format!(r#""sha256": "{sha256}""#));
        }
        if let Some(size) = sibling["size"].as_i64() {
            entry.push(format!(r#""size": {size}"#));
        }
        files.insert(
            text(&sibling["rfilename"], "rfilename").to_owned(),
            format!("{{{}}}", entry.join(", ")),
        );
    }
    let files: Vec<String> = files
        .iter()
        .map(|(name, entry)| format!(r#""{name}": {entry}"#))
        .collect();
    format!(
        concat!(
            r#"{{"engine_version": "{}", "files": {{{}}}, "pulled_at": "$TIME", "#,
            r#""repo_id": "{}", "resolved_sha": "{}", "revision": "{}"}}"#,
            "\n"
        ),
        mtplx_models::updates::PYTHON_ENGINE_VERSION,
        files.join(", "),
        repo_id,
        sha,
        revision
    )
}

/// The marker's `pulled_at`, replaced by `$TIME` once it is checked to be
/// `%Y-%m-%dT%H:%M:%SZ`.
fn without_time(marker: &str) -> String {
    let key = r#""pulled_at": ""#;
    let start = marker.find(key).expect("a pulled_at") + key.len();
    let stamp = &marker[start..start + 20];
    let shape: String = stamp
        .chars()
        .map(|c| if c.is_ascii_digit() { 'D' } else { c })
        .collect();
    assert_eq!(shape, "DDDD-DD-DDTDD:DD:DDZ", "pulled_at is UTC seconds");
    format!("{}$TIME{}", &marker[..start], &marker[start + 20..])
}

#[tokio::test]
async fn a_rust_pull_writes_pythons_marker_and_checks_current() {
    let index = index();
    let setup = &index["setups"]["hub_fallback"];
    let manifest_path = text(&index["manifest_path"], "manifest_path");
    let repo = &setup["hub"]["Owner/Current"];
    let sha = text(&repo["main"], "main");
    let siblings = repo["revisions"][sha].as_array().expect("siblings");
    let (_dir, tmp) = temp_dir();
    let (server, fake) = serve(setup, manifest_path).await;
    // The Hub comes from `HF_ENDPOINT`, as Python's.
    let argv = ["pull", "Owner/Current", "--json", "--no-drafter"].map(str::to_owned);
    let pulled = run(&tmp, &server, manifest_path, argv.to_vec()).await;
    assert_eq!(pulled.code, 0, "the pull succeeds: {}", pulled.stderr);
    let result: Value = serde_json::from_str(&pulled.stdout).expect("one JSON result");
    assert_eq!(result["resolved_sha"], sha);

    // The revision is resolved first; the tree and every file come from
    // that commit.
    let requests = fake.requests();
    assert_eq!(
        requests[0],
        json!({"method": "GET", "path": "/api/models/Owner/Current/revision/main", "query": "blobs=true"})
    );
    let pinned: Vec<&Value> = requests[1..].iter().collect();
    assert_eq!(pinned.len(), 1 + siblings.len());
    for request in pinned {
        let path = text(&request["path"], "path");
        assert!(path.contains(&format!("/{sha}")), "{path} is at the commit");
    }

    let pack = tmp.join("models/Owner--Current");
    let marker =
        std::fs::read_to_string(pack.join(".mtplx-source.json")).expect("the marker exists");
    // Python's `mtplx pull` without `--revision` records `"revision": null`;
    // `mtplx-rs pull` asks for `main` by default and records it.
    assert_eq!(
        without_time(&marker),
        python_marker("Owner/Current", "main", sha, siblings)
    );
    let parsed: Map<String, Value> = serde_json::from_str(&marker).expect("the marker is JSON");
    let keys: Vec<&str> = parsed.keys().map(String::as_str).collect();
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

    // The check reads the marker back: the manifest is down (503), so the
    // Hub answers, and the pack is current.
    let checked = run(
        &tmp,
        &server,
        manifest_path,
        ["models", "--check", "--json"].map(str::to_owned).to_vec(),
    )
    .await;
    assert_eq!(checked.code, 0);
    let payload: Value = serde_json::from_str(&checked.stdout).expect("the check's JSON");
    let row = &payload["models"][0];
    assert_eq!(row["repo_id"], "Owner/Current");
    assert_eq!(row["state"], "current");
    assert_eq!(row["source"], "hub");
    assert_eq!(row["local_revision"], sha);
}
