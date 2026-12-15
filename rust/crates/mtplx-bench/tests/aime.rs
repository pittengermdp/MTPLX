//! The client-side AIME runner against a fake server that streams what
//! Python's recorder fed `AIMERunner` (`fixtures/python/aime_runner.json`):
//! the same requests and cancels, the same events, and the same rows and
//! summary line, key order and number text included, all but the clock.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt as _;
use mtplx_bench::aime_report;
use mtplx_bench::aime_run::{self, Options, Runner, State as RunState};
use mtplx_bench::pyjson;
use serde_json::{Value, json};

/// Serve `router` on a free local port from a thread of its own; the base URL.
fn spawn(router: Router) -> String {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            sender.send(listener.local_addr().unwrap()).unwrap();
            axum::serve(listener, router).await.unwrap();
        });
    });
    format!("http://{}", receiver.recv().unwrap())
}

fn fixture() -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/python/aime_runner.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// What the fake server was asked, and what it has left to stream.
#[derive(Default)]
struct Fake {
    streams: VecDeque<Value>,
    calls: Vec<Value>,
}

type Shared = Arc<Mutex<Fake>>;

/// The headers Python's runner sets, as it named them.
fn sent_headers(headers: &HeaderMap, names: &[&str]) -> Value {
    let mut out = serde_json::Map::new();
    for name in names {
        if let Some(value) = headers.get(*name) {
            out.insert((*name).to_owned(), json!(value.to_str().unwrap()));
        }
    }
    Value::Object(out)
}

async fn chat(State(fake): State<Shared>, uri: Uri, headers: HeaderMap, body: Bytes) -> Response {
    let mut fake = fake.lock().unwrap();
    let names = [
        "Accept",
        "x-mtplx-client",
        "x-mtplx-cache-mode",
        "x-mtplx-request-id",
        "Authorization",
    ];
    fake.calls.push(json!({
        "kind": "stream",
        "method": "POST",
        "url": uri.path(),
        "json": serde_json::from_slice::<Value>(&body).unwrap(),
        "headers": sent_headers(&headers, &names),
    }));
    let item = fake
        .streams
        .pop_front()
        .expect("a stream for every request");
    if let Some(status) = item.get("status") {
        let status =
            StatusCode::from_u16(u16::try_from(status.as_u64().unwrap()).unwrap()).unwrap();
        return (status, item["body"].as_str().unwrap().to_owned()).into_response();
    }
    let mut text = String::new();
    for line in item.as_array().unwrap() {
        text.push_str(line.as_str().unwrap());
        text.push('\n');
    }
    ([(header::CONTENT_TYPE, "text/event-stream")], text).into_response()
}

async fn cancel(State(fake): State<Shared>, uri: Uri, headers: HeaderMap) -> Response {
    fake.lock().unwrap().calls.push(json!({
        "kind": "post",
        "url": uri.path(),
        "headers": sent_headers(&headers, &["Authorization"]),
    }));
    Json(json!({"ok": true})).into_response()
}

/// `value` with each of `keys` (at the top, or under `summary`) set to null.
fn mask(mut value: Value, keys: &[Value]) -> Value {
    let target = if value.get("summary").is_some() {
        value.get_mut("summary").unwrap()
    } else {
        &mut value
    };
    for key in keys {
        if let Some(slot) = target.get_mut(key.as_str().unwrap()) {
            *slot = Value::Null;
        }
    }
    if let Some(rows) = target.get_mut("per_question").and_then(Value::as_array_mut) {
        for row in rows {
            row["duration_ms"] = Value::Null;
        }
    }
    value
}

/// One recorded scenario, run again: the outcome, the calls, the events and
/// the file's lines.
fn replay(scenario: &Value, python: &Value) -> (RunState, Vec<Value>, Vec<Value>, Vec<String>) {
    let fake: Shared = Arc::new(Mutex::new(Fake {
        streams: scenario["streams"]
            .as_array()
            .unwrap()
            .iter()
            .cloned()
            .collect(),
        calls: Vec::new(),
    }));
    let router = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/mtplx/cancel/{request_id}", post(cancel))
        .with_state(Arc::clone(&fake));
    let base = spawn(router);
    let ids: Vec<&str> = scenario["problem_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_str().unwrap())
        .collect();
    let problems: Vec<_> = aime_run::dataset()
        .unwrap()
        .into_iter()
        .filter(|p| ids.contains(&p.id.as_str()))
        .collect();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("aime")
        .join(scenario["name"].as_str().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    let run_id = python["run_id"].as_str().unwrap().to_owned();
    let mut runner = Runner::new(Options {
        base: base.clone(),
        api_key: None,
        model: python["model"].as_str().unwrap().to_owned(),
        run_id: run_id.clone(),
        persist_dir: dir.clone(),
        problems,
    })
    .unwrap();
    let mut events = Vec::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let state = runtime.block_on(runner.run(std::future::pending(), &mut |event: &Value| {
        events.push(event.clone());
    }));
    let text = std::fs::read_to_string(dir.join(format!("{run_id}.jsonl"))).unwrap();
    let lines = text.lines().map(str::to_owned).collect();
    let python_base = python["base_url"].as_str().unwrap();
    let calls = fake
        .lock()
        .unwrap()
        .calls
        .iter()
        .map(|call| {
            let mut call = call.clone();
            let path = call["url"].as_str().unwrap().to_owned();
            call["url"] = json!(format!("{python_base}{path}"));
            call
        })
        .collect();
    (state, calls, events, lines)
}

#[test]
fn recorded_runs_replay_as_python_ran_them() {
    let python = fixture();
    let row_keys = python["volatile_row_keys"].as_array().unwrap().clone();
    let summary_keys = python["volatile_summary_keys"].as_array().unwrap().clone();
    let kept = ["question_started", "question_done", "run_done", "error"];
    for scenario in python["scenarios"].as_array().unwrap() {
        let name = scenario["name"].as_str().unwrap();
        let (state, calls, events, lines) = replay(scenario, &python);
        assert_eq!(
            state,
            if name == "error" {
                RunState::Error
            } else {
                RunState::Done
            },
            "{name}"
        );
        assert_eq!(&Value::Array(calls), &scenario["calls"], "{name}: calls");
        let events: Vec<Value> = events
            .into_iter()
            .filter(|e| kept.contains(&e["event"].as_str().unwrap()))
            .map(|e| mask(e, &[json!("duration_ms")]))
            .collect();
        let expected: Vec<Value> = scenario["events"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| mask(e.clone(), &[json!("duration_ms")]))
            .collect();
        assert_eq!(events, expected, "{name}: events");
        let python_lines = scenario["lines"].as_array().unwrap();
        assert_eq!(lines.len(), python_lines.len(), "{name}: lines");
        for (ours, theirs) in lines.iter().zip(python_lines) {
            let ours: Value = serde_json::from_str(ours).unwrap();
            let theirs: Value = serde_json::from_str(theirs.as_str().unwrap()).unwrap();
            let keys = if theirs.get("summary").is_some() {
                &summary_keys
            } else {
                &row_keys
            };
            assert_eq!(
                pyjson::line_raw(&mask(ours, keys)),
                pyjson::line_raw(&mask(theirs, keys)),
                "{name}: line"
            );
        }
    }
}

/// The stream sends one chunk and then stays open until the client goes.
async fn slow_chat(State(fake): State<Shared>) -> Response {
    let item = fake.lock().unwrap().streams.pop_front().unwrap();
    let first = format!("{}\n", item[0].as_str().unwrap());
    let body = futures_util::stream::once(async move { Ok::<_, std::io::Error>(first) })
        .chain(futures_util::stream::pending());
    (
        [(header::CONTENT_TYPE, "text/event-stream")],
        axum::body::Body::from_stream(body),
    )
        .into_response()
}

#[test]
fn a_cancelled_run_keeps_the_partial_row_and_closes_the_file() {
    let streams =
        json!([["data: {\"choices\": [{\"delta\": {\"reasoning_content\": \"Let me see\"}}]}",]]);
    let fake: Shared = Arc::new(Mutex::new(Fake {
        streams: streams.as_array().unwrap().iter().cloned().collect(),
        calls: Vec::new(),
    }));
    let router = Router::new()
        .route("/v1/chat/completions", post(slow_chat))
        .route("/v1/mtplx/cancel/{request_id}", post(cancel))
        .with_state(Arc::clone(&fake));
    let base = spawn(router);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("aime/cancelled");
    let _ = std::fs::remove_dir_all(&dir);
    let problems = aime_run::dataset().unwrap()[..3].to_vec();
    let mut runner = Runner::new(Options {
        base,
        api_key: Some("sk-test".into()),
        model: "m".into(),
        run_id: "aime-2026-x".into(),
        persist_dir: dir.clone(),
        problems,
    })
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut events = Vec::new();
    let state = runtime.block_on(async {
        let cancel_soon = tokio::time::sleep(std::time::Duration::from_millis(300));
        runner
            .run(cancel_soon, &mut |e: &Value| events.push(e.clone()))
            .await
    });
    assert_eq!(state, RunState::Cancelled);
    let kinds: Vec<&str> = events
        .iter()
        .map(|e| e["event"].as_str().unwrap())
        .collect();
    assert_eq!(kinds, ["run_started", "question_started", "run_cancelled"]);
    assert_eq!(events[2]["completed"], 0);
    let calls = fake.lock().unwrap().calls.clone();
    assert_eq!(
        calls,
        [json!({
            "kind": "post",
            "url": "/v1/mtplx/cancel/chatcmpl-aime-2026-x-q1-a1",
            "headers": {"Authorization": "Bearer sk-test"},
        })]
    );
    let text = std::fs::read_to_string(dir.join("aime-2026-x.jsonl")).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["status"], Value::Null);
    assert_eq!(lines[0]["error"], "cancelled");
    assert_eq!(lines[0]["reasoning_text_tail_500"], "Let me see");
    assert_eq!(lines[0]["reasoning_token_count"], 3);
    assert_eq!(lines[0]["commit_source"], Value::Null);
    assert_eq!(lines[1]["summary"]["state"], "cancelled");
    assert_eq!(lines[1]["summary"]["accuracy"], Value::Null);
    let snapshot = runner.snapshot();
    assert_eq!(snapshot["state"], "cancelled");
    assert_eq!(snapshot["per_question"].as_array().unwrap().len(), 3);
    // The snapshot Python's cancel route answers with, before `_on_done`
    // resets it: the cancelled question's request.
    assert_eq!(snapshot["current_idx"], 1);
    assert_eq!(snapshot["current_attempt"], 1);
    assert_eq!(snapshot["current_request_id"], "chatcmpl-aime-2026-x-q1-a1");
}

/// The per-request id, generated once per question and carried everywhere
/// Python carries it: the request's `x-mtplx-request-id` header and
/// `metadata.mtplx_request_id`, the cancel's URL, the run file's row and the
/// snapshot's `current_request_id` — the same
/// `chatcmpl-{run_id}-q{idx}-a{attempt}` the recorded calls hold.
#[test]
fn the_request_id_runs_through_every_surface() {
    let streams =
        json!([["data: {\"choices\": [{\"delta\": {\"content\": \"So \\\\boxed{17}.\"}}]}",]]);
    let fake: Shared = Arc::new(Mutex::new(Fake {
        streams: streams.as_array().unwrap().iter().cloned().collect(),
        calls: Vec::new(),
    }));
    let router = Router::new()
        .route("/v1/chat/completions", post(chat))
        .route("/v1/mtplx/cancel/{request_id}", post(cancel))
        .with_state(Arc::clone(&fake));
    let base = spawn(router);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("aime/request-id");
    let _ = std::fs::remove_dir_all(&dir);
    let run_id = "aime-2026-x";
    let expected = format!("chatcmpl-{run_id}-q1-a1");
    let problems = aime_run::dataset().unwrap()[..1].to_vec();
    let mut runner = Runner::new(Options {
        base,
        api_key: None,
        model: "m".into(),
        run_id: run_id.into(),
        persist_dir: dir.clone(),
        problems,
    })
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let state = runtime.block_on(runner.run(std::future::pending(), &mut |_| {}));
    assert_eq!(state, RunState::Done);
    let calls = fake.lock().unwrap().calls.clone();
    assert_eq!(calls.len(), 2, "{calls:?}");
    assert_eq!(calls[0]["kind"], "stream");
    assert_eq!(
        calls[0]["headers"]["x-mtplx-request-id"],
        json!(expected),
        "the request carries the id"
    );
    assert_eq!(
        calls[0]["json"]["metadata"]["mtplx_request_id"],
        json!(expected),
        "the payload metadata carries the id"
    );
    assert_eq!(
        calls[1]["url"],
        json!(format!("/v1/mtplx/cancel/{expected}")),
        "the cancel names the request"
    );
    let text = std::fs::read_to_string(dir.join(format!("{run_id}.jsonl"))).unwrap();
    let row: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    assert_eq!(row["request_id"], json!(expected), "the row keeps the id");
    let snapshot = runner.snapshot();
    assert_eq!(snapshot["current_idx"], 1);
    assert_eq!(snapshot["current_attempt"], 1);
    assert_eq!(
        snapshot["current_request_id"],
        json!(expected),
        "the snapshot reports the request"
    );
}

/// `bench aime` against a fake server answering `/health` with `health`.
fn bench_aime_output(health: Value, quick: bool, json_summary: bool) -> (u8, String) {
    let mut streams = VecDeque::new();
    for n in 0..5 {
        streams.push_back(json!([format!(
            "data: {{\"choices\": [{{\"delta\": {{\"content\": \"So \\\\boxed{{{}}}.\"}}}}]}}",
            [277, 62, 1, 70, 5][n]
        )]));
    }
    let fake: Shared = Arc::new(Mutex::new(Fake {
        streams,
        calls: Vec::new(),
    }));
    let status = if health.get("status").is_some() {
        401
    } else {
        200
    };
    let router = Router::new()
        .route(
            "/health",
            axum::routing::get(move || {
                let health = health.clone();
                async move { (StatusCode::from_u16(status).unwrap(), Json(health)).into_response() }
            }),
        )
        .route("/v1/chat/completions", post(chat))
        .route("/v1/mtplx/cancel/{request_id}", post(cancel))
        .with_state(Arc::clone(&fake));
    let base = spawn(router);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("aime/cli");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut text = String::new();
    let request = aime_report::Request {
        base: base.clone(),
        api_key: None,
        quick,
        json: json_summary,
        persist_dir: dir,
    };
    let code = runtime.block_on(aime_report::bench_aime(
        request,
        std::future::pending(),
        &mut |piece: &str| text.push_str(piece),
    ));
    (code, text.replace(&base, "{base}"))
}

#[test]
fn bench_aime_prints_as_python_prints() {
    let (code, text) = bench_aime_output(json!({"ok": true, "model": "m"}), true, false);
    assert_eq!(code, 0, "{text}");
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("MTPLX AIME benchmark  ·  {base}  ·  model m")
    );
    let run_line = lines.next().unwrap();
    assert!(
        run_line.starts_with("run aime-2026-")
            && run_line.ends_with("  ·  5 questions  ·  Ctrl-C cancels"),
        "{run_line}"
    );
    let rest: Vec<&str> = lines.collect();
    let marks: Vec<&str> = rest
        .iter()
        .copied()
        .filter(|line| line.starts_with('Q'))
        .collect();
    let expected = [
        "Q 1 running...",
        "Q 1  correct    answer=277",
        "Q 2 running...",
        "Q 2  correct    answer=62",
        "Q 3 running...",
        "Q 3  wrong      answer=1  expected=79",
        "Q 4 running...",
        "Q 4  correct    answer=70",
        "Q 5 running...",
        "Q 5  wrong      answer=5  expected=65",
    ];
    assert_eq!(marks.len(), expected.len(), "{text}");
    for (line, start) in marks.iter().zip(expected) {
        assert!(line.starts_with(start), "{line:?} starts {start:?}");
    }
    let tail = rest[rest.len() - 5..].join("\n");
    assert!(
        tail.starts_with("\n  Q 1-5   ✓ ✓ ✗ ✓ ✗\n\nAIME done: 3/5  (60.0%)"),
        "{tail}"
    );
    assert!(tail.ends_with("\nmodel: m"), "{tail}");
}

#[test]
fn bench_aime_says_why_it_cannot_start() {
    let (code, text) = bench_aime_output(json!({"ok": false, "status": "loading"}), true, false);
    assert_eq!(
        (code, text.as_str()),
        (
            1,
            "Authentication required — pass --api-key or --api-key-file\n"
        )
    );
    let (code, text) = bench_aime_output(json!({"ok": false}), true, false);
    assert_eq!(
        (code, text.as_str()),
        (
            1,
            "No MTPLX server is responding on {base}.\nStart one with the MTPLX app or: mtplx-rs serve --pack <pack>\n"
        )
    );
}
