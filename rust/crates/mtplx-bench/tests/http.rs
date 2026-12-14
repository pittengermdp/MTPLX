//! `bench serve` and `bench run --harness http` against fake servers: the
//! serve reports Python recorded (`fixtures/python/serve.json`), and the
//! files, envelope and exit status of HTTP runs.

use std::convert::Infallible;
use std::net::TcpListener as StdListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::http::{StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use chrono::{Local, TimeZone};
use futures_util::StreamExt;
use mtplx_bench::run::{Plan, RunOptions, run};
use mtplx_bench::{pyjson, serve};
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

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/python")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn serve_reports_match_python() {
    let python = fixture("serve.json");
    let table = python["routes"].clone();
    let router = Router::new().fallback(move |uri: Uri| {
        let routes = table.clone();
        async move {
            let Some(route) = routes.get(uri.path()) else {
                return (StatusCode::NOT_FOUND, "missing").into_response();
            };
            let status =
                StatusCode::from_u16(u16::try_from(route[0].as_u64().unwrap()).unwrap()).unwrap();
            let kind = route[1].as_str().unwrap().to_owned();
            let body = route[2].as_str().unwrap().to_owned();
            (status, [(header::CONTENT_TYPE, kind)], body).into_response()
        }
    });
    let base = spawn(router);
    let closed = {
        let probe = StdListener::bind("127.0.0.1:0").unwrap();
        format!("http://{}", probe.local_addr().unwrap())
    };
    for case in python["cases"].as_array().unwrap() {
        let prefix = case["prefix"].as_str().unwrap();
        let url = if prefix == "closed" {
            closed.clone()
        } else {
            format!("{base}/{prefix}")
        };
        let report = serve::serve(
            &format!("{url}/"),
            case["suite"].as_str(),
            case["turns"].as_i64().unwrap(),
        )
        .unwrap();
        let stdout = (pyjson::pretty(&report.report) + "\n").replace(&url, "{base}");
        assert_eq!(stdout, case["stdout"].as_str().unwrap(), "{prefix}");
        assert_eq!(
            u64::from(report.exit),
            case["exit"].as_u64().unwrap(),
            "{prefix}"
        );
    }
}

/// How the fake chat server answers.
#[derive(Clone, Default)]
struct Chat {
    fail: bool,
    bodies: Arc<Mutex<Vec<Value>>>,
}

fn frame(value: &Value) -> String {
    format!("data: {value}\n\n")
}

async fn completions(State(chat): State<Chat>, body: String) -> Response {
    chat.bodies
        .lock()
        .unwrap()
        .push(serde_json::from_str(&body).unwrap());
    if chat.fail {
        let error = json!({"error": {"message": "engine stopped", "type": "server_error"}});
        return (StatusCode::INTERNAL_SERVER_ERROR, axum::Json(error)).into_response();
    }
    let chunk = |delta: Value| json!({"id": "chatcmpl-1", "choices": [{"index": 0, "delta": delta, "finish_reason": null}]});
    let frames = vec![
        ": keep-alive\n\n".to_owned(),
        frame(&chunk(json!({"role": "assistant"}))),
        frame(&chunk(json!({"reasoning_content": "Plan."}))),
        frame(&chunk(json!({"content": "def f():\n"}))),
        frame(&chunk(json!({"content": "    return [1, 2]\n"}))),
        frame(&json!({
            "id": "chatcmpl-1",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 6},
            "mtplx_stats": {"server": "fake"},
            "timings": {"predicted_ms": 100.0, "draft_n": 4, "draft_n_accepted": 3},
        })),
        "data: [DONE]\n\n".to_owned(),
    ];
    let stream = futures_util::stream::iter(frames).then(|frame| async move {
        tokio::time::sleep(Duration::from_millis(15)).await;
        Ok::<_, Infallible>(frame)
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(stream))
        .unwrap()
}

fn chat_server(chat: Chat) -> String {
    let router = Router::new()
        .route(
            "/v1/models",
            get(|| async { axum::Json(json!({"object": "list", "data": [{"id": "fake-model"}]})) }),
        )
        .route("/v1/chat/completions", post(completions))
        .with_state(chat);
    spawn(router)
}

fn options(base: &str, dir: &std::path::Path, limit: usize) -> RunOptions {
    RunOptions {
        base: base.to_owned(),
        api_key: None,
        model: None,
        suite: "default".to_owned(),
        run_id: Some("r1".to_owned()),
        output_dir: Some(dir.to_path_buf()),
        output: None,
        max_tokens: 128,
        limit: Some(limit),
        seed: None,
        temperature: None,
        top_p: None,
        top_k: Some(20),
        trace_interval_s: 0.01,
        strict: false,
        strict_cold: false,
        fan_controlled: false,
    }
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mtplx-bench-http-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[test]
fn a_passing_run_writes_records_trace_and_envelope() {
    let chat = Chat::default();
    let base = chat_server(chat.clone());
    let dir = scratch("pass");
    let plan = Plan::new(options(&base, &dir, 2), &Local::now()).unwrap();
    let mut lines = Vec::new();
    let outcome = run(&plan, &mut |line| lines.push(line.to_owned())).unwrap();
    assert_eq!(outcome.exit, 0, "{}", outcome.envelope);
    assert_eq!(
        lines,
        [
            "[1/2] warm_code_continuation: 6 tokens, 60.0 tok/s",
            "[2/2] cold_code_generation: 6 tokens, 60.0 tok/s"
        ]
    );

    let bodies = chat.bodies.lock().unwrap().clone();
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[0]["model"], "fake-model");
    assert_eq!(bodies[0]["seed"], 42);
    assert_eq!(bodies[1]["seed"], 43);
    assert_eq!(bodies[0]["max_tokens"], 128);
    assert_eq!(bodies[0]["top_k"], 20);
    assert!(bodies[0].get("temperature").is_none());
    assert_eq!(bodies[0]["stream"], true);
    assert_eq!(bodies[0]["messages"][0]["role"], "user");
    assert_eq!(
        bodies[1]["metadata"],
        json!({"client": "bench", "run_id": "r1", "prompt_id": "cold_code_generation", "cache_mode": "bypass"})
    );

    let records = std::fs::read_to_string(dir.join("r1/records.jsonl")).unwrap();
    let records: Vec<Value> = records
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0]["backend"], "http");
    assert_eq!(records[0]["model_path"], "fake-model");
    assert_eq!(records[0]["generated_tokens"], 6);
    assert_eq!(records[0]["elapsed_s"], 0.1);
    assert_eq!(records[0]["accepted_tokens"], 3);
    assert_eq!(records[0]["output"], "def f():\n    return [1, 2]\n");
    assert_eq!(
        records[0]["sampler"],
        json!({"temperature": null, "top_p": null, "top_k": 20, "seed": 42})
    );

    let trace = std::fs::read_to_string(dir.join("r1/decode-trace.jsonl")).unwrap();
    let trace: Vec<Value> = trace
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    for id in ["warm_code_continuation", "cold_code_generation"] {
        let rows: Vec<&Value> = trace.iter().filter(|row| row["prompt_id"] == id).collect();
        let tokens: u64 = rows
            .iter()
            .map(|row| row["generated_tokens_delta"].as_u64().unwrap())
            .sum();
        let chunks: u64 = rows
            .iter()
            .map(|row| row["chunks_delta"].as_u64().unwrap())
            .sum();
        assert_eq!((tokens, chunks), (6, 3), "{id}");
        assert_eq!(rows.last().unwrap()["generated_tokens_total"], 6);
    }

    let envelope: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("r1/envelope.json")).unwrap())
            .unwrap();
    assert_eq!(envelope, outcome.envelope);
    assert_eq!(envelope["harness"], "http");
    assert_eq!(envelope["runtime"]["generated_tokens"], 12);
    assert_eq!(envelope["runtime"]["tok_s"], 60.0);
    assert_eq!(envelope["runtime"]["mean_tok_s"], 60.0);
    assert_eq!(envelope["decode_trace"]["available"], true);
    assert_eq!(envelope["quality"]["passed"], true);
    assert_eq!(envelope["strict_passed"], Value::Null);
    assert_eq!(outcome.summary["harness"], "http");
    assert_eq!(outcome.summary["tok_s"], 60.0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_failed_validator_exits_4_and_a_failed_request_5() {
    let base = chat_server(Chat::default());
    let dir = scratch("quality");
    let plan = Plan::new(options(&base, &dir, 3), &Local::now()).unwrap();
    let outcome = run(&plan, &mut |_| {}).unwrap();
    assert_eq!(outcome.exit, 4);
    let failures = &outcome.envelope["quality"]["failures"];
    assert_eq!(failures.as_array().unwrap().len(), 1, "{failures}");
    assert_eq!(failures[0]["prompt_id"], "json_tool_shape");
    assert_eq!(failures[0]["validation"], "json");
    let _ = std::fs::remove_dir_all(&dir);

    let base = chat_server(Chat {
        fail: true,
        ..Chat::default()
    });
    let dir = scratch("error");
    let plan = Plan::new(options(&base, &dir, 1), &Local::now()).unwrap();
    let mut lines = Vec::new();
    let outcome = run(&plan, &mut |line| lines.push(line.to_owned())).unwrap();
    assert_eq!(outcome.exit, 5);
    assert_eq!(
        lines,
        ["[1/1] warm_code_continuation: error: HTTP 500: engine stopped"]
    );
    assert_eq!(
        outcome.envelope["quality"]["failures"],
        json!([{"prompt_id": "warm_code_continuation", "validation": "bench_runtime_error", "detail": "HTTP 500: engine stopped"}])
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strict_gates_need_telemetry_a_client_cannot_measure() {
    let base = chat_server(Chat::default());
    let dir = scratch("strict");
    let mut options = options(&base, &dir, 1);
    options.strict = true;
    let plan = Plan::new(options, &Local::now()).unwrap();
    let outcome = run(&plan, &mut |_| {}).unwrap();
    assert_eq!(outcome.exit, 5);
    assert_eq!(
        outcome.envelope["strict_gates"]["telemetry_available"],
        false
    );
    assert_eq!(outcome.envelope["strict_gates"]["flappy_tok_s_ge_50"], true);
    assert_eq!(outcome.envelope["strict_passed"], false);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_dry_run_plan() {
    let now = Local.with_ymd_and_hms(2026, 12, 14, 9, 30, 5).unwrap();
    let mut options = options("http://127.0.0.1:8091", std::path::Path::new("out"), 2);
    options.run_id = None;
    options.suite = "flappy".to_owned();
    let plan = Plan::new(options, &now).unwrap();
    assert_eq!(plan.run_id, "cli-bench-flappy-20261214-093005");
    let value = plan.to_value();
    assert_eq!(value["prompts"], json!(["flappy_html5_canvas_game"]));
    assert_eq!(value["prompt_suite"], "flappy.jsonl");
    assert_eq!(value["seed"], 42);
    assert_eq!(
        value["output"],
        "out/cli-bench-flappy-20261214-093005/records.jsonl"
    );
    assert_eq!(
        value["envelope"],
        "out/cli-bench-flappy-20261214-093005/envelope.json"
    );
    assert_eq!(
        value["decode_trace"],
        "out/cli-bench-flappy-20261214-093005/decode-trace.jsonl"
    );
    assert!(
        Plan::new(
            RunOptions {
                suite: "nope".into(),
                ..plan.options
            },
            &now
        )
        .is_err()
    );
}
