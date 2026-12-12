//! `mtplx-app`: a Dioxus desktop window showing the status of an `mtplx-rs`
//! server, read from its `/health` once a second.
//!
//! ```text
//! mtplx-app [http://127.0.0.1:8091]     (or MTPLX_RS_URL)
//! ```

mod health;

use dioxus::desktop::{Config, LogicalSize, WindowBuilder};
use dioxus::prelude::*;
use serde_json::Value;

use health::{Poll, poller};

/// The server the window watches.
#[derive(Clone)]
struct ServerUrl(String);

const STYLE: &str = r"
:root { color-scheme: light dark; font-family: -apple-system, BlinkMacSystemFont, sans-serif; }
body { margin: 0; background: Canvas; color: CanvasText; }
main { padding: 20px 22px; }
header { display: flex; align-items: center; gap: 10px; margin-bottom: 4px; }
h1 { font-size: 17px; font-weight: 600; margin: 0; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pill { font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px; color: white; }
.ready { background: #1f8f4e; } .busy { background: #2563eb; } .loading { background: #b7791f; }
.failed, .stopped, .unreachable { background: #c53030; } .waiting { background: #718096; }
.sub { font-size: 12px; opacity: 0.65; margin: 0 0 16px; word-break: break-all; }
dl { display: grid; grid-template-columns: 140px 1fr; gap: 8px 18px; margin: 0; font-size: 13px; }
dt { opacity: 0.7; } dd { margin: 0; font-variant-numeric: tabular-nums; }
section { border-top: 1px solid color-mix(in srgb, CanvasText 15%, transparent); padding-top: 14px; margin-top: 14px; }
h2 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.6; margin: 0 0 10px; }
.error { color: #c53030; font-size: 13px; }
";

fn main() {
    let url = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("MTPLX_RS_URL").ok())
        .unwrap_or_else(|| "http://127.0.0.1:8091".to_owned());
    let window = WindowBuilder::new()
        .with_title("MTPLX (Rust)")
        .with_inner_size(LogicalSize::new(480.0, 560.0));
    dioxus::LaunchBuilder::desktop()
        .with_cfg(Config::new().with_window(window).with_menu(None))
        .with_context(ServerUrl(url))
        .launch(App);
}

fn number(value: &Value, key: &str) -> Option<f64> {
    value.get(key).and_then(Value::as_f64)
}

fn fixed(value: Option<f64>, digits: usize, unit: &str) -> String {
    value.map_or_else(|| "–".to_owned(), |v| format!("{v:.digits$}{unit}"))
}

fn gib(bytes: Option<f64>) -> String {
    fixed(bytes.map(|b| b / 1_073_741_824.0), 2, " GiB")
}

fn duration(seconds: f64) -> String {
    let whole = format!("{seconds:.0}").parse::<u64>().unwrap_or(0);
    format!(
        "{}h {:02}m {:02}s",
        whole / 3600,
        whole / 60 % 60,
        whole % 60
    )
}

#[component]
fn App() -> Element {
    let ServerUrl(url) = use_context::<ServerUrl>();
    let mut poll = use_signal(|| Poll::Waiting);
    let watched = url.clone();
    use_future(move || {
        let url = watched.clone();
        async move {
            let mut updates = poller(url);
            while let Some(update) = updates.recv().await {
                poll.set(update);
            }
        }
    });

    let current = poll.read().clone();
    let (state, model, body) = match &current {
        Poll::Waiting => ("waiting", "Connecting…".to_owned(), rsx! {}),
        Poll::Unreachable(reason) => (
            "unreachable",
            "No server".to_owned(),
            rsx! { p { class: "error", "{reason}" } },
        ),
        Poll::Health(health) => {
            let engine = health.get("engine").cloned().unwrap_or(Value::Null);
            let state = match engine.get("state").and_then(Value::as_str) {
                Some("ready") => "ready",
                Some("busy") => "busy",
                Some("loading") => "loading",
                Some("failed") => "failed",
                Some("stopped") => "stopped",
                _ => "waiting",
            };
            let model = health
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("?")
                .to_owned();
            (state, model, status_view(health, &engine))
        }
    };
    rsx! {
        style { {STYLE} }
        main {
            header {
                h1 { "{model}" }
                span { class: "pill {state}", "{state}" }
            }
            p { class: "sub", "{url}" }
            {body}
        }
    }
}

fn status_view(health: &Value, engine: &Value) -> Element {
    let pack = engine
        .get("pack")
        .and_then(Value::as_str)
        .unwrap_or("–")
        .to_owned();
    let detail = engine
        .get("detail")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let uptime = number(health, "uptime_seconds").map_or_else(|| "–".to_owned(), duration);
    let context = fixed(number(engine, "context_limit"), 0, " tokens");
    let load = fixed(number(engine, "load_seconds"), 1, " s");
    let active = match (
        number(engine, "active_requests"),
        number(engine, "active_generated_tokens"),
    ) {
        (Some(requests), Some(generated)) if requests > 0.0 => {
            format!("{requests:.0} requests, {generated:.0} tokens generated")
        }
        _ => "none".to_owned(),
    };
    let queued = fixed(number(engine, "queued_requests"), 0, "");
    let served = fixed(number(engine, "requests_served"), 0, "");
    let tokens = fixed(number(engine, "tokens_generated"), 0, "");
    let prefill = fixed(
        number(engine, "last_prefill_tokens_per_second"),
        1,
        " tok/s",
    );
    let decode = fixed(number(engine, "last_decode_tokens_per_second"), 1, " tok/s");
    let speculation = match (number(engine, "mtp_depth"), number(engine, "block_width")) {
        (Some(depth), _) => format!("MTP, up to {depth:.0} drafts a round (greedy requests)"),
        (None, Some(width)) => {
            format!("block drafter, {width:.0} rows a round (greedy requests)")
        }
        (None, None) => "off (one token at a time)".to_owned(),
    };
    let acceptance = fixed(
        number(engine, "last_acceptance_rate").map(|rate| rate * 100.0),
        1,
        "% of drafts",
    );
    let active_mem = gib(number(engine, "mlx_active_bytes"));
    let peak_mem = gib(number(engine, "mlx_peak_bytes"));
    let version = health
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("?")
        .to_owned();
    rsx! {
        if let Some(detail) = detail {
            p { class: "error", "{detail}" }
        }
        dl {
            dt { "Pack" } dd { "{pack}" }
            dt { "Context window" } dd { "{context}" }
            dt { "Loaded in" } dd { "{load}" }
            dt { "Uptime" } dd { "{uptime}" }
            dt { "Server" } dd { "mtplx-rs {version}" }
            dt { "Speculation" } dd { "{speculation}" }
        }
        section {
            h2 { "Requests" }
            dl {
                dt { "In flight" } dd { "{active}" }
                dt { "Queued" } dd { "{queued}" }
                dt { "Served" } dd { "{served}" }
                dt { "Tokens generated" } dd { "{tokens}" }
            }
        }
        section {
            h2 { "Last request" }
            dl {
                dt { "Prefill" } dd { "{prefill}" }
                dt { "Decode" } dd { "{decode}" }
                dt { "Accepted" } dd { "{acceptance}" }
            }
        }
        section {
            h2 { "Memory (MLX)" }
            dl {
                dt { "Active" } dd { "{active_mem}" }
                dt { "Peak" } dd { "{peak_mem}" }
            }
        }
    }
}
