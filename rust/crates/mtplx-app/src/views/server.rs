//! The Server tab: start and stop an `mtplx-rs serve` process and read the
//! engine's status.

use std::time::Duration;

use dioxus::prelude::*;
use serde_json::Value;

use crate::format::{duration, engine_state, fixed, gib, number};
use crate::server::{Launch, binary, log_path, log_tail};
use crate::{Ctx, Health};

/// The model the Models tab asked the Server tab to serve.
#[derive(Clone, Copy)]
pub struct ServeRequest(pub Signal<String>);

/// The port of `http://host:port[/…]`, or 8091.
fn port_of(base: &str) -> u16 {
    base.rsplit(':')
        .next()
        .and_then(|tail| tail.split('/').next())
        .and_then(|p| p.parse().ok())
        .unwrap_or(8091)
}

#[component]
pub fn ServerView() -> Element {
    let ctx = use_context::<Ctx>();
    let health = use_context::<Signal<Health>>();
    let ServeRequest(mut model) = use_context::<ServeRequest>();
    let mut depth = use_signal(|| 0_usize);
    let mut error = use_signal(|| None::<String>);
    let mut log = use_signal(String::new);
    let mut running = use_signal(|| false);
    let process = ctx.process.clone();
    use_future(move || {
        let process = process.clone();
        async move {
            loop {
                log.set(log_tail(40));
                running.set(process.running());
                tokio::time::sleep(Duration::from_secs(2)).await;
            }
        }
    });

    let port = port_of(ctx.api.base());
    let start_process = ctx.process.clone();
    let stop_process = ctx.process.clone();
    let start = move |_| {
        let launch = Launch {
            model: model.read().trim().to_owned(),
            port,
            mtp_depth: *depth.read(),
        };
        if launch.model.is_empty() {
            error.set(Some("Choose a pack path or a model name first.".into()));
            return;
        }
        match start_process.start(&launch) {
            Ok(()) => {
                error.set(None);
                running.set(true);
            }
            Err(reason) => error.set(Some(reason)),
        }
    };
    let stop = move |_| {
        let process = stop_process.clone();
        spawn(async move {
            let _ = tokio::task::spawn_blocking(move || process.stop()).await;
            running.set(false);
        });
    };

    let is_running = *running.read();
    let status = match &*health.read() {
        Health::Waiting => rsx! { p { class: "muted", "Connecting…" } },
        Health::Unreachable(reason) => rsx! {
            p { class: "muted", "No server answers at {ctx.api.base()}." }
            p { class: "error", "{reason}" }
        },
        Health::Up(body) => status_view(body),
    };
    let bin = binary().display().to_string();
    let log_file = log_path().display().to_string();
    rsx! {
        h1 { "Server" }
        p { class: "lede", "Start the Rust engine on a local pack and watch it load." }
        div { class: "card",
            h2 { "Launch" }
            div { class: "row",
                label { class: "grow",
                    "Pack path or model name"
                    input {
                        value: "{model}",
                        placeholder: "~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality",
                        oninput: move |e| model.set(e.value()),
                    }
                }
                label {
                    "MTP drafts"
                    select {
                        onchange: move |e| depth.set(e.value().parse().unwrap_or(0)),
                        for d in 0..=3_usize {
                            option { value: "{d}", selected: d == *depth.read(),
                                if d == 0 { "off" } else { "{d}" }
                            }
                        }
                    }
                }
            }
            div { class: "row", style: "margin-top: 12px;",
                button { class: "primary", disabled: is_running, onclick: start, "Start" }
                button { class: "secondary", disabled: !is_running, onclick: stop, "Stop" }
                span { class: "muted", "Port {port} · {bin}" }
            }
            if let Some(reason) = error.read().clone() {
                p { class: "error", "{reason}" }
            }
        }
        div { class: "card",
            h2 { "Status" }
            {status}
        }
        div { class: "card",
            h2 { "Log" }
            p { class: "muted", "{log_file}" }
            pre { class: "log", "{log}" }
        }
    }
}

fn status_view(health: &Value) -> Element {
    let engine = health.get("engine").cloned().unwrap_or(Value::Null);
    let state = engine_state(health);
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
    let context = fixed(number(&engine, "context_limit"), 0, " tokens");
    let load = fixed(number(&engine, "load_seconds"), 1, " s");
    let served = fixed(number(&engine, "requests_served"), 0, "");
    let tokens = fixed(number(&engine, "tokens_generated"), 0, "");
    let speculation = match (number(&engine, "mtp_depth"), number(&engine, "block_width")) {
        (Some(depth), _) => format!("MTP, up to {depth:.0} drafts a round (greedy requests)"),
        (None, Some(width)) => format!("block drafter, {width:.0} rows a round"),
        (None, None) => "off (one token at a time)".to_owned(),
    };
    let active_mem = gib(number(&engine, "mlx_active_bytes"));
    let peak_mem = gib(number(&engine, "mlx_peak_bytes"));
    let version = health
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("?")
        .to_owned();
    rsx! {
        div { class: "row", style: "margin-bottom: 10px;",
            span { class: "pill {state}", "{state}" }
            span { class: "muted", "mtplx-rs {version}" }
        }
        if let Some(detail) = detail {
            p { class: "error", "{detail}" }
        }
        dl {
            dt { "Pack" } dd { "{pack}" }
            dt { "Context window" } dd { "{context}" }
            dt { "Loaded in" } dd { "{load}" }
            dt { "Uptime" } dd { "{uptime}" }
            dt { "Speculation" } dd { "{speculation}" }
            dt { "Requests served" } dd { "{served}" }
            dt { "Tokens generated" } dd { "{tokens}" }
            dt { "MLX memory" } dd { "{active_mem} active, {peak_mem} peak" }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::port_of;

    #[test]
    fn ports_of_urls() {
        assert_eq!(port_of("http://127.0.0.1:8091"), 8091);
        assert_eq!(port_of("http://localhost:9000/"), 9000);
        assert_eq!(port_of("http://localhost"), 8091);
    }
}
