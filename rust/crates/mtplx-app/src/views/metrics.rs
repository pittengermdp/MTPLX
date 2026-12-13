//! The Metrics tab: throughput, the requests in flight (with cancel), the
//! last requests, lifetime totals, memory and the thermal state, from the
//! server's snapshot and `/health`.

use dioxus::prelude::*;
use serde_json::{Value, json};

use crate::format::{duration, fixed, gib, number, sparkline};
use crate::{Ctx, Health};

#[component]
fn Tile(label: String, value: String, unit: String) -> Element {
    rsx! {
        div { class: "tile",
            div { class: "tile-label", "{label}" }
            div { class: "tile-value", "{value}" span { class: "tile-unit", "{unit}" } }
        }
    }
}

fn text(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("–")
        .to_owned()
}

#[component]
pub fn MetricsView() -> Element {
    let ctx = use_context::<Ctx>();
    let snapshot = use_context::<Signal<Option<Value>>>();
    let health = use_context::<Signal<Health>>();
    let mut error = use_signal(|| None::<String>);

    let Some(snap) = snapshot.read().clone() else {
        return rsx! {
            h1 { "Metrics" }
            p { class: "lede", "Start a server to see its throughput, requests and memory." }
        };
    };
    let latest = snap.get("latest").cloned().unwrap_or(Value::Null);
    let lifetime = snap.get("lifetime").cloned().unwrap_or(Value::Null);
    let mem = snap.get("mem").cloned().unwrap_or(Value::Null);
    let history: Vec<f64> = snap
        .pointer("/rolling/history")
        .and_then(Value::as_array)
        .map(|h| h.iter().filter_map(|p| number(p, "tok_s")).collect())
        .unwrap_or_default();
    let points = sparkline(&history, 600.0, 70.0);
    let in_flight: Vec<Value> = snap
        .get("in_flight")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let recent: Vec<Value> = snap
        .get("recent")
        .and_then(Value::as_array)
        .map(|r| r.iter().rev().take(12).cloned().collect())
        .unwrap_or_default();
    let (pressure, fan) = match &*health.read() {
        Health::Up(body) => (
            body.pointer("/thermal_pressure/level")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned(),
            body.pointer("/thermal/fan_summary/error")
                .and_then(Value::as_str)
                .map_or_else(|| "available".to_owned(), str::to_owned),
        ),
        _ => ("unknown".to_owned(), "unknown".to_owned()),
    };
    let uptime = number(&snap, "uptime_s").map_or_else(|| "–".to_owned(), duration);

    rsx! {
        h1 { "Metrics" }
        p { class: "lede", "Up {uptime}. Figures refresh every second." }
        div { class: "tiles",
            Tile { label: "Decode", value: fixed(number(&latest, "decode_tok_s"), 1, ""), unit: "tok/s" }
            Tile { label: "Prefill", value: fixed(number(&latest, "prefill_tok_s"), 0, ""), unit: "tok/s" }
            Tile { label: "First token", value: fixed(number(&latest, "ttft_s").map(|s| s * 1000.0), 0, ""), unit: "ms" }
            Tile { label: "Requests", value: fixed(number(&lifetime, "requests_total"), 0, ""), unit: "" }
            Tile { label: "Tokens", value: fixed(number(&lifetime, "tokens_total"), 0, ""), unit: "" }
            Tile { label: "MLX memory", value: gib(number(&mem, "active_memory_bytes")), unit: "" }
        }
        div { class: "card",
            h2 { "Decode rate, last five minutes" }
            if points.is_empty() {
                p { class: "muted", "Two finished requests draw the line." }
            } else {
                svg { class: "spark", view_box: "0 0 600 70", preserve_aspect_ratio: "none",
                    polyline { points: "{points}" }
                }
            }
        }
        div { class: "card",
            h2 { "In flight" }
            if let Some(reason) = error.read().clone() {
                p { class: "error", "{reason}" }
            }
            if in_flight.is_empty() {
                p { class: "muted", "No request is running." }
            } else {
                table {
                    tr { th { "Request" } th { "Prompt" } th { class: "num", "Tokens" } th { class: "num", "Age" } th {} }
                    for row in in_flight {
                        {
                            let id = text(&row, "request_id");
                            let tokens = fixed(row.pointer("/last_progress/completion_tokens").and_then(Value::as_f64), 0, "");
                            let age = fixed(number(&row, "age_s"), 1, " s");
                            let preview = text(&row, "prompt_preview");
                            let cancelled = row.get("cancelled").and_then(Value::as_bool).unwrap_or(false);
                            let target = id.clone();
                            let api = ctx.api.clone();
                            let cancel = move |_| {
                                let api = api.clone();
                                let id = target.clone();
                                spawn(async move {
                                    match api.post(&format!("/v1/mtplx/cancel/{id}"), &json!({})).await {
                                        Ok(_) => error.set(None),
                                        Err(reason) => error.set(Some(reason)),
                                    }
                                });
                            };
                            rsx! {
                                tr { key: "{id}",
                                    td { "{id}" } td { "{preview}" } td { class: "num", "{tokens}" } td { class: "num", "{age}" }
                                    td {
                                        button { class: "secondary", disabled: cancelled, onclick: cancel,
                                            if cancelled { "Cancelling" } else { "Cancel" }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        div { class: "card",
            h2 { "Last requests" }
            if recent.is_empty() {
                p { class: "muted", "None yet." }
            } else {
                table {
                    tr {
                        th { "Route" } th { class: "num", "Prompt" } th { class: "num", "Output" }
                        th { class: "num", "First token" } th { class: "num", "Decode" } th { "Finish" }
                    }
                    for (index, row) in recent.iter().enumerate() {
                        tr { key: "{index}",
                            td { "{text(row, \"endpoint\")}" }
                            td { class: "num", "{fixed(number(row, \"prompt_tokens\"), 0, \"\")}" }
                            td { class: "num", "{fixed(number(row, \"completion_tokens\"), 0, \"\")}" }
                            td { class: "num", "{fixed(number(row, \"ttft_s\").map(|s| s * 1000.0), 0, \" ms\")}" }
                            td { class: "num", "{fixed(number(row, \"decode_tok_s\"), 1, \" tok/s\")}" }
                            td { "{text(row, \"finish_reason\")}" }
                        }
                    }
                }
            }
        }
        div { class: "card",
            h2 { "Thermal" }
            dl {
                dt { "Pressure" } dd { "{pressure}" }
                dt { "Fan control" } dd { "{fan}" }
                dt { "Peak MLX memory" } dd { "{gib(number(&mem, \"peak_memory_bytes\"))}" }
            }
        }
    }
}
