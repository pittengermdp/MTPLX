//! The Fans tab: the fan tool the server found, each fan's speed, and the
//! Max and Apple-default buttons, over `/v1/mtplx/thermal/status` and
//! `/v1/mtplx/thermal/fan_mode`.

use std::time::Duration;

use dioxus::prelude::*;
use serde_json::{Value, json};

use crate::Ctx;

/// How long a mode change may take: the server verifies the fans after the
/// command (Apple's curve can take 12 s to come back).
const CHANGE_TIMEOUT: Duration = Duration::from_secs(45);

/// One fan's row, as `fan_summary` reports it.
#[derive(Clone, Debug, PartialEq)]
struct FanRow {
    name: String,
    actual: String,
    target: String,
    mode: String,
}

fn rpm(value: Option<&Value>) -> String {
    value
        .and_then(Value::as_f64)
        .map_or_else(|| "–".to_owned(), |rpm| format!("{rpm:.0}"))
}

/// The rows of a status answer's `fan_summary`.
fn fan_rows(status: &Value) -> Vec<FanRow> {
    status
        .pointer("/fan_summary/fans")
        .and_then(Value::as_array)
        .map(|fans| {
            fans.iter()
                .enumerate()
                .map(|(index, fan)| FanRow {
                    name: fan
                        .get("name")
                        .and_then(Value::as_str)
                        .map_or_else(|| format!("Fan {index}"), str::to_owned),
                    actual: rpm(fan.get("actual_rpm")),
                    target: rpm(fan.get("target_rpm")),
                    mode: fan
                        .get("mode")
                        .and_then(Value::as_str)
                        .unwrap_or("–")
                        .to_owned(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The tool line: its kind and version, or why there is none.
fn tool_line(status: &Value) -> String {
    let Some(selected) = status
        .pointer("/detection/selected")
        .filter(|selected| selected.is_object())
    else {
        return status
            .pointer("/detection/instructions")
            .and_then(Value::as_str)
            .unwrap_or("No fan-control tool found.")
            .to_owned();
    };
    let kind = selected
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("tool");
    let version = selected
        .pointer("/version/stdout")
        .and_then(Value::as_str)
        .filter(|version| !version.is_empty());
    match version {
        Some(version) => format!("{kind} {version}"),
        None => kind.to_owned(),
    }
}

/// What a mode change's answer says, in a line.
fn change_line(answer: &Value) -> Result<String, String> {
    let message = answer
        .pointer("/result/message")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if answer.get("verified").and_then(Value::as_bool) == Some(true) {
        let mode = answer
            .get("current_mode")
            .and_then(Value::as_str)
            .unwrap_or("?");
        Ok(format!("Fans now {mode}, verified."))
    } else if message.is_empty() {
        Err("The fans did not change.".to_owned())
    } else {
        Err(message.to_owned())
    }
}

#[component]
pub fn FansView() -> Element {
    let ctx = use_context::<Ctx>();
    let mut status = use_signal(|| None::<Value>);
    let mut message = use_signal(|| None::<Result<String, String>>);
    let mut busy = use_signal(|| false);

    let api = ctx.api.clone();
    let reload = move || {
        let api = api.clone();
        spawn(async move {
            match api.get("/v1/mtplx/thermal/status").await {
                Ok(answer) => status.set(Some(answer)),
                Err(reason) => message.set(Some(Err(reason))),
            }
        });
    };
    let first = reload.clone();
    use_hook(first);

    let change_api = ctx.api.clone();
    let after = reload.clone();
    let change = move |mode: &'static str| {
        let api = change_api.clone();
        let after = after.clone();
        busy.set(true);
        message.set(Some(Ok(format!("Setting {mode}…"))));
        spawn(async move {
            let answer = api
                .post_for(
                    "/v1/mtplx/thermal/fan_mode",
                    &json!({"mode": mode}),
                    CHANGE_TIMEOUT,
                )
                .await
                .and_then(|answer| change_line(&answer));
            message.set(Some(answer));
            busy.set(false);
            after();
        });
    };
    let mut set_max = change.clone();
    let mut set_default = change;

    let Some(current) = status.read().clone() else {
        return rsx! {
            h1 { "Fans" }
            if let Some(Err(reason)) = message.read().clone() {
                p { class: "lede", "No server answered. Start one on the Server tab, then open Fans again." }
                p { class: "error", "{reason}" }
            } else {
                p { class: "lede", "Reading the fans…" }
            }
        };
    };
    let mode = current
        .get("current_mode")
        .and_then(Value::as_str)
        .unwrap_or("default")
        .to_owned();
    let rows = fan_rows(&current);
    let tool = tool_line(&current);
    let available = current
        .pointer("/detection/available")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let disabled = *busy.read() || !available;
    rsx! {
        h1 { "Fans" }
        p { class: "lede", "Max pins every fan at full speed; Default gives them back to Apple's curve. The server checks the fans after each change." }
        div { class: "card",
            div { class: "row",
                span { class: "pill", "{mode}" }
                span { class: "muted grow", "{tool}" }
                button { onclick: move |_| reload(), disabled: *busy.read(), "Refresh" }
            }
        }
        div { class: "card",
            h2 { "Fans" }
            if rows.is_empty() {
                p { class: "muted", "No fan readings." }
            }
            for row in rows {
                div { class: "model-row",
                    div { class: "grow",
                        div { class: "model-name", "{row.name}" }
                        div { class: "model-detail", "mode {row.mode}" }
                    }
                    div { "{row.actual} RPM" }
                    div { class: "muted", "target {row.target}" }
                }
            }
        }
        div { class: "row",
            button { class: "primary", disabled, onclick: move |_| set_max("max"), "Max" }
            button { disabled, onclick: move |_| set_default("default"), "Default" }
            match message.read().clone() {
                Some(Ok(text)) => rsx! { span { class: "muted", "{text}" } },
                Some(Err(text)) => rsx! { span { class: "error", "{text}" } },
                None => rsx! {},
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{change_line, fan_rows, tool_line};

    #[test]
    fn rows_come_from_the_fan_summary() {
        let status = json!({"fan_summary": {"fans": [
            {"name": "Left", "actual_rpm": 2315, "target_rpm": 2300.0, "mode": "auto"},
            {"actual_rpm": null},
        ]}});
        let rows = fan_rows(&status);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].actual, "2315");
        assert_eq!(rows[0].target, "2300");
        assert_eq!(rows[1].name, "Fan 1");
        assert_eq!(rows[1].actual, "–");
    }

    #[test]
    fn the_tool_line_falls_back_to_the_instructions() {
        assert_eq!(
            tool_line(
                &json!({"detection": {"selected": {"kind": "thermalforge", "version": {"stdout": "0.2.1"}}}})
            ),
            "thermalforge 0.2.1"
        );
        assert_eq!(
            tool_line(&json!({"detection": {"selected": null, "instructions": "Install it."}})),
            "Install it."
        );
    }

    #[test]
    fn a_change_is_reported_only_when_verified() {
        assert_eq!(
            change_line(&json!({"verified": true, "current_mode": "max"})),
            Ok("Fans now max, verified.".to_owned())
        );
        assert_eq!(
            change_line(&json!({"verified": false, "result": {"message": "no tool"}})),
            Err("no tool".to_owned())
        );
    }
}
