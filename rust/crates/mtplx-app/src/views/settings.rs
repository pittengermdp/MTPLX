//! The Settings tab: the server's live sampling and reasoning settings,
//! read from and written to `/v1/mtplx/settings`.

use dioxus::prelude::*;
use serde_json::{Map, Value, json};

use crate::Ctx;

/// The efforts the settings route accepts (`normalize_reasoning_effort`:
/// `off`, `none` and `minimal` become `low`, `max` becomes `xhigh`). Thinking
/// itself is the `enable_thinking` checkbox.
const EFFORTS: [&str; 5] = ["auto", "low", "medium", "high", "xhigh"];

/// The efforts, plus the server's value when it is none of them.
fn effort_choices(current: &str) -> Vec<String> {
    let mut choices: Vec<String> = EFFORTS.iter().map(|e| (*e).to_owned()).collect();
    if !current.is_empty() && !EFFORTS.contains(&current) {
        choices.push(current.to_owned());
    }
    choices
}

/// The form's fields as text, as the inputs hold them.
#[derive(Clone, Debug, Default, PartialEq)]
struct Form {
    temperature: String,
    top_p: String,
    top_k: String,
    max_response_tokens: String,
    reasoning_effort: String,
    enable_thinking: bool,
}

fn field(settings: &Value, key: &str) -> String {
    match settings.get(key) {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    }
}

impl Form {
    fn from_settings(settings: &Value) -> Self {
        Self {
            temperature: field(settings, "temperature"),
            top_p: field(settings, "top_p"),
            top_k: field(settings, "top_k"),
            max_response_tokens: field(settings, "max_response_tokens"),
            reasoning_effort: field(settings, "reasoning_effort"),
            enable_thinking: settings
                .get("enable_thinking")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        }
    }

    /// The update: each field that differs from `before`, typed; an empty
    /// token cap is `null` (no cap).
    fn update(&self, before: &Self) -> Result<Map<String, Value>, String> {
        let mut update = Map::new();
        let float = |name: &str, text: &str| {
            text.trim()
                .parse::<f64>()
                .map(|v| json!(v))
                .map_err(|_| format!("{name} must be a number"))
        };
        let int = |name: &str, text: &str| {
            text.trim()
                .parse::<i64>()
                .map(|v| json!(v))
                .map_err(|_| format!("{name} must be a whole number"))
        };
        if self.temperature != before.temperature {
            update.insert(
                "temperature".into(),
                float("Temperature", &self.temperature)?,
            );
        }
        if self.top_p != before.top_p {
            update.insert("top_p".into(), float("Top p", &self.top_p)?);
        }
        if self.top_k != before.top_k {
            update.insert("top_k".into(), int("Top k", &self.top_k)?);
        }
        if self.max_response_tokens != before.max_response_tokens {
            let value = if self.max_response_tokens.trim().is_empty() {
                Value::Null
            } else {
                int("Response token cap", &self.max_response_tokens)?
            };
            update.insert("max_response_tokens".into(), value);
        }
        if self.reasoning_effort != before.reasoning_effort {
            update.insert("reasoning_effort".into(), json!(self.reasoning_effort));
        }
        if self.enable_thinking != before.enable_thinking {
            update.insert("enable_thinking".into(), json!(self.enable_thinking));
        }
        Ok(update)
    }
}

#[component]
pub fn SettingsView() -> Element {
    let ctx = use_context::<Ctx>();
    let mut loaded = use_signal(|| None::<Form>);
    let mut form = use_signal(Form::default);
    let mut message = use_signal(|| None::<Result<String, String>>);

    let api = ctx.api.clone();
    let reload = move || {
        let api = api.clone();
        spawn(async move {
            match api.get("/v1/mtplx/settings").await {
                Ok(settings) => {
                    let read = Form::from_settings(&settings);
                    form.set(read.clone());
                    loaded.set(Some(read));
                }
                Err(reason) => message.set(Some(Err(reason))),
            }
        });
    };
    let first = reload.clone();
    use_hook(first);

    let apply_api = ctx.api.clone();
    let apply = move |_| {
        let Some(before) = loaded.read().clone() else {
            return;
        };
        let update = match form.read().update(&before) {
            Ok(update) if update.is_empty() => {
                message.set(Some(Ok("Nothing changed.".into())));
                return;
            }
            Ok(update) => update,
            Err(reason) => {
                message.set(Some(Err(reason)));
                return;
            }
        };
        let api = apply_api.clone();
        let after = reload.clone();
        spawn(async move {
            match api.post("/v1/mtplx/settings", &Value::Object(update)).await {
                Ok(answer) => {
                    let applied = answer
                        .get("applied")
                        .and_then(Value::as_object)
                        .map(|a| a.keys().cloned().collect::<Vec<_>>().join(", "))
                        .unwrap_or_default();
                    message.set(Some(Ok(format!("Applied: {applied}"))));
                    after();
                }
                Err(reason) => message.set(Some(Err(reason))),
            }
        });
    };

    if loaded.read().is_none() {
        return rsx! {
            h1 { "Settings" }
            if let Some(Err(reason)) = message.read().clone() {
                p { class: "lede", "No server answered. Start one on the Server tab, then open Settings again." }
                p { class: "error", "{reason}" }
            } else {
                p { class: "lede", "Reading the server's settings…" }
            }
        };
    }
    let current = form.read().clone();
    rsx! {
        h1 { "Settings" }
        p { class: "lede", "Live settings: they apply to the next request, without a restart." }
        div { class: "card",
            h2 { "Sampling" }
            div { class: "row",
                label { "Temperature"
                    input { value: "{current.temperature}", oninput: move |e| form.write().temperature = e.value() }
                }
                label { "Top p"
                    input { value: "{current.top_p}", oninput: move |e| form.write().top_p = e.value() }
                }
                label { "Top k"
                    input { value: "{current.top_k}", oninput: move |e| form.write().top_k = e.value() }
                }
                label { "Response token cap (empty: none)"
                    input { value: "{current.max_response_tokens}", oninput: move |e| form.write().max_response_tokens = e.value() }
                }
            }
        }
        div { class: "card",
            h2 { "Reasoning" }
            div { class: "row",
                label { class: "check",
                    input { r#type: "checkbox", checked: current.enable_thinking,
                        onchange: move |e| form.write().enable_thinking = e.checked() }
                    "Thinking on"
                }
                label { "Effort"
                    select { onchange: move |e| form.write().reasoning_effort = e.value(),
                        for effort in effort_choices(&current.reasoning_effort) {
                            option { value: "{effort}", selected: current.reasoning_effort == effort, "{effort}" }
                        }
                    }
                }
            }
        }
        div { class: "row",
            button { class: "primary", onclick: apply, "Apply" }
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

    use super::{Form, effort_choices};

    #[test]
    fn an_unknown_effort_stays_choosable() {
        assert_eq!(effort_choices("high").len(), 5);
        assert_eq!(
            effort_choices("custom").last().map(String::as_str),
            Some("custom")
        );
    }

    #[test]
    fn the_update_carries_only_changed_fields() {
        let before =
            Form::from_settings(&json!({"temperature": 0.6, "top_k": 20, "enable_thinking": true}));
        let mut after = before.clone();
        after.top_k = "40".into();
        after.max_response_tokens = String::new();
        let update = after.update(&before).expect("valid");
        assert_eq!(serde_json::Value::Object(update), json!({"top_k": 40}));
        after.temperature = "warm".into();
        assert!(after.update(&before).is_err());
    }
}
