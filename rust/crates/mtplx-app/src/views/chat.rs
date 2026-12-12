//! The Chat tab: a streamed conversation with the served model, its
//! thinking folded away, and a Stop button that cancels on the server.

use dioxus::html::NamedKey;
use dioxus::prelude::*;
use serde_json::{Value, json};

use crate::Ctx;
use crate::api::ChatPiece;

/// One message of the conversation.
#[derive(Clone, Debug, Default, PartialEq)]
struct Turn {
    user: bool,
    content: String,
    reasoning: String,
}

fn history(turns: &[Turn]) -> Vec<Value> {
    turns
        .iter()
        .filter(|t| t.user || !t.content.is_empty())
        .map(|t| json!({"role": if t.user { "user" } else { "assistant" }, "content": t.content}))
        .collect()
}

#[component]
pub fn ChatView() -> Element {
    let ctx = use_context::<Ctx>();
    let mut turns = use_signal(Vec::<Turn>::new);
    let mut draft = use_signal(String::new);
    let mut busy = use_signal(|| false);
    let mut request_id = use_signal(|| None::<String>);
    let mut error = use_signal(|| None::<String>);

    let api = ctx.api.clone();
    let mut send = move || {
        let text = draft.read().trim().to_owned();
        if text.is_empty() || *busy.read() {
            return;
        }
        draft.set(String::new());
        error.set(None);
        turns.write().push(Turn {
            user: true,
            content: text,
            reasoning: String::new(),
        });
        let messages = history(&turns.read());
        turns.write().push(Turn::default());
        busy.set(true);
        request_id.set(None);
        let api = api.clone();
        spawn(async move {
            let result = api
                .chat(messages, |piece| match piece {
                    ChatPiece::Id(id) => request_id.set(Some(id)),
                    ChatPiece::Reasoning(text) => {
                        if let Some(last) = turns.write().last_mut() {
                            last.reasoning.push_str(&text);
                        }
                    }
                    ChatPiece::Content(text) => {
                        if let Some(last) = turns.write().last_mut() {
                            last.content.push_str(&text);
                        }
                    }
                    ChatPiece::Finished(_) => {}
                })
                .await;
            if let Err(reason) = result {
                let unanswered = turns.read().last().is_some_and(|turn| {
                    !turn.user && turn.content.is_empty() && turn.reasoning.is_empty()
                });
                if unanswered {
                    turns.write().pop();
                }
                error.set(Some(reason));
            }
            busy.set(false);
            request_id.set(None);
        });
    };
    let mut send_click = send.clone();
    let cancel_api = ctx.api.clone();
    let stop = move |_| {
        let Some(id) = request_id.read().clone() else {
            return;
        };
        let api = cancel_api.clone();
        spawn(async move {
            if let Err(reason) = api
                .post(&format!("/v1/mtplx/cancel/{id}"), &json!({}))
                .await
            {
                error.set(Some(reason));
            }
        });
    };

    let is_busy = *busy.read();
    rsx! {
        div { class: "chat",
            div { class: "row", style: "margin-bottom: 10px;",
                h1 { class: "grow", "Chat" }
                button {
                    class: "secondary",
                    disabled: is_busy || turns.read().is_empty(),
                    onclick: move |_| turns.write().clear(),
                    "New conversation"
                }
            }
            div { class: "turns",
                if turns.read().is_empty() {
                    p { class: "muted", "Ask the served model something. Its thinking appears folded above each answer." }
                }
                for (index, turn) in turns.read().iter().enumerate() {
                    div { key: "{index}", class: if turn.user { "turn user" } else { "turn assistant" },
                        if !turn.reasoning.is_empty() {
                            details { class: "thinking",
                                summary { "Thinking" }
                                "{turn.reasoning}"
                            }
                        }
                        if turn.content.is_empty() && !turn.user {
                            span { class: "muted", "…" }
                        } else {
                            "{turn.content}"
                        }
                    }
                }
            }
            if let Some(reason) = error.read().clone() {
                p { class: "error", "{reason}" }
            }
            div { class: "composer",
                textarea {
                    value: "{draft}",
                    placeholder: "Message (Enter sends, Shift+Enter breaks the line)",
                    oninput: move |e| draft.set(e.value()),
                    onkeydown: move |e| {
                        if e.key() == Key::Named(NamedKey::Enter) && !e.modifiers().shift() {
                            e.prevent_default();
                            send();
                        }
                    },
                }
                if is_busy {
                    button { class: "danger", onclick: stop, "Stop" }
                } else {
                    button { class: "primary", onclick: move |_| send_click(), "Send" }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{Turn, history};

    #[test]
    fn history_skips_the_empty_answer_being_written() {
        let turns = [
            Turn {
                user: true,
                content: "Hi".into(),
                reasoning: String::new(),
            },
            Turn::default(),
        ];
        assert_eq!(history(&turns), [json!({"role": "user", "content": "Hi"})]);
    }
}
