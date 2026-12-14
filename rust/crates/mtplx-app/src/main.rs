//! `mtplx-app`: the MTPLX Rust port's desktop window (Dioxus). It starts
//! and stops an `mtplx-rs serve` process, lists the catalog and the local
//! packs and pulls them, chats with the served model, and shows the
//! server's metrics, thermal state and live settings.
//!
//! ```text
//! mtplx-app [http://127.0.0.1:8091]     (or MTPLX_RS_URL)
//! ```

mod api;
mod format;
mod server;
mod views;

use std::time::Duration;

use dioxus::desktop::{Config, LogicalSize, WindowBuilder};
use dioxus::prelude::*;
use serde_json::Value;

use api::Api;
use server::ServerProcess;

/// What every view reads: the server's client and the process this window
/// started.
#[derive(Clone)]
pub struct Ctx {
    /// The server's client.
    pub api: Api,
    /// The `mtplx-rs serve` process this window started.
    pub process: ServerProcess,
}

/// The latest `/health` reading.
#[derive(Clone, Debug, PartialEq)]
pub enum Health {
    /// No answer yet.
    Waiting,
    /// The server did not answer; why.
    Unreachable(String),
    /// The `/health` document.
    Up(Value),
}

/// The sidebar's tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    /// Start, stop and the engine's status.
    Server,
    /// The catalog, the local packs and pulls.
    Models,
    /// A conversation with the served model.
    Chat,
    /// Throughput, requests, memory and thermal state.
    Metrics,
    /// The server's live settings.
    Settings,
    /// The fan tool, fan speeds and the Max and Default modes.
    Fans,
}

impl Tab {
    const ALL: [Self; 6] = [
        Self::Server,
        Self::Models,
        Self::Chat,
        Self::Metrics,
        Self::Settings,
        Self::Fans,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Server => "Server",
            Self::Models => "Models",
            Self::Chat => "Chat",
            Self::Metrics => "Metrics",
            Self::Settings => "Settings",
            Self::Fans => "Fans",
        }
    }
}

const STYLE: &str = include_str!("style.css");

fn main() {
    let url = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("MTPLX_RS_URL").ok())
        .unwrap_or_else(|| "http://127.0.0.1:8091".to_owned());
    let window = WindowBuilder::new()
        .with_title("MTPLX")
        .with_inner_size(LogicalSize::new(980.0, 680.0));
    let ctx = Ctx {
        api: Api::new(&url),
        process: ServerProcess::default(),
    };
    dioxus::LaunchBuilder::desktop()
        .with_cfg(Config::new().with_window(window).with_menu(None))
        .with_context(ctx)
        .launch(App);
}

/// The pack the Server tab starts with: the default Quality pack when it
/// is complete under the model root, else nothing (the field's placeholder
/// names it).
fn default_pack() -> String {
    let pack = mtplx_models::local::model_root(None)
        .join("Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality");
    if mtplx_models::local::is_complete(&pack) {
        pack.display().to_string()
    } else {
        String::new()
    }
}

#[component]
fn App() -> Element {
    let ctx = use_context::<Ctx>();
    let mut health = use_signal(|| Health::Waiting);
    let mut snapshot = use_signal(|| None::<Value>);
    let tab = use_signal(|| Tab::Server);
    let serve_model = use_signal(default_pack);
    use_context_provider(|| health);
    use_context_provider(|| views::server::ServeRequest(serve_model));
    use_context_provider(|| snapshot);
    use_context_provider(|| tab);
    let api = ctx.api.clone();
    use_future(move || {
        let api = api.clone();
        async move {
            loop {
                match api.get("/health").await {
                    Ok(body) => {
                        health.set(Health::Up(body));
                        snapshot.set(api.get("/v1/mtplx/snapshot").await.ok());
                    }
                    Err(reason) => {
                        health.set(Health::Unreachable(reason));
                        snapshot.set(None);
                    }
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
        }
    });
    let process = ctx.process.clone();
    use_drop(move || process.stop());

    let current = *tab.read();
    rsx! {
        style { {STYLE} }
        div { class: "shell",
            Sidebar {}
            main { class: "content",
                match current {
                    Tab::Server => rsx! { views::server::ServerView {} },
                    Tab::Models => rsx! { views::models::ModelsView {} },
                    Tab::Chat => rsx! { views::chat::ChatView {} },
                    Tab::Metrics => rsx! { views::metrics::MetricsView {} },
                    Tab::Settings => rsx! { views::settings::SettingsView {} },
                    Tab::Fans => rsx! { views::fans::FansView {} },
                }
            }
        }
    }
}

#[component]
fn Sidebar() -> Element {
    let mut tab = use_context::<Signal<Tab>>();
    let health = use_context::<Signal<Health>>();
    let ctx = use_context::<Ctx>();
    let (state, model) = match &*health.read() {
        Health::Waiting => ("waiting".to_owned(), "Connecting…".to_owned()),
        Health::Unreachable(_) => ("unreachable".to_owned(), "No server".to_owned()),
        Health::Up(body) => (
            format::engine_state(body).to_owned(),
            body.get("model")
                .and_then(Value::as_str)
                .unwrap_or("?")
                .to_owned(),
        ),
    };
    let current = *tab.read();
    rsx! {
        nav { class: "sidebar",
            div { class: "brand", "MTPLX" }
            div { class: "server-chip",
                span { class: "dot {state}" }
                div {
                    div { class: "chip-model", title: "{model}", "{model}" }
                    div { class: "chip-url", "{ctx.api.base()}" }
                }
            }
            for item in Tab::ALL {
                button {
                    class: if item == current { "nav-item active" } else { "nav-item" },
                    onclick: move |_| tab.set(item),
                    "{item.label()}"
                }
            }
        }
    }
}
