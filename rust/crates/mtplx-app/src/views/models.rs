//! The Models tab: the official catalog, filtered, with a Serve button that
//! hands the model to the Server tab.

use dioxus::prelude::*;
use mtplx_models::{CatalogModel, catalog};

use crate::Tab;
use crate::format::fixed;
use crate::views::server::ServeRequest;

fn matches(model: &CatalogModel, filter: &str) -> bool {
    let filter = filter.trim().to_lowercase();
    filter.is_empty()
        || [
            &model.display_name,
            &model.hf_model_id,
            &model.id,
            &model.detail,
        ]
        .iter()
        .any(|field| field.to_lowercase().contains(&filter))
}

fn gib_of(bytes: u64) -> String {
    let gib = f64::from(u32::try_from(bytes / 1_048_576).unwrap_or(u32::MAX)) / 1024.0;
    fixed(Some(gib), 1, " GiB")
}

#[component]
pub fn ModelsView() -> Element {
    let mut filter = use_signal(String::new);
    let ServeRequest(mut serve) = use_context::<ServeRequest>();
    let mut tab = use_context::<Signal<Tab>>();
    let wanted = filter.read().clone();
    let models: Vec<&'static CatalogModel> = catalog()
        .models
        .iter()
        .filter(|m| matches(m, &wanted))
        .collect();
    rsx! {
        h1 { "Models" }
        p { class: "lede", "The MTPLX catalog. Serve sends a model to the Server tab." }
        div { class: "card",
            div { class: "row", style: "margin-bottom: 8px;",
                input { class: "grow", value: "{filter}", placeholder: "Filter by name or repository",
                    oninput: move |e| filter.set(e.value()) }
                span { class: "muted", "{models.len()} models" }
            }
            for model in models {
                div { key: "{model.id}", class: "model-row",
                    div { class: "grow",
                        div { class: "model-name", "{model.display_name}" }
                        div { class: "model-detail", "{model.hf_model_id} · {gib_of(model.size_bytes)} download · {model.peak_memory_gib:.0} GiB peak" }
                        div { class: "model-detail", "{model.detail}" }
                    }
                    button { class: "secondary",
                        onclick: move |_| {
                            serve.set(model.hf_model_id.clone());
                            tab.set(Tab::Server);
                        },
                        "Serve"
                    }
                }
            }
        }
    }
}
