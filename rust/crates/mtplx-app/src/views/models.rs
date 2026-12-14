//! The Models tab: the packs on this Mac, each with a Serve button that
//! hands it to the Server tab, and the official catalog, with a Pull button
//! that downloads a model (resumed and verified) and shows its progress.

use std::collections::BTreeMap;

use dioxus::prelude::*;
use mtplx_models::local::{LocalPack, list_packs, model_root};
use mtplx_models::pull::{Progress, PullOptions, pull};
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

/// A pull in flight or finished, by repository.
#[derive(Clone, Debug, Default, PartialEq)]
struct PullState {
    /// Bytes of finished files, those already present included.
    landed: u64,
    /// Bytes of the file downloading now.
    current: u64,
    /// Bytes in all.
    total: u64,
    /// The file downloading now.
    file: String,
    /// `Some` once it ended: `Ok` or why it failed.
    ended: Option<Result<(), String>>,
}

impl PullState {
    /// Progress as a percentage, 0 to 100.
    fn percent(&self) -> u64 {
        ((self.landed + self.current) * 100)
            .checked_div(self.total)
            .unwrap_or(0)
            .min(100)
    }

    fn apply(&mut self, progress: Progress) {
        match progress {
            Progress::Planned {
                total_bytes,
                present_bytes,
                ..
            } => {
                self.total = total_bytes;
                self.landed = present_bytes;
            }
            Progress::File { path, done, total } => {
                if done >= total {
                    self.landed += total;
                    self.current = 0;
                } else {
                    self.current = done;
                }
                self.file = path;
            }
            Progress::Done { .. } => self.current = 0,
            // A retry resumes the same file; verifying moves no bytes.
            Progress::Retrying { .. } | Progress::Verifying => {}
        }
    }
}

enum Message {
    Progress(Progress),
    Ended(Result<(), String>),
}

#[component]
pub fn ModelsView() -> Element {
    let mut filter = use_signal(String::new);
    let ServeRequest(mut serve) = use_context::<ServeRequest>();
    let mut tab = use_context::<Signal<Tab>>();
    let mut local = use_signal(Vec::<LocalPack>::new);
    let mut list_error = use_signal(|| None::<String>);
    let mut pulls = use_signal(BTreeMap::<String, PullState>::new);

    let mut refresh = move || match list_packs(&model_root(None)) {
        Ok(packs) => {
            local.set(packs);
            list_error.set(None);
        }
        Err(error) => list_error.set(Some(error.to_string())),
    };
    use_hook(refresh);

    let mut start_pull = move |repo: String| {
        pulls.write().insert(repo.clone(), PullState::default());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Message>();
        let target = repo.clone();
        // On a runtime worker: the pull hashes files on the calling thread.
        tokio::spawn(async move {
            let progress_tx = tx.clone();
            let result = pull(
                &target,
                &model_root(None),
                &PullOptions::default(),
                move |p| {
                    let _ = progress_tx.send(Message::Progress(p));
                },
            )
            .await;
            let _ = tx.send(Message::Ended(
                result.map(|_| ()).map_err(|error| error.to_string()),
            ));
        });
        spawn(async move {
            while let Some(message) = rx.recv().await {
                let mut all = pulls.write();
                let state = all.entry(repo.clone()).or_default();
                match message {
                    Message::Progress(progress) => state.apply(progress),
                    Message::Ended(result) => {
                        state.ended = Some(result);
                        drop(all);
                        refresh();
                    }
                }
            }
        });
    };

    let wanted = filter.read().clone();
    let models: Vec<&'static CatalogModel> = catalog()
        .models
        .iter()
        .filter(|m| matches(m, &wanted))
        .collect();
    let packs = local.read().clone();
    let root = model_root(None).display().to_string();
    rsx! {
        h1 { "Models" }
        p { class: "lede", "Packs on this Mac and the MTPLX catalog. Serve sends a pack to the Server tab." }
        div { class: "card",
            h2 { "On this Mac" }
            p { class: "muted", "{root}" }
            if let Some(reason) = list_error.read().clone() {
                p { class: "error", "{reason}" }
            }
            if packs.is_empty() {
                p { class: "muted", "No packs yet. Pull one from the catalog below." }
            }
            for pack in packs {
                {
                    let path = pack.path.display().to_string();
                    let title = pack.display_name.clone().unwrap_or_else(|| pack.name.clone());
                    let repo = pack.repo_id.clone().unwrap_or_default();
                    let state = if pack.complete { "complete" } else { "partial" };
                    rsx! {
                        div { key: "{path}", class: "model-row",
                            div { class: "grow",
                                div { class: "model-name", "{title}" }
                                div { class: "model-detail", "{repo} · {gib_of(pack.size_bytes)} · {state}" }
                            }
                            button { class: "secondary", disabled: !pack.complete,
                                onclick: move |_| {
                                    serve.set(path.clone());
                                    tab.set(Tab::Server);
                                },
                                "Serve"
                            }
                        }
                    }
                }
            }
        }
        div { class: "card",
            h2 { "Catalog" }
            div { class: "row", style: "margin-bottom: 8px;",
                input { class: "grow", value: "{filter}", placeholder: "Filter by name or repository",
                    oninput: move |e| filter.set(e.value()) }
                span { class: "muted", "{models.len()} models" }
            }
            for model in models {
                {
                    let here = local.read().iter().any(|p| p.complete && p.catalog_id.as_deref() == Some(model.id.as_str()));
                    let pulling = pulls.read().get(&model.hf_model_id).cloned();
                    let running = pulling.as_ref().is_some_and(|p| p.ended.is_none());
                    let repo = model.hf_model_id.clone();
                    rsx! {
                        div { key: "{model.id}", class: "model-row",
                            div { class: "grow",
                                div { class: "model-name", "{model.display_name}" }
                                div { class: "model-detail", "{model.hf_model_id} · {gib_of(model.size_bytes)} download · {model.peak_memory_gib:.0} GiB peak" }
                                div { class: "model-detail", "{model.detail}" }
                                if let Some(state) = pulling {
                                    match state.ended.clone() {
                                        None => rsx! {
                                            div { class: "progress", div { style: "width: {state.percent()}%;" } }
                                            div { class: "model-detail", "{state.percent()}% · {state.file}" }
                                        },
                                        Some(Ok(())) => rsx! { div { class: "model-detail", "Pulled." } },
                                        Some(Err(reason)) => rsx! { div { class: "error", "{reason}" } },
                                    }
                                }
                            }
                            if here {
                                span { class: "muted", "On this Mac" }
                            } else {
                                button { class: "secondary", disabled: running,
                                    onclick: move |_| start_pull(repo.clone()),
                                    if running { "Pulling…" } else { "Pull" }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use mtplx_models::pull::Progress;

    use super::PullState;

    #[test]
    fn progress_counts_landed_and_current_bytes() {
        let mut state = PullState::default();
        state.apply(Progress::Planned {
            files: 2,
            total_bytes: 100,
            present_bytes: 20,
        });
        state.apply(Progress::File {
            path: "a".into(),
            done: 30,
            total: 60,
        });
        assert_eq!(state.percent(), 50);
        state.apply(Progress::File {
            path: "a".into(),
            done: 60,
            total: 60,
        });
        assert_eq!(state.percent(), 80);
    }
}
