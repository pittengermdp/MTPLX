//! Whether bytes on disk are another version the repository published.
//!
//! A plain file that is not what the pack's marker records is a file the
//! user edited, or a stale one: this port's pull once kept a file the Hub
//! had published again at the same size, and recorded the new blob id. The
//! repository's history tells them apart. An edit was never published.
//!
//! The Hub is asked only about such a file, and an answer it does not give
//! (or not in time) leaves the file to the user. Python has
//! no such check: its own pull leaves no such pack.

use super::PullOptions;
use crate::updates::{HUB_TIMEOUT, Hub, commits, file_version};

/// How many versions of a file are asked for, from the newest back.
const VERSIONS: usize = 50;

/// Whether `repo_id` published `blob_id` at `path`, on its main branch or
/// before the revision `options` names.
pub(super) async fn was_published(
    repo_id: &str,
    options: &PullOptions,
    path: &str,
    blob_id: &str,
) -> bool {
    let Ok(client) = reqwest::Client::builder().timeout(HUB_TIMEOUT).build() else {
        return false;
    };
    let hub = Hub {
        client: &client,
        endpoint: &options.endpoint,
        token: options.token.as_deref(),
    };
    let main = commits(&hub, repo_id, "main").await.unwrap_or_default();
    if in_history(&hub, repo_id, &main, path, blob_id).await {
        return true;
    }
    // A commit of another branch has a history of its own.
    let revision = options.revision.as_str();
    if revision == "main" || main.iter().any(|commit| commit == revision) {
        return false;
    }
    let branch = commits(&hub, repo_id, revision).await.unwrap_or_default();
    in_history(&hub, repo_id, &branch, path, blob_id).await
}

/// Whether `path` was `blob_id` at one of `commits` (newest first): each
/// answer names the commit that made the version, and the version before it
/// is the one of the next commit in the list.
async fn in_history(
    hub: &Hub<'_>,
    repo_id: &str,
    commits: &[String],
    path: &str,
    blob_id: &str,
) -> bool {
    let mut rest = commits;
    for _ in 0..VERSIONS {
        let Some(commit) = rest.first() else {
            return false;
        };
        let Some(version) = file_version(hub, repo_id, commit, path).await else {
            return false;
        };
        if version.blob_id.eq_ignore_ascii_case(blob_id) {
            return true;
        }
        let Some(made) = rest.iter().position(|commit| *commit == version.commit) else {
            return false;
        };
        rest = rest.get(made.saturating_add(1)..).unwrap_or_default();
    }
    false
}
