//! Resolving a model name, alias, repo or URL to a Hugging Face repository
//! (`_hf_repo_id_from_ref`, `mtplx/artifacts.py`) and to the local pack
//! folder it names (`resolve_model_path`, `mtplx/hf_loader.py`).

use std::path::{Path, PathBuf};

use crate::catalog::{CatalogModel, catalog};
use crate::local::{SOURCE_MARKER_FILE, expand_user, is_complete, safe_model_name};
use crate::{Error, Result};

/// The first `/`-separated segments that make a reference a working folder
/// rather than a repository (`mtplx/artifacts.py:1065-1066`).
///
/// `models` and `outputs` are the download and forge trees, both ignored by
/// this repository's own `.gitignore`. Python compares all four exactly, so a
/// capitalised `Models/Repo` stays a repository.
pub(crate) const LOCAL_PATH_PREFIXES: [&str; 4] =
    ["models", "outputs", "RESEARCH:PLANS", "REFERENCES:TOOLS"];

/// The catalog model whose `id`, `hf_model_id`, `display_name` or one of
/// its `aliases` equals `text`, ignoring ASCII case and surrounding white
/// space.
#[must_use]
pub fn catalog_match(text: &str) -> Option<&'static CatalogModel> {
    let needle = text.trim();
    catalog().models.iter().find(|model| {
        trimmed_eq_ignore_ascii_case(&model.id, needle)
            || trimmed_eq_ignore_ascii_case(&model.hf_model_id, needle)
            || trimmed_eq_ignore_ascii_case(&model.display_name, needle)
            || model
                .aliases
                .iter()
                .any(|alias| trimmed_eq_ignore_ascii_case(alias, needle))
    })
}

fn trimmed_eq_ignore_ascii_case(left: &str, right: &str) -> bool {
    left.trim().eq_ignore_ascii_case(right)
}

/// The repository `text` names: a `huggingface.co` URL, a public alias, a
/// catalog id, or a bare `Owner/Repo`, canonicalised to the catalog's
/// casing. Local paths, other URLs and anything unrecognised give `None`.
#[must_use]
pub fn repo_id_from_ref(text: &str) -> Option<String> {
    let text = text.trim();
    if text.is_empty() || is_local_like_model_ref(text) {
        return None;
    }
    if let Some(repo) = huggingface_repo(text) {
        return Some(repo);
    }
    if has_scheme(text) {
        return None;
    }
    if !text.contains('/') && !text.contains('\\') {
        if let Some(alias) = catalog().public_aliases.get(&text.to_lowercase()) {
            return Some(alias.clone());
        }
        return catalog_match(text).map(|model| model.hf_model_id.clone());
    }
    if text.contains('\\') {
        return None;
    }
    let mut parts = text.split('/').filter(|part| !part.is_empty());
    let (Some(first), Some(second), None) = (parts.next(), parts.next(), parts.next()) else {
        return None;
    };
    if !matches!(first, "." | "..") && !matches!(second, "." | "..") {
        return Some(canonical(&format!("{first}/{second}")));
    }
    None
}

/// Whether `text` names a local path instead of a repository
/// (`_is_local_like_model_ref`, `mtplx/artifacts.py:1059-1066`), tested in
/// Python's order.
///
/// True when the ref exists relative to the working directory — a file as
/// much as a folder —, when it starts with `/`, `./`, `../` or `~`, or when
/// its first segment is in [`LOCAL_PATH_PREFIXES`] whether or not that folder
/// is there.
fn is_local_like_model_ref(text: &str) -> bool {
    expand_user(Path::new(text)).exists()
        || text.starts_with('/')
        || text.starts_with("./")
        || text.starts_with("../")
        || text.starts_with('~')
        || LOCAL_PATH_PREFIXES.contains(&text.split('/').next().unwrap_or_default())
}

/// The `Owner/Repo` of a `huggingface.co` URL, canonicalised; `None` for
/// any other URL shape.
fn huggingface_repo(text: &str) -> Option<String> {
    let (scheme, rest) = text.split_once("://")?;
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return None;
    }
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if !authority.eq_ignore_ascii_case("huggingface.co")
        && !authority.eq_ignore_ascii_case("www.huggingface.co")
    {
        return None;
    }
    let path = &rest[authority_end..];
    let path = &path[..path.find(['?', '#']).unwrap_or(path.len())];
    let mut parts = path.split('/').filter(|part| !part.is_empty());
    let (Some(owner), Some(repo_part)) = (parts.next(), parts.next()) else {
        return None;
    };
    let repo = repo_part.strip_suffix(".git").unwrap_or(repo_part);
    if owner.is_empty() || repo.is_empty() {
        return None;
    }
    Some(canonical(&format!("{owner}/{repo}")))
}

/// Whether `text` carries a `scheme:` prefix (RFC 3986's
/// `ALPHA *( ALPHA / DIGIT / "+" / "-" / "." ) ":"`).
fn has_scheme(text: &str) -> bool {
    let Some((prefix, _)) = text.split_once(':') else {
        return false;
    };
    !prefix.is_empty()
        && prefix.starts_with(|c: char| c.is_ascii_alphabetic())
        && prefix
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '-' || c == '.')
}

/// The catalog's `hf_model_id` for `repo` when the catalog knows it — by
/// repository, by id, alias or display name — else `repo` itself.
fn canonical(repo: &str) -> String {
    let matched = catalog()
        .models
        .iter()
        .find(|model| model.hf_model_id.eq_ignore_ascii_case(repo))
        .or_else(|| catalog_match(repo));
    matched.map_or_else(|| repo.to_string(), |model| model.hf_model_id.clone())
}

/// The local folder `reference` names: the reference itself, with `~/`
/// expanded, when that path exists; else the cached pack of the repository
/// `reference` names under `root`.
///
/// # Errors
///
/// [`Error::Resolve`] when the reference names no repository, or the
/// repository is not cached under `root`.
pub fn resolve_pack(reference: &str, root: &Path) -> Result<PathBuf> {
    let local = expand_user(Path::new(reference));
    if local.exists() {
        return Ok(local);
    }
    let Some(repo) = repo_id_from_ref(reference) else {
        return Err(Error::Resolve(format!(
            "Model path is not available locally: {}",
            local.display()
        )));
    };
    let cached = root.join(safe_model_name(&repo));
    if is_complete(&cached) {
        return Ok(cached);
    }
    // Branded local builds live under the bare repository basename; they
    // count only when their source marker names the repository.
    if let Some((_, basename)) = repo.split_once('/') {
        let branded = root.join(basename);
        if is_complete(&branded) && marker_names_repo(&branded, &repo) {
            return Ok(branded);
        }
    }
    Err(Error::Resolve(format!(
        "Model {repo} is not cached. Run: mtplx-rs pull {repo}"
    )))
}

/// Whether the folder's [`SOURCE_MARKER_FILE`] names `repo`, ignoring
/// ASCII case.
fn marker_names_repo(folder: &Path, repo: &str) -> bool {
    let Ok(text) = std::fs::read_to_string(folder.join(SOURCE_MARKER_FILE)) else {
        return false;
    };
    let Ok(document) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    document
        .get("repo_id")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|named| named.eq_ignore_ascii_case(repo))
}

#[cfg(test)]
mod tests {
    use super::{catalog_match, repo_id_from_ref, resolve_pack};
    use crate::catalog::catalog;
    use crate::{Error, local::SOURCE_MARKER_FILE};
    use std::path::{Path, PathBuf};

    /// A temporary test root, removed when the guard drops.
    struct TempRoot(PathBuf);

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn temp_root(name: &str) -> TempRoot {
        let path =
            std::env::temp_dir().join(format!("mtplx-models-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&path).expect("create the temporary root");
        TempRoot(path)
    }

    #[test]
    fn repo_id_from_ref_shapes() {
        assert_eq!(
            repo_id_from_ref("https://huggingface.co/Owner/Repo.git").as_deref(),
            Some("Owner/Repo")
        );
        assert_eq!(repo_id_from_ref("https://example.com/a/b"), None);
        assert_eq!(repo_id_from_ref("./a/b"), None);
        assert_eq!(repo_id_from_ref("a/b/c"), None);
        assert_eq!(repo_id_from_ref("hf:a/b"), None);
        assert_eq!(repo_id_from_ref(""), None);
        assert_eq!(repo_id_from_ref("  "), None);
        assert_eq!(repo_id_from_ref("/abs/path"), None);
        assert_eq!(repo_id_from_ref("Owner\\Repo"), None);
    }

    /// Python's `tests/test_artifacts.py:2976-2983`, plus the two rules this
    /// port was missing: a path that exists, and a reserved first segment.
    #[test]
    fn repo_id_from_ref_rejects_local_path_forms() {
        for reference in [
            "/tmp/Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
            "./Qwen3.6-27B-MTPLX-Optimized-Quality",
            "./inkling2-mini-bare-speed",
            "~/models/qwen38-27b-optimized-speed",
            "../Qwen3.6-27B-MTPLX-Optimized-Quality",
            "models/laguna-s21-oq4e",
            "models/Foo",
            "outputs/Foo",
            "RESEARCH:PLANS/foo",
            "REFERENCES:TOOLS/foo",
            "models",
            "outputs",
            "foo/bar/qwen38-27b-optimized-speed",
        ] {
            assert_eq!(
                repo_id_from_ref(reference),
                None,
                "{reference} names a local path, not a repository"
            );
        }
    }

    #[test]
    fn repo_id_from_ref_rejects_a_relative_path_that_exists() {
        assert!(
            Path::new("src/lib.rs").exists(),
            "cargo runs a test binary from the crate root"
        );
        // Two parts, no reserved segment, no path prefix: on disk it is a path.
        assert_eq!(repo_id_from_ref("src/lib.rs"), None);
        // The same shape with nothing behind it stays a repository.
        assert_eq!(
            repo_id_from_ref("src/no-such-pack.rs"),
            Some("src/no-such-pack.rs".to_owned())
        );
    }

    #[test]
    fn repo_id_from_ref_keeps_genuine_repo_ids() {
        assert_eq!(
            repo_id_from_ref("Owner/Repo").as_deref(),
            Some("Owner/Repo")
        );
        // The reserved segments match case-sensitively, as in Python.
        assert_eq!(
            repo_id_from_ref("Models/Repo").as_deref(),
            Some("Models/Repo")
        );
        assert_eq!(
            repo_id_from_ref("Outputs/Repo").as_deref(),
            Some("Outputs/Repo")
        );
    }

    #[test]
    fn repo_id_from_ref_catalog() {
        let first = &catalog().models[0];
        assert_eq!(
            repo_id_from_ref(&first.id).as_deref(),
            Some(first.hf_model_id.as_str())
        );
        let lower = first.hf_model_id.to_lowercase();
        assert_eq!(
            repo_id_from_ref(&lower).as_deref(),
            Some(first.hf_model_id.as_str()),
            "a lower-cased repository takes the catalog's casing"
        );
        let model = catalog_match(&format!("  {}  ", first.display_name.to_uppercase()))
            .expect("the display name matches");
        assert_eq!(model.id, first.id);
    }

    #[test]
    fn resolve_pack_finds_local_and_cached_packs() {
        let root = temp_root("resolve-pack");
        // An existing path wins over any repository reading.
        let existing = root.0.join("somewhere");
        std::fs::create_dir_all(&existing).expect("create the folder");
        assert_eq!(
            resolve_pack(existing.to_str().expect("utf-8 path"), &root.0)
                .expect("the existing path resolves"),
            existing
        );
        // A complete root/A--B is the pack of "A/B".
        let pack = root.0.join("A--B");
        std::fs::create_dir_all(&pack).expect("create the pack");
        std::fs::write(pack.join("config.json"), b"{}").expect("write config");
        std::fs::write(pack.join("x.safetensors"), b"weights").expect("write weights");
        assert_eq!(resolve_pack("A/B", &root.0).expect("A/B resolves"), pack);
        // A missing repository says so.
        match resolve_pack("Nope/Missing", &root.0) {
            Err(Error::Resolve(message)) => {
                assert!(
                    message.contains("Model Nope/Missing is not cached"),
                    "the message names the repository: {message}"
                );
                assert!(
                    message.contains("Run: mtplx-rs pull Nope/Missing"),
                    "the message carries the pull hint: {message}"
                );
            }
            other => panic!("expected Error::Resolve, got {other:?}"),
        }
        // A reference that is neither a path nor a repository says so.
        match resolve_pack("./not-here", &root.0) {
            Err(Error::Resolve(message)) => assert!(
                message.contains("Model path is not available locally"),
                "the message says the path is unavailable: {message}"
            ),
            other => panic!("expected Error::Resolve, got {other:?}"),
        }
    }

    /// A `models/Foo` that is not on disk is a missing path, not a repository
    /// to download (`mtplx/hf_loader.py:1984-1986`).
    #[test]
    fn resolve_pack_reports_a_local_ref_as_a_path() {
        let root = temp_root("resolve-pack-local");
        for reference in ["models/Foo", "outputs/Foo"] {
            match resolve_pack(reference, &root.0) {
                Err(Error::Resolve(message)) => assert!(
                    message.starts_with("Model path is not available locally: "),
                    "{reference} should report an unavailable path: {message}"
                ),
                other => panic!("expected Error::Resolve, got {other:?}"),
            }
        }
        // The message names the expanded path, as Python's does.
        let expanded = crate::local::expand_user(Path::new("~/mtplx-no-such-pack"));
        match resolve_pack("~/mtplx-no-such-pack", &root.0) {
            Err(Error::Resolve(message)) => assert!(
                message.ends_with(&expanded.display().to_string()),
                "the message carries the expanded path: {message}"
            ),
            other => panic!("expected Error::Resolve, got {other:?}"),
        }
        // A relative folder that exists answers itself before any cache probe.
        assert_eq!(
            resolve_pack("src", &root.0).expect("the crate's src folder is here"),
            PathBuf::from("src")
        );
        // So does an existing weights file: a path, and not a pack either.
        let pack = root.0.join("Owner--Pack");
        std::fs::create_dir_all(&pack).expect("create the folder");
        let weights = pack.join("model.safetensors");
        std::fs::write(&weights, b"weights").expect("write weights");
        assert_eq!(
            resolve_pack(weights.to_str().expect("utf-8 path"), &root.0)
                .expect("an existing file is its own path"),
            weights
        );
        // A genuine repository still resolves to its cached pack.
        let cached = root.0.join("Acme--Served");
        std::fs::create_dir_all(&cached).expect("create the pack");
        std::fs::write(cached.join("config.json"), b"{}").expect("write config");
        std::fs::write(cached.join("x.safetensors"), b"weights").expect("write weights");
        assert_eq!(
            resolve_pack("Acme/Served", &root.0).expect("Acme/Served resolves"),
            cached
        );
    }

    #[test]
    fn resolve_pack_falls_back_to_a_marked_basename() {
        let root = temp_root("resolve-pack-branded");
        // root/B holds a complete pack whose marker names Owner/Repo.
        let branded = root.0.join("Repo");
        std::fs::create_dir_all(&branded).expect("create the folder");
        std::fs::write(branded.join("config.json"), b"{}").expect("write config");
        std::fs::write(branded.join("x.safetensors"), b"weights").expect("write weights");
        let marker = serde_json::json!({ "repo_id": "owner/repo" });
        std::fs::write(branded.join(SOURCE_MARKER_FILE), marker.to_string()).expect("write marker");
        assert_eq!(
            resolve_pack("Owner/Repo", &root.0).expect("resolves"),
            branded
        );
        // Without the marker the folder belongs to no repository.
        std::fs::remove_file(branded.join(SOURCE_MARKER_FILE)).expect("remove marker");
        match resolve_pack("Owner/Repo", &root.0) {
            Err(Error::Resolve(message)) => assert!(message.contains("not cached")),
            other => panic!("expected Error::Resolve, got {other:?}"),
        }
    }
}
