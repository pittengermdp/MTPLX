//! Model roots and the local pack listing (`mtplx list`).
//!
//! The model root holds one folder per model, named by [`safe_model_name`].
//! A folder counts as a pack when it holds `config.json` or a
//! [`SOURCE_MARKER_FILE`]; [`is_complete`] says whether its weights have
//! landed. A pull writes a [`TRANSFER_MARKER_FILE`] into its destination for
//! the pull's duration, so a half-downloaded folder never counts complete.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::catalog::catalog;
use crate::{Error, Result};

/// Written into a pack folder when a pull finishes: which repository and
/// revision its files came from.
pub const SOURCE_MARKER_FILE: &str = ".mtplx-source.json";
/// Written into a pull's destination for the duration of the pull: a folder
/// that still holds it is transferring.
pub const TRANSFER_MARKER_FILE: &str = ".mtplx-transfer.json";

/// The model root: `explicit`, else the `MTPLX_MODEL_DIR` environment
/// variable, else `~/.mtplx/models`. A leading `~/` expands to `$HOME`.
#[must_use]
pub fn model_root(explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return expand_user(path);
    }
    match std::env::var_os("MTPLX_MODEL_DIR") {
        Some(value) if !value.is_empty() => expand_user(Path::new(&value)),
        _ => expand_user(Path::new("~/.mtplx/models")),
    }
}

/// `~` and `~/...` expand to `$HOME`; when `$HOME` is unset the path stays
/// as written. Anything else is unchanged.
pub(crate) fn expand_user(path: &Path) -> PathBuf {
    match path.strip_prefix("~") {
        Ok(rest) => std::env::var_os("HOME")
            .map_or_else(|| path.to_path_buf(), |home| PathBuf::from(home).join(rest)),
        Err(_) => path.to_path_buf(),
    }
}

/// The folder name a repository maps to: `repo_id` trimmed of `/`, with
/// `/` becoming `--`.
#[must_use]
pub fn safe_model_name(repo_id: &str) -> String {
    repo_id.trim_matches('/').replace('/', "--")
}

/// Whether `path` holds a pack that is ready to run: a directory that is
/// not transferring, holds no file ending in `.part` at any depth, has a
/// non-empty `config.json`, and has weights — every distinct shard the
/// `model.safetensors.index.json` `weight_map` names, or, without an index,
/// at least one non-empty `*.safetensors` directly in the folder.
#[must_use]
pub fn is_complete(path: &Path) -> bool {
    if !path.is_dir() || path.join(TRANSFER_MARKER_FILE).exists() {
        return false;
    }
    if has_file_ending(path, ".part") {
        return false;
    }
    if !is_nonzero_file(&path.join("config.json")) {
        return false;
    }
    let index = path.join("model.safetensors.index.json");
    if index.is_file() {
        return index_weights_complete(&index, path);
    }
    has_nonzero_safetensors(path)
}

/// One row of `mtplx list`: a folder under the model root that looks like a
/// pack, with what is known about it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LocalPack {
    /// The folder name.
    pub name: String,
    /// The folder itself.
    pub path: PathBuf,
    /// The repository the source marker names, or the `A--B` folder name
    /// read as `A/B`.
    pub repo_id: Option<String>,
    /// The sum of the regular file sizes under the folder.
    pub size_bytes: u64,
    /// Whether [`is_complete`] says the pack is ready to run.
    pub complete: bool,
    /// The catalog id of the model whose `hf_model_id` is `repo_id`,
    /// ignoring ASCII case.
    pub catalog_id: Option<String>,
    /// That catalog model's display name.
    pub display_name: Option<String>,
}

/// One row per direct child directory of `root` whose name does not start
/// with `.` and that holds `config.json` or [`SOURCE_MARKER_FILE`], sorted
/// by name. A missing `root` lists nothing.
///
/// # Errors
///
/// [`Error::Io`] when `root` or one of its pack folders cannot be read.
pub fn list_packs(root: &Path) -> Result<Vec<LocalPack>> {
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(Error::Io {
                path: root.display().to_string(),
                source: error,
            });
        }
    };
    let mut packs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| io_error(root, error))?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        if name.starts_with('.')
            || !entry.file_type().is_ok_and(|file_type| file_type.is_dir())
            || !(path.join("config.json").exists() || path.join(SOURCE_MARKER_FILE).exists())
        {
            continue;
        }
        let repo_id = marker_repo_id(&path).or_else(|| dashed_repo_id(&name));
        let size_bytes = directory_size(&path)?;
        let complete = is_complete(&path);
        let (catalog_id, display_name) = catalog_row(repo_id.as_deref());
        packs.push(LocalPack {
            name,
            path,
            repo_id,
            size_bytes,
            complete,
            catalog_id,
            display_name,
        });
    }
    packs.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(packs)
}

/// The `"repo_id"` string the folder's [`SOURCE_MARKER_FILE`] holds, when
/// the marker parses and names one.
fn marker_repo_id(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path.join(SOURCE_MARKER_FILE)).ok()?;
    let document: serde_json::Value = serde_json::from_str(&text).ok()?;
    document
        .get("repo_id")
        .and_then(serde_json::Value::as_str)
        .map(String::from)
}

/// An `A--B` folder name — exactly one `--`, both sides non-empty — read
/// as `A/B`.
fn dashed_repo_id(name: &str) -> Option<String> {
    let mut parts = name.split("--");
    match (parts.next(), parts.next(), parts.next()) {
        (Some(owner), Some(repo), None) if !owner.is_empty() && !repo.is_empty() => {
            Some(format!("{owner}/{repo}"))
        }
        _ => None,
    }
}

/// The catalog id and display name of the catalog model whose `hf_model_id`
/// is `repo_id`, ignoring ASCII case.
fn catalog_row(repo_id: Option<&str>) -> (Option<String>, Option<String>) {
    let model = repo_id.and_then(|repo| {
        catalog()
            .models
            .iter()
            .find(|model| model.hf_model_id.eq_ignore_ascii_case(repo))
    });
    match model {
        Some(model) => (Some(model.id.clone()), Some(model.display_name.clone())),
        None => (None, None),
    }
}

/// The sum of the regular file sizes under `dir`, recursing into
/// subdirectories and never following symlinks.
///
/// # Errors
///
/// [`Error::Io`] when a directory or entry cannot be read.
fn directory_size(dir: &Path) -> Result<u64> {
    let entries = std::fs::read_dir(dir).map_err(|error| io_error(dir, error))?;
    let mut total = 0u64;
    for entry in entries {
        let entry = entry.map_err(|error| io_error(dir, error))?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| io_error(&path, error))?;
        if file_type.is_dir() {
            total = checked_sum(total, directory_size(&path)?, &path)?;
        } else if file_type.is_file() {
            let metadata = entry.metadata().map_err(|error| io_error(&path, error))?;
            total = checked_sum(total, metadata.len(), &path)?;
        }
    }
    Ok(total)
}

fn checked_sum(total: u64, addend: u64, path: &Path) -> Result<u64> {
    total.checked_add(addend).ok_or_else(|| Error::Io {
        path: path.display().to_string(),
        source: std::io::Error::other("file size sum overflowed"),
    })
}

fn io_error(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        path: path.display().to_string(),
        source,
    }
}

fn is_nonzero_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

/// Whether any file under `dir`, at any depth, has a name ending in
/// `suffix`. Symlinks are never followed.
fn has_file_ending(dir: &Path, suffix: &str) -> bool {
    walk_files(dir, &mut |path| {
        path.file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(suffix))
    })
}

/// Visits every regular file under `dir`, recursing into subdirectories and
/// never following symlinks, until `visit` returns `true`.
fn walk_files(dir: &Path, visit: &mut impl FnMut(&Path) -> bool) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if file_type.is_dir() {
            if walk_files(&path, visit) {
                return true;
            }
        } else if file_type.is_file() && visit(&path) {
            return true;
        }
    }
    false
}

/// Whether every distinct shard the index's `weight_map` names exists as a
/// non-empty file under `root`.
fn index_weights_complete(index: &Path, root: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(index) else {
        return false;
    };
    let Ok(document) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    let Some(weight_map) = document
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    let shards: BTreeSet<&str> = weight_map
        .values()
        .filter_map(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .collect();
    if shards.is_empty() {
        return false;
    }
    shards
        .into_iter()
        .all(|name| is_nonzero_file(&root.join(name)))
}

/// Whether at least one non-empty `*.safetensors` sits directly in `path`.
fn has_nonzero_safetensors(path: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry.file_type().is_ok_and(|file_type| file_type.is_file())
            && entry
                .path()
                .extension()
                .is_some_and(|extension| extension == OsStr::new("safetensors"))
            && is_nonzero_file(&entry.path())
    })
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{
        SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE, is_complete, list_packs, model_root,
        safe_model_name,
    };
    use crate::catalog::catalog;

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
    fn safe_model_name_trims_slashes_and_dashes() {
        assert_eq!(safe_model_name("a/b/"), "a--b");
        assert_eq!(safe_model_name("Owner/Repo"), "Owner--Repo");
        assert_eq!(safe_model_name("solo"), "solo");
    }

    #[test]
    fn model_root_prefers_explicit_and_expands_tilde() {
        assert_eq!(
            model_root(Some(Path::new("/tmp/models"))),
            PathBuf::from("/tmp/models")
        );
        if let Some(home) = std::env::var_os("HOME") {
            assert_eq!(
                model_root(Some(Path::new("~/models"))),
                PathBuf::from(home).join("models")
            );
        }
    }

    #[test]
    fn is_complete_needs_config_and_weights() {
        let root = temp_root("is-complete");
        let folder = root.0.join("A--B");
        std::fs::create_dir_all(&folder).expect("create the pack folder");
        assert!(!is_complete(&folder), "no config.json yet");
        std::fs::write(folder.join("config.json"), b"{}").expect("write config");
        assert!(!is_complete(&folder), "no weights yet");
        std::fs::write(folder.join("config.json"), b"").expect("empty the config");
        assert!(!is_complete(&folder), "an empty config.json blocks");
        std::fs::write(folder.join("config.json"), b"{}").expect("write config");
        std::fs::write(folder.join("x.safetensors"), b"weights").expect("write weights");
        assert!(is_complete(&folder));
        std::fs::write(folder.join("y.part"), b"half").expect("write a part");
        assert!(!is_complete(&folder), "a .part file blocks");
        std::fs::create_dir_all(folder.join("sub")).expect("create a subdirectory");
        std::fs::write(folder.join("sub").join("z.part"), b"deep").expect("write a nested part");
        assert!(!is_complete(&folder), "a nested .part file blocks");
        std::fs::remove_file(folder.join("sub").join("z.part")).expect("remove nested part");
        std::fs::remove_file(folder.join("y.part")).expect("remove the part");
        std::fs::write(folder.join(TRANSFER_MARKER_FILE), b"{}").expect("write marker");
        assert!(!is_complete(&folder), "a transfer marker blocks");
        std::fs::remove_file(folder.join(TRANSFER_MARKER_FILE)).expect("remove marker");
        let index =
            serde_json::json!({ "weight_map": { "w": "model-00001-of-00001.safetensors" } });
        std::fs::write(
            folder.join("model.safetensors.index.json"),
            index.to_string(),
        )
        .expect("write index");
        assert!(!is_complete(&folder), "the index names a missing shard");
        std::fs::write(folder.join("model-00001-of-00001.safetensors"), b"shard")
            .expect("write shard");
        assert!(is_complete(&folder));
    }

    #[test]
    fn list_packs_reads_markers_and_sorts() {
        let root = temp_root("list-packs");
        // A pack whose marker names the repository.
        let marked = root.0.join("zzz-marked");
        std::fs::create_dir_all(&marked).expect("create the marked folder");
        std::fs::write(marked.join("config.json"), b"{}").expect("write config");
        let marker_json = serde_json::json!({ "repo_id": "owner/marked" });
        std::fs::write(marked.join(SOURCE_MARKER_FILE), marker_json.to_string())
            .expect("write marker");
        std::fs::write(marked.join("x.safetensors"), b"12345").expect("write weights");
        // A folder with a config only: the repo comes from the A--B name.
        let dashed = root.0.join("A--B");
        std::fs::create_dir_all(&dashed).expect("create the dashed folder");
        std::fs::write(dashed.join("config.json"), b"{}").expect("write config");
        std::fs::write(dashed.join("x.safetensors"), b"12345").expect("write weights");
        // A hidden folder, a plain file and a folder with neither marker
        // nor config are not packs.
        let hidden = root.0.join(".hidden");
        std::fs::create_dir_all(&hidden).expect("create the hidden folder");
        std::fs::write(hidden.join("config.json"), b"{}").expect("write config");
        std::fs::write(root.0.join("plain-file"), b"x").expect("write the file");
        std::fs::create_dir_all(root.0.join("empty")).expect("create the empty folder");

        let packs = list_packs(&root.0).expect("list the packs");
        let names: Vec<&str> = packs.iter().map(|pack| pack.name.as_str()).collect();
        assert_eq!(names, ["A--B", "zzz-marked"], "sorted, skipping the rest");
        let dashed = packs
            .iter()
            .find(|pack| pack.name == "A--B")
            .expect("the A--B row");
        assert_eq!(dashed.repo_id.as_deref(), Some("A/B"));
        assert_eq!(dashed.size_bytes, 7);
        assert!(dashed.complete);
        assert_eq!(dashed.catalog_id, None);
        assert_eq!(dashed.display_name, None);
        let marked = packs
            .iter()
            .find(|pack| pack.name == "zzz-marked")
            .expect("the marked row");
        assert_eq!(marked.repo_id.as_deref(), Some("owner/marked"));
        // config.json (2) + the marker (26) + x.safetensors (5).
        assert_eq!(marked.size_bytes, 33);
        assert!(marked.complete);
    }

    #[test]
    fn list_packs_matches_the_catalog_ignoring_case() {
        let root = temp_root("list-packs-catalog");
        let expected = catalog()
            .models
            .iter()
            .find(|model| model.hf_model_id == "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality")
            .expect("the catalog holds the Qwen4 pack");
        let folder = root
            .0
            .join("youssofal--qwen4-35b-a3b-mtplx-optimized-quality");
        std::fs::create_dir_all(&folder).expect("create the folder");
        std::fs::write(folder.join("config.json"), b"{}").expect("write config");
        let marker = serde_json::json!({ "repo_id": expected.hf_model_id.to_lowercase() });
        std::fs::write(folder.join(SOURCE_MARKER_FILE), marker.to_string()).expect("write marker");
        let packs = list_packs(&root.0).expect("list the packs");
        assert_eq!(packs.len(), 1);
        assert_eq!(packs[0].catalog_id.as_deref(), Some(expected.id.as_str()));
        assert_eq!(
            packs[0].display_name.as_deref(),
            Some(expected.display_name.as_str())
        );
    }

    #[test]
    fn list_packs_of_a_missing_root_is_empty() {
        let root = temp_root("list-packs-missing");
        let missing = root.0.join("never-created");
        assert!(
            list_packs(&missing)
                .expect("a missing root lists nothing")
                .is_empty()
        );
    }
}
