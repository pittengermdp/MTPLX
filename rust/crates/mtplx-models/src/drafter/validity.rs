//! Whether a drafter folder holds a drafter that can load
//! (`mtplx/hf_loader.py`, `_optional_drafter_dir_*`): a `config.json` that is
//! a JSON object and weights whose safetensors headers parse and stay inside
//! their files. Only headers are read, never the tensors.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path};

use serde_json::{Map, Value};

use crate::library::read_json_dict;
use crate::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE};
use crate::updates::stage::exists_here;

const INDEX_FILE: &str = "model.safetensors.index.json";
/// `_SAFETENSORS_MAX_HEADER_BYTES`.
const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;

/// The tensors a weight index expects in each shard.
type ShardTensors = BTreeMap<String, Vec<String>>;

/// `_safetensors_file_has_valid_header`: the file opens with a header that
/// fits it, every tensor's bytes lie inside the payload, and each of
/// `required` is a tensor of the file.
fn has_valid_header(path: &Path, required: &[String]) -> bool {
    let Some((header, payload)) = read_header(path) else {
        return false;
    };
    header
        .iter()
        .filter(|(name, _)| *name != "__metadata__")
        .all(|(_, entry)| is_tensor_entry(entry, payload))
        && required
            .iter()
            .all(|name| name != "__metadata__" && header.contains_key(name))
}

/// The header of the safetensors file at `path` and the bytes that follow it.
fn read_header(path: &Path) -> Option<(Map<String, Value>, u64)> {
    if !path.is_file() {
        return None;
    }
    let mut file = std::fs::File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).ok()?;
    let length = u64::from_le_bytes(prefix);
    if length == 0 || length > MAX_HEADER_BYTES {
        return None;
    }
    let payload = size.checked_sub(8 + length)?;
    let mut raw = vec![0u8; usize::try_from(length).ok()?];
    file.read_exact(&mut raw).ok()?;
    match serde_json::from_slice(&raw).ok()? {
        Value::Object(header) => Some((header, payload)),
        _ => None,
    }
}

/// A tensor's header entry: a `dtype`, a `shape`, and `data_offsets` in
/// order and inside a payload of `payload` bytes.
fn is_tensor_entry(entry: &Value, payload: u64) -> bool {
    let has_dtype = entry
        .get("dtype")
        .and_then(Value::as_str)
        .is_some_and(|dtype| !dtype.is_empty());
    let has_shape = entry.get("shape").is_some_and(Value::is_array);
    let offsets = entry.get("data_offsets").and_then(Value::as_array);
    has_dtype
        && has_shape
        && offsets.is_some_and(|offsets| match offsets.as_slice() {
            [start, end] => start
                .as_u64()
                .zip(end.as_u64())
                .is_some_and(|(start, end)| start <= end && end <= payload),
            _ => false,
        })
}

/// The tensors each shard must hold, as the index at `path` maps them;
/// `None` when the index names no shard, or names one that is not a file
/// inside the folder.
fn indexed_tensors(path: &Path) -> Option<ShardTensors> {
    let index = read_json_dict(path)?;
    let weight_map = index.get("weight_map")?.as_object()?;
    let mut shards = ShardTensors::new();
    for (tensor, shard) in weight_map {
        let shard = shard.as_str()?.trim();
        let leaves = Path::new(shard)
            .components()
            .any(|part| matches!(part, Component::ParentDir | Component::RootDir));
        if tensor.trim().is_empty() || shard.is_empty() || leaves {
            return None;
        }
        shards
            .entry(shard.to_owned())
            .or_default()
            .push(tensor.clone());
    }
    (!shards.is_empty()).then_some(shards)
}

/// The names of the `*.safetensors` entries in `dir`, macOS's `._` companions
/// left out; `None` when the folder cannot be read.
fn weight_names(dir: &Path) -> Option<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir).ok()? {
        let name = entry.ok()?.file_name().to_string_lossy().into_owned();
        if name.ends_with(".safetensors") && !name.starts_with("._") {
            names.push(name);
        }
    }
    Some(names)
}

fn has_index_entry(dir: &Path) -> bool {
    exists_here(&dir.join(INDEX_FILE))
}

/// `config.json` is a JSON object.
#[must_use]
pub fn has_valid_config(dir: &Path) -> bool {
    read_json_dict(&dir.join("config.json")).is_some()
}

/// `_optional_drafter_dir_has_valid_weights`: every shard the index names has
/// a valid header holding the tensors mapped to it or, without an index,
/// every `*.safetensors` in the folder has a valid header.
#[must_use]
pub fn has_valid_weights(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if has_index_entry(dir) {
        return indexed_tensors(&dir.join(INDEX_FILE)).is_some_and(|shards| {
            shards
                .iter()
                .all(|(shard, tensors)| has_valid_header(&dir.join(shard), tensors))
        });
    }
    weight_names(dir).is_some_and(|names| {
        !names.is_empty()
            && names
                .iter()
                .all(|name| has_valid_header(&dir.join(name), &[]))
    })
}

/// `_optional_drafter_dir_has_unfinished_transfer`: a pull's transfer marker
/// or an `.incomplete` download is in the folder, or it cannot be read.
fn has_unfinished_transfer(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir.join(TRANSFER_MARKER_FILE).exists() {
        return true;
    }
    let Ok(mut entries) = std::fs::read_dir(dir) else {
        return true;
    };
    entries.any(|entry| {
        entry.map_or(true, |entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.ends_with(".incomplete") && !name.starts_with("._")
        })
    })
}

/// `_optional_drafter_dir_is_valid`: a whole drafter, as a cache lookup
/// accepts one.
pub(super) fn is_valid(dir: &Path) -> bool {
    let marker = dir.join(SOURCE_MARKER_FILE);
    dir.is_dir()
        && !has_unfinished_transfer(dir)
        && has_valid_config(dir)
        && (!marker.exists() || read_json_dict(&marker).is_some())
        && has_valid_weights(dir)
}

/// What a pack's own drafter folder holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InPack {
    /// A whole drafter.
    Installed,
    /// A `config.json` and no weights.
    ConfigOnly,
    /// Part of a drafter, or a damaged one: it is neither used nor replaced
    /// by a cached copy.
    Damaged,
    /// Nothing of a drafter.
    Absent,
}

/// Which [`InPack`] `dir` is (the first half of `optional_drafter_status`).
pub(super) fn in_pack(dir: &Path) -> InPack {
    if !dir.is_dir() {
        return InPack::Absent;
    }
    let config = has_valid_config(dir);
    let marker = dir.join(SOURCE_MARKER_FILE);
    let interrupted =
        has_unfinished_transfer(dir) || (exists_here(&marker) && read_json_dict(&marker).is_none());
    let any_weights =
        has_index_entry(dir) || weight_names(dir).is_none_or(|names| !names.is_empty());
    if config && !interrupted && has_valid_weights(dir) {
        InPack::Installed
    } else if config && !interrupted && !any_weights {
        InPack::ConfigOnly
    } else if interrupted || any_weights || exists_here(&dir.join("config.json")) {
        InPack::Damaged
    } else {
        InPack::Absent
    }
}

/// `_optional_component_file_healthy_for_seed`, past the digests the caller
/// checks: whether the installed drafter's file `name` in `dir` is worth
/// keeping when the drafter is pulled again.
pub(crate) fn is_healthy_to_seed(dir: &Path, name: &str) -> bool {
    let path = dir.join(name);
    match name {
        "config.json" => read_json_dict(&path).is_some(),
        INDEX_FILE => read_json_dict(&path).is_some_and(|index| {
            index
                .get("weight_map")
                .and_then(Value::as_object)
                .is_some_and(|map| !map.is_empty())
        }),
        _ if name.to_lowercase().ends_with(".safetensors") => {
            let tensors = indexed_tensors(&dir.join(INDEX_FILE))
                .and_then(|mut shards| shards.remove(name))
                .unwrap_or_default();
            has_valid_header(&path, &tensors)
        }
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{
        INDEX_FILE, InPack, has_valid_header, has_valid_weights, in_pack, is_healthy_to_seed,
        is_valid,
    };
    use crate::local::{SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE};

    /// A folder removed when the test ends.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("mtplx-validity-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create the folder");
            Self(path)
        }

        fn with(self, name: &str, bytes: impl AsRef<[u8]>) -> Self {
            std::fs::write(self.0.join(name), bytes).expect("write the file");
            self
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const HEADER: &str =
        r#"{"__metadata__":{"format":"mlx"},"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;

    fn file(header: &str, payload: usize) -> Vec<u8> {
        let length = u64::try_from(header.len()).expect("a short header");
        let mut bytes = length.to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + payload, 0);
        bytes
    }

    fn names(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    #[test]
    fn a_header_must_parse_and_stay_inside_the_file() {
        let folder = Folder::new("header");
        let check = |bytes: Vec<u8>, required: &[&str]| {
            let path = folder.0.join("a.safetensors");
            std::fs::write(&path, bytes).expect("write the file");
            has_valid_header(&path, &names(required))
        };
        assert!(check(file(HEADER, 4), &["w"]));
        assert!(check(file("{}", 0), &[]));
        assert!(!check(file(HEADER, 4), &["absent"]));
        assert!(!check(file(HEADER, 4), &["__metadata__"]));
        assert!(!check(file(HEADER, 3), &[]), "the payload is cut short");
        assert!(!check(b"short".to_vec(), &[]));
        assert!(!check(b"weights without a header".to_vec(), &[]));
        assert!(!check(file("", 0), &[]), "an empty header");
        assert!(!check(file("[]", 0), &[]));
        for entry in [
            r#"{"w":4}"#,
            r#"{"w":{"shape":[4],"data_offsets":[0,4]}}"#,
            r#"{"w":{"dtype":"","shape":[4],"data_offsets":[0,4]}}"#,
            r#"{"w":{"dtype":"U8","shape":4,"data_offsets":[0,4]}}"#,
            r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0]}}"#,
            r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[-1,4]}}"#,
            r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[3,2]}}"#,
            r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[false,4]}}"#,
            r#"{"w":{"dtype":"U8","shape":[4],"data_offsets":[0,4.0]}}"#,
        ] {
            assert!(!check(file(entry, 4), &[]), "{entry}");
        }
        assert!(!has_valid_header(&folder.0.join("absent"), &[]));
        assert!(!has_valid_header(&folder.0, &[]));
    }

    #[test]
    fn an_index_names_shards_inside_the_folder_and_their_tensors() {
        let index = |map: &str| format!(r#"{{"weight_map": {map}}}"#);
        let folder = Folder::new("index").with("a.safetensors", file(HEADER, 4));
        let check = |map: &str| {
            std::fs::write(folder.0.join(INDEX_FILE), index(map)).expect("write the index");
            has_valid_weights(&folder.0)
        };
        assert!(check(r#"{"w": " a.safetensors "}"#), "names are trimmed");
        for map in [
            "{}",
            "[]",
            r#"{"w": 4}"#,
            r#"{"w": " "}"#,
            r#"{" ": "a.safetensors"}"#,
            r#"{"other": "a.safetensors"}"#,
            r#"{"w": "absent.safetensors"}"#,
            r#"{"w": "../a.safetensors"}"#,
            r#"{"w": "/a.safetensors"}"#,
        ] {
            assert!(!check(map), "{map}");
        }
    }

    #[test]
    fn without_an_index_every_weight_file_counts() {
        let folder = Folder::new("plain");
        assert!(!has_valid_weights(&folder.0));
        let folder = folder
            .with("a.safetensors", file(HEADER, 4))
            .with("._a.safetensors", "a macOS companion file");
        assert!(has_valid_weights(&folder.0));
        let folder = folder.with("b.safetensors", "text");
        assert!(!has_valid_weights(&folder.0));
        assert!(!has_valid_weights(Path::new("/nonexistent")));
    }

    #[test]
    fn a_folder_is_installed_config_only_damaged_or_absent() {
        assert_eq!(in_pack(Path::new("/nonexistent")), InPack::Absent);
        let folder = Folder::new("states").with("notes.md", "nothing of a drafter");
        assert_eq!(in_pack(&folder.0), InPack::Absent);
        let folder = folder.with("config.json", "{}");
        assert_eq!(in_pack(&folder.0), InPack::ConfigOnly);
        let folder = folder.with("model.safetensors", file(HEADER, 4));
        assert_eq!(in_pack(&folder.0), InPack::Installed);
        assert!(is_valid(&folder.0));
        for (name, text) in [
            (TRANSFER_MARKER_FILE, "{}"),
            (SOURCE_MARKER_FILE, "[]"),
            ("model.safetensors.incomplete", ""),
        ] {
            let path = folder.0.join(name);
            std::fs::write(&path, text).expect("write the leftover");
            assert_eq!(in_pack(&folder.0), InPack::Damaged, "{name}");
            assert!(!is_valid(&folder.0), "{name}");
            std::fs::remove_file(&path).expect("remove the leftover");
        }
        let folder = folder.with("config.json", "[]");
        assert_eq!(in_pack(&folder.0), InPack::Damaged);
        std::fs::remove_file(folder.0.join("model.safetensors")).expect("remove the weights");
        assert_eq!(in_pack(&folder.0), InPack::Damaged, "an unreadable config");
    }

    #[test]
    fn only_readable_files_are_kept_for_a_new_pull() {
        let folder = Folder::new("seed")
            .with("config.json", "{}")
            .with("a.safetensors", file(HEADER, 4))
            .with("b.safetensors", "text")
            .with("notes.md", "any text")
            .with(INDEX_FILE, r#"{"weight_map": {"w": "a.safetensors"}}"#);
        for (name, kept) in [
            ("config.json", true),
            (INDEX_FILE, true),
            ("a.safetensors", true),
            ("b.safetensors", false),
            ("notes.md", true),
        ] {
            assert_eq!(is_healthy_to_seed(&folder.0, name), kept, "{name}");
        }
        let folder = folder
            .with("config.json", "[]")
            .with(INDEX_FILE, r#"{"weight_map": {"x": "a.safetensors"}}"#);
        assert!(!is_healthy_to_seed(&folder.0, "config.json"));
        assert!(
            !is_healthy_to_seed(&folder.0, "a.safetensors"),
            "x is not in it"
        );
        let folder = folder.with(INDEX_FILE, r#"{"weight_map": {}}"#);
        assert!(!is_healthy_to_seed(&folder.0, INDEX_FILE));
    }
}
