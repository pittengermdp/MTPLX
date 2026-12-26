//! The cached-model library behind `mtplx list` and `mtplx models`, as
//! Python computes it: the model roots (`model_library_roots`), the rows
//! (`list_cached_models`, `CachedModel.to_dict`, with
//! `validate_mtplx_model_files` and the launch profile the row recommends),
//! the folder report (`mtplx/model_folders.py`), and the row identity,
//! settings arrangement and selector rules of `mtplx/commands/public.py`.
//!
//! A root is a folder of packs, each a directory `<Owner>--<Name>` (the repo
//! id is the name with `--` read as `/`), or a Hugging Face cache layout
//! `models--<Owner>--<Name>/snapshots/<revision>/` whose snapshot must be
//! complete. Without an explicit cache directory the machine's Hugging Face
//! hub cache is scanned too (`hf_hub_cache_dir`).
//!
//! Python's rows are dictionaries; here they are JSON objects
//! ([`CachedModel::to_dict`]), so the CLI prints them as Python does.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::os::unix::fs::MetadataExt as _;
use std::path::{Component, Path, PathBuf};

use serde_json::{Map, Value};
use sha2::{Digest as _, Sha256};

use crate::app_settings::{py_os_error, py_strip, python_float_repr};
use crate::catalog::{CatalogModel, catalog};
use crate::local::{SOURCE_MARKER_FILE, expand_user, model_root, safe_model_name};
use crate::resolve::LOCAL_PATH_PREFIXES;

const REQUIRED_MTPLX_MODEL_FILES: [&str; 4] = [
    "config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "mtplx_runtime.json",
];
const MTP_SIDECAR_FALLBACKS: [&str; 3] = [
    "mtp.safetensors",
    "mtp/weights.safetensors",
    "model-mtp.safetensors",
];
const TOKENIZER_FILENAMES: [&str; 7] = [
    "tokenizer.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
];
pub(crate) const INDEX_NAMES: [&str; 2] = [
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
];
pub(crate) const NGRAM_TABLE: &str = "ngram-table.safetensors";
const NGRAM_SHARD_PREFIX: &str = "ngram-table-shard-";
const NGRAM_LAYER_PREFIX: &str = "ngram-table-layer-";
pub(crate) const PAIR_FILE: &str = "mtplx_pair.json";
const PACK_MARKERS: [&str; 2] = ["config.json", PAIR_FILE];

const LAGUNA_REPO_ID: &str = "mlx-community/Laguna-S-2.1-oQ4e";
const LAGUNA_REVISION: &str = "8e3f5cad513746264940c1c4195de48d7ea345a5";
const LAGUNA_SHARD_SIZES: [(&str, u64); 13] = [
    ("model-00001-of-00013.safetensors", 5_082_945_345),
    ("model-00002-of-00013.safetensors", 5_133_833_178),
    ("model-00003-of-00013.safetensors", 5_133_833_188),
    ("model-00004-of-00013.safetensors", 5_133_833_222),
    ("model-00005-of-00013.safetensors", 5_133_833_218),
    ("model-00006-of-00013.safetensors", 5_133_833_226),
    ("model-00007-of-00013.safetensors", 5_133_833_236),
    ("model-00008-of-00013.safetensors", 5_133_833_208),
    ("model-00009-of-00013.safetensors", 5_133_833_224),
    ("model-00010-of-00013.safetensors", 5_133_833_218),
    ("model-00011-of-00013.safetensors", 5_133_833_210),
    ("model-00012-of-00013.safetensors", 5_133_833_230),
    ("model-00013-of-00013.safetensors", 2_566_916_620),
];
const LAGUNA_SIDECAR_SHA256: [(&str, &str); 7] = [
    (
        "config.json",
        "de530f3a85f0dbef0b22c6e7caff51d21b6b75d1f04024b07947d103e22a630c",
    ),
    (
        "generation_config.json",
        "2deeac08584c9177028e108a994e37dffd06acf61ca429dc064f76fee52e2bea",
    ),
    (
        "chat_template.jinja",
        "2d3c724b3c2e9eb71fe9ccc5423ff268a370a8bfa89e9238b6de14fe000825c8",
    ),
    (
        "model.safetensors.index.json",
        "45709bf61be0398b4b34ed68845c80f8d2bab75f1f16d19e63c95e15571f0cc2",
    ),
    (
        "tokenizer.json",
        "807c53a95141e77c14e45f68c51db3f84d2ea6b555a6ea832bc99c88dae6a279",
    ),
    (
        "tokenizer_config.json",
        "ce5c24f821c92f73f1bf6d4d6a474636f9fb5ca1fabbbed149a8f466ccd18b56",
    ),
    (
        "special_tokens_map.json",
        "70cd3459fde61761e9440751a590e89a108c09b1803cc7727f5ad1ed1ea6122b",
    ),
];

/// `PACK_IDENTITIES` (`mtplx/model_catalog.py`): what a catalog pack's own
/// `mtplx-pack.json` must say (source, recipe, precision variant) for a
/// folder under its name to count as that pack.
const PACK_IDENTITIES: [(&str, &str, &str, Option<&str>); 6] = [
    (
        "inkling2-mini-bare-speed",
        INKLING_SOURCE,
        "bare-speed",
        None,
    ),
    (
        "inkling2-mini-optimized-speed",
        INKLING_SOURCE,
        "speed",
        None,
    ),
    (
        "inkling2-mini-optimized-quality",
        INKLING_SOURCE,
        "quality",
        None,
    ),
    (
        "inkling2-mini-bare-speed-fp16",
        INKLING_SOURCE,
        "bare-speed",
        Some("fp16"),
    ),
    (
        "inkling2-mini-optimized-speed-fp16",
        INKLING_SOURCE,
        "speed",
        Some("fp16"),
    ),
    (
        "inkling2-mini-optimized-quality-fp16",
        INKLING_SOURCE,
        "quality",
        Some("fp16"),
    ),
];
const INKLING_SOURCE: &str = "thinkingmachines/Inkling-2-Mini";
/// `_QWEN35_4B_SPEED_V2_IDS`: packs told from local builds of the same name
/// by the 6-bit body their config or runtime contract declares.
const QWEN35_4B_SPEED_V2_IDS: [&str; 2] = [
    "qwen35-4b-optimized-speed-v2",
    "qwen35-4b-optimized-speed-v2-fp16",
];
const QWEN35_4B_SPEED_V2_BODY_BITS: i64 = 6;

// ---------------------------------------------------------------------------
// Small Python equivalents
// ---------------------------------------------------------------------------

/// Python's truth value of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python's `str()` of a JSON value (containers as their `repr`).
fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_value_repr(other),
    }
}

/// Python's `repr()` of a JSON value.
fn py_value_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(flag) => if *flag { "True" } else { "False" }.to_owned(),
        Value::Number(number) if number.is_f64() => {
            python_float_repr(number.as_f64().unwrap_or(f64::NAN))
        }
        Value::Number(number) => number.to_string(),
        Value::String(text) => py_str_repr(text),
        Value::Array(items) => format!(
            "[{}]",
            items
                .iter()
                .map(py_value_repr)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, item)| format!("{}: {}", py_str_repr(key), py_value_repr(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `repr()` of a string: single quotes unless the text holds a
/// single quote and no double quote; backslashes, the quote and control
/// characters escaped.
fn py_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() => {
                let code = u32::from(c);
                let _ = if code < 0x100 {
                    write!(out, "\\x{code:02x}")
                } else {
                    write!(out, "\\u{code:04x}")
                };
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `str(value or default)`.
fn str_or(value: Option<&Value>, default: &str) -> String {
    value
        .filter(|value| truthy(value))
        .map_or_else(|| default.to_owned(), py_str)
}

/// `int(value or 0)` for the JSON a config holds; text that is not a whole
/// number reads as 0 (Python raises).
fn py_int(value: Option<&Value>) -> i64 {
    match value {
        Some(Value::Bool(flag)) => i64::from(*flag),
        Some(Value::Number(number)) => number.as_i64().unwrap_or_else(|| {
            let truncated = number.as_f64().unwrap_or(0.0).trunc();
            format!("{truncated:.0}").parse().unwrap_or(0)
        }),
        Some(Value::String(text)) => py_strip(text).replace('_', "").parse().unwrap_or(0),
        _ => 0,
    }
}

/// A `usize` count as an `f64` (the counts here are far below 2^32).
fn count_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}

/// `Path(text).name`: the last component, `.` components and empty ones
/// skipped (`""` for `/` or `.`).
fn py_path_name(text: &str) -> &str {
    text.split('/')
        .rfind(|part| !part.is_empty() && *part != ".")
        .unwrap_or("")
}

/// `Path(text).parent.name`.
fn py_parent_name(text: &str) -> &str {
    let parts: Vec<&str> = text
        .split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .collect();
    if parts.len() >= 2 {
        parts[parts.len() - 2]
    } else {
        ""
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Python's `Path.resolve(strict=False)` (`os.path.realpath`): absolute
/// (against the working directory), each existing symlink followed, `.` and
/// `..` folded; components that do not exist are kept as written.
#[must_use]
pub fn resolve_lenient(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    let mut pending: VecDeque<OsString> = absolute.components().filter_map(walkable).collect();
    let mut resolved = PathBuf::from("/");
    let mut hops = 0;
    while let Some(part) = pending.pop_front() {
        if part == ".." {
            resolved.pop();
            continue;
        }
        let candidate = resolved.join(&part);
        let link = std::fs::symlink_metadata(&candidate)
            .ok()
            .filter(|metadata| metadata.file_type().is_symlink() && hops < 40)
            .and_then(|_| std::fs::read_link(&candidate).ok());
        match link {
            Some(target) => {
                hops += 1;
                if target.is_absolute() {
                    resolved = PathBuf::from("/");
                }
                for part in target.components().filter_map(walkable).rev() {
                    pending.push_front(part);
                }
            }
            None => resolved = candidate,
        }
    }
    resolved
}

fn walkable(component: Component<'_>) -> Option<OsString> {
    match component {
        Component::Normal(part) => Some(part.to_os_string()),
        Component::ParentDir => Some(OsString::from("..")),
        _ => None,
    }
}

/// The entries of `dir`, sorted by name (`sorted(dir.iterdir())`); none when
/// it cannot be read.
pub(crate) fn sorted_children(dir: &Path) -> Vec<PathBuf> {
    let mut children: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| entries.flatten().map(|entry| entry.path()).collect())
        .unwrap_or_default();
    children.sort_by_key(|path| path.file_name().map(std::ffi::OsStr::to_os_string));
    children
}

/// The entry names of `dir` in the order the file system lists them (as
/// `os.scandir` and `Path.glob` see them).
fn listed_names(dir: &Path) -> Option<Vec<String>> {
    std::fs::read_dir(dir).ok().map(|entries| {
        entries
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect()
    })
}

pub(crate) fn is_nonzero_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

fn read_json(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// `_read_json_dict`: the file's object, or `None`.
pub(crate) fn read_json_dict(path: &Path) -> Option<Map<String, Value>> {
    match read_json(path)? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Roots and the Hugging Face hub cache
// ---------------------------------------------------------------------------

/// `model_cache_dir`: `cache_dir` unless empty, else `MTPLX_MODEL_DIR`, else
/// `~/.mtplx/models`.
fn model_cache_dir(cache_dir: Option<&Path>) -> PathBuf {
    model_root(cache_dir.filter(|path| !path.as_os_str().is_empty()))
}

/// `model_library_roots`: the download root (`cache_dir`, else
/// `MTPLX_MODEL_DIR`, else `~/.mtplx/models`) first, then `search_dirs`,
/// then the `MTPLX_MODEL_DIRS` path list; each trimmed, `~`-expanded and
/// resolved, blank and repeated ones dropped.
#[must_use]
pub fn model_library_roots(cache_dir: Option<&Path>, search_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut candidates = vec![model_cache_dir(cache_dir)];
    candidates.extend(search_dirs.iter().cloned());
    if let Some(list) = std::env::var_os("MTPLX_MODEL_DIRS") {
        candidates.extend(
            std::env::split_paths(&list)
                .filter(|entry| !py_strip(&entry.to_string_lossy()).is_empty()),
        );
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for candidate in candidates {
        let text = path_text(&candidate);
        let text = py_strip(&text);
        if text.is_empty() {
            continue;
        }
        let root = resolve_lenient(&expand_user(Path::new(text)));
        if seen.insert(path_text(&root)) {
            roots.push(root);
        }
    }
    roots
}

/// `MTPLX_DISABLE_HF_HOME_REUSE` is 1, true, yes or on.
fn hf_home_reuse_disabled() -> bool {
    std::env::var("MTPLX_DISABLE_HF_HOME_REUSE").is_ok_and(|value| {
        matches!(
            py_strip(&value).to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// `hf_hub_cache_dir`: `HF_HUB_CACHE`, else `HUGGINGFACE_HUB_CACHE`, else
/// `HF_HOME/hub`, else `huggingface_hub`'s own default
/// (`XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`).
#[must_use]
pub fn hf_hub_cache_dir() -> PathBuf {
    let set = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|value| py_strip(&value).to_owned())
            .filter(|value| !value.is_empty())
    };
    for name in ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"] {
        if let Some(value) = set(name) {
            return expand_user(Path::new(&value));
        }
    }
    if let Some(home) = set("HF_HOME") {
        return expand_user(Path::new(&home)).join("hub");
    }
    if let Some(cache) = std::env::var_os("XDG_CACHE_HOME") {
        return expand_user(&PathBuf::from(cache).join("huggingface").join("hub"));
    }
    expand_user(Path::new("~/.cache/huggingface/hub"))
}

/// `hf_repo_id_from_cache_dir`: the snapshot's source marker's `repo_id`
/// when it holds a `/`, else `models--Org--Repo` read as `Org/Repo`.
fn hf_repo_id_from_cache_dir(repo_root: &Path, snapshot: Option<&Path>) -> Option<String> {
    if let Some(recorded) = snapshot
        .and_then(|snapshot| read_json_dict(&snapshot.join(SOURCE_MARKER_FILE)))
        .and_then(|marker| {
            marker
                .get("repo_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .filter(|recorded| recorded.contains('/'))
    {
        return Some(recorded);
    }
    let name = file_name(repo_root);
    let (org, repo) = name.strip_prefix("models--")?.split_once("--")?;
    (!org.is_empty() && !repo.is_empty()).then(|| format!("{org}/{repo}"))
}

/// A ref file's text names a snapshot folder: not empty, no separator, not
/// `.` or `..`.
fn usable_revision(rev: &str) -> bool {
    !rev.is_empty() && !rev.contains('/') && !rev.contains('\\') && rev != "." && rev != ".."
}

/// `_resolve_hf_dir_snapshot(require_complete=True)`: the first ready
/// snapshot of a `models--Org--Repo` folder, trying the revisions `refs/main`
/// and then the other refs name, then every snapshot folder newest first.
fn resolve_hf_dir_snapshot(repo_root: &Path, repo_id: Option<&str>) -> Option<PathBuf> {
    let snapshots = repo_root.join("snapshots");
    if !repo_root.is_dir() || !snapshots.is_dir() {
        return None;
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    let refs = repo_root.join("refs");
    let mut ref_files: Vec<PathBuf> = Vec::new();
    if refs.is_dir() {
        let main = refs.join("main");
        if main.is_file() {
            ref_files.push(main);
        }
        ref_files.extend(
            sorted_children(&refs)
                .into_iter()
                // `refs/._main` beside `refs/main`: macOS's companion files
                // on exFAT volumes are not refs.
                .filter(|path| {
                    path.is_file() && file_name(path) != "main" && !file_name(path).starts_with('.')
                }),
        );
    }
    for ref_file in ref_files {
        let Ok(text) = std::fs::read_to_string(&ref_file) else {
            continue;
        };
        let rev = py_strip(&text);
        if usable_revision(rev) {
            let snapshot = snapshots.join(rev);
            if !candidates.contains(&snapshot) {
                candidates.push(snapshot);
            }
        }
    }
    let mut dated: Vec<(f64, PathBuf)> = std::fs::read_dir(&snapshots)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_dir() && !file_name(path).starts_with('.'))
                .map(|path| (modified_seconds(&path), path))
                .collect()
        })
        .unwrap_or_default();
    // Newest first; equal times keep the listing order, as Python's stable sort does.
    dated.sort_by(|left, right| right.0.total_cmp(&left.0));
    for (_, snapshot) in dated {
        if !candidates.contains(&snapshot) {
            candidates.push(snapshot);
        }
    }
    candidates.into_iter().find(|snapshot| {
        snapshot.is_dir()
            && match repo_id {
                Some(repo_id) => cached_model_ready_for_repo(snapshot, repo_id),
                None => cached_model_is_complete(snapshot) && has_tokenizer_files(snapshot),
            }
    })
}

/// `st_mtime` as Python's float seconds.
fn modified_seconds(path: &Path) -> f64 {
    std::fs::metadata(path).map_or(0.0, |metadata| {
        let seconds = metadata.mtime();
        let nanos = metadata.mtime_nsec();
        format!("{seconds}.{nanos:09}").parse().unwrap_or(0.0)
    })
}

/// A `models--Org--Repo` folder's ready snapshot and the repo id it serves.
fn hf_cache_entry(child: &Path) -> Option<(String, PathBuf)> {
    let inferred = hf_repo_id_from_cache_dir(child, None);
    let snapshot = resolve_hf_dir_snapshot(child, inferred.as_deref())?;
    let repo_id = hf_repo_id_from_cache_dir(child, Some(&snapshot))?;
    cached_model_ready_for_repo(&snapshot, &repo_id).then_some((repo_id, snapshot))
}

/// `iter_hf_cache_models(require_complete=True)`: `(repo_id, snapshot)` of
/// every ready `models--*` repository in a hub cache, by folder name.
fn iter_hf_cache_models(hub: &Path) -> Vec<(String, PathBuf)> {
    if !hub.is_dir() {
        return Vec::new();
    }
    sorted_children(hub)
        .into_iter()
        .filter(|child| child.is_dir() && file_name(child).starts_with("models--"))
        .filter_map(|child| hf_cache_entry(&child))
        .collect()
}

// ---------------------------------------------------------------------------
// Pack completeness (`cached_model_is_complete` and the readiness gate)
// ---------------------------------------------------------------------------

/// `_configured_mtp_file`: `mlx_lm_extra_tensors.mtp_file` of the config,
/// then of the contract, then the contract's `mtp_file` or
/// `mtp_sidecar_file`.
pub(crate) fn configured_mtp_file(
    contract: Option<&Map<String, Value>>,
    config: Option<&Map<String, Value>>,
) -> Option<String> {
    for source in [config, contract].into_iter().flatten() {
        if let Some(Value::Object(extra)) = source.get("mlx_lm_extra_tensors")
            && let Some(file) = extra.get("mtp_file").filter(|file| truthy(file))
        {
            return Some(py_str(file));
        }
    }
    let contract = contract?;
    ["mtp_file", "mtp_sidecar_file"]
        .into_iter()
        .find_map(|key| {
            contract
                .get(key)
                .and_then(Value::as_str)
                .filter(|value| !py_strip(value).is_empty())
                .map(str::to_owned)
        })
}

/// `_mtp_sidecar_candidates`: the configured MTP file, then the fallbacks.
pub(crate) fn mtp_sidecar_candidates(
    path: &Path,
    contract: Option<&Map<String, Value>>,
) -> Vec<String> {
    let config_path = path.join("config.json");
    let config = if config_path.exists() {
        read_json_dict(&config_path)
    } else {
        None
    };
    let mut candidates: Vec<String> = Vec::new();
    for candidate in configured_mtp_file(contract, config.as_ref())
        .into_iter()
        .chain(MTP_SIDECAR_FALLBACKS.iter().map(|name| (*name).to_owned()))
    {
        if !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    }
    candidates
}

fn mtp_sidecar_exists(path: &Path, contract: Option<&Map<String, Value>>) -> bool {
    mtp_sidecar_candidates(path, contract)
        .iter()
        .any(|name| is_nonzero_file(&path.join(name)))
}

/// `declared_ngram_sidecar_paths`: the declared n-gram file (first of
/// `config.json`, `mtplx_runtime.json`) and whether either requires one.
pub(crate) fn declared_ngram_sidecar_paths(path: &Path) -> (Option<String>, bool) {
    let mut declared: Option<String> = None;
    let mut required = false;
    for filename in ["config.json", "mtplx_runtime.json"] {
        let Some(data) = read_json_dict(&path.join(filename)) else {
            continue;
        };
        if let Some(Value::Object(extra)) = data.get("mlx_lm_extra_tensors")
            && let Some(Value::String(raw)) = extra.get("ngram_file")
            && !py_strip(raw).is_empty()
            && declared.is_none()
        {
            declared = Some(py_strip(raw).to_owned());
        }
        let text_flag = matches!(
            data.get("text_config"),
            Some(Value::Object(text)) if text.get("ngram_sidecar") == Some(&Value::Bool(true))
        );
        if text_flag || data.get("ngram_sidecar") == Some(&Value::Bool(true)) {
            required = true;
        }
    }
    (declared, required)
}

/// `_SHARD_PAIR_RE` on trimmed text: `<index>-of-<total>`.
fn shard_pair(text: &str) -> Option<(u64, u64)> {
    let (index, total) = py_strip(text).split_once("-of-")?;
    let digits = |part: &str| {
        (!part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| part.parse::<u64>().ok())
            .flatten()
    };
    Some((digits(index)?, digits(total)?))
}

/// `_is_complete_shard_set`: every suffix is `i-of-N` with one `N`, and the
/// indices are exactly 1..=N (vacuously true when there are none).
fn complete_shard_set(suffixes: &[String]) -> bool {
    if suffixes.is_empty() {
        return true;
    }
    let mut parsed = Vec::new();
    for suffix in suffixes {
        match shard_pair(suffix) {
            Some((index, total)) if total > 0 && (1..=total).contains(&index) => {
                parsed.push((index, total));
            }
            _ => return false,
        }
    }
    let totals: BTreeSet<u64> = parsed.iter().map(|&(_, total)| total).collect();
    let [total] = totals.into_iter().collect::<Vec<_>>()[..] else {
        return false;
    };
    let indices: BTreeSet<u64> = parsed.iter().map(|&(index, _)| index).collect();
    indices == (1..=total).collect()
}

/// The shard names an incomplete set lacks (`prefix<i>-of-<N>.safetensors`
/// with Python's zero padding), or `whole` when the set names no single
/// total.
fn missing_shards(shards: &[String], prefix: &str, whole: &str) -> Vec<String> {
    let parsed: Vec<(u64, u64)> = shards
        .iter()
        .filter_map(|shard| shard_pair(shard))
        .collect();
    let totals: BTreeSet<u64> = parsed
        .iter()
        .map(|&(_, total)| total)
        .filter(|&total| total > 0)
        .collect();
    let [total] = totals.into_iter().collect::<Vec<_>>()[..] else {
        return vec![whole.to_owned()];
    };
    let present: BTreeSet<u64> = parsed.iter().map(|&(index, _)| index).collect();
    let width = shards
        .iter()
        .filter_map(|shard| {
            shard
                .split_once("-of-")
                .map(|(head, _)| head.chars().count())
        })
        .max()
        .unwrap_or(5);
    (1..=total)
        .filter(|index| !present.contains(index))
        .map(|index| format!("{prefix}{index:0width$}-of-{total:0width$}.safetensors"))
        .collect()
}

/// `_NGRAM_LAYER_SHARD_RE`: `<layer>-shard-<rest>`.
fn layer_shard(rest: &str) -> Option<(u64, String)> {
    let digits_end = rest.find(|c: char| !c.is_ascii_digit())?;
    let shard = rest[digits_end..].strip_prefix("-shard-")?;
    if digits_end == 0 || shard.is_empty() || shard.contains('\n') {
        return None;
    }
    Some((rest[..digits_end].parse().ok()?, shard.to_owned()))
}

/// `missing_ngram_sidecar_files`: the n-gram table files a pack declares but
/// lacks, sorted.
pub(crate) fn missing_ngram_sidecar_files(path: &Path) -> Vec<String> {
    let (declared, required) = declared_ngram_sidecar_paths(path);
    if declared.is_none() && !required {
        return Vec::new();
    }
    let primary = declared.unwrap_or_else(|| NGRAM_TABLE.to_owned());
    let Some(names) = listed_names(path) else {
        return vec![primary];
    };
    let mut split: Vec<String> = names
        .into_iter()
        .filter(|name| {
            (name.starts_with(NGRAM_SHARD_PREFIX) || name.starts_with(NGRAM_LAYER_PREFIX))
                && name.ends_with(".safetensors")
        })
        .collect();
    split.sort();
    if split.is_empty() {
        return if is_nonzero_file(&path.join(&primary)) {
            Vec::new()
        } else {
            vec![primary]
        };
    }
    let mut missing: Vec<String> = split
        .iter()
        .filter(|name| !is_nonzero_file(&path.join(name)))
        .cloned()
        .collect();
    let mut shared: Vec<String> = Vec::new();
    let mut layers: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for name in &split {
        let stem = &name[..name.len() - ".safetensors".len()];
        if let Some(shard) = stem.strip_prefix(NGRAM_SHARD_PREFIX) {
            shared.push(shard.to_owned());
        } else if let Some((layer, shard)) =
            stem.strip_prefix(NGRAM_LAYER_PREFIX).and_then(layer_shard)
        {
            layers.entry(layer).or_default().push(shard);
        }
    }
    if !complete_shard_set(&shared) {
        missing.extend(missing_shards(&shared, NGRAM_SHARD_PREFIX, &primary));
    }
    for (layer, shards) in layers {
        if !complete_shard_set(&shards) {
            missing.extend(missing_shards(
                &shards,
                &format!("{NGRAM_LAYER_PREFIX}{layer}-shard-"),
                &format!("{NGRAM_LAYER_PREFIX}{layer}.safetensors"),
            ));
        }
    }
    missing.sort();
    missing.dedup();
    missing
}

/// `_complete_indexed_weights`: the index names at least one shard and every
/// shard it names is a non-empty file.
fn complete_indexed_weights(path: &Path, index_name: &str) -> bool {
    let index = path.join(index_name);
    if !is_nonzero_file(&index) {
        return false;
    }
    let Some(Value::Object(data)) = read_json(&index) else {
        return false;
    };
    let Some(Value::Object(weight_map)) = data.get("weight_map") else {
        return false;
    };
    let names: BTreeSet<&str> = weight_map
        .values()
        .filter_map(Value::as_str)
        .filter(|name| !py_strip(name).is_empty())
        .collect();
    !names.is_empty() && names.iter().all(|name| is_nonzero_file(&path.join(name)))
}

/// `_SHARD_FILENAME_RE` (`-\d+-of-\d+`, any case) searched in `name`.
fn has_shard_marker(name: &str) -> bool {
    let bytes = name.as_bytes();
    let digits_from = |start: usize| {
        bytes[start..]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count()
    };
    (0..bytes.len()).any(|dash| {
        if bytes[dash] != b'-' {
            return false;
        }
        let first = digits_from(dash + 1);
        let after = dash + 1 + first;
        first > 0
            && bytes.len() >= after + 4
            && bytes[after..after + 4].eq_ignore_ascii_case(b"-of-")
            && digits_from(after + 4) > 0
    })
}

/// `_is_mtp_sidecar_filename`.
fn is_mtp_sidecar_filename(name: &str, config: Option<&Map<String, Value>>) -> bool {
    let lower = name.to_lowercase();
    if lower == "mtp.safetensors" || lower == "model-mtp.safetensors" {
        return true;
    }
    configured_mtp_file(None, config)
        .is_some_and(|configured| py_path_name(&configured).to_lowercase() == lower)
}

/// `_complete_unindexed_weights`: the first non-empty, non-sidecar
/// `*.safetensors` (then `*.bin`, `*.gguf`) in listing order decides: whole
/// weights unless its name is a shard's.
fn complete_unindexed_weights(path: &Path) -> bool {
    let config = read_json_dict(&path.join("config.json"));
    let names = listed_names(path).unwrap_or_default();
    for suffix in [".safetensors", ".bin", ".gguf"] {
        for name in names.iter().filter(|name| name.ends_with(suffix)) {
            if is_mtp_sidecar_filename(name, config.as_ref()) || !is_nonzero_file(&path.join(name))
            {
                continue;
            }
            return !has_shard_marker(name);
        }
    }
    false
}

/// `_indexed_weight_files`: the files the weight index needs (itself
/// included), or `None` without an index.
pub(crate) fn indexed_weight_files(path: &Path) -> Option<HashSet<String>> {
    let index_name = INDEX_NAMES
        .into_iter()
        .find(|name| path.join(name).is_file())?;
    let Some(data) = read_json(&path.join(index_name)) else {
        return Some(HashSet::new());
    };
    let mut names: HashSet<String> = match data.get("weight_map") {
        Some(Value::Object(weight_map)) => weight_map
            .values()
            .filter_map(Value::as_str)
            .filter(|name| !py_strip(name).is_empty())
            .map(str::to_owned)
            .collect(),
        _ => HashSet::new(),
    };
    names.insert(index_name.to_owned());
    Some(names)
}

/// Every path under `dir` (files and folders, hidden ones too), never
/// following a symlinked folder.
fn walk(dir: &Path, visit: &mut impl FnMut(&Path, &std::fs::FileType)) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        visit(&path, &file_type);
        if file_type.is_dir() {
            walk(&path, visit);
        }
    }
}

/// `_has_incomplete_transfers`: a `*.incomplete` partial (outside `.cache`)
/// whose final file has not landed and that the weights need.
fn has_incomplete_transfers(path: &Path) -> bool {
    let needed = indexed_weight_files(path);
    let mut markers: Vec<PathBuf> = Vec::new();
    walk(path, &mut |entry, _| {
        if file_name(entry).ends_with(".incomplete") {
            markers.push(entry.to_path_buf());
        }
    });
    markers.into_iter().any(|marker| {
        let Ok(relative) = marker.strip_prefix(path) else {
            return false;
        };
        if relative
            .components()
            .any(|part| part.as_os_str() == ".cache")
        {
            return false;
        }
        let name = file_name(&marker);
        let final_name = &name[..name.len() - ".incomplete".len()];
        if final_name.is_empty() {
            return false;
        }
        let final_path = marker.with_file_name(final_name);
        if is_nonzero_file(&final_path) {
            return false;
        }
        match &needed {
            None => !complete_unindexed_weights(path),
            Some(needed) => final_path
                .strip_prefix(path)
                .is_ok_and(|relative| needed.contains(&path_text(relative))),
        }
    })
}

/// `_index_contains_embedded_mtp`: the weight index maps an MTP tensor.
pub(crate) fn index_contains_embedded_mtp(path: &Path) -> bool {
    let index = path.join("model.safetensors.index.json");
    let data = if index.is_file() {
        read_json_dict(&index)
    } else {
        None
    };
    let Some(Value::Object(weight_map)) = data.as_ref().and_then(|data| data.get("weight_map"))
    else {
        return false;
    };
    weight_map.keys().any(|key| {
        key.starts_with("mtp.")
            || key.starts_with("language_model.mtp.")
            || key.starts_with("model.mtp_layers.")
    })
}

/// `_pack_declares_mtp_sidecar`.
pub(crate) fn pack_declares_mtp_sidecar(path: &Path) -> bool {
    let config = read_json_dict(&path.join("config.json"));
    let contract = read_json_dict(&path.join("mtplx_runtime.json"));
    if configured_mtp_file(contract.as_ref(), config.as_ref()).is_some() {
        return true;
    }
    if let Some(config) = &config
        && config.get("model_type").and_then(Value::as_str) == Some("inkling2_loop")
        && let Some(Value::Object(mtp)) = config.get("mtp_config")
        && py_int(mtp.get("num_hidden_layers")) > 0
    {
        return true;
    }
    contract.is_some_and(|contract| {
        let arch = str_or(contract.get("arch_id"), "");
        matches!(
            py_strip(&arch).to_lowercase().as_str(),
            "qwen3-next-mtp" | "qwen4-next" | "inkling2-loop"
        )
    })
}

/// `resolve_gemma4_pair_paths`: an assistant-pair bundle's target and
/// assistant folders, when the marker parses and both hold `config.json`.
pub(crate) fn gemma4_pair_paths(root: &Path) -> Option<(PathBuf, PathBuf)> {
    let root = expand_user(root);
    let marker = root.join(PAIR_FILE);
    if !marker.is_file() {
        return None;
    }
    let metadata = read_json_dict(&marker)?;
    let layout = match metadata.get("layout") {
        Some(Value::Object(layout)) => layout.clone(),
        _ => Map::new(),
    };
    let target = root.join(str_or(layout.get("target"), "target"));
    let assistant = root.join(str_or(layout.get("assistant"), "assistant"));
    (target.join("config.json").is_file() && assistant.join("config.json").is_file())
        .then_some((target, assistant))
}

/// `cached_model_is_complete`: a folder ready to run.
pub(crate) fn cached_model_is_complete(path: &Path) -> bool {
    if !path.is_dir() || has_incomplete_transfers(path) {
        return false;
    }
    if path.join(PAIR_FILE).is_file() {
        return gemma4_pair_paths(path).is_some_and(|(target, assistant)| {
            cached_model_is_complete(&target) && cached_model_is_complete(&assistant)
        });
    }
    if !is_nonzero_file(&path.join("config.json")) {
        return false;
    }
    let trunk_ok = if INDEX_NAMES.iter().any(|name| path.join(name).is_file()) {
        INDEX_NAMES
            .iter()
            .any(|name| complete_indexed_weights(path, name))
    } else {
        complete_unindexed_weights(path)
    };
    if !trunk_ok || !missing_ngram_sidecar_files(path).is_empty() {
        return false;
    }
    if pack_declares_mtp_sidecar(path) && !index_contains_embedded_mtp(path) {
        let contract = read_json_dict(&path.join("mtplx_runtime.json"));
        return mtp_sidecar_exists(path, contract.as_ref());
    }
    true
}

/// `_has_tokenizer_files`.
fn has_tokenizer_files(path: &Path) -> bool {
    if path.join(PAIR_FILE).is_file() {
        return gemma4_pair_paths(path).is_some_and(|(target, assistant)| {
            has_tokenizer_files(&target) && has_tokenizer_files(&assistant)
        });
    }
    TOKENIZER_FILENAMES
        .iter()
        .any(|name| is_nonzero_file(&path.join(name)))
}

/// `catalog_model_for_repo`: the catalog pack published as `repo_id`
/// (case-insensitive).
fn catalog_model_for_repo(repo_id: &str) -> Option<&'static CatalogModel> {
    let wanted = py_strip(repo_id).to_lowercase();
    catalog()
        .models
        .iter()
        .find(|model| model.hf_model_id.to_lowercase() == wanted)
}

fn repo_requires_qwen_mtplx_payload(repo_id: &str) -> bool {
    let lower = repo_id.to_lowercase();
    lower.starts_with("youssofal/qwen3.") && lower.contains("mtplx")
}

fn repo_requires_mtplx_mtp_sidecar(repo_id: &str) -> bool {
    repo_requires_qwen_mtplx_payload(repo_id)
        || catalog_model_for_repo(repo_id)
            .is_some_and(|model| !model.ar_only && model.id != "gemma4-optimized-speed")
}

fn is_laguna(repo_id: &str) -> bool {
    repo_id.to_lowercase() == LAGUNA_REPO_ID.to_lowercase()
}

/// `_is_commit_sha` on trimmed text: forty hex digits.
fn is_commit_sha(value: &str) -> bool {
    let value = py_strip(value);
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// `_marker_commit_sha_consistent`: the marker's `resolved_sha`, its
/// `revision` (when a SHA) and a `snapshots/<sha>` folder name agree.
fn marker_commit_sha_consistent(path: &Path, payload: Option<&Map<String, Value>>) -> bool {
    let recorded = |key: &str| {
        payload
            .and_then(|payload| payload.get(key))
            .and_then(Value::as_str)
            .map(py_strip)
            .filter(|value| !value.is_empty())
            .map(str::to_lowercase)
    };
    let recorded_sha = recorded("resolved_sha");
    let recorded_rev = recorded("revision").filter(|rev| is_commit_sha(rev));
    let name = file_name(path);
    let dir_sha = (path.parent().map(file_name).as_deref() == Some("snapshots")
        && is_commit_sha(&name))
    .then(|| name.to_lowercase());
    let differ = |left: &Option<String>, right: &Option<String>| matches!((left, right), (Some(a), Some(b)) if a != b);
    !(differ(&recorded_sha, &dir_sha)
        || differ(&recorded_rev, &recorded_sha)
        || differ(&recorded_rev, &dir_sha))
}

/// `_source_marker_matches(revision=None)`, and for Laguna its pinned
/// revision.
fn source_marker_matches(path: &Path, repo_id: &str) -> bool {
    let payload = read_json_dict(&path.join(SOURCE_MARKER_FILE));
    if is_laguna(repo_id) {
        let Some(payload) = payload else {
            return false;
        };
        if payload.get("repo_id").and_then(Value::as_str) != Some(repo_id)
            || payload.get("revision").and_then(Value::as_str) != Some(LAGUNA_REVISION)
        {
            return false;
        }
        return match payload.get("resolved_sha") {
            None | Some(Value::Null) => true,
            Some(Value::String(sha)) => py_strip(sha).to_lowercase() == LAGUNA_REVISION,
            Some(_) => false,
        };
    }
    if let Some(recorded) = payload
        .as_ref()
        .and_then(|payload| payload.get("repo_id"))
        .and_then(Value::as_str)
        && !py_strip(recorded).is_empty()
        && recorded.to_lowercase() != repo_id.to_lowercase()
    {
        return false;
    }
    marker_commit_sha_consistent(path, payload.as_ref())
}

/// `laguna_s_2_1_artifact_integrity_errors` is empty: every shard has its
/// pinned size and every small file its pinned SHA-256.
fn laguna_files_intact(path: &Path) -> bool {
    let shards_ok = LAGUNA_SHARD_SIZES.iter().all(|&(name, size)| {
        std::fs::metadata(path.join(name))
            .is_ok_and(|metadata| metadata.is_file() && metadata.len() == size)
    });
    shards_ok
        && LAGUNA_SIDECAR_SHA256.iter().all(|&(name, digest)| {
            std::fs::read(path.join(name)).is_ok_and(|bytes| {
                Sha256::digest(&bytes)
                    .iter()
                    .fold(String::new(), |mut hex, byte| {
                        let _ = write!(hex, "{byte:02x}");
                        hex
                    })
                    == digest
            })
        })
}

/// `_cached_model_ready_for_repo(path, repo_id)`: complete, with tokenizer
/// and MTP sidecar when a hub snapshot needs them, a consistent source
/// marker, Laguna's pinned files, a valid MTPLX payload for the Qwen 3.x
/// MTPLX repos, and the pack identity the catalog pins.
pub(crate) fn cached_model_ready_for_repo(path: &Path, repo_id: &str) -> bool {
    if !cached_model_is_complete(path) {
        return false;
    }
    if path.parent().map(file_name).as_deref() == Some("snapshots") {
        if !has_tokenizer_files(path) {
            return false;
        }
        if repo_requires_mtplx_mtp_sidecar(repo_id) && !index_contains_embedded_mtp(path) {
            let contract = read_json_dict(&path.join("mtplx_runtime.json"));
            if !mtp_sidecar_exists(path, contract.as_ref()) {
                return false;
            }
        }
    }
    if !source_marker_matches(path, repo_id) || (is_laguna(repo_id) && !laguna_files_intact(path)) {
        return false;
    }
    if repo_requires_qwen_mtplx_payload(repo_id)
        && !validate_mtplx_model_files(path)
            .get("ok")
            .is_some_and(truthy)
    {
        return false;
    }
    repo_folder_identity_ok(path, repo_id)
}

/// `repo_folder_identity_problem(folder, repo_id) is None`:
/// [`pack_identity_ok`] for the catalog pack published as `repo_id`.
pub(crate) fn repo_folder_identity_ok(folder: &Path, repo_id: &str) -> bool {
    catalog_model_for_repo(repo_id).is_none_or(|model| pack_identity_ok(folder, model))
}

/// `_qwen35_4b_speed_v2_identity_problem(folder) is None`: every body width
/// the folder's config and runtime contract declare is the published one,
/// and they declare one. A folder with neither file says nothing yet.
fn qwen35_4b_speed_v2_identity_ok(folder: &Path) -> bool {
    let config_path = folder.join("config.json");
    let runtime_path = folder.join("mtplx_runtime.json");
    if !config_path.is_file() && !runtime_path.is_file() {
        return true;
    }
    let read = |path: &Path| read_json_dict(path).map_or(Value::Null, Value::Object);
    let (config, runtime) = (read(&config_path), read(&runtime_path));
    let widths = [
        (&runtime, "/forge_provenance/forge_recipe/body_bits"),
        (&config, "/mtplx_policy/recipe/body_bits"),
        (&config, "/quantization/bits"),
        (&config, "/quantization_config/bits"),
        (&config, "/text_config/quantization/bits"),
        (&config, "/text_config/quantization_config/bits"),
    ];
    let mut declared = widths
        .iter()
        .filter_map(|(document, field)| document.pointer(field).and_then(Value::as_i64))
        .peekable();
    declared.peek().is_some() && declared.all(|bits| bits == QWEN35_4B_SPEED_V2_BODY_BITS)
}

/// `pack_identity_problem(folder, model) is None`: the catalog pins no
/// identity for `model`, or the folder's own metadata states it.
pub(crate) fn pack_identity_ok(folder: &Path, model: &CatalogModel) -> bool {
    if QWEN35_4B_SPEED_V2_IDS.contains(&model.id.as_str()) {
        return qwen35_4b_speed_v2_identity_ok(folder);
    }
    let Some(&(_, source, recipe, precision)) =
        PACK_IDENTITIES.iter().find(|entry| entry.0 == model.id)
    else {
        return true;
    };
    let Some(Value::Object(stamp)) = read_json(&folder.join("mtplx-pack.json")) else {
        return false;
    };
    let found_precision = str_or(stamp.get("precision_variant"), "");
    str_or(stamp.get("source"), "") == source
        && str_or(stamp.get("recipe"), "") == recipe
        && (!found_precision.is_empty()).then_some(found_precision.as_str()) == precision
}

fn pins_identity(model: &CatalogModel) -> bool {
    QWEN35_4B_SPEED_V2_IDS.contains(&model.id.as_str())
        || PACK_IDENTITIES.iter().any(|entry| entry.0 == model.id)
}

// ---------------------------------------------------------------------------
// Validation and the recommended profile
// ---------------------------------------------------------------------------

/// `validate_mtplx_model_files`: whether `path` holds every file an MTPLX
/// pack needs (config, tokenizer, weight index, runtime contract, MTP
/// sidecar, a declared n-gram table), as the object Python returns.
#[must_use]
pub fn validate_mtplx_model_files(path: &Path) -> Value {
    let mut missing: Vec<String> = Vec::new();
    for name in REQUIRED_MTPLX_MODEL_FILES {
        let present = if name == "tokenizer.json" {
            is_nonzero_file(&path.join("tokenizer.json"))
                || is_nonzero_file(&path.join("tokenizer-compat").join("tokenizer.json"))
        } else {
            is_nonzero_file(&path.join(name))
        };
        if !present {
            missing.push(name.to_owned());
        }
    }
    let contract_path = path.join("mtplx_runtime.json");
    let (contract, contract_error) = if contract_path.exists() {
        match std::fs::read_to_string(&contract_path) {
            Err(error) => (None, Some(py_os_error(&error, &contract_path))),
            Ok(text) => match serde_json::from_str::<Value>(&text) {
                Ok(Value::Object(map)) => (Some(map), None),
                Ok(_) => (None, None),
                Err(error) => (None, Some(error.to_string())),
            },
        }
    } else {
        (None, None)
    };
    let candidates = mtp_sidecar_candidates(path, contract.as_ref());
    if !mtp_sidecar_exists(path, contract.as_ref()) {
        missing.push("mtp sidecar".to_owned());
    }
    for name in missing_ngram_sidecar_files(path) {
        if !missing.contains(&name) {
            missing.push(name);
        }
    }
    let mut required: Vec<String> = REQUIRED_MTPLX_MODEL_FILES
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    required.push(candidates[0].clone());
    let (declared, ngram_required) = declared_ngram_sidecar_paths(path);
    if declared.is_some() || ngram_required {
        let primary = declared.unwrap_or_else(|| NGRAM_TABLE.to_owned());
        if !required.contains(&primary) {
            required.push(primary);
        }
    }
    let mut report = Map::new();
    report.insert(
        "ok".into(),
        Value::Bool(missing.is_empty() && contract_error.is_none()),
    );
    report.insert("required_files".into(), Value::from(required));
    report.insert("mtp_sidecar_candidates".into(), Value::from(candidates));
    report.insert("missing_files".into(), Value::from(missing));
    report.insert(
        "contract_present".into(),
        Value::Bool(contract_path.exists()),
    );
    report.insert(
        "contract_arch_id".into(),
        contract
            .as_ref()
            .and_then(|contract| contract.get("arch_id").cloned())
            .unwrap_or(Value::Null),
    );
    report.insert(
        "contract_error".into(),
        contract_error.map_or(Value::Null, Value::from),
    );
    Value::Object(report)
}

/// `_TURBO_DEFAULT_PUBLIC_MODEL_IDS` (`mtplx/commands/public.py`): the
/// served ids whose measured default launch profile is turbo.
const TURBO_DEFAULT_PUBLIC_MODEL_IDS: [&str; 29] = [
    "mtplx-flash-next-bare-speed",
    "mtplx-flash-next-optimized-quality",
    "mtplx-flash-next-optimized-speed",
    "mtplx-qwen35-9b-optimized-speed",
    "mtplx-qwen35-9b-optimized-speed-fp16",
    "mtplx-qwen36-27b-optimized",
    "mtplx-qwen36-27b-optimized-quality",
    "mtplx-qwen36-27b-optimized-quality-fp16",
    "mtplx-qwen36-27b-optimized-speed",
    "mtplx-qwen36-27b-optimized-speed-fp16",
    "mtplx-qwen36-27b-optimized-speed-v2",
    "mtplx-qwen38-27b-bare-speed",
    "mtplx-qwen38-27b-bare-speed-fp16",
    "mtplx-qwen38-27b-optimized-quality",
    "mtplx-qwen38-27b-optimized-quality-fp16",
    "mtplx-qwen38-27b-optimized-speed",
    "mtplx-qwen38-27b-optimized-speed-fp16",
    "mtplx-qwen4-35b-a3b-bare-speed",
    "mtplx-qwen4-35b-a3b-bare-speed-fp16",
    "mtplx-qwen4-35b-a3b-optimized-quality",
    "mtplx-qwen4-35b-a3b-optimized-quality-fp16",
    "mtplx-qwen4-35b-a3b-optimized-speed",
    "mtplx-qwen4-35b-a3b-optimized-speed-fp16",
    "qwen4-35b-a3b-mtplx-bare-speed",
    "qwen4-35b-a3b-mtplx-bare-speed-fp16",
    "qwen4-35b-a3b-mtplx-optimized-quality",
    "qwen4-35b-a3b-mtplx-optimized-quality-fp16",
    "qwen4-35b-a3b-mtplx-optimized-speed",
    "qwen4-35b-a3b-mtplx-optimized-speed-fp16",
];
const DEFAULT_PUBLIC_MODEL_ID: &str = "mtplx-qwen38-27b-optimized-speed";
const LEGACY_OPTIMIZED_PUBLIC_MODEL_ID: &str = "mtplx-qwen36-27b-optimized";
const BONSAI_LEGACY_PUBLIC_MODEL_ID: &str = "mtplx-bonsai-38-27b-optimized-speed";
const BONSAI_OPTIMIZED_SPEED_PUBLIC_MODEL_ID: &str = "mtplx-bonsai-2-27b-optimized-speed";
/// `_public_model_id_from_name`'s first rules: a public id, its repo and
/// aliases; any of them (lower-cased) among the ref's components names it.
/// A folder that is another build of the pack it is named after is not it.
const NAMED_PUBLIC_IDS: [(&str, &str, &[&str]); 5] = [
    (
        "mtplx-flash-next-optimized-quality",
        "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
        &["flash-next-optimized-quality"],
    ),
    (
        BONSAI_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed",
        &[
            "bonsai-2-27b-optimized-speed",
            BONSAI_LEGACY_PUBLIC_MODEL_ID,
            "Bonsai-3.8-27B-MTPLX-Optimized-Speed",
        ],
    ),
    (
        "mtplx-mimo-v26-qwen-9b-optimized-speed",
        "Youssofal/MiMo-V2.6-Qwen-9B-MTPLX-Optimized-Speed",
        &["mimo-v26-qwen-9b-optimized-speed"],
    ),
    (
        "mtplx-qwen35-4b-optimized-speed-v2-fp16",
        "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2-FP16",
        &[
            "qwen35-4b-optimized-speed-v2-fp16",
            "mtplx-qwen35-4b-speed-v2-fp16",
        ],
    ),
    (
        "mtplx-qwen35-4b-optimized-speed-v2",
        "Youssofal/Qwen3.5-4B-MTPLX-Optimized-Speed-V2",
        &["qwen35-4b-optimized-speed-v2", "mtplx-qwen35-4b-speed-v2"],
    ),
];
/// `_INKLING_CATALOG_IDS`: each pack serves its first alias.
const INKLING_CATALOG_IDS: [&str; 6] = [
    "inkling2-mini-bare-speed",
    "inkling2-mini-optimized-speed",
    "inkling2-mini-optimized-quality",
    "inkling2-mini-bare-speed-fp16",
    "inkling2-mini-optimized-speed-fp16",
    "inkling2-mini-optimized-quality-fp16",
];
/// Then `component in components` rules, in Python's order, up to the 9B
/// wildcard family.
const COMPONENT_RULES_BEFORE_WILDCARD: [(&str, &str); 12] = [
    ("mtplx-flash-next-bare-speed", "mtplx-flash-next-bare-speed"),
    (
        "mtplx-flash-next-optimized-speed",
        "mtplx-flash-next-optimized-speed",
    ),
    (
        "youssofal/qwen3.8-flash-next-mtplx-bare-speed",
        "mtplx-flash-next-bare-speed",
    ),
    (
        "youssofal/qwen3.8-flash-next-mtplx-optimized-speed",
        "mtplx-flash-next-optimized-speed",
    ),
    (
        "qwen3.8-flash-next-mtplx-bare-speed",
        "mtplx-flash-next-bare-speed",
    ),
    (
        "qwen3.8-flash-next-mtplx-optimized-speed",
        "mtplx-flash-next-optimized-speed",
    ),
    (
        "mtplx-qwen35-9b-optimized-speed-fp16",
        "mtplx-qwen35-9b-optimized-speed-fp16",
    ),
    (
        "mtplx-qwen35-9b-optimized-speed",
        "mtplx-qwen35-9b-optimized-speed",
    ),
    (
        "youssofal/qwen3.5-9b-mtplx-optimized-speed-fp16",
        "mtplx-qwen35-9b-optimized-speed-fp16",
    ),
    (
        "youssofal/qwen3.5-9b-mtplx-optimized-speed",
        "mtplx-qwen35-9b-optimized-speed",
    ),
    (
        "qwen3.5-9b-mtplx-optimized-speed-fp16",
        "mtplx-qwen35-9b-optimized-speed-fp16",
    ),
    (
        "qwen3.5-9b-mtplx-optimized-speed",
        "mtplx-qwen35-9b-optimized-speed",
    ),
];
/// The 9B wildcard: any component containing it.
const SPEED_6BIT_FAMILY: (&str, &str) = (
    "qwen3.5-9b-mtplx-speed-6bit",
    "mtplx-qwen35-9b-optimized-speed",
);
const COMPONENT_RULES_AFTER_WILDCARD: [(&str, &str); 45] = [
    (
        "mtplx-qwen36-35b-a3b-optimized-balance-fp16",
        "mtplx-qwen36-35b-a3b-optimized-balance-fp16",
    ),
    (
        "mtplx-qwen36-35b-a3b-optimized-balance",
        "mtplx-qwen36-35b-a3b-optimized-balance",
    ),
    (
        "youssofal/qwen3.6-35b-a3b-mtplx-optimized-balance-fp16",
        "mtplx-qwen36-35b-a3b-optimized-balance-fp16",
    ),
    (
        "youssofal/qwen3.6-35b-a3b-mtplx-optimized-balance",
        "mtplx-qwen36-35b-a3b-optimized-balance",
    ),
    (
        "qwen3.6-35b-a3b-mtplx-optimized-balance-fp16",
        "mtplx-qwen36-35b-a3b-optimized-balance-fp16",
    ),
    (
        "qwen3.6-35b-a3b-mtplx-optimized-balance",
        "mtplx-qwen36-35b-a3b-optimized-balance",
    ),
    (
        "mtplx-qwen36-35b-a3b-optimized-speed-fp16",
        "mtplx-qwen36-35b-a3b-optimized-speed-fp16",
    ),
    (
        "mtplx-qwen36-35b-a3b-optimized-speed",
        "mtplx-qwen36-35b-a3b-optimized-speed",
    ),
    (
        "youssofal/qwen3.6-35b-a3b-mtplx-optimized-speed-fp16",
        "mtplx-qwen36-35b-a3b-optimized-speed-fp16",
    ),
    (
        "youssofal/qwen3.6-35b-a3b-mtplx-optimized-speed",
        "mtplx-qwen36-35b-a3b-optimized-speed",
    ),
    (
        "qwen3.6-35b-a3b-mtplx-optimized-speed-fp16",
        "mtplx-qwen36-35b-a3b-optimized-speed-fp16",
    ),
    (
        "qwen3.6-35b-a3b-mtplx-optimized-speed",
        "mtplx-qwen36-35b-a3b-optimized-speed",
    ),
    (
        "qwen3.6-35b-a3b-mtplx-official4-cyankiwimtp-cleanrecipe",
        "mtplx-qwen36-35b-a3b-optimized-speed",
    ),
    (
        "mtplx-qwen38-27b-bare-speed-fp16",
        "mtplx-qwen38-27b-bare-speed-fp16",
    ),
    (
        "youssofal/qwen3.8-27b-mtplx-bare-speed-fp16",
        "mtplx-qwen38-27b-bare-speed-fp16",
    ),
    (
        "qwen3.8-27b-mtplx-bare-speed-fp16",
        "mtplx-qwen38-27b-bare-speed-fp16",
    ),
    (
        "mtplx-qwen38-27b-optimized-quality-fp16",
        "mtplx-qwen38-27b-optimized-quality-fp16",
    ),
    (
        "youssofal/qwen3.8-27b-mtplx-optimized-quality-fp16",
        "mtplx-qwen38-27b-optimized-quality-fp16",
    ),
    (
        "qwen3.8-27b-mtplx-optimized-quality-fp16",
        "mtplx-qwen38-27b-optimized-quality-fp16",
    ),
    (
        "mtplx-qwen38-27b-optimized-speed-fp16",
        "mtplx-qwen38-27b-optimized-speed-fp16",
    ),
    (
        "youssofal/qwen3.8-27b-mtplx-optimized-speed-fp16",
        "mtplx-qwen38-27b-optimized-speed-fp16",
    ),
    (
        "qwen3.8-27b-mtplx-optimized-speed-fp16",
        "mtplx-qwen38-27b-optimized-speed-fp16",
    ),
    ("mtplx-qwen38-27b-bare-speed", "mtplx-qwen38-27b-bare-speed"),
    (
        "youssofal/qwen3.8-27b-mtplx-bare-speed",
        "mtplx-qwen38-27b-bare-speed",
    ),
    (
        "qwen3.8-27b-mtplx-bare-speed",
        "mtplx-qwen38-27b-bare-speed",
    ),
    (
        "mtplx-qwen38-27b-optimized-quality",
        "mtplx-qwen38-27b-optimized-quality",
    ),
    (
        "youssofal/qwen3.8-27b-mtplx-optimized-quality",
        "mtplx-qwen38-27b-optimized-quality",
    ),
    (
        "qwen3.8-27b-mtplx-optimized-quality",
        "mtplx-qwen38-27b-optimized-quality",
    ),
    (
        "mtplx-qwen38-27b-optimized-speed",
        "mtplx-qwen38-27b-optimized-speed",
    ),
    (
        "youssofal/qwen3.8-27b-mtplx-optimized-speed",
        "mtplx-qwen38-27b-optimized-speed",
    ),
    (
        "qwen3.8-27b-mtplx-optimized-speed",
        "mtplx-qwen38-27b-optimized-speed",
    ),
    (
        "qwen3.6-27b-mtplx-optimized-quality-fp16",
        "mtplx-qwen36-27b-optimized-quality-fp16",
    ),
    (
        "qwen3.6-27b-mtplx-optimized-quality",
        "mtplx-qwen36-27b-optimized-quality",
    ),
    (
        "mtplx-qwen36-27b-optimized-speed-v2",
        "mtplx-qwen36-27b-optimized-speed-v2",
    ),
    (
        "youssofal/qwen3.6-27b-mtplx-optimized-speed-v2",
        "mtplx-qwen36-27b-optimized-speed-v2",
    ),
    (
        "qwen3.6-27b-mtplx-optimized-speed-v2",
        "mtplx-qwen36-27b-optimized-speed-v2",
    ),
    (
        "qwen3.6-27b-mtplx-optimized-speed-fp16",
        "mtplx-qwen36-27b-optimized-speed-fp16",
    ),
    (
        "mtplx-qwen36-27b-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
    (
        "youssofal/qwen3.6-27b-mtplx-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
    (
        "qwen3.6-27b-mtplx-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
    // Not reached by a name the rules above take; kept so the table reads as
    // Python's list ends.
    (
        "mtplx-qwen36-27b-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
    (
        "youssofal/qwen3.6-27b-mtplx-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
    (
        "qwen3.6-27b-mtplx-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
    (
        "mtplx-qwen36-27b-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
    (
        "qwen3.6-27b-mtplx-optimized-speed",
        "mtplx-qwen36-27b-optimized-speed",
    ),
];
const LEGACY_OPTIMIZED_NAMES: [&str; 2] = [
    "qwen3.6-27b-mtplx-optimized",
    "youssofal--qwen3.6-27b-mtplx-optimized",
];

/// `_ref_name_components`: the ref lower-cased whole, each path part, each
/// adjacent pair `a/b`, and for parts holding `--` the last segment and the
/// last two as `org/name`.
fn ref_name_components(text: &str) -> HashSet<String> {
    let lowered = py_strip(text).replace('\\', "/").to_lowercase();
    let parts: Vec<&str> = lowered.split('/').filter(|part| !part.is_empty()).collect();
    let mut components: HashSet<String> = parts.iter().map(|part| (*part).to_owned()).collect();
    components.insert(lowered.clone());
    for pair in parts.windows(2) {
        components.insert(format!("{}/{}", pair[0], pair[1]));
    }
    for part in &parts {
        if !part.contains("--") {
            continue;
        }
        let segments: Vec<&str> = part
            .split("--")
            .filter(|segment| !segment.is_empty())
            .collect();
        if let Some(last) = segments.last() {
            components.insert((*last).to_owned());
            if segments.len() >= 2 {
                components.insert(format!("{}/{last}", segments[segments.len() - 2]));
            }
        }
    }
    components
}

/// `_public_model_id_from_name`: the first-party public id whose exact name
/// is one of the ref's components, first rule first.
fn public_model_id_from_name(value: &str) -> Option<String> {
    let text = py_strip(value);
    if text.is_empty() {
        return None;
    }
    let lowered = text.replace('\\', "/").to_lowercase();
    let components = ref_name_components(text);
    let folder = expand_user(Path::new(text));
    for (public_id, repo_id, aliases) in NAMED_PUBLIC_IDS {
        let mut names = vec![
            public_id.to_owned(),
            repo_id.to_lowercase(),
            py_path_name(repo_id).to_lowercase(),
        ];
        names.extend(aliases.iter().map(|alias| alias.to_lowercase()));
        if names.iter().any(|name| components.contains(name))
            && (!folder.is_dir() || repo_folder_identity_ok(&folder, repo_id))
        {
            return Some(public_id.to_owned());
        }
    }
    for model_id in INKLING_CATALOG_IDS {
        let Some(pack) = catalog().models.iter().find(|model| model.id == model_id) else {
            continue;
        };
        let Some(public_id) = pack.aliases.first() else {
            continue;
        };
        let mut names = vec![
            public_id.clone(),
            pack.id.clone(),
            pack.hf_model_id.to_lowercase(),
            py_path_name(&pack.hf_model_id).to_lowercase(),
        ];
        names.extend(
            pack.aliases
                .iter()
                .filter(|alias| !alias.contains(' '))
                .map(|alias| alias.to_lowercase()),
        );
        if names.iter().any(|name| components.contains(name)) {
            if folder.is_dir() && !pack_identity_ok(&folder, pack) {
                continue;
            }
            return Some(public_id.clone());
        }
    }
    let rule = |rules: &[(&str, &str)]| {
        rules
            .iter()
            .find(|(component, _)| components.contains(*component))
            .map(|(_, public_id)| (*public_id).to_owned())
    };
    if let Some(public_id) = rule(&COMPONENT_RULES_BEFORE_WILDCARD) {
        return Some(public_id);
    }
    if components
        .iter()
        .any(|part| part.contains(SPEED_6BIT_FAMILY.0))
    {
        return Some(SPEED_6BIT_FAMILY.1.to_owned());
    }
    if let Some(public_id) = rule(&COMPONENT_RULES_AFTER_WILDCARD) {
        return Some(public_id);
    }
    let basename = py_path_name(text).to_lowercase();
    (LEGACY_OPTIMIZED_NAMES.contains(&basename.as_str())
        || lowered.ends_with("/qwen3.6-27b-mtplx-optimized"))
    .then(|| LEGACY_OPTIMIZED_PUBLIC_MODEL_ID.to_owned())
}

/// `_sanitize_public_model_id`: lower case, `_` and every run outside
/// `[a-z0-9.-]` as one `-`, runs of `-` folded, `-` and `.` trimmed.
fn sanitize_public_model_id(value: &str) -> String {
    let lowered = py_strip(value).to_lowercase().replace('_', "-");
    let mut dashed = String::with_capacity(lowered.len());
    for c in lowered.chars() {
        let kept = c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '-';
        let c = if kept { c } else { '-' };
        if c == '-' && dashed.ends_with('-') && !kept {
            continue;
        }
        dashed.push(c);
    }
    let mut folded = String::with_capacity(dashed.len());
    for c in dashed.chars() {
        if c == '-' && folded.ends_with('-') {
            continue;
        }
        folded.push(c);
    }
    let trimmed = folded.trim_matches(|c| c == '-' || c == '.');
    if trimmed.is_empty() {
        DEFAULT_PUBLIC_MODEL_ID.to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// `_public_model_id_from_metadata`: an explicit id in
/// `mtplx_runtime.json`, else the name rules on the path, then on the path
/// with its symlinks resolved.
fn public_model_id_from_metadata(path: &Path) -> Option<String> {
    let runtime = read_json_dict(&path.join("mtplx_runtime.json")).unwrap_or_default();
    for key in ["public_model_id", "served_model_id", "model_id"] {
        if let Some(value) = runtime.get(key).and_then(Value::as_str)
            && !py_strip(value).is_empty()
        {
            if py_strip(value).to_lowercase() == BONSAI_LEGACY_PUBLIC_MODEL_ID {
                return Some(BONSAI_OPTIMIZED_SPEED_PUBLIC_MODEL_ID.to_owned());
            }
            return Some(sanitize_public_model_id(value));
        }
    }
    if let Some(public_id) = public_model_id_from_name(&path_text(path)) {
        return Some(public_id);
    }
    let resolved = resolve_lenient(path);
    if resolved == path {
        None
    } else {
        public_model_id_from_name(&path_text(&resolved))
    }
}

/// `public_model_id_for_ref`: the id the server would report for the pack at
/// `model`.
fn public_model_id_for_ref(model: &str) -> String {
    let text = py_strip(model);
    if text.is_empty() {
        return DEFAULT_PUBLIC_MODEL_ID.to_owned();
    }
    let path = expand_user(Path::new(text));
    if path.is_dir()
        && let Some(public_id) = public_model_id_from_metadata(&path)
    {
        return public_id;
    }
    if let Some(public_id) = public_model_id_from_name(text) {
        return public_id;
    }
    let basename = match py_path_name(text) {
        "" => text.rsplit('/').next().unwrap_or(text),
        name => name,
    };
    sanitize_public_model_id(basename)
}

/// `_artifact_recommended_profile`: a pack's own measured launch profile.
fn artifact_recommended_profile(model: &str) -> Option<String> {
    let path = expand_user(Path::new(model));
    let runtime_path = path.join("mtplx_runtime.json");
    if !path.is_dir() || !runtime_path.is_file() {
        return None;
    }
    let runtime = read_json_dict(&runtime_path)?;
    let profile = py_strip(&str_or(runtime.get("recommended_profile"), "")).to_lowercase();
    ["stable", "sustained", "turbo"]
        .contains(&profile.as_str())
        .then_some(profile)
}

/// `resolved_default_profile_name_for_ref`: `turbo` for the packs measured
/// faster on it (by served id, or by the pack's own `recommended_profile`),
/// else `sustained`.
fn recommended_profile(path: &Path) -> &'static str {
    let model = path_text(path);
    if TURBO_DEFAULT_PUBLIC_MODEL_IDS.contains(&public_model_id_for_ref(&model).as_str())
        || artifact_recommended_profile(&model).as_deref() == Some("turbo")
    {
        "turbo"
    } else {
        "sustained"
    }
}

// ---------------------------------------------------------------------------
// Rows
// ---------------------------------------------------------------------------

/// One cached pack (`CachedModel`).
#[derive(Debug, Clone, PartialEq)]
pub struct CachedModel {
    /// `Owner/Name`: the folder name with `--` read as `/`, or the hub
    /// repository.
    pub repo_id: String,
    /// The pack folder (a hub snapshot for hub layouts).
    pub path: PathBuf,
    /// Bytes under the folder, symlinks counted at their targets' size.
    pub size_bytes: u64,
    /// `mtplx_runtime.json` exists.
    pub has_runtime_contract: bool,
    /// `config.json` exists.
    pub has_config: bool,
    /// [`validate_mtplx_model_files`].
    pub validation: Value,
    /// The root it was found under.
    pub root: Option<PathBuf>,
    /// That root's place in the search order (the hub cache comes last).
    pub root_index: usize,
    /// Found under the download root.
    pub is_primary: bool,
}

impl CachedModel {
    /// `to_dict`: the row Python prints, with `size_gb`, `recommended_profile`
    /// (`null` unless the pack validates) and `delete_command`.
    #[must_use]
    pub fn to_dict(&self) -> Map<String, Value> {
        let ok = self.validation.get("ok").is_some_and(truthy);
        let root = self
            .root
            .clone()
            .or_else(|| self.path.parent().map(Path::to_path_buf))
            .unwrap_or_default();
        let mut row = Map::new();
        row.insert("repo_id".into(), Value::from(self.repo_id.clone()));
        row.insert("path".into(), Value::from(path_text(&self.path)));
        row.insert("size_bytes".into(), Value::from(self.size_bytes));
        row.insert("size_gb".into(), Value::from(size_gb(self.size_bytes)));
        row.insert(
            "has_runtime_contract".into(),
            Value::Bool(self.has_runtime_contract),
        );
        row.insert("has_config".into(), Value::Bool(self.has_config));
        row.insert("validation".into(), self.validation.clone());
        row.insert("root".into(), Value::from(path_text(&root)));
        row.insert("root_index".into(), Value::from(self.root_index));
        row.insert("is_primary".into(), Value::Bool(self.is_primary));
        row.insert(
            "recommended_profile".into(),
            if ok {
                Value::from(recommended_profile(&self.path))
            } else {
                Value::Null
            },
        );
        row.insert(
            "delete_command".into(),
            Value::from(format!("mtplx remove {}", self.repo_id)),
        );
        row
    }
}

/// `round(size_bytes / 1e9, 3)`.
fn size_gb(size_bytes: u64) -> f64 {
    let bytes: f64 = size_bytes.to_string().parse().unwrap_or(f64::MAX);
    format!("{:.3}", bytes / 1_000_000_000.0)
        .parse()
        .unwrap_or(0.0)
}

/// `directory_size_bytes`: every file and symlink under `path` (a symlink at
/// its target's size; a broken one not at all), folders not themselves.
#[must_use]
pub fn directory_size_bytes(path: &Path) -> u64 {
    let mut total = 0u64;
    if !path.exists() {
        return total;
    }
    walk(path, &mut |entry, file_type| {
        if (file_type.is_file() || file_type.is_symlink())
            && let Ok(metadata) = std::fs::metadata(entry)
        {
            total = total.saturating_add(metadata.len());
        }
    });
    total
}

fn cached_model(
    repo_id: String,
    path: PathBuf,
    root: PathBuf,
    root_index: usize,
    is_primary: bool,
) -> CachedModel {
    CachedModel {
        repo_id,
        size_bytes: directory_size_bytes(&path),
        has_runtime_contract: path.join("mtplx_runtime.json").exists(),
        has_config: path.join("config.json").exists(),
        validation: validate_mtplx_model_files(&path),
        root: Some(root),
        root_index,
        is_primary,
        path,
    }
}

/// `list_cached_models`: every pack folder (not hidden) of every root, by
/// name, hub layouts as their ready snapshot, then, when no `cache_dir` is
/// given and hub reuse is not disabled, the ready repositories of the
/// Hugging Face hub cache. A folder reached twice is listed once.
#[must_use]
pub fn list_cached_models(cache_dir: Option<&Path>, search_dirs: &[PathBuf]) -> Vec<CachedModel> {
    let mut rows = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let roots = model_library_roots(cache_dir, search_dirs);
    for (root_index, root) in roots.iter().enumerate() {
        if !root.is_dir() {
            continue;
        }
        for child in sorted_children(root) {
            let name = file_name(&child);
            if !child.is_dir() || name.starts_with('.') {
                continue;
            }
            let (repo_id, target) = if name.starts_with("models--") {
                match hf_cache_entry(&child) {
                    Some(entry) => entry,
                    None => continue,
                }
            } else {
                (name.replace("--", "/"), child)
            };
            if seen.insert(path_text(&resolve_lenient(&target))) {
                rows.push(cached_model(
                    repo_id,
                    target,
                    root.clone(),
                    root_index,
                    root_index == 0,
                ));
            }
        }
    }
    if cache_dir.is_none() && !hf_home_reuse_disabled() {
        let hub = hf_hub_cache_dir();
        for (repo_id, snapshot) in iter_hf_cache_models(&hub) {
            if seen.insert(path_text(&resolve_lenient(&snapshot))) {
                rows.push(cached_model(
                    repo_id,
                    snapshot,
                    hub.clone(),
                    roots.len(),
                    false,
                ));
            }
        }
    }
    rows
}

// ---------------------------------------------------------------------------
// Removing a cached pack (`mtplx/hf_loader.py`)
// ---------------------------------------------------------------------------

/// `_names_existing_cache_entry`: `name` is exactly one existing direct child
/// of `root` (a symlink, even a dangling one, counts), and not a hidden name.
fn names_existing_cache_entry(name: &str, root: &Path) -> bool {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.starts_with('.')
    {
        return false;
    }
    std::fs::symlink_metadata(root.join(name)).is_ok()
}

/// `_hf_repo_id_from_ref` (`repo_id_from_model_ref`): the repository a ref
/// names, `None` for a local path. [`crate::resolve::repo_id_from_ref`]
/// carries Python's whole local-path rule (`mtplx/artifacts.py:1059-1066`): a
/// ref that exists relative to the working directory, one starting `/`, `./`,
/// `../` or `~`, or one whose first segment is a [`LOCAL_PATH_PREFIXES`]
/// entry — so a delete never reads a working folder as a repository. Python
/// opens with `str.strip()`, which also drops the `\x1c`-`\x1f` separators
/// Rust's `trim` keeps, hence the strip here rather than at the call sites.
pub(crate) fn repo_id_from_model_ref(text: &str) -> Option<String> {
    crate::resolve::repo_id_from_ref(py_strip(text))
}

/// `is_another_build`: whether `path` holds another build of the pack
/// `model_ref` asks for (`repo_id`). A folder can carry a published pack's
/// name and hold something else; removing the pack must never take it. Only
/// its own folder name does.
#[must_use]
pub fn is_another_build(model_ref: &str, repo_id: &str, path: &Path) -> bool {
    path.file_name()
        .is_none_or(|name| name.to_string_lossy() != py_strip(model_ref))
        && path.is_dir()
        && !path.is_symlink()
        && !repo_folder_identity_ok(path, repo_id)
}

/// `resolve_cached_model_target`: the repository and the folder `model_ref`
/// names in the download root, without touching anything. The folder need not
/// exist (the default `<root>/<Owner--Name>` then), and may hold another
/// build when it does: check [`is_another_build`] before acting.
///
/// `explicit_root` means the caller named `cache_dir` on purpose (and no
/// search folders): that folder alone is searched, so copies in other roots
/// cannot make the ref ambiguous. Otherwise a ref that names an entry of
/// several roots, or one of a read-only search root, is refused.
///
/// # Errors
///
/// Python's `ValueError` text: the ref is not a cached model name (it holds a
/// path separator or `.` / `..` segments), it names a folder outside the
/// root, several copies, or a copy in a search-only root.
pub fn resolve_cached_model_target(
    model_ref: &str,
    cache_dir: Option<&Path>,
    search_dirs: &[PathBuf],
    explicit_root: bool,
) -> Result<(String, PathBuf), String> {
    let raw_ref = py_strip(model_ref);
    let mut roots = model_library_roots(cache_dir, search_dirs);
    if explicit_root {
        roots.truncate(1);
    }
    let invalid = || {
        format!(
            "refusing to remove model ref {}: invalid cached model reference",
            py_str_repr(model_ref)
        )
    };
    // A ref that spells an existing entry's folder name means that entry,
    // whatever the public-id alias table would make of it.
    let literal_entry = roots
        .iter()
        .any(|root| names_existing_cache_entry(raw_ref, root));
    let named = if literal_entry {
        None
    } else {
        repo_id_from_model_ref(raw_ref)
    };
    let repo_id = match named {
        Some(repo_id) => repo_id,
        None if raw_ref.is_empty() || raw_ref.contains('/') || raw_ref.contains('\\') => {
            return Err(invalid());
        }
        None => raw_ref.replace("--", "/"),
    };
    if repo_id
        .split('/')
        .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(invalid());
    }
    let matches = matching_entries(model_ref, raw_ref, &repo_id, literal_entry, &roots)?;
    let Some(primary) = roots.first() else {
        return Err("no model folder is configured".to_owned());
    };
    if matches.len() > 1 {
        let paths: Vec<String> = matches.iter().map(|(_, path)| path_text(path)).collect();
        return Err(format!(
            "multiple installed copies match {repo_id}: {}; select one root explicitly with --cache-dir",
            paths.join(", ")
        ));
    }
    match matches.into_iter().next() {
        None => Ok((repo_id.clone(), primary.join(safe_model_name(&repo_id)))),
        Some((root_index, path)) if root_index != 0 => Err(format!(
            "model is installed in discovery-only root {}; select that root explicitly with --cache-dir to remove it",
            path.parent().map(path_text).unwrap_or_default()
        )),
        Some((_, path)) => Ok((repo_id, path)),
    }
}

/// The existing entries (and their root's index) `repo_id` can name in
/// `roots`: the folder `Owner--Name`, and the part after `/` as a bare name.
fn matching_entries(
    model_ref: &str,
    raw_ref: &str,
    repo_id: &str,
    literal_entry: bool,
    roots: &[PathBuf],
) -> Result<Vec<(usize, PathBuf)>, String> {
    let mut matches: Vec<(usize, PathBuf)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (root_index, root) in roots.iter().enumerate() {
        let mut names = vec![if literal_entry {
            raw_ref.to_owned()
        } else {
            safe_model_name(repo_id)
        }];
        if !literal_entry && let Some((_, rest)) = repo_id.split_once('/') {
            names.push(rest.to_owned());
        }
        for name in names {
            let path = root.join(&name);
            let parent_is_root = path
                .parent()
                .is_some_and(|parent| resolve_lenient(parent) == resolve_lenient(root));
            if path == *root || !parent_is_root {
                return Err(format!(
                    "refusing to remove {}: model ref {} does not name a model directory inside {}",
                    path_text(&path),
                    py_str_repr(model_ref),
                    path_text(root)
                ));
            }
            let key = path_text(&path);
            let exists = path.exists()
                || std::fs::symlink_metadata(&path)
                    .is_ok_and(|metadata| metadata.file_type().is_symlink());
            if seen.contains(&key) || !exists {
                continue;
            }
            if is_another_build(raw_ref, repo_id, &path) {
                continue;
            }
            seen.insert(key);
            matches.push((root_index, path));
        }
    }
    Ok(matches)
}

/// `remove_cached_model`: removes the folder [`resolve_cached_model_target`]
/// names, and reports `repo_id`, `path`, `removed` and `size_bytes_removed`.
///
/// A symlink is unlinked and never followed; a folder is removed with
/// everything in it, links inside it unlinked likewise; a file is refused.
/// A folder that [`is_another_build`] is not the pack: nothing is removed.
///
/// # Errors
///
/// Python's `ValueError` or `OSError` text: the target cannot be resolved, is
/// not a folder, or could not be removed.
pub fn remove_cached_model(
    model_ref: &str,
    cache_dir: Option<&Path>,
    search_dirs: &[PathBuf],
    explicit_root: bool,
) -> Result<Map<String, Value>, String> {
    let (repo_id, path) =
        resolve_cached_model_target(model_ref, cache_dir, search_dirs, explicit_root)?;
    let kind = std::fs::symlink_metadata(&path)
        .ok()
        .filter(|_| !is_another_build(model_ref, &repo_id, &path))
        .map(|metadata| metadata.file_type());
    let (removed, size) = match kind {
        None => (false, 0),
        Some(kind) if kind.is_symlink() => {
            std::fs::remove_file(&path).map_err(|error| py_os_error(&error, &path))?;
            (true, 0)
        }
        Some(kind) if kind.is_dir() => {
            let size = directory_size_bytes(&path);
            std::fs::remove_dir_all(&path).map_err(|error| py_os_error(&error, &path))?;
            (true, size)
        }
        Some(_) => {
            return Err(format!(
                "cached model entry is not a directory: {}",
                path_text(&path)
            ));
        }
    };
    let mut result = Map::new();
    result.insert("repo_id".into(), Value::from(repo_id));
    result.insert("path".into(), Value::from(path_text(&path)));
    result.insert("removed".into(), Value::Bool(removed));
    result.insert("size_bytes_removed".into(), Value::from(size));
    Ok(result)
}

// ---------------------------------------------------------------------------
// Folders (`mtplx/model_folders.py`)
// ---------------------------------------------------------------------------

/// `volume_of`: the `/Volumes/<name>` a path lives on.
fn volume_of(path: &Path) -> Option<String> {
    let expanded = expand_user(path);
    let mut components = expanded.components();
    match (components.next(), components.next(), components.next()) {
        (
            Some(Component::RootDir),
            Some(Component::Normal(volumes)),
            Some(Component::Normal(name)),
        ) if volumes == "Volumes" => Some(format!("/Volumes/{}", name.to_string_lossy())),
        _ => None,
    }
}

/// `os.path.ismount`.
fn is_mount(path: &Path) -> bool {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if metadata.file_type().is_symlink() {
        return false;
    }
    // `<path>/..` as written: the kernel resolves it, as `os.lstat` does.
    let Ok(parent) = std::fs::symlink_metadata(path.join("..")) else {
        return false;
    };
    metadata.dev() != parent.dev() || metadata.ino() == parent.ino()
}

/// `folder_status`: whether a folder can be read now, and if not why.
fn folder_status(path: &Path) -> Map<String, Value> {
    let raw = expand_user(path);
    let dangling = std::fs::symlink_metadata(&raw)
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
        && !raw.exists();
    let target = if dangling {
        resolve_lenient(&raw)
    } else {
        raw.clone()
    };
    let volume = volume_of(&target);
    let mut row = Map::new();
    row.insert("path".into(), Value::from(path_text(&raw)));
    row.insert("available".into(), Value::Bool(false));
    row.insert("reason".into(), Value::Null);
    row.insert(
        "volume".into(),
        volume.clone().map_or(Value::Null, Value::from),
    );
    if raw.is_dir() {
        row.insert("available".into(), Value::Bool(true));
        return row;
    }
    let reason = if volume.is_some_and(|volume| !is_mount(Path::new(&volume))) {
        "not_connected"
    } else if raw.exists() {
        "not_a_folder"
    } else {
        "missing"
    };
    row.insert("reason".into(), Value::from(reason));
    row
}

fn has_pack_marker(directory: &Path) -> bool {
    PACK_MARKERS
        .iter()
        .any(|marker| directory.join(marker).is_file())
}

/// `count_packs`: the folders under `root` that hold `config.json` or
/// `mtplx_pair.json`, hub layouts by their ready snapshot.
fn count_packs(root: &Path) -> usize {
    let Ok(entries) = std::fs::read_dir(expand_user(root)) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|child| {
            let name = file_name(child);
            if !child.is_dir() || name.starts_with('.') {
                return false;
            }
            if name.starts_with("models--") {
                let inferred = hf_repo_id_from_cache_dir(child, None);
                resolve_hf_dir_snapshot(child, inferred.as_deref())
                    .is_some_and(|snapshot| has_pack_marker(&snapshot))
            } else {
                has_pack_marker(child)
            }
        })
        .count()
}

/// `folders_report`: every root in search order with `path`, `available`,
/// `reason` (`missing`, `not_a_folder`, `not_connected`), `volume`, `role`
/// (`downloads` for the first, else `search`) and `packs` (null when not
/// available).
#[must_use]
pub fn folders_report(cache_dir: Option<&Path>, search_dirs: &[PathBuf]) -> Vec<Value> {
    model_library_roots(cache_dir, search_dirs)
        .iter()
        .enumerate()
        .map(|(index, root)| {
            let mut row = folder_status(root);
            let available = row.get("available") == Some(&Value::Bool(true));
            row.insert(
                "role".into(),
                Value::from(if index == 0 { "downloads" } else { "search" }),
            );
            row.insert(
                "packs".into(),
                if available {
                    Value::from(count_packs(root))
                } else {
                    Value::Null
                },
            );
            Value::Object(row)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Catalog matching (`catalog_model_matching`)
// ---------------------------------------------------------------------------

/// `_normalized` / `_normalize_model_key`: trimmed, lower case, `\` and `--`
/// as `/`.
fn normalize_model_key(value: &str) -> String {
    py_strip(value)
        .to_lowercase()
        .replace('\\', "/")
        .replace("--", "/")
}

/// `_canonical_hf_url_repo`: `Owner/Repo` of an `http(s)://huggingface.co/`
/// URL.
fn canonical_hf_url_repo(text: &str) -> Option<String> {
    let (scheme, rest) = text.split_once("://")?;
    if !matches!(scheme.to_lowercase().as_str(), "http" | "https") {
        return None;
    }
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let netloc = rest[..end].to_lowercase();
    if netloc != "huggingface.co" && netloc != "www.huggingface.co" {
        return None;
    }
    let path_end = rest[end..]
        .find(['?', '#'])
        .map_or(rest.len(), |offset| end + offset);
    let parts: Vec<&str> = rest[end..path_end]
        .split('/')
        .filter(|part| !part.is_empty())
        .collect();
    if parts.len() < 2 {
        return None;
    }
    let repo = parts[1].strip_suffix(".git").unwrap_or(parts[1]);
    (!parts[0].is_empty() && !repo.is_empty()).then(|| format!("{}/{repo}", parts[0]))
}

/// `_is_qualified_repo_ref`: an `owner/repo` that is not a local path.
fn is_qualified_repo_ref(text: &str, folder: &Path) -> bool {
    if folder.exists()
        || ["/", "./", "../", "~"]
            .iter()
            .any(|prefix| text.starts_with(prefix))
        || text.contains('\\')
    {
        return false;
    }
    let mut chars = text.chars();
    if let (Some(first), Some(':')) = (chars.next(), chars.next())
        && first.is_alphabetic()
    {
        return false;
    }
    let parts: Vec<&str> = text.split('/').filter(|part| !part.is_empty()).collect();
    let [owner, repo] = parts[..] else {
        return false;
    };
    ![".", ".."].contains(&owner)
        && ![".", ".."].contains(&repo)
        && !LOCAL_PATH_PREFIXES.contains(&owner)
}

/// `_hf_cache_repo_id`: `owner/repo` from a `models--owner--repo` path part.
fn hf_cache_repo_id(text: &str) -> Option<String> {
    let path = expand_user(Path::new(text));
    path.components().find_map(|part| {
        let part = part.as_os_str().to_string_lossy();
        let (owner, repo) = part.strip_prefix("models--")?.split_once("--")?;
        (!owner.is_empty() && !repo.is_empty()).then(|| format!("{owner}/{repo}"))
    })
}

/// `catalog_model_matching`: the catalog pack a reference names (id, display
/// name, repo, alias, Hub URL, hub cache path or a folder named after it). A
/// folder under a pinned pack's name must carry that pack's identity.
#[must_use]
pub fn catalog_model_matching(reference: &str) -> Option<&'static CatalogModel> {
    let mut text = py_strip(reference).to_owned();
    if text.is_empty() {
        return None;
    }
    let folder = expand_user(Path::new(&text));
    let qualified = if let Some(repo) = canonical_hf_url_repo(&text) {
        text = repo;
        true
    } else {
        if text.contains("://") {
            return None;
        }
        is_qualified_repo_ref(&text, &folder)
    };
    let refused = |model: &CatalogModel| {
        pins_identity(model) && folder.is_dir() && !pack_identity_ok(&folder, model)
    };
    if !qualified && let Some(cache_repo) = hf_cache_repo_id(&text) {
        let wanted = normalize_model_key(&cache_repo);
        return catalog()
            .models
            .iter()
            .filter(|model| wanted == normalize_model_key(&model.hf_model_id))
            .find(|model| !refused(model));
    }
    let normalized = normalize_model_key(&text);
    let basename = normalize_model_key(py_path_name(&text));
    catalog().models.iter().find(|model| {
        let mut candidates: HashSet<String> = [&model.id, &model.display_name, &model.hf_model_id]
            .into_iter()
            .chain(&model.aliases)
            .map(|name| normalize_model_key(name))
            .collect();
        let matched = if qualified {
            candidates.contains(&normalized)
        } else {
            let in_candidates = candidates.contains(&normalized);
            candidates.insert(normalize_model_key(
                model.hf_model_id.rsplit('/').next().unwrap_or(""),
            ));
            in_candidates || candidates.contains(&basename)
        };
        matched && !refused(model)
    })
}

// ---------------------------------------------------------------------------
// Row identity, arrangement and selectors
// ---------------------------------------------------------------------------

/// What a row (or a catalog pack, or a stored token) answers to: its
/// canonical id and name, and the keys a selector or a `settings.json` token
/// matches (`_model_row_identity`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelIdentity {
    /// The catalog id, else the repo id.
    pub id: String,
    /// The catalog display name, else the repo id.
    pub name: String,
    /// The row's repo id.
    pub repo_id: String,
    /// The folder name (empty for hub snapshots).
    pub dir_name: String,
    /// The row's path (empty when not installed).
    pub path: String,
    /// Whether the selector named an installed row.
    pub installed: bool,
    exact_keys: HashSet<String>,
    norm_keys: HashSet<String>,
    short_keys: BTreeSet<String>,
    cleanup_identifiers: Vec<String>,
}

impl ModelIdentity {
    /// `identity["cleanup_identifiers"]`: every spelling the row answers to
    /// (as written, repeats and blanks dropped), the tokens `settings.json`
    /// may hold for it.
    #[must_use]
    pub fn cleanup_identifiers(&self) -> &[String] {
        &self.cleanup_identifiers
    }

    /// `_identity_matches_token`: the trimmed token, lower-cased, is an exact
    /// key, or its normalized form a normalized key.
    #[must_use]
    pub fn matches_token(&self, token: &str) -> bool {
        let cleaned = py_strip(token);
        !cleaned.is_empty()
            && (self.exact_keys.contains(&cleaned.to_lowercase())
                || self.norm_keys.contains(&normalize_model_key(cleaned)))
    }

    fn from_catalog(model: &CatalogModel) -> Self {
        let exact: HashSet<String> = [&model.id, &model.hf_model_id, &model.display_name]
            .into_iter()
            .chain(&model.aliases)
            .map(|name| name.to_lowercase())
            .collect();
        Self {
            id: model.id.clone(),
            name: model.display_name.clone(),
            repo_id: model.hf_model_id.clone(),
            dir_name: String::new(),
            path: String::new(),
            installed: false,
            norm_keys: exact.iter().map(|key| normalize_model_key(key)).collect(),
            exact_keys: exact,
            short_keys: BTreeSet::new(),
            cleanup_identifiers: vec![model.id.clone(), model.hf_model_id.clone()],
        }
    }

    fn from_token(token: &str) -> Self {
        Self {
            id: token.to_owned(),
            name: token.to_owned(),
            repo_id: token.to_owned(),
            dir_name: String::new(),
            path: String::new(),
            installed: false,
            exact_keys: HashSet::from([token.to_lowercase()]),
            norm_keys: HashSet::from([normalize_model_key(token)]),
            short_keys: BTreeSet::new(),
            cleanup_identifiers: vec![token.to_owned()],
        }
    }
}

/// The catalog pack a row is, if any (`_model_row_identity`'s lookup).
fn row_catalog_model(repo_id: &str, raw_path: &str) -> Option<&'static CatalogModel> {
    if repo_id.contains('/')
        && !["/", "./", "../", "~"]
            .iter()
            .any(|prefix| repo_id.starts_with(prefix))
    {
        let folder = Path::new(raw_path);
        return catalog_model_matching(repo_id).filter(|model| {
            raw_path.is_empty()
                || !pins_identity(model)
                || !folder.is_dir()
                || pack_identity_ok(folder, model)
        });
    }
    (if raw_path.is_empty() {
        None
    } else {
        catalog_model_matching(raw_path)
    })
    .or_else(|| catalog_model_matching(repo_id))
}

/// `_app_synthetic_model_ids`: the app's `custom-`, `local-` and `forged-`
/// ids for a row.
fn app_synthetic_model_ids(repo_id: &str, dir_name: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let cleaned_repo = py_strip(repo_id);
    if !cleaned_repo.is_empty() {
        ids.push(format!(
            "custom-{}",
            cleaned_repo
                .to_lowercase()
                .replace('/', "--")
                .replace('_', "-")
        ));
    }
    let cleaned_dir = py_strip(dir_name);
    if !cleaned_dir.is_empty() {
        let mut local = String::new();
        for c in cleaned_dir.to_lowercase().chars() {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '.' || c == '-' {
                local.push(c);
            } else if !local.ends_with('\u{0}') {
                local.push('\u{0}');
            }
        }
        // Each run outside [a-z0-9.-] becomes one "-".
        let local = local.replace('\u{0}', "-");
        if !local.is_empty() {
            ids.push(format!("local-{local}"));
            ids.push(format!("forged-{local}"));
        }
    }
    ids
}

/// `_model_row_identity` of a listed row.
#[must_use]
pub fn model_row_identity(row: &Map<String, Value>) -> ModelIdentity {
    let raw_path = str_or(row.get("path"), "");
    let path_name = py_path_name(&raw_path).to_owned();
    let repo_id = str_or(row.get("repo_id"), &path_name);
    let dir_name = if !raw_path.is_empty() && py_parent_name(&raw_path) != "snapshots" {
        path_name
    } else {
        String::new()
    };
    let model = row_catalog_model(&repo_id, &raw_path);
    let id = model.map_or_else(|| repo_id.clone(), |model| model.id.clone());
    let name = model.map_or_else(|| repo_id.clone(), |model| model.display_name.clone());
    let mut primary = vec![id.clone(), repo_id.clone(), safe_model_name(&repo_id)];
    if !dir_name.is_empty() {
        primary.push(dir_name.clone());
    }
    primary.extend(app_synthetic_model_ids(&repo_id, &dir_name));
    if !raw_path.is_empty() {
        primary.push(raw_path.clone());
        primary.push(path_text(&resolve_lenient(Path::new(&raw_path))));
    }
    if let Some(model) = model {
        primary.extend([
            model.id.clone(),
            model.hf_model_id.clone(),
            model.display_name.clone(),
        ]);
        primary.extend(model.aliases.iter().cloned());
    }
    let mut exact_keys = HashSet::new();
    let mut norm_keys = HashSet::new();
    for item in &primary {
        let text = py_strip(item);
        if !text.is_empty() {
            exact_keys.insert(text.to_lowercase());
            norm_keys.insert(normalize_model_key(text));
        }
    }
    let mut short_keys = BTreeSet::new();
    if let Some((_, tail)) = repo_id.split_once('/') {
        short_keys.insert(py_strip(tail).to_lowercase());
    }
    if let Some((_, tail)) = dir_name.split_once("--") {
        short_keys.insert(py_strip(tail).to_lowercase());
    }
    short_keys.remove("");
    let mut cleanup_identifiers: Vec<String> = Vec::new();
    for item in &primary {
        if !py_strip(item).is_empty() && !cleanup_identifiers.contains(item) {
            cleanup_identifiers.push(item.clone());
        }
    }
    ModelIdentity {
        id,
        name,
        repo_id,
        dir_name,
        path: raw_path,
        installed: true,
        exact_keys,
        norm_keys,
        short_keys,
        cleanup_identifiers,
    }
}

/// `_arrange_models_with_settings`: each row gains `id`, `name`, `hidden`
/// (a `hidden` token matches it) and `order_index` (the first `order` token
/// that matches it, or null); ordered rows come first in that order, the
/// rest keep theirs.
#[must_use]
pub fn arrange_models_with_settings(
    rows: Vec<Map<String, Value>>,
    hidden: &[String],
    order: &[String],
) -> Vec<Map<String, Value>> {
    let mut enriched: Vec<(bool, usize, usize, Map<String, Value>)> = rows
        .into_iter()
        .enumerate()
        .map(|(position, mut row)| {
            let identity = model_row_identity(&row);
            let is_hidden = hidden.iter().any(|token| identity.matches_token(token));
            let order_index = order.iter().position(|token| identity.matches_token(token));
            row.insert("id".into(), Value::from(identity.id));
            row.insert("name".into(), Value::from(identity.name));
            row.insert("hidden".into(), Value::Bool(is_hidden));
            row.insert(
                "order_index".into(),
                order_index.map_or(Value::Null, Value::from),
            );
            (
                order_index.is_none(),
                order_index.unwrap_or(position),
                position,
                row,
            )
        })
        .collect();
    enriched.sort_by_key(|entry| (entry.0, entry.1, entry.2));
    enriched.into_iter().map(|(_, _, _, row)| row).collect()
}

/// Why a selector named no single model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectorError {
    /// The selector is empty once trimmed (`invalid_model`).
    Empty {
        /// The selector as given.
        model: String,
    },
    /// It names more than one installed model (`ambiguous_model`).
    Ambiguous {
        /// The trimmed selector.
        model: String,
        /// The ids it names.
        candidates: Vec<String>,
    },
    /// It names nothing (`model_not_found`).
    NotFound {
        /// The trimmed selector.
        model: String,
        /// Up to three ids to offer.
        suggestions: Vec<String>,
        /// The suggestions are close matches (`did you mean`) rather than the
        /// first installed ids (`available`).
        close: bool,
    },
}

/// The identities among `matches`, one per id (ignoring case), first kept.
fn dedupe_by_id(matches: Vec<&ModelIdentity>) -> Vec<&ModelIdentity> {
    let mut seen = HashSet::new();
    matches
        .into_iter()
        .filter(|identity| seen.insert(identity.id.to_lowercase()))
        .collect()
}

/// `_resolve_model_selector`: an installed row by id, repo, slug, folder
/// name or path; else one by the part after `/` or `--`; else (when
/// `allow_catalog_fallback`) a catalog pack; else one of `extra_candidates`.
///
/// # Errors
///
/// [`SelectorError`] when the selector is empty, names several installed
/// models, or names nothing (with suggestions).
pub fn resolve_model_selector(
    reference: &str,
    rows: &[Map<String, Value>],
    allow_catalog_fallback: bool,
    extra_candidates: &[String],
) -> Result<ModelIdentity, SelectorError> {
    let cleaned = py_strip(reference);
    if cleaned.is_empty() {
        return Err(SelectorError::Empty {
            model: reference.to_owned(),
        });
    }
    let identities: Vec<ModelIdentity> = rows.iter().map(model_row_identity).collect();
    let single = |matches: Vec<&ModelIdentity>| match matches[..] {
        [] => Ok(None),
        [identity] => Ok(Some(identity.clone())),
        _ => Err(SelectorError::Ambiguous {
            model: cleaned.to_owned(),
            candidates: matches.iter().map(|identity| identity.id.clone()).collect(),
        }),
    };
    let primary = dedupe_by_id(
        identities
            .iter()
            .filter(|identity| identity.matches_token(cleaned))
            .collect(),
    );
    if let Some(identity) = single(primary)? {
        return Ok(identity);
    }
    let lowered = cleaned.to_lowercase();
    let norm = normalize_model_key(cleaned);
    let short = dedupe_by_id(
        identities
            .iter()
            .filter(|identity| {
                identity.short_keys.contains(&lowered) || identity.short_keys.contains(&norm)
            })
            .collect(),
    );
    if let Some(identity) = single(short)? {
        return Ok(identity);
    }
    if allow_catalog_fallback && let Some(model) = catalog_model_matching(cleaned) {
        return Ok(ModelIdentity::from_catalog(model));
    }
    for candidate in extra_candidates {
        let candidate = py_strip(candidate);
        if !candidate.is_empty()
            && (candidate.to_lowercase() == lowered || normalize_model_key(candidate) == norm)
        {
            return Ok(ModelIdentity::from_token(candidate));
        }
    }
    Err(not_found(cleaned, &identities, extra_candidates))
}

/// The `model_not_found` answer: up to three close matches among the
/// installed ids, repos, folder names and short keys (and the extra
/// candidates), else the first three installed ids.
fn not_found(
    cleaned: &str,
    identities: &[ModelIdentity],
    extra_candidates: &[String],
) -> SelectorError {
    let mut pool: Vec<(String, String)> = Vec::new();
    let mut add = |key: &str, target: &str| {
        let key = key.to_lowercase();
        if !pool.iter().any(|(seen, _)| *seen == key) {
            pool.push((key, target.to_owned()));
        }
    };
    for identity in identities {
        let aliases = [&identity.id, &identity.repo_id, &identity.dir_name]
            .into_iter()
            .chain(&identity.short_keys);
        for alias in aliases {
            let text = py_strip(alias);
            if !text.is_empty() {
                add(text, &identity.id);
            }
        }
    }
    for extra in extra_candidates {
        let text = py_strip(extra);
        if !text.is_empty() {
            add(text, text);
        }
    }
    let keys: Vec<String> = pool.iter().map(|(key, _)| key.clone()).collect();
    let close = get_close_matches(&cleaned.to_lowercase(), &keys, 3, 0.45);
    let mut suggestions: Vec<String> = Vec::new();
    for key in &close {
        if let Some((_, target)) = pool.iter().find(|(seen, _)| seen == key)
            && !suggestions.contains(target)
        {
            suggestions.push(target.clone());
        }
    }
    if suggestions.is_empty() {
        for identity in identities {
            if !suggestions.contains(&identity.id) {
                suggestions.push(identity.id.clone());
            }
        }
        suggestions.truncate(3);
    }
    SelectorError::NotFound {
        model: cleaned.to_owned(),
        suggestions,
        close: !close.is_empty(),
    }
}

// ---------------------------------------------------------------------------
// `difflib.get_close_matches`
// ---------------------------------------------------------------------------

/// `difflib.get_close_matches(word, possibilities, n, cutoff)`: the
/// possibilities whose `SequenceMatcher` ratio against `word` reaches
/// `cutoff`, best first (ties by the text, descending), at most `n`.
fn get_close_matches(word: &str, possibilities: &[String], n: usize, cutoff: f64) -> Vec<String> {
    let b: Vec<char> = word.chars().collect();
    let b2j = b2j(&b);
    let mut counts: HashMap<char, usize> = HashMap::new();
    for &c in &b {
        *counts.entry(c).or_default() += 1;
    }
    let mut scored: Vec<(f64, &String)> = Vec::new();
    for possibility in possibilities {
        let a: Vec<char> = possibility.chars().collect();
        let length = a.len() + b.len();
        if ratio(a.len().min(b.len()), length) < cutoff
            || ratio(quick_matches(&a, &counts), length) < cutoff
        {
            continue;
        }
        let score = ratio(matching_total(&a, &b, &b2j), length);
        if score >= cutoff {
            scored.push((score, possibility));
        }
    }
    scored.sort_by(|left, right| right.0.total_cmp(&left.0).then_with(|| right.1.cmp(left.1)));
    scored
        .into_iter()
        .take(n)
        .map(|(_, text)| text.clone())
        .collect()
}

/// `_calculate_ratio`.
fn ratio(matches: usize, length: usize) -> f64 {
    if length == 0 {
        1.0
    } else {
        2.0 * count_f64(matches) / count_f64(length)
    }
}

/// `SequenceMatcher.__chain_b` without junk: each element's positions in
/// `b`, popular elements (more than 1% of a sequence of 200 or more) left
/// out.
fn b2j(b: &[char]) -> HashMap<char, Vec<usize>> {
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (index, &c) in b.iter().enumerate() {
        b2j.entry(c).or_default().push(index);
    }
    if b.len() >= 200 {
        let ntest = b.len() / 100 + 1;
        b2j.retain(|_, indices| indices.len() <= ntest);
    }
    b2j
}

/// `quick_ratio`'s match count: the multiset intersection's size.
fn quick_matches(a: &[char], counts: &HashMap<char, usize>) -> usize {
    let mut available: HashMap<char, isize> = HashMap::new();
    let mut matches = 0;
    for &c in a {
        let left = *available.entry(c).or_insert_with(|| {
            counts
                .get(&c)
                .copied()
                .map_or(0, |count| isize::try_from(count).unwrap_or(isize::MAX))
        });
        available.insert(c, left - 1);
        if left > 0 {
            matches += 1;
        }
    }
    matches
}

/// The total size of `get_matching_blocks`.
fn matching_total(a: &[char], b: &[char], b2j: &HashMap<char, Vec<usize>>) -> usize {
    let mut queue = vec![(0, a.len(), 0, b.len())];
    let mut total = 0;
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (at, bt, size) = find_longest_match(a, b, b2j, (alo, ahi), (blo, bhi));
        if size > 0 {
            total += size;
            if alo < at && blo < bt {
                queue.push((alo, at, blo, bt));
            }
            if at + size < ahi && bt + size < bhi {
                queue.push((at + size, ahi, bt + size, bhi));
            }
        }
    }
    total
}

/// `find_longest_match` with no junk.
fn find_longest_match(
    a: &[char],
    b: &[char],
    b2j: &HashMap<char, Vec<usize>>,
    (alo, ahi): (usize, usize),
    (blo, bhi): (usize, usize),
) -> (usize, usize, usize) {
    let (mut best_i, mut best_j, mut best_size) = (alo, blo, 0);
    let mut j2len: HashMap<usize, usize> = HashMap::new();
    for (i, c) in a.iter().enumerate().take(ahi).skip(alo) {
        let mut next: HashMap<usize, usize> = HashMap::new();
        for &j in b2j.get(c).map_or(&[][..], Vec::as_slice) {
            if j < blo {
                continue;
            }
            if j >= bhi {
                break;
            }
            let k = j
                .checked_sub(1)
                .and_then(|previous| j2len.get(&previous))
                .copied()
                .unwrap_or(0)
                + 1;
            next.insert(j, k);
            if k > best_size {
                best_i = i + 1 - k;
                best_j = j + 1 - k;
                best_size = k;
            }
        }
        j2len = next;
    }
    while best_i > alo && best_j > blo && a[best_i - 1] == b[best_j - 1] {
        best_i -= 1;
        best_j -= 1;
        best_size += 1;
    }
    while best_i + best_size < ahi
        && best_j + best_size < bhi
        && a[best_i + best_size] == b[best_j + best_size]
    {
        best_size += 1;
    }
    (best_i, best_j, best_size)
}

#[cfg(test)]
mod tests {
    use super::{
        get_close_matches, has_shard_marker, missing_shards, public_model_id_from_name,
        py_path_name, ref_name_components, remove_cached_model, resolve_cached_model_target,
        sanitize_public_model_id, size_gb,
    };

    fn owned(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| (*item).to_owned()).collect()
    }

    #[test]
    fn close_matches_rank_as_difflib_does() {
        // difflib.get_close_matches('abc', ['abd', 'abc', 'xbc', 'ab'], 3, 0.45)
        assert_eq!(
            get_close_matches("abc", &owned(&["abd", "abc", "xbc", "ab"]), 3, 0.45),
            ["abc", "ab", "xbc"]
        );
        assert!(get_close_matches("zzz", &owned(&["abc"]), 3, 0.45).is_empty());
    }

    #[test]
    fn sizes_round_as_python_does() {
        // round(62_500_000 / 1e9, 3) == 0.062 (ties go to even).
        assert!((size_gb(62_500_000) - 0.062).abs() < f64::EPSILON);
        assert!((size_gb(19_123_456_789) - 19.123).abs() < f64::EPSILON);
        assert!(size_gb(136).abs() < f64::EPSILON);
    }

    #[test]
    fn names_sanitize_and_match_as_python_does() {
        assert_eq!(
            sanitize_public_model_id("Mtplx_Qwen36 27B Optimized"),
            "mtplx-qwen36-27b-optimized"
        );
        assert_eq!(
            sanitize_public_model_id("Youssofal--Qwen4-35B"),
            "youssofal-qwen4-35b"
        );
        assert_eq!(
            sanitize_public_model_id("..--"),
            "mtplx-qwen38-27b-optimized-speed"
        );
        assert_eq!(sanitize_public_model_id("a!!b__c.-"), "a-b-c");
        let components = ref_name_components("/m/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed");
        assert!(components.contains("youssofal/qwen3.6-27b-mtplx-optimized-speed"));
        assert!(components.contains("qwen3.6-27b-mtplx-optimized-speed"));
        assert_eq!(
            public_model_id_from_name("/m/Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed").as_deref(),
            Some("mtplx-qwen36-27b-optimized-speed")
        );
        assert_eq!(
            public_model_id_from_name("/m/Qwen-Qwen3.5-9B-MTPLX-Speed-6bit-x").as_deref(),
            Some("mtplx-qwen35-9b-optimized-speed")
        );
        assert_eq!(
            public_model_id_from_name("/m/Youssofal--Qwen3.6-27B-MTPLX-Optimized").as_deref(),
            Some("mtplx-qwen36-27b-optimized")
        );
        assert_eq!(public_model_id_from_name("/m/Owner--Other"), None);
        assert_eq!(py_path_name("a/b/"), "b");
        assert_eq!(py_path_name("."), "");
    }

    #[test]
    fn shard_names_follow_python() {
        assert!(has_shard_marker("model-00001-of-00002.safetensors"));
        assert!(has_shard_marker("x-1-OF-2"));
        assert!(!has_shard_marker("model-1of-2"));
        assert_eq!(
            missing_shards(&owned(&["00001-of-00003", "00003-of-00003"]), "p-", "whole"),
            ["p-00002-of-00003.safetensors"]
        );
        assert_eq!(missing_shards(&owned(&["x"]), "p-", "whole"), ["whole"]);
    }

    /// A scratch folder, removed (links unlinked, never followed) on drop.
    struct Scratch(std::path::PathBuf);

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(name: &str) -> Scratch {
        let path =
            std::env::temp_dir().join(format!("mtplx-models-remove-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create the scratch folder");
        Scratch(
            path.canonicalize()
                .expect("canonicalize the scratch folder"),
        )
    }

    #[test]
    fn refs_that_are_not_cached_names_are_refused() {
        let scratch = scratch("refs");
        let root = scratch.0.join("models");
        std::fs::create_dir_all(&root).expect("create the root");
        for model_ref in [
            "../outside",
            "a/../../b",
            "..",
            ".",
            "",
            "Owner\\X",
            "a/b/c",
        ] {
            let error = resolve_cached_model_target(model_ref, Some(&root), &[], true)
                .expect_err(model_ref);
            assert!(
                error.starts_with("refusing to remove model ref ")
                    && error.ends_with(": invalid cached model reference"),
                "{model_ref:?}: {error}"
            );
        }
        let (repo_id, path) =
            resolve_cached_model_target("Owner/Name", Some(&root), &[], true).expect("a name");
        assert_eq!(repo_id, "Owner/Name");
        assert_eq!(path, root.join("Owner--Name"));
    }

    #[test]
    fn a_pack_in_two_roots_or_only_a_search_root_is_refused() {
        let scratch = scratch("roots");
        let (root, extra) = (scratch.0.join("models"), scratch.0.join("extra"));
        for folder in [
            root.join("A--B"),
            extra.join("A--B"),
            extra.join("Only--Extra"),
        ] {
            std::fs::create_dir_all(folder).expect("create the pack");
        }
        let search = [extra.clone()];
        let both = resolve_cached_model_target("A/B", Some(&root), &search, false)
            .expect_err("two copies");
        assert!(
            both.starts_with("multiple installed copies match A/B: "),
            "{both}"
        );
        let only = resolve_cached_model_target("Only--Extra", Some(&root), &search, false)
            .expect_err("a discovery-only root");
        assert!(
            only.starts_with("model is installed in discovery-only root "),
            "{only}"
        );
        // Naming the root makes it the only one searched.
        let (_, path) = resolve_cached_model_target("A/B", Some(&root), &[], true)
            .expect("the named root alone");
        assert_eq!(path, root.join("A--B"));
    }

    #[test]
    fn removal_unlinks_links_and_removes_folders_but_not_files() {
        let scratch = scratch("remove");
        let root = scratch.0.join("models");
        let outside = scratch.0.join("outside");
        std::fs::create_dir_all(root.join("Pack--One")).expect("create the pack");
        std::fs::write(root.join("Pack--One").join("config.json"), "{}").expect("write config");
        std::fs::create_dir_all(&outside).expect("create outside");
        std::fs::write(outside.join("sentinel.txt"), "keep").expect("write the sentinel");
        std::os::unix::fs::symlink(&outside, root.join("Pack--One").join("out")).expect("link");
        std::os::unix::fs::symlink(&outside, root.join("Linked")).expect("link the pack");
        std::fs::write(root.join("notes.txt"), "x").expect("write a file");

        let linked = remove_cached_model("Linked", Some(&root), &[], true).expect("unlink");
        assert_eq!(linked["removed"], true);
        assert_eq!(linked["size_bytes_removed"], 0);
        let pack = remove_cached_model("Pack/One", Some(&root), &[], true).expect("remove");
        assert_eq!(pack["removed"], true);
        let file = remove_cached_model("notes.txt", Some(&root), &[], true).expect_err("a file");
        assert!(
            file.starts_with("cached model entry is not a directory: "),
            "{file}"
        );
        let absent = remove_cached_model("Not/There", Some(&root), &[], true).expect("absent");
        assert_eq!(absent["removed"], false);
        assert!(!root.join("Linked").exists() && !root.join("Pack--One").exists());
        assert!(root.join("notes.txt").exists());
        assert_eq!(
            std::fs::read_to_string(outside.join("sentinel.txt")).expect("the sentinel"),
            "keep"
        );
    }
}
