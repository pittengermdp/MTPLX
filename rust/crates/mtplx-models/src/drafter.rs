//! The optional block drafter a pack's family may pair with
//! (`model_updates.optional_drafter_status`): which repository, which folder
//! inside the pack, and whether it is installed there or in a local cache.
//!
//! `mtplx-rs pull` fetches it after a pack; `mtplx-rs models --check`
//! reports it on each row.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::local::SOURCE_MARKER_FILE;

/// One registered drafter (`model_updates._OPTIONAL_DRAFTER_REGISTRY`).
#[derive(Debug, Clone, Copy)]
pub struct Spec {
    /// The pack family it serves.
    pub family: &'static str,
    /// `dflash2` or `block_drafter`.
    pub kind: &'static str,
    /// The drafter's repository.
    pub repo_id: &'static str,
    /// The folder inside the pack it lands in.
    pub target_subdir: &'static str,
    /// Its download size, roughly.
    pub approx_bytes: u64,
    /// The pinned commit.
    pub revision: &'static str,
    /// Whether the default (lossless) mode loads it.
    pub default_in_lossless: bool,
}

/// `_OPTIONAL_DRAFTER_REGISTRY`.
pub const REGISTRY: [Spec; 3] = [
    Spec {
        family: "inkling2_loop",
        kind: "dflash2",
        repo_id: "incoai/Inkling-2-Mini-DFlash2",
        target_subdir: "drafter",
        approx_bytes: 989_975_616,
        revision: "4f9088ea66c21f2b99ed657d1941c306b03e84d2",
        default_in_lossless: true,
    },
    Spec {
        family: "qwen4_moe",
        kind: "block_drafter",
        repo_id: "RadixArk/Qwen4-35B-A3B-Dflash2",
        target_subdir: "block_drafter",
        approx_bytes: 790_333_844,
        revision: "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
        default_in_lossless: true,
    },
    Spec {
        family: "qwen3_8",
        kind: "block_drafter",
        repo_id: "incoai/Qwen3.8-27B-DFlash2",
        target_subdir: "block_drafter",
        approx_bytes: 3_849_113_004,
        revision: "015e795645c74b1a0eeef3b570031fb62e769bc5",
        default_in_lossless: false,
    },
];

/// What `optional_drafter_status` reports about a pack's drafter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterStatus {
    /// The detected family, when one was.
    pub family: Option<&'static str>,
    /// `dflash2` or `block_drafter` (or what an override names).
    pub kind: String,
    /// The drafter's repository; `None` when nothing names one.
    pub repo_id: Option<String>,
    /// The folder inside the pack it belongs in.
    pub target_subdir: String,
    /// `<pack>/<target_subdir>`.
    pub target_path: PathBuf,
    /// Its download size, roughly.
    pub approx_bytes: Option<u64>,
    /// The commit to fetch.
    pub revision: Option<String>,
    /// Whether the default (lossless) mode loads it.
    pub default_in_lossless: bool,
    /// Installed in the pack's folder or found in a local cache.
    pub installed: bool,
    /// The pack's folder holds its `config.json` but no weights.
    pub config_only: bool,
    /// `pack_subdir` or `hf_cache` when installed.
    pub location: Option<&'static str>,
    /// The cache folder it was found in.
    pub cached_path: Option<PathBuf>,
    /// The command that installs it.
    pub install_command: String,
}

impl DrafterStatus {
    /// Python's payload dict, key for key (`family`, `revision` and
    /// `cached_path` only when known).
    #[must_use]
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("available".into(), Value::Bool(self.repo_id.is_some()));
        map.insert("installed".into(), Value::Bool(self.installed));
        map.insert("kind".into(), Value::from(self.kind.clone()));
        map.insert("repo_id".into(), self.repo_id.clone().into());
        map.insert(
            "target_subdir".into(),
            Value::from(self.target_subdir.clone()),
        );
        map.insert("approx_bytes".into(), self.approx_bytes.into());
        map.insert(
            "default_in_lossless".into(),
            Value::Bool(self.default_in_lossless),
        );
        map.insert(
            "install_command".into(),
            Value::from(self.install_command.clone()),
        );
        map.insert(
            "target_path".into(),
            Value::from(path_text(&self.target_path)),
        );
        map.insert("config_only".into(), Value::Bool(self.config_only));
        map.insert("location".into(), self.location.into());
        if let Some(family) = self.family {
            map.insert("family".into(), Value::from(family));
        }
        if let Some(revision) = &self.revision {
            map.insert("revision".into(), Value::from(revision.clone()));
        }
        if let Some(cached) = &self.cached_path {
            map.insert("cached_path".into(), Value::from(path_text(cached)));
        }
        Value::Object(map)
    }
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn is_nonzero_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
}

fn read_json_object(path: &Path) -> Option<Map<String, Value>> {
    let text = std::fs::read_to_string(path).ok()?;
    match serde_json::from_str::<Value>(&text).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// Python's truthiness of a JSON value.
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

/// Python's `str()` of a JSON scalar (`True`, `5`, the text itself).
fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Null => "None".to_owned(),
        other => other.to_string(),
    }
}

fn normalize(value: &str) -> String {
    value.trim().to_lowercase().replace('-', "_")
}

/// `_detect_optional_drafter_family`, from the pack's config, runtime
/// contract, names and source marker.
#[must_use]
pub fn detect_family(pack: &Path, repo_id: Option<&str>) -> Option<&'static str> {
    let mut candidates: Vec<String> = Vec::new();
    let mut layers: Option<i64> = None;
    let is_dir = pack.is_dir();
    if let Some(config) = is_dir
        .then(|| read_json_object(&pack.join("config.json")))
        .flatten()
    {
        candidates.push(normalize(&text_or_empty(config.get("model_type"))));
        let text = config.get("text_config").and_then(Value::as_object);
        if let Some(text) = text {
            candidates.push(normalize(&text_or_empty(text.get("model_type"))));
        }
        let raw = match text {
            Some(text) => text.get("num_hidden_layers"),
            None => None,
        }
        .filter(|value| !value.is_null())
        .or_else(|| config.get("num_hidden_layers"));
        layers = raw.and_then(Value::as_i64);
    }
    if let Some(runtime) = is_dir
        .then(|| read_json_object(&pack.join("mtplx_runtime.json")))
        .flatten()
    {
        for key in ["model_family", "arch_id", "backend_id", "model_type"] {
            candidates.push(normalize(&text_or_empty(runtime.get(key))));
        }
    }
    for candidate in &candidates {
        match candidate.as_str() {
            "inkling2_loop" | "inkling2" | "inkling2_loop_text" => return Some("inkling2_loop"),
            "qwen4_moe" | "qwen4_moe_text" | "qwen4_35b_a3b" => return Some("qwen4_moe"),
            _ => {}
        }
    }
    let hints = name_hints(pack, repo_id);
    for hint in &hints {
        if hint.contains("inkling-2-mini") || hint.contains("inkling2") {
            return Some("inkling2_loop");
        }
        if hint.contains("qwen4-35b-a3b") || hint.contains("qwen4_35b_a3b") {
            return Some("qwen4_moe");
        }
    }
    let excluded_markers = [
        "bonsai", "qwen3.6", "qwen3_6", "qwen36", "qwen3.5", "qwen3_5", "qwen35",
    ];
    let excluded = candidates
        .iter()
        .any(|cand| cand.contains("prism_hadamard") || cand.contains("bonsai"))
        || hints
            .iter()
            .any(|hint| excluded_markers.iter().any(|marker| hint.contains(marker)));
    if excluded {
        return None;
    }
    let sized = layers.is_none() || layers == Some(64);
    for candidate in &candidates {
        if (candidate == "qwen3_8_27b" && sized) || (candidate == "qwen3_8" && layers == Some(64)) {
            return Some("qwen3_8");
        }
    }
    let markers = [
        "qwen3.8-27b",
        "qwen3_8_27b",
        "qwen3.8_27b",
        "qwen38-27b",
        "qwen-3.8-27b",
    ];
    (sized
        && hints
            .iter()
            .any(|hint| markers.iter().any(|m| hint.contains(m))))
    .then_some("qwen3_8")
}

/// `str(value or "")` for the family candidates: text as is, other truthy
/// scalars as Python prints them.
fn text_or_empty(value: Option<&Value>) -> String {
    value
        .filter(|value| truthy(value))
        .map(py_str)
        .unwrap_or_default()
}

/// The lower-cased names that can identify the pack's family.
fn name_hints(pack: &Path, repo_id: Option<&str>) -> Vec<String> {
    let mut hints: Vec<String> = Vec::new();
    hints.extend(repo_id.filter(|id| !id.is_empty()).map(str::to_owned));
    hints.extend(
        pack.file_name()
            .map(|name| name.to_string_lossy().into_owned()),
    );
    if let Some(parent) = pack.parent()
        && parent.file_name().is_some_and(|name| name == "snapshots")
    {
        hints.extend(
            parent
                .parent()
                .and_then(Path::file_name)
                .map(|name| name.to_string_lossy().into_owned()),
        );
    }
    if pack.is_dir() {
        let marker = read_json_object(&pack.join(SOURCE_MARKER_FILE));
        hints.extend(marker.and_then(|marker| {
            marker
                .get("repo_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        }));
    }
    hints
        .into_iter()
        .filter(|hint| !hint.is_empty())
        .map(|hint| hint.to_lowercase())
        .collect()
}

/// `_dir_has_nonzero_safetensors`: the index's shards are all non-empty
/// files, or (without an index) some `*.safetensors` is.
#[must_use]
pub fn has_weights(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let index = dir.join("model.safetensors.index.json");
    if index.is_file() {
        return indexed_shards(&index)
            .is_some_and(|shards| shards.iter().all(|name| is_nonzero_file(&dir.join(name))));
    }
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.flatten().any(|entry| {
            entry
                .file_name()
                .to_string_lossy()
                .ends_with(".safetensors")
                && is_nonzero_file(&entry.path())
        })
    })
}

/// The shard names a weight index maps to; `None` when it does not parse or
/// names none.
fn indexed_shards(index: &Path) -> Option<Vec<String>> {
    let map = read_json_object(index)?;
    let weights = map.get("weight_map").and_then(Value::as_object)?;
    let mut shards: Vec<String> = weights
        .values()
        .filter_map(Value::as_str)
        .filter(|name| !name.trim().is_empty())
        .map(str::to_owned)
        .collect();
    shards.sort();
    shards.dedup();
    (!shards.is_empty()).then_some(shards)
}

/// The `optional_drafter` overrides of the pack's `config.json`, its
/// `mtplx_runtime.json` and the manifest entry, later ones winning, null
/// values dropped.
fn overrides(pack: &Path, manifest_entry: Option<&Map<String, Value>>) -> Map<String, Value> {
    let mut merged = Map::new();
    let from_files = ["config.json", "mtplx_runtime.json"].map(|name| {
        pack.is_dir()
            .then(|| read_json_object(&pack.join(name)))
            .flatten()
    });
    let sources = from_files
        .iter()
        .map(Option::as_ref)
        .chain(std::iter::once(manifest_entry));
    for source in sources.flatten() {
        if let Some(Value::Object(raw)) = source.get("optional_drafter") {
            for (key, value) in raw.iter().filter(|(_, value)| !value.is_null()) {
                merged.insert(key.clone(), value.clone());
            }
        }
    }
    merged
}

/// `optional_drafter_status`: the registered drafter for the pack, with the
/// overrides its config, runtime contract or manifest entry carry, and
/// where it is installed. With `check_hf_cache`, a drafter missing from the
/// pack is looked up in the Hugging Face cache (and, for a block drafter,
/// `~/.mtplx/models`). `None` when the pack has none.
#[must_use]
pub fn status(
    pack: &Path,
    repo_id: Option<&str>,
    manifest_entry: Option<&Map<String, Value>>,
    check_hf_cache: bool,
) -> Option<DrafterStatus> {
    let family = detect_family(pack, repo_id);
    let base = REGISTRY.iter().find(|spec| Some(spec.family) == family);
    let overrides = overrides(pack, manifest_entry);
    if base.is_none() && overrides.is_empty() {
        return None;
    }
    let truthy_override = |key: &str| overrides.get(key).filter(|value| truthy(value));
    let kind = truthy_override("kind").map_or_else(
        || base.map_or("block_drafter", |spec| spec.kind).to_owned(),
        py_str,
    );
    let drafter_repo = match overrides.get("repo_id") {
        Some(Value::String(text)) if !text.trim().is_empty() => Some(text.trim().to_owned()),
        _ => base.map(|spec| spec.repo_id.to_owned()),
    };
    let default_subdir = if kind == "dflash2" {
        "drafter"
    } else {
        "block_drafter"
    };
    let target_subdir = truthy_override("target_subdir")
        .map_or_else(
            || {
                base.map_or(default_subdir, |spec| spec.target_subdir)
                    .to_owned()
            },
            py_str,
        )
        .trim()
        .trim_matches('/')
        .to_owned();
    let approx_bytes = overrides
        .get("approx_bytes")
        .and_then(Value::as_u64)
        .filter(|bytes| *bytes > 0)
        .or_else(|| base.map(|spec| spec.approx_bytes));
    let revision = match overrides.get("revision") {
        Some(Value::String(text)) if !text.trim().is_empty() => Some(text.trim().to_owned()),
        _ => base.map(|spec| spec.revision.to_owned()),
    };
    let default_in_lossless = overrides
        .get("default_in_lossless")
        .map_or_else(|| base.is_some_and(|spec| spec.default_in_lossless), truthy);

    let target_path = pack.join(&target_subdir);
    let has_config = target_path.join("config.json").is_file();
    let in_dir_installed = has_config && has_weights(&target_path);
    let cached_path = match drafter_repo.as_deref() {
        Some(drafter) if !in_dir_installed && check_hf_cache => match kind.as_str() {
            "dflash2" => dflash2_cache_snapshot(drafter).filter(|snap| has_weights(snap)),
            "block_drafter" => block_drafter_cache_snapshot(drafter),
            _ => None,
        },
        _ => None,
    };
    let location = if in_dir_installed {
        Some("pack_subdir")
    } else {
        cached_path.as_ref().map(|_| "hf_cache")
    };
    let target_label = match repo_id {
        Some(repo) if repo.contains('/') => repo.to_owned(),
        _ => path_text(pack),
    };
    Some(DrafterStatus {
        family,
        installed: in_dir_installed || cached_path.is_some(),
        config_only: has_config && !in_dir_installed,
        location,
        install_command: format!(
            "mtplx models --install-drafter {}",
            shell_quote(&target_label)
        ),
        kind,
        repo_id: drafter_repo,
        target_subdir,
        target_path,
        approx_bytes,
        revision,
        default_in_lossless,
        cached_path,
    })
}

/// `_resolve_drafter_target_pack`: the pack `target` names — a local
/// folder (resolved), or the cached pack of the repository it names in
/// `roots` — and that pack's repository, when known.
///
/// A repository resolves as Python's `resolve_model_path` does in MTPLX's
/// own roots: `<root>/<Owner--Name>` when it is ready for the repository,
/// else the bare `<root>/<Name>` when it is ready and its pull marker names
/// the repository. Python also looks in Hugging Face hub caches; a drafter
/// is not installed into a hub cache snapshot here.
///
/// # Errors
///
/// Python's messages: an empty target, a symlinked or non-folder target,
/// a target that names no repository, or a repository not cached.
pub fn resolve_drafter_target_pack(
    target: &str,
    roots: &[PathBuf],
) -> Result<(PathBuf, Option<String>), String> {
    let raw = target.trim();
    if raw.is_empty() {
        return Err(
            "--install-drafter requires a cached repo id or local model directory".to_owned(),
        );
    }
    let refuse_symlink = |path: &Path| {
        format!(
            "refusing to install drafter through top-level symlink: {}",
            path_text(path)
        )
    };
    let local = crate::local::expand_user(Path::new(raw));
    if local.exists() {
        if local.is_symlink() {
            return Err(refuse_symlink(&local));
        }
        if !local.is_dir() {
            return Err(format!(
                "model target is not a directory: {}",
                path_text(&local)
            ));
        }
        let resolved = crate::library::resolve_lenient(&local);
        return Ok((resolved, crate::updates::cached_pack_repo_id(&local)));
    }
    let Some(repo_id) = crate::library::repo_id_from_model_ref(raw) else {
        return Err(format!(
            "Model path is not available locally: {}",
            path_text(&local)
        ));
    };
    let pack = cached_pack(&repo_id, roots)
        .ok_or_else(|| format!("Model {repo_id} is not cached. Run: mtplx pull {repo_id}"))?;
    if pack.is_symlink() {
        return Err(refuse_symlink(&pack));
    }
    Ok((pack, Some(repo_id)))
}

/// The ready pack of `repo_id` in `roots`, by its `Owner--Name` folder or
/// its bare name with a marker naming it.
fn cached_pack(repo_id: &str, roots: &[PathBuf]) -> Option<PathBuf> {
    let names_repo = |folder: &Path| {
        read_json_object(&folder.join(SOURCE_MARKER_FILE))
            .and_then(|marker| {
                marker
                    .get("repo_id")
                    .and_then(Value::as_str)
                    .map(str::to_lowercase)
            })
            .is_some_and(|named| named == repo_id.to_lowercase())
    };
    roots.iter().find_map(|root| {
        let cached = root.join(crate::local::safe_model_name(repo_id));
        if crate::library::cached_model_ready_for_repo(&cached, repo_id) {
            return Some(cached);
        }
        let (_, basename) = repo_id.split_once('/')?;
        let branded = root.join(basename);
        (branded != cached
            && crate::library::cached_model_ready_for_repo(&branded, repo_id)
            && names_repo(&branded))
        .then_some(branded)
    })
}

/// `shlex.quote`.
fn shell_quote(text: &str) -> String {
    if text.is_empty() {
        return "''".to_owned();
    }
    let safe = text
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c));
    if safe {
        text.to_owned()
    } else {
        format!("'{}'", text.replace('\'', "'\"'\"'"))
    }
}

/// The Hugging Face cache roots the drafter lookups search: `HF_HUB_CACHE`,
/// `HF_HOME/hub`, `~/Models/hf/hub`, `~/.cache/huggingface/hub`, without
/// repeats. `expand` expands `~` in the variables (the block drafter's
/// lookup does, the `DFlash2` one does not).
fn hf_cache_roots(expand: bool) -> Vec<PathBuf> {
    let from_env = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
            .map(|value| {
                if expand {
                    crate::local::expand_user(Path::new(&value))
                } else {
                    PathBuf::from(value)
                }
            })
    };
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    let mut roots: Vec<PathBuf> = Vec::new();
    roots.extend(from_env("HF_HUB_CACHE"));
    roots.extend(from_env("HF_HOME").map(|home| home.join("hub")));
    roots.push(home.join("Models").join("hf").join("hub"));
    roots.push(home.join(".cache").join("huggingface").join("hub"));
    let mut unique: Vec<PathBuf> = Vec::new();
    for root in roots {
        if !unique.contains(&root) {
            unique.push(root);
        }
    }
    unique
}

/// `refs/main` of a cached repository, trimmed; `None` when absent or blank.
fn ref_main(repo_dir: &Path) -> Option<String> {
    let path = repo_dir.join("refs").join("main");
    if !path.is_file() {
        return None;
    }
    let rev = std::fs::read_to_string(path).ok()?.trim().to_owned();
    (!rev.is_empty()).then_some(rev)
}

/// The folders under `snapshots`, newest first by `key`.
fn snapshots_newest_first<K: Ord>(snapshots: &Path, key: impl Fn(&Path) -> K) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(snapshots)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.is_dir())
                .collect()
        })
        .unwrap_or_default();
    found.sort_by_key(|path| std::cmp::Reverse(key(path)));
    found
}

fn modified_nanos(path: &Path) -> u128 {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_nanos())
}

/// `resolve_hf_cache_snapshot`: a cached snapshot of `repo_id` whose
/// `config.json` is a `DFlash2` drafter's, `refs/main` first, then the newest.
fn dflash2_cache_snapshot(repo_id: &str) -> Option<PathBuf> {
    let folder = format!("models--{}", repo_id.replace('/', "--"));
    for root in hf_cache_roots(false) {
        let repo_dir = root.join(&folder);
        let snapshots = repo_dir.join("snapshots");
        if !snapshots.is_dir() {
            continue;
        }
        if let Some(rev) = ref_main(&repo_dir) {
            let candidate = snapshots.join(rev);
            if is_dflash2_dir(&candidate) {
                return Some(candidate);
            }
        }
        if let Some(newest) = snapshots_newest_first(&snapshots, modified_nanos)
            .into_iter()
            .find(|path| is_dflash2_dir(path))
        {
            return Some(newest);
        }
    }
    None
}

/// `_probe_dflash2_dir`: `config.json` declares a `DFlash2` draft model.
fn is_dflash2_dir(dir: &Path) -> bool {
    let config = dir.join("config.json");
    config.is_file() && read_json_object(&config).is_some_and(|data| is_dflash2_config(&data))
}

/// `is_dflash2_config`: the block size, mask token and target layers, and
/// either the `DFlash2DraftModel` architecture or a selector or convolution.
fn is_dflash2_config(data: &Map<String, Value>) -> bool {
    const KEYS: [&str; 10] = [
        "block_size",
        "mask_token_id",
        "target_layer_ids",
        "conv_group_size",
        "conv_kernel_size",
        "selector_rank",
        "selector_top_k",
        "selector_softcap_mode",
        "final_logit_softcapping",
        "output_multiplier",
    ];
    let mut contract = Map::new();
    for key in KEYS {
        if let Some(value) = data.get(key) {
            contract.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(Value::Object(nested)) = data.get("dflash_config") {
        for (key, value) in nested {
            contract.insert(key.clone(), value.clone());
        }
    }
    let int = |key: &str| contract.get(key).and_then(Value::as_i64);
    let has_triple = int("block_size").is_some()
        && int("mask_token_id").is_some()
        && contract
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .is_some_and(|layers| !layers.is_empty());
    if !has_triple {
        return false;
    }
    let has_arch = data
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|archs| archs.iter().any(|arch| arch == "DFlash2DraftModel"));
    let positive = |key: &str| int(key).is_some_and(|value| value > 0);
    has_arch || positive("selector_rank") || positive("conv_kernel_size")
}

/// `resolve_hf_cache_block_drafter_snapshot`: a complete drafter folder for
/// `repo_id` in `MTPLX_MODELS_DIR` or `~/.mtplx/models` (as
/// `Owner--Repo`), else in the Hugging Face cache (`refs/main` first, then
/// the newest snapshot); resolved.
fn block_drafter_cache_snapshot(repo_id: &str) -> Option<PathBuf> {
    let flat = repo_id.replace('/', "--");
    let mut flat_roots: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("MTPLX_MODELS_DIR")
        && !dir.trim().is_empty()
    {
        flat_roots.push(crate::local::expand_user(Path::new(dir.trim())));
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_default();
    flat_roots.push(home.join(".mtplx").join("models"));
    for root in flat_roots {
        let candidate = root.join(&flat);
        if is_complete_drafter_dir(&candidate) {
            return Some(crate::library::resolve_lenient(&candidate));
        }
    }
    let folder = format!("models--{flat}");
    for root in hf_cache_roots(true) {
        let repo_dir = root.join(&folder);
        let snapshots = repo_dir.join("snapshots");
        if !snapshots.is_dir() {
            continue;
        }
        if let Some(rev) = ref_main(&repo_dir)
            .filter(|rev| !rev.contains('/') && !rev.contains('\\') && rev != "." && rev != "..")
        {
            let candidate = snapshots.join(rev);
            if is_complete_drafter_dir(&candidate) {
                return Some(crate::library::resolve_lenient(&candidate));
            }
        }
        let newest = snapshots_newest_first(&snapshots, |path| {
            (
                modified_nanos(path),
                path.file_name().map(std::ffi::OsStr::to_os_string),
            )
        });
        if let Some(found) = newest
            .into_iter()
            .find(|path| is_complete_drafter_dir(path))
        {
            return Some(crate::library::resolve_lenient(&found));
        }
    }
    None
}

/// `_is_complete_drafter_dir`: `config.json`, every top-level
/// `*.safetensors` non-empty, and the index's shards (when there is an
/// index) present and non-empty; at least one shard either way.
fn is_complete_drafter_dir(path: &Path) -> bool {
    if !path.is_dir() || !path.join("config.json").is_file() {
        return false;
    }
    let shards: Vec<PathBuf> = std::fs::read_dir(path)
        .map(|entries| {
            entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|entry| {
                    entry
                        .file_name()
                        .is_some_and(|name| name.to_string_lossy().ends_with(".safetensors"))
                })
                .collect()
        })
        .unwrap_or_default();
    if shards.iter().any(|shard| !is_nonzero_file(shard)) {
        return false;
    }
    let index = path.join("model.safetensors.index.json");
    if index.exists() || index.is_symlink() {
        if !index.is_file() {
            return false;
        }
        let Some(data) = read_json_object(&index) else {
            return false;
        };
        let Some(weight_map) = data
            .get("weight_map")
            .and_then(Value::as_object)
            .filter(|map| !map.is_empty())
        else {
            return false;
        };
        let mut names: Vec<&str> = Vec::new();
        for raw in weight_map.values() {
            match raw.as_str() {
                Some(name) if !name.trim().is_empty() => names.push(name),
                _ => return false,
            }
        }
        return names.iter().all(|name| {
            let rel = Path::new(name);
            !rel.is_absolute()
                && !rel
                    .components()
                    .any(|part| matches!(part, std::path::Component::ParentDir))
                && is_nonzero_file(&path.join(rel))
        });
    }
    !shards.is_empty()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{is_dflash2_config, shell_quote, status};

    #[test]
    fn dflash2_configs_need_the_triple_and_a_module() {
        let data = json!({"block_size": 16, "mask_token_id": 1, "target_layer_ids": [1]});
        assert!(!is_dflash2_config(data.as_object().expect("an object")));
        let data = json!({
            "architectures": ["DFlash2DraftModel"],
            "dflash_config": {"block_size": 16, "mask_token_id": 1, "target_layer_ids": [1]},
        });
        assert!(is_dflash2_config(data.as_object().expect("an object")));
        let data = json!({"block_size": 16, "mask_token_id": 1, "target_layer_ids": [1], "selector_rank": 4});
        assert!(is_dflash2_config(data.as_object().expect("an object")));
    }

    #[test]
    fn quoting_matches_shlex() {
        assert_eq!(shell_quote("Owner/Repo"), "Owner/Repo");
        assert_eq!(shell_quote("/a b/c"), "'/a b/c'");
    }

    #[test]
    fn a_pack_without_a_family_or_override_has_no_drafter() {
        let dir = std::env::temp_dir().join(format!("mtplx-drafter-none-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the pack");
        assert_eq!(status(&dir, Some("Owner/Plain"), None, false), None);
        let entry = json!({"optional_drafter": {"repo_id": " Owner/Drafter ", "kind": "dflash2"}});
        let found = status(&dir, Some("Owner/Plain"), entry.as_object(), false)
            .expect("the manifest names a drafter");
        assert_eq!(found.repo_id.as_deref(), Some("Owner/Drafter"));
        assert_eq!(found.target_subdir, "drafter");
        assert_eq!(
            found.install_command,
            "mtplx models --install-drafter Owner/Plain"
        );
        assert!(!found.installed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
