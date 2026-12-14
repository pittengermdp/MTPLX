//! `forge build` (`mtplx/commands/forge.py::_cmd_build`) for the
//! Optimized-Quality recipes with streaming verification: plan, convert with
//! the `qwen4_exp` lane (`run_lane`), audit, stamp. Any other recipe or
//! verification mode refuses before writing a pack, naming the gap.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::audit::{
    audit_pack, checksum, quality_metadata, safetensors_files, source_identity,
    validate_bf16_source,
};
use crate::body::{self, QSA_PROJ_SUFFIXES, parse_overrides};
use crate::mtp::{self, MTP_FILE, head_overrides};
use crate::ngram::{self, NGRAM_FILE};
use crate::plan::{dry_run_payload, format_dry_run_plan, resolve_forge_recipe};
use crate::probe::{directory_size_bytes, normalize_source, probe_source};
use crate::pyjson::{Dumps, atomic_json_text};
use crate::recipes::{
    RecipeParams, body_dtype, is_quality, read_recipe, recipe_params, resolve_body_mode,
};
use crate::tree::{ngram_layer, text_config};
use crate::{ForgeError, MTPLX_VERSION, Result};

/// Shards of the converted trunk are at most this large (the CLI's 4 GiB).
pub const SHARD_BYTES: usize = 4 << 30;

/// `forge build` arguments.
#[derive(Clone, Debug, Default)]
pub struct BuildArgs {
    /// `--repo`: the source checkpoint.
    pub repo: String,
    /// `--recipe`: a named preset or JSON.
    pub recipe: Option<String>,
    /// `--dtype`.
    pub dtype: Option<String>,
    /// `--body-mode`.
    pub body_mode: Option<String>,
    /// `--allow-degraded-mtp`.
    pub allow_degraded_mtp: bool,
    /// `--verification` (`full-load` by default).
    pub verification: Option<String>,
    /// `--branded-name`.
    pub branded_name: Option<String>,
    /// `--out`: the run directory root.
    pub out: Option<String>,
    /// `--run-id`.
    pub run_id: Option<String>,
    /// `--dry-run`.
    pub dry_run: bool,
    /// `--json`.
    pub json: bool,
    /// `--model-root`.
    pub model_root: Option<String>,
    /// `--verify-existing` (not ported).
    pub verify_existing: Option<String>,
    /// Where cancel markers live; `None` reads `MTPLX_FORGE_CANCEL_DIR`, else
    /// `~/.mtplx/forge-cancel` (tests pass a scratch directory).
    pub cancel_dir: Option<PathBuf>,
}

/// What a command printed and its exit code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// Standard output.
    pub stdout: String,
    /// Exit code.
    pub code: i32,
}

/// `~` expanded from `$HOME`.
#[must_use]
pub fn expand_user(path: &str) -> PathBuf {
    if path == "~" {
        return std::env::var_os("HOME").map_or_else(|| PathBuf::from(path), PathBuf::from);
    }
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(path)
}

/// Make `path` absolute and resolve symlinks of its existing part, as
/// Python's `Path.resolve()` does.
#[must_use]
pub fn resolve(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().map_or_else(|_| path.to_path_buf(), |cwd| cwd.join(path))
    };
    if let Ok(real) = fs::canonicalize(&absolute) {
        return real;
    }
    let mut existing = absolute.clone();
    let mut rest = Vec::new();
    while !existing.exists() {
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_os_string());
                existing = parent.to_path_buf();
            }
            _ => return absolute,
        }
    }
    let mut out = fs::canonicalize(&existing).unwrap_or(existing);
    for name in rest.into_iter().rev() {
        out.push(name);
    }
    out
}

/// `atomic_write_json`: indent-2, sorted JSON plus a newline, written to a
/// temporary file and renamed into place.
///
/// # Errors
///
/// Fails when the file cannot be written.
pub fn atomic_write_json(path: &Path, payload: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = path.with_file_name(format!(".{name}.{}.{nanos}.tmp", std::process::id()));
    fs::write(&tmp, atomic_json_text(payload))?;
    fs::rename(&tmp, path)?;
    Ok(())
}

#[repr(C)]
struct Tm {
    sec: i32,
    min: i32,
    hour: i32,
    mday: i32,
    mon: i32,
    year: i32,
    wday: i32,
    yday: i32,
    isdst: i32,
    gmtoff: i64,
    zone: *const std::os::raw::c_char,
}

unsafe extern "C" {
    fn time(out: *mut i64) -> i64;
    fn localtime_r(clock: *const i64, result: *mut Tm) -> *mut Tm;
}

/// `datetime.now().astimezone().isoformat(timespec="seconds")`.
#[must_use]
pub fn now_iso() -> String {
    let mut tm = Tm {
        sec: 0,
        min: 0,
        hour: 0,
        mday: 1,
        mon: 0,
        year: 70,
        wday: 0,
        yday: 0,
        isdst: 0,
        gmtoff: 0,
        zone: std::ptr::null(),
    };
    // SAFETY: `time` writes nothing through a null pointer and returns the
    // clock; `localtime_r` fills the caller-owned `tm` for that clock and
    // keeps no reference to either argument.
    let filled = unsafe {
        let clock = time(std::ptr::null_mut());
        !localtime_r(&raw const clock, &raw mut tm).is_null()
    };
    if !filled {
        return "1970-01-01T00:00:00+00:00".to_string();
    }
    let sign = if tm.gmtoff < 0 { '-' } else { '+' };
    let offset = tm.gmtoff.abs();
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}{sign}{:02}:{:02}",
        tm.year + 1900,
        tm.mon + 1,
        tm.mday,
        tm.hour,
        tm.min,
        tm.sec,
        offset / 3600,
        (offset % 3600) / 60
    )
}

/// The cancel marker of a run (`_cancel_marker`), under `dir` when given.
#[must_use]
pub fn cancel_marker(run_id: &str, dir: Option<&Path>) -> PathBuf {
    let root = dir.map_or_else(
        || {
            let root = std::env::var("MTPLX_FORGE_CANCEL_DIR")
                .unwrap_or_else(|_| "~/.mtplx/forge-cancel".to_string());
            expand_user(&root)
        },
        Path::to_path_buf,
    );
    root.join(format!("{run_id}.json"))
}

fn cancelled(run_id: &str, dir: Option<&Path>) -> Result<()> {
    if cancel_marker(run_id, dir).exists() {
        return Err(ForgeError {
            message: "forge cancelled".into(),
            code: 130,
        });
    }
    Ok(())
}

/// `_default_model_root`.
///
/// # Errors
///
/// Fails on an empty `--model-root`.
pub fn default_model_root(model_root: Option<&str>) -> Result<PathBuf> {
    if let Some(root) = model_root {
        if root.trim().is_empty() {
            return Err(ForgeError::usage("model root cannot be empty"));
        }
        return Ok(expand_user(root));
    }
    for name in ["MTPLX_FORGE_MODEL_ROOT", "MTPLX_MODEL_DIR"] {
        if let Ok(value) = std::env::var(name)
            && !value.is_empty()
        {
            return Ok(expand_user(&value));
        }
    }
    let research = expand_user("~/Documents/MTPLX/models");
    if research.exists() {
        return Ok(research);
    }
    Ok(expand_user("~/.mtplx/models"))
}

/// `_sanitize_branded_name`.
#[must_use]
pub fn sanitize_branded_name(value: &str) -> String {
    let clean: String = value
        .trim()
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || matches!(ch, '.' | '_' | '-') {
                ch
            } else {
                '-'
            }
        })
        .collect();
    clean
        .trim_matches(|ch| matches!(ch, '.' | '-' | '_'))
        .to_string()
}

/// `_unique_model_dir`: an unused directory under the model root.
///
/// # Errors
///
/// Fails when the root cannot be created or every candidate is taken.
pub fn unique_model_dir(branded_name: &str, root: &Path) -> Result<PathBuf> {
    fs::create_dir_all(root).map_err(|error| {
        ForgeError::usage(format!(
            "model directory {} is unavailable: {error}",
            root.display()
        ))
    })?;
    let base = root.join(branded_name);
    if !base.exists() {
        return Ok(base);
    }
    for index in 1..10_000 {
        let candidate = root.join(format!("{branded_name}-{index}"));
        if !candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(ForgeError::new(format!(
        "could not allocate model directory for {branded_name}"
    )))
}

/// A run directory: `download.json`, `convert.json` and friends.
pub struct Run {
    /// The directory.
    pub dir: PathBuf,
}

impl Run {
    /// `_run_dir`: `out/run_id`, created.
    ///
    /// # Errors
    ///
    /// Fails on an empty run id or when the directory cannot be created.
    pub fn open(out: &str, run_id: &str) -> Result<Self> {
        if run_id.trim().is_empty() {
            return Err(ForgeError::usage("--run-id is required"));
        }
        let dir = resolve(&expand_user(out)).join(run_id);
        fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }

    /// `_write_download`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be written.
    pub fn download(
        &self,
        bytes: u64,
        total: Option<u64>,
        label: &str,
        finished: bool,
    ) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("bytes_on_disk".into(), json!(bytes));
        payload.insert("mb_per_s".into(), json!(0.0));
        payload.insert("finished".into(), json!(finished));
        if let Some(total) = total {
            payload.insert("total_bytes".into(), json!(total));
        }
        if !label.is_empty() {
            payload.insert("label".into(), json!(label));
        }
        atomic_write_json(&self.dir.join("download.json"), &Value::Object(payload))
    }

    /// `_write_progress`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be written.
    pub fn progress(&self, name: &str, progress: f64, label: &str, finished: bool) -> Result<()> {
        let mut payload = Map::new();
        payload.insert("progress".into(), json!(progress.clamp(0.0, 1.0)));
        payload.insert("finished".into(), json!(finished));
        if !label.is_empty() {
            payload.insert("label".into(), json!(label));
        }
        atomic_write_json(
            &self.dir.join(format!("{name}.json")),
            &Value::Object(payload),
        )
    }
}

fn repo_from_cache_dir(snapshot: &Path) -> Option<String> {
    if let Some(Value::String(recorded)) =
        crate::audit::read_source_marker(snapshot).and_then(|m| m.get("repo_id").cloned())
        && recorded.contains('/')
    {
        return Some(recorded);
    }
    let name = snapshot
        .parent()?
        .parent()?
        .file_name()?
        .to_string_lossy()
        .into_owned();
    let rest = name.strip_prefix("models--")?;
    let (org, repo) = rest.split_once("--")?;
    (!org.is_empty() && !repo.is_empty()).then(|| format!("{org}/{repo}"))
}

/// Refuse, before a real build opens its run directory, the requests the
/// Rust port cannot carry out: another recipe, or loaded-model verification.
fn refuse_request_gaps(args: &BuildArgs, recipe: &Value, verification: &str) -> Result<()> {
    if !is_quality(recipe) {
        let name = recipe
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("a custom recipe");
        return Err(ForgeError::usage(format!(
            "mtplx-rs forge builds the Optimized-Quality recipes only; build {name} with the Python forge (rust_port_gap:recipe)"
        )));
    }
    if verification != "streaming" {
        return Err(ForgeError::usage(
            "full-load verification loads the model, which mtplx-rs forge does not do yet; pass --verification streaming (rust_port_gap:full_load_verify)",
        ));
    }
    if args
        .verify_existing
        .as_deref()
        .is_some_and(|v| !v.trim().is_empty())
    {
        return Err(ForgeError::usage(
            "--verify-existing loads the model, which mtplx-rs forge does not do yet (rust_port_gap:full_load_verify)",
        ));
    }
    Ok(())
}

/// Refuse, before any pack is written, sources and settings the Rust port
/// does not build.
fn refuse_source_gaps(recipe: &Value, plan_meta: &Value, source: &Path) -> Result<()> {
    if plan_meta["body_dtype"].as_str() != Some("bf16") {
        return Err(ForgeError::usage(
            "mtplx-rs forge writes bf16 bodies only; fp16 bodies for M1/M2 hosts are not ported (rust_port_gap:fp16_body)",
        ));
    }
    if recipe.get("reuse_ngram_path").is_some_and(|v| !v.is_null()) {
        return Err(ForgeError::usage(
            "mtplx-rs forge does not reuse an n-gram sidecar yet (rust_port_gap:reuse_ngram)",
        ));
    }
    let config: Value = serde_json::from_str(&fs::read_to_string(source.join("config.json"))?)?;
    if config.get("vision_config").is_some_and(|v| !v.is_null()) {
        return Err(ForgeError::usage(
            "mtplx-rs forge does not graft vision towers yet; build this checkpoint with the Python forge (rust_port_gap:vision)",
        ));
    }
    Ok(())
}

/// The recipe's settings the lane writes into the pack's config.
struct Lane {
    params: RecipeParams,
    dtype: String,
    mode: String,
    qsa_8bit: bool,
    has_ngram: bool,
}

/// The recipe's module overrides, plus the QSA projections at Q8/g64 when
/// the recipe asks for them.
fn lane_overrides(recipe: &Value, qsa_8bit: bool) -> Result<Vec<body::Override>> {
    let mut overrides: Vec<Value> = recipe
        .get("module_overrides")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter(|o| o.is_object()).cloned().collect())
        .unwrap_or_default();
    if qsa_8bit {
        overrides.extend(
            QSA_PROJ_SUFFIXES
                .iter()
                .map(|s| json!({"suffix": s, "bits": 8, "group_size": 64})),
        );
    }
    parse_overrides(&overrides)
}

/// The source config patched for the pack: quantization, sidecars and the
/// recipe, keys sorted.
fn patched_config(
    source: &Value,
    quantization: Map<String, Value>,
    head_written: bool,
    recipe: &Value,
    lane: &Lane,
) -> Result<Value> {
    let mut config = source.clone();
    let object = config
        .as_object_mut()
        .ok_or_else(|| ForgeError::failed("config.json is not an object"))?;
    object.remove("model_file");
    if lane.has_ngram {
        object
            .entry("text_config")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .ok_or_else(|| ForgeError::failed("text_config is not an object"))?
            .insert("ngram_sidecar".into(), json!(true));
    }
    object.insert("quantization".into(), Value::Object(quantization.clone()));
    object.insert("quantization_config".into(), Value::Object(quantization));
    let mut extra = match object.get("mlx_lm_extra_tensors") {
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    };
    if lane.has_ngram {
        extra.insert("ngram_file".into(), json!(NGRAM_FILE));
    }
    if head_written {
        extra.insert("mtp_file".into(), json!(MTP_FILE));
    }
    object.insert("mlx_lm_extra_tensors".into(), Value::Object(extra));
    let params = &lane.params;
    let ngram = if lane.has_ngram {
        json!({"bits": params.ngram_bits, "group_size": params.ngram_group})
    } else {
        Value::Null
    };
    object.insert(
        "mtplx_recipe".into(),
        json!({
            "name": recipe.get("name").cloned().unwrap_or(Value::Null),
            "body_dtype": lane.dtype,
            "body_mode": lane.mode,
            "routed_mode": "affine",
            "base": {"bits": params.body_bits, "group_size": params.body_group, "mode": lane.mode},
            "ngram": ngram,
            "mtp": {"bits": params.mtp_bits, "group_size": params.mtp_group},
            "qsa_8bit": lane.qsa_8bit,
            "lane": "qwen4_exp",
        }),
    );
    let mut sorted: Vec<(String, Value)> = object.clone().into_iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Value::Object(sorted.into_iter().collect()))
}

/// `run_lane`: n-gram sidecar, trunk, MTP head and the config patch.
///
/// # Errors
///
/// Fails on any refusal of the conversion or a write failure.
pub fn run_lane(
    source_path: &Path,
    destination: &Path,
    recipe: &Value,
    run: &Run,
    shard_bytes: usize,
) -> Result<()> {
    let params = recipe_params(recipe)
        .map_err(|e| ForgeError::usage(format!("qwen4_exp lane failed: {}", e.message)))?;
    let dtype = body_dtype(recipe)?;
    let mode = resolve_body_mode(recipe, Some(params.body_bits), Some(params.body_group))?;
    validate_bf16_source(source_path).map_err(|e| {
        ForgeError::usage(format!(
            "qwen4_exp lane failed: {}",
            e.message
                .strip_prefix("forge failed: ")
                .unwrap_or(&e.message)
        ))
    })?;
    let qsa_8bit = recipe
        .get("qwen4_qsa_8bit")
        .is_some_and(|v| v.as_bool().unwrap_or(false));
    let source = crate::source::Source::open(source_path)?;
    let mut progress = |name: &str, fraction: f64, label: &str, finished: bool| {
        run.progress(name, fraction, label, finished)
    };
    let has_ngram = ngram_layer(&source.config)?.is_some();
    fs::create_dir_all(destination)?;
    if has_ngram {
        progress("convert", 0.0, "ngram_sidecar", false)?;
        ngram::write_sidecar(
            &source,
            destination,
            usize::try_from(params.ngram_bits).map_err(ForgeError::failed)?,
            usize::try_from(params.ngram_group).map_err(ForgeError::failed)?,
            &mut progress,
        )?;
    } else {
        eprintln!("[forge] no n-gram rows in this trunk: no table sidecar is written");
    }
    let overrides = lane_overrides(recipe, qsa_8bit)?;
    let (_, quantization) = body::convert(
        &source,
        destination,
        (params.body_bits, params.body_group),
        &overrides,
        shard_bytes,
        &mut progress,
    )?;
    progress("convert", 0.97, "extract_mtp", false)?;
    let head = mtp::write_sidecar(
        &source,
        destination,
        (params.mtp_bits, params.mtp_group),
        qsa_8bit,
        &head_overrides(recipe),
    )?;
    let lane = Lane {
        params,
        dtype,
        mode,
        qsa_8bit,
        has_ngram,
    };
    let config = patched_config(&source.config, quantization, head.written, recipe, &lane)?;
    fs::write(
        destination.join("config.json"),
        Dumps::indent(4).dumps(&config),
    )?;
    progress("convert", 1.0, "to_mlx", true)?;
    Ok(())
}

/// `forge build`.
///
/// # Errors
///
/// Fails with Python's message and exit code.
pub fn build(args: &BuildArgs) -> Result<Outcome> {
    build_with(args, SHARD_BYTES)
}

/// `--recipe`, `--dtype`, `--body-mode` and `--verification` read and checked
/// as `_cmd_build` does before it looks at the source: the recipe, whether it
/// is a Quality recipe, and the verification mode.
fn read_build_recipe(args: &BuildArgs) -> Result<(Value, bool, String)> {
    let mut recipe = read_recipe(args.recipe.as_deref().unwrap_or("{}"))?;
    if let Some(dtype) = args.dtype.as_deref().filter(|d| !d.is_empty()) {
        recipe["body_dtype"] = json!(dtype);
    }
    if let Some(mode) = args.body_mode.as_deref() {
        let lowered = mode.trim().to_lowercase();
        if !["auto", "hadamard", "affine"].contains(&lowered.as_str()) {
            return Err(ForgeError::usage(format!(
                "--body-mode must be auto, hadamard, or affine, got {}",
                crate::pyjson::py_repr_str(mode)
            )));
        }
        if mode == "hadamard" || mode == "affine" {
            recipe["body_mode"] = json!(mode);
        }
    }
    body_dtype(&recipe)?;
    if recipe
        .get("mtp_policy")
        .and_then(Value::as_str)
        .map(str::trim)
        == Some("requantize")
        && !args.allow_degraded_mtp
    {
        return Err(ForgeError::usage(
            "MTP policy 'requantize' degrades acceptance; pass --allow-degraded-mtp to confirm",
        ));
    }
    let quality = is_quality(&recipe);
    let verification = args
        .verification
        .clone()
        .unwrap_or_else(|| "full-load".to_string());
    if verification != "full-load" && verification != "streaming" {
        return Err(ForgeError::usage(format!(
            "Unknown verification mode: {verification}"
        )));
    }
    if quality {
        recipe_params(&recipe)?;
    } else if verification == "streaming" {
        return Err(ForgeError::usage(
            "--verification streaming currently requires an Optimized Quality recipe",
        ));
    }
    Ok((recipe, quality, verification))
}

/// The run directory and model root of a real build (`None` and the root
/// for a dry run), with `download.json` started.
fn open_run(args: &BuildArgs, branded_name: &str) -> Result<(Option<Run>, PathBuf)> {
    if args.dry_run {
        return Ok((None, default_model_root(args.model_root.as_deref())?));
    }
    let (Some(out), Some(run_id)) = (
        args.out.as_deref().filter(|o| !o.is_empty()),
        args.run_id.as_deref().filter(|r| !r.is_empty()),
    ) else {
        return Err(ForgeError::usage(
            "--out and --run-id are required unless --dry-run is set",
        ));
    };
    if branded_name.is_empty() {
        return Err(ForgeError::usage("--branded-name cannot be empty"));
    }
    let run = Run::open(out, run_id)?;
    let root = default_model_root(args.model_root.as_deref())?;
    run.download(0, None, "starting", false)?;
    Ok((Some(run), root))
}

/// Refuse a source the probe found unforgeable, with its diagnostic.
fn require_forgeable(probe: &Value) -> Result<()> {
    if probe["forgeable"].as_bool() == Some(true) {
        return Ok(());
    }
    let mut message = probe["message"]
        .as_str()
        .filter(|m| !m.is_empty())
        .unwrap_or("source is not forgeable")
        .to_string();
    let diagnostic = probe["diagnostic"].as_str().unwrap_or_default().trim();
    if !diagnostic.is_empty() && !message.contains(diagnostic) {
        message = format!("{message} ({diagnostic})");
    }
    Err(ForgeError::new(message))
}

const QUALITY_SOURCE_REFUSAL: &str = "The Quality preset requires an original BF16 qwen4_exp source; a quantized pack cannot be upgraded";

/// The source of a real build, prepared and identified.
struct Prepared {
    path: PathBuf,
    repo: Option<String>,
    identity: Value,
}

/// One real build after planning: the state `_cmd_build` carries from the
/// dry-run point to the stamp.
struct Forge<'a> {
    args: &'a BuildArgs,
    run: Run,
    recipe: Value,
    plan_meta: Value,
    probe: Value,
    branded_name: String,
    model_root: PathBuf,
}

impl Forge<'_> {
    fn cancelled(&self) -> Result<()> {
        cancelled(
            self.args.run_id.as_deref().unwrap_or_default(),
            self.args.cancel_dir.as_deref(),
        )
    }

    fn source_format(&self) -> &str {
        self.probe["source_format"].as_str().unwrap_or("unknown")
    }

    /// Check, record and identify the local source.
    fn prepare(&self) -> Result<Prepared> {
        self.cancelled()?;
        let (local, _) = normalize_source(&self.args.repo);
        let path = local.ok_or_else(|| {
            ForgeError::new("mtplx-rs forge builds from a local checkpoint directory")
        })?;
        refuse_source_gaps(&self.recipe, &self.plan_meta, &path)?;
        let size = directory_size_bytes(&path);
        let mut repo = if path
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|n| n == "snapshots")
        {
            repo_from_cache_dir(&path)
        } else {
            None
        };
        self.run.download(size, Some(size), "local source", true)?;
        self.cancelled()?;
        if self.source_format() != "bf16_native"
            || self.probe["recommended_backend"].as_str() != Some("qwen4_exp")
        {
            return Err(ForgeError::usage(QUALITY_SOURCE_REFUSAL));
        }
        validate_bf16_source(&path)?;
        let identity = source_identity(&path)?;
        if let Some(found) = identity["repo"].as_str().filter(|r| !r.is_empty()) {
            repo = Some(found.to_string());
        }
        atomic_write_json(&self.run.dir.join("source_manifest.json"), &identity)?;
        Ok(Prepared {
            path,
            repo,
            identity,
        })
    }

    /// Convert into a fresh model directory.
    fn convert(&self, source: &Prepared, shard_bytes: usize) -> Result<PathBuf> {
        let destination = unique_model_dir(&self.branded_name, &self.model_root)?;
        let meta = &self.plan_meta;
        let mode = meta["body_mode"].as_str().unwrap_or_default();
        eprintln!("[forge] source format: {}", self.source_format());
        eprintln!(
            "[forge] body mode: {mode} ({}, {}-bit g{}, {})",
            meta["body_mode_source"].as_str().unwrap_or_default(),
            meta["body_bits"],
            meta["body_group_size"],
            meta["body_dtype"].as_str().unwrap_or_default()
        );
        eprintln!(
            "[forge] converting with the MTPLX qwen4_exp lane (n-gram sidecar + streamed {mode} body + MTP head)"
        );
        run_lane(
            &source.path,
            &destination,
            &self.recipe,
            &self.run,
            shard_bytes,
        )?;
        self.cancelled()?;
        Ok(destination)
    }

    /// Checksum and audit the pack against the source.
    fn audit(&self, source: &Prepared, destination: &Path) -> Result<Value> {
        let mut checksums = std::collections::BTreeMap::new();
        for path in safetensors_files(destination)? {
            checksums.insert(
                path.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                checksum(&path)?,
            );
        }
        atomic_write_json(
            &self.run.dir.join("converted_checksums.json"),
            &json!(checksums),
        )?;
        let params: RecipeParams = recipe_params(&self.recipe)?;
        let audit = audit_pack(
            &source.path,
            destination,
            &self.recipe,
            &params,
            Some(&checksums),
        )?;
        self.run
            .progress("calibrate", 1.0, "native_mtp_source_audited", true)?;
        atomic_write_json(&self.run.dir.join("streaming_audit.json"), &audit)?;
        Ok(audit)
    }

    /// Stamp the pack's config and runtime metadata and the run's records.
    fn stamp(&self, source: Prepared, destination: &Path, audit: &Value) -> Result<Outcome> {
        let mut config: Value =
            serde_json::from_str(&fs::read_to_string(destination.join("config.json"))?)?;
        let metadata = quality_metadata(
            &source.identity,
            audit,
            self.recipe
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            &self.branded_name,
            &config,
            source.repo.as_deref().unwrap_or(&self.args.repo),
        );
        config["mtplx_quality"] = metadata.clone();
        atomic_write_json(&destination.join("config.json"), &config)?;
        let model_type = |value: &Value| {
            value
                .get("model_type")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_lowercase()
        };
        let family = if model_type(&config) == "qwen4_moe"
            || model_type(text_config(&config)) == "qwen4_moe_text"
        {
            "qwen4_moe"
        } else {
            "qwen4_exp"
        };
        let source_name = source
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let runtime = json!({
            "mtplx_version": MTPLX_VERSION,
            "arch_id": "qwen4-next",
            "model_family": family,
            "served_model_id": metadata["served_id"],
            "mtp_depth_max": 3,
            "recommended_profile": "turbo",
            "sampler": {"temperature": 1.0, "top_k": 20, "top_p": 0.95},
            "exactness_baseline": {"status": "pending_full_load", "streaming_audit": "streaming_audit.json"},
            "verified_on": {},
            "min_engine_version": metadata["min_engine_version"],
            "quality_pack": metadata,
            "verification": {"mode": "streaming", "status": "streaming-audited", "full_load_verified": false, "audit": "streaming_audit.json"},
            "forge_provenance": {
                "source_repo": source.repo.filter(|r| !r.is_empty()).unwrap_or(source_name),
                "source_sha": source.identity["revision"],
                "source_format": self.source_format(),
                "forge_recipe": self.recipe,
                "forged_at": now_iso(),
                "mtplx_version": MTPLX_VERSION,
                "forged_locally": true,
            },
        });
        atomic_write_json(&destination.join("streaming_audit.json"), audit)?;
        atomic_write_json(&destination.join("mtplx_runtime.json"), &runtime)?;
        atomic_write_json(
            &self.run.dir.join("brand.json"),
            &json!({"branded_name": self.branded_name, "runtime_metadata": runtime}),
        )?;
        let result =
            json!({"local_path": destination.to_string_lossy(), "runtime_metadata": runtime});
        atomic_write_json(&self.run.dir.join("forge.json"), &result)?;
        eprintln!(
            "[forge] streaming-audited: full-load serving verification still required; no verified stamp written"
        );
        let stdout = if self.args.json {
            atomic_json_text(&result)
        } else {
            String::new()
        };
        Ok(Outcome { stdout, code: 0 })
    }
}

/// `forge build` with a shard limit (tests use small shards).
///
/// # Errors
///
/// Fails with Python's message and exit code.
pub fn build_with(args: &BuildArgs, shard_bytes: usize) -> Result<Outcome> {
    let (recipe, quality, verification) = read_build_recipe(args)?;
    let branded_name = args
        .branded_name
        .as_deref()
        .map(sanitize_branded_name)
        .unwrap_or_default();
    if !args.dry_run {
        refuse_request_gaps(args, &recipe, &verification)?;
    }
    let (run, model_root) = open_run(args, &branded_name)?;
    let probe = probe_source(&args.repo);
    require_forgeable(&probe)?;
    let (recipe, plan_meta) = resolve_forge_recipe(
        &recipe,
        &probe,
        args.body_mode.as_deref(),
        args.dtype.as_deref(),
    )?;
    if quality {
        let format = probe["source_format"].as_str().unwrap_or("unknown");
        if !matches!(format, "bf16_native" | "hf_safetensors")
            || probe["recommended_backend"].as_str() != Some("qwen4_exp")
        {
            return Err(ForgeError::usage(QUALITY_SOURCE_REFUSAL));
        }
        recipe_params(&recipe).map_err(|e| ForgeError::failed(e.message))?;
    }
    let Some(run) = run else {
        let payload = dry_run_payload(
            &args.repo,
            &probe,
            &verification,
            &branded_name,
            &plan_meta,
            &recipe,
        );
        let stdout = if args.json {
            atomic_json_text(&payload)
        } else {
            format!("{}\n", format_dry_run_plan(&payload))
        };
        return Ok(Outcome { stdout, code: 0 });
    };
    let forge = Forge {
        args,
        run,
        recipe,
        plan_meta,
        probe,
        branded_name,
        model_root,
    };
    let source = forge.prepare()?;
    let destination = forge.convert(&source, shard_bytes)?;
    let audit = forge.audit(&source, &destination)?;
    forge.stamp(source, &destination, &audit)
}
