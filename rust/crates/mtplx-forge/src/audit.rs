//! The streaming audit (`mtplx/commands/forge_qwen4_audit.py`): headers
//! establish every stored precision, checksums cover every byte, and sampled
//! rows are compared with the source. It never constructs a model.
//!
//! The arithmetic follows `NumPy`'s: reference rows in float32, dequantized
//! codes as `code * scale + bias` in float32 (two roundings, no fused
//! multiply-add), differences in float64, so `max_abs_error` matches the
//! Python audit bit for bit.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::mtp::{MTP_FILE, MTP_NORM_SHIFT_SUFFIXES};
use crate::ngram::NGRAM_FILE;
use crate::pyjson::Dumps;
use crate::recipes::{QUALITY_RECIPE, QWEN4_QUALITY_RECIPE, RecipeParams, named_recipe};
use crate::tensor::{bf16_to_f32, f32_to_bf16};
use crate::tree::{ngram_layer, text_config};
use crate::{ForgeError, Result};

fn fail(message: impl Into<String>) -> ForgeError {
    ForgeError::failed(message.into())
}

fn item_bytes(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "BF16" | "F16" => 2,
        "F32" | "U32" | "I32" => 4,
        "I64" => 8,
        _ => return None,
    })
}

/// The sha256 of a file, hex.
///
/// # Errors
///
/// Fails when the file cannot be read.
pub fn checksum(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 8 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

/// Lower-case hex of `bytes`.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
    out
}

/// The `*.safetensors` files directly in `root`, sorted.
///
/// # Errors
///
/// Fails when the directory cannot be listed.
pub fn safetensors_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = fs::read_dir(root)?
        .filter_map(std::result::Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension().is_some_and(|ext| ext == "safetensors")
                && !path
                    .file_name()
                    .is_some_and(|name| name.to_string_lossy().starts_with('.'))
        })
        .collect();
    files.sort();
    Ok(files)
}

/// `verify_pack_checksums`: the pack's shards are exactly the manifest's, with
/// its sizes and digests.
///
/// # Errors
///
/// Fails, as Python words it, on any disagreement.
pub fn verify_pack_checksums(pack: &Path, expected: &Map<String, Value>) -> Result<()> {
    let files = safetensors_files(pack)?;
    let names: BTreeSet<String> = files
        .iter()
        .map(|path| {
            path.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    let wanted: BTreeSet<String> = expected.keys().cloned().collect();
    if expected.is_empty() || names != wanted {
        return Err(fail("Checksum manifest and pack shard inventory disagree"));
    }
    for path in files {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let entry = &expected[&name];
        if fs::metadata(&path)?.len() != entry["bytes"].as_u64().unwrap_or(u64::MAX)
            || Some(checksum(&path)?.as_str()) != entry["sha256"].as_str()
        {
            return Err(fail(format!(
                "Checksum mismatch before full-load verification: {name}"
            )));
        }
    }
    Ok(())
}

/// One tensor of an inventory.
#[derive(Clone, Debug)]
pub struct Stored {
    /// Its file.
    pub file: String,
    /// The dtype name.
    pub dtype: String,
    /// The shape.
    pub shape: Vec<usize>,
    /// Where the file's data starts.
    pub start: u64,
    /// Its data offsets.
    pub offsets: (u64, u64),
}

/// One file of an inventory.
#[derive(Clone, Debug)]
pub struct FileInfo {
    /// File bytes.
    pub bytes: u64,
    /// Tensor count.
    pub tensors: usize,
    /// `__metadata__`, or `{}`.
    pub metadata: Value,
}

/// `inventory(root)`: every tensor with validated extents, the index
/// resolving each one and nothing unindexed.
pub struct Inventory {
    /// Tensors, file by file in offset order.
    pub tensors: Vec<(String, Stored)>,
    /// Lookup by name.
    pub by_key: HashMap<String, usize>,
    /// Files, sorted.
    pub files: Vec<(String, FileInfo)>,
}

impl Inventory {
    /// The tensor named `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Stored> {
        self.by_key.get(key).map(|&i| &self.tensors[i].1)
    }
}

/// Inventory a checkpoint or pack directory.
///
/// # Errors
///
/// Fails, as Python words it, on any extent, index or header problem.
pub fn inventory(root: &Path) -> Result<Inventory> {
    let mut tensors: Vec<(String, Stored)> = Vec::new();
    let mut by_key: HashMap<String, usize> = HashMap::new();
    let mut files = Vec::new();
    for path in safetensors_files(root)? {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let mut file = File::open(&path)?;
        let mut size = [0u8; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        let mut text = vec![0u8; usize::try_from(size).map_err(ForgeError::failed)?];
        file.read_exact(&mut text)?;
        let header: Map<String, Value> = serde_json::from_slice(&text)?;
        let start = 8 + size;
        let mut entries: Vec<(&String, &Value)> = header
            .iter()
            .filter(|(key, _)| *key != "__metadata__")
            .collect();
        entries.sort_by_key(|(_, info)| info["data_offsets"][0].as_u64().unwrap_or(0));
        let mut end = 0u64;
        for (key, info) in &entries {
            let dtype = info["dtype"].as_str().unwrap_or_default().to_string();
            let shape: Option<Vec<usize>> = info["shape"].as_array().and_then(|dims| {
                dims.iter()
                    .map(|dim| dim.as_u64().and_then(|d| usize::try_from(d).ok()))
                    .collect()
            });
            let (Some(item), Some(shape)) = (item_bytes(&dtype), shape) else {
                return Err(fail(format!("Unsupported tensor header: {name}:{key}")));
            };
            let lo = info["data_offsets"][0].as_u64().unwrap_or(u64::MAX);
            let hi = info["data_offsets"][1].as_u64().unwrap_or(0);
            if lo != end
                || hi.checked_sub(lo) != Some((shape.iter().product::<usize>() * item) as u64)
            {
                return Err(fail(format!("Invalid tensor extent: {name}:{key}")));
            }
            if by_key.contains_key(*key) {
                return Err(fail(format!("Duplicate tensor: {key}")));
            }
            by_key.insert((*key).clone(), tensors.len());
            tensors.push((
                (*key).clone(),
                Stored {
                    file: name.clone(),
                    dtype,
                    shape,
                    start,
                    offsets: (lo, hi),
                },
            ));
            end = hi;
        }
        if start + end != fs::metadata(&path)?.len() {
            return Err(fail(format!("Truncated or trailing payload: {name}")));
        }
        files.push((
            name,
            FileInfo {
                bytes: start + end,
                tensors: entries.len(),
                metadata: header
                    .get("__metadata__")
                    .cloned()
                    .unwrap_or_else(|| json!({})),
            },
        ));
    }
    let index: Value = serde_json::from_str(&fs::read_to_string(
        root.join("model.safetensors.index.json"),
    )?)?;
    let index = index["weight_map"]
        .as_object()
        .ok_or_else(|| fail("index has no weight_map"))?;
    for (key, file) in index {
        match by_key.get(key) {
            Some(&i) if Some(tensors[i].1.file.as_str()) == file.as_str() => {}
            _ => return Err(fail(format!("Index does not resolve tensor: {key}"))),
        }
    }
    for (key, stored) in &tensors {
        if stored.file != NGRAM_FILE
            && stored.file != MTP_FILE
            && index.get(key).and_then(Value::as_str) != Some(stored.file.as_str())
        {
            return Err(fail(format!("Unindexed tensor: {key}")));
        }
    }
    if tensors.is_empty() {
        return Err(fail("No safetensors payload found"));
    }
    Ok(Inventory {
        tensors,
        by_key,
        files,
    })
}

/// `validate_bf16_source`: an unquantized BF16 checkpoint with an MTP head.
///
/// # Errors
///
/// Fails, as Python words it, on a quantized or non-BF16 source.
pub fn validate_bf16_source(source: &Path) -> Result<Inventory> {
    let config: Value = serde_json::from_str(&fs::read_to_string(source.join("config.json"))?)?;
    let truthy = |key: &str| match config.get(key) {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::Object(map)) => !map.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Bool(true)) => true,
    };
    if truthy("quantization") || truthy("quantization_config") {
        return Err(fail(
            "Quality requires an original BF16 checkpoint, not FP8 or a quantized pack",
        ));
    }
    let tensors = inventory(source)?;
    for (key, stored) in &tensors.tensors {
        if !matches!(stored.dtype.as_str(), "BF16" | "I64" | "I32") {
            return Err(fail(format!(
                "Quality source must be BF16 (integer buffers preserved): {key} is {}",
                stored.dtype
            )));
        }
    }
    if !tensors
        .tensors
        .iter()
        .any(|(key, _)| key.starts_with("mtp."))
    {
        return Err(fail("Quality source has no MTP head"));
    }
    Ok(tensors)
}

/// `tensor_class`: the precision class of a stored tensor.
///
/// # Errors
///
/// Fails closed on a tensor no class covers.
pub fn tensor_class(key: &str) -> Result<String> {
    if key.starts_with("vision_tower.") {
        return Ok("vision_tower".into());
    }
    if key.starts_with("ngram.") {
        return Ok("ngram_table".into());
    }
    let prefix = if key.starts_with("mtp.") { "mtp_" } else { "" };
    let with = |name: &str| Ok(format!("{prefix}{name}"));
    if key.contains("norm") {
        return with("norms");
    }
    if key.contains("hyper_connection") {
        return with("hyper_connections");
    }
    if key.contains(".ple.") {
        if [
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
        ]
        .iter()
        .any(|s| key.ends_with(s))
        {
            return Ok("ple_integer_buffers".into());
        }
        return Ok("ple_projections_and_conv".into());
    }
    if key.starts_with("mtp.fc_embedding.") || key.starts_with("mtp.fc_hidden.") {
        return Ok("mtp_fc".into());
    }
    if key.contains(".switch_mlp.") {
        return with("routed_experts");
    }
    if key.contains(".shared_expert.") {
        return with("shared_expert");
    }
    if key.contains(".mlp.gate.") || key.contains(".shared_expert_gate.") {
        return with("router");
    }
    if key.contains(".indexer.index_qk_proj.") {
        return with("qsa_indexer");
    }
    if key.contains(".self_attn.") {
        return with("attention");
    }
    if key.contains(".linear_attn.") {
        if key.contains(".conv1d.") {
            return Ok("gdn_conv".into());
        }
        if key.ends_with(".A_log") {
            return Ok("gdn_A_log".into());
        }
        if key.ends_with(".dt_bias") {
            return Ok("gdn_dt_bias".into());
        }
        return Ok("gdn_projections".into());
    }
    if key.contains(".embed_tokens.") {
        return Ok("embeddings".into());
    }
    if key.contains(".lm_head.") {
        return Ok("lm_head".into());
    }
    Err(fail(format!("Unclassified Flash-Next tensor: {key}")))
}

const BF16_CLASSES: [&str; 10] = [
    "vision_tower",
    "norms",
    "mtp_norms",
    "hyper_connections",
    "mtp_hyper_connections",
    "ple_projections_and_conv",
    "mtp_fc",
    "gdn_conv",
    "gdn_A_log",
    "gdn_dt_bias",
];

/// How a stored tensor is read back from the source (`source_layout`).
#[derive(Clone, Debug)]
enum SourceOp {
    Identity(String),
    Swapped(String),
    Packed { raw: String, half: usize, bmm: bool },
    Stack(BTreeMap<usize, String>),
    Table,
}

#[derive(Clone, Debug)]
struct SourceRef {
    op: SourceOp,
    shape: Vec<usize>,
}

fn source_layout(tensors: &Inventory, hidden: usize) -> BTreeMap<String, SourceRef> {
    let mut refs: BTreeMap<String, SourceRef> = BTreeMap::new();
    for (raw, stored) in &tensors.tensors {
        if raw.contains(".ngram_embedding.shard_") || raw.ends_with(".ngram_embedding.weight") {
            continue;
        }
        let key = if let Some(rest) = raw.strip_prefix("model.visual.") {
            format!("vision_tower.{rest}")
        } else if let Some(rest) = raw.strip_prefix("model.language_model.") {
            format!("language_model.model.{rest}")
        } else if raw == "lm_head.weight" {
            "language_model.lm_head.weight".to_string()
        } else if !["mtp.", "language_model.", "vision_tower."]
            .iter()
            .any(|p| raw.starts_with(p))
        {
            format!("language_model.{raw}")
        } else {
            raw.clone()
        };
        let shape = stored.shape.clone();
        if key.ends_with(".mlp.experts.gate_up_proj") && shape.len() == 3 {
            let prefix = key.split(".mlp.experts.").next().unwrap_or_default();
            let bmm = shape[1] == hidden;
            let logical = if bmm {
                vec![shape[0], shape[2] / 2, shape[1]]
            } else {
                vec![shape[0], shape[1] / 2, shape[2]]
            };
            for (half, proj) in ["gate", "up"].into_iter().enumerate() {
                refs.insert(
                    format!("{prefix}.mlp.switch_mlp.{proj}_proj.weight"),
                    SourceRef {
                        op: SourceOp::Packed {
                            raw: raw.clone(),
                            half,
                            bmm,
                        },
                        shape: logical.clone(),
                    },
                );
            }
        } else if key.ends_with(".mlp.experts.down_proj") && shape.len() == 3 {
            let bmm = shape[2] == hidden;
            refs.insert(
                key.replace("experts.down_proj", "switch_mlp.down_proj.weight"),
                if bmm {
                    SourceRef {
                        op: SourceOp::Swapped(raw.clone()),
                        shape: vec![shape[0], shape[2], shape[1]],
                    }
                } else {
                    SourceRef {
                        op: SourceOp::Identity(raw.clone()),
                        shape,
                    }
                },
            );
        } else if key.contains(".mlp.experts.") {
            let (prefix, rest) = key.split_once(".mlp.experts.").unwrap_or_default();
            let (expert, proj) = rest.split_once('.').unwrap_or_default();
            let dest = format!("{prefix}.mlp.switch_mlp.{proj}");
            let entry = refs.entry(dest).or_insert_with(|| {
                let mut stacked = vec![0];
                stacked.extend(&shape);
                SourceRef {
                    op: SourceOp::Stack(BTreeMap::new()),
                    shape: stacked,
                }
            });
            if let SourceOp::Stack(parts) = &mut entry.op {
                parts.insert(expert.parse().unwrap_or(usize::MAX), raw.clone());
            }
            entry.shape[0] += 1;
        } else if key.ends_with("ple.conv1d.weight")
            || (key.ends_with("linear_attn.conv1d.weight") && shape.last() != Some(&1))
        {
            refs.insert(
                key.replace("ple.conv1d.weight", "ple.conv_weight"),
                SourceRef {
                    op: SourceOp::Swapped(raw.clone()),
                    shape: vec![shape[0], shape[2], shape[1]],
                },
            );
        } else {
            refs.insert(
                key,
                SourceRef {
                    op: SourceOp::Identity(raw.clone()),
                    shape,
                },
            );
        }
    }
    refs
}

/// Memory maps of a directory's files, opened on first use.
struct Maps {
    root: PathBuf,
    maps: HashMap<String, Mmap>,
}

impl Maps {
    fn new(root: &Path) -> Self {
        Self {
            root: root.to_path_buf(),
            maps: HashMap::new(),
        }
    }

    fn file(&mut self, name: &str) -> Result<&Mmap> {
        if !self.maps.contains_key(name) {
            let file = File::open(self.root.join(name))?;
            // SAFETY: the file is opened read-only and the forge does not
            // modify a pack or source while it audits it.
            let map = unsafe { Mmap::map(&file)? };
            self.maps.insert(name.to_string(), map);
        }
        Ok(&self.maps[name])
    }

    /// Elements `start + step * i` (`i < len`) of a stored tensor, as raw
    /// little-endian words widened to `u64`.
    fn words(
        &mut self,
        stored: &Stored,
        start: usize,
        step: usize,
        len: usize,
    ) -> Result<Vec<u64>> {
        let item = item_bytes(&stored.dtype).ok_or_else(|| fail("bad dtype"))?;
        let base = usize::try_from(stored.start + stored.offsets.0).map_err(ForgeError::failed)?;
        let map = self.file(&stored.file)?;
        (0..len)
            .map(|i| {
                let at = base + (start + step * i) * item;
                let bytes = map
                    .get(at..at + item)
                    .ok_or_else(|| fail(format!("read past the end of {}", stored.file)))?;
                let mut word = [0u8; 8];
                word[..item].copy_from_slice(bytes);
                Ok(u64::from_le_bytes(word))
            })
            .collect()
    }
}

/// Row values: floats widened from their stored type, or integers.
#[derive(Clone, Debug)]
enum Row {
    Float(Vec<f32>),
    Int(Vec<i64>),
}

impl Row {
    fn decode(stored: &Stored, words: &[u64]) -> Result<Self> {
        Ok(match stored.dtype.as_str() {
            "BF16" => Self::Float(
                words
                    .iter()
                    .map(|&w| bf16_to_f32(u16::try_from(w).unwrap_or(0)))
                    .collect(),
            ),
            "F32" => Self::Float(
                words
                    .iter()
                    .map(|&w| f32::from_bits(u32::try_from(w).unwrap_or(0)))
                    .collect(),
            ),
            "I64" => Self::Int(
                words
                    .iter()
                    .map(|&w| i64::from_le_bytes(w.to_le_bytes()))
                    .collect(),
            ),
            "I32" => Self::Int(
                words
                    .iter()
                    .map(|&w| {
                        i64::from(i32::from_le_bytes(
                            u32::try_from(w).unwrap_or(0).to_le_bytes(),
                        ))
                    })
                    .collect(),
            ),
            other => return Err(fail(format!("cannot sample {other} rows"))),
        })
    }

    fn widened(&self) -> Vec<f64> {
        match self {
            Self::Float(values) => values.iter().map(|&v| f64::from(v)).collect(),
            Self::Int(values) => values.iter().map(|&v| i64_to_f64(v)).collect(),
        }
    }
}

fn i64_to_f64(value: i64) -> f64 {
    // NumPy's astype(float64): round to nearest.
    let text = value.to_string();
    text.parse().unwrap_or(0.0)
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut out = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        out[axis] = out[axis + 1] * shape[axis + 1];
    }
    out
}

/// The row at `index` (one index per leading axis) of a tensor stored
/// with `shape`: `(start, step, len)` in elements.
fn row_span(shape: &[usize], index: &[usize]) -> (usize, usize, usize) {
    let strides = strides(shape);
    let start = index.iter().zip(&strides).map(|(i, s)| i * s).sum();
    (start, 1, shape.last().copied().unwrap_or(1))
}

fn source_row(
    maps: &mut Maps,
    tensors: &Inventory,
    reference: &SourceRef,
    index: &[usize],
) -> Result<Row> {
    let stored_of = |raw: &str| {
        tensors
            .get(raw)
            .cloned()
            .ok_or_else(|| fail(format!("source has no tensor {raw}")))
    };
    let (stored, start, step, len) = match &reference.op {
        SourceOp::Identity(raw) => {
            let stored = stored_of(raw)?;
            let (start, step, len) = row_span(&stored.shape, index);
            (stored, start, step, len)
        }
        SourceOp::Swapped(raw) => {
            let stored = stored_of(raw)?;
            let s = strides(&stored.shape);
            (
                stored.clone(),
                index[0] * s[0] + index[1],
                s[1],
                stored.shape[1],
            )
        }
        SourceOp::Packed { raw, half, bmm } => {
            let stored = stored_of(raw)?;
            let width = reference.shape[1];
            let row = half * width + index[1];
            let s = strides(&stored.shape);
            if *bmm {
                (stored.clone(), index[0] * s[0] + row, s[1], stored.shape[1])
            } else {
                (
                    stored.clone(),
                    index[0] * s[0] + row * s[1],
                    1,
                    stored.shape[2],
                )
            }
        }
        SourceOp::Stack(parts) => {
            let raw = parts
                .get(&index[0])
                .ok_or_else(|| fail("stacked expert missing"))?;
            let stored = stored_of(raw)?;
            let (start, step, len) = row_span(&stored.shape, &index[1..]);
            (stored, start, step, len)
        }
        SourceOp::Table => return Err(fail("the n-gram table is sampled by shard")),
    };
    let words = maps.words(&stored, start, step, len)?;
    Row::decode(&stored, &words)
}

/// `_rows(shape)`: the first, middle and last row indices.
fn sample_rows(shape: &[usize]) -> Vec<Vec<usize>> {
    let lead = &shape[..shape.len().saturating_sub(1)];
    let count: usize = lead.iter().product();
    let picks: BTreeSet<usize> = [0, count / 2, count.saturating_sub(1)]
        .into_iter()
        .collect();
    picks
        .into_iter()
        .map(|mut flat| {
            let mut index = vec![0usize; lead.len()];
            for axis in (0..lead.len()).rev() {
                index[axis] = flat % lead[axis];
                flat /= lead[axis];
            }
            index
        })
        .collect()
}

fn max_f32(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

fn min_f32(values: &[f32]) -> f32 {
    values.iter().copied().fold(f32::INFINITY, f32::min)
}

/// `_check_rows`: compare stored rows against reference rows.
fn check_rows(
    maps: &mut Maps,
    pack: &Inventory,
    key: &str,
    rows: &[(Vec<usize>, Row)],
    quant: (usize, usize),
) -> Result<Value> {
    let (bits, group) = quant;
    let mut error = 0.0f64;
    let stored = pack
        .get(key)
        .cloned()
        .ok_or_else(|| fail(format!("pack has no tensor {key}")))?;
    for (index, reference) in rows {
        let (start, step, len) = row_span(&stored.shape, index);
        let words = maps.words(&stored, start, step, len)?;
        let (got, tolerance): (Vec<f64>, Option<Vec<f64>>) = if bits > 0 {
            let base = key.strip_suffix(".weight").unwrap_or(key);
            let scales_info = pack
                .get(&format!("{base}.scales"))
                .cloned()
                .ok_or_else(|| fail(format!("Missing BF16 affine parameters: {key}")))?;
            let biases_info = pack
                .get(&format!("{base}.biases"))
                .cloned()
                .ok_or_else(|| fail(format!("Missing BF16 affine parameters: {key}")))?;
            let (s_start, s_step, s_len) = row_span(&scales_info.shape, index);
            let scales: Vec<f32> = maps
                .words(&scales_info, s_start, s_step, s_len)?
                .into_iter()
                .map(|w| bf16_to_f32(u16::try_from(w).unwrap_or(0)))
                .collect();
            let biases: Vec<f32> = maps
                .words(&biases_info, s_start, s_step, s_len)?
                .into_iter()
                .map(|w| bf16_to_f32(u16::try_from(w).unwrap_or(0)))
                .collect();
            let mask = (1u64 << bits) - 1;
            let codes: Vec<u64> = words
                .iter()
                .flat_map(|&word| (0..32 / bits).map(move |k| (word >> (k * bits)) & mask))
                .collect();
            let got = codes
                .iter()
                .enumerate()
                .map(|(i, &code)| {
                    let code = f32::from(u16::try_from(code).unwrap_or(0));
                    let product = code * scales[i / group];
                    f64::from(product + biases[i / group])
                })
                .collect();
            let Row::Float(reference) = reference else {
                return Err(fail(format!("integer reference for quantized {key}")));
            };
            let levels = f32::from(u16::try_from(mask).unwrap_or(u16::MAX));
            let tolerance = reference
                .chunks(group)
                .flat_map(|chunk| {
                    let span = max_f32(chunk) - min_f32(chunk);
                    let magnitude = chunk
                        .iter()
                        .map(|v| v.abs())
                        .fold(f32::NEG_INFINITY, f32::max);
                    let step = span / levels + (2.0 * magnitude + span) / 128.0;
                    std::iter::repeat_n(f64::from(step + 1e-7_f32), chunk.len())
                })
                .collect();
            (got, Some(tolerance))
        } else {
            (Row::decode(&stored, &words)?.widened(), None)
        };
        let reference = reference.widened();
        if got.len() != reference.len() {
            return Err(fail(format!(
                "Source parity failed: {key} row {index:?}; row lengths differ"
            )));
        }
        let delta: Vec<f64> = got
            .iter()
            .zip(&reference)
            .map(|(g, r)| (g - r).abs())
            .collect();
        let worst = delta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let within = match &tolerance {
            Some(bound) => delta.iter().zip(bound).all(|(d, t)| d <= t),
            None => delta.iter().all(|d| *d <= 0.0),
        };
        if delta.iter().any(|d| !d.is_finite()) || !within {
            return Err(fail(format!(
                "Source parity failed: {key} row {index:?}; max error {}",
                crate::pyjson::float_repr(worst)
            )));
        }
        error = error.max(worst);
    }
    Ok(json!({
        "tensor": key,
        "rows": rows.iter().map(|(index, _)| index.clone()).collect::<Vec<_>>(),
        "max_abs_error": error,
    }))
}

/// Each primary tensor's `(bits, group)`; `(0, 0)` when not quantized.
type Rules = HashMap<String, (usize, usize)>;

/// One tensor class of the audit: its stored precision, tensors and bytes.
struct Class {
    name: String,
    precision: String,
    keys: Vec<String>,
    bytes: u64,
}

/// The source's n-gram table: its shards in order, else its combined
/// tensors, sorted.
fn ngram_table_keys(source: &Inventory) -> Vec<String> {
    let shard_number = |key: &str| -> usize {
        key.rsplit_once("shard_")
            .and_then(|(_, rest)| rest.split('.').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(usize::MAX)
    };
    let mut sharded: Vec<&String> = source
        .tensors
        .iter()
        .map(|(key, _)| key)
        .filter(|key| key.contains(".ngram_embedding.shard_"))
        .collect();
    sharded.sort_by_key(|key| shard_number(key));
    let mut combined: Vec<&String> = source
        .tensors
        .iter()
        .map(|(key, _)| key)
        .filter(|key| key.ends_with(".ngram_embedding.weight"))
        .collect();
    combined.sort();
    if sharded.is_empty() {
        combined
    } else {
        sharded
    }
    .into_iter()
    .cloned()
    .collect()
}

/// Add the pack's `ngram.weight` to the expected tensors and check the
/// sidecar header declares the fixed-M4 layout.
fn expect_ngram_table(
    refs: &mut BTreeMap<String, SourceRef>,
    table: &[String],
    source: &Inventory,
    pack: &Inventory,
    config: &Value,
) -> Result<()> {
    let Some(first) = table.first() else {
        if ngram_layer(config).map_err(|e| fail(e.message))?.is_some() {
            return Err(fail("Source has no n-gram table"));
        }
        return Ok(());
    };
    let rows: usize = table
        .iter()
        .map(|key| source.get(key).map_or(0, |s| s.shape[0]))
        .sum();
    let dim = source.get(first).map_or(0, |s| s.shape[1]);
    refs.insert(
        "ngram.weight".into(),
        SourceRef {
            op: SourceOp::Table,
            shape: vec![rows, dim],
        },
    );
    let meta = pack
        .files
        .iter()
        .find(|(name, _)| name == NGRAM_FILE)
        .map_or_else(|| json!({}), |(_, info)| info.metadata.clone());
    let read = |key: &str, default: i64| {
        meta.get(key).map_or(Some(default), |v| {
            v.as_str()
                .and_then(|t| t.trim().parse().ok())
                .or_else(|| v.as_i64())
        })
    };
    if (read("ngram_bits", 4), read("ngram_group_size", 32)) != (Some(4), Some(32)) {
        return Err(fail(
            "N-gram header must declare the fixed-M4 4-bit/g32 layout",
        ));
    }
    Ok(())
}

/// The stored precision of one primary tensor, its bytes with its affine
/// parameters, and its `(bits, group)` (`(0, 0)` when not quantized).
fn stored_precision(
    key: &str,
    shape: &[usize],
    pack: &Inventory,
) -> Result<(String, u64, (usize, usize))> {
    let stored = pack
        .get(key)
        .ok_or_else(|| fail("inventory lost a tensor"))?;
    let size = stored.offsets.1 - stored.offsets.0;
    if stored.dtype != "U32" {
        if stored.shape != shape {
            return Err(fail(format!("Source/output shape mismatch: {key}")));
        }
        return Ok((stored.dtype.clone(), size, (0, 0)));
    }
    let base = key.strip_suffix(".weight").unwrap_or(key);
    let (Some(scales), Some(biases)) = (
        pack.get(&format!("{base}.scales")),
        pack.get(&format!("{base}.biases")),
    ) else {
        return Err(fail(format!("Missing BF16 affine parameters: {key}")));
    };
    if scales.dtype != "BF16" || biases.dtype != "BF16" {
        return Err(fail(format!("Missing BF16 affine parameters: {key}")));
    }
    let width = *shape.last().unwrap_or(&0);
    let packed = stored.shape.last().copied().unwrap_or(0) * 32;
    let groups = scales.shape.last().copied().unwrap_or(0);
    let geometry_ok = width > 0
        && groups > 0
        && packed.is_multiple_of(width)
        && width.is_multiple_of(groups)
        && stored.shape[..stored.shape.len() - 1] == shape[..shape.len() - 1]
        && scales.shape[..scales.shape.len() - 1] == shape[..shape.len() - 1]
        && scales.shape == biases.shape;
    if !geometry_ok {
        return Err(fail(format!("Invalid affine geometry: {key}")));
    }
    let (bits, group) = (packed / width, width / groups);
    let size = size + (scales.offsets.1 - scales.offsets.0) + (biases.offsets.1 - biases.offsets.0);
    Ok((
        format!("Q{bits}/g{group} affine; BF16 scales and biases"),
        size,
        (bits, group),
    ))
}

/// The precision the Quality contract requires of a tensor class.
fn required_precision(class: &str) -> &'static str {
    if BF16_CLASSES.contains(&class) {
        "BF16"
    } else if class == "ple_integer_buffers" {
        "I64"
    } else if class == "ngram_table" {
        "Q4/g32 affine; BF16 scales and biases"
    } else {
        "Q8/g64 affine; BF16 scales and biases"
    }
}

/// Group the primary tensors into classes, checking each one's precision.
fn classify(
    primary: &BTreeSet<&String>,
    refs: &BTreeMap<String, SourceRef>,
    pack: &Inventory,
    quality: bool,
) -> Result<(Vec<Class>, Rules)> {
    let mut classes: Vec<Class> = Vec::new();
    let mut rules = HashMap::new();
    for key in primary {
        let class = tensor_class(key)?;
        let (precision, size, rule) = stored_precision(key, &refs[*key].shape, pack)?;
        rules.insert((*key).clone(), rule);
        let required = required_precision(&class);
        if quality && precision != required {
            return Err(fail(format!(
                "Quality precision mismatch: {key}: stored {precision}, required {required}"
            )));
        }
        match classes.iter_mut().find(|c| c.name == class) {
            Some(found) => {
                if found.precision != precision {
                    return Err(fail(format!("Mixed precision inside tensor class {class}")));
                }
                found.keys.push((*key).clone());
                found.bytes += size;
            }
            None => classes.push(Class {
                name: class,
                precision,
                keys: vec![(*key).clone()],
                bytes: size,
            }),
        }
    }
    for (key, _) in &pack.tensors {
        if key.ends_with(".scales") || key.ends_with(".biases") {
            let weight = format!(
                "{}.weight",
                key.rsplit_once('.').map_or(key.as_str(), |(b, _)| b)
            );
            if !primary.contains(&weight) {
                return Err(fail(format!("Orphan affine tensor: {key}")));
            }
        }
    }
    Ok((classes, rules))
}

/// The pack's sampled rows of the n-gram table: both edges of every shard.
fn sample_table(
    table: &[String],
    source: &Inventory,
    source_maps: &mut Maps,
    pack_maps: &mut Maps,
    pack: &Inventory,
    params: &RecipeParams,
) -> Result<Value> {
    let mut offset = 0usize;
    let mut rows = Vec::new();
    for raw in table {
        let stored = source
            .get(raw)
            .cloned()
            .ok_or_else(|| fail("table shard lost"))?;
        let count = stored.shape[0];
        let picks: BTreeSet<usize> = [0, count.saturating_sub(1)].into_iter().collect();
        for row in picks {
            let (start, step, len) = row_span(&stored.shape, &[row]);
            let words = source_maps.words(&stored, start, step, len)?;
            rows.push((vec![offset + row], Row::decode(&stored, &words)?));
        }
        offset += count;
    }
    check_rows(
        pack_maps,
        pack,
        "ngram.weight",
        &rows,
        (
            usize::try_from(params.ngram_bits).map_err(ForgeError::failed)?,
            usize::try_from(params.ngram_group).map_err(ForgeError::failed)?,
        ),
    )
}

/// Source rows of the first and last tensor of every class, against the pack.
fn sample_classes(
    classes: &[Class],
    audit: &Audit<'_>,
    source_maps: &mut Maps,
    pack_maps: &mut Maps,
) -> Result<Map<String, Value>> {
    let raw_hf = audit.source.tensors.iter().any(|(key, stored)| {
        key.starts_with("model.language_model.")
            || (key.ends_with("conv1d.weight") && stored.shape.last() != Some(&1))
    });
    let mut samples = Map::new();
    for class in classes {
        if class.name == "ngram_table" {
            let check = sample_table(
                audit.table,
                audit.source,
                source_maps,
                pack_maps,
                audit.pack,
                audit.params,
            )?;
            samples.insert(class.name.clone(), Value::Array(vec![check]));
            continue;
        }
        let mut checks = Vec::new();
        let picks: BTreeSet<&String> = [class.keys.first(), class.keys.last()]
            .into_iter()
            .flatten()
            .collect();
        for key in picks {
            let reference = &audit.refs[key.as_str()];
            let mut rows = Vec::new();
            for index in sample_rows(&reference.shape) {
                let mut value = source_row(source_maps, audit.source, reference, &index)?;
                if (raw_hf || key.starts_with("mtp."))
                    && reference.shape.len() == 1
                    && MTP_NORM_SHIFT_SUFFIXES.iter().any(|s| key.ends_with(s))
                    && let Row::Float(values) = &mut value
                {
                    for v in values.iter_mut() {
                        *v = bf16_to_f32(f32_to_bf16(*v + 1.0));
                    }
                }
                rows.push((index, value));
            }
            checks.push(check_rows(
                pack_maps,
                audit.pack,
                key,
                &rows,
                audit.rules[key.as_str()],
            )?);
        }
        samples.insert(class.name.clone(), Value::Array(checks));
    }
    Ok(samples)
}

/// What the sampling needs to know of the audit so far.
struct Audit<'a> {
    source: &'a Inventory,
    pack: &'a Inventory,
    refs: &'a BTreeMap<String, SourceRef>,
    rules: &'a Rules,
    table: &'a [String],
    params: &'a RecipeParams,
}

/// Every shard's size, tensors, metadata and SHA-256, checked against the
/// expected checksums when given.
fn file_report(
    pack: &Path,
    tensors: &Inventory,
    expected: Option<&BTreeMap<String, String>>,
) -> Result<Map<String, Value>> {
    let mut files = Map::new();
    for (name, info) in &tensors.files {
        let digest = checksum(&pack.join(name))?;
        if let Some(expected) = expected
            && expected.get(name) != Some(&digest)
        {
            return Err(fail(format!("Checksum mismatch: {name}")));
        }
        files.insert(
            name.clone(),
            json!({"bytes": info.bytes, "tensors": info.tensors, "metadata": info.metadata, "sha256": digest}),
        );
    }
    if let Some(expected) = expected {
        let names: BTreeSet<&String> = files.keys().collect();
        if expected.keys().collect::<BTreeSet<_>>() != names {
            return Err(fail("Checksum manifest and pack shard inventory disagree"));
        }
    }
    Ok(files)
}

/// `audit_pack`: audit a pack against its source with bounded memory.
///
/// # Errors
///
/// Fails, as Python words it, on any accounting, precision or parity
/// problem.
pub fn audit_pack(
    source: &Path,
    pack: &Path,
    recipe: &Value,
    params: &RecipeParams,
    expected: Option<&BTreeMap<String, String>>,
) -> Result<Value> {
    let source_tensors = validate_bf16_source(source)?;
    let tensors = inventory(pack)?;
    let config: Value = serde_json::from_str(&fs::read_to_string(source.join("config.json"))?)?;
    let hidden = text_config(&config)["hidden_size"]
        .as_u64()
        .and_then(|h| usize::try_from(h).ok())
        .ok_or_else(|| fail("config has no hidden_size"))?;
    let mut refs = source_layout(&source_tensors, hidden);
    let table = ngram_table_keys(&source_tensors);
    expect_ngram_table(&mut refs, &table, &source_tensors, &tensors, &config)?;
    let primary: BTreeSet<&String> = tensors
        .tensors
        .iter()
        .map(|(key, _)| key)
        .filter(|key| !key.ends_with(".scales") && !key.ends_with(".biases"))
        .collect();
    let wanted: BTreeSet<&String> = refs.keys().collect();
    if primary != wanted {
        let missing: Vec<&&String> = wanted.difference(&primary).take(8).collect();
        let extra: Vec<&&String> = primary.difference(&wanted).take(8).collect();
        return Err(fail(format!(
            "Tensor accounting failed: missing={}, extra={}",
            py_list(&missing),
            py_list(&extra)
        )));
    }
    let quality = matches!(
        recipe.get("name").and_then(Value::as_str),
        Some(QUALITY_RECIPE | QWEN4_QUALITY_RECIPE)
    );
    let (classes, rules) = classify(&primary, &refs, &tensors, quality)?;
    let audit = Audit {
        source: &source_tensors,
        pack: &tensors,
        refs: &refs,
        rules: &rules,
        table: &table,
        params,
    };
    let samples = sample_classes(
        &classes,
        &audit,
        &mut Maps::new(source),
        &mut Maps::new(pack),
    )?;
    let files = file_report(pack, &tensors, expected)?;
    let mut stored_precision = Map::new();
    let mut payload = 0u64;
    for class in classes {
        payload += class.bytes;
        stored_precision.insert(
            class.name,
            json!({"stored_precision": class.precision, "tensors": class.keys, "bytes": class.bytes}),
        );
    }
    Ok(json!({
        "passed": true,
        "method": "headers-sha256-source-samples",
        "files": files,
        "tensor_count": tensors.tensors.len(),
        "tensor_payload_bytes": payload,
        "stored_precision": stored_precision,
        "samples": samples,
        "sample_policy": "first/last tensor per class; first/middle/last row; every n-gram shard edge",
        "quantized_error_bound": "one quantization step + (2*group_absmax + group_range)/128 for BF16 rounding",
    }))
}

fn py_list(items: &[&&String]) -> String {
    let values: Vec<Value> = items.iter().map(|s| Value::String((**s).clone())).collect();
    Dumps::DEFAULT
        .dumps(&Value::Array(values))
        .replace('"', "'")
}

/// `read_source_marker`: `.mtplx-source.json`, when readable.
#[must_use]
pub fn read_source_marker(path: &Path) -> Option<Map<String, Value>> {
    let text = fs::read_to_string(path.join(".mtplx-source.json")).ok()?;
    match serde_json::from_str(&text).ok()? {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

/// `source_identity`: a Hub revision when known, else a content digest.
///
/// # Errors
///
/// Fails when a file cannot be hashed.
pub fn source_identity(source: &Path) -> Result<Value> {
    let marker = read_source_marker(source).unwrap_or_default();
    let mut files = Map::new();
    for path in safetensors_files(source)? {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        files.insert(name, Value::String(checksum(&path)?));
    }
    for name in ["config.json", "model.safetensors.index.json"] {
        files.insert(name.into(), Value::String(checksum(&source.join(name))?));
    }
    let text = Dumps::DEFAULT.sorted().dumps(&Value::Object(files.clone()));
    let digest = hex(&Sha256::digest(text.as_bytes()));
    let truthy_str = |value: Option<&Value>| match value {
        Some(Value::String(text)) if !text.is_empty() => Some(Value::String(text.clone())),
        Some(other @ (Value::Number(_) | Value::Array(_) | Value::Object(_))) => {
            Some(other.clone())
        }
        Some(Value::Bool(true)) => Some(Value::Bool(true)),
        _ => None,
    };
    let revision = truthy_str(marker.get("resolved_sha")).or_else(|| {
        let snapshots = source
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name == "snapshots");
        snapshots.then(|| {
            Value::String(
                source
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
            )
        })
    });
    Ok(json!({
        "repo": marker.get("repo_id").cloned().unwrap_or(Value::Null),
        "revision": revision.clone().unwrap_or_else(|| Value::String(format!("sha256:{digest}"))),
        "revision_kind": if revision.is_some() { "hub-commit" } else { "local-content-sha256" },
        "content_sha256": digest,
        "files": files,
    }))
}

fn slugify_served_id(name: &str, fallback: &str) -> String {
    let lower = name.trim().to_lowercase();
    let mut slug = String::new();
    let mut in_run = false;
    for ch in lower.chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '.' || ch == '-' {
            slug.push(ch);
            in_run = false;
        } else if !in_run {
            slug.push('-');
            in_run = true;
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        fallback.to_string()
    } else {
        slug
    }
}

fn is_qwen4_35b_identity(config: &Value, branded_name: &str, source_repo: &str) -> bool {
    let text = match config.get("text_config") {
        Some(Value::Object(map)) => Value::Object(map.clone()),
        _ => json!({}),
    };
    let model_type = |value: &Value| {
        value
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_lowercase()
    };
    if ["qwen4_moe", "qwen4_moe_text"].contains(&model_type(config).as_str())
        || ["qwen4_moe", "qwen4_moe_text"].contains(&model_type(&text).as_str())
    {
        return true;
    }
    let hints = format!("{branded_name} {source_repo}").to_lowercase();
    hints.contains("qwen4-35b") || hints.contains("qwen4_35b")
}

/// The Flash-Next Quality pack's `mtplx_quality` block.
fn flash_next_metadata(source: &Value, audit: &Value) -> Value {
    json!({
        "name": "Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
        "repo": "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Quality",
        "served_id": "mtplx-flash-next-optimized-quality",
        "min_engine_version": "2.12.0",
        "recipe": named_recipe(QUALITY_RECIPE),
        "source": source,
        "stored_precision": audit["stored_precision"],
        "tensor_payload_bytes": audit["tensor_payload_bytes"],
        "files": audit["files"],
        "ram_guidance": {
            "256 GB": "Fits at 128K with the n-gram table streamed from SSD (planning estimate; measure the final pack).",
            "192 GB": "Fits with the n-gram table streamed from SSD. Validate the context workload on this machine.",
            "128 GB": "Cannot load: body, MTP and vision alone are approximately 128.46 GiB.",
        },
        "performance": "Q8 weights transfer more bytes per parameter than the Speed pack, so bandwidth-limited decode is expected to be slower. Speed is unmeasured until the first run; no speed claim.",
        "license": {"id": "other", "name": "qwen-community-1.0", "file": "LICENSE"},
        "credits": {
            "base_model": "Qwen/Qwen3.8-Flash-Next",
            "engine": "MTPLX",
            "carried_from": "Youssofal/Qwen3.8-Flash-Next-MTPLX-Optimized-Speed",
            "upstream_card": "README-upstream-qwen.md",
        },
    })
}

/// The memory advice of a Qwen4 Quality pack.
fn qwen4_ram_guidance(is_35b: bool, audit: &Value) -> Value {
    if is_35b {
        return json!({
            "64 GB+": "Fits comfortably with the n-gram table streamed from SSD (body, MTP and vision are approximately 39.4 GiB).",
            "48 GB": "Fits at moderate context with the n-gram table streamed from SSD; validate long-context headroom on this machine.",
            "36 GB": "Cannot load: body, MTP and vision alone exceed 36 GB unified memory.",
        });
    }
    let total = audit["tensor_payload_bytes"].as_u64().unwrap_or(0);
    let ngram = audit["stored_precision"]["ngram_table"]["bytes"]
        .as_u64()
        .unwrap_or(0);
    let resident = gib(total.saturating_sub(ngram));
    json!({
        "estimate": format!(
            "Resident body, MTP and vision payload is approximately {resident:.2} GiB with any n-gram table streamed from SSD; validate memory headroom on this machine."
        ),
    })
}

/// `quality_metadata`: the `mtplx_quality` block of the pack's config.
#[must_use]
pub fn quality_metadata(
    source: &Value,
    audit: &Value,
    recipe_name: &str,
    branded_name: &str,
    config: &Value,
    source_repo: &str,
) -> Value {
    let recipe_name = match recipe_name.trim() {
        name @ (QUALITY_RECIPE | QWEN4_QUALITY_RECIPE) => name,
        _ => QUALITY_RECIPE,
    };
    let source_repo = if source_repo.trim().is_empty() {
        source["repo"]
            .as_str()
            .unwrap_or_default()
            .trim()
            .to_string()
    } else {
        source_repo.trim().to_string()
    };
    let is_35b = is_qwen4_35b_identity(config, branded_name, &source_repo);
    if recipe_name == QUALITY_RECIPE && !is_35b {
        return flash_next_metadata(source, audit);
    }
    let default_name = if is_35b {
        "Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    } else {
        "Qwen4-MTPLX-Optimized-Quality"
    };
    let resolved_name = match branded_name.trim() {
        "" => default_name.to_string(),
        name => name.to_string(),
    };
    let (served_id, repo) = if is_35b && resolved_name == "Qwen4-35B-A3B-MTPLX-Optimized-Quality" {
        (
            "mtplx-qwen4-35b-a3b-optimized-quality".to_string(),
            format!("Youssofal/{resolved_name}"),
        )
    } else {
        let fallback = if is_35b {
            "mtplx-qwen4-35b-a3b-optimized-quality"
        } else {
            "mtplx-qwen4-optimized-quality"
        };
        (
            slugify_served_id(&resolved_name, fallback),
            resolved_name.clone(),
        )
    };
    let base_model = if !source_repo.is_empty() {
        source_repo
    } else if is_35b {
        "Qwen/Qwen4-35B-A3B".to_string()
    } else {
        "Qwen4".to_string()
    };
    let ram_guidance = qwen4_ram_guidance(is_35b, audit);
    json!({
        "name": resolved_name,
        "repo": repo,
        "served_id": served_id,
        "min_engine_version": "2.12.0",
        "recipe": named_recipe(recipe_name),
        "source": source,
        "stored_precision": audit["stored_precision"],
        "tensor_payload_bytes": audit["tensor_payload_bytes"],
        "files": audit["files"],
        "ram_guidance": ram_guidance,
        "performance": "Q8 weights transfer more bytes per parameter than the Speed pack, so decode is expected to be slower. Speed is unmeasured until the first run; no speed claim.",
        "license": {"id": "other", "name": "qwen-community-1.0", "file": "LICENSE"},
        "credits": {"base_model": base_model, "engine": "MTPLX"},
    })
}

fn gib(bytes: u64) -> f64 {
    let text = bytes.to_string();
    text.parse::<f64>().unwrap_or(0.0) / 1_073_741_824.0
}
