//! Convert Python's cache-snapshot payload layout into Rust's session-bank
//! tensor layout.
//!
//! The live Qwen4 store encodes one `CacheSnapshot` per entry:
//!
//! - `cache_snapshot.states[i]` for every layer `i`:
//!   - a linear-attention layer is `[gdn_conv, gdn_state]` (or
//!     `[gdn_conv, gdn_state, ple_conv, ple_history]` when the layer carries
//!     PLE), and `meta_states[i]` is an empty string;
//!   - a QSA attention layer is `(keys, values, qsa_raw, qsa_pooled)` and
//!     `meta_states[i]` is `none`;
//! - `gdn_boundaries` holds interior recurrent-only checkpoints (attention
//!   layers `none`) at their token positions;
//! - `hidden` / `hidden_last` hold the trunk's last widened hidden row;
//! - `mtp_history_snapshot` holds the draft head's attention cache (one
//!   layer), and `boundary_aux_state[<pos>].block_draft_ring` the block
//!   drafter's context ring;
//! - every leaf is a `tensor` (one content-addressed blob) or `tensor_blocks`
//!   (consecutive blocks along axis 2, which may be reassembled).
//!
//! Rust's [`crate::Store`] expects:
//!
//! - one checkpoint per position: `C<pos>.L<i>.gdn_conv`,
//!   `C<pos>.L<i>.gdn_state`, `C<pos>.L<i>.ple_conv`,
//!   `C<pos>.L<i>.ple_history`, and `C<pos>.hidden`;
//! - trunk positional arrays at the entry's largest position: `P.L<i>.keys`,
//!   `P.L<i>.values`, `P.L<i>.qsa_raw`, `P.L<i>.qsa_pooled`;
//! - the head's positional arrays: `H.L0.*`;
//! - the drafter ring: `D.R<i>.keys` / `D.R<i>.values`.
//!
//! This module maps exactly those arrays. It does not map `logits`,
//! `reply_fold` snapshots or `pinned_preamble` metadata, which Rust's bank
//! has no fields for.

use std::collections::BTreeMap;

use serde_json::Value;

use super::{
    PYTHON_BLOCK_SIZE, PYTHON_CODEC_VERSION, PythonBlob, PythonEntry, PythonError,
    PythonImportOptions, PythonStore,
};
use crate::spans::RanPlan;
use crate::store::{Dtype, EntryMeta, TensorBytes, TokenAxis};

/// Rows per token-axis block in Rust's store (`ssd.rs`'s `BLOCK_ROWS`).
const RUST_BLOCK_ROWS: usize = PYTHON_BLOCK_SIZE;

fn invalid(message: impl Into<String>) -> PythonError {
    PythonError::Invalid(message.into())
}

fn incompatible(message: impl Into<String>) -> PythonError {
    PythonError::Incompatible(message.into())
}

/// The element width of a Python codec dtype name, including dtypes Rust's
/// store cannot represent (used for length validation and trimming).
fn python_dtype_size(name: &str) -> Option<usize> {
    Some(match name {
        "bool" | "uint8" | "int8" => 1,
        "uint16" | "int16" | "float16" | "bfloat16" => 2,
        "uint32" | "int32" | "float32" => 4,
        "uint64" | "int64" | "float64" => 8,
        _ => return None,
    })
}

/// Rust's disk dtype for a Python codec dtype name.
fn disk_dtype(name: &str) -> Result<Dtype, PythonError> {
    Ok(match name {
        "bool" => Dtype::Bool,
        "uint8" => Dtype::Uint8,
        "uint32" => Dtype::Uint32,
        "int32" => Dtype::Int32,
        "int64" => Dtype::Int64,
        "float16" => Dtype::Float16,
        "bfloat16" => Dtype::Bfloat16,
        "float32" => Dtype::Float32,
        other => {
            return Err(incompatible(format!(
                "dtype {other:?} has no Rust disk form"
            )));
        }
    })
}

fn product(values: &[usize]) -> Option<usize> {
    values
        .iter()
        .try_fold(1usize, |acc, &value| acc.checked_mul(value))
}

fn value_bytes(shape: &[usize], dtype: &str) -> Option<u64> {
    let elements = product(shape)?;
    let width = python_dtype_size(dtype)?;
    u64::try_from(elements.checked_mul(width)?).ok()
}

fn parse_usize(value: &Value, what: &str) -> Result<usize, PythonError> {
    value
        .as_u64()
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| invalid(format!("{what}: not a non-negative integer")))
}

fn parse_shape(value: &Value, what: &str) -> Result<Vec<usize>, PythonError> {
    let items = value
        .as_array()
        .ok_or_else(|| invalid(format!("{what}: shape is not an array")))?;
    items.iter().map(|item| parse_usize(item, what)).collect()
}

/// The `items` of an encoded tuple, list or dict node.
fn items_of(node: &Value) -> Option<&[Value]> {
    match node.get("kind").and_then(Value::as_str) {
        Some("tuple" | "list" | "dict") => node
            .get("items")
            .and_then(Value::as_array)
            .map(Vec::as_slice),
        _ => None,
    }
}

fn kind_of(node: &Value) -> Option<&str> {
    node.get("kind").and_then(Value::as_str)
}

/// One field of an encoded dict node (`{"kind":"dict","items":[[key,value],...]}`).
fn encoded_dict_get<'a>(node: &'a Value, key: &str) -> Option<&'a Value> {
    if kind_of(node) != Some("dict") {
        return None;
    }
    for pair in items_of(node)? {
        let pair = pair.as_array()?;
        if pair.len() != 2 {
            continue;
        }
        if pair[0].get("value").and_then(Value::as_str) == Some(key) {
            return Some(&pair[1]);
        }
    }
    None
}

fn encoded_dict_int(node: &Value, key: &str) -> Option<i64> {
    encoded_dict_get(node, key)?
        .get("value")
        .and_then(Value::as_i64)
}

fn encoded_dict_items<'a>(node: &'a Value, key: &str) -> Option<&'a [Value]> {
    let value = encoded_dict_get(node, key)?;
    if kind_of(value) == Some("none") {
        return Some(&[]);
    }
    items_of(value)
}

/// One block of a `tensor_blocks` leaf.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockLeaf {
    pub(crate) name: String,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) shape: Vec<usize>,
    pub(crate) nbytes: u64,
}

/// A tensor leaf of the codec: absent, one blob, or axis-2 blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TensorLeaf {
    None,
    Tensor {
        name: String,
        dtype: String,
        shape: Vec<usize>,
        nbytes: u64,
    },
    Blocks {
        dtype: String,
        shape: Vec<usize>,
        axis: usize,
        block_size: usize,
        blocks: Vec<BlockLeaf>,
        nbytes: u64,
    },
}

impl TensorLeaf {
    fn dtype(&self) -> Option<&str> {
        match self {
            Self::None => None,
            Self::Tensor { dtype, .. } | Self::Blocks { dtype, .. } => Some(dtype),
        }
    }

    fn shape(&self) -> Option<&[usize]> {
        match self {
            Self::None => None,
            Self::Tensor { shape, .. } | Self::Blocks { shape, .. } => Some(shape),
        }
    }

    fn rows(&self, axis: usize) -> Option<usize> {
        self.shape().and_then(|shape| shape.get(axis).copied())
    }

    fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }
}

fn require_leaf(leaf: &TensorLeaf, what: &str) -> Result<(), PythonError> {
    if leaf.is_none() {
        Err(incompatible(format!("{what} is none")))
    } else {
        Ok(())
    }
}

fn opt_leaf(leaf: TensorLeaf, what: &str) -> Result<Option<TensorLeaf>, PythonError> {
    match leaf {
        TensorLeaf::None => Ok(None),
        other => {
            require_leaf(&other, what)?;
            Ok(Some(other))
        }
    }
}

/// Parse an encoded tensor/tensor_blocks/none leaf, validating shapes,
/// block coverage and byte lengths.
pub(crate) fn parse_leaf(node: &Value, what: &str) -> Result<TensorLeaf, PythonError> {
    match kind_of(node) {
        Some("none") => Ok(TensorLeaf::None),
        Some("tensor") => {
            let name = node
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid(format!("{what}: tensor leaf has no name")))?
                .to_owned();
            let dtype = node
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid(format!("{what}: tensor {name} has no dtype")))?
                .to_owned();
            let shape = parse_shape(
                node.get("shape")
                    .ok_or_else(|| invalid(format!("{what}: tensor {name} has no shape")))?,
                what,
            )?;
            let nbytes = node
                .get("nbytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| invalid(format!("{what}: tensor {name} has no nbytes")))?;
            if python_dtype_size(&dtype).is_none() {
                return Err(incompatible(format!(
                    "{what}: tensor {name} has unknown dtype {dtype:?}"
                )));
            }
            let expected = value_bytes(&shape, &dtype)
                .ok_or_else(|| invalid(format!("{what}: tensor {name} shape overflows")))?;
            if expected != nbytes {
                return Err(invalid(format!(
                    "{what}: tensor {name} is {nbytes} bytes but shape {shape:?} {dtype} needs {expected}"
                )));
            }
            Ok(TensorLeaf::Tensor {
                name,
                dtype,
                shape,
                nbytes,
            })
        }
        Some("tensor_blocks") => {
            let dtype = node
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid(format!("{what}: tensor_blocks has no dtype")))?
                .to_owned();
            let shape = parse_shape(
                node.get("shape")
                    .ok_or_else(|| invalid(format!("{what}: tensor_blocks has no shape")))?,
                what,
            )?;
            let axis = node
                .get("axis")
                .map_or(Ok(2), |value| parse_usize(value, what))?;
            let block_size = node
                .get("block_size")
                .map_or(Ok(PYTHON_BLOCK_SIZE), |value| parse_usize(value, what))?;
            if python_dtype_size(&dtype).is_none() {
                return Err(incompatible(format!(
                    "{what}: tensor_blocks has unknown dtype {dtype:?}"
                )));
            }
            if axis >= shape.len() {
                return Err(invalid(format!(
                    "{what}: tensor_blocks axis {axis} of shape {shape:?}"
                )));
            }
            if block_size == 0 {
                return Err(invalid(format!("{what}: tensor_blocks block_size 0")));
            }
            let nbytes = node
                .get("nbytes")
                .and_then(Value::as_u64)
                .ok_or_else(|| invalid(format!("{what}: tensor_blocks has no nbytes")))?;
            let expected = value_bytes(&shape, &dtype)
                .ok_or_else(|| invalid(format!("{what}: tensor_blocks shape overflows")))?;
            if expected != nbytes {
                return Err(invalid(format!(
                    "{what}: tensor_blocks is {nbytes} bytes but shape {shape:?} {dtype} needs {expected}"
                )));
            }
            let raw_blocks = node
                .get("blocks")
                .and_then(Value::as_array)
                .ok_or_else(|| invalid(format!("{what}: tensor_blocks has no blocks")))?;
            let mut blocks = Vec::with_capacity(raw_blocks.len());
            let mut cursor = 0usize;
            let mut total = 0u64;
            for raw in raw_blocks {
                let block_what = format!("{what} block");
                let name = raw
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| invalid(format!("{block_what}: no name")))?
                    .to_owned();
                let start = raw
                    .get("start")
                    .map_or(Ok(cursor), |value| parse_usize(value, &block_what))?;
                let end = raw.get("end").map_or_else(
                    || {
                        let span = shape[axis].saturating_sub(start);
                        Ok((start + block_size.min(span)).min(shape[axis]))
                    },
                    |value| parse_usize(value, &block_what),
                )?;
                if start != cursor || end < start || end > shape[axis] {
                    return Err(invalid(format!(
                        "{block_what}: span {start}..{end} does not cover shape {shape:?} axis {axis} contiguously from {cursor}"
                    )));
                }
                let block_nbytes = raw
                    .get("nbytes")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| invalid(format!("{block_what}: no nbytes")))?;
                let block_shape = match raw.get("shape") {
                    Some(shape_value) => {
                        let block_shape = parse_shape(shape_value, &block_what)?;
                        if block_shape.len() != shape.len()
                            || block_shape.iter().zip(&shape).enumerate().any(
                                |(index, (dim, full))| {
                                    if index == axis {
                                        *dim != end - start
                                    } else {
                                        dim != full
                                    }
                                },
                            )
                        {
                            return Err(invalid(format!(
                                "{block_what}: shape {block_shape:?} does not fit {shape:?} axis {axis}"
                            )));
                        }
                        block_shape
                    }
                    None => {
                        let mut block_shape = shape.clone();
                        block_shape[axis] = end - start;
                        block_shape
                    }
                };
                let expected_block = value_bytes(&block_shape, &dtype)
                    .ok_or_else(|| invalid(format!("{block_what}: shape overflows")))?;
                if expected_block != block_nbytes {
                    return Err(invalid(format!(
                        "{block_what}: {block_nbytes} bytes but shape {block_shape:?} {dtype} needs {expected_block}"
                    )));
                }
                total = total
                    .checked_add(block_nbytes)
                    .ok_or_else(|| invalid(format!("{block_what}: byte total overflows")))?;
                blocks.push(BlockLeaf {
                    name,
                    start,
                    end,
                    shape: block_shape,
                    nbytes: block_nbytes,
                });
                cursor = end;
            }
            if cursor != shape[axis] {
                return Err(invalid(format!(
                    "{what}: tensor_blocks blocks cover {cursor} of {} rows",
                    shape[axis]
                )));
            }
            if total != nbytes {
                return Err(invalid(format!(
                    "{what}: block bytes sum to {total}, leaf says {nbytes}"
                )));
            }
            Ok(TensorLeaf::Blocks {
                dtype,
                shape,
                axis,
                block_size,
                blocks,
                nbytes,
            })
        }
        other => Err(invalid(format!(
            "{what}: unsupported tensor leaf kind {other:?}"
        ))),
    }
}

fn validate_leaf_descriptors(
    leaf: &TensorLeaf,
    blobs: &BTreeMap<String, PythonBlob>,
    what: &str,
) -> Result<(), PythonError> {
    match leaf {
        TensorLeaf::None => Ok(()),
        TensorLeaf::Tensor { name, nbytes, .. } => {
            let blob = blobs
                .get(name)
                .ok_or_else(|| invalid(format!("{what}: tensor {name} has no blob descriptor")))?;
            if blob.nbytes != *nbytes {
                return Err(invalid(format!(
                    "{what}: tensor {name} is {nbytes} bytes, blob descriptor says {}",
                    blob.nbytes
                )));
            }
            Ok(())
        }
        TensorLeaf::Blocks { blocks, nbytes, .. } => {
            let mut total = 0u64;
            for block in blocks {
                let blob = blobs.get(&block.name).ok_or_else(|| {
                    invalid(format!(
                        "{what}: block {} has no blob descriptor",
                        block.name
                    ))
                })?;
                if blob.nbytes != block.nbytes {
                    return Err(invalid(format!(
                        "{what}: block {} is {} bytes, blob descriptor says {}",
                        block.name, block.nbytes, blob.nbytes
                    )));
                }
                total = total
                    .checked_add(block.nbytes)
                    .ok_or_else(|| invalid(format!("{what}: block bytes overflow")))?;
            }
            if total != *nbytes {
                return Err(invalid(format!(
                    "{what}: block blobs sum to {total}, leaf says {nbytes}"
                )));
            }
            Ok(())
        }
    }
}

/// Validate that every tensor leaf reachable from `spec` names blobs whose
/// descriptors exist and agree on lengths, recursing through encoded trees.
pub(crate) fn validate_spec_tensors(
    spec: &Value,
    blobs: &BTreeMap<String, PythonBlob>,
) -> Result<(), PythonError> {
    fn walk(
        node: &Value,
        blobs: &BTreeMap<String, PythonBlob>,
        path: &str,
    ) -> Result<(), PythonError> {
        match node {
            Value::Object(map) => {
                if let Some(kind) = map.get("kind").and_then(Value::as_str) {
                    match kind {
                        "tensor" | "tensor_blocks" => {
                            let leaf = parse_leaf(node, path)?;
                            validate_leaf_descriptors(&leaf, blobs, path)?;
                        }
                        "tuple" | "list" => {
                            if let Some(items) = map.get("items").and_then(Value::as_array) {
                                for (index, item) in items.iter().enumerate() {
                                    walk(item, blobs, &format!("{path}[{index}]"))?;
                                }
                            }
                        }
                        "dict" => {
                            if let Some(items) = map.get("items").and_then(Value::as_array) {
                                for (index, pair) in items.iter().enumerate() {
                                    if let Some(pair) = pair.as_array() {
                                        for value in pair {
                                            walk(value, blobs, &format!("{path}.<{index}>"))?;
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                } else {
                    for (key, value) in map {
                        walk(value, blobs, &format!("{path}.{key}"))?;
                    }
                }
                Ok(())
            }
            Value::Array(items) => {
                for (index, item) in items.iter().enumerate() {
                    walk(item, blobs, &format!("{path}[{index}]"))?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    walk(spec, blobs, "$")
}

/// How many layers the payload's cache snapshot has and which kind each is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerKind {
    /// A QSA attention layer: keys, values, raw indexer keys, pooled blocks.
    Attention,
    /// A gated delta-rule layer, with PLE state when it carries a PLE block.
    Gdn { ple: bool },
}

#[derive(Debug, Clone)]
struct RecurrentLeaves {
    gdn_conv: TensorLeaf,
    gdn_state: TensorLeaf,
    ple: Option<(TensorLeaf, TensorLeaf)>,
}

#[derive(Debug, Clone)]
struct PositionalLeaves {
    keys: TensorLeaf,
    values: TensorLeaf,
    qsa_raw: Option<TensorLeaf>,
    qsa_pooled: Option<TensorLeaf>,
}

#[derive(Debug, Clone)]
struct CheckpointLeaves {
    layers: BTreeMap<usize, RecurrentLeaves>,
    hidden: Option<TensorLeaf>,
}

#[derive(Debug, Clone)]
struct HeadLeaves {
    layer: PositionalLeaves,
    /// Rows the Rust head snapshot should hold (`prefix_len - 1`).
    rows: usize,
}

#[derive(Debug, Clone)]
struct RingLeaves {
    layers: Vec<(TensorLeaf, TensorLeaf)>,
    /// Rows the Rust ring should hold (`prefix_len`).
    rows: usize,
}

/// Everything mapped from one payload, before any blob bytes are read.
struct Analysis {
    positional: BTreeMap<usize, PositionalLeaves>,
    checkpoints: BTreeMap<usize, CheckpointLeaves>,
    head: Option<HeadLeaves>,
    ring: Option<RingLeaves>,
    prompt_len: usize,
    /// What was deliberately left out (windowed head/ring) for reports.
    notes: Vec<String>,
}

fn parse_positional_state(state: &Value, what: &str) -> Result<PositionalLeaves, PythonError> {
    let items = items_of(state)
        .ok_or_else(|| incompatible(format!("{what}: attention state is not a tuple/list")))?;
    if items.len() != 4 {
        return Err(incompatible(format!(
            "{what}: attention state has {} leaves, expected 4 (keys, values, qsa_raw, qsa_pooled)",
            items.len()
        )));
    }
    let keys = parse_leaf(&items[0], &format!("{what}.keys"))?;
    let values = parse_leaf(&items[1], &format!("{what}.values"))?;
    require_leaf(&keys, &format!("{what}.keys"))?;
    require_leaf(&values, &format!("{what}.values"))?;
    let qsa_raw = opt_leaf(
        parse_leaf(&items[2], &format!("{what}.qsa_raw"))?,
        &format!("{what}.qsa_raw"),
    )?;
    let qsa_pooled = opt_leaf(
        parse_leaf(&items[3], &format!("{what}.qsa_pooled"))?,
        &format!("{what}.qsa_pooled"),
    )?;
    Ok(PositionalLeaves {
        keys,
        values,
        qsa_raw,
        qsa_pooled,
    })
}

fn parse_recurrent_state(
    state: &Value,
    ple: bool,
    what: &str,
) -> Result<RecurrentLeaves, PythonError> {
    let items = items_of(state).ok_or_else(|| {
        incompatible(format!(
            "{what}: linear-attention state is not a list/tuple"
        ))
    })?;
    let expected = if ple { 4 } else { 2 };
    if items.len() != expected {
        return Err(incompatible(format!(
            "{what}: linear-attention state has {} leaves, expected {expected}{}",
            items.len(),
            if ple { " (with PLE)" } else { "" }
        )));
    }
    let gdn_conv = parse_leaf(&items[0], &format!("{what}.gdn_conv"))?;
    let gdn_state = parse_leaf(&items[1], &format!("{what}.gdn_state"))?;
    require_leaf(&gdn_conv, &format!("{what}.gdn_conv"))?;
    require_leaf(&gdn_state, &format!("{what}.gdn_state"))?;
    let ple_leaves = if ple {
        let ple_conv = parse_leaf(&items[2], &format!("{what}.ple_conv"))?;
        let ple_history = parse_leaf(&items[3], &format!("{what}.ple_history"))?;
        require_leaf(&ple_conv, &format!("{what}.ple_conv"))?;
        require_leaf(&ple_history, &format!("{what}.ple_history"))?;
        Some((ple_conv, ple_history))
    } else {
        None
    };
    Ok(RecurrentLeaves {
        gdn_conv,
        gdn_state,
        ple: ple_leaves,
    })
}

fn analyze_entry(
    entry: &PythonEntry,
    options: &PythonImportOptions,
) -> Result<Analysis, PythonError> {
    entry.row.check_format()?;
    if entry.payload.codec_version != PYTHON_CODEC_VERSION {
        return Err(incompatible(format!(
            "codec_version {} (expected {PYTHON_CODEC_VERSION})",
            entry.payload.codec_version
        )));
    }
    let prompt_len = entry.row.prefix_len;
    if prompt_len == 0 {
        return Err(incompatible("entry has no prompt tokens"));
    }
    let spec = &entry.payload.spec;
    let cache = spec
        .get("cache_snapshot")
        .and_then(Value::as_object)
        .ok_or_else(|| incompatible("payload_spec.cache_snapshot is missing"))?;
    let states_node = cache
        .get("states")
        .ok_or_else(|| incompatible("cache_snapshot.states is missing"))?;
    let metas_node = cache
        .get("meta_states")
        .ok_or_else(|| incompatible("cache_snapshot.meta_states is missing"))?;
    let states = items_of(states_node)
        .ok_or_else(|| incompatible("cache_snapshot.states is not a tuple/list"))?;
    let metas = items_of(metas_node)
        .ok_or_else(|| incompatible("cache_snapshot.meta_states is not a tuple/list"))?;
    if states.len() != metas.len() {
        return Err(incompatible(format!(
            "cache_snapshot has {} states and {} meta_states",
            states.len(),
            metas.len()
        )));
    }
    if let Some(expected) = options.layers
        && states.len() != expected
    {
        return Err(incompatible(format!(
            "payload has {} layers, expected {expected}",
            states.len()
        )));
    }
    let mut layers = Vec::with_capacity(states.len());
    let mut positional = BTreeMap::new();
    let mut main_recurrent = BTreeMap::new();
    let mut saw_gdn = false;
    for (index, (state, meta)) in states.iter().zip(metas).enumerate() {
        let what = format!("cache_snapshot.states[{index}]");
        let meta_kind = kind_of(meta).unwrap_or("raw");
        if meta_kind == "none" {
            let leaves = parse_positional_state(state, &what)?;
            positional.insert(index, leaves);
            layers.push(LayerKind::Attention);
        } else {
            let leaves = match items_of(state) {
                Some(items) if items.len() == 4 => parse_recurrent_state(state, true, &what)?,
                Some(items) if items.len() == 2 => parse_recurrent_state(state, false, &what)?,
                _ => {
                    return Err(incompatible(format!(
                        "{what}: {meta_kind} state is not a 2- or 4-leaf list/tuple"
                    )));
                }
            };
            let ple = leaves.ple.is_some();
            main_recurrent.insert(index, leaves);
            layers.push(LayerKind::Gdn { ple });
            saw_gdn = true;
        }
    }
    if !saw_gdn {
        // The Qwen4 layout this converter targets is hybrid. An all-attention
        // payload has no recurrent checkpoint Rust can restore.
        return Err(incompatible(
            "payload has no linear-attention layers; only hybrid cache snapshots are convertible",
        ));
    }
    let main_hidden = match spec.get("hidden") {
        Some(node) => opt_leaf(parse_leaf(node, "payload_spec.hidden")?, "hidden")?,
        None => None,
    };
    let mut checkpoints: BTreeMap<usize, CheckpointLeaves> = BTreeMap::new();
    checkpoints.insert(
        prompt_len,
        CheckpointLeaves {
            layers: main_recurrent,
            hidden: main_hidden,
        },
    );

    // Interior recurrent boundaries, all at or below the prompt end.
    let boundaries = match spec.get("gdn_boundaries") {
        None | Some(Value::Null) => &[][..],
        Some(Value::Array(items)) => items.as_slice(),
        Some(_) => return Err(incompatible("payload_spec.gdn_boundaries is not an array")),
    };
    for (index, record) in boundaries.iter().enumerate() {
        let what = format!("gdn_boundaries[{index}]");
        let object = record
            .as_object()
            .ok_or_else(|| invalid(format!("{what} is not an object")))?;
        let tokens = object
            .get("tokens")
            .and_then(Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| invalid(format!("{what}.tokens is not an integer")))?;
        if tokens == 0 || tokens > prompt_len {
            return Err(incompatible(format!(
                "{what}: boundary at {tokens} outside 1..={prompt_len}"
            )));
        }
        let state_node = object
            .get("states")
            .ok_or_else(|| invalid(format!("{what}.states is missing")))?;
        let state_items = items_of(state_node)
            .ok_or_else(|| invalid(format!("{what}.states is not a tuple/list")))?;
        if state_items.len() != layers.len() {
            return Err(incompatible(format!(
                "{what}: {} layer states, expected {}",
                state_items.len(),
                layers.len()
            )));
        }
        let hidden = match object.get("hidden_last") {
            Some(node) => opt_leaf(
                parse_leaf(node, &format!("{what}.hidden_last"))?,
                "hidden_last",
            )?,
            None => None,
        };
        if tokens == prompt_len {
            // The main snapshot is the complete state at this position; use
            // its hidden row when it has one, else the boundary's.
            if let Some(checkpoint) = checkpoints.get_mut(&prompt_len)
                && checkpoint.hidden.is_none()
            {
                checkpoint.hidden = hidden;
            }
            continue;
        }
        let mut recurrent = BTreeMap::new();
        for (layer_index, layer) in layers.iter().enumerate() {
            let layer_what = format!("{what}.states[{layer_index}]");
            match layer {
                LayerKind::Attention => {
                    let leaf = parse_leaf(&state_items[layer_index], &layer_what)?;
                    if !leaf.is_none() {
                        return Err(incompatible(format!(
                            "{layer_what}: attention layer has a recurrent boundary state"
                        )));
                    }
                }
                LayerKind::Gdn { ple } => {
                    let leaves =
                        parse_recurrent_state(&state_items[layer_index], *ple, &layer_what)?;
                    recurrent.insert(layer_index, leaves);
                }
            }
        }
        checkpoints.entry(tokens).or_insert(CheckpointLeaves {
            layers: recurrent,
            hidden,
        });
    }

    // Positional rows must cover the largest checkpoint (the prompt end).
    let ratio = options.indexer_ratio;
    let pooled_rows = if ratio > 0 { prompt_len / ratio } else { 0 };
    for (layer_index, leaves) in &positional {
        let what = format!("cache_snapshot.states[{layer_index}]");
        for (field, leaf, axis, expected) in [
            ("keys", &leaves.keys, 2, prompt_len),
            ("values", &leaves.values, 2, prompt_len),
        ] {
            let rows = leaf
                .rows(axis)
                .ok_or_else(|| incompatible(format!("{what}.{field}: no axis {axis}")))?;
            if rows != expected {
                return Err(incompatible(format!(
                    "{what}.{field}: {rows} rows, expected {expected}"
                )));
            }
        }
        if let Some(raw) = &leaves.qsa_raw {
            let rows = raw
                .rows(1)
                .ok_or_else(|| incompatible(format!("{what}.qsa_raw: no axis 1")))?;
            if rows != prompt_len {
                return Err(incompatible(format!(
                    "{what}.qsa_raw: {rows} rows, expected {prompt_len}"
                )));
            }
        }
        if let Some(pooled) = &leaves.qsa_pooled {
            let rows = pooled
                .rows(1)
                .ok_or_else(|| incompatible(format!("{what}.qsa_pooled: no axis 1")))?;
            if ratio > 0 && rows != pooled_rows {
                return Err(incompatible(format!(
                    "{what}.qsa_pooled: {rows} rows, expected {pooled_rows} (ratio {ratio})"
                )));
            }
        }
    }

    // The MTP head's attention cache: full history, one layer, rows prefix_len-1.
    let mut notes = Vec::new();
    let head = analyze_head(spec, prompt_len, ratio, options, &mut notes)?;
    let ring = analyze_ring(spec, prompt_len, options, &mut notes)?;
    notes.sort();
    notes.dedup();

    Ok(Analysis {
        positional,
        checkpoints,
        head,
        ring,
        prompt_len,
        notes,
    })
}

fn analyze_head(
    spec: &Value,
    prompt_len: usize,
    ratio: usize,
    options: &PythonImportOptions,
    notes: &mut Vec<String>,
) -> Result<Option<HeadLeaves>, PythonError> {
    let snapshot = match spec.get("mtp_history_snapshot") {
        None | Some(Value::Null) => return Ok(None),
        Some(node) => node,
    };
    if snapshot.get("kind").and_then(Value::as_str) == Some("none") {
        return Ok(None);
    }
    let object = snapshot
        .as_object()
        .ok_or_else(|| incompatible("payload_spec.mtp_history_snapshot is not an object"))?;
    let states = object
        .get("states")
        .ok_or_else(|| incompatible("mtp_history_snapshot.states is missing"))?;
    let state_items = items_of(states)
        .ok_or_else(|| incompatible("mtp_history_snapshot.states is not a tuple/list"))?;
    if state_items.len() != 1 {
        return Err(incompatible(format!(
            "mtp_history_snapshot has {} layers; Rust's head snapshot expects 1",
            state_items.len()
        )));
    }
    let layer = parse_positional_state(&state_items[0], "mtp_history_snapshot.states[0]")?;
    let expected_rows = prompt_len.saturating_sub(1);
    let head_rows = layer
        .keys
        .rows(2)
        .ok_or_else(|| incompatible("mtp_history_snapshot keys: no axis 2"))?;
    for (field, leaf) in [("keys", &layer.keys), ("values", &layer.values)] {
        let rows = leaf
            .rows(2)
            .ok_or_else(|| incompatible(format!("mtp_history_snapshot.{field}: no axis 2")))?;
        if rows != head_rows {
            return Err(incompatible(format!(
                "mtp_history_snapshot.{field}: {rows} rows, keys have {head_rows}"
            )));
        }
        if rows < expected_rows {
            if options.allow_windowed_head {
                notes.push(format!("head_windowed_skipped:{rows}<{expected_rows}"));
                return Ok(None);
            }
            return Err(incompatible(format!(
                "head_windowed: {rows} rows, expected {expected_rows} (Python's MTP attention window has no Rust equivalent; allow_windowed_head imports without the head)"
            )));
        }
    }
    if let Some(raw) = &layer.qsa_raw {
        let rows = raw
            .rows(1)
            .ok_or_else(|| incompatible("mtp_history_snapshot.qsa_raw: no axis 1"))?;
        if rows < expected_rows {
            if options.allow_windowed_head {
                notes.push(format!("head_windowed_skipped:{rows}<{expected_rows}"));
                return Ok(None);
            }
            return Err(incompatible(format!(
                "head_windowed: qsa_raw has {rows} rows, expected {expected_rows}"
            )));
        }
    }
    if let Some(pooled) = &layer.qsa_pooled {
        let expected_pooled = if ratio > 0 { expected_rows / ratio } else { 0 };
        let rows = pooled
            .rows(1)
            .ok_or_else(|| incompatible("mtp_history_snapshot.qsa_pooled: no axis 1"))?;
        if rows < expected_pooled {
            if options.allow_windowed_head {
                notes.push(format!("head_windowed_skipped:{rows}<{expected_pooled}"));
                return Ok(None);
            }
            return Err(incompatible(format!(
                "head_windowed: qsa_pooled has {rows} rows, expected {expected_pooled}"
            )));
        }
    }
    Ok(Some(HeadLeaves {
        layer,
        rows: expected_rows,
    }))
}

fn analyze_ring(
    spec: &Value,
    prompt_len: usize,
    options: &PythonImportOptions,
    notes: &mut Vec<String>,
) -> Result<Option<RingLeaves>, PythonError> {
    let Some(aux) = spec.get("boundary_aux_state") else {
        return Ok(None);
    };
    if aux.is_null() {
        return Ok(None);
    }
    let Some(aux_object) = aux.as_object() else {
        return Err(incompatible(
            "payload_spec.boundary_aux_state is not an object",
        ));
    };
    let mut best: Option<(usize, Vec<(TensorLeaf, TensorLeaf)>)> = None;
    let mut windowed: Option<String> = None;
    for (position, state) in aux_object {
        let Some(ring) = encoded_dict_get(state, "block_draft_ring") else {
            continue;
        };
        if kind_of(ring) == Some("none") {
            continue;
        }
        let end = encoded_dict_int(ring, "end")
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| {
                invalid(format!(
                    "boundary_aux_state[{position}].block_draft_ring.end"
                ))
            })?;
        let start = encoded_dict_int(ring, "start").map_or(Ok(0), |value| {
            usize::try_from(value).map_err(|_| {
                invalid(format!(
                    "boundary_aux_state[{position}].block_draft_ring.start"
                ))
            })
        })?;
        let window = encoded_dict_int(ring, "window").unwrap_or(0).max(0) as usize;
        let _ = window;
        let num_layers = encoded_dict_int(ring, "num_layers")
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| {
                invalid(format!(
                    "boundary_aux_state[{position}].block_draft_ring.num_layers"
                ))
            })?;
        let keys = encoded_dict_items(ring, "keys").ok_or_else(|| {
            invalid(format!(
                "boundary_aux_state[{position}].block_draft_ring.keys"
            ))
        })?;
        let values = encoded_dict_items(ring, "values").ok_or_else(|| {
            invalid(format!(
                "boundary_aux_state[{position}].block_draft_ring.values"
            ))
        })?;
        if keys.len() != values.len() || keys.len() != num_layers || num_layers == 0 {
            return Err(incompatible(format!(
                "boundary_aux_state[{position}]: ring has {num_layers} layers, {} keys, {} values",
                keys.len(),
                values.len()
            )));
        }
        let mut layers = Vec::with_capacity(num_layers);
        let mut ring_rows: Option<usize> = None;
        for index in 0..num_layers {
            let what = format!("boundary_aux_state[{position}].block_draft_ring[{index}]");
            let layer_keys = parse_leaf(&keys[index], &format!("{what}.keys"))?;
            let layer_values = parse_leaf(&values[index], &format!("{what}.values"))?;
            require_leaf(&layer_keys, &format!("{what}.keys"))?;
            require_leaf(&layer_values, &format!("{what}.values"))?;
            for (field, leaf) in [("keys", &layer_keys), ("values", &layer_values)] {
                let rows = leaf
                    .rows(2)
                    .ok_or_else(|| incompatible(format!("{what}.{field}: no axis 2")))?;
                if rows != end.saturating_sub(start) {
                    // Python's ContextRing keeps the tail window (`end - start`
                    // rows); a full ring with `start = 0` has `end` rows.
                    if start == 0 || rows > end.saturating_sub(start) {
                        return Err(incompatible(format!(
                            "{what}.{field}: {rows} rows, ring start {start} end {end}"
                        )));
                    }
                }
                match ring_rows {
                    None => ring_rows = Some(rows),
                    Some(previous) if previous != rows => {
                        return Err(incompatible(format!(
                            "{what}.{field}: {rows} rows, earlier ring layers have {previous}"
                        )));
                    }
                    Some(_) => {}
                }
            }
            layers.push((layer_keys, layer_values));
        }
        let rows = ring_rows.unwrap_or(0);
        if start != 0 || rows != end {
            // Rust's DraftRing stores positions 0..end; Python's ContextRing
            // keeps only the last `window` positions once end passes it. A
            // windowed ring cannot be placed at positions 0..end without
            // inventing rows, so leave it out (block lanes restore cold or
            // from Rust-native entries).
            if options.require_ring {
                windowed.get_or_insert_with(|| {
                    format!("ring_windowed: start {start}, end {end}, {rows} rows")
                });
            } else {
                notes.push(format!(
                    "ring_windowed_skipped:start={start},end={end},rows={rows}"
                ));
            }
            continue;
        }
        if end >= prompt_len {
            if let Some(expected) = options.ring_layers
                && num_layers != expected
            {
                notes.push(format!(
                    "ring_layers_mismatch_skipped:{num_layers}!={expected}"
                ));
                continue;
            }
            let replace = best.as_ref().is_none_or(|(best_end, _)| end > *best_end);
            if replace {
                best = Some((end, layers));
            }
        }
    }
    let Some((_end, layers)) = best else {
        if options.require_ring {
            return Err(incompatible(windowed.unwrap_or_else(|| {
                "no drafter ring covers the entry's prompt length".to_owned()
            })));
        }
        return Ok(None);
    };
    if let Some(expected) = options.ring_layers
        && layers.len() != expected
    {
        return Err(incompatible(format!(
            "drafter ring has {} layers, expected {expected}",
            layers.len()
        )));
    }
    Ok(Some(RingLeaves {
        layers,
        rows: prompt_len,
    }))
}

/// Slice `bytes` (row-major, `shape`) along `axis` down to `rows` entries.
fn slice_axis_bytes(
    bytes: &[u8],
    shape: &[usize],
    dtype: &str,
    axis: usize,
    rows: usize,
) -> Result<Vec<u8>, PythonError> {
    let width = python_dtype_size(dtype)
        .ok_or_else(|| incompatible(format!("dtype {dtype:?} has no width")))?;
    let axis_len = *shape
        .get(axis)
        .ok_or_else(|| incompatible(format!("shape {shape:?} has no axis {axis}")))?;
    if rows > axis_len {
        return Err(incompatible(format!(
            "cannot keep {rows} rows of an axis with {axis_len}"
        )));
    }
    let outer = product(&shape[..axis]).ok_or_else(|| invalid("shape overflows"))?;
    let inner_rows = product(&shape[axis + 1..]).ok_or_else(|| invalid("shape overflows"))?;
    let row_bytes = inner_rows
        .checked_mul(width)
        .ok_or_else(|| invalid("row width overflows"))?;
    let take = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("slice width overflows"))?;
    let stride = axis_len
        .checked_mul(row_bytes)
        .ok_or_else(|| invalid("axis width overflows"))?;
    let mut out = Vec::with_capacity(outer.saturating_mul(take));
    for position in 0..outer {
        let start = position
            .checked_mul(stride)
            .ok_or_else(|| invalid("slice offset overflows"))?;
        let end = start
            .checked_add(take)
            .ok_or_else(|| invalid("slice end overflows"))?;
        let part = bytes
            .get(start..end)
            .ok_or_else(|| invalid(format!("bytes shorter than shape {shape:?}")))?;
        out.extend_from_slice(part);
    }
    Ok(out)
}

/// Read a leaf's bytes, optionally keeping only the first `rows` along
/// `keep_axis` (used for a trimmed head or ring). Returns the bytes and the
/// effective shape.
fn read_leaf(
    store: &PythonStore,
    entry: &PythonEntry,
    leaf: &TensorLeaf,
    keep: Option<(usize, usize)>,
    what: &str,
) -> Result<(Vec<u8>, Vec<usize>), PythonError> {
    let read_blob = |name: &str| -> Result<Vec<u8>, PythonError> {
        let blob = entry
            .payload
            .blobs
            .get(name)
            .ok_or_else(|| invalid(format!("{what}: blob {name} has no descriptor")))?;
        store.read_blob(blob)
    };
    match leaf {
        TensorLeaf::None => Err(incompatible(format!("{what} is none"))),
        TensorLeaf::Tensor {
            name,
            dtype,
            shape,
            nbytes,
        } => {
            let bytes = read_blob(name)?;
            if bytes.len() as u64 != *nbytes {
                return Err(invalid(format!(
                    "{what}: tensor {name} has {} bytes, expected {nbytes}",
                    bytes.len()
                )));
            }
            match keep {
                Some((axis, rows)) if shape.get(axis).copied().unwrap_or(0) > rows => {
                    let sliced = slice_axis_bytes(&bytes, shape, dtype, axis, rows)?;
                    let mut new_shape = shape.clone();
                    new_shape[axis] = rows;
                    Ok((sliced, new_shape))
                }
                Some((axis, rows)) if shape.get(axis).copied().unwrap_or(0) < rows => {
                    Err(incompatible(format!(
                        "{what}: {rows} rows requested, tensor has {} on axis {axis}",
                        shape.get(axis).copied().unwrap_or(0)
                    )))
                }
                _ => Ok((bytes, shape.clone())),
            }
        }
        TensorLeaf::Blocks {
            dtype,
            shape,
            axis,
            blocks,
            nbytes,
            block_size: _,
        } => {
            let width = python_dtype_size(dtype)
                .ok_or_else(|| incompatible(format!("{what}: unknown dtype {dtype:?}")))?;
            let axis_len = shape[*axis];
            let rows = match keep {
                Some((keep_axis, rows)) if keep_axis == *axis => rows,
                Some(_) => {
                    return Err(internal_incompatible(format!(
                        "{what}: trimming an axis other than blocks' axis {axis}"
                    )));
                }
                None => axis_len,
            };
            if rows > axis_len {
                return Err(incompatible(format!(
                    "{what}: {rows} rows requested, blocks cover {axis_len}"
                )));
            }
            let mut target_shape = shape.clone();
            target_shape[*axis] = rows;
            let total = value_bytes(&target_shape, dtype)
                .ok_or_else(|| invalid(format!("{what}: shape overflows")))?;
            let mut out =
                vec![0u8; usize::try_from(total).map_err(|_| invalid("entry too large"))?];
            let outer = product(&shape[..*axis]).ok_or_else(|| invalid("shape overflows"))?;
            let inner_elements =
                product(&shape[*axis + 1..]).ok_or_else(|| invalid("shape overflows"))?;
            let inner_bytes = inner_elements
                .checked_mul(width)
                .ok_or_else(|| invalid("row width overflows"))?;
            let mut covered = 0usize;
            let mut read_bytes = 0u64;
            for block in blocks {
                if block.start >= rows {
                    continue;
                }
                if block.start != covered {
                    return Err(invalid(format!(
                        "{what}: block starts at {}, expected {covered}",
                        block.start
                    )));
                }
                let block_end = block.end.min(rows);
                let block_rows = block_end - block.start;
                let bytes = read_blob(&block.name)?;
                if bytes.len() as u64 != block.nbytes {
                    return Err(invalid(format!(
                        "{what}: block {} has {} bytes, expected {}",
                        block.name,
                        bytes.len(),
                        block.nbytes
                    )));
                }
                read_bytes = read_bytes
                    .checked_add(block.nbytes)
                    .ok_or_else(|| invalid("block bytes overflow"))?;
                let effective = if block_rows == block.end - block.start {
                    bytes
                } else {
                    slice_axis_bytes(&bytes, &block.shape, dtype, *axis, block_rows)?
                };
                let block_width = block_rows
                    .checked_mul(inner_bytes)
                    .ok_or_else(|| invalid("block width overflows"))?;
                if effective.len() < outer.saturating_mul(block_width) {
                    return Err(invalid(format!(
                        "{what}: block {} is shorter than its shape",
                        block.name
                    )));
                }
                for position in 0..outer {
                    let source = position * block_width;
                    let destination = (position * rows + block.start)
                        .checked_mul(inner_bytes)
                        .ok_or_else(|| invalid("destination offset overflows"))?;
                    let destination_end = destination
                        .checked_add(block_width)
                        .ok_or_else(|| invalid("destination end overflows"))?;
                    let part = effective
                        .get(source..source + block_width)
                        .ok_or_else(|| invalid("block source overflows"))?;
                    out.get_mut(destination..destination_end)
                        .ok_or_else(|| invalid("target buffer overflows"))?
                        .copy_from_slice(part);
                }
                covered = block_end;
            }
            if covered != rows {
                return Err(invalid(format!(
                    "{what}: blocks cover {covered} of {rows} rows"
                )));
            }
            if rows == axis_len && read_bytes != *nbytes {
                return Err(invalid(format!(
                    "{what}: blocks read {read_bytes} bytes, leaf says {nbytes}"
                )));
            }
            Ok((out, target_shape))
        }
    }
}

fn internal_incompatible(message: String) -> PythonError {
    PythonError::Incompatible(message)
}

fn tensor_for(
    store: &PythonStore,
    entry: &PythonEntry,
    name: &str,
    leaf: &TensorLeaf,
    token_axis: Option<(usize, usize)>,
    keep: Option<(usize, usize)>,
) -> Result<TensorBytes, PythonError> {
    let dtype_name = leaf
        .dtype()
        .ok_or_else(|| incompatible(format!("{name}: leaf has no dtype")))?;
    let dtype = disk_dtype(dtype_name)?;
    let (bytes, shape) = read_leaf(store, entry, leaf, keep, name)?;
    let expected_len = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .and_then(|elements| elements.checked_mul(dtype.size()))
        .ok_or_else(|| invalid(format!("{name}: shape {shape:?} overflows")))?;
    if bytes.len() != expected_len {
        return Err(invalid(format!(
            "{name}: {} bytes for shape {shape:?} {dtype:?} (expected {expected_len})",
            bytes.len()
        )));
    }
    Ok(TensorBytes {
        name: name.to_owned(),
        dtype,
        shape,
        token_axis: token_axis.map(|(axis, block_rows)| TokenAxis { axis, block_rows }),
        bytes,
    })
}

/// One converted entry, ready for [`crate::Store::put`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertedEntry {
    /// Rust's entry metadata (identity, tokens, checkpoints and plans).
    pub meta: EntryMeta,
    /// The Rust-layout tensors (`C<pos>.`, `P.`, `H.`, `D.` names).
    pub tensors: Vec<TensorBytes>,
    /// Prompt length (the largest checkpoint).
    pub prefix_len: usize,
    /// Checkpoint positions, ascending.
    pub checkpoints: Vec<usize>,
    /// Whether a full MTP head snapshot was converted.
    pub has_head: bool,
    /// Whether a drafter ring covering the prompt was converted.
    pub has_ring: bool,
    /// Checkpoints that carry a hidden row.
    pub hidden_checkpoints: Vec<usize>,
    /// What was deliberately left out (for example a windowed head or ring).
    pub notes: Vec<String>,
}

/// Convert one validated Python entry into Rust's store layout, reading and
/// digest-verifying the blob bytes the layout uses.
///
/// # Errors
///
/// [`PythonError::Incompatible`] when the entry is well-formed but not
/// convertible under `options` (codec version, layer shapes, windowed head,
/// missing ring); [`PythonError::Invalid`]/[`PythonError::Checksum`]/[`PythonError::Io`]
/// for corruption.
pub fn convert_entry(
    store: &PythonStore,
    entry: &PythonEntry,
    options: &PythonImportOptions,
) -> Result<ConvertedEntry, PythonError> {
    let analysis = analyze_entry(entry, options)?;
    let mut tensors = Vec::new();
    let mut hidden_checkpoints = Vec::new();

    for (&position, checkpoint) in &analysis.checkpoints {
        for (&layer, leaves) in &checkpoint.layers {
            let prefix = format!("C{position}.L{layer}");
            tensors.push(tensor_for(
                store,
                entry,
                &format!("{prefix}.gdn_conv"),
                &leaves.gdn_conv,
                None,
                None,
            )?);
            tensors.push(tensor_for(
                store,
                entry,
                &format!("{prefix}.gdn_state"),
                &leaves.gdn_state,
                None,
                None,
            )?);
            if let Some((ple_conv, ple_history)) = &leaves.ple {
                tensors.push(tensor_for(
                    store,
                    entry,
                    &format!("{prefix}.ple_conv"),
                    ple_conv,
                    None,
                    None,
                )?);
                tensors.push(tensor_for(
                    store,
                    entry,
                    &format!("{prefix}.ple_history"),
                    ple_history,
                    None,
                    None,
                )?);
            }
        }
        if let Some(hidden) = &checkpoint.hidden {
            tensors.push(tensor_for(
                store,
                entry,
                &format!("C{position}.hidden"),
                hidden,
                None,
                None,
            )?);
            hidden_checkpoints.push(position);
        }
    }

    for (&layer, leaves) in &analysis.positional {
        let prefix = format!("P.L{layer}");
        tensors.push(tensor_for(
            store,
            entry,
            &format!("{prefix}.keys"),
            &leaves.keys,
            Some((2, RUST_BLOCK_ROWS)),
            None,
        )?);
        tensors.push(tensor_for(
            store,
            entry,
            &format!("{prefix}.values"),
            &leaves.values,
            Some((2, RUST_BLOCK_ROWS)),
            None,
        )?);
        if let Some(raw) = &leaves.qsa_raw {
            tensors.push(tensor_for(
                store,
                entry,
                &format!("{prefix}.qsa_raw"),
                raw,
                Some((1, RUST_BLOCK_ROWS)),
                None,
            )?);
        }
        if let Some(pooled) = &leaves.qsa_pooled {
            tensors.push(tensor_for(
                store,
                entry,
                &format!("{prefix}.qsa_pooled"),
                pooled,
                Some((1, RUST_BLOCK_ROWS)),
                None,
            )?);
        }
    }

    if let Some(head) = &analysis.head {
        let prefix = "H.L0";
        let keep = Some((2, head.rows));
        tensors.push(tensor_for(
            store,
            entry,
            &format!("{prefix}.keys"),
            &head.layer.keys,
            Some((2, RUST_BLOCK_ROWS)),
            keep,
        )?);
        tensors.push(tensor_for(
            store,
            entry,
            &format!("{prefix}.values"),
            &head.layer.values,
            Some((2, RUST_BLOCK_ROWS)),
            keep,
        )?);
        if let Some(raw) = &head.layer.qsa_raw {
            tensors.push(tensor_for(
                store,
                entry,
                &format!("{prefix}.qsa_raw"),
                raw,
                Some((1, RUST_BLOCK_ROWS)),
                Some((1, head.rows)),
            )?);
        }
        if let Some(pooled) = &head.layer.qsa_pooled {
            let pooled_rows = if options.indexer_ratio > 0 {
                head.rows / options.indexer_ratio
            } else {
                0
            };
            tensors.push(tensor_for(
                store,
                entry,
                &format!("{prefix}.qsa_pooled"),
                pooled,
                Some((1, RUST_BLOCK_ROWS)),
                Some((1, pooled_rows)),
            )?);
        }
    }

    if let Some(ring) = &analysis.ring {
        for (index, (keys, values)) in ring.layers.iter().enumerate() {
            let keep = Some((2, ring.rows));
            tensors.push(tensor_for(
                store,
                entry,
                &format!("D.R{index}.keys"),
                keys,
                Some((2, RUST_BLOCK_ROWS)),
                keep,
            )?);
            tensors.push(tensor_for(
                store,
                entry,
                &format!("D.R{index}.values"),
                values,
                Some((2, RUST_BLOCK_ROWS)),
                keep,
            )?);
        }
    }

    let positions: Vec<usize> = analysis.checkpoints.keys().copied().collect();
    let plans = if options.prefill_plan == RanPlan::default() {
        Vec::new()
    } else {
        positions
            .iter()
            .map(|&position| (position, options.prefill_plan))
            .collect()
    };
    let meta = EntryMeta {
        tokens: entry.row.tokens.clone(),
        prompt_len: entry.row.prefix_len,
        checkpoints: positions.clone(),
        inexact: Vec::new(),
        plans,
        identity: options.target_identity(),
        session_id: entry.row.session_id.clone(),
    };
    Ok(ConvertedEntry {
        meta,
        tensors,
        prefix_len: analysis.prompt_len,
        checkpoints: positions,
        has_head: analysis.head.is_some(),
        has_ring: analysis.ring.is_some(),
        hidden_checkpoints,
        notes: analysis.notes,
    })
}

/// Validate one entry's layout and options without reading blobs (used by
/// [`PythonStore::validate_all`]).
pub(crate) fn analyze_entry_for_scan(
    entry: &PythonEntry,
    options: &PythonImportOptions,
) -> Result<Vec<String>, PythonError> {
    analyze_entry(entry, options).map(|analysis| analysis.notes)
}
