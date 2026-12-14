//! The trunk conversion (`forge_qwen4_exp.convert_body`): sanitize the source
//! names and layouts as `Model.sanitize` does, decide each module's
//! quantization as the Quality rule does, and write the shards and index
//! `mx.save_safetensors` writes, one tensor at a time.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::pyjson::Dumps;
use crate::safetensors::{Dtype, Tensor, write_mlx_with};
use crate::source::{Located, Source};
use crate::tensor::{quantize, shift_norm, split_half, stack, swap_axes};
use crate::tree::{Param, body_params, text_config};
use crate::{ForgeError, Result};

/// `Model._HF_NORM_SHIFT_SUFFIXES`: 1-D norms stored zero-centred upstream.
pub const NORM_SHIFT_SUFFIXES: [&str; 8] = [
    ".q_norm.weight",
    ".k_norm.weight",
    ".q_layernorm.weight",
    ".k_layernorm.weight",
    ".hc_norm.weight",
    ".norm_key.weight",
    ".norm_query.weight",
    ".norm_conv.weight",
];

/// `QSA_PROJ_SUFFIXES`.
pub const QSA_PROJ_SUFFIXES: [&str; 4] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
];

const KEEP_BF16: [&str; 6] = [
    "input_mix_weight_down",
    "input_mix_weight_up",
    "block_inject_weight",
    "ple.key_proj",
    "ple.value_proj",
    "ngram_embedding",
];

const EIGHT_BIT: [&str; 9] = [
    "embed_tokens",
    "lm_head",
    "linear_attn.out_proj",
    "mlp.gate",
    "shared_expert_gate",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
    "indexer.index_qk_proj",
];

/// Asset subdirectories copied with the tokenizer files.
pub const TOKENIZER_ASSET_SUBDIRS: [&str; 2] = ["tokenizer-compat", "tiktoken"];

/// How a sanitized tensor is made from the source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Op {
    /// Unchanged.
    Identity,
    /// `moveaxis(2, 1)` of an HF convolution (`[C, 1, K]` to `[C, K, 1]`).
    Conv,
    /// A zero-centred norm: `+ 1.0`, rounded to bf16.
    Shift,
    /// One half of a packed `gate_up_proj` (`0` gate, `1` up), transposed
    /// first in the bmm layout.
    Half(usize, bool),
    /// `swapaxes(1, 2)` (a bmm `down_proj`).
    Transpose,
    /// Numbered experts stacked on a new leading axis.
    Stack(Vec<String>),
}

/// A sanitized tensor: where it comes from and how.
#[derive(Clone, Debug)]
pub struct Ref {
    /// The source tensor (the first expert for a stack).
    pub raw: String,
    /// The transformation.
    pub op: Op,
    /// The dtype.
    pub dtype: Dtype,
    /// The shape after the transformation.
    pub shape: Vec<usize>,
}

fn renamed(key: &str) -> String {
    if let Some(rest) = key.strip_prefix("model.language_model.") {
        format!("language_model.model.{rest}")
    } else if key == "lm_head.weight" {
        "language_model.lm_head.weight".to_string()
    } else if key.starts_with("language_model.") {
        key.to_string()
    } else {
        format!("language_model.{key}")
    }
}

/// Whether `convert_body` keeps a source tensor for the trunk.
#[must_use]
pub fn is_trunk_tensor(key: &str) -> bool {
    !(key.contains(".ngram_embedding.shard_")
        || key.ends_with(".ngram_embedding.weight")
        || key.starts_with("mtp.")
        || key.starts_with("model.visual.")
        || key.starts_with("vision_tower."))
}

fn resolve_packed_layout(
    gate_up: Option<&[usize]>,
    down: Option<&[usize]>,
    hidden: usize,
    inter: usize,
    explicit: Option<&str>,
) -> Result<bool> {
    if let Some(layout @ ("hf_linear" | "bmm_transposed")) = explicit {
        return Ok(layout == "bmm_transposed");
    }
    let mut votes: Vec<bool> = Vec::new();
    if let Some(&[_, d1, d2]) = gate_up
        && d1 != d2
    {
        if d1 == 2 * inter && d2 == hidden {
            votes.push(false);
        } else if d1 == hidden && d2 == 2 * inter {
            votes.push(true);
        } else if d2 == hidden {
            votes.push(false);
        } else if d1 == hidden {
            votes.push(true);
        }
    }
    if let Some(&[_, d1, d2]) = down
        && d1 != d2
    {
        if d1 == hidden && d2 == inter {
            votes.push(false);
        } else if d1 == inter && d2 == hidden {
            votes.push(true);
        } else if d1 == hidden {
            votes.push(false);
        } else if d2 == hidden {
            votes.push(true);
        }
    }
    votes.dedup();
    match votes.as_slice() {
        [] => Ok(true),
        [bmm] => Ok(*bmm),
        _ => Err(ForgeError::failed(format!(
            "Contradictory packed expert tensor orientations between gate_up_proj ({gate_up:?}) and down_proj ({down:?}) for hidden_size={hidden}, moe_intermediate_size={inter}."
        ))),
    }
}

fn config_usize(text: &Value, key: &str) -> Result<usize> {
    text.get(key)
        .and_then(Value::as_u64)
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| ForgeError::failed(format!("config has no integer {key}")))
}

/// Packed `gate_up_proj`/`down_proj` experts, per layer prefix.
type Packed = BTreeMap<String, (Option<Located>, Option<Located>)>;

/// Split packed experts into `switch_mlp` gate, up and down projections.
fn insert_packed(out: &mut BTreeMap<String, Ref>, packed: Packed, text: &Value) -> Result<()> {
    let hidden = config_usize(text, "hidden_size")?;
    let inter = config_usize(text, "moe_intermediate_size")?;
    let explicit = text.get("expert_layout").and_then(Value::as_str);
    for (prefix, (gate_up, down)) in packed {
        let gate_up_shape = gate_up.as_ref().map(Located::shape).transpose()?;
        let down_shape = down.as_ref().map(Located::shape).transpose()?;
        let bmm = resolve_packed_layout(
            gate_up_shape.as_deref(),
            down_shape.as_deref(),
            hidden,
            inter,
            explicit,
        )?;
        if let (Some(located), Some(shape)) = (gate_up, gate_up_shape) {
            let half = if bmm {
                vec![shape[0], shape[2] / 2, shape[1]]
            } else {
                vec![shape[0], shape[1] / 2, shape[2]]
            };
            for (index, proj) in ["gate_proj", "up_proj"].into_iter().enumerate() {
                out.insert(
                    format!("{prefix}.mlp.switch_mlp.{proj}.weight"),
                    Ref {
                        raw: located.entry.key.clone(),
                        op: Op::Half(index, bmm),
                        dtype: located.dtype()?,
                        shape: half.clone(),
                    },
                );
            }
        }
        if let (Some(located), Some(shape)) = (down, down_shape) {
            let (op, shape) = if bmm {
                (Op::Transpose, vec![shape[0], shape[2], shape[1]])
            } else {
                (Op::Identity, shape)
            };
            out.insert(
                format!("{prefix}.mlp.switch_mlp.down_proj.weight"),
                Ref {
                    raw: located.entry.key.clone(),
                    op,
                    dtype: located.dtype()?,
                    shape,
                },
            );
        }
    }
    Ok(())
}

/// Stack per-expert tensors into `switch_mlp` projections.
fn insert_stacked(
    out: &mut BTreeMap<String, Ref>,
    stacked: BTreeMap<String, BTreeMap<usize, Located>>,
) -> Result<()> {
    for (dest, parts) in stacked {
        let count = parts.len();
        let keys: Vec<String> = (0..count)
            .map(|index| {
                parts
                    .get(&index)
                    .map(|located| located.entry.key.clone())
                    .ok_or_else(|| {
                        ForgeError::failed(format!("expert {index} is missing for {dest}"))
                    })
            })
            .collect::<Result<_>>()?;
        let first = &parts[&0];
        let mut shape = vec![count];
        shape.extend(first.shape()?);
        out.insert(
            dest,
            Ref {
                raw: first.entry.key.clone(),
                op: Op::Stack(keys),
                dtype: first.dtype()?,
                shape,
            },
        );
    }
    Ok(())
}

/// `Model.sanitize` over the trunk tensors of `source`, as references.
///
/// # Errors
///
/// Fails on a source the sanitize step cannot map.
pub fn sanitize(source: &Source) -> Result<BTreeMap<String, Ref>> {
    let tensors: Vec<Located> = source
        .all_tensors()
        .into_iter()
        .filter(|located| is_trunk_tensor(&located.entry.key))
        .collect();
    let raw = tensors.iter().any(|located| {
        (located.entry.key.ends_with("conv1d.weight") && located.entry.shape.last() != Some(&1))
            || located.entry.key.starts_with("model.language_model.")
    });
    let mut out: BTreeMap<String, Ref> = BTreeMap::new();
    let mut stacked: BTreeMap<String, BTreeMap<usize, Located>> = BTreeMap::new();
    let mut packed: Packed = BTreeMap::new();
    for located in tensors {
        let key = renamed(&located.entry.key);
        let shape = located.shape()?;
        let dtype = located.dtype()?;
        let reference = |op: Op, shape: Vec<usize>| Ref {
            raw: located.entry.key.clone(),
            op,
            dtype,
            shape,
        };
        if raw {
            if key.contains(".mlp.experts.")
                && key.contains(".weight")
                && !key.contains("scale_inv")
            {
                let (prefix, rest) = key.split_once(".mlp.experts.").unwrap_or_default();
                let (index, proj_rest) = rest
                    .split_once('.')
                    .ok_or_else(|| ForgeError::failed(format!("bad expert key {key}")))?;
                let proj = proj_rest
                    .rsplit_once(".weight")
                    .map_or(proj_rest, |(p, _)| p);
                let index: usize = index
                    .parse()
                    .map_err(|_| ForgeError::failed(format!("bad expert index in {key}")))?;
                stacked
                    .entry(format!("{prefix}.mlp.switch_mlp.{proj}.weight"))
                    .or_default()
                    .insert(index, located.clone());
                continue;
            }
            if key.contains(".mlp.experts.gate_up_proj") || key.contains(".mlp.experts.down_proj") {
                let prefix = key
                    .split_once(".mlp.experts.")
                    .unwrap_or_default()
                    .0
                    .to_string();
                let pair = packed.entry(prefix).or_default();
                if key.ends_with("gate_up_proj") {
                    pair.0 = Some(located.clone());
                } else {
                    pair.1 = Some(located.clone());
                }
                continue;
            }
            if key.ends_with("ple.conv1d.weight") {
                let moved = vec![shape[0], shape[2], shape[1]];
                out.insert(
                    key.replace("ple.conv1d.weight", "ple.conv_weight"),
                    reference(Op::Conv, moved),
                );
                continue;
            }
            if key.ends_with("linear_attn.conv1d.weight") && shape.last() != Some(&1) {
                let moved = vec![shape[0], shape[2], shape[1]];
                out.insert(key, reference(Op::Conv, moved));
                continue;
            }
            if shape.len() == 1 && NORM_SHIFT_SUFFIXES.iter().any(|s| key.ends_with(s)) {
                out.insert(key, reference(Op::Shift, shape));
                continue;
            }
            out.insert(key, reference(Op::Identity, shape));
        } else {
            let key = if key.ends_with("ple.conv1d.weight") {
                key.replace("ple.conv1d.weight", "ple.conv_weight")
            } else {
                key
            };
            out.insert(key, reference(Op::Identity, shape));
        }
    }
    insert_packed(&mut out, packed, text_config(&source.config))?;
    insert_stacked(&mut out, stacked)?;
    Ok(out)
}

/// Produce a sanitized tensor's bytes.
///
/// # Errors
///
/// Fails when the source cannot be read.
pub fn materialize(source: &Source, reference: &Ref) -> Result<Tensor> {
    Ok(match &reference.op {
        Op::Identity => source.read_key(&reference.raw)?,
        Op::Conv | Op::Transpose => swap_axes(&source.read_key(&reference.raw)?, 1, 2),
        Op::Shift => shift_norm(&source.read_key(&reference.raw)?),
        Op::Half(index, bmm) => {
            let packed = source.read_key(&reference.raw)?;
            let (gate, up) = split_half(&packed, if *bmm { 2 } else { 1 })?;
            let half = if *index == 0 { gate } else { up };
            if *bmm { swap_axes(&half, 1, 2) } else { half }
        }
        Op::Stack(keys) => {
            let parts = keys
                .iter()
                .map(|key| source.read_key(key))
                .collect::<Result<Vec<_>>>()?;
            stack(&parts)?
        }
    })
}

/// A recipe's `module_overrides` entry (`forge_mixed_convert.build_predicate`).
#[derive(Clone, Debug)]
pub struct Override {
    suffix: String,
    layers: Option<Vec<i64>>,
    params: Option<(i64, i64, String)>,
}

fn layer_index(path: &str) -> Option<i64> {
    let mut rest = path;
    while let Some(at) = rest.find(".layers.") {
        let tail = &rest[at + ".layers.".len()..];
        let digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() && tail[digits.len()..].starts_with('.') {
            return digits.parse().ok();
        }
        rest = &rest[at + 1..];
    }
    None
}

fn py_int(value: Option<&Value>, default: i64) -> Result<i64> {
    match value {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number
            .as_i64()
            .or_else(|| number.as_f64().and_then(crate::pyjson::whole))
            .map(|n| if n == 0 { default } else { n })
            .ok_or_else(|| ForgeError::failed("module_overrides bits/group_size must be integers")),
        Some(Value::Bool(flag)) => Ok(if *flag { 1 } else { default }),
        Some(other) => Err(ForgeError::failed(format!(
            "module_overrides value is not an integer: {other}"
        ))),
    }
}

/// Parse `module_overrides` as `build_predicate` reads them (body mode affine).
///
/// # Errors
///
/// Fails on entries `build_predicate` refuses.
pub fn parse_overrides(entries: &[Value]) -> Result<Vec<Override>> {
    entries
        .iter()
        .map(|entry| {
            let entry = entry
                .as_object()
                .ok_or_else(|| ForgeError::new("module_overrides entries must be objects"))?;
            let suffix = match entry.get("suffix") {
                Some(Value::String(text)) => text.trim().to_string(),
                None | Some(Value::Null) => String::new(),
                Some(other) => other.to_string(),
            };
            if suffix.is_empty() {
                return Err(ForgeError::new(
                    "module_overrides entries need a non-empty suffix",
                ));
            }
            let layers = match entry.get("layers") {
                None | Some(Value::Null) => None,
                Some(Value::Array(items)) => Some(
                    items
                        .iter()
                        .map(|item| py_int(Some(item), 0))
                        .collect::<Result<Vec<i64>>>()?,
                ),
                Some(_) => {
                    return Err(ForgeError::failed("module_overrides layers must be a list"));
                }
            };
            let params = if entry.get("quantize") == Some(&Value::Bool(false)) {
                None
            } else {
                let mode = match entry.get("mode") {
                    Some(Value::String(text)) if !text.is_empty() => text.clone(),
                    _ => "affine".to_string(),
                };
                Some((
                    py_int(entry.get("bits"), 8)?,
                    py_int(entry.get("group_size"), 64)?,
                    mode,
                ))
            };
            Ok(Override {
                suffix,
                layers,
                params,
            })
        })
        .collect()
}

/// A module's quantization: bits, group, and the entry `quantize_model`
/// records under its path (only a dict decision is recorded).
#[derive(Clone, Debug, PartialEq)]
pub struct Decision {
    /// Bits per weight.
    pub bits: i64,
    /// Group size.
    pub group: i64,
    /// The `quantization` entry, when the rule returned a dict.
    pub entry: Option<Value>,
}

/// The Quality body rule (`body_rule` wrapped by `quantize_model`) for one
/// parameter of the tree whose weight has `width` columns.
///
/// # Errors
///
/// Fails on a non-affine override.
pub fn decide(
    param: &Param,
    width: usize,
    overrides: &[Override],
    base: (i64, i64),
) -> Result<Option<Decision>> {
    let group = usize::try_from(base.1).map_err(ForgeError::failed)?;
    if !param.kind.quantizable() || group == 0 || !width.is_multiple_of(group) {
        return Ok(None);
    }
    let path = param.module.as_str();
    for entry in overrides {
        if !path.ends_with(&entry.suffix) {
            continue;
        }
        if let Some(layers) = &entry.layers
            && !layer_index(path).is_some_and(|index| layers.contains(&index))
        {
            continue;
        }
        return match &entry.params {
            None => Ok(None),
            Some((bits, group, mode)) => {
                if mode != "affine" {
                    return Err(ForgeError::usage(format!(
                        "mtplx-rs forge builds affine modules only, not {mode} (rust_port_gap:quant_mode)"
                    )));
                }
                Ok(Some(Decision {
                    bits: *bits,
                    group: *group,
                    entry: Some(json!({"bits": bits, "group_size": group, "mode": mode})),
                }))
            }
        };
    }
    if KEEP_BF16
        .iter()
        .any(|s| path.ends_with(s) || path.contains(s))
    {
        return Ok(None);
    }
    if EIGHT_BIT.iter().any(|s| path.ends_with(s)) {
        return Ok(Some(Decision {
            bits: 8,
            group: 64,
            entry: Some(json!({"bits": 8, "group_size": 64})),
        }));
    }
    Ok(Some(Decision {
        bits: base.0,
        group: base.1,
        entry: None,
    }))
}

/// One tensor of the converted trunk.
#[derive(Clone, Debug)]
pub struct Output {
    /// The stored name.
    pub key: String,
    /// The stored dtype.
    pub dtype: Dtype,
    /// The stored shape.
    pub shape: Vec<usize>,
    /// The index of the tree parameter it comes from.
    pub param: usize,
}

impl Output {
    /// Stored bytes.
    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.shape.iter().product::<usize>() * self.dtype.size()
    }
}

/// The converted trunk's plan: the tree, its references, decisions and
/// output tensors in `tree_flatten` order, and the `quantization` config.
pub struct Plan {
    /// The tree parameters.
    pub params: Vec<Param>,
    /// Each parameter's source reference.
    pub refs: Vec<Ref>,
    /// Each parameter's quantization.
    pub decisions: Vec<Option<Decision>>,
    /// The stored tensors, in order.
    pub outputs: Vec<Output>,
    /// `config["quantization"]`.
    pub quantization: Map<String, Value>,
}

/// Plan the trunk of `source` under the Quality rule: `base` is the body
/// `(bits, group)`, `overrides` the recipe's overrides plus the QSA ones.
///
/// # Errors
///
/// Fails when the sanitized source does not load strictly into the tree.
pub fn plan(source: &Source, base: (i64, i64), overrides: &[Override]) -> Result<Plan> {
    let params = body_params(&source.config)?;
    let mut refs_by_key = sanitize(source)?;
    let mut refs = Vec::with_capacity(params.len());
    let mut missing = Vec::new();
    for param in &params {
        match refs_by_key.remove(&param.key) {
            Some(reference) => refs.push(reference),
            None => missing.push(param.key.clone()),
        }
    }
    // MLX's strict `load_weights`: every key, sorted, one per line.
    if !refs_by_key.is_empty() {
        let extra: Vec<&str> = refs_by_key.keys().map(String::as_str).collect();
        return Err(ForgeError::failed(format!(
            "Received {} parameters not in model: \n{}.",
            extra.len(),
            extra.join(",\n")
        )));
    }
    if !missing.is_empty() {
        missing.sort();
        return Err(ForgeError::failed(format!(
            "Missing {} parameters: \n{}.",
            missing.len(),
            missing.join(",\n")
        )));
    }
    plan_refs(params, refs, base, overrides)
}

/// Plan resolved parameters: each one's quantization decision, the stored
/// tensors in order, and `config["quantization"]`, as `quantize_model` makes
/// them.
///
/// # Errors
///
/// Fails on a dtype the converter does not carry, or a width the decided
/// quantization cannot divide.
pub fn plan_refs(
    params: Vec<Param>,
    refs: Vec<Ref>,
    base: (i64, i64),
    overrides: &[Override],
) -> Result<Plan> {
    let mut quantization = Map::new();
    quantization.insert("group_size".into(), json!(base.1));
    quantization.insert("bits".into(), json!(base.0));
    quantization.insert("mode".into(), json!("affine"));
    let mut decisions = Vec::with_capacity(params.len());
    let mut outputs = Vec::new();
    for (index, (param, reference)) in params.iter().zip(&refs).enumerate() {
        if !matches!(reference.dtype, Dtype::BF16 | Dtype::I64 | Dtype::I32) {
            return Err(ForgeError::failed(format!(
                "mtplx-rs forge converts BF16 trunks only: {} is {}",
                param.key,
                reference.dtype.name()
            )));
        }
        let width = reference.shape.last().copied().unwrap_or(0);
        let decision = if param.key.ends_with(".weight") {
            decide(param, width, overrides, base)?
        } else {
            None
        };
        if let Some(decision) = &decision {
            if let Some(entry) = &decision.entry {
                quantization.insert(param.module.clone(), entry.clone());
            }
            let bits = usize::try_from(decision.bits).map_err(ForgeError::failed)?;
            let group = usize::try_from(decision.group).map_err(ForgeError::failed)?;
            if (width * bits) % 32 != 0 || group == 0 || width % group != 0 {
                return Err(ForgeError::failed(format!(
                    "cannot quantize {} at {bits}/{group}",
                    param.key
                )));
            }
            let lead = &reference.shape[..reference.shape.len() - 1];
            let mut codes = lead.to_vec();
            codes.push(width * bits / 32);
            let mut scales = lead.to_vec();
            scales.push(width / group);
            for (leaf, dtype, shape) in [
                ("weight", Dtype::U32, codes),
                ("scales", reference.dtype, scales.clone()),
                ("biases", reference.dtype, scales),
            ] {
                outputs.push(Output {
                    key: format!("{}.{leaf}", param.module),
                    dtype,
                    shape,
                    param: index,
                });
            }
        } else {
            outputs.push(Output {
                key: param.key.clone(),
                dtype: reference.dtype,
                shape: reference.shape.clone(),
                param: index,
            });
        }
        decisions.push(decision);
    }
    Ok(Plan {
        params,
        refs,
        decisions,
        outputs,
        quantization,
    })
}

/// Group the plan's outputs into shards the way `convert_body` does.
#[must_use]
pub fn shard(outputs: &[Output], shard_bytes: usize) -> Vec<Vec<usize>> {
    let mut shards: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut bytes = 0usize;
    for (index, output) in outputs.iter().enumerate() {
        if !current.is_empty() && bytes + output.nbytes() > shard_bytes {
            shards.push(std::mem::take(&mut current));
            bytes = 0;
        }
        current.push(index);
        bytes += output.nbytes();
    }
    if !current.is_empty() {
        shards.push(current);
    }
    shards
}

/// What the trunk conversion wrote.
#[derive(Clone, Debug)]
pub struct BodyReport {
    /// Shard count.
    pub shards: usize,
    /// Stored tensor bytes.
    pub bytes: u64,
    /// Stored element count.
    pub parameters: u64,
}

/// The progress callback: `(name, progress, label, finished)`.
pub type Progress<'a> = &'a mut dyn FnMut(&str, f64, &str, bool) -> Result<()>;

/// Convert the trunk of `source` into `destination` (`convert_body`), with
/// shards of at most `shard_bytes` (4 GiB in the CLI). Returns the report
/// and the `quantization` entry for the config.
///
/// # Errors
///
/// Fails on any refusal of the plan, or when a file cannot be written.
pub fn convert(
    source: &Source,
    destination: &Path,
    base: (i64, i64),
    overrides: &[Override],
    shard_bytes: usize,
    progress: Progress<'_>,
) -> Result<(BodyReport, Map<String, Value>)> {
    let plan = plan(source, base, overrides)?;
    progress("convert", 0.35, "quantize_body", false)?;
    let total_parameters: u64 = plan
        .outputs
        .iter()
        .map(|output| output.shape.iter().product::<usize>() as u64)
        .sum();
    let shards = shard(&plan.outputs, shard_bytes);
    fs::create_dir_all(destination)?;
    let count = shards.len();
    let mut weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut total_size = 0u64;
    let mut pending: HashMap<String, Tensor> = HashMap::new();
    for (number, members) in shards.iter().enumerate() {
        let name = if count > 1 {
            format!("model-{:05}-of-{count:05}.safetensors", number + 1)
        } else {
            "model.safetensors".to_string()
        };
        let specs: Vec<(&str, Dtype, &[usize])> = members
            .iter()
            .map(|&i| {
                let output = &plan.outputs[i];
                (output.key.as_str(), output.dtype, output.shape.as_slice())
            })
            .collect();
        let mut tensors: HashMap<usize, Tensor> = HashMap::new();
        for &i in members {
            let output = &plan.outputs[i];
            if !pending.contains_key(&output.key) {
                for (key, tensor) in produce(source, &plan, output.param)? {
                    pending.insert(key, tensor);
                }
            }
            let tensor = pending.remove(&output.key).ok_or_else(|| {
                ForgeError::failed(format!("no tensor produced for {}", output.key))
            })?;
            tensors.insert(i, tensor);
        }
        write_mlx_with(
            &destination.join(&name),
            &specs,
            &[("format", "mlx")],
            |slot| {
                tensors
                    .remove(&members[slot])
                    .map(|tensor| tensor.data)
                    .ok_or_else(|| ForgeError::failed("tensor written twice"))
            },
        )?;
        for &i in members {
            total_size += plan.outputs[i].nbytes() as u64;
            weight_map.insert(plan.outputs[i].key.clone(), name.clone());
        }
        mlx_rs::memory::clear_cache()?;
        progress(
            "convert",
            0.35 + 0.60 * ratio(number + 1, count),
            "to_mlx",
            false,
        )?;
    }
    let index = json!({
        "metadata": {"total_size": total_size, "total_parameters": total_parameters},
        "weight_map": weight_map,
    });
    fs::write(
        destination.join("model.safetensors.index.json"),
        Dumps::indent(4).dumps(&index),
    )?;
    copy_assets(&source.root, destination)?;
    Ok((
        BodyReport {
            shards: count,
            bytes: total_size,
            parameters: total_parameters,
        },
        plan.quantization,
    ))
}

/// `n / d` as a float, for progress fractions.
#[must_use]
pub fn ratio(n: usize, d: usize) -> f64 {
    let n = u32::try_from(n).unwrap_or(u32::MAX);
    let d = u32::try_from(d).unwrap_or(u32::MAX).max(1);
    f64::from(n) / f64::from(d)
}

/// Every stored tensor of one tree parameter, computed once.
fn produce(source: &Source, plan: &Plan, index: usize) -> Result<Vec<(String, Tensor)>> {
    let param = &plan.params[index];
    let value = materialize(source, &plan.refs[index])?;
    Ok(match &plan.decisions[index] {
        Some(decision) => {
            let bits = i32::try_from(decision.bits).map_err(ForgeError::failed)?;
            let group = i32::try_from(decision.group).map_err(ForgeError::failed)?;
            let (codes, scales, biases) = quantize(&value, bits, group)?;
            vec![
                (format!("{}.weight", param.module), codes),
                (format!("{}.scales", param.module), scales),
                (format!("{}.biases", param.module), biases),
            ]
        }
        None => vec![(param.key.clone(), value)],
    })
}

/// Copy the tokenizer files and asset folders as `convert_body` does.
///
/// # Errors
///
/// Fails when a file cannot be copied.
pub fn copy_assets(source: &Path, destination: &Path) -> Result<()> {
    for item in fs::read_dir(source)? {
        let item = item?;
        let name = item.file_name().to_string_lossy().into_owned();
        if name.starts_with('.')
            || name.starts_with("model")
            || [
                "config.json",
                "mtplx_runtime.json",
                "streaming_audit.json",
                "size-checksums.json",
            ]
            .contains(&name.as_str())
        {
            continue;
        }
        let path = item.path();
        let suffix = path
            .extension()
            .map(|ext| ext.to_string_lossy().into_owned());
        if path.is_file() && matches!(suffix.as_deref(), Some("json" | "jinja" | "txt" | "md")) {
            fs::copy(&path, destination.join(&name))?;
        } else if path.is_dir() && TOKENIZER_ASSET_SUBDIRS.contains(&name.as_str()) {
            copy_tree(&path, &destination.join(&name))?;
        }
    }
    Ok(())
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    fs::create_dir_all(to)?;
    for item in fs::read_dir(from)? {
        let item = item?;
        let path = item.path();
        let target = to.join(item.file_name());
        if path.is_dir() {
            copy_tree(&path, &target)?;
        } else {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use serde_json::Value;

    use super::{Dtype, Op, QSA_PROJ_SUFFIXES, Ref, parse_overrides, plan_refs};
    use crate::tree::body_params;

    fn fixture(name: &str) -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        serde_json::from_str(&fs::read_to_string(path).expect("fixture")).expect("parses")
    }

    fn dims(value: &Value) -> Vec<usize> {
        value
            .as_array()
            .expect("shape")
            .iter()
            .map(|d| usize::try_from(d.as_u64().expect("dim")).expect("fits"))
            .collect()
    }

    /// The 35B pack's Quality plan, from its config alone: `quantize_model`'s
    /// parameter order and shapes, and its `quantization` entries.
    #[test]
    fn the_35b_quality_plan_matches_quantize_model() {
        let tree = fixture("tree_35b.json");
        let params = body_params(&tree["config"]).expect("tree");
        let refs = tree["pre"]
            .as_array()
            .expect("pre")
            .iter()
            .map(|entry| Ref {
                raw: entry[0].as_str().expect("key").to_string(),
                op: Op::Identity,
                dtype: match entry[2].as_str().expect("dtype") {
                    "int32" => Dtype::I32,
                    "int64" => Dtype::I64,
                    _ => Dtype::BF16,
                },
                shape: dims(&entry[1]),
            })
            .collect();
        // `record_tree`'s recipe: the Quality rule with the QSA overrides only.
        let overrides: Vec<Value> = QSA_PROJ_SUFFIXES
            .iter()
            .map(|s| serde_json::json!({"suffix": s, "bits": 8, "group_size": 64}))
            .collect();
        let overrides = parse_overrides(&overrides).expect("overrides");
        let plan = plan_refs(params, refs, (8, 64), &overrides).expect("plan");
        let got: Vec<(String, Vec<usize>)> = plan
            .outputs
            .iter()
            .map(|output| (output.key.clone(), output.shape.clone()))
            .collect();
        let want: Vec<(String, Vec<usize>)> = tree["post"]
            .as_array()
            .expect("post")
            .iter()
            .map(|entry| (entry[0].as_str().expect("key").to_string(), dims(&entry[1])))
            .collect();
        assert_eq!(got.len(), 2058);
        assert_eq!(got, want);
        let quantization = tree["quantization"].as_object().expect("quantization");
        assert_eq!(quantization.len(), 285);
        assert_eq!(
            plan.quantization.keys().collect::<Vec<_>>(),
            quantization.keys().collect::<Vec<_>>()
        );
        assert_eq!(&plan.quantization, quantization);
    }
}
