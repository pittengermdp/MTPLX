//! The MTP head sidecar (`forge_qwen4_exp.write_mtp_sidecar`): the source's
//! `mtp.` tensors, fused experts split, norms shifted, packed per module.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::body::QSA_PROJ_SUFFIXES;
use crate::safetensors::{Dtype, Tensor, write_mlx};
use crate::source::Source;
use crate::tensor::{quantize, shift_norm, split_half, swap_axes};
use crate::tree::text_config;
use crate::{ForgeError, Result};

/// The sidecar's file name.
pub const MTP_FILE: &str = "mtp.safetensors";

/// `MTP_NORM_SHIFT_SUFFIXES`.
pub const MTP_NORM_SHIFT_SUFFIXES: [&str; 8] = crate::body::NORM_SHIFT_SUFFIXES;

const DENSE_MLP_SUFFIXES: [&str; 3] = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
const EIGHT_BIT_SUFFIXES: [&str; 6] = [
    "mlp.gate",
    "shared_expert_gate",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
    "indexer.index_qk_proj",
];
const FUSED_GATE_UP: &str = ".mlp.experts.gate_up_proj";
const FUSED_DOWN: &str = ".mlp.experts.down_proj";

/// `head_overrides(recipe)`: the recipe overrides that reach the draft head,
/// as `(suffix, (bits, group) or None for bf16)`.
#[must_use]
pub fn head_overrides(recipe: &Value) -> Vec<(String, Option<(i64, i64)>)> {
    let int = |value: Option<&Value>, default: i64| {
        value
            .and_then(Value::as_i64)
            .filter(|n| *n != 0)
            .unwrap_or(default)
    };
    recipe
        .get("module_overrides")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter(|entry| entry.get("layers").is_none_or(Value::is_null))
        .map(|entry| {
            let packed = if entry.get("quantize") == Some(&Value::Bool(false)) {
                None
            } else {
                Some((int(entry.get("bits"), 8), int(entry.get("group_size"), 64)))
            };
            let suffix = entry
                .get("suffix")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            (suffix, packed)
        })
        .collect()
}

/// `mtp_module_rule`: `(bits, group)` for a stripped weight key, or `None`
/// for bf16.
#[must_use]
pub fn module_rule(
    name: &str,
    mtp: (i64, i64),
    qsa_8bit: bool,
    overrides: &[(String, Option<(i64, i64)>)],
) -> Option<(i64, i64)> {
    for (suffix, packed) in overrides {
        if !suffix.is_empty() && name.ends_with(&format!("{suffix}.weight")) {
            return *packed;
        }
    }
    let mtp_rule = if mtp.0 == 0 { None } else { Some(mtp) };
    let ends = |suffixes: &[&str]| {
        suffixes
            .iter()
            .any(|s| name.ends_with(&format!("{s}.weight")))
    };
    if name.contains("switch_mlp.") || ends(&DENSE_MLP_SUFFIXES) {
        return mtp_rule;
    }
    if ends(&EIGHT_BIT_SUFFIXES) {
        return Some((8, 64));
    }
    if ends(&QSA_PROJ_SUFFIXES) {
        return if qsa_8bit { Some((8, 64)) } else { mtp_rule };
    }
    None
}

fn fused_orientation(shape: &[usize], hidden: usize, gate_up: bool) -> Option<bool> {
    if shape.len() != 3 || (shape[1] == hidden) == (shape[2] == hidden) {
        return None;
    }
    Some(if gate_up {
        shape[1] == hidden
    } else {
        shape[1] != hidden
    })
}

/// What the sidecar holds.
#[derive(Clone, Debug)]
pub struct MtpReport {
    /// Whether a head was written.
    pub written: bool,
}

/// The orientation (`true` for bmm) of each fused expert block of the head.
///
/// # Errors
///
/// Fails when a block's shapes are ambiguous or contradict each other.
fn fused_orientations(
    source: &Source,
    raw: &[(String, String)],
    hidden: usize,
) -> Result<BTreeMap<String, Vec<bool>>> {
    let mut orientations: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    let mut shapes: BTreeMap<String, Vec<Vec<usize>>> = BTreeMap::new();
    for (key, full) in raw {
        for (suffix, gate_up) in [(FUSED_GATE_UP, true), (FUSED_DOWN, false)] {
            if let Some(prefix) = key.strip_suffix(suffix) {
                let shape = source.locate(full)?.shape()?;
                let found = orientations.entry(prefix.to_string()).or_default();
                if let Some(bmm) = fused_orientation(&shape, hidden, gate_up)
                    && !found.contains(&bmm)
                {
                    found.push(bmm);
                }
                shapes.entry(prefix.to_string()).or_default().push(shape);
            }
        }
    }
    for (prefix, found) in &orientations {
        if found.len() != 1 {
            return Err(ForgeError::failed(format!(
                "cannot tell the fused expert layout of {prefix}.mlp.experts: shapes {:?} at hidden size {hidden}",
                shapes[prefix]
            )));
        }
    }
    Ok(orientations)
}

/// Quantize the head's weights by `module_rule`, prefixing every key with
/// `mtp.`.
///
/// # Errors
///
/// Fails on a non-bf16 weight to quantize or a float32 tensor to keep.
fn quantize_head(
    tensors: Vec<(String, Tensor)>,
    mtp: (i64, i64),
    qsa_8bit: bool,
    overrides: &[(String, Option<(i64, i64)>)],
) -> Result<Vec<(String, Tensor)>> {
    let mut packed: Vec<(String, Tensor)> = Vec::new();
    for (key, value) in tensors {
        let rule = module_rule(&key, mtp, qsa_8bit, overrides);
        match rule {
            Some((bits, group)) if value.shape.len() >= 2 => {
                if value.dtype != Dtype::BF16 {
                    return Err(ForgeError::failed(format!("MTP weight {key} is not bf16")));
                }
                let (codes, scales, biases) = quantize(
                    &value,
                    i32::try_from(bits).map_err(ForgeError::failed)?,
                    i32::try_from(group).map_err(ForgeError::failed)?,
                )?;
                let base = format!("mtp.{}", key.strip_suffix(".weight").unwrap_or(&key));
                packed.push((format!("{base}.weight"), codes));
                packed.push((format!("{base}.scales"), scales));
                packed.push((format!("{base}.biases"), biases));
            }
            _ => {
                if value.dtype == Dtype::F32 {
                    return Err(ForgeError::failed(format!(
                        "mtplx-rs forge does not cast float32 MTP tensors yet: {key}"
                    )));
                }
                packed.push((format!("mtp.{key}"), value));
            }
        }
    }
    Ok(packed)
}

/// Write `mtp.safetensors` into `destination`; `mtp` is the head's
/// `(bits, group)`.
///
/// # Errors
///
/// Fails when the fused expert layout is ambiguous or a file cannot be
/// read or written.
pub fn write_sidecar(
    source: &Source,
    destination: &Path,
    mtp: (i64, i64),
    qsa_8bit: bool,
    overrides: &[(String, Option<(i64, i64)>)],
) -> Result<MtpReport> {
    let hidden = text_config(&source.config)
        .get("hidden_size")
        .and_then(Value::as_u64)
        .and_then(|h| usize::try_from(h).ok())
        .ok_or_else(|| ForgeError::failed("config has no hidden_size"))?;
    let mut files: Vec<(&str, Vec<&str>)> = Vec::new();
    for (key, file) in &source.weight_map {
        if key.starts_with("mtp.") {
            match files.iter_mut().find(|(name, _)| name == file) {
                Some((_, keys)) => keys.push(key),
                None => files.push((file, vec![key])),
            }
        }
    }
    if files.is_empty() {
        return Ok(MtpReport { written: false });
    }
    let raw: Vec<(String, String)> = files
        .into_iter()
        .flat_map(|(_, keys)| keys)
        .map(|key| (key["mtp.".len()..].to_string(), key.to_string()))
        .collect();
    let orientations = fused_orientations(source, &raw, hidden)?;
    let mut tensors: Vec<(String, Tensor)> = Vec::new();
    for (key, full) in &raw {
        let value = source.read_key(full)?;
        if let Some(prefix) = key.strip_suffix(FUSED_GATE_UP) {
            let bmm = orientations[prefix][0];
            let (gate, up) = split_half(&value, if bmm { 2 } else { 1 })?;
            let (gate, up) = if bmm {
                (swap_axes(&gate, 1, 2), swap_axes(&up, 1, 2))
            } else {
                (gate, up)
            };
            tensors.push((format!("{prefix}.mlp.switch_mlp.gate_proj.weight"), gate));
            tensors.push((format!("{prefix}.mlp.switch_mlp.up_proj.weight"), up));
        } else if let Some(prefix) = key.strip_suffix(FUSED_DOWN) {
            let value = if orientations[prefix][0] {
                swap_axes(&value, 1, 2)
            } else {
                value
            };
            tensors.push((format!("{prefix}.mlp.switch_mlp.down_proj.weight"), value));
        } else if value.shape.len() == 1 && MTP_NORM_SHIFT_SUFFIXES.iter().any(|s| key.ends_with(s))
        {
            if value.dtype != Dtype::BF16 {
                return Err(ForgeError::failed(format!("MTP norm {key} is not bf16")));
            }
            tensors.push((key.clone(), shift_norm(&value)));
        } else {
            tensors.push((key.clone(), value));
        }
    }
    let packed = quantize_head(tensors, mtp, qsa_8bit, overrides)?;
    write_mlx(&destination.join(MTP_FILE), &packed, &[("format", "mlx")])?;
    mlx_rs::memory::clear_cache()?;
    Ok(MtpReport { written: true })
}
