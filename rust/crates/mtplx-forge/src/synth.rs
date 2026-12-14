//! The synthetic checkpoints the contract tests build, identical to the ones
//! `rust/tools/forge/record.py` builds for the Python forge.
//!
//! Element `i` (row-major) of tensor `key` is the bf16 bit pattern drawn from
//! `splitmix64(fnv1a64(key) + (i + 1) * 0x9E3779B97F4A7C15)`: the sign from bit
//! 63, exponent `118 + (z >> 32) % 9`, mantissa `(z >> 8) & 0x7F`. Integer
//! buffers carry their values in the manifest.

use std::fs;
use std::path::Path;

use serde_json::{Map, Value};

use crate::pyjson::Dumps;
use crate::safetensors::{Dtype, Tensor, write_plain};
use crate::{ForgeError, Result};

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// FNV-1a, 64-bit, of `text`'s UTF-8 bytes.
#[must_use]
pub fn fnv1a64(text: &str) -> u64 {
    text.bytes().fold(0xCBF2_9CE4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// The first `count` synthetic bf16 words of tensor `key`.
#[must_use]
pub fn bf16_bits(key: &str, count: usize) -> Vec<u16> {
    let seed = fnv1a64(key);
    (1..=count as u64)
        .map(|i| {
            let mut z = seed.wrapping_add(i.wrapping_mul(GOLDEN));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let sign = (z >> 63) << 15;
            let exponent = (118 + (z >> 32) % 9) << 7;
            let mantissa = (z >> 8) & 0x7F;
            u16::try_from(sign | exponent | mantissa).unwrap_or(0)
        })
        .collect()
}

/// A synthetic bf16 tensor.
#[must_use]
pub fn bf16_tensor(key: &str, shape: &[usize]) -> Tensor {
    let words = bf16_bits(key, shape.iter().product());
    Tensor {
        dtype: Dtype::BF16,
        shape: shape.to_vec(),
        data: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
    }
}

fn manifest_tensor(item: &Value) -> Result<(String, String, Tensor)> {
    let bad = || ForgeError::failed("bad manifest tensor");
    let key = item["key"].as_str().ok_or_else(bad)?.to_string();
    let file = item["file"].as_str().ok_or_else(bad)?.to_string();
    let dtype = Dtype::from_name(item["dtype"].as_str().ok_or_else(bad)?).ok_or_else(bad)?;
    let shape = item["shape"]
        .as_array()
        .ok_or_else(bad)?
        .iter()
        .map(|dim| {
            dim.as_u64()
                .and_then(|d| usize::try_from(d).ok())
                .ok_or_else(bad)
        })
        .collect::<Result<Vec<usize>>>()?;
    let tensor = if let Some(values) = item.get("values").and_then(Value::as_array) {
        let mut data = Vec::new();
        for value in values {
            let value = value.as_i64().ok_or_else(bad)?;
            match dtype {
                Dtype::I64 => data.extend_from_slice(&value.to_le_bytes()),
                Dtype::I32 => data.extend_from_slice(
                    &i32::try_from(value)
                        .map_err(ForgeError::failed)?
                        .to_le_bytes(),
                ),
                Dtype::F32 => data.extend_from_slice(
                    &f32::from(i16::try_from(value).map_err(ForgeError::failed)?).to_le_bytes(),
                ),
                _ => return Err(bad()),
            }
        }
        Tensor { dtype, shape, data }
    } else {
        bf16_tensor(&key, &shape)
    };
    Ok((key, file, tensor))
}

/// Write the source a manifest describes (as `record.py` writes it) into
/// `root`, which must not exist yet.
///
/// # Errors
///
/// Fails when the manifest is malformed or a file cannot be written.
pub fn write_source(manifest: &Value, root: &Path) -> Result<()> {
    fs::create_dir_all(root)?;
    let mut files: Vec<(String, Vec<(String, Tensor)>)> = Vec::new();
    let mut weight_map: Vec<(String, String)> = Vec::new();
    for item in manifest["tensors"]
        .as_array()
        .ok_or_else(|| ForgeError::failed("manifest has no tensors"))?
    {
        let (key, file, tensor) = manifest_tensor(item)?;
        weight_map.push((key.clone(), file.clone()));
        match files.iter_mut().find(|(name, _)| *name == file) {
            Some((_, tensors)) => tensors.push((key, tensor)),
            None => files.push((file, vec![(key, tensor)])),
        }
    }
    for (name, tensors) in &files {
        write_plain(&root.join(name), tensors)?;
    }
    fs::write(
        root.join("config.json"),
        Dumps::indent(2).dumps(&manifest["config"]),
    )?;
    weight_map.sort();
    let index: Map<String, Value> = weight_map
        .into_iter()
        .map(|(key, file)| (key, Value::String(file)))
        .collect();
    let index = serde_json::json!({"metadata": {}, "weight_map": index});
    fs::write(
        root.join("model.safetensors.index.json"),
        Dumps::indent(2).dumps(&index),
    )?;
    if let Some(assets) = manifest["assets"].as_object() {
        for (name, text) in assets {
            let path = root.join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(path, text.as_str().unwrap_or_default())?;
        }
    }
    Ok(())
}
