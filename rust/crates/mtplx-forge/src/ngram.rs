//! The n-gram table sidecar (`forge_qwen4_exp.write_ngram_sidecar`): the PLE
//! n-gram rows, quantized shard by shard into one preallocated file.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::body::{Progress, ratio};
use crate::pyjson::Dumps;
use crate::safetensors::Dtype;
use crate::source::{Located, Source};
use crate::tensor::quantize;
use crate::tree::ngram_layer;
use crate::{ForgeError, Result};

/// The sidecar's file name.
pub const NGRAM_FILE: &str = "ngram-table.safetensors";

const KEY_TEMPLATES: [&str; 2] = [
    "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{index}.weight",
    "model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{index}.weight",
];
const COMBINED_KEYS: [&str; 2] = [
    "model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight",
    "model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight",
];

fn lane_error(message: impl Into<String>) -> ForgeError {
    ForgeError::usage(format!("qwen4_exp lane failed: {}", message.into()))
}

/// The source tensors holding the table (`ngram_shards`), in row order.
///
/// # Errors
///
/// Fails when the config names more than one n-gram layer.
pub fn ngram_shards(source: &Source) -> Result<Vec<Located>> {
    let Some(layer) = ngram_layer(&source.config)? else {
        return Ok(Vec::new());
    };
    let has = |key: &str| source.weight_map.iter().any(|(name, _)| name == key);
    for template in KEY_TEMPLATES {
        let mut shards = Vec::new();
        loop {
            let key = template
                .replace("{layer}", &layer.to_string())
                .replace("{index}", &shards.len().to_string());
            if !has(&key) {
                break;
            }
            shards.push(source.locate(&key)?);
        }
        if !shards.is_empty() {
            return Ok(shards);
        }
    }
    for combined in COMBINED_KEYS {
        let key = combined.replace("{layer}", &layer.to_string());
        if has(&key) {
            return Ok(vec![source.locate(&key)?]);
        }
    }
    Ok(Vec::new())
}

/// The sidecar header (`ngram_sidecar_layout`), as Python orders it.
///
/// # Errors
///
/// Fails when the rows do not pack at this width.
pub fn layout(rows: usize, dim: usize, bits: usize, group: usize) -> Result<Value> {
    let mut tensors: Vec<(&str, &str, [usize; 2], usize)> = Vec::new();
    if bits == 0 {
        tensors.push(("ngram.weight", "BF16", [rows, dim], 2));
    } else {
        if group == 0 || !dim.is_multiple_of(group) {
            return Err(lane_error(format!(
                "n-gram dim {dim} is not divisible by group {group}"
            )));
        }
        if !(dim * bits).is_multiple_of(32) {
            return Err(lane_error(format!(
                "n-gram dim {dim} x {bits} bits does not pack into uint32 rows"
            )));
        }
        tensors.push(("ngram.weight", "U32", [rows, dim * bits / 32], 4));
        tensors.push(("ngram.scales", "BF16", [rows, dim / group], 2));
        tensors.push(("ngram.biases", "BF16", [rows, dim / group], 2));
    }
    let mut header = Map::new();
    header.insert(
        "__metadata__".into(),
        json!({
            "ngram_bits": bits.to_string(),
            "ngram_group_size": group.to_string(),
            "rows": rows.to_string(),
            "dim": dim.to_string(),
        }),
    );
    let mut offset = 0usize;
    for (name, dtype, shape, item) in tensors {
        let bytes = shape[0] * shape[1] * item;
        header.insert(
            name.into(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + bytes]}),
        );
        offset += bytes;
    }
    Ok(Value::Object(header))
}

/// What the sidecar holds.
#[derive(Clone, Debug)]
pub struct NgramReport {
    /// Rows.
    pub rows: usize,
    /// Row width.
    pub dim: usize,
    /// File bytes.
    pub bytes: u64,
}

/// Each shard's row count and the table's width.
///
/// # Errors
///
/// Fails when a shard is not a BF16 matrix or the widths disagree.
fn shard_rows(shards: &[Located]) -> Result<(Vec<usize>, usize)> {
    let mut rows_per = Vec::with_capacity(shards.len());
    let mut dim = 0usize;
    for located in shards {
        let shape = located.shape()?;
        if located.entry.dtype != "BF16" || shape.len() != 2 {
            return Err(lane_error(format!(
                "n-gram source must be a BF16 matrix: {}",
                located.entry.key
            )));
        }
        if dim != 0 && dim != shape[1] {
            return Err(lane_error(format!(
                "n-gram source shard widths disagree: {}",
                located.entry.key
            )));
        }
        rows_per.push(shape[0]);
        dim = shape[1];
    }
    Ok((rows_per, dim))
}

/// Write `ngram-table.safetensors` into `destination`.
///
/// # Errors
///
/// Fails when the source has no table, the shards disagree, or the file
/// cannot be written.
pub fn write_sidecar(
    source: &Source,
    destination: &Path,
    bits: usize,
    group: usize,
    progress: Progress<'_>,
) -> Result<NgramReport> {
    let shards = ngram_shards(source)?;
    if shards.is_empty() {
        return Err(lane_error("source carries no n-gram embedding shards"));
    }
    let (rows_per, dim) = shard_rows(&shards)?;
    let rows: usize = rows_per.iter().sum();
    if (bits, group) != (4, 32) {
        eprintln!(
            "[forge] n-gram sidecar {bits}-bit/g{group} is outside the production layout (4, 32); the fixed-M4 verify lane will refuse it"
        );
    }
    let header = layout(rows, dim, bits, group)?;
    let mut encoded = Dumps::COMPACT.dumps(&header).into_bytes();
    encoded.resize(encoded.len().div_ceil(8) * 8, b' ');
    let data_start = 8 + encoded.len() as u64;
    let region = |name: &str| -> Result<u64> {
        header[name]["data_offsets"][0]
            .as_u64()
            .ok_or_else(|| ForgeError::failed("bad n-gram layout"))
    };
    let end = header
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(name, _)| *name != "__metadata__")
        .filter_map(|(_, info)| info["data_offsets"][1].as_u64())
        .max()
        .unwrap_or(0);
    let total = data_start + end;
    fs::create_dir_all(destination)?;
    let out = destination.join(NGRAM_FILE);
    let partial = destination.join("ngram-table.partial");
    eprintln!(
        "[forge] n-gram table: {} shards, {rows} rows x {dim} -> {bits}-bit/g{group} (BF16)",
        shards.len()
    );
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&partial)?;
    file.write_all(&(encoded.len() as u64).to_le_bytes())?;
    file.write_all(&encoded)?;
    file.set_len(total)?;
    let names: Vec<&str> = if bits == 0 {
        vec!["ngram.weight"]
    } else {
        vec!["ngram.weight", "ngram.scales", "ngram.biases"]
    };
    let mut row = 0usize;
    for (number, (located, count)) in shards.iter().zip(&rows_per).enumerate() {
        let table = source.read(located)?;
        let parts: Vec<Vec<u8>> = if bits == 0 {
            vec![table.data]
        } else {
            let (codes, scales, biases) = quantize(
                &table,
                i32::try_from(bits).map_err(ForgeError::failed)?,
                i32::try_from(group).map_err(ForgeError::failed)?,
            )?;
            if scales.dtype != Dtype::BF16 || biases.dtype != Dtype::BF16 {
                return Err(ForgeError::failed("n-gram scales are not bf16"));
            }
            vec![codes.data, scales.data, biases.data]
        };
        for (name, bytes) in names.iter().zip(parts) {
            let row_bytes = bytes.len() / count;
            file.seek(SeekFrom::Start(
                data_start + region(name)? + (row * row_bytes) as u64,
            ))?;
            file.write_all(&bytes)?;
        }
        file.flush()?;
        mlx_rs::memory::clear_cache()?;
        row += count;
        progress(
            "convert",
            0.30 * ratio(number + 1, shards.len()),
            "ngram_sidecar",
            false,
        )?;
    }
    file.sync_all()?;
    drop(file);
    fs::rename(&partial, &out)?;
    Ok(NgramReport {
        rows,
        dim,
        bytes: total,
    })
}
