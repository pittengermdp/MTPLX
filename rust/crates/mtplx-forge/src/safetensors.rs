//! Safetensors files: the header reader, and the two writers the forge needs.
//!
//! [`write_mlx`] writes the file `mx.save_safetensors` writes, byte for byte.
//! MLX keeps the tensors in a `std::unordered_map` and writes them in that
//! map's iteration order, which depends on the order they were inserted; the
//! header is nlohmann's: keys sorted, compact, not padded. The writer asks an
//! mlx-c map, filled in the same insertion order, for that iteration order
//! (mlx-rs's own `save_safetensors` copies the map and writes the reverse).
//!
//! [`write_plain`] is the simple layout the synthetic test sources use.

use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::pyjson::Dumps;
use crate::{ForgeError, Result};

/// A tensor dtype as safetensors names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    /// `BOOL`.
    Bool,
    /// `U8`.
    U8,
    /// `U16`.
    U16,
    /// `U32`.
    U32,
    /// `U64`.
    U64,
    /// `I8`.
    I8,
    /// `I16`.
    I16,
    /// `I32`.
    I32,
    /// `I64`.
    I64,
    /// `F16`.
    F16,
    /// `BF16`.
    BF16,
    /// `F32`.
    F32,
}

impl Dtype {
    /// The safetensors name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bool => "BOOL",
            Self::U8 => "U8",
            Self::U16 => "U16",
            Self::U32 => "U32",
            Self::U64 => "U64",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F32 => "F32",
        }
    }

    /// Bytes per element.
    #[must_use]
    pub const fn size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 => 8,
        }
    }

    /// The dtype a safetensors name stands for.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "BOOL" => Self::Bool,
            "U8" => Self::U8,
            "U16" => Self::U16,
            "U32" => Self::U32,
            "U64" => Self::U64,
            "I8" => Self::I8,
            "I16" => Self::I16,
            "I32" => Self::I32,
            "I64" => Self::I64,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "F32" => Self::F32,
            _ => return None,
        })
    }
}

/// A tensor held in memory: row-major little-endian bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    /// The element type.
    pub dtype: Dtype,
    /// The shape.
    pub shape: Vec<usize>,
    /// `shape.iter().product() * dtype.size()` bytes.
    pub data: Vec<u8>,
}

impl Tensor {
    /// Element count.
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One header entry, as the file states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// The tensor name.
    pub key: String,
    /// The dtype name, unvalidated (`inventory` checks it).
    pub dtype: String,
    /// The shape.
    pub shape: Vec<i64>,
    /// Start of the data, from the end of the header.
    pub begin: u64,
    /// End of the data, from the end of the header.
    pub end: u64,
}

/// A parsed header.
#[derive(Clone, Debug)]
pub struct Header {
    /// The entries in the order the header lists them.
    pub entries: Vec<Entry>,
    /// `__metadata__`, when present.
    pub metadata: Option<Value>,
    /// Where tensor data starts: 8 plus the header length.
    pub data_start: u64,
}

impl Header {
    /// Read the header of the file at `path`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read or the header is not a safetensors
    /// header.
    pub fn read(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut size = [0u8; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        let mut text = vec![0u8; usize::try_from(size).map_err(ForgeError::failed)?];
        file.read_exact(&mut text)?;
        let parsed: Map<String, Value> = serde_json::from_slice(&text)?;
        let mut entries = Vec::new();
        let mut metadata = None;
        for (key, info) in parsed {
            if key == "__metadata__" {
                metadata = Some(info);
                continue;
            }
            let bad = || ForgeError::failed(format!("bad safetensors header entry {key}"));
            let dtype = info["dtype"].as_str().ok_or_else(bad)?.to_string();
            let shape = info["shape"]
                .as_array()
                .ok_or_else(bad)?
                .iter()
                .map(|dim| dim.as_i64().ok_or_else(bad))
                .collect::<Result<Vec<i64>>>()?;
            let offsets = info["data_offsets"].as_array().ok_or_else(bad)?;
            let (begin, end) = match offsets.as_slice() {
                [begin, end] => (
                    begin.as_u64().ok_or_else(bad)?,
                    end.as_u64().ok_or_else(bad)?,
                ),
                _ => return Err(bad()),
            };
            entries.push(Entry {
                key,
                dtype,
                shape,
                begin,
                end,
            });
        }
        Ok(Self {
            entries,
            metadata,
            data_start: 8 + size,
        })
    }

    /// The entry named `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Entry> {
        self.entries.iter().find(|entry| entry.key == key)
    }
}

/// Read one tensor's bytes from `path`.
///
/// # Errors
///
/// Fails when the file cannot be read.
pub fn read_bytes(path: &Path, header: &Header, entry: &Entry) -> Result<Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(header.data_start + entry.begin))?;
    let mut data = vec![0u8; usize::try_from(entry.end - entry.begin).map_err(ForgeError::failed)?];
    file.read_exact(&mut data)?;
    Ok(data)
}

/// The order `mx.save_safetensors` writes tensors inserted in `keys` order:
/// the indices of `keys`, in file order.
///
/// # Panics
///
/// Panics when a key holds a NUL byte (no tensor name does).
#[must_use]
pub fn mlx_file_order(keys: &[&str]) -> Vec<usize> {
    let names: Vec<CString> = keys
        .iter()
        .map(|key| CString::new(*key).expect("tensor names hold no NUL"))
        .collect();
    let mut order = Vec::with_capacity(keys.len());
    // SAFETY: every handle is created here and freed before returning; the
    // map copies the key strings, and the iterator's key pointers stay valid
    // while the map lives.
    unsafe {
        let map = mlx_sys::mlx_map_string_to_array_new();
        let value = mlx_sys::mlx_array_new_float(0.0);
        for name in &names {
            mlx_sys::mlx_map_string_to_array_insert(map, name.as_ptr(), value);
        }
        let iterator = mlx_sys::mlx_map_string_to_array_iterator_new(map);
        let mut key: *const std::os::raw::c_char = std::ptr::null();
        let mut item = mlx_sys::mlx_array_new();
        let position: std::collections::HashMap<&str, usize> =
            keys.iter().enumerate().map(|(i, k)| (*k, i)).collect();
        while mlx_sys::mlx_map_string_to_array_iterator_next(&raw mut key, &raw mut item, iterator)
            == 0
        {
            let text = CStr::from_ptr(key).to_string_lossy();
            if let Some(index) = position.get(text.as_ref()) {
                order.push(*index);
            }
        }
        mlx_sys::mlx_array_free(item);
        mlx_sys::mlx_map_string_to_array_iterator_free(iterator);
        mlx_sys::mlx_array_free(value);
        mlx_sys::mlx_map_string_to_array_free(map);
    }
    order
}

/// The header and data layout of an MLX-written file: the header text and the
/// tensors' indices in file order.
#[must_use]
pub fn mlx_layout(
    specs: &[(&str, Dtype, &[usize])],
    metadata: &[(&str, &str)],
) -> (String, Vec<usize>) {
    let keys: Vec<&str> = specs.iter().map(|(key, _, _)| *key).collect();
    let order = mlx_file_order(&keys);
    let mut entries: Vec<(String, Value)> = Vec::with_capacity(specs.len() + 1);
    if !metadata.is_empty() {
        let mut meta: Vec<(&str, &str)> = metadata.to_vec();
        meta.sort_unstable();
        let meta: Map<String, Value> = meta
            .into_iter()
            .map(|(k, v)| (k.to_string(), Value::String(v.to_string())))
            .collect();
        entries.push(("__metadata__".to_string(), Value::Object(meta)));
    }
    let mut offset = 0usize;
    for &index in &order {
        let (key, dtype, shape) = specs[index];
        let bytes = shape.iter().product::<usize>() * dtype.size();
        entries.push((
            key.to_string(),
            json!({"data_offsets": [offset, offset + bytes], "dtype": dtype.name(), "shape": shape}),
        ));
        offset += bytes;
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let header = Dumps::COMPACT
        .ascii(false)
        .dumps(&Value::Object(entries.into_iter().collect()));
    (header, order)
}

/// Write `tensors` (in insertion order) as `mx.save_safetensors` would, with
/// `metadata` as `__metadata__`. `produce(i)` gives the bytes of
/// `specs[i]` when the writer reaches it, so callers can stream.
///
/// # Errors
///
/// Fails when the file cannot be written, `produce` fails, or a produced
/// tensor's size disagrees with its spec.
pub fn write_mlx_with(
    path: &Path,
    specs: &[(&str, Dtype, &[usize])],
    metadata: &[(&str, &str)],
    mut produce: impl FnMut(usize) -> Result<Vec<u8>>,
) -> Result<u64> {
    let (header, order) = mlx_layout(specs, metadata);
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    let mut total = 8 + header.len() as u64;
    for index in order {
        let (key, dtype, shape) = specs[index];
        let data = produce(index)?;
        if data.len() != shape.iter().product::<usize>() * dtype.size() {
            return Err(ForgeError::failed(format!(
                "tensor {key} has the wrong size"
            )));
        }
        out.write_all(&data)?;
        total += data.len() as u64;
    }
    out.flush()?;
    Ok(total)
}

/// Write in-memory tensors (in insertion order) as `mx.save_safetensors` would.
///
/// # Errors
///
/// Fails when the file cannot be written.
pub fn write_mlx(
    path: &Path,
    tensors: &[(String, Tensor)],
    metadata: &[(&str, &str)],
) -> Result<u64> {
    let specs: Vec<(&str, Dtype, &[usize])> = tensors
        .iter()
        .map(|(key, tensor)| (key.as_str(), tensor.dtype, tensor.shape.as_slice()))
        .collect();
    write_mlx_with(path, &specs, metadata, |index| {
        Ok(tensors[index].1.data.clone())
    })
}

/// Write `tensors` in the plain layout of the synthetic sources: keys sorted,
/// `json.dumps(header, separators=(",", ":"))` padded with spaces to 8 bytes,
/// no metadata.
///
/// # Errors
///
/// Fails when the file cannot be written.
pub fn write_plain(path: &Path, tensors: &[(String, Tensor)]) -> Result<()> {
    let mut sorted: Vec<&(String, Tensor)> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let mut header = Map::new();
    let mut offset = 0usize;
    for (key, tensor) in &sorted {
        header.insert(
            key.clone(),
            json!({"dtype": tensor.dtype.name(), "shape": tensor.shape, "data_offsets": [offset, offset + tensor.data.len()]}),
        );
        offset += tensor.data.len();
    }
    let mut text = Dumps::COMPACT.dumps(&Value::Object(header)).into_bytes();
    text.resize(text.len().div_ceil(8) * 8, b' ');
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(&(text.len() as u64).to_le_bytes())?;
    out.write_all(&text)?;
    for (_, tensor) in sorted {
        out.write_all(&tensor.data)?;
    }
    out.flush()?;
    Ok(())
}
