//! The header of a safetensors file, for tensors read row by row from a
//! memory map instead of loaded whole.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::Deserialize;

use crate::{Error, Result};

/// One tensor's entry in a safetensors header.
#[derive(Debug, Clone, Deserialize)]
pub struct TensorEntry {
    /// The safetensors dtype name, for example `U32` or `BF16`.
    pub dtype: String,
    /// The tensor's shape.
    pub shape: Vec<u64>,
    /// Byte range of the tensor's data, counted from the end of the header.
    pub data_offsets: [u64; 2],
}

/// A parsed safetensors header.
#[derive(Debug, Clone)]
pub struct SafetensorsHeader {
    /// The tensors by name.
    pub tensors: BTreeMap<String, TensorEntry>,
    /// The `__metadata__` strings, when present.
    pub metadata: BTreeMap<String, String>,
    /// Where tensor data starts in the file.
    pub data_start: u64,
}

impl SafetensorsHeader {
    /// Read the header of the safetensors file at `path`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read or its header is not valid JSON.
    pub fn read(path: &Path) -> Result<Self> {
        let io = |source| Error::Io {
            path: path.display().to_string(),
            source,
        };
        let mut file = File::open(path).map_err(io)?;
        let mut len_bytes = [0_u8; 8];
        file.read_exact(&mut len_bytes).map_err(io)?;
        let len = u64::from_le_bytes(len_bytes);
        let len_usize = usize::try_from(len)
            .map_err(|_| Error::Format(format!("{}: header too large", path.display())))?;
        let mut header = vec![0_u8; len_usize];
        file.read_exact(&mut header).map_err(io)?;
        let raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)
            .map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, value) in raw {
            if name == "__metadata__" {
                if let serde_json::Value::Object(map) = value {
                    for (key, item) in map {
                        if let serde_json::Value::String(text) = item {
                            metadata.insert(key, text);
                        }
                    }
                }
                continue;
            }
            let entry: TensorEntry = serde_json::from_value(value)
                .map_err(|e| Error::Format(format!("{}: {name}: {e}", path.display())))?;
            tensors.insert(name, entry);
        }
        Ok(Self {
            tensors,
            metadata,
            data_start: 8 + len,
        })
    }
}
