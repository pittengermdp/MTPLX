//! A source checkpoint on disk: its config, weight map and tensor headers,
//! read without loading any tensor until one is asked for.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::safetensors::{Dtype, Entry, Header, Tensor, read_bytes};
use crate::{ForgeError, Result};

/// A located tensor: its file and header entry.
#[derive(Clone, Debug)]
pub struct Located {
    /// The file name, relative to the checkpoint.
    pub file: String,
    /// The header entry.
    pub entry: Entry,
}

impl Located {
    /// The dtype.
    ///
    /// # Errors
    ///
    /// Fails on a dtype safetensors does not name.
    pub fn dtype(&self) -> Result<Dtype> {
        Dtype::from_name(&self.entry.dtype)
            .ok_or_else(|| ForgeError::failed(format!("unsupported dtype {}", self.entry.dtype)))
    }

    /// The shape, as sizes.
    ///
    /// # Errors
    ///
    /// Fails on a negative dimension.
    pub fn shape(&self) -> Result<Vec<usize>> {
        self.entry
            .shape
            .iter()
            .map(|&dim| usize::try_from(dim).map_err(ForgeError::failed))
            .collect()
    }
}

/// A checkpoint directory.
pub struct Source {
    /// The directory.
    pub root: PathBuf,
    /// `config.json`.
    pub config: Value,
    /// The weight map (`model.safetensors.index.json`, or the single file's
    /// header), in file order.
    pub weight_map: Vec<(String, String)>,
    headers: HashMap<String, Header>,
}

impl Source {
    /// Open the checkpoint at `root`: read its config, weight map and the
    /// headers of every file the map names.
    ///
    /// # Errors
    ///
    /// Fails when the config, the index or a header cannot be read.
    pub fn open(root: &Path) -> Result<Self> {
        let config: Value = serde_json::from_str(&fs::read_to_string(root.join("config.json"))?)?;
        let index = root.join("model.safetensors.index.json");
        let weight_map: Vec<(String, String)> = if index.is_file() {
            let index: Value = serde_json::from_str(&fs::read_to_string(&index)?)?;
            index["weight_map"]
                .as_object()
                .ok_or_else(|| ForgeError::failed("index has no weight_map"))?
                .iter()
                .map(|(key, file)| (key.clone(), file.as_str().unwrap_or_default().to_string()))
                .collect()
        } else if root.join("model.safetensors").is_file() {
            Header::read(&root.join("model.safetensors"))?
                .entries
                .into_iter()
                .map(|entry| (entry.key, "model.safetensors".to_string()))
                .collect()
        } else {
            return Err(ForgeError::usage(format!(
                "qwen4_exp lane failed: no model.safetensors.index.json or model.safetensors in {}",
                root.display()
            )));
        };
        let mut headers = HashMap::new();
        for (_, file) in &weight_map {
            if !headers.contains_key(file) {
                headers.insert(file.clone(), Header::read(&root.join(file))?);
            }
        }
        Ok(Self {
            root: root.to_path_buf(),
            config,
            weight_map,
            headers,
        })
    }

    /// The tensor named `key`, where the weight map puts it.
    ///
    /// # Errors
    ///
    /// Fails when the map does not name it or its file does not hold it.
    pub fn locate(&self, key: &str) -> Result<Located> {
        let file = self
            .weight_map
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, file)| file)
            .ok_or_else(|| ForgeError::failed(format!("source has no tensor {key}")))?;
        let entry = self.headers[file]
            .get(key)
            .ok_or_else(|| ForgeError::failed(format!("{file} has no tensor {key}")))?
            .clone();
        Ok(Located {
            file: file.clone(),
            entry,
        })
    }

    /// Every tensor of the files, file by file (sorted file names) in header
    /// order: what `mx.load` over the sorted files yields.
    #[must_use]
    pub fn all_tensors(&self) -> Vec<Located> {
        let mut files: Vec<&String> = self.headers.keys().collect();
        files.sort();
        files
            .into_iter()
            .flat_map(|file| {
                self.headers[file].entries.iter().map(|entry| Located {
                    file: file.clone(),
                    entry: entry.clone(),
                })
            })
            .collect()
    }

    /// Read a tensor's bytes.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read.
    pub fn read(&self, located: &Located) -> Result<Tensor> {
        let header = &self.headers[&located.file];
        let data = read_bytes(&self.root.join(&located.file), header, &located.entry)?;
        Ok(Tensor {
            dtype: located.dtype()?,
            shape: located.shape()?,
            data,
        })
    }

    /// Read the tensor named `key`.
    ///
    /// # Errors
    ///
    /// Fails when it cannot be found or read.
    pub fn read_key(&self, key: &str) -> Result<Tensor> {
        self.read(&self.locate(key)?)
    }
}
