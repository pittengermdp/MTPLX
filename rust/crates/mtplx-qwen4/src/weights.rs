//! The text model's tensors from the pack's `model-*.safetensors` shards.

use std::collections::HashMap;
use std::path::Path;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::{DenseLinear, QuantizedLinear, QuantizedSwitch};

use crate::config::Config;
use crate::{Error, Result};

const TEXT_PREFIX: &str = "language_model.";

/// Tensors by name, without the `language_model.` prefix. MLX loads them
/// lazily: a tensor's bytes are read when a graph first evaluates it.
pub struct Weights {
    tensors: HashMap<String, Array>,
    config: Config,
}

impl Weights {
    /// Load every text tensor of the pack's model shards (not the vision tower,
    /// the MTP sidecar or the n-gram table, which live in other files).
    ///
    /// # Errors
    ///
    /// Fails when the shard index is missing or a shard cannot be loaded.
    pub fn load(pack: &Path, config: Config) -> Result<Self> {
        let index_path = pack.join("model.safetensors.index.json");
        let text = std::fs::read_to_string(&index_path).map_err(|source| Error::Io {
            path: index_path.display().to_string(),
            source,
        })?;
        let index: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("{}: {e}", index_path.display())))?;
        let map = index
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| {
                Error::Config("model.safetensors.index.json has no weight_map".into())
            })?;
        let mut shards: Vec<&str> = map
            .iter()
            .filter(|(name, _)| name.starts_with(TEXT_PREFIX))
            .filter_map(|(_, file)| file.as_str())
            .collect();
        shards.sort_unstable();
        shards.dedup();
        let mut tensors = HashMap::new();
        for shard in shards {
            let path = pack.join(shard);
            let loaded = Array::load_safetensors(&path)
                .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
            let kept: Vec<(String, Array)> = loaded
                .into_iter()
                .filter_map(|(name, array)| {
                    name.strip_prefix(TEXT_PREFIX)
                        .map(|rest| (rest.to_owned(), array))
                })
                .collect();
            // Read the shard now, as the Python loader does, so a loaded model
            // is resident and the first request does not pay for the reads.
            mtplx_mlx::mlx_rs::transforms::eval(kept.iter().map(|(_, a)| a))?;
            tensors.extend(kept);
        }
        Ok(Self { tensors, config })
    }

    /// The pack's config.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Take the tensor `name` out of the set.
    ///
    /// # Errors
    ///
    /// Fails when the pack has no such tensor.
    pub fn take(&mut self, name: &str) -> Result<Array> {
        self.tensors
            .remove(name)
            .ok_or_else(|| Error::MissingTensor(name.to_owned()))
    }

    /// Take the quantized linear at module path `module`.
    ///
    /// # Errors
    ///
    /// Fails when one of its three tensors is missing.
    pub fn quantized(&mut self, module: &str) -> Result<QuantizedLinear> {
        let q = self
            .config
            .quantization_for(&format!("{TEXT_PREFIX}{module}"));
        Ok(QuantizedLinear {
            weight: self.take(&format!("{module}.weight"))?,
            scales: self.take(&format!("{module}.scales"))?,
            biases: self.take(&format!("{module}.biases"))?,
            group_size: q.group_size,
            bits: q.bits,
        })
    }

    /// Take the quantized expert stack at module path `module`.
    ///
    /// # Errors
    ///
    /// Fails when one of its three tensors is missing.
    pub fn quantized_switch(&mut self, module: &str) -> Result<QuantizedSwitch> {
        let q = self
            .config
            .quantization_for(&format!("{TEXT_PREFIX}{module}"));
        Ok(QuantizedSwitch {
            weight: self.take(&format!("{module}.weight"))?,
            scales: self.take(&format!("{module}.scales"))?,
            biases: self.take(&format!("{module}.biases"))?,
            group_size: q.group_size,
            bits: q.bits,
        })
    }

    /// Take the dense linear at module path `module`.
    ///
    /// # Errors
    ///
    /// Fails when its weight is missing.
    pub fn dense(&mut self, module: &str) -> Result<DenseLinear> {
        Ok(DenseLinear {
            weight: self.take(&format!("{module}.weight"))?,
        })
    }

    /// Names not taken by the model, for a load report.
    #[must_use]
    pub fn leftover(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tensors.keys().cloned().collect();
        names.sort_unstable();
        names
    }
}
