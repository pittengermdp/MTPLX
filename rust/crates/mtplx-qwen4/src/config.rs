//! The pack's `config.json`, the fields the text model reads.

use std::path::Path;

use serde::Deserialize;

use crate::{Error, Result};

/// What a decoder layer mixes tokens with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    /// A gated delta-rule (GDN) layer.
    LinearAttention,
    /// A full softmax attention layer (with the QSA indexer in the pack).
    FullAttention,
}

/// `rope_parameters` of the text config.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    /// The rotary embedding base.
    pub rope_theta: f64,
    /// `default` (plain) or `yarn`.
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    /// Fraction of the head dimension that is rotated.
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
}

fn default_rope_type() -> String {
    "default".to_owned()
}

/// `text_config` of the pack.
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    /// Width of one residual stream.
    pub hidden_size: i32,
    /// Number of decoder layers.
    pub num_hidden_layers: usize,
    /// Kind of each layer.
    pub layer_types: Vec<LayerType>,
    /// Hyper-connection streams.
    pub hc_count: i32,
    /// Rank of the hyper-connection mix.
    pub hc_lowrank: i32,
    /// Attention head width.
    pub head_dim: i32,
    /// Attention query heads.
    pub num_attention_heads: i32,
    /// Attention key/value heads.
    pub num_key_value_heads: i32,
    /// GDN key heads.
    pub linear_num_key_heads: i32,
    /// GDN value heads.
    pub linear_num_value_heads: i32,
    /// GDN key head width.
    pub linear_key_head_dim: i32,
    /// GDN value head width.
    pub linear_value_head_dim: i32,
    /// GDN causal conv kernel width.
    pub linear_conv_kernel_dim: i32,
    /// Routed experts.
    pub num_experts: i32,
    /// Experts per token.
    pub num_experts_per_tok: i32,
    /// Hidden width of one routed expert.
    pub moe_intermediate_size: i32,
    /// Hidden width of the shared expert.
    pub shared_expert_intermediate_size: i32,
    /// Vocabulary size.
    pub vocab_size: i32,
    /// RMS norm epsilon.
    pub rms_norm_eps: f64,
    /// Rotary embedding settings.
    pub rope_parameters: RopeParameters,
    /// Fraction of the head dimension that is rotated, when not in `rope_parameters`.
    #[serde(default)]
    pub partial_rotary_factor: Option<f64>,
    /// One-based indices of the layers that carry a PLE block.
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    /// PLE short-conv kernel width.
    #[serde(default)]
    pub ple_conv_kernel_size: i32,
    /// PLE embedding width.
    #[serde(default)]
    pub ple_embed_dim: i32,
    /// Longest n-gram the PLE hashes.
    #[serde(default)]
    pub ngram_size: i32,
    /// Hash heads per n-gram length.
    #[serde(default)]
    pub heads_per_ngram: i32,
    /// End-of-sequence id (the first when a list).
    pub eos_token_id: serde_json::Value,
    /// Whether the LM head shares the embedding.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// QSA indexer query heads (0: no indexer).
    #[serde(default)]
    pub indexer_n_heads: i32,
    /// QSA indexer key heads.
    #[serde(default)]
    pub indexer_kv_heads: i32,
    /// QSA indexer head width.
    #[serde(default)]
    pub indexer_head_dim: i32,
    /// Keys each query attends to past the dense regime (`block_topk` blocks
    /// of `indexer_compress_ratio` keys).
    #[serde(default)]
    pub indexer_budget: i32,
    /// Keys per pooled block.
    #[serde(default)]
    pub indexer_compress_ratio: i32,
    /// The longest context the model was built for (0 when the config omits it).
    #[serde(default)]
    pub max_position_embeddings: i64,
}

impl TextConfig {
    /// The first end-of-sequence id, as `TextArgs.eos_id` reads it.
    ///
    /// # Errors
    ///
    /// Fails when `eos_token_id` is neither an integer nor a list of them.
    pub fn eos_id(&self) -> Result<i64> {
        let value = match &self.eos_token_id {
            serde_json::Value::Array(items) => items.first().cloned(),
            other => Some(other.clone()),
        };
        value
            .and_then(|v| v.as_i64())
            .ok_or_else(|| Error::Config("eos_token_id is not an integer".to_owned()))
    }

    /// Number of rotated dimensions per head.
    #[must_use]
    pub fn rotary_dim(&self) -> i32 {
        let factor = self
            .rope_parameters
            .partial_rotary_factor
            .or(self.partial_rotary_factor)
            .unwrap_or(1.0);
        let dims = f64::from(self.head_dim) * factor;
        // A whole number of dimensions by construction of the config.
        let mut rotary = 0;
        while f64::from(rotary + 2) <= dims {
            rotary += 2;
        }
        rotary
    }

    /// Whether the zero-based layer `index` carries a PLE block.
    #[must_use]
    pub fn has_ple(&self, index: usize) -> bool {
        self.ple_layer_ids.contains(&(index + 1))
    }
}

/// Default affine quantization of the pack.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Quantization {
    /// Columns per group.
    pub group_size: i32,
    /// Bits per weight.
    pub bits: i32,
}

#[derive(Deserialize)]
struct PackConfig {
    text_config: TextConfig,
    quantization: serde_json::Map<String, serde_json::Value>,
}

/// The parts of `config.json` the model reads.
#[derive(Debug, Clone)]
pub struct Config {
    /// The text model.
    pub text: TextConfig,
    /// The default quantization.
    pub quantization: Quantization,
    /// Per-module quantization overrides, keyed by module path.
    pub overrides: serde_json::Map<String, serde_json::Value>,
}

impl Config {
    /// Read `config.json` from the pack directory.
    ///
    /// # Errors
    ///
    /// Fails when the file is missing or a field the model needs is absent.
    pub fn read(pack: &Path) -> Result<Self> {
        let path = pack.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        let raw: PackConfig = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let mut defaults = serde_json::Map::new();
        let mut overrides = serde_json::Map::new();
        for (key, value) in raw.quantization {
            if value.is_object() {
                overrides.insert(key, value);
            } else {
                defaults.insert(key, value);
            }
        }
        let quantization: Quantization =
            serde_json::from_value(serde_json::Value::Object(defaults))
                .map_err(|e| Error::Config(format!("quantization: {e}")))?;
        Ok(Self {
            text: raw.text_config,
            quantization,
            overrides,
        })
    }

    /// Quantization of the module at `path` (without `.weight`).
    #[must_use]
    pub fn quantization_for(&self, path: &str) -> Quantization {
        let Some(entry) = self.overrides.get(path) else {
            return self.quantization;
        };
        let read = |key: &str, fallback: i32| {
            entry
                .get(key)
                .and_then(serde_json::Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
                .unwrap_or(fallback)
        };
        Quantization {
            group_size: read("group_size", self.quantization.group_size),
            bits: read("bits", self.quantization.bits),
        }
    }
}
