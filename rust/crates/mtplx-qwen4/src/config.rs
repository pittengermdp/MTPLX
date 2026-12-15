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
    /// `mrope_section`: the frequency pairs of the t, h and w axes an image
    /// row rotates by (empty: image rows rotate as text).
    #[serde(default)]
    pub mrope_section: Vec<i32>,
    /// Whether the axes take the pairs in turn (`mrope_interleaved`).
    #[serde(default)]
    pub mrope_interleaved: bool,
}

fn default_rope_type() -> String {
    "default".to_owned()
}

/// Whether a rotary embedding of `pairs` rotated pairs rotates image rows
/// at three-axis positions by `section` (`mrope_section`): Python builds the
/// M-RoPE axes when the section is not empty and its pairs fit the rotated
/// ones; otherwise image rows rotate as text.
#[must_use]
pub fn rotates_image_rows(section: &[i32], pairs: i32) -> bool {
    !section.is_empty() && section.iter().sum::<i32>() <= pairs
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

    /// Whether image rows rotate at three-axis positions
    /// ([`rotates_image_rows`] of the pack's `mrope_section` and rotated
    /// pairs), read from the config alone.
    #[must_use]
    pub fn rotates_image_rows(&self) -> bool {
        rotates_image_rows(&self.rope_parameters.mrope_section, self.rotary_dim() / 2)
    }

    /// Whether the zero-based layer `index` carries a PLE block.
    #[must_use]
    pub fn has_ple(&self, index: usize) -> bool {
        self.ple_layer_ids.contains(&(index + 1))
    }
}

/// How a module's weights are quantized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantMode {
    /// MLX's affine quantization: `weight`, `scales` and `biases`.
    #[default]
    Affine,
    /// `lut4_lm` (`Lut4SwitchLinear`, `qwen4_exp.py:3291`): 4-bit Lloyd-Max
    /// codes under `lut4_weight` with scales and no biases, over inputs
    /// rotated by a Hadamard transform of `hadamard_block` columns.
    Lut4 {
        /// 32, or 0 for no rotation; `None` when the entry leaves it out,
        /// and the reader then takes 32 when the module has
        /// `hadamard_in_signs` and 0 when it has none, as
        /// `_lut4_meta_for_module` (`qwen4_exp.py:5338`) does.
        hadamard_block: Option<i32>,
        /// The entry's group size, which the module's shapes must agree
        /// with; `None` when the entry leaves it out, and the shapes alone
        /// give it, as `Lut4SwitchLinear.to_quantized` checks a group only
        /// when given one (`qwen4_exp.py:3375`).
        group_size: Option<i32>,
    },
}

/// Quantization of the pack, or of one of its modules.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct Quantization {
    /// Columns per group.
    pub group_size: i32,
    /// Bits per weight.
    pub bits: i32,
    /// The format. The pack-wide default is affine.
    #[serde(skip)]
    pub mode: QuantMode,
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
        Self::parse(&text, &path.display().to_string())
    }

    /// Parse the text of a `config.json` read from `origin`.
    ///
    /// # Errors
    ///
    /// Fails when a field the model needs is absent, or the pack-wide
    /// quantization is not affine.
    pub fn parse(text: &str, origin: &str) -> Result<Self> {
        let raw: PackConfig =
            serde_json::from_str(text).map_err(|e| Error::Config(format!("{origin}: {e}")))?;
        if let Some(mode) = raw
            .quantization
            .get("mode")
            .and_then(serde_json::Value::as_str)
            && mode != "affine"
        {
            return Err(Error::Unsupported(format!(
                "{origin}: pack-wide quantization mode {mode}"
            )));
        }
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
    ///
    /// # Errors
    ///
    /// Fails when the module's entry names a mode other than `affine` and
    /// `lut4_lm`, or a `lut4_lm` entry asks for what `Lut4SwitchLinear`
    /// refuses (`to_quantized`, `qwen4_exp.py:3364`): bits other than 4, a
    /// `weight_key` other than `lut4_weight`, a `sign_mode` other than `pre`,
    /// or a `hadamard_block` other than 0 and 32.
    pub fn quantization_for(&self, path: &str) -> Result<Quantization> {
        let Some(entry) = self.overrides.get(path) else {
            return Ok(self.quantization);
        };
        let read = |key: &str| {
            entry
                .get(key)
                .and_then(serde_json::Value::as_i64)
                .and_then(|v| i32::try_from(v).ok())
        };
        let text = |key: &str| entry.get(key).and_then(serde_json::Value::as_str);
        match text("mode") {
            None | Some("affine") => Ok(Quantization {
                group_size: read("group_size").unwrap_or(self.quantization.group_size),
                bits: read("bits").unwrap_or(self.quantization.bits),
                mode: QuantMode::Affine,
            }),
            Some("lut4_lm") => {
                if let Some(bits) = read("bits")
                    && bits != 4
                {
                    return Err(Error::Config(format!("{path}: lut4_lm with {bits} bits")));
                }
                if let Some(key) = text("weight_key")
                    && key != "lut4_weight"
                {
                    return Err(Error::Config(format!("{path}: lut4_lm weight_key {key}")));
                }
                if let Some(sign_mode) = text("sign_mode")
                    && sign_mode != "pre"
                {
                    return Err(Error::Config(format!(
                        "{path}: lut4_lm sign_mode {sign_mode}"
                    )));
                }
                let hadamard_block = read("hadamard_block");
                if let Some(block) = hadamard_block
                    && block != 0
                    && block != 32
                {
                    return Err(Error::Config(format!(
                        "{path}: lut4_lm hadamard_block {block}"
                    )));
                }
                let group_size = read("group_size");
                Ok(Quantization {
                    group_size: group_size.unwrap_or(32),
                    bits: 4,
                    mode: QuantMode::Lut4 {
                        hadamard_block,
                        group_size,
                    },
                })
            }
            Some(other) => Err(Error::Unsupported(format!(
                "{path}: quantization mode {other}"
            ))),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::path::PathBuf;

    use serde_json::json;

    use super::{Config, QuantMode};
    use crate::{Error, Result};

    /// A config with the Qwen4-35B-A3B geometry and `quantization` as given.
    pub(crate) fn config(quantization: &serde_json::Value) -> Result<Config> {
        let text = json!({
            "text_config": {
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention",
                    "linear_attention", "full_attention"],
                "hc_count": 4,
                "hc_lowrank": 256,
                "head_dim": 256,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "vocab_size": 248_320,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {"rope_theta": 10_000_000.0},
                "eos_token_id": 248_046
            },
            "quantization": quantization
        });
        Config::parse(&text.to_string(), "test config")
    }

    /// The pack-wide default, 4-bit groups of 32 as the Optimized-Speed pack's.
    pub(crate) fn speed_defaults() -> serde_json::Value {
        json!({"bits": 4, "group_size": 32, "mode": "affine"})
    }

    fn with_entry(entry: &serde_json::Value) -> Result<Config> {
        let mut q = speed_defaults();
        q["m.switch_mlp.gate_proj"] = entry.clone();
        config(&q)
    }

    fn lut4_entry() -> serde_json::Value {
        json!({"bits": 4, "group_size": 32, "hadamard_block": 32,
            "mode": "lut4_lm", "sign_mode": "pre", "weight_key": "lut4_weight"})
    }

    fn rejected(entry: &serde_json::Value) -> Result<String> {
        match with_entry(entry)?.quantization_for("m.switch_mlp.gate_proj") {
            Err(Error::Config(message)) => Ok(message),
            other => panic!("accepted or failed otherwise: {other:?}"),
        }
    }

    /// The Optimized-Speed pack's routed-expert entry reads as `lut4_lm`.
    #[test]
    fn a_lut4_entry_reads_as_lut4() -> Result<()> {
        let q = with_entry(&lut4_entry())?.quantization_for("m.switch_mlp.gate_proj")?;
        assert_eq!(
            q.mode,
            QuantMode::Lut4 {
                hadamard_block: Some(32),
                group_size: Some(32),
            }
        );
        assert_eq!((q.bits, q.group_size), (4, 32));
        Ok(())
    }

    /// An entry without `hadamard_block`, `sign_mode` or `weight_key` takes
    /// Python's defaults: the block from the signs, "pre", `lut4_weight`.
    #[test]
    fn a_bare_lut4_entry_leaves_the_block_to_the_signs() -> Result<()> {
        let entry = json!({"bits": 4, "group_size": 64, "mode": "lut4_lm"});
        let q = with_entry(&entry)?.quantization_for("m.switch_mlp.gate_proj")?;
        assert_eq!(
            q.mode,
            QuantMode::Lut4 {
                hadamard_block: None,
                group_size: Some(64),
            }
        );
        assert_eq!(q.group_size, 64);
        Ok(())
    }

    /// An entry of `mode` alone reads as 4 bits with the group left to the
    /// shapes, even where the pack's default is 8-bit groups of 64: the
    /// defaults are affine and `to_quantized` checks only what it is given.
    #[test]
    fn a_mode_only_lut4_entry_ignores_the_affine_defaults() -> Result<()> {
        let mut q = json!({"bits": 8, "group_size": 64, "mode": "affine"});
        q["m.switch_mlp.gate_proj"] = json!({"mode": "lut4_lm"});
        let q = config(&q)?.quantization_for("m.switch_mlp.gate_proj")?;
        assert_eq!(q.bits, 4);
        assert_eq!(
            q.mode,
            QuantMode::Lut4 {
                hadamard_block: None,
                group_size: None,
            }
        );
        Ok(())
    }

    /// `lut4_lm` entries `Lut4SwitchLinear.to_quantized` refuses are refused.
    #[test]
    fn lut4_entries_python_refuses_are_refused() -> Result<()> {
        let mut eight = lut4_entry();
        eight["bits"] = json!(8);
        assert!(rejected(&eight)?.contains("8 bits"));
        let mut key = lut4_entry();
        key["weight_key"] = json!("weight");
        assert!(rejected(&key)?.contains("weight_key weight"));
        let mut sign = lut4_entry();
        sign["sign_mode"] = json!("post");
        assert!(rejected(&sign)?.contains("sign_mode post"));
        let mut block = lut4_entry();
        block["hadamard_block"] = json!(64);
        assert!(rejected(&block)?.contains("hadamard_block 64"));
        Ok(())
    }

    /// Affine entries read as before: their own bits and group, or the
    /// pack's default for a module without an entry.
    #[test]
    fn affine_entries_keep_their_bits_and_group() -> Result<()> {
        let c = with_entry(&json!({"bits": 8, "group_size": 64, "mode": "affine"}))?;
        let q = c.quantization_for("m.switch_mlp.gate_proj")?;
        assert_eq!((q.bits, q.group_size, q.mode), (8, 64, QuantMode::Affine));
        let q = c.quantization_for("m.switch_mlp.up_proj")?;
        assert_eq!((q.bits, q.group_size, q.mode), (4, 32, QuantMode::Affine));
        let no_mode = with_entry(&json!({"bits": 8, "group_size": 64}))?;
        let q = no_mode.quantization_for("m.switch_mlp.gate_proj")?;
        assert_eq!((q.bits, q.group_size, q.mode), (8, 64, QuantMode::Affine));
        Ok(())
    }

    /// A mode the port does not read is unsupported, per module or pack-wide.
    #[test]
    fn other_modes_are_unsupported() -> Result<()> {
        let c = with_entry(&json!({"bits": 4, "group_size": 32, "mode": "mxfp4"}))?;
        assert!(matches!(
            c.quantization_for("m.switch_mlp.gate_proj"),
            Err(Error::Unsupported(_))
        ));
        let pack_wide = config(&json!({"bits": 4, "group_size": 32, "mode": "lut4_lm"}));
        assert!(matches!(pack_wide, Err(Error::Unsupported(_))));
        Ok(())
    }

    /// The pack `env` names, or `~/.mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-{variant}`,
    /// when this Mac has it. Tests that use it read files only, never tensors.
    fn local_pack(env: &str, variant: &str) -> Option<PathBuf> {
        let pack = std::env::var_os(env).map_or_else(
            || {
                let home = std::env::var_os("HOME")?;
                Some(PathBuf::from(home).join(format!(
                    ".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-{variant}"
                )))
            },
            |p| Some(PathBuf::from(p)),
        )?;
        if pack.join("config.json").is_file() {
            Some(pack)
        } else {
            eprintln!("no {variant} pack at {}: skipped", pack.display());
            None
        }
    }

    /// The Optimized-Speed pack (`MTPLX_SPEED_PACK`), when this Mac has it.
    pub(crate) fn speed_pack() -> Option<PathBuf> {
        local_pack("MTPLX_SPEED_PACK", "Optimized-Speed")
    }

    /// The Optimized-Quality pack (`MTPLX_QUALITY_PACK`), when this Mac has it.
    pub(crate) fn quality_pack() -> Option<PathBuf> {
        local_pack("MTPLX_QUALITY_PACK", "Optimized-Quality")
    }

    /// The Optimized-Speed pack's own `config.json` (read, nothing loaded):
    /// gate and up are `lut4_lm` in all 40 layers, `down_proj` in the 21
    /// layers the pack's headers give and affine 8-bit groups of 64 in the
    /// other 19.
    #[test]
    fn the_speed_pack_config_reads() -> Result<()> {
        let Some(pack) = speed_pack() else {
            return Ok(());
        };
        let c = Config::read(&pack)?;
        let lut4_down = [
            1, 3, 5, 6, 7, 9, 14, 16, 17, 18, 20, 21, 24, 25, 29, 30, 35, 36, 37, 38, 39,
        ];
        let lut4 = QuantMode::Lut4 {
            hadamard_block: Some(32),
            group_size: Some(32),
        };
        for layer in 0..c.text.num_hidden_layers {
            let module =
                |part: &str| format!("language_model.model.layers.{layer}.mlp.switch_mlp.{part}");
            for part in ["gate_proj", "up_proj"] {
                let q = c.quantization_for(&module(part))?;
                assert_eq!(
                    (q.mode, q.bits, q.group_size),
                    (lut4, 4, 32),
                    "{layer} {part}"
                );
            }
            let down = c.quantization_for(&module("down_proj"))?;
            if lut4_down.contains(&layer) {
                assert_eq!(
                    (down.mode, down.bits, down.group_size),
                    (lut4, 4, 32),
                    "{layer}"
                );
            } else {
                assert_eq!(
                    (down.mode, down.bits, down.group_size),
                    (QuantMode::Affine, 8, 64),
                    "{layer}"
                );
            }
        }
        Ok(())
    }

    /// The Optimized-Quality pack's own `config.json` (read, nothing loaded)
    /// reads as before: every entry affine, with its own bits and group or
    /// the pack's default where it leaves one out.
    #[test]
    fn the_quality_pack_config_reads_as_before() -> Result<()> {
        let Some(pack) = quality_pack() else {
            return Ok(());
        };
        let c = Config::read(&pack)?;
        assert!(!c.overrides.is_empty());
        for (path, entry) in &c.overrides {
            let q = c.quantization_for(path)?;
            let own = |key: &str, default: i32| {
                entry
                    .get(key)
                    .and_then(serde_json::Value::as_i64)
                    .map_or(default, |v| i32::try_from(v).unwrap_or(-1))
            };
            assert_eq!(q.mode, QuantMode::Affine, "{path}");
            assert_eq!(q.bits, own("bits", c.quantization.bits), "{path}");
            assert_eq!(
                q.group_size,
                own("group_size", c.quantization.group_size),
                "{path}"
            );
        }
        Ok(())
    }
}
