//! The parameter tree of MTPLX's Qwen4 backend (`mtplx/models/qwen4_exp.py`),
//! generated from a checkpoint's `config.json` in `tree_flatten` order.
//!
//! The Python build constructs the model and loads the sanitized weights
//! strictly; the parameters then leave in the order the modules declare them.
//! This module writes that order down per module, so the Rust build can check
//! the sanitized checkpoint against the same names (strict load) and emit the
//! tensors in the same order without constructing a model. A configuration the
//! tables do not cover (split-vocab heads, Hadamard trunks, attention biases)
//! is refused.

use serde_json::{Map, Value};

use crate::{ForgeError, Result};

/// What kind of module holds a parameter: whether `nn.quantize` may replace
/// it (Python checks `hasattr(module, "to_quantized")`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `nn.Linear`.
    Linear,
    /// `nn.Embedding`.
    Embedding,
    /// `SwitchLinear` (routed experts).
    SwitchLinear,
    /// Anything else: norms, convolutions, plain arrays and buffers.
    Plain,
}

impl Kind {
    /// Whether the module has `to_quantized`.
    #[must_use]
    pub const fn quantizable(self) -> bool {
        !matches!(self, Self::Plain)
    }
}

/// One parameter of the tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    /// The full parameter name (`language_model.model.layers.0.mlp.gate.weight`).
    pub key: String,
    /// The module path (`language_model.model.layers.0.mlp.gate`).
    pub module: String,
    /// The kind of the module that owns it.
    pub kind: Kind,
}

/// The text configuration: `text_config` when the config nests one.
#[must_use]
pub fn text_config(config: &Value) -> &Value {
    match config.get("text_config") {
        Some(text @ Value::Object(_)) => text,
        _ => config,
    }
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

fn int(text: &Map<String, Value>, key: &str) -> Result<i64> {
    let value = text
        .get(key)
        .ok_or_else(|| ForgeError::failed(format!("config has no {key}")))?;
    value
        .as_i64()
        .or_else(|| value.as_f64().and_then(crate::pyjson::whole))
        .ok_or_else(|| ForgeError::failed(format!("config {key} is not an integer")))
}

/// The one-based layer ids that carry a PLE block (`ple_layer_ids`).
#[must_use]
pub fn ple_layer_ids(text: &Value) -> Vec<i64> {
    text.get("ple_layer_ids")
        .and_then(Value::as_array)
        .map(|ids| ids.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

/// The zero-based layer whose n-gram table becomes the sidecar
/// (`forge_qwen4_exp.ngram_layer`), or `None` for a trunk without one.
///
/// # Errors
///
/// Fails when the rows sit at more than one layer.
pub fn ngram_layer(config: &Value) -> Result<Option<i64>> {
    let mut layers: Vec<i64> = ple_layer_ids(text_config(config))
        .into_iter()
        .map(|id| id - 1)
        .collect();
    layers.sort_unstable();
    layers.dedup();
    match layers.as_slice() {
        [] => Ok(None),
        [layer] => Ok(Some(*layer)),
        many => Err(ForgeError::usage(format!(
            "qwen4_exp lane failed: n-gram rows at layers {}: the sidecar and the runtime's gather hold one table",
            crate::pyjson::Dumps::DEFAULT.dumps(&Value::from(many.to_vec()))
        ))),
    }
}

struct Builder {
    params: Vec<Param>,
}

impl Builder {
    fn module(&mut self, module: String, kind: Kind) {
        self.params.push(Param {
            key: format!("{module}.weight"),
            module,
            kind,
        });
    }

    fn plain(&mut self, module: &str, leaf: &str) {
        self.params.push(Param {
            key: format!("{module}.{leaf}"),
            module: module.to_string(),
            kind: Kind::Plain,
        });
    }

    fn hyper(&mut self, prefix: &str, combine: bool) {
        self.module(format!("{prefix}.hc_norm"), Kind::Plain);
        self.module(format!("{prefix}.input_mix_weight_down"), Kind::Linear);
        self.module(format!("{prefix}.input_mix_weight_up"), Kind::Linear);
        if combine {
            self.module(format!("{prefix}.block_inject_weight"), Kind::Linear);
        }
    }
}

/// The trunk's parameters (no MTP head, no vision tower, no n-gram table),
/// in `tree_flatten` order, before quantization.
///
/// # Errors
///
/// Fails, naming the gap, on a configuration the tables do not cover.
pub fn body_params(config: &Value) -> Result<Vec<Param>> {
    let text = text_config(config)
        .as_object()
        .ok_or_else(|| ForgeError::failed("config.json is not an object"))?;
    for (key, gap) in [
        ("split_vocab", "split_vocab"),
        ("hadamard", "hadamard_trunk"),
        ("attention_bias", "attention_bias"),
    ] {
        if truthy(text.get(key)) || (key != "attention_bias" && truthy(config.get(key))) {
            return Err(ForgeError::usage(format!(
                "mtplx-rs forge does not build {key} checkpoints yet (rust_port_gap:{gap})"
            )));
        }
    }
    let layers = usize::try_from(int(text, "num_hidden_layers")?).map_err(ForgeError::failed)?;
    let types: Vec<&str> = text
        .get("layer_types")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|item| item.as_str().unwrap_or(""))
                .collect()
        })
        .unwrap_or_default();
    if types.len() < layers {
        return Err(ForgeError::failed(
            "config layer_types does not cover every layer",
        ));
    }
    let ple = ple_layer_ids(&Value::Object(text.clone()));
    let moe = truthy(text.get("num_experts"));
    let indexer = truthy(text.get("indexer_n_heads"));
    let mut tree = Builder { params: Vec::new() };
    tree.module("language_model.model.embed_tokens".into(), Kind::Embedding);
    for (index, kind) in types.iter().take(layers).enumerate() {
        let layer = format!("language_model.model.layers.{index}");
        if *kind == "linear_attention" {
            let block = format!("{layer}.linear_attn");
            tree.module(format!("{block}.conv1d"), Kind::Plain);
            for proj in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"] {
                tree.module(format!("{block}.{proj}"), Kind::Linear);
            }
            tree.plain(&block, "dt_bias");
            tree.plain(&block, "A_log");
            tree.module(format!("{block}.norm"), Kind::Plain);
            tree.module(format!("{block}.out_proj"), Kind::Linear);
        } else {
            let block = format!("{layer}.self_attn");
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tree.module(format!("{block}.{proj}"), Kind::Linear);
            }
            tree.module(format!("{block}.q_norm"), Kind::Plain);
            tree.module(format!("{block}.k_norm"), Kind::Plain);
            if indexer {
                tree.module(format!("{block}.indexer.index_qk_proj"), Kind::Linear);
                tree.module(format!("{block}.indexer.q_layernorm"), Kind::Plain);
                tree.module(format!("{block}.indexer.k_layernorm"), Kind::Plain);
            }
        }
        let mlp = format!("{layer}.mlp");
        if moe {
            tree.module(format!("{mlp}.gate"), Kind::Linear);
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                tree.module(format!("{mlp}.switch_mlp.{proj}"), Kind::SwitchLinear);
            }
            for proj in ["gate_proj", "down_proj", "up_proj"] {
                tree.module(format!("{mlp}.shared_expert.{proj}"), Kind::Linear);
            }
            tree.module(format!("{mlp}.shared_expert_gate"), Kind::Linear);
        } else {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                tree.module(format!("{mlp}.{proj}"), Kind::Linear);
            }
        }
        tree.hyper(&format!("{layer}.attn_hyper_connection"), true);
        tree.hyper(&format!("{layer}.mlp_hyper_connection"), true);
        if ple.contains(&(i64::try_from(index).map_err(ForgeError::failed)? + 1)) {
            let block = format!("{layer}.ple");
            let embedding = format!("{block}.ple_embedding");
            for buffer in [
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            ] {
                tree.plain(&embedding, buffer);
            }
            tree.module(format!("{block}.key_proj"), Kind::Linear);
            tree.module(format!("{block}.value_proj"), Kind::Linear);
            for norm in ["norm_key", "norm_query", "norm_conv"] {
                tree.module(format!("{block}.{norm}"), Kind::Plain);
            }
            tree.plain(&block, "conv_weight");
        }
    }
    tree.hyper("language_model.model.hyper_connection_mixer", false);
    if !truthy(text.get("tie_word_embeddings")) {
        tree.module("language_model.lm_head".into(), Kind::Linear);
    }
    Ok(tree.params)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name);
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json")
    }

    #[test]
    fn tiny_tree_matches_the_python_model() {
        let manifest = fixture("tiny/hub/manifest.json");
        let tree = fixture("tree_tiny.json");
        let keys: Vec<String> = body_params(&manifest["config"])
            .expect("tree")
            .into_iter()
            .map(|param| param.key)
            .collect();
        let expected: Vec<String> = tree["pre"]
            .as_array()
            .expect("pre")
            .iter()
            .map(|entry| entry[0].as_str().expect("key").to_string())
            .collect();
        assert_eq!(keys, expected);
        for (param, entry) in body_params(&manifest["config"])
            .expect("tree")
            .iter()
            .zip(tree["pre"].as_array().expect("pre"))
        {
            assert_eq!(
                param.kind.quantizable(),
                entry[4].as_bool().expect("flag"),
                "{}",
                param.key
            );
        }
    }

    #[test]
    fn the_35b_tree_matches_the_python_model() {
        let tree = fixture("tree_35b.json");
        let keys: Vec<String> = body_params(&tree["config"])
            .expect("tree")
            .into_iter()
            .map(|param| param.key)
            .collect();
        let expected: Vec<String> = tree["pre"]
            .as_array()
            .expect("pre")
            .iter()
            .map(|entry| entry[0].as_str().expect("key").to_string())
            .collect();
        assert_eq!(keys, expected);
    }
}
