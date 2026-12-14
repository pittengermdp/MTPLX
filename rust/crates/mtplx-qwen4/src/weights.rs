//! The text model's tensors from the pack's `model-*.safetensors` shards.

use std::collections::HashMap;
use std::path::Path;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::{DenseLinear, Lut4Switch, QuantizedLinear, QuantizedSwitch};

use crate::config::{Config, QuantMode, Quantization};
use crate::moe::ExpertSwitch;
use crate::{Error, Result};

const TEXT_PREFIX: &str = "language_model.";
const MTP_PREFIX: &str = "mtp.";

/// Tensors by name, without the `language_model.` prefix. MLX loads them
/// lazily: a tensor's bytes are read when a graph first evaluates it.
pub struct Weights {
    tensors: HashMap<String, Array>,
    config: Config,
    /// The input width of each quantized module of the MTP sidecar, whose
    /// bits and group size are read off the packed shapes instead of the
    /// config; `None` for the text model.
    inputs: Option<HashMap<String, i32>>,
}

impl Weights {
    /// Load every text tensor of the pack's model shards (not the vision tower,
    /// the MTP sidecar or the n-gram table, which live in other files).
    ///
    /// # Errors
    ///
    /// Fails when the shard index is missing or a shard cannot be loaded.
    pub fn load(pack: &Path, config: Config) -> Result<Self> {
        Self::load_matching(pack, config, |_| true)
    }

    /// [`Weights::load`] for the text tensors `keep` accepts, by name without
    /// the `language_model.` prefix (`model.layers.1.mlp.switch_mlp.gate_proj.scales`,
    /// say). Only the shards that hold one are opened, and only the kept
    /// tensors are read: MLX reads a loaded tensor's bytes when it is
    /// evaluated.
    ///
    /// # Errors
    ///
    /// Fails when the shard index is missing or a shard cannot be loaded.
    pub fn load_matching(pack: &Path, config: Config, keep: impl Fn(&str) -> bool) -> Result<Self> {
        let kept_name = |name: &str| name.strip_prefix(TEXT_PREFIX).is_some_and(&keep);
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
            .filter(|(name, _)| kept_name(name))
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
                .filter(|(name, _)| kept_name(name))
                .filter_map(|(name, array)| {
                    name.strip_prefix(TEXT_PREFIX)
                        .map(|rest| (rest.to_owned(), array))
                })
                .collect();
            // Read the kept tensors now, as the Python loader reads a shard, so a
            // loaded model is resident and the first request does not pay for
            // the reads. Tensors not kept are never read.
            mtplx_mlx::mlx_rs::transforms::eval(kept.iter().map(|(_, a)| a))?;
            tensors.extend(kept);
        }
        Ok(Self {
            tensors,
            config,
            inputs: None,
        })
    }

    /// Load the MTP head's tensors from the pack's `mtp.safetensors`, without
    /// their `mtp.` prefix. The head's quantized modules carry their own
    /// format: each is affine, with its bits and group size read off its
    /// packed shapes and its input width in `inputs`, as `Model.attach_mtp`
    /// infers them (`qwen4_exp.py:15473-15486`). The Optimized-Speed pack's
    /// sidecar has 4-bit experts in groups of 32 beside 8-bit attention in
    /// groups of 64.
    ///
    /// # Errors
    ///
    /// Fails when the sidecar cannot be loaded.
    pub fn load_mtp(pack: &Path, mut config: Config, inputs: HashMap<String, i32>) -> Result<Self> {
        let path = pack.join("mtp.safetensors");
        let loaded = Array::load_safetensors(&path)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let tensors: HashMap<String, Array> = loaded
            .into_iter()
            .filter_map(|(name, array)| {
                name.strip_prefix(MTP_PREFIX)
                    .map(|rest| (rest.to_owned(), array))
            })
            .collect();
        mtplx_mlx::mlx_rs::transforms::eval(tensors.values())?;
        config.overrides.clear();
        Ok(Self {
            tensors,
            config,
            inputs: Some(inputs),
        })
    }

    /// The pack's config.
    #[must_use]
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The quantization of the module at `module` whose packed weight is
    /// `weight` and scales are `scales`.
    /// It must be affine: only [`Weights::switch`] reads `lut4_lm`.
    fn quantization(&self, module: &str, weight: &Array, scales: &Array) -> Result<Quantization> {
        let Some(inputs) = &self.inputs else {
            let q = self
                .config
                .quantization_for(&format!("{TEXT_PREFIX}{module}"))?;
            if q.mode != QuantMode::Affine {
                return Err(Error::Unsupported(format!(
                    "{module}: {:?} on a module the port reads as affine",
                    q.mode
                )));
            }
            return Ok(q);
        };
        let in_features = *inputs
            .get(module)
            .ok_or_else(|| Error::Config(format!("{module}: no input width for an MTP module")))?;
        let packed = weight.shape().last().copied().unwrap_or(0);
        let groups = scales.shape().last().copied().unwrap_or(0);
        infer_quantization(module, in_features, packed, groups)
    }

    /// Whether the set still holds the tensor `name`.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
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
        let weight = self.take(&format!("{module}.weight"))?;
        let scales = self.take(&format!("{module}.scales"))?;
        let q = self.quantization(module, &weight, &scales)?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases: self.take(&format!("{module}.biases"))?,
            group_size: q.group_size,
            bits: q.bits,
        })
    }

    /// Take the routed expert stack at module path `module`: `lut4_lm` when
    /// its quantization entry says `lut4_lm`, affine otherwise. Python picks
    /// by the tensor (`_install_lut4_switch_linears`, `qwen4_exp.py:5360`)
    /// and falls back to the pack's `hadamard` section for a module without
    /// an entry; the port requires the entry and the tensor to agree, as
    /// both Qwen4-35B-A3B packs do. A `lut4_lm` module takes its Hadamard
    /// block from the entry, its group from the shapes (checked against the
    /// entry's when it gives one), and its signs from
    /// `{module}.hadamard_in_signs`.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing; when `lut4_weight` sits beside a
    /// `weight` or `biases` tensor, or under an entry that is not
    /// `lut4_lm`; when an entry says `lut4_lm` and the pack has no
    /// `lut4_weight`; or when [`Lut4Switch::new`] rejects the tensors.
    pub fn switch(&mut self, module: &str) -> Result<ExpertSwitch> {
        let lut4_name = format!("{module}.lut4_weight");
        let q = self
            .config
            .quantization_for(&format!("{TEXT_PREFIX}{module}"))?;
        let QuantMode::Lut4 {
            hadamard_block,
            group_size,
        } = q.mode
        else {
            if self.contains(&lut4_name) {
                return Err(Error::Config(format!(
                    "{module}: lut4_weight under an affine quantization entry"
                )));
            }
            return Ok(ExpertSwitch::Affine(self.quantized_switch(module)?));
        };
        if !self.contains(&lut4_name) {
            return Err(Error::Config(format!(
                "{module}: a lut4_lm quantization entry without lut4_weight"
            )));
        }
        for part in ["weight", "biases"] {
            if self.contains(&format!("{module}.{part}")) {
                return Err(Error::Config(format!(
                    "{module}: a {part} tensor beside lut4_weight"
                )));
            }
        }
        let weight = self.take(&lut4_name)?;
        let scales = self.take(&format!("{module}.scales"))?;
        let signs_name = format!("{module}.hadamard_in_signs");
        let signs = if self.contains(&signs_name) {
            Some(self.take(&signs_name)?)
        } else {
            None
        };
        let block = hadamard_block.unwrap_or(if signs.is_some() { 32 } else { 0 });
        Ok(ExpertSwitch::Lut4(Lut4Switch::new(
            module, weight, scales, signs, group_size, block,
        )?))
    }

    /// Take the affine expert stack at module path `module`.
    ///
    /// # Errors
    ///
    /// Fails when one of its three tensors is missing.
    pub fn quantized_switch(&mut self, module: &str) -> Result<QuantizedSwitch> {
        let weight = self.take(&format!("{module}.weight"))?;
        let scales = self.take(&format!("{module}.scales"))?;
        let q = self.quantization(module, &weight, &scales)?;
        Ok(QuantizedSwitch {
            weight,
            scales,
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

/// The affine quantization of a module `in_features` wide whose packed
/// weight is `packed` words and scales `groups` groups wide, as
/// `attach_mtp` reads them: `bits = packed * 32 / in_features` and
/// `group_size = in_features / groups`.
///
/// # Errors
///
/// Fails when the widths do not divide exactly, or give bits outside MLX's
/// affine widths (2, 3, 4, 5, 6 and 8).
pub fn infer_quantization(
    module: &str,
    in_features: i32,
    packed: i32,
    groups: i32,
) -> Result<Quantization> {
    if in_features <= 0
        || groups <= 0
        || (packed * 32) % in_features != 0
        || in_features % groups != 0
    {
        return Err(Error::Config(format!(
            "{module}: {packed} packed words and {groups} groups do not fit {in_features} inputs"
        )));
    }
    let bits = packed * 32 / in_features;
    if ![2, 3, 4, 5, 6, 8].contains(&bits) {
        return Err(Error::Config(format!(
            "{module}: {packed} packed words over {in_features} inputs give {bits} bits"
        )));
    }
    Ok(Quantization {
        group_size: in_features / groups,
        bits,
        mode: QuantMode::Affine,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use mtplx_mlx::mlx_rs::ops::zeros_dtype;
    use mtplx_mlx::mlx_rs::{Array, Dtype};
    use serde_json::json;

    use super::{Weights, infer_quantization};
    use crate::config::tests::{config, speed_defaults};
    use crate::moe::ExpertSwitch;
    use crate::{Error, Result};

    const MODULE: &str = "model.layers.0.mlp.switch_mlp.gate_proj";
    const EXPERTS: i32 = 4;
    const OUT: i32 = 8;
    const INPUTS: i32 = 64;

    /// `INPUTS` signs alternating +1 and -1.
    fn signs(inputs: i32) -> Array {
        let values: Vec<i8> = (0..inputs)
            .map(|i| if i % 2 == 0 { 1 } else { -1 })
            .collect();
        Array::from_slice(&values, &[inputs])
    }

    /// A `lut4_lm` module's tensors: codes, f16 scales in groups of
    /// `group`, and signs when `with_signs`.
    fn lut4(group: i32, with_signs: bool) -> Result<HashMap<String, Array>> {
        let mut tensors = HashMap::from([
            (
                format!("{MODULE}.lut4_weight"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / 8], Dtype::Uint32)?,
            ),
            (
                format!("{MODULE}.scales"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / group], Dtype::Float16)?,
            ),
        ]);
        if with_signs {
            tensors.insert(format!("{MODULE}.hadamard_in_signs"), signs(INPUTS));
        }
        Ok(tensors)
    }

    /// The module's quantization entry: the Optimized-Speed pack's `lut4_lm`
    /// entry with the keys of `extra` (an object) set over it.
    fn entry(extra: &serde_json::Value) -> serde_json::Value {
        let mut e = json!({"bits": 4, "group_size": 32, "hadamard_block": 32,
            "mode": "lut4_lm", "sign_mode": "pre", "weight_key": "lut4_weight"});
        if let (Some(e), Some(extra)) = (e.as_object_mut(), extra.as_object()) {
            for (k, v) in extra {
                e.insert(k.clone(), v.clone());
            }
        }
        e
    }

    fn weights(tensors: HashMap<String, Array>, entry: &serde_json::Value) -> Result<Weights> {
        let mut q = speed_defaults();
        q[format!("language_model.{MODULE}")] = entry.clone();
        Ok(Weights {
            tensors,
            config: config(&q)?,
            inputs: None,
        })
    }

    /// `Weights::switch` of the module, which must fail with a message
    /// containing `want`.
    fn refused(tensors: HashMap<String, Array>, entry: &serde_json::Value, want: &str) {
        let result = weights(tensors, entry).and_then(|mut w| w.switch(MODULE));
        match result {
            Err(Error::Config(message) | Error::Helper(mtplx_mlx::Error::Format(message))) => {
                assert!(message.contains(want), "{message:?} lacks {want:?}");
            }
            other => panic!("expected a refusal containing {want:?}, got {other:?}"),
        }
    }

    /// A module whose entry says `lut4_lm` reads as `lut4_lm`, takes all
    /// three of its tensors, and holds its group and the entry's block.
    #[test]
    fn a_lut4_entry_reads_its_tensors_as_lut4() -> Result<()> {
        let mut w = weights(lut4(32, true)?, &entry(&json!({})))?;
        let ExpertSwitch::Lut4(switch) = w.switch(MODULE)? else {
            panic!("read as affine");
        };
        assert_eq!((switch.group_size, switch.hadamard_block), (32, 32));
        assert_eq!(
            (switch.experts(), switch.output_dims(), switch.input_dims()),
            (EXPERTS, OUT, INPUTS)
        );
        assert!(switch.signs.is_some());
        assert!(w.leftover().is_empty(), "{:?}", w.leftover());
        Ok(())
    }

    /// An entry without `hadamard_block` takes 32 with signs and 0 without.
    #[test]
    fn a_missing_block_follows_the_signs() -> Result<()> {
        let bare = json!({"bits": 4, "group_size": 32, "mode": "lut4_lm"});
        let mut with = weights(lut4(32, true)?, &bare)?;
        let ExpertSwitch::Lut4(switch) = with.switch(MODULE)? else {
            panic!("read as affine");
        };
        assert_eq!(switch.hadamard_block, 32);
        let mut without = weights(lut4(32, false)?, &bare)?;
        let ExpertSwitch::Lut4(switch) = without.switch(MODULE)? else {
            panic!("read as affine");
        };
        assert_eq!(switch.hadamard_block, 0);
        assert!(switch.signs.is_none());
        Ok(())
    }

    /// A module with `weight`, `scales` and `biases` reads as affine.
    #[test]
    fn weight_reads_as_affine() -> Result<()> {
        let tensors = HashMap::from([
            (
                format!("{MODULE}.weight"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / 4], Dtype::Uint32)?,
            ),
            (
                format!("{MODULE}.scales"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / 64], Dtype::Bfloat16)?,
            ),
            (
                format!("{MODULE}.biases"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / 64], Dtype::Bfloat16)?,
            ),
        ]);
        let mut w = weights(
            tensors,
            &json!({"bits": 8, "group_size": 64, "mode": "affine"}),
        )?;
        let ExpertSwitch::Affine(switch) = w.switch(MODULE)? else {
            panic!("read as lut4_lm");
        };
        assert_eq!((switch.bits, switch.group_size), (8, 64));
        Ok(())
    }

    /// `weight` or `biases` beside `lut4_weight` is refused.
    #[test]
    fn affine_tensors_beside_lut4_weight_are_refused() -> Result<()> {
        for part in ["weight", "biases"] {
            let mut tensors = lut4(32, true)?;
            tensors.insert(
                format!("{MODULE}.{part}"),
                zeros_dtype(&[1], Dtype::Uint32)?,
            );
            refused(
                tensors,
                &entry(&json!({})),
                &format!("a {part} tensor beside"),
            );
        }
        Ok(())
    }

    /// Codes that are not a 3-D `uint32` array are refused.
    #[test]
    fn codes_of_the_wrong_kind_are_refused() -> Result<()> {
        let mut wrong_dtype = lut4(32, true)?;
        wrong_dtype.insert(
            format!("{MODULE}.lut4_weight"),
            zeros_dtype(&[EXPERTS, OUT, INPUTS / 8], Dtype::Int32)?,
        );
        refused(wrong_dtype, &entry(&json!({})), "not a 3-D uint32");
        let mut flat = lut4(32, true)?;
        flat.insert(
            format!("{MODULE}.lut4_weight"),
            zeros_dtype(&[OUT, INPUTS / 8], Dtype::Uint32)?,
        );
        refused(flat, &entry(&json!({})), "not a 3-D uint32");
        Ok(())
    }

    /// Scales that are not a 3-D f16 or bf16 array, or that differ from the
    /// codes in experts or rows, are refused.
    #[test]
    fn scales_of_the_wrong_kind_are_refused() -> Result<()> {
        let mut f32_scales = lut4(32, true)?;
        f32_scales.insert(
            format!("{MODULE}.scales"),
            zeros_dtype(&[EXPERTS, OUT, INPUTS / 32], Dtype::Float32)?,
        );
        refused(f32_scales, &entry(&json!({})), "not a 3-D f16 or bf16");
        let mut rows = lut4(32, true)?;
        rows.insert(
            format!("{MODULE}.scales"),
            zeros_dtype(&[EXPERTS, OUT + 1, INPUTS / 32], Dtype::Float16)?,
        );
        refused(rows, &entry(&json!({})), "differ in experts or rows");
        Ok(())
    }

    /// A group other than 32 and 64, or other than the entry's, is refused.
    #[test]
    fn groups_python_refuses_are_refused() -> Result<()> {
        refused(
            lut4(16, true)?,
            &entry(&json!({"group_size": 16})),
            "group size 16, not 32 or 64",
        );
        refused(
            lut4(32, true)?,
            &entry(&json!({"group_size": 64})),
            "the shapes give group size 32, the config 64",
        );
        Ok(())
    }

    /// An entry without `group_size` takes the group the shapes give.
    #[test]
    fn a_missing_group_follows_the_shapes() -> Result<()> {
        let bare = json!({"mode": "lut4_lm", "hadamard_block": 32});
        let mut w = weights(lut4(64, true)?, &bare)?;
        let ExpertSwitch::Lut4(switch) = w.switch(MODULE)? else {
            panic!("read as affine");
        };
        assert_eq!(switch.group_size, 64);
        Ok(())
    }

    /// Signs that are not `int8` `[in]` of ±1 are refused.
    #[test]
    fn bad_signs_are_refused() -> Result<()> {
        let mut short = lut4(32, true)?;
        short.insert(format!("{MODULE}.hadamard_in_signs"), signs(INPUTS / 2));
        refused(short, &entry(&json!({})), "not int8 [64]");
        let mut wide = lut4(32, true)?;
        wide.insert(
            format!("{MODULE}.hadamard_in_signs"),
            zeros_dtype(&[INPUTS], Dtype::Int32)?,
        );
        refused(wide, &entry(&json!({})), "not int8 [64]");
        let mut values: Vec<i8> = (0..INPUTS)
            .map(|i| if i % 2 == 0 { 1 } else { -1 })
            .collect();
        values[5] = 0;
        let mut zero = lut4(32, true)?;
        zero.insert(
            format!("{MODULE}.hadamard_in_signs"),
            Array::from_slice(&values, &[INPUTS]),
        );
        refused(zero, &entry(&json!({})), "value is 0, not ±1");
        Ok(())
    }

    /// Signs with block 0 are refused; block 32 without signs is a
    /// rotation without signs, as `Lut4SwitchLinear(has_signs=False)` holds
    /// for a pack whose `hadamard` section says `signless`.
    #[test]
    fn signs_need_a_rotation_and_a_rotation_does_not_need_signs() -> Result<()> {
        refused(
            lut4(32, true)?,
            &entry(&json!({"hadamard_block": 0})),
            "hadamard_in_signs with hadamard_block 0",
        );
        let mut signless = weights(lut4(32, false)?, &entry(&json!({})))?;
        let ExpertSwitch::Lut4(switch) = signless.switch(MODULE)? else {
            panic!("read as affine");
        };
        assert_eq!(switch.hadamard_block, 32);
        assert!(switch.signs.is_none());
        Ok(())
    }

    /// `lut4_weight` under an affine entry, or a `lut4_lm` entry without
    /// `lut4_weight`, is refused.
    #[test]
    fn the_entry_and_the_tensors_must_agree() -> Result<()> {
        refused(
            lut4(32, true)?,
            &json!({"bits": 4, "group_size": 32, "mode": "affine"}),
            "lut4_weight under an affine quantization entry",
        );
        let mut no_codes = lut4(32, true)?;
        no_codes.remove(&format!("{MODULE}.lut4_weight"));
        no_codes.insert(
            format!("{MODULE}.weight"),
            zeros_dtype(&[EXPERTS, OUT, INPUTS / 8], Dtype::Uint32)?,
        );
        refused(no_codes, &entry(&json!({})), "without lut4_weight");
        Ok(())
    }

    /// An affine reader refuses a module whose entry says `lut4_lm`.
    #[test]
    fn affine_readers_refuse_lut4_entries() -> Result<()> {
        let tensors = HashMap::from([
            (
                format!("{MODULE}.weight"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / 8], Dtype::Uint32)?,
            ),
            (
                format!("{MODULE}.scales"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / 32], Dtype::Float16)?,
            ),
            (
                format!("{MODULE}.biases"),
                zeros_dtype(&[EXPERTS, OUT, INPUTS / 32], Dtype::Float16)?,
            ),
        ]);
        let mut w = weights(tensors, &entry(&json!({})))?;
        assert!(matches!(
            w.quantized_switch(MODULE),
            Err(Error::Unsupported(m)) if m.contains("reads as affine")
        ));
        Ok(())
    }

    /// The MTP head's weights take each module's bits and group from its
    /// shapes and its input width, ignoring the pack's entries, and refuse a
    /// module without a width.
    #[test]
    fn mtp_weights_infer_each_module() -> Result<()> {
        const EXPERT: &str = "layers.0.mlp.switch_mlp.gate_proj";
        const ATTENTION: &str = "layers.0.self_attn.q_proj";
        let stack = |name: &str, packed: i32, groups: i32| -> Result<[(String, Array); 3]> {
            Ok([
                (
                    format!("{name}.weight"),
                    zeros_dtype(&[EXPERTS, OUT, packed], Dtype::Uint32)?,
                ),
                (
                    format!("{name}.scales"),
                    zeros_dtype(&[EXPERTS, OUT, groups], Dtype::Bfloat16)?,
                ),
                (
                    format!("{name}.biases"),
                    zeros_dtype(&[EXPERTS, OUT, groups], Dtype::Bfloat16)?,
                ),
            ])
        };
        let tensors: HashMap<String, Array> = stack(EXPERT, 256, 64)?
            .into_iter()
            .chain(stack(ATTENTION, 512, 32)?)
            .chain(stack("layers.0.unknown", 512, 32)?)
            .collect();
        let mut w = Weights {
            tensors,
            config: config(&speed_defaults())?,
            inputs: Some(HashMap::from([
                (EXPERT.to_owned(), 2048),
                (ATTENTION.to_owned(), 2048),
            ])),
        };
        let ExpertSwitch::Affine(expert) = w.switch(EXPERT)? else {
            panic!("read as lut4_lm");
        };
        assert_eq!((expert.bits, expert.group_size), (4, 32));
        let attention = w.quantized_switch(ATTENTION)?;
        assert_eq!((attention.bits, attention.group_size), (8, 64));
        assert!(matches!(
            w.quantized_switch("layers.0.unknown"),
            Err(Error::Config(m)) if m.contains("no input width")
        ));
        Ok(())
    }

    /// `attach_mtp`'s inference on the Optimized-Speed sidecar's shapes:
    /// 4-bit experts in groups of 32, 8-bit attention in groups of 64.
    #[test]
    fn mtp_inference_reads_the_speed_shapes() -> Result<()> {
        let q = infer_quantization("switch_mlp.gate_proj", 2048, 256, 64)?;
        assert_eq!((q.bits, q.group_size), (4, 32));
        let q = infer_quantization("switch_mlp.down_proj", 512, 64, 16)?;
        assert_eq!((q.bits, q.group_size), (4, 32));
        let q = infer_quantization("self_attn.q_proj", 2048, 512, 32)?;
        assert_eq!((q.bits, q.group_size), (8, 64));
        let q = infer_quantization("self_attn.o_proj", 4096, 1024, 64)?;
        assert_eq!((q.bits, q.group_size), (8, 64));
        Ok(())
    }

    /// Widths that do not divide, or give bits MLX has no affine form of,
    /// are refused.
    #[test]
    fn mtp_inference_refuses_misfits() {
        assert!(infer_quantization("m", 2048, 1024, 32).is_err(), "16 bits");
        assert!(
            infer_quantization("m", 2048, 500, 32).is_err(),
            "no whole bits"
        );
        assert!(
            infer_quantization("m", 2048, 512, 30).is_err(),
            "no whole groups"
        );
        assert!(infer_quantization("m", 0, 512, 32).is_err(), "no width");
    }
}
