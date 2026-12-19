//! The text model's tensors from the pack's `model-*.safetensors` shards.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::{DenseLinear, Lut4Switch, QuantizedLinear, QuantizedSwitch, SafetensorsHeader};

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
        // The fused epilogue takes its signs from `down_proj`'s own input signs
        // (`_down_proj_h32_spec` hands back `dp.hadamard_in_signs`), so a pack
        // that ships a separate output-sign tensor means a rotation this port
        // would silently drop. No pack seen here carries one; refusing beats
        // reading the model with an ignored weight.
        for part in ["hadamard_out_signs", "out_signs", "hadamard_out_in_signs"] {
            let name = format!("{module}.{part}");
            if self.contains(&name) {
                return Err(Error::Config(format!(
                    "{module}: ships {part}, which the ported fused lanes do not consume \
                     (rust_port_gap:out_signs)"
                )));
            }
        }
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

/// What [`verify_expert_headers`] checked, for the caller's report.
#[derive(Debug)]
pub struct ExpertHeaderReport {
    /// Decoder layers checked.
    pub layers: usize,
    /// Layers whose `down_proj` is `lut4_lm`.
    pub lut4_down: Vec<usize>,
    /// Layers whose `down_proj` is affine, 8-bit in groups of 64.
    pub affine_down: Vec<usize>,
    /// `lut4_lm` modules whose pack holds no `hadamard_in_signs` (a
    /// signless rotation).
    pub signless: Vec<String>,
    /// Shard files whose headers were opened, in order.
    pub shards: Vec<String>,
    /// Quantized modules of the MTP sidecar read per module.
    pub sidecar_modules: usize,
}

/// One routed-expert module the config lists, with the widths its tensors
/// must carry.
#[derive(Debug)]
struct ExpertModule {
    /// The module without the `language_model.` prefix.
    module: String,
    /// Its quantization entry reads as `lut4_lm`.
    lut4: bool,
    /// Routed experts.
    experts: i32,
    /// Input width: the hidden width for gate and up, the expert's for down.
    inputs: i32,
    /// Output width: the expert's for gate and up, the hidden width for down.
    outputs: i32,
    /// The entry's group size, when it gives one.
    group: Option<i32>,
}

/// The index's `weight_map`: every tensor's full name to its shard.
fn read_weight_map(pack: &Path) -> Result<BTreeMap<String, String>> {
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
        .ok_or_else(|| Error::Config("model.safetensors.index.json has no weight_map".into()))?;
    let mut named = BTreeMap::new();
    for (name, file) in map {
        let Some(file) = file.as_str() else {
            return Err(Error::Config(format!(
                "{}: {name} has no shard",
                index_path.display()
            )));
        };
        named.insert(name.clone(), file.to_owned());
    }
    Ok(named)
}

/// Every routed-expert module of the text model, with the kind the config's
/// quantization entry gives it: `lut4_lm` for gate and up in every layer,
/// and for `down_proj` where the entry says so; affine 8-bit groups of 64
/// for the other `down_proj`s. The Optimized-Speed pack's layout.
fn expert_modules(
    config: &Config,
    lut4_down: &mut Vec<usize>,
    affine_down: &mut Vec<usize>,
) -> Result<Vec<ExpertModule>> {
    let text = &config.text;
    let mut modules = Vec::new();
    for layer in 0..text.num_hidden_layers {
        for part in ["gate_proj", "up_proj", "down_proj"] {
            let module = format!("model.layers.{layer}.mlp.switch_mlp.{part}");
            let q = config.quantization_for(&format!("{TEXT_PREFIX}{module}"))?;
            let down = part == "down_proj";
            let (inputs, outputs) = if down {
                (text.moe_intermediate_size, text.hidden_size)
            } else {
                (text.hidden_size, text.moe_intermediate_size)
            };
            let kind = |lut4: bool, group: Option<i32>| ExpertModule {
                module: module.clone(),
                lut4,
                experts: text.num_experts,
                inputs,
                outputs,
                group,
            };
            match q.mode {
                QuantMode::Lut4 { group_size, .. } => {
                    if down {
                        lut4_down.push(layer);
                    }
                    modules.push(kind(true, group_size));
                }
                QuantMode::Affine => {
                    if !down {
                        return Err(Error::Config(format!(
                            "{module}: gate and up are lut4_lm in every layer of the pack"
                        )));
                    }
                    if (q.bits, q.group_size) != (8, 64) {
                        return Err(Error::Config(format!(
                            "{module}: an affine down_proj reads as {} bits in groups of {}",
                            q.bits, q.group_size
                        )));
                    }
                    affine_down.push(layer);
                    modules.push(kind(false, Some(q.group_size)));
                }
            }
        }
    }
    Ok(modules)
}

/// One module's tensors against the shard headers the index points them to:
/// the dtypes and shapes [`Weights::switch`] would read them as, and no
/// tensor beside the ones its kind holds. Returns whether the pack holds the
/// module's `hadamard_in_signs`.
fn verify_module(
    module: &ExpertModule,
    map: &BTreeMap<String, String>,
    headers: &BTreeMap<String, SafetensorsHeader>,
) -> Result<bool> {
    let ctx = ModuleHeaders {
        module,
        map,
        headers,
    };
    if module.lut4 {
        verify_lut4_module(&ctx)
    } else {
        verify_affine_module(&ctx)
    }
}

/// A module's tensors' full names against the index and the shard headers,
/// the checks [`verify_module`] runs against them.
struct ModuleHeaders<'a> {
    /// The module whose tensors are checked.
    module: &'a ExpertModule,
    /// The index's `weight_map`: full tensor name to shard file.
    map: &'a BTreeMap<String, String>,
    /// The shard headers the index points them to, by shard file.
    headers: &'a BTreeMap<String, SafetensorsHeader>,
}

impl ModuleHeaders<'_> {
    /// The tensor `suffix` of the module, by its full name in the pack.
    fn full(&self, suffix: &str) -> String {
        format!("{TEXT_PREFIX}{}.{}", self.module.module, suffix)
    }

    /// The shard file the index points `suffix` to.
    fn located(&self, suffix: &str) -> Result<String> {
        let name = self.full(suffix);
        self.map
            .get(&name)
            .cloned()
            .ok_or(Error::MissingTensor(name))
    }

    /// One tensor's header entry: the dtype and shape `suffix` must carry.
    fn check(&self, suffix: &str, dtype: &[&str], dims: &[i64]) -> Result<()> {
        let name = self.full(suffix);
        let shard = self.located(suffix)?;
        let entry = self
            .headers
            .get(&shard)
            .and_then(|header| header.tensors.get(&name))
            .ok_or_else(|| Error::MissingTensor(format!("{name}, from {shard}'s header")))?;
        if !dtype.contains(&entry.dtype.as_str()) {
            return Err(Error::Config(format!(
                "{name}: {} is not {}",
                entry.dtype,
                dtype.join(" or ")
            )));
        }
        let want: Vec<u64> = dims
            .iter()
            .map(|d| {
                u64::try_from(*d).map_err(|e| Error::Config(format!("{name}: width {d}: {e}")))
            })
            .collect::<std::result::Result<_, _>>()?;
        if entry.shape != want {
            return Err(Error::Config(format!(
                "{name}: shape {:?}, not {want:?}",
                entry.shape
            )));
        }
        Ok(())
    }

    /// The pack holds no `suffix` tensor beside the ones the module's kind
    /// holds.
    fn forbids(&self, suffix: &str) -> Result<()> {
        match self.located(suffix) {
            Ok(_) => Err(Error::Config(format!(
                "{}: a {suffix} tensor beside {}",
                self.module.module,
                if self.module.lut4 {
                    "lut4_weight"
                } else {
                    "the affine stack"
                }
            ))),
            Err(Error::MissingTensor(_)) => Ok(()),
            Err(other) => Err(other),
        }
    }
}

/// A `lut4_lm` module's tensors: `lut4_weight` and `scales`, a
/// `hadamard_in_signs` when the pack holds one, and no `weight` or `biases`.
/// Returns whether the pack holds the module's `hadamard_in_signs`.
fn verify_lut4_module(ctx: &ModuleHeaders<'_>) -> Result<bool> {
    let module = ctx.module;
    let experts = i64::from(module.experts);
    let outputs = i64::from(module.outputs);
    let inputs = i64::from(module.inputs);
    let scales = ctx.full("scales");
    let groups = ctx
        .located("scales")
        .and_then(|shard| {
            ctx.headers
                .get(&shard)
                .and_then(|header| header.tensors.get(&scales))
                .map(|entry| entry.shape.last().copied().unwrap_or(0))
                .ok_or_else(|| Error::MissingTensor(scales.clone()))
        })
        .and_then(|groups| {
            i32::try_from(groups)
                .map_err(|e| Error::Config(format!("{scales}: width {groups}: {e}")))
        })?;
    let group = module
        .inputs
        .checked_div(groups)
        .filter(|group| [32, 64].contains(group))
        .ok_or_else(|| {
            Error::Config(format!(
                "{}: {} inputs in {groups} groups give no group of 32 or 64",
                module.module, module.inputs
            ))
        })?;
    if let Some(want) = module.group
        && want != group
    {
        return Err(Error::Config(format!(
            "{}: the shapes give group size {group}, the config {want}",
            module.module
        )));
    }
    let per_word = module.inputs.checked_div(8).ok_or_else(|| {
        Error::Config(format!("{}: input width {}", module.module, module.inputs))
    })?;
    ctx.check(
        "lut4_weight",
        &["U32"],
        &[experts, outputs, i64::from(per_word)],
    )?;
    ctx.check(
        "scales",
        &["F16", "BF16"],
        &[experts, outputs, i64::from(groups)],
    )?;
    ctx.forbids("weight")?;
    ctx.forbids("biases")?;
    match ctx.located("hadamard_in_signs") {
        Ok(_) => {
            ctx.check("hadamard_in_signs", &["I8"], &[inputs])?;
            Ok(true)
        }
        Err(Error::MissingTensor(_)) => Ok(false),
        Err(other) => Err(other),
    }
}

/// An affine 8-bit `down_proj` module's tensors, as `expert_modules` checked
/// the entry: `weight`, `scales` and `biases`, and no `lut4_weight` or
/// `hadamard_in_signs`.
fn verify_affine_module(ctx: &ModuleHeaders<'_>) -> Result<bool> {
    let module = ctx.module;
    let experts = i64::from(module.experts);
    let outputs = i64::from(module.outputs);
    // Affine 8-bit groups of 64, as `expert_modules` checked the entry.
    let packed = module
        .inputs
        .checked_mul(8)
        .and_then(|scaled| scaled.checked_div(32))
        .ok_or_else(|| {
            Error::Config(format!(
                "{}: 8 bits over {} inputs",
                module.module, module.inputs
            ))
        })?;
    let groups = module.inputs.checked_div(64).ok_or_else(|| {
        Error::Config(format!(
            "{}: 64 does not divide {}",
            module.module, module.inputs
        ))
    })?;
    ctx.check("weight", &["U32"], &[experts, outputs, i64::from(packed)])?;
    ctx.check(
        "scales",
        &["F16", "BF16"],
        &[experts, outputs, i64::from(groups)],
    )?;
    ctx.check(
        "biases",
        &["F16", "BF16"],
        &[experts, outputs, i64::from(groups)],
    )?;
    ctx.forbids("lut4_weight")?;
    ctx.forbids("hadamard_in_signs")?;
    Ok(false)
}

/// The header-level twin of [`Weights::load_matching`] for the pack's routed
/// experts and MTP sidecar, for the token gate's load verification: it opens
/// the shard headers the index points the routed experts' tensors to and
/// checks what [`Weights::switch`] would read them as — dtype, shape, the
/// config's quantization entries and the tensors' agreement, and no `weight`
/// or `biases` beside a `lut4_weight` — without reading one tensor byte. The
/// sidecar's modules are read per module as [`infer_quantization`] gives
/// them from their shapes, the MTP fix: 4-bit groups of 32 for its routed
/// experts, 8-bit groups of 64 for everything else.
///
/// # Errors
///
/// Fails when the index or a shard header cannot be read, when a tensor the
/// entries require is missing, or when a header disagrees with the config or
/// with the kind the module's tensors say it is.
pub fn verify_expert_headers(pack: &Path, config: &Config) -> Result<ExpertHeaderReport> {
    let map = read_weight_map(pack)?;
    let mut lut4_down = Vec::new();
    let mut affine_down = Vec::new();
    let modules = expert_modules(config, &mut lut4_down, &mut affine_down)?;
    // The shards that hold a tensor a module may carry, as `load_matching`
    // opens only the shards that hold a kept tensor; for every layer that
    // is every model shard the index lists.
    let mut shards: BTreeSet<String> = BTreeSet::new();
    for module in &modules {
        for suffix in [
            "lut4_weight",
            "scales",
            "hadamard_in_signs",
            "weight",
            "biases",
        ] {
            let name = format!("{TEXT_PREFIX}{}.{}", module.module, suffix);
            if let Some(shard) = map.get(&name) {
                shards.insert(shard.clone());
            }
        }
    }
    let mut headers = BTreeMap::new();
    for shard in &shards {
        let header = SafetensorsHeader::read(&pack.join(shard))?;
        headers.insert(shard.clone(), header);
    }
    let mut signless = Vec::new();
    for module in &modules {
        if module.lut4 && !verify_module(module, &map, &headers)? {
            signless.push(module.module.clone());
        }
    }
    let sidecar_modules = verify_sidecar(pack, &config.text)?;
    Ok(ExpertHeaderReport {
        layers: config.text.num_hidden_layers,
        lut4_down,
        affine_down,
        signless,
        shards: shards.into_iter().collect(),
        sidecar_modules,
    })
}

/// The sidecar's quantized modules, each read per module as
/// [`infer_quantization`] gives it from its shapes and its input width in
/// [`crate::mtp::head_inputs`], the MTP fix: `switch_mlp` modules 4-bit in
/// groups of 32, every other 8-bit in groups of 64. Returns how many it
/// read.
///
/// # Errors
///
/// Fails when the sidecar cannot be read, when a module has no input width
/// or its shapes do not fit them, or when a module's kind disagrees with
/// its name.
fn verify_sidecar(pack: &Path, text: &crate::config::TextConfig) -> Result<usize> {
    let header = SafetensorsHeader::read(&pack.join("mtp.safetensors"))?;
    let inputs = crate::mtp::head_inputs(text);
    let last = |name: &str| -> Result<i32> {
        let entry = header
            .tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_owned()))?;
        let width = entry.shape.last().copied().unwrap_or(0);
        i32::try_from(width).map_err(|_| Error::Config(format!("{name}: width {width}")))
    };
    let mut seen = 0;
    for name in header.tensors.keys() {
        let Some(module) = name
            .strip_prefix(MTP_PREFIX)
            .and_then(|rest| rest.strip_suffix(".scales"))
        else {
            continue;
        };
        let width = *inputs
            .get(module)
            .ok_or_else(|| Error::Config(format!("{module}: no input width")))?;
        let q = infer_quantization(
            module,
            width,
            last(&format!("{MTP_PREFIX}{module}.weight"))?,
            last(name)?,
        )?;
        let want = if module.contains(".switch_mlp.") {
            (4, 32)
        } else {
            (8, 64)
        };
        if (q.bits, q.group_size) != want {
            return Err(Error::Config(format!(
                "{module}: the sidecar's shapes give {} bits in groups of {}, its name wants {want:?}",
                q.bits, q.group_size
            )));
        }
        seen += 1;
    }
    if seen != inputs.len() {
        return Err(Error::Config(format!(
            "the sidecar holds {seen} quantized modules, the head reads {}",
            inputs.len()
        )));
    }
    Ok(seen)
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
    use std::path::PathBuf;

    use mtplx_mlx::mlx_rs::ops::zeros_dtype;
    use mtplx_mlx::mlx_rs::{Array, Dtype};
    use serde_json::json;

    use super::{Weights, expert_modules, infer_quantization, verify_expert_headers};
    use crate::config::Config;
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

    /// `expert_modules` reads the Speed pack's layout from the entries alone:
    /// gate and up `lut4_lm` in every layer, `down_proj` per its entry, an
    /// affine gate or up refused, and a `down_proj` that is neither refused.
    #[test]
    fn expert_modules_read_the_speed_layout() -> Result<()> {
        let mut q = speed_defaults();
        let gate = json!({"bits": 4, "group_size": 32, "mode": "lut4_lm"});
        for layer in 0..4 {
            for part in ["gate_proj", "up_proj"] {
                q[format!("language_model.model.layers.{layer}.mlp.switch_mlp.{part}")] =
                    gate.clone();
            }
            q[format!("language_model.model.layers.{layer}.mlp.switch_mlp.down_proj")] =
                json!({"bits": 8, "group_size": 64, "mode": "affine"});
        }
        let c = config(&q)?;
        let (mut lut4_down, mut affine_down) = (Vec::new(), Vec::new());
        let modules = expert_modules(&c, &mut lut4_down, &mut affine_down)?;
        assert_eq!(modules.len(), 12);
        assert!(lut4_down.is_empty());
        assert_eq!(affine_down, [0, 1, 2, 3]);
        // Layer 1's down becomes lut4; an affine gate is refused.
        q["language_model.model.layers.1.mlp.switch_mlp.down_proj"] = gate.clone();
        q["language_model.model.layers.2.mlp.switch_mlp.gate_proj"] =
            json!({"bits": 8, "group_size": 64, "mode": "affine"});
        let refusal = expert_modules(&config(&q)?, &mut lut4_down, &mut affine_down)
            .expect_err("an affine gate");
        assert!(
            refusal.to_string().contains("gate and up are lut4_lm"),
            "{refusal}"
        );
        q["language_model.model.layers.2.mlp.switch_mlp.gate_proj"] = gate;
        let (mut lut4_down, mut affine_down) = (Vec::new(), Vec::new());
        expert_modules(&config(&q)?, &mut lut4_down, &mut affine_down)?;
        assert_eq!(lut4_down, [1]);
        assert_eq!(affine_down, [0, 2, 3]);
        Ok(())
    }

    /// The pack `MTPLX_LUT4_PACK` names: the token gate's pack, by the
    /// variable the gate's tests read.
    fn lut4_pack() -> PathBuf {
        let Some(value) = std::env::var_os("MTPLX_LUT4_PACK") else {
            panic!(
                "MTPLX_LUT4_PACK names no pack: the all-layer header check reads \
                 the Optimized-Speed pack's headers (tools/parity/README.md)"
            );
        };
        let path = PathBuf::from(value);
        assert!(
            path.is_dir(),
            "MTPLX_LUT4_PACK={} is not a directory",
            path.display()
        );
        path
    }

    /// LUT4 step 5's all-layer load verification, without loading: the Speed
    /// pack's shard headers agree with its `config.json` — gate and up
    /// `lut4_lm` in all 40 layers, `down_proj` in the 21 the pack's headers
    /// give and affine 8-bit groups of 64 in the other 19 — and the MTP
    /// sidecar's quantized modules read per module as the fix gives them. It
    /// reads the index, the headers of the five model shards that hold a
    /// routed expert's tensors (the sixth holds none), the sidecar's header
    /// and the config, never a tensor byte.
    ///
    /// Peak RSS of the check: 14,745,600 bytes (about 15 MB), the test
    /// binary's maximum resident set size under `/usr/bin/time -l`, debug
    /// build: the process's baseline beside the shard headers (about 2 MB),
    /// the sidecar's header and the config.
    #[test]
    #[ignore = "reads the Speed pack's headers and config: run it on a Mac with the pack, MTPLX_LUT4_PACK naming it (tools/parity/README.md)"]
    fn the_speed_pack_headers_agree_with_its_config() {
        let pack = lut4_pack();
        let config = Config::read(&pack).expect("the pack's config.json");
        let report = verify_expert_headers(&pack, &config).expect("the pack's headers");
        assert_eq!(report.layers, 40);
        assert_eq!(
            report.lut4_down,
            [
                1, 3, 5, 6, 7, 9, 14, 16, 17, 18, 20, 21, 24, 25, 29, 30, 35, 36, 37, 38, 39
            ]
        );
        assert_eq!(report.affine_down.len(), 19);
        assert!(
            report.signless.is_empty(),
            "signless: {:?}",
            report.signless
        );
        // The shards that hold a routed expert's tensors: the fifth holds
        // layers 37 to 39's and the head's, the sixth none of theirs.
        assert_eq!(report.shards.len(), 5, "{:?}", report.shards);
        assert_eq!(report.sidecar_modules, 13);
        eprintln!(
            "{} layers, {} lut4 down, {} affine down, {} shards, {} sidecar modules",
            report.layers,
            report.lut4_down.len(),
            report.affine_down.len(),
            report.shards.len(),
            report.sidecar_modules
        );
    }
}
