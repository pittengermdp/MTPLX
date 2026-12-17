//! What survives merging an FP32 `LoRA` residual into BF16 weights.
//!
//! The MTP merge path bakes a sidecar adapter into its base linear and casts the
//! sum to BF16 (`mtplx/mtp_adapters.py`, `merge_installed_mtp_lora_adapters`:
//! `(base_weight + delta).astype(bfloat16)`, with `base_weight` the dequantized
//! float32 weight). A residual smaller than half the BF16 step at that weight
//! cannot move the rounded result, so the merge silently discards it. This module
//! measures that share on a real pack with a real adapter, using the port's own
//! round-to-nearest-even cast ([`crate::tensor::f32_to_bf16`]) and the same affine
//! unpack the pack audit uses, so the numbers describe what MTPLX does rather than
//! a model of it.
//!
//! Two criteria are reported, because "vanished" has two defensible readings:
//!
//! - `below_half_step` — `|delta| < 0.5 * step(bf16, weight)`, the magnitude test;
//! - `unchanged_on_cast` — `bf16(weight + delta) == bf16(weight)`, the behavioral
//!   test, which is what a merged pack actually loses.
//!
//! Pairing comes in two modes. `exact` walks weight and residual element for
//! element and needs the adapter and the pack to agree on geometry. `coupled`
//! walks the real weight and draws each residual magnitude from the real
//! adapter's empirical magnitude multiset, so both marginals are measured and only
//! their joint is assumed independent. A coupled figure estimates the merge loss of
//! a same-budget adapter on this trunk; it is not a measurement of this adapter on
//! this trunk, and the report says which one it is.
//!
//! The pack's own grid is reported beside BF16. A quantized affine tensor stores
//! its step directly (`dequant = code * scales + biases`), so half that stored
//! scale is the second, coarser threshold a merged weight must clear to survive
//! requantization — no re-derivation of the quantizer is involved.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::safetensors::{self, Dtype, Entry, Header};
use crate::tensor::{bf16_to_f32, bf16_words, f32_to_bf16};
use crate::{ForgeError, Result};

/// BF16 keeps seven explicit mantissa bits, so the step inside a binade is that
/// binade's base divided by this.
const BF16_STEPS_PER_BINADE: f32 = 128.0;

/// The narrowest step the BF16 grid has anywhere: 2^-133, the subnormal spacing
/// below BF16's smallest normal. Held as a bit pattern because `f32::powi` is not a
/// const function.
const BF16_MIN_STEP: f32 = f32::from_bits(1 << 16);

/// The largest residual matrix this probe will materialize for exact pairing.
const MAX_EXACT_ELEMENTS: usize = 64 * 1024 * 1024;

/// Residual magnitudes retained per adapter target for coupling.
const DELTA_SAMPLE_CAP: usize = 262_144;

/// A weight matrix the merge would touch, read from the pack.
struct BaseTensor {
    /// The pack's tensor name.
    key: String,
    /// Output rows of the logical weight.
    rows: usize,
    /// Input columns of the logical weight.
    cols: usize,
    /// Quantization bits, or 0 for a dense BF16 tensor.
    bits: usize,
    /// Affine group width along `cols`.
    group: usize,
    /// The dequantized float32 weight, row-major.
    values: Vec<f32>,
    /// Half the stored affine step, per element; empty when the tensor is dense.
    grid_half_steps: Vec<f32>,
}

/// One trainable linear of a sidecar adapter.
#[derive(Clone)]
struct AdapterTarget {
    /// The adapter's own target path.
    name: String,
    /// `LoRA` rank.
    rank: usize,
    /// `alpha / rank`.
    scaling: f32,
    /// Per-draft-depth gate; a zero entry switches the residual off at that depth.
    depth_scales: Vec<f32>,
    /// Output features, the residual's rows.
    out: usize,
    /// Input features, the residual's columns.
    inn: usize,
    /// `lora_b`, row-major `[out][rank]`.
    lora_b: Vec<f32>,
    /// `lora_a`, row-major `[rank][inn]`.
    lora_a: Vec<f32>,
}

impl AdapterTarget {
    /// Elements the merged residual would write.
    const fn extent(&self) -> usize {
        self.out.saturating_mul(self.inn)
    }

    /// Whether the sidecar carries any signal here at all. Tested on the
    /// magnitude's bit pattern so `+0.0` and `-0.0` both read as no signal.
    fn is_untrained(&self) -> bool {
        let silent = |values: &[f32]| values.iter().all(|&v| v.abs().to_bits() == 0);
        silent(&self.lora_a) || silent(&self.lora_b)
    }
}

/// The step of the BF16 grid at `value`.
///
/// Zero, the subnormal range and the non-finite values each get a defined answer,
/// so a weight scan never has to branch on them.
#[must_use]
pub fn bf16_step(value: f32) -> f32 {
    let magnitude = value.abs();
    if magnitude.is_nan() || magnitude.is_infinite() {
        return f32::INFINITY;
    }
    if magnitude < f32::MIN_POSITIVE {
        return BF16_MIN_STEP;
    }
    let binade = magnitude.to_bits() & 0x7F80_0000;
    f32::from_bits(binade) / BF16_STEPS_PER_BINADE
}

/// The splitmix64 mixer, so a coupled run reproduces exactly.
const fn mix(mut word: u64) -> u64 {
    word = word.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = word;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A count over its whole, as a percentage for direct reading against a published
/// figure.
fn share(count: u64, elements: u64) -> f64 {
    if elements == 0 {
        return 0.0;
    }
    100.0 * as_f64(count) / as_f64(elements)
}

/// A `u64` widened to `f64`.
///
/// `f64` deliberately has no `From<u64>` because the conversion can round, and a
/// `as f64` cast would trip the workspace's pedantic lints. Splitting the halves
/// keeps every count this probe can reach exact.
fn as_f64(value: u64) -> f64 {
    let high = u32::try_from(value >> 32).unwrap_or(0);
    let low = u32::try_from(value & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(high) * 4_294_967_296.0 + f64::from(low)
}

/// A file offset read as a `usize`.
fn offset_of(raw: &[u8], at: usize) -> usize {
    usize::try_from(u32::from_le_bytes([
        raw[at],
        raw[at + 1],
        raw[at + 2],
        raw[at + 3],
    ]))
    .unwrap_or(usize::MAX)
}

/// The probe's command line.
struct Options {
    adapter: PathBuf,
    pack: PathBuf,
    bits: Option<usize>,
    scale_grid: Vec<f32>,
    mode: String,
    /// Emit this many leading dequantized weights per tensor, for an
    /// element-for-element check against another implementation.
    dump_head: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            adapter: PathBuf::new(),
            pack: PathBuf::new(),
            bits: None,
            scale_grid: vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
            mode: "auto".to_string(),
            dump_head: 0,
        }
    }
}

/// Parse `--key value` arguments.
///
/// # Errors
///
/// Fails on an unknown flag, a missing value, or a non-numeric scale or mode.
fn parse_args(argv: &[String]) -> Result<Options> {
    let mut opts = Options::default();
    let mut index = 0;
    while index < argv.len() {
        let flag = argv[index].clone();
        index += 1;
        let mut take = || -> Result<String> {
            let value = argv.get(index).cloned();
            index += 1;
            value.ok_or_else(|| ForgeError::usage(format!("{flag} needs a value")))
        };
        match flag.as_str() {
            "--adapter" => opts.adapter = PathBuf::from(take()?),
            "--pack" => opts.pack = PathBuf::from(take()?),
            "--mode" => opts.mode = take()?,
            "--dump-head" => {
                opts.dump_head = take()?
                    .parse::<usize>()
                    .map_err(|_| ForgeError::usage("dump-head must be an integer".to_string()))?;
            }
            "--bits" => {
                opts.bits = Some(
                    take()?
                        .parse::<usize>()
                        .map_err(|_| ForgeError::usage("bits must be an integer".to_string()))?,
                );
            }
            "--scale-grid" => {
                let raw = take()?;
                let mut grid = Vec::new();
                for part in raw.split(',') {
                    grid.push(
                        part.trim()
                            .parse::<f32>()
                            .map_err(|_| ForgeError::usage(format!("bad scale {part:?}")))?,
                    );
                }
                if grid.is_empty() {
                    return Err(ForgeError::usage("--scale-grid needs at least one value"));
                }
                opts.scale_grid = grid;
            }
            other => return Err(ForgeError::usage(format!("unknown argument {other}"))),
        }
    }
    if opts.adapter.as_os_str().is_empty() || opts.pack.as_os_str().is_empty() {
        return Err(ForgeError::usage(
            "merge-probe needs --adapter <c4 sidecar.npz> and --pack <mtp.safetensors>",
        ));
    }
    if !matches!(opts.mode.as_str(), "auto" | "exact" | "coupled") {
        return Err(ForgeError::usage(format!(
            "unknown mode {}; use auto, exact or coupled",
            opts.mode
        )));
    }
    Ok(opts)
}

/// The MTP quantization the pack's own recipe states.
///
/// Bits cannot be recovered from tensor shapes alone — a `U32` row of packed
/// columns is consistent with any of 2, 4 or 8 bits — so this reads the recipe the
/// way `mtplx verify` does, from `config.json` beside the file. The stated
/// `group_size` is returned too, because the probe checks it against the geometry
/// the file actually has: a pack whose recipe block disagrees with its tensors is
/// worth naming rather than silently trusting.
fn recipe_quant(pack_dir: &Path, override_bits: Option<usize>) -> Result<(usize, Option<usize>)> {
    let config = pack_dir.join("config.json");
    if let Some(bits) = override_bits {
        return Ok((bits, None));
    }
    let text = std::fs::read_to_string(&config).map_err(|_| {
        ForgeError::new(format!(
            "no --bits and no {} to read the recipe from",
            config.display()
        ))
    })?;
    let parsed: Value = serde_json::from_str(&text)
        .map_err(|_| ForgeError::new(format!("{} is not JSON", config.display())))?;
    let bits = parsed
        .pointer("/mtplx_recipe/mtp/bits")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    let group = parsed
        .pointer("/mtplx_recipe/mtp/group_size")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok());
    bits.map_or_else(
        || {
            Err(ForgeError::new(format!(
                "{} states no mtplx_recipe.mtp.bits; pass --bits",
                config.display()
            )))
        },
        |width| Ok((width, group)),
    )
}

/// Refuse a run whose base geometry contradicts the recipe it was read under.
///
/// An explicit `--bits` means the operator chose a reading and knows the metadata
/// is being overridden; without one, the numbers would be reported under an
/// assumption the file itself denies.
fn ensure_recipe_agrees(conflicts: &[Value], explicit_bits: Option<usize>) -> Result<()> {
    if conflicts.is_empty() || explicit_bits.is_some() {
        return Ok(());
    }
    Err(ForgeError::new(format!(
        "{} tensor(s) cannot carry the group size mtplx_recipe.mtp states — {}; the recipe block does not describe this file. Re-run with --bits <width> once the real width is established.",
        conflicts.len(),
        conflicts[0]
    )))
}

/// Note a recipe block that the file's own geometry contradicts.
fn note_conflict(base: &BaseTensor, stated_group: Option<usize>, conflicts: &mut Vec<Value>) {
    let Some(group) = stated_group else { return };
    if base.group != group {
        conflicts.push(json!({
            "tensor": base.key,
            "recipe_group_size": group,
            "geometry_group_size": base.group,
            "note": "the file's packed shape cannot carry the group size its recipe states",
        }));
    }
}

/// One `.npy` member of an `.npz`, kept as raw little-endian bytes.
pub struct NpyArray {
    /// The `numpy` descriptor, e.g. `<f4` or `<U57193`.
    pub dtype: String,
    /// Shape, row-major.
    pub shape: Vec<usize>,
    /// Body bytes, in the descriptor's width.
    pub bytes: Vec<u8>,
}

impl NpyArray {
    /// Elements as float32; empty unless the descriptor is `<f4`.
    #[must_use]
    pub fn as_f32(&self) -> Vec<f32> {
        if self.dtype != "<f4" {
            return Vec::new();
        }
        self.bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    /// A fixed-width unicode array decoded, with NUL padding trimmed.
    #[must_use]
    pub fn as_text(&self) -> String {
        if !self.dtype.starts_with("<U") {
            return String::new();
        }
        self.bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .filter_map(char::from_u32)
            .filter(|&c| c != '\0')
            .collect()
    }
}

/// Parse a `.npy` v1/v2/v3 header and its body.
///
/// # Errors
///
/// Fails when the magic is absent, the version is unknown, the array is
/// Fortran-ordered, the descriptor is unsupported, or the shape is not an integer
/// tuple.
pub fn parse_npy(bytes: &[u8]) -> Result<NpyArray> {
    if !bytes.starts_with(b"\x93NUMPY") {
        return Err(ForgeError::new("member is not an .npy array"));
    }
    let major = *bytes.get(6).unwrap_or(&1);
    let (header_len, body_start) = match major {
        1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
        2 | 3 => (offset_of(bytes, 8), 12),
        other => return Err(ForgeError::new(format!("unsupported npy version {other}"))),
    };
    let Some(header_end) = bytes.get(body_start..body_start + header_len) else {
        return Err(ForgeError::new("npy header runs past the member"));
    };
    let header = String::from_utf8_lossy(header_end).into_owned();
    if header.contains("'fortran_order': True") {
        return Err(ForgeError::new("npy array is Fortran-ordered"));
    }
    let dtype = quoted_field(&header, "descr").unwrap_or_default();
    let shape = parse_shape(&header)?;
    let width = element_width(&dtype)
        .ok_or_else(|| ForgeError::new(format!("unsupported npy dtype {dtype}")))?;
    let count: usize = shape.iter().product();
    let start = body_start + header_len;
    let end = start
        .saturating_add(count.saturating_mul(width))
        .min(bytes.len());
    Ok(NpyArray {
        dtype,
        shape,
        bytes: bytes[start..end].to_vec(),
    })
}

/// A descriptor's element width in bytes.
fn element_width(dtype: &str) -> Option<usize> {
    match dtype {
        "<f4" | "<i4" | "<u4" => Some(4),
        "<f8" | "<i8" | "<u8" => Some(8),
        "<i2" | "<u2" => Some(2),
        "<i1" | "<u1" | "|b1" => Some(1),
        other => other
            .strip_prefix("<U")
            .and_then(|rest| rest.parse::<usize>().ok())
            .map(|chars| chars * 4),
    }
}

/// A quoted string field of an `.npy` header dict, e.g. `descr`.
fn quoted_field(header: &str, field: &str) -> Option<String> {
    let needle = format!("'{field}': '");
    let at = header.find(&needle)? + needle.len();
    let rest = header.get(at..)?;
    let end = rest.find('\'')?;
    Some(rest[..end].to_string())
}

/// Read `'shape': (a, b)` from an `.npy` header dict.
fn parse_shape(header: &str) -> Result<Vec<usize>> {
    let at = header
        .find("'shape':")
        .ok_or_else(|| ForgeError::new("npy header has no shape"))?;
    let open = header[at..]
        .find('(')
        .ok_or_else(|| ForgeError::new("npy shape is not a tuple"))?;
    let close = header[at + open..]
        .find(')')
        .ok_or_else(|| ForgeError::new("npy shape is unterminated"))?;
    header[at + open + 1..at + open + close]
        .split(',')
        .map(str::trim)
        .filter(|digit| !digit.is_empty())
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| ForgeError::new("npy shape holds a non-integer"))
}

/// The adapter's tensors and its sidecar metadata.
struct Adapter {
    /// Parsed `metadata_json`.
    metadata: Value,
    /// Float32 arrays, each with its declared shape, keyed by target-prefixed name.
    arrays: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
}

/// Load a sidecar `.npz`: the metadata record plus every float32 tensor.
///
/// # Errors
///
/// Fails when the archive is unreadable, a member is not a parseable `.npy`, or
/// `metadata_json` is not JSON.
fn load_adapter(path: &Path) -> Result<Adapter> {
    let raw =
        std::fs::read(path).map_err(|io| ForgeError::new(format!("{}: {io}", path.display())))?;
    let mut arrays = BTreeMap::new();
    let mut metadata = json!({});
    for (name, body) in npz_members(&raw)? {
        let Some(stem) = name.strip_suffix(".npy") else {
            continue;
        };
        let array = parse_npy(&body)?;
        if stem == "metadata_json" {
            let text = array.as_text();
            metadata = serde_json::from_str(&text)
                .map_err(|_| ForgeError::new("adapter metadata_json is not JSON"))?;
        } else if array.dtype == "<f4" {
            let data = array.as_f32();
            arrays.insert(stem.to_string(), (array.shape, data));
        }
    }
    Ok(Adapter { metadata, arrays })
}

/// One `targets` record of a sidecar's metadata.
///
/// Deserialized rather than read as `f64` and narrowed by hand: JSON holds a
/// number, the residual arithmetic needs `f32`, and letting `serde` do the
/// conversion is the route that does not smuggle in a lossy cast.
#[derive(serde::Deserialize)]
struct TargetMeta {
    /// The adapter's own target path.
    target: String,
    /// `LoRA` rank, as the trainer recorded it.
    #[serde(default)]
    rank: Option<usize>,
    /// `alpha / rank`.
    #[serde(default)]
    scaling: Option<f32>,
    /// Per-draft-depth gate.
    #[serde(default)]
    depth_scales: Vec<f32>,
}

/// Build the trainable linears the sidecar declares.
///
/// # Errors
///
/// Fails when `targets` is not the shape the schema writes, or when a declared
/// target carries a rank that does not divide its tensors.
fn adapter_targets(adapter: &Adapter) -> Result<Vec<AdapterTarget>> {
    let declared: Vec<TargetMeta> = match adapter.metadata.get("targets") {
        Some(list) => serde_json::from_value(list.clone()).map_err(|_| {
            ForgeError::new(
                "adapter metadata targets does not match the c4_mtp_lora_adapter schema",
            )
        })?,
        None => return Ok(Vec::new()),
    };
    let mut out = Vec::new();
    for record in &declared {
        let name = record.target.as_str();
        let (Some((a_shape, a)), Some((_, b))) = (
            adapter.arrays.get(&format!("{name}.lora_a")),
            adapter.arrays.get(&format!("{name}.lora_b")),
        ) else {
            continue;
        };
        // The rank the trainer states, else the leading axis of `lora_a`.
        let rank = record
            .rank
            .filter(|&v| v > 0)
            .or_else(|| a_shape.first().copied());
        let Some(rank) = rank else {
            return Err(ForgeError::new(format!(
                "{name} states no rank and lora_a has no shape"
            )));
        };
        if a.len() < rank || b.len() < rank || a.len() % rank != 0 || b.len() % rank != 0 {
            return Err(ForgeError::new(format!(
                "{name} tensors do not divide by rank {rank}: lora_a {}, lora_b {}",
                a.len(),
                b.len()
            )));
        }
        out.push(AdapterTarget {
            name: name.to_string(),
            rank,
            scaling: record.scaling.unwrap_or(1.0),
            depth_scales: record.depth_scales.clone(),
            out: b.len() / rank,
            inn: a.len() / rank,
            lora_b: b.clone(),
            lora_a: a.clone(),
        });
    }
    Ok(out)
}

/// Residual magnitudes of one target, sampled over its rows and sorted.
///
/// `lora_b * lora_a` is formed one output row at a time: `shared_head` spans half a
/// billion elements, and materializing it whole would ask this probe for more
/// memory than the pack it measures. If a pass yields too few rows to fill the
/// sample, the row stride doubles and the pass repeats, so a tall thin residual
/// still contributes its whole width.
fn delta_magnitudes(target: &AdapterTarget) -> Vec<f32> {
    let mut stride = 1_usize;
    loop {
        let mut out: Vec<f32> = Vec::new();
        let mut column = vec![0_f32; target.inn];
        let mut exhausted = true;
        for (index, b_row) in target.lora_b.chunks(target.rank).enumerate() {
            column.fill(0.0);
            for (k, weight) in b_row.iter().copied().enumerate() {
                if weight.abs().to_bits() == 0 {
                    continue;
                }
                let a_row = &target.lora_a[k * target.inn..][..target.inn];
                for (acc, &a) in column.iter_mut().zip(a_row) {
                    // Kept as a separate multiply and add on purpose: MLX forms the
                    // product in one rounding and the sum in another, and a fused
                    // multiply-add would move the magnitudes this probe then counts.
                    let product = weight * a;
                    *acc += product;
                }
            }
            if index % stride == 0 {
                out.extend(column.iter().map(|&v| (v * target.scaling).abs()));
            }
            if out.len() >= DELTA_SAMPLE_CAP {
                exhausted = false;
                break;
            }
        }
        out.sort_by(f32::total_cmp);
        if !exhausted || out.len() >= DELTA_SAMPLE_CAP || stride > 8192 {
            out.truncate(DELTA_SAMPLE_CAP);
            return out;
        }
        stride *= 2;
    }
}

/// The whole residual matrix, for element-for-element pairing.
fn delta_matrix(target: &AdapterTarget) -> Vec<f32> {
    let mut out = vec![0_f32; target.extent()];
    for (i, b_row) in target.lora_b.chunks(target.rank).enumerate() {
        let row = &mut out[i * target.inn..][..target.inn];
        for (k, weight) in b_row.iter().copied().enumerate() {
            if weight.abs().to_bits() == 0 {
                continue;
            }
            let a_row = &target.lora_a[k * target.inn..][..target.inn];
            for (acc, &a) in row.iter_mut().zip(a_row) {
                let product = weight * a;
                *acc += product;
            }
        }
        for acc in row.iter_mut() {
            *acc *= target.scaling;
        }
    }
    out
}

/// Quantiles, mean and maximum of a sample.
///
/// Indices are reached by integer arithmetic so no float ever decides which
/// element a quantile names.
fn distribution(mut sample: Vec<f32>) -> Value {
    if sample.is_empty() {
        return json!({"count": 0});
    }
    sample.sort_by(f32::total_cmp);
    let last = sample.len() - 1;
    let at = |numer: usize, denom: usize| -> f64 {
        let index = (last * numer + denom / 2) / denom;
        f64::from(sample[index.min(last)])
    };
    let total: f64 = sample.iter().map(|&v| f64::from(v)).sum();
    json!({
        "count": sample.len(),
        "min": at(0, 1),
        "p10": at(1, 10),
        "median": at(1, 2),
        "p90": at(9, 10),
        "max": at(1, 1),
        "mean": total / as_f64(u64::try_from(sample.len()).unwrap_or(1)),
    })
}

/// Half the BF16 step at each measured weight.
fn half_steps(base: &BaseTensor) -> Vec<f32> {
    base.values.iter().map(|&w| bf16_step(w) * 0.5).collect()
}

/// What one pairing decided, as raw counts so tensors of different sizes can be
/// pooled without averaging percentages.
#[derive(Default, Clone, Copy)]
struct Tally {
    /// Weight elements examined.
    elements: u64,
    /// Residuals under half the BF16 step.
    below_bf16: u64,
    /// Weights whose BF16 value the merge left untouched.
    unchanged_bf16: u64,
    /// Residuals under half the pack's own stored step.
    below_grid: u64,
    /// Whether any measured tensor was quantized.
    quantized: bool,
}

impl Tally {
    /// Fold another tally into this one.
    const fn add(&mut self, other: &Self) {
        self.elements += other.elements;
        self.below_bf16 += other.below_bf16;
        self.unchanged_bf16 += other.unchanged_bf16;
        self.below_grid += other.below_grid;
        self.quantized |= other.quantized;
    }

    /// The report row: both criteria, plus what survives.
    fn json(&self) -> Value {
        json!({
            "elements": self.elements,
            "below_half_step_pct": share(self.below_bf16, self.elements),
            "unchanged_on_cast_pct": share(self.unchanged_bf16, self.elements),
            "survives_cast_pct": share(self.elements - self.unchanged_bf16, self.elements),
            "below_half_pack_grid_pct": if self.quantized {
                json!(share(self.below_grid, self.elements))
            } else {
                Value::Null
            },
        })
    }
}

/// Pair every weight with a drawn residual magnitude and count both criteria.
///
/// `deltas` must be sorted. `scale` multiplies each draw, which is how the
/// sensitivity grid is walked without re-reading the pack, and `seed` makes a
/// coupled run reproducible.
fn tally(base: &BaseTensor, deltas: &[f32], scale: f32, seed: u64) -> Tally {
    let mut out = Tally::default();
    if deltas.is_empty() || base.values.is_empty() {
        return out;
    }
    let pool_len = u64::try_from(deltas.len()).unwrap_or(1);
    let mut state = seed;
    let quantized = !base.grid_half_steps.is_empty();
    for (index, &w) in base.values.iter().enumerate() {
        state = mix(state);
        let draw = usize::try_from(state % pool_len).unwrap_or(0);
        let sign = if state >> 63 == 1 { 1.0 } else { -1.0 };
        let delta = deltas[draw] * scale * sign;
        if delta.abs() < bf16_step(w) * 0.5 {
            out.below_bf16 += 1;
        }
        if f32_to_bf16(w + delta) == f32_to_bf16(w) {
            out.unchanged_bf16 += 1;
        }
        if base
            .grid_half_steps
            .get(index)
            .is_some_and(|&step| delta.abs() < step)
        {
            out.below_grid += 1;
        }
        out.elements += 1;
    }
    out.quantized = quantized;
    out
}

/// Pair every weight with its own exact residual and count both criteria.
fn tally_exact(base: &BaseTensor, residual: &[f32]) -> Tally {
    let mut out = Tally::default();
    for (index, &w) in base.values.iter().enumerate() {
        let Some(&delta) = residual.get(index) else {
            break;
        };
        if delta.abs() < bf16_step(w) * 0.5 {
            out.below_bf16 += 1;
        }
        if f32_to_bf16(w + delta) == f32_to_bf16(w) {
            out.unchanged_bf16 += 1;
        }
        out.elements += 1;
    }
    out
}

/// Which pack tensor holds the base of adapter target `name`.
///
/// Adapter paths say `layers.0.mtp_block.self_attn.q_proj`; a pack writes
/// `mtp.layers.0.self_attn.q_proj.weight` — the `mtp` prefix and the `.weight`
/// suffix are both absent from the sidecar's vocabulary. Candidates are tried in
/// order and de-duplicated, and a target matching several tensors is refused
/// rather than guessed.
fn resolve_key(name: &str, header: &Header) -> (Option<String>, Vec<String>) {
    let mut candidates: Vec<String> = Vec::new();
    for variant in [
        format!("mtp.{}", name.replace(".mtp_block", "")),
        format!("mtp.{name}"),
        name.replace(".mtp_block", ""),
    ] {
        for spelled in [variant.clone(), format!("{variant}.weight")] {
            if !candidates.contains(&spelled) {
                candidates.push(spelled);
            }
        }
    }
    let hits: Vec<String> = candidates
        .iter()
        .filter(|candidate| header.get(candidate).is_some())
        .cloned()
        .collect();
    (
        if hits.len() == 1 {
            Some(hits[0].clone())
        } else {
            None
        },
        candidates,
    )
}

/// Read one affine-quantized or dense BF16 rank-2 weight.
///
/// # Errors
///
/// Fails when the tensor is absent, is not rank 2, has an unhandled dtype, or has
/// affine geometry that does not divide.
fn read_base(path: &Path, header: &Header, key: &str, bits: usize) -> Result<BaseTensor> {
    let entry = header
        .get(key)
        .ok_or_else(|| ForgeError::new(format!("pack has no tensor {key}")))?;
    if entry.shape.len() != 2 {
        return Err(ForgeError::new(format!("{key} is not a rank-2 linear")));
    }
    let rows = usize::try_from(entry.shape[0])
        .map_err(|_| ForgeError::new(format!("{key} rows overflow")))?;
    let last = usize::try_from(entry.shape[1])
        .map_err(|_| ForgeError::new(format!("{key} width overflow")))?;
    let base = key.strip_suffix(".weight").unwrap_or(key);
    if header.get(&format!("{base}.scales")).is_none() {
        return read_dense(entry, header, path, key, rows, last);
    }
    read_affine(entry, header, path, base, rows, last, bits)
}

/// Read a dense BF16 weight.
fn read_dense(
    entry: &Entry,
    header: &Header,
    path: &Path,
    key: &str,
    rows: usize,
    cols: usize,
) -> Result<BaseTensor> {
    if Dtype::from_name(&entry.dtype) != Some(Dtype::BF16) {
        return Err(ForgeError::new(format!(
            "{key} is {} with no affine parameters",
            entry.dtype
        )));
    }
    let bytes = safetensors::read_bytes(path, header, entry)?;
    let values = bf16_words(&bytes).into_iter().map(bf16_to_f32).collect();
    Ok(BaseTensor {
        key: key.to_string(),
        rows,
        cols,
        bits: 0,
        group: cols.max(1),
        values,
        grid_half_steps: Vec::new(),
    })
}

/// Unpack an affine `U32` weight against its BF16 scales and biases.
///
/// The unpack follows the pack audit's rule: `bits` low-to-high fields per word,
/// `code * scales + biases` in float32.
fn read_affine(
    entry: &Entry,
    header: &Header,
    path: &Path,
    base: &str,
    rows: usize,
    packed_cols: usize,
    bits: usize,
) -> Result<BaseTensor> {
    let scales_entry = header
        .get(&format!("{base}.scales"))
        .ok_or_else(|| ForgeError::new(format!("{base} has no scales")))?;
    let biases_entry = header
        .get(&format!("{base}.biases"))
        .ok_or_else(|| ForgeError::new(format!("{base} has no biases")))?;
    if Dtype::from_name(&entry.dtype) != Some(Dtype::U32) {
        return Err(ForgeError::new(format!("{} is not U32-packed", entry.key)));
    }
    if bits == 0 || bits > 16 || 32 % bits != 0 {
        return Err(ForgeError::new(format!(
            "{base} states an unusable bit width {bits}"
        )));
    }
    let groups = usize::try_from(*scales_entry.shape.last().unwrap_or(&0)).unwrap_or(0);
    let scale_rows = usize::try_from(*scales_entry.shape.first().unwrap_or(&0)).unwrap_or(0);
    if groups == 0 || scale_rows != rows {
        return Err(ForgeError::new(format!(
            "{base} scales do not line up with its rows"
        )));
    }
    let per_word = 32 / bits;
    let cols = packed_cols.saturating_mul(per_word);
    if cols == 0 || !cols.is_multiple_of(groups) {
        return Err(ForgeError::new(format!(
            "{base} affine geometry does not divide: {bits} bits, {cols} columns, {groups} groups"
        )));
    }
    let weight_bytes = safetensors::read_bytes(path, header, entry)?;
    let scales = bf16_words(&safetensors::read_bytes(path, header, scales_entry)?);
    let biases = bf16_words(&safetensors::read_bytes(path, header, biases_entry)?);
    let words: Vec<u32> = weight_bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    if words.len() != rows.saturating_mul(packed_cols) {
        return Err(ForgeError::new(format!(
            "{base} holds {} words for a {rows}x{packed_cols} packed weight",
            words.len()
        )));
    }
    let mask = (1_u32 << bits) - 1;
    // `groups` counts the scale columns per row; a column's step is chosen by the
    // group of `group_columns` consecutive columns it falls in.
    let group_columns = cols / groups;
    let mut values = Vec::with_capacity(rows.saturating_mul(cols));
    let mut grid_half_steps = Vec::with_capacity(rows.saturating_mul(cols));
    for (row, packed_row) in words.chunks(packed_cols).enumerate() {
        let codes = packed_row
            .iter()
            .flat_map(|&word| (0..per_word).map(move |k| (word >> (k * bits)) & mask));
        for (column, code) in codes.enumerate() {
            // Scales and biases are per row *and* per group: shape [rows, groups].
            let group_index = row.saturating_mul(groups) + column / group_columns;
            let group_scale = bf16_to_f32(*scales.get(group_index).unwrap_or(&0));
            let group_bias = bf16_to_f32(*biases.get(group_index).unwrap_or(&0));
            let product = f32::from(u16::try_from(code).unwrap_or(u16::MAX)) * group_scale;
            let widened = product + group_bias;
            // `mx.dequantize` returns bfloat16, so the base the Python merge widens
            // to float32 is always a BF16 grid point. Rounding here keeps this
            // probe's base bitwise equal to the merge's.
            values.push(bf16_to_f32(f32_to_bf16(widened)));
            grid_half_steps.push(group_scale.abs() * 0.5);
        }
    }
    Ok(BaseTensor {
        key: format!("{base}.weight"),
        rows,
        cols,
        bits,
        group: cols / groups,
        values,
        grid_half_steps,
    })
}

/// `[(member name, decompressed bytes)]` for a stored or deflated zip.
fn npz_members(raw: &[u8]) -> Result<Vec<(String, Vec<u8>)>> {
    let end = find_eocd(raw).ok_or_else(|| ForgeError::new("npz has no zip end record"))?;
    let count = usize::from(u16::from_le_bytes([raw[end + 10], raw[end + 11]]));
    let mut cursor = offset_of(raw, end + 16);
    let mut members = Vec::with_capacity(count);
    for _ in 0..count {
        let (name, method, compressed, local) = central_entry(raw, cursor)?;
        cursor = next_central(raw, cursor)?;
        let body = local_body(raw, local, compressed, &name)?;
        let bytes = match method {
            0 => body,
            8 => inflate(&body)?,
            other => {
                return Err(ForgeError::new(format!(
                    "npz member {name} uses method {other}"
                )));
            }
        };
        members.push((name, bytes));
    }
    Ok(members)
}

/// One central-directory record's name, method, size and local offset.
fn central_entry(raw: &[u8], cursor: usize) -> Result<(String, u16, usize, usize)> {
    let head = raw
        .get(cursor..cursor + 46)
        .ok_or_else(|| ForgeError::new("npz central directory runs past the file"))?;
    if u32::from_le_bytes([head[0], head[1], head[2], head[3]]) != 0x0201_4b50 {
        return Err(ForgeError::new("npz central directory is malformed"));
    }
    let method = u16::from_le_bytes([head[10], head[11]]);
    let compressed = usize::try_from(u32::from_le_bytes([head[20], head[21], head[22], head[23]]))
        .unwrap_or(usize::MAX);
    let name_len = usize::from(u16::from_le_bytes([head[28], head[29]]));
    let local = usize::try_from(u32::from_le_bytes([head[42], head[43], head[44], head[45]]))
        .unwrap_or(usize::MAX);
    let name = raw
        .get(cursor + 46..cursor + 46 + name_len)
        .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
        .ok_or_else(|| ForgeError::new("npz member name runs past the file"))?;
    Ok((name, method, compressed, local))
}

/// The offset of the next central-directory record.
fn next_central(raw: &[u8], cursor: usize) -> Result<usize> {
    let head = raw
        .get(cursor..cursor + 46)
        .ok_or_else(|| ForgeError::new("npz central directory is truncated"))?;
    let name_len = usize::from(u16::from_le_bytes([head[28], head[29]]));
    let extra_len = usize::from(u16::from_le_bytes([head[30], head[31]]));
    let comment_len = usize::from(u16::from_le_bytes([head[32], head[33]]));
    cursor
        .checked_add(46 + name_len + extra_len + comment_len)
        .ok_or_else(|| ForgeError::new("npz central directory overflows"))
}

/// A member's stored bytes, located through its local header.
fn local_body(raw: &[u8], local: usize, compressed: usize, name: &str) -> Result<Vec<u8>> {
    let head = raw
        .get(local..local + 30)
        .ok_or_else(|| ForgeError::new(format!("npz local header for {name} is past the file")))?;
    if u32::from_le_bytes([head[0], head[1], head[2], head[3]]) != 0x0403_4b50 {
        return Err(ForgeError::new(format!(
            "npz local header for {name} is malformed"
        )));
    }
    let name_len = usize::from(u16::from_le_bytes([head[26], head[27]]));
    let extra_len = usize::from(u16::from_le_bytes([head[28], head[29]]));
    let start = local.saturating_add(30 + name_len + extra_len);
    raw.get(start..start + compressed)
        .map(<[u8]>::to_vec)
        .ok_or_else(|| ForgeError::new(format!("npz member {name} runs past the file")))
}

/// The offset of the end-of-central-directory record.
fn find_eocd(raw: &[u8]) -> Option<usize> {
    let lowest = raw.len().saturating_sub(65_557);
    (lowest..raw.len().saturating_sub(3))
        .rev()
        .find(|&i| raw[i..].starts_with(&[0x50, 0x4b, 0x05, 0x06]))
}

/// Inflate one raw-deflate member.
fn inflate(body: &[u8]) -> Result<Vec<u8>> {
    use std::io::Read as _;
    let mut decoder = flate2::read::DeflateDecoder::new(body);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|io| ForgeError::new(format!("npz inflate failed: {io}")))?;
    Ok(out)
}

/// Describe every adapter target and collect the pooled residual magnitudes.
///
/// Returns the per-target rows, the sorted pool the coupled tallies draw from,
/// and how many targets carry any signal at all.
fn residual_report(targets: &[AdapterTarget]) -> (Vec<Value>, Vec<f32>, usize) {
    let mut rows = Vec::new();
    let mut pool: Vec<f32> = Vec::new();
    let mut with_signal = 0_usize;
    for target in targets {
        let magnitudes = delta_magnitudes(target);
        let untrained = target.is_untrained();
        if !untrained {
            with_signal += 1;
            pool.extend(magnitudes.iter().copied());
        }
        rows.push(json!({
            "target": target.name,
            "rank": target.rank,
            "scaling": f64::from(target.scaling),
            "depth_scales": target
                .depth_scales
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<f64>>(),
            "shape": [target.out, target.inn],
            "elements": target.extent(),
            "untrained": untrained,
            "abs_delta": distribution(magnitudes),
        }));
    }
    pool.sort_by(f32::total_cmp);
    (rows, pool, with_signal)
}

/// Run the probe over a sidecar and a pack, and report as JSON.
///
/// # Errors
///
/// Fails on a bad argument, an unreadable sidecar or pack, or affine geometry that
/// does not divide.
pub fn run(argv: &[String]) -> Result<Value> {
    let opts = parse_args(argv)?;
    let adapter = load_adapter(&opts.adapter)?;
    let targets = adapter_targets(&adapter)?;
    if targets.is_empty() {
        return Err(ForgeError::new("the sidecar declares no usable targets"));
    }
    let header = Header::read(&opts.pack)?;
    let pack_dir = opts.pack.parent().unwrap_or_else(|| Path::new("."));
    let (bits, stated_group) = recipe_quant(pack_dir, opts.bits)?;

    let (residual_rows, pool, with_signal) = residual_report(&targets);

    let mut measured = Vec::new();
    let mut skipped = Vec::new();
    let mut exact_rows = Vec::new();
    let mut pooled = vec![Tally::default(); opts.scale_grid.len()];
    let mut conflicts = Vec::new();
    for target in &targets {
        let (key, tried) = resolve_key(&target.name, &header);
        let Some(key) = key else {
            skipped.push(json!({"target": target.name, "candidates": tried}));
            continue;
        };
        let base = match read_base(&opts.pack, &header, &key, bits) {
            Ok(base) => base,
            Err(error) => {
                skipped
                    .push(json!({"target": target.name, "tensor": key, "refused": error.message}));
                continue;
            }
        };
        note_conflict(&base, stated_group, &mut conflicts);
        let steps = half_steps(&base);
        let mut coupled_rows = Vec::with_capacity(opts.scale_grid.len());
        for (slot, &scale) in opts.scale_grid.iter().enumerate() {
            let counted = tally(&base, &pool, scale, 0x5E51_5E51_5E51_5E51);
            pooled[slot].add(&counted);
            coupled_rows.push(json!({"delta_scale": f64::from(scale), "tally": counted.json()}));
        }
        let mut row = json!({
            "target": target.name,
            "tensor": base.key,
            "shape": [base.rows, base.cols],
            "precision": if base.bits == 0 {
                "BF16".to_string()
            } else {
                format!("Q{}/g{}", base.bits, base.group)
            },
            "elements": base.values.len(),
            "bf16_half_step": distribution(steps),
            "pack_grid_half_step": distribution(base.grid_half_steps.clone()),
            "coupled": coupled_rows,
        });
        if opts.dump_head > 0 {
            // The bit pattern is the lossless record: decimal text can be rounded
            // by any consumer, a u32 cannot. `head_values` is the same number
            // widened, printed at shortest-round-trip width.
            let head = &base.values[..opts.dump_head.min(base.values.len())];
            row["head_bits"] = json!(head.iter().map(|&v| v.to_bits()).collect::<Vec<u32>>());
            row["head_values"] = json!(head.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>());
        }
        if opts.mode != "coupled" {
            pair_exact(target, &base, &mut exact_rows, &mut row);
        }
        measured.push(row);
    }

    ensure_recipe_agrees(&conflicts, opts.bits)?;

    let coupled = opts.mode != "exact";
    Ok(json!({
        "adapter": opts.adapter.display().to_string(),
        "pack": opts.pack.display().to_string(),
        "recipe_bits": bits,
        "recipe_group_size": stated_group.map_or(Value::Null, |v| json!(v)),
        "recipe_conflicts": conflicts,
        "mode": opts.mode,
        "assumption": if coupled {
            "coupled rows draw real residual magnitudes independently of real base weights: both marginals are measured, the joint is assumed"
        } else {
            "exact rows pair each adapter residual with the base weight it would actually be merged into"
        },
        "adapter_rank": targets.first().map(|t| t.rank),
        "adapter_steps": adapter.metadata.get("steps").cloned().unwrap_or(Value::Null),
        "adapter_learning_rate": adapter.metadata.get("learning_rate").cloned().unwrap_or(Value::Null),
        "residual_pool": {
            "targets_with_signal": with_signal,
            "targets_without_signal": targets.len() - with_signal,
            "abs_delta": distribution(pool),
        },
        "adapter_targets": residual_rows,
        "measured": measured,
        "pooled_over_measured_tensors": opts
            .scale_grid
            .iter()
            .zip(pooled.iter())
            .map(|(&scale, counted)| {
                json!({"delta_scale": f64::from(scale), "tally": counted.json()})
            })
            .collect::<Vec<Value>>(),
        "unmapped": skipped,
        "exact_pairings": exact_rows,
    }))
}

/// Pair a base tensor with its adapter's residual when the geometry agrees, and
/// record the refusal when it does not.
fn pair_exact(target: &AdapterTarget, base: &BaseTensor, sink: &mut Vec<Value>, row: &mut Value) {
    if target.out != base.rows || target.inn != base.cols {
        sink.push(json!({
            "target": target.name,
            "tensor": base.key,
            "refused": format!(
                "adapter shape {}x{} does not match pack shape {}x{}",
                target.out, target.inn, base.rows, base.cols
            ),
        }));
        return;
    }
    if target.extent() > MAX_EXACT_ELEMENTS {
        sink.push(json!({
            "target": target.name,
            "tensor": base.key,
            "refused": format!("{} elements exceeds the exact-pairing cap", target.extent()),
        }));
        return;
    }
    let result = tally_exact(base, &delta_matrix(target));
    sink.push(json!({"target": target.name, "tensor": base.key, "exact": result.json()}));
    row["exact"] = json!(result.json());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_step_is_the_seven_bit_spacing_inside_a_binade() {
        assert!((bf16_step(1.0) - 2_f32.powi(-7)).abs() < 1e-12);
        assert!((bf16_step(0.25) - 2_f32.powi(-9)).abs() < 1e-12);
        assert!((bf16_step(-3.0) - 2_f32.powi(-6)).abs() < 1e-12);
    }

    #[test]
    fn a_residual_under_half_a_step_leaves_the_weight_alone() {
        let weight = 0.02_f32;
        let step = bf16_step(weight);
        let nudged = step * 0.4;
        assert!(step > 0.0);
        assert_eq!(f32_to_bf16(weight + nudged), f32_to_bf16(weight));
        assert_ne!(f32_to_bf16(weight + step), f32_to_bf16(weight));
    }

    #[test]
    fn an_untrained_target_reads_as_no_signal() {
        let target = AdapterTarget {
            name: "x".to_string(),
            rank: 1,
            scaling: 1.0,
            depth_scales: vec![1.0],
            out: 2,
            inn: 2,
            lora_b: vec![0.0, -0.0, 0.0, 0.0],
            lora_a: vec![0.0; 4],
        };
        assert!(target.is_untrained());
    }

    #[test]
    fn draws_reproduce_a_previous_run() {
        assert_eq!(mix(7), mix(7));
        assert_ne!(mix(7), mix(8));
    }

    #[test]
    fn shares_of_nothing_are_zero() {
        // Bit patterns, so the assertion does not depend on float equality.
        assert_eq!(share(0, 0).to_bits(), 0.0_f64.to_bits());
        assert!((share(1, 4) - 25.0).abs() < 1e-9);
    }

    #[test]
    fn an_npy_v1_header_round_trips() {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }";
        let mut bytes = vec![0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0];
        let header_len = u16::try_from(header.len()).unwrap_or(u16::MAX);
        bytes.extend_from_slice(&header_len.to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        for value in 0..6_u16 {
            bytes.extend_from_slice(&f32::from(value).to_le_bytes());
        }
        let array = parse_npy(&bytes).expect("parses");
        assert_eq!(array.dtype, "<f4");
        assert_eq!(array.shape, vec![2, 3]);
        assert_eq!(array.as_f32(), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn a_fortran_ordered_array_is_refused_not_misread() {
        let header = "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }";
        let mut bytes = vec![0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0];
        let header_len = u16::try_from(header.len()).unwrap_or(u16::MAX);
        bytes.extend_from_slice(&header_len.to_le_bytes());
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&[0u8; 16]);
        assert!(parse_npy(&bytes).is_err());
    }
}
