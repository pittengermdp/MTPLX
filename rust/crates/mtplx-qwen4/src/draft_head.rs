//! The draft LM head's selection, FRSPEC compact table and receipt.
//!
//! Python's `--draft-lm-head-bits/group-size/mode` select the draft-only copy
//! of the pack's `lm_head` (`mtplx.draft_lm_head._install_draft_lm_head`), and
//! FRSPEC (`mtplx.frspec_draft.install_frspec_draft_head`) cuts the compact
//! proposal head from it. The live production launch asks for a 4-bit/g64
//! affine draft head and installs the 4-bit 65,536-row
//! `builtin:qwen38-code-64k` table over a 248,320-row vocabulary.
//!
//! The port's [`crate::draft_vocab::DraftVocab`] builds those rows. This module
//! owns the decisions around them: the requested layout, the FRSPEC table
//! parameters, the identity of the installed rows, the `/health`
//! `draft_lm_head` receipt, and the MTP head's storage-format counts. Every
//! combination the port cannot serve is refused with a reason; a flag is
//! never accepted and then silently dropped.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{
    DequantizeOptions, QuantizationMode, QuantizeOptions, concatenate, dequantize, quantize,
};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{QuantizedLinear, SafetensorsHeader};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::recurrence::switch_on;
use crate::{Error, Result};

/// Rows of the vocabulary the ranked table was built for.
pub const VOCABULARY_ROWS: i32 = 248_320;
/// Rows the built-in FRSPEC table carries.
pub const FRSPEC_N: usize = 65_536;
/// The only FRSPEC vocabulary the port serves.
pub const FRSPEC_VOCABULARY: &str = "builtin:qwen38-code-64k";
/// Rows requantized at a time. A quantization group never crosses a row, so
/// the split changes no value; it bounds the dense copy at 32 MiB.
const CHUNK: i32 = 8_192;
/// The group size every head layout the port serves uses.
pub const DRAFT_GROUP_SIZE: i32 = 64;

/// `--draft-lm-head-bits`' plumbing from the CLI.
pub const BITS_ENV: &str = "MTPLX_RS_DRAFT_LM_HEAD_BITS";
/// `--draft-lm-head-group-size`' plumbing from the CLI.
pub const GROUP_SIZE_ENV: &str = "MTPLX_RS_DRAFT_LM_HEAD_GROUP_SIZE";
/// `--draft-lm-head-mode`' plumbing from the CLI.
pub const MODE_ENV: &str = "MTPLX_RS_DRAFT_LM_HEAD_MODE";
/// Python's FRSPEC switch, on by default for this pack.
pub const FRSPEC_DRAFT_ENV: &str = "MTPLX_FRSPEC_DRAFT";
/// Python's ranked-vocabulary selector.
pub const FRSPEC_VOCAB_ENV: &str = "MTPLX_FRSPEC_VOCAB";
/// Python's optional row cap; the built-in table only accepts its full size.
pub const FRSPEC_N_ENV: &str = "MTPLX_FRSPEC_N";
/// Python's explicit compact-table bit width.
pub const FRSPEC_PACK_BITS_ENV: &str = "MTPLX_FRSPEC_PACK_BITS";
/// Python's legacy swap; not served by the port.
pub const FRSPEC_LEGACY_ENV: &str = "MTPLX_FRSPEC_LEGACY";

/// Whether `raw` is one of the truthy spellings Python's switches accept.
fn truthy(raw: Option<&str>) -> bool {
    raw.is_some_and(|raw| {
        matches!(
            raw.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on" | "enabled"
        )
    })
}

/// The draft LM head quantization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftHeadMode {
    /// Affine quantization (scale and bias per group); the only mode served.
    Affine,
}

impl DraftHeadMode {
    /// The mode's name in Python's reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Affine => "affine",
        }
    }

    fn parse(raw: &str) -> Result<Self> {
        if raw.eq_ignore_ascii_case("affine") {
            Ok(Self::Affine)
        } else {
            Err(Error::Config(format!(
                "{MODE_ENV}={raw:?}: the Rust port serves the affine draft LM head only"
            )))
        }
    }
}

/// The draft-only head the `--draft-lm-head-*` flags select.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftHeadSpec {
    /// Bits per weight of the draft head.
    pub bits: i32,
    /// Columns per quantization group.
    pub group_size: i32,
    /// Quantization mode.
    pub mode: DraftHeadMode,
}

impl Default for DraftHeadSpec {
    /// Python's `--draft-lm-head-*` defaults: 4-bit, group 64, affine.
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: DRAFT_GROUP_SIZE,
            mode: DraftHeadMode::Affine,
        }
    }
}

impl DraftHeadSpec {
    /// The layout the environment the CLI publishes asks for, or the
    /// production default when nothing is set.
    ///
    /// # Errors
    ///
    /// Fails for a bit width, group size or mode the port cannot serve.
    pub fn from_env() -> Result<Self> {
        let env = |name: &str| std::env::var(name).ok();
        Self::from_values(
            env(BITS_ENV).as_deref(),
            env(GROUP_SIZE_ENV).as_deref(),
            env(MODE_ENV).as_deref(),
        )
    }

    /// Parse explicit flag values; `None` or an empty value keeps the
    /// production default.
    ///
    /// # Errors
    ///
    /// Fails for a bit width other than 4 or 8, a group size other than 64,
    /// or a mode other than affine.
    pub fn from_values(
        bits: Option<&str>,
        group_size: Option<&str>,
        mode: Option<&str>,
    ) -> Result<Self> {
        let default = Self::default();
        let bits = match bits.map(str::trim).filter(|value| !value.is_empty()) {
            None => default.bits,
            Some(raw) => {
                let bits = raw.parse::<i32>().map_err(|_| {
                    Error::Config(format!("{BITS_ENV}={raw:?}: expected an integer"))
                })?;
                if !matches!(bits, 4 | 8) {
                    return Err(Error::Config(format!(
                        "{BITS_ENV}={bits}: the Rust port serves 4-bit or 8-bit draft heads"
                    )));
                }
                bits
            }
        };
        let group_size = match group_size
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            None => default.group_size,
            Some(raw) => {
                let group = raw.parse::<i32>().map_err(|_| {
                    Error::Config(format!("{GROUP_SIZE_ENV}={raw:?}: expected an integer"))
                })?;
                if group != DRAFT_GROUP_SIZE {
                    return Err(Error::Config(format!(
                        "{GROUP_SIZE_ENV}={group}: the Rust port serves groups of {DRAFT_GROUP_SIZE}"
                    )));
                }
                group
            }
        };
        let mode = match mode.map(str::trim).filter(|value| !value.is_empty()) {
            None => default.mode,
            Some(raw) => DraftHeadMode::parse(raw)?,
        };
        Ok(Self {
            bits,
            group_size,
            mode,
        })
    }
}

/// FRSPEC's compact-table selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrspecSpec {
    /// Whether the compact table is installed.
    pub enabled: bool,
    /// The vocabulary name reported in the receipt.
    pub vocabulary: String,
    /// Table rows.
    pub n: usize,
    /// Explicit `MTPLX_FRSPEC_PACK_BITS`; `None` keeps the draft head's bits,
    /// as Python's unset switch does.
    pub pack_bits: Option<i32>,
}

impl FrspecSpec {
    /// Resolve the FRSPEC switch from the environment.
    ///
    /// # Errors
    ///
    /// Fails for an FRSPEC configuration the port cannot reproduce rather
    /// than ignoring it: a custom vocabulary, a truncated built-in table, a
    /// 3-bit pack, or the legacy head swap.
    pub fn from_env(draft: DraftHeadSpec) -> Result<Self> {
        let env = |name: &str| std::env::var(name).ok();
        Self::from_values(
            draft,
            env(FRSPEC_DRAFT_ENV).as_deref(),
            env(FRSPEC_VOCAB_ENV).as_deref(),
            env(FRSPEC_N_ENV).as_deref(),
            env(FRSPEC_PACK_BITS_ENV).as_deref(),
            env(FRSPEC_LEGACY_ENV).as_deref(),
        )
    }

    /// [`FrspecSpec::from_env`] over explicit values, for tests.
    ///
    /// # Errors
    ///
    /// As [`FrspecSpec::from_env`].
    pub fn from_values(
        draft: DraftHeadSpec,
        enabled: Option<&str>,
        vocabulary: Option<&str>,
        n: Option<&str>,
        pack_bits: Option<&str>,
        legacy: Option<&str>,
    ) -> Result<Self> {
        // Unset means on: the production pack enables FRSPEC in its profile,
        // and the port's historical default for this pack was on too.
        let enabled = switch_on(enabled, true);
        if !enabled {
            return Ok(Self {
                enabled: false,
                vocabulary: FRSPEC_VOCABULARY.to_owned(),
                n: FRSPEC_N,
                pack_bits: None,
            });
        }
        if truthy(legacy) {
            return Err(Error::Config(format!(
                "{FRSPEC_LEGACY_ENV} is not supported by the Rust port; the compact head is bound directly"
            )));
        }
        let vocabulary = vocabulary
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(FRSPEC_VOCABULARY)
            .to_owned();
        if vocabulary != FRSPEC_VOCABULARY {
            return Err(Error::Config(format!(
                "{FRSPEC_VOCAB_ENV}={vocabulary:?}: the Rust port serves only the built-in {FRSPEC_VOCABULARY} vocabulary"
            )));
        }
        let n = match n.map(str::trim).filter(|value| !value.is_empty()) {
            None => FRSPEC_N,
            Some(raw) => {
                let rows = raw.parse::<usize>().map_err(|_| {
                    Error::Config(format!("{FRSPEC_N_ENV}={raw:?}: expected an integer"))
                })?;
                if rows != FRSPEC_N {
                    return Err(Error::Config(format!(
                        "{FRSPEC_N_ENV}={rows}: the built-in vocabulary is row-sorted and only supports its full {FRSPEC_N} rows"
                    )));
                }
                rows
            }
        };
        let pack_bits = match pack_bits.map(str::trim).filter(|value| !value.is_empty()) {
            None => None,
            Some("4") => Some(4),
            Some("3") => {
                return Err(Error::Config(format!(
                    "{FRSPEC_PACK_BITS_ENV}=3: the Rust port packs the compact draft head at 4 bits"
                )));
            }
            Some(other) => {
                return Err(Error::Config(format!(
                    "{FRSPEC_PACK_BITS_ENV}={other:?}: expected 4 or unset"
                )));
            }
        };
        // `MTPLX_FRSPEC_REQUANT` only selects the draft head's own bits when
        // those are below 8, which is already `table_bits`' fallback; no
        // separate branch is needed.
        let _ = draft;
        Ok(Self {
            enabled: true,
            vocabulary,
            n,
            pack_bits,
        })
    }

    /// The bit width of the compact table: explicit `MTPLX_FRSPEC_PACK_BITS`
    /// when given, else the draft head's own bits.
    #[must_use]
    pub const fn table_bits(&self, draft: DraftHeadSpec) -> i32 {
        match self.pack_bits {
            Some(bits) => bits,
            None => draft.bits,
        }
    }
}

/// Whether the environment explicitly asks for a draft-head cut or a
/// non-production FRSPEC configuration. The production defaults (the draft
/// head layout unset, FRSPEC on with the built-in vocabulary and 4-bit pack)
/// are not explicit: packs whose `lm_head` is not the 248,320-row Qwen4 head
/// keep their whole head silently as before.
#[must_use]
pub fn explicitly_requested() -> bool {
    let nonempty = |name: &str| {
        std::env::var(name)
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    [BITS_ENV, GROUP_SIZE_ENV, MODE_ENV]
        .iter()
        .any(|name| nonempty(name).is_some())
        || nonempty(FRSPEC_VOCAB_ENV).is_some_and(|value| value != FRSPEC_VOCABULARY)
        || nonempty(FRSPEC_N_ENV).is_some_and(|value| value != FRSPEC_N.to_string())
        || nonempty(FRSPEC_PACK_BITS_ENV).is_some_and(|value| value != "4")
        || truthy(nonempty(FRSPEC_LEGACY_ENV).as_deref())
}

/// One head's quantized layout, as Python's draft-head report spells it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct DraftHeadLayout {
    /// Bits per weight.
    pub bits: i32,
    /// Columns per quantization group.
    pub group_size: i32,
    /// Quantization mode.
    pub mode: String,
    /// Packed weight shape.
    pub weight_shape: Vec<i32>,
    /// Scale shape.
    pub scales_shape: Vec<i32>,
}

/// The FRSPEC compact-table report Python's `install_frspec_draft_head` returns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct FrspecReceipt {
    /// Whether the compact table was installed.
    pub installed: bool,
    /// Why it was not, when it was not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Table rows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<i32>,
    /// Rows of the vocabulary the table indexes into.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_rows: Option<i32>,
    /// Bits per weight of the compact table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bits: Option<i32>,
    /// Columns per quantization group of the compact table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_size: Option<i32>,
    /// Quantization mode of the compact table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// The vocabulary name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocabulary: Option<String>,
    /// Table rows over vocabulary rows, rounded to four decimals.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bytes_ratio: Option<f64>,
    /// How the rows are stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage: Option<String>,
    /// Which head the rows were cut from.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// The draft head's output domain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_mode: Option<String>,
    /// Whether the legacy head swap ran (never in the port).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_swap: Option<bool>,
    /// Seconds the installation took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_s: Option<f64>,
}

impl FrspecReceipt {
    /// The installed compact-table report, as Python's
    /// `install_frspec_draft_head` writes it.
    #[must_use]
    pub fn installed(
        spec: &FrspecSpec,
        draft: DraftHeadSpec,
        table_rows: i32,
        group_size: i32,
        elapsed_s: Option<f64>,
    ) -> Self {
        Self {
            installed: true,
            reason: None,
            n: Some(table_rows),
            vocab_rows: Some(VOCABULARY_ROWS),
            bits: Some(spec.table_bits(draft)),
            group_size: Some(group_size),
            mode: Some(draft.mode.as_str().to_owned()),
            vocabulary: Some(spec.vocabulary.clone()),
            bytes_ratio: Some(bytes_ratio(
                usize::try_from(table_rows).unwrap_or(0),
                VOCABULARY_ROWS,
            )),
            storage: Some("packed_ranked_rows".into()),
            source: Some("native_mtp_head".into()),
            output_mode: Some("full".into()),
            legacy_swap: Some(false),
            elapsed_s,
        }
    }

    /// A compact table that was not installed, with Python's reason field.
    #[must_use]
    pub fn declined(reason: impl Into<String>) -> Self {
        Self {
            installed: false,
            reason: Some(reason.into()),
            ..Self::default()
        }
    }
}

/// Python's `/health` `draft_lm_head`: the original head, the draft-only
/// layout its flags select, and the FRSPEC table installed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DraftHeadReceipt {
    /// The pack's `lm_head` layout.
    pub original: DraftHeadLayout,
    /// The draft-only layout the flags select.
    pub draft_only: DraftHeadLayout,
    /// Set when the draft head reused the target's quantization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reused_existing_quantization: Option<bool>,
    /// Seconds the installation took.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_s: Option<f64>,
    /// The compact table, when FRSPEC ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frspec: Option<FrspecReceipt>,
    /// `sha256` prefix over the arrays the port installed (the compact table
    /// when FRSPEC is on, the draft-only head otherwise). `/health` reports
    /// it as `draft_head_identity`. Python's `_draft_head_identity` hashes
    /// the unpruned draft head and its `_array_bytes` falls back to `repr()`
    /// for bfloat16 scales and biases, so this is the port's own digest
    /// rather than a value expected to equal Python's.
    #[serde(skip, default)]
    pub identity: String,
}

/// The layout of `lm_head` itself.
///
/// # Errors
///
/// Fails when the head's shapes are not two-dimensional.
pub(crate) fn layout_of(lm_head: &QuantizedLinear) -> Result<DraftHeadLayout> {
    let shape = |name: &str, array: &Array| -> Result<Vec<i32>> {
        let shape = array.shape();
        if shape.len() != 2 {
            return Err(Error::Config(format!(
                "the draft LM head's {name} has shape {shape:?}; expected two dimensions"
            )));
        }
        Ok(shape.to_vec())
    };
    Ok(DraftHeadLayout {
        bits: lm_head.bits,
        group_size: lm_head.group_size,
        mode: DraftHeadMode::Affine.as_str().to_owned(),
        weight_shape: shape("weight", &lm_head.weight)?,
        scales_shape: shape("scales", &lm_head.scales)?,
    })
}

/// The draft-only head's layout derived from the target head's shapes and the
/// requested `spec`, per Python's `_make_requantized_head` report.
///
/// # Errors
///
/// Fails when the target head's input width does not divide into groups or
/// packed words at the requested layout.
pub(crate) fn draft_only_layout(
    original: &DraftHeadLayout,
    spec: DraftHeadSpec,
) -> Result<DraftHeadLayout> {
    let packed_in = original
        .scales_shape
        .get(1)
        .copied()
        .ok_or_else(|| Error::Config("the draft LM head has no scale columns".into()))?;
    let in_dims = packed_in
        .checked_mul(original.group_size)
        .filter(|dims| *dims > 0)
        .ok_or_else(|| Error::Config("the draft LM head has a zero input width".into()))?;
    if in_dims % spec.group_size != 0 || in_dims * spec.bits % 32 != 0 {
        return Err(Error::Config(format!(
            "the draft LM head's input width {in_dims} does not pack at {}-bit/g{}",
            spec.bits, spec.group_size
        )));
    }
    let rows = original
        .weight_shape
        .first()
        .copied()
        .ok_or_else(|| Error::Config("the draft LM head has no rows".into()))?;
    Ok(DraftHeadLayout {
        bits: spec.bits,
        group_size: spec.group_size,
        mode: spec.mode.as_str().to_owned(),
        weight_shape: vec![rows, in_dims * spec.bits / 32],
        scales_shape: vec![rows, in_dims / spec.group_size],
    })
}

/// Whether `head` already has the layout `spec` asks for, so Python's
/// `_make_requantized_head` reuses it instead of requantizing.
#[must_use]
pub(crate) fn matches_spec(head: &QuantizedLinear, spec: DraftHeadSpec) -> bool {
    head.bits == spec.bits && head.group_size == spec.group_size
}

/// Dequantize `source`'s rows `start..end` and requantize them at
/// `bits`/`group_size` affine, with Python's dtype choice.
fn quantize_chunk(
    source: &QuantizedLinear,
    start: i32,
    end: i32,
    bits: i32,
    group_size: i32,
) -> Result<(Array, Array, Array)> {
    let dtype = if source.scales.dtype() == Dtype::Float16 {
        Dtype::Float16
    } else {
        Dtype::Bfloat16
    };
    let failed = |e: &dyn std::fmt::Display| Error::Config(format!("the draft LM head: {e}"));
    let dense = dequantize(
        source.weight.index(start..end),
        source.scales.index(start..end),
        &source.biases.index(start..end),
        DequantizeOptions {
            mode: QuantizationMode::Affine,
            group_size: Some(source.group_size),
            bits: Some(source.bits),
        },
    )
    .map_err(|e| failed(&e))?
    .as_dtype(dtype)?;
    let (weight, scale, bias) = quantize(
        &dense,
        QuantizeOptions {
            mode: QuantizationMode::Affine,
            group_size: Some(group_size),
            bits: Some(bits),
        },
    )
    .map_err(|e| failed(&e))?;
    let bias = bias.ok_or_else(|| Error::Config("an affine quantize without biases".into()))?;
    eval([&weight, &scale, &bias])?;
    Ok((weight, scale, bias))
}

/// Requantize `source`'s first `count` rows to `spec`, in row chunks exactly
/// like Python's `_requantize_in_row_chunks`. Quantization groups never cross
/// a row, so the chunking changes no value.
///
/// # Errors
///
/// Fails when MLX does, or when a quantize returns no biases.
pub(crate) fn requantize_rows(
    source: &QuantizedLinear,
    count: i32,
    spec: DraftHeadSpec,
) -> Result<QuantizedLinear> {
    let mut weights = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut start = 0;
    while start < count {
        let end = count.min(start + CHUNK);
        let (weight, scale, bias) =
            quantize_chunk(source, start, end, spec.bits, spec.group_size)?;
        weights.push(weight);
        scales.push(scale);
        biases.push(bias);
        start = end;
    }
    Ok(QuantizedLinear {
        weight: concatenate(&weights, 0)?,
        scales: concatenate(&scales, 0)?,
        biases: concatenate(&biases, 0)?,
        group_size: spec.group_size,
        bits: spec.bits,
    })
}

/// `sha256` over `weight`, `scales` then `biases` (raw bytes), first 16 hex
/// digits, as the port's `draft_head_identity`.
///
/// # Errors
///
/// Fails when MLX cannot view or evaluate an array as bytes.
pub(crate) fn identity_of_head(head: &QuantizedLinear) -> Result<String> {
    let mut hasher = Sha256::new();
    for array in [&head.weight, &head.scales, &head.biases] {
        let bytes = array.view_dtype(Dtype::Uint8)?;
        bytes.eval()?;
        hasher.update(bytes.as_slice::<u8>());
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(hex, "{byte:02x}");
    }
    hex.truncate(16);
    Ok(hex)
}

/// Round a ratio to four decimals, as Python's `round(n / vocab_rows, 4)`.
#[must_use]
pub fn bytes_ratio(n: usize, vocab_rows: i32) -> f64 {
    let ratio = n as f64 / f64::from(vocab_rows);
    (ratio * 10_000.0).round() / 10_000.0
}

/// Round seconds to milliseconds, Python's `round(seconds, 3)`.
#[must_use]
pub fn round_seconds(seconds: f64) -> f64 {
    (seconds * 1_000.0).round() / 1_000.0
}

/// The production draft-head receipt for an `lm_head` and the environment's
/// selected layout, without building the rows. Used by tests and by
/// diagnostics that only need the layout.
///
/// # Errors
///
/// Fails for an inconsistent layout or an unsupported FRSPEC setting.
pub fn planned_receipt(lm_head: &QuantizedLinear) -> Result<DraftHeadReceipt> {
    let draft = DraftHeadSpec::from_env()?;
    let frspec = FrspecSpec::from_env(draft)?;
    let original = layout_of(lm_head)?;
    let draft_only = draft_only_layout(&original, draft)?;
    Ok(DraftHeadReceipt {
        original,
        draft_only,
        reused_existing_quantization: matches_spec(lm_head, draft).then_some(true),
        elapsed_s: None,
        frspec: frspec.enabled.then(|| {
            FrspecReceipt::installed(
                &frspec,
                draft,
                i32::try_from(frspec.n).unwrap_or(i32::MAX),
                draft.group_size,
                None,
            )
        }),
        identity: String::new(),
    })
}

/// How the pack's MTP head modules are stored, counted by format as Python's
/// `mtp_patch.draft_head_formats` reports them.
///
/// Python walks `text.mtp.named_modules()` after its gate/up fusion, counting
/// each `QuantizedLinear` (`"{bits}-bit {mode}, group {group}"`) and each
/// dense `Linear` (`bfloat16`, ...). The port reads the same module list off
/// `mtp.safetensors` and the pack's config: dense hyper-connection and `fc`
/// projections count by tensor dtype; quantized projections count by their
/// shape-inferred bits/group, with the fused shared-expert gate/up packed
/// into arrays and the routed switch projections excluded as Python's
/// `QuantizedSwitchLinear` is not a `QuantizedLinear`.
#[must_use]
pub fn formats(pack: &Path) -> BTreeMap<String, usize> {
    let Ok(header) = SafetensorsHeader::read(&pack.join("mtp.safetensors")) else {
        return BTreeMap::new();
    };
    let config = std::fs::read_to_string(pack.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let text = config
        .as_ref()
        .and_then(|config| config.get("text_config").or(Some(config)));
    let int = |name: &str| -> i32 {
        text.and_then(|text| text.get(name))
            .and_then(serde_json::Value::as_i64)
            .and_then(|value| i32::try_from(value).ok())
            .unwrap_or(0)
    };
    let hidden = int("hidden_size");
    let attention = int("num_attention_heads") * int("head_dim");
    let shared_intermediate = int("shared_expert_intermediate_size");
    let fused_gate_up = switch_on(std::env::var("MTPLX_FUSED_GATE_UP").ok().as_deref(), true);
    let contract = std::fs::read_to_string(pack.join("mtplx_runtime.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok());
    let quant_mode = contract
        .as_ref()
        .and_then(|runtime| runtime.get("mtp_contract"))
        .and_then(|contract| contract.get("mtp_quant_mode"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("affine")
        .to_owned();
    let mut formats = BTreeMap::new();
    for (path, entry) in &header.tensors {
        let Some(rest) = path.strip_prefix("mtp.") else {
            continue;
        };
        let Some(base) = rest.strip_suffix(".weight") else {
            continue;
        };
        if entry.dtype != "U32" {
            if entry.shape.len() == 2 && is_dense_linear(base) {
                *formats
                    .entry(dtype_format(&entry.dtype))
                    .or_insert(0usize) += 1;
            }
            continue;
        }
        // Routed experts are `QuantizedSwitchLinear`s: not counted by
        // Python's `isinstance(module, nn.QuantizedLinear)`.
        if base.contains(".switch_mlp.") {
            continue;
        }
        if fused_gate_up
            && (base.ends_with(".mlp.shared_expert.gate_proj")
                || base.ends_with(".mlp.shared_expert.up_proj"))
        {
            continue;
        }
        let input = if base.ends_with(".self_attn.o_proj") {
            attention
        } else if base.ends_with(".mlp.shared_expert.down_proj") {
            shared_intermediate
        } else {
            hidden
        };
        if input <= 0 || entry.shape.len() != 2 {
            continue;
        }
        let Some(scales) = header
            .tensors
            .get(&format!("{}.scales", path.strip_suffix(".weight").unwrap_or(path)))
        else {
            continue;
        };
        if scales.shape.len() != 2 || scales.shape[1] == 0 {
            continue;
        }
        let packed = i32::try_from(entry.shape[1]).unwrap_or(0);
        let groups = i32::try_from(scales.shape[1]).unwrap_or(0);
        if packed <= 0
            || groups <= 0
            || packed * 32 % input != 0
            || input % groups != 0
        {
            continue;
        }
        let bits = packed * 32 / input;
        let group = input / groups;
        *formats
            .entry(format!("{bits}-bit {quant_mode}, group {group}"))
            .or_insert(0usize) += 1;
    }
    formats
}

/// Dense linear modules Python's MTP head counts as `nn.Linear`.
fn is_dense_linear(base: &str) -> bool {
    base == "fc_embedding"
        || base == "fc_hidden"
        || base.ends_with(".input_mix_weight_down")
        || base.ends_with(".input_mix_weight_up")
        || base.ends_with(".block_inject_weight")
}

/// Map a safetensors dtype name to Python's `str(module.weight.dtype)`.
fn dtype_format(dtype: &str) -> String {
    match dtype {
        "BF16" => "bfloat16".to_owned(),
        "F16" => "float16".to_owned(),
        "F32" => "float32".to_owned(),
        other => other.to_ascii_lowercase(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{
        DraftHeadLayout, DraftHeadMode, DraftHeadSpec, FRSPEC_N, FRSPEC_VOCABULARY, FrspecSpec,
        bytes_ratio, draft_only_layout, formats,
    };

    #[test]
    fn the_default_draft_head_is_pythons_production_layout() {
        let spec = DraftHeadSpec::default();
        assert_eq!((spec.bits, spec.group_size), (4, 64));
        assert_eq!(spec.mode, DraftHeadMode::Affine);
        assert_eq!(spec.mode.as_str(), "affine");
        assert_eq!(
            DraftHeadSpec::from_values(None, None, None).expect("defaults"),
            spec
        );
        assert_eq!(
            DraftHeadSpec::from_values(Some("8"), Some("64"), Some("affine")).expect("8-bit"),
            DraftHeadSpec {
                bits: 8,
                ..spec
            }
        );
        for (bits, group, mode) in [
            (Some("6"), None, None),
            (Some("zero"), None, None),
            (None, Some("32"), None),
            (None, None, Some("symmetric")),
        ] {
            assert!(
                DraftHeadSpec::from_values(bits, group, mode).is_err(),
                "{bits:?} {group:?} {mode:?}"
            );
        }
    }

    #[test]
    fn the_live_receipt_shapes_are_derived_from_the_pack_head() {
        let original = DraftHeadLayout {
            bits: 8,
            group_size: 64,
            mode: "affine".into(),
            weight_shape: vec![248_320, 512],
            scales_shape: vec![248_320, 32],
        };
        let draft = draft_only_layout(&original, DraftHeadSpec::default()).expect("4-bit draft");
        assert_eq!(draft.bits, 4);
        assert_eq!(draft.group_size, 64);
        assert_eq!(draft.mode, "affine");
        assert_eq!(draft.weight_shape, vec![248_320, 256]);
        assert_eq!(draft.scales_shape, vec![248_320, 32]);
        let eight = draft_only_layout(
            &original,
            DraftHeadSpec {
                bits: 8,
                ..DraftHeadSpec::default()
            },
        )
        .expect("8-bit draft");
        assert_eq!(eight.weight_shape, vec![248_320, 512]);
        assert_eq!(bytes_ratio(FRSPEC_N, 248_320), 0.2639);
    }

    #[test]
    fn frspec_env_values_are_validated_not_ignored() {
        let draft = DraftHeadSpec::default();
        let on = |vocab: Option<&str>, n: Option<&str>, pack: Option<&str>, legacy: Option<&str>| {
            FrspecSpec::from_values(draft, Some("1"), vocab, n, pack, legacy)
        };
        let spec = on(None, None, Some("4"), None).expect("production FRSPEC");
        assert!(spec.enabled);
        assert_eq!(spec.vocabulary, FRSPEC_VOCABULARY);
        assert_eq!(spec.n, FRSPEC_N);
        assert_eq!(spec.table_bits(draft), 4);
        assert_eq!(
            on(Some("builtin:qwen38-code-64k"), Some("65536"), None, None)
                .expect("explicit production values")
                .table_bits(draft),
            4,
            "unset pack bits keep the draft head's bits"
        );
        for (vocab, n, pack, legacy) in [
            (Some("custom"), None, None, None),
            (None, Some("32768"), None, None),
            (None, None, Some("3"), None),
            (None, None, Some("8"), None),
            (None, None, None, Some("1")),
        ] {
            assert!(
                on(vocab, n, pack, legacy).is_err(),
                "{vocab:?} {n:?} {pack:?} {legacy:?}"
            );
        }
        let off = FrspecSpec::from_values(draft, Some("0"), None, None, None, None).expect("off");
        assert!(!off.enabled);
    }

    /// The production pack's MTP head counts match `/health`'s
    /// `draft_head_formats` on the live service: 10 dense linears and 8
    /// quantized 8-bit affine group-64 projections (the fused gate/up packs
    /// and the routed switch projections are not `QuantizedLinear`s).
    #[test]
    #[ignore = "reads the Optimized-Speed pack's mtp.safetensors"]
    fn the_speed_packs_mtp_formats_are_pythons() {
        let pack = crate::config::tests::speed_pack().expect("the pack");
        let observed = formats(&pack);
        assert_eq!(
            observed.get("bfloat16").copied(),
            Some(10),
            "{observed:?}"
        );
        assert_eq!(
            observed.get("8-bit affine, group 64").copied(),
            Some(8),
            "{observed:?}"
        );
    }

    /// A syntactically valid minimal MTP header: the fixture checks the
    /// counting rules without reading a multi-gigabyte pack.
    #[test]
    fn formats_count_fused_and_dense_mtp_modules() {
        let dir = temp_dir("draft-head-formats");
        std::fs::create_dir_all(&dir).expect("temp dir");
        let mut tensors = serde_json::Map::new();
        let mut add = |name: &str, dtype: &str, shape: &[u64]| {
            tensors.insert(
                name.to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}),
            );
        };
        // 2 fc + 2 mixer + 3 attn hyper + 3 mlp hyper = 10 dense linears.
        for name in [
            "fc_embedding.weight",
            "fc_hidden.weight",
            "hyper_connection_mixer.input_mix_weight_down.weight",
            "hyper_connection_mixer.input_mix_weight_up.weight",
        ] {
            add(&format!("mtp.{name}"), "BF16", &[2048, 2048]);
        }
        for prefix in ["attn_hyper_connection", "mlp_hyper_connection"] {
            for name in [
                "input_mix_weight_down.weight",
                "input_mix_weight_up.weight",
                "block_inject_weight.weight",
            ] {
                add(
                    &format!("mtp.layers.0.{prefix}.{name}"),
                    "BF16",
                    &[2048, 2048],
                );
            }
        }
        // 8 counted quantized projections: q/k/v/o, gate, shared_expert
        // down, shared_expert_gate, index_qk_proj.
        for (name, input, output) in [
            ("self_attn.q_proj", 2048, 8192),
            ("self_attn.k_proj", 2048, 512),
            ("self_attn.v_proj", 2048, 512),
            ("self_attn.o_proj", 4096, 2048),
            ("mlp.gate", 2048, 256),
            ("mlp.shared_expert.down_proj", 512, 2048),
            ("mlp.shared_expert_gate", 2048, 1),
            ("self_attn.indexer.index_qk_proj", 2048, 640),
        ] {
            let base = format!("mtp.layers.0.{name}");
            add(&format!("{base}.weight"), "U32", &[output, input / 4]);
            add(&format!("{base}.scales"), "BF16", &[output, input / 64]);
            add(&format!("{base}.biases"), "BF16", &[output, input / 64]);
        }
        // Fused shared gate/up packs are arrays, not counted modules.
        for name in ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"] {
            let base = format!("mtp.layers.0.{name}");
            add(&format!("{base}.weight"), "U32", &[512, 512]);
            add(&format!("{base}.scales"), "BF16", &[512, 32]);
            add(&format!("{base}.biases"), "BF16", &[512, 32]);
        }
        // Routed switch projections are `QuantizedSwitchLinear`s.
        for name in ["gate_proj", "up_proj", "down_proj"] {
            let base = format!("mtp.layers.0.mlp.switch_mlp.{name}");
            add(&format!("{base}.weight"), "U32", &[256, 512, 64]);
            add(&format!("{base}.scales"), "BF16", &[256, 512, 64]);
            add(&format!("{base}.biases"), "BF16", &[256, 512, 64]);
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(tensors)).expect("header");
        let mut file = Vec::with_capacity(8 + header.len());
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(&header);
        std::fs::write(dir.join("mtp.safetensors"), file).expect("mtp file");
        std::fs::write(
            dir.join("config.json"),
            serde_json::json!({
                "text_config": {
                    "hidden_size": 2048,
                    "num_attention_heads": 16,
                    "head_dim": 256,
                    "shared_expert_intermediate_size": 512,
                }
            })
            .to_string(),
        )
        .expect("config");
        let observed = formats(&dir);
        assert_eq!(observed.get("bfloat16").copied(), Some(10), "{observed:?}");
        assert_eq!(
            observed.get("8-bit affine, group 64").copied(),
            Some(8),
            "{observed:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn temp_dir(name: &str) -> PathBuf {
        let unique = format!("{name}-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
        std::env::temp_dir().join(unique)
    }
}
