//! The `--dry-run` build plan: `resolve_forge_recipe`, the dry-run payload
//! `_cmd_build` prints, and `_format_dry_run_plan`'s text form.

use serde_json::{Map, Value, json};

use crate::recipes::{
    body_dtype, named_recipes, py_int, py_str, py_str_or, py_truthy, python_repr, resolve_body_mode,
};
use crate::{ForgeError, Result};

/// The source formats `forge.py` names (its `SOURCE_*` constants).
pub const SOURCE_BF16_NATIVE: &str = "bf16_native";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_MLX_AFFINE: &str = "mlx_affine";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_MLX_AFFINE_WITH_MTP: &str = "mlx_affine_with_mtp";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_AUTOAWQ: &str = "autoawq";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_COMPRESSED_TENSORS_AWQ: &str = "compressed_tensors_awq";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_COMPRESSED_TENSORS_NVFP4: &str = "compressed_tensors_nvfp4";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_GEMMA4_ASSISTANT_PAIR: &str = "gemma4_assistant_pair";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_HF_SAFETENSORS: &str = "hf_safetensors";
/// See [`SOURCE_BF16_NATIVE`].
pub const SOURCE_UNKNOWN: &str = "unknown";

/// The body modes `--body-mode` and a recipe accept.
const VALID_BODY_MODES: [&str; 3] = ["auto", "hadamard", "affine"];

/// `--body-mode` lower-cased and trimmed, `None` when absent or empty.
fn cli_mode(cli_body_mode: Option<&str>) -> Result<Option<String>> {
    let raw = cli_body_mode
        .map(str::trim)
        .filter(|mode| !mode.is_empty())
        .map(str::to_lowercase);
    if raw
        .as_deref()
        .is_some_and(|mode| !VALID_BODY_MODES.contains(&mode))
    {
        return Err(ForgeError::usage(format!(
            "--body-mode must be auto, hadamard, or affine, got {}",
            python_repr(cli_body_mode.unwrap_or_default())
        )));
    }
    Ok(raw)
}

/// The mode the recipe and the flag ask for: `None` when either leaves it to
/// the defaults. An unknown recipe mode is kept so the lane's own validation
/// reports it (like `mxfp4`).
fn requested_mode(resolved: &Value, raw_cli_mode: Option<&str>) -> Option<String> {
    let raw_recipe_mode = py_str(resolved.get("body_mode")).trim().to_lowercase();
    if !raw_recipe_mode.is_empty() && !VALID_BODY_MODES.contains(&raw_recipe_mode.as_str()) {
        Some(raw_recipe_mode)
    } else if raw_cli_mode == Some("auto") {
        None
    } else if raw_cli_mode.is_some() {
        raw_cli_mode.map(str::to_string)
    } else if raw_recipe_mode.is_empty() || raw_recipe_mode == "auto" {
        None
    } else {
        Some(raw_recipe_mode)
    }
}

/// The probe's source format and recommended backend, worded as `str()` reads
/// them.
fn probe_backend(probe: &Value) -> (String, String) {
    (
        py_str_or(probe.get("source_format"), SOURCE_UNKNOWN),
        py_str(probe.get("recommended_backend")),
    )
}

/// Whether the source is a mirrored MLX pack, pre-quantized, or a fresh
/// `qwen4_exp` BF16/FP16 source.
fn source_lanes(
    source_format: &str,
    recommended_backend: &str,
    probe: &Value,
) -> (bool, bool, bool) {
    let mirrored_mlx = matches!(
        source_format,
        SOURCE_MLX_AFFINE | SOURCE_MLX_AFFINE_WITH_MTP
    ) || py_truthy(probe.get("already_mtplx"));
    let is_prequantized = mirrored_mlx
        || matches!(
            source_format,
            SOURCE_AUTOAWQ | SOURCE_COMPRESSED_TENSORS_AWQ | SOURCE_COMPRESSED_TENSORS_NVFP4
        );
    let is_qwen4_exp_fresh = !is_prequantized
        && matches!(source_format, SOURCE_BF16_NATIVE | SOURCE_HF_SAFETENSORS)
        && recommended_backend == "qwen4_exp";
    (mirrored_mlx, is_prequantized, is_qwen4_exp_fresh)
}

/// Whether a named preset was passed, and whether its own `body_mode` is the
/// requested one (then the mode reads as a default, not an explicit choice).
fn preset_choice(resolved: &Value, requested: Option<&str>) -> (bool, bool) {
    let preset_name = resolved.get("name").and_then(Value::as_str);
    let from_named_preset =
        preset_name.is_some_and(|name| named_recipes().into_iter().any(|(known, _)| known == name));
    let preset_matches = from_named_preset
        && preset_name.is_some_and(|name| {
            named_recipes()
                .into_iter()
                .find(|(known, _)| *known == name)
                .is_some_and(|(_, entry)| {
                    py_str_or(entry.get("body_mode"), "") == requested.unwrap_or("")
                })
        });
    (from_named_preset, preset_matches)
}

/// A named preset on a non-`qwen4_exp` source is refused.
fn check_preset_backend(
    from_named_preset: bool,
    preset_name: Option<&str>,
    recommended_backend: &str,
    source_format: &str,
) -> Result<()> {
    if from_named_preset && recommended_backend != "qwen4_exp" {
        let generic = if recommended_backend.is_empty() {
            "generic"
        } else {
            recommended_backend
        };
        return Err(ForgeError::usage(format!(
            "Recipe '{}' applies to Qwen 4 / Flash-Next (qwen4_exp) sources only; \
             detected backend '{generic}' ({source_format}). \
             Omit --recipe or pass explicit --body-bits / --body-mode flags.",
            preset_name.unwrap_or_default()
        )));
    }
    Ok(())
}

/// The build lane the source lands on.
fn lane_for(
    source_format: &str,
    recommended_backend: &str,
    mirrored_mlx: bool,
    is_qwen4_exp_fresh: bool,
) -> &'static str {
    if mirrored_mlx {
        "mirror_mlx"
    } else if recommended_backend == "inkling2_loop" {
        "inkling2_loop"
    } else if is_qwen4_exp_fresh {
        "qwen4_exp"
    } else if matches!(
        source_format,
        SOURCE_AUTOAWQ | SOURCE_COMPRESSED_TENSORS_AWQ
    ) {
        "compressed_tensors_awq"
    } else if source_format == SOURCE_COMPRESSED_TENSORS_NVFP4 {
        "compressed_tensors_nvfp4"
    } else {
        "mlx_lm"
    }
}

/// The resolved body mode, its routed quantization mode and the plan's note,
/// one helper per lane branch of `resolve_forge_recipe`.
fn route_body_mode(
    resolved: &Value,
    requested: Option<String>,
    body_bits: i64,
    body_group_size: i64,
    is_qwen4_exp_fresh: bool,
    is_prequantized: bool,
    source_format: &str,
) -> Result<(String, String, String)> {
    if is_qwen4_exp_fresh {
        let mut probe_recipe = resolved.clone();
        probe_recipe["body_mode"] = json!(requested.clone().unwrap_or_else(|| "auto".to_string()));
        let body_mode = resolve_body_mode(&probe_recipe, Some(body_bits), Some(body_group_size))?;
        if body_mode == "hadamard" {
            return Ok((
                body_mode,
                "lut4_lm".to_string(),
                "Hadamard rotation (lut4_lm H32_in) is active with native Metal NAX and SIMD \
                 kernels."
                    .to_string(),
            ));
        }
        let note = if body_bits >= 8 {
            "Standard affine quantization is the default for 8-bit recipes."
        } else {
            "Standard affine quantization selected."
        };
        return Ok((body_mode, "affine".to_string(), note.to_string()));
    }
    if is_prequantized {
        if requested.as_deref() == Some("hadamard") {
            return Err(ForgeError::usage(format!(
                "Hadamard rotation (--body-mode hadamard) requires an unquantized BF16/FP16 \
                 source; pre-quantized source ({source_format}) uses affine."
            )));
        }
        let body_mode = requested
            .filter(|mode| !mode.is_empty())
            .unwrap_or_else(|| "affine".to_string());
        let note = format!(
            "Standard affine quantization is the default for pre-quantized sources ({source_format})."
        );
        return Ok((body_mode.clone(), body_mode, note));
    }
    generic_body_mode(requested, body_bits)
}

/// The generic (non-fresh, non-pre-quantized) lane's mode and note.
fn generic_body_mode(
    requested: Option<String>,
    body_bits: i64,
) -> Result<(String, String, String)> {
    if requested.is_none() {
        let note = if body_bits >= 8 {
            "Standard affine quantization is the default for 8-bit recipes."
        } else {
            "Standard affine quantization is used for mlx_lm families (Hadamard rotation for \
             mlx_lm models arrives in 3.0.1)."
        };
        return Ok(("affine".to_string(), "affine".to_string(), note.to_string()));
    }
    if requested.as_deref() == Some("hadamard") {
        return Err(ForgeError::usage(
            "Hadamard rotation (--body-mode hadamard) is supported for fresh 4-bit \
             Qwen 4 / Flash-Next (qwen4_exp) sources only; generic mlx_lm sources use \
             standard affine quantization (--body-mode affine) so the built pack loads \
             cleanly (rotated mlx_lm loader support arrives in 3.0.1).",
        ));
    }
    let body_mode = requested.unwrap_or_default();
    Ok((
        body_mode.clone(),
        body_mode,
        "Standard affine quantization selected.".to_string(),
    ))
}

/// `resolve_forge_recipe`: the effective recipe and the build-plan metadata,
/// with `plan_meta`'s keys in Python's order.
///
/// # Errors
///
/// Usage errors (code 2) when the recipe or the flags cannot be resolved.
pub fn resolve_forge_recipe(
    recipe: &Value,
    probe: &Value,
    cli_body_mode: Option<&str>,
    cli_dtype: Option<&str>,
) -> Result<(Value, Value)> {
    let mut resolved = recipe.clone();
    if cli_dtype.is_some_and(|dtype| !dtype.is_empty()) {
        resolved["body_dtype"] = json!(cli_dtype.unwrap_or_default());
    }
    let resolved_dtype = body_dtype(&resolved)?;

    let raw_cli_mode = cli_mode(cli_body_mode)?;
    let requested = requested_mode(&resolved, raw_cli_mode.as_deref());

    let body_bits = match resolved.get("body_bits") {
        None | Some(Value::Null) => 4,
        Some(value) => py_int(value, "body_bits")?,
    };
    resolved["body_bits"] = json!(body_bits);

    let (source_format, recommended_backend) = probe_backend(probe);
    let (mirrored_mlx, is_prequantized, is_qwen4_exp_fresh) =
        source_lanes(&source_format, &recommended_backend, probe);

    let body_group_size = if resolved
        .get("body_group_size")
        .is_some_and(|value| !value.is_null())
    {
        py_int(&resolved["body_group_size"], "body_group_size")?
    } else if is_qwen4_exp_fresh {
        if body_bits < 8 { 32 } else { 64 }
    } else {
        64
    };
    resolved["body_group_size"] = json!(body_group_size);

    let (from_named_preset, preset_matches) = preset_choice(&resolved, requested.as_deref());
    check_preset_backend(
        from_named_preset,
        resolved.get("name").and_then(Value::as_str),
        &recommended_backend,
        &source_format,
    )?;

    let body_mode_source = if matches!(raw_cli_mode.as_deref(), Some("hadamard" | "affine")) {
        "explicit"
    } else if requested.is_none() || preset_matches {
        "default"
    } else {
        "explicit"
    };

    let lane = lane_for(
        &source_format,
        &recommended_backend,
        mirrored_mlx,
        is_qwen4_exp_fresh,
    );
    let (body_mode, routed_quant_mode, note) = route_body_mode(
        &resolved,
        requested,
        body_bits,
        body_group_size,
        is_qwen4_exp_fresh,
        is_prequantized,
        &source_format,
    )?;

    let mut lane = lane.to_string();
    if lane == "mlx_lm" && py_truthy(resolved.get("module_overrides")) {
        lane = "mlx_lm_mixed".to_string();
    }

    resolved["body_mode"] = json!(body_mode);
    // `json!` keeps insertion order: Python's key order.
    let meta = json!({
        "source_format": source_format,
        "recommended_backend": if recommended_backend.is_empty() {
            Value::Null
        } else {
            json!(recommended_backend)
        },
        "lane": lane,
        "body_mode": body_mode,
        "body_mode_source": body_mode_source,
        "routed_quant_mode": routed_quant_mode,
        "native_metal_path": true,
        "body_bits": body_bits,
        "body_group_size": body_group_size,
        "body_dtype": resolved_dtype,
        "note": note,
    });
    Ok((resolved, meta))
}

/// The dry-run payload `_cmd_build` prints with `--dry-run`: the plan's keys
/// in Python's order (`plan_meta` spread between `branded_name` and `recipe`).
#[must_use]
pub fn dry_run_payload(
    source: &str,
    probe: &Value,
    verification: &str,
    branded_name: &str,
    plan_meta: &Value,
    recipe: &Value,
) -> Value {
    let mut plan = Map::new();
    plan.insert("dry_run".to_string(), json!(true));
    plan.insert("source".to_string(), json!(source));
    let hf_repo = probe
        .get("hf_repo")
        .and_then(Value::as_str)
        .filter(|repo| !repo.is_empty())
        .unwrap_or(source);
    plan.insert("hf_repo".to_string(), json!(hf_repo));
    plan.insert(
        "architecture_id".to_string(),
        probe.get("architecture_id").cloned().unwrap_or(Value::Null),
    );
    plan.insert("verification".to_string(), json!(verification));
    plan.insert(
        "branded_name".to_string(),
        if branded_name.is_empty() {
            Value::Null
        } else {
            json!(branded_name)
        },
    );
    if let Some(meta) = plan_meta.as_object() {
        for (key, value) in meta {
            plan.insert(key.clone(), value.clone());
        }
    }
    plan.insert("recipe".to_string(), recipe.clone());
    Value::Object(plan)
}

/// `_format_dry_run_plan`: the plan's text form, without a trailing newline
/// (Python's `print` adds one, the CLI will too).
#[must_use]
pub fn format_dry_run_plan(plan: &Value) -> String {
    let backend = py_str_or(plan.get("recommended_backend"), "mlx_lm");
    let text = |key: &str| py_str(plan.get(key));
    let mut lines = vec![
        "Forge build plan (dry run):".to_string(),
        format!(
            "  Source:       {} ({}, backend={})",
            text("hf_repo"),
            text("source_format"),
            backend
        ),
        format!("  Lane:         {}", text("lane")),
        format!(
            "  Body mode:    {} ({}, routed={})",
            text("body_mode"),
            text("body_mode_source"),
            text("routed_quant_mode")
        ),
        format!(
            "  Quantization: {}-bit, group size {}, dtype {}",
            text("body_bits"),
            text("body_group_size"),
            text("body_dtype")
        ),
    ];
    if py_truthy(plan.get("branded_name")) {
        lines.push(format!("  Branded name: {}", text("branded_name")));
    }
    if py_truthy(plan.get("note")) {
        lines.push(format!("  Note:         {}", text("note")));
    }
    lines.join("\n")
}
