//! The `forge` subcommands as functions: each returns what Python prints on
//! stdout and the exit code, or the error Python prints on stderr.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde_json::{Map, Value, json};

use crate::audit::{inventory, verify_pack_checksums};
pub use crate::build::{BuildArgs, Outcome, build};
use crate::build::{atomic_write_json, cancel_marker, expand_user, now_iso};
use crate::probe::{probe_exit_code, probe_source};
use crate::pyjson::atomic_json_text;
use crate::recipes::named_recipes;
use crate::{ForgeError, Result};

/// `forge probe SOURCE [--json]`.
#[must_use]
pub fn probe(source: &str, json: bool) -> Outcome {
    let payload = probe_source(source);
    let stdout = if json {
        atomic_json_text(&payload)
    } else {
        format!("{}\n", payload["message"].as_str().unwrap_or_default())
    };
    Outcome {
        stdout,
        code: probe_exit_code(&payload),
    }
}

/// `forge inspect PATH [--json]`: the pack's `mtplx_runtime.json`.
///
/// # Errors
///
/// Fails when the pack has no runtime file (inspecting a bare checkpoint is
/// not ported) or it cannot be read.
pub fn inspect(path: &str, _json: bool) -> Result<Outcome> {
    let runtime = expand_user(path).join("mtplx_runtime.json");
    if !runtime.exists() {
        return Err(ForgeError::new(format!(
            "{} has no mtplx_runtime.json; inspecting a checkpoint without one is not ported to mtplx-rs forge (rust_port_gap:inspect_model)",
            expand_user(path).display()
        )));
    }
    let payload: Value = serde_json::from_str(&fs::read_to_string(&runtime)?)?;
    // `--json` and the text form print the same indent-2, sorted JSON.
    Ok(Outcome {
        stdout: atomic_json_text(&payload),
        code: 0,
    })
}

/// `forge verify PATH [--json]`, file checks only: the checksums the pack's
/// `quality_pack` records, and the inventory of every shard (extents, index,
/// nothing unindexed). The loaded-model verification Python runs next is
/// not ported, so this never stamps a pack.
///
/// # Errors
///
/// Fails, as Python words it, on a checksum or inventory problem.
pub fn verify(path: &str, stamp: bool) -> Result<Outcome> {
    if stamp {
        return Err(ForgeError::usage(
            "--stamp needs loaded-model verification rows, which mtplx-rs forge does not run yet (rust_port_gap:loaded_model_verify)",
        ));
    }
    let model = expand_user(path);
    let runtime: Option<Value> = fs::read_to_string(model.join("mtplx_runtime.json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok());
    let files = runtime
        .as_ref()
        .and_then(|r| r.get("quality_pack"))
        .filter(|pack| !pack.is_null())
        .map(|pack| pack["files"].as_object().cloned().unwrap_or_default());
    let checksums = if let Some(expected) = &files {
        verify_pack_checksums(&model, expected)?;
        "verified"
    } else {
        "not recorded"
    };
    let found = inventory(&model)?;
    let mut shards = Map::new();
    for (name, info) in &found.files {
        shards.insert(
            name.clone(),
            json!({"bytes": info.bytes, "tensors": info.tensors}),
        );
    }
    let payload = json!({
        "path": model.to_string_lossy(),
        "checksums": checksums,
        "inventory": {"files": shards, "tensor_count": found.tensors.len()},
        "loaded_model_verify": "not run: rust_port_gap:loaded_model_verify",
    });
    Ok(Outcome {
        stdout: atomic_json_text(&payload),
        code: 0,
    })
}

/// `forge cancel RUN_ID`: write the marker a running build polls.
///
/// # Errors
///
/// Fails when the marker cannot be written.
pub fn cancel(run_id: &str, dir: Option<&Path>) -> Result<Outcome> {
    let marker = cancel_marker(run_id, dir);
    if let Some(parent) = marker.parent() {
        fs::create_dir_all(parent)?;
    }
    atomic_write_json(
        &marker,
        &json!({"run_id": run_id, "cancel_requested_at": now_iso()}),
    )?;
    Ok(Outcome {
        stdout: atomic_json_text(&json!({
            "run_id": run_id,
            "cancel_requested": true,
            "marker": marker.to_string_lossy(),
        })),
        code: 0,
    })
}

/// `forge recipes [--json]`: the named recipe presets `--recipe` accepts.
#[must_use]
pub fn recipes(json: bool) -> Outcome {
    let table: Map<String, Value> = named_recipes()
        .into_iter()
        .map(|(name, _)| {
            (
                name.to_string(),
                crate::recipes::named_recipe(name).unwrap_or(Value::Null),
            )
        })
        .collect();
    let stdout = if json {
        atomic_json_text(&Value::Object(table))
    } else {
        let mut text = String::new();
        for (name, recipe) in &table {
            let int = |key: &str| {
                recipe
                    .get(key)
                    .map_or_else(|| "-".to_string(), Value::to_string)
            };
            let _ = writeln!(
                text,
                "{name}: body {}-bit g{} {}, n-gram {}-bit g{}, MTP {}-bit{}",
                int("body_bits"),
                int("body_group_size"),
                recipe["body_mode"].as_str().unwrap_or("affine"),
                recipe["ngram"]["bits"],
                recipe["ngram"]["group_size"],
                int("qwen4_mtp_bits"),
                if crate::recipes::is_quality(recipe) {
                    " (builds in mtplx-rs)"
                } else {
                    ""
                },
            );
        }
        text
    };
    Outcome { stdout, code: 0 }
}
