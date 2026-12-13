//! The official model catalog: `OFFICIAL_CATALOG` (`mtplx/model_catalog.py`),
//! the public model-id aliases (`_KNOWN_PUBLIC_MODEL_ALIASES`,
//! `mtplx/artifacts.py`) and the default model per Mac
//! (`select_default_model`, `mtplx/default_models.py`), as
//! `rust/tools/catalog/export_catalog.py` wrote them into `catalog.json`.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::Deserialize;

const CATALOG_JSON: &str = include_str!("../catalog.json");

/// One catalog entry: `CatalogModel`, field for field.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CatalogModel {
    /// The catalog id (`qwen4-35b-a3b-optimized-quality`).
    pub id: String,
    /// The name the app shows.
    pub display_name: String,
    /// One line about the pack.
    pub detail: String,
    /// The Hugging Face repository (`Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality`).
    pub hf_model_id: String,
    /// Download size in bytes.
    pub size_bytes: u64,
    /// Measured peak unified memory, GiB.
    pub peak_memory_gib: f64,
    /// Apple silicon tiers the app recommends it for (`modern`, `legacy`).
    #[serde(default)]
    pub recommended_tiers: Vec<String>,
    /// Other names that select it.
    #[serde(default)]
    pub aliases: Vec<String>,
    /// The pack has no drafter: autoregressive only.
    #[serde(default)]
    pub ar_only: bool,
    /// The pack must carry a vision tower.
    #[serde(default)]
    pub vision_required: bool,
    /// Vision tensors a complete pack holds.
    #[serde(default)]
    pub expected_vision_tensors: Option<u64>,
    /// Their dtypes.
    #[serde(default)]
    pub expected_vision_dtypes: Vec<String>,
    /// Memory of the SSD-resident n-gram table, GiB.
    #[serde(default)]
    pub ssd_resident_memory_gib: Option<f64>,
    /// GPU-pinned memory, GiB.
    #[serde(default)]
    pub gpu_pinned_memory_gib: Option<f64>,
}

/// One row of the default-model table: what `select_default_model` picks on
/// a Mac of `generation` with `memory_gib` of unified memory.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct DefaultModel {
    /// `m1` to `m5`.
    pub generation: String,
    /// Unified memory, GiB.
    pub memory_gib: u32,
    /// The repository picked.
    pub hf_model_id: String,
}

/// The exported document.
#[derive(Debug, Deserialize)]
pub struct Catalog {
    /// `OFFICIAL_CATALOG`, in Python's order.
    pub models: Vec<CatalogModel>,
    /// Lower-cased public ids and names to repositories.
    pub public_aliases: BTreeMap<String, String>,
    /// The default-model table.
    pub default_models: Vec<DefaultModel>,
}

/// The catalog compiled into this crate.
///
/// # Panics
///
/// Never at run time: `catalog.json` is checked by this crate's tests.
#[must_use]
pub fn catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        serde_json::from_str(CATALOG_JSON).unwrap_or_else(|error| {
            panic!("catalog.json does not parse: {error}");
        })
    })
}

#[cfg(test)]
mod tests {
    use super::catalog;

    #[test]
    fn the_exported_catalog_parses() {
        let catalog = catalog();
        assert!(catalog.models.len() >= 30);
        assert!(
            catalog
                .models
                .iter()
                .any(|m| m.hf_model_id == "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality")
        );
        assert!(
            catalog
                .public_aliases
                .keys()
                .all(|k| *k == k.to_lowercase())
        );
        assert!(
            catalog
                .default_models
                .iter()
                .any(|row| row.generation == "m5")
        );
    }
}
