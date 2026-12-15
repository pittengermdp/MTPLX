//! `VisionSpec` (`vision/__init__.py`): what the text model needs to know of a
//! pack's vision tower: its token ids and how its rows are laid out.

use std::path::Path;

use serde_json::Value;

use crate::tower::pack_has_tower;
use crate::{Error, Result};

/// Qwen4's image pad, video pad, vision start and vision end ids, the
/// defaults when the pack's config does not name them.
const QWEN4_IDS: [i64; 4] = [248_056, 248_057, 248_053, 248_054];

/// A pack's vision contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionSpec {
    /// The image pad token.
    pub image_token_id: i64,
    /// The video pad token (no video is served).
    pub video_token_id: i64,
    /// `<|vision_start|>`.
    pub vision_start_token_id: i64,
    /// `<|vision_end|>`.
    pub vision_end_token_id: i64,
    /// The side of the patch square one merged row joins.
    pub spatial_merge_size: u32,
    /// The patch side in pixels.
    pub patch_size: u32,
    /// Frames one patch spans.
    pub temporal_patch_size: u32,
    /// Width of a merged row (the text model's hidden size).
    pub out_hidden_size: u32,
}

impl VisionSpec {
    /// The pack's vision contract; `None` when its `config.json` has no
    /// `vision_config` or its shards no tower tensors (a text-only pack).
    ///
    /// # Errors
    ///
    /// Fails when the config or the shard index cannot be read.
    pub fn for_pack(pack: &Path) -> Result<Option<Self>> {
        let path = pack.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        let config: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        let Some(vision) = config.get("vision_config").filter(|v| v.is_object()) else {
            return Ok(None);
        };
        if !pack_has_tower(pack)? {
            return Ok(None);
        }
        let id =
            |key: &str, default: i64| config.get(key).and_then(Value::as_i64).unwrap_or(default);
        let size = |key: &str, default: u32| {
            let value = match vision.get(key) {
                Some(Value::Array(items)) => items.first(),
                other => other,
            };
            value
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(default)
        };
        Ok(Some(Self {
            image_token_id: id("image_token_id", QWEN4_IDS[0]),
            video_token_id: id("video_token_id", QWEN4_IDS[1]),
            vision_start_token_id: id("vision_start_token_id", QWEN4_IDS[2]),
            vision_end_token_id: id("vision_end_token_id", QWEN4_IDS[3]),
            spatial_merge_size: size("spatial_merge_size", 2),
            patch_size: size("patch_size", 16),
            temporal_patch_size: size("temporal_patch_size", 2),
            out_hidden_size: size("out_hidden_size", 0),
        }))
    }

    /// `image_pad_token_count(grid)`: the pads one image of `grid` expands
    /// to, `t * (h / merge) * (w / merge)`.
    #[must_use]
    pub fn pad_count(&self, grid: crate::Grid) -> u64 {
        let merge = self.spatial_merge_size.max(1);
        u64::from(grid.t) * u64::from(grid.h / merge) * u64::from(grid.w / merge)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Quality pack, when this machine has it (its config and index
    /// only; no weights are read).
    #[test]
    fn the_quality_pack_has_a_tower() -> Result<()> {
        let Some(home) = std::env::var_os("HOME") else {
            return Ok(());
        };
        let pack =
            Path::new(&home).join(".mtplx/models/Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Quality");
        if !pack.join("config.json").is_file() {
            return Ok(());
        }
        let spec = VisionSpec::for_pack(&pack)?.expect("a vision tower");
        assert_eq!(spec.image_token_id, 248_056);
        assert_eq!(spec.vision_end_token_id, 248_054);
        assert_eq!((spec.spatial_merge_size, spec.out_hidden_size), (2, 2048));
        assert_eq!(spec.pad_count(crate::Grid::new(1, 32, 48)), 384);
        Ok(())
    }
}
