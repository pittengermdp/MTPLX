//! An image request's state, built on the engine thread
//! (`_materialize_vision_splice` of `server/openai.py`).
//!
//! A request carries its images preprocessed ([`VisionInput`]). Here each
//! image's merged tower rows come from the row cache by content digest, or
//! from the tower, loaded on the first image the engine sees. The pads'
//! positions and the prompt's M-RoPE table and delta are computed from the
//! prompt the lane runs, so the rows and positions cannot drift from the ids.

use std::collections::BTreeSet;
use std::rc::Rc;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::concatenate;
use mtplx_qwen4::VisionPrompt;
use mtplx_vision::keys::{KeyedImage, bank_key_ids};
use mtplx_vision::mrope::build_mrope_positions;
use mtplx_vision::{RowCache, Tower, VisionInput, VisionSpec};

use crate::{Engine, Error, Result};

/// The pack's vision contract, once read.
enum Spec {
    Unread,
    Read(Option<VisionSpec>),
}

/// The engine's image state: the pack's vision contract (read once), the
/// tower once an image needs it, and the tower-row cache.
pub(crate) struct Vision {
    spec: Spec,
    tower: Option<Tower>,
    rows: RowCache,
}

impl Default for Vision {
    fn default() -> Self {
        Self {
            spec: Spec::Unread,
            tower: None,
            rows: RowCache::new(mtplx_vision::cache::MAX_ROWS),
        }
    }
}

/// An image lane's state: what its forwards read, and its prompt as the
/// session bank sees it.
pub(crate) struct VisionLane {
    /// The rows, their pads and the positions the lane's forwards read.
    pub(crate) prompt: Rc<VisionPrompt>,
    /// The prompt in the bank's keyed view (`vision_bank_key_ids`): each
    /// image's pads replaced by surrogates of its content, grid and position
    /// scheme, so a later prompt matches an image only by what it shows.
    pub(crate) keyed: Vec<i64>,
}

/// An error of the vision crate, as the request's.
fn image_error(error: &mtplx_vision::Error) -> Error {
    Error::Request(format!("image: {error}"))
}

/// Whether the pack at `pack` rotates image rows at three-axis positions
/// (its `mrope_section`, read as the model reads it), for a caller that
/// keys image prompts without the model.
///
/// # Errors
///
/// Fails when the pack's `config.json` cannot be read.
pub fn pack_rotates_image_rows(pack: &std::path::Path) -> Result<bool> {
    Ok(mtplx_qwen4::config::Config::read(pack)?
        .text
        .rotates_image_rows())
}

/// `prompt`'s M-RoPE table and delta when the pack rotates image rows at
/// three-axis positions (`axes`) and the pads fit the images' grids; `None`
/// otherwise (Python's `mrope_rope_state`: the rows then rotate as text).
fn mrope_table(
    prompt: &[i64],
    spec: &VisionSpec,
    grids: &[mtplx_vision::Grid],
    axes: bool,
) -> Option<(Vec<[i32; 3]>, i32)> {
    axes.then(|| {
        build_mrope_positions(
            prompt,
            spec.image_token_id,
            Some(spec.video_token_id),
            grids,
            spec.spatial_merge_size,
            0,
        )
    })
    .flatten()
}

/// `prompt` with each image's pads replaced by its content-keyed rows,
/// salted on whether a table positions them (`mrope`).
fn keyed_view(
    prompt: &[i64],
    spec: &VisionSpec,
    input: &VisionInput,
    mrope: bool,
) -> Result<Vec<i64>> {
    let images = input
        .images
        .iter()
        .map(|image| {
            let pads = usize::try_from(spec.pad_count(image.grid))
                .map_err(|_| Error::Request(format!("an image grid of {:?}", image.grid)))?;
            Ok(KeyedImage {
                digest: image.digest,
                pads,
                grid: image.grid,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    bank_key_ids(prompt, spec.image_token_id, &images, mrope)
        .ok_or_else(|| Error::Request("image pads that do not number the images' rows".into()))
}

/// `vision_bank_key_ids(prompt, splice)` before the engine runs: `prompt`
/// (its image pads expanded) in the session bank's keyed view, as the lane
/// that serves it will key it, for a pack that rotates image rows at
/// three-axis positions when `axes` ([`pack_rotates_image_rows`]). The server
/// picks and records sessions by this view, as Python's does.
///
/// # Errors
///
/// Fails for an image grid past the positions a prompt counts, or pads that
/// do not number the images' rows.
pub fn bank_view(
    prompt: &[i64],
    spec: &VisionSpec,
    input: &VisionInput,
    axes: bool,
) -> Result<Vec<i64>> {
    let grids: Vec<mtplx_vision::Grid> = input.images.iter().map(|image| image.grid).collect();
    let mrope = mrope_table(prompt, spec, &grids, axes).is_some();
    keyed_view(prompt, spec, input, mrope)
}

impl Engine {
    /// The pack's vision contract; `None` for a text-only pack.
    ///
    /// # Errors
    ///
    /// Fails when the pack's config or shard index cannot be read.
    pub fn vision_spec(&self) -> Result<Option<VisionSpec>> {
        let mut vision = self.vision.borrow_mut();
        if let Spec::Read(spec) = &vision.spec {
            return Ok(spec.clone());
        }
        let spec = VisionSpec::for_pack(&self.pack).map_err(|e| image_error(&e))?;
        vision.spec = Spec::Read(spec.clone());
        Ok(spec)
    }

    /// Bytes the image path holds: the tower's weights once loaded, and the
    /// cached tower rows. Zero until the first image.
    #[must_use]
    pub fn vision_resident_bytes(&self) -> u64 {
        let vision = self.vision.borrow();
        vision.tower.as_ref().map_or(0, Tower::resident_bytes) + vision.rows.resident_bytes()
    }

    /// The image state of a lane running `prompt` (its image pads already
    /// expanded, one per tower row) for `input`'s images, and the prompt's
    /// keyed view for the bank.
    ///
    /// Every image's rows come from the row cache or the tower, one image a
    /// call as Python runs it; this prompt's images are never evicted while
    /// it is built. The prompt's positions are `build_mrope_positions`' when
    /// the model rotates image rows by M-RoPE and the pads fit the grids,
    /// else the row index on every axis (Python's sequential fallback); the
    /// keyed view salts each image's surrogates by that choice and its grid.
    ///
    /// # Errors
    ///
    /// Fails for a pack without a tower, pads that do not number the
    /// images' rows, patches that do not fill an image's grid, or when the
    /// tower fails to load or run.
    pub(crate) fn vision_prompt(&self, prompt: &[i64], input: &VisionInput) -> Result<VisionLane> {
        let spec = self
            .vision_spec()?
            .ok_or_else(|| Error::Request("this pack has no vision tower".into()))?;
        let pad_positions: Vec<i32> = prompt
            .iter()
            .enumerate()
            .filter(|&(_, &id)| id == spec.image_token_id)
            .map(|(position, _)| i32::try_from(position))
            .collect::<std::result::Result<_, _>>()
            .map_err(|_| Error::Request("a prompt past the positions a cache counts".into()))?;
        let wanted: u64 = input
            .images
            .iter()
            .map(|image| spec.pad_count(image.grid))
            .sum();
        if input.images.is_empty() || pad_positions.len() as u64 != wanted {
            return Err(Error::Request(format!(
                "{} image pads in the prompt for {} images of {wanted} rows",
                pad_positions.len(),
                input.images.len()
            )));
        }
        let pinned: BTreeSet<u64> = input.images.iter().map(|image| image.digest).collect();
        let mut blocks = Vec::with_capacity(input.images.len());
        for image in &input.images {
            blocks.push(self.image_rows(image, &pinned)?);
        }
        let rows = if blocks.len() == 1 {
            blocks.remove(0)
        } else {
            concatenate(&blocks, 0)?
        };
        let grids: Vec<mtplx_vision::Grid> = input.images.iter().map(|image| image.grid).collect();
        let built = mrope_table(prompt, &spec, &grids, self.model.rope_has_mrope());
        let keyed = keyed_view(prompt, &spec, input, built.is_some())?;
        let (table, delta) = if let Some(built) = built {
            built
        } else {
            let rows = i32::try_from(prompt.len())
                .map_err(|_| Error::Request("a prompt past the positions a cache counts".into()))?;
            ((0..rows).map(|row| [row; 3]).collect(), 0)
        };
        Ok(VisionLane {
            prompt: Rc::new(VisionPrompt::new(rows, pad_positions, table, delta)?),
            keyed,
        })
    }

    /// One image's merged rows: the cache's, else the tower's (loaded now if
    /// this is the engine's first image), evaluated and cached.
    fn image_rows(
        &self,
        image: &mtplx_vision::ImageInput,
        pinned: &BTreeSet<u64>,
    ) -> Result<Array> {
        let mut vision = self.vision.borrow_mut();
        if let Some(rows) = vision.rows.get(image.digest) {
            return Ok(rows);
        }
        if vision.tower.is_none() {
            vision.tower = Some(Tower::load(&self.pack).map_err(|e| image_error(&e))?);
        }
        let tower = vision
            .tower
            .as_ref()
            .ok_or_else(|| Error::Request("the vision tower did not load".into()))?;
        let config = tower.config();
        let width =
            config.in_channels * config.temporal_patch_size * config.patch_size * config.patch_size;
        let patches = i32::try_from(image.grid.patches())
            .map_err(|_| Error::Request(format!("an image grid of {:?}", image.grid)))?;
        if i64::from(patches) * i64::from(width) != i64::try_from(image.patches.len()).unwrap_or(-1)
        {
            return Err(Error::Request(format!(
                "{} patch values for an image grid of {:?}",
                image.patches.len(),
                image.grid
            )));
        }
        let pixels = Array::from_slice(&image.patches, &[patches, width]);
        let rows = tower
            .forward(&pixels, &[image.grid])
            .map_err(|e| image_error(&e))?;
        rows.eval()?;
        vision.rows.insert(image.digest, rows.clone(), pinned);
        Ok(rows)
    }
}
