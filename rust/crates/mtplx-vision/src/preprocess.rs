//! `smart_resize`, `_resolve_pixel_bounds` and `preprocess_images`
//! (`vision/processing.py`), with numpy's float32 arithmetic.
//!
//! An image is resized (Pillow's bicubic) to the nearest multiple of
//! `patch_size * merge_size` on each side within the pixel bounds, scaled and
//! normalized per channel in float32, repeated over the temporal patch, and
//! laid out one row per patch, the patches of each 2 x 2 merge block
//! adjacent.

use std::path::Path;

use num_traits::ToPrimitive;
use serde_json::Value;

use crate::resample::bicubic_resize;
use crate::{Error, Grid, Result, RgbImage};

/// `_resolve_pixel_bounds`' defaults: `56 * 56` and `14 * 14 * 4 * 1280`.
const DEFAULT_BOUNDS: (u64, u64) = (56 * 56, 14 * 14 * 4 * 1280);

/// A pack's `preprocessor_config.json`, as `preprocess_images` reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessConfig {
    /// Pixels on a patch side.
    pub patch_size: u32,
    /// Patches on a merge block's side.
    pub merge_size: u32,
    /// Frames one patch spans (a still image is repeated to fill them).
    pub temporal_patch_size: u32,
    /// The fewest pixels a resized image keeps.
    pub min_pixels: u64,
    /// The most pixels a resized image keeps.
    pub max_pixels: u64,
    /// Multiply the bytes by `rescale_factor`.
    pub do_rescale: bool,
    /// The rescale, as float32.
    pub rescale_factor: f32,
    /// Subtract `image_mean` and divide by `image_std`, per channel.
    pub do_normalize: bool,
    /// The per-channel mean, as float32.
    pub image_mean: [f32; 3],
    /// The per-channel deviation, as float32.
    pub image_std: [f32; 3],
}

/// A Python truthiness of a config value present in the file.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `int(value)` of a config number (a float truncates).
fn int(value: &Value, key: &str) -> Result<u64> {
    value
        .as_u64()
        .or_else(|| value.as_f64().and_then(|f| f.trunc().to_u64()))
        .ok_or_else(|| Error::Config(format!("preprocessor config: {key} is {value}")))
}

/// numpy's `np.array(values, dtype=np.float32)` of a three-channel mean or
/// deviation (one value broadcasts).
fn channels(value: &Value, key: &str) -> Result<[f32; 3]> {
    let values: Vec<f32> = match value {
        Value::Array(items) => items
            .iter()
            .map(|item| item.as_f64().and_then(|f| f.to_f32()))
            .collect::<Option<_>>(),
        other => other.as_f64().and_then(|f| f.to_f32()).map(|f| vec![f]),
    }
    .ok_or_else(|| Error::Config(format!("preprocessor config: {key} is {value}")))?;
    match values.as_slice() {
        [one] => Ok([*one; 3]),
        [r, g, b] => Ok([*r, *g, *b]),
        _ => Err(Error::Config(format!(
            "preprocessor config: {key} has {} values for 3 channels",
            values.len()
        ))),
    }
}

/// `_resolve_pixel_bounds(config)`: `size.shortest_edge` and
/// `size.longest_edge`, overridden by `min_pixels` and `max_pixels`.
///
/// # Errors
///
/// Fails when a bound is not a number.
pub fn pixel_bounds(config: &Value) -> Result<(u64, u64)> {
    let size = config.get("size").filter(|s| truthy(s));
    let pick = |key: &str, edge: &str, default: u64| -> Result<u64> {
        match config.get(key).filter(|v| !v.is_null()) {
            Some(value) => int(value, key),
            None => size
                .and_then(|size| size.get(edge))
                .map_or(Ok(default), |value| int(value, edge)),
        }
    };
    Ok((
        pick("min_pixels", "shortest_edge", DEFAULT_BOUNDS.0)?,
        pick("max_pixels", "longest_edge", DEFAULT_BOUNDS.1)?,
    ))
}

impl PreprocessConfig {
    /// The config `preprocess_images` reads from `config`, with its defaults
    /// for missing keys.
    ///
    /// # Errors
    ///
    /// Fails when a value has the wrong type.
    pub fn from_json(config: &Value) -> Result<Self> {
        let get = |key: &str| config.get(key);
        let size = |key: &str, default: u32| -> Result<u32> {
            get(key).map_or(Ok(default), |value| {
                u32::try_from(int(value, key)?)
                    .map_err(|_| Error::Config(format!("preprocessor config: {key} is {value}")))
            })
        };
        let (min_pixels, max_pixels) = pixel_bounds(config)?;
        let rescale_factor = get("rescale_factor").map_or(Ok(1.0 / 255.0), |value| {
            value.as_f64().ok_or_else(|| {
                Error::Config(format!("preprocessor config: rescale_factor is {value}"))
            })
        })?;
        Ok(Self {
            patch_size: size("patch_size", 16)?,
            merge_size: size("merge_size", 2)?,
            temporal_patch_size: size("temporal_patch_size", 2)?,
            min_pixels,
            max_pixels,
            do_rescale: get("do_rescale").is_none_or(truthy),
            // numpy multiplies a float32 array by a Python float in float32.
            rescale_factor: rescale_factor.to_f32().unwrap_or(f32::NAN),
            do_normalize: get("do_normalize").is_none_or(truthy),
            image_mean: get("image_mean").map_or(Ok([0.5; 3]), |v| channels(v, "image_mean"))?,
            image_std: get("image_std").map_or(Ok([0.5; 3]), |v| channels(v, "image_std"))?,
        })
    }

    /// The pack's `preprocessor_config.json`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read or is not the config.
    pub fn for_pack(pack: &Path) -> Result<Self> {
        let path = pack.join("preprocessor_config.json");
        let text = std::fs::read_to_string(&path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        let config: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
        Self::from_json(&config)
    }
}

/// `smart_resize(height, width, factor, min_pixels, max_pixels)`: the
/// `(height, width)` an image is resized to.
///
/// # Errors
///
/// Fails, as Python raises, for an aspect ratio over 200 or an empty side.
pub fn smart_resize(
    height: u64,
    width: u64,
    factor: u64,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u64, u64)> {
    let float = |n: u64| n.to_f64().unwrap_or(f64::NAN);
    let (h, w, f) = (float(height), float(width), float(factor));
    if height == 0 || width == 0 || factor == 0 {
        return Err(Error::Image(format!("an image of {width}x{height}")));
    }
    let ratio = h.max(w) / h.min(w);
    if ratio > 200.0 {
        return Err(Error::Image(format!(
            "absolute aspect ratio must be smaller than 200, got {ratio}"
        )));
    }
    let whole = |value: f64| value.to_u64().unwrap_or(0) * factor;
    // Python's `round` takes a half to the even neighbour.
    let mut h_bar = whole((h / f).round_ties_even());
    let mut w_bar = whole((w / f).round_ties_even());
    if h_bar * w_bar > max_pixels {
        let beta = (float(height * width) / float(max_pixels)).sqrt();
        h_bar = factor.max(whole((h / beta / f).floor()));
        w_bar = factor.max(whole((w / beta / f).floor()));
    } else if h_bar * w_bar < min_pixels {
        let beta = (float(min_pixels) / float(height * width)).sqrt();
        h_bar = whole((h * beta / f).ceil());
        w_bar = whole((w * beta / f).ceil());
    }
    Ok((h_bar, w_bar))
}

/// `image_pad_token_count(grid, merge_size)`: the pads, so the tower rows,
/// of an image of `grid`.
#[must_use]
pub fn image_pad_token_count(grid: Grid, merge_size: u32) -> u64 {
    u64::from(grid.t) * u64::from(grid.h) * u64::from(grid.w) / u64::from(merge_size.pow(2).max(1))
}

/// `preprocess_images([image], config)` of one image: its float32 patches,
/// `[t * h * w, 3 * temporal * patch * patch]` row-major, and its grid.
///
/// # Errors
///
/// Fails when `smart_resize` refuses the image or the config's sizes do not
/// tile it.
pub fn preprocess_image(image: &RgbImage, config: &PreprocessConfig) -> Result<(Vec<f32>, Grid)> {
    let ps = config.patch_size;
    let ms = config.merge_size;
    let tps = config.temporal_patch_size;
    let factor = u64::from(ps) * u64::from(ms);
    let (rh, rw) = smart_resize(
        u64::from(image.height),
        u64::from(image.width),
        factor,
        config.min_pixels,
        config.max_pixels,
    )?;
    let side = |n: u64| {
        u32::try_from(n).map_err(|_| Error::Image(format!("an image resized to {rw}x{rh}")))
    };
    let (rh, rw) = (side(rh)?, side(rw)?);
    let resized = if (rw, rh) == (image.width, image.height) {
        std::borrow::Cow::Borrowed(image)
    } else {
        std::borrow::Cow::Owned(bicubic_resize(image, rw, rh))
    };
    if ps == 0 || ms == 0 || rh % (ps * ms) != 0 || rw % (ps * ms) != 0 {
        return Err(Error::Config(format!(
            "a {rw}x{rh} image does not tile into {ps}-pixel patches merged {ms} x {ms}"
        )));
    }
    let grid = Grid::new(1, rh / ps, rw / ps);
    let (ps, ms, tps) = (ps as usize, ms as usize, tps as usize);
    let (gh, gw) = (grid.h as usize, grid.w as usize);
    let width = rw as usize;
    let cols = 3 * tps * ps * ps;
    // Each pixel's three channels, scaled and normalized as numpy does:
    // `img * rescale_factor`, then `(img - mean) / std`, all in float32.
    let value = |byte: u8, channel: usize| {
        let mut x = f32::from(byte);
        if config.do_rescale {
            x *= config.rescale_factor;
        }
        if config.do_normalize {
            x = (x - config.image_mean[channel]) / config.image_std[channel];
        }
        x
    };
    let mut patches = vec![0.0_f32; gh * gw * cols];
    let mut rows = patches.chunks_exact_mut(cols);
    for bh in 0..gh / ms {
        for bw in 0..gw / ms {
            for mh in 0..ms {
                for mw in 0..ms {
                    let Some(row) = rows.next() else {
                        continue;
                    };
                    let top = (bh * ms + mh) * ps;
                    let left = (bw * ms + mw) * ps;
                    let mut out = row.iter_mut();
                    for channel in 0..3 {
                        for _ in 0..tps {
                            for py in 0..ps {
                                let start = ((top + py) * width + left) * 3 + channel;
                                for px in 0..ps {
                                    if let Some(slot) = out.next() {
                                        *slot = value(resized.pixels[start + px * 3], channel);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((patches, grid))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_rounds_half_to_even_and_keeps_the_bounds() -> Result<()> {
        // 80 / 32 = 2.5 rounds to 2, 48 / 32 = 1.5 to 2.
        assert_eq!(smart_resize(80, 48, 32, 1, 1 << 30)?, (64, 64));
        assert_eq!(
            smart_resize(4000, 4000, 32, 65536, 16_777_216)?,
            (4000, 4000)
        );
        // Over the bounds: scaled down by the root of the excess, floored.
        assert_eq!(
            smart_resize(4000, 8000, 32, 65536, 16_777_216)?,
            (2880, 5792)
        );
        assert!(smart_resize(1, 201, 32, 65536, 16_777_216).is_err());
        Ok(())
    }

    #[test]
    fn bounds_take_the_explicit_keys_over_the_size() -> Result<()> {
        let config = serde_json::json!({
            "size": {"shortest_edge": 1024, "longest_edge": 16384},
            "min_pixels": 2048,
            "max_pixels": null,
        });
        assert_eq!(pixel_bounds(&config)?, (2048, 16384));
        assert_eq!(pixel_bounds(&serde_json::json!({}))?, DEFAULT_BOUNDS);
        Ok(())
    }

    #[test]
    fn patches_follow_the_merge_blocks() -> Result<()> {
        // A 64 x 32 image with 16-pixel patches merged 2 x 2: two blocks side
        // by side, so the second row is the top-right patch of block 0.
        let (width, height) = (64_u32, 32_u32);
        let pixels = (0..width * height)
            .flat_map(|i| {
                let x = u8::try_from(i % width).unwrap_or(0);
                [x, 0, 0]
            })
            .collect();
        let image = RgbImage {
            width,
            height,
            pixels,
        };
        let config = PreprocessConfig::from_json(&serde_json::json!({
            "size": {"shortest_edge": 1024, "longest_edge": 1 << 20},
            "do_normalize": false,
            "do_rescale": false,
        }))?;
        let (patches, grid) = preprocess_image(&image, &config)?;
        assert_eq!(grid, Grid::new(1, 2, 4));
        let cols = 3 * 2 * 16 * 16;
        assert_eq!(patches.len(), 8 * cols);
        // Row 1 (block 0, top-right patch) starts at column 16; row 4 (block
        // 1, top-left) at column 32.
        assert!((patches[cols] - 16.0).abs() < f32::EPSILON);
        assert!((patches[4 * cols] - 32.0).abs() < f32::EPSILON);
        Ok(())
    }
}
