//! The content-keyed view of an image prompt (`vision/splice.py`): surrogate
//! ids, image spans and the image-safe restore length.
//!
//! Every image pad shares one token id, so the session bank keys an image
//! prompt by a view in which each pad row is a surrogate: a function of the
//! image's content digest, the row and, for rows rotated at M-RoPE positions,
//! the position scheme and the image's grid. A prefix then matches past an
//! image only when the text, the pixels, the scheme and the grid agree. The
//! surrogates carry bit 62, which no model id has. The arithmetic is
//! Python's on unbounded integers under the 62-bit mask, which wrapping
//! 64-bit arithmetic reproduces.

use sha2::{Digest, Sha256};

use crate::Grid;

/// `_BANK_KEY_FLAG`: the bit every image row of a keyed view carries.
pub const KEY_FLAG: i64 = 1 << 62;
const KEY_MIX: u64 = 0x9E37_79B9_7F4A_7C15;
const KEY_MASK: u64 = (1 << 62) - 1;
/// `_QWEN4_MROPE_KEY_SALT`: the salt of image rows rotated at the Qwen4
/// M-RoPE table's positions (scheme [`crate::mrope::BANK_KEY_SCHEME`]).
pub const QWEN4_MROPE_SALT: u64 = 0x17AB_B1A5_A830_3B77;
const GRID_MIX_T: u64 = 0x0100_0000_01B3;
const GRID_MIX_H: u64 = 0xC2B2_AE3D_27D4_EB4F;
const GRID_MIX_W: u64 = 0x1656_67B1_9E37_79F9;

/// `_image_content_digest(raw)`: the first 8 bytes of the SHA-256 of an
/// image's file bytes, big-endian.
#[must_use]
pub fn image_digest(raw: &[u8]) -> u64 {
    let hash = Sha256::digest(raw);
    let mut head = [0; 8];
    head.copy_from_slice(&hash[..8]);
    u64::from_be_bytes(head)
}

/// One image of a prompt, as its key needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyedImage {
    /// [`image_digest`] of its file bytes.
    pub digest: u64,
    /// Its pad rows in the expanded prompt.
    pub pads: usize,
    /// Its patch grid (before the merge).
    pub grid: Grid,
}

/// `_position_scheme_salts`: the salt of one image's rows, `0` for rows
/// rotated at their index (`mrope` false), else the M-RoPE scheme's salt
/// mixed with the image's grid.
#[must_use]
pub fn image_salt(grid: Grid, mrope: bool) -> u64 {
    if !mrope {
        return 0;
    }
    let mixed = u64::from(grid.t).wrapping_mul(GRID_MIX_T)
        ^ u64::from(grid.h).wrapping_mul(GRID_MIX_H)
        ^ u64::from(grid.w).wrapping_mul(GRID_MIX_W);
    (QWEN4_MROPE_SALT ^ mixed) & KEY_MASK
}

/// `_image_row_keys(digest, salt, count)`: the surrogate of each of an
/// image's `count` rows.
#[must_use]
pub fn image_row_keys(digest: u64, salt: u64, count: usize) -> Vec<i64> {
    (0..count as u64)
        .map(|row| {
            let low = (digest ^ row.wrapping_mul(KEY_MIX) ^ salt) & KEY_MASK;
            // Below 2^62, so the cast keeps the value.
            KEY_FLAG | i64::try_from(low).unwrap_or_default()
        })
        .collect()
}

/// `vision_bank_key_ids(prompt, splice)`: `prompt` with each image's pads
/// replaced by its row surrogates, in order; `None` when no image is given
/// or the pads do not number the images' rows (the request then bypasses
/// the bank).
#[must_use]
pub fn bank_key_ids(
    prompt: &[i64],
    image_pad_id: i64,
    images: &[KeyedImage],
    mrope: bool,
) -> Option<Vec<i64>> {
    if images.is_empty() {
        return None;
    }
    let pads: usize = images.iter().map(|image| image.pads).sum();
    if prompt.iter().filter(|&&id| id == image_pad_id).count() != pads {
        return None;
    }
    let mut keyed = prompt.to_vec();
    let mut position = 0;
    for image in images.iter().filter(|image| image.pads > 0) {
        let keys = image_row_keys(image.digest, image_salt(image.grid, mrope), image.pads);
        for key in keys {
            position += keyed[position..]
                .iter()
                .position(|&id| id == image_pad_id)?;
            keyed[position] = key;
            position += 1;
        }
    }
    Some(keyed)
}

/// `is_image_key(token)`: whether a keyed token stands for an image row.
#[must_use]
pub const fn is_image_key(token: i64) -> bool {
    token & KEY_FLAG != 0
}

/// `vision_image_spans`: the `[start, end)` positions of each image's pad
/// run in `ids` (raw pads or keyed rows), one per image with rows; `None`
/// when the image rows do not number `pad_counts`.
#[must_use]
pub fn image_spans(
    ids: &[i64],
    image_pad_id: i64,
    pad_counts: &[usize],
) -> Option<Vec<(usize, usize)>> {
    if pad_counts.is_empty() {
        return None;
    }
    let rows: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|&(_, &id)| id == image_pad_id || is_image_key(id))
        .map(|(position, _)| position)
        .collect();
    if rows.len() != pad_counts.iter().sum::<usize>() {
        return None;
    }
    let mut spans = Vec::new();
    let mut cursor = 0;
    for &count in pad_counts.iter().filter(|&&count| count > 0) {
        spans.push((rows[cursor], rows[cursor + count - 1] + 1));
        cursor += count;
    }
    Some(spans)
}

/// `clamp_matched_outside_image_spans`: a prefix match ending inside an
/// image span snapped back to the span's start.
#[must_use]
pub fn clamp_outside_spans(matched: usize, spans: &[(usize, usize)]) -> usize {
    spans
        .iter()
        .find(|&&(start, end)| start < matched && matched < end)
        .map_or(matched, |&(start, _)| start)
}

/// `image_key_runs`: the `[start, end)` of each run of image rows of a keyed
/// view, in order. Two touching images read as one run.
#[must_use]
pub fn image_key_runs(keyed: &[i64]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut open: Option<usize> = None;
    for (position, &token) in keyed.iter().enumerate() {
        match (is_image_key(token), open) {
            (true, None) => open = Some(position),
            (false, Some(start)) => {
                runs.push((start, position));
                open = None;
            }
            _ => {}
        }
    }
    if let Some(start) = open {
        runs.push((start, keyed.len()));
    }
    runs
}

/// `unkeyed_ids`: the model ids behind a keyed view, each image row back to
/// the pad.
#[must_use]
pub fn unkeyed_ids(keyed: &[i64], image_pad_id: i64) -> Vec<i64> {
    keyed
        .iter()
        .map(|&token| {
            if is_image_key(token) {
                image_pad_id
            } else {
                token
            }
        })
        .collect()
}

/// `inside_image`: whether a cut at `position` would split an image, an
/// image row on both sides.
#[must_use]
pub fn inside_image(keyed: &[i64], position: usize) -> bool {
    0 < position
        && position < keyed.len()
        && is_image_key(keyed[position - 1])
        && is_image_key(keyed[position])
}

/// `image_safe_restore_len`: the longest restore within `matched` tokens
/// that keeps every image whole. A cut inside an image, or (for a restore
/// that re-forwards its last token, an entry without recurrent state) a cut
/// right after an image row, steps back to the image's first row.
#[must_use]
pub fn image_safe_restore_len(keyed: &[i64], matched: usize, reforwards_last_token: bool) -> usize {
    let mut m = matched.min(keyed.len());
    if inside_image(keyed, m) || (reforwards_last_token && m > 0 && is_image_key(keyed[m - 1])) {
        while m > 0 && is_image_key(keyed[m - 1]) {
            m -= 1;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: i64 = 248_056;

    #[test]
    fn row_keys_match_pythons_unbounded_arithmetic() {
        // Python: _BANK_KEY_FLAG | ((d ^ (row * MIX) ^ s) & MASK) on big ints.
        let digest = 0xFEDC_BA98_7654_3210;
        let salt = image_salt(Grid::new(1, 32, 48), true);
        let keys = image_row_keys(digest, salt, 3);
        let want = |row: u128| {
            let mixed = u128::from(digest) ^ (row * u128::from(KEY_MIX)) ^ u128::from(salt);
            KEY_FLAG | i64::try_from(mixed & u128::from(KEY_MASK)).unwrap()
        };
        assert_eq!(keys, vec![want(0), want(1), want(2)]);
        assert!(keys.iter().all(|&key| is_image_key(key) && key > 0));
        assert_eq!(image_salt(Grid::new(1, 32, 48), false), 0);
    }

    /// Values Python's `_position_scheme_salts` and `vision_bank_key_ids`
    /// gave for two images (grids 1x32x48 and 1x4x2) under the M-RoPE
    /// scheme.
    #[test]
    fn keyed_view_equals_pythons() {
        assert_eq!(
            image_salt(Grid::new(1, 32, 48), true),
            0x31CD_064C_F8CB_8D94
        );
        assert_eq!(image_salt(Grid::new(1, 4, 2), true), 0x31CD_C732_0B0D_640A);
        let images = [
            KeyedImage {
                digest: 0xFEDC_BA98_7654_3210,
                pads: 2,
                grid: Grid::new(1, 32, 48),
            },
            KeyedImage {
                digest: 7,
                pads: 1,
                grid: Grid::new(1, 4, 2),
            },
        ];
        assert_eq!(
            bank_key_ids(&[1, PAD, PAD, 2, PAD, 3], PAD, &images, true),
            Some(vec![
                1,
                5_697_542_624_712_310_660,
                5_847_578_242_186_593_169,
                2,
                8_200_429_514_259_260_429,
                3
            ])
        );
    }

    #[test]
    fn keyed_view_replaces_pads_in_image_order() {
        let images = [
            KeyedImage {
                digest: 7,
                pads: 2,
                grid: Grid::new(1, 4, 2),
            },
            KeyedImage {
                digest: 9,
                pads: 1,
                grid: Grid::new(1, 2, 2),
            },
        ];
        let prompt = [1, PAD, PAD, 2, PAD, 3];
        let keyed = bank_key_ids(&prompt, PAD, &images, true).expect("a keyed view");
        let first = image_row_keys(7, image_salt(images[0].grid, true), 2);
        let second = image_row_keys(9, image_salt(images[1].grid, true), 1);
        assert_eq!(keyed, vec![1, first[0], first[1], 2, second[0], 3]);
        assert_eq!(unkeyed_ids(&keyed, PAD), prompt.to_vec());
        assert_eq!(image_key_runs(&keyed), vec![(1, 3), (4, 5)]);
        assert_eq!(
            image_spans(&keyed, PAD, &[2, 1]),
            Some(vec![(1, 3), (4, 5)])
        );
        assert_eq!(
            image_spans(&prompt, PAD, &[2, 1]),
            Some(vec![(1, 3), (4, 5)])
        );
        // Pads that do not number the rows bypass the bank.
        assert!(bank_key_ids(&prompt[..3], PAD, &images, true).is_none());
        assert!(bank_key_ids(&prompt, PAD, &[], true).is_none());
    }

    #[test]
    fn restores_keep_images_whole() {
        let keyed = [1, KEY_FLAG | 5, KEY_FLAG | 6, KEY_FLAG | 7, 2, 3];
        assert!(inside_image(&keyed, 2));
        assert!(!inside_image(&keyed, 1));
        assert!(!inside_image(&keyed, 4));
        assert_eq!(image_safe_restore_len(&keyed, 2, false), 1);
        assert_eq!(image_safe_restore_len(&keyed, 4, false), 4);
        assert_eq!(image_safe_restore_len(&keyed, 4, true), 1);
        assert_eq!(image_safe_restore_len(&keyed, 5, true), 5);
        assert_eq!(image_safe_restore_len(&keyed, 99, false), 6);
        assert_eq!(clamp_outside_spans(3, &[(1, 4)]), 1);
        assert_eq!(clamp_outside_spans(4, &[(1, 4)]), 4);
        assert_eq!(clamp_outside_spans(1, &[(1, 4)]), 1);
    }
}
