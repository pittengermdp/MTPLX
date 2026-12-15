//! `build_mrope_positions` (`vision/mrope.py`): the 3-axis position table of an
//! image prompt and its decode delta.
//!
//! Text rows advance all three axes together. An image's rows take `(t, h,
//! w)` grid positions from the position the text before it reached, and the
//! text after it resumes at that position plus the image's widest axis, so
//! the image spans `max(frames, rows, cols)` positions rather than one per
//! row. Decode continues at `index + delta` on every axis, `delta` being
//! where the table ended less the rows it holds.

use crate::Grid;

/// `BANK_KEY_SCHEME`: the tag the session bank's keyed view of an image
/// prompt is salted with. It names how the banked rows were positioned.
pub const BANK_KEY_SCHEME: &str = "qwen4_mrope_v2";

/// The `(t, h, w)` position of each prompt row and the table's delta; `None`
/// when the pads disagree with `grids` (Python's caller then rotates the
/// prompt as text). `start` is the position of the first row.
///
/// Each grid's image is `t * (h / merge) * (w / merge)` consecutive pads of
/// `image_token_id`, in prompt order. A prompt holding a pad of
/// `video_token_id` is refused: this port serves no video.
#[must_use]
pub fn build_mrope_positions(
    ids: &[i64],
    image_token_id: i64,
    video_token_id: Option<i64>,
    grids: &[Grid],
    spatial_merge_size: u32,
    start: i32,
) -> Option<(Vec<[i32; 3]>, i32)> {
    if video_token_id.is_some_and(|video| ids.contains(&video)) {
        return None;
    }
    let merge = spatial_merge_size.max(1);
    let n = ids.len();
    let mut table: Vec<[i32; 3]> = Vec::with_capacity(n);
    let mut from = 0;
    let mut next = start;
    for grid in grids {
        let pad = from
            + ids
                .get(from..)?
                .iter()
                .position(|&id| id == image_token_id)?;
        let (t, h, w) = (grid.t, grid.h / merge, grid.w / merge);
        let block = usize::try_from(u64::from(t) * u64::from(h) * u64::from(w)).ok()?;
        if block == 0
            || pad + block > n
            || ids[pad..pad + block].iter().any(|&id| id != image_token_id)
        {
            return None;
        }
        for _ in from..pad {
            table.push([next; 3]);
            next += 1;
        }
        let (t, h, w) = (
            i32::try_from(t).ok()?,
            i32::try_from(h).ok()?,
            i32::try_from(w).ok()?,
        );
        for frame in 0..t {
            for row in 0..h {
                for col in 0..w {
                    table.push([next + frame, next + row, next + col]);
                }
            }
        }
        next += t.max(h).max(w);
        from = pad + block;
    }
    if ids[from..].contains(&image_token_id) {
        // More pads than grids: refuse rather than mis-rotate.
        return None;
    }
    for _ in from..n {
        table.push([next; 3]);
        next += 1;
    }
    if table.is_empty() || table.len() != n {
        return None;
    }
    let delta = next - (start + i32::try_from(n).ok()?);
    Some((table, delta))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: i64 = 248_056;
    const VIDEO: i64 = 248_057;

    #[test]
    fn an_image_spans_its_widest_axis() {
        // Two text rows, a 1 x 4 x 6 grid merged to 2 x 3 pads, one text row.
        let ids = [1, 2, PAD, PAD, PAD, PAD, PAD, PAD, 3];
        let (table, delta) =
            build_mrope_positions(&ids, PAD, Some(VIDEO), &[Grid::new(1, 4, 6)], 2, 0)
                .expect("a table");
        assert_eq!(
            table,
            vec![
                [0, 0, 0],
                [1, 1, 1],
                [2, 2, 2],
                [2, 2, 3],
                [2, 2, 4],
                [2, 3, 2],
                [2, 3, 3],
                [2, 3, 4],
                [5, 5, 5],
            ]
        );
        // The image took 3 positions for 6 rows.
        assert_eq!(delta, -3);
        let (shifted, same) =
            build_mrope_positions(&ids, PAD, None, &[Grid::new(1, 4, 6)], 2, 10).expect("a table");
        assert_eq!(shifted[0], [10; 3]);
        assert_eq!(same, -3);
    }

    #[test]
    fn a_mismatched_layout_is_refused() {
        let grid = [Grid::new(1, 4, 4)];
        // Too few pads, too many, a video pad, no image at all.
        assert!(build_mrope_positions(&[1, PAD, PAD, PAD], PAD, None, &grid, 2, 0).is_none());
        assert!(
            build_mrope_positions(&[PAD, PAD, PAD, PAD, 1, PAD], PAD, None, &grid, 2, 0).is_none()
        );
        assert!(
            build_mrope_positions(&[PAD, PAD, PAD, PAD, VIDEO], PAD, Some(VIDEO), &grid, 2, 0)
                .is_none()
        );
        assert!(build_mrope_positions(&[1, 2], PAD, None, &grid, 2, 0).is_none());
        assert!(build_mrope_positions(&[], PAD, None, &[], 2, 0).is_none());
        // Text alone is a plain table with no delta.
        let (table, delta) = build_mrope_positions(&[1, 2], PAD, None, &[], 2, 0).expect("text");
        assert_eq!((table, delta), (vec![[0; 3], [1; 3]], 0));
    }
}
