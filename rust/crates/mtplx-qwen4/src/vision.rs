//! An image request's place in the trunk: the tower rows its pad tokens take
//! and the three-axis positions its rows rotate at.
//!
//! Python carries the same as a `VisionSplice` and the `vision_rope` scope:
//! `vision/splice.py` replaces each pad token's embedding row with the next
//! tower row (`spliced_chunk_embeddings`, `spliced_embeddings_for_window`),
//! and `qwen4_exp.py` rotates a row inside the prompt's M-RoPE table at its
//! `(t, h, w)` table position and a row past the table at `index + delta` on
//! every axis (`_vision_chunk_cos_sin`, `_vision_position_cos_sin`,
//! `QSACache._positions3_for_span`). With equal axes the M-RoPE angle of a
//! frequency is the plain `RoPE` angle of that position, bit for bit, so a row
//! past the table is plain `RoPE` at `index + delta`.

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, TryIndexMutOp};

use crate::{Error, Result};

/// The tower rows and M-RoPE positions of one image request's prompt.
#[derive(Debug, Clone)]
pub struct VisionPrompt {
    /// The tower's merged rows `[pads, hidden]`, in prompt order.
    rows: Array,
    /// The prompt positions of the image pad tokens, ascending: the pad at
    /// `pad_positions[i]` takes `rows[i]`.
    pad_positions: Vec<i32>,
    /// The prompt's `(t, h, w)` positions, one per prompt row
    /// (`build_mrope_positions`' table).
    table: Vec<[i32; 3]>,
    /// The table's delta: a row past the table rotates at `index + delta`.
    delta: i32,
}

impl VisionPrompt {
    /// The image state of a prompt of `table.len()` rows.
    ///
    /// # Errors
    ///
    /// Fails when `rows` is not `[pad_positions.len(), hidden]`, or the pad
    /// positions are not ascending positions inside the table.
    pub fn new(
        rows: Array,
        pad_positions: Vec<i32>,
        table: Vec<[i32; 3]>,
        delta: i32,
    ) -> Result<Self> {
        let shape = rows.shape();
        if shape.len() != 2 || usize::try_from(shape[0]).ok() != Some(pad_positions.len()) {
            return Err(Error::Config(format!(
                "{} image pads for tower rows of shape {shape:?}",
                pad_positions.len()
            )));
        }
        let len = i32::try_from(table.len())
            .map_err(|_| Error::Config(format!("an M-RoPE table of {} rows", table.len())))?;
        let ascending = pad_positions.windows(2).all(|pair| pair[0] < pair[1]);
        let inside = pad_positions.iter().all(|&p| (0..len).contains(&p));
        if !ascending || !inside {
            return Err(Error::Config(
                "image pad positions must ascend inside the M-RoPE table".into(),
            ));
        }
        Ok(Self {
            rows,
            pad_positions,
            table,
            delta,
        })
    }

    /// Rows of the prompt's M-RoPE table.
    #[must_use]
    pub fn table_len(&self) -> i32 {
        i32::try_from(self.table.len()).unwrap_or(i32::MAX)
    }

    /// The table's delta.
    #[must_use]
    pub const fn delta(&self) -> i32 {
        self.delta
    }

    /// The tower rows.
    #[must_use]
    pub const fn rows(&self) -> &Array {
        &self.rows
    }

    /// The prompt positions of the image pads.
    #[must_use]
    pub fn pad_positions(&self) -> &[i32] {
        &self.pad_positions
    }

    /// The `(t, h, w)` position of the row at sequence index `index`: its
    /// table row inside the table, `index + delta` on every axis past it.
    #[must_use]
    pub fn position3(&self, index: i32) -> [i32; 3] {
        usize::try_from(index)
            .ok()
            .and_then(|i| self.table.get(i))
            .copied()
            .unwrap_or([index + self.delta; 3])
    }

    /// The embedding rows `embedded` (`[rows, hidden]`, the rows of sequence
    /// indices `start ..`) with each image pad row replaced by its tower
    /// row in the embedding's dtype, as `_splice_rows_into_embedded` writes
    /// them; `None` when no pad falls in the rows.
    ///
    /// # Errors
    ///
    /// Fails when MLX fails.
    pub fn splice(&self, embedded: &Array, start: i32) -> Result<Option<Array>> {
        let rows = embedded.shape()[0];
        let first = self.pad_positions.partition_point(|&p| p < start);
        let end = self.pad_positions.partition_point(|&p| p < start + rows);
        if first == end {
            return Ok(None);
        }
        let at: Vec<i32> = self.pad_positions[first..end]
            .iter()
            .map(|p| p - start)
            .collect();
        let rank =
            |i: usize| i32::try_from(i).map_err(|_| Error::Config(format!("image pad rank {i}")));
        let tower = self
            .rows
            .index(rank(first)?..rank(end)?)
            .as_dtype(embedded.dtype())?;
        let count = rank(at.len())?;
        let mut out = embedded.clone();
        out.try_index_mut(Array::from_slice(&at, &[count]), &tower)?;
        Ok(Some(out))
    }
}

/// `_build_mrope_axes(section, interleaved, rotary_pairs)`: the axis (0 t,
/// 1 h, 2 w) each frequency pair rotates by. Interleaved takes the axes in
/// turn while each has pairs left; otherwise each axis takes a run. Pairs
/// past the section's sum take axis 0.
#[must_use]
pub fn mrope_axes(section: &[i32], interleaved: bool, rotary_pairs: i32) -> Vec<usize> {
    let mut remaining: Vec<i32> = section.to_vec();
    let mut axes = Vec::new();
    if interleaved {
        let mut turn = 0;
        while remaining.iter().sum::<i32>() > 0 {
            if remaining[turn] > 0 {
                axes.push(turn);
                remaining[turn] -= 1;
            }
            turn = (turn + 1) % remaining.len();
        }
    } else {
        for (axis, &count) in remaining.iter().enumerate() {
            for _ in 0..count {
                axes.push(axis);
            }
        }
    }
    let pairs = usize::try_from(rotary_pairs).unwrap_or(0);
    if pairs > axes.len() {
        axes.resize(pairs, 0);
    }
    axes
}

#[cfg(test)]
mod tests {
    use super::*;
    use mtplx_mlx::mlx_rs::Dtype;
    use mtplx_mlx::mlx_rs::ops::arange;

    #[test]
    fn interleaved_axes_take_turns() {
        let axes = mrope_axes(&[11, 11, 10], true, 32);
        assert_eq!(axes.len(), 32);
        assert_eq!(&axes[..6], &[0, 1, 2, 0, 1, 2]);
        // w runs out first: its last pair is 29, then t and h alternate.
        assert_eq!(axes[29], 2);
        assert_eq!(&axes[30..], &[0, 1]);
        assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 10);
        let blocks = mrope_axes(&[2, 1, 1], false, 6);
        assert_eq!(blocks, vec![0, 0, 1, 2, 0, 0]);
    }

    #[test]
    fn rows_past_the_table_shift_by_the_delta() -> Result<()> {
        let rows = Array::zeros::<f32>(&[2, 4])?;
        let vision = VisionPrompt::new(
            rows,
            vec![1, 2],
            vec![[0; 3], [1, 1, 1], [1, 1, 2], [3; 3]],
            -1,
        )?;
        assert_eq!(vision.position3(2), [1, 1, 2]);
        assert_eq!(vision.position3(3), [3, 3, 3]);
        assert_eq!(vision.position3(4), [3, 3, 3]);
        assert_eq!(vision.position3(9), [8, 8, 8]);
        Ok(())
    }

    #[test]
    fn splice_replaces_the_pad_rows_by_rank() -> Result<()> {
        let tower = arange::<_, f32>(100, 106, 1)?.reshape(&[3, 2])?;
        let vision = VisionPrompt::new(tower, vec![2, 3, 6], vec![[0; 3]; 8], 0)?;
        let embedded = arange::<_, f32>(0, 8, 1)?
            .reshape(&[4, 2])?
            .as_dtype(Dtype::Bfloat16)?;
        // Rows 3..7: the pads at 3 and 6 are rows 0 and 3 of the chunk.
        let spliced = vision.splice(&embedded, 3)?.expect("two pads in the rows");
        assert_eq!(spliced.dtype(), Dtype::Bfloat16);
        let got = spliced.as_dtype(Dtype::Float32)?;
        got.eval()?;
        assert_eq!(
            got.as_slice::<f32>(),
            &[102.0, 103.0, 2.0, 3.0, 4.0, 5.0, 104.0, 105.0]
        );
        assert!(vision.splice(&embedded, 7)?.is_none());
        Ok(())
    }

    #[test]
    fn new_refuses_rows_that_do_not_match_the_pads() {
        let rows = Array::zeros::<f32>(&[2, 4]).unwrap();
        assert!(VisionPrompt::new(rows.clone(), vec![1], vec![[0; 3]; 4], 0).is_err());
        assert!(VisionPrompt::new(rows.clone(), vec![2, 1], vec![[0; 3]; 4], 0).is_err());
        assert!(VisionPrompt::new(rows, vec![1, 4], vec![[0; 3]; 4], 0).is_err());
    }
}
