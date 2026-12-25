//! The compact vocabulary the MTP head drafts from: 65,536 of the 248,320 rows of the pack's `lm_head`, requantized
//! to 4 bits (`mtplx/frspec_draft.py`).
//!
//! A draft step is one decoder layer and a product with the vocabulary head, and in the Optimized-Speed pack that
//! product reads 541 MB: more than the layer does. Production Python drafts from the rows of the most frequent
//! tokens only, at half their bits, which is 71 MB a draft.
//!
//! A draft is a proposal, so this changes no emitted token: a greedy verify keeps a draft only where it is the
//! trunk's own argmax over the whole vocabulary, and a sampled round accepts against the distribution the draft
//! was drawn from, whatever that is. A token outside the table is never drafted. Python's coverage figures for the
//! table are 99.5% to 99.7% of tokens.

use mtplx_mlx::QuantizedLinear;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, take_axis};
use mtplx_mlx::mlx_rs::ops::{
    DequantizeOptions, QuantizationMode, QuantizeOptions, concatenate, dequantize, quantize,
};
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};

use crate::{Error, Result};

/// On unless it says off, as Python's server sets it for this pack.
const SWITCH: &str = "MTPLX_FRSPEC_DRAFT";

/// Python's table: little-endian `i32` token ids in ascending order, behind a 128-byte `.npy` header.
const TABLE: &[u8] = include_bytes!("../../../../mtplx/data/qwen38_code_ranked_64k.npy");
const TABLE_HEADER: usize = 128;

/// Rows of the vocabulary the table was ranked for.
const VOCABULARY: i32 = 248_320;
/// Rows requantized at a time. A quantization group never crosses a row, so the split changes no value; it bounds
/// the dense copy at 32 MB.
const CHUNK: i32 = 8_192;
const BITS: i32 = 4;
const GROUP: i32 = 64;

/// The rows of the vocabulary head a draft is scored on.
pub(crate) struct DraftVocab {
    rows: QuantizedLinear,
    /// The token of each row, ascending, so the first of equal logits is the lowest token, as over the whole head.
    tokens: Array,
}

fn table() -> Vec<u32> {
    TABLE
        .get(TABLE_HEADER..)
        .unwrap_or_default()
        .chunks_exact(4)
        .map(|id| {
            id.iter()
                .rev()
                .fold(0, |id, &byte| (id << 8) | u32::from(byte))
        })
        .collect()
}

impl DraftVocab {
    /// The table's rows of `lm_head`, or `None` when the switch is off or the head is not one Python cuts: affine,
    /// 8 or 4 bits in groups of 64, over the vocabulary the table was ranked for.
    ///
    /// # Errors
    ///
    /// Fails when MLX does, or when the rows read back as zeros, which is how a failed allocation shows.
    pub(crate) fn cut(lm_head: &QuantizedLinear) -> Result<Option<Self>> {
        if !crate::recurrence::switch_on(std::env::var(SWITCH).ok().as_deref(), true)
            || !matches!(lm_head.bits, 4 | 8)
            || lm_head.group_size != GROUP
            || lm_head.weight.shape().first() != Some(&VOCABULARY)
        {
            return Ok(None);
        }
        Self::of(lm_head, &table()).map(Some)
    }

    fn of(lm_head: &QuantizedLinear, tokens: &[u32]) -> Result<Self> {
        let count = i32::try_from(tokens.len())
            .map_err(|_| Error::Config(format!("{} draft tokens", tokens.len())))?;
        let tokens = Array::from_slice(tokens, &[count]);
        let taken = |rows: &Array| take_axis(rows, &tokens, 0);
        let mut rows = QuantizedLinear {
            weight: taken(&lm_head.weight)?,
            scales: taken(&lm_head.scales)?,
            biases: taken(&lm_head.biases)?,
            group_size: lm_head.group_size,
            bits: lm_head.bits,
        };
        if rows.bits != BITS {
            rows = requantized(&rows, count)?;
        }
        eval([&rows.weight, &rows.scales, &rows.biases, &tokens])?;
        if !rows.scales.any(None)?.item_exact::<bool>() {
            return Err(Error::Config(
                "the compact draft vocabulary read back as zeros".into(),
            ));
        }
        Ok(Self { rows, tokens })
    }

    /// The logits of `x` over the table's rows, `[.., 65536]`.
    pub(crate) fn logits(&self, x: &Array) -> Result<Array> {
        Ok(self.rows.forward(x)?)
    }

    /// The token of every row, in the rows' order.
    pub(crate) fn table(&self) -> &Array {
        &self.tokens
    }

    /// The tokens of the rows `picks`.
    pub(crate) fn tokens(&self, picks: &Array) -> Result<Array> {
        Ok(take_axis(&self.tokens, picks, 0)?)
    }
}

/// `rows` at 4 bits, by `_requantize_in_row_chunks`.
fn requantized(rows: &QuantizedLinear, count: i32) -> Result<QuantizedLinear> {
    let dtype = if rows.scales.dtype() == Dtype::Float16 {
        Dtype::Float16
    } else {
        Dtype::Bfloat16
    };
    let failed = |e: &dyn std::fmt::Display| Error::Config(format!("the draft vocabulary: {e}"));
    let (mut weights, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
    let mut start = 0;
    while start < count {
        let part = start..count.min(start + CHUNK);
        let dense = dequantize(
            rows.weight.index(part.clone()),
            rows.scales.index(part.clone()),
            &rows.biases.index(part.clone()),
            DequantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(rows.group_size),
                bits: Some(rows.bits),
            },
        )
        .map_err(|e| failed(&e))?
        .as_dtype(dtype)?;
        let (weight, scale, bias) = quantize(
            &dense,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(GROUP),
                bits: Some(BITS),
            },
        )
        .map_err(|e| failed(&e))?;
        let bias = bias.ok_or_else(|| Error::Config("an affine quantize without biases".into()))?;
        eval([&weight, &scale, &bias])?;
        weights.push(weight);
        scales.push(scale);
        biases.push(bias);
        start = part.end;
    }
    Ok(QuantizedLinear {
        weight: concatenate(&weights, 0)?,
        scales: concatenate(&scales, 0)?,
        biases: concatenate(&biases, 0)?,
        group_size: GROUP,
        bits: BITS,
    })
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use mtplx_mlx::mlx_rs::ops::indexing::argmax_axis;
    use mtplx_mlx::mlx_rs::random;
    use sha2::{Digest, Sha256};

    use super::*;

    /// The table reads as Python's: 65,536 distinct tokens, ascending, inside the vocabulary.
    #[test]
    fn the_table_is_ascending_and_inside_the_vocabulary() {
        let table = table();
        assert_eq!(table.len(), 65_536);
        assert_eq!(
            (&table[..5], table[65_535]),
            (&[0, 1, 2, 3, 4][..], 248_319)
        );
        assert!(table.is_sorted_by(|a, b| a < b));
    }

    fn head(rows: i32) -> Result<QuantizedLinear> {
        let dense = random::normal::<f32>(&[rows, 128], None, None, &random::key(5)?)?;
        let (weight, scales, biases) = quantize(
            &dense.as_dtype(Dtype::Bfloat16)?,
            QuantizeOptions {
                mode: QuantizationMode::Affine,
                group_size: Some(64),
                bits: Some(8),
            },
        )
        .map_err(|e| Error::Config(e.to_string()))?;
        Ok(QuantizedLinear {
            weight,
            scales,
            biases: biases.expect("biases"),
            group_size: 64,
            bits: 8,
        })
    }

    /// Drafting from the table gives the token whose row scores best, by its id in the whole vocabulary, and the
    /// rows are the whole head's to within the four bits they keep.
    #[test]
    fn a_pick_is_the_token_of_its_row() -> Result<()> {
        let head = head(64)?;
        let vocab = DraftVocab::of(&head, &[3, 17, 40, 41, 63])?;
        assert_eq!(
            (vocab.rows.bits, vocab.rows.weight.shape()),
            (4, &[5, 16][..])
        );
        for token in [3, 17, 40, 41, 63] {
            // A row's best match among a few random rows is itself.
            let x = dequantize(
                head.weight.index(token..token + 1),
                head.scales.index(token..token + 1),
                &head.biases.index(token..token + 1),
                DequantizeOptions {
                    mode: QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(8),
                },
            )
            .map_err(|e| Error::Config(e.to_string()))?
            .reshape(&[1, 1, 128])?;
            let picks = argmax_axis(vocab.logits(&x)?, -1, None)?;
            let tokens = vocab.tokens(&picks)?;
            assert_eq!(tokens.shape(), [1, 1]);
            assert_eq!(
                tokens.item_exact::<u32>(),
                u32::try_from(token).expect("a token")
            );
        }
        Ok(())
    }

    /// A head of another vocabulary or packing keeps the whole head.
    #[test]
    fn other_heads_are_not_cut() -> Result<()> {
        assert!(DraftVocab::cut(&head(64)?)?.is_none());
        Ok(())
    }

    /// The rows cut from the Optimized-Speed pack are Python's, bit for bit: the digests are of
    /// `install_frspec_draft_head(..)` with `MTPLX_FRSPEC_PACK_BITS=4` on that pack.
    #[test]
    #[ignore = "reads the Optimized-Speed pack's lm_head"]
    fn the_speed_packs_rows_are_pythons() -> Result<()> {
        let pack = crate::config::tests::speed_pack().expect("the pack");
        let config = crate::config::Config::read(&pack)?;
        let lm_head = crate::weights::Weights::load(&pack, config)?.quantized("lm_head")?;
        let vocab = DraftVocab::cut(&lm_head)?.expect("a head Python cuts");
        let digest = |array: &Array| -> Result<String> {
            let words = array.view_dtype(Dtype::Uint8)?;
            words.eval()?;
            let digest = Sha256::digest(words.as_slice::<u8>());
            Ok(digest.iter().fold(String::new(), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            }))
        };
        for (name, array, want) in [
            (
                "weight",
                &vocab.rows.weight,
                "07fb64c3414c92f0ff8a21dedf05fda71a7640345ba786eb4fa59a572c2359e8",
            ),
            (
                "scales",
                &vocab.rows.scales,
                "cb087c259ad1143c928fd51e2005a102ac523e97767a413a696a59d1029aca47",
            ),
            (
                "biases",
                &vocab.rows.biases,
                "0747b89bc84cc420d86b75057ed6242918731aee508de652a5c99444014c94ac",
            ),
        ] {
            assert_eq!(digest(array)?, want, "{name}");
        }
        Ok(())
    }
}
