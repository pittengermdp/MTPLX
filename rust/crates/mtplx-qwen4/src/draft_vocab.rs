//! The compact vocabulary the drafters score on: 65,536 of the 248,320 rows of
//! the pack's `lm_head`, requantized to 4 bits (`mtplx/frspec_draft.py`).
//!
//! A draft step is one decoder layer and a product with the vocabulary head, and in the Optimized-Speed pack that
//! product reads 541 MB: more than the layer does. Production Python drafts from the rows of the most frequent
//! tokens only, at half their bits, which is 71 MB a draft.
//!
//! A draft is a proposal, so this changes no emitted token: a greedy verify keeps a draft only where it is the
//! trunk's own argmax over the whole vocabulary, and a sampled round accepts against the distribution the draft
//! was drawn from, whatever that is. A token outside the table is never drafted. Python's coverage figures for the
//! table are 99.5% to 99.7% of tokens.
//!
//! The head's layout comes from the CLI's `--draft-lm-head-*` flags (through
//! the environment [`crate::draft_head`] reads) and FRSPEC's selection from
//! `MTPLX_FRSPEC_*`; with FRSPEC off the drafters score on the whole
//! draft-only head instead of the table, as Python's `_install_draft_lm_head`
//! leaves it.

use std::time::Instant;

use mtplx_mlx::QuantizedLinear;
use mtplx_mlx::mlx_rs::ops::indexing::take_axis;
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::Array;

use crate::draft_head::{
    self, DRAFT_GROUP_SIZE, DraftHeadReceipt, DraftHeadSpec, FrspecReceipt, FrspecSpec,
    VOCABULARY_ROWS,
};
use crate::{Error, Result};

/// Python's table: little-endian `i32` token ids in ascending order, behind a 128-byte `.npy` header.
const TABLE: &[u8] = include_bytes!("../../../../mtplx/data/qwen38_code_ranked_64k.npy");
const TABLE_HEADER: usize = 128;

/// The rows of the vocabulary head a draft is scored on.
pub(crate) struct DraftVocab {
    rows: QuantizedLinear,
    /// The token of each row, ascending, so the first of equal logits is the lowest token, as over the whole head.
    /// For the whole-head fallback this is every token id in order.
    tokens: Array,
    /// What was installed, for `/health` and diagnostics.
    receipt: DraftHeadReceipt,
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
    /// The draft head the pack's `lm_head` and the configured layout select:
    /// the FRSPEC table rows when the switch is on, else the whole draft-only
    /// head. `None` when the head is not one the port cuts and no flags ask
    /// for a draft head.
    ///
    /// # Errors
    ///
    /// Fails when MLX does, when the rows read back as zeros (which is how a
    /// failed allocation shows), when the flags select a layout the port
    /// cannot serve, or when flags ask for a draft head on a pack whose
    /// `lm_head` is not the 248,320-row Qwen4 head.
    pub(crate) fn cut(lm_head: &QuantizedLinear) -> Result<Option<Self>> {
        let draft = DraftHeadSpec::from_env()?;
        let frspec = FrspecSpec::from_env(draft)?;
        let rows = lm_head.weight.shape().first().copied().unwrap_or_default();
        let target = rows == VOCABULARY_ROWS
            && matches!(lm_head.bits, 4 | 8)
            && lm_head.group_size == DRAFT_GROUP_SIZE;
        if !target {
            if draft_head::explicitly_requested() {
                return Err(Error::Config(format!(
                    "the draft LM head flags/MTPLX_FRSPEC_* ask for a cut head, but lm_head is {}-bit/g{} over {rows} rows; the port cuts 4- or 8-bit affine heads in groups of {DRAFT_GROUP_SIZE} over {VOCABULARY_ROWS} rows",
                    lm_head.bits, lm_head.group_size
                )));
            }
            return Ok(None);
        }
        if !frspec.enabled {
            return Self::of_full(lm_head, draft).map(Some);
        }
        let started = Instant::now();
        let original_layout = draft_head::layout_of(lm_head)?;
        let draft_only_layout = draft_head::draft_only_layout(&original_layout, draft)?;
        let tokens_vec = table();
        let count = i32::try_from(tokens_vec.len())
            .map_err(|_| Error::Config(format!("{} draft tokens", tokens_vec.len())))?;
        let (rows, tokens) = cut_table(lm_head, &tokens_vec, frspec.table_bits(draft), draft)?;
        let elapsed = draft_head::round_seconds(started.elapsed().as_secs_f64());
        let identity = draft_head::identity_of_head(&rows)?;
        let receipt = DraftHeadReceipt {
            original: original_layout,
            draft_only: draft_only_layout,
            reused_existing_quantization: draft_head::matches_spec(lm_head, draft).then_some(true),
            elapsed_s: Some(elapsed),
            frspec: Some(FrspecReceipt::installed(
                &frspec,
                draft,
                count,
                rows.group_size,
                Some(elapsed),
            )),
            identity,
        };
        Ok(Some(Self {
            rows,
            tokens,
            receipt,
        }))
    }

    /// The whole draft-only head, for FRSPEC off: the target head requantized
    /// to the flags' layout in row chunks, or the target itself when the
    /// layout already matches. Python's `_install_draft_lm_head` does the
    /// same and scores the whole vocabulary through it.
    fn of_full(lm_head: &QuantizedLinear, spec: DraftHeadSpec) -> Result<Self> {
        let started = Instant::now();
        let original = draft_head::layout_of(lm_head)?;
        let draft_only = draft_head::draft_only_layout(&original, spec)?;
        let reused = draft_head::matches_spec(lm_head, spec);
        let rows = if reused {
            QuantizedLinear {
                weight: lm_head.weight.clone(),
                scales: lm_head.scales.clone(),
                biases: lm_head.biases.clone(),
                group_size: lm_head.group_size,
                bits: lm_head.bits,
            }
        } else {
            draft_head::requantize_rows(lm_head, original.weight_shape[0], spec)?
        };
        eval([&rows.weight, &rows.scales, &rows.biases])?;
        if !rows.scales.any(None)?.item_exact::<bool>() {
            return Err(Error::Config(
                "the draft LM head read back as zeros".into(),
            ));
        }
        let identity = draft_head::identity_of_head(&rows)?;
        let token_ids: Vec<i32> = (0..original.weight_shape[0]).collect();
        let count = i32::try_from(token_ids.len())
            .map_err(|_| Error::Config(format!("{} draft tokens", token_ids.len())))?;
        let tokens = Array::from_slice(&token_ids, &[count]);
        tokens.eval()?;
        let elapsed = draft_head::round_seconds(started.elapsed().as_secs_f64());
        Ok(Self {
            rows,
            tokens,
            receipt: DraftHeadReceipt {
                original,
                draft_only,
                reused_existing_quantization: reused.then_some(true),
                elapsed_s: Some(elapsed),
                frspec: Some(FrspecReceipt::declined("MTPLX_FRSPEC_DRAFT is off")),
                identity,
            },
        })
    }

    /// The logits of `x` over the head's rows, `[.., 65536]` for the compact
    /// table or `[.., 248320]` for the whole draft-only head.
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

    /// What was installed, for the engine's status receipt.
    pub(crate) fn receipt(&self) -> &DraftHeadReceipt {
        &self.receipt
    }

    /// A compact table over `tokens` at `spec`'s layout, for tests.
    #[cfg(test)]
    fn of(lm_head: &QuantizedLinear, tokens: &[u32], spec: DraftHeadSpec) -> Result<Self> {
        let (rows, tokens) = cut_table(lm_head, tokens, spec.bits, spec)?;
        let original = draft_head::layout_of(lm_head)?;
        let draft_only = draft_head::draft_only_layout(&original, spec)?;
        let identity = draft_head::identity_of_head(&rows)?;
        Ok(Self {
            rows,
            tokens,
            receipt: DraftHeadReceipt {
                original,
                draft_only,
                reused_existing_quantization: draft_head::matches_spec(lm_head, spec)
                    .then_some(true),
                elapsed_s: None,
                frspec: None,
                identity,
            },
        })
    }
}

/// The rows of `lm_head` at `tokens` requantized to `table_bits`/`spec`'s
/// group, with the same row-chunked constructor as Python's FRSPEC install.
fn cut_table(
    lm_head: &QuantizedLinear,
    tokens: &[u32],
    table_bits: i32,
    spec: DraftHeadSpec,
) -> Result<(QuantizedLinear, Array)> {
    let count = i32::try_from(tokens.len())
        .map_err(|_| Error::Config(format!("{} draft tokens", tokens.len())))?;
    let tokens = Array::from_slice(tokens, &[count]);
    let taken = |rows: &Array| take_axis(rows, &tokens, 0);
    let selected = QuantizedLinear {
        weight: taken(&lm_head.weight)?,
        scales: taken(&lm_head.scales)?,
        biases: taken(&lm_head.biases)?,
        group_size: lm_head.group_size,
        bits: lm_head.bits,
    };
    eval([
        &selected.weight,
        &selected.scales,
        &selected.biases,
        &tokens,
    ])?;
    // Python first builds the draft-only head at the flags' layout (selected
    // rows requantized from the target's bits) and then lets FRSPEC's
    // packing requantize the pruned rows when it asks for other bits. Row
    // groups never cross a row, so doing both steps on the selected rows is
    // the same arithmetic and avoids materializing the full draft head.
    let mut rows = selected;
    if rows.bits != spec.bits || rows.group_size != spec.group_size {
        rows = draft_head::requantize_rows(&rows, count, spec)?;
    }
    if rows.bits != table_bits {
        rows = draft_head::requantize_rows(
            &rows,
            count,
            DraftHeadSpec {
                bits: table_bits,
                ..spec
            },
        )?;
    }
    eval([&rows.weight, &rows.scales, &rows.biases])?;
    if !rows.scales.any(None)?.item_exact::<bool>() {
        return Err(Error::Config(
            "the compact draft vocabulary read back as zeros".into(),
        ));
    }
    Ok((rows, tokens))
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis};
    use mtplx_mlx::mlx_rs::ops::{
        DequantizeOptions, QuantizationMode, QuantizeOptions, dequantize, quantize,
    };
    use mtplx_mlx::mlx_rs::random;
    use mtplx_mlx::mlx_rs::Dtype;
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
        let vocab = DraftVocab::of(&head, &[3, 17, 40, 41, 63], DraftHeadSpec::default())?;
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

    /// `--draft-lm-head-bits` selects the draft head's layout instead of
    /// leaving the rows at a hardcoded bit width.
    #[test]
    fn the_draft_head_bits_select_the_rows() -> Result<()> {
        let head = head(64)?;
        let tokens = [3, 17, 40, 41, 63];
        let four = DraftVocab::of(&head, &tokens, DraftHeadSpec::default())?;
        assert_eq!(
            (four.rows.bits, four.rows.weight.shape()),
            (4, &[5, 16][..])
        );
        assert_eq!(four.receipt.original.bits, 8);
        assert_eq!(four.receipt.draft_only.bits, 4);
        let eight = DraftVocab::of(
            &head,
            &tokens,
            DraftHeadSpec {
                bits: 8,
                ..DraftHeadSpec::default()
            },
        )?;
        assert_eq!(
            (eight.rows.bits, eight.rows.weight.shape()),
            (8, &[5, 32][..])
        );
        assert_eq!(eight.receipt.draft_only.bits, 8);
        assert_eq!(
            eight.receipt.reused_existing_quantization,
            Some(true),
            "an 8-bit draft head reuses an 8-bit target head"
        );
        Ok(())
    }

    /// FRSPEC's pack bits are applied after the draft head's own layout, as
    /// Python's `_install_draft_lm_head` does: the draft head is built at
    /// `--draft-lm-head-bits` and the pruned rows at `MTPLX_FRSPEC_PACK_BITS`.
    #[test]
    fn the_frspec_pack_bits_requantize_the_selected_rows() -> Result<()> {
        let head = head(64)?;
        let tokens = [3, 17, 40, 41, 63];
        // Production: 4-bit draft head, 4-bit compact table.
        let (rows, _) = cut_table(&head, &tokens, 4, DraftHeadSpec::default())?;
        assert_eq!(
            (rows.bits, rows.weight.shape()),
            (4, &[5, 16][..])
        );
        // `--draft-lm-head-bits 8` with production `MTPLX_FRSPEC_PACK_BITS=4`:
        // the 8-bit pruned rows pack to 4 bits.
        let eight_draft = DraftHeadSpec {
            bits: 8,
            ..DraftHeadSpec::default()
        };
        let (rows, _) = cut_table(&head, &tokens, 4, eight_draft)?;
        assert_eq!(
            (rows.bits, rows.weight.shape()),
            (4, &[5, 16][..])
        );
        // A 4-bit draft head whose compact table keeps 8 bits: the draft
        // head is built at 4 first, then the selected rows rise to 8.
        let (rows, _) = cut_table(&head, &tokens, 8, DraftHeadSpec::default())?;
        assert_eq!(
            (rows.bits, rows.weight.shape()),
            (8, &[5, 32][..])
        );
        Ok(())
    }

    /// With FRSPEC off the drafters score on the whole draft-only head:
    /// every vocabulary row in token order, at the flags' layout.
    #[test]
    fn the_whole_draft_head_carries_every_token_in_order() -> Result<()> {
        let head = head(64)?;
        let full = DraftVocab::of_full(&head, DraftHeadSpec::default())?;
        assert_eq!(
            (full.rows.bits, full.rows.weight.shape()),
            (4, &[64, 16][..])
        );
        assert_eq!(full.tokens.shape(), [64]);
        let ids = full.tokens.as_slice::<i32>().to_vec();
        assert_eq!(ids, (0..64).collect::<Vec<_>>());
        assert_eq!(full.receipt.draft_only.bits, 4);
        assert_eq!(
            full.receipt.frspec.as_ref().map(|report| report.installed),
            Some(false)
        );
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
        let report = vocab.receipt.frspec.as_ref().expect("a FRSPEC report");
        assert!(report.installed);
        assert_eq!(
            (
                report.n,
                report.vocab_rows,
                report.bits,
                report.group_size,
                report.vocabulary.as_deref()
            ),
            (
                Some(65_536),
                Some(248_320),
                Some(4),
                Some(64),
                Some("builtin:qwen38-code-64k")
            )
        );
        assert_eq!(report.bytes_ratio, Some(0.2639));
        assert_eq!(report.source.as_deref(), Some("native_mtp_head"));
        assert_eq!(report.storage.as_deref(), Some("packed_ranked_rows"));
        assert_eq!(report.output_mode.as_deref(), Some("full"));
        assert_eq!(report.legacy_swap, Some(false));
        assert_eq!(vocab.receipt.original.weight_shape, vec![248_320, 512]);
        assert_eq!(vocab.receipt.original.scales_shape, vec![248_320, 32]);
        assert_eq!(vocab.receipt.draft_only.weight_shape, vec![248_320, 256]);
        assert_eq!(vocab.receipt.draft_only.scales_shape, vec![248_320, 32]);
        assert_eq!(vocab.receipt.identity.len(), 16);
        Ok(())
    }
}
