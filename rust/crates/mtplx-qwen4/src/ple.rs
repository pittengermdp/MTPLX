//! Per-layer n-gram embedding (PLE): `qwen4_exp.PLELayer` and
//! `NGramEmbedding` on their stock path.
//!
//! Each token hashes the 2- and 3-grams ending at it (within its EOS-delimited
//! segment) into 16 rows of a 4-bit table of 160M rows, kept in
//! `ngram-table.safetensors` and read here through a memory map. The row ids
//! are integer arithmetic done on the host, exactly as `_graph_path` does it
//! in int64 on the GPU; the rows are dequantized with `mx.dequantize` as the
//! Python sidecar gather does.

use std::fs::File;
use std::path::Path;

use half::bf16;
use memmap2::Mmap;
use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{
    DequantizeOptions, concatenate, conv1d, dequantize, maximum, sigmoid, sign, sum_axis,
};
use mtplx_mlx::{DenseLinear, SafetensorsHeader, scalar_like, silu};

use crate::hyper::GroupedRmsNorm;
use crate::weights::Weights;
use crate::{Error, Result};

/// What a PLE block carries between forwards.
#[derive(Default)]
pub struct PleCache {
    /// The last `(kernel - 1) * dilation` rows of the short-conv input.
    pub conv: Option<Array>,
    /// The last `ngram_size - 1` token ids of each batch row.
    pub history: Option<Vec<Vec<i64>>>,
    /// Keep what [`Ple::commit`] needs from each forward.
    pub(crate) capture: bool,
    /// The last forward's ids and conv window, while `capture` is set.
    captured: Option<PleCapture>,
}

impl PleCache {
    /// One cache holding the lanes' caches, batch = lanes in order: their
    /// short-conv tails stacked along batch and their id histories as the
    /// batch's rows, for one forward over new rows of each. When every lane
    /// captures for a commit, so does the stacked cache.
    ///
    /// # Errors
    ///
    /// Fails for no lanes, for a lane that has not run a forward yet, or for
    /// a mix of capturing and plain lanes.
    pub(crate) fn stack<'a>(caches: impl IntoIterator<Item = &'a PleCache>) -> Result<Self> {
        let mut conv = Vec::new();
        let mut history = Vec::new();
        let mut capture = None;
        for cache in caches {
            if *capture.get_or_insert(cache.capture) != cache.capture {
                return Err(Error::Config(
                    "a lanes forward cannot mix capturing and plain lanes".into(),
                ));
            }
            let (Some(lane_conv), Some(lane_history)) =
                (cache.conv.as_ref(), cache.history.as_ref())
            else {
                return Err(Error::Config(
                    "a lane has no PLE state: it has not prefilled".into(),
                ));
            };
            conv.push(lane_conv);
            history.extend(lane_history.iter().cloned());
        }
        let Some(capture) = capture else {
            return Err(Error::Config("no lanes to stack".into()));
        };
        if history.len() != conv.len() {
            return Err(Error::Config(
                "a lane's PLE history holds other than one row".into(),
            ));
        }
        Ok(Self {
            conv: Some(concatenate(&conv, 0)?),
            history: Some(history),
            capture,
            captured: None,
        })
    }

    /// Give each lane its batch row of this stacked cache, capture included,
    /// in the order [`PleCache::stack`] took them.
    ///
    /// # Errors
    ///
    /// Fails when the lanes do not match the stacked batch.
    pub(crate) fn split_into<'a>(
        self,
        caches: impl ExactSizeIterator<Item = &'a mut PleCache>,
    ) -> Result<()> {
        let (Some(conv), Some(history)) = (self.conv, self.history) else {
            return Err(Error::Config("the stacked PLE cache is empty".into()));
        };
        if history.len() != caches.len() {
            return Err(Error::Config(format!(
                "{} lanes for a batch of {}",
                caches.len(),
                history.len()
            )));
        }
        for (((row, index), cache), lane_history) in (0i32..).zip(0usize..).zip(caches).zip(history)
        {
            cache.conv = Some(crate::gdn::batch_row(&conv, row));
            cache.history = Some(vec![lane_history]);
            cache.captured = self
                .captured
                .as_ref()
                .map(|captured| captured.batch_row(row, index));
        }
        Ok(())
    }
}

impl PleCapture {
    /// The capture of batch row `row` (`index` as a `usize`) alone.
    fn batch_row(&self, row: i32, index: usize) -> Self {
        Self {
            history: self
                .history
                .as_ref()
                .and_then(|rows| rows.get(index))
                .map(|history| vec![history.clone()]),
            ids: self.ids.get(index).cloned().into_iter().collect(),
            window: self
                .window
                .as_ref()
                .map(|window| crate::gdn::batch_row(window, row)),
        }
    }
}

/// What a verify forward read and wrote, so that a commit can keep any
/// prefix of its rows.
struct PleCapture {
    /// The id history before the forward.
    history: Option<Vec<Vec<i64>>>,
    /// The forward's ids.
    ids: Vec<Vec<i64>>,
    /// The short-conv window: the cached rows, then the forward's rows.
    window: Option<Array>,
}

/// One table of the sidecar file: a tensor's bytes in the memory map.
struct TableTensor {
    start: usize,
    row_bytes: usize,
}

/// The 4-bit n-gram table, memory-mapped.
pub struct NgramTable {
    map: Mmap,
    rows: u64,
    weight: TableTensor,
    scales: TableTensor,
    biases: TableTensor,
    weight_cols: i32,
    group_cols: i32,
    group_size: i32,
    bits: i32,
}

impl NgramTable {
    /// Map `ngram-table.safetensors` of the pack.
    ///
    /// # Errors
    ///
    /// Fails when the file is missing or its layout is not the 4-bit table.
    pub fn open(pack: &Path) -> Result<Self> {
        let path = pack.join("ngram-table.safetensors");
        let header = SafetensorsHeader::read(&path)?;
        let file = File::open(&path).map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        // SAFETY: the pack is read-only data; nothing in this process writes
        // the file, and the table is only read through bounds-checked slices.
        let map = unsafe { Mmap::map(&file) }.map_err(|source| Error::Io {
            path: path.display().to_string(),
            source,
        })?;
        let meta = |key: &str| -> Result<i32> {
            header
                .metadata
                .get(key)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| Error::Config(format!("{}: metadata {key}", path.display())))
        };
        let (dim, group_size, bits) =
            (meta("dim")?, meta("ngram_group_size")?, meta("ngram_bits")?);
        let tensor = |name: &str| -> Result<(TableTensor, u64, i32)> {
            let entry = header
                .tensors
                .get(name)
                .ok_or_else(|| Error::MissingTensor(format!("{}: {name}", path.display())))?;
            let [rows, cols] = <[u64; 2]>::try_from(entry.shape.as_slice())
                .map_err(|_| Error::Config(format!("{name}: expected 2-d")))?;
            let elem = match entry.dtype.as_str() {
                "U32" => 4,
                "BF16" => 2,
                other => return Err(Error::Config(format!("{name}: dtype {other}"))),
            };
            let span = entry.data_offsets[1] - entry.data_offsets[0];
            if span != rows * cols * elem {
                return Err(Error::Config(format!(
                    "{name}: {span} bytes for {rows}x{cols}"
                )));
            }
            let start = usize::try_from(header.data_start + entry.data_offsets[0])
                .map_err(|_| Error::Config(format!("{name}: offset")))?;
            let row_bytes = usize::try_from(cols * elem)
                .map_err(|_| Error::Config(format!("{name}: row size")))?;
            let cols = i32::try_from(cols).map_err(|_| Error::Config(format!("{name}: cols")))?;
            Ok((TableTensor { start, row_bytes }, rows, cols))
        };
        let (weight, rows, weight_cols) = tensor("ngram.weight")?;
        let (scales, scale_rows, group_cols) = tensor("ngram.scales")?;
        let (biases, bias_rows, _) = tensor("ngram.biases")?;
        if scale_rows != rows || bias_rows != rows {
            return Err(Error::Config("ngram table tensors disagree on rows".into()));
        }
        if bits <= 0 || weight_cols * 32 / bits != dim || group_cols * group_size != dim {
            return Err(Error::Config(format!(
                "ngram table: {weight_cols} packed words and {group_cols} groups of \
                 {group_size} at {bits} bits do not make rows of {dim}"
            )));
        }
        Ok(Self {
            map,
            rows,
            weight,
            scales,
            biases,
            weight_cols,
            group_cols,
            group_size,
            bits,
        })
    }

    fn row<'a>(&'a self, tensor: &TableTensor, row: u64) -> Result<&'a [u8]> {
        let index = usize::try_from(row).map_err(|_| Error::Config("row id".into()))?;
        let start = tensor.start + index * tensor.row_bytes;
        self.map
            .get(start..start + tensor.row_bytes)
            .ok_or_else(|| Error::Config(format!("ngram row {row} past the table")))
    }

    /// Gather and dequantize `ids` (row ids) into `[ids.len(), dim]`.
    fn gather(&self, ids: &[i64]) -> Result<Array> {
        let count = i32::try_from(ids.len()).map_err(|_| Error::Config("too many rows".into()))?;
        let mut weight = Vec::with_capacity(ids.len() * self.weight.row_bytes / 4);
        let mut scales = Vec::with_capacity(ids.len() * self.scales.row_bytes / 2);
        let mut biases = Vec::with_capacity(ids.len() * self.biases.row_bytes / 2);
        for &id in ids {
            let row = u64::try_from(id).map_err(|_| Error::Config(format!("negative row {id}")))?;
            if row >= self.rows {
                return Err(Error::Config(format!("ngram row {row} >= {}", self.rows)));
            }
            weight.extend(
                self.row(&self.weight, row)?
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            );
            scales.extend(
                self.row(&self.scales, row)?
                    .chunks_exact(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))),
            );
            biases.extend(
                self.row(&self.biases, row)?
                    .chunks_exact(2)
                    .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]]))),
            );
        }
        let weight = Array::from_slice(&weight, &[count, self.weight_cols]);
        let scales = Array::from_slice(&scales, &[count, self.group_cols]);
        let biases = Array::from_slice(&biases, &[count, self.group_cols]);
        Ok(dequantize(
            &weight,
            &scales,
            Some(&biases),
            DequantizeOptions {
                group_size: Some(self.group_size),
                bits: Some(self.bits),
                ..Default::default()
            },
        )?)
    }
}

/// The hashing constants of one PLE block.
struct NgramHash {
    multipliers: Vec<i64>,
    vocab_sizes: Vec<i64>,
    offsets: Vec<i64>,
    ngram_size: usize,
    heads_per_ngram: usize,
    eos: i64,
}

impl NgramHash {
    /// `_shift_ignore_eos(history, shift)` for one batch row.
    fn shift(&self, history: &[i64], shift: usize) -> Vec<i64> {
        if shift == 0 {
            return history.to_vec();
        }
        let mut out = Vec::with_capacity(history.len());
        // Start of the current segment: one past the last EOS before `pos`.
        let mut seg_start = 0;
        for (pos, _) in history.iter().enumerate() {
            let valid = pos >= shift && pos - seg_start >= shift;
            out.push(if valid {
                history[pos - shift]
            } else {
                self.eos
            });
            if history[pos] == self.eos {
                seg_start = pos + 1;
            }
        }
        out
    }

    /// The 16 row ids of each of the last `rows` positions of `history`.
    fn row_ids(&self, history: &[i64], rows: usize) -> Vec<i64> {
        let shifted: Vec<Vec<i64>> = (0..self.ngram_size)
            .map(|s| self.shift(history, s))
            .collect();
        let heads = self.heads_per_ngram;
        let mut ids = Vec::with_capacity(rows * heads * (self.ngram_size - 1));
        for pos in history.len() - rows..history.len() {
            for ngram in 2..=self.ngram_size {
                let mut mixed = shifted[0][pos].wrapping_mul(self.multipliers[0]);
                for (p, column) in shifted.iter().enumerate().take(ngram).skip(1) {
                    mixed ^= column[pos].wrapping_mul(self.multipliers[p]);
                }
                let first = (ngram - 2) * heads;
                for head in first..first + heads {
                    ids.push(mixed.rem_euclid(self.vocab_sizes[head]) + self.offsets[head]);
                }
            }
        }
        ids
    }
}

/// One PLE block (`model.layers.N.ple`).
pub struct Ple {
    hash: NgramHash,
    key_proj: DenseLinear,
    value_proj: DenseLinear,
    norm_key: GroupedRmsNorm,
    norm_query: GroupedRmsNorm,
    norm_conv: GroupedRmsNorm,
    conv_weight: Array,
    conv_dilation: i32,
    conv_state_len: i32,
    hc_count: i32,
    hidden: i32,
}

fn i64_values(array: &Array) -> Result<Vec<i64>> {
    array.eval()?;
    Ok(array.as_slice::<i64>().to_vec())
}

impl Ple {
    /// Take the weights of the PLE block at `module`.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing.
    pub fn load(weights: &mut Weights, module: &str) -> Result<Self> {
        let text = weights.config().text.clone();
        let norm = |weights: &mut Weights, name: &str| -> Result<GroupedRmsNorm> {
            Ok(GroupedRmsNorm {
                weight: weights.take(&format!("{module}.{name}.weight"))?,
                group: text.hidden_size,
                eps: text.rms_norm_eps,
            })
        };
        let usize_of = |v: i32, what: &str| {
            usize::try_from(v).map_err(|_| Error::Config(format!("{what} {v}")))
        };
        let hash = NgramHash {
            multipliers: i64_values(
                &weights.take(&format!("{module}.ple_embedding.layer_multipliers"))?,
            )?,
            vocab_sizes: i64_values(
                &weights.take(&format!("{module}.ple_embedding.ngram_heads_vocab_sizes"))?,
            )?,
            offsets: i64_values(
                &weights.take(&format!("{module}.ple_embedding.ngram_heads_offsets"))?,
            )?,
            ngram_size: usize_of(text.ngram_size, "ngram_size")?,
            heads_per_ngram: usize_of(text.heads_per_ngram, "heads_per_ngram")?,
            eos: text.eos_id()?,
        };
        Ok(Self {
            hash,
            key_proj: weights.dense(&format!("{module}.key_proj"))?,
            value_proj: weights.dense(&format!("{module}.value_proj"))?,
            norm_key: norm(weights, "norm_key")?,
            norm_query: norm(weights, "norm_query")?,
            norm_conv: norm(weights, "norm_conv")?,
            conv_weight: weights.take(&format!("{module}.conv_weight"))?,
            conv_dilation: text.ngram_size,
            conv_state_len: (text.ple_conv_kernel_size - 1) * text.ngram_size,
            hc_count: text.hc_count,
            hidden: text.hidden_size,
        })
    }

    /// `NGramEmbedding._graph_path`: the embeddings `[B, S, 16 * 128]` of
    /// `ids`, updating the id history.
    fn embed(&self, table: &NgramTable, ids: &[Vec<i64>], cache: &mut PleCache) -> Result<Array> {
        let context = self.hash.ngram_size - 1;
        let batch = ids.len();
        let rows = ids.first().map_or(0, Vec::len);
        let previous = cache
            .history
            .take()
            .unwrap_or_else(|| vec![vec![self.hash.eos; context]; batch]);
        let mut all = Vec::new();
        let mut next = Vec::with_capacity(batch);
        for (row_ids, prev) in ids.iter().zip(&previous) {
            let mut history = prev.clone();
            history.extend_from_slice(row_ids);
            all.extend(self.hash.row_ids(&history, rows));
            next.push(history[history.len() - context..].to_vec());
        }
        cache.history = Some(next);
        let emb = table.gather(&all)?;
        let (b, s) = (
            i32::try_from(batch).map_err(|_| Error::Config("batch".into()))?,
            i32::try_from(rows).map_err(|_| Error::Config("rows".into()))?,
        );
        Ok(emb.reshape(&[b, s, -1])?)
    }

    /// `PLELayer.__call__(hidden, ids, cache, add_to_hidden=True)`.
    ///
    /// # Errors
    ///
    /// Fails when a row id is out of the table or MLX rejects a shape.
    pub fn forward(
        &self,
        hidden: &Array,
        ids: &[Vec<i64>],
        table: &NgramTable,
        cache: &mut PleCache,
    ) -> Result<Array> {
        cache.captured = cache.capture.then(|| PleCapture {
            history: cache.history.clone(),
            ids: ids.to_vec(),
            window: None,
        });
        let emb = self.embed(table, ids, cache)?.as_dtype(hidden.dtype())?;
        let lead = hidden.shape()[..hidden.ndim() - 1].to_vec();
        let mut split = lead.clone();
        split.extend([self.hc_count, self.hidden]);
        let key = self
            .norm_key
            .forward(&self.key_proj.forward(&emb)?)?
            .reshape(&split)?;
        let value = self.value_proj.forward(&emb)?;
        let query = self.norm_query.forward(hidden)?.reshape(&split)?;
        let gate = sum_axis(key.multiply(&query)?, -1, true)?;
        let root = scalar_like(f64::from(self.hidden).sqrt(), &gate)?;
        let gate = gate.divide(&root)?;
        let floor = scalar_like(1e-6, &gate)?;
        let gate = maximum(gate.abs()?, &floor)?
            .sqrt()?
            .multiply(sign(&gate)?)?;
        let gated = value
            .expand_dims(-2)?
            .multiply(sigmoid(&gate)?)?
            .reshape(hidden.shape())?;
        let conv = self.short_conv(&self.norm_conv.forward(&gated)?, cache)?;
        Ok(hidden.add(gated.add(&conv)?)?)
    }

    /// Keep the first `keep` rows of the last captured forward and forget the
    /// rest: the conv tail becomes the last cached-length rows of the cached
    /// rows and the kept ones, and the id history ends with the kept ids (the
    /// PLE part of `commit_verified_window`).
    ///
    /// # Errors
    ///
    /// Fails when `keep` is negative.
    pub fn commit(&self, cache: &mut PleCache, keep: i32) -> Result<()> {
        let Some(captured) = cache.captured.take() else {
            return Ok(());
        };
        let kept = usize::try_from(keep).map_err(|_| Error::Config(format!("keep {keep}")))?;
        let rows = captured.ids.first().map_or(0, Vec::len);
        if kept >= rows {
            return Ok(());
        }
        if let Some(window) = captured.window {
            cache.conv = Some(window.index((.., keep..keep + self.conv_state_len)));
        }
        let context = self.hash.ngram_size - 1;
        let previous = captured
            .history
            .unwrap_or_else(|| vec![vec![self.hash.eos; context]; captured.ids.len()]);
        cache.history = Some(
            previous
                .iter()
                .zip(&captured.ids)
                .map(|(prev, row)| {
                    let mut history = prev.clone();
                    history.extend_from_slice(&row[..kept]);
                    history[history.len() - context..].to_vec()
                })
                .collect(),
        );
        Ok(())
    }

    /// `PLELayer._short_conv`: a dilated depthwise causal conv, then silu.
    fn short_conv(&self, x: &Array, cache: &mut PleCache) -> Result<Array> {
        let (batch, rows, channels) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let state = match cache.conv.take() {
            Some(state) => state,
            None => crate::gdn::zeros_of(&[batch, self.conv_state_len, channels], x.dtype())?,
        };
        let window = concatenate(&[&state, x], 1)?;
        let total = window.shape()[1];
        cache.conv = Some(window.index((.., total - self.conv_state_len..)));
        if let Some(captured) = cache.captured.as_mut() {
            captured.window = Some(window.clone());
        }
        let out = conv1d(
            &window,
            &self.conv_weight,
            1,
            0,
            self.conv_dilation,
            channels,
        )?;
        let len = out.shape()[1];
        Ok(silu(&out.index((.., len - rows..)))?)
    }
}

#[cfg(test)]
mod tests {
    use super::{NgramHash, PleCache};
    use mtplx_mlx::mlx_rs::ops::arange;

    fn lane(seed: i32) -> crate::Result<PleCache> {
        Ok(PleCache {
            conv: Some(arange::<_, f32>(seed, seed + 12, 1)?.reshape(&[1, 2, 6])?),
            history: Some(vec![vec![i64::from(seed), i64::from(seed) + 1]]),
            ..PleCache::default()
        })
    }

    #[test]
    fn stacking_then_splitting_gives_each_lane_its_conv_and_history() -> crate::Result<()> {
        let originals = [lane(0)?, lane(50)?];
        let stacked = PleCache::stack(&originals)?;
        assert_eq!(stacked.history.as_ref().map(Vec::len), Some(2));
        let mut lanes = [PleCache::default(), PleCache::default()];
        stacked.split_into(lanes.iter_mut())?;
        for (lane, original) in lanes.iter().zip(&originals) {
            assert_eq!(lane.history, original.history);
            let (Some(got), Some(want)) = (&lane.conv, &original.conv) else {
                panic!("a split lane lost its conv tail");
            };
            assert_eq!(got.shape(), want.shape());
            assert!(got.eq_exact(want)?);
        }
        assert!(PleCache::stack(&[lane(0)?, PleCache::default()]).is_err());
        Ok(())
    }

    /// A capture made over stacked lanes splits into each lane's history,
    /// ids and window rows.
    #[test]
    fn a_stacked_capture_splits_into_each_lanes_history_ids_and_window() -> crate::Result<()> {
        use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
        let mut originals = [lane(0)?, lane(50)?];
        for original in &mut originals {
            original.capture = true;
        }
        let mut mixed = [lane(0)?, lane(50)?];
        mixed[1].capture = true;
        assert!(PleCache::stack(&mixed).is_err());
        let mut stacked = PleCache::stack(&originals)?;
        assert!(stacked.capture);
        let window = arange::<_, f32>(0, 2 * 5 * 6, 1)?.reshape(&[2, 5, 6])?;
        stacked.captured = Some(super::PleCapture {
            history: Some(vec![vec![1, 2], vec![3, 4]]),
            ids: vec![vec![5, 6, 7], vec![8, 9, 10]],
            window: Some(window.clone()),
        });
        let mut lanes = [PleCache::default(), PleCache::default()];
        stacked.split_into(lanes.iter_mut())?;
        let Some(second) = lanes[1].captured.as_ref() else {
            panic!("the second lane lost its capture");
        };
        assert_eq!(second.history, Some(vec![vec![3, 4]]));
        assert_eq!(second.ids, vec![vec![8, 9, 10]]);
        let Some(got) = second.window.as_ref() else {
            panic!("the second lane lost its window");
        };
        assert!(got.eq_exact(window.index(1..2))?);
        Ok(())
    }

    fn hash() -> NgramHash {
        NgramHash {
            multipliers: vec![3, 5, 7],
            vocab_sizes: vec![11; 16],
            offsets: (0..16).map(|h| h * 100).collect(),
            ngram_size: 3,
            heads_per_ngram: 8,
            eos: 9,
        }
    }

    #[test]
    fn shift_stops_at_segment_start() {
        let h = hash();
        // EOS at position 2: position 3 starts a new segment.
        let history = [9, 9, 9, 4, 6, 8];
        assert_eq!(h.shift(&history, 1), vec![9, 9, 9, 9, 4, 6]);
        assert_eq!(h.shift(&history, 2), vec![9, 9, 9, 9, 9, 4]);
    }

    #[test]
    fn row_ids_follow_graph_path() {
        let h = hash();
        let history = [9, 9, 4];
        let ids = h.row_ids(&history, 1);
        assert_eq!(ids.len(), 16);
        // bigram: 4*3 ^ 9*5 = 12 ^ 45 = 33; 33 mod 11 = 0.
        assert_eq!(ids[0], 0);
        // trigram: 33 ^ 9*7 = 33 ^ 63 = 30; 30 mod 11 = 8, head 8 offset 800.
        assert_eq!(ids[8], 808);
    }
}
