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
use std::sync::Arc;

use half::{bf16, f16};
use memmap2::{Advice, Mmap};
use mtplx_mlx::mlx_rs::ops::indexing::IndexOp;
use mtplx_mlx::mlx_rs::ops::{
    DequantizeOptions, concatenate, conv1d, dequantize, maximum, sigmoid, sign, sum_axis,
};
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{DenseLinear, SafetensorsHeader, scalar_like, silu};

use crate::fused::Fused;
use crate::hyper::GroupedRmsNorm;
use crate::weights::Weights;
use crate::{Error, Result};

/// The span the prefetch merges page runs at: Apple silicon's VM page.
/// `madvise` rounds each run out to the system's own pages.
const PREFETCH_PAGE: usize = 16 * 1024;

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
    /// A verify replay's n-gram rows, gathered outside the recorded graph.
    pub(crate) embedded: Option<Array>,
}

impl PleCache {
    /// The window a capturing forward kept, for a whole-verify replay to
    /// return and a later commit to trim.
    pub(crate) fn capture_window(&self) -> Option<Array> {
        self.captured
            .as_ref()
            .and_then(|captured| captured.window.clone())
    }

    /// Rebuild the capture a whole-verify replay's outputs stand for, around
    /// the history the forward started from and its new token rows.
    pub(crate) fn set_capture(
        &mut self,
        history: Option<Vec<Vec<i64>>>,
        ids: Vec<Vec<i64>>,
        window: Option<Array>,
    ) {
        self.captured = Some(PleCapture {
            history,
            ids,
            window,
        });
    }

    /// A cache a whole-verify forward starts from: its conv tail, id history
    /// and capture choice, with no capture or embedded rows yet.
    pub(crate) fn holding(conv: Array, history: Vec<Vec<i64>>, capture: bool) -> Self {
        Self {
            conv: Some(conv),
            history: Some(history),
            capture,
            captured: None,
            embedded: None,
        }
    }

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
            embedded: None,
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
#[derive(Clone, Copy)]
struct TableTensor {
    start: usize,
    row_bytes: usize,
}

/// The float type of the table's scales and biases: BF16 in a pack, F16 in
/// its FP16 sibling (MTPLX's `forge_fp16` casts every BF16 tensor).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HalfFloat {
    Bf16,
    F16,
}

impl HalfFloat {
    /// The type a safetensors dtype name stands for, when it is one of these.
    fn parse(dtype: &str) -> Option<Self> {
        match dtype {
            "BF16" => Some(Self::Bf16),
            "F16" => Some(Self::F16),
            _ => None,
        }
    }

    /// `[shape]` of these values, stored little-endian two bytes each.
    fn array(self, bytes: &[u8], shape: &[i32]) -> Array {
        let bits = bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]));
        match self {
            Self::Bf16 => Array::from_slice(&bits.map(bf16::from_bits).collect::<Vec<_>>(), shape),
            Self::F16 => Array::from_slice(&bits.map(f16::from_bits).collect::<Vec<_>>(), shape),
        }
    }
}

/// The pages the byte ranges `(start, len)` cover, sorted and de-duplicated
/// and merged where consecutive, as `(first_page * page, page_count * page)`
/// in ascending order. A zero `len` covers nothing.
fn page_runs(ranges: impl IntoIterator<Item = (usize, usize)>, page: usize) -> Vec<(usize, usize)> {
    let mut pages: Vec<usize> = ranges
        .into_iter()
        .filter(|&(_, len)| len != 0)
        .flat_map(|(start, len)| start / page..=(start + len - 1) / page)
        .collect();
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for &page_index in &pages {
        match runs.last_mut() {
            Some(run) if run.0 + run.1 == page_index => run.1 += 1,
            _ => runs.push((page_index, 1)),
        }
    }
    runs.into_iter()
        .map(|(first, count)| (first * page, count * page))
        .collect()
}

/// The page runs of the bytes of `ids`' rows in `tensors`: each row's bytes
/// as ranges in the map of `map_len` bytes, merged into page runs. Ids
/// outside the table are skipped, never an error, and so is a row whose bytes
/// would leave the map; a run's page rounding reaches nothing past the map's
/// end either, so every run lies inside the map, as `advise_range` requires.
fn row_runs(
    map_len: usize,
    rows: u64,
    tensors: [TableTensor; 3],
    ids: &[i64],
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    for &id in ids {
        let Ok(row) = u64::try_from(id) else {
            continue;
        };
        if row >= rows {
            continue;
        }
        let Ok(row) = usize::try_from(row) else {
            continue;
        };
        for tensor in tensors {
            let Some(span) = row.checked_mul(tensor.row_bytes) else {
                continue;
            };
            let Some(start) = tensor.start.checked_add(span) else {
                continue;
            };
            let Some(end) = start.checked_add(tensor.row_bytes) else {
                continue;
            };
            if end > map_len {
                continue;
            }
            ranges.push((start, tensor.row_bytes));
        }
    }
    page_runs(ranges, PREFETCH_PAGE)
        .into_iter()
        .filter(|&(start, _)| start < map_len)
        .map(|(start, len)| (start, len.min(map_len - start)))
        .collect()
}

/// `Advice::WillNeed` over each run of the map; how many runs the kernel
/// took.
fn advise_runs(map: &Mmap, runs: &[(usize, usize)]) -> usize {
    runs.iter()
        .filter(|&&(offset, len)| map.advise_range(Advice::WillNeed, offset, len).is_ok())
        .count()
}

/// The 4-bit n-gram table, memory-mapped.
pub struct NgramTable {
    map: Arc<Mmap>,
    rows: u64,
    weight: TableTensor,
    scales: TableTensor,
    biases: TableTensor,
    /// The type of `scales` and `biases`.
    float: HalfFloat,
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
        let tensor = |name: &str| -> Result<(TableTensor, u64, i32, String)> {
            let entry = header
                .tensors
                .get(name)
                .ok_or_else(|| Error::MissingTensor(format!("{}: {name}", path.display())))?;
            let [rows, cols] = <[u64; 2]>::try_from(entry.shape.as_slice())
                .map_err(|_| Error::Config(format!("{name}: expected 2-d")))?;
            let elem = match entry.dtype.as_str() {
                "U32" => 4,
                "BF16" | "F16" => 2,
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
            Ok((
                TableTensor { start, row_bytes },
                rows,
                cols,
                entry.dtype.clone(),
            ))
        };
        let (weight, rows, weight_cols, weight_dtype) = tensor("ngram.weight")?;
        let (scales, scale_rows, group_cols, scale_dtype) = tensor("ngram.scales")?;
        let (biases, bias_rows, _, bias_dtype) = tensor("ngram.biases")?;
        if weight_dtype != "U32" {
            return Err(Error::Config(format!(
                "ngram.weight: dtype {weight_dtype}, not the packed U32"
            )));
        }
        let float = match HalfFloat::parse(&scale_dtype) {
            Some(float) if scale_dtype == bias_dtype => float,
            _ => {
                return Err(Error::Config(format!(
                    "ngram table: scales in {scale_dtype} and biases in {bias_dtype}, \
                     not both BF16 or both F16"
                )));
            }
        };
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
            map: Arc::new(map),
            rows,
            weight,
            scales,
            biases,
            float,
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
    pub(crate) fn gather(&self, ids: &[i64]) -> Result<Array> {
        let count = i32::try_from(ids.len()).map_err(|_| Error::Config("too many rows".into()))?;
        let mut weight = Vec::with_capacity(ids.len() * self.weight.row_bytes / 4);
        let mut scales = Vec::with_capacity(ids.len() * self.scales.row_bytes);
        let mut biases = Vec::with_capacity(ids.len() * self.biases.row_bytes);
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
            scales.extend_from_slice(self.row(&self.scales, row)?);
            biases.extend_from_slice(self.row(&self.biases, row)?);
        }
        let weight = Array::from_slice(&weight, &[count, self.weight_cols]);
        let scales = self.float.array(&scales, &[count, self.group_cols]);
        let biases = self.float.array(&biases, &[count, self.group_cols]);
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

    /// The page runs of the bytes of `ids`' rows in the three tensors: each
    /// row's `weight`, `scales` and `biases` bytes as ranges in the map,
    /// merged into page runs, as the free function [`row_runs`] computes
    /// them.
    fn row_runs(&self, ids: &[i64]) -> Vec<(usize, usize)> {
        row_runs(
            self.map.len(),
            self.rows,
            [self.weight, self.scales, self.biases],
            ids,
        )
    }

    /// Ask the kernel, from the calling thread, to read `ids`' rows from disk
    /// now: `madvise(MADV_WILLNEED)` over each page run of the rows. The
    /// kernel issues the reads itself and each call returns at once, so a
    /// gather right after finds its pages arriving side by side instead of
    /// faulting them in one at a time. A hint that changes nothing the gather
    /// returns; how many runs the kernel took.
    pub(crate) fn advise(&self, ids: &[i64]) -> usize {
        advise_runs(&self.map, &self.row_runs(ids))
    }

    /// Start reading `ids`' rows from disk on a worker thread, so that a
    /// later gather of them finds them in memory: the worker turns the row
    /// ids into page runs and advises them, so none of that computation runs
    /// on the calling thread. The advice is a hint that changes nothing the
    /// gather returns. A worker that fails to start is ignored: the gather
    /// then faults the rows in as before.
    pub fn prefetch(&self, ids: &[i64]) {
        if ids.is_empty() {
            return;
        }
        let map = Arc::clone(&self.map);
        let ids = ids.to_vec();
        let rows = self.rows;
        let tensors = [self.weight, self.scales, self.biases];
        // Detached: the worker lives about as long as the advice takes, and
        // nothing waits on it.
        let _ = std::thread::Builder::new()
            .name("ple-prefetch".into())
            .spawn(move || {
                let runs = row_runs(map.len(), rows, tensors, &ids);
                advise_runs(&map, &runs);
            });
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

    /// The row ids a forward over `chunk` after the tokens `before` gathers:
    /// as [`Ple::embed`] builds its history, the last `ngram_size - 1` ids of
    /// `before` followed by `chunk`, padded with `eos` at the start of a
    /// sequence (`shift` looks back at most `ngram_size - 1` positions).
    fn chunk_row_ids(&self, before: &[i64], chunk: &[i64]) -> Vec<i64> {
        let context = self.ngram_size - 1;
        let kept = before.len().min(context);
        let mut history = vec![self.eos; context - kept];
        history.extend_from_slice(&before[before.len() - kept..]);
        history.extend_from_slice(chunk);
        self.row_ids(&history, chunk.len())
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
    /// The arrays a forward reads beside its inputs and its cache.
    pub(crate) fn arrays(&self) -> Vec<Array> {
        vec![
            self.key_proj.weight.clone(),
            self.value_proj.weight.clone(),
            self.norm_key.weight.clone(),
            self.norm_query.weight.clone(),
            self.norm_conv.weight.clone(),
            self.conv_weight.clone(),
        ]
    }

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

    /// The n-gram table rows a forward over `chunk` after the tokens `before`
    /// gathers.
    pub(crate) fn prefetch_ids(&self, before: &[i64], chunk: &[i64]) -> Vec<i64> {
        self.hash.chunk_row_ids(before, chunk)
    }

    /// The histories a forward over `ids` leaves from `previous`.
    pub(crate) fn next_history(&self, previous: &[Vec<i64>], ids: &[Vec<i64>]) -> Vec<Vec<i64>> {
        let context = self.hash.ngram_size - 1;
        ids.iter()
            .zip(previous)
            .map(|(row_ids, prev)| {
                let mut history = prev.clone();
                history.extend_from_slice(row_ids);
                history[history.len() - context..].to_vec()
            })
            .collect()
    }

    /// The n-gram table rows a forward over `ids` gathers from `previous`.
    pub(crate) fn table_rows(&self, previous: &[Vec<i64>], ids: &[Vec<i64>]) -> Vec<i64> {
        let rows = ids.first().map_or(0, Vec::len);
        let mut all = Vec::new();
        for (row_ids, prev) in ids.iter().zip(previous) {
            let mut history = prev.clone();
            history.extend_from_slice(row_ids);
            all.extend(self.hash.row_ids(&history, rows));
        }
        all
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
        let next = self.next_history(&previous, ids);
        cache.history = Some(next);
        let emb = if let Some(embedded) = cache.embedded.take() {
            embedded
        } else {
            table.gather(&self.table_rows(&previous, ids))?
        };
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
        if crate::ple_fast::production_enabled() && cache.captured.is_none() {
            if let Some(out) = self.fast_production(&emb, hidden, cache)? {
                return Ok(out);
            }
        }
        if Fused::PleFast.enabled() {
            if let Some(out) = self.fast(&emb, hidden, cache)? {
                return Ok(out);
            }
        }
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

    /// Production's fused PLE norm and gate, followed by the stock short conv,
    /// or `None` for a geometry the fused launch does not serve.
    fn fast(&self, emb: &Array, hidden: &Array, cache: &mut PleCache) -> Result<Option<Array>> {
        if hidden.ndim() != 3 || hidden.dtype() != Dtype::Bfloat16 || self.hidden != 2048 {
            return Ok(None);
        }
        let shape = hidden.shape();
        let (batch, rows) = (shape[0], shape[1]);
        if !(1..=16).contains(&batch) || !(1..=16).contains(&rows) {
            return Ok(None);
        }
        let key = self.key_proj.forward(emb)?;
        let value = self.value_proj.forward(emb)?;
        let Some(got) = crate::ple_fast::post_gather(
            &key,
            &value,
            hidden,
            &self.norm_key.weight,
            &self.norm_query.weight,
            &self.norm_conv.weight,
            self.hc_count,
            self.hidden,
            self.norm_key.eps,
        )?
        else {
            return Ok(None);
        };
        let conv = self.short_conv(&got.normed, cache)?;
        Ok(Some(hidden.add(got.gated.add(&conv)?)?))
    }

    /// Production's two-launch PLE fast path: its float32 gate and its fused
    /// dilated conv, silu and attention-gate add. Only used when the forward
    /// is not capturing, as Python's fast path is.
    fn fast_production(
        &self,
        emb: &Array,
        hidden: &Array,
        cache: &mut PleCache,
    ) -> Result<Option<Array>> {
        if hidden.ndim() != 3 || hidden.dtype() != Dtype::Bfloat16 || self.hidden != 2048 {
            return Ok(None);
        }
        let shape = hidden.shape();
        let (batch, rows) = (shape[0], shape[1]);
        if !(1..=16).contains(&batch) || !(1..=16).contains(&rows) {
            return Ok(None);
        }
        let key = self.key_proj.forward(emb)?;
        let value = self.value_proj.forward(emb)?;
        let Some(got) = crate::ple_fast::production_post_gather(
            &key,
            &value,
            hidden,
            &self.norm_key.weight,
            &self.norm_query.weight,
            &self.norm_conv.weight,
            self.hc_count,
            self.hidden,
            self.norm_key.eps,
        )?
        else {
            return Ok(None);
        };
        let kernel = self.conv_state_len / self.conv_dilation + 1;
        let Some(conv) = crate::ple_fast::conv_silu_add(
            &got.normed,
            &value,
            &got.gate_sig,
            cache.conv.as_ref(),
            &self.conv_weight,
            self.hc_count,
            self.hidden,
            kernel,
            self.conv_dilation,
        )?
        else {
            return Ok(None);
        };
        cache.conv = Some(conv.new_state);
        Ok(Some(hidden.add(&conv.out)?))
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

#[doc(hidden)]
pub mod bench;

#[cfg(test)]
mod tests {
    use super::{NgramHash, NgramTable, PleCache};
    use mtplx_mlx::mlx_rs::ops::arange;
    use mtplx_mlx::mlx_rs::{Array, Dtype};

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

    /// A stand-in for `ngram-table.safetensors`: 3 rows of 64 values at 4
    /// bits in groups of 32, in a fresh directory named for `test`, with each
    /// tensor stored in the type named. Value `j` of row `r` quantizes to
    /// `(r + j) % 16`; group `g` of row `r` has scale 0.5 when `r + g` is
    /// even and 1 when odd, and bias `r / 4 - 1`. A weight not stored as U32
    /// gets two zero bytes a word.
    fn write_table(
        test: &str,
        weight: &str,
        scales: &str,
        biases: &str,
    ) -> crate::Result<std::path::PathBuf> {
        let dir = std::env::temp_dir().join(format!("mtplx-ple-{}-{test}", std::process::id()));
        let io = |source: std::io::Error| crate::Error::Io {
            path: dir.display().to_string(),
            source,
        };
        let two_bytes = |dtype: &str, value: f32| -> [u8; 2] {
            if dtype == "F16" {
                half::f16::from_f32(value).to_bits().to_le_bytes()
            } else {
                half::bf16::from_f32(value).to_bits().to_le_bytes()
            }
        };
        let (mut weight_bytes, mut scale_bytes, mut bias_bytes) =
            (Vec::new(), Vec::new(), Vec::new());
        for r in 0_u8..3 {
            for word in 0_u8..8 {
                if weight == "U32" {
                    let packed = (0_u8..8).fold(0_u32, |packed, k| {
                        packed | (u32::from((r + word * 8 + k) % 16) << (4 * k))
                    });
                    weight_bytes.extend_from_slice(&packed.to_le_bytes());
                } else {
                    weight_bytes.extend_from_slice(&[0, 0]);
                }
            }
            for g in 0_u8..2 {
                scale_bytes.extend_from_slice(&two_bytes(scales, group_scale(r, g)));
                bias_bytes.extend_from_slice(&two_bytes(biases, row_bias(r)));
            }
        }
        let (w, s, b) = (weight_bytes.len(), scale_bytes.len(), bias_bytes.len());
        let header = serde_json::json!({
            "__metadata__": {"dim": "64", "ngram_group_size": "32", "ngram_bits": "4", "rows": "3"},
            "ngram.weight": {"dtype": weight, "shape": [3, 8], "data_offsets": [0, w]},
            "ngram.scales": {"dtype": scales, "shape": [3, 2], "data_offsets": [w, w + s]},
            "ngram.biases": {"dtype": biases, "shape": [3, 2], "data_offsets": [w + s, w + s + b]},
        })
        .to_string();
        let mut file = u64::try_from(header.len())
            .map_err(|_| crate::Error::Config("header length".into()))?
            .to_le_bytes()
            .to_vec();
        file.extend_from_slice(header.as_bytes());
        file.extend(
            weight_bytes
                .into_iter()
                .chain(scale_bytes)
                .chain(bias_bytes),
        );
        std::fs::create_dir_all(&dir).map_err(io)?;
        std::fs::write(dir.join("ngram-table.safetensors"), file).map_err(io)?;
        Ok(dir)
    }

    /// The scale of group `g` of row `r` in [`write_table`]'s table.
    fn group_scale(r: u8, g: u8) -> f32 {
        if (r + g).is_multiple_of(2) { 0.5 } else { 1.0 }
    }

    /// The bias of row `r` in [`write_table`]'s table.
    fn row_bias(r: u8) -> f32 {
        0.25 * f32::from(r) - 1.0
    }

    /// The dequantized values of [`write_table`]'s rows `rows`, in order.
    fn table_values(rows: &[u8]) -> Vec<f32> {
        rows.iter()
            .flat_map(|&r| {
                (0_u8..64)
                    .map(move |j| f32::from((r + j) % 16) * group_scale(r, j / 32) + row_bias(r))
            })
            .collect()
    }

    fn host_f32(array: &Array) -> crate::Result<Vec<f32>> {
        let floats = array.as_dtype(Dtype::Float32)?;
        floats.eval()?;
        Ok(floats.as_slice::<f32>().to_vec())
    }

    /// A pack's table (BF16 scales and biases) gathers in BF16 and its FP16
    /// sibling's (F16) in F16, both to the values their rows quantize.
    #[test]
    fn a_table_gathers_in_the_type_its_scales_are_stored_in() -> crate::Result<()> {
        for (dtype, want) in [("BF16", Dtype::Bfloat16), ("F16", Dtype::Float16)] {
            let dir = write_table(&format!("gather-{dtype}"), "U32", dtype, dtype)?;
            let rows = NgramTable::open(&dir).and_then(|table| table.gather(&[2, 0, 1]));
            std::fs::remove_dir_all(&dir).ok();
            let rows = rows?;
            assert_eq!(rows.dtype(), want, "{dtype}");
            assert_eq!(rows.shape(), &[3, 64], "{dtype}");
            assert_eq!(host_f32(&rows)?, table_values(&[2, 0, 1]), "{dtype}");
        }
        Ok(())
    }

    /// A table is refused when its scales and biases differ in type, when
    /// its weight is not packed U32, or for a type it has no reader for,
    /// which the refusal names.
    #[test]
    fn a_table_of_mixed_unpacked_or_unknown_types_is_refused() -> crate::Result<()> {
        for (case, weight, scales, biases, names) in [
            (
                "f16-bf16",
                "U32",
                "F16",
                "BF16",
                "scales in F16 and biases in BF16",
            ),
            (
                "bf16-f16",
                "U32",
                "BF16",
                "F16",
                "scales in BF16 and biases in F16",
            ),
            ("unpacked", "F16", "F16", "F16", "ngram.weight: dtype F16"),
            ("f32", "U32", "F32", "F32", "ngram.scales: dtype F32"),
        ] {
            let dir = write_table(case, weight, scales, biases)?;
            let opened = NgramTable::open(&dir);
            std::fs::remove_dir_all(&dir).ok();
            match opened {
                Err(crate::Error::Config(message)) => {
                    assert!(message.contains(names), "{case}: {message}");
                }
                Err(other) => panic!("{case}: {other}"),
                Ok(_) => panic!("{case}: opened"),
            }
        }
        Ok(())
    }

    /// Page runs cover the pages of their byte ranges, merged where
    /// consecutive and in order; a zero length covers nothing.
    #[test]
    fn page_runs_merge_pages_in_order() {
        assert_eq!(
            super::page_runs([(10, 64), (16_380, 8), (40_000, 8)], 16_384),
            vec![(0, 49_152)]
        );
        assert_eq!(super::page_runs([(0, 40_000)], 16_384), vec![(0, 49_152)]);
        assert_eq!(
            super::page_runs([(16_000, 40_000)], 16_384),
            vec![(0, 65_536)]
        );
        assert_eq!(
            super::page_runs([(81_930, 8), (0, 8), (0, 0)], 16_384),
            vec![(0, 16_384), (81_920, 16_384)]
        );
        assert_eq!(
            super::page_runs([(100, 8), (200, 8)], 16_384),
            vec![(0, 16_384)]
        );
        assert!(super::page_runs(std::iter::empty(), 16_384).is_empty());
    }

    /// A prefetch reads only rows inside the table: ids outside it are
    /// skipped, and the rows it names are the table's own page runs.
    #[test]
    fn a_prefetch_reads_only_rows_inside_the_table() -> crate::Result<()> {
        let dir = write_table("prefetch", "U32", "BF16", "BF16")?;
        let outcome = NgramTable::open(&dir).map(|table| {
            assert!(table.row_runs(&[-1, 3]).is_empty());
            let runs = table.row_runs(&[0, 2, -1, 3, 1]);
            assert_eq!(runs, table.row_runs(&[0, 1, 2]));
            assert!(!runs.is_empty());
            assert_eq!(super::advise_runs(&table.map, &runs), runs.len());
            assert_eq!(table.advise(&[0, 2, -1, 3, 1]), runs.len());
            assert_eq!(table.advise(&[-1, 3]), 0);
            table.prefetch(&[0, 1, 2]);
        });
        std::fs::remove_dir_all(&dir).ok();
        outcome
    }

    /// A chunk's row ids are those of the forward's history: the last
    /// `ngram_size - 1` tokens before it, `eos`-padded at the start of a
    /// sequence.
    #[test]
    fn chunk_row_ids_match_the_forward_history() {
        let h = hash();
        let chunk = [5, 9, 7, 8];
        let cases: [&[i64]; 6] = [&[], &[4], &[4, 6], &[1, 2, 3, 4, 6], &[4, 9, 6], &[9]];
        for before in cases {
            let mut full = vec![h.eos; h.ngram_size - 1];
            full.extend_from_slice(before);
            full.extend_from_slice(&chunk);
            assert_eq!(
                h.chunk_row_ids(before, &chunk),
                h.row_ids(&full, chunk.len())
            );
        }
    }
}
