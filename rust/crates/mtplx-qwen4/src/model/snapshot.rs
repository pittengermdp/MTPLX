//! Snapshots of a [`Cache`] for the session bank.
//!
//! A restored lane must give the tokens a cold prefill of its prompt gives,
//! bit for bit. MLX computes each row of a forward with bits that depend on
//! the forward's width, so a lane resumes only where the cold prefill also
//! ends a forward, and the state it resumes from is the state that forward
//! leaves:
//!
//! - the recurrent state (GDN conv tail and delta-rule state, PLE conv tail
//!   and id history) right after it: a [`Checkpoint`], taken while the lane
//!   prefills. MLX arrays are values and every forward replaces them, so a
//!   checkpoint holds handles and copies nothing;
//! - the positional state (attention keys and values, the QSA indexer's raw
//!   keys and pooled blocks): rows below a position never change once
//!   written, so one [`Positional`] taken at the end of a turn serves every
//!   checkpoint of that turn. [`Model::restore_cache`] copies the rows into
//!   buffers laid out as the cold prefill's growth leaves them, so the
//!   forwards after a restore read operands of the same shapes and strides.

use std::collections::BTreeMap;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, TryIndexUpdateOp, UpdateMode};
use mtplx_mlx::mlx_rs::ops::zeros_dtype;

use super::{Cache, LayerCache, Model};
use crate::attention::{KV_STEP, KvCache};
use crate::gdn::GdnCache;
use crate::kv_int8::Mirror;
use crate::mtp::MtpCache;
use crate::ple::PleCache;
use crate::qsa::QsaCache;
use crate::{Error, Result};

/// One array of a snapshot, by name, for the SSD tier.
pub struct NamedArray {
    /// Where the array goes back (`L3.keys`, `L0.gdn_state`, ...).
    pub name: String,
    /// Its value.
    pub array: Array,
    /// The axis that runs along token positions, for arrays that grow with
    /// the context (stored in blocks along it, so turns share them).
    pub token_axis: Option<usize>,
}

/// The recurrent state of every layer right after a forward that ended at
/// [`Checkpoint::position`].
#[derive(Clone)]
pub struct Checkpoint {
    position: i32,
    layers: Vec<RecurrentLayer>,
}

#[derive(Clone, Default)]
struct RecurrentLayer {
    gdn_conv: Option<Array>,
    gdn_state: Option<Array>,
    ple_conv: Option<Array>,
    ple_history: Option<Vec<Vec<i64>>>,
}

/// Handles to the positional buffers of every layer (or of the MTP head's
/// one layer), valid below [`Positional::offset`].
#[derive(Clone)]
pub struct Positional {
    offset: i32,
    layers: Vec<PositionalLayer>,
}

#[derive(Clone, Default)]
struct PositionalLayer {
    keys: Option<Array>,
    values: Option<Array>,
    qsa_raw: Option<Array>,
    qsa_pooled: Option<Array>,
    qsa_pooled_len: i32,
}

impl Checkpoint {
    /// The position the checkpoint resumes at: tokens before it are in the
    /// state.
    #[must_use]
    pub fn position(&self) -> i32 {
        self.position
    }

    /// Bytes of the arrays it holds (and of its id histories).
    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| {
                [&layer.gdn_conv, &layer.gdn_state, &layer.ple_conv]
                    .into_iter()
                    .flatten()
                    .map(Array::nbytes)
                    .sum::<usize>()
                    + layer
                        .ple_history
                        .iter()
                        .flatten()
                        .map(|row| row.len() * size_of::<i64>())
                        .sum::<usize>()
            })
            .sum()
    }

    /// Every array, by name, for the SSD tier; id histories as `int64`
    /// arrays `[rows, ngram - 1]`.
    ///
    /// # Errors
    ///
    /// Fails for id histories of unequal lengths.
    pub fn arrays(&self) -> Result<Vec<NamedArray>> {
        let mut out = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let named = [
                ("gdn_conv", &layer.gdn_conv),
                ("gdn_state", &layer.gdn_state),
                ("ple_conv", &layer.ple_conv),
            ];
            for (field, array) in named {
                if let Some(array) = array {
                    out.push(NamedArray {
                        name: format!("L{index}.{field}"),
                        array: array.clone(),
                        token_axis: None,
                    });
                }
            }
            if let Some(history) = &layer.ple_history {
                out.push(NamedArray {
                    name: format!("L{index}.ple_history"),
                    array: history_array(history)?,
                    token_axis: None,
                });
            }
        }
        Ok(out)
    }

    /// The checkpoint at `position` of a model with `layers` layers from the
    /// arrays [`Checkpoint::arrays`] gave.
    ///
    /// # Errors
    ///
    /// Fails for a name that is not a checkpoint array of such a model, or an
    /// id history that is not a `[rows, n]` `int64` array.
    pub fn from_arrays(
        position: i32,
        layers: usize,
        arrays: BTreeMap<String, Array>,
    ) -> Result<Self> {
        let mut out = vec![RecurrentLayer::default(); layers];
        for (name, array) in arrays {
            let (index, field) = layer_field(&name, layers)?;
            let layer = &mut out[index];
            match field {
                "gdn_conv" => layer.gdn_conv = Some(array),
                "gdn_state" => layer.gdn_state = Some(array),
                "ple_conv" => layer.ple_conv = Some(array),
                "ple_history" => layer.ple_history = Some(history_rows(&array)?),
                _ => return Err(Error::Config(format!("{name}: not a checkpoint array"))),
            }
        }
        Ok(Self {
            position,
            layers: out,
        })
    }
}

impl Positional {
    /// Tokens the buffers hold: a restore resumes at most here.
    #[must_use]
    pub fn offset(&self) -> i32 {
        self.offset
    }

    /// Bytes of the buffers it holds (whole buffers, capacity included).
    #[must_use]
    pub fn nbytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|layer| {
                [
                    &layer.keys,
                    &layer.values,
                    &layer.qsa_raw,
                    &layer.qsa_pooled,
                ]
            })
            .flatten()
            .map(Array::nbytes)
            .sum()
    }

    /// The rows below `rows` of every buffer, by name, for the SSD tier (the
    /// pooled QSA blocks below `rows / ratio`), each with its token axis.
    ///
    /// # Errors
    ///
    /// Fails for `rows` past [`Positional::offset`] or a ratio below 1.
    pub fn arrays(&self, rows: i32, ratio: i32) -> Result<Vec<NamedArray>> {
        if rows > self.offset || rows < 0 || ratio < 1 {
            return Err(Error::Config(format!(
                "rows {rows} of a snapshot of {} tokens (ratio {ratio})",
                self.offset
            )));
        }
        let mut out = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let named = [
                ("keys", &layer.keys, 2, rows),
                ("values", &layer.values, 2, rows),
                ("qsa_raw", &layer.qsa_raw, 1, rows),
                ("qsa_pooled", &layer.qsa_pooled, 1, rows / ratio),
            ];
            for (field, array, axis, keep) in named {
                if let Some(array) = array {
                    out.push(NamedArray {
                        name: format!("L{index}.{field}"),
                        array: leading_rows(array, axis, keep),
                        token_axis: Some(axis),
                    });
                }
            }
        }
        Ok(out)
    }

    /// The snapshot of `rows` tokens of a model (or head) with `layers`
    /// layers from the arrays [`Positional::arrays`] gave.
    ///
    /// # Errors
    ///
    /// Fails for a name that is not a positional array of such a model.
    pub fn from_arrays(rows: i32, layers: usize, arrays: BTreeMap<String, Array>) -> Result<Self> {
        let mut out = vec![PositionalLayer::default(); layers];
        for (name, array) in arrays {
            let (index, field) = layer_field(&name, layers)?;
            let layer = &mut out[index];
            match field {
                "keys" => layer.keys = Some(array),
                "values" => layer.values = Some(array),
                "qsa_raw" => layer.qsa_raw = Some(array),
                "qsa_pooled" => {
                    layer.qsa_pooled_len = array.shape()[1];
                    layer.qsa_pooled = Some(array);
                }
                _ => return Err(Error::Config(format!("{name}: not a positional array"))),
            }
        }
        Ok(Self {
            offset: rows,
            layers: out,
        })
    }
}

impl PositionalLayer {
    fn of(kv: &KvCache) -> Self {
        let (qsa_raw, qsa_pooled, qsa_pooled_len) = kv.qsa.buffers();
        Self {
            keys: kv.keys.clone(),
            values: kv.values.clone(),
            qsa_raw: qsa_raw.cloned(),
            qsa_pooled: qsa_pooled.cloned(),
            qsa_pooled_len,
        }
    }

    /// The layer's attention cache over the same buffers at `offset` (no
    /// copy; the first write copies a shared buffer).
    fn shared_kv(&self, offset: i32) -> KvCache {
        KvCache {
            keys: self.keys.clone(),
            values: self.values.clone(),
            offset: if self.keys.is_some() { offset } else { 0 },
            qsa: QsaCache::from_buffers(
                self.qsa_raw.clone(),
                self.qsa_pooled.clone(),
                self.qsa_pooled_len,
            ),
            int8: Mirror::new(),
            vision: None,
            ..Default::default()
        }
    }

    /// The layer's attention cache after a cold prefill in forwards ending at
    /// each of `forward_ends`, its rows copied from these buffers.
    fn rebuilt_kv(&self, forward_ends: &[i32], ratio: i32) -> Result<KvCache> {
        let (Some(keys), Some(values)) = (&self.keys, &self.values) else {
            return Ok(KvCache::default());
        };
        let position = forward_ends.last().copied().unwrap_or(0);
        let capacity = kv_capacity(forward_ends);
        let rebuilt = |buffer: &Array| -> Result<Array> {
            let shape = buffer.shape();
            Ok(
                zeros_dtype(&[shape[0], shape[1], capacity, shape[3]], buffer.dtype())?
                    .try_index_update(
                        (.., .., ..position, ..),
                        &buffer.index((.., .., ..position, ..)),
                        UpdateMode::Replace,
                    )?,
            )
        };
        let qsa = match (&self.qsa_raw, &self.qsa_pooled) {
            (Some(raw), Some(pooled)) => QsaCache::rebuilt(raw, pooled, forward_ends, ratio)?,
            _ => QsaCache::default(),
        };
        Ok(KvCache {
            keys: Some(rebuilt(keys)?),
            values: Some(rebuilt(values)?),
            offset: position,
            qsa,
            int8: Mirror::new(),
            vision: None,
            ..Default::default()
        })
    }
}

impl Cache {
    /// The recurrent state now, for a restore at [`Cache::offset`]: take it
    /// right after a prefill forward.
    ///
    /// # Errors
    ///
    /// Fails while the cache captures a verify's rows (its state then is not
    /// the state of a finished forward).
    pub fn checkpoint(&self) -> Result<Checkpoint> {
        if self
            .layers
            .iter()
            .any(|layer| layer.gdn.capture || layer.ple.capture)
        {
            return Err(Error::Config(
                "a checkpoint of a cache that captures a verify".into(),
            ));
        }
        Ok(Checkpoint {
            position: self.offset(),
            layers: self
                .layers
                .iter()
                .map(|layer| RecurrentLayer {
                    gdn_conv: layer.gdn.conv.clone(),
                    gdn_state: layer.gdn.state.clone(),
                    ple_conv: layer.ple.conv.clone(),
                    ple_history: layer.ple.history.clone(),
                })
                .collect(),
        })
    }

    /// Handles to the positional buffers now.
    #[must_use]
    pub fn positional(&self) -> Positional {
        Positional {
            offset: self.offset(),
            layers: self
                .layers
                .iter()
                .map(|layer| PositionalLayer::of(&layer.kv))
                .collect(),
        }
    }
}

impl MtpCache {
    /// Handles to the head's attention buffers now.
    #[must_use]
    pub fn positional(&self) -> Positional {
        Positional {
            offset: self.offset(),
            layers: vec![PositionalLayer::of(self.layer.kv())],
        }
    }

    /// A head cache over the buffers of `positional`, holding its first
    /// `offset` rows. The head only drafts, so its layout need not follow a
    /// cold run's.
    ///
    /// # Errors
    ///
    /// Fails for a snapshot that is not a head's (one layer) or an `offset`
    /// past it.
    pub fn from_positional(positional: &Positional, offset: i32) -> Result<Self> {
        let [layer] = positional.layers.as_slice() else {
            return Err(Error::Config(format!(
                "a head snapshot of {} layers",
                positional.layers.len()
            )));
        };
        if offset > positional.offset || offset < 0 {
            return Err(Error::Config(format!(
                "a head restore at {offset} of a snapshot of {} rows",
                positional.offset
            )));
        }
        let mut cache = Self::default();
        *cache.layer.kv_mut() = layer.shared_kv(offset);
        Ok(cache)
    }
}

impl Model {
    /// The cache a cold prefill leaves after forwards ending at each of
    /// `forward_ends` (ascending; the last is `checkpoint`'s position): the
    /// recurrent state of `checkpoint`, and the positional rows below it of
    /// `positional`, from a run over the same tokens, in buffers laid out as
    /// those forwards' writes lay them out.
    ///
    /// # Errors
    ///
    /// Fails for forward ends that are not ascending or do not end at the
    /// checkpoint, a checkpoint past the positional snapshot, snapshots of
    /// another model, or when MLX fails.
    pub fn restore_cache(
        &self,
        checkpoint: &Checkpoint,
        positional: &Positional,
        forward_ends: &[i32],
    ) -> Result<Cache> {
        let position = checkpoint.position;
        let ascending = forward_ends.windows(2).all(|pair| pair[0] < pair[1]);
        if !ascending
            || forward_ends.first().is_none_or(|&first| first <= 0)
            || forward_ends.last() != Some(&position)
        {
            return Err(Error::Config(format!(
                "forward ends {forward_ends:?} for a checkpoint at {position}"
            )));
        }
        if position > positional.offset {
            return Err(Error::Config(format!(
                "a checkpoint at {position} past a snapshot of {} tokens",
                positional.offset
            )));
        }
        let layers = self.layers.len();
        if checkpoint.layers.len() != layers || positional.layers.len() != layers {
            return Err(Error::Config(format!(
                "snapshots of {} and {} layers for a model of {layers}",
                checkpoint.layers.len(),
                positional.layers.len()
            )));
        }
        let ratio = self.config.text.indexer_compress_ratio;
        let restored = checkpoint
            .layers
            .iter()
            .zip(&positional.layers)
            .map(|(recurrent, rows)| -> Result<LayerCache> {
                let mut gdn = GdnCache::default();
                gdn.conv.clone_from(&recurrent.gdn_conv);
                gdn.state.clone_from(&recurrent.gdn_state);
                let mut ple = PleCache::default();
                ple.conv.clone_from(&recurrent.ple_conv);
                ple.history.clone_from(&recurrent.ple_history);
                Ok(LayerCache {
                    gdn,
                    kv: rows.rebuilt_kv(forward_ends, ratio)?,
                    ple,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Cache {
            layers: restored,
            vision: None,
            fixed_dense: false,
        })
    }
}

/// The capacity of a KV buffer after forwards ending at each of
/// `forward_ends`, grown as [`KvCache::update_and_fetch`] grows it.
fn kv_capacity(forward_ends: &[i32]) -> i32 {
    let mut previous = 0;
    let mut capacity: Option<i32> = None;
    for &end in forward_ends {
        let rows = end - previous;
        if capacity.is_none_or(|current| end > current) {
            let grown = ((KV_STEP + rows - 1) / KV_STEP) * KV_STEP;
            capacity = Some(match capacity {
                Some(_) if previous % KV_STEP != 0 => previous + grown,
                Some(current) => current + grown,
                None => grown,
            });
        }
        previous = end;
    }
    capacity.unwrap_or(0)
}

/// The first `rows` entries of `array` along `axis` (2 or 1).
fn leading_rows(array: &Array, axis: usize, rows: i32) -> Array {
    if axis == 2 {
        array.index((.., .., ..rows, ..))
    } else {
        array.index((.., ..rows, ..))
    }
}

/// `L{index}.{field}` split, the index below `layers`.
fn layer_field(name: &str, layers: usize) -> Result<(usize, &str)> {
    let parsed = name
        .strip_prefix('L')
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(index, field)| Some((index.parse::<usize>().ok()?, field)));
    match parsed {
        Some((index, field)) if index < layers => Ok((index, field)),
        _ => Err(Error::Config(format!(
            "{name}: not an array of a {layers}-layer snapshot"
        ))),
    }
}

/// Id histories as one `int64` array `[rows, n]`.
fn history_array(history: &[Vec<i64>]) -> Result<Array> {
    let width = history.first().map_or(0, Vec::len);
    if history.iter().any(|row| row.len() != width) {
        return Err(Error::Config("id histories of unequal lengths".into()));
    }
    let flat: Vec<i64> = history.iter().flatten().copied().collect();
    let rows = i32::try_from(history.len())
        .map_err(|_| Error::Config(format!("{} id histories", history.len())))?;
    let width = i32::try_from(width).map_err(|_| Error::Config(format!("id history {width}")))?;
    Ok(Array::from_slice(&flat, &[rows, width]))
}

/// The rows of an `int64` id-history array `[rows, n]`.
fn history_rows(array: &Array) -> Result<Vec<Vec<i64>>> {
    let shape = array.shape();
    let [rows, width] = shape else {
        return Err(Error::Config(format!("an id history of shape {shape:?}")));
    };
    let rows = usize::try_from(*rows).map_err(|_| Error::Config("id history rows".into()))?;
    let width = usize::try_from(*width).map_err(|_| Error::Config("id history width".into()))?;
    let values: &[i64] = array
        .try_as_slice()
        .map_err(|error| Error::Config(format!("an id history that is not int64: {error}")))?;
    if width == 0 {
        return Ok(vec![Vec::new(); rows]);
    }
    Ok(values.chunks(width).map(<[i64]>::to_vec).collect())
}

#[cfg(test)]
mod tests {
    use mtplx_mlx::mlx_rs::Dtype;

    use super::*;
    use crate::qsa::tests::bf16_normal;

    fn rows(count: i32, seed: u64) -> Result<Array> {
        bf16_normal(&[1, 2, count, 8], seed)
    }

    fn host(array: &Array) -> Vec<f32> {
        array
            .as_dtype(Dtype::Float32)
            .map_or_else(|_| Vec::new(), |values| values.as_slice::<f32>().to_vec())
    }

    #[test]
    fn kv_capacity_follows_update_and_fetch() -> Result<()> {
        for ends in [
            vec![2048],
            vec![2048, 4096],
            vec![2048, 4096, 4100],
            vec![300],
            vec![300, 301],
            vec![300, 600, 700],
        ] {
            let data = rows(*ends.last().unwrap_or(&1), 1)?;
            let mut kv = KvCache::default();
            let mut start = 0;
            for &end in &ends {
                let chunk = data.index((.., .., start..end, ..));
                kv.update_and_fetch(&chunk, &chunk)?;
                start = end;
            }
            let buffer = kv.keys.as_ref().map(|keys| keys.shape()[2]);
            assert_eq!(buffer, Some(kv_capacity(&ends)), "forward ends {ends:?}");
        }
        Ok(())
    }

    #[test]
    fn a_rebuilt_kv_equals_the_cold_prefills() -> Result<()> {
        let data = rows(900, 2)?;
        let write = |kv: &mut KvCache, ends: &[i32]| -> Result<()> {
            let mut start = kv.offset;
            for &end in ends {
                let chunk = data.index((.., .., start..end, ..));
                kv.update_and_fetch(&chunk, &chunk)?;
                start = end;
            }
            Ok(())
        };
        // The cold prefill of a prompt that stops at 600.
        let mut cold = KvCache::default();
        write(&mut cold, &[300, 600])?;
        // A longer turn: the same forwards, then more rows one at a time.
        let mut turn = KvCache::default();
        write(&mut turn, &[300, 600, 601, 602, 900])?;
        let layer = PositionalLayer::of(&turn);
        let rebuilt = layer.rebuilt_kv(&[300, 600], 4)?;
        assert_eq!(rebuilt.offset, 600);
        let (cold_keys, rebuilt_keys) = (
            cold.keys.as_ref().ok_or(Error::Config("cold".into()))?,
            rebuilt
                .keys
                .as_ref()
                .ok_or(Error::Config("rebuilt".into()))?,
        );
        cold_keys.eval()?;
        rebuilt_keys.eval()?;
        assert_eq!(cold_keys.shape(), rebuilt_keys.shape());
        assert_eq!(cold_keys.strides(), rebuilt_keys.strides());
        assert_eq!(host(cold_keys), host(rebuilt_keys));
        Ok(())
    }

    #[test]
    fn a_shared_head_cache_keeps_the_rows_it_was_given() -> Result<()> {
        let data = rows(40, 3)?;
        let mut head = MtpCache::default();
        head.layer.kv_mut().update_and_fetch(&data, &data)?;
        let snapshot = head.positional();
        let restored = MtpCache::from_positional(&snapshot, 30)?;
        assert_eq!(restored.offset(), 30);
        assert!(MtpCache::from_positional(&snapshot, 41).is_err());
        Ok(())
    }

    #[test]
    fn named_arrays_round_trip() -> Result<()> {
        let data = rows(20, 4)?;
        let mut kv = KvCache::default();
        kv.update_and_fetch(&data, &data)?;
        let positional = Positional {
            offset: 20,
            layers: vec![PositionalLayer::default(), PositionalLayer::of(&kv)],
        };
        let named = positional.arrays(16, 4)?;
        let fields: Vec<&str> = named.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(fields, ["L1.keys", "L1.values"]);
        assert_eq!(named[0].array.shape(), [1, 2, 16, 8]);
        assert_eq!(named[0].token_axis, Some(2));
        let back = Positional::from_arrays(
            16,
            2,
            named.into_iter().map(|n| (n.name, n.array)).collect(),
        )?;
        assert_eq!(back.offset(), 16);
        assert!(back.layers[0].keys.is_none());

        let checkpoint = Checkpoint {
            position: 16,
            layers: vec![RecurrentLayer {
                gdn_conv: Some(data.index((.., .., ..3, ..))),
                gdn_state: None,
                ple_conv: None,
                ple_history: Some(vec![vec![5, 6, 7]]),
            }],
        };
        let named = checkpoint.arrays()?;
        let back = Checkpoint::from_arrays(
            16,
            1,
            named.into_iter().map(|n| (n.name, n.array)).collect(),
        )?;
        assert_eq!(back.position(), 16);
        assert_eq!(back.layers[0].ple_history, Some(vec![vec![5, 6, 7]]));
        assert!(back.layers[0].gdn_conv.is_some());
        assert!(
            Checkpoint::from_arrays(16, 1, BTreeMap::from([("L1.gdn_conv".to_owned(), data)]))
                .is_err()
        );
        Ok(())
    }
}
