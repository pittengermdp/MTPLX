//! Whole-verify launch replay for a fixed-capacity dense verify.
//!
//! A short request whose prompt and generation stay inside the dense QSA
//! budget reserves its attention KV buffers once (the 1,024-row dense bucket),
//! skips the indexer for the rest of its verify rounds, and runs every verify
//! as one recorded program on the native executor's queue. The positions,
//! live key counts and gathered n-gram rows are inputs, so the same program
//! serves the whole request.
//!
//! The site serves sampled block verifies and, under
//! `MTPLX_RS_PRODUCTION_VERIFY=1` (the production verify scope), greedy block
//! verifies too: greedy rows are free while quantized projections are
//! row-stable, so [`Kind`] carries that mode. Rows-gather fixed banks are not
//! served yet; the dense kernel's live-key input is the bucket's limit.

use std::sync::OnceLock;

use mtplx_mlx::{QuantizedRowStable, QuantizedRows, RowStable};
use mtplx_mlx::mlx_rs::Array;
use mtplx_replay::{Recorder, Report, Site};

use super::{Cache, Caches, LayerCache, Mixer, Model};
use crate::FreeRows;
use crate::attention::KvCache;
use crate::gdn::GdnCache;
use crate::ple::PleCache;
use crate::{Error, Result};

const SWITCH: &str = "MTPLX_RS_WHOLE_VERIFY";
static SWITCHED: OnceLock<bool> = OnceLock::new();
const FIXED_SWITCH: &str = "MTPLX_RS_FIXED_DENSE";
static FIXED_SWITCHED: OnceLock<bool> = OnceLock::new();
const TRACE: &str = "MTPLX_RS_WHOLE_VERIFY_TRACE";
static TRACED: OnceLock<bool> = OnceLock::new();

/// Whether whole-verify replay is enabled.
pub(super) fn enabled() -> bool {
    *SWITCHED
        .get_or_init(|| crate::recurrence::switch_on(std::env::var(SWITCH).ok().as_deref(), false))
}

/// Whether a fixed-capacity dense verify may be admitted, with or without the
/// whole-program replay.
pub(super) fn fixed_requested() -> bool {
    *FIXED_SWITCHED.get_or_init(|| {
        enabled()
            || crate::recurrence::switch_on(std::env::var(FIXED_SWITCH).ok().as_deref(), false)
    })
}

fn traced() -> bool {
    *TRACED
        .get_or_init(|| crate::recurrence::switch_on(std::env::var(TRACE).ok().as_deref(), false))
}

/// What a whole-verify program depends on beside its inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Kind {
    rows: i32,
    q8: bool,
    free_rows: bool,
    /// Greedy verify under production's narrower row-stability scope keeps
    /// quantized projections row-stable; a sampled verify leaves every lane
    /// free. The launch list differs, so the same rows are another kind.
    quantized: Option<QuantizedRows>,
    capture: bool,
    taps: u64,
    layout: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Ple,
    Gdn,
    Attention,
}

/// One model's whole-verify site.
pub(super) struct WholeVerify {
    site: Site<Kind>,
}

impl WholeVerify {
    pub(super) fn new(recorder: Recorder) -> Self {
        Self {
            site: Site::new_native(recorder, "whole verify"),
        }
    }

    pub(super) fn report(&self, report: &mut Report) {
        self.site.report(report);
    }

    /// One verify whose fixed cache is ready, or `None` when the plain path
    /// must build it.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot take the replay. A verify that cannot be
    /// recorded is not an error: the caller falls back to the plain path.
    pub(super) fn forward(
        &self,
        model: &Model,
        ids: &[Vec<i64>],
        cache: &mut Cache,
        logits_keep: Option<i32>,
        tap_layers: &[usize],
    ) -> Result<Option<(Option<Array>, Array)>> {
        if !cache.fixed_dense() {
            return Ok(None);
        }
        let [row] = ids else {
            return Ok(None);
        };
        let rows = i32::try_from(row.len()).map_err(|_| Error::Config("a verify width".into()))?;
        if !(1..=16).contains(&rows) || logits_keep != Some(rows) {
            return Ok(None);
        }
        let start = cache.offset();
        let position = Array::from_slice(&[start], &[1]);
        model.set_fixed_dense_position_array(cache, &position);
        if !cache.capturing()
            || cache.vision().is_some()
            || RowStable::active()
            || !FreeRows::active()
            || tap_layers.is_empty()
        {
            return Ok(None);
        }
        if model.rope.table_capacity() > 0 && model.rope.table_capacity() < start + rows {
            return Ok(None);
        }
        let layout = plan(model);
        for (layer, step) in &layout {
            match step {
                Step::Attention => {
                    let lc = &cache.layers[*layer];
                    if !lc.kv.skip_qsa
                        || !lc.kv.int8.is_empty()
                        || matches!(&model.layers[*layer].mixer, Mixer::Full(a) if a.has_int8_lane())
                    {
                        return Ok(None);
                    }
                    let Some(keys) = &lc.kv.keys else {
                        return Ok(None);
                    };
                    if keys.shape()[2] < start + rows {
                        return Ok(None);
                    }
                }
                Step::Gdn => {
                    if !cache.layers[*layer].gdn.capture
                        || cache.layers[*layer].gdn.conv.is_none()
                        || cache.layers[*layer].gdn.state.is_none()
                    {
                        return Ok(None);
                    }
                }
                Step::Ple => {
                    if !cache.layers[*layer].ple.capture
                        || cache.layers[*layer].ple.conv.is_none()
                        || cache.layers[*layer].ple.history.is_none()
                    {
                        return Ok(None);
                    }
                }
            }
        }
        let mut ple_history: Vec<(usize, Vec<Vec<i64>>)> = Vec::new();
        let mut gathered = None;
        for (layer, step) in &layout {
            if *step != Step::Ple {
                continue;
            }
            let history = cache.layers[*layer]
                .ple
                .history
                .clone()
                .ok_or_else(|| Error::Config("a PLE verify without history".into()))?;
            ple_history.push((*layer, history));
        }
        if let Some((layer, history)) = ple_history.first() {
            let Some(ple) = model.layers[*layer].ple.as_ref() else {
                return Ok(None);
            };
            let want = ple.table_rows(history, ids);
            for (other_layer, other_history) in &ple_history[1..] {
                let Some(other) = model.layers[*other_layer].ple.as_ref() else {
                    return Ok(None);
                };
                if other.table_rows(other_history, ids) != want {
                    return Ok(None);
                }
            }
            let Some(table) = &model.table else {
                return Ok(None);
            };
            gathered = Some(table.gather(&want)?);
        }
        let flat: Vec<i32> = row
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| Error::Config(format!("token id {id}"))))
            .collect::<Result<_>>()?;
        let ids_array = Array::from_slice(&flat, &[1, rows]);
        let mut inputs = vec![ids_array.clone(), position.clone()];
        if let Some(embed) = &gathered {
            inputs.push(embed.clone());
        }
        for (layer, step) in &layout {
            match step {
                Step::Ple => inputs.push(
                    cache.layers[*layer]
                        .ple
                        .conv
                        .clone()
                        .ok_or_else(|| Error::Config("a PLE verify without conv".into()))?,
                ),
                Step::Gdn => {
                    let gdn = &cache.layers[*layer].gdn;
                    inputs.push(
                        gdn.conv
                            .clone()
                            .ok_or_else(|| Error::Config("a GDN verify without conv".into()))?,
                    );
                    inputs.push(
                        gdn.state
                            .clone()
                            .ok_or_else(|| Error::Config("a GDN verify without state".into()))?,
                    );
                }
                Step::Attention => {
                    let kv = &cache.layers[*layer].kv;
                    inputs.push(
                        kv.keys.clone().ok_or_else(|| {
                            Error::Config("an attention verify without keys".into())
                        })?,
                    );
                    inputs.push(kv.values.clone().ok_or_else(|| {
                        Error::Config("an attention verify without values".into())
                    })?);
                }
            }
        }
        let gdn_before: Vec<(usize, Array, Array)> = {
            let mut out = Vec::new();
            for (layer, step) in &layout {
                if *step == Step::Gdn {
                    let gdn = &cache.layers[*layer].gdn;
                    out.push((
                        *layer,
                        gdn.conv
                            .clone()
                            .ok_or_else(|| Error::Config("a GDN verify without conv".into()))?,
                        gdn.state
                            .clone()
                            .ok_or_else(|| Error::Config("a GDN verify without state".into()))?,
                    ));
                }
            }
            out
        };
        let q8 = model.hc_verify_q8()
            && cache.capturing()
            && (crate::hc_q8::MIN_VERIFY_ROWS..=crate::hc_q8::MAX_ROWS).contains(&rows);
        let kind = Kind {
            rows,
            q8,
            free_rows: FreeRows::active(),
            quantized: QuantizedRowStable::kernels(),
            capture: cache.capturing(),
            taps: hash_usize(tap_layers),
            layout: layout_hash(model, &layout, cache),
        };
        let weights = || -> Result<Vec<Array>> { replay_weights(model) };
        let build =
            |inputs: &[Array]| -> Result<Vec<Array>> {
                let ids_array = &inputs[0];
                let position = &inputs[1];
                let mut at = 2;
                let embed = if gathered.is_some() {
                    let value = inputs[at].clone();
                    at += 1;
                    Some(value)
                } else {
                    None
                };
                let mut layers: Vec<LayerCache> = (0..model.layers.len())
                    .map(|_| LayerCache::default())
                    .collect();
                let mut ple_histories = std::collections::HashMap::new();
                for (layer, history) in &ple_history {
                    ple_histories.insert(*layer, history.clone());
                }
                for (layer, step) in &layout {
                    match step {
                        Step::Ple => {
                            let conv = inputs[at].clone();
                            at += 1;
                            let history = ple_histories.get(layer).cloned().ok_or_else(|| {
                                Error::Config("a PLE verify without history".into())
                            })?;
                            let mut ple = PleCache::holding(conv, history, true);
                            ple.embedded.clone_from(&embed);
                            layers[*layer].ple = ple;
                        }
                        Step::Gdn => {
                            let conv = inputs[at].clone();
                            at += 1;
                            let state = inputs[at].clone();
                            at += 1;
                            layers[*layer].gdn = GdnCache::holding(conv, state, true);
                        }
                        Step::Attention => {
                            let keys = inputs[at].clone();
                            at += 1;
                            let values = inputs[at].clone();
                            at += 1;
                            let mut kv = KvCache::default();
                            kv.keys = Some(keys);
                            kv.values = Some(values);
                            kv.offset = start;
                            kv.fixed = Some(position.clone());
                            kv.skip_qsa = true;
                            layers[*layer].kv = kv;
                        }
                    }
                }
                if at != inputs.len() {
                    return Err(Error::Config(
                        "a whole verify read an unexpected input".into(),
                    ));
                }
                let mut temp = Cache {
                    layers,
                    vision: None,
                    fixed_dense: true,
                };
                for layer in &mut temp.layers {
                    layer.set_capture(true);
                }
                let pass = model.run_whole(
                    ids,
                    ids_array,
                    &mut Caches::One(&mut temp),
                    Some(rows),
                    &mut |_, _| {},
                    tap_layers,
                )?;
                let logits = pass
                    .logits
                    .ok_or_else(|| Error::Config("a whole verify returned no logits".into()))?;
                let taps = pass
                    .taps
                    .ok_or_else(|| Error::Config("a whole verify returned no taps".into()))?;
                let mut outputs = vec![logits, taps];
                for (layer, step) in &layout {
                    match step {
                        Step::Ple => {
                            let ple = &mut temp.layers[*layer].ple;
                            let conv = ple.conv.clone().ok_or_else(|| {
                                Error::Config("a PLE verify lost its conv".into())
                            })?;
                            let window = ple.capture_window().ok_or_else(|| {
                                Error::Config("a PLE verify lost its capture window".into())
                            })?;
                            outputs.push(conv);
                            outputs.push(window);
                        }
                        Step::Gdn => {
                            let parts = std::mem::take(&mut temp.layers[*layer].gdn)
                                .into_parts()
                                .ok_or_else(|| {
                                Error::Config("a GDN verify did not capture a launch".into())
                            })?;
                            outputs.extend(parts);
                        }
                        Step::Attention => {
                            let kv = &temp.layers[*layer].kv;
                            outputs.push(kv.keys.clone().ok_or_else(|| {
                                Error::Config("an attention verify lost keys".into())
                            })?);
                            outputs.push(kv.values.clone().ok_or_else(|| {
                                Error::Config("an attention verify lost values".into())
                            })?);
                        }
                    }
                }
                Ok(outputs)
            };
        let outputs = self.site.call(kind, &inputs, weights, build)?;
        if traced() {
            let mut report = Report::default();
            self.site.report(&mut report);
            let refused = report.refused.first().map_or("", String::as_str);
            eprintln!(
                "[whole] proven {} recorded {} refused {} runs {} {}",
                report.proven,
                report.recorded,
                report.refused.len(),
                report.runs,
                refused
            );
            if let Some(stats) = self.site.last_stats() {
                eprintln!(
                    "[whole] launches {} cbs {} encode {:.3} ms gpu {:.3} ms wall {:.3} ms",
                    stats.launches,
                    stats.command_buffers,
                    stats.encode_ns as f64 / 1e6,
                    stats.gpu_ns as f64 / 1e6,
                    stats.wall_ns as f64 / 1e6,
                );
            }
        }
        let Some(outputs) = outputs else {
            return Ok(None);
        };
        if outputs.len() < 2 {
            return Err(Error::Config(
                "a whole verify returned too few outputs".into(),
            ));
        }
        let mut at = 2;
        for (layer, step) in &layout {
            match step {
                Step::Ple => {
                    let conv = outputs[at].clone();
                    at += 1;
                    let window = outputs[at].clone();
                    at += 1;
                    let Some(ple) = model.layers[*layer].ple.as_ref() else {
                        return Err(Error::Config("a PLE verify lost its layer".into()));
                    };
                    let history = ple_history
                        .iter()
                        .find_map(|(index, history)| (*index == *layer).then_some(history))
                        .ok_or_else(|| Error::Config("a PLE verify lost its history".into()))?;
                    let next = ple.next_history(history, ids);
                    let cache_ple = &mut cache.layers[*layer].ple;
                    cache_ple.conv = Some(conv);
                    cache_ple.history = Some(next);
                    cache_ple.set_capture(Some(history.clone()), ids.to_vec(), Some(window));
                }
                Step::Gdn => {
                    let before = gdn_before
                        .iter()
                        .find_map(|(index, conv, state)| {
                            (*index == *layer).then(|| (conv.clone(), state.clone()))
                        })
                        .ok_or_else(|| Error::Config("a GDN verify lost its state".into()))?;
                    // A capturing GDN launch leaves six arrays: conv, state,
                    // and the four projected rows the commit trims.
                    if outputs.len() - at < 6 {
                        return Err(Error::Config(
                            "a GDN verify returned too few outputs".into(),
                        ));
                    }
                    let parts = outputs[at..at + 6].iter().cloned();
                    at += 6;
                    cache.layers[*layer].gdn.restore(before, parts)?;
                }
                Step::Attention => {
                    let keys = outputs[at].clone();
                    at += 1;
                    let values = outputs[at].clone();
                    at += 1;
                    let kv = &mut cache.layers[*layer].kv;
                    kv.keys = Some(keys);
                    kv.values = Some(values);
                    kv.offset = start + rows;
                }
            }
        }
        if at != outputs.len() {
            return Err(Error::Config(
                "a whole verify returned an unexpected number of outputs".into(),
            ));
        }
        cache.fixed_dense = true;
        Ok(Some((Some(outputs[0].clone()), outputs[1].clone())))
    }
}

fn plan(model: &Model) -> Vec<(usize, Step)> {
    let mut steps = Vec::new();
    for (layer, structure) in model.layers.iter().enumerate() {
        if structure.ple.is_some() {
            steps.push((layer, Step::Ple));
        }
        match &structure.mixer {
            Mixer::Linear(_) => steps.push((layer, Step::Gdn)),
            Mixer::Full(_) => steps.push((layer, Step::Attention)),
        }
    }
    steps
}

fn hash_usize(values: &[usize]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for value in values {
        for byte in u64::try_from(*value).unwrap_or(u64::MAX).to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

fn layout_hash(model: &Model, steps: &[(usize, Step)], cache: &Cache) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |value: u64| {
        for byte in value.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    };
    eat(u64::try_from(model.layers.len()).unwrap_or(u64::MAX));
    for (layer, step) in steps {
        eat(u64::try_from(*layer).unwrap_or(u64::MAX));
        eat(match step {
            Step::Ple => 1,
            Step::Gdn => 2,
            Step::Attention => 3,
        });
        if *step == Step::Attention {
            eat(u64::try_from(
                cache.layers[*layer]
                    .kv
                    .keys
                    .as_ref()
                    .map_or(0, |keys| keys.shape()[2]),
            )
            .unwrap_or(u64::MAX));
        }
    }
    hash
}

fn replay_weights(model: &Model) -> Result<Vec<Array>> {
    let mut weights = Vec::new();
    weights.extend(model.embed.0.arrays().into_iter().cloned());
    weights.extend(model.final_mixer.arrays()?);
    weights.extend(model.lm_head.arrays().into_iter().cloned());
    for layer in &model.layers {
        weights.extend(layer.arrays()?);
        if let Some(ple) = &layer.ple {
            weights.extend(ple.arrays());
        }
    }
    weights.extend(model.rope.arrays());
    Ok(weights)
}
