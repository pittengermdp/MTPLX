//! Compiled GDN decode runs: Python's `MTPLX_COMPILED_GDN` /
//! `MTPLX_QWEN4EXP_COMPILE` lane on mlx-rs.
//!
//! Python groups maximal contiguous `linear_attention` decoder layers that
//! carry no PLE (`qwen4_exp._build_decode_runs`), wraps each whole `DecoderLayer`
//! in `mx.compile`, and replays the run for `1 <= S <= 4` rows and `1 <= B <= 16`
//! lanes when `taps` and the SSM mask are absent. QSA/full-attention layers and
//! the PLE layer stay eager. The Rust port mirrors that shape envelope with
//! `mtplx_mlx::mlx_rs::transforms::compile::compile` and all model weights
//! captured by the compiled closure.
//!
//! The first call of a run and shape kind builds the run eagerly once
//! (warming the lazy GDN/HC/expert proofs and kernels), then compiles it and
//! checks every output bit against the eager build. Only a bit-exact compiled
//! run is kept; any compile/trace error, capture form that is not the fused
//! launch, or bit difference records the reason and leaves that run on the
//! eager path. A run that has been proven is replayed through MLX's compiled
//! graph on later calls.
//!
//! The lane is opt-in and off unless `MTPLX_COMPILED_GDN` or
//! `MTPLX_QWEN4EXP_COMPILE` is truthy (Python alias semantics: an explicit
//! falsy value on either name kills both; neither set means off). It is read
//! at model load. Compiled runs keep no per-layer observer values, as Python's
//! compiled runs do; only the run's final layer output is observed. Requests
//! that ask for taps, use padded/masked caches, or exceed the row/batch
//! envelope stay on the per-layer path.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use mtplx_mlx::mlx_rs::error::Exception;
use mtplx_mlx::mlx_rs::transforms::compile::compile;
use mtplx_mlx::mlx_rs::transforms::eval;
use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::{
    FusedExperts, Many, QuantizedRowStable, QuantizedRows, RowStable, RowStableKernels,
};
use serde::Serialize;

use super::{Caches, Layer, Mixer};
use crate::fused::Fused;
use crate::gdn::GdnCache;
use crate::hc_v3;
use crate::{Error, Result};

/// Truthy values Python reads for the two compiled-GDN aliases.
const TRUTHY: [&str; 4] = ["1", "true", "yes", "on"];

/// The most `(run, shape kind)` compiled programs one model keeps. Python
/// caps its compile-fn cache at 64 entries; a model with several runs and
/// several B/S shapes would otherwise grow without bound on long-lived servers.
const MAX_COMPILED_KINDS: usize = 256;

/// Whether the compiled-GDN lane is enabled by the process environment.
///
/// `MTPLX_COMPILED_GDN` is the primary name and `MTPLX_QWEN4EXP_COMPILE` its
/// family-named alias. An explicit falsy value on either name wins over
/// everything; otherwise either truthy value enables it; both unset leave it
/// off. This is Python's precedence (`qwen4_exp.py:13675-13692`).
#[must_use]
pub fn enabled() -> bool {
    enabled_from(
        std::env::var("MTPLX_COMPILED_GDN").ok().as_deref(),
        std::env::var("MTPLX_QWEN4EXP_COMPILE").ok().as_deref(),
    )
}

/// [`enabled`] for explicit values, for tests and startup diagnostics.
#[must_use]
pub fn enabled_from(gdn: Option<&str>, qwen4: Option<&str>) -> bool {
    let truthy = |value: Option<&str>| {
        value.is_some_and(|raw| TRUTHY.contains(&raw.trim().to_ascii_lowercase().as_str()))
    };
    let falsy = |value: Option<&str>| {
        value.is_some_and(|raw| !TRUTHY.contains(&raw.trim().to_ascii_lowercase().as_str()))
    };
    if falsy(gdn) || falsy(qwen4) {
        return false;
    }
    truthy(gdn) || truthy(qwen4)
}

/// Telemetry of the compiled-GDN lane, including fallback reasons.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Report {
    /// Whether the lane was enabled at model load.
    pub enabled: bool,
    /// Compiled runs planned for this model.
    pub runs: usize,
    /// Decoder layers covered by those runs.
    pub layers: usize,
    /// Run opportunities considered at run starts (inside the row/batch/tap
    /// envelope).
    pub attempts: u64,
    /// Run calls served by this lane (eager first proof call or compiled replay).
    pub engaged: u64,
    /// Calls actually replayed through a proven compiled graph.
    pub compiled_calls: u64,
    /// Layers processed by this lane's engaged run calls.
    pub layers_served: u64,
    /// Run/shape kinds proven bit-identical to eager.
    pub proved: u64,
    /// Counts of envelope skips, by reason (`rows`, `batch`, `taps`,
    /// `capture_batch`).
    pub skipped: BTreeMap<String, u64>,
    /// Counts of fallbacks after the lane was eligible, by reason.
    pub fallback: BTreeMap<String, u64>,
    /// Run/shape kinds refused into the eager path, with the reason.
    pub refused: Vec<String>,
}

impl Report {
    fn note_fallback(&mut self, reason: &str) {
        *self.fallback.entry(reason.to_owned()).or_insert(0) += 1;
    }
}

/// One maximal run of contiguous non-PLE linear-attention decoder layers.
struct RunPlan {
    indices: Vec<usize>,
    layers: Vec<Rc<Layer>>,
}

/// What a compiled run depends on beside its input array values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RunKind {
    rows: i32,
    batch: i32,
    capture: bool,
    q8: bool,
    row_stable: Option<RowStableKernels>,
    quantized_stable: Option<QuantizedRows>,
    free_rows: bool,
    hc_v3_suspended: bool,
    modes: u32,
}

impl RunKind {
    /// The kind of this forward, or the reason it is outside the envelope.
    fn of(
        rows: usize,
        batch: usize,
        capture: bool,
        q8: bool,
        taps_empty: bool,
        one_cache: bool,
    ) -> std::result::Result<Self, &'static str> {
        if !taps_empty {
            return Err("taps");
        }
        if !(1..=4).contains(&rows) {
            return Err("rows");
        }
        if !(1..=16).contains(&batch) {
            return Err("batch");
        }
        if one_cache && batch != 1 {
            return Err("batch");
        }
        if capture && batch > 1 {
            // The capture form of a batched GDN step is the chain, which the
            // cache cannot export as arrays; keep that shape on eager.
            return Err("capture_batch");
        }
        let rows = i32::try_from(rows).map_err(|_| "rows")?;
        let batch = i32::try_from(batch).map_err(|_| "batch")?;
        let mut modes = 0_u32;
        if Fused::Reads.enabled() {
            modes |= 1;
        }
        if Fused::Steps.enabled() {
            modes |= 2;
        }
        if Fused::Combine.enabled() {
            modes |= 4;
        }
        if FusedExperts::enabled() {
            modes |= 8;
        }
        if hc_v3::enabled() {
            modes |= 16;
        }
        Ok(Self {
            rows,
            batch,
            capture,
            q8,
            row_stable: RowStable::kernels(),
            quantized_stable: QuantizedRowStable::kernels(),
            free_rows: crate::FreeRows::active(),
            hc_v3_suspended: hc_v3::suspended(),
            modes,
        })
    }
}

enum Cached {
    Proven(Box<Many>),
    Refused(String),
}

/// The compiled-GDN lane of one loaded model.
pub struct CompiledGdn {
    plans: Vec<RunPlan>,
    starts: HashMap<usize, usize>,
    cache: RefCell<HashMap<(usize, RunKind), Cached>>,
    report: RefCell<Report>,
}

impl CompiledGdn {
    /// Plan maximal contiguous non-PLE linear-attention runs for `layers`.
    #[must_use]
    pub(crate) fn new(layers: &[Rc<Layer>]) -> Self {
        let plans: Vec<RunPlan> = plan_runs(layers)
            .into_iter()
            .map(|indices| {
                let run_layers = indices
                    .iter()
                    .map(|&index| Rc::clone(&layers[index]))
                    .collect();
                RunPlan {
                    indices,
                    layers: run_layers,
                }
            })
            .collect();
        let starts = plans
            .iter()
            .enumerate()
            .map(|(plan, run)| (run.indices[0], plan))
            .collect();
        let runs = plans.len();
        let covered = plans.iter().map(|run| run.indices.len()).sum();
        Self {
            plans,
            starts,
            cache: RefCell::new(HashMap::new()),
            report: RefCell::new(Report {
                enabled: true,
                runs,
                layers: covered,
                ..Report::default()
            }),
        }
    }

    /// The lane's telemetry.
    #[must_use]
    pub fn report(&self) -> Report {
        self.report.borrow().clone()
    }

    /// Try the compiled run that starts at `start`.
    ///
    /// Returns the new widened stream and the run's last layer index, or `None`
    /// when the run should stay on the per-layer path. Internal errors are
    /// deliberately absorbed into the report so the compiled lane can never
    /// stop a forward: the caller then builds the layers eagerly.
    pub(super) fn try_run(
        &self,
        start: usize,
        hidden: &Array,
        caches: &mut Caches<'_, '_>,
        q8: bool,
        rows: usize,
        batch: usize,
        tap_layers: &[usize],
    ) -> Option<(Array, usize)> {
        let &plan_index = self.starts.get(&start)?;
        let plan = &self.plans[plan_index];
        let last = *plan.indices.last()?;
        let capture = caches.capturing();
        let one_cache = matches!(caches, Caches::One(_));
        let kind = match RunKind::of(rows, batch, capture, q8, tap_layers.is_empty(), one_cache) {
            Ok(kind) => kind,
            Err(reason) => {
                self.note_skipped(reason);
                return None;
            }
        };
        self.report.borrow_mut().attempts += 1;

        let Ok(inputs) = gather_inputs(caches, &plan.indices, hidden, capture, batch) else {
            self.note_fallback("cache");
            return None;
        };

        let is_proven = {
            let cache = self.cache.borrow();
            match cache.get(&(plan_index, kind)) {
                Some(Cached::Refused(reason)) => {
                    let reason = reason.clone();
                    drop(cache);
                    self.note_fallback(&reason);
                    return None;
                }
                Some(Cached::Proven(_)) => true,
                None => false,
            }
        };

        if is_proven {
            let result = {
                let mut cache = self.cache.borrow_mut();
                match cache.get_mut(&(plan_index, kind)) {
                    Some(Cached::Proven(compiled)) => compiled(&inputs),
                    _ => unreachable!("a proven kind was checked as absent"),
                }
            };
            let Ok(outputs) = result else {
                self.note_fallback("replay_error");
                return None;
            };
            if restore_outputs(caches, &plan.indices, &outputs, capture, batch).is_err() {
                self.note_fallback("restore");
                return None;
            }
            self.record_compiled(plan.indices.len());
            return outputs.first().cloned().map(|hidden| (hidden, last));
        }

        if self.cache.borrow().len() >= MAX_COMPILED_KINDS {
            self.note_fallback("cache_full");
            return None;
        }

        // First call of this run and shape kind: build lazily once (warming
        // every first-use proof and kernel), then compile and compare bits.
        let dry = match run_arrays(&plan.layers, &inputs, kind) {
            Ok(outputs) => outputs,
            Err(error) => {
                self.refuse(plan_index, kind, &format!("eager: {error}"), "eager");
                return None;
            }
        };
        let mut compiled = compile_run(&plan.layers, kind);
        let same_bits = match compiled(&inputs) {
            Ok(outputs) if outputs.len() == dry.len() => {
                matches!(bits_equal_all(&dry, &outputs), Ok(true))
            }
            Ok(_) => {
                self.refuse(plan_index, kind, "compiled output count differs", "compile");
                return self.fallback_eager(caches, &plan.indices, &dry, capture, batch, last);
            }
            Err(_) => {
                self.refuse(plan_index, kind, "compile failed", "compile");
                return self.fallback_eager(caches, &plan.indices, &dry, capture, batch, last);
            }
        };
        if !same_bits {
            self.refuse(
                plan_index,
                kind,
                "compiled output differs from eager",
                "mismatch",
            );
            return self.fallback_eager(caches, &plan.indices, &dry, capture, batch, last);
        }

        if restore_outputs(caches, &plan.indices, &dry, capture, batch).is_err() {
            self.note_fallback("restore");
            return None;
        }
        {
            let mut cache = self.cache.borrow_mut();
            cache.insert((plan_index, kind), Cached::Proven(compiled));
            let mut report = self.report.borrow_mut();
            report.proved += 1;
            report.engaged += 1;
            report.layers_served += plan.indices.len() as u64;
        }
        dry.first().cloned().map(|hidden| (hidden, last))
    }

    fn note_fallback(&self, reason: &str) {
        self.report.borrow_mut().note_fallback(reason);
    }

    fn note_skipped(&self, reason: &str) {
        let mut report = self.report.borrow_mut();
        *report.skipped.entry(reason.to_owned()).or_insert(0) += 1;
    }

    fn record_compiled(&self, layers: usize) {
        let mut report = self.report.borrow_mut();
        report.engaged += 1;
        report.compiled_calls += 1;
        report.layers_served += layers as u64;
    }

    fn refuse(&self, plan: usize, kind: RunKind, reason: &str, fallback: &str) {
        let label = format!("run {plan} {:?}: {reason}", (kind.rows, kind.batch));
        let mut cache = self.cache.borrow_mut();
        cache.insert((plan, kind), Cached::Refused(fallback.to_owned()));
        let mut report = self.report.borrow_mut();
        report.note_fallback(fallback);
        if !report.refused.iter().any(|seen| seen == &label) {
            report.refused.push(label);
        }
    }

    /// Restore the eager first-call outputs and serve that call; `None` when
    /// even the restore fails, so the caller uses the per-layer path.
    fn fallback_eager(
        &self,
        caches: &mut Caches<'_, '_>,
        run: &[usize],
        dry: &[Array],
        capture: bool,
        batch: usize,
        last: usize,
    ) -> Option<(Array, usize)> {
        if restore_outputs(caches, run, dry, capture, batch).is_err() {
            self.note_fallback("restore");
            return None;
        }
        let mut report = self.report.borrow_mut();
        report.engaged += 1;
        report.layers_served += run.len() as u64;
        drop(report);
        dry.first().cloned().map(|hidden| (hidden, last))
    }
}

/// Maximal contiguous runs of non-PLE linear-attention layers.
///
/// The PLE-bearing layer is a run boundary, as in Python: PLE injects into the
/// stream using token ids, so a multi-layer compiled run cannot contain it.
fn plan_runs(layers: &[Rc<Layer>]) -> Vec<Vec<usize>> {
    plan_runs_from_flags(layers.iter().map(|layer| {
        let linear = matches!(&layer.mixer, Mixer::Linear(_));
        (linear, layer.ple.is_some())
    }))
}

/// [`plan_runs`] over `(is_linear_attention, has_ple)` flags, for tests.
fn plan_runs_from_flags(flags: impl IntoIterator<Item = (bool, bool)>) -> Vec<Vec<usize>> {
    let mut runs = Vec::new();
    let mut current = Vec::new();
    for (index, (linear, has_ple)) in flags.into_iter().enumerate() {
        if linear && !has_ple {
            current.push(index);
        } else if !current.is_empty() {
            runs.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        runs.push(current);
    }
    runs
}

/// Build the arrays a run reads: the stream, then `(conv, state)` per layer
/// and lane.
fn gather_inputs(
    caches: &Caches<'_, '_>,
    run: &[usize],
    hidden: &Array,
    capture: bool,
    batch: usize,
) -> Result<Vec<Array>> {
    let mut inputs = Vec::with_capacity(1 + run.len() * batch * 2);
    inputs.push(hidden.clone());
    match caches {
        Caches::One(cache) => {
            if batch != 1 {
                return Err(Error::Config("a one-sequence cache takes one lane".into()));
            }
            for &index in run {
                let layer = cache
                    .layers
                    .get(index)
                    .ok_or_else(|| Error::Config(format!("no cache for layer {index}")))?;
                let gdn = &layer.gdn;
                if gdn.capture != capture {
                    return Err(Error::Config("cache capture flag differs".into()));
                }
                let (Some(conv), Some(state)) = (&gdn.conv, &gdn.state) else {
                    return Err(Error::Config(format!(
                        "layer {index} has no GDN cache state"
                    )));
                };
                inputs.push(conv.clone());
                inputs.push(state.clone());
            }
        }
        Caches::Lanes(lanes) => {
            if lanes.len() != batch {
                return Err(Error::Config("lane count differs".into()));
            }
            for &index in run {
                for lane in lanes.iter() {
                    let layer = lane
                        .layers
                        .get(index)
                        .ok_or_else(|| Error::Config(format!("no cache for layer {index}")))?;
                    let gdn = &layer.gdn;
                    if gdn.capture != capture {
                        return Err(Error::Config("cache capture flag differs".into()));
                    }
                    let (Some(conv), Some(state)) = (&gdn.conv, &gdn.state) else {
                        return Err(Error::Config(format!(
                            "layer {index} has no GDN cache state"
                        )));
                    };
                    inputs.push(conv.clone());
                    inputs.push(state.clone());
                }
            }
        }
    }
    Ok(inputs)
}

/// Write a run's outputs back into the real caches.
fn restore_outputs(
    caches: &mut Caches<'_, '_>,
    run: &[usize],
    outputs: &[Array],
    capture: bool,
    batch: usize,
) -> Result<()> {
    let per = if capture { 6 } else { 2 };
    let expected = 1 + run.len() * batch * per;
    if outputs.len() != expected {
        return Err(Error::Config(format!(
            "{} run outputs for {expected}",
            outputs.len()
        )));
    }
    let mut position = 1;
    match caches {
        Caches::One(cache) => {
            if batch != 1 {
                return Err(Error::Config("a one-sequence cache takes one lane".into()));
            }
            for &index in run {
                let layer = cache
                    .layers
                    .get_mut(index)
                    .ok_or_else(|| Error::Config(format!("no cache for layer {index}")))?;
                let gdn = &mut layer.gdn;
                let before = (
                    gdn.conv
                        .clone()
                        .ok_or_else(|| Error::Config("no GDN conv".into()))?,
                    gdn.state
                        .clone()
                        .ok_or_else(|| Error::Config("no GDN state".into()))?,
                );
                if gdn.capture != capture {
                    return Err(Error::Config("cache capture flag differs".into()));
                }
                let parts: Vec<Array> = outputs[position..position + per].to_vec();
                position += per;
                gdn.restore(before, parts.into_iter())?;
            }
        }
        Caches::Lanes(lanes) => {
            if lanes.len() != batch {
                return Err(Error::Config("lane count differs".into()));
            }
            for &index in run {
                for lane in lanes.iter_mut() {
                    let layer = lane
                        .layers
                        .get_mut(index)
                        .ok_or_else(|| Error::Config(format!("no cache for layer {index}")))?;
                    let gdn = &mut layer.gdn;
                    let before = (
                        gdn.conv
                            .clone()
                            .ok_or_else(|| Error::Config("no GDN conv".into()))?,
                        gdn.state
                            .clone()
                            .ok_or_else(|| Error::Config("no GDN state".into()))?,
                    );
                    if gdn.capture != capture {
                        return Err(Error::Config("cache capture flag differs".into()));
                    }
                    let parts: Vec<Array> = outputs[position..position + per].to_vec();
                    position += per;
                    gdn.restore(before, parts.into_iter())?;
                }
            }
        }
    }
    Ok(())
}

/// The eager body of one run, over explicit input arrays.
///
/// `inputs` is `[stream, conv0, state0, ...]` in layer-major, lane-minor order;
/// the output is `[stream, conv0, state0, ...]` with four extra capture arrays
/// per layer and lane when `kind.capture` is set.
fn run_arrays(layers: &[Rc<Layer>], inputs: &[Array], kind: RunKind) -> Result<Vec<Array>> {
    let batch = usize::try_from(kind.batch).map_err(|_| Error::Config("batch".into()))?;
    let expected = 1 + layers.len() * batch * 2;
    if inputs.len() != expected {
        return Err(Error::Config(format!(
            "{} inputs for {expected}",
            inputs.len()
        )));
    }
    if batch == 0 {
        return Err(Error::Config("no lanes".into()));
    }
    let mut stream = inputs[0].clone();
    let mut position = 1;
    let mut layer_caches: Vec<Vec<GdnCache>> = Vec::with_capacity(layers.len());
    for _ in layers {
        let mut lanes = Vec::with_capacity(batch);
        for _ in 0..batch {
            let conv = inputs[position].clone();
            let state = inputs[position + 1].clone();
            position += 2;
            lanes.push(GdnCache::holding(conv, state, kind.capture));
        }
        layer_caches.push(lanes);
    }
    for (layer, lane_caches) in layers.iter().zip(layer_caches.iter_mut()) {
        if layer.ple.is_some() {
            return Err(Error::Config("a PLE layer is not in a compiled run".into()));
        }
        let Mixer::Linear(gdn) = &layer.mixer else {
            return Err(Error::Config(
                "a full-attention layer is not in a run".into(),
            ));
        };
        let read = layer.read(stream.clone(), kind.q8)?;
        let mut stacked = GdnCache::stack(lane_caches.iter())?;
        let block = gdn.forward(&read.mixed, &mut stacked)?;
        stacked.split_into(lane_caches.iter_mut())?;
        stream = layer.rest(&read, &block, kind.q8, &mut |_, _| {})?;
    }
    let mut outputs = Vec::with_capacity(expected);
    outputs.push(stream);
    let want_parts = if kind.capture { 6 } else { 2 };
    for lanes in layer_caches {
        for cache in lanes {
            let parts = cache
                .into_parts()
                .ok_or_else(|| Error::Config("the capture is not in launch form".into()))?;
            if parts.len() != want_parts {
                return Err(Error::Config(format!(
                    "{} capture arrays for {want_parts}",
                    parts.len()
                )));
            }
            outputs.extend(parts);
        }
    }
    Ok(outputs)
}

/// Build a shaped compiled closure for one run and shape kind.
fn compile_run(layers: &[Rc<Layer>], kind: RunKind) -> Box<Many> {
    let layers: Vec<Rc<Layer>> = layers.to_vec();
    let body = move |inputs: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
        run_arrays(&layers, inputs, kind).map_err(|error| Exception::custom(error.to_string()))
    };
    Box::new(compile(body, Some(false)))
}

/// Whether every output pair has the same bytes.
fn bits_equal_all(left: &[Array], right: &[Array]) -> Result<bool> {
    if left.len() != right.len() {
        return Ok(false);
    }
    eval(left.iter().chain(right.iter()))?;
    for (got, want) in left.iter().zip(right.iter()) {
        if got.dtype() != want.dtype() || got.shape() != want.shape() {
            return Ok(false);
        }
        let word = match got.item_size() {
            1 => Dtype::Uint8,
            2 => Dtype::Uint16,
            4 => Dtype::Uint32,
            _ => Dtype::Uint64,
        };
        if !got.view_dtype(word)?.eq_values(&want.view_dtype(word)?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mtplx_mlx::mlx_rs::fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput,
    };

    fn pattern(count: usize) -> Vec<(bool, bool)> {
        // Flash-Next/Qwen4 pattern: full attention every fourth layer, starting
        // at layer 3; the PLE layer is layer 1 (one-indexed 2).
        (0..count)
            .map(|index| ((index + 1) % 4 != 0, index == 1))
            .collect()
    }

    #[test]
    fn env_aliases_follow_python_precedence() {
        assert!(!enabled_from(None, None));
        assert!(!enabled_from(Some("0"), None));
        assert!(!enabled_from(None, Some("0")));
        assert!(!enabled_from(Some("0"), Some("1")));
        assert!(!enabled_from(Some("1"), Some("0")));
        assert!(!enabled_from(Some("off"), Some("true")));
        assert!(enabled_from(Some("1"), None));
        assert!(enabled_from(None, Some("true")));
        assert!(enabled_from(Some("yes"), Some("on")));
        // Empty or unknown values are explicit falsy, as in Python.
        assert!(!enabled_from(Some(""), None));
        assert!(!enabled_from(Some("maybe"), None));
    }

    #[test]
    fn runs_match_pythons_layer_layout() {
        // 48 layers: 36 GDN, PLE on layer 1, full attention on 3, 7, ..., 47.
        let runs = plan_runs_from_flags(pattern(48));
        assert_eq!(runs.len(), 13);
        assert_eq!(runs.iter().map(Vec::len).sum::<usize>(), 35);
        assert_eq!(runs[0], vec![0]);
        assert_eq!(runs[1], vec![2]);
        assert_eq!(runs[2], vec![4, 5, 6]);
        assert_eq!(runs[12], vec![44, 45, 46]);

        // 40 layers: 30 GDN, PLE on layer 1, full attention on 3, 7, ..., 39.
        let runs = plan_runs_from_flags(pattern(40));
        assert_eq!(runs.len(), 11);
        assert_eq!(runs.iter().map(Vec::len).sum::<usize>(), 29);
        assert_eq!(runs[0], vec![0]);
        assert_eq!(runs[1], vec![2]);
        assert_eq!(runs[2], vec![4, 5, 6]);
        assert_eq!(runs[10], vec![36, 37, 38]);
    }

    #[test]
    fn ple_and_full_attention_break_runs() {
        let runs = plan_runs_from_flags([
            (true, false),
            (true, true), // PLE layer
            (true, false),
            (false, false), // full attention
            (true, false),
            (true, false),
        ]);
        assert_eq!(runs, vec![vec![0], vec![2], vec![4, 5]]);
    }

    #[test]
    fn row_batch_and_taps_envelope() {
        assert!(RunKind::of(1, 1, false, false, true, true).is_ok());
        assert!(RunKind::of(4, 16, false, false, true, false).is_ok());
        assert_eq!(
            RunKind::of(0, 1, false, false, true, true).unwrap_err(),
            "rows"
        );
        assert_eq!(
            RunKind::of(5, 1, false, false, true, true).unwrap_err(),
            "rows"
        );
        assert_eq!(
            RunKind::of(1, 0, false, false, true, true).unwrap_err(),
            "batch"
        );
        assert_eq!(
            RunKind::of(1, 17, false, false, true, false).unwrap_err(),
            "batch"
        );
        assert_eq!(
            RunKind::of(1, 2, false, false, true, true).unwrap_err(),
            "batch"
        );
        assert_eq!(
            RunKind::of(1, 1, false, false, false, true).unwrap_err(),
            "taps"
        );
        assert_eq!(
            RunKind::of(1, 2, true, false, true, false).unwrap_err(),
            "capture_batch"
        );
    }

    /// mlx-rs's shaped compile traces a custom `MetalKernel`; shapeless does
    /// not (the repo's `compile_bit_identity` refusal used shapeless=true).
    #[test]
    fn shaped_compile_traces_a_custom_kernel() {
        let kernel = MetalKernel::new(
            "compiled_gdn_probe_identity",
            &["x"],
            &["y"],
            "uint i = thread_position_in_grid.x; y[i] = x[i];",
            MetalKernelOptions::default(),
        )
        .expect("kernel");
        let x = Array::from_slice(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[8]);
        let launch = move |args: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
            let input = &args[0];
            let out = unsafe {
                kernel.apply(
                    &[input],
                    &[MetalKernelOutput {
                        shape: input.shape().to_vec(),
                        dtype: input.dtype(),
                    }],
                    (8, 1, 1),
                    (8, 1, 1),
                    MetalKernelApplyOptions::default(),
                )?
            };
            Ok(out)
        };
        let inputs = [x.clone()];
        let mut shaped = compile(launch, Some(false));
        let out = shaped(&inputs).expect("shaped custom kernel compiles");
        eval(&out).expect("eval");
        assert_eq!(
            out[0].as_slice::<f32>(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    /// When the one-launch GDN step is off, a capturing forward has no
    /// launch-form capture to export; the lane must refuse it and leave every
    /// output bit on the eager path.
    ///
    /// Ignored by default: loads a multi-GB pack; run alone with
    /// `cargo test --release -p mtplx-qwen4 compiled_gdn_capture_falls_back --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "loads a multi-GB model pack; set MTPLX_COMPILED_GDN_TEST_PACK"]
    fn compiled_gdn_capture_falls_back_without_step_launch() {
        use std::path::PathBuf;

        let pack = std::env::var("MTPLX_COMPILED_GDN_TEST_PACK")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/Users/pittengermdp/.mtplx/slices/qwen4-speed-4L"));
        if !pack.join("config.json").exists() {
            println!("SKIPPED: no pack at {}", pack.display());
            return;
        }
        // SAFETY: this ignored test runs alone; the environment is restored
        // before it returns.
        unsafe {
            std::env::remove_var("MTPLX_QWEN4EXP_COMPILE");
            std::env::set_var("MTPLX_COMPILED_GDN", "1");
        }
        let (model, _) = crate::Model::load(&pack).expect("load pack");
        unsafe {
            std::env::remove_var("MTPLX_COMPILED_GDN");
        }
        let initial = model.compiled_gdn_report().expect("compiled lane enabled");
        let prompt: Vec<i64> = (100..108).collect();
        let mut eager = model.new_cache();
        let mut compiled = model.new_cache();
        model
            .forward(&[prompt.clone()], &mut eager, Some(1))
            .expect("eager prefill")
            .expect("logits");
        model
            .forward(&[prompt.clone()], &mut compiled, Some(1))
            .expect("compiled prefill")
            .expect("logits");
        eager.set_capture(true);
        compiled.set_capture(true);
        let rows: Vec<i64> = (700..703).collect();
        let _step_off = crate::Fused::Steps.force(false);
        let got = model
            .forward(&[rows.clone()], &mut compiled, Some(3))
            .expect("compiled capture")
            .expect("logits");
        let want = model
            .forward(&[rows], &mut eager, Some(3))
            .expect("eager capture")
            .expect("logits");
        drop(_step_off);
        assert!(
            bits_equal_all(&[want], &[got]).expect("fallback bits"),
            "fallback logits differ"
        );
        let report = model.compiled_gdn_report().expect("report");
        println!("fallback report: {report:?}");
        assert_eq!(report.runs, initial.runs);
        assert_eq!(report.proved, 0, "no capture kind should be proven");
        assert_eq!(report.compiled_calls, 0);
        assert!(
            report.fallback.get("eager").copied().unwrap_or(0) > 0,
            "expected an eager fallback"
        );
        assert!(!report.refused.is_empty());
    }

    /// Real-pack numeric parity, compiled lane versus eager, including the
    /// capturing verify/commit form. Ignored by default: loads a multi-GB pack.
    ///
    /// Run with:
    /// `MTPLX_COMPILED_GDN_TEST_PACK=<pack> cargo test --release -p mtplx-qwen4
    ///  compiled_gdn_matches_eager_on_pack -- --ignored --nocapture`
    #[test]
    #[ignore = "loads a multi-GB model pack; set MTPLX_COMPILED_GDN_TEST_PACK"]
    fn compiled_gdn_matches_eager_on_pack() {
        use std::path::PathBuf;

        let pack = std::env::var("MTPLX_COMPILED_GDN_TEST_PACK")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("/Users/pittengermdp/.mtplx/slices/qwen4-speed-4L"));
        if !pack.join("config.json").exists() {
            println!("SKIPPED: no pack at {}", pack.display());
            return;
        }
        // SAFETY: this ignored test runs alone; the environment is restored
        // before it returns.
        unsafe {
            std::env::remove_var("MTPLX_QWEN4EXP_COMPILE");
            std::env::set_var("MTPLX_COMPILED_GDN", "1");
        }
        let (mut model, _) = crate::Model::load(&pack).expect("load pack");
        unsafe {
            std::env::remove_var("MTPLX_COMPILED_GDN");
        }
        let initial = model.compiled_gdn_report().expect("compiled lane enabled");
        println!(
            "compiled GDN plans: runs={} layers={}",
            initial.runs, initial.layers
        );
        assert!(initial.enabled);

        let prompt: Vec<i64> = (100..108).collect();
        let mut eager_cache = model.new_cache();
        let mut compiled_cache = model.new_cache();
        // Prefill is >4 rows, so it exercises the envelope skip and stays eager.
        let pre_e = model
            .forward(&[prompt.clone()], &mut eager_cache, Some(1))
            .expect("eager prefill")
            .expect("eager prefill logits");
        model.compiled_gdn.as_ref().expect("compiled lane");
        let pre_c = model
            .forward(&[prompt.clone()], &mut compiled_cache, Some(1))
            .expect("compiled prefill")
            .expect("compiled prefill logits");
        assert!(
            bits_equal_all(&[pre_e], &[pre_c]).expect("prefill bits"),
            "prefill logits differ"
        );
        let skipped = model
            .compiled_gdn_report()
            .expect("report")
            .skipped
            .get("rows")
            .copied()
            .unwrap_or(0);
        assert!(skipped > 0, "the >4-row prefill should be an envelope skip");

        let mut compiled = model.compiled_gdn.take();
        assert!(compiled.is_some());
        for (step, token) in [200_i64, 201, 202].into_iter().enumerate() {
            let started = std::time::Instant::now();
            let want = model
                .forward(&[vec![token]], &mut eager_cache, Some(1))
                .expect("eager decode")
                .expect("eager logits");
            mtplx_mlx::mlx_rs::transforms::eval([&want]).expect("eval eager");
            let eager_ms = started.elapsed().as_secs_f64() * 1e3;
            model.compiled_gdn = compiled.take();
            let started = std::time::Instant::now();
            let got = model
                .forward(&[vec![token]], &mut compiled_cache, Some(1))
                .expect("compiled decode")
                .expect("compiled logits");
            mtplx_mlx::mlx_rs::transforms::eval([&got]).expect("eval compiled");
            let compiled_ms = started.elapsed().as_secs_f64() * 1e3;
            compiled = model.compiled_gdn.take();
            println!("decode step {step}: eager {eager_ms:.3} ms, compiled {compiled_ms:.3} ms");
            assert!(
                bits_equal_all(&[want], &[got]).expect("decode bits"),
                "decode logits differ at step {step}"
            );
        }
        let decode_report = compiled.as_ref().expect("compiled lane").report();
        println!("decode report: {decode_report:?}");
        assert_eq!(decode_report.runs as u64 * 3, decode_report.attempts);
        assert!(decode_report.proved > 0, "no run was proven");
        assert!(
            decode_report.compiled_calls > 0,
            "the compiled graph was never replayed"
        );
        assert!(
            decode_report.fallback.is_empty(),
            "unexpected fallbacks: {:?}",
            decode_report.fallback
        );

        // Batched lanes (B=2): the lane-vector path stacks each layer's
        // caches and replays the compiled run for both lanes.
        let mut eager_lanes: Vec<crate::Cache> = (0..2).map(|_| model.new_cache()).collect();
        let mut compiled_lanes: Vec<crate::Cache> = (0..2).map(|_| model.new_cache()).collect();
        for cache in eager_lanes.iter_mut().chain(compiled_lanes.iter_mut()) {
            model
                .forward(&[prompt.clone()], cache, None)
                .expect("lanes prefill");
        }
        for (round, tokens) in [[500_i64, 501], [502, 503]].into_iter().enumerate() {
            let mut eager_refs: Vec<&mut crate::Cache> = eager_lanes.iter_mut().collect();
            let (want_logits, want_hidden) = model
                .verify_lanes(&[vec![tokens[0]], vec![tokens[1]]], &mut eager_refs)
                .expect("eager lanes");
            model.compiled_gdn = compiled.take();
            let mut compiled_refs: Vec<&mut crate::Cache> = compiled_lanes.iter_mut().collect();
            let (got_logits, got_hidden) = model
                .verify_lanes(&[vec![tokens[0]], vec![tokens[1]]], &mut compiled_refs)
                .expect("compiled lanes");
            compiled = model.compiled_gdn.take();
            assert!(
                bits_equal_all(&[want_logits], &[got_logits]).expect("lanes logits bits"),
                "lane logits differ at round {round}"
            );
            assert!(
                bits_equal_all(&[want_hidden], &[got_hidden]).expect("lanes hidden bits"),
                "lane hidden differ at round {round}"
            );
        }
        let lanes_report = compiled.as_ref().expect("compiled lane").report();
        println!("lanes report: {lanes_report:?}");
        assert!(
            lanes_report.fallback.is_empty(),
            "lane fallbacks: {:?}",
            lanes_report.fallback
        );

        // Four-row verify (S=4, B=1, non-capturing): the upper row bound.
        let mut eager_four = model.new_cache();
        let mut compiled_four = model.new_cache();
        model
            .forward(&[prompt.clone()], &mut eager_four, Some(1))
            .expect("eager prefill")
            .expect("logits");
        model
            .forward(&[prompt.clone()], &mut compiled_four, Some(1))
            .expect("compiled prefill")
            .expect("logits");
        let rows4: Vec<i64> = (600..604).collect();
        model.compiled_gdn = compiled.take();
        let got_four = model
            .forward(&[rows4.clone()], &mut compiled_four, Some(4))
            .expect("compiled four-row")
            .expect("logits");
        compiled = model.compiled_gdn.take();
        let want_four = model
            .forward(&[rows4.clone()], &mut eager_four, Some(4))
            .expect("eager four-row")
            .expect("logits");
        assert!(
            bits_equal_all(&[want_four], &[got_four]).expect("four-row bits"),
            "four-row logits differ"
        );

        // Capturing verify/commit form: the GDN launch capture must restore
        // bit-identically, then commit and the next token must match eager.
        let mut eager_capture = model.new_cache();
        let mut compiled_capture = model.new_cache();
        model
            .forward(&[prompt.clone()], &mut eager_capture, Some(1))
            .expect("eager prefill")
            .expect("logits");
        model
            .forward(&[prompt.clone()], &mut compiled_capture, Some(1))
            .expect("compiled prefill")
            .expect("logits");
        eager_capture.set_capture(true);
        compiled_capture.set_capture(true);
        let rows: Vec<i64> = (300..303).collect();
        model.compiled_gdn = compiled.take();
        let got_cap = model
            .forward(&[rows.clone()], &mut compiled_capture, Some(3))
            .expect("compiled capture")
            .expect("logits");
        compiled = model.compiled_gdn.take();
        let want_cap = model
            .forward(&[rows.clone()], &mut eager_capture, Some(3))
            .expect("eager capture")
            .expect("logits");
        assert!(
            bits_equal_all(&[want_cap.clone()], &[got_cap.clone()]).expect("capture bits"),
            "capturing verify logits differ"
        );
        let cache_bits = bits_equal_all(
            &eager_capture.arrays().cloned().collect::<Vec<_>>(),
            &compiled_capture.arrays().cloned().collect::<Vec<_>>(),
        )
        .expect("cache bits");
        assert!(cache_bits, "capturing verify cache arrays differ");
        model
            .commit(&mut compiled_capture, 1, 3)
            .expect("commit compiled");
        model
            .commit(&mut eager_capture, 1, 3)
            .expect("commit eager");
        model.compiled_gdn = compiled;
        let got_next = model
            .forward(&[vec![400]], &mut compiled_capture, Some(1))
            .expect("compiled post-commit")
            .expect("logits");
        let final_report = model.compiled_gdn_report().expect("report");
        model.compiled_gdn = None;
        let want_next = model
            .forward(&[vec![400]], &mut eager_capture, Some(1))
            .expect("eager post-commit")
            .expect("logits");
        assert!(
            bits_equal_all(&[want_next], &[got_next]).expect("post-commit bits"),
            "post-commit logits differ"
        );
        println!("final report: {final_report:?}");
        assert!(
            final_report.fallback.is_empty(),
            "capture fallbacks: {:?}",
            final_report.fallback
        );
    }

    /// mlx-rs's compile accepts closure-captured weights (the whole-layer
    /// compiled lane relies on this).
    #[test]
    fn compile_accepts_captured_weights() {
        for shapeless in [false, true] {
            let weight = Array::from_slice(&[2.0_f32, 3.0], &[2]);
            let f = move |args: &[Array]| -> std::result::Result<Vec<Array>, Exception> {
                Ok(vec![args[0].multiply(&weight)?])
            };
            let mut compiled = compile(f, Some(shapeless));
            let inputs = [Array::from_slice(&[1.0_f32, 1.0], &[2])];
            let out = compiled(&inputs).expect("captured weight compiles");
            eval(&out).expect("eval");
            assert_eq!(out[0].as_slice::<f32>(), &[2.0, 3.0]);
        }
    }
}
