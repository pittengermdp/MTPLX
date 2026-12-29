//! Greedy speculative decoding with the pack's MTP head: `generate_mtpk` of
//! `mtplx/generation.py` at temperature 0 on its batched lane, with the
//! committed MTP history and capture-commit rollback.
//!
//! Each round drafts up to `depth` tokens with the head (each depth feeding
//! the head its own previous output), runs the trunk once over the round's
//! first token and the drafts, accepts the drafts while each equals the
//! argmax of the row before it, and keeps the trunk state of the accepted
//! rows only. The argmax of the last kept row (the correction, or the bonus
//! when every draft held) is the next round's first token. Every emitted token
//! is a trunk argmax, so the output is the greedy output, provided the
//! trunk's multi-row verify rows match its one-row decode rows.
//!
//! A sampled request's round has the same shape: the head's drafts are drawn
//! from its own processed rows, and chain rejection
//! ([`crate::sampling::accept_chain`]) decides how many hold, which leaves
//! every token with the trunk's distribution.

use std::collections::BTreeMap;
use std::time::Instant;

use mtplx_mlx::mlx_rs::Array;
use mtplx_mlx::mlx_rs::ops::concatenate;
use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis};
use mtplx_mlx::mlx_rs::transforms::{async_eval, eval};
use mtplx_mlx::{QuantizedRowStable, QuantizedRows, RowStable, RowStableKernels, narrow};
use serde::{Deserialize, Serialize};

use mtplx_qwen4::{Cache, DraftRow, FreeRows, MtpCache};

use crate::policy::Overlay;
use crate::sampling::{Distribution, RowReads, Sampler};
use crate::{Engine, Error, GenerateOptions, Generation, LaneMode, Result};

#[cfg(test)]
mod class_timing;

/// What the speculation of one generation did (`GenerationStats` fields).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpecStats {
    /// Most drafts per round.
    pub depth: usize,
    /// Drafts made.
    pub drafted_tokens: u64,
    /// Drafts the trunk agreed with.
    pub accepted_drafts: u64,
    /// Trunk forwards over a round's first token and its drafts.
    pub verify_calls: u64,
    /// Drafts made at each depth.
    pub drafted_by_depth: Vec<u64>,
    /// Drafts accepted at each depth.
    pub accepted_by_depth: Vec<u64>,
    /// Verify rounds by their width, when a lane's width can change.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub verify_width_counts: BTreeMap<usize, u64>,
    /// Seconds spent drafting, waiting for the drafts (`propose_ms` over all
    /// rounds). In a batched round, the shared drafts' whole time, which
    /// each lane of the round waited: a sum over lanes counts it per lane.
    #[serde(default)]
    pub draft_seconds: f64,
    /// Seconds from the drafts to the verify's argmaxes on the host, with the
    /// previous round's lazy commit evaluated inside it; in a batched round,
    /// the shared verify's whole time, as for the drafts.
    #[serde(default)]
    pub verify_seconds: f64,
    /// Seconds of host work a sampled round spent turning the rows it read into distributions and, in a block round,
    /// walking the chain: a subset of `verify_seconds`. Zero on the greedy arm, which has no chain to price.
    ///
    /// The rows' ranks and masses are launched with the trunk, so the span starts once they are ready. Counted from
    /// the verify's call it held the whole trunk's wait (21.2 ms a round on a served probe, against 0.674 ms for the
    /// same work alone in `tests/chain_cost.rs`).
    #[serde(default)]
    pub chain_seconds: f64,
    /// Seconds a sampled block verify spent reading the rows' ranks and
    /// masses, including the wait for the trunk's logits. A subset of
    /// `verify_seconds`.
    #[serde(default)]
    pub row_read_seconds: f64,
    /// Seconds a block round spent committing the trunk cache and the
    /// drafter's ring. A subset of `verify_seconds`.
    #[serde(default)]
    pub commit_seconds: f64,
    /// With a trace: each round's verify input (the round's first token, then
    /// its drafts), to line rounds up with another decoder's.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verify_inputs: Vec<Vec<i64>>,
    /// What the lane's context copy did, when its block path drafted from the
    /// prompt. The other counts of drafts leave these rounds out;
    /// `verify_calls` counts them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_copy: Option<crate::copy::CopyStats>,
}

impl SpecStats {
    /// `accepted_drafts / drafted_tokens`, when anything was drafted.
    #[must_use]
    pub fn acceptance_rate(&self) -> Option<f64> {
        (self.drafted_tokens > 0).then(|| count(self.accepted_drafts) / count(self.drafted_tokens))
    }
}

/// A count as a float, saturating far past any real count.
fn count(n: u64) -> f64 {
    u32::try_from(n).map_or(f64::from(u32::MAX), f64::from)
}

/// Token ids as the `[1, n]` int32 array the model's embedding takes.
pub(crate) fn id_array(ids: &[i64]) -> Result<Array> {
    let ids: Vec<i32> = ids
        .iter()
        .map(|&id| i32::try_from(id).map_err(|_| Error::Request(format!("token id {id}"))))
        .collect::<Result<_>>()?;
    let len = i32::try_from(ids.len()).map_err(|_| Error::Request("too many ids".into()))?;
    Ok(Array::from_slice(&ids, &[1, len]))
}

/// Evaluated argmax ids of an int array.
///
/// # Preconditions
///
/// `ids` must be **contiguous** and already evaluated. `as_slice` reads the buffer in
/// order and `mlx-rs` `unwrap`s internally, so a non-contiguous array panics the calling
/// thread rather than returning an error -- and the panic kills the engine thread, leaving
/// the server answering `{"message": "the engine dropped the request"}` with no client-side
/// cause. No unit test can see it, because the fault is in the device-to-host bridge, not
/// the math (measured 2026-12-19 on the speculative verify read).
///
/// Every caller satisfies this by passing an `argmax_axis(x, -1, None)` reduction taken
/// over the last axis after an explicit `eval`/`async_eval`: an innermost-axis reduction
/// writes a fresh stride-1 buffer. It is stated rather than enforced because a
/// `.contiguous()` here would allocate on a hot path to guard a case no caller produces;
/// a caller that instead passes a slice of a sort result -- e.g.
/// `argpartition(...).index((.., ..k))`, which is exactly what panicked -- must
/// `.contiguous()?` at its own read site, as `sampling.rs::row_distributions` does.
pub(crate) fn host_ids(ids: &Array) -> Vec<i64> {
    ids.as_slice::<u32>()
        .iter()
        .map(|&id| i64::from(id))
        .collect()
}

pub(crate) fn rows_i32(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::Request(format!("{n} rows")))
}

impl Engine {
    /// Load the pack's MTP head, for [`Engine::generate_mtp`]; return the
    /// names of the head's tensors it does not read.
    ///
    /// # Errors
    ///
    /// Fails when the pack has no MTP head this port can serve.
    pub fn enable_mtp(&mut self) -> Result<Vec<String>> {
        Ok(self.model.attach_mtp(&self.pack)?)
    }

    /// Whether [`Engine::enable_mtp`] loaded the head.
    #[must_use]
    pub fn mtp_enabled(&self) -> bool {
        self.model.has_mtp()
    }

    /// Greedy generation from `prompt` with MTP drafts of up to `depth`
    /// tokens a round, calling `on_token` with each new id as
    /// [`Engine::generate`] does. The tokens are the greedy ones; the
    /// returned [`Generation`] carries the round statistics.
    ///
    /// # Errors
    ///
    /// Fails without the head, for an empty prompt, a prompt longer than the
    /// context, or when MLX fails.
    pub fn generate_mtp(
        &self,
        prompt: &[i64],
        options: &GenerateOptions<'_>,
        depth: usize,
        on_token: &mut dyn FnMut(i64) -> bool,
    ) -> Result<Generation> {
        self.generate_mtp_observed(prompt, options, depth, on_token, &mut |_, _| {})
    }

    /// [`Engine::generate_mtp`], handing `observe` what
    /// `Model::forward_observed` hands out, trunk forward after trunk forward
    /// (prefill and verify; the head's forwards are not observed).
    ///
    /// # Errors
    ///
    /// As [`Engine::generate_mtp`].
    pub fn generate_mtp_observed(
        &self,
        prompt: &[i64],
        options: &GenerateOptions<'_>,
        depth: usize,
        on_token: &mut dyn FnMut(i64) -> bool,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Generation> {
        let mut lane = self.start_lane(
            prompt,
            options.max_tokens,
            options.stop_ids.clone(),
            options.trace,
            LaneMode::Mtp(depth),
        )?;
        self.run_lane(&mut lane, on_token, observe)?;
        Ok(lane.into_generation())
    }

    /// One chunk of the prompt but its last token through the trunk, keeping
    /// its hidden rows for the head's history.
    pub(crate) fn mtp_prefill_chunk(
        &self,
        chunk: Vec<i64>,
        state: &mut RoundState,
        body_hidden: &mut Vec<Array>,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<()> {
        let (_, hidden) =
            self.model
                .forward_hidden_observed(&[chunk], &mut state.cache, None, observe)?;
        state.cache.async_eval_with([&hidden])?;
        body_hidden.push(hidden);
        Ok(())
    }

    /// After the prompt but its last token is in the trunk (the body, in
    /// chunks, as the one-token path prefills it): run the last token alone,
    /// give the head its history rows `(hidden_t, prompt[t + 1])` of the
    /// body's positions it lacks, and return the first token and its logits.
    ///
    /// The head holds rows `0 .. h` already (none on a cold prefill; a
    /// restore at `c` gives it `c - 1` and `seed`, the trunk's hidden row at
    /// `c - 1`). Its new rows read `seed`, then `body_hidden`, paired with
    /// `prompt[h + 1 ..]`.
    pub(crate) fn mtp_prefill_finish(
        &self,
        prompt: &[i64],
        state: &mut RoundState,
        seed: Option<&Array>,
        body_hidden: &[Array],
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(i64, Array)> {
        let last = *prompt
            .last()
            .ok_or_else(|| Error::Request("the prompt is empty".into()))?;
        let (logits, hidden) = self.model.forward_hidden_observed(
            &[vec![last]],
            &mut state.cache,
            Some(1),
            observe,
        )?;
        let logits = logits.ok_or_else(|| Error::Request("the model returned no logits".into()))?;
        let rows: Vec<&Array> = seed.into_iter().chain(body_hidden).collect();
        if !rows.is_empty() {
            let from = usize::try_from(state.mtp_cache.offset())
                .map_err(|_| Error::Request("a head cache offset below zero".into()))?
                + 1;
            let ids = prompt
                .get(from..)
                .ok_or_else(|| Error::Request(format!("head history from {from}")))?;
            let history = concatenate(&rows, 1)?;
            if history.shape()[1] != rows_i32(ids.len())? {
                return Err(Error::Request(format!(
                    "{} head history rows for {} ids",
                    history.shape()[1],
                    ids.len()
                )));
            }
            // Python appends the prefill history inside an image request's
            // position scope and the decode rows outside it.
            state.mtp_cache.set_vision(state.cache.vision().cloned());
            let appended = self
                .model
                .mtp_forward(&history, &id_array(ids)?, &mut state.mtp_cache);
            state.mtp_cache.set_vision(None);
            appended?;
        }
        let first = argmax_axis(&logits, -1, None)?;
        state.cache.async_eval_with(
            [&first, &hidden]
                .into_iter()
                .chain(state.mtp_cache.arrays()),
        )?;
        first.eval()?;
        state.hidden = hidden;
        let first = host_ids(&first)
            .first()
            .copied()
            .ok_or_else(|| Error::Request("no first token".into()))?;
        Ok((first, logits))
    }

    /// Draft `k` tokens after `primary` with the head, each depth reading
    /// the head's own output of the depth before, and wait for them. At
    /// `k == 0` the head still gets its row of the round
    /// ([`Engine::head_row`]).
    pub(crate) fn draft(&self, primary: i64, k: usize, state: &mut RoundState) -> Result<Vec<i64>> {
        if k == 0 {
            self.head_row(primary, state)?;
            eval(state.mtp_cache.arrays())?;
            return Ok(Vec::new());
        }
        let mut chain_hidden = state.hidden.clone();
        let mut chain_token = id_array(&[primary])?;
        let mut draft_arrays = Vec::with_capacity(k);
        for _ in 0..k {
            chain_hidden =
                self.model
                    .mtp_forward(&chain_hidden, &chain_token, &mut state.mtp_cache)?;
            chain_token = self.model.mtp_pick(&chain_hidden)?;
            hand_over([&chain_token], &state.mtp_cache)?;
            draft_arrays.push(chain_token.clone());
        }
        eval(draft_arrays.iter().chain(state.mtp_cache.arrays()))?;
        Ok(draft_arrays.iter().flat_map(host_ids).collect())
    }

    /// Draft `k` tokens after `primary` for a sampled request: each depth's
    /// token is drawn from the head's processed row, and comes with that row,
    /// which the round's acceptance divides by.
    ///
    /// Each depth is built on the draw the device predicts, so the chain waits
    /// for nothing until it is built. The host then repeats every draw from
    /// the same numbers in float64. Where the two part (a draw within rounding
    /// of an edge) the host's token stands and the drafts after it, which read
    /// the other token, are dropped.
    pub(crate) fn draft_sampled(
        &self,
        primary: i64,
        k: usize,
        state: &mut RoundState,
        sampled: &mut Sampled,
    ) -> Result<(Vec<i64>, Vec<DraftRow>)> {
        if k == 0 {
            return Ok((self.draft(primary, 0, state)?, Vec::new()));
        }
        let law = sampled.sampler.draft_law(sampled.draft_temperature);
        let mut stream = state.hidden.clone();
        let mut token = id_array(&[primary])?;
        let mut depths = Vec::with_capacity(k);
        for _ in 0..k {
            stream = self
                .model
                .mtp_forward(&stream, &token, &mut state.mtp_cache)?;
            let uniform = sampled.sampler.uniform();
            let read = self.model.mtp_draw(&stream, law, narrow(uniform))?;
            hand_over(read.arrays(), &state.mtp_cache)?;
            token = read.picks.clone();
            depths.push((read, uniform));
        }
        eval(state.mtp_cache.arrays())?;
        let (mut drafts, mut rows) = (Vec::with_capacity(k), Vec::with_capacity(k));
        for (read, uniform) in depths {
            let row = RowReads::of(&read, law.top_p)
                .distributions()?
                .pop()
                .ok_or_else(|| Error::Request("a draft without its row".into()))?;
            let draft = row.draw(uniform);
            drafts.push(draft);
            rows.push(DraftRow::from_probs(
                row.ids().to_vec(),
                row.probs().to_vec(),
            ));
            if host_ids(&read.picks) != [draft] {
                break;
            }
        }
        Ok((drafts, rows))
    }

    /// The head's authoritative row of a round that drafts nothing: the row
    /// over (`state.hidden`, `primary`) that a drafting round's first depth
    /// writes, without its logits. Without it the head's history would skip
    /// that position, and its offset would fall one more row behind the
    /// trunk's after each such round (at the context's end, or before a
    /// position a policy overlays).
    pub(crate) fn head_row(&self, primary: i64, state: &mut RoundState) -> Result<()> {
        self.model
            .mtp_forward(&state.hidden, &id_array(&[primary])?, &mut state.mtp_cache)?;
        Ok(())
    }

    /// Run the trunk once over `primary` and `drafts`, capturing what a
    /// commit needs; return the argmax of every row, how many drafts held
    /// (each equal to the argmax of the row before it, an accepted stop id
    /// ending the count) and the rows' logits. Leaves the verify rows' hidden
    /// in `state.hidden` until the round's commit picks the kept one.
    pub(crate) fn verify(
        &self,
        primary: i64,
        drafts: &[i64],
        stop_ids: &std::collections::BTreeSet<i64>,
        state: &mut RoundState,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<(Vec<i64>, usize, Array)> {
        let logits = self.verify_rows(primary, drafts, VerifyRows::OneRow, state, observe)?;
        let targets = argmax_axis(&logits, -1, None)?;
        state.cache.async_eval_with([&targets, &state.hidden])?;
        targets.eval()?;
        let targets = host_ids(&targets);
        let accepted = accept(drafts, &targets, stop_ids);
        Ok((targets, accepted, logits))
    }

    /// Run the trunk once over `primary` and `drafts`, capturing what a commit
    /// needs: the rows' logits, not evaluated, with their hidden rows in
    /// `state.hidden`.
    pub(crate) fn verify_rows(
        &self,
        primary: i64,
        drafts: &[i64],
        verify: VerifyRows,
        state: &mut RoundState,
        observe: &mut dyn FnMut(&str, &Array),
    ) -> Result<Array> {
        let mut ids = Vec::with_capacity(drafts.len() + 1);
        ids.push(primary);
        ids.extend_from_slice(drafts);
        let rows = rows_i32(ids.len())?;
        state.cache.set_capture(true);
        let (logits, hidden) = {
            let _rows = verify.enter();
            self.model
                .forward_hidden_observed(&[ids], &mut state.cache, Some(rows), observe)?
        };
        state.hidden = hidden;
        logits.ok_or_else(|| Error::Request("the model returned no logits".into()))
    }

    /// Keep the trunk rows of the round's first token and its `accepted`
    /// drafts, and give the head its history: its authoritative row of the
    /// round (when it drafted) and the trunk hidden of each accepted draft's
    /// position. `state.hidden` becomes the last kept row's.
    pub(crate) fn commit_round(
        &self,
        accepted: &[i64],
        cycle_offset: i32,
        drafted: bool,
        state: &mut RoundState,
    ) -> Result<()> {
        let verified = state.hidden.shape()[1];
        let keep = rows_i32(accepted.len() + 1)?;
        self.model.commit(&mut state.cache, keep, verified)?;
        if drafted {
            state.mtp_cache.trim_to(cycle_offset + 1);
        }
        if !accepted.is_empty() {
            let rows = state.hidden.index((.., ..keep - 1));
            self.model
                .mtp_forward(&rows, &id_array(accepted)?, &mut state.mtp_cache)?;
        }
        state.hidden = state.hidden.index((.., keep - 1..keep));
        Ok(())
    }
}

/// Launch a draft depth as soon as it is built, so the GPU runs it while the
/// host builds the next one. `MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE`, as Python
/// names it: on unless `0`, `false`, `no` or `off`.
fn hand_over<'a>(made: impl IntoIterator<Item = &'a Array>, head: &'a MtpCache) -> Result<()> {
    static PIPELINE: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switch_on("MTPLX_QWEN4_DRAFT_CHAIN_PIPELINE"));
    if *PIPELINE {
        async_eval(made.into_iter().chain(head.arrays()))?;
    }
    Ok(())
}

/// What an MTP lane of a sampled request draws with.
pub(crate) struct Sampled {
    /// The request's sampler: the target rows, and the lane's one random stream.
    pub(crate) sampler: Sampler,
    /// The temperature of the drafts' rows.
    pub(crate) draft_temperature: f64,
}

/// The laws `sampler` gives a verify's first `rows` rows of `logits`, launched with `cache` and the `hidden` rows the
/// round leaves; an overlaid position is verified alone, and has its row's. The host's share goes to
/// `chain_seconds`: the wait before it is the trunk's.
pub(crate) fn row_laws(
    sampler: &mut Sampler,
    (logits, rows): (&Array, usize),
    (cache, hidden): (&Cache, &Array),
    overlay: Option<&Overlay>,
    stats: &mut SpecStats,
) -> Result<Vec<Distribution>> {
    if overlay.is_some() {
        cache.async_eval_with([logits, hidden])?;
        return Ok(vec![sampler.distribution_of_row(logits, overlay)?]);
    }
    let reads = sampler.row_reads(logits, rows)?;
    cache.async_eval_with(reads.arrays().into_iter().chain([hidden]))?;
    eval(reads.arrays())?;
    let reading = Instant::now();
    let laws = reads.distributions()?;
    stats.chain_seconds += reading.elapsed().as_secs_f64();
    Ok(laws)
}

/// The row-stable mode for an MTP verify forward: on unless
/// `MTPLX_ROW_STABLE_GREEDY_VERIFY` is `0`, `false`, `no` or `off` (Python's
/// switch for diagnostics), with the single-launch forms of
/// [`row_stable_kernels`]. Greedy verifies only, as in Python: see
/// [`VerifyRows`] for a sampled one.
pub(crate) fn row_stable_verify() -> Option<RowStable> {
    row_stable_verify_enabled().then(|| RowStable::enter_with(row_stable_kernels()))
}

/// Whether Python's `MTPLX_ROW_STABLE_GREEDY_VERIFY` switch is on, the
/// quantized-projection row-stability of greedy verify forwards.
pub(crate) fn row_stable_verify_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switch_on("MTPLX_ROW_STABLE_GREEDY_VERIFY"));
    *ENABLED
}

/// Whether greedy verify rounds use production Python's row stability scope:
/// quantized projections row-stable, every other lane on free rows.
///
/// `--profile turbo` sets this, because production's served profile runs its
/// greedy verify with `row_stable_verify`, whose hook covers
/// `mx.quantized_matmul` only. The port's full [`RowStable`] mode remains for
/// non-production profiles and for experiments that ask for it explicitly.
pub(crate) fn production_verify_enabled() -> bool {
    static ENABLED: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        crate::switch_set("MTPLX_RS_PRODUCTION_VERIFY").unwrap_or(false)
    });
    *ENABLED
}

/// The quantized kernel form production's greedy verify takes: Python's
/// `MTPLX_ROW_STABLE_QPRODUCT` picks `qproduct` for 2 to 16 rows, and `qmv`
/// otherwise.
fn row_stable_quantized() -> QuantizedRows {
    static ROWS: std::sync::LazyLock<QuantizedRows> = std::sync::LazyLock::new(|| {
        if crate::switch_on("MTPLX_ROW_STABLE_QPRODUCT") {
            QuantizedRows::Qproduct
        } else {
            QuantizedRows::Qmv
        }
    });
    *ROWS
}

/// How a verify computes its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VerifyRows {
    /// Each as the one-token step it stands for: a greedy round, whose tokens must be one-token decode's.
    OneRow,
    /// Any way ([`FreeRows`]): a sampled round.
    Free,
}

/// The guards of a verify's rows. A production greedy round holds free rows
/// with quantized-only row stability; the port's identity mode holds the
/// full [`RowStable`]; a sampled round holds free rows alone.
pub(crate) struct HeldRows {
    _stable: Option<RowStable>,
    _quantized: Option<QuantizedRowStable>,
    _free: Option<FreeRows>,
}

impl VerifyRows {
    /// Hold the mode until the guards drop. `MTPLX_ROW_STABLE_SAMPLED_VERIFY=1` gives a sampled round its one-row
    /// steps' rows too, which is what one costs against the other.
    pub(crate) fn enter(self) -> HeldRows {
        static HELD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            crate::switch_set("MTPLX_ROW_STABLE_SAMPLED_VERIFY").unwrap_or(false)
        });
        if production_verify_enabled() {
            return match self {
                Self::Free if !*HELD => HeldRows {
                    _stable: None,
                    _quantized: None,
                    _free: Some(FreeRows::enter()),
                },
                Self::OneRow => HeldRows {
                    _stable: None,
                    _quantized: row_stable_verify_enabled()
                        .then(|| QuantizedRowStable::enter_with(row_stable_quantized())),
                    _free: Some(FreeRows::enter()),
                },
                Self::Free => HeldRows {
                    _stable: row_stable_verify(),
                    _quantized: None,
                    _free: None,
                },
            };
        }
        match self {
            Self::Free if !*HELD => HeldRows {
                _stable: None,
                _quantized: None,
                _free: Some(FreeRows::enter()),
            },
            Self::OneRow | Self::Free => HeldRows {
                _stable: row_stable_verify(),
                _quantized: None,
                _free: None,
            },
        }
    }
}

/// The single-launch forms row-stable forwards use, each on unless its
/// switch is `0`, `false`, `no` or `off`: `MTPLX_ROW_STABLE_QMV` (quantized
/// projections), `MTPLX_ROW_STABLE_QPRODUCT` (their 2-to-16-row kernel, under
/// `MTPLX_ROW_STABLE_QMV`),
/// `MTPLX_ROW_STABLE_DENSE_GEMV` (dense projections) and
/// `MTPLX_ROW_STABLE_ATTENTION_GROUPS` (attention). Read once.
pub(crate) fn row_stable_kernels() -> RowStableKernels {
    static KERNELS: std::sync::LazyLock<RowStableKernels> =
        std::sync::LazyLock::new(|| RowStableKernels {
            quantized: if !crate::switch_on("MTPLX_ROW_STABLE_QMV") {
                QuantizedRows::PerRow
            } else if crate::switch_on("MTPLX_ROW_STABLE_QPRODUCT") {
                QuantizedRows::Qproduct
            } else {
                QuantizedRows::Qmv
            },
            dense: crate::switch_on("MTPLX_ROW_STABLE_DENSE_GEMV"),
            attention: crate::switch_on("MTPLX_ROW_STABLE_ATTENTION_GROUPS"),
        });
    *KERNELS
}

/// How many of `drafts` hold: each must equal the trunk's argmax of the row
/// before it (`targets`), and an accepted stop id ends the count.
pub(crate) fn accept(
    drafts: &[i64],
    targets: &[i64],
    stop_ids: &std::collections::BTreeSet<i64>,
) -> usize {
    let mut accepted = 0;
    for (draft, target) in drafts.iter().zip(targets) {
        if draft != target {
            break;
        }
        accepted += 1;
        if stop_ids.contains(draft) {
            break;
        }
    }
    accepted
}

/// The trunk and head caches of a generation, and the trunk hidden the next
/// draft reads.
pub(crate) struct RoundState {
    pub(crate) cache: Cache,
    pub(crate) mtp_cache: MtpCache,
    pub(crate) hidden: Array,
}

impl SpecStats {
    /// Count a round that drafted `drafted` tokens and accepted `accepted`.
    pub(crate) fn record(&mut self, drafted: usize, accepted: usize) {
        self.verify_calls += 1;
        self.drafted_tokens += u64::try_from(drafted).unwrap_or(u64::MAX);
        self.accepted_drafts += u64::try_from(accepted).unwrap_or(u64::MAX);
        for slot in self.drafted_by_depth.iter_mut().take(drafted) {
            *slot += 1;
        }
        for slot in self.accepted_by_depth.iter_mut().take(accepted) {
            *slot += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpecStats;
    use mtplx_mlx::mlx_rs::Array;
    use mtplx_mlx::mlx_rs::transforms::eval;
    use mtplx_qwen4::Cache;

    #[test]
    fn acceptance_rate_is_accepted_over_drafted() {
        let mut stats = SpecStats::default();
        assert_eq!(stats.acceptance_rate(), None);
        stats.drafted_tokens = 8;
        stats.accepted_drafts = 6;
        assert_eq!(stats.acceptance_rate(), Some(0.75));
    }

    /// Phase 5 item 8's GQA-sharing SDPA lane on the trunk, both arms in one
    /// process (the pack loads once), over the repository's README repeated:
    ///
    /// - **Natural text, verify-shaped.** From prefixes of 200, 1,000 (rows
    ///   crossing MLX's one-pass/two-pass boundary), 6,144 and 12,288 tokens,
    ///   two caches take the same greedy verify forwards (2, 3, 4, 5, 8, 9
    ///   and 16 rows in turn, every row kept), one with the lane and one
    ///   without. Prints how many rows' logits are bit-identical, the mean
    ///   and largest KL of the lane's rows from the stock rows, top-1
    ///   agreement and each arm's next-token accuracy on the text.
    /// - **Verify-step timing.** Milliseconds per greedy verify forward at 3,
    ///   5 and 8 rows and five history lengths, the arms interleaved (the
    ///   order swapping each round): the forward under
    ///   [`super::row_stable_verify`], then its argmaxes and the cache
    ///   evaluated, as a verify runs it. The commit of the round's first row
    ///   after each forward is evaluated off the clock, so the cache stays a
    ///   prefix of the text. Each row count starts from a fresh prefill, so a
    ///   history drifts by at most the 80 forwards of its rounds: 1,960
    ///   stays dense (QSA masks start past about 2,051 tokens) and 4,100 and
    ///   8,100 run QSA's row masks. Prints each arm's min and median and the
    ///   median of the rounds' paired differences (stock minus lane, the two
    ///   forwards of a round one position apart) with its quartiles.
    ///
    /// A measuring instrument, not a check; it loads the pack, so it runs only
    /// by hand, under the machine's test-copy rules:
    /// `MTPLX_VERIFY_TIMING_PACK=<pack> cargo test --release -p mtplx-engine
    /// verify_step_timing -- --ignored --nocapture`
    #[test]
    #[ignore = "loads a pack; timing on an idle GPU"]
    fn verify_step_timing() -> Outcome {
        let Some(pack) = std::env::var_os("MTPLX_VERIFY_TIMING_PACK") else {
            eprintln!("skipped: set MTPLX_VERIFY_TIMING_PACK");
            return Ok(());
        };
        let caps = crate::memory::apply();
        eprintln!("memory caps: {caps:?}");
        let engine = crate::Engine::load(std::path::Path::new(&pack))?;
        let model = engine.model();
        let text =
            std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../README.md"))?;
        let once: Vec<i64> = engine
            .tokenizer()
            .encode(text, false)?
            .get_ids()
            .iter()
            .map(|&id| i64::from(id))
            .collect();
        let ids: Vec<i64> = once.iter().copied().cycle().take(16_384).collect();
        for prefix in [200_usize, 1000, 6144, 12_288] {
            natural_text_rows(model, &ids, prefix)?;
        }
        eprintln!(
            "lane after the text: {:?}",
            mtplx_qwen4::gqa_verify::stats()
        );
        for history in [300_usize, 1500, 1960, 4100, 8100] {
            step_timing(model, &ids, history)?;
        }
        eprintln!("lane: {:?}", mtplx_qwen4::gqa_verify::stats());
        Ok(())
    }

    type Outcome<T = ()> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

    /// A cache holding `ids[..prefix]`, prefilled in 512-token forwards.
    fn prefilled(model: &mtplx_qwen4::Model, ids: &[i64], prefix: usize) -> crate::Result<Cache> {
        let mut cache = model.new_cache();
        for chunk in ids[..prefix].chunks(512) {
            model.forward(&[chunk.to_vec()], &mut cache, None)?;
            cache.eval()?;
        }
        Ok(cache)
    }

    /// One greedy verify forward of `verify` with the lane on or off, as a
    /// verify enters it.
    fn verify_forward(
        model: &mtplx_qwen4::Model,
        cache: &mut Cache,
        verify: &[i64],
        lane: bool,
    ) -> Outcome<Array> {
        let width = i32::try_from(verify.len())?;
        let _row_stable = super::row_stable_verify();
        let _lane = mtplx_qwen4::GqaVerifySdpa::force(lane);
        Ok(model
            .forward(&[verify.to_vec()], cache, Some(width))?
            .ok_or("no logits")?)
    }

    /// The natural-text part of [`verify_step_timing`] from one prefix.
    fn natural_text_rows(model: &mtplx_qwen4::Model, ids: &[i64], prefix: usize) -> Outcome {
        use mtplx_mlx::mlx_rs::Dtype;
        use mtplx_mlx::mlx_rs::ops::indexing::{IndexOp, argmax_axis};
        let mut caches = [
            prefilled(model, ids, prefix)?,
            prefilled(model, ids, prefix)?,
        ];
        let (mut rows_seen, mut identical, mut agree) = (0_usize, 0_usize, 0_usize);
        let mut correct = [0_usize; 2];
        let (mut kl_sum, mut kl_max) = (0.0_f64, 0.0_f32);
        let mut position = prefix;
        for step in 0..35 {
            let rows = [2_usize, 3, 4, 5, 8, 9, 16][step % 7];
            let verify = &ids[position..position + rows];
            let mut logits = Vec::new();
            for (cache, lane) in caches.iter_mut().zip([true, false]) {
                let out = verify_forward(model, cache, verify, lane)?.as_dtype(Dtype::Float32)?;
                cache.eval()?;
                logits.push(out);
            }
            let (lane, stock) = (&logits[0], &logits[1]);
            let diff = lane.subtract(stock)?.abs()?.max_axis(-1, false)?;
            let log_lane = lane.subtract(lane.logsumexp_axis(-1, true)?)?;
            let log_stock = stock.subtract(stock.logsumexp_axis(-1, true)?)?;
            let kl = log_stock
                .exp()?
                .multiply(log_stock.subtract(&log_lane)?)?
                .sum_axis(-1, false)?;
            let tops = [argmax_axis(lane, -1, None)?, argmax_axis(stock, -1, None)?];
            eval([&diff, &kl, &tops[0], &tops[1]])?;
            let tops = [super::host_ids(&tops[0]), super::host_ids(&tops[1])];
            for row in 0..rows {
                let index = i32::try_from(row)?;
                let row_kl = kl.index((.., index)).item_exact::<f32>();
                identical += usize::from(diff.index((.., index)).item_exact::<f32>() == 0.0);
                kl_sum += f64::from(row_kl);
                kl_max = kl_max.max(row_kl);
                agree += usize::from(tops[0][row] == tops[1][row]);
                for (arm, top) in tops.iter().enumerate() {
                    correct[arm] += usize::from(top[row] == ids[position + row + 1]);
                }
            }
            rows_seen += rows;
            position += rows;
        }
        let count = f64::from(u32::try_from(rows_seen)?);
        let share = |n: usize| -> std::result::Result<f64, std::num::TryFromIntError> {
            Ok(100.0 * f64::from(u32::try_from(n)?) / count)
        };
        eprintln!(
            "natural text from {prefix}: {rows_seen} rows, {identical} bit-identical, KL mean \
             {:.3e} max {kl_max:.3e}, top-1 agreement {:.2}%, next-token accuracy lane {:.2}% \
             stock {:.2}%",
            kl_sum / count,
            share(agree)?,
            share(correct[0])?,
            share(correct[1])?
        );
        Ok(())
    }

    /// The timing part of [`verify_step_timing`] at one history length.
    fn step_timing(model: &mtplx_qwen4::Model, ids: &[i64], history: usize) -> Outcome {
        use mtplx_mlx::mlx_rs::ops::indexing::argmax_axis;
        use std::time::Instant;
        const ROUNDS: usize = 40;
        const WARMUP: usize = 6;
        let quantile = |sorted: &[f64], q: usize| sorted[(sorted.len() - 1) * q / 4];
        for rows in [3_usize, 5, 8] {
            let width = i32::try_from(rows)?;
            let mut cache = prefilled(model, ids, history)?;
            let mut position = history;
            let mut millis = [Vec::new(), Vec::new()];
            for round in 0..ROUNDS {
                let order = if round % 2 == 0 {
                    [true, false]
                } else {
                    [false, true]
                };
                for lane in order {
                    cache.set_capture(true);
                    let started = Instant::now();
                    let logits =
                        verify_forward(model, &mut cache, &ids[position..position + rows], lane)?;
                    let targets = argmax_axis(&logits, -1, None)?;
                    cache.async_eval_with([&targets])?;
                    targets.eval()?;
                    let elapsed = started.elapsed().as_secs_f64() * 1e3;
                    model.commit(&mut cache, 1, width)?;
                    cache.eval()?;
                    position += 1;
                    if round >= WARMUP {
                        millis[usize::from(!lane)].push(elapsed);
                    }
                }
            }
            let mut gains: Vec<f64> = millis[1]
                .iter()
                .zip(&millis[0])
                .map(|(stock, lane)| stock - lane)
                .collect();
            gains.sort_by(f64::total_cmp);
            let faster = gains.iter().filter(|&&gain| gain > 0.0).count();
            let [lane, stock] = millis.map(|mut times| {
                times.sort_by(f64::total_cmp);
                (times[0], quantile(&times, 2))
            });
            eprintln!(
                "{rows} rows at {history}: lane {:.3} / {:.3} ms, stock {:.3} / {:.3} ms \
                 (min / median); paired gain {:.3} ms (quartiles {:.3} to {:.3}), lane \
                 faster in {faster} of {}",
                lane.0,
                lane.1,
                stock.0,
                stock.1,
                quantile(&gains, 2),
                quantile(&gains, 1),
                quantile(&gains, 3),
                gains.len()
            );
        }
        Ok(())
    }
}
