//! The GPU's P-state ladder, the port of Python's `GPUPState` and
//! `GPUPStateTable` (`mtplx/overdrive.py`): the operating points the
//! `IORegistry`'s `pmgr` node advertises and the Overdrive tiers derived from
//! them.
//!
//! Also the readers built on it, all unprivileged and read-only: P-state
//! discovery ([`discover_gpu_pstates`]), the residency math
//! ([`compute_weighted_gpu_freq_mhz`], [`compute_gpu_cltm_clamp`]) and the
//! `libIOReport` `GPU Stats` sampler ([`IoReportGpuSampler`],
//! [`sample_gpu_freq_mhz`]).

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::Duration;

use regex::Regex;

use crate::audit::round_i64;
use crate::iokit::{self, CfRef, ChannelRead, IoReportSubscription};
use crate::machine::sys_platform;
use crate::{py_round, py_strip, wide_f64};

/// One active GPU DVFS operating point, 1-indexed to match `IOReport`'s
/// `P1`..`PN`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPState {
    /// The state's index, from 1.
    pub index: u32,
    /// Its frequency.
    pub freq_mhz: u32,
    /// Its voltage.
    pub voltage_mv: u32,
}

/// The hardware-discovered P-state ladder and the Overdrive tiers derived
/// from it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuPStateTable {
    /// The ladder, slowest first.
    pub pstates: Vec<GpuPState>,
    /// The floor tier's frequency.
    pub floor_freq_mhz: Option<u32>,
    /// The mid tier's frequency.
    pub mid_freq_mhz: Option<u32>,
    /// The max tier's frequency.
    pub max_freq_mhz: Option<u32>,
    /// The `pmgr` property the ladder was read from.
    pub source_property: Option<String>,
    /// The lowest frequency, when it differs from the first state's.
    pub min_freq_mhz: Option<u32>,
    /// The frequency below which the firmware's clamp (CLTM) counts.
    pub cltm_floor_freq_mhz: Option<u32>,
}

/// `IOReport` `GPUPH` state names that mean the GPU is idle.
const IDLE_STATE_NAMES: [&str; 4] = ["OFF", "IDLE", "DOWN", "P0"];

impl GpuPStateTable {
    /// Python's `_EMPTY_PSTATE_TABLE`: no ladder, no tiers.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Whether any P-state was found.
    #[must_use]
    pub fn available(&self) -> bool {
        !self.pstates.is_empty()
    }

    /// The lowest frequency: `min_freq_mhz`, else the first state's.
    #[must_use]
    pub fn resolved_min_freq_mhz(&self) -> Option<u32> {
        self.min_freq_mhz
            .or_else(|| self.pstates.first().map(|state| state.freq_mhz))
    }

    /// The CLTM floor: `cltm_floor_freq_mhz`, else the floor tier.
    #[must_use]
    pub fn resolved_cltm_floor_freq_mhz(&self) -> Option<u32> {
        self.cltm_floor_freq_mhz.or(self.floor_freq_mhz)
    }

    /// The ladder as `(freq_mhz, voltage_mv)` pairs.
    #[must_use]
    pub fn as_pairs(&self) -> Vec<(u32, u32)> {
        self.pstates
            .iter()
            .map(|state| (state.freq_mhz, state.voltage_mv))
            .collect()
    }

    /// Map an `IOReport` `GPUPH` state name (`OFF`, `P1`..`PN`, or a label
    /// carrying `<n> MHz`) to its frequency; 0 for the idle states.
    ///
    /// # Panics
    ///
    /// Never: the two patterns are constant and valid.
    #[must_use]
    pub fn freq_for_state_name(&self, state_name: &str) -> Option<u32> {
        static PSTATE_INDEX: OnceLock<Regex> = OnceLock::new();
        static MHZ_LABEL: OnceLock<Regex> = OnceLock::new();
        let clean = py_strip(state_name);
        if clean.is_empty() {
            return None;
        }
        if IDLE_STATE_NAMES.contains(&clean.to_uppercase().as_str()) {
            return Some(0);
        }
        let index =
            PSTATE_INDEX.get_or_init(|| Regex::new(r"(?i)^[PVF](\d+)$").expect("a valid pattern"));
        if let Some(found) = index.captures(clean) {
            let index: usize = found[1].parse().ok()?;
            return (1..=self.pstates.len())
                .contains(&index)
                .then(|| self.pstates[index - 1].freq_mhz);
        }
        let label = MHZ_LABEL
            .get_or_init(|| Regex::new(r"(?i)(\d+(?:\.\d+)?)\s*mhz").expect("a valid pattern"));
        let found = label.captures(clean)?;
        let mhz: f64 = found[1].parse().ok()?;
        u32::try_from(round_i64(mhz)).ok()
    }
}

/// The `pmgr` properties that may hold the GPU ladder, in Python's order of
/// preference (`_GPU_PSTATE_CANDIDATE_PROPS`): `voltage-states9` is the
/// canonical one on M1 to M5, the other two are fallbacks.
pub const GPU_PSTATE_CANDIDATE_PROPS: [&str; 3] =
    ["voltage-states9", "voltage-states31", "voltage-states14"];

/// Python's `_normalize_freq_to_mhz`: a raw `voltage-states*` frequency in
/// Hz, kHz or MHz as whole MHz. `0xFFFFFFFF` (the sentinel) and values under
/// 50 (placeholder rails) give `None`, 0 gives 0, and anything outside
/// 100..=5000 MHz after scaling gives `None`. Scaling rounds ties to even, as
/// Python's `round`.
#[must_use]
pub fn normalize_freq_to_mhz(freq_raw: u32) -> Option<u32> {
    if freq_raw == u32::MAX {
        return None;
    }
    if freq_raw == 0 {
        return Some(0);
    }
    let mhz = if freq_raw >= 10_000_000 {
        round_i64(f64::from(freq_raw) / 1_000_000.0)
    } else if freq_raw >= 10_000 {
        round_i64(f64::from(freq_raw) / 1_000.0)
    } else if freq_raw >= 50 {
        i64::from(freq_raw)
    } else {
        return None;
    };
    u32::try_from(mhz)
        .ok()
        .filter(|mhz| (100..=5000).contains(mhz))
}

/// Python's `_derive_frequency_tiers`: `(floor, mid, max)` MHz. One state is
/// all three tiers; two give `(P1, P1, P2)`; three `(P1, P2, P3)`. From four
/// states on, max is the top state, the floor is the true CLTM clamp floor
/// `P3` (index `min(2, n - 3)`), and mid the state below max closest to 78%
/// of max (above the floor where one is; the faster one on a tie).
#[must_use]
pub fn derive_frequency_tiers(pstates: &[GpuPState]) -> (Option<u32>, Option<u32>, Option<u32>) {
    let (Some(first), Some(last)) = (pstates.first(), pstates.last()) else {
        return (None, None, None);
    };
    let max_freq = last.freq_mhz;
    match pstates.len() {
        1 => return (Some(max_freq), Some(max_freq), Some(max_freq)),
        2 => return (Some(first.freq_mhz), Some(first.freq_mhz), Some(max_freq)),
        3 => {
            return (
                Some(first.freq_mhz),
                Some(pstates[1].freq_mhz),
                Some(max_freq),
            );
        }
        _ => {}
    }
    let below_max = &pstates[..pstates.len() - 1];
    let floor_freq = pstates[2.min(pstates.len() - 3)].freq_mhz;
    let mid_target = 0.78 * f64::from(max_freq);
    let mut candidates: Vec<&GpuPState> = below_max
        .iter()
        .filter(|state| state.freq_mhz > floor_freq)
        .collect();
    if candidates.is_empty() {
        candidates = below_max
            .iter()
            .filter(|state| state.freq_mhz >= floor_freq)
            .collect();
    }
    if candidates.is_empty() {
        candidates = below_max.iter().collect();
    }
    // Python's `min` keyed on `(abs(freq - target), -freq)`: the first state
    // with the smallest key wins.
    let key = |state: &GpuPState| {
        (
            (f64::from(state.freq_mhz) - mid_target).abs(),
            -i64::from(state.freq_mhz),
        )
    };
    let mut best: Option<&GpuPState> = None;
    for state in candidates {
        let better = best.is_none_or(|best| {
            let (distance, neg_freq) = key(state);
            let (best_distance, best_neg_freq) = key(best);
            distance
                .total_cmp(&best_distance)
                .then(neg_freq.cmp(&best_neg_freq))
                .is_lt()
        });
        if better {
            best = Some(state);
        }
    }
    let mid_freq = best.map(|state| state.freq_mhz);
    (Some(floor_freq), mid_freq, Some(max_freq))
}

/// Python's `parse_voltage_states_bytes`: little-endian `<II` `(freq,
/// voltage_mv)` pairs into a ladder sorted by frequency, with and without a
/// leading `(0, mv)` OFF entry. An empty, short or unaligned buffer, a
/// voltage above 3000 mV (other than the `0xFFFFFFFF` sentinel, read as 0)
/// or no usable frequency gives the empty table; a duplicate frequency keeps
/// its first voltage.
#[must_use]
pub fn parse_voltage_states_bytes(raw: &[u8], source_property: &str) -> GpuPStateTable {
    if raw.len() < 8 || !raw.len().is_multiple_of(8) {
        return GpuPStateTable::empty();
    }
    let mut by_freq: BTreeMap<u32, u32> = BTreeMap::new();
    for pair in raw.chunks_exact(8) {
        let freq_raw = u32::from_le_bytes([pair[0], pair[1], pair[2], pair[3]]);
        let volt_raw = u32::from_le_bytes([pair[4], pair[5], pair[6], pair[7]]);
        let volt_mv = if volt_raw == u32::MAX {
            0
        } else if volt_raw <= 3000 {
            volt_raw
        } else {
            // A wild voltage (arbitrary ASCII or corrupted bytes).
            return GpuPStateTable::empty();
        };
        if freq_raw == 0 {
            // The explicit OFF/idle state.
            continue;
        }
        let Some(freq_mhz) = normalize_freq_to_mhz(freq_raw) else {
            continue;
        };
        by_freq.entry(freq_mhz).or_insert(volt_mv);
    }
    if by_freq.is_empty() {
        return GpuPStateTable::empty();
    }
    let pstates: Vec<GpuPState> = by_freq
        .into_iter()
        .zip(1..)
        .map(|((freq_mhz, voltage_mv), index)| GpuPState {
            index,
            freq_mhz,
            voltage_mv,
        })
        .collect();
    let (floor, mid, max) = derive_frequency_tiers(&pstates);
    let min = pstates.first().map(|state| state.freq_mhz);
    GpuPStateTable {
        pstates,
        floor_freq_mhz: floor,
        mid_freq_mhz: mid,
        max_freq_mhz: max,
        source_property: Some(source_property.to_owned()),
        min_freq_mhz: min,
        cltm_floor_freq_mhz: floor,
    }
}

/// Python's `_compute_weighted_gpu_freq_mhz`: the residency-weighted active
/// GPU clock (MHz) and the active share of the residency, as `powermetrics`
/// "GPU HW active frequency". `(Some(mhz), ratio)` when any active residency
/// elapsed, `(Some(0), 0.0)` when the GPU was all idle, `(None, 0.0)` when no
/// usable residency exists. Non-positive residencies and unknown state names
/// are ignored. The ratio is not rounded; the clock rounds ties to even.
#[must_use]
pub fn compute_weighted_gpu_freq_mhz(
    state_residencies: &[(String, i64)],
    pstates: &GpuPStateTable,
) -> (Option<u32>, f64) {
    if state_residencies.is_empty() || !pstates.available() {
        return (None, 0.0);
    }
    let mut idle_res: i128 = 0;
    let mut active_res: i128 = 0;
    let mut weighted_sum = 0.0_f64;
    for (state_name, residency) in state_residencies {
        let res = *residency;
        if res <= 0 {
            continue;
        }
        let Some(freq) = pstates.freq_for_state_name(state_name) else {
            continue;
        };
        if freq == 0 {
            idle_res += i128::from(res);
        } else {
            active_res += i128::from(res);
            weighted_sum += wide_f64(i128::from(freq) * i128::from(res));
        }
    }
    let total_res = idle_res + active_res;
    if total_res <= 0 {
        return (None, 0.0);
    }
    if active_res <= 0 {
        return (Some(0), 0.0);
    }
    let mean = round_i64(weighted_sum / wide_f64(active_res));
    (
        Some(u32::try_from(mean).unwrap_or(u32::MAX)),
        wide_f64(active_res) / wide_f64(total_res),
    )
}

/// Python's `_compute_gpu_cltm_clamp`: the share (0..100, one decimal) of
/// the active `GPU_CLTM` residency the firmware spent clamped, and the
/// dominant clamped state as `"P3 · 636 MHz"`. Idle states are ignored; the
/// active denominator is `NO_CLTM` plus the clamped `P1..PN`. `(Some(0.0),
/// None)` when unclamped, `(None, None)` when no active residency elapsed.
/// The dominant state has the most residency, then the lowest frequency,
/// then the greatest label.
#[must_use]
pub fn compute_gpu_cltm_clamp(
    state_residencies: &[(String, i64)],
    pstates: &GpuPStateTable,
) -> (Option<f64>, Option<String>) {
    if state_residencies.is_empty() || !pstates.available() {
        return (None, None);
    }
    let mut unclamped_res: i128 = 0;
    let mut clamped_res: i128 = 0;
    // Python's `(res, -freq, label)` tuple, compared lexicographically.
    let mut best_state: Option<(i64, i64, String)> = None;
    for (state_name, residency) in state_residencies {
        let res = *residency;
        if res <= 0 {
            continue;
        }
        let clean = py_strip(state_name).to_uppercase();
        if clean.is_empty() || IDLE_STATE_NAMES.contains(&clean.as_str()) {
            continue;
        }
        if clean == "NO_CLTM" {
            unclamped_res += i128::from(res);
            continue;
        }
        let Some(freq) = pstates.freq_for_state_name(&clean).filter(|&freq| freq > 0) else {
            continue;
        };
        clamped_res += i128::from(res);
        let candidate = (res, -i64::from(freq), format!("{clean} \u{b7} {freq} MHz"));
        if best_state.as_ref().is_none_or(|best| candidate > *best) {
            best_state = Some(candidate);
        }
    }
    let total_active = unclamped_res + clamped_res;
    if total_active <= 0 {
        return (None, None);
    }
    let Some(best_state) = best_state.filter(|_| clamped_res > 0) else {
        return (Some(0.0), None);
    };
    let pct = 100.0 * wide_f64(clamped_res) / wide_f64(total_active);
    (Some(py_round(pct, 1)), Some(best_state.2))
}

/// A channel's `(state name, residency)` list, in `IOReport` order.
pub type Residencies = Vec<(String, i64)>;

/// One `IOReport` channel of a `GPU Stats` delta sample: its name and its
/// `(state, residency)` list.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GpuChannel {
    /// The channel's name (`GPUPH`, `GPU_CLTM`, …).
    pub name: String,
    /// Its states and their residencies, in order.
    pub states: Residencies,
}

/// Python's `IOReportGPUSampler._extract_channel_residencies_from_delta`:
/// `(GPUPH residencies, GPU_CLTM residencies)` from a delta sample of
/// `count` channels. A lone channel of any name stands in for `GPUPH`
/// when the sample holds exactly one channel; a channel with no states is
/// skipped; the walk stops once both are found (a later channel of the same
/// name replaces an earlier one until then).
#[must_use]
pub fn split_gpu_residencies(count: usize, channels: &[GpuChannel]) -> (Residencies, Residencies) {
    let mut gpuph: Residencies = Vec::new();
    let mut cltm: Residencies = Vec::new();
    let mut fallback_gpuph: Residencies = Vec::new();
    for channel in channels {
        let is_gpuph = channel.name == "GPUPH";
        let is_cltm = channel.name == "GPU_CLTM";
        if !is_gpuph && !is_cltm && (count != 1 || !fallback_gpuph.is_empty()) {
            continue;
        }
        if channel.states.is_empty() {
            continue;
        }
        let residencies = channel.states.clone();
        if is_gpuph {
            gpuph = residencies;
        } else if is_cltm {
            cltm = residencies;
        } else if count == 1 {
            fallback_gpuph = residencies;
        }
        if !gpuph.is_empty() && !cltm.is_empty() {
            break;
        }
    }
    let gpuph = if gpuph.is_empty() {
        fallback_gpuph
    } else {
        gpuph
    };
    (gpuph, cltm)
}

/// Python's `_CACHED_DARWIN_PSTATES`: the in-process discovery, kept once it
/// found a ladder.
static CACHED_DARWIN_PSTATES: Mutex<Option<GpuPStateTable>> = Mutex::new(None);

/// Python's `_discover_gpu_pstates_iokit`: the first candidate property of
/// the `pmgr` node that parses into a ladder, read in-process (no
/// subprocess, no privilege).
fn discover_gpu_pstates_iokit() -> GpuPStateTable {
    if sys_platform() != "darwin" {
        return GpuPStateTable::empty();
    }
    let found = iokit::pmgr_properties(&GPU_PSTATE_CANDIDATE_PROPS);
    for prop in GPU_PSTATE_CANDIDATE_PROPS {
        if let Some((_, raw)) = found.iter().find(|(key, _)| key == prop)
            && !raw.is_empty()
        {
            let table = parse_voltage_states_bytes(raw, prop);
            if table.available() {
                return table;
            }
        }
    }
    GpuPStateTable::empty()
}

/// Python's `discover_gpu_pstates()`: this Mac's GPU ladder from the
/// `IORegistry` `pmgr` node, read in-process and cached for the process once
/// found; the empty table off macOS or when the registry cannot be read.
#[must_use]
pub fn discover_gpu_pstates() -> GpuPStateTable {
    discover_gpu_pstates_on(None)
}

/// Python's `discover_gpu_pstates(platform=...)`: `platform` stands in for
/// `sys.platform` (`None` reads it). Anything but `darwin` gives the empty
/// table; the in-process read and its cache run when `platform` is `None`
/// or this is macOS.
///
/// Python then falls back to running `/usr/sbin/ioreg -ar -d 2 -c
/// AppleARMIODevice` when subprocesses are allowed (and parses `ioreg_bytes`
/// when a caller passes them); that fallback is not ported, so a failed
/// in-process read gives the empty table here whatever `allow_subprocess`
/// Python would have been given.
///
/// # Panics
///
/// Never: a poisoned cache lock is recovered.
#[must_use]
pub fn discover_gpu_pstates_on(platform: Option<&str>) -> GpuPStateTable {
    let effective = platform.unwrap_or(sys_platform());
    if effective != "darwin" {
        return GpuPStateTable::empty();
    }
    if platform.is_none() || sys_platform() == "darwin" {
        let cached = CACHED_DARWIN_PSTATES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        if let Some(cached) = cached {
            return cached;
        }
        let in_proc = discover_gpu_pstates_iokit();
        if in_proc.available() {
            *CACHED_DARWIN_PSTATES
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(in_proc.clone());
            return in_proc;
        }
    }
    GpuPStateTable::empty()
}

/// The sampler's state, behind its one lock: Python's attributes.
#[derive(Default)]
struct GpuSamplerState {
    pstates: Option<GpuPStateTable>,
    initialized: bool,
    available: bool,
    subscription: Option<IoReportSubscription>,
    prev_sample: Option<CfRef>,
    last_cltm_clamped_pct: Option<f64>,
    last_cltm_pstate: Option<String>,
}

impl GpuSamplerState {
    /// Python's `_init_locked`: subscribe once (lazily). A failed first try
    /// stays failed until [`IoReportGpuSampler::close`].
    fn init(&mut self) -> bool {
        if self.initialized {
            return self.available;
        }
        self.initialized = true;
        if sys_platform() != "darwin" {
            return false;
        }
        let table = self.pstates.get_or_insert_with(discover_gpu_pstates);
        if !table.available() {
            return false;
        }
        // The whole `GPU Stats` group, so `GPUPH` and `GPU_CLTM` share one
        // delta; the performance-states subgroup only when that fails.
        match IoReportSubscription::new("GPU Stats", Some("GPU Performance States")) {
            Some((subscription, first_sample)) => {
                self.subscription = Some(subscription);
                self.prev_sample = Some(first_sample);
                self.available = true;
            }
            None => self.available = false,
        }
        self.available
    }
}

/// The `(GPUPH, GPU_CLTM)` residencies of a `GPU Stats` delta sample: the
/// two named channels, or a lone channel of any name, read with their states.
fn gpu_residencies(
    subscription: &IoReportSubscription,
    delta: &CfRef,
) -> (Residencies, Residencies) {
    let (count, channels) = subscription.channels(delta, |name, count| {
        if name == "GPUPH" || name == "GPU_CLTM" || count == 1 {
            ChannelRead::States
        } else {
            ChannelRead::Skip
        }
    });
    let channels: Vec<GpuChannel> = channels
        .into_iter()
        .map(|channel| GpuChannel {
            name: channel.name,
            states: channel.states,
        })
        .collect();
    split_gpu_residencies(count, &channels)
}

/// Python's `IOReportGPUSampler`: an unprivileged `libIOReport` sampler of
/// the GPU's active clock (`GPUPH`) and firmware clamp residency
/// (`GPU_CLTM`). It subscribes lazily on first use, keeps the last sample as
/// the baseline of the next delta, and owns every CoreFoundation object it
/// holds (released on [`close`](Self::close) or drop). Every method takes
/// the one lock, as Python's.
pub struct IoReportGpuSampler {
    state: Mutex<GpuSamplerState>,
}

impl IoReportGpuSampler {
    /// A sampler over `pstates`; `None` discovers the ladder on first use.
    #[must_use]
    pub fn new(pstates: Option<GpuPStateTable>) -> Self {
        Self {
            state: Mutex::new(GpuSamplerState {
                pstates,
                ..GpuSamplerState::default()
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, GpuSamplerState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Python's `available` property: subscribe if not yet tried, and say
    /// whether the subscription stands (it takes the first baseline sample).
    #[must_use]
    pub fn available(&self) -> bool {
        self.lock().init()
    }

    /// Python's `sample_cltm_since_last`: the CLTM clamp share and dominant
    /// state from the last delta that had active `GPU_CLTM` residency.
    #[must_use]
    pub fn sample_cltm_since_last(&self) -> (Option<f64>, Option<String>) {
        let state = self.lock();
        (state.last_cltm_clamped_pct, state.last_cltm_pstate.clone())
    }

    /// Python's `sample_since_last`: a non-blocking delta against the
    /// previous sample, as `(active MHz, active ratio)`. `pstates` overrides
    /// the sampler's ladder for this call. When no residency elapsed the
    /// baseline is kept (so the next read accumulates real ticks) and
    /// `(None, None)` returned; otherwise the new sample becomes the
    /// baseline and the CLTM reading is updated when it has active residency.
    #[must_use]
    pub fn sample_since_last(
        &self,
        pstates: Option<&GpuPStateTable>,
    ) -> (Option<u32>, Option<f64>) {
        let mut guard = self.lock();
        let state = &mut *guard;
        if !state.init() {
            return (None, None);
        }
        let GpuSamplerState {
            pstates: own,
            subscription,
            prev_sample,
            last_cltm_clamped_pct,
            last_cltm_pstate,
            ..
        } = state;
        let Some(table) = pstates.or(own.as_ref()).filter(|table| table.available()) else {
            return (None, None);
        };
        let (Some(subscription), Some(prev)) = (subscription.as_ref(), prev_sample.as_ref()) else {
            return (None, None);
        };
        let Some(now) = subscription.sample() else {
            return (None, None);
        };
        let Some(delta) = iokit::samples_delta(prev, &now) else {
            return (None, None);
        };
        let (residencies, cltm_res) = gpu_residencies(subscription, &delta);
        drop(delta);
        let (freq_mhz, active_ratio) = compute_weighted_gpu_freq_mhz(&residencies, table);
        let Some(freq_mhz) = freq_mhz else {
            return (None, None);
        };
        if !cltm_res.is_empty() {
            let (pct, label) = compute_gpu_cltm_clamp(&cltm_res, table);
            if pct.is_some() {
                *last_cltm_clamped_pct = pct;
                *last_cltm_pstate = label;
            }
        }
        *prev_sample = Some(now);
        (Some(freq_mhz), Some(active_ratio))
    }

    /// Python's `sample_window`: sample, sleep `max(0.01, window_s)` seconds
    /// (holding the lock, as Python), sample again, and return the `GPUPH`
    /// `(active MHz, active ratio)` of that window; the second sample becomes
    /// the baseline. A window too long to sleep (Python's `OverflowError`)
    /// gives `(None, None)`.
    #[must_use]
    pub fn sample_window(
        &self,
        window_s: f64,
        pstates: Option<&GpuPStateTable>,
    ) -> (Option<u32>, Option<f64>) {
        let mut guard = self.lock();
        let state = &mut *guard;
        if !state.init() {
            return (None, None);
        }
        let GpuSamplerState {
            pstates: own,
            subscription,
            prev_sample,
            ..
        } = state;
        let Some(table) = pstates.or(own.as_ref()).filter(|table| table.available()) else {
            return (None, None);
        };
        let Some(subscription) = subscription.as_ref() else {
            return (None, None);
        };
        let Some(first) = subscription.sample() else {
            return (None, None);
        };
        let Ok(pause) = Duration::try_from_secs_f64(0.01_f64.max(window_s)) else {
            return (None, None);
        };
        std::thread::sleep(pause);
        let Some(second) = subscription.sample() else {
            return (None, None);
        };
        let Some(delta) = iokit::samples_delta(&first, &second) else {
            return (None, None);
        };
        let (residencies, _cltm) = gpu_residencies(subscription, &delta);
        drop(delta);
        *prev_sample = Some(second);
        drop(first);
        let (freq_mhz, active_ratio) = compute_weighted_gpu_freq_mhz(&residencies, table);
        (freq_mhz, Some(active_ratio))
    }

    /// Python's `close`: release the subscription and baseline; the next use
    /// subscribes again. The last CLTM reading is kept.
    pub fn close(&self) {
        let mut state = self.lock();
        state.prev_sample = None;
        state.subscription = None;
        state.available = false;
        state.initialized = false;
    }
}

/// Python's `_DEFAULT_GPU_SAMPLER`.
static DEFAULT_GPU_SAMPLER: OnceLock<IoReportGpuSampler> = OnceLock::new();

/// Python's `_default_gpu_sampler`: the process-wide sampler, created over
/// `pstates` on first use (later calls ignore `pstates`).
#[must_use]
pub fn default_gpu_sampler(pstates: Option<&GpuPStateTable>) -> &'static IoReportGpuSampler {
    DEFAULT_GPU_SAMPLER.get_or_init(|| IoReportGpuSampler::new(pstates.cloned()))
}

/// Python's `sample_gpu_freq_mhz`: the GPU's active clock in MHz over a
/// `window_s` window, read unprivileged through `libIOReport` by the
/// process-wide sampler; 0 when the GPU was all idle, `None` off macOS or
/// when the ladder or `IOReport` is unavailable. `pstates` defaults to
/// [`discover_gpu_pstates`].
#[must_use]
pub fn sample_gpu_freq_mhz(window_s: f64, pstates: Option<&GpuPStateTable>) -> Option<u32> {
    if sys_platform() != "darwin" {
        return None;
    }
    let discovered;
    let table = if let Some(table) = pstates {
        table
    } else {
        discovered = discover_gpu_pstates();
        &discovered
    };
    if !table.available() {
        return None;
    }
    default_gpu_sampler(Some(table))
        .sample_window(window_s, Some(table))
        .0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ladder() -> GpuPStateTable {
        GpuPStateTable {
            pstates: vec![
                GpuPState {
                    index: 1,
                    freq_mhz: 338,
                    voltage_mv: 600,
                },
                GpuPState {
                    index: 2,
                    freq_mhz: 618,
                    voltage_mv: 650,
                },
                GpuPState {
                    index: 3,
                    freq_mhz: 1398,
                    voltage_mv: 900,
                },
            ],
            floor_freq_mhz: Some(618),
            mid_freq_mhz: Some(1000),
            max_freq_mhz: Some(1398),
            ..GpuPStateTable::default()
        }
    }

    #[test]
    fn state_names_map_as_python() {
        let table = ladder();
        for (name, freq) in [
            ("", None),
            (" off ", Some(0)),
            ("P0", Some(0)),
            ("p2", Some(618)),
            ("V3", Some(1398)),
            ("P4", None),
            ("P0x", None),
            ("1338.5 MHz", Some(1338)),
            ("1339.5mhz", Some(1340)),
            ("busy", None),
        ] {
            assert_eq!(table.freq_for_state_name(name), freq, "{name:?}");
        }
    }

    #[test]
    fn resolved_tiers_fall_back_as_python() {
        let mut table = ladder();
        assert_eq!(table.resolved_min_freq_mhz(), Some(338));
        assert_eq!(table.resolved_cltm_floor_freq_mhz(), Some(618));
        table.min_freq_mhz = Some(300);
        table.cltm_floor_freq_mhz = Some(500);
        assert_eq!(table.resolved_min_freq_mhz(), Some(300));
        assert_eq!(table.resolved_cltm_floor_freq_mhz(), Some(500));
        assert_eq!(GpuPStateTable::empty().resolved_min_freq_mhz(), None);
        assert!(!GpuPStateTable::empty().available());
        assert_eq!(ladder().as_pairs()[1], (618, 650));
    }
}
