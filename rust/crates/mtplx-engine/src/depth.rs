//! The cost-based verify-width controller of production 3.1's block drafter.
//!
//! A sampled block lane whose drafter serves more than one width chooses each
//! round's width from a shared cost table and conditioned acceptance rates:
//! four context buckets, EMAs of clean and after-reject round times, a
//! rollback penalty, and hysteresis with occasional probes. It is
//! `mtplx/block_draft/depth.py`'s `CausalDepthController` over the widths the
//! lane can serve, without the greedy-only extra proposal row.
//!
//! The switch is `MTPLX_RS_DEPTH_CONTROLLER`, off by default. A lane without
//! it keeps its fixed width.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::OnceLock;
use std::time::Instant;

const SWITCH: &str = "MTPLX_RS_DEPTH_CONTROLLER";
static SWITCHED: OnceLock<bool> = OnceLock::new();

/// Widths the production drafter sweeps, in increasing order.
const SUPPORTED_WIDTHS: [usize; 5] = [4, 6, 8, 12, 16];
const NUM_BUCKETS: usize = 4;
const ACCEPT_WINDOW: usize = 512;
const PRIOR_WEIGHT: f64 = 8.0;
const OWN_DECAY: f64 = 0.97;
const TAU_MS: f64 = 1200.0;
const PROBE_RATE: f64 = 0.5;
const SPIKE_RATIO: f64 = 2.0;
const SPIKE_DAMP: f64 = 0.2;
const ROLLBACK_RATE: f64 = 0.02;
const ROW_SLOPE_FRAC: f64 = 0.15;
const SETTLE_CYCLES: i64 = 6;
const PROBE_GAP: i64 = 8;
const MIN_DWELL_ROUNDS: i64 = 8;
const SWITCH_MIN_GAIN: f64 = 0.05;
const MIN_PROBE_SAMPLES: u64 = 2;
const PROBE_MIN_GAIN: f64 = 1.02;
const STALE_MS: f64 = 4000.0;
const SHALLOW_STALE_FLOOR_FRAC: f64 = 0.85;

/// The priors for an after-reject round at each draft position.
const AFTER_REJECT_PRIORS: [f64; 4] = [0.72, 0.70, 0.69, 0.75];
const AFTER_REJECT_TAIL: f64 = 0.70;
/// The priors for a round that followed a full accept.
const AFTER_FULL_PRIORS: [f64; 3] = [0.91, 0.86, 0.82];
const AFTER_FULL_TAIL: f64 = 0.78;

/// The production controller's prior for this drafter: the widened block
/// drafter at width 4, before any measurement. Its learned costs replace it.
const BASE_M4_MS: f64 = 16.0;
const PER_ROW_MS: f64 = 0.90;

/// Whether the depth controller is enabled for lanes created now.
pub(crate) fn enabled() -> bool {
    *SWITCHED.get_or_init(|| crate::switch_set(SWITCH).unwrap_or(false))
}

/// The candidate widths a lane with this ceiling may verify. Production's
/// block-size-8 default is the pair `[4, 8]`; a smaller ceiling keeps only
/// the widths it can serve. Reported in status as `block_draft_candidates`.
pub(crate) fn candidates_for_width(width: usize) -> Vec<usize> {
    candidates_for(width)
}

/// The widths one lane with this ceiling may verify.
fn candidates_for(width: usize) -> Vec<usize> {
    // Production's block-size-8 default is the pair, not every width between.
    if width == 8 {
        return vec![4, 8];
    }
    let mut widths: Vec<usize> = SUPPORTED_WIDTHS
        .into_iter()
        .filter(|&w| w <= width)
        .collect();
    if !widths.contains(&width) {
        widths.push(width);
    }
    widths.sort_unstable();
    widths.dedup();
    if widths.is_empty() {
        widths.push(width.max(2));
    }
    widths
}

/// The context bucket boundaries production uses: 4K, 16K and 64K.
fn context_bucket(context_tokens: usize) -> usize {
    for bucket in (1..NUM_BUCKETS).rev() {
        let edge = 4096usize << (2 * (bucket - 1));
        if context_tokens >= edge {
            return bucket;
        }
    }
    0
}

fn prior_accept(after_full: bool, position: usize) -> f64 {
    if after_full {
        AFTER_FULL_PRIORS
            .get(position)
            .copied()
            .unwrap_or(AFTER_FULL_TAIL)
    } else {
        AFTER_REJECT_PRIORS
            .get(position)
            .copied()
            .unwrap_or(AFTER_REJECT_TAIL)
    }
}

/// One width's EMA cost in one bucket.
#[derive(Clone, Debug, Default)]
struct CostEntry {
    ema_ms: f64,
    samples: u64,
    last_ms: f64,
    seeded: bool,
}

#[derive(Default)]
struct BucketCosts {
    clean: HashMap<usize, CostEntry>,
    after_reject: HashMap<usize, CostEntry>,
}

impl BucketCosts {
    fn has_measured(&self) -> bool {
        self.clean.values().any(|entry| entry.samples > 0)
            || self.after_reject.values().any(|entry| entry.samples > 0)
    }
}

/// Production's four-bucket cost table, split into clean and after-reject
/// round times.
struct ContextCostTable {
    base_m4_ms: f64,
    per_row_ms: f64,
    buckets: [BucketCosts; NUM_BUCKETS],
    rollback_ms: f64,
}

impl ContextCostTable {
    fn new(base_m4_ms: f64, per_row_ms: f64) -> Self {
        Self {
            base_m4_ms: base_m4_ms.max(0.5),
            per_row_ms: per_row_ms.max(0.05),
            buckets: std::array::from_fn(|_| BucketCosts::default()),
            rollback_ms: 0.0,
        }
    }

    fn seed_bucket(&mut self, bucket: usize) {
        if !self.buckets[bucket].clean.is_empty() || !self.buckets[bucket].after_reject.is_empty() {
            return;
        }
        let source = (0..NUM_BUCKETS)
            .filter(|&i| i != bucket && self.buckets[i].has_measured())
            .min_by_key(|&i| i.abs_diff(bucket));
        let Some(source) = source else {
            return;
        };
        let clean: Vec<(usize, CostEntry)> = self.buckets[source]
            .clean
            .iter()
            .map(|(&width, entry)| {
                (
                    width,
                    CostEntry {
                        ema_ms: entry.ema_ms,
                        samples: 0,
                        last_ms: 0.0,
                        seeded: true,
                    },
                )
            })
            .collect();
        let rejected: Vec<(usize, CostEntry)> = self.buckets[source]
            .after_reject
            .iter()
            .map(|(&width, entry)| {
                (
                    width,
                    CostEntry {
                        ema_ms: entry.ema_ms,
                        samples: 0,
                        last_ms: 0.0,
                        seeded: true,
                    },
                )
            })
            .collect();
        self.buckets[bucket].clean.extend(clean);
        self.buckets[bucket].after_reject.extend(rejected);
    }

    fn update_entry(
        table: &mut HashMap<usize, CostEntry>,
        width: usize,
        ms: f64,
        is_probe: bool,
        now_ms: f64,
    ) {
        if let Some(existing) = table.get_mut(&width) {
            if !(existing.seeded && existing.samples == 0) {
                let mut rate =
                    (1.0 - (-ms / TAU_MS).exp()).max(1.0 / (existing.samples + 1) as f64);
                if is_probe {
                    rate = rate.max(PROBE_RATE);
                }
                if existing.samples >= 2 && ms > SPIKE_RATIO * existing.ema_ms {
                    rate *= SPIKE_DAMP;
                }
                existing.ema_ms = (1.0 - rate) * existing.ema_ms + rate * ms;
                existing.samples += 1;
                existing.last_ms = now_ms;
                existing.seeded = false;
                return;
            }
        }
        table.insert(
            width,
            CostEntry {
                ema_ms: ms,
                samples: 1,
                last_ms: now_ms,
                seeded: false,
            },
        );
    }

    fn record(
        &mut self,
        bucket: usize,
        width: usize,
        ms: f64,
        after_reject: bool,
        is_probe: bool,
        now_ms: f64,
    ) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.seed_bucket(bucket);
        if after_reject {
            Self::update_entry(
                &mut self.buckets[bucket].after_reject,
                width,
                ms,
                is_probe,
                now_ms,
            );
        } else {
            Self::update_entry(&mut self.buckets[bucket].clean, width, ms, is_probe, now_ms);
        }
        let bucket_costs = &self.buckets[bucket];
        if let (Some(clean), Some(rejected)) = (
            bucket_costs.clean.get(&width),
            bucket_costs.after_reject.get(&width),
        ) {
            if clean.samples > 0 && rejected.samples > 0 {
                let difference = rejected.ema_ms - clean.ema_ms;
                self.rollback_ms += ROLLBACK_RATE * (difference - self.rollback_ms);
            }
        }
    }

    /// The known clean costs, with after-reject-only widths discounted by the
    /// rollback EMA.
    fn clean_like(&self, bucket: usize) -> HashMap<usize, f64> {
        let bucket_costs = &self.buckets[bucket];
        let mut known: HashMap<usize, f64> = bucket_costs
            .clean
            .iter()
            .map(|(&width, entry)| (width, entry.ema_ms))
            .collect();
        for (&width, entry) in &bucket_costs.after_reject {
            known
                .entry(width)
                .or_insert_with(|| (entry.ema_ms - self.rollback_ms.max(0.0)).max(0.5));
        }
        known
    }

    fn sample_info(&self, bucket: usize, width: usize) -> (u64, f64) {
        let bucket_costs = &self.buckets[bucket];
        let clean = bucket_costs.clean.get(&width);
        let rejected = bucket_costs.after_reject.get(&width);
        let samples =
            clean.map_or(0, |entry| entry.samples) + rejected.map_or(0, |entry| entry.samples);
        let last = clean
            .map_or(0.0, |entry| entry.last_ms)
            .max(rejected.map_or(0.0, |entry| entry.last_ms));
        (samples, last)
    }

    fn estimate_clean_ms(&mut self, bucket: usize, width: usize) -> f64 {
        self.seed_bucket(bucket);
        let known = self.clean_like(bucket);
        if let Some(ms) = known.get(&width) {
            return ms.max(0.2);
        }
        if known.is_empty() {
            let bucket_scale = 1.0 + 0.18 * bucket as f64;
            return (bucket_scale * (self.base_m4_ms + self.per_row_ms * (width as f64 - 4.0)))
                .max(0.5);
        }
        let mut keys: Vec<usize> = known.keys().copied().collect();
        keys.sort_unstable();
        if keys.len() == 1 {
            let only = keys[0];
            let cost = known[&only];
            let slope = (ROW_SLOPE_FRAC * cost / (only as f64).max(1.0)).max(0.15);
            return (cost + slope * (width as f64 - only as f64)).max(0.2);
        }
        let extrapolate = |a: usize, b: usize, at: usize| -> f64 {
            let slope = ((known[&b] - known[&a]) / (b as f64 - a as f64)).max(0.05);
            (known[&a] + slope * (at as f64 - a as f64)).max(0.2)
        };
        if width < keys[0] {
            return extrapolate(keys[0], keys[1], width);
        }
        if width > *keys.last().unwrap_or(&width) {
            let high = keys[keys.len() - 1];
            let below = keys[keys.len() - 2];
            return extrapolate(below, high, width);
        }
        let low = *keys
            .iter()
            .rev()
            .find(|&&key| key < width)
            .unwrap_or(&width);
        let high = *keys.iter().find(|&&key| key > width).unwrap_or(&width);
        if low == high {
            return known.get(&width).copied().unwrap_or(0.2).max(0.2);
        }
        let t = (width as f64 - low as f64) / (high as f64 - low as f64);
        ((1.0 - t) * known[&low] + t * known[&high]).max(0.2)
    }

    /// The largest measured cost at or below `width`: an optimistic floor for
    /// a wider probe.
    fn monotone_floor_ms(&mut self, bucket: usize, width: usize) -> f64 {
        self.seed_bucket(bucket);
        let known = self.clean_like(bucket);
        let below = known
            .iter()
            .filter(|&(key, _)| *key <= width)
            .map(|(_, &cost)| cost)
            .fold(0.0_f64, f64::max);
        if below > 0.0 {
            below.max(0.2)
        } else {
            (self.estimate_clean_ms(bucket, width) * 0.85).max(0.2)
        }
    }
}

/// Shared sliding-window acceptance rates, keyed by whether the previous round
/// fully accepted and the draft position.
struct ConditionedAcceptance {
    window: usize,
    history: HashMap<(bool, usize), VecDeque<f64>>,
    sums: HashMap<(bool, usize), f64>,
}

impl ConditionedAcceptance {
    fn new() -> Self {
        Self {
            window: ACCEPT_WINDOW,
            history: HashMap::new(),
            sums: HashMap::new(),
        }
    }

    fn record(&mut self, after_full: bool, position: usize, accepted: f64) {
        if !accepted.is_finite() {
            return;
        }
        let value = accepted.clamp(0.0, 1.0);
        let key = (after_full, position);
        let queue = self.history.entry(key).or_default();
        let sum = self.sums.entry(key).or_insert(0.0);
        if queue.len() >= self.window {
            if let Some(old) = queue.pop_front() {
                *sum = (*sum - old).max(0.0);
            }
        }
        queue.push_back(value);
        *sum += value;
    }

    fn prob(&self, after_full: bool, position: usize) -> f64 {
        let key = (after_full, position);
        let queue = self.history.get(&key);
        let count = queue.map_or(0, VecDeque::len);
        let sum = self
            .sums
            .get(&key)
            .copied()
            .unwrap_or(0.0)
            .clamp(0.0, count as f64);
        let prior = prior_accept(after_full, position);
        let probability = (sum + PRIOR_WEIGHT * prior) / (count as f64 + PRIOR_WEIGHT);
        probability.clamp(0.01, 0.995)
    }

    #[cfg(test)]
    fn count(&self, after_full: bool, position: usize) -> usize {
        self.history
            .get(&(after_full, position))
            .map_or(0, VecDeque::len)
    }
}

/// Costs and acceptance rates shared by the requests of one engine thread.
pub(crate) struct SharedDepthStats {
    costs: ContextCostTable,
    accept: ConditionedAcceptance,
    started: Instant,
}

impl SharedDepthStats {
    fn new() -> Self {
        Self {
            costs: ContextCostTable::new(BASE_M4_MS, PER_ROW_MS),
            accept: ConditionedAcceptance::new(),
            started: Instant::now(),
        }
    }

    fn now_ms(&self) -> f64 {
        self.started.elapsed().as_secs_f64() * 1000.0
    }
}

thread_local! {
    static SHARED: RefCell<HashMap<usize, Rc<RefCell<SharedDepthStats>>>> =
        RefCell::new(HashMap::new());
}

/// The shared stats for one drafter's block size on this engine thread.
fn shared(block_size: usize) -> Rc<RefCell<SharedDepthStats>> {
    SHARED.with(|shared| {
        shared
            .borrow_mut()
            .entry(block_size)
            .or_insert_with(|| Rc::new(RefCell::new(SharedDepthStats::new())))
            .clone()
    })
}

fn blended_probability(
    own_acc: &HashMap<(bool, usize), f64>,
    own_seen: &HashMap<(bool, usize), f64>,
    shared: &SharedDepthStats,
    after_full: bool,
    position: usize,
) -> f64 {
    let key = (after_full, position);
    let own = own_acc.get(&key).copied().unwrap_or(0.0);
    let seen = own_seen.get(&key).copied().unwrap_or(0.0);
    let probability =
        (own + PRIOR_WEIGHT * shared.accept.prob(after_full, position)) / (seen + PRIOR_WEIGHT);
    probability.clamp(0.01, 0.995)
}

fn expected_tokens_and_run(
    own_acc: &HashMap<(bool, usize), f64>,
    own_seen: &HashMap<(bool, usize), f64>,
    shared: &SharedDepthStats,
    after_full: bool,
    width: usize,
) -> (f64, f64) {
    let drafts = width.saturating_sub(1);
    let mut run = 1.0;
    let mut expected = 1.0;
    for position in 0..drafts {
        run *= blended_probability(own_acc, own_seen, shared, after_full, position);
        expected += run;
    }
    (expected, run)
}

/// One sampled request's verify-width controller.
pub(crate) struct DepthController {
    shared: Rc<RefCell<SharedDepthStats>>,
    candidates: Vec<usize>,
    own_acc: HashMap<(bool, usize), f64>,
    own_seen: HashMap<(bool, usize), f64>,
    after_full: bool,
    last_width: Option<usize>,
    anchor_width: Option<usize>,
    anchor_dwell_rounds: i64,
    cycles: i64,
    last_probe_cycle: i64,
    pending_probe_width: Option<usize>,
}

impl DepthController {
    /// A controller over the candidate widths this lane's ceiling allows, or
    /// `None` when there is only one.
    pub(crate) fn new(block_size: usize, width: usize) -> Option<Self> {
        let candidates = candidates_for(width);
        (candidates.len() > 1).then(|| Self {
            shared: shared(block_size),
            candidates,
            own_acc: HashMap::new(),
            own_seen: HashMap::new(),
            after_full: false,
            last_width: None,
            anchor_width: None,
            anchor_dwell_rounds: 0,
            cycles: 0,
            last_probe_cycle: -PROBE_GAP.max(MIN_DWELL_ROUNDS),
            pending_probe_width: None,
        })
    }

    /// The width for one round and whether it is a cost probe.
    pub(crate) fn choose_width(
        &mut self,
        context_tokens: usize,
        remaining_tokens: usize,
    ) -> (usize, bool) {
        if self.candidates.len() == 1 {
            return (self.candidates[0], false);
        }
        let shortest = self.candidates[0];
        if remaining_tokens <= shortest {
            self.pending_probe_width = None;
            return (shortest, false);
        }
        if let Some(pending) = self.pending_probe_width.take() {
            if pending == self.last_width.unwrap_or(usize::MAX)
                && self.candidates.contains(&pending)
                && remaining_tokens > pending
            {
                return (pending, true);
            }
        }

        let now_ms = self.shared.borrow().now_ms();
        let bucket = context_bucket(context_tokens);
        let shared_rc = self.shared.clone();
        let mut shared = shared_rc.borrow_mut();
        let rollback = shared.costs.rollback_ms.max(0.0);
        let mut expected = HashMap::new();
        let mut runs = HashMap::new();
        let mut costs = HashMap::new();
        let mut scores = HashMap::new();
        for &width in &self.candidates {
            let (ev, run) = expected_tokens_and_run(
                &self.own_acc,
                &self.own_seen,
                &shared,
                self.after_full,
                width,
            );
            let clean = shared.costs.estimate_clean_ms(bucket, width);
            expected.insert(width, ev);
            runs.insert(width, run);
            costs.insert(width, clean);
            scores.insert(width, ev / (clean + rollback * (1.0 - run)).max(1e-3));
        }
        let mut best = self.candidates[0];
        for &width in &self.candidates[1..] {
            if scores[&width] > scores[&best] || (scores[&width] == scores[&best] && width < best) {
                best = width;
            }
        }
        let raw_best = best;
        let mut best_score = scores[&raw_best];
        if let Some(current) = self.anchor_width {
            if current != raw_best {
                let has_margin = scores[&raw_best] >= scores[&current] * (1.0 + SWITCH_MIN_GAIN);
                let has_dwell = self.anchor_dwell_rounds >= MIN_DWELL_ROUNDS;
                if has_margin && has_dwell {
                    best = raw_best;
                    best_score = scores[&raw_best];
                } else {
                    best = current;
                    best_score = scores[&current];
                }
            }
        }
        let cooldown = PROBE_GAP.max(MIN_DWELL_ROUNDS);
        let dwell_ready = self
            .anchor_width
            .is_none_or(|_| self.anchor_dwell_rounds >= MIN_DWELL_ROUNDS);
        if self.cycles >= SETTLE_CYCLES
            && dwell_ready
            && self.cycles - self.last_probe_cycle >= cooldown
        {
            let mut best_probe: Option<(f64, usize)> = None;
            for &candidate in &self.candidates {
                if candidate == best || remaining_tokens <= candidate {
                    continue;
                }
                let (samples, last) = shared.costs.sample_info(bucket, candidate);
                let stale = samples > 0 && now_ms - last > STALE_MS;
                let inverted = candidate < best && costs[&candidate] > costs[&best];
                let needs_probe = samples < MIN_PROBE_SAMPLES || stale || inverted;
                if !needs_probe {
                    continue;
                }
                let plausible_score = if candidate < best {
                    if samples < MIN_PROBE_SAMPLES || inverted {
                        if inverted {
                            best_score * 1.5
                        } else {
                            scores[&candidate]
                        }
                    } else {
                        let optimistic = (costs[&candidate] * SHALLOW_STALE_FLOOR_FRAC).max(0.2);
                        let denominator =
                            (optimistic + rollback * (1.0 - runs[&candidate])).max(1e-3);
                        expected[&candidate] / denominator
                    }
                } else {
                    let floor = shared.costs.monotone_floor_ms(bucket, candidate);
                    let denominator = (floor + rollback * (1.0 - runs[&candidate])).max(1e-3);
                    expected[&candidate] / denominator
                };
                let plausible = if candidate < best {
                    if samples < MIN_PROBE_SAMPLES || inverted {
                        true
                    } else {
                        plausible_score > best_score * PROBE_MIN_GAIN
                    }
                } else {
                    plausible_score > best_score * PROBE_MIN_GAIN
                };
                if !plausible {
                    continue;
                }
                if best_probe.is_none_or(|(score, _)| plausible_score > score) {
                    best_probe = Some((plausible_score, candidate));
                }
            }
            if let Some((_, pick)) = best_probe {
                self.last_probe_cycle = self.cycles;
                self.pending_probe_width = Some(pick);
                return (pick, true);
            }
        }
        (best, false)
    }

    /// Record one round's accepted prefix and, when the width held steady, its
    /// verify time.
    pub(crate) fn observe(
        &mut self,
        verify_width: usize,
        accepted: usize,
        round_ms: f64,
        context_tokens: usize,
        is_probe: bool,
    ) {
        let drafts = verify_width.saturating_sub(1).max(1);
        let accepted = accepted.min(drafts);
        let full_accept = accepted >= drafts;
        let previous_full = self.after_full;
        let bucket = context_bucket(context_tokens);
        let shared_rc = self.shared.clone();
        let mut shared = shared_rc.borrow_mut();
        let now_ms = shared.now_ms();
        for position in 0..accepted {
            shared.accept.record(previous_full, position, 1.0);
            let key = (previous_full, position);
            self.own_acc.insert(
                key,
                OWN_DECAY * self.own_acc.get(&key).copied().unwrap_or(0.0) + 1.0,
            );
            self.own_seen.insert(
                key,
                OWN_DECAY * self.own_seen.get(&key).copied().unwrap_or(0.0) + 1.0,
            );
        }
        if !full_accept {
            shared.accept.record(previous_full, accepted, 0.0);
            let key = (previous_full, accepted);
            self.own_acc.insert(
                key,
                OWN_DECAY * self.own_acc.get(&key).copied().unwrap_or(0.0),
            );
            self.own_seen.insert(
                key,
                OWN_DECAY * self.own_seen.get(&key).copied().unwrap_or(0.0) + 1.0,
            );
        }
        if round_ms.is_finite() && (0.2..=500.0).contains(&round_ms) {
            if self.last_width == Some(verify_width) {
                shared.costs.record(
                    bucket,
                    verify_width,
                    round_ms,
                    !full_accept,
                    is_probe,
                    now_ms,
                );
            }
        }
        self.after_full = full_accept;
        self.last_width = Some(verify_width);
        if is_probe {
            self.last_probe_cycle = self.cycles;
        } else if self.candidates.contains(&verify_width) {
            if self.anchor_width == Some(verify_width) {
                self.anchor_dwell_rounds += 1;
            } else {
                self.anchor_width = Some(verify_width);
                self.anchor_dwell_rounds = 1;
            }
        }
        self.cycles += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ContextCostTable, DepthController, SharedDepthStats, candidates_for, context_bucket,
        expected_tokens_and_run,
    };
    use std::cell::RefCell;
    use std::rc::Rc;

    /// A controller with cost and acceptance tables no earlier test touched.
    fn fresh(width: usize) -> DepthController {
        let mut controller = DepthController::new(8, width).expect("two or more widths");
        controller.shared = Rc::new(RefCell::new(SharedDepthStats::new()));
        controller
    }

    #[test]
    fn candidates_cover_only_the_widths_the_lane_can_serve() {
        assert_eq!(candidates_for(8), vec![4, 8]);
        assert_eq!(candidates_for(4), vec![4]);
        assert_eq!(candidates_for(2), vec![2]);
        assert_eq!(candidates_for(12), vec![4, 6, 8, 12]);
    }

    #[test]
    fn context_buckets_follow_the_production_edges() {
        assert_eq!(context_bucket(0), 0);
        assert_eq!(context_bucket(4095), 0);
        assert_eq!(context_bucket(4096), 1);
        assert_eq!(context_bucket(16_383), 1);
        assert_eq!(context_bucket(16_384), 2);
        assert_eq!(context_bucket(65_536), 3);
    }

    #[test]
    fn the_short_width_is_used_when_the_budget_fits_only_it() {
        let mut controller = fresh(8);
        for remaining in 0..=4 {
            assert_eq!(controller.choose_width(0, remaining), (4, false));
        }
    }

    #[test]
    fn known_costs_steer_the_width_choice() {
        let mut controller = fresh(8);
        let shared = controller.shared.clone();
        {
            let mut stats = shared.borrow_mut();
            let now = stats.now_ms();
            stats.costs.record(0, 4, 10.0, false, false, now);
            stats.costs.record(0, 8, 20.0, false, false, now);
        }
        assert_eq!(controller.choose_width(0, 128), (4, false));
        {
            let mut stats = shared.borrow_mut();
            let now = stats.now_ms();
            stats.costs.record(1, 4, 14.5, false, false, now);
            stats.costs.record(1, 8, 16.0, false, false, now);
        }
        assert_eq!(controller.choose_width(4096, 128), (8, false));
    }

    #[test]
    fn observations_feed_the_shared_tables() {
        let mut controller = fresh(8);
        let shared = controller.shared.clone();
        controller.observe(4, 2, 12.0, 100, false);
        controller.observe(4, 3, 11.5, 100, false);
        {
            let stats = shared.borrow();
            let (samples, _) = stats.costs.sample_info(0, 4);
            assert_eq!(
                samples, 1,
                "the first round of a width seeds it, the second records"
            );
            assert_eq!(stats.accept.count(false, 0), 2);
            assert_eq!(stats.accept.count(false, 1), 2);
        }
    }

    #[test]
    fn expected_tokens_count_the_bonus_and_accepted_prefix() {
        let stats = SharedDepthStats::new();
        let (expected, run) =
            expected_tokens_and_run(&Default::default(), &Default::default(), &stats, false, 4);
        let p0 = stats.accept.prob(false, 0);
        let p1 = stats.accept.prob(false, 1);
        let p2 = stats.accept.prob(false, 2);
        assert!((run - p0 * p1 * p2).abs() < 1e-12);
        assert!((expected - (1.0 + p0 + p0 * p1 + p0 * p1 * p2)).abs() < 1e-12);
    }

    #[test]
    fn cost_estimates_interpolate_and_extrapolate() {
        let mut costs = ContextCostTable::new(16.0, 0.9);
        assert!((costs.estimate_clean_ms(0, 8) - 19.6).abs() < 1e-12);
        let now = 0.0;
        costs.record(0, 4, 10.0, false, false, now);
        costs.record(0, 8, 20.0, false, false, now);
        assert!((costs.estimate_clean_ms(0, 6) - 15.0).abs() < 1e-12);
        assert!(costs.estimate_clean_ms(0, 12) >= 20.0);
        assert!(costs.monotone_floor_ms(0, 8) >= 20.0);
    }
}
