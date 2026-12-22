//! The scheduling policy of Python's V3 continuous batching
//! (`V3ContinuousScheduler` in `mtplx/batching/v3_scheduler.py`), without the
//! model: which waiting requests become lanes, and what the engine does next,
//! one prefill chunk of one lane or one decode round over every lane that is
//! decoding.
//!
//! Left out, because nothing in this port feeds them yet: memory-priced
//! admission (and the starvation holds that only matter when a request does not
//! fit), prefix coalescing, the post-commit queue and `TOOL_TURN` priority.
//!
//! Times are [`Duration`]s since a start the caller chooses, so tests drive
//! the policy with a made-up clock.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// A request's scheduling priority: Python's `RequestPriority` without
/// `TOOL_TURN`, which nothing in this port sets.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Priority {
    /// Runs when nothing else is ready to.
    Background,
    /// The default.
    #[default]
    Normal,
    /// Interactive work: its prefill takes the fast track.
    Foreground,
}

impl Priority {
    /// The priority a client names in `X-MTPLX-Priority` or
    /// `metadata.priority`, read as Python's `parse_request_priority` reads
    /// it: `high`, `urgent`, `interactive` or `1`; `normal`, `default`,
    /// `standard` or `0`; `low`, `background`, `batch` or `-1`; case and
    /// surrounding space ignored. `None` for anything else, which Python
    /// serves at normal priority with a warning.
    ///
    /// High is [`Priority::Foreground`]. Python maps it to
    /// `RequestPriority.INTERACTIVE`, a member the enum does not have.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word.trim().to_ascii_lowercase().as_str() {
            "high" | "urgent" | "interactive" | "1" => Some(Self::Foreground),
            "normal" | "default" | "standard" | "0" => Some(Self::Normal),
            "low" | "background" | "batch" | "-1" => Some(Self::Background),
            _ => None,
        }
    }
}

/// The numbers of the policy: `V3SchedulerConfig`'s defaults, with the lane
/// count Python's memory planner gives Qwen4-35B-A3B on M5 Max and M2 Max,
/// and decode rounds between a long prefill's chunks (`decode_per_prefill`),
/// which V3 does not have.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchedulerConfig {
    /// Most requests holding a lane at once (`MAX_CONCURRENT_LANES`).
    pub max_lanes: usize,
    /// How long a decoding lane may wait for its next round before a decode
    /// round runs ahead of any prefill (`max_decode_pause_s`).
    pub max_decode_pause: Duration,
    /// A prefill with at most this many prompt tokens left takes the fast
    /// track (`short_prefill_fast_track_tokens`).
    pub short_prefill_fast_track_tokens: usize,
    /// Without a fast-track prefill, a long prefill runs again while its
    /// time stays within this share of the decode time
    /// (`prefill_time_share`).
    pub prefill_time_share: f64,
    /// The deficit credit of one prefill selection, in prompt tokens
    /// (`prefill_drr_quantum_tokens`); four quanta make a prefill starving.
    pub prefill_drr_quantum_tokens: usize,
    /// After a long prefill's chunk, decode rounds run until their time
    /// reaches this multiple of the chunk's time before that prefill runs
    /// again. Not a V3 setting: 0 keeps V3's one decode round a chunk; the
    /// default, 0.5, lets a short request finish while a long prompt
    /// prefills, for about 1.5 times the long prompt's wait while another
    /// request keeps decoding. A finite number of at least 0. The time share still gives the
    /// prefill its turn once its time is within `prefill_time_share` of the
    /// decode time, so ratios past `1 / prefill_time_share` act as that bound.
    pub decode_per_prefill: f64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_lanes: 16,
            max_decode_pause: Duration::from_millis(120),
            short_prefill_fast_track_tokens: 1024,
            prefill_time_share: 0.5,
            prefill_drr_quantum_tokens: 2048,
            decode_per_prefill: 0.5,
        }
    }
}

/// Names one request for the policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LaneId(pub u64);

/// What the engine does next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Nothing is admitted.
    Idle,
    /// Run one prefill chunk of this lane.
    Prefill(LaneId),
    /// Step each of these decoding lanes once, in this order: higher
    /// priority first, then the earlier request.
    Decode(Vec<LaneId>),
}

/// What the policy has done since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerStats {
    /// Requests that got a lane.
    pub admitted: u64,
    /// Requests removed before they finished.
    pub cancelled: u64,
    /// Prefill chunks chosen.
    pub prefill_chunks: u64,
    /// Decode rounds chosen.
    pub decode_rounds: u64,
    /// Times a prefill was chosen over another lane's unfinished one.
    pub prefill_preemptions: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Prefill,
    Decode,
}

#[derive(Debug, Clone)]
struct Slot {
    id: LaneId,
    priority: Priority,
    submitted: Duration,
    remaining_prefill: usize,
    last_decode: Option<Duration>,
    deficit: usize,
}

impl Slot {
    fn decoding(&self) -> bool {
        self.remaining_prefill == 0
    }

    /// The order of a decode round and of admission ties: higher priority,
    /// then the earlier request, then the lower id.
    fn round_order(&self) -> (std::cmp::Reverse<Priority>, Duration, LaneId) {
        (std::cmp::Reverse(self.priority), self.submitted, self.id)
    }
}

/// The policy's state: the waiting queue, the admitted lanes and the timers
/// that interleave prefill with decode.
#[derive(Debug, Clone)]
pub struct Policy {
    config: SchedulerConfig,
    waiting: Vec<Slot>,
    active: Vec<Slot>,
    phase_prefill: Duration,
    phase_decode: Duration,
    last_phase: Option<Phase>,
    last_prefill: Option<LaneId>,
    /// The time of the prefills run since the last decode round.
    prefill_burst: Duration,
    /// The time of the decode rounds run since the last prefill.
    decoded_since_prefill: Duration,
    stats: SchedulerStats,
}

impl Policy {
    /// An empty policy with `config`.
    #[must_use]
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            waiting: Vec::new(),
            active: Vec::new(),
            phase_prefill: Duration::ZERO,
            phase_decode: Duration::ZERO,
            last_phase: None,
            last_prefill: None,
            prefill_burst: Duration::ZERO,
            decoded_since_prefill: Duration::ZERO,
            stats: SchedulerStats::default(),
        }
    }

    /// The policy's numbers.
    #[must_use]
    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    /// Queue request `id`, which has `prompt_tokens` to prefill, at `now`.
    pub fn submit(&mut self, id: LaneId, priority: Priority, prompt_tokens: usize, now: Duration) {
        self.waiting.push(Slot {
            id,
            priority,
            submitted: now,
            remaining_prefill: prompt_tokens,
            last_decode: None,
            deficit: 0,
        });
    }

    /// Give lanes to waiting requests, oldest first, while fewer than
    /// `max_lanes` are taken; return the ids admitted, in that order.
    pub fn admit(&mut self) -> Vec<LaneId> {
        let room = self.config.max_lanes.saturating_sub(self.active.len());
        let taken = room.min(self.waiting.len());
        let admitted: Vec<Slot> = self.waiting.drain(..taken).collect();
        self.stats.admitted += count(admitted.len());
        let ids = admitted.iter().map(|slot| slot.id).collect();
        self.active.extend(admitted);
        ids
    }

    /// Forget request `id`, waiting or admitted, because it finished
    /// (`cancelled` false) or was cancelled or failed (`cancelled` true).
    /// Returns whether the policy knew it.
    pub fn remove(&mut self, id: LaneId, cancelled: bool) -> bool {
        let before = self.waiting.len() + self.active.len();
        self.waiting.retain(|slot| slot.id != id);
        self.active.retain(|slot| slot.id != id);
        let known = self.waiting.len() + self.active.len() < before;
        if known && cancelled {
            self.stats.cancelled += 1;
        }
        known
    }

    /// `_choose_next_action`, then for a prefill `_select_prefill_slot_locked`.
    pub fn next_action(&mut self, now: Duration) -> Action {
        let has_prefill = self.active.iter().any(|slot| !slot.decoding());
        let has_decode = self.active.iter().any(Slot::decoding);
        if !has_prefill {
            // Earlier prefills never count against later arrivals.
            self.phase_prefill = Duration::ZERO;
            self.phase_decode = Duration::ZERO;
        }
        match (has_prefill, has_decode) {
            (false, false) => Action::Idle,
            (true, false) => self.choose_prefill(),
            (false, true) => self.choose_decode(),
            (true, true) => {
                if self.prefill_first(now) {
                    self.choose_prefill()
                } else {
                    self.choose_decode()
                }
            }
        }
    }

    /// With both prefills and decoders waiting: whether a prefill goes next.
    /// V3's order, except that after a decode round a long prefill waits until
    /// the decode rounds since the last prefill have run `decode_per_prefill`
    /// times that prefill burst's time.
    fn prefill_first(&self, now: Duration) -> bool {
        let oldest_decode = self
            .active
            .iter()
            .filter(|slot| slot.decoding())
            .map(|slot| slot.last_decode.unwrap_or(slot.submitted))
            .min()
            .unwrap_or(now);
        if now.saturating_sub(oldest_decode) >= self.config.max_decode_pause {
            return false;
        }
        let fast_track = self.active.iter().any(|slot| {
            !slot.decoding()
                && (slot.remaining_prefill <= self.config.short_prefill_fast_track_tokens
                    || slot.priority >= Priority::Foreground)
        });
        if fast_track {
            return true;
        }
        if self.last_phase == Some(Phase::Prefill) {
            return false;
        }
        if self.phase_prefill.as_secs_f64()
            <= self.config.prefill_time_share * self.phase_decode.as_secs_f64().max(1e-9)
        {
            return true;
        }
        self.last_phase == Some(Phase::Decode)
            && self.decoded_since_prefill.as_secs_f64()
                >= self.config.decode_per_prefill * self.prefill_burst.as_secs_f64()
    }

    /// Pick the prefill to run: starving first (a deficit of four quanta),
    /// then higher priority, then the fewest tokens left, then the earlier
    /// request. The pick's deficit drops by a quantum, every other prefill's
    /// grows by one.
    fn choose_prefill(&mut self) -> Action {
        let quantum = self.config.prefill_drr_quantum_tokens;
        let starving_at = quantum.max(1).saturating_mul(4);
        let Some(chosen) = self
            .active
            .iter()
            .filter(|slot| !slot.decoding())
            .min_by_key(|slot| {
                (
                    slot.deficit < starving_at,
                    std::cmp::Reverse(slot.priority),
                    slot.remaining_prefill,
                    slot.submitted,
                    slot.id,
                )
            })
            .map(|slot| slot.id)
        else {
            return Action::Idle;
        };
        if let Some(previous) = self.last_prefill
            && previous != chosen
            && self
                .active
                .iter()
                .any(|slot| slot.id == previous && !slot.decoding())
        {
            self.stats.prefill_preemptions += 1;
        }
        for slot in self.active.iter_mut().filter(|slot| !slot.decoding()) {
            slot.deficit = if slot.id == chosen {
                slot.deficit.saturating_sub(quantum)
            } else {
                slot.deficit.saturating_add(quantum)
            };
        }
        self.last_prefill = Some(chosen);
        self.stats.prefill_chunks += 1;
        Action::Prefill(chosen)
    }

    fn choose_decode(&mut self) -> Action {
        let mut ready: Vec<&Slot> = self.active.iter().filter(|slot| slot.decoding()).collect();
        ready.sort_by_key(|slot| slot.round_order());
        self.stats.decode_rounds += 1;
        Action::Decode(ready.into_iter().map(|slot| slot.id).collect())
    }

    /// Record that lane `id` prefilled `tokens` prompt tokens in `elapsed`,
    /// ending at `now`. A lane with nothing left to prefill is decoding from
    /// then on, its first token emitted at `now`.
    pub fn prefill_ran(&mut self, id: LaneId, tokens: usize, elapsed: Duration, now: Duration) {
        if let Some(slot) = self.active.iter_mut().find(|slot| slot.id == id) {
            slot.remaining_prefill = slot.remaining_prefill.saturating_sub(tokens);
            if slot.decoding() {
                slot.last_decode = Some(now);
            }
        }
        self.phase_prefill += elapsed.max(Duration::from_micros(1));
        if self.last_phase != Some(Phase::Prefill) {
            self.prefill_burst = Duration::ZERO;
        }
        self.prefill_burst += elapsed;
        self.decoded_since_prefill = Duration::ZERO;
        self.last_phase = Some(Phase::Prefill);
    }

    /// Record that lane `id` starts with `tokens` of its prompt already in
    /// its cache, restored from the session bank, so that many fewer remain
    /// to prefill. Python counts the same way: `remaining_prefill_tokens` is
    /// the prompt less `prompt_tokens_done`, which a restore sets to the
    /// matched prefix. Nothing ran, so no time goes to the prefill phase.
    ///
    /// Without it a restored lane's count stops at the restored length and
    /// never reaches zero: the lane generates as a prefill for its whole
    /// request and never joins a decode round.
    pub fn prefill_restored(&mut self, id: LaneId, tokens: usize) {
        if let Some(slot) = self.active.iter_mut().find(|slot| slot.id == id) {
            slot.remaining_prefill = slot.remaining_prefill.saturating_sub(tokens);
        }
    }

    /// Record a decode round over `ids` that took `elapsed` and ended at `now`.
    pub fn decode_ran(&mut self, ids: &[LaneId], elapsed: Duration, now: Duration) {
        for slot in self.active.iter_mut().filter(|slot| ids.contains(&slot.id)) {
            slot.last_decode = Some(now);
        }
        self.phase_decode += elapsed;
        self.decoded_since_prefill += elapsed;
        self.last_phase = Some(Phase::Decode);
    }

    /// Requests waiting for a lane.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Requests holding a lane.
    #[must_use]
    pub fn active(&self) -> usize {
        self.active.len()
    }

    /// What the policy has done.
    #[must_use]
    pub fn stats(&self) -> SchedulerStats {
        self.stats
    }
}

fn count(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{Action, LaneId, Policy, Priority, SchedulerConfig};

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn policy() -> Policy {
        Policy::new(SchedulerConfig::default())
    }

    /// Admit `id` with `tokens` to prefill, at `at`.
    fn admitted(policy: &mut Policy, id: u64, priority: Priority, tokens: usize, at: Duration) {
        policy.submit(LaneId(id), priority, tokens, at);
        assert_eq!(policy.admit(), vec![LaneId(id)]);
    }

    /// Admit `id` and prefill it whole, so it decodes from `at`.
    fn decoding(policy: &mut Policy, id: u64, at: Duration) {
        admitted(policy, id, Priority::Normal, 1, at);
        policy.prefill_ran(LaneId(id), 1, ms(1), at);
    }

    #[test]
    fn priority_words_follow_python() {
        for word in ["high", " URGENT ", "interactive", "1"] {
            assert_eq!(Priority::parse(word), Some(Priority::Foreground), "{word}");
        }
        for word in ["normal", "Default", "standard", "0"] {
            assert_eq!(Priority::parse(word), Some(Priority::Normal), "{word}");
        }
        for word in ["low", "background", "batch", "-1"] {
            assert_eq!(Priority::parse(word), Some(Priority::Background), "{word}");
        }
        assert_eq!(Priority::parse("2"), None);
        assert_eq!(Priority::parse(""), None);
    }

    #[test]
    fn at_most_max_lanes_are_admitted_oldest_first() {
        let mut policy = policy();
        for id in 0..20 {
            let priority = if id == 19 {
                Priority::Foreground
            } else {
                Priority::Normal
            };
            policy.submit(LaneId(id), priority, 10, ms(id));
        }
        let admitted = policy.admit();
        assert_eq!(admitted, (0..16).map(LaneId).collect::<Vec<_>>());
        assert_eq!((policy.active(), policy.waiting()), (16, 4));
        assert!(policy.admit().is_empty(), "no lane is free");
        assert!(policy.remove(LaneId(3), false));
        assert_eq!(
            policy.admit(),
            vec![LaneId(16)],
            "the oldest waiting request"
        );
        assert_eq!(policy.stats().admitted, 17);
    }

    #[test]
    fn nothing_admitted_is_idle() {
        let mut policy = policy();
        assert_eq!(policy.next_action(ms(0)), Action::Idle);
        policy.submit(LaneId(1), Priority::Normal, 5, ms(0));
        assert_eq!(
            policy.next_action(ms(0)),
            Action::Idle,
            "waiting is not admitted"
        );
    }

    #[test]
    fn only_prefill_prefills_and_only_decoders_decode() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 5000, ms(0));
        assert_eq!(policy.next_action(ms(0)), Action::Prefill(LaneId(1)));
        policy.prefill_ran(LaneId(1), 5000, ms(10), ms(10));
        assert_eq!(policy.next_action(ms(10)), Action::Decode(vec![LaneId(1)]));
    }

    #[test]
    fn a_decoder_that_waited_the_pause_goes_first() {
        let mut policy = policy();
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Foreground, 10, ms(0));
        assert_eq!(policy.next_action(ms(119)), Action::Prefill(LaneId(2)));
        assert_eq!(policy.next_action(ms(120)), Action::Decode(vec![LaneId(1)]));
    }

    #[test]
    fn a_short_prefill_takes_the_fast_track() {
        let mut policy = policy();
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 1024, ms(0));
        policy.prefill_ran(LaneId(2), 0, ms(50), ms(50));
        assert_eq!(
            policy.next_action(ms(60)),
            Action::Prefill(LaneId(2)),
            "even right after a prefill"
        );
    }

    #[test]
    fn a_foreground_prefill_takes_the_fast_track() {
        let mut policy = policy();
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Foreground, 50_000, ms(0));
        policy.prefill_ran(LaneId(2), 0, ms(50), ms(50));
        assert_eq!(policy.next_action(ms(60)), Action::Prefill(LaneId(2)));
    }

    #[test]
    fn a_long_prefill_alternates_with_decode() {
        let mut policy = decode_per_prefill(0.0);
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(0));
        policy.decode_ran(&[LaneId(1)], ms(20), ms(21));
        // After a decode, the long prefill.
        assert_eq!(policy.next_action(ms(22)), Action::Prefill(LaneId(2)));
        policy.prefill_ran(LaneId(2), 2048, ms(40), ms(62));
        // After a prefill, a decode round.
        assert_eq!(policy.next_action(ms(63)), Action::Decode(vec![LaneId(1)]));
        policy.decode_ran(&[LaneId(1)], ms(20), ms(83));
        // 41 ms of prefill is more than half of 40 ms of decode, but the last
        // action was a decode: prefill again.
        assert_eq!(policy.next_action(ms(84)), Action::Prefill(LaneId(2)));
    }

    fn decode_per_prefill(ratio: f64) -> Policy {
        Policy::new(SchedulerConfig {
            decode_per_prefill: ratio,
            ..SchedulerConfig::default()
        })
    }

    #[test]
    fn a_zero_decode_per_prefill_is_v3s_alternation() {
        let mut policy = decode_per_prefill(0.0);
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(0));
        policy.prefill_ran(LaneId(2), 2048, ms(600), ms(600));
        assert_eq!(policy.next_action(ms(601)), Action::Decode(vec![LaneId(1)]));
        policy.decode_ran(&[LaneId(1)], ms(20), ms(621));
        assert_eq!(policy.next_action(ms(622)), Action::Prefill(LaneId(2)));
    }

    #[test]
    fn decode_rounds_run_until_their_share_of_the_chunk() {
        let mut policy = decode_per_prefill(0.5);
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(0));
        policy.decode_ran(&[LaneId(1)], ms(20), ms(20));
        policy.prefill_ran(LaneId(2), 2048, ms(600), ms(620));
        let mut now = ms(620);
        for _ in 0..14 {
            assert_eq!(policy.next_action(now), Action::Decode(vec![LaneId(1)]));
            now += ms(20);
            policy.decode_ran(&[LaneId(1)], ms(20), now);
        }
        // 280 ms of decode is short of half the 600 ms chunk.
        assert_eq!(policy.next_action(now), Action::Decode(vec![LaneId(1)]));
        now += ms(20);
        policy.decode_ran(&[LaneId(1)], ms(20), now);
        assert_eq!(policy.next_action(now), Action::Prefill(LaneId(2)));
    }

    #[test]
    fn a_burst_counts_every_prefill_since_the_last_decode() {
        let mut policy = decode_per_prefill(1.0);
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(0));
        policy.decode_ran(&[LaneId(1)], ms(20), ms(20));
        policy.prefill_ran(LaneId(2), 2048, ms(600), ms(620));
        admitted(&mut policy, 3, Priority::Normal, 40, ms(620));
        policy.prefill_ran(LaneId(3), 40, ms(100), ms(720));
        policy.decode_ran(&[LaneId(1), LaneId(3)], ms(650), ms(1370));
        // 650 ms of decode is short of the 700 ms burst.
        assert_eq!(
            policy.next_action(ms(1371)),
            Action::Decode(vec![LaneId(1), LaneId(3)])
        );
        policy.decode_ran(&[LaneId(1), LaneId(3)], ms(50), ms(1421));
        assert_eq!(policy.next_action(ms(1422)), Action::Prefill(LaneId(2)));
    }

    #[test]
    fn a_short_prefill_still_cuts_into_the_decode_rounds() {
        let mut policy = decode_per_prefill(1.0);
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(0));
        policy.prefill_ran(LaneId(2), 2048, ms(600), ms(600));
        policy.decode_ran(&[LaneId(1)], ms(20), ms(620));
        admitted(&mut policy, 3, Priority::Normal, 40, ms(620));
        assert_eq!(policy.next_action(ms(621)), Action::Prefill(LaneId(3)));
    }

    #[test]
    fn a_later_long_prompt_is_not_held_back_by_an_old_burst() {
        let mut policy = decode_per_prefill(1.0);
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 2048, ms(0));
        policy.prefill_ran(LaneId(2), 2048, ms(600), ms(600));
        assert_eq!(
            policy.next_action(ms(601)),
            Action::Decode(vec![LaneId(1), LaneId(2)])
        );
        // The 601 ms burst is over: with no prefill left, the time share
        // starts again and gives the next long prompt its chunk at once.
        admitted(&mut policy, 3, Priority::Normal, 50_000, ms(601));
        policy.decode_ran(&[LaneId(1), LaneId(2)], ms(20), ms(621));
        assert_eq!(policy.next_action(ms(622)), Action::Prefill(LaneId(3)));
    }

    #[test]
    fn with_nothing_run_yet_the_time_share_decides() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(0));
        policy.active[0].remaining_prefill = 0;
        policy.active[0].last_decode = Some(ms(0));
        // No phase has run: 0 s of prefill is within half of no decode.
        assert_eq!(policy.next_action(ms(1)), Action::Prefill(LaneId(2)));
    }

    #[test]
    fn the_phase_timers_reset_when_no_prefill_is_left() {
        let mut policy = policy();
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 4096, ms(0));
        policy.decode_ran(&[LaneId(1)], ms(10), ms(11));
        assert_eq!(policy.next_action(ms(12)), Action::Prefill(LaneId(2)));
        policy.prefill_ran(LaneId(2), 4096, ms(500), ms(512));
        assert!(policy.phase_prefill > ms(500));
        assert_eq!(
            policy.next_action(ms(513)),
            Action::Decode(vec![LaneId(1), LaneId(2)])
        );
        assert_eq!(
            (policy.phase_prefill, policy.phase_decode),
            (Duration::ZERO, Duration::ZERO)
        );
    }

    #[test]
    fn prefill_order_is_priority_then_fewest_left_then_oldest() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 3000, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 2000, ms(1));
        admitted(&mut policy, 3, Priority::Normal, 2000, ms(2));
        admitted(&mut policy, 4, Priority::Background, 10, ms(3));
        admitted(&mut policy, 5, Priority::Foreground, 9000, ms(4));
        assert_eq!(policy.next_action(ms(5)), Action::Prefill(LaneId(5)));
        assert!(policy.remove(LaneId(5), true));
        assert_eq!(
            policy.next_action(ms(6)),
            Action::Prefill(LaneId(2)),
            "the older of two"
        );
        policy.prefill_ran(LaneId(2), 1500, ms(1), ms(7));
        assert_eq!(
            policy.next_action(ms(8)),
            Action::Prefill(LaneId(2)),
            "500 left"
        );
        for id in 1..=3 {
            assert!(policy.remove(LaneId(id), true));
        }
        assert_eq!(policy.next_action(ms(9)), Action::Prefill(LaneId(4)));
    }

    #[test]
    fn a_prefill_passed_over_four_times_starves_and_goes_first() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 100_000, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(1));
        for _ in 0..4 {
            assert_eq!(policy.next_action(ms(2)), Action::Prefill(LaneId(2)));
            policy.prefill_ran(LaneId(2), 2048, ms(1), ms(2));
        }
        assert_eq!(policy.active[0].deficit, 8192);
        assert_eq!(policy.next_action(ms(3)), Action::Prefill(LaneId(1)));
        policy.prefill_ran(LaneId(1), 2048, ms(1), ms(3));
        // One quantum off: no longer starving, so the shorter one again.
        assert_eq!(policy.active[0].deficit, 6144);
        assert_eq!(policy.next_action(ms(4)), Action::Prefill(LaneId(2)));
        assert_eq!(policy.stats().prefill_preemptions, 2);
    }

    #[test]
    fn the_chosen_deficit_never_goes_below_zero() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 100_000, ms(0));
        for _ in 0..3 {
            assert_eq!(policy.next_action(ms(1)), Action::Prefill(LaneId(1)));
            policy.prefill_ran(LaneId(1), 2048, ms(1), ms(1));
        }
        assert_eq!(policy.active[0].deficit, 0);
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(2));
        assert_eq!(policy.next_action(ms(3)), Action::Prefill(LaneId(2)));
        assert_eq!(policy.active[0].deficit, 2048, "0 plus one quantum");
        assert_eq!(policy.stats().prefill_preemptions, 1);
    }

    #[test]
    fn a_decode_round_orders_by_priority_then_age() {
        let mut policy = policy();
        for (id, priority) in [
            (1, Priority::Normal),
            (2, Priority::Background),
            (3, Priority::Foreground),
            (4, Priority::Normal),
        ] {
            admitted(&mut policy, id, priority, 1, ms(id));
            policy.prefill_ran(LaneId(id), 1, ms(1), ms(id));
        }
        assert_eq!(
            policy.next_action(ms(10)),
            Action::Decode(vec![LaneId(3), LaneId(1), LaneId(4), LaneId(2)])
        );
        assert_eq!(policy.stats().decode_rounds, 1);
    }

    #[test]
    fn a_restored_lane_decodes_once_its_suffix_has_run() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 5000, ms(0));
        policy.prefill_restored(LaneId(1), 4000);
        assert_eq!(policy.next_action(ms(0)), Action::Prefill(LaneId(1)));
        // The engine reports the tokens it ran: the suffix, not the prompt.
        policy.prefill_ran(LaneId(1), 1000, ms(10), ms(10));
        assert_eq!(policy.next_action(ms(10)), Action::Decode(vec![LaneId(1)]));
    }

    #[test]
    fn restored_lanes_share_a_decode_round() {
        let mut policy = policy();
        for id in [1, 2] {
            admitted(&mut policy, id, Priority::Normal, 5000, ms(id));
            policy.prefill_restored(LaneId(id), 4000);
            policy.prefill_ran(LaneId(id), 1000, ms(10), ms(10 * id));
        }
        assert_eq!(
            policy.next_action(ms(30)),
            Action::Decode(vec![LaneId(1), LaneId(2)]),
            "both count as decoding, so the engine can batch them"
        );
    }

    #[test]
    fn a_restore_puts_a_long_prompt_on_the_fast_track() {
        let mut policy = policy();
        decoding(&mut policy, 1, ms(0));
        admitted(&mut policy, 2, Priority::Normal, 50_000, ms(0));
        policy.prefill_restored(LaneId(2), 49_000);
        policy.prefill_ran(LaneId(2), 0, ms(50), ms(50));
        // Right after a prefill a long prompt waits for a decode round; the
        // 1,000 tokens the restore left do not.
        assert_eq!(policy.next_action(ms(60)), Action::Prefill(LaneId(2)));
    }

    #[test]
    fn a_restore_credit_past_the_prompt_stops_at_zero() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 10, ms(0));
        policy.prefill_restored(LaneId(1), 11);
        assert_eq!(policy.next_action(ms(0)), Action::Decode(vec![LaneId(1)]));
    }

    #[test]
    fn a_restore_credit_for_an_unknown_lane_changes_nothing() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 10, ms(0));
        policy.prefill_restored(LaneId(2), 10);
        assert_eq!(policy.next_action(ms(0)), Action::Prefill(LaneId(1)));
    }

    #[test]
    fn removing_a_request_takes_it_out_waiting_or_admitted() {
        let mut policy = policy();
        admitted(&mut policy, 1, Priority::Normal, 10, ms(0));
        policy.submit(LaneId(2), Priority::Normal, 10, ms(1));
        assert!(policy.remove(LaneId(2), true));
        assert!(policy.remove(LaneId(1), true));
        assert!(!policy.remove(LaneId(1), true), "already gone");
        assert_eq!((policy.active(), policy.waiting()), (0, 0));
        assert_eq!(policy.stats().cancelled, 2);
        assert_eq!(policy.next_action(ms(2)), Action::Idle);
    }
}
