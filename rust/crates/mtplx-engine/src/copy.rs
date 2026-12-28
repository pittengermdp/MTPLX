//! Context-copy drafts for the block lane: when the last `SPAN` generated
//! tokens occur in the prompt, the prompt's continuation of the match replaces
//! the drafter's drafts for one round, which verifies them as it verifies any
//! drafts. The drafter is then skipped for that round; a sampled round gives
//! each copied draft a proposal row that holds that one token with mass 1.0.
//!
//! The Rust port of `_PromptCopy` in `mtplx/block_draft/serve_loop.py` and
//! `PromptIndex` in `native/engine/batch_mtp_copy.h`: a hash chooses the
//! candidates, the ids themselves decide a match. All decisions (when to look,
//! which block, when to widen) live here, and nothing here touches an MLX
//! array.

use serde::{Deserialize, Serialize};

#[cfg(test)]
mod timing;

/// Tokens of generated tail that must occur in the prompt.
const SPAN: usize = 10;
/// Occurrences looked at per probe, latest first.
const CANDIDATES: usize = 32;
/// Drafts of a widened round, which verifies 8 rows.
pub(crate) const WIDE_DRAFTS: usize = 7;
/// The rolling polynomial hash's multiplier.
const BASE: u64 = 1_000_003;
/// A chain's end: no earlier run.
const NONE: u32 = u32::MAX;
/// The most buckets a prompt indexes.
const MAX_BUCKETS: usize = 65_536;

/// What a block lane does with the prompt's text: look for the generated tail
/// in the prompt and, on a match, draft the prompt's continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextCopy {
    /// Never look.
    Off,
    /// Look and count the hits, but draft nothing from the prompt.
    Shadow,
    /// Draft the prompt's continuation on a match.
    On,
}

impl ContextCopy {
    /// The mode the two switches ask for: `MTPLX_CONTEXT_COPY` and
    /// `MTPLX_CONTEXT_COPY_BATCHED`, read once per process.
    #[must_use]
    pub fn from_env() -> Self {
        static MODE: std::sync::LazyLock<ContextCopy> = std::sync::LazyLock::new(|| {
            let copy = std::env::var("MTPLX_CONTEXT_COPY").ok();
            let batched = std::env::var("MTPLX_CONTEXT_COPY_BATCHED").ok();
            ContextCopy::parse(copy.as_deref(), batched.as_deref())
        });
        *MODE
    }

    /// A switch is off when its trimmed, lower-cased value is `0`, `false`,
    /// `no` or `off`. Either switch off gives [`ContextCopy::Off`], else
    /// `batched` equal to `shadow` gives [`ContextCopy::Shadow`], and anything
    /// else, unset included, gives [`ContextCopy::On`].
    fn parse(copy: Option<&str>, batched: Option<&str>) -> Self {
        let off = |value: Option<&str>| {
            value.is_some_and(|raw| {
                ["0", "false", "no", "off"].contains(&raw.trim().to_ascii_lowercase().as_str())
            })
        };
        if off(copy) || off(batched) {
            return Self::Off;
        }
        if batched.is_some_and(|raw| raw.trim().eq_ignore_ascii_case("shadow")) {
            Self::Shadow
        } else {
            Self::On
        }
    }
}

/// What a generation's context copy did, on the rounds it served.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyStats {
    /// Rounds that looked for a match.
    pub probes: u64,
    /// Probes that found a block; [`ContextCopy::Shadow`] counts them too.
    pub hits: u64,
    /// Rounds that verified a copied block.
    pub rounds: u64,
    /// Drafts the copied blocks held.
    pub drafted_tokens: u64,
    /// Copied drafts the trunk agreed with.
    pub accepted_drafts: u64,
    /// Rounds whose every copied token held.
    pub full_blocks: u64,
    /// Blocks widened to 7 (`WIDE_DRAFTS`) drafts.
    pub promotions: u64,
    /// Times a poor copied run suspended the lane and backed off.
    #[serde(default)]
    pub suspensions: u64,
}

/// One lane's context copy: the mode, the prompt's id limit, the widening
/// switch, the prompt index built on the first probe, the token count the last
/// full copy ended at, and the counts.
pub(crate) struct PromptCopy {
    mode: ContextCopy,
    limit: i64,
    wide: bool,
    index: Option<PromptIndex>,
    continue_at: Option<usize>,
    /// The MTP copy lane's acceptance feedback: an EMA of how much of each
    /// copied block the trunk kept, how many rounds fed it, when a collapse
    /// may probe again, and the current backoff in generated tokens.
    ema: f64,
    seen: u32,
    suspend_until: usize,
    backoff: usize,
    stats: CopyStats,
}

impl PromptCopy {
    pub(crate) fn new(mode: ContextCopy, limit: i64, wide: bool) -> Self {
        Self {
            mode,
            limit,
            wide,
            index: None,
            continue_at: None,
            ema: 0.5,
            seen: 0,
            suspend_until: 0,
            backoff: 64,
            stats: CopyStats::default(),
        }
    }

    pub(crate) fn set_mode(&mut self, mode: ContextCopy) {
        self.mode = mode;
    }

    /// The round's drafts when the last `SPAN` generated tokens occur in the
    /// prompt: the prompt's continuation of the match. With `wide`, `drafts <
    /// WIDE_DRAFTS <= most` and the last recorded round a full copy that ended
    /// at `tokens`' length, the continuation is tried at `WIDE_DRAFTS` first
    /// and counts a promotion when it is found. The acceptance guard suspends
    /// a lane whose copied blocks keep failing. `None` in
    /// [`ContextCopy::Shadow`], which still counts the hit. The match is
    /// against `tokens` alone, never the prompt's own end.
    pub(crate) fn propose(
        &mut self,
        prompt: &[i64],
        tokens: &[i64],
        drafts: usize,
        most: usize,
    ) -> Option<Vec<i64>> {
        if self.mode == ContextCopy::Off || drafts == 0 || tokens.len() < SPAN {
            return None;
        }
        // An incidental match on novel text accepts little and costs a full
        // verify; after a collapse the neural drafter gets the budget back,
        // for longer each time, as the MTP copy lane does.
        if self.mode == ContextCopy::On && tokens.len() < self.suspend_until {
            return None;
        }
        let index = self
            .index
            .get_or_insert_with(|| PromptIndex::new(prompt, self.limit));
        self.stats.probes += 1;
        let mut block = None;
        let mut wide = false;
        if self.wide
            && drafts < WIDE_DRAFTS
            && WIDE_DRAFTS <= most
            && self.continue_at == Some(tokens.len())
        {
            block = index.block(prompt, tokens, WIDE_DRAFTS);
            wide = block.is_some();
        }
        if block.is_none() {
            block = index.block(prompt, tokens, drafts);
        }
        if block.is_some() {
            self.stats.hits += 1;
        }
        match self.mode {
            ContextCopy::Shadow => None,
            ContextCopy::Off | ContextCopy::On => {
                if wide {
                    self.stats.promotions += 1;
                }
                block.map(<[i64]>::to_vec)
            }
        }
    }

    /// Count a round that verified a copied block: `drafted` drafts, `accepted`
    /// of them actually emitted, and the lane's token count after the round.
    /// A full round is remembered for the widening rule and counts a full
    /// block; anything else forgets it. The acceptance guard reads the recent
    /// rounds. A drafter round is not recorded; it moves the token count on,
    /// which is what stops a later copy from widening.
    pub(crate) fn record(&mut self, drafted: usize, accepted: usize, tokens: usize) {
        self.stats.rounds += 1;
        self.stats.drafted_tokens += u64::try_from(drafted).unwrap_or(u64::MAX);
        self.stats.accepted_drafts += u64::try_from(accepted).unwrap_or(u64::MAX);
        let ratio = if drafted == 0 {
            0.0
        } else {
            let accepted = f64::from(u32::try_from(accepted).unwrap_or(u32::MAX));
            let drafted = f64::from(u32::try_from(drafted).unwrap_or(u32::MAX));
            (accepted / drafted).min(1.0)
        };
        self.ema = 0.7 * self.ema + 0.3 * ratio;
        self.seen += 1;
        if ratio >= 0.5 {
            self.backoff = 64;
        }
        if self.seen >= 3 && self.ema < 0.35 {
            self.suspend_until = tokens.saturating_add(self.backoff);
            self.backoff = self.backoff.saturating_mul(2).min(4096);
            self.ema = 0.5;
            self.seen = 0;
            self.stats.suspensions += 1;
        }
        if accepted == drafted {
            self.stats.full_blocks += 1;
            self.continue_at = Some(tokens);
        } else {
            self.continue_at = None;
        }
    }

    /// The counts, `None` when the mode is [`ContextCopy::Off`].
    pub(crate) fn into_stats(self) -> Option<CopyStats> {
        (self.mode != ContextCopy::Off).then_some(self.stats)
    }
}

/// The prompt's runs of `SPAN` ids, hashed into chains of end positions,
/// latest first. A run that holds an id below 0 or at or above the limit is
/// not indexed.
struct PromptIndex {
    /// The last run's end position per bucket; [`NONE`] when none.
    heads: Vec<u32>,
    /// Each indexed end position's predecessor in its bucket, linking it to
    /// the previous one; [`NONE`] when none. Of the prompt's length.
    previous: Vec<u32>,
    /// Ids at or above this are not indexed and not drafted.
    limit: i64,
}

/// The bucket a hash lands in: the native index's mix, masked to the bucket
/// count (a power of two).
fn bucket_of(hash: u64, buckets: usize) -> usize {
    usize::try_from(hash ^ (hash >> 32)).unwrap_or(usize::MAX) & (buckets - 1)
}

impl PromptIndex {
    fn new(prompt: &[i64], limit: i64) -> Self {
        // A prompt too long for u32 positions indexes nothing.
        if u32::try_from(prompt.len().saturating_sub(1)).is_err() {
            return Self {
                heads: vec![NONE; 1],
                previous: Vec::new(),
                limit,
            };
        }
        let buckets = prompt.len().next_power_of_two().min(MAX_BUCKETS);
        let mut heads = vec![NONE; buckets];
        let mut previous = vec![NONE; prompt.len()];
        let mut power = 1u64;
        for _ in 0..SPAN {
            power = power.wrapping_mul(BASE);
        }
        // One pass over the prompt: the rolling polynomial hash of the run
        // ending at `end`, the run's first id most significant, updated by
        // adding the new id and dropping the id that left the window.
        let mut hash = 0u64;
        let mut window = 0usize;
        for (end, &id) in prompt.iter().enumerate() {
            if id < 0 || id >= limit {
                hash = 0;
                window = 0;
                continue;
            }
            hash = hash
                .wrapping_mul(BASE)
                .wrapping_add(u64::try_from(id).unwrap_or(u64::MAX));
            if window == SPAN {
                let out = u64::try_from(prompt[end - SPAN]).unwrap_or(u64::MAX);
                hash = hash.wrapping_sub(out.wrapping_mul(power));
            }
            window = (window + 1).min(SPAN);
            if window == SPAN {
                let bucket = bucket_of(hash, buckets);
                previous[end] = heads[bucket];
                heads[bucket] = u32::try_from(end).unwrap_or(NONE);
            }
        }
        Self {
            heads,
            previous,
            limit,
        }
    }

    /// The block after the tail's last `SPAN` ids: the first occurrence,
    /// latest first among at most [`CANDIDATES`] visited entries (every entry
    /// visited counts, a collision too), whose continuation of `drafts` ids
    /// exists in the prompt and lies in `0..limit`. The ids are compared
    /// themselves, never the hash alone.
    fn block<'a>(&self, prompt: &'a [i64], tail: &[i64], drafts: usize) -> Option<&'a [i64]> {
        if drafts == 0 || tail.len() < SPAN {
            return None;
        }
        let span = &tail[tail.len() - SPAN..];
        if !span.iter().all(|&id| id >= 0 && id < self.limit) {
            return None;
        }
        let mut hash = 0u64;
        for &id in span {
            hash = hash
                .wrapping_mul(BASE)
                .wrapping_add(u64::try_from(id).unwrap_or(u64::MAX));
        }
        let mut node = self.heads[bucket_of(hash, self.heads.len())];
        let mut left = CANDIDATES;
        while node != NONE && left > 0 {
            left -= 1;
            let end = node as usize;
            node = self.previous.get(end).copied().unwrap_or(NONE);
            let Some(start) = end.checked_sub(SPAN - 1) else {
                continue;
            };
            if prompt.get(start..=end) != Some(span) {
                continue;
            }
            let Some(last) = end.checked_add(drafts) else {
                continue;
            };
            let Some(cont) = prompt.get(end + 1..=last) else {
                continue;
            };
            if cont.iter().all(|&id| id >= 0 && id < self.limit) {
                return Some(cont);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BASE, CANDIDATES, ContextCopy, CopyStats, MAX_BUCKETS, PromptCopy, PromptIndex, SPAN,
        bucket_of,
    };

    /// The block after a match is the prompt's continuation.
    #[test]
    fn the_block_after_a_match_is_the_prompts_continuation() {
        let prompt = [10, 20, 30, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 77, 88, 99, 100].to_vec();
        let index = PromptIndex::new(&prompt, 1_000);
        let tail = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].to_vec();
        // The run ends at 12; the block is the three ids after it.
        assert_eq!(index.block(&prompt, &tail, 3), Some(&prompt[13..16]));
    }

    /// Of two occurrences with different continuations the later one is used.
    #[test]
    fn the_later_of_two_occurrences_is_used() {
        let prompt = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 50, 51, 52, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 60, 61, 62,
        ]
        .to_vec();
        let index = PromptIndex::new(&prompt, 1_000);
        let tail = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].to_vec();
        // The run ends at 9 (continuation 50, 51, 52) and at 22 (60, 61, 62).
        assert_eq!(index.block(&prompt, &tail, 3), Some(&prompt[23..26]));
    }

    /// An occurrence too close to the prompt's end is passed over for an
    /// earlier one, and with none earlier there is no block.
    #[test]
    fn an_occurrence_too_close_to_the_end_is_passed_over() {
        let run = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
        let mut prompt = vec![42, 43, 44, 45];
        prompt.extend_from_slice(&run);
        prompt.extend_from_slice(&[46, 47, 48]);
        prompt.extend_from_slice(&run);
        let tail = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14].to_vec();
        // The run ends at 13 (continuation 46, 47, 48) and at 25, whose
        // continuation runs past the prompt's end of 27 ids.
        let index = PromptIndex::new(&prompt, 1_000);
        assert_eq!(index.block(&prompt, &tail, 3), Some(&prompt[14..17]));
        let mut short = vec![42, 43, 44, 45];
        short.extend_from_slice(&run);
        // The only occurrence ends at the prompt's last id: no room for three.
        let index = PromptIndex::new(&short, 1_000);
        assert_eq!(index.block(&short, &tail, 3), None);
    }

    /// An id at the limit inside the continuation, and one inside the matched
    /// run, give no block.
    #[test]
    fn an_id_at_the_limit_gives_no_block() {
        let limit = 20;
        // The run 4..=13 ends at 12; its continuation holds 20, the limit.
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 20, 15, 16].to_vec();
        let index = PromptIndex::new(&prompt, limit);
        let tail = [0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13].to_vec();
        assert_eq!(index.block(&prompt, &tail, 3), None);
        // The matched run itself holds the limit, so it is not indexed and the
        // tail's own ids fail the range check.
        let prompt = [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 20, 15, 16, 17].to_vec();
        let index = PromptIndex::new(&prompt, limit);
        let tail = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 20].to_vec();
        assert_eq!(index.block(&prompt, &tail, 3), None);
    }

    /// The index equals a brute-force scan of the prompt: 200 pseudo-random
    /// prompts of 300 ids over a 3-letter alphabet, probed with tails taken
    /// from the prompt itself.
    ///
    /// The scan applies the 32-candidate rule only to true matches, while the
    /// index also counts hash collisions among its 32 candidates, so a tail is
    /// compared only where it has at most 32 true matches and no other run
    /// shares one of their buckets — then the index's candidates are exactly
    /// the scan's. With a 3-letter alphabet over 300 ids no tail comes near
    /// 32 occurrences; the guard skips one that ever would, so the test relies
    /// on the bucket rule, not on the alphabet keeping the count down.
    #[test]
    fn the_index_matches_a_brute_force_scan() {
        let limit = 1_000;
        let alphabet = [7, 8, 9];
        // A small linear congruential generator over the alphabet.
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            alphabet[usize::try_from(state >> 33).unwrap_or(0) % 3]
        };
        let mut repeated = 0;
        for round in 0..200 {
            let prompt: Vec<i64> = (0..300).map(|_| next()).collect();
            // Every run's bucket, by the end position it indexes.
            let bucket_count = prompt.len().next_power_of_two().min(MAX_BUCKETS);
            let mut buckets: Vec<Option<usize>> = vec![None; prompt.len()];
            for (start, window) in prompt.windows(SPAN).enumerate() {
                let hash = window.iter().fold(0u64, |hash, &id| {
                    hash.wrapping_mul(BASE)
                        .wrapping_add(u64::try_from(id).unwrap_or(u64::MAX))
                });
                buckets[start + SPAN - 1] = Some(bucket_of(hash, bucket_count));
            }
            let index = PromptIndex::new(&prompt, limit);
            for start in (0..prompt.len() - SPAN).step_by(7) {
                let tails = [
                    prompt[start..].to_vec(),
                    prompt[start..(start + SPAN + 5).min(prompt.len())].to_vec(),
                ];
                for tail in tails {
                    let span = &tail[tail.len() - SPAN..];
                    // The true matches, latest first.
                    let hits: Vec<usize> = (SPAN - 1..prompt.len())
                        .rev()
                        .filter(|&end| prompt[end + 1 - SPAN..=end] == *span)
                        .collect();
                    let comparable = hits.len() <= CANDIDATES
                        && !hits.iter().any(|&end| {
                            let Some(bucket) = buckets[end] else {
                                return false;
                            };
                            buckets.iter().enumerate().any(|(other, entry)| {
                                !hits.contains(&other) && *entry == Some(bucket)
                            })
                        });
                    // Whatever shares the bucket, a block only ever follows a
                    // true match.
                    if let Some(block) = index.block(&prompt, &tail, 1) {
                        assert!(
                            hits.iter()
                                .any(|&end| prompt.get(end + 1..end + 2) == Some(block)),
                            "round {round}, tail at {start}: a block after no match"
                        );
                    }
                    if !comparable {
                        continue;
                    }
                    repeated += usize::from(hits.len() > 1);
                    for &drafts in &[3, 7] {
                        let mut want = None;
                        for &end in &hits {
                            let Some(last) = end.checked_add(drafts) else {
                                continue;
                            };
                            if last >= prompt.len() {
                                continue;
                            }
                            let cont = &prompt[end + 1..=last];
                            if cont.iter().all(|&id| (0..limit).contains(&id)) {
                                want = Some(cont.to_vec());
                                break;
                            }
                        }
                        let found = index.block(&prompt, &tail, drafts);
                        assert_eq!(found, want.as_deref(), "round {round}, tail at {start}");
                    }
                }
            }
        }
        assert!(
            repeated > 20,
            "only {repeated} tails occurred more than once"
        );
    }

    /// Widening follows the recorded run: a full copy whose round ended at the
    /// lane's token count widens the next round to `WIDE_DRAFTS` while the
    /// budget allows; a partial round, a narrow `most`, or a round in between
    /// that was not recorded stops it.
    #[test]
    fn widening_follows_the_recorded_run() {
        let prompt: Vec<i64> = (0..100).collect();
        let tail = |n: i64| -> Vec<i64> { (0..n).collect() };
        let mut copy = PromptCopy::new(ContextCopy::On, 1_000, true);
        assert_eq!(
            copy.propose(&prompt, &tail(10), 3, 100),
            Some(vec![10, 11, 12])
        );
        copy.record(3, 3, 14);
        assert_eq!(
            copy.propose(&prompt, &tail(14), 3, 100),
            Some(vec![14, 15, 16, 17, 18, 19, 20])
        );
        copy.record(7, 7, 22);
        assert_eq!(
            copy.propose(&prompt, &tail(22), 3, 100),
            Some(vec![22, 23, 24, 25, 26, 27, 28])
        );
        copy.record(7, 1, 24);
        assert_eq!(
            copy.propose(&prompt, &tail(24), 3, 100),
            Some(vec![24, 25, 26])
        );
        copy.record(3, 3, 28);
        assert_eq!(
            copy.propose(&prompt, &tail(28), 3, 6),
            Some(vec![28, 29, 30])
        );
        // A drafter round came between: the token count moved on without a
        // record, so the next round does not widen.
        assert_eq!(
            copy.propose(&prompt, &tail(30), 3, 100),
            Some(vec![30, 31, 32])
        );
        let stats = copy.into_stats().expect("On reports stats");
        assert_eq!((stats.probes, stats.hits, stats.rounds), (6, 6, 4));
        assert_eq!(
            (
                stats.drafted_tokens,
                stats.accepted_drafts,
                stats.full_blocks
            ),
            (20, 14, 3)
        );
        assert_eq!(stats.promotions, 2);
        // With `wide` false a full record is followed by 3 ids.
        let mut plain = PromptCopy::new(ContextCopy::On, 1_000, false);
        assert_eq!(
            plain.propose(&prompt, &tail(10), 3, 100),
            Some(vec![10, 11, 12])
        );
        plain.record(3, 3, 14);
        assert_eq!(
            plain.propose(&prompt, &tail(14), 3, 100),
            Some(vec![14, 15, 16])
        );
    }

    /// `Off` returns no block and no stats; `Shadow` returns no block but
    /// counts the hit.
    #[test]
    fn off_returns_nothing_and_shadow_counts_the_hit() {
        let prompt: Vec<i64> = (0..40).collect();
        let tail: Vec<i64> = (0..12).collect();
        let mut off = PromptCopy::new(ContextCopy::Off, 1_000, true);
        assert_eq!(off.propose(&prompt, &tail, 3, 100), None);
        assert_eq!(off.propose(&prompt, &tail, 0, 100), None);
        assert_eq!(off.propose(&prompt, &tail[..9], 3, 100), None);
        assert_eq!(off.into_stats(), None);
        let mut shadow = PromptCopy::new(ContextCopy::Shadow, 1_000, true);
        assert_eq!(shadow.propose(&prompt, &tail, 3, 100), None);
        let stats = shadow.into_stats().expect("Shadow reports stats");
        assert_eq!(
            stats,
            CopyStats {
                probes: 1,
                hits: 1,
                ..CopyStats::default()
            }
        );
        assert_eq!(stats.rounds, 0);
    }

    /// Three copied rounds whose acceptance collapses suspend the lane for 64
    /// tokens; after that it probes again, and the next collapse doubles the
    /// backoff. A paying round resets the backoff.
    #[test]
    fn poor_copies_suspend_and_resume_with_backoff() {
        let prompt: Vec<i64> = (0..400).collect();
        let tail = |n: i64| -> Vec<i64> { (0..n).collect() };
        let mut copy = PromptCopy::new(ContextCopy::On, 1_000, false);
        for (start, end) in [(10, 14), (14, 18), (18, 22)] {
            assert_eq!(
                copy.propose(&prompt, &tail(start), 3, 100),
                Some(vec![start, start + 1, start + 2])
            );
            copy.record(3, 0, usize::try_from(end).expect("small token count"));
        }
        // Suspended at 22 until 86 generated tokens.
        assert_eq!(copy.propose(&prompt, &tail(22), 3, 100), None);
        assert_eq!(
            copy.propose(&prompt, &tail(86), 3, 100),
            Some(vec![86, 87, 88])
        );
        assert_eq!(copy.into_stats().expect("On reports stats").suspensions, 1);

        // The next collapse backs off twice as long.
        let mut copy = PromptCopy::new(ContextCopy::On, 1_000, false);
        for (start, end) in [(10, 14), (14, 18), (18, 22)] {
            assert!(copy.propose(&prompt, &tail(start), 3, 100).is_some());
            copy.record(3, 0, usize::try_from(end).expect("small token count"));
        }
        assert!(copy.propose(&prompt, &tail(86), 3, 100).is_some());
        copy.record(3, 0, 90);
        assert!(copy.propose(&prompt, &tail(90), 3, 100).is_some());
        copy.record(3, 0, 94);
        assert!(copy.propose(&prompt, &tail(94), 3, 100).is_some());
        copy.record(3, 0, 98);
        // Suspended at 98 until 226.
        assert_eq!(copy.propose(&prompt, &tail(98), 3, 100), None);
        assert_eq!(
            copy.propose(&prompt, &tail(226), 3, 100),
            Some(vec![226, 227, 228])
        );

        // A paying copy resets the backoff to the base rate.
        let mut copy = PromptCopy::new(ContextCopy::On, 1_000, false);
        for (start, end) in [(10, 14), (14, 18), (18, 22)] {
            assert!(copy.propose(&prompt, &tail(start), 3, 100).is_some());
            copy.record(3, 0, usize::try_from(end).expect("small token count"));
        }
        assert!(copy.propose(&prompt, &tail(86), 3, 100).is_some());
        copy.record(3, 3, 90);
        assert!(copy.propose(&prompt, &tail(90), 3, 100).is_some());
        copy.record(3, 0, 94);
        assert!(copy.propose(&prompt, &tail(94), 3, 100).is_some());
        copy.record(3, 0, 98);
        // Backoff was reset by the paying round, so this suspension is 64 long.
        assert_eq!(copy.propose(&prompt, &tail(98), 3, 100), None);
        assert_eq!(
            copy.propose(&prompt, &tail(162), 3, 100),
            Some(vec![162, 163, 164])
        );
    }

    /// `parse` reads the two switches: an off word in either position gives
    /// `Off`, `shadow` for the batched switch gives `Shadow`, and anything
    /// else, unset included, gives `On`.
    #[test]
    fn parse_reads_the_two_switches() {
        assert_eq!(ContextCopy::parse(None, None), ContextCopy::On);
        assert_eq!(ContextCopy::parse(Some(""), None), ContextCopy::On);
        assert_eq!(ContextCopy::parse(Some("0"), None), ContextCopy::Off);
        assert_eq!(ContextCopy::parse(None, Some("0")), ContextCopy::Off);
        assert_eq!(ContextCopy::parse(Some(" OFF "), None), ContextCopy::Off);
        assert_eq!(
            ContextCopy::parse(Some("false"), Some("no")),
            ContextCopy::Off
        );
        assert_eq!(
            ContextCopy::parse(Some("no"), Some("shadow")),
            ContextCopy::Off
        );
        assert_eq!(ContextCopy::parse(Some("1"), None), ContextCopy::On);
        assert_eq!(ContextCopy::parse(Some("1"), Some("1")), ContextCopy::On);
        assert_eq!(ContextCopy::parse(Some("shadow"), None), ContextCopy::On);
        assert_eq!(
            ContextCopy::parse(None, Some("shadow")),
            ContextCopy::Shadow
        );
        assert_eq!(
            ContextCopy::parse(Some("On"), Some("SHADOW")),
            ContextCopy::Shadow
        );
    }
}
