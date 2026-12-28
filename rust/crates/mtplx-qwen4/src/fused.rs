//! Which fused kernels a thread's forwards take.
//!
//! Each [`Fused`] lane is on unless its switch says off, and each can be turned on or off on one thread
//! ([`Fused::force`]), so that one loaded model runs both arms of a comparison.

use std::cell::Cell;
use std::sync::OnceLock;

use crate::recurrence::switch_on;

/// A group of launches that one or a few kernels stand in for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fused {
    /// The hyper-connection reads in three launches ([`crate::stream_read`]).
    Reads,
    /// A GDN layer between its projections in one launch ([`crate::gdn_step`]).
    Steps,
    /// A prompt chunk's GDN rows before and after the recurrence in two launches ([`crate::gdn_prefill`]).
    Prework,
    /// A prompt chunk's hyper-connection reads in three launches ([`crate::wide_read`]).
    WideReads,
    /// A prompt chunk's expert outputs unsorted, weighted and summed in one launch, its token rows read in place
    /// ([`crate::moe_combine`]).
    Combine,
    /// The block drafter's layers and its ring ([`crate::block_kernels`]).
    Drafts,
    /// Block drafts scored on the reduced vocabulary ([`crate::draft_vocab`]), not the whole one.
    DraftHead,
    /// Production's fused PLE post-projection norm and gate ([`crate::ple_fast`]).
    PleFast,
}

/// The lanes, in the order [`Fused::place`] numbers them.
const LANES: usize = 8;

static SWITCHED: [OnceLock<bool>; LANES] = [const { OnceLock::new() }; LANES];

thread_local! {
    static FORCED: [Cell<Option<bool>>; LANES] = const { [const { Cell::new(None) }; LANES] };
    static FREE: Cell<bool> = const { Cell::new(false) };
}

/// While it lives, a verify on this thread may compute its rows any way the kernels like, together or one by one.
///
/// A greedy verify stands for one-token steps, so [`mtplx_mlx::RowStable`] holds its rows to theirs. A sampled round
/// is judged by the law of its own rows, whichever way they were computed, so Python runs it outside that mode
/// (`row_stable_flag = greedy and ..`): one expert read serves every row, and attention takes its rows in one
/// launch. Without either guard a call of several rows also leaves the lanes that give one-row bits, as Python's
/// stock arm would compute it; under this one it keeps them.
#[derive(Debug)]
#[must_use = "the rows are free only while the guard lives"]
pub struct FreeRows {
    before: bool,
}

impl FreeRows {
    /// Free the rows of this thread's forwards until the guard drops.
    pub fn enter() -> Self {
        Self {
            before: FREE.replace(true),
        }
    }

    pub(crate) fn active() -> bool {
        FREE.get()
    }
}

impl Drop for FreeRows {
    fn drop(&mut self) {
        FREE.set(self.before);
    }
}

impl Fused {
    const fn place(self) -> usize {
        match self {
            Self::Reads => 0,
            Self::Steps => 1,
            Self::Prework => 2,
            Self::WideReads => 3,
            Self::Combine => 4,
            Self::Drafts => 5,
            Self::DraftHead => 6,
            Self::PleFast => 7,
        }
    }

    /// The lane's switch, by the name Python's lane of the same launches has.
    #[must_use]
    pub const fn switch(self) -> &'static str {
        match self {
            Self::Reads => "MTPLX_QWEN4_HC_VERIFY_READ",
            Self::Steps => "MTPLX_FUSED_GDN_STEP",
            Self::Prework => "MTPLX_QWEN4_GDN_PREFILL_PREWORK",
            Self::WideReads => "MTPLX_HC_PREFILL_NAX",
            Self::Combine => "MTPLX_QWEN4_MOE_PREFILL_COMBINE",
            Self::Drafts => "MTPLX_BLOCK_DRAFTER_FUSED_KERNELS",
            Self::DraftHead => "MTPLX_BLOCK_DRAFTER_COMPACT_HEAD",
            Self::PleFast => "MTPLX_PLE_FAST_DECODE",
        }
    }

    /// Whether the lane is on for this thread: its guard's choice, else the switch, read once.
    #[must_use]
    pub fn enabled(self) -> bool {
        let forced = FORCED.with(|lanes| lanes.get(self.place()).and_then(Cell::get));
        forced.unwrap_or_else(|| {
            SWITCHED.get(self.place()).is_some_and(|cell| {
                *cell.get_or_init(|| switch_on(std::env::var(self.switch()).ok().as_deref(), true))
            })
        })
    }

    /// Turn the lane on or off for this thread until the guard drops.
    pub fn force(self, on: bool) -> Forced {
        Forced {
            lane: self,
            previous: self.set(Some(on)),
        }
    }

    fn set(self, choice: Option<bool>) -> Option<bool> {
        FORCED.with(|lanes| {
            lanes
                .get(self.place())
                .and_then(|cell| cell.replace(choice))
        })
    }
}

/// A thread's choice for one lane, in place of its switch.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct Forced {
    lane: Fused,
    previous: Option<bool>,
}

impl Drop for Forced {
    fn drop(&mut self) {
        self.lane.set(self.previous);
    }
}

#[cfg(test)]
mod tests {
    use super::{FreeRows, Fused};

    #[test]
    fn a_guard_restores_the_choice_before_it() {
        let _outer = Fused::Reads.force(false);
        {
            let _inner = Fused::Reads.force(true);
            assert!(Fused::Reads.enabled());
            let _other = Fused::Steps.force(false);
            assert!(Fused::Reads.enabled() && !Fused::Steps.enabled());
        }
        assert!(!Fused::Reads.enabled());
    }

    #[test]
    fn rows_are_free_only_under_the_guard() {
        assert!(!FreeRows::active());
        {
            let _outer = FreeRows::enter();
            drop(FreeRows::enter());
            assert!(FreeRows::active(), "an inner guard restores the outer one");
        }
        assert!(!FreeRows::active());
    }
}
