//! G4: a launch census the port owns.
//!
//! Nothing in the stack can count Metal launches for us. `mlx-rs` exposes `eval`, streams and transforms but no
//! step counter; `mlx-c`'s whole Metal surface is `is_available`, the metallib path, and GPU capture
//! (`mlx_metal_start_capture`), and capture writes a `.gputrace` bundle rather than a number. Python does have
//! the equivalent — `mtplx/engine/runtime.py`'s `Trace.exported()["steps"]`, which is what
//! `tests/test_moe_grouped_verify.py:1000` asserts launch counts with — so the grouped-MoE port would be
//! landing its headline claim (3 launches per layer instead of the port's many) against an instrument that only
//! exists on the side being replaced. That is the reason this module exists and the reason the plan put it
//! before the kernels.
//!
//! ## What is being counted, and why that is the right quantity
//!
//! MLX is lazy: an op call appends a node to a graph, and evaluation issues one kernel per node. So counting
//! *graph steps at the call site* counts what Python's `exported()["steps"]` counts, and the two sides of a
//! future A/B are measured in the same unit. It is not counting Metal encoders or command buffers, which MLX
//! may batch; a launch-count claim about dispatch structure is a claim about steps, and this says so rather
//! than implying it sees the GPU queue.
//!
//! ## The failure this is built to avoid
//!
//! A census that silently omits a lane is worse than no census, because it reads as complete: the port's
//! baseline would look smaller than it is, and the grouped lane's reduction would then look larger than the
//! truth. So every count is attributed to a named site, the total is the sum of the sites rather than a
//! separately incremented number, and the tests inject known launches per lane and require the census to move
//! by exactly that many. An instrument whose sensitivity is only demonstrated on the lane it already sees is
//! not an instrument.

use std::cell::RefCell;
use std::collections::BTreeMap;

thread_local! {
    static SITES: RefCell<BTreeMap<&'static str, u32>> = const { RefCell::new(BTreeMap::new()) };
}

/// Record one step at `site`.
///
/// `site` is a literal owned by the caller, so a census row can be traced back to the line that produced it.
pub fn note(site: &'static str) {
    SITES.with(|sites| *sites.borrow_mut().entry(site).or_insert(0) += 1);
}

/// Run `run` after recording one step at `site`.
///
/// The generic form exists so a call site can be counted without restructuring the expression around it, which
/// is what keeps this usable inside the chained arithmetic of a `MoE` block.
///
/// # Errors
///
/// Whatever `run` returns.
pub fn counted<T>(
    site: &'static str,
    run: impl FnOnce() -> Result<T, mlx_rs::error::Exception>,
) -> Result<T, mlx_rs::error::Exception> {
    note(site);
    run()
}

/// Count one stock-op step at `stock.<op>`, running `run`.
///
/// The stock ops are the lane no kernel-side counter can see: the tile and FWHT32 counters only know about the
/// port's own Metal kernels, so without this the census would report the custom kernels and quietly drop
/// everything else in the block.
///
/// A macro rather than a function because the site name must be `'static`: building it by concatenation at call
/// time would either leak a boxed string per step or force an allocation in what is otherwise a counter bump,
/// and `concat!` does neither.
///
/// `$run` is the **value** expression, so it may use `?` internally and the wrapper supplies `Ok`. Passing a
/// `Result` expression here would double-wrap it.
#[macro_export]
macro_rules! stock_step {
    ($op:literal, $run:expr) => {
        $crate::launches::counted(concat!("stock.", $op), || Ok({ $run }))
    };
}

/// What the port enqueued since the last [`take`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Census {
    /// Steps per named site, ordered by site name.
    pub sites: Vec<(&'static str, u32)>,
}

impl Census {
    /// Steps attributed to any site whose name contains `needle`.
    #[must_use]
    pub fn matching(&self, needle: &str) -> u32 {
        self.sites
            .iter()
            .filter(|(site, _)| site.contains(needle))
            .map(|(_, n)| n)
            .sum()
    }

    /// Steps at exactly `site`.
    #[must_use]
    pub fn at(&self, site: &str) -> u32 {
        self.sites
            .iter()
            .find(|(got, _)| *got == site)
            .map_or(0, |(_, n)| *n)
    }

    /// Total steps, summed from the sites rather than tracked separately, so a site that is recorded but not
    /// summed cannot hide.
    #[must_use]
    pub fn total(&self) -> u32 {
        self.sites.iter().map(|(_, n)| n).sum()
    }

    /// The census as the table a report would print.
    #[must_use]
    pub fn rows(&self) -> Vec<(&'static str, u32)> {
        self.sites.clone()
    }
}

/// Drain and return this thread's census.
///
/// Draining (rather than snapshotting) is what makes the instrument usable as a per-block measurement: a caller
/// clears, runs one `MoE` block, and reads exactly that block's steps.
#[must_use]
pub fn take() -> Census {
    SITES.with(|sites| Census {
        sites: std::mem::take(&mut *sites.borrow_mut())
            .into_iter()
            .collect(),
    })
}
