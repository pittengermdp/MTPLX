//! Starting a decode forward on the GPU while the rest of it is still being built.
//!
//! A decode step, or a drafted verify, needs its tokens on the host (the n-gram table is read by token id), so the
//! GPU has nothing to do from the moment they are read until the forward's graph is built and launched. Handing
//! MLX the layers built so far, each as it is built, lets the GPU work through them while the host builds the rest.
//!
//! No value changes. `async_eval` runs what its argument needs and nothing twice: a later evaluation takes an
//! array that is already launched as it is (`eval_impl` descends into unscheduled inputs only), and the launches
//! of one stream run in the order they were committed. What changes is where the command buffers are cut.

use std::cell::Cell;
use std::sync::OnceLock;

/// Layers between launches of a decode forward: one token, a drafted verify, or a few lanes of either; and of the
/// block drafter's own layers. `0` builds the whole forward first.
const SWITCH: &str = "MTPLX_QWEN4_LAUNCH_AHEAD";

/// Unset, every layer is launched as it is built. On 6 and 12 layers of the served pack that beat every wider
/// interval and none, for one token, a verify of 4 rows and a block draft (`rust/tools/parity/README.md`).
const DEFAULT: usize = 1;

/// Layers between launches of a prompt chunk, as Python's switch of this name: each takes the stream and the
/// layers' recurrent states, so that a layer's intermediates end with it. `0` launches the chunk whole.
const CHUNK_SWITCH: &str = "MTPLX_QWEN4_PREFILL_MIDLOOP_EVAL";

/// One attention group of the family.
const CHUNK_DEFAULT: usize = 4;

/// The fewest rows of a prompt chunk that launches as it is built.
pub(crate) const CHUNK_MIN_ROWS: usize = 1024;

static SWITCHED: OnceLock<usize> = OnceLock::new();
static CHUNK_SWITCHED: OnceLock<usize> = OnceLock::new();

/// Layers between launches of a prompt chunk of `rows` rows.
pub(crate) fn chunk_layers(rows: usize) -> usize {
    if rows < CHUNK_MIN_ROWS {
        return 0;
    }
    *CHUNK_SWITCHED
        .get_or_init(|| interval(std::env::var(CHUNK_SWITCH).ok().as_deref(), CHUNK_DEFAULT))
}

thread_local! {
    static FORCED: Cell<Option<usize>> = const { Cell::new(None) };
}

/// A thread's launch interval, in place of the `MTPLX_QWEN4_LAUNCH_AHEAD` switch.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct LaunchAhead {
    previous: Option<usize>,
}

impl LaunchAhead {
    /// Launch a decode forward every `layers` layers (0: only when it is built) until the guard drops.
    pub fn force(layers: usize) -> Self {
        Self {
            previous: FORCED.replace(Some(layers)),
        }
    }

    /// This thread's interval: the guard's, else the switch's.
    #[must_use]
    pub fn layers() -> usize {
        FORCED.get().unwrap_or_else(|| {
            *SWITCHED.get_or_init(|| interval(std::env::var(SWITCH).ok().as_deref(), DEFAULT))
        })
    }
}

impl Drop for LaunchAhead {
    fn drop(&mut self) {
        FORCED.set(self.previous);
    }
}

/// A switch's value: a number of layers, or `unset` when it is not one.
fn interval(raw: Option<&str>, unset: usize) -> usize {
    raw.and_then(|value| value.trim().parse().ok())
        .unwrap_or(unset)
}

/// Whether a forward of `layers` layers launches what it has after layer `index`. Never after the last layer:
/// the caller launches the rest with the logits.
pub(crate) const fn launches_after(index: usize, layers: usize, every: usize) -> bool {
    every > 0 && (index + 1).is_multiple_of(every) && index + 1 < layers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_fall_between_layers_and_never_after_the_last() {
        let after = |layers, every| -> Vec<usize> {
            (0..layers)
                .filter(|&index| launches_after(index, layers, every))
                .collect()
        };
        assert_eq!(after(40, 0), Vec::<usize>::new());
        assert_eq!(after(40, 10), [9, 19, 29]);
        assert_eq!(after(4, 1), [0, 1, 2]);
        assert_eq!(after(4, 4), Vec::<usize>::new());
    }

    #[test]
    fn the_switch_is_a_number_of_layers() {
        assert_eq!(interval(Some(" 8 "), 4), 8);
        assert_eq!(interval(Some("0"), 4), 0);
        for not_a_number in [None, Some(""), Some("yes"), Some("-3")] {
            assert_eq!(interval(not_a_number, 4), 4, "{not_a_number:?}");
        }
        assert_eq!(chunk_layers(CHUNK_MIN_ROWS - 1), 0);
    }

    #[test]
    fn a_guard_holds_while_it_lives() {
        let _outer = LaunchAhead::force(4);
        {
            let _inner = LaunchAhead::force(0);
            assert_eq!(LaunchAhead::layers(), 0);
        }
        assert_eq!(LaunchAhead::layers(), 4);
    }
}
