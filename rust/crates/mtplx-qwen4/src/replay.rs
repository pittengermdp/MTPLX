//! A decode forward's launches, recorded and handed back to MLX ([`mtplx_replay`]).
//!
//! A gated-delta layer makes the same dozen launches at every position: nothing in it reads the offset, and its
//! caches keep one size. So do an attention layer's read before its attention, and its write and expert block after
//! it. MLX still builds and walks a graph for all of them in every forward. With the switch on, the first forward of
//! a kind records those launches, and later ones hand them to MLX as one operation. The attention itself, whose
//! shapes move with the position, stays as it is.
//!
//! [`Site`] decides what serves: a recording has to give MLX's bits on two forwards first, and a layer it refuses
//! stays on MLX.
//!
//! The values inside a replay never exist, so a forward's observer is not handed them, as with
//! [`mtplx_mlx::FusedExperts`]. Turning that lane off turns replay off too.

use std::cell::Cell;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::moe_grouped::MAX_ROWS;
use mtplx_mlx::{FusedExperts, RowStable, RowStableKernels};
use mtplx_replay::{Recorder, Report, Site};

use crate::fused::{FreeRows, Fused};
use crate::gdn::GdnCache;
use crate::hyper::Read;
use crate::recurrence::switch_on;
use crate::{Error, Result};

/// Record and replay a decode forward's layers. Off unless it is set to an on value.
const SWITCH: &str = "MTPLX_RS_LAUNCH_REPLAY";

static SWITCHED: OnceLock<bool> = OnceLock::new();

thread_local! {
    static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// A thread's choice, in place of the `MTPLX_RS_LAUNCH_REPLAY` switch.
///
/// A model prepares for replay when it is loaded, so one loaded with the choice off never replays.
#[derive(Debug)]
#[must_use = "the choice ends when the guard drops"]
pub struct LaunchReplay {
    previous: Option<bool>,
}

impl LaunchReplay {
    /// Replay layers (`true`) or build them (`false`) until the guard drops.
    pub fn force(on: bool) -> Self {
        Self {
            previous: FORCED.replace(Some(on)),
        }
    }

    /// Whether this thread replays: the guard's choice, else the switch's.
    #[must_use]
    pub fn enabled() -> bool {
        FORCED.get().unwrap_or_else(|| {
            *SWITCHED.get_or_init(|| switch_on(std::env::var(SWITCH).ok().as_deref(), false))
        })
    }

    /// The recorder, when replay is on. It must exist before MLX compiles a kernel, so ask before loading weights.
    pub(crate) fn recorder() -> Result<Option<Recorder>> {
        Ok(Self::enabled().then(Recorder::install).transpose()?)
    }
}

impl Drop for LaunchReplay {
    fn drop(&mut self) {
        FORCED.set(self.previous);
    }
}

/// What a forward's launches depend on beside its arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Kind {
    rows: i32,
    q8: bool,
    /// A capture returns the projected rows as well.
    capture: bool,
    row_stable: Option<RowStableKernels>,
    free_rows: bool,
}

impl Kind {
    /// The kind of a forward of these streams, or `None` when it has to be built: replays serve a few rows of one
    /// sequence, on the lanes that make a layer a dozen launches.
    fn of(streams: &Array, q8: bool, capture: bool) -> Option<Self> {
        let &[1, rows @ 1..=MAX_ROWS, _] = streams.shape() else {
            return None;
        };
        let serves = LaunchReplay::enabled()
            && streams.dtype() == Dtype::Bfloat16
            && Fused::Reads.enabled()
            && Fused::Steps.enabled()
            && FusedExperts::enabled();
        serves.then(|| Self {
            rows,
            q8,
            capture,
            row_stable: RowStable::kernels(),
            free_rows: FreeRows::active(),
        })
    }
}

/// One layer's recordings.
pub(crate) struct LayerReplay {
    /// A recurrent layer, whole.
    whole: Site<Kind>,
    /// The read of the token mixer's input.
    read: Site<Kind>,
    /// From the token mixer's output to the layer's.
    rest: Site<Kind>,
}

/// A layer's output streams and the mixed input of its token mixer.
type Out = (Array, Array);

fn wrong_outputs() -> Error {
    Error::Config("a replay with other outputs than its layer's".into())
}

impl LayerReplay {
    pub(crate) fn new(recorder: Recorder, layer: usize) -> Self {
        let site = |part: &str| Site::new(recorder, format!("layer {layer} {part}"));
        Self {
            whole: site("whole"),
            read: site("read"),
            rest: site("rest"),
        }
    }

    /// A recurrent layer's forward over `hidden` and `cache`, or `None` when it has to be built.
    ///
    /// `build` is the layer on MLX: its output and the cache it leaves. `weights` lists the arrays it reads
    /// beside its arguments.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot take the replay. A forward that cannot be recorded is not an error.
    pub(crate) fn whole(
        &self,
        hidden: &Array,
        q8: bool,
        cache: &mut GdnCache,
        weights: impl FnOnce() -> Result<Vec<Array>>,
        build: impl Fn(Array, GdnCache) -> Result<(Out, GdnCache)>,
    ) -> Result<Option<Out>> {
        let (Some(kind), Some(conv), Some(state)) = (
            Kind::of(hidden, q8, cache.capture),
            cache.conv.clone(),
            cache.state.clone(),
        ) else {
            return Ok(None);
        };
        let inputs = [hidden.clone(), conv, state];
        let made = self.whole.call(kind, &inputs, weights, |inputs| {
            let [hidden, conv, state] = arrays(inputs)?;
            let cache = GdnCache::holding(conv, state, kind.capture);
            let ((streams, mixed), left) = build(hidden, cache)?;
            let left = left.into_parts().ok_or_else(|| {
                Error::Unsupported("the recurrence did not run in one launch".into())
            })?;
            Ok([streams, mixed].into_iter().chain(left).collect())
        })?;
        let Some(made) = made else {
            return Ok(None);
        };
        let [_, conv, state] = inputs;
        let mut made = made.into_iter();
        let (Some(streams), Some(mixed)) = (made.next(), made.next()) else {
            return Err(wrong_outputs());
        };
        cache.restore((conv, state), made)?;
        Ok(Some((streams, mixed)))
    }

    /// The read of `hidden` before the token mixer, or `None` when it has to be built with `build`.
    ///
    /// # Errors
    ///
    /// As [`LayerReplay::whole`].
    pub(crate) fn read(
        &self,
        hidden: &Array,
        q8: bool,
        weights: impl FnOnce() -> Result<Vec<Array>>,
        build: impl Fn(Array) -> Result<Read>,
    ) -> Result<Option<Read>> {
        let Some(kind) = Kind::of(hidden, q8, false) else {
            return Ok(None);
        };
        let inputs = [hidden.clone()];
        let made = self.read.call(kind, &inputs, weights, |inputs| {
            let [hidden] = arrays(inputs)?;
            let read = build(hidden)?;
            if !read.is_doubled() {
                return Err(Error::Unsupported(
                    "the read did not run in a kernel".into(),
                ));
            }
            Ok(vec![read.mixed, read.inject])
        })?;
        made.map(|made| {
            let [mixed, inject] = made.try_into().map_err(|_| wrong_outputs())?;
            Ok(Read::doubled(mixed, hidden.clone(), inject))
        })
        .transpose()
    }

    /// The layer's output from its mixer's `read` and output `block`, or `None` when it has to be built with
    /// `build`.
    ///
    /// # Errors
    ///
    /// As [`LayerReplay::whole`].
    pub(crate) fn rest(
        &self,
        read: &Read,
        block: &Array,
        q8: bool,
        weights: impl FnOnce() -> Result<Vec<Array>>,
        build: impl Fn(&Read, &Array) -> Result<Array>,
    ) -> Result<Option<Array>> {
        let Some(kind) = Kind::of(&read.streams, q8, false).filter(|_| read.is_doubled()) else {
            return Ok(None);
        };
        let inputs = [&read.mixed, &read.streams, &read.inject, block].map(Clone::clone);
        let made = self.rest.call(kind, &inputs, weights, |inputs| {
            let [mixed, streams, inject, block] = arrays(inputs)?;
            Ok(vec![build(&Read::doubled(mixed, streams, inject), &block)?])
        })?;
        made.map(|made| made.into_iter().next().ok_or_else(wrong_outputs))
            .transpose()
    }

    pub(crate) fn report(&self, report: &mut Report) {
        for site in [&self.whole, &self.read, &self.rest] {
            site.report(report);
        }
    }
}

fn arrays<const N: usize>(inputs: &[Array]) -> Result<[Array; N]> {
    inputs
        .to_vec()
        .try_into()
        .map_err(|_| Error::Config(format!("{} arrays for a replay of {N}", inputs.len())))
}
