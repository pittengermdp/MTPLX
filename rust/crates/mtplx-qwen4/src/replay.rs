//! A decode forward's launches, recorded and handed back to MLX ([`mtplx_replay`]).
//!
//! A gated-delta layer makes the same dozen launches at every position: nothing in it reads the offset, and its
//! caches keep one size. So does an attention layer up to the point where it writes its cache, with the rows'
//! rotations as arguments, and again from what its rows attended to. MLX still builds and walks a graph for all of
//! them in every forward. With the switch on, the first forward of a kind records those launches, and later ones hand
//! them to MLX as one operation.
//!
//! What lies between, the cache writes, the key selection and the attention, has shapes that move with the position
//! and stays on MLX. There the switch turns a row-stable verify's selections, one small graph a row, into one for all
//! its rows ([`crate::qsa`]), and replays the pooling of a completed key block.
//!
//! [`Site`] decides what replays: a recording has to give MLX's bits on two forwards first, and a layer it refuses
//! stays on MLX. Rows select together once that has given the masks and blocks they get one by one.
//!
//! The values inside a replay never exist, so a forward's observer is not handed them, as with
//! [`mtplx_mlx::FusedExperts`]. Turning that lane off turns replay off too.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::OnceLock;

use mtplx_mlx::mlx_rs::{Array, Dtype};
use mtplx_mlx::moe_grouped::MAX_ROWS;
use mtplx_mlx::{FusedExperts, RowStable, RowStableKernels};
use mtplx_replay::{Recorder, Report, Site};

use crate::attention::{Attended, Entered};
use crate::fused::{FreeRows, Fused};
use crate::gdn::GdnCache;
use crate::hyper::Read;
use crate::recurrence::switch_on;
use crate::{Error, Result};

/// Record and replay a decode forward's layers. Off unless it is set to an on value.
const SWITCH: &str = "MTPLX_RS_LAUNCH_REPLAY";

static SWITCHED: OnceLock<bool> = OnceLock::new();
/// A bit mask of replay sites to leave on MLX, for A/B measurement: bit 0 a
/// recurrent layer's whole forward, bit 1 an attention layer's enter and
/// leave, bit 2 the pooling launch. Zero replays every site.
const SKIP_SWITCH: &str = "MTPLX_RS_REPLAY_SKIP";
static SKIPPED: OnceLock<u32> = OnceLock::new();

fn skipped() -> u32 {
    *SKIPPED.get_or_init(|| {
        std::env::var(SKIP_SWITCH)
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(0)
    })
}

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

/// What a layer's token mixer does beyond its plain forward.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Mixing {
    Plain,
    /// A recurrence returns the projected rows as well.
    Capture,
    /// The INT8 KV lane attends, and opens the output gate itself.
    Int8,
}

impl Mixing {
    const fn int8(on: bool) -> Self {
        if on { Self::Int8 } else { Self::Plain }
    }
}

/// What a forward's launches depend on beside its arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Kind {
    rows: i32,
    q8: bool,
    mixing: Mixing,
    row_stable: Option<RowStableKernels>,
    free_rows: bool,
}

impl Kind {
    /// The kind of a forward of these streams, or `None` when it has to be built: replays serve a few rows of one
    /// sequence, on the lanes that make a layer a dozen launches.
    fn of(streams: &Array, q8: bool, mixing: Mixing) -> Option<Self> {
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
            mixing,
            row_stable: RowStable::kernels(),
            free_rows: FreeRows::active(),
        })
    }
}

/// Whether a cheaper way to the same result may serve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Not compared yet: do both.
    Open,
    Proven,
    Refused,
}

/// Whether a layer's row-stable selections may be made for all rows at once, by their count and the size of the
/// context.
#[derive(Default)]
pub(crate) struct JoinedRows(RefCell<HashMap<(i32, u32), Verdict>>);

impl JoinedRows {
    /// Whether `rows` rows may select together over `blocks` pooled blocks.
    pub(crate) fn verdict(&self, rows: i32, blocks: i32) -> Verdict {
        let kind = (rows, size_class(blocks));
        self.0.borrow().get(&kind).copied().unwrap_or(Verdict::Open)
    }

    /// Files whether that gave each row what it gets on its own.
    pub(crate) fn judge(&self, rows: i32, blocks: i32, same: bool) {
        let verdict = if same {
            Verdict::Proven
        } else {
            Verdict::Refused
        };
        self.0
            .borrow_mut()
            .insert((rows, size_class(blocks)), verdict);
    }

    /// The kinds that stay row by row.
    fn refused(&self) -> Vec<String> {
        self.0
            .borrow()
            .iter()
            .filter(|(_, verdict)| **verdict == Verdict::Refused)
            .map(|((rows, size), _)| format!("{rows} rows at once over 2^{size} blocks differ"))
            .collect()
    }
}

/// The power of two `blocks` rounds up to: MLX chooses how to multiply and to sort by size.
fn size_class(blocks: i32) -> u32 {
    blocks.unsigned_abs().next_power_of_two().trailing_zeros()
}

/// One layer's recordings.
pub(crate) struct LayerReplay {
    layer: usize,
    /// A recurrent layer, whole.
    whole: Site<Kind>,
    /// An attention layer up to its cache: the read, and what its rows give on their own.
    enter: Site<Kind>,
    /// An attention layer from what its rows attended to.
    leave: Site<Kind>,
    /// Blocks of indexer keys pooled, by their count.
    pool: Site<i32>,
    pub(crate) joined: JoinedRows,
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
            layer,
            whole: site("whole"),
            enter: site("enter"),
            leave: site("leave"),
            pool: Site::new(recorder, format!("layer {layer} pool")),
            joined: JoinedRows::default(),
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
        if skipped() & 1 != 0 {
            return Ok(None);
        }
        let mixing = if cache.capture {
            Mixing::Capture
        } else {
            Mixing::Plain
        };
        let (Some(kind), Some(conv), Some(state)) = (
            Kind::of(hidden, q8, mixing),
            cache.conv.clone(),
            cache.state.clone(),
        ) else {
            return Ok(None);
        };
        let inputs = [hidden.clone(), conv, state];
        let made = self.whole.call(kind, &inputs, weights, |inputs| {
            let [hidden, conv, state] = arrays(inputs)?;
            let cache = GdnCache::holding(conv, state, kind.mixing == Mixing::Capture);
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

    /// An attention layer's read of `hidden` and what its rows, rotated by `tables`, give on their own; `None` when
    /// it has to be built with `build`. `int8` when the INT8 KV lane serves the forward.
    ///
    /// # Errors
    ///
    /// As [`LayerReplay::whole`].
    pub(crate) fn enter(
        &self,
        hidden: &Array,
        (cos, sin): &(Array, Array),
        q8: bool,
        int8: bool,
        weights: impl FnOnce() -> Result<Vec<Array>>,
        build: impl Fn(Array, &(Array, Array)) -> Result<(Read, Entered)>,
    ) -> Result<Option<(Read, Entered)>> {
        if skipped() & 2 != 0 {
            return Ok(None);
        }
        let Some(kind) = Kind::of(hidden, q8, Mixing::int8(int8)) else {
            return Ok(None);
        };
        let inputs = [hidden, cos, sin].map(Clone::clone);
        let made = self.enter.call(kind, &inputs, weights, |inputs| {
            let [hidden, cos, sin] = arrays(inputs)?;
            let (read, entered) = build(hidden, &(cos, sin))?;
            // A read that did not run in a kernel carries the sigmoid alone;
            // its write doubles it. Record the doubled weights the replay's
            // read takes, which the write's own doubling gives bit for bit.
            let inject = if read.is_doubled() {
                read.inject
            } else {
                read.inject.add(&read.inject)?
            };
            Ok([read.mixed, inject]
                .into_iter()
                .chain(entered.into_arrays())
                .collect())
        })?;
        made.map(|made| {
            let mut made = made.into_iter();
            let (Some(mixed), Some(inject)) = (made.next(), made.next()) else {
                return Err(wrong_outputs());
            };
            let entered = Entered::holding(made).ok_or_else(wrong_outputs)?;
            Ok((Read::doubled(mixed, hidden.clone(), inject), entered))
        })
        .transpose()
    }

    /// An attention layer's output from its `read` and what its rows `attended` to, or `None` when it has to be
    /// built with `build`.
    ///
    /// # Errors
    ///
    /// As [`LayerReplay::whole`].
    pub(crate) fn leave(
        &self,
        read: &Read,
        attended: &Attended,
        q8: bool,
        weights: impl FnOnce() -> Result<Vec<Array>>,
        build: impl Fn(&Read, &Attended) -> Result<Array>,
    ) -> Result<Option<Array>> {
        if skipped() & 2 != 0 {
            return Ok(None);
        }
        let mixing = Mixing::int8(attended.gate.is_none());
        let Some(kind) = Kind::of(&read.streams, q8, mixing).filter(|_| read.is_doubled()) else {
            return Ok(None);
        };
        let inputs: Vec<Array> = [&read.mixed, &read.streams, &read.inject, &attended.out]
            .into_iter()
            .chain(&attended.gate)
            .cloned()
            .collect();
        let made = self.leave.call(kind, &inputs, weights, |inputs| {
            let (first, gate) = inputs.split_at_checked(4).ok_or_else(wrong_outputs)?;
            let [mixed, streams, inject, out] = arrays(first)?;
            let gate = gate.first().cloned();
            let read = Read::doubled(mixed, streams, inject);
            Ok(vec![build(&read, &Attended { out, gate })?])
        })?;
        made.map(|made| made.into_iter().next().ok_or_else(wrong_outputs))
            .transpose()
    }

    /// `count` blocks pooled from their raw keys and rotations, or `None` when they have to be built with `build`.
    ///
    /// # Errors
    ///
    /// As [`LayerReplay::whole`].
    pub(crate) fn pool(
        &self,
        count: i32,
        inputs: &[Array; 3],
        weights: impl FnOnce() -> Result<Vec<Array>>,
        build: impl Fn(&[Array; 3]) -> Result<[Array; 2]>,
    ) -> Result<Option<[Array; 2]>> {
        if skipped() & 4 != 0 {
            return Ok(None);
        }
        if count > MAX_ROWS {
            return Ok(None);
        }
        let made = self.pool.call(count, inputs, weights, |inputs| {
            build(&arrays(inputs)?).map(Vec::from)
        })?;
        made.map(|made| made.try_into().map_err(|_| wrong_outputs()))
            .transpose()
    }

    pub(crate) fn report(&self, report: &mut Report) {
        for site in [&self.whole, &self.enter, &self.leave] {
            site.report(report);
        }
        self.pool.report(report);
        let selection = format!("layer {} selection", self.layer);
        let refused = self.joined.refused().into_iter();
        report
            .refused
            .extend(refused.map(|why| format!("{selection}: {why}")));
    }
}

fn arrays<const N: usize>(inputs: &[Array]) -> Result<[Array; N]> {
    inputs
        .to_vec()
        .try_into()
        .map_err(|_| Error::Config(format!("{} arrays for a replay of {N}", inputs.len())))
}

#[cfg(test)]
mod tests {
    use super::{JoinedRows, Verdict};

    /// A comparison settles its row count and size class, and no other.
    #[test]
    fn a_difference_keeps_its_kind_row_by_row() {
        let joined = JoinedRows::default();
        assert_eq!(joined.verdict(4, 600), Verdict::Open);
        joined.judge(4, 600, true);
        joined.judge(3, 600, false);
        for blocks in [513, 600, 1024] {
            assert_eq!(joined.verdict(4, blocks), Verdict::Proven);
            assert_eq!(joined.verdict(3, blocks), Verdict::Refused);
        }
        for (rows, blocks) in [(4, 512), (4, 1025), (2, 600)] {
            assert_eq!(joined.verdict(rows, blocks), Verdict::Open);
        }
        assert_eq!(joined.refused(), ["3 rows at once over 2^10 blocks differ"]);
    }
}
