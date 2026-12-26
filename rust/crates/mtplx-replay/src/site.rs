//! A place in a model that replays: records on first use, serves once proven, and otherwise stays on MLX.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::{Debug, Display};
use std::hash::Hash;

use mlx_rs::transforms::eval;
use mlx_rs::{Array, Dtype, Stream};

use crate::compare::differences;
use crate::program::Program;
use crate::record::{Pins, Recorder, ReplayError};
use crate::sealed::Sealed;

enum State {
    /// It gave MLX's bits on the arrays it was recorded with. The program is kept for the second recording.
    Recorded(Program, Sealed),
    /// And on others, for which MLX made the same launches.
    Proven(Sealed),
    /// Why this kind of call stays on MLX.
    Refused(String),
}

/// What sites have come to.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Kinds of call that replay.
    pub proven: usize,
    /// Recorded, and not yet checked on a second call.
    pub recorded: usize,
    /// Site, kind and reason of those that stay on MLX.
    pub refused: Vec<String>,
    /// Operations MLX has run in place of a graph, the checks' included.
    pub runs: u64,
}

/// One function's recordings, one for each kind `K` of call.
///
/// `K` names everything the function's launches depend on beside the values of its inputs: their shapes, and any
/// mode it reads. A recording serves only after two calls. It has to give MLX's bits on the arrays it was recorded
/// with and on the next call's, and that call is recorded as well: a launch that is not the same in both holds a
/// value that was baked in and should have moved, even when these arrays hide it. Anything else keeps that kind on
/// MLX: a recording the builder refuses, a difference, or an error on the way.
pub struct Site<K> {
    recorder: Recorder,
    name: String,
    pins: RefCell<Option<Pins>>,
    kinds: RefCell<HashMap<K, State>>,
}

impl<K: Copy + Debug + Eq + Hash> Site<K> {
    #[must_use]
    pub fn new(recorder: Recorder, name: impl Into<String>) -> Self {
        Self {
            recorder,
            name: name.into(),
            pins: RefCell::default(),
            kinds: RefCell::default(),
        }
    }

    /// `build`'s outputs for `inputs`, replayed where this kind is proven; `None` when the caller has to build them.
    ///
    /// `weights` lists the long-lived arrays `build` reads beside its inputs, and is asked once.
    ///
    /// # Errors
    ///
    /// Fails when MLX cannot take a proven replay. A call that cannot be recorded is not an error.
    pub fn call<E: Display + From<ReplayError>>(
        &self,
        kind: K,
        inputs: &[Array],
        weights: impl FnOnce() -> Result<Vec<Array>, E>,
        build: impl Fn(&[Array]) -> Result<Vec<Array>, E>,
    ) -> Result<Option<Vec<Array>>, ReplayError> {
        match self.kinds.borrow().get(&kind) {
            Some(State::Refused(_)) => return Ok(None),
            Some(State::Proven(program)) => return replay(program, inputs).map(Some),
            Some(State::Recorded(..)) | None => {}
        }
        let recorded = self.kinds.borrow_mut().remove(&kind);
        let step = match recorded {
            Some(State::Recorded(first, sealed)) => self
                .prove(kind, inputs, &first, &sealed, build)
                .map(|made| (made, State::Proven(sealed))),
            _ => self
                .first(kind, inputs, weights, build)
                .map(|(made, program, sealed)| (made, State::Recorded(program, sealed))),
        };
        let (made, state) = match step {
            Ok((made, state)) => (Some(made), state),
            Err(why) => (None, State::Refused(why)),
        };
        self.kinds.borrow_mut().insert(kind, state);
        Ok(made)
    }

    /// `build`'s outputs, their program and the program made runnable, or why there is none.
    fn first<E: Display + From<ReplayError>>(
        &self,
        kind: K,
        inputs: &[Array],
        weights: impl FnOnce() -> Result<Vec<Array>, E>,
        build: impl Fn(&[Array]) -> Result<Vec<Array>, E>,
    ) -> Result<(Vec<Array>, Program, Sealed), String> {
        // What `build` computes only once, such as a table or a kernel's check, comes before the recording.
        eval(&build(inputs).map_err(text)?).map_err(text)?;
        if self.pins.borrow().is_none() {
            let weights = weights().map_err(text)?;
            eval(&weights).map_err(text)?;
            *self.pins.borrow_mut() = Some(Pins::of(&weights).map_err(text)?);
        }
        let (made, program) = self.record(kind, inputs, build)?;
        let sealed = self.with_pins(|pins| program.seal(pins))?.map_err(text)?;
        check(&sealed, inputs, &made)?;
        Ok((made, program, sealed))
    }

    /// `build`'s outputs on a second call, when it makes the launches of `first` and `sealed` gives its bits.
    fn prove<E: Display + From<ReplayError>>(
        &self,
        kind: K,
        inputs: &[Array],
        first: &Program,
        sealed: &Sealed,
        build: impl Fn(&[Array]) -> Result<Vec<Array>, E>,
    ) -> Result<Vec<Array>, String> {
        let (made, second) = self.record(kind, inputs, build)?;
        if let Some(moved) = differences(first, &second).first() {
            return Err(format!("the second call launches something else: {moved}"));
        }
        check(sealed, inputs, &made)?;
        Ok(made)
    }

    fn record<E: Display + From<ReplayError>>(
        &self,
        kind: K,
        inputs: &[Array],
        build: impl Fn(&[Array]) -> Result<Vec<Array>, E>,
    ) -> Result<(Vec<Array>, Program), String> {
        let name = format!("{} {kind:?}", self.name);
        let recorded = self
            .with_pins(|pins| self.recorder.record(&name, inputs, pins, build))?
            .map_err(text)?;
        Ok((recorded.outputs, recorded.program.map_err(text)?))
    }

    fn with_pins<T>(&self, run: impl FnOnce(&Pins) -> T) -> Result<T, String> {
        match &*self.pins.borrow() {
            Some(pins) => Ok(run(pins)),
            None => Err("no weights yet".to_owned()),
        }
    }

    /// Adds this site to `report`.
    pub fn report(&self, report: &mut Report) {
        for (kind, state) in self.kinds.borrow().iter() {
            match state {
                State::Proven(program) => {
                    report.proven += 1;
                    report.runs += program.runs();
                }
                State::Recorded(_, program) => {
                    report.recorded += 1;
                    report.runs += program.runs();
                }
                State::Refused(why) => report
                    .refused
                    .push(format!("{} {kind:?}: {why}", self.name)),
            }
        }
    }
}

fn text(error: impl Display) -> String {
    error.to_string()
}

fn replay(program: &Sealed, inputs: &[Array]) -> Result<Vec<Array>, ReplayError> {
    let inputs: Vec<&Array> = inputs.iter().collect();
    program.apply(&inputs, Stream::thread_local_or_default())
}

/// Whether the replay gives the bits of `want`.
fn check(program: &Sealed, inputs: &[Array], want: &[Array]) -> Result<(), String> {
    let got = replay(program, inputs).map_err(text)?;
    eval(&got).map_err(text)?;
    for (output, (got, want)) in got.iter().zip(want).enumerate() {
        if !same_bits(got, want).map_err(text)? {
            return Err(format!(
                "the replay's bits are not MLX's in output {output}"
            ));
        }
    }
    Ok(())
}

fn same_bits(a: &Array, b: &Array) -> Result<bool, ReplayError> {
    if a.dtype() != b.dtype() || a.shape() != b.shape() {
        return Ok(false);
    }
    let word = match a.item_size() {
        1 => Dtype::Uint8,
        2 => Dtype::Uint16,
        4 => Dtype::Uint32,
        _ => Dtype::Uint64,
    };
    Ok(a.view_dtype(word)?.eq_values(&b.view_dtype(word)?)?)
}
