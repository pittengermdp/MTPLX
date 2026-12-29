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
    Recorded {
        program: Program,
        sealed: Sealed,
        clobbers: bool,
    },
    /// And on others, for which MLX made the same launches.
    Proven { sealed: Sealed, clobbers: bool },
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
    /// The whole-verify lane runs on the production executor by default; other
    /// sites keep the MLX-primitive replay unless `MTPLX_RS_NATIVE_REPLAY=1`.
    prefer_native: bool,
    pins: RefCell<Option<Pins>>,
    kinds: RefCell<HashMap<K, State>>,
}

impl<K: Copy + Debug + Eq + Hash> Site<K> {
    #[must_use]
    pub fn new(recorder: Recorder, name: impl Into<String>) -> Self {
        Self {
            recorder,
            name: name.into(),
            prefer_native: false,
            pins: RefCell::default(),
            kinds: RefCell::default(),
        }
    }

    /// A site that prefers the native executor's own queue (falling back to
    /// MLX-primitive replay if sealing there fails).
    #[must_use]
    pub fn new_native(recorder: Recorder, name: impl Into<String>) -> Self {
        Self {
            recorder,
            name: name.into(),
            prefer_native: true,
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
        let recorded = self.kinds.borrow_mut().remove(&kind);
        match recorded {
            Some(State::Refused(why)) => {
                self.kinds.borrow_mut().insert(kind, State::Refused(why));
                Ok(None)
            }
            Some(State::Proven { sealed, clobbers }) => {
                let result = if clobbers {
                    replay_or_refuse(&sealed, inputs)
                } else {
                    replay(&sealed, inputs).map(Some)
                };
                // Put the proven state back whatever the call did: a live
                // refusal leaves it proven for the next call.
                self.kinds
                    .borrow_mut()
                    .insert(kind, State::Proven { sealed, clobbers });
                result
            }
            Some(State::Recorded {
                program,
                sealed,
                clobbers,
            }) => match self.prove(kind, inputs, &program, &sealed, clobbers, build) {
                Ok((made, None)) => {
                    self.kinds
                        .borrow_mut()
                        .insert(kind, State::Proven { sealed, clobbers });
                    Ok(Some(made))
                }
                Ok((made, Some(why))) => {
                    self.kinds.borrow_mut().insert(kind, State::Refused(why));
                    Ok(Some(made))
                }
                Err(why) => {
                    self.kinds.borrow_mut().insert(kind, State::Refused(why));
                    Ok(None)
                }
            },
            None => match self.first(kind, inputs, weights, build) {
                Ok((made, Some((program, sealed, clobbers)), _)) => {
                    self.kinds.borrow_mut().insert(
                        kind,
                        State::Recorded {
                            program,
                            sealed,
                            clobbers,
                        },
                    );
                    Ok(Some(made))
                }
                Ok((made, None, refusal)) => {
                    self.kinds
                        .borrow_mut()
                        .insert(kind, State::Refused(refusal.unwrap_or_default()));
                    // The MLX build ran for this call and produced `made` even
                    // when the program was refused afterwards (seal or first
                    // check). Returning it keeps a stateful site from running
                    // its build a second time on already-updated state.
                    Ok(Some(made))
                }
                Err(why) => {
                    self.kinds.borrow_mut().insert(kind, State::Refused(why));
                    Ok(None)
                }
            },
        }
    }

    /// `build`'s outputs, their program and the program made runnable, or why there is none.
    ///
    /// `Err` means no outputs were produced (the warm build, pins or recording
    /// failed before a call's outputs): the caller has to run its MLX path.
    /// Once `build` has produced outputs, a refusal is reported in the third
    /// tuple element so the caller receives those MLX outputs instead of
    /// running the build again.
    fn first<E: Display + From<ReplayError>>(
        &self,
        kind: K,
        inputs: &[Array],
        weights: impl FnOnce() -> Result<Vec<Array>, E>,
        build: impl Fn(&[Array]) -> Result<Vec<Array>, E>,
    ) -> Result<(Vec<Array>, Option<(Program, Sealed, bool)>, Option<String>), String> {
        // The warm and pristine copies read the buffers; pending MLX work must
        // have produced them first.
        eval(inputs).map_err(text)?;
        // What `build` computes only once, such as a table or a kernel's check, comes before the recording. It runs
        // on copies so a donated-state program cannot update the caller's state during its warm build.
        let warm: Vec<Array> = inputs.iter().map(Array::deep_clone).collect();
        eval(&build(&warm).map_err(text)?).map_err(text)?;
        drop(warm);
        if self.pins.borrow().is_none() {
            let weights = weights().map_err(text)?;
            eval(&weights).map_err(text)?;
            *self.pins.borrow_mut() = Some(Pins::of(&weights).map_err(text)?);
        }
        // Keep the caller's pre-call state for a donated-bank program's first check; a non-donated program checks on
        // the live arrays as before.
        let pristine: Vec<Array> = inputs.iter().map(Array::deep_clone).collect();
        let (made, program) = self.record(kind, inputs, build)?;
        let clobbers = program.clobbers_inputs();
        let sealed = match self.with_pins(|pins| program.seal_with(pins, self.prefer_native)) {
            Ok(Ok(sealed)) => sealed,
            Ok(Err(error)) => {
                let why = text(error);
                return if clobbers {
                    Ok((made, None, Some(why)))
                } else {
                    Err(why)
                };
            }
            Err(why) => {
                return if clobbers {
                    Ok((made, None, Some(why)))
                } else {
                    Err(why)
                };
            }
        };
        let check_inputs = if clobbers { &pristine } else { inputs };
        match check(&sealed, check_inputs, &made) {
            Ok(()) => Ok((made, Some((program, sealed, clobbers)), None)),
            Err(why) => {
                if clobbers {
                    Ok((made, None, Some(why)))
                } else {
                    Err(why)
                }
            }
        }
    }

    /// `build`'s outputs on a second call, when it makes the launches of `first` and `sealed` gives its bits.
    fn prove<E: Display + From<ReplayError>>(
        &self,
        kind: K,
        inputs: &[Array],
        first: &Program,
        sealed: &Sealed,
        clobbers: bool,
        build: impl Fn(&[Array]) -> Result<Vec<Array>, E>,
    ) -> Result<(Vec<Array>, Option<String>), String> {
        if clobbers {
            // The pristine copy is taken before the recording updates the
            // live banks; their pending MLX work has to be evaluated first.
            eval(inputs).map_err(text)?;
        }
        let pristine: Option<Vec<Array>> = clobbers
            .then(|| inputs.iter().map(Array::deep_clone).collect());
        let (made, second) = self.record(kind, inputs, build)?;
        if let Some(moved) = differences(first, &second).first() {
            let why = format!("the second call launches something else: {moved}");
            return if clobbers {
                Ok((made, Some(why)))
            } else {
                Err(why)
            };
        }
        let check_inputs = pristine.as_deref().unwrap_or(inputs);
        match check(sealed, check_inputs, &made) {
            Ok(()) => Ok((made, None)),
            Err(why) => {
                if clobbers {
                    Ok((made, Some(why)))
                } else {
                    Err(why)
                }
            }
        }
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
                State::Proven { sealed, .. } => {
                    report.proven += 1;
                    report.runs += sealed.runs();
                }
                State::Recorded { sealed, .. } => {
                    report.recorded += 1;
                    report.runs += sealed.runs();
                }
                State::Refused(why) => report
                    .refused
                    .push(format!("{} {kind:?}: {why}", self.name)),
            }
        }
    }

    /// The executor's counters and timings for the most recent completed run
    /// among this site's programs, if it runs on the native executor.
    #[must_use]
    pub fn last_stats(&self) -> Option<crate::sealed::RunStats> {
        self.kinds
            .borrow()
            .values()
            .filter_map(|state| match state {
                State::Proven { sealed, .. } | State::Recorded { sealed, .. } => {
                    let stats = sealed.last_stats();
                    (stats.launches > 0 || stats.wall_ns > 0).then_some(stats)
                }
                State::Refused(_) => None,
            })
            .max_by_key(|stats| stats.wall_ns)
    }
}

fn text(error: impl Display) -> String {
    error.to_string()
}

fn replay(program: &Sealed, inputs: &[Array]) -> Result<Vec<Array>, ReplayError> {
    let inputs: Vec<&Array> = inputs.iter().collect();
    program.apply(&inputs, Stream::thread_local_or_default())
}

/// A live replay of a donated-bank program: a legality refusal returns
/// `Ok(None)` so the caller runs MLX on the untouched inputs; an error after a
/// commit is an error.
fn replay_or_refuse(program: &Sealed, inputs: &[Array]) -> Result<Option<Vec<Array>>, ReplayError> {
    let inputs: Vec<&Array> = inputs.iter().collect();
    program.apply_or_refuse(&inputs, Stream::thread_local_or_default())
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
