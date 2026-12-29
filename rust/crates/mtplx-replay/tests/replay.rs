//! Recordings of real MLX work, replayed and compared bit for bit with MLX.

use std::cell::Cell;
use std::ffi::OsString;
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{broadcast_to, matmul, softmax_axis, split_equal};
use mlx_rs::transforms::{async_eval, eval};
use mlx_rs::{Array, Dtype, StreamOrDevice, random};
use mtplx_replay::compare::differences;
use mtplx_replay::program::{Buffer, Declared, Role};
use mtplx_replay::{Pins, Recorded, Recorder, ReplayError, Report, Sealed, Site};

/// MLX's streams and the engine's kernel table are process-wide.
static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> (MutexGuard<'static, ()>, Recorder) {
    let guard = GPU.lock().unwrap_or_else(PoisonError::into_inner);
    let recorder = Recorder::install().expect("the hooks install");
    (guard, recorder)
}

/// Sets an environment variable for one test and restores it on drop.
struct EnvGuard {
    key: &'static str,
    old: Option<OsString>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let old = std::env::var_os(key);
        // SAFETY: callers hold the process-wide GPU mutex, so no other replay
        // test changes the environment while this guard lives.
        unsafe { std::env::set_var(key, value) };
        Self { key, old }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        // SAFETY: as `set`.
        unsafe {
            match &self.old {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

type Outcome<T = ()> = Result<T, ReplayError>;

fn normal(shape: &[i32], seed: u64) -> Outcome<Array> {
    let out = random::normal::<f32>(shape, None, None, &random::key(seed)?)?;
    eval([&out])?;
    Ok(out)
}

fn same_bits(a: &Array, b: &Array) -> Outcome<bool> {
    let bits = |x: &Array| x.view_dtype(Dtype::Uint32);
    Ok(a.shape() == b.shape() && bits(a)?.eq_values(&bits(b)?)?)
}

struct Net {
    weight: Array,
    scale: Array,
}

impl Net {
    fn new() -> Outcome<Self> {
        Ok(Self {
            weight: normal(&[256, 256], 1)?,
            scale: normal(&[256], 2)?,
        })
    }

    fn pins(&self) -> Outcome<Pins> {
        let mut pins = Pins::default();
        pins.add(&self.weight)?;
        pins.add(&self.scale)?;
        Ok(pins)
    }

    /// Two outputs, one of them a view of a wider result, and a scalar constant on the way.
    fn call(&self, inputs: &[Array]) -> Outcome<Vec<Array>> {
        let hidden = matmul(&inputs[0], &self.weight)?.multiply(&self.scale)?;
        let weights = softmax_axis(&hidden, -1, true)?;
        let mixed = weights.multiply(&inputs[1])?.add(Array::from_f32(0.25))?;
        let halves = split_equal(&mixed, 2, -1)?;
        Ok(vec![halves[1].clone(), hidden.sum_axis(-1, true)?])
    }

    fn inputs(seed: u64) -> Outcome<Vec<Array>> {
        Ok(vec![normal(&[4, 256], seed)?, normal(&[4, 256], seed + 1)?])
    }
}

fn apply(sealed: &Sealed, inputs: &[Array]) -> Outcome<Vec<Array>> {
    sealed.apply(
        &inputs.iter().collect::<Vec<_>>(),
        StreamOrDevice::default(),
    )
}

fn record(recorder: Recorder, net: &Net, inputs: &[Array]) -> Outcome<Recorded> {
    recorder.record("net", inputs, &net.pins()?, |inputs| net.call(inputs))
}

#[test]
fn a_replay_equals_mlx_on_the_recorded_and_on_new_inputs() -> Outcome {
    let (_gpu, recorder) = gpu();
    let net = Net::new()?;
    let made = record(recorder, &net, &Net::inputs(10)?)?;
    let program = made.program.expect("the net can be replayed");
    assert!(
        program.launches.len() >= 5,
        "{} launches",
        program.launches.len()
    );
    assert!(
        program
            .launches
            .iter()
            .all(|launch| !launch.name.is_empty())
    );
    let sealed = program.seal(&net.pins()?)?;
    for (seed, expected) in [(10, Some(made.outputs)), (20, None), (30, None)] {
        let inputs = Net::inputs(seed)?;
        let expected = expected.map_or_else(|| net.call(&inputs), Ok)?;
        let replayed = apply(&sealed, &inputs)?;
        assert_eq!(replayed.len(), expected.len());
        for (a, b) in replayed.iter().zip(&expected) {
            assert!(same_bits(a, b)?, "seed {seed}");
        }
    }
    assert_eq!(sealed.runs(), 3);
    Ok(())
}

/// The native executor can submit a replay and collect it later; its counters
/// report the launches and command buffers of the run.
#[test]
fn a_native_replay_can_submit_and_collect() -> Outcome {
    let (_gpu, recorder) = gpu();
    let _native = EnvGuard::set("MTPLX_RS_NATIVE_REPLAY", "1");
    // Exercise the overlap path: encode the launches while MLX's queue may
    // still be draining them, then commit after the drain.
    let _early = EnvGuard::set("MTPLX_RS_REPLAY_ENCODE_EARLY", "1");
    let net = Net::new()?;
    let made = record(recorder, &net, &Net::inputs(10)?)?;
    let program = made.program.expect("the net can be replayed");
    let sealed = program.seal(&net.pins()?)?;
    assert!(sealed.is_native(), "MTPLX_RS_NATIVE_REPLAY chose the executor");

    let inputs = Net::inputs(20)?;
    let expected = net.call(&inputs)?;
    let refs: Vec<&Array> = inputs.iter().collect();
    sealed
        .submit(&refs, StreamOrDevice::default())
        .expect("the replay submits");
    let mut got = None;
    for _ in 0..200 {
        if let Some(made) = sealed.collect(Duration::from_millis(50))? {
            got = Some(made);
            break;
        }
    }
    let got = got.expect("the replay completes within ten seconds");
    assert_eq!(got.len(), expected.len());
    for (a, b) in got.iter().zip(&expected) {
        assert!(same_bits(a, b)?);
    }
    let stats = sealed.last_stats();
    assert!(stats.launches >= 5, "{stats:?}");
    assert!(stats.command_buffers >= 1, "{stats:?}");
    assert!(!sealed.in_flight());
    assert_eq!(sealed.runs(), 1);
    Ok(())
}

/// A donated-bank program updates its declared input in place and returns it
/// as an aliased output; a value the recording read before the write travels
/// as a constant, so the replay is independent of the bank's old contents.
#[test]
fn a_native_replay_can_write_a_donated_input() -> Outcome {
    let (_gpu, recorder) = gpu();
    let initial = normal(&[4, 8], 10)?;
    initial.eval()?;
    let doubled = initial.multiply(Array::from_f32(2.0))?;
    doubled.eval()?;
    let made = recorder.record(
        "donating",
        &[initial.clone()],
        &Pins::default(),
        |inputs| Ok::<_, ReplayError>(vec![inputs[0].multiply(Array::from_f32(2.0))?]),
    )?;
    let mut program = made.program.expect("the donated recording builds");
    let input = program.inputs[0]
        .buffer
        .expect("the input is bound by a launch");
    let output = program.outputs[0]
        .buffer
        .expect("the output is produced by a launch");
    let mut const_bytes = Vec::new();
    for word in initial.to_vec_exact::<f32>().expect("the bank is f32") {
        const_bytes.extend_from_slice(&word.to_ne_bytes());
    }
    let constant = program.buffers.len();
    program.buffers.push(Buffer {
        role: Role::Const(const_bytes),
        nbytes: u64::try_from(initial.nbytes()).unwrap_or(u64::MAX),
    });
    let mut bound = false;
    for launch in &mut program.launches {
        let writes_output = launch
            .bindings
            .iter()
            .any(|binding| binding.writes && binding.buffer == output);
        let reads_input = launch
            .bindings
            .iter()
            .any(|binding| !binding.writes && binding.buffer == input);
        if !(writes_output && reads_input) {
            continue;
        }
        for binding in &mut launch.bindings {
            if binding.writes && binding.buffer == output {
                binding.buffer = input;
            } else if !binding.writes && binding.buffer == input {
                binding.buffer = constant;
            }
        }
        bound = true;
        break;
    }
    assert!(bound, "the multiply launch reads the input and writes the output");
    let place = program.inputs[0].place.clone();
    program.outputs[0] = Declared {
        place,
        buffer: Some(input),
        input: Some(0),
    };
    assert!(program.clobbers_inputs());
    let sealed = program.seal(&Pins::default())?;
    assert!(sealed.is_native());
    assert!(sealed.clobbers_inputs());
    // `initial` is the sole handle to the bank: pass it, do not clone it.
    let got = sealed.apply(&[&initial], StreamOrDevice::default())?;
    assert_eq!(got.len(), 1);
    assert!(same_bits(&got[0], &doubled)?, "the aliased output is the doubled bank");
    assert!(same_bits(&initial, &doubled)?, "the input bank was updated in place");
    Ok(())
}

/// Replays between MLX's own operations, all in one unevaluated graph, several graphs in flight at once.
#[test]
fn replays_chain_inside_one_graph() -> Outcome {
    let (_gpu, recorder) = gpu();
    let net = Net::new()?;
    let program = record(recorder, &net, &Net::inputs(10)?)?
        .program
        .expect("the net can be replayed");
    let sealed = program.seal(&net.pins()?)?;
    let chain = |step: &dyn Fn(&[Array]) -> Outcome<Vec<Array>>| -> Outcome<Vec<Array>> {
        let mut inputs = Net::inputs(40)?;
        let mut kept = Vec::new();
        for _ in 0..6 {
            let out = step(&inputs)?;
            let mixed = matmul(&out[0], normal(&[128, 256], 5)?)?.add(&out[1])?;
            async_eval([&mixed])?;
            inputs = vec![mixed.clone(), out[1].add(&inputs[1])?];
            kept.push(mixed);
        }
        Ok(kept)
    };
    let expected = chain(&|inputs| net.call(inputs))?;
    let replayed = chain(&|inputs| apply(&sealed, inputs))?;
    for (a, b) in replayed.iter().zip(&expected) {
        assert!(same_bits(a, b)?);
    }
    Ok(())
}

#[test]
fn an_unpinned_weight_is_refused() -> Outcome {
    let (_gpu, recorder) = gpu();
    let net = Net::new()?;
    let made =
        recorder.record::<ReplayError>("net", &Net::inputs(10)?, &Pins::default(), |inputs| {
            net.call(inputs)
        })?;
    assert_eq!(
        made.program
            .expect_err("256 KiB of weights are not pinned")
            .code,
        "undeclared_external"
    );
    // MLX's own outputs come back all the same.
    assert_eq!(made.outputs[0].shape(), &[4, 128]);
    Ok(())
}

/// A position baked into a launch is what a comparison of two recordings has to show.
#[test]
fn a_baked_position_shows_up_as_a_difference() -> Outcome {
    let (_gpu, recorder) = gpu();
    let table = normal(&[256, 256], 3)?;
    let mut pins = Pins::default();
    pins.add(&table)?;
    let at = |position: i32| -> Outcome<_> {
        let inputs = [normal(&[4, 256], 10)?];
        let made = recorder.record::<ReplayError>("slice", &inputs, &pins, |inputs| {
            Ok(vec![
                inputs[0].multiply(table.index(position..position + 4))?,
            ])
        })?;
        Ok(made.program.expect("a slice can be replayed"))
    };
    assert!(differences(&at(3)?, &at(3)?).is_empty());
    assert!(!differences(&at(3)?, &at(4)?).is_empty());
    Ok(())
}

/// An input in another layout, computed or not, is read by its values and never as if it lay as recorded.
#[test]
fn an_input_in_another_layout_is_laid_out_first() -> Outcome {
    let (_gpu, recorder) = gpu();
    let (square, table) = (normal(&[64, 64], 4)?, normal(&[65, 64], 6)?);
    let call =
        |inputs: &[Array]| -> Outcome<Vec<Array>> { Ok(vec![inputs[0].add(&inputs[0].exp()?)?]) };
    let sealed = recorder
        .record(
            "layout",
            std::slice::from_ref(&square),
            &Pins::default(),
            call,
        )?
        .program
        .expect("a sum can be replayed")
        .seal(&Pins::default())?;
    let (lazy, computed) = (square.t(), square.t());
    eval([&computed])?;
    for input in [
        square.clone(),
        lazy,
        computed,
        table.index(1..65),
        broadcast_to(square.index((.., 0..1)), &[64, 64])?,
    ] {
        let expected = call(std::slice::from_ref(&input))?;
        assert!(same_bits(&apply(&sealed, &[input])?[0], &expected[0])?);
    }
    assert!(
        apply(&sealed, &[normal(&[64, 32], 4)?]).is_err(),
        "another shape is refused at once"
    );
    Ok(())
}

/// A view into a larger buffer, such as rows of a table or of a cache, is bound where it lies. An output that shares
/// its input's memory shows the address.
#[test]
fn a_view_that_lies_in_rows_is_not_copied() -> Outcome {
    let (_gpu, recorder) = gpu();
    let table = normal(&[4096, 64], 7)?;
    let call = |inputs: &[Array]| -> Outcome<Vec<Array>> {
        Ok(vec![inputs[0].reshape(&[2, 128])?, inputs[0].exp()?])
    };
    let sealed = recorder
        .record("view", &[table.index(0..4)], &Pins::default(), call)?
        .program
        .expect("a view can be replayed")
        .seal(&Pins::default())?;
    for first in [0, 5, 4092] {
        let rows = table.index(first..first + 4);
        let out = apply(&sealed, std::slice::from_ref(&rows))?;
        let expected = call(std::slice::from_ref(&rows))?;
        for (a, b) in out.iter().zip(&expected) {
            assert!(same_bits(a, b)?, "row {first}");
        }
        let at = usize::try_from(first).expect("a row") * 64;
        assert_eq!(
            out[0].as_slice::<f32>().as_ptr(),
            table.as_slice::<f32>()[at..].as_ptr(),
            "row {first} stays in the table"
        );
    }
    Ok(())
}

/// A replay's launches go past the hooks, so a recording that ran one would be a program with a hole in it.
#[test]
fn a_recording_cannot_contain_a_replay() -> Outcome {
    let (_gpu, recorder) = gpu();
    let net = Net::new()?;
    let sealed = record(recorder, &net, &Net::inputs(10)?)?
        .program
        .expect("a program")
        .seal(&net.pins()?)?;
    let nested = recorder.record("nested", &Net::inputs(10)?, &net.pins()?, |inputs| {
        apply(&sealed, inputs)
    });
    assert!(nested.is_err());
    assert!(
        record(recorder, &net, &Net::inputs(10)?)?.program.is_ok(),
        "and the next recording is clean"
    );
    Ok(())
}

/// The recorded call's error comes back, and the recording it left open does not block the next one.
#[test]
fn a_failed_call_closes_its_recording() -> Outcome {
    let (_gpu, recorder) = gpu();
    let net = Net::new()?;
    let failed = recorder.record("fails", &Net::inputs(10)?, &net.pins()?, |_| {
        Err::<Vec<Array>, _>(ReplayError::Engine("the call".to_owned()))
    });
    assert!(matches!(failed, Err(ReplayError::Engine(text)) if text == "the call"));
    assert!(record(recorder, &net, &Net::inputs(10)?)?.program.is_ok());
    Ok(())
}

fn report(site: &Site<i32>) -> Report {
    let mut report = Report::default();
    site.report(&mut report);
    report
}

/// The first two calls of a kind are recorded and checked against MLX, and only then does MLX's graph go unbuilt.
#[test]
fn a_site_serves_after_two_calls_with_mlx_bits() -> Outcome {
    let (_gpu, recorder) = gpu();
    let net = Net::new()?;
    let site = Site::new(recorder, "net");
    let built = Cell::new(0);
    let mut builds = Vec::new();
    for seed in [10, 20, 30, 40] {
        let inputs = Net::inputs(seed)?;
        let weights = || Ok::<_, ReplayError>(vec![net.weight.clone(), net.scale.clone()]);
        let made = site.call(4, &inputs, weights, |inputs| {
            built.set(built.get() + 1);
            net.call(inputs)
        })?;
        for (a, b) in made
            .expect("the net is served")
            .iter()
            .zip(net.call(&inputs)?)
        {
            assert!(same_bits(a, &b)?, "seed {seed}");
        }
        builds.push(built.replace(0));
    }
    assert_eq!(builds, [2, 1, 0, 0]);
    let report = report(&site);
    assert_eq!(
        (report.proven, report.recorded, report.refused.len()),
        (1, 0, 0)
    );
    Ok(())
}

/// A value that moves between calls and is not an input is the mistake that would serve wrong numbers. Zeros hide it
/// from the bits, not from the launches.
#[test]
fn a_site_refuses_a_value_that_was_baked_in() -> Outcome {
    let (_gpu, recorder) = gpu();
    refuses_a_moving_value(recorder, |_| Ok(Array::zeros::<f32>(&[4, 8])?))?;
    refuses_a_moving_value(recorder, |seed| normal(&[4, 8], seed))
}

fn refuses_a_moving_value(recorder: Recorder, input: impl Fn(u64) -> Outcome<Array>) -> Outcome {
    let site = Site::new(recorder, "moving");
    let position = Cell::new(1.0_f32);
    let served = |seed: u64| -> Outcome<bool> {
        let none = || Ok::<_, ReplayError>(Vec::new());
        let made = site.call(0, &[input(seed)?], none, |inputs| {
            Ok(vec![inputs[0].multiply(Array::from_f32(position.get()))?])
        })?;
        position.set(position.get() + 1.0);
        Ok(made.is_some())
    };
    assert!(served(1)?, "the recording's own call has MLX's outputs");
    assert!(!served(2)?, "the second call shows the value moved");
    assert!(!served(3)?, "and the kind stays on MLX");
    let refused = report(&site).refused;
    assert!(
        refused[0].starts_with("moving 0: the second call launches something else: launch 0"),
        "{refused:?}"
    );
    Ok(())
}

/// What cannot be recorded goes back to the caller, whose own build then reports a true error.
#[test]
fn a_site_leaves_what_it_cannot_record_to_the_caller() -> Outcome {
    let (_gpu, recorder) = gpu();
    let net = Net::new()?;
    let site = Site::new(recorder, "net");
    let none = || Ok::<_, ReplayError>(Vec::new());
    assert!(
        site.call(0, &Net::inputs(10)?, none, |inputs| net.call(inputs))?
            .is_none()
    );
    let failing = |_: &[Array]| Err(ReplayError::Engine("the call".to_owned()));
    assert!(site.call(1, &Net::inputs(10)?, none, failing)?.is_none());
    let mut refused = report(&site).refused;
    refused.sort();
    assert!(refused[0].contains("undeclared_external"), "{refused:?}");
    assert!(refused[1].contains("the call"), "{refused:?}");
    Ok(())
}
