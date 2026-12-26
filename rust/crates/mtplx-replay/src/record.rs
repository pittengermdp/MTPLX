//! Recording: the hooks, and one function's launches as a [`Program`].

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ptr;

use mlx_rs::Array;
use mlx_rs::transforms::eval;
use thiserror::Error;

use crate::builder::{self, Refusal, Request};
use crate::ffi;
use crate::program::Program;
use crate::recording::{ArrayPlace, Binding, Dispatch, Fault, Launch, Recording, SeenBuffer};

/// The engine or MLX failed. A recording that is merely unusable is a [`Refusal`].
#[derive(Debug, Error)]
pub enum ReplayError {
    #[error("replay engine: {0}")]
    Engine(String),
    #[error(transparent)]
    Mlx(#[from] mlx_rs::error::Exception),
}

/// Takes ownership of a message from the bridge; null is success.
pub(crate) fn check(message: *mut c_char) -> Result<(), ReplayError> {
    if message.is_null() {
        return Ok(());
    }
    // SAFETY: the bridge returns a NUL-terminated string it allocated for this call.
    let text = unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: freed once, by the allocator that made it.
    unsafe { ffi::replay_message_free(message) };
    Err(ReplayError::Engine(text))
}

pub(crate) fn context(array: &Array) -> *const c_void {
    array.as_ptr().ctx.cast_const()
}

/// Keeps Metal buffers alive, so that an address seen while recording names one buffer.
struct Held(*mut c_void);

impl Held {
    fn new() -> Self {
        // SAFETY: allocates an empty list.
        Self(unsafe { ffi::replay_held_new() })
    }

    /// Where an evaluated array lives.
    fn place(&self, array: &Array) -> Result<ArrayPlace, ReplayError> {
        let mut raw = ffi::ReplayArray::default();
        // SAFETY: a live array, this list, and a struct the bridge fills.
        check(unsafe { ffi::replay_describe(context(array), self.0, &raw mut raw) })?;
        let ndim = array.shape().len();
        Ok(ArrayPlace {
            pointer: (raw.pointer != 0).then_some(raw.pointer),
            offset: raw.offset,
            shape: raw.shape[..ndim].to_vec(),
            strides: raw.strides[..ndim].to_vec(),
            data_size: raw.data_size,
            dtype: raw.dtype,
            itemsize: raw.itemsize,
            flags: raw.flags,
        })
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: made by `replay_held_new` and freed once.
        unsafe { ffi::replay_held_free(self.0) };
    }
}

/// The long-lived arrays programs bind where MLX holds them: a model's weights and tables.
///
/// A weight that is missing here is not a silent error: a recording that reads it is refused.
#[derive(Debug, Default)]
pub struct Pins {
    arrays: Vec<Array>,
    at: HashMap<u64, usize>,
}

impl Pins {
    /// Pins for `arrays`.
    ///
    /// # Errors
    ///
    /// Fails for an array that has not been evaluated.
    pub fn of<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> Result<Self, ReplayError> {
        let mut pins = Self::default();
        for array in arrays {
            pins.add(array)?;
        }
        Ok(pins)
    }

    /// Adds an evaluated array. Arrays that share one buffer share one pin.
    ///
    /// # Errors
    ///
    /// Fails for an array that has not been evaluated.
    pub fn add(&mut self, array: &Array) -> Result<(), ReplayError> {
        let place = Held::new().place(array)?;
        if let Some(pointer) = place.pointer {
            let slot = self.arrays.len();
            if *self.at.entry(pointer).or_insert(slot) == slot {
                self.arrays.push(array.clone());
            }
        }
        Ok(())
    }

    pub(crate) fn get(&self, slot: usize) -> &Array {
        &self.arrays[slot]
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.arrays.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.arrays.is_empty()
    }
}

/// What a recorded call returned, and the program made from its launches.
pub struct Recorded {
    /// The call's own outputs, evaluated by MLX.
    pub outputs: Vec<Array>,
    /// The program, or why the call cannot be replayed.
    pub program: Result<Program, Refusal>,
}

/// The installed hooks. A recording covers the launches of the thread that makes it.
#[derive(Debug, Clone, Copy)]
pub struct Recorder(());

/// An open recording, closed however the recorded call ends.
struct Open;

impl Open {
    fn begin(name: &CStr) -> Result<Self, ReplayError> {
        // SAFETY: a NUL-terminated name, copied by the engine.
        check(unsafe { ffi::replay_record_begin(name.as_ptr()) })?;
        Ok(Self)
    }

    fn end(self) -> Result<Trace, ReplayError> {
        std::mem::forget(self);
        Trace::take()
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        // The recorded call failed: its trace is of no use, and the next recording needs this one closed.
        drop(Trace::take());
    }
}

struct Trace(*mut c_void);

impl Trace {
    fn take() -> Result<Self, ReplayError> {
        let mut raw = ptr::null_mut();
        // SAFETY: the bridge writes the handle only on success.
        check(unsafe { ffi::replay_record_end(&raw mut raw) })?;
        Ok(Self(raw))
    }
}

impl Drop for Trace {
    fn drop(&mut self) {
        // SAFETY: made by `replay_record_end` and freed once.
        unsafe { ffi::replay_trace_free(self.0) };
    }
}

impl Recorder {
    /// Hooks MLX's Metal encoder for the life of the process. Call it before MLX compiles its first kernel.
    ///
    /// # Errors
    ///
    /// Fails when this macOS or GPU driver does not have the methods the engine hooks.
    pub fn install() -> Result<Self, ReplayError> {
        // SAFETY: no arguments; the engine installs its hooks once.
        check(unsafe { ffi::replay_install() })?;
        Ok(Self(()))
    }

    /// Runs `call` on `inputs`, evaluates what it returns, and makes a program of the launches in between.
    ///
    /// `call` must read everything that changes between calls from its arguments: any other small array it reads is
    /// taken for a constant. It gets the inputs laid out in rows, as [`crate::Sealed::apply`] gives them, and they
    /// stay owned here, so MLX cannot reuse their memory. What `call` computes only once, such as a table or a
    /// check of a kernel, belongs before the recording.
    ///
    /// # Errors
    ///
    /// Fails as `call` does, or when MLX cannot evaluate. A call that cannot be replayed is not an error: its
    /// outputs come back with the [`Refusal`].
    pub fn record<E: From<ReplayError>>(
        self,
        name: &str,
        inputs: &[Array],
        pins: &Pins,
        call: impl FnOnce(&[Array]) -> Result<Vec<Array>, E>,
    ) -> Result<Recorded, E> {
        let label =
            CString::new(name).map_err(|_| ReplayError::Engine("a name with a NUL".to_owned()))?;
        let inputs = inputs
            .iter()
            .map(Array::contiguous)
            .collect::<Result<Vec<_>, _>>()
            .map_err(ReplayError::from)?;
        eval(&inputs).map_err(ReplayError::from)?;
        let held = Held::new();
        let places = |arrays: &[Array]| -> Result<Vec<ArrayPlace>, ReplayError> {
            arrays.iter().map(|array| held.place(array)).collect()
        };
        let input_places = places(&inputs)?;
        let open = Open::begin(&label)?;
        let outputs = call(&inputs)?;
        eval(&outputs).map_err(ReplayError::from)?;
        let trace = open.end()?;
        let request = Request {
            name,
            inputs: input_places,
            outputs: places(&outputs)?,
            pin_slot: &|pointer| pins.at.get(&pointer).copied(),
        };
        let program = builder::build(&read(&trace)?, &request);
        Ok(Recorded { outputs, program })
    }
}

/// The slice at `data`, which may be null when empty.
///
/// # Safety
///
/// `data` points at `len` initialised values that outlive the result, or `len` is 0.
unsafe fn slice<'a, T>(data: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        // SAFETY: the caller's.
        unsafe { std::slice::from_raw_parts(data, len) }
    }
}

/// # Safety
///
/// `text` is NUL-terminated.
unsafe fn string(text: *const c_char) -> String {
    // SAFETY: the caller's.
    unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned()
}

fn engine_error(what: &str) -> ReplayError {
    ReplayError::Engine(what.to_owned())
}

/// Copies a trace out of the engine.
fn read(trace: &Trace) -> Result<Recording, ReplayError> {
    let mut view = std::mem::MaybeUninit::<ffi::ReplayTraceView>::uninit();
    // SAFETY: a live trace; the bridge fills every field.
    let view = unsafe {
        ffi::replay_trace_view(trace.0, view.as_mut_ptr());
        view.assume_init()
    };
    // SAFETY: the view's tables belong to `trace`, which outlives this function.
    let (steps, slots, groups, bytes, seen) = unsafe {
        (
            slice(view.steps, view.steps_len),
            slice(view.slots, view.slots_len),
            slice(view.tg, view.tg_len),
            slice(view.bytes, view.bytes_len),
            slice(view.buffers, view.buffers_len),
        )
    };
    let mut recording = Recording {
        // SAFETY: a NUL-terminated string of the trace.
        unsupported: unsafe { string(view.unsupported) },
        ..Recording::default()
    };
    for buffer in seen {
        let len =
            usize::try_from(buffer.snapshot_len).map_err(|_| engine_error("snapshot length"))?;
        recording.buffers.push(SeenBuffer {
            pointer: buffer.pointer,
            length: buffer.length,
            // SAFETY: a snapshot of `len` bytes owned by the trace, or null.
            snapshot: (!buffer.snapshot.is_null())
                .then(|| unsafe { slice(buffer.snapshot, len) }.to_vec()),
            changed: buffer.changed != 0,
        });
    }
    for (position, step) in steps.iter().enumerate() {
        let (launch, fault) = read_launch(
            step,
            &Tables {
                slots,
                groups,
                bytes,
            },
        )?;
        recording.launches.push(launch);
        recording
            .faults
            .extend(fault.map(|fault| (position, fault)));
    }
    Ok(recording)
}

struct Tables<'a> {
    slots: &'a [ffi::ReplaySlot],
    groups: &'a [ffi::ReplayThreadgroup],
    bytes: &'a [u8],
}

fn part<T>(all: &[T], pos: u32, len: u32) -> &[T] {
    &all[pos as usize..pos as usize + len as usize]
}

/// One launch. The recorder files every argument bound at the time, also those an earlier kernel left behind, so
/// only the ones this kernel declares are kept.
fn read_launch(
    step: &ffi::ReplayStep,
    tables: &Tables<'_>,
) -> Result<(Launch, Option<Fault>), ReplayError> {
    let mut raw = std::mem::MaybeUninit::<ffi::ReplayKernel>::uninit();
    // SAFETY: the bridge fills every field when it returns true.
    let kernel = unsafe {
        if !ffi::replay_kernel(step.kernel, raw.as_mut_ptr()) {
            return Err(engine_error("a launch of an unknown kernel"));
        }
        raw.assume_init()
    };
    let mut bound = [None; ffi::MAX_SLOTS];
    for slot in part(tables.slots, step.slots_pos, step.slots_len) {
        bound[usize::from(slot.index)] = Some(slot);
    }
    let mut launch = Launch {
        kernel: step.kernel,
        // SAFETY: a NUL-terminated string of the kernel table, which lives as long as the process.
        name: unsafe { string(kernel.name) },
        bindings: Vec::new(),
        inline: Vec::new(),
        threadgroup: Vec::new(),
        dispatch: match usize::try_from(step.indirect_buffer) {
            Ok(buffer) => Dispatch::Indirect {
                buffer,
                offset: step.indirect_offset,
            },
            Err(_) if step.threads != 0 => Dispatch::Threads(step.grid),
            Err(_) => Dispatch::Groups(step.grid),
        },
        group: step.group,
        barrier_before: step.barrier_before != 0,
    };
    let mut unbound = Vec::new();
    for (index, (slot, kind)) in (0u8..).zip(bound.into_iter().zip(kernel.kind)) {
        match slot {
            _ if kind != 1 => {}
            None => unbound.push(index),
            Some(slot) if slot.kind == 1 => launch.bindings.push(Binding {
                slot: index,
                buffer: slot.buffer as usize,
                offset: slot.offset,
                writes: kernel.access[usize::from(index)] != b'r',
            }),
            Some(slot) => launch.inline.push((
                index,
                part(tables.bytes, slot.bytes_pos, slot.bytes_len).to_vec(),
            )),
        }
    }
    for group in part(tables.groups, step.tg_pos, step.tg_len) {
        let index =
            u8::try_from(group.index).map_err(|_| engine_error("threadgroup argument index"))?;
        if kernel.kind.get(usize::from(index)) == Some(&2) {
            launch.threadgroup.push((index, group.length));
        }
    }
    // SAFETY: as the name.
    let problem = unsafe { string(kernel.problem) };
    let fault = if kernel.reflected == 0 {
        Some(Fault::UnknownKernel)
    } else if !problem.is_empty() {
        Some(Fault::Kernel(problem))
    } else {
        (!unbound.is_empty()).then_some(Fault::Unbound(unbound))
    };
    Ok((launch, fault))
}
