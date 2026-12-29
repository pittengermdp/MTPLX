//! A program ready to run: one operation in MLX's graph.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_void};
use std::ptr;
use std::time::Duration;

use mlx_rs::transforms::eval;
use mlx_rs::{Array, Stream};

use crate::ffi;
use crate::program::{Buffer, Declared, Program, Role};
use crate::record::{Pins, ReplayError, check, context};
use crate::recording::{Dispatch, Launch};

/// A sealed program. It holds the weights it binds, its constants, and the kernels it launches.
pub struct Sealed {
    raw: *mut c_void,
    inputs: usize,
    outputs: usize,
    backend: Backend,
    clobbers: bool,
}

/// The native executor's counters and timings for its last completed run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RunStats {
    pub launches: u64,
    pub command_buffers: u64,
    pub encode_ns: u64,
    pub gpu_ns: u64,
    pub wall_ns: u64,
    pub prepare_ns: u64,
    pub cpu_ns: u64,
    pub wait_ns: u64,
    pub binds: u64,
    pub binds_skipped: u64,
    pub passes: u64,
    pub barriers: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Backend {
    /// Replayed as one primitive in MLX's own graph.
    Mlx,
    /// Sealed into and run by the native engine's executor.
    Native,
}

/// Whether a seal should prefer the native executor.
fn native_requested() -> bool {
    matches!(
        std::env::var("MTPLX_RS_NATIVE_REPLAY").ok().as_deref(),
        Some(value)
            if !matches!(
                value.trim().to_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
    )
}

/// Whether `MTPLX_RS_NATIVE_REPLAY` was explicitly set to a false value.
fn native_disabled() -> bool {
    matches!(
        std::env::var("MTPLX_RS_NATIVE_REPLAY").ok().as_deref(),
        Some(value)
            if matches!(
                value.trim().to_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
    )
}

fn traced() -> bool {
    matches!(
        std::env::var("MTPLX_RS_NATIVE_REPLAY_TRACE").ok().as_deref(),
        Some(value)
            if !matches!(
                value.trim().to_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
    )
}

fn profiled() -> bool {
    matches!(
        std::env::var("MTPLX_RS_REPLAY_PROFILE").ok().as_deref(),
        Some(value)
            if !matches!(
                value.trim().to_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
    )
}

/// Prints the native executor's per-launch GPU times, grouped by kernel.
fn print_profile(program: *mut c_void) {
    // SAFETY: a live native program handle, read by the engine's last run.
    let count = unsafe { ffi::replay_native_last_profile_count(program) };
    let mut steps = vec![ffi::ReplayProfileStep::default(); count as usize];
    // SAFETY: the bridge writes at most `count` steps into the vector.
    unsafe {
        ffi::replay_native_last_profile(program, steps.as_mut_ptr(), steps.len());
    }
    let mut totals: BTreeMap<i32, (u64, u64)> = BTreeMap::new();
    let mut all_gpu = 0;
    for step in &steps {
        let entry = totals.entry(step.kernel).or_default();
        entry.0 += step.gpu_ns;
        entry.1 += 1;
        all_gpu += step.gpu_ns;
    }
    let mut rows: Vec<(i32, u64, u64, String)> = totals
        .into_iter()
        .map(|(kernel, (gpu, launches))| {
            let mut raw = std::mem::MaybeUninit::<ffi::ReplayKernel>::uninit();
            let name = if unsafe { ffi::replay_kernel(kernel, raw.as_mut_ptr()) } {
                // SAFETY: the kernel table's name lives as long as the process.
                unsafe { CStr::from_ptr(raw.assume_init().name) }
                    .to_string_lossy()
                    .into_owned()
            } else {
                format!("kernel {kernel}")
            };
            (kernel, gpu, launches, name)
        })
        .collect();
    rows.sort_by_key(|row| std::cmp::Reverse(row.1));
    eprintln!(
        "[native profile] {} launches, {:.3} ms GPU",
        steps.len(),
        all_gpu as f64 / 1e6
    );
    for (_, gpu, launches, name) in rows {
        eprintln!(
            "[native profile] {:.3} ms {:4} launches {name}",
            gpu as f64 / 1e6,
            launches
        );
    }
}

// SAFETY: a program does not change once sealed. What runs share is a counter and MLX arrays, both counted
// atomically.
unsafe impl Send for Sealed {}

impl Drop for Sealed {
    fn drop(&mut self) {
        // SAFETY: made by one of the two seal calls and freed once.  A native
        // program belongs to the engine; an MLX replay keeps its own reference.
        match self.backend {
            Backend::Mlx => unsafe { ffi::replay_program_free(self.raw) },
            Backend::Native => unsafe { ffi::replay_native_program_free(self.raw) },
        }
    }
}

fn too_large<T>(_: T) -> ReplayError {
    ReplayError::Engine("a program past 32-bit tables".to_owned())
}

fn index(position: Option<usize>) -> Result<i32, ReplayError> {
    position.map_or(Ok(-1), |position| {
        i32::try_from(position).map_err(too_large)
    })
}

fn array(declared: &Declared) -> Result<ffi::ReplayArray, ReplayError> {
    let place = &declared.place;
    let mut out = ffi::ReplayArray {
        pointer: 0,
        offset: place.offset,
        data_size: place.data_size,
        ndim: i32::try_from(place.shape.len()).map_err(too_large)?,
        dtype: place.dtype,
        itemsize: place.itemsize,
        flags: place.flags,
        buffer: index(declared.buffer)?,
        input: index(declared.input)?,
        ..ffi::ReplayArray::default()
    };
    out.shape[..place.shape.len()].copy_from_slice(&place.shape);
    out.strides[..place.strides.len()].copy_from_slice(&place.strides);
    Ok(out)
}

fn buffer(buffer: &Buffer, pins: &Pins) -> ffi::ReplayBuffer {
    let (role, data, pinned) = match &buffer.role {
        Role::Input { .. } => (ffi::ROLE_INPUT, None, None),
        Role::Output { start } => (ffi::ROLE_OUTPUT, start.as_ref(), None),
        Role::Pinned { slot } => (ffi::ROLE_PINNED, None, Some(pins.get(*slot))),
        Role::Const(bytes) => (ffi::ROLE_CONST, Some(bytes), None),
        Role::Work { start } => (ffi::ROLE_WORK, start.as_ref(), None),
    };
    ffi::ReplayBuffer {
        nbytes: buffer.nbytes,
        data: data.map_or(ptr::null(), Vec::as_ptr),
        data_len: data.map_or(0, |bytes| bytes.len() as u64),
        array: pinned.map_or(ptr::null(), context),
        role,
    }
}

/// The launches as the flat tables the bridge reads.
#[derive(Default)]
struct Flat {
    steps: Vec<ffi::ReplayStep>,
    slots: Vec<ffi::ReplaySlot>,
    groups: Vec<ffi::ReplayThreadgroup>,
    bytes: Vec<u8>,
}

fn position<T>(table: &[T]) -> Result<u32, ReplayError> {
    u32::try_from(table.len()).map_err(too_large)
}

impl Flat {
    fn push(&mut self, launch: &Launch) -> Result<(), ReplayError> {
        let slots_pos = position(&self.slots)?;
        for binding in &launch.bindings {
            self.slots.push(ffi::ReplaySlot {
                offset: binding.offset,
                buffer: u32::try_from(binding.buffer).map_err(too_large)?,
                index: binding.slot,
                kind: 1,
                ..ffi::ReplaySlot::default()
            });
        }
        for (slot, bytes) in &launch.inline {
            self.slots.push(ffi::ReplaySlot {
                bytes_pos: position(&self.bytes)?,
                bytes_len: position(bytes)?,
                index: *slot,
                kind: 2,
                ..ffi::ReplaySlot::default()
            });
            self.bytes.extend_from_slice(bytes);
        }
        let tg_pos = position(&self.groups)?;
        self.groups
            .extend(
                launch
                    .threadgroup
                    .iter()
                    .map(|(slot, length)| ffi::ReplayThreadgroup {
                        length: *length,
                        index: u32::from(*slot),
                    }),
            );
        let (threads, grid, indirect) = match launch.dispatch {
            Dispatch::Groups(grid) => (0, grid, None),
            Dispatch::Threads(grid) => (1, grid, None),
            Dispatch::Indirect { buffer, offset } => (0, [0; 3], Some((buffer, offset))),
        };
        self.steps.push(ffi::ReplayStep {
            grid,
            group: launch.group,
            indirect_offset: indirect.map_or(0, |(_, offset)| offset),
            indirect_buffer: index(indirect.map(|(buffer, _)| buffer))?,
            kernel: launch.kernel,
            slots_pos,
            slots_len: position(&self.slots)? - slots_pos,
            tg_pos,
            tg_len: position(&self.groups)? - tg_pos,
            threads,
            barrier_before: u8::from(launch.barrier_before),
        });
        Ok(())
    }
}

impl Program {
    /// Resolves the program against the weights in `pins` and makes it runnable.
    ///
    /// # Errors
    ///
    /// Fails when the constants cannot be allocated.
    pub fn seal(&self, pins: &Pins) -> Result<Sealed, ReplayError> {
        self.seal_with(pins, false)
    }

    /// [`Program::seal`], preferring the native executor when `prefer_native`
    /// is set (unless `MTPLX_RS_NATIVE_REPLAY` explicitly disables it). A
    /// program that writes its inputs always needs the native executor.
    pub(crate) fn seal_with(&self, pins: &Pins, prefer_native: bool) -> Result<Sealed, ReplayError> {
        let clobbers = self.clobbers_inputs();
        let name = CString::new(self.name.as_str())
            .map_err(|_| ReplayError::Engine("a name with a NUL".to_owned()))?;
        let buffers = self
            .buffers
            .iter()
            .map(|one| buffer(one, pins))
            .collect::<Vec<_>>();
        let inputs = self
            .inputs
            .iter()
            .map(array)
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = self
            .outputs
            .iter()
            .map(array)
            .collect::<Result<Vec<_>, _>>()?;
        let mut flat = Flat::default();
        for launch in &self.launches {
            flat.push(launch)?;
        }
        let spec = ffi::ReplaySpec {
            name: name.as_ptr(),
            buffers: buffers.as_ptr(),
            buffers_len: buffers.len(),
            steps: flat.steps.as_ptr(),
            steps_len: flat.steps.len(),
            slots: flat.slots.as_ptr(),
            slots_len: flat.slots.len(),
            tg: flat.groups.as_ptr(),
            tg_len: flat.groups.len(),
            bytes: flat.bytes.as_ptr(),
            bytes_len: flat.bytes.len(),
            inputs: inputs.as_ptr(),
            inputs_len: inputs.len(),
            outputs: outputs.as_ptr(),
            outputs_len: outputs.len(),
        };
        if native_requested() || (prefer_native && !native_disabled()) || clobbers {
            let mut native = ptr::null_mut();
            // SAFETY: every table outlives the call, which copies them; `native` is written on success.
            match check(unsafe { ffi::replay_native_seal(&raw const spec, &raw mut native) }) {
                Ok(()) => {
                    if traced() {
                        eprintln!("[native replay] sealed");
                    }
                    return Ok(Sealed {
                        raw: native,
                        inputs: inputs.len(),
                        outputs: outputs.len(),
                        backend: Backend::Native,
                        clobbers,
                    });
                }
                Err(error) => {
                    if traced() {
                        eprintln!("[native replay] seal refused: {error}");
                    }
                    if clobbers {
                        // A donated-bank program updates its inputs; the
                        // MLX-primitive backend cannot run it safely.
                        return Err(error);
                    }
                }
            }
        }
        let mut raw = ptr::null_mut();
        // SAFETY: every table outlives the call, which copies them; `raw` is written on success.
        check(unsafe { ffi::replay_seal(&raw const spec, &raw mut raw) })?;
        Ok(Sealed {
            raw,
            inputs: inputs.len(),
            outputs: outputs.len(),
            backend: Backend::Mlx,
            clobbers,
        })
    }
}

impl Sealed {
    /// The program's outputs over `inputs`, unevaluated: one operation of MLX's graph on `stream`. An input that
    /// does not lie in rows is copied into rows first.
    ///
    /// # Errors
    ///
    /// Fails for inputs of another count, shape or type.
    pub fn apply(
        &self,
        inputs: &[&Array],
        stream: impl AsRef<Stream>,
    ) -> Result<Vec<Array>, ReplayError> {
        if inputs.len() != self.inputs {
            return Err(ReplayError::Engine(format!(
                "{} inputs for a program of {}",
                inputs.len(),
                self.inputs
            )));
        }
        if self.backend == Backend::Native {
            // The executor reads every input's layout and bytes directly, so
            // pending MLX work has to have produced them first.
            eval(inputs.iter().copied())?;
        }
        let contexts: Vec<_> = inputs.iter().map(|input| context(input)).collect();
        let mut made = vec![ptr::null_mut(); self.outputs];
        // SAFETY: live arrays, a live stream, and room for every output; the bridge writes them all on success.
        let result = match self.backend {
            Backend::Mlx => unsafe {
                ffi::replay_apply(
                    self.raw,
                    contexts.as_ptr(),
                    contexts.len(),
                    stream.as_ref().as_ptr().ctx.cast_const(),
                    made.as_mut_ptr(),
                    made.len(),
                )
            },
            Backend::Native => unsafe {
                ffi::replay_native_apply(
                    self.raw,
                    contexts.as_ptr(),
                    contexts.len(),
                    stream.as_ref().as_ptr().ctx.cast_const(),
                    made.as_mut_ptr(),
                    made.len(),
                )
            },
        };
        check(result)?;
        if self.backend == Backend::Native && profiled() {
            print_profile(self.raw);
        }
        Ok(made
            .into_iter()
            // SAFETY: each is a new array the bridge handed over.
            .map(|ctx| unsafe { Array::from_ptr(mlx_sys::mlx_array { ctx }) })
            .collect())
    }

    /// Submit a native replay without waiting for the GPU.
    ///
    /// The inputs are evaluated first, as for [`Sealed::apply`]; the returned
    /// outputs are only available from [`Sealed::collect`]. The native
    /// executor has one flight at a time.
    ///
    /// # Errors
    ///
    /// Fails for the MLX-primitive backend, a wrong input count, or a refusal
    /// from the executor's legality check (nothing was touched).
    pub fn submit(&self, inputs: &[&Array], stream: impl AsRef<Stream>) -> Result<(), ReplayError> {
        if self.backend != Backend::Native {
            return Err(ReplayError::Engine(
                "submit needs the native executor (MTPLX_RS_NATIVE_REPLAY)".to_owned(),
            ));
        }
        if inputs.len() != self.inputs {
            return Err(ReplayError::Engine(format!(
                "{} inputs for a program of {}",
                inputs.len(),
                self.inputs
            )));
        }
        eval(inputs.iter().copied())?;
        let contexts: Vec<_> = inputs.iter().map(|input| context(input)).collect();
        let result = unsafe {
            ffi::replay_native_submit(
                self.raw,
                contexts.as_ptr(),
                contexts.len(),
                stream.as_ref().as_ptr().ctx.cast_const(),
            )
        };
        check(result)
    }

    /// Collect a submitted native replay, waiting at most `timeout`.
    ///
    /// `Ok(None)` means the replay is still in flight; call again or
    /// [`Sealed::give_up`].
    ///
    /// # Errors
    ///
    /// Fails for the MLX-primitive backend, no flight, or a failed command
    /// buffer.
    pub fn collect(&self, timeout: Duration) -> Result<Option<Vec<Array>>, ReplayError> {
        if self.backend != Backend::Native {
            return Err(ReplayError::Engine(
                "collect needs the native executor (MTPLX_RS_NATIVE_REPLAY)".to_owned(),
            ));
        }
        let mut made = vec![ptr::null_mut(); self.outputs];
        let mut status = 0i32;
        let result = unsafe {
            ffi::replay_native_collect(
                self.raw,
                made.as_mut_ptr(),
                made.len(),
                timeout.as_nanos().min(u64::MAX as u128) as u64,
                &raw mut status,
            )
        };
        check(result)?;
        if status == 1 {
            return Ok(None);
        }
        if status != 0 {
            return Err(ReplayError::Engine("native replay: no flight".to_owned()));
        }
        Ok(Some(
            made.into_iter()
                // SAFETY: each is a new array the bridge handed over.
                .map(|ctx| unsafe { Array::from_ptr(mlx_sys::mlx_array { ctx }) })
                .collect(),
        ))
    }

    /// Abandon a native replay that `collect` could not finish in time.
    pub fn give_up(&self) {
        if self.backend == Backend::Native {
            // SAFETY: a live native program handle; the engine refuses runs
            // until the abandoned command buffer has left the GPU.
            unsafe { ffi::replay_native_give_up(self.raw) };
        }
    }

    /// Whether a native replay of this program is in flight.
    #[must_use]
    pub fn in_flight(&self) -> bool {
        self.backend == Backend::Native
            // SAFETY: a live native program handle.
            && unsafe { ffi::replay_native_in_flight(self.raw) }
    }

    /// The native executor's counters and timings for its last completed run.
    #[must_use]
    pub fn last_stats(&self) -> RunStats {
        if self.backend != Backend::Native {
            return RunStats::default();
        }
        let mut raw = ffi::ReplayRunStats::default();
        // SAFETY: a live native program handle and a writable struct.
        unsafe { ffi::replay_native_last_stats(self.raw, &raw mut raw) };
        RunStats {
            launches: raw.launches,
            command_buffers: raw.command_buffers,
            encode_ns: raw.encode_ns,
            gpu_ns: raw.gpu_ns,
            wall_ns: raw.wall_ns,
            prepare_ns: raw.prepare_ns,
            cpu_ns: raw.cpu_ns,
            wait_ns: raw.wait_ns,
            binds: raw.binds,
            binds_skipped: raw.binds_skipped,
            passes: raw.passes,
            barriers: raw.barriers,
        }
    }

    /// A replay that writes its inputs may be refused by the legality check
    /// before anything is touched; report such a refusal as `Ok(None)` so the
    /// caller can still run the MLX path on untouched inputs. Errors after a
    /// commit (`failed:...`) are errors: the inputs may have been written.
    pub(crate) fn apply_or_refuse(
        &self,
        inputs: &[&Array],
        stream: impl AsRef<Stream>,
    ) -> Result<Option<Vec<Array>>, ReplayError> {
        if self.backend != Backend::Native || !self.clobbers {
            return self.apply(inputs, stream).map(Some);
        }
        if inputs.len() != self.inputs {
            return Err(ReplayError::Engine(format!(
                "{} inputs for a program of {}",
                inputs.len(),
                self.inputs
            )));
        }
        // Pending MLX work has to produce the inputs before the executor reads
        // them. This does not write the inputs themselves.
        eval(inputs.iter().copied())?;
        let contexts: Vec<_> = inputs.iter().map(|input| context(input)).collect();
        let mut made = vec![ptr::null_mut(); self.outputs];
        let result = unsafe {
            ffi::replay_native_apply(
                self.raw,
                contexts.as_ptr(),
                contexts.len(),
                stream.as_ref().as_ptr().ctx.cast_const(),
                made.as_mut_ptr(),
                made.len(),
            )
        };
        match check(result) {
            Ok(()) => Ok(Some(
                made.into_iter()
                    // SAFETY: each is a new array the bridge handed over.
                    .map(|ctx| unsafe { Array::from_ptr(mlx_sys::mlx_array { ctx }) })
                    .collect(),
            )),
            Err(ReplayError::Engine(message)) if !message.contains("failed:") => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Whether the program writes into a declared input.
    #[must_use]
    pub fn clobbers_inputs(&self) -> bool {
        self.clobbers
    }

    /// How often MLX has run the program.
    #[must_use]
    pub fn runs(&self) -> u64 {
        // SAFETY: a live program.
        match self.backend {
            Backend::Mlx => unsafe { ffi::replay_program_runs(self.raw) },
            Backend::Native => unsafe { ffi::replay_native_program_runs(self.raw) },
        }
    }

    /// Working memory of one run, in bytes.
    #[must_use]
    pub fn work_bytes(&self) -> u64 {
        // SAFETY: a live program.
        match self.backend {
            Backend::Mlx => unsafe { ffi::replay_program_work_bytes(self.raw) },
            Backend::Native => unsafe { ffi::replay_native_program_work_bytes(self.raw) },
        }
    }

    /// Whether the program runs on the native executor.
    #[must_use]
    pub fn is_native(&self) -> bool {
        self.backend == Backend::Native
    }
}
