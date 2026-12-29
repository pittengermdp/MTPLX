//! From a recording to a program: the rules of `mtplx/engine/builder.py`.
//!
//! Every buffer a launch touches gets one [`Role`]. A recording that a replay could not reproduce is refused, with
//! a short code and the launch that caused it. A declared input may be written only when it is the sole input in
//! its buffer (a donated state bank, as Python's builder allows); a buffer too large for the recorder to copy still
//! has to be declared or pinned.

use std::collections::{HashMap, HashSet};

use thiserror::Error;

use crate::program::{Buffer, Declared, Program, Role};
use crate::recording::{ArrayPlace, Binding, Dispatch, Fault, Launch, Recording};

/// MLX launches these only to order the GPU against a CPU stream, so part of the evaluation ran on the host.
const CPU_BRIDGE_KERNELS: [&str; 3] = ["fence_wait", "fence_update", "input_coherent"];

/// A recording that cannot become a program.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{code}: {detail}")]
pub struct Refusal {
    /// Stable, and the same word the Python builder uses.
    pub code: &'static str,
    pub detail: String,
}

fn refuse(code: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal {
        code,
        detail: detail.into(),
    }
}

/// What the builder needs beside the recording.
pub struct Request<'a> {
    pub name: &'a str,
    pub inputs: Vec<ArrayPlace>,
    pub outputs: Vec<ArrayPlace>,
    /// The pin slot of the buffer at an address.
    pub pin_slot: &'a dyn Fn(u64) -> Option<usize>,
}

/// How the recording uses its buffers.
#[derive(Default)]
struct Uses {
    /// Buffers in order of first use.
    order: Vec<usize>,
    /// First launch that binds the buffer, and whether it reads it.
    first: HashMap<usize, (usize, bool)>,
    /// First launch that can write the buffer.
    written: HashMap<usize, usize>,
}

impl Uses {
    fn of(recording: &Recording) -> Self {
        let mut uses = Self::default();
        for (position, launch) in recording.launches.iter().enumerate() {
            let mut reads: HashMap<usize, bool> = HashMap::new();
            let mut seen = Vec::new();
            for (buffer, writes) in accesses(launch) {
                let read = reads.entry(buffer).or_insert_with(|| {
                    seen.push(buffer);
                    false
                });
                *read |= !writes;
                if writes {
                    uses.written.entry(buffer).or_insert(position);
                }
            }
            for buffer in seen {
                uses.first.entry(buffer).or_insert_with(|| {
                    uses.order.push(buffer);
                    (position, reads[&buffer])
                });
            }
        }
        uses
    }

    fn reads_first(&self, buffer: usize) -> bool {
        self.first[&buffer].1
    }
}

/// Every buffer a launch touches, with whether it can write it. An indirect grid is a read.
pub(crate) fn accesses(launch: &Launch) -> impl Iterator<Item = (usize, bool)> + '_ {
    let grid = match launch.dispatch {
        Dispatch::Indirect { buffer, .. } => Some((buffer, false)),
        Dispatch::Groups(_) | Dispatch::Threads(_) => None,
    };
    launch
        .bindings
        .iter()
        .map(|binding| (binding.buffer, binding.writes))
        .chain(grid)
}

/// A declared output whose memory held a constant before the output was written into it.
struct Recycled {
    first_write: usize,
    constant: usize,
}

struct Builder<'a> {
    recording: &'a Recording,
    request: &'a Request<'a>,
    uses: Uses,
    inputs_at: HashMap<u64, usize>,
    outputs_at: HashMap<u64, Vec<usize>>,
    buffers: Vec<Buffer>,
    /// Recorded buffer to program buffer.
    ids: HashMap<usize, usize>,
    by_pointer: HashMap<u64, usize>,
    recycled: HashMap<usize, Recycled>,
}

/// Gives every buffer of `recording` a role and writes the program.
///
/// # Errors
///
/// A [`Refusal`] when a replay could not reproduce the recording.
pub fn build(recording: &Recording, request: &Request<'_>) -> Result<Program, Refusal> {
    check_launches(recording)?;
    let mut builder = Builder {
        recording,
        request,
        uses: Uses::of(recording),
        inputs_at: inputs_at(request)?,
        outputs_at: positions(&request.outputs),
        buffers: Vec::new(),
        ids: HashMap::new(),
        by_pointer: HashMap::new(),
        recycled: HashMap::new(),
    };
    for seen in builder.uses.order.clone() {
        builder.place(seen)?;
    }
    let inputs = request
        .inputs
        .iter()
        .map(|place| builder.declared(place, None))
        .collect();
    let outputs = (0..request.outputs.len())
        .map(|index| builder.output(index))
        .collect::<Result<_, _>>()?;
    let launches = recording
        .launches
        .iter()
        .enumerate()
        .map(|(position, launch)| builder.launch(position, launch))
        .collect();
    let program = Program {
        name: request.name.to_owned(),
        buffers: builder.buffers,
        launches,
        inputs,
        outputs,
    };
    check_program(&program)?;
    Ok(program)
}

fn positions(places: &[ArrayPlace]) -> HashMap<u64, Vec<usize>> {
    let mut at: HashMap<u64, Vec<usize>> = HashMap::new();
    for (index, place) in places.iter().enumerate() {
        if let Some(pointer) = place.pointer {
            at.entry(pointer).or_default().push(index);
        }
    }
    at
}

/// Each input's buffer. Replays bind the inputs of the day there, so a buffer two of them shared, or one that also
/// holds a weight, would have no single answer.
fn inputs_at(request: &Request<'_>) -> Result<HashMap<u64, usize>, Refusal> {
    let mut at = HashMap::new();
    for (pointer, members) in positions(&request.inputs) {
        if let [first, second, ..] = members[..] {
            return Err(refuse(
                "shared_input",
                format!("inputs {first} and {second} are in one buffer"),
            ));
        }
        if (request.pin_slot)(pointer).is_some() {
            return Err(refuse(
                "shared_input",
                format!("input {} is in the buffer of a pinned array", members[0]),
            ));
        }
        at.insert(pointer, members[0]);
    }
    Ok(at)
}

fn check_launches(recording: &Recording) -> Result<(), Refusal> {
    if !recording.unsupported.is_empty() {
        return Err(refuse("unsupported_call", recording.unsupported.clone()));
    }
    if let Some((position, fault)) = recording.faults.first() {
        let at = label(recording, *position);
        return Err(match fault {
            Fault::UnknownKernel => refuse(
                "unknown_kernel",
                format!("{at}: compiled before the engine was loaded"),
            ),
            Fault::Kernel(problem) => refuse("kernel_unsupported", format!("{at}: {problem}")),
            Fault::Unbound(slots) => refuse("unbound_argument", format!("{at}: slots {slots:?}")),
        });
    }
    let bridge = recording
        .launches
        .iter()
        .position(|launch| CPU_BRIDGE_KERNELS.contains(&launch.name.as_str()));
    bridge.map_or(Ok(()), |position| {
        Err(refuse(
            "cpu_primitive",
            format!(
                "{}: part of the evaluation ran on the CPU",
                label(recording, position)
            ),
        ))
    })
}

fn label(recording: &Recording, position: usize) -> String {
    format!("launch {position} ({})", recording.launches[position].name)
}

impl Builder<'_> {
    fn first_label(&self, seen: usize) -> String {
        label(self.recording, self.uses.first[&seen].0)
    }

    fn place(&mut self, seen: usize) -> Result<(), Refusal> {
        let buffer = &self.recording.buffers[seen];
        let written = self.uses.written.get(&seen).copied();
        let role = if let Some(&index) = self.inputs_at.get(&buffer.pointer) {
            // Inputs are unique in their buffers (`inputs_at` refuses a
            // shared one). A write into a declared input is a donated bank:
            // the program updates the caller's buffer in place and any output
            // over it is declared through `outputs`' alias below. The native
            // executor enforces sole ownership before a run; `Site` checks a
            // donated program on private copies.
            Role::Input { index }
        } else if let Some(slot) = (self.request.pin_slot)(buffer.pointer) {
            if let Some(position) = written {
                return Err(refuse(
                    "pinned_written",
                    format!(
                        "{} can write a pinned array",
                        label(self.recording, position)
                    ),
                ));
            }
            Role::Pinned { slot }
        } else if self.outputs_at.contains_key(&buffer.pointer) {
            Role::Output {
                start: self.recycled_constant(seen)?,
            }
        } else if !self.uses.reads_first(seen) {
            Role::Work { start: None }
        } else if written.is_some() {
            Role::Work {
                start: Some(self.undeclared(seen)?),
            }
        } else {
            Role::Const(self.constant(seen)?)
        };
        let id = self.buffers.len();
        self.buffers.push(Buffer {
            role,
            nbytes: buffer.length,
        });
        self.ids.insert(seen, id);
        self.by_pointer.insert(buffer.pointer, id);
        Ok(())
    }

    /// The bytes an undeclared buffer held at its first use, which travel with the program.
    fn undeclared(&self, seen: usize) -> Result<Vec<u8>, Refusal> {
        let buffer = &self.recording.buffers[seen];
        buffer.snapshot.clone().ok_or_else(|| {
            refuse(
                "undeclared_external",
                format!(
                    "{} reads a buffer of {} bytes that is neither a declared input nor pinned",
                    self.first_label(seen),
                    buffer.length
                ),
            )
        })
    }

    /// The constant an output's buffer held before MLX handed its memory to the output, if the recording reads
    /// that buffer before it writes it.
    ///
    /// MLX frees a one-use constant after its last launch and may give the same Metal buffer to an array computed
    /// later in the same evaluation. Reads before the first write belong to the constant and get a buffer of their
    /// own. The output's buffer still starts each run with those bytes: MLX also donates a live constant to an
    /// in-place update that writes only some elements. A launch that reads and writes the address at once could
    /// depend on the old bytes, so that recording is refused.
    fn recycled_constant(&mut self, seen: usize) -> Result<Option<Vec<u8>>, Refusal> {
        if !self.uses.reads_first(seen) {
            return Ok(None);
        }
        let separate = self.uses.written.get(&seen).copied().filter(|position| {
            !accesses(&self.recording.launches[*position])
                .any(|(buffer, writes)| buffer == seen && !writes)
        });
        let (Some(first_write), Some(bytes)) =
            (separate, self.recording.buffers[seen].snapshot.clone())
        else {
            let output = self.outputs_at[&self.recording.buffers[seen].pointer][0];
            return Err(refuse(
                "undeclared_state",
                format!(
                    "output {output} lives in a buffer that {} reads before anything writes it, and no declared \
                     input covers it",
                    self.first_label(seen)
                ),
            ));
        };
        let constant = self.buffers.len();
        self.buffers.push(Buffer {
            role: Role::Const(bytes.clone()),
            nbytes: self.recording.buffers[seen].length,
        });
        self.recycled.insert(
            seen,
            Recycled {
                first_write,
                constant,
            },
        );
        Ok(Some(bytes))
    }

    fn constant(&self, seen: usize) -> Result<Vec<u8>, Refusal> {
        let buffer = &self.recording.buffers[seen];
        if buffer.changed {
            // Nothing recorded writes it, and yet it changed: the host rewrites it, or work outside the recording
            // was still writing it. Either set of bytes would be a wrong program that could pass a check.
            return Err(refuse(
                "const_changed",
                format!(
                    "{} reads an undeclared buffer of {} bytes whose bytes changed during the recording: declare \
                     it as an input or pin it",
                    self.first_label(seen),
                    buffer.length
                ),
            ));
        }
        self.undeclared(seen)
    }

    fn declared(&self, place: &ArrayPlace, input: Option<usize>) -> Declared {
        Declared {
            place: place.clone(),
            buffer: place
                .pointer
                .and_then(|pointer| self.by_pointer.get(&pointer).copied()),
            input,
        }
    }

    fn output(&self, index: usize) -> Result<Declared, Refusal> {
        let place = &self.request.outputs[index];
        let Some(pointer) = place.pointer else {
            return Ok(self.declared(place, None));
        };
        let whole = |from: &ArrayPlace| {
            place.itemsize > 0 && (place.offset - from.offset) % i64::from(place.itemsize) == 0
        };
        if let Some(&source) = self.inputs_at.get(&pointer) {
            if !whole(&self.request.inputs[source]) {
                return Err(refuse(
                    "output_view_offset",
                    format!("output {index} over input {source}"),
                ));
            }
            return Ok(self.declared(place, Some(source)));
        }
        let declared = self.declared(place, None);
        let computed = declared
            .buffer
            .is_some_and(|id| matches!(self.buffers[id].role, Role::Output { .. }));
        if !computed {
            return Err(refuse(
                "output_not_computed",
                format!(
                    "output {index} was not produced by a recorded launch (a constant, a weight, or work done on \
                     the CPU)"
                ),
            ));
        }
        let first = self.outputs_at[&pointer][0];
        if !whole(&self.request.outputs[first]) {
            return Err(refuse(
                "output_view_offset",
                format!("output {index} over output {first}"),
            ));
        }
        Ok(declared)
    }

    fn program_buffer(&self, seen: usize, position: usize) -> usize {
        match self.recycled.get(&seen) {
            Some(recycled) if position < recycled.first_write => recycled.constant,
            _ => self.ids[&seen],
        }
    }

    fn launch(&self, position: usize, launch: &Launch) -> Launch {
        let mut out = launch.clone();
        for binding in &mut out.bindings {
            *binding = Binding {
                buffer: self.program_buffer(binding.buffer, position),
                ..*binding
            };
        }
        if let Dispatch::Indirect { buffer, .. } = &mut out.dispatch {
            *buffer = self.program_buffer(*buffer, position);
        }
        out
    }
}

/// Structural checks: what a mistake in this file would look like.
fn check_program(program: &Program) -> Result<(), Refusal> {
    let mut written = HashSet::new();
    for (position, launch) in program.launches.iter().enumerate() {
        let broken = |what: &str| {
            Err(refuse(
                "malformed_program",
                format!("launch {position} ({}): {what}", launch.name),
            ))
        };
        let mut slots = HashSet::new();
        let all = launch.bindings.iter().map(|binding| binding.slot);
        if !all
            .chain(launch.inline.iter().map(|(slot, _)| *slot))
            .all(|slot| slots.insert(slot))
        {
            return broken("an argument is bound twice");
        }
        if launch
            .bindings
            .iter()
            .any(|binding| binding.offset > program.buffers[binding.buffer].nbytes)
        {
            return broken("an offset lies outside its buffer");
        }
        if let Dispatch::Indirect { buffer, offset } = launch.dispatch
            && (offset % 4 != 0 || offset + 12 > program.buffers[buffer].nbytes)
        {
            return broken("the indirect grid lies outside its buffer");
        }
        for (buffer, writes) in accesses(launch) {
            match program.buffers[buffer].role {
                Role::Work { start: None } if !writes && !written.contains(&buffer) => {
                    return broken("working memory is read before anything wrote it");
                }
                Role::Pinned { .. } | Role::Const(_) if writes => {
                    return broken("a fixed buffer is written");
                }
                _ => {}
            }
        }
        written.extend(
            launch
                .bindings
                .iter()
                .filter(|binding| binding.writes)
                .map(|binding| binding.buffer),
        );
    }
    Ok(())
}
