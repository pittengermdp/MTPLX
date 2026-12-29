//! A program: the launches of a recording with every buffer given a role.

use crate::recording::{ArrayPlace, Launch};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    /// Belongs to this declared input alone. A program may write into it when
    /// the recording does: the caller must hand in an array that is the sole
    /// holder of its buffer (a donated bank), and any output sharing it is
    /// declared with [`Declared::input`].
    Input { index: usize },
    /// Belongs to a declared output and to no input: allocated for every run, starting with the bytes of `start`.
    Output { start: Option<Vec<u8>> },
    /// A long-lived array, bound where MLX holds it: its position in [`crate::Pins`].
    Pinned { slot: usize },
    /// Read and never written: its bytes travel with the program.
    Const(Vec<u8>),
    /// Working memory of one run. `start` holds the bytes of a constant the program reads before it reuses the
    /// constant's memory.
    Work { start: Option<Vec<u8>> },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Buffer {
    pub role: Role,
    /// Length of the Metal buffer in the recording.
    pub nbytes: u64,
}

/// A declared array: its place, and the program buffer that holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declared {
    pub place: ArrayPlace,
    /// Position in [`Program::buffers`]. `None`: no launch binds it (an unused input, a pure view).
    pub buffer: Option<usize>,
    /// Outputs: the input whose data this one shares, passed through.
    pub input: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub name: String,
    pub buffers: Vec<Buffer>,
    /// Bindings count in [`Self::buffers`].
    pub launches: Vec<Launch>,
    pub inputs: Vec<Declared>,
    pub outputs: Vec<Declared>,
}

impl Program {
    /// Whether any recorded launch writes into a declared input.
    ///
    /// A program that does is a donated-bank program: running it updates its
    /// inputs in place, so a first-use check or a shadow run has to be made on
    /// copies, and the caller must retain sole ownership of the inputs.
    #[must_use]
    pub fn clobbers_inputs(&self) -> bool {
        self.launches.iter().any(|launch| {
            launch
                .bindings
                .iter()
                .any(|binding| binding.writes && self.input_index(binding.buffer).is_some())
        })
    }

    /// The declared inputs the program writes into, in input order.
    #[must_use]
    pub fn clobbered_inputs(&self) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .launches
            .iter()
            .flat_map(|launch| launch.bindings.iter())
            .filter(|binding| binding.writes)
            .filter_map(|binding| self.input_index(binding.buffer))
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    fn input_index(&self, buffer: usize) -> Option<usize> {
        self.buffers
            .get(buffer)
            .and_then(|one| match one.role {
                Role::Input { index } => Some(index),
                _ => None,
            })
    }
}
