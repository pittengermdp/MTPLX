//! A program: the launches of a recording with every buffer given a role.

use crate::recording::{ArrayPlace, Launch};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    /// Belongs to this declared input alone. A program never writes into it.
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
