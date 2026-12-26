//! What the recorder saw, as plain data.

/// One kernel launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    /// Handle in the engine's kernel table, valid in this process.
    pub kernel: i32,
    /// The Metal function's name.
    pub name: String,
    pub bindings: Vec<Binding>,
    /// Constants sent inline: argument index and bytes.
    pub inline: Vec<(u8, Vec<u8>)>,
    /// Threadgroup memory: argument index and length.
    pub threadgroup: Vec<(u8, u64)>,
    pub dispatch: Dispatch,
    /// Threads in a threadgroup.
    pub group: [u64; 3],
    pub barrier_before: bool,
}

/// A buffer argument. `buffer` counts in the recording's buffers, or in the program's once built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    pub slot: u8,
    pub buffer: usize,
    pub offset: u64,
    /// The kernel can write through this argument (it may read it too).
    pub writes: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dispatch {
    /// A grid of threadgroups.
    Groups([u64; 3]),
    /// A grid of threads.
    Threads([u64; 3]),
    /// Three `u32` threadgroup counts read from a buffer when the launch starts.
    Indirect { buffer: usize, offset: u64 },
}

/// Why a launch cannot be replayed, seen before its place in the program matters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    /// Compiled before the hooks were in place, so its arguments are unknown.
    UnknownKernel,
    /// The kernel takes an argument the engine cannot rebind.
    Kernel(String),
    /// Buffer arguments the launch left unbound.
    Unbound(Vec<u8>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeenBuffer {
    /// Address of the Metal buffer, unique while the trace is alive.
    pub pointer: u64,
    pub length: u64,
    /// The bytes at the buffer's first use. `None` when it was too large to copy (64 KiB).
    pub snapshot: Option<Vec<u8>>,
    /// The snapshot and the bytes at the end of the recording differ.
    pub changed: bool,
}

/// The launches of one evaluation, in the order MLX encoded them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recording {
    pub launches: Vec<Launch>,
    /// Launch position and what is wrong with it.
    pub faults: Vec<(usize, Fault)>,
    pub buffers: Vec<SeenBuffer>,
    /// The first encoder call a replay cannot reproduce, or empty.
    pub unsupported: String,
}

/// Where an evaluated array lives, without keeping the array alive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrayPlace {
    /// Address of the Metal buffer. `None` for an empty array.
    pub pointer: Option<u64>,
    /// Byte offset of the first element.
    pub offset: i64,
    pub shape: Vec<i32>,
    /// In elements, as MLX keeps them.
    pub strides: Vec<i64>,
    /// Elements spanned in the buffer.
    pub data_size: u64,
    /// MLX's data type number.
    pub dtype: i32,
    pub itemsize: i32,
    /// 1 contiguous, 2 row contiguous, 4 column contiguous.
    pub flags: i32,
}
