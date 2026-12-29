//! Launch replay for the Rust port.
//!
//! MLX builds a graph for every evaluation and walks it to encode the Metal launches. For a decode round that host
//! work repeats itself: the same launches, over the same weights, with a few inputs changed. This crate records the
//! launches of one evaluation ([`Recorder::record`]) and hands them back as a single operation of MLX's graph
//! ([`Sealed::apply`]). MLX schedules that operation, orders it against its neighbours and keeps its arrays alive as
//! it does for a kernel of its own, so a recorded layer can sit between layers MLX still builds.
//!
//! The recorder is the one the Python runtime uses (`native/engine`), compiled here against the MLX the port links.
//! What a recording means is decided in Rust: [`builder`] gives every buffer a role and refuses what a replay could
//! not reproduce, and [`compare`] lists what differs between two recordings of one function, which is how a value
//! baked into a launch is found.
//!
//! A program is only right while nothing baked into its launches changes: inline constants, offsets, grids and array
//! shapes. [`Site`] keeps to that: it records each kind of call twice, and serves a recording only when both made the
//! same launches and it gave MLX's bits on both.
//!
//! [`Recorder::install`] hooks MLX's Metal encoder for the whole process and has to run before MLX compiles its
//! first kernel: a kernel compiled earlier has unknown arguments, and a recording that uses it is refused. A process
//! that never calls it runs MLX untouched.

pub mod builder;
pub mod compare;
mod ffi;
pub mod program;
mod record;
pub mod recording;
mod sealed;
mod site;

pub use builder::Refusal;
pub use program::Program;
pub use record::{Pins, Recorded, Recorder, ReplayError};
pub use recording::Recording;
pub use sealed::{RunStats, Sealed};
pub use site::{Report, Site};
