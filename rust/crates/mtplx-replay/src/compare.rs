//! What differs between two recordings of one forward.
//!
//! Record a forward at two positions and compare: every difference is a value that is baked into a launch and
//! moves with the position, so a replay of one would be wrong for the other. The comparison follows the data, not
//! the addresses: MLX's allocator decides which physical buffer a temporary lands in, so working memory is named
//! by the launch that last wrote it.

use std::collections::HashMap;
use std::fmt;

use crate::program::{Program, Role};
use crate::recording::{Dispatch, Launch};

/// Inline structs whose padding MLX leaves as the stack had it: kernel prefix, length, first padding byte.
///
/// `GEMMParams` (`mlx/backend/metal/kernels/steel/gemm/params.h`) is 68 bytes of fields in a 72-byte struct.
const INLINE_PADDING: [(&str, usize, usize); 1] = [("steel_gemm_fused", 72, 68)];

/// One launch that is not the same in both programs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Difference {
    /// Position of the launch, or `None` when the programs themselves differ in length or arrays.
    pub launch: Option<usize>,
    pub kernel: String,
    pub what: String,
}

impl fmt::Display for Difference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.launch {
            Some(launch) => write!(f, "launch {launch} ({}): {}", self.kernel, self.what),
            None => f.write_str(&self.what),
        }
    }
}

/// Where the bytes behind a binding come from, independent of the address they were at.
#[derive(Debug, PartialEq, Eq)]
enum Source<'a> {
    Input {
        index: usize,
        offset: i64,
    },
    Pinned {
        slot: usize,
        offset: u64,
    },
    Bytes {
        bytes: &'a [u8],
        offset: u64,
    },
    /// Working memory or an output, by how many launches ago it was written.
    Made {
        ago: Option<usize>,
        offset: u64,
    },
}

struct Reader<'a> {
    program: &'a Program,
    last_write: HashMap<usize, usize>,
}

impl<'a> Reader<'a> {
    fn new(program: &'a Program) -> Self {
        Self {
            program,
            last_write: HashMap::new(),
        }
    }

    fn source(&self, position: usize, buffer: usize, offset: u64, writes: bool) -> Source<'a> {
        let ago = || {
            if writes {
                None
            } else {
                self.last_write.get(&buffer).map(|made| position - made)
            }
        };
        match &self.program.buffers[buffer].role {
            Role::Input { index } => Source::Input {
                index: *index,
                offset: i64::try_from(offset).unwrap_or(i64::MAX)
                    - self.program.inputs[*index].place.offset,
            },
            Role::Pinned { slot } => Source::Pinned {
                slot: *slot,
                offset,
            },
            Role::Const(bytes) => Source::Bytes { bytes, offset },
            Role::Output { start } | Role::Work { start } => match (start, ago()) {
                (Some(bytes), None) if !writes => Source::Bytes { bytes, offset },
                (_, ago) => Source::Made { ago, offset },
            },
        }
    }

    fn advance(&mut self, position: usize) {
        for binding in &self.program.launches[position].bindings {
            if binding.writes {
                self.last_write.insert(binding.buffer, position);
            }
        }
    }
}

fn describe(source: &Source<'_>) -> String {
    match source {
        Source::Input { index, offset } => format!("input {index}+{offset}"),
        Source::Pinned { slot, offset } => format!("weight {slot}+{offset}"),
        Source::Bytes { bytes, offset } => format!(
            "constant of {} bytes+{offset} {}",
            bytes.len(),
            words(bytes)
        ),
        Source::Made {
            ago: Some(ago),
            offset,
        } => format!("the result of {ago} launches before+{offset}"),
        Source::Made { ago: None, offset } => format!("a fresh result+{offset}"),
    }
}

/// The first bytes as little-endian 32-bit integers, which is what MLX's sizes and offsets are.
fn words(bytes: &[u8]) -> String {
    let shown: Vec<String> = bytes
        .chunks_exact(4)
        .take(9)
        .map(|word| i32::from_le_bytes([word[0], word[1], word[2], word[3]]).to_string())
        .collect();
    if shown.is_empty() {
        format!("{bytes:?}")
    } else {
        format!("[{}]", shown.join(", "))
    }
}

fn without_padding<'a>(kernel: &str, bytes: &'a [u8]) -> &'a [u8] {
    INLINE_PADDING
        .iter()
        .find(|(prefix, length, _)| bytes.len() == *length && kernel.starts_with(prefix))
        .map_or(bytes, |(_, _, fields)| &bytes[..*fields])
}

/// Every launch of `left` that is not the same launch in `right`.
///
/// Programs of different lengths, or whose kernels fall out of step, are compared up to the first launch where
/// they part.
#[must_use]
pub fn differences(left: &Program, right: &Program) -> Vec<Difference> {
    let mut out = Vec::new();
    let program = |what: String| Difference {
        launch: None,
        kernel: String::new(),
        what,
    };
    if left.launches.len() != right.launches.len() {
        out.push(program(format!(
            "{} launches and {}",
            left.launches.len(),
            right.launches.len()
        )));
    }
    for (kind, ours, theirs) in [
        ("input", &left.inputs, &right.inputs),
        ("output", &left.outputs, &right.outputs),
    ] {
        for (index, (a, b)) in ours.iter().zip(theirs).enumerate() {
            if (a.place.dtype, &a.place.shape) != (b.place.dtype, &b.place.shape) {
                out.push(program(format!(
                    "{kind} {index}: shape {:?} and {:?}",
                    a.place.shape, b.place.shape
                )));
            }
        }
    }
    let (mut ours, mut theirs) = (Reader::new(left), Reader::new(right));
    for (position, (a, b)) in left.launches.iter().zip(&right.launches).enumerate() {
        if a.name != b.name {
            out.push(Difference {
                launch: Some(position),
                kernel: a.name.clone(),
                what: format!("the other program launches {} here", b.name),
            });
            break;
        }
        for what in launch_differences((&ours, a), (&theirs, b), position) {
            out.push(Difference {
                launch: Some(position),
                kernel: a.name.clone(),
                what,
            });
        }
        ours.advance(position);
        theirs.advance(position);
    }
    out
}

fn launch_differences(
    ours: (&Reader<'_>, &Launch),
    theirs: (&Reader<'_>, &Launch),
    position: usize,
) -> Vec<String> {
    let ((left, a), (right, b)) = (ours, theirs);
    let mut out = Vec::new();
    match (a.dispatch, b.dispatch) {
        (
            Dispatch::Indirect {
                buffer: one,
                offset: from,
            },
            Dispatch::Indirect {
                buffer: other,
                offset: to,
            },
        ) => {
            let grids = (
                left.source(position, one, from, false),
                right.source(position, other, to, false),
            );
            if grids.0 != grids.1 {
                out.push(format!(
                    "indirect grid from {} and {}",
                    describe(&grids.0),
                    describe(&grids.1)
                ));
            }
        }
        (one, other) if one != other => out.push(format!("grid {one:?} and {other:?}")),
        _ => {}
    }
    if a.group != b.group {
        out.push(format!("threadgroup {:?} and {:?}", a.group, b.group));
    }
    if a.threadgroup != b.threadgroup {
        out.push(format!(
            "threadgroup memory {:?} and {:?}",
            a.threadgroup, b.threadgroup
        ));
    }
    if a.inline.len() != b.inline.len() || a.bindings.len() != b.bindings.len() {
        out.push("a different number of arguments".to_owned());
        return out;
    }
    for ((slot, one), (_, other)) in a.inline.iter().zip(&b.inline) {
        if without_padding(&a.name, one) != without_padding(&b.name, other) {
            out.push(format!(
                "argument {slot}: {} and {}",
                words(one),
                words(other)
            ));
        }
    }
    for (one, other) in a.bindings.iter().zip(&b.bindings) {
        let sources = (
            left.source(position, one.buffer, one.offset, one.writes),
            right.source(position, other.buffer, other.offset, other.writes),
        );
        if sources.0 != sources.1 {
            out.push(format!(
                "argument {}: {} and {}",
                one.slot,
                describe(&sources.0),
                describe(&sources.1)
            ));
        }
    }
    out
}
