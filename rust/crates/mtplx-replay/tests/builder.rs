//! The builder's rules on recordings written by hand: no GPU.

use mtplx_replay::builder::{Request, build};
use mtplx_replay::compare::differences;
use mtplx_replay::program::Role;
use mtplx_replay::recording::{
    ArrayPlace, Binding, Dispatch, Fault, Launch, Recording, SeenBuffer,
};
use mtplx_replay::{Program, Refusal};

const INPUT: u64 = 0x1000;
const WEIGHT: u64 = 0x2000;
const OUTPUT: u64 = 0x3000;
const OTHER: u64 = 0x4000;

fn array(pointer: u64, offset: i64) -> ArrayPlace {
    ArrayPlace {
        pointer: Some(pointer),
        offset,
        shape: vec![4],
        strides: vec![1],
        data_size: 4,
        dtype: 10,
        itemsize: 4,
        flags: 7,
    }
}

fn seen(pointer: u64, snapshot: Option<Vec<u8>>) -> SeenBuffer {
    SeenBuffer {
        pointer,
        length: 16,
        snapshot,
        changed: false,
    }
}

/// A launch that reads and writes the buffers at these positions of the recording, from slot 0 up.
fn launch(reads: &[usize], writes: &[usize]) -> Launch {
    let all = reads
        .iter()
        .map(|buffer| (*buffer, false))
        .chain(writes.iter().map(|buffer| (*buffer, true)));
    Launch {
        kernel: 0,
        name: "kernel".to_owned(),
        bindings: (0u8..)
            .zip(all)
            .map(|(slot, (buffer, writes))| Binding {
                slot,
                buffer,
                offset: 0,
                writes,
            })
            .collect(),
        inline: vec![(20, 7i32.to_le_bytes().to_vec())],
        threadgroup: Vec::new(),
        dispatch: Dispatch::Threads([4, 1, 1]),
        group: [4, 1, 1],
        barrier_before: false,
    }
}

fn recording(buffers: Vec<SeenBuffer>, launches: Vec<Launch>) -> Recording {
    Recording {
        launches,
        buffers,
        ..Recording::default()
    }
}

fn program(recording: &Recording) -> Result<Program, Refusal> {
    build(
        recording,
        &Request {
            name: "test",
            inputs: vec![array(INPUT, 0)],
            outputs: vec![array(OUTPUT, 0)],
            pin_slot: &|pointer| (pointer == WEIGHT).then_some(3),
        },
    )
}

fn code(recording: &Recording) -> &'static str {
    program(recording)
        .expect_err("the recording is refused")
        .code
}

#[test]
fn every_buffer_gets_its_role() {
    let constant = vec![1; 16];
    let recorded = recording(
        vec![
            seen(INPUT, None),
            seen(WEIGHT, None),
            seen(OTHER, None),
            seen(OTHER + 1, Some(constant.clone())),
            seen(OUTPUT, None),
        ],
        vec![launch(&[0, 1], &[2]), launch(&[2, 3], &[4])],
    );
    let program = program(&recorded).expect("a program");
    let roles: Vec<&Role> = program.buffers.iter().map(|buffer| &buffer.role).collect();
    assert_eq!(
        roles,
        [
            &Role::Input { index: 0 },
            &Role::Pinned { slot: 3 },
            &Role::Work { start: None },
            &Role::Const(constant),
            &Role::Output { start: None },
        ]
    );
    assert_eq!(program.outputs[0].buffer, Some(4));
}

#[test]
fn an_input_may_be_written_as_a_donated_bank() {
    let recorded = recording(
        vec![seen(INPUT, None), seen(OUTPUT, None)],
        vec![launch(&[0], &[0, 1])],
    );
    let program = program(&recorded).expect("a donated input is allowed");
    assert_eq!(program.buffers[0].role, Role::Input { index: 0 });
    assert!(program.clobbers_inputs());
    assert_eq!(program.clobbered_inputs(), [0]);
}

#[test]
fn an_output_may_alias_a_written_input() {
    let recorded = recording(
        vec![seen(INPUT, None), seen(OTHER, None)],
        vec![launch(&[0], &[0]), launch(&[0], &[1])],
    );
    let request = Request {
        name: "test",
        inputs: vec![array(INPUT, 0)],
        outputs: vec![array(INPUT, 0)],
        pin_slot: &|pointer| (pointer == WEIGHT).then_some(3),
    };
    let program = build(&recorded, &request).expect("an aliased output is allowed");
    assert_eq!(program.outputs[0].input, Some(0));
    assert_eq!(program.outputs[0].buffer, Some(0));
    assert!(program.clobbers_inputs());
}

#[test]
fn a_program_never_writes_a_pinned_weight() {
    let buffers = || vec![seen(INPUT, None), seen(WEIGHT, None), seen(OUTPUT, None)];
    assert_eq!(
        code(&recording(buffers(), vec![launch(&[0], &[1, 2])])),
        "pinned_written"
    );
}

/// A replay binds each input on its own, so it could not tell which of two to bind.
#[test]
fn an_input_shares_its_buffer_with_nothing() {
    let refused = |inputs: Vec<ArrayPlace>| {
        let recorded = recording(
            vec![seen(INPUT, None), seen(OUTPUT, None)],
            vec![launch(&[0], &[1])],
        );
        let request = Request {
            name: "test",
            inputs,
            outputs: vec![array(OUTPUT, 0)],
            pin_slot: &|pointer| (pointer == WEIGHT).then_some(3),
        };
        build(&recorded, &request)
            .expect_err("a shared buffer is refused")
            .code
    };
    assert_eq!(
        refused(vec![array(INPUT, 0), array(INPUT, 16)]),
        "shared_input"
    );
    assert_eq!(refused(vec![array(WEIGHT, 0)]), "shared_input");
}

#[test]
fn a_large_or_changing_buffer_has_to_be_declared() {
    let large = vec![seen(OTHER, None), seen(OUTPUT, None)];
    assert_eq!(
        code(&recording(large, vec![launch(&[0], &[1])])),
        "undeclared_external"
    );
    let changing = SeenBuffer {
        changed: true,
        ..seen(OTHER, Some(vec![1; 16]))
    };
    assert_eq!(
        code(&recording(
            vec![changing, seen(OUTPUT, None)],
            vec![launch(&[0], &[1])]
        )),
        "const_changed"
    );
}

#[test]
fn a_launch_the_engine_cannot_describe_is_refused() {
    let faulty = |fault: Fault| Recording {
        faults: vec![(0, fault)],
        ..recording(
            vec![seen(INPUT, None), seen(OUTPUT, None)],
            vec![launch(&[0], &[1])],
        )
    };
    assert_eq!(code(&faulty(Fault::UnknownKernel)), "unknown_kernel");
    assert_eq!(
        code(&faulty(Fault::Kernel("texture".to_owned()))),
        "kernel_unsupported"
    );
    assert_eq!(code(&faulty(Fault::Unbound(vec![2]))), "unbound_argument");
}

#[test]
fn work_on_the_cpu_is_refused() {
    let mut bridge = launch(&[0], &[1]);
    bridge.name = "fence_wait".to_owned();
    assert_eq!(
        code(&recording(
            vec![seen(INPUT, None), seen(OUTPUT, None)],
            vec![bridge]
        )),
        "cpu_primitive"
    );
}

#[test]
fn an_output_nothing_computed_is_refused() {
    let recorded = recording(
        vec![seen(INPUT, None), seen(OTHER, None)],
        vec![launch(&[0], &[1])],
    );
    assert_eq!(code(&recorded), "output_not_computed");
}

/// MLX hands a one-use constant's memory to a later output: reads before the first write see the constant.
#[test]
fn a_constant_recycled_as_an_output_keeps_its_bytes() {
    let bytes = vec![9; 16];
    let recorded = recording(
        vec![
            seen(INPUT, None),
            seen(OUTPUT, Some(bytes.clone())),
            seen(OTHER, None),
        ],
        vec![launch(&[0, 1], &[2]), launch(&[2], &[1])],
    );
    let program = program(&recorded).expect("a program");
    let constant = program.launches[0].bindings[1].buffer;
    let output = program.launches[1].bindings[1].buffer;
    assert_eq!(program.buffers[constant].role, Role::Const(bytes.clone()));
    assert_eq!(
        program.buffers[output].role,
        Role::Output { start: Some(bytes) }
    );
    assert_eq!(program.outputs[0].buffer, Some(output));
}

/// A launch that reads and writes the recycled memory at once could depend on the old bytes.
#[test]
fn an_output_updated_from_undeclared_state_is_refused() {
    let recorded = recording(
        vec![seen(INPUT, None), seen(OUTPUT, Some(vec![9; 16]))],
        vec![launch(&[0, 1], &[1])],
    );
    assert_eq!(code(&recorded), "undeclared_state");
}

#[test]
fn a_difference_names_the_launch_and_the_values() {
    let buffers = || vec![seen(INPUT, None), seen(OUTPUT, None)];
    let base = launch(&[0], &[1]);
    let mut moved = base.clone();
    moved.inline = vec![(20, 9i32.to_le_bytes().to_vec())];
    moved.bindings[0].offset = 8;
    let left = program(&recording(buffers(), vec![base])).expect("a program");
    let right = program(&recording(buffers(), vec![moved])).expect("a program");
    let found: Vec<String> = differences(&left, &right)
        .into_iter()
        .map(|one| one.what)
        .collect();
    assert_eq!(
        found,
        [
            "argument 20: [7] and [9]",
            "argument 0: input 0+0 and input 0+8"
        ]
    );
    assert!(differences(&left, &left).is_empty());
}

/// Which buffer a temporary lands in is the allocator's choice, not a difference.
#[test]
fn working_memory_is_compared_by_what_wrote_it() {
    let two = |first: usize, second: usize| {
        recording(
            vec![
                seen(INPUT, None),
                seen(OTHER, None),
                seen(OTHER + 1, None),
                seen(OUTPUT, None),
            ],
            vec![
                launch(&[0], &[first]),
                launch(&[0], &[second]),
                launch(&[first, second], &[3]),
            ],
        )
    };
    let left = program(&two(1, 2)).expect("a program");
    let right = program(&two(2, 1)).expect("a program");
    assert!(differences(&left, &right).is_empty());
    let mut swapped = two(1, 2);
    swapped.launches[2] = launch(&[2, 1], &[3]);
    assert_eq!(
        differences(&left, &program(&swapped).expect("a program")).len(),
        2
    );
}
