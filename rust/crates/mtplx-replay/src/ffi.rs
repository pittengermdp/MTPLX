//! `native/bridge.h`, struct for struct.

use std::ffi::{c_char, c_void};

pub const MAX_DIMS: usize = 8;
pub const MAX_SLOTS: usize = 31;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplayArray {
    pub pointer: u64,
    pub offset: i64,
    pub data_size: u64,
    pub strides: [i64; MAX_DIMS],
    pub shape: [i32; MAX_DIMS],
    pub ndim: i32,
    pub dtype: i32,
    pub itemsize: i32,
    pub flags: i32,
    pub buffer: i32,
    pub input: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReplayStep {
    pub grid: [u64; 3],
    pub group: [u64; 3],
    pub indirect_offset: u64,
    pub indirect_buffer: i32,
    pub kernel: i32,
    pub slots_pos: u32,
    pub slots_len: u32,
    pub tg_pos: u32,
    pub tg_len: u32,
    pub threads: u8,
    pub barrier_before: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplaySlot {
    pub offset: u64,
    pub buffer: u32,
    pub bytes_pos: u32,
    pub bytes_len: u32,
    pub index: u8,
    pub kind: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReplayThreadgroup {
    pub length: u64,
    pub index: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReplayTraceBuffer {
    pub pointer: u64,
    pub length: u64,
    pub snapshot: *const u8,
    pub snapshot_len: u64,
    pub changed: u8,
}

#[repr(C)]
pub struct ReplayTraceView {
    pub steps: *const ReplayStep,
    pub steps_len: usize,
    pub slots: *const ReplaySlot,
    pub slots_len: usize,
    pub tg: *const ReplayThreadgroup,
    pub tg_len: usize,
    pub bytes: *const u8,
    pub bytes_len: usize,
    pub buffers: *const ReplayTraceBuffer,
    pub buffers_len: usize,
    pub unsupported: *const c_char,
}

#[repr(C)]
pub struct ReplayKernel {
    pub name: *const c_char,
    pub problem: *const c_char,
    pub reflected: u8,
    pub kind: [u8; MAX_SLOTS],
    pub access: [u8; MAX_SLOTS],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ReplayBuffer {
    pub nbytes: u64,
    pub data: *const u8,
    pub data_len: u64,
    pub array: *const c_void,
    pub role: u8,
}

#[repr(C)]
pub struct ReplaySpec {
    pub name: *const c_char,
    pub buffers: *const ReplayBuffer,
    pub buffers_len: usize,
    pub steps: *const ReplayStep,
    pub steps_len: usize,
    pub slots: *const ReplaySlot,
    pub slots_len: usize,
    pub tg: *const ReplayThreadgroup,
    pub tg_len: usize,
    pub bytes: *const u8,
    pub bytes_len: usize,
    pub inputs: *const ReplayArray,
    pub inputs_len: usize,
    pub outputs: *const ReplayArray,
    pub outputs_len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ReplayProfileStep {
    pub kernel: i32,
    pub gpu_ns: u64,
    pub wall_ns: u64,
}

/// The native executor's counters and timings for its last completed run.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayRunStats {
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

pub const ROLE_INPUT: u8 = 0;
pub const ROLE_OUTPUT: u8 = 1;
pub const ROLE_PINNED: u8 = 2;
pub const ROLE_CONST: u8 = 3;
pub const ROLE_WORK: u8 = 4;

unsafe extern "C" {
    pub fn replay_message_free(message: *mut c_char);
    pub fn replay_install() -> *mut c_char;

    pub fn replay_held_new() -> *mut c_void;
    pub fn replay_held_free(held: *mut c_void);
    pub fn replay_describe(
        array: *const c_void,
        held: *mut c_void,
        out: *mut ReplayArray,
    ) -> *mut c_char;

    pub fn replay_record_begin(label: *const c_char) -> *mut c_char;
    pub fn replay_record_end(out: *mut *mut c_void) -> *mut c_char;
    pub fn replay_trace_free(trace: *mut c_void);
    pub fn replay_trace_view(trace: *const c_void, out: *mut ReplayTraceView);
    pub fn replay_kernel(handle: i32, out: *mut ReplayKernel) -> bool;

    pub fn replay_seal(spec: *const ReplaySpec, out: *mut *mut c_void) -> *mut c_char;
    pub fn replay_program_free(program: *mut c_void);
    pub fn replay_program_runs(program: *const c_void) -> u64;
    pub fn replay_program_work_bytes(program: *const c_void) -> u64;
    pub fn replay_apply(
        program: *const c_void,
        inputs: *const *const c_void,
        inputs_len: usize,
        stream: *const c_void,
        outputs: *mut *mut c_void,
        outputs_len: usize,
    ) -> *mut c_char;

    pub fn replay_native_seal(spec: *const ReplaySpec, out: *mut *mut c_void) -> *mut c_char;
    pub fn replay_native_program_free(program: *mut c_void);
    pub fn replay_native_program_runs(program: *const c_void) -> u64;
    pub fn replay_native_program_work_bytes(program: *const c_void) -> u64;
    pub fn replay_native_last_profile_count(program: *const c_void) -> u64;
    pub fn replay_native_last_profile(
        program: *const c_void,
        steps: *mut ReplayProfileStep,
        count: usize,
    );
    pub fn replay_native_apply(
        program: *const c_void,
        inputs: *const *const c_void,
        inputs_len: usize,
        stream: *const c_void,
        outputs: *mut *mut c_void,
        outputs_len: usize,
    ) -> *mut c_char;

    pub fn replay_native_submit(
        program: *const c_void,
        inputs: *const *const c_void,
        inputs_len: usize,
        stream: *const c_void,
    ) -> *mut c_char;
    pub fn replay_native_collect(
        program: *const c_void,
        outputs: *mut *mut c_void,
        outputs_len: usize,
        timeout_ns: u64,
        status: *mut i32,
    ) -> *mut c_char;
    pub fn replay_native_give_up(program: *const c_void);
    pub fn replay_native_in_flight(program: *const c_void) -> bool;
    pub fn replay_native_last_stats(program: *const c_void, out: *mut ReplayRunStats);
}
