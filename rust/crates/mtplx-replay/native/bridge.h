// The C surface under this crate: the native engine's recorder, and a sealed program as one MLX operation.  Every
// decision about a recording is made in Rust (src/builder.rs); nothing here judges.
//
// Every function that can fail returns null on success and otherwise a message the caller frees with
// replay_message_free.  Nothing throws across this boundary.  src/ffi.rs mirrors each struct.

#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

constexpr int32_t kReplayMaxDims = 8;
constexpr int32_t kReplayMaxSlots = 31;

struct ReplayArray {
  uint64_t pointer;  // address of the Metal buffer, 0 for an empty array
  int64_t offset;  // bytes
  uint64_t data_size;  // elements
  int64_t strides[kReplayMaxDims];
  int32_t shape[kReplayMaxDims];
  int32_t ndim;
  int32_t dtype;
  int32_t itemsize;
  int32_t flags;  // 1 contiguous, 2 row contiguous, 4 column contiguous
  int32_t buffer;  // seal only: position in the program's buffer list, or -1
  int32_t input;  // seal only, outputs: the input whose data this one shares, or -1
};

struct ReplayStep {
  uint64_t grid[3];
  uint64_t group[3];
  uint64_t indirect_offset;
  int32_t indirect_buffer;  // -1: a direct grid
  int32_t kernel;
  uint32_t slots_pos, slots_len;
  uint32_t tg_pos, tg_len;
  uint8_t threads;
  uint8_t barrier_before;
};

struct ReplaySlot {
  uint64_t offset;
  uint32_t buffer;
  uint32_t bytes_pos, bytes_len;
  uint8_t index;
  uint8_t kind;  // 1 buffer, 2 inline bytes
};

struct ReplayThreadgroup {
  uint64_t length;
  uint32_t index;
};

struct ReplayTraceBuffer {
  uint64_t pointer;
  uint64_t length;
  const uint8_t* snapshot;  // null: too large to have been copied
  uint64_t snapshot_len;
  uint8_t changed;
};

struct ReplayTraceView {
  const ReplayStep* steps;
  size_t steps_len;
  const ReplaySlot* slots;
  size_t slots_len;
  const ReplayThreadgroup* tg;
  size_t tg_len;
  const uint8_t* bytes;
  size_t bytes_len;
  const ReplayTraceBuffer* buffers;
  size_t buffers_len;
  const char* unsupported;  // "" when every call can be replayed
};

struct ReplayKernel {
  const char* name;
  const char* problem;
  uint8_t reflected;
  uint8_t kind[kReplayMaxSlots];  // 0 unused, 1 buffer, 2 threadgroup memory
  uint8_t access[kReplayMaxSlots];  // 'r' or 'w' for kind 1
};

enum ReplayRole : uint8_t {
  kReplayInput = 0,
  kReplayOutput = 1,
  kReplayPinned = 2,
  kReplayConst = 3,
  kReplayWork = 4,  // working memory, starting with `data` when there is any
};

struct ReplayBuffer {
  uint64_t nbytes;
  const uint8_t* data;  // constants, and the first bytes of outputs and working memory
  uint64_t data_len;
  const void* array;  // pinned: the array to bind
  uint8_t role;
};

struct ReplaySpec {
  const char* name;
  const ReplayBuffer* buffers;
  size_t buffers_len;
  const ReplayStep* steps;
  size_t steps_len;
  const ReplaySlot* slots;
  size_t slots_len;
  const ReplayThreadgroup* tg;
  size_t tg_len;
  const uint8_t* bytes;
  size_t bytes_len;
  const ReplayArray* inputs;
  size_t inputs_len;
  const ReplayArray* outputs;
  size_t outputs_len;
};

struct ReplayProfileStep {
  int32_t kernel;
  uint64_t gpu_ns;
  uint64_t wall_ns;
};

struct ReplayRunStats {
  uint64_t launches;
  uint64_t command_buffers;
  uint64_t encode_ns;
  uint64_t gpu_ns;
  uint64_t wall_ns;
  uint64_t prepare_ns;
  uint64_t cpu_ns;
  uint64_t wait_ns;
  uint64_t binds;
  uint64_t binds_skipped;
  uint64_t passes;
  uint64_t barriers;
};

void replay_message_free(char* message);

// Hooks MLX's Metal encoder for the life of the process.  Safe to call again.
char* replay_install();

// Buffers kept alive so that no address seen while recording is reused by another one.
void* replay_held_new();
void replay_held_free(void* held);
char* replay_describe(const void* array, void* held, ReplayArray* out);

char* replay_record_begin(const char* label);
char* replay_record_end(void** out);
void replay_trace_free(void* trace);
void replay_trace_view(const void* trace, ReplayTraceView* out);
bool replay_kernel(int32_t handle, ReplayKernel* out);

char* replay_seal(const ReplaySpec* spec, void** out);
void replay_program_free(void* program);
uint64_t replay_program_runs(const void* program);
uint64_t replay_program_work_bytes(const void* program);

// The same program sealed into the native executor and run there.  seal returns a handle to the native program;
// apply runs it to completion on the engine's queue (the stream is accepted for symmetry and is not used) and
// hands back the output arrays in the same form as replay_apply.
char* replay_native_seal(const ReplaySpec* spec, void** out);
void replay_native_program_free(void* program);
uint64_t replay_native_program_runs(const void* program);
uint64_t replay_native_program_work_bytes(const void* program);
uint64_t replay_native_last_profile_count(const void* program);
void replay_native_last_profile(const void* program, ReplayProfileStep* steps, size_t count);
char* replay_native_apply(
    const void* program,
    const void* const* inputs,
    size_t inputs_len,
    const void* stream,
    void** outputs,
    size_t outputs_len);

// Async form: submit commits the launches and returns; collect waits at most
// `timeout_ns` for completion.  `status` is 0 for outputs written, 1 for still
// pending, 2 for an error.  Only the native executor has a flight.
char* replay_native_submit(
    const void* program,
    const void* const* inputs,
    size_t inputs_len,
    const void* stream);
char* replay_native_collect(
    const void* program,
    void** outputs,
    size_t outputs_len,
    uint64_t timeout_ns,
    int32_t* status);
void replay_native_give_up(const void* program);
bool replay_native_in_flight(const void* program);
void replay_native_last_stats(const void* program, ReplayRunStats* out);

// The program's outputs as unevaluated MLX arrays over `inputs`: one operation in MLX's graph, which copies an input
// that does not lie in rows before its own launches.  `outputs` receives one new mlx_array context for each output, owned by
// the caller.
char* replay_apply(
    const void* program,
    const void* const* inputs,
    size_t inputs_len,
    const void* stream,
    void** outputs,
    size_t outputs_len);

}  // extern "C"
