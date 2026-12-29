// The native engine's sealed-program executor behind a C surface.
//
// bridge.mm replays a program as one MLX primitive.  This translation unit
// instead seals the same program into the native engine and runs it there, so
// a replay uses the executor the Python runtime's whole-round replay uses.

#import "bridge.h"

#import "engine.h"
#import "executor.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace mtplx_engine;
namespace mx = mlx::core;

char* message(const std::string& text) {
  return text.empty() ? nullptr
                      : strdup(("native replay: " + text).c_str());
}

template <typename Body>
char* guarded(Body body) {
  try {
    @autoreleasepool {
      return message(body());
    }
  } catch (const std::exception& error) {
    return message(std::string("exception: ") + error.what());
  } catch (...) {
    return message("unknown exception");
  }
}

const mx::array& as_array(const void* context) {
  return *static_cast<const mx::array*>(context);
}

const mx::Dtype& dtype_at(int code) {
  static const mx::Dtype all[] = {
      mx::bool_,   mx::uint8,   mx::uint16,   mx::uint32,  mx::uint64,
      mx::int8,    mx::int16,   mx::int32,    mx::int64,   mx::float16,
      mx::float32, mx::float64, mx::bfloat16, mx::complex64,
  };
  if (code < 0 || code >= static_cast<int>(sizeof(all) / sizeof(all[0]))) {
    throw std::runtime_error("unknown dtype");
  }
  return all[code];
}

Engine& native_engine() {
  static Engine* engine = []() -> Engine* {
    auto made = std::make_unique<Engine>();
    std::string error = made->init();
    if (!error.empty()) {
      throw std::runtime_error("engine init: " + error);
    }
    return made.release();
  }();
  return *engine;
}

struct NativeProgram {
  std::shared_ptr<Program> program;
  std::string model_id;

  ~NativeProgram() {
    program.reset();
    native_engine().retire_model_pins(model_id);
  }
};

ArraySpec array_spec(const ReplayArray& from, bool output) {
  if (from.ndim < 0 || from.ndim > kReplayMaxDims) {
    throw std::runtime_error("array dimension count");
  }
  ArraySpec out;
  out.buffer = from.buffer;
  out.offset = from.offset;
  for (int i = 0; i < from.ndim; ++i) {
    out.shape.push_back(from.shape[i]);
    out.strides.push_back(from.strides[i]);
  }
  out.dtype = dtype_at(from.dtype);
  out.data_size = from.data_size;
  out.flags = static_cast<uint8_t>(from.flags);
  out.alias_input = output ? from.input : -1;
  return out;
}

std::vector<uint8_t> bytes_of(const uint8_t* data, uint64_t len) {
  return data == nullptr ? std::vector<uint8_t>{}
                         : std::vector<uint8_t>(data, data + len);
}

std::string build_spec(
    const ReplaySpec& in, ProgramSpec* out, Engine& engine,
    const std::string& model_id) {
  out->name = in.name == nullptr ? "" : in.name;
  const size_t buffers = in.buffers_len;
  std::vector<int> input_of(buffers, -1);
  std::vector<int> output_of(buffers, -1);
  std::vector<bool> written(buffers, false);

  for (size_t i = 0; i < in.inputs_len; ++i) {
    const int b = in.inputs[i].buffer;
    if (b >= 0 && static_cast<size_t>(b) < buffers && input_of[(size_t)b] < 0) {
      input_of[(size_t)b] = static_cast<int>(i);
    }
  }
  for (size_t i = 0; i < in.outputs_len; ++i) {
    const int b = in.outputs[i].buffer;
    if (b >= 0 && static_cast<size_t>(b) < buffers && output_of[(size_t)b] < 0) {
      output_of[(size_t)b] = static_cast<int>(i);
    }
  }
  for (size_t s = 0; s < in.steps_len; ++s) {
    const ReplayStep& step = in.steps[s];
    const KernelInfo* kernel = kernel_by_id(step.kernel);
    if (kernel == nullptr) {
      continue;
    }
    if (step.slots_pos > in.slots_len ||
        step.slots_len > in.slots_len - step.slots_pos) {
      return "step slots out of bounds";
    }
    for (size_t k = 0; k < step.slots_len; ++k) {
      const ReplaySlot& slot = in.slots[step.slots_pos + k];
      if (slot.kind == 1 && slot.buffer < buffers &&
          slot.index < kReplayMaxSlots &&
          kernel->access[slot.index] != 'r') {
        written[slot.buffer] = true;
      }
    }
  }

  for (size_t b = 0; b < buffers; ++b) {
    const ReplayBuffer& from = in.buffers[b];
    BufferSpec buffer;
    buffer.nbytes = from.nbytes;
    buffer.data = bytes_of(from.data, from.data_len);
    switch (from.role) {
      case kReplayInput:
        buffer.role = Role::Input;
        buffer.index = input_of[b];
        buffer.clobbered = written[b];
        break;
      case kReplayOutput:
        buffer.role = Role::Output;
        buffer.index = output_of[b];
        break;
      case kReplayPinned:
        if (from.array == nullptr) {
          return "pinned buffer without an array";
        }
        buffer.role = Role::Pinned;
        buffer.index = engine.pin_for_model(model_id, as_array(from.array));
        break;
      case kReplayConst:
        buffer.role = Role::Const;
        break;
      case kReplayWork:
        buffer.role = from.data == nullptr ? Role::Temp : Role::Seed;
        break;
      default:
        return "unknown buffer role";
    }
    out->buffers.push_back(std::move(buffer));
  }

  for (size_t i = 0; i < in.inputs_len; ++i) {
    out->inputs.push_back(array_spec(in.inputs[i], false));
  }
  for (size_t i = 0; i < in.outputs_len; ++i) {
    out->outputs.push_back(array_spec(in.outputs[i], true));
  }

  out->steps.reserve(in.steps_len);
  for (size_t s = 0; s < in.steps_len; ++s) {
    const ReplayStep& from = in.steps[s];
    const KernelInfo* kernel = kernel_by_id(from.kernel);
    StepSpec step;
    step.kernel = from.kernel;
    step.threads = from.threads != 0;
    step.indirect_buffer = from.indirect_buffer;
    step.indirect_offset = from.indirect_offset;
    step.barrier_before = from.barrier_before != 0;
    for (int k = 0; k < 3; ++k) {
      step.grid[k] = from.grid[k];
      step.group[k] = from.group[k];
    }
    if (from.slots_pos > in.slots_len ||
        from.slots_len > in.slots_len - from.slots_pos) {
      return "step slots out of bounds";
    }
    for (size_t k = 0; k < from.slots_len; ++k) {
      const ReplaySlot& slot = in.slots[from.slots_pos + k];
      switch (slot.kind) {
        case 1: {
          if (slot.buffer >= buffers) {
            return "binding outside the buffer list";
          }
          const bool can_write =
              kernel != nullptr && slot.index < kReplayMaxSlots &&
              kernel->access[slot.index] != 'r';
          step.bindings.emplace_back(static_cast<int>(slot.index),
                                     static_cast<int>(slot.buffer), slot.offset,
                                     can_write);
          break;
        }
        case 2: {
          if (slot.bytes_pos > in.bytes_len ||
              slot.bytes_len > in.bytes_len - slot.bytes_pos) {
            return "inline bytes out of bounds";
          }
          const uint8_t* first = in.bytes + slot.bytes_pos;
          step.inline_bytes.emplace_back(
              static_cast<int>(slot.index),
              std::vector<uint8_t>(first, first + slot.bytes_len));
          break;
        }
        default:
          return "unknown binding kind";
      }
    }
    if (from.tg_pos > in.tg_len || from.tg_len > in.tg_len - from.tg_pos) {
      return "threadgroup table out of bounds";
    }
    for (size_t k = 0; k < from.tg_len; ++k) {
      const ReplayThreadgroup& group = in.tg[from.tg_pos + k];
      step.tg_memory.emplace_back(static_cast<int>(group.index), group.length);
    }
    out->steps.push_back(std::move(step));
  }
  return "";
}

int env_number(const char* name, int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return fallback;
  }
  char* end = nullptr;
  long parsed = std::strtol(value, &end, 10);
  return end != value ? static_cast<int>(parsed) : fallback;
}

bool env_switched(const char* name, bool fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return fallback;
  }
  return !(std::strcmp(value, "0") == 0 || std::strcmp(value, "false") == 0 ||
           std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0);
}

int env_name(const char* name, const char* const* names, int count,
             int fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return fallback;
  }
  for (int i = 0; i < count; ++i) {
    if (std::strcmp(value, names[i]) == 0) {
      return i;
    }
  }
  return env_number(name, fallback);
}

RunOptions default_options() {
  static const char* const dispatches[] = {"concurrent", "serial", "hybrid"};
  static const char* const barriers[] = {"recorded", "minimal", "named", "none",
                                         "passes"};
  RunOptions options;
  options.dispatch = env_name("MTPLX_RS_REPLAY_DISPATCH", dispatches, 3, kHybrid);
  options.barriers = env_name("MTPLX_RS_REPLAY_BARRIERS", barriers, 5, kMinimal);
  options.min_run = env_number("MTPLX_RS_REPLAY_MIN_RUN", 4);
  options.split = env_number("MTPLX_RS_REPLAY_SPLIT", 256);
  options.encode_early = env_switched("MTPLX_RS_REPLAY_ENCODE_EARLY", false);
  options.copy_inline = env_switched("MTPLX_RS_REPLAY_COPY_INLINE", false);
  options.profile = env_switched("MTPLX_RS_REPLAY_PROFILE", false);
  return options;
}

}  // namespace

extern "C" {

char* replay_native_seal(const ReplaySpec* spec, void** out) {
  return guarded([&]() -> std::string {
    if (spec == nullptr || out == nullptr) {
      return "missing spec";
    }
    Engine& engine = native_engine();
    static std::atomic<uint64_t> next{0};
    std::string model_id =
        "rust-replay-" +
        std::to_string(next.fetch_add(1, std::memory_order_relaxed));
    ProgramSpec made;
    std::string problem = build_spec(*spec, &made, engine, model_id);
    if (!problem.empty()) {
      engine.retire_model_pins(model_id);
      return problem;
    }
    std::string error;
    std::shared_ptr<Program> program = engine.seal(std::move(made), &error);
    if (!program) {
      engine.retire_model_pins(model_id);
      return "seal: " + error;
    }
    std::unique_ptr<NativeProgram> handle(new NativeProgram);
    handle->program = std::move(program);
    handle->model_id = std::move(model_id);
    *out = handle.release();
    return "";
  });
}

void replay_native_program_free(void* program) {
  @autoreleasepool {
    delete static_cast<NativeProgram*>(program);
  }
}

uint64_t replay_native_program_runs(const void* program) {
  if (program == nullptr) {
    return 0;
  }
  return static_cast<const NativeProgram*>(program)->program->runs;
}

uint64_t replay_native_program_work_bytes(const void* program) {
  if (program == nullptr) {
    return 0;
  }
  return static_cast<const NativeProgram*>(program)->program->temp_bytes;
}

uint64_t replay_native_last_profile_count(const void* program) {
  (void)program;
  return native_engine().last_profile().size();
}

void replay_native_last_profile(
    const void* program, ReplayProfileStep* steps, size_t count) {
  (void)program;
  const std::vector<StepTime>& profile = native_engine().last_profile();
  const size_t written = std::min(count, profile.size());
  for (size_t i = 0; i < written; ++i) {
    steps[i].kernel = profile[i].kernel;
    steps[i].gpu_ns = profile[i].gpu_ns;
    steps[i].wall_ns = profile[i].wall_ns;
  }
}

char* replay_native_apply(
    const void* program, const void* const* inputs, size_t inputs_len,
    const void* stream, void** outputs, size_t outputs_len) {
  (void)stream;
  return guarded([&]() -> std::string {
    if (program == nullptr) {
      return "missing program";
    }
    NativeProgram& handle = *static_cast<NativeProgram*>(
        const_cast<void*>(program));
    Program& sealed = *handle.program;
    if (inputs_len != sealed.inputs.size()) {
      return "input count";
    }
    if (outputs_len != sealed.outputs.size()) {
      return "output count";
    }
    std::vector<const mx::array*> given;
    given.reserve(inputs_len);
    for (size_t i = 0; i < inputs_len; ++i) {
      given.push_back(&as_array(inputs[i]));
    }
    std::vector<mx::array> made;
    made.reserve(outputs_len);
    std::string reason =
        native_engine().run(sealed, given, &made, default_options());
    if (!reason.empty()) {
      return reason;
    }
    if (made.size() != outputs_len) {
      return "output count";
    }
    std::vector<std::unique_ptr<mx::array>> holders;
    holders.reserve(outputs_len);
    for (mx::array& one : made) {
      holders.push_back(std::make_unique<mx::array>(std::move(one)));
    }
    for (size_t i = 0; i < outputs_len; ++i) {
      outputs[i] = holders[i].release();
    }
    return "";
  });
}

char* replay_native_submit(
    const void* program, const void* const* inputs, size_t inputs_len,
    const void* stream) {
  (void)stream;
  return guarded([&]() -> std::string {
    if (program == nullptr) {
      return "missing program";
    }
    NativeProgram& handle = *static_cast<NativeProgram*>(
        const_cast<void*>(program));
    Program& sealed = *handle.program;
    if (inputs_len != sealed.inputs.size()) {
      return "input count";
    }
    std::vector<const mx::array*> given;
    given.reserve(inputs_len);
    for (size_t i = 0; i < inputs_len; ++i) {
      given.push_back(&as_array(inputs[i]));
    }
    return native_engine().submit(handle.program, given, default_options());
  });
}

char* replay_native_collect(
    const void* program, void** outputs, size_t outputs_len,
    uint64_t timeout_ns, int32_t* status) {
  return guarded([&]() -> std::string {
    if (status != nullptr) {
      *status = 2;
    }
    if (program == nullptr) {
      return "missing program";
    }
    NativeProgram& handle = *static_cast<NativeProgram*>(
        const_cast<void*>(program));
    Program& sealed = *handle.program;
    if (outputs_len != sealed.outputs.size()) {
      return "output count";
    }
    std::vector<mx::array> made;
    made.reserve(outputs_len);
    std::string reason = native_engine().collect(&made, timeout_ns);
    if (reason == "pending") {
      if (status != nullptr) {
        *status = 1;
      }
      return "";
    }
    if (!reason.empty()) {
      return reason;
    }
    if (made.size() != outputs_len) {
      return "output count";
    }
    std::vector<std::unique_ptr<mx::array>> holders;
    holders.reserve(outputs_len);
    for (mx::array& one : made) {
      holders.push_back(std::make_unique<mx::array>(std::move(one)));
    }
    for (size_t i = 0; i < outputs_len; ++i) {
      outputs[i] = holders[i].release();
    }
    if (status != nullptr) {
      *status = 0;
    }
    return "";
  });
}

void replay_native_give_up(const void* program) {
  (void)program;
  native_engine().give_up();
}

bool replay_native_in_flight(const void* program) {
  (void)program;
  return native_engine().in_flight();
}

void replay_native_last_stats(const void* program, ReplayRunStats* out) {
  (void)program;
  if (out == nullptr) {
    return;
  }
  const RunStats& stats = native_engine().last();
  out->launches = stats.launches;
  out->command_buffers = stats.command_buffers;
  out->encode_ns = stats.encode_ns;
  out->gpu_ns = stats.gpu_ns;
  out->wall_ns = stats.wall_ns;
  out->prepare_ns = stats.prepare_ns;
  out->cpu_ns = stats.cpu_ns;
  out->wait_ns = stats.wait_ns;
  out->binds = stats.binds;
  out->binds_skipped = stats.binds_skipped;
  out->passes = stats.passes;
  out->barriers = stats.barriers;
}

}  // extern "C"
