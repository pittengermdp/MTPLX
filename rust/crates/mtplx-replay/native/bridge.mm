#import "bridge.h"

#import "engine.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

namespace {

using namespace mtplx_engine;
namespace mx = mlx::core;

using Encoder = __unsafe_unretained id<MTLComputeCommandEncoder>;
using Metal = __unsafe_unretained id<MTLBuffer>;

constexpr uint64_t kBusyLimitNs = 2'000'000'000ull;
// Buffers packed into one allocation start on this boundary, which is at least what MLX's own allocations get.
constexpr uint64_t kPlaceAlign = 256;

static_assert(kReplayMaxSlots == kMaxSlots);

// MLX's open compute encoder.  CommandEncoder keeps it private; an explicit instantiation may name a private
// member, and the symbol is one libmlx exports.
MTL::ComputeCommandEncoder* open_encoder(mx::metal::CommandEncoder& encoder);
template <auto Member>
struct Opener {
  friend MTL::ComputeCommandEncoder* open_encoder(mx::metal::CommandEncoder& encoder) {
    return (encoder.*Member)();
  }
};
template struct Opener<&mx::metal::CommandEncoder::get_command_encoder>;

Metal metal_buffer(const mx::array& array) {
  return (__bridge id<MTLBuffer>)const_cast<void*>(array.buffer().ptr());
}

uint8_t* host_bytes(const mx::array& array) {
  return static_cast<uint8_t*>(const_cast<mx::array&>(array).buffer().raw_ptr());
}

char* message(const std::string& text) {
  return text.empty() ? nullptr : strdup(text.c_str());
}

const mx::array& as_array(const void* context) {
  return *static_cast<const mx::array*>(context);
}

// Runs `body`, which returns "" or a message, and turns an exception into one.
template <typename Body>
char* guarded(Body body) {
  try {
    @autoreleasepool {
      return message(body());
    }
  } catch (const std::exception& error) {
    return message(std::string("exception: ") + error.what());
  } catch (...) {
    return message("exception");
  }
}

// ---------------------------------------------------------------- recording

struct Held {
  std::vector<id<MTLBuffer>> buffers;
};

struct TraceHandle {
  std::unique_ptr<Trace> trace;
  std::vector<ReplayStep> steps;
  std::vector<ReplaySlot> slots;
  std::vector<ReplayThreadgroup> tg;
  std::vector<ReplayTraceBuffer> buffers;
};

// ------------------------------------------------------------------ program

struct Layout {
  mx::Shape shape;
  mx::Strides strides;
  mx::Dtype dtype = mx::float32;
  mx::array::Flags flags;
  uint64_t data_size = 0;
  int64_t offset = 0;
  int buffer = -1;
  int input = -1;
};

struct Place {
  uint8_t role = 0;
  uint64_t nbytes = 0;
  uint64_t offset = 0;  // constants and working memory: where in their one allocation
  std::vector<uint8_t> data;  // the first bytes of outputs and working memory
};

struct Bind {
  uint32_t buffer;
  uint8_t slot;
  uint64_t offset;
};

struct Launch {
  __unsafe_unretained id<MTLComputePipelineState> pso;  // the kernel table keeps it for the life of the process
  uint32_t binds_pos, binds_len;
  uint32_t tg_pos, tg_len;
  int indirect_buffer;
  uint64_t indirect_offset;
  MTLSize grid;
  MTLSize group;
  bool threads;
  bool barrier;
};

struct Program {
  std::string name;
  std::vector<Place> places;
  std::vector<Launch> launches;
  std::vector<Bind> binds;
  std::vector<std::pair<uint8_t, uint64_t>> tg;
  std::vector<Layout> inputs;
  std::vector<Layout> outputs;
  // One buffer for the inline bytes and every constant, written once.
  std::optional<mx::array> constants;
  // By place: the weight bound there.  Holding the arrays keeps their buffers alive.
  std::vector<std::optional<mx::array>> pinned;
  uint64_t work_bytes = 0;
  std::atomic<uint64_t> runs{0};
};

mx::array bytes_array(uint64_t nbytes, mx::Deleter deleter) {
  const uint64_t length = std::max<uint64_t>(nbytes, kPlaceAlign);
  mx::array out(mx::Shape{}, mx::uint8, nullptr, {});
  out.set_data(mx::allocator::malloc(length), std::move(deleter));
  out.set_status(mx::array::Status::available);
  return out;
}

uint64_t aligned(uint64_t position) {
  return (position + kPlaceAlign - 1) / kPlaceAlign * kPlaceAlign;
}

Layout layout_of(const ReplayArray& array) {
  Layout out;
  out.shape = mx::Shape(array.shape, array.shape + array.ndim);
  out.strides = mx::Strides(array.strides, array.strides + array.ndim);
  out.dtype = mx::Dtype((mx::Dtype::Val)array.dtype, (uint8_t)array.itemsize);
  out.flags.contiguous = (array.flags & 1) != 0;
  out.flags.row_contiguous = (array.flags & 2) != 0;
  out.flags.col_contiguous = (array.flags & 4) != 0;
  out.data_size = array.data_size;
  out.offset = array.offset;
  out.buffer = array.buffer;
  out.input = array.input;
  return out;
}

// The recorded launches with every argument resolved to a place.  Constants are laid out in `store` as they come.
void flatten(const ReplaySpec& spec, Program* program, std::vector<uint8_t>* store) {
  const uint32_t inline_place = (uint32_t)program->places.size();
  Place inlined;
  inlined.role = kReplayConst;
  program->places.push_back(inlined);
  program->pinned.emplace_back();
  for (size_t s = 0; s < spec.steps_len; ++s) {
    const ReplayStep& step = spec.steps[s];
    const KernelInfo* kernel = kernel_by_id(step.kernel);
    if (kernel == nullptr || kernel->pso == nil) {
      throw std::runtime_error("unknown_kernel");
    }
    Launch launch;
    launch.pso = kernel->pso;
    launch.threads = step.threads != 0;
    launch.barrier = step.barrier_before != 0;
    launch.indirect_buffer = step.indirect_buffer;
    launch.indirect_offset = step.indirect_offset;
    launch.grid = MTLSizeMake(step.grid[0], step.grid[1], step.grid[2]);
    launch.group = MTLSizeMake(step.group[0], step.group[1], step.group[2]);
    launch.binds_pos = (uint32_t)program->binds.size();
    for (uint32_t k = 0; k < step.slots_len; ++k) {
      const ReplaySlot& slot = spec.slots[step.slots_pos + k];
      if (slot.kind == 1) {
        program->binds.push_back(Bind{slot.buffer, slot.index, slot.offset});
        continue;
      }
      program->binds.push_back(Bind{inline_place, slot.index, store->size()});
      const uint8_t* bytes = spec.bytes + slot.bytes_pos;
      store->insert(store->end(), bytes, bytes + slot.bytes_len);
      store->resize((store->size() + 15) / 16 * 16);
    }
    launch.binds_len = (uint32_t)program->binds.size() - launch.binds_pos;
    launch.tg_pos = (uint32_t)program->tg.size();
    for (uint32_t k = 0; k < step.tg_len; ++k) {
      const ReplayThreadgroup& tg = spec.tg[step.tg_pos + k];
      program->tg.emplace_back((uint8_t)tg.index, tg.length);
    }
    launch.tg_len = (uint32_t)program->tg.size() - launch.tg_pos;
    program->launches.push_back(launch);
  }
}

std::shared_ptr<Program> seal(const ReplaySpec& spec) {
  auto program = std::make_shared<Program>();
  program->name = spec.name;
  std::vector<uint8_t> store;
  for (size_t b = 0; b < spec.buffers_len; ++b) {
    const ReplayBuffer& from = spec.buffers[b];
    Place place;
    place.role = from.role;
    place.nbytes = from.nbytes;
    std::optional<mx::array> weight;
    switch (from.role) {
      case kReplayPinned:
        weight = as_array(from.array);
        break;
      case kReplayConst:
        store.resize(aligned(store.size()));
        place.offset = store.size();
        store.insert(store.end(), from.data, from.data + from.data_len);
        break;
      case kReplayWork:
        place.offset = program->work_bytes;
        program->work_bytes = aligned(program->work_bytes + from.nbytes);
        [[fallthrough]];
      case kReplayOutput:
        if (from.data != nullptr) {
          place.data.assign(from.data, from.data + from.data_len);
        }
        break;
      default:
        break;
    }
    program->places.push_back(std::move(place));
    program->pinned.push_back(std::move(weight));
  }
  store.resize(aligned(store.size()));
  flatten(spec, program.get(), &store);
  program->constants = bytes_array(store.size(), mx::allocator::free);
  std::memcpy(host_bytes(*program->constants), store.data(), store.size());
  for (size_t i = 0; i < spec.inputs_len; ++i) {
    program->inputs.push_back(layout_of(spec.inputs[i]));
  }
  for (size_t i = 0; i < spec.outputs_len; ++i) {
    program->outputs.push_back(layout_of(spec.outputs[i]));
  }
  return program;
}

// Encodes launches into MLX's open encoder through the methods the recorder's hooks replaced.
class RawEncoder {
 public:
  RawEncoder(Encoder encoder, const EncoderImps& imps) : encoder_(encoder), imps_(imps) {}

  void barrier() {
    using Call = void (*)(id, SEL, MTLBarrierScope);
    ((Call)imps_.barrier_scope)(encoder_, @selector(memoryBarrierWithScope:), MTLBarrierScopeBuffers);
  }

  void pipeline(__unsafe_unretained id<MTLComputePipelineState> pso) {
    if (pso == last_pso_) {
      return;
    }
    last_pso_ = pso;
    using Call = void (*)(id, SEL, id);
    ((Call)imps_.set_pipeline)(encoder_, @selector(setComputePipelineState:), pso);
  }

  void buffer(Metal buffer, uint64_t offset, uint8_t slot) {
    if (last_buffer_[slot] == buffer && last_offset_[slot] == offset) {
      return;
    }
    last_buffer_[slot] = buffer;
    last_offset_[slot] = offset;
    using Call = void (*)(id, SEL, id, NSUInteger, NSUInteger);
    ((Call)imps_.set_buffer)(encoder_, @selector(setBuffer:offset:atIndex:), buffer, offset, slot);
  }

  void threadgroup(uint64_t length, uint8_t slot) {
    using Call = void (*)(id, SEL, NSUInteger, NSUInteger);
    ((Call)imps_.set_tg_memory)(encoder_, @selector(setThreadgroupMemoryLength:atIndex:), length, slot);
  }

  void dispatch(const Launch& launch, Metal indirect, uint64_t indirect_offset) {
    if (indirect != nil) {
      using Call = void (*)(id, SEL, id, NSUInteger, MTLSize);
      ((Call)imps_.dispatch_indirect)(
          encoder_,
          @selector(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:),
          indirect, indirect_offset, launch.group);
      return;
    }
    using Call = void (*)(id, SEL, MTLSize, MTLSize);
    if (launch.threads) {
      ((Call)imps_.dispatch_threads)(
          encoder_, @selector(dispatchThreads:threadsPerThreadgroup:), launch.grid, launch.group);
    } else {
      ((Call)imps_.dispatch_groups)(
          encoder_, @selector(dispatchThreadgroups:threadsPerThreadgroup:), launch.grid, launch.group);
    }
  }

 private:
  Encoder encoder_;
  const EncoderImps& imps_;
  __unsafe_unretained id<MTLComputePipelineState> last_pso_ = nil;
  Metal last_buffer_[kMaxSlots] = {};
  uint64_t last_offset_[kMaxSlots] = {};
};

// A sealed program as one operation: MLX schedules it, orders it against its neighbours and keeps its inputs and
// outputs alive, as for any kernel of its own.
class Replay final : public mx::Primitive {
 public:
  Replay(mx::Stream stream, std::shared_ptr<Program> program)
      : mx::Primitive(stream), program_(std::move(program)) {}

  const char* name() const override {
    return "MtplxReplay";
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* replay = dynamic_cast<const Replay*>(&other);
    return replay != nullptr && replay->program_ == program_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>&) override {
    std::vector<mx::Shape> shapes;
    for (const Layout& out : program_->outputs) {
      shapes.push_back(out.shape);
    }
    return shapes;
  }

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::invalid_argument("[MtplxReplay] a replay runs on a Metal stream");
  }

  // Whether `array` is an output of a program that writes it row by row.
  static bool gives_rows(const mx::array& array) {
    if (!array.has_primitive()) {
      return false;
    }
    const auto* replay = dynamic_cast<const Replay*>(&array.primitive());
    if (replay == nullptr) {
      return false;
    }
    const std::vector<mx::array> all = array.outputs();
    const auto at = std::find_if(
        all.begin(), all.end(), [&](const mx::array& one) { return one.id() == array.id(); });
    return at != all.end() && replay->program_->outputs[(size_t)(at - all.begin())].flags.row_contiguous;
  }

  void eval_gpu(const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    if (recording_on_this_thread()) {
      // These launches go past the recorder's hooks: the recording would miss them.
      throw std::runtime_error("[MtplxReplay] a replay cannot run inside a recording");
    }
    Program& program = *program_;
    const size_t places = program.places.size();
    std::vector<Metal> table(places, nil);
    std::vector<int64_t> base(places, 0);
    bind_inputs(inputs, &table, &base);
    make_outputs(inputs, outputs, &table);

    // The working memory also keeps the program alive until the GPU is done: MLX holds a temporary until the
    // command buffer has completed.
    mx::array work = bytes_array(
        program.work_bytes, [keep = program_](mx::allocator::Buffer buffer) { mx::allocator::free(buffer); });
    for (size_t p = 0; p < places; ++p) {
      const Place& place = program.places[p];
      if (place.role == kReplayWork) {
        table[p] = metal_buffer(work);
        base[p] = (int64_t)place.offset;
        if (!place.data.empty()) {
          std::memcpy(host_bytes(work) + place.offset, place.data.data(), place.data.size());
        }
      } else if (place.role == kReplayConst) {
        table[p] = metal_buffer(*program.constants);
        base[p] = (int64_t)place.offset;
      } else if (place.role == kReplayPinned) {
        table[p] = metal_buffer(*program.pinned[p]);
      }
    }

    // Declaring inputs and outputs is what MLX orders by: a barrier now if an earlier launch of this encoder wrote
    // an input, a fence if an earlier encoder did, and a barrier before whoever reads an output.
    auto& encoder = mx::metal::get_command_encoder(stream());
    for (const mx::array& in : inputs) {
      if (in.buffer().ptr() != nullptr) {
        encoder.set_input_array(in, 0);
      }
    }
    for (mx::array& out : outputs) {
      if (out.buffer().ptr() != nullptr) {
        encoder.set_output_array(out, 0);
      }
    }
    encoder.maybeInsertBarrier();
    encode((__bridge id<MTLComputeCommandEncoder>)(void*)open_encoder(encoder), table, base);
    encoder.add_temporary(std::move(work));
    program.runs.fetch_add(1, std::memory_order_relaxed);
  }

 private:
  void bind_inputs(
      const std::vector<mx::array>& inputs, std::vector<Metal>* table, std::vector<int64_t>* base) const {
    for (size_t i = 0; i < inputs.size(); ++i) {
      const Layout& recorded = program_->inputs[i];
      const mx::array& in = inputs[i];
      // replay_apply lays every input out in rows, as the recorded one was.  MLX leaves any stride on a dimension
      // of extent 1: it addresses nothing.
      for (size_t axis = 0; axis < recorded.shape.size(); ++axis) {
        if (recorded.shape[axis] > 1 && in.strides()[axis] != recorded.strides[axis]) {
          throw std::runtime_error(
              "[MtplxReplay] " + program_->name + ": input " + std::to_string(i) + " does not lie in rows");
        }
      }
      if (recorded.buffer >= 0) {
        (*table)[(size_t)recorded.buffer] = metal_buffer(in);
        (*base)[(size_t)recorded.buffer] = in.offset() - recorded.offset;
      }
    }
  }

  void make_outputs(
      const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs, std::vector<Metal>* table) const {
    std::vector<int> owner(program_->places.size(), -1);
    for (size_t j = 0; j < outputs.size(); ++j) {
      const Layout& recorded = program_->outputs[j];
      mx::array& out = outputs[j];
      const auto share = [&](const mx::array& source, int64_t source_offset) {
        out.copy_shared_buffer(
            source, recorded.strides, recorded.flags, recorded.data_size,
            (recorded.offset - source_offset) / (int64_t)out.itemsize());
      };
      if (recorded.input >= 0) {
        share(inputs[(size_t)recorded.input], program_->inputs[(size_t)recorded.input].offset);
      } else if (recorded.buffer < 0) {
        out.set_data(mx::allocator::malloc(0));
      } else if (owner[(size_t)recorded.buffer] >= 0) {
        const auto first = (size_t)owner[(size_t)recorded.buffer];
        share(outputs[first], program_->outputs[first].offset);
      } else {
        const Place& place = program_->places[(size_t)recorded.buffer];
        out.set_data(
            mx::allocator::malloc(place.nbytes), recorded.data_size, recorded.strides, recorded.flags,
            recorded.offset);
        if (!place.data.empty()) {
          std::memcpy(host_bytes(out), place.data.data(), place.data.size());
        }
        owner[(size_t)recorded.buffer] = (int)j;
        (*table)[(size_t)recorded.buffer] = metal_buffer(out);
      }
    }
  }

  void encode(Encoder open, const std::vector<Metal>& table, const std::vector<int64_t>& base) const {
    const Program& program = *program_;
    RawEncoder raw(open, original_encoder_imps());
    for (const Launch& launch : program.launches) {
      if (launch.barrier) {
        raw.barrier();
      }
      raw.pipeline(launch.pso);
      for (uint32_t k = 0; k < launch.binds_len; ++k) {
        const Bind& bind = program.binds[launch.binds_pos + k];
        raw.buffer(table[bind.buffer], (uint64_t)(base[bind.buffer] + (int64_t)bind.offset), bind.slot);
      }
      for (uint32_t k = 0; k < launch.tg_len; ++k) {
        const auto& [slot, length] = program.tg[launch.tg_pos + k];
        raw.threadgroup(length, slot);
      }
      Metal indirect = nil;
      uint64_t offset = 0;
      if (launch.indirect_buffer >= 0) {
        indirect = table[(size_t)launch.indirect_buffer];
        offset = (uint64_t)(base[(size_t)launch.indirect_buffer] + (int64_t)launch.indirect_offset);
      }
      raw.dispatch(launch, indirect, offset);
    }
  }

  std::shared_ptr<Program> program_;
};

const std::shared_ptr<Program>& as_program(const void* handle) {
  return *static_cast<const std::shared_ptr<Program>*>(handle);
}

}  // namespace

extern "C" {

void replay_message_free(char* text) {
  free(text);
}

char* replay_install() {
  return guarded([]() -> std::string {
    // MLX's device, taken from a buffer of MLX's own allocator: that compiles no kernel.
    mx::array probe = bytes_array(kPlaceAlign, mx::allocator::free);
    std::string problem = install_hooks(metal_buffer(probe).device);
    if (problem.empty() && original_encoder_imps().cls == Nil) {
      problem = "no_encoder_methods";
    }
    return problem;
  });
}

void* replay_held_new() {
  return new Held();
}

void replay_held_free(void* held) {
  @autoreleasepool {
    delete static_cast<Held*>(held);
  }
}

char* replay_describe(const void* context, void* held, ReplayArray* out) {
  return guarded([&]() -> std::string {
    const mx::array& array = as_array(context);
    if (array.status() == mx::array::Status::unscheduled) {
      return "not_evaluated";
    }
    if (array.ndim() > (size_t)kReplayMaxDims) {
      return "too_many_dimensions";
    }
    *out = ReplayArray{};
    const void* pointer = array.buffer().ptr();
    if (pointer != nullptr) {
      static_cast<Held*>(held)->buffers.push_back(metal_buffer(array));
    }
    out->pointer = (uint64_t)(uintptr_t)pointer;
    out->offset = array.offset();
    out->data_size = array.data_size();
    out->ndim = (int32_t)array.ndim();
    for (int32_t axis = 0; axis < out->ndim; ++axis) {
      out->shape[axis] = array.shape()[(size_t)axis];
      out->strides[axis] = array.strides()[(size_t)axis];
    }
    out->dtype = (int32_t)array.dtype().val();
    out->itemsize = (int32_t)array.itemsize();
    const auto& flags = array.flags();
    out->flags = (flags.contiguous ? 1 : 0) | (flags.row_contiguous ? 2 : 0) | (flags.col_contiguous ? 4 : 0);
    out->buffer = -1;
    out->input = -1;
    return "";
  });
}

char* replay_record_begin(const char* label) {
  return guarded([&]() -> std::string {
    // A buffer's bytes are read at its first bind, so nothing in flight may still be writing them.
    return wait_for_mlx(kBusyLimitNs) ? record_begin(label) : "mlx_busy";
  });
}

char* replay_record_end(void** out) {
  return guarded([&]() -> std::string {
    auto handle = std::make_unique<TraceHandle>();
    std::string problem = record_end(&handle->trace);
    if (!problem.empty()) {
      return problem;
    }
    const Trace& trace = *handle->trace;
    for (const TraceStep& from : trace.steps) {
      ReplayStep step{};
      step.kernel = kernel_for_pipeline(from.pso)->handle;
      step.threads = from.threads;
      step.barrier_before = from.barrier_before ? 1 : 0;
      step.indirect_buffer = from.indirect_buffer;
      step.indirect_offset = from.indirect_offset;
      std::memcpy(step.grid, from.grid, sizeof(step.grid));
      std::memcpy(step.group, from.group, sizeof(step.group));
      step.slots_pos = from.slots_pos;
      step.slots_len = from.slots_len;
      step.tg_pos = from.tg_pos;
      step.tg_len = from.tg_len;
      handle->steps.push_back(step);
    }
    for (const TraceSlot& from : trace.slots) {
      ReplaySlot slot{};
      slot.index = from.index;
      slot.kind = from.kind;
      slot.buffer = from.buffer;
      slot.offset = from.offset;
      slot.bytes_pos = from.bytes_pos;
      slot.bytes_len = from.bytes_len;
      handle->slots.push_back(slot);
    }
    for (const auto& [index, length] : trace.tg_memory) {
      handle->tg.push_back(ReplayThreadgroup{length, index});
    }
    for (const TraceBuffer& from : trace.buffers) {
      ReplayTraceBuffer buffer{};
      buffer.pointer = (uint64_t)(uintptr_t)(__bridge void*)from.buffer;
      buffer.length = from.length;
      if (from.has_snapshot) {
        buffer.snapshot = from.snapshot.data();
        buffer.snapshot_len = from.snapshot.size();
      }
      buffer.changed = from.changed ? 1 : 0;
      handle->buffers.push_back(buffer);
    }
    *out = handle.release();
    return "";
  });
}

void replay_trace_free(void* trace) {
  @autoreleasepool {
    delete static_cast<TraceHandle*>(trace);
  }
}

void replay_trace_view(const void* handle, ReplayTraceView* out) {
  const auto& view = *static_cast<const TraceHandle*>(handle);
  *out = ReplayTraceView{
      view.steps.data(),
      view.steps.size(),
      view.slots.data(),
      view.slots.size(),
      view.tg.data(),
      view.tg.size(),
      view.trace->bytes.data(),
      view.trace->bytes.size(),
      view.buffers.data(),
      view.buffers.size(),
      view.trace->unsupported.c_str(),
  };
}

bool replay_kernel(int32_t handle, ReplayKernel* out) {
  const KernelInfo* kernel = kernel_by_id(handle);
  if (kernel == nullptr) {
    return false;
  }
  out->name = kernel->name.c_str();
  out->problem = kernel->problem.c_str();
  out->reflected = kernel->reflected ? 1 : 0;
  std::memcpy(out->kind, kernel->kind, sizeof(out->kind));
  std::memcpy(out->access, kernel->access, sizeof(out->access));
  return true;
}

char* replay_seal(const ReplaySpec* spec, void** out) {
  return guarded([&]() -> std::string {
    *out = new std::shared_ptr<Program>(seal(*spec));
    return "";
  });
}

void replay_program_free(void* program) {
  @autoreleasepool {
    delete static_cast<std::shared_ptr<Program>*>(program);
  }
}

uint64_t replay_program_runs(const void* program) {
  return as_program(program)->runs.load(std::memory_order_relaxed);
}

uint64_t replay_program_work_bytes(const void* program) {
  return as_program(program)->work_bytes;
}

char* replay_apply(
    const void* handle,
    const void* const* inputs,
    size_t inputs_len,
    const void* stream,
    void** outputs,
    size_t outputs_len) {
  return guarded([&]() -> std::string {
    const std::shared_ptr<Program>& program = as_program(handle);
    if (inputs_len != program->inputs.size() || outputs_len != program->outputs.size()) {
      return "array_count";
    }
    const mx::Stream on = *static_cast<const mx::Stream*>(stream);
    std::vector<mx::array> arrays;
    arrays.reserve(inputs_len);
    for (size_t i = 0; i < inputs_len; ++i) {
      const mx::array& in = as_array(inputs[i]);
      if (in.shape() != program->inputs[i].shape || in.dtype().val() != program->inputs[i].dtype.val()) {
        return "input " + std::to_string(i) + " has another shape or type";
      }
      // MLX does nothing for an array that already lies in rows, and that is only known once it is computed.
      const bool computed = in.status() != mx::array::Status::unscheduled;
      const bool rows = computed ? in.flags().row_contiguous : Replay::gives_rows(in);
      arrays.push_back(rows ? in : mx::contiguous(in, false, on));
    }
    std::vector<mx::Shape> shapes;
    std::vector<mx::Dtype> dtypes;
    for (const Layout& out : program->outputs) {
      shapes.push_back(out.shape);
      dtypes.push_back(out.dtype);
    }
    auto primitive = std::make_shared<Replay>(on, program);
    std::vector<mx::array> made = mx::array::make_arrays(std::move(shapes), dtypes, primitive, arrays);
    for (size_t i = 0; i < outputs_len; ++i) {
      outputs[i] = new mx::array(std::move(made[i]));
    }
    return "";
  });
}

}  // extern "C"
