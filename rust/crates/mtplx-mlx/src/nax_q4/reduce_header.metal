
#include <metal_stdlib>
using namespace metal;

inline void q4_store_scalar(device half* out, uint64_t idx, float v) {
  out[idx] = half(v);
}

inline void q4_store_scalar(device bfloat* out, uint64_t idx, float v) {
  out[idx] = bfloat(v);
}

inline void q4_store_vec4(device half* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device half4*>(out)[v_idx] = half4(v);
}

inline void q4_store_vec4(device bfloat* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device bfloat4*>(out)[v_idx] = bfloat4(v);
}
