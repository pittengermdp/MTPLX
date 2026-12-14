
namespace {
// 9 half4s (72 B = 18 banks) per block-32 group -> all 8 sub_lanes hit 16 disjoint
// threadgroup memory banks (ZERO bank conflicts on Apple Silicon 32-bank TG SRAM!).
template <uint32_t H_CHUNK, uint32_t NUM_GROUPS>
struct QsaScoreSubwarpTg {
  union {
    half4 q_h4[H_CHUNK * NUM_GROUPS * 9u];     // 1.125-9.0 KiB
    uint32_t q_u32[H_CHUNK * NUM_GROUPS * 9u]; // 0.56-4.5 KiB (packed int8x4 mode)
  };
  float q_sc[H_CHUNK];                         // 16-64 B (per-head positive scale factor)
  uint32_t sg_nan[4u];                         //    16 B (per-simdgroup Q NaN flag)
};

inline half4 unpack_i8x4_h4(uint32_t w) {
  const vec<int8_t, 4> b = as_type<vec<int8_t, 4>>(w);
  return half4(half(b[0]), half(b[1]), half(b[2]), half(b[3]));
}

inline int32_t qsa_dot_i8x4(uint32_t a, uint32_t b) {
  const vec<int8_t, 4> va = as_type<vec<int8_t, 4>>(a);
  const vec<int8_t, 4> vb = as_type<vec<int8_t, 4>>(b);
  const short s0 = short(va[0]) * short(vb[0]);
  const short s1 = short(va[1]) * short(vb[1]);
  const short s2 = short(va[2]) * short(vb[2]);
  const short s3 = short(va[3]) * short(vb[3]);
  return int32_t(s0 + s1) + int32_t(s2 + s3);
}
}  // namespace
