
#define MTPLX_SPLIT_OUT 0
using namespace metal;
using namespace mtplx;
typedef bfloat mtplx_io_t;

template <typename Ptr>
inline float4 mtplx_load4_f32(Ptr p) {
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}
inline float4 mtplx_load4_f32(const device mtplx_io_t* p) {
  return float4(*reinterpret_cast<const device vec<mtplx_io_t, 4>*>(p));
}

inline float mtplx_simd_sum_8(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}
