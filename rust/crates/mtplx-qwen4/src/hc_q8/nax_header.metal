
#include <metal_stdlib>
#include <metal_simdgroup>
#if !defined(__METAL_VERSION__) || (__METAL_VERSION__ < 400) || !defined(__HAVE_TENSOR__)
#error "hc_verify_read_q8 NAX kernels require Metal 4.0 tensor ops (Apple10+)"
#endif
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline short2 hc_q8_nax_coord(ushort lane) {
    const ushort qid = lane >> 2u;
    const ushort fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const ushort fn = (qid & 2u) * 4u + (lane & 1u) * 4u;
    return short2(fn, fm);
}

inline void hc_q8_deq8_t(uint2 wu, half sc, half bi, thread half4& lo, thread half4& hi) {
    const half4 s4 = half4(sc);
    const half4 b4 = half4(bi);
    lo = fma(half4(as_type<uchar4>(wu.x)), s4, b4);
    hi = fma(half4(as_type<uchar4>(wu.y)), s4, b4);
}

inline void hc_q8_deq8_t(uint2 wu, bfloat sc, bfloat bi, thread bfloat4& lo, thread bfloat4& hi) {
    const float4 s4 = float4(float(sc));
    const float4 b4 = float4(float(bi));
    lo = bfloat4(fma(float4(as_type<uchar4>(wu.x)), s4, b4));
    hi = bfloat4(fma(float4(as_type<uchar4>(wu.y)), s4, b4));
}

template <typename U, typename CT>
inline void hc_q8_load_a_pair(const device U* ptr, thread CT& ct_a, short row_off) {
    const uint4 nu = *reinterpret_cast<const device uint4*>(ptr);
    const vec<U, 4> lo = as_type<vec<U, 4>>(nu.xy);
    const vec<U, 4> hi = as_type<vec<U, 4>>(nu.zw);
    #pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
        ct_a[row_off + c] = lo[c];
        ct_a[8 + row_off + c] = hi[c];
    }
}
