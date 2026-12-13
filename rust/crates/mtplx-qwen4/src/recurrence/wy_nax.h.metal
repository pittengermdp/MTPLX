
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define MTPLX_WY_UNROLL _Pragma("clang loop unroll(full)")

// Fragment base coordinate for half matmul2d(16, 32, 32) -> float on Apple10+:
//   row0 in [0..7], col0 in {0, 4, 8, 12} (4 contiguous elements = vec4).
//   A (16x32, NN or TN, cap=16): idx = kh*8 + r*4 + c       -> (row = row0 + r*8, col = kh*16 + col0 + c)
//   B (32x32, NN, cap=32):       idx = kh*16 + nh*8 + r*4+c -> (row = kh*16 + row0 + r*8, col = nh*16 + col0 + c)
//   C (16x32, cap=16):           idx = nh*8 + r*4 + c       -> (row = row0 + r*8, col = nh*16 + col0 + c)
inline short2 wy_nax_coord(ushort lane) {
    const short row0 = short(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    const short col0 = short(((lane & 1u) | ((lane >> 2u) & 2u)) * 4u);
    return short2(col0, row0);
}

// Compute exact power-of-two (scale, inv_scale) mapping values in [-max_abs, max_abs]
// cleanly into normal half range around 2^8 = 256 (headroom to 65504, zero rounding
// error from the scale itself, safe across float32 magnitudes 1e-32..1e+32).
inline float2 wy_pow2_scale(float max_abs) {
    if (!(max_abs > 1e-34f) || !isfinite(max_abs)) {
        return float2(1.0f, 1.0f);
    }
    const int bits = int(as_type<uint>(max_abs));
    const int exp_val = ((bits >> 23) & 0xFF) - 127;
    // Target exponent 1 (max_abs / scale in [2, 4)), so dot products of up to
    // 128 scaled entries stay <= 2048 (well below half max 65504) while keeping
    // normal half precision down to 2^-15 * max_abs.
    // Clamp shift to [-55, 55] so pairwise products sc_a * sc_b never overflow/underflow float32.
    const int shift = clamp(exp_val - 1, -55, 55);
    const float sc = as_type<float>(uint((shift + 127) << 23));
    const float inv_sc = as_type<float>(uint((-shift + 127) << 23));
    return float2(sc, inv_sc);
}

inline float wy_max4(float4 v) {
    const float4 a = fabs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

template <typename InT>
inline float4 wy_ld4_dev(const device InT* p) {
    return float4(*reinterpret_cast<const device vec<InT, 4>*>(p));
}

template <typename InT>
inline void wy_st4_dev(device InT* p, float4 v) {
    *reinterpret_cast<device vec<InT, 4>*>(p) = vec<InT, 4>(v);
}

inline float4 wy_ld4_tg_f(const threadgroup float* p) {
    return *reinterpret_cast<const threadgroup float4*>(p);
}

inline void wy_st4_tg_f(threadgroup float* p, float4 v) {
    *reinterpret_cast<threadgroup float4*>(p) = v;
}

inline void wy_st4_tg_h(threadgroup half* p, float4 v) {
    *reinterpret_cast<threadgroup half4*>(p) = half4(v);
}

inline void wy_st4_dev_h(device half* p, float4 v) {
    *reinterpret_cast<device half4*>(p) = half4(v);
}

template <bool ACC, bool NEG>
inline void wy_sg_mm16(
    const threadgroup float* lhs,
    const int lhs_stride,
    const threadgroup float* rhs,
    const int rhs_stride,
    threadgroup float* dst,
    const int dst_stride
) {
    simdgroup_float8x8 a00, a01, a10, a11;
    simdgroup_float8x8 b00, b01, b10, b11;
    simdgroup_float8x8 c00, c01, c10, c11;
    if constexpr (ACC) {
        simdgroup_load(c00, dst, ulong(dst_stride));
        simdgroup_load(c01, dst + 8, ulong(dst_stride));
        simdgroup_load(c10, dst + 8 * dst_stride, ulong(dst_stride));
        simdgroup_load(c11, dst + 8 * dst_stride + 8, ulong(dst_stride));
    } else {
        c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    simdgroup_load(a00, lhs, ulong(lhs_stride));
    simdgroup_load(a01, lhs + 8, ulong(lhs_stride));
    simdgroup_load(a10, lhs + 8 * lhs_stride, ulong(lhs_stride));
    simdgroup_load(a11, lhs + 8 * lhs_stride + 8, ulong(lhs_stride));

    simdgroup_load(b00, rhs, ulong(rhs_stride));
    simdgroup_load(b01, rhs + 8, ulong(rhs_stride));
    simdgroup_load(b10, rhs + 8 * rhs_stride, ulong(rhs_stride));
    simdgroup_load(b11, rhs + 8 * rhs_stride + 8, ulong(rhs_stride));

    simdgroup_multiply_accumulate(c00, a00, b00, c00);
    simdgroup_multiply_accumulate(c00, a01, b10, c00);
    simdgroup_multiply_accumulate(c01, a00, b01, c01);
    simdgroup_multiply_accumulate(c01, a01, b11, c01);
    simdgroup_multiply_accumulate(c10, a10, b00, c10);
    simdgroup_multiply_accumulate(c10, a11, b10, c10);
    simdgroup_multiply_accumulate(c11, a10, b01, c11);
    simdgroup_multiply_accumulate(c11, a11, b11, c11);

    if constexpr (NEG) {
        c00.thread_elements()[0] = -c00.thread_elements()[0];
        c00.thread_elements()[1] = -c00.thread_elements()[1];
        c01.thread_elements()[0] = -c01.thread_elements()[0];
        c01.thread_elements()[1] = -c01.thread_elements()[1];
        c10.thread_elements()[0] = -c10.thread_elements()[0];
        c10.thread_elements()[1] = -c10.thread_elements()[1];
        c11.thread_elements()[0] = -c11.thread_elements()[0];
        c11.thread_elements()[1] = -c11.thread_elements()[1];
    }

    simdgroup_store(c00, dst, ulong(dst_stride));
    simdgroup_store(c01, dst + 8, ulong(dst_stride));
    simdgroup_store(c10, dst + 8 * dst_stride, ulong(dst_stride));
    simdgroup_store(c11, dst + 8 * dst_stride + 8, ulong(dst_stride));
}
