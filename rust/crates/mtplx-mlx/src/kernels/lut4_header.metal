
#ifndef MTPLX_PREFILL_LM4_DEFINED
#define MTPLX_PREFILL_LM4_DEFINED
constant half kMtplxLm4Mag[8] = {
    0.12841796875h, 0.387939453125h, 0.65673828125h, 0.9423828125h,
    1.255859375h,   1.6181640625h,   2.068359375h,   2.732421875h
};

template <typename T, typename ST, int CH_BYTES>
inline void mtplx_dequantize_lut4_tg256(
    const device uint8_t* src,
    const ST scale_val,
    const threadgroup half2* lut2,
    threadgroup T* dst
) {
    if constexpr (CH_BYTES == 16) {
        const uint4 p = *reinterpret_cast<const device uint4*>(src);
        const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
        if constexpr (metal::is_same<T, half>::value && metal::is_same<ST, half>::value) {
            const half2 sc = half2(scale_val);
            threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(dst);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = ws[w];
                d2[w * 4 + 0] = lut2[v & 0xFFu] * sc;
                d2[w * 4 + 1] = lut2[(v >> 8u) & 0xFFu] * sc;
                d2[w * 4 + 2] = lut2[(v >> 16u) & 0xFFu] * sc;
                d2[w * 4 + 3] = lut2[v >> 24u] * sc;
            }
        } else {
            const float sc = float(scale_val);
            threadgroup vec<T, 2>* d2 = reinterpret_cast<threadgroup vec<T, 2>*>(dst);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = ws[w];
                const half2 q0 = lut2[v & 0xFFu];
                const half2 q1 = lut2[(v >> 8u) & 0xFFu];
                const half2 q2 = lut2[(v >> 16u) & 0xFFu];
                const half2 q3 = lut2[v >> 24u];
                d2[w * 4 + 0] = vec<T, 2>(static_cast<T>(float(q0.x) * sc), static_cast<T>(float(q0.y) * sc));
                d2[w * 4 + 1] = vec<T, 2>(static_cast<T>(float(q1.x) * sc), static_cast<T>(float(q1.y) * sc));
                d2[w * 4 + 2] = vec<T, 2>(static_cast<T>(float(q2.x) * sc), static_cast<T>(float(q2.y) * sc));
                d2[w * 4 + 3] = vec<T, 2>(static_cast<T>(float(q3.x) * sc), static_cast<T>(float(q3.y) * sc));
            }
        }
    } else if constexpr ((CH_BYTES & 3) == 0) {
        const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(src);
        threadgroup vec<T, 2>* d2 = reinterpret_cast<threadgroup vec<T, 2>*>(dst);
        if constexpr (metal::is_same<T, half>::value && metal::is_same<ST, half>::value) {
            const half2 sc = half2(scale_val);
            #pragma unroll
            for (int w = 0; w < CH_BYTES / 4; ++w) {
                const uint32_t v = wp[w];
                d2[w * 4 + 0] = lut2[v & 0xFFu] * sc;
                d2[w * 4 + 1] = lut2[(v >> 8u) & 0xFFu] * sc;
                d2[w * 4 + 2] = lut2[(v >> 16u) & 0xFFu] * sc;
                d2[w * 4 + 3] = lut2[v >> 24u] * sc;
            }
        } else {
            const float sc = float(scale_val);
            #pragma unroll
            for (int w = 0; w < CH_BYTES / 4; ++w) {
                const uint32_t v = wp[w];
                const half2 q0 = lut2[v & 0xFFu];
                const half2 q1 = lut2[(v >> 8u) & 0xFFu];
                const half2 q2 = lut2[(v >> 16u) & 0xFFu];
                const half2 q3 = lut2[v >> 24u];
                d2[w * 4 + 0] = vec<T, 2>(static_cast<T>(float(q0.x) * sc), static_cast<T>(float(q0.y) * sc));
                d2[w * 4 + 1] = vec<T, 2>(static_cast<T>(float(q1.x) * sc), static_cast<T>(float(q1.y) * sc));
                d2[w * 4 + 2] = vec<T, 2>(static_cast<T>(float(q2.x) * sc), static_cast<T>(float(q2.y) * sc));
                d2[w * 4 + 3] = vec<T, 2>(static_cast<T>(float(q3.x) * sc), static_cast<T>(float(q3.y) * sc));
            }
        }
    } else {
        const float sc = float(scale_val);
        #pragma unroll
        for (int i = 0; i < CH_BYTES; ++i) {
            const half2 p = lut2[src[i]];
            dst[2 * i]     = static_cast<T>(float(p.x) * sc);
            dst[2 * i + 1] = static_cast<T>(float(p.y) * sc);
        }
    }
}
template <typename OST>
inline float4 mtplx_ld_sign4(const device OST* p) {
    return float4(*reinterpret_cast<const device vec<OST, 4>*>(p));
}

template <typename OST>
inline float4 mtplx_ld_sign4(const constant OST* p) {
    return float4(*reinterpret_cast<const constant vec<OST, 4>*>(p));
}

inline float4 mtplx_fwht16_nax(float4 v, short coord_x) {
    const float4 a(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    const float4 b(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    const float4 p4 = metal::simd_shuffle_xor(b, ushort(1));
    const bool s4 = (coord_x & 4) != 0;
    const float4 c = s4 ? (p4 - b) : (b + p4);
    const float4 p8 = metal::simd_shuffle_xor(c, ushort(8));
    const bool s8 = (coord_x & 8) != 0;
    return s8 ? (p8 - c) : (c + p8);
}

inline void mtplx_fwht32_quad(thread float4& v0, thread float4& v1, uint sub) {
    const float4 a0(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    const float4 a1(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    const float4 b0(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    const float4 b1(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    const float4 p4_0 = metal::simd_shuffle_xor(b0, ushort(1));
    const float4 p4_1 = metal::simd_shuffle_xor(b1, ushort(1));
    const bool s4 = (sub & 1u) != 0u;
    const float4 c0 = s4 ? (p4_0 - b0) : (b0 + p4_0);
    const float4 c1 = s4 ? (p4_1 - b1) : (b1 + p4_1);
    const float4 p8_0 = metal::simd_shuffle_xor(c0, ushort(2));
    const float4 p8_1 = metal::simd_shuffle_xor(c1, ushort(2));
    const bool s8 = (sub & 2u) != 0u;
    const float4 d0 = s8 ? (p8_0 - c0) : (c0 + p8_0);
    const float4 d1 = s8 ? (p8_1 - c1) : (c1 + p8_1);
    constexpr float INV_SQRT32 = 0.17677669529663689f;
    v0 = (d0 + d1) * INV_SQRT32;
    v1 = (d0 - d1) * INV_SQRT32;
}
#endif
