
#include <metal_stdlib>
using namespace metal;

template <typename T>
inline vec<T, 4> hc_pending_add4(vec<T, 4> xv, vec<T, 4> bv, T inj) {
    #pragma clang fp contract(off)
    vec<T, 4> out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const T prod = static_cast<T>(bv[i] * inj);
        out[i] = static_cast<T>(xv[i] + prod);
    }
    return out;
}

inline float4 hc_deq8_f4(uint word, half s, half b) {
    return float4(fma(half4(as_type<uchar4>(word)), half4(s), half4(b)));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline float4 hc_deq8_f4(uint word, bfloat s, bfloat b) {
    return fma(float4(as_type<uchar4>(word)), float(s), float(b));
}
#endif
