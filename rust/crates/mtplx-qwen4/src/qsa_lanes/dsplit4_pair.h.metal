
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define QSA_DSPLIT4_UNROLL _Pragma("clang loop unroll(full)")
#define QSA_DSPLIT4_PAIR 1

inline short2 qsa_dsplit4_coord(ushort lane) {
    const short quad = short(lane >> 2);
    const short row = ((quad & 4) | ((short(lane) >> 1) & 3));
    const short col = ((quad & 2) | (short(lane) & 1)) * 4;
    return short2{col, row};
}

template <typename E>
struct QSADsplit4Wide8 {
    vec<E, 8> e;
};

template <typename E>
inline bool qsa_dsplit4_is_16b_aligned(const device E* p) {
    return (reinterpret_cast<size_t>(p) & 15u) == 0u;
}

template <typename E>
inline QSADsplit4Wide8<E> qsa_dsplit4_load8(const device E* base, size_t at, uint stride, bool unit_aligned) {
    if (unit_aligned) {
        const device E* p = base + at;
        if (qsa_dsplit4_is_16b_aligned<E>(p)) {
            const uint4 raw = *reinterpret_cast<const device uint4*>(p);
            QSADsplit4Wide8<E> out;
            const vec<E, 4> lo = as_type<vec<E, 4>>(raw.xy);
            const vec<E, 4> hi = as_type<vec<E, 4>>(raw.zw);
            QSA_DSPLIT4_UNROLL for (short i = 0; i < 4; ++i) {
                out.e[i] = lo[i];
                out.e[4 + i] = hi[i];
            }
            return out;
        }
        QSADsplit4Wide8<E> out;
        const vec<E, 4> lo = *reinterpret_cast<const device vec<E, 4>*>(p);
        const vec<E, 4> hi = *reinterpret_cast<const device vec<E, 4>*>(p + 4);
        QSA_DSPLIT4_UNROLL for (short i = 0; i < 4; ++i) {
            out.e[i] = lo[i];
            out.e[4 + i] = hi[i];
        }
        return out;
    }
    QSADsplit4Wide8<E> out;
    QSA_DSPLIT4_UNROLL for (short i = 0; i < 8; ++i) {
        out.e[i] = base[at + size_t(uint(i) * stride)];
    }
    return out;
}

#define QSA_DSPLIT4_RESCALE(DEST)                                               \
    QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {                         \
        DEST[c] *= corr[0];                                                 \
        DEST[4 + c] *= corr[1];                                             \
        DEST[8 + c] *= corr[0];                                             \
        DEST[12 + c] *= corr[1];                                            \
    }

#define QSA_DSPLIT4_PV_GROUP(GRP, DEST)                                         \
    {                                                                      \
        const size_t ga = size_t(uint((GRP) * 32) * v_step);                \
        const QSADsplit4Wide8<T> v0 = qsa_dsplit4_load8<T>(v_lane, v_at0 + ga, v_step, v_vec); \
        const QSADsplit4Wide8<T> v1 = qsa_dsplit4_load8<T>(v_lane, v_at1 + ga, v_step, v_vec); \
        const QSADsplit4Wide8<T> v2 = qsa_dsplit4_load8<T>(v_lane, v_at2 + ga, v_step, v_vec); \
        const QSADsplit4Wide8<T> v3 = qsa_dsplit4_load8<T>(v_lane, v_at3 + ga, v_step, v_vec); \
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {                     \
            const short at = (e >> 2) * 8 + (e & 3);                        \
            pv_b[at] = v0.e[e];                                             \
            pv_b[at + 4] = v1.e[e];                                         \
            pv_b[16 + at] = v2.e[e];                                        \
            pv_b[20 + at] = v3.e[e];                                        \
        }                                                                  \
        mm_pv.run(pv_a, pv_b, DEST);                                        \
    }
