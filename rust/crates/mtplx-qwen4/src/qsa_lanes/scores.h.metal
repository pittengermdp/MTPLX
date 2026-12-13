
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr uint QSA_SCORE_QUERY_TILE = 16;
constant constexpr uint QSA_SCORE_KEY_TILE = 32;
constant constexpr uint QSA_SCORE_QUERIES_PER_SIMDGROUP = 4;
constant constexpr uint QSA_SCORE_SIMDGROUPS = 4;
constant constexpr uint QSA_SCORE_THREADS = 128;

// Metal 4's 16x32x16 cooperative fragment maps each lane to two rows eight
// apart and four adjacent columns. This is the same proven map used by MLX's
// NAX tiles and mtplx/kernels/sdpa_nax_tile.py.
inline short2 qsa_score_nax_coord(ushort lane) {
    const short qid = short(lane >> 2);
    const short fragment_row =
        ((qid & 4) | ((short(lane) >> 1) & 3));
    const short fragment_col =
        ((qid & 2) | (short(lane) & 1)) * 4;
    return short2{fragment_col, fragment_row};
}
#define QSA_REUSE_NT 0
#define QSA_REUSE_DB 1

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define QSA_REUSE_HAS_NT 1
#endif
#endif

template <typename E>
inline vec<E, 4> qsa_reuse_load4(const device E* ptr, int64_t source, int64_t stride, bool unit_aligned) {
    if (unit_aligned) {
#if defined(QSA_REUSE_NT) && (QSA_REUSE_NT == 1) && defined(QSA_REUSE_HAS_NT)
        const uint2 raw = __builtin_nontemporal_load(reinterpret_cast<const device uint2*>(ptr + source));
        return as_type<vec<E, 4>>(raw);
#else
        return *reinterpret_cast<const device vec<E, 4>*>(ptr + source);
#endif
    }
    vec<E, 4> out;
    for (uint elem = 0u; elem < 4u; ++elem) {
        out[elem] = ptr[source + int64_t(elem) * stride];
    }
    return out;
}
constant constexpr uint QSA_REUSE_SIMDGROUPS = 8;
