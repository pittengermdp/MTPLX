#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline bool mtplx_rgqa_is_nan_f32(float x) {
    const uint32_t bits = as_type<uint32_t>(x);
    return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool mtplx_rgqa_is_finite_f32(float x) {
    const uint32_t bits = as_type<uint32_t>(x);
    return (bits & 0x7F800000u) != 0x7F800000u;
}

inline float mtplx_rgqa_quiet_nan_f32() {
    return as_type<float>(0x7FC00000u);
}

template <int RING_CAP_V>
inline uint32_t mtplx_rgqa_slot_mod(int k_pos) {
    int s = k_pos % RING_CAP_V;
    if (s < 0) s += RING_CAP_V;
    return uint32_t(s);
}

template <int RING_CAP_V>
inline uint32_t mtplx_rgqa_slot_add(uint32_t slot0, uint32_t tok) {
    if (RING_CAP_V >= 32) {
        const uint32_t s = slot0 + tok;
        return (s >= uint32_t(RING_CAP_V)) ? (s - uint32_t(RING_CAP_V)) : s;
    } else {
        return (slot0 + tok) % uint32_t(RING_CAP_V);
    }
}

template <typename T, int NUM_KV_HEADS_V, int RING_CAP_V, uint32_t TOK_STRIDE, uint32_t PASSES>
inline void mtplx_rgqa_load_tile(
    thread uint4 (&regs)[PASSES],
    const device T* ring_head,
    const device T* block_buf,
    uint32_t kv_head,
    int tile_win_start,
    uint32_t n_ring,
    uint32_t total_keys,
    uint32_t t0,
    uint32_t ld_tok0,
    uint32_t ld_col8
) {
    if (t0 + 32u <= n_ring) {
        const uint32_t slot0 = mtplx_rgqa_slot_mod<RING_CAP_V>(tile_win_start + int(t0));
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < PASSES; ++p) {
            const uint32_t tok = ld_tok0 + p * TOK_STRIDE;
            const uint32_t sl = mtplx_rgqa_slot_add<RING_CAP_V>(slot0, tok);
            regs[p] = *reinterpret_cast<const device uint4*>(
                ring_head + size_t(sl) * 128u + size_t(ld_col8)
            );
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint32_t p = 0u; p < PASSES; ++p) {
            const uint32_t tok = ld_tok0 + p * TOK_STRIDE;
            const uint32_t c = t0 + tok;
            if (c < n_ring) {
                const uint32_t sl = mtplx_rgqa_slot_mod<RING_CAP_V>(tile_win_start + int(c));
                regs[p] = *reinterpret_cast<const device uint4*>(
                    ring_head + size_t(sl) * 128u + size_t(ld_col8)
                );
            } else if (c < total_keys) {
                const uint32_t b = c - n_ring;
                const size_t boff =
                    (size_t(b) * size_t(NUM_KV_HEADS_V) + size_t(kv_head)) * 128u + size_t(ld_col8);
                regs[p] = *reinterpret_cast<const device uint4*>(block_buf + boff);
            } else {
                regs[p] = uint4(0u);
            }
        }
    }
}

template <typename T, uint32_t TOK_STRIDE, uint32_t PASSES>
inline void mtplx_rgqa_store_tile(
    threadgroup T* stage,
    const thread uint4 (&regs)[PASSES],
    uint32_t ld_tok0,
    uint32_t ld_col8
) {
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < PASSES; ++p) {
        const uint32_t tok = ld_tok0 + p * TOK_STRIDE;
        *reinterpret_cast<threadgroup uint4*>(stage + tok * 128u + ld_col8) = regs[p];
    }
}
