    // Grid: (FUSED_M * 128, NUM_KV_HEADS, 1), TG: (128, 1, 1) = 4 SGs (1 thread per head dim).
    constexpr uint32_t FUSED_M = uint32_t(BLOCK_SIZE) * uint32_t(GQA_RATIO);
    static_assert(NSPLIT >= 1 && NSPLIT <= 32, "NSPLIT out of bounds");

    const uint32_t r = threadgroup_position_in_grid.x;
    const uint32_t kv_head = threadgroup_position_in_grid.y;
    const uint32_t d = thread_position_in_threadgroup.x;
    if (r >= FUSED_M || kv_head >= uint32_t(NUM_KV_HEADS) || d >= 128u) {
        return;
    }

    const uint32_t sg = simdgroup_index_in_threadgroup;
    const uint32_t lane = thread_index_in_simdgroup;
    const size_t ml_base = (size_t(kv_head) * size_t(FUSED_M) + size_t(r)) * size_t(NSPLIT);

    struct alignas(16) RingGqaCombineTg {
        float w[32];
        float inv_l;
        uint32_t flags;
        uint32_t pad[2];
    };
    static_assert(sizeof(RingGqaCombineTg) == 144u, "RingGqaCombineTg drift");
    threadgroup RingGqaCombineTg tg;

    if (sg == 0u) {
        const bool active = (lane < uint32_t(NSPLIT));
        const float ms = active ? part_m[ml_base + size_t(lane)] : -3.402823466e+38f;
        const float ls = active ? part_l[ml_base + size_t(lane)] : 0.0f;
        const uint32_t snan =
            (active && (mtplx_rgqa_comb_is_nan_f32(ms) || mtplx_rgqa_comb_is_nan_f32(ls))) ? 1u : 0u;
        const bool has_data = active && (snan == 0u) && (ls > 0.0f);

        const float gmax = simd_max(has_data ? ms : -3.402823466e+38f);
        const uint32_t any_nan = simd_or(snan);
        const uint32_t any_data = simd_or(has_data ? 1u : 0u);

        float ws = 0.0f;
        float wl = 0.0f;
        if (has_data && any_nan == 0u) {
            const float diff = ms - gmax;
            ws = (diff > -126.0f) ? metal::exp2(diff) : 0.0f;
            wl = ws * ls;
        }
        if (active) {
            tg.w[lane] = ws;
        }
        const float total_l = simd_sum(wl);
        if (lane == 0u) {
            if (any_nan != 0u || mtplx_rgqa_comb_is_nan_f32(total_l)) {
                tg.inv_l = 0.0f;
                tg.flags = 2u;
            } else if (any_data != 0u && total_l > 0.0f) {
                tg.inv_l = 1.0f / total_l;
                tg.flags = 1u;
            } else {
                tg.inv_l = 0.0f;
                tg.flags = 0u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float out_val = 0.0f;
    const uint32_t flags = tg.flags;
    if (flags == 2u) {
        out_val = mtplx_rgqa_comb_quiet_nan_f32();
    } else if (flags == 1u) {
        float acc = 0.0f;
        const size_t po_base = ml_base * 128u + size_t(d);
        for (uint32_t s = 0u; s < uint32_t(NSPLIT); ++s) {
            const float w = tg.w[s];
            if (w != 0.0f) {
                acc = fma(w, part_o[po_base + size_t(s) * 128u], acc);
            }
        }
        out_val = acc * tg.inv_l;
    }

    const uint32_t qr = r / uint32_t(GQA_RATIO);
    const uint32_t gh = r - qr * uint32_t(GQA_RATIO);
    const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
    out[(size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u + size_t(d)] = T(out_val);
