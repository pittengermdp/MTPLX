
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint y_id = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    const uint lane = thread_index_in_simdgroup;
    threadgroup bfloat up_tg[2][1][2];
    
    if (y_id >= 2u) {
        
        const uint s_tile = (y_id - 2u) * 64u + col_tile;
        if (s_tile >= 128u) return;
        const uint scol0 = s_tile * 4u + sg * 2u;
        const uint srow_off = (is_up ? 512u : 0u) + scol0;
        const device bfloat* sx_p = value + lane * 8u;
        const device uchar* sw_p = (const device uchar*)shared_gu_w + (size_t)srow_off * 2048u + lane * 8u;
        const device bfloat* ss_p = shared_gu_s + (size_t)srow_off * 32u + lane / 8u;
        const device bfloat* sb_p = shared_gu_b + (size_t)srow_off * 32u + lane / 8u;
        float sr0a = 0.0f, sr0b = 0.0f;
        
            for (uint k = 0u; k < 2048u; k += 256u) {
                const uint2 wa = *(const device uint2*)sw_p;
                const uint2 wb = *(const device uint2*)(sw_p + 2048u);
                s_qdot_pair(sx_p + k, wa, float(*ss_p), float(*sb_p), sr0a, wb, float(ss_p[32u]), float(sb_p[32u]), sr0b);
                sw_p += 256u;
                ss_p += 4u;
                sb_p += 4u;
            }
        if (is_up) {
            float ua = simd_sum(sr0a), ub = simd_sum(sr0b);
            if (lane == 0u) { up_tg[sg][0][0] = bfloat(ua); up_tg[sg][0][1] = bfloat(ub); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_up) {
            float ga = simd_sum(sr0a), gb = simd_sum(sr0b);
            if (lane == 0u) {
                shared_h[scol0]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(up_tg[sg][0][0]));
                shared_h[scol0 + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(up_tg[sg][0][1]));
            }
        }
        return;
        
    }

    const uint row = y_id / SPLITS;
    const uint split = y_id % SPLITS;

    // Per-row exact softmax + stable top-K (zero CSR, 15-30x less routing ALU)
    threadgroup float local_max[32];
    threadgroup float local_norm[32];
    threadgroup uint row_partial[ROW_WARPS];
    threadgroup uint winners[TOP_K];
    threadgroup bfloat kept[TOP_K];

    const bool rt_active = sg_full < ROW_WARPS;
    float ld[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (rt_active) {
        const device bfloat* in = logits + (size_t)row * EXPERTS + tid * 4u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);
    }
    if (sg_full == 0u) {
        local_max[lane] = -metal::numeric_limits<float>::infinity();
        local_norm[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rt_active) {
        float maxval = -metal::numeric_limits<float>::max();
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
        maxval = simd_max(maxval);
        if (lane == 0u) local_max[sg_full] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_full == 0u) {
        float maxval = simd_max(local_max[lane]);
        if (lane == 0u) local_max[0] = maxval;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rt_active) {
        const float maxval = local_max[0];
        float normalizer = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const float ev = fast::exp(ld[i] - maxval);
            ld[i] = ev;
            normalizer += ev;
        }
        normalizer = simd_sum(normalizer);
        if (lane == 0u) local_norm[sg_full] = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_full == 0u) {
        float normalizer = simd_sum(local_norm[lane]);
        if (lane == 0u) local_norm[0] = normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint candidates[4] = {0u, 0u, 0u, 0u};
    if (rt_active) {
        const float inv_norm = 1.0f / local_norm[0];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            const bfloat g = bfloat(ld[i] * inv_norm);
            candidates[i] = route_sort_key(g, tid * 4u + i);
        }
    }
    for (uint s = 0u; s < TOP_K; ++s) {
        if (rt_active) {
            uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
            best = simd_max(best);
            if (lane == 0u) row_partial[sg_full] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rt_active) {
            uint winner = row_partial[0];
            for (uint w = 1u; w < ROW_WARPS; ++w) winner = max(winner, row_partial[w]);
            if (tid == 0u) {
                const uint slot = TOP_K - 1u - s;
                winners[slot] = winner & 0xFFFFu;
                kept[slot] = decode_sort_key(winner);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if (candidates[i] == winner) candidates[i] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (col_tile == 0u && split == 0u && tid == 0u) {
        
        bfloat total = bfloat(0.0f);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) total = kept[j] + total;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) {
            expert_ids[row * TOP_K + j] = winners[j];
            route_scores[row * TOP_K + j] = kept[j] / total;
        }
    
        shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];
    }

    
    const uint col0 = col_tile * 8u + sg_full * 2u;
    const device bfloat* x_p = value + (size_t)row * HIDDEN + lane * VPT;
    
    
    const uint slot_begin = split * SLOTS_PER_TG;
    for (uint s = 0u; s < SLOTS_PER_TG; ++s) {
        const uint slot = slot_begin + s;
        const uint expert = winners[slot];
        const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
        const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
        const device uchar* gw_p = (const device uchar*)weights + exp_w + (size_t)col0 * WBYTES + lane * BPT;
        const device uchar* uw_p = (const device uchar*)weights + exp_w + (size_t)(INTER + col0) * WBYTES + lane * BPT;
        const device bfloat* gs_p = scales + exp_m + (size_t)col0 * GPROW + lane / 2u;
        const device bfloat* us_p = scales + exp_m + (size_t)(INTER + col0) * GPROW + lane / 2u;
        const device bfloat* gb_p = biases + exp_m + (size_t)col0 * GPROW + lane / 2u;
        const device bfloat* ub_p = biases + exp_m + (size_t)(INTER + col0) * GPROW + lane / 2u;
        float ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
        
        for (uint k = 0u; k < HIDDEN; k += BLK) {
            const uint2 wg0 = mtplx_stream_load((const device uint2*)gw_p);
            const uint2 wg1 = mtplx_stream_load((const device uint2*)(gw_p + WBYTES));
            const uint2 wu0 = mtplx_stream_load((const device uint2*)uw_p);
            const uint2 wu1 = mtplx_stream_load((const device uint2*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, wg0, float(*gs_p), float(*gb_p), ga, wg1, float(gs_p[GPROW]), float(gb_p[GPROW]), gb, wu0, float(*us_p), float(*ub_p), ua, wu1, float(us_p[GPROW]), float(ub_p[GPROW]), ub);
            gw_p += BLK * 4u / 8u; uw_p += BLK * 4u / 8u;
            gs_p += BLK / GROUP_SIZE; gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE; ub_p += BLK / GROUP_SIZE;
        }
        ga = simd_sum(ga); gb = simd_sum(gb); ua = simd_sum(ua); ub = simd_sum(ub);
        if (lane == 0u) {
            const size_t dst = (size_t)(row * TOP_K + slot) * INTER + col0;
            routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(bfloat(ua)));
            routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(bfloat(ub)));
        }
    }
    