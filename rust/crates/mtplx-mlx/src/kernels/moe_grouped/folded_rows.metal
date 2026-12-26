
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint y_id = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    const uint lane = thread_index_in_simdgroup;
    threadgroup bfloat up_tg[2][4][2];
    
    if (y_id >= @SPLITS@u) {
        
        const uint s_tile = (y_id - @SPLITS@u) * 64u + col_tile;
        if (s_tile >= 64u) return;
        const uint row_in_sg = lane / 8u;
        const uint k_lane = lane % 8u;
        const uint pair_col = s_tile * 8u + sg * 4u + row_in_sg;
        const uint srow = (is_up ? 512u : 0u) + pair_col;
        const device uchar* sw_row = (const device uchar*)shared_gu_w + (size_t)srow * 2048u;
        const device bfloat* ss_row = shared_gu_s + (size_t)srow * 32u;
        const device bfloat* sb_row = shared_gu_b + (size_t)srow * 32u;

        for (uint r_base = 0u; r_base < @ROWS@u; r_base += 2u) {
            float sres[2];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) sres[j] = 0.0f;
            for (uint g = k_lane; g < 32u; g += 8u) {
                const float s_sc = float(ss_row[g]);
                const float s_bi = float(sb_row[g]);
                for (uint sc = 0u; sc < 8u; ++sc) {
                    const uint k0 = g * 64u + sc * 8u;
                    const uint2 sww = *(const device uint2*)(sw_row + k0);
                    for (uint j = 0u; j < 2u; ++j) {
                        const uint r_idx = r_base + j;
                        if (r_idx < @ROWS@u) {
                            const device bfloat* sxc = value + (size_t)r_idx * 2048u + k0;
                            {
            float _a = 0.0f;
            _a += float(sxc[0]) * float(s_sc * uchar(sww.x & 0xffu) + s_bi);
            _a += float(sxc[1]) * float(s_sc * uchar((sww.x >> 8) & 0xffu) + s_bi);
            _a += float(sxc[2]) * float(s_sc * uchar((sww.x >> 16) & 0xffu) + s_bi);
            _a += float(sxc[3]) * float(s_sc * uchar((sww.x >> 24) & 0xffu) + s_bi);
            _a += float(sxc[4]) * float(s_sc * uchar(sww.y & 0xffu) + s_bi);
            _a += float(sxc[5]) * float(s_sc * uchar((sww.y >> 8) & 0xffu) + s_bi);
            _a += float(sxc[6]) * float(s_sc * uchar((sww.y >> 16) & 0xffu) + s_bi);
            _a += float(sxc[7]) * float(s_sc * uchar((sww.y >> 24) & 0xffu) + s_bi);
            sres[j] += _a;
        }
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                sres[j] += simd_shuffle_down(sres[j], 4);
                sres[j] += simd_shuffle_down(sres[j], 2);
                sres[j] += simd_shuffle_down(sres[j], 1);
            }
            if (is_up && k_lane == 0u) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) {
                    up_tg[sg][row_in_sg][j] = bfloat(sres[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_up && k_lane == 0u) {
                for (uint j = 0u; j < 2u; ++j) {
                    const uint r_idx = r_base + j;
                    if (r_idx < @ROWS@u) {
                        const bfloat gv = bfloat(sres[j]);
                        const float silu = float(silu_table[as_type<ushort>(gv)]);
                        shared_h[(size_t)r_idx * 512u + pair_col] = bfloat(silu * float(up_tg[sg][row_in_sg][j]));
                    }
                }
            }
            if (r_base + 2u < @ROWS@u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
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
    const ushort my_mag = as_type<ushort>(kLm4Mag[lane & 7u]);
    const device int8_t* sg_p = gu_signs + lane * VPT;
    const uint slot_begin = split * SLOTS_PER_TG;
    for (uint s = 0u; s < SLOTS_PER_TG; ++s) {
        const uint slot = slot_begin + s;
        const uint expert = winners[slot];
        const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
        const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
        const device uchar* gw_p = (const device uchar*)weights + exp_w + (size_t)col0 * WBYTES + lane * BPT;
        const device uchar* uw_p = (const device uchar*)weights + exp_w + (size_t)(INTER + col0) * WBYTES + lane * BPT;
        const device half* gs_p = scales + exp_m + (size_t)col0 * GPROW + lane / 2u;
        const device half* us_p = scales + exp_m + (size_t)(INTER + col0) * GPROW + lane / 2u;
        
        float ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
        
        for (uint k = 0u; k < HIDDEN; k += BLK) {
            const uint2 wg0 = mtplx_stream_load((const device uint2*)gw_p);
            const uint2 wg1 = mtplx_stream_load((const device uint2*)(gw_p + WBYTES));
            const uint2 wu0 = mtplx_stream_load((const device uint2*)uw_p);
            const uint2 wu1 = mtplx_stream_load((const device uint2*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, sg_p + k, lane, my_mag, wg0, float(*gs_p), ga, wg1, float(gs_p[GPROW]), gb, wu0, float(*us_p), ua, wu1, float(us_p[GPROW]), ub);
            gw_p += BLK * 4u / 8u; uw_p += BLK * 4u / 8u;
            gs_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
        }
        ga = simd_sum(ga); gb = simd_sum(gb); ua = simd_sum(ua); ub = simd_sum(ub);
        if (lane == 0u) {
            const size_t dst = (size_t)(row * TOP_K + slot) * INTER + col0;
            routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(bfloat(ua)));
            routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(bfloat(ub)));
        }
    }
    