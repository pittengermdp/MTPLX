
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint group_idx = threadgroup_position_in_grid.y;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    threadgroup bfloat up_tg[2][4][@CHUNK@];
    
    if (group_idx >= @PAIRS@u) {
        
        const uint s_tile = (group_idx - @PAIRS@u) * 64u + col_tile;
        if (s_tile >= 64u) return;
        const uint row_in_sg = lane / 8u;
        const uint k_lane = lane % 8u;
        const uint pair_col = s_tile * 8u + sg * 4u + row_in_sg;
        const uint srow = (is_up ? 512u : 0u) + pair_col;
        const device uchar* sw_row = (const device uchar*)shared_gu_w + (size_t)srow * 2048u;
        const device bfloat* ss_row = shared_gu_s + (size_t)srow * 32u;
        const device bfloat* sb_row = shared_gu_b + (size_t)srow * 32u;

        for (uint r_base = 0u; r_base < @ROWS@u; r_base += @CHUNK@u) {
            float sres[@CHUNK@];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < @CHUNK@u; ++j) sres[j] = 0.0f;
            for (uint g = k_lane; g < 32u; g += 8u) {
                const float s_sc = float(ss_row[g]);
                const float s_bi = float(sb_row[g]);
                for (uint sc = 0u; sc < 8u; ++sc) {
                    const uint k0 = g * 64u + sc * 8u;
                    const uint2 sww = *(const device uint2*)(sw_row + k0);
                    for (uint j = 0u; j < @CHUNK@u; ++j) {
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
            for (uint j = 0u; j < @CHUNK@u; ++j) {
                sres[j] += simd_shuffle_down(sres[j], 4);
                sres[j] += simd_shuffle_down(sres[j], 2);
                sres[j] += simd_shuffle_down(sres[j], 1);
            }
            if (is_up && k_lane == 0u) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < @CHUNK@u; ++j) {
                    up_tg[sg][row_in_sg][j] = bfloat(sres[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_up && k_lane == 0u) {
                for (uint j = 0u; j < @CHUNK@u; ++j) {
                    const uint r_idx = r_base + j;
                    if (r_idx < @ROWS@u) {
                        const bfloat gv = bfloat(sres[j]);
                        const float silu = float(silu_table[as_type<ushort>(gv)]);
                        shared_h[(size_t)r_idx * 512u + pair_col] = bfloat(silu * float(up_tg[sg][row_in_sg][j]));
                    }
                }
            }
            if (r_base + @CHUNK@u < @ROWS@u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    
    }

    if (group_idx >= num_unique[0]) return;
    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    // Single-pass gate+up: each simdgroup owns 2 (gate, up) pairs sharing (xv, xsum),
    // zero up_tg staging, zero threadgroup_barrier inside the routed loop.
    const uint col0 = col_tile * 8u + sg_full * 2u;
    const uint expert = unique_experts[group_idx];
    const ushort my_mag = as_type<ushort>(kLm4Mag[lane & 7u]);
    const device int8_t* sg_p = gu_signs + lane * VPT;

    const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
    const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
    const device uchar* gw_row0 = (const device uchar*)weights + exp_w + (size_t)col0 * WBYTES + lane * BPT;
    const device uchar* uw_row0 = (const device uchar*)weights + exp_w + (size_t)(INTER + col0) * WBYTES + lane * BPT;
    const device half* gs_row0 = scales + exp_m + (size_t)col0 * GPROW + lane / 2u;
    const device half* us_row0 = scales + exp_m + (size_t)(INTER + col0) * GPROW + lane / 2u;
    

    for (uint base = start; base < end; base += 4u) {
        const uint cnt = min(4u, end - base);
        (void)cnt;
        const uint p0 = pair_indices[base];
        const uint p1 = (cnt > 1u) ? pair_indices[base + 1u] : p0;
        const uint p2 = (cnt > 2u) ? pair_indices[base + 2u] : p0;
        const uint p3 = (cnt > 3u) ? pair_indices[base + 3u] : p0;
        const device bfloat* x0 = value + (size_t)(p0 / TOP_K) * HIDDEN + lane * VPT;
        const device bfloat* x1 = value + (size_t)(p1 / TOP_K) * HIDDEN + lane * VPT;
        const device bfloat* x2 = value + (size_t)(p2 / TOP_K) * HIDDEN + lane * VPT;
        const device bfloat* x3 = value + (size_t)(p3 / TOP_K) * HIDDEN + lane * VPT;

        const device uchar* gw_p = gw_row0;
        const device uchar* uw_p = uw_row0;
        const device half* gs_p = gs_row0;
        const device half* us_p = us_row0;
        

        float g0a = 0.0f, g0b = 0.0f, u0a = 0.0f, u0b = 0.0f;
        float g1a = 0.0f, g1b = 0.0f, u1a = 0.0f, u1b = 0.0f;
        float g2a = 0.0f, g2b = 0.0f, u2a = 0.0f, u2b = 0.0f;
        float g3a = 0.0f, g3b = 0.0f, u3a = 0.0f, u3b = 0.0f;
        
        for (uint k = 0u; k < HIDDEN; k += BLK) {
            const uint2 wg0 = mtplx_stream_load((const device uint2*)gw_p);
            const uint2 wg1 = mtplx_stream_load((const device uint2*)(gw_p + WBYTES));
            const uint2 wu0 = mtplx_stream_load((const device uint2*)uw_p);
            const uint2 wu1 = mtplx_stream_load((const device uint2*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p);
            const float sg1 = float(gs_p[GPROW]);
            const float su0 = float(*us_p);
            const float su1 = float(us_p[GPROW]);
            r_qdot_quad(x0 + k, sg_p + k, lane, my_mag, wg0, sg0, g0a, wg1, sg1, g0b, wu0, su0, u0a, wu1, su1, u0b);
            if (cnt > 1u) r_qdot_quad(x1 + k, sg_p + k, lane, my_mag, wg0, sg0, g1a, wg1, sg1, g1b, wu0, su0, u1a, wu1, su1, u1b);
            if (cnt > 2u) r_qdot_quad(x2 + k, sg_p + k, lane, my_mag, wg0, sg0, g2a, wg1, sg1, g2b, wu0, su0, u2a, wu1, su1, u2b);
            if (cnt > 3u) r_qdot_quad(x3 + k, sg_p + k, lane, my_mag, wg0, sg0, g3a, wg1, sg1, g3b, wu0, su0, u3a, wu1, su1, u3b);
            gw_p += BLK * 4u / 8u;
            uw_p += BLK * 4u / 8u;
            gs_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
        }

        #define WRITE_SP_GLU2(pvar, ga_v, gb_v, ua_v, ub_v) { \
            const float ga = simd_sum(ga_v), gb = simd_sum(gb_v); \
            const float ua = simd_sum(ua_v), ub = simd_sum(ub_v); \
            if (lane == 0u) { \
                const size_t dst = (size_t)(pvar) * INTER + col0; \
                routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(bfloat(ua))); \
                routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(bfloat(ub))); \
            } \
        }
        WRITE_SP_GLU2(p0, g0a, g0b, u0a, u0b);
        if (cnt > 1u) WRITE_SP_GLU2(p1, g1a, g1b, u1a, u1b);
        if (cnt > 2u) WRITE_SP_GLU2(p2, g2a, g2b, u2a, u2b);
        if (cnt > 3u) WRITE_SP_GLU2(p3, g3a, g3b, u3a, u3b);
        #undef WRITE_SP_GLU2
    }
    