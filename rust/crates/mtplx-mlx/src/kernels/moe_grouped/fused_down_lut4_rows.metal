
    const uint col0 = threadgroup_position_in_grid.x * 4u;
    const uint row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup bfloat dots[TOP_K][4];
    threadgroup bfloat sh_dots[4];

    if (sg < ROUTED_SGS) {
        const ushort my_mag = as_type<ushort>(kLm4Mag[lane & 7u]);
        const device int8_t* sg_p = down_signs + lane * VPT;
        for (uint slot = sg; slot < TOP_K; slot += ROUTED_SGS) {
            const uint pair = row * TOP_K + slot;
            const uint expert = expert_ids[pair];
            const device bfloat* x_p = routed_h + (size_t)pair * INTER + lane * VPT;
            const size_t row_base = (size_t)expert * HIDDEN + col0;
            const device uchar* w_p = (const device uchar*)weights + row_base * WBYTES + lane * BPT;
            const device half* s_p = scales + row_base * GPROW + lane / 2u;
            
            
            float res[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint k = 0u; k < INTER; k += 512u) {
                float xt[16];
                r_load_x(x_p + k, sg_p + k, lane, xt);
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) {
                    const uint2 w2 = mtplx_stream_load((const device uint2*)(w_p + out * WBYTES));
                    res[out] = fma(float(s_p[out * GPROW]), r_lm4_dot16(w2, xt, my_mag), res[out]);
                }
                w_p += 256u;
                s_p += 512u / GROUP_SIZE;
            }
            #pragma clang loop unroll(full)
            for (uint out = 0u; out < 4u; ++out) res[out] = simd_sum(res[out]);
            if (lane == 0u) {
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) dots[slot][out] = bfloat(res[out]);
            }
        }
    
    } else {
        const uint d_out = lane / 8u;
        const uint k_lane = lane % 8u;
        const uint col_sh = col0 + d_out;
        const device uchar* wrow = (const device uchar*)shared_w + (size_t)col_sh * 512u;
        const device bfloat* srow = shared_s + (size_t)col_sh * 8u;
        const device bfloat* brow = shared_b + (size_t)col_sh * 8u;
        const device bfloat* x_sh = shared_h + (size_t)row * 512u;
        float sh_res = 0.0f;
        for (uint g = k_lane; g < 8u; g += 8u) {
            const float sc = float(srow[g]);
            const float bi = float(brow[g]);
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < 8u; ++sub) {
                const uint k0 = g * 64u + sub * 8u;
                const device bfloat* xc = x_sh + k0;
                const uint2 sww = *(const device uint2*)(wrow + k0);
                {
            float _a = 0.0f;
            _a += float(xc[0]) * float(sc * uchar(sww.x & 0xffu) + bi);
            _a += float(xc[1]) * float(sc * uchar((sww.x >> 8) & 0xffu) + bi);
            _a += float(xc[2]) * float(sc * uchar((sww.x >> 16) & 0xffu) + bi);
            _a += float(xc[3]) * float(sc * uchar((sww.x >> 24) & 0xffu) + bi);
            _a += float(xc[4]) * float(sc * uchar(sww.y & 0xffu) + bi);
            _a += float(xc[5]) * float(sc * uchar((sww.y >> 8) & 0xffu) + bi);
            _a += float(xc[6]) * float(sc * uchar((sww.y >> 16) & 0xffu) + bi);
            _a += float(xc[7]) * float(sc * uchar((sww.y >> 24) & 0xffu) + bi);
            sh_res += _a;
        }
            }
        }
        sh_res += simd_shuffle_down(sh_res, 4);
        sh_res += simd_shuffle_down(sh_res, 2);
        sh_res += simd_shuffle_down(sh_res, 1);
        if (k_lane == 0u) sh_dots[d_out] = bfloat(sh_res);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out = sg * 32u + lane;
    if (out < 4u) {
        bfloat routed_value = bfloat(0.0f);
        for (uint first = 0u; first < min(TOP_K, 8u); ++first) {
            bfloat part = bfloat(0.0f);
            for (uint slot = first; slot < TOP_K; slot += 8u) {
                const bfloat prod = bfloat(float(dots[slot][out]) * float(route_scores[row * TOP_K + slot]));
                part = bfloat(float(prod) + float(part));
            }
            routed_value = (first == 0u) ? part : bfloat(float(part) + float(routed_value));
        }
        
        const bfloat gate_val = shared_factor[row];
        const bfloat gated_shared = bfloat(float(gate_val) * float(sh_dots[out]));
        const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));
        const uint col = col0 + out;
        
        for (uint stream = 0u; stream < 4u; ++stream) {
            const size_t h_idx = ((size_t)row * 4u + stream) * HIDDEN + col;
            const bfloat prod = bfloat(float(block_out) * float(inject[row * 4u + stream]));
            output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
        }
    }
    