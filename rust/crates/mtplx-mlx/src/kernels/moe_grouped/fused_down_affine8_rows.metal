
    const uint col0 = threadgroup_position_in_grid.x * 4u;
    const uint row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup bfloat dots[TOP_K][4];
    threadgroup bfloat sh_dots[4];

    if (sg < ROUTED_SGS) {
        
        
        for (uint slot = sg; slot < TOP_K; slot += ROUTED_SGS) {
            const uint pair = row * TOP_K + slot;
            const uint expert = expert_ids[pair];
            const device bfloat* x_p = routed_h + (size_t)pair * INTER + lane * VPT;
            const size_t row_base = (size_t)expert * HIDDEN + col0;
            const device uchar* w_p = (const device uchar*)weights + row_base * WBYTES + lane * BPT;
            const device bfloat* s_p = scales + row_base * GPROW + lane / 8u;
            const device bfloat* b_p = biases + row_base * GPROW + lane / 8u;
            
            float ra = 0.0f, rb = 0.0f, rc = 0.0f, rd = 0.0f;
            for (uint k = 0u; k < INTER; k += BLK) {
                const uint2 wa = mtplx_stream_load((const device uint2*)w_p);
                const uint2 wb = mtplx_stream_load((const device uint2*)(w_p + WBYTES));
                const uint2 wc = mtplx_stream_load((const device uint2*)(w_p + 2u * WBYTES));
                const uint2 wd = mtplx_stream_load((const device uint2*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p), bia = float(*b_p);
                const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);
                r_qdot_quad(x_p + k, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
                w_p += BLK * 8u / 8u;
                s_p += BLK / GROUP_SIZE;
                b_p += BLK / GROUP_SIZE;
            }
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd);
            if (lane == 0u) {
                dots[slot][0] = bfloat(da); dots[slot][1] = bfloat(db);
                dots[slot][2] = bfloat(dc); dots[slot][3] = bfloat(dd);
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
    