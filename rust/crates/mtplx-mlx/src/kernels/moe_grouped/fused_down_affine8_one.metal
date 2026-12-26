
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
        const device bfloat* sx_p = shared_h + lane * 8u;
        const device uchar* sw_p = (const device uchar*)shared_w + (size_t)col0 * 512u + lane * 8u;
        const device bfloat* ss_p = shared_s + (size_t)col0 * 8u + lane / 8u;
        const device bfloat* sb_p = shared_b + (size_t)col0 * 8u + lane / 8u;
        float sa = 0.0f, sbb = 0.0f, sc = 0.0f, sd = 0.0f;
        
            for (uint k = 0u; k < 512u; k += 256u) {
                const uint2 wa = *(const device uint2*)sw_p;
                const uint2 wb = *(const device uint2*)(sw_p + 512u);
                const uint2 wc = *(const device uint2*)(sw_p + 2u * 512u);
                const uint2 wd = *(const device uint2*)(sw_p + 3u * 512u);
                s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[8u]), float(sb_p[8u]), sbb, wc, float(ss_p[2u * 8u]), float(sb_p[2u * 8u]), sc, wd, float(ss_p[3u * 8u]), float(sb_p[3u * 8u]), sd);
                sw_p += 256u;
                ss_p += 4u;
                sb_p += 4u;
            }
        sa = simd_sum(sa); sbb = simd_sum(sbb); sc = simd_sum(sc); sd = simd_sum(sd);
        if (lane == 0u) {
            sh_dots[0] = bfloat(sa); sh_dots[1] = bfloat(sbb);
            sh_dots[2] = bfloat(sc); sh_dots[3] = bfloat(sd);
        }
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
    