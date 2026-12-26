
        const uint blk = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        
        if (blk == 128u) {
            const device bfloat* x_p = x + lane * 4u;
            const device uchar* w_p = (const device uchar*)gate_weights + lane * 4u;
            auto s_p = gate_scales + lane / 16u;
            auto b_p = gate_biases + lane / 16u;
            float ra = 0.0f;
            int k = 0;
            for (; k < 1920; k += 128) {
                const uint wa = *(const device uint*)w_p;
                sg_qdot_one(x_p + k, wa, float(*s_p), float(*b_p), ra);
                w_p += 128u;
                s_p += 2u;
                b_p += 2u;
            }
            const int rem = clamp(2048 - k - int(lane * 4u), 0, 4);
            if (rem > 0) {
                const uint wa = *(const device uint*)w_p;
                sg_qdot_one_safe(x_p + k, rem, wa, float(*s_p), float(*b_p), ra);
            }
            ra = simd_sum(ra);
            if (lane == 0u) shared_logits[0] = bfloat(ra);
            return;
        }
        const uint row0 = blk * 2u;
        const bool has_row1 = (row0 + 1u < 256u);
        const uint row1 = has_row1 ? (row0 + 1u) : row0;
        const size_t w_row1_off = has_row1 ? 2048u : 0u;
        const size_t s_row1_off = has_row1 ? 32u : 0u;
        const device bfloat* x_p = x + lane * 8u;
        const device uchar* w_p = (const device uchar*)router_weights + (size_t)row0 * 2048u + lane * 8u;
        const device bfloat* s_p = router_scales + (size_t)row0 * 32u + lane / 8u;
        const device bfloat* b_p = router_biases + (size_t)row0 * 32u + lane / 8u;
        float ra = 0.0f, rb = 0.0f;
        
            for (uint k = 0u; k < 2048u; k += 256u) {
                const uint2 wa = *(const device uint2*)w_p;
                const uint2 wb = *(const device uint2*)(w_p + w_row1_off);
                rt_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[s_row1_off]), float(b_p[s_row1_off]), rb);
                w_p += 256u;
                s_p += 4u;
                b_p += 4u;
            }
        ra = simd_sum(ra);
        rb = simd_sum(rb);
        if (lane == 0u) {
            logits[row0] = bfloat(ra);
            if (row0 + 1u < 256u) logits[row1] = bfloat(rb);
        }
        