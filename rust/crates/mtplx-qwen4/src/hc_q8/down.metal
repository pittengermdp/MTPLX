
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row = (int)threadgroup_position_in_grid.x;
    if (row >= N_TOTAL) return;

    const uint q = lane & 3u;
    const int g_in_sg = (int)(lane >> 2);
    constexpr int STEP_G = SG_PER_TG * 8;

    float acc[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        acc[m] = 0.0f;
    }

    const device uint32_t* wq_row = w1_q + (size_t)row * (K / 4);
    const device T* ws_row = w1_s + (size_t)row * NG;
    const device T* wb_row = w1_b + (size_t)row * NG;

    int g = (int)sg * 8 + g_in_sg;
#if HC_DOWN_UNROLL2
    for (; g + STEP_G < NG; g += STEP_G * 2) {
        const int g1 = g + STEP_G;
        const uint4 wq0 = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
        const T ws0 = ws_row[g];
        const T wb0 = wb_row[g];
        const uint4 wq1 = *reinterpret_cast<const device uint4*>(wq_row + g1 * 16 + q * 4);
        const T ws1 = ws_row[g1];
        const T wb1 = wb_row[g1];

        {
            const float4 w0 = hc_deq8_f4(wq0.x, ws0, wb0);
            const float4 w1 = hc_deq8_f4(wq0.y, ws0, wb0);
            const float4 w2 = hc_deq8_f4(wq0.z, ws0, wb0);
            const float4 w3 = hc_deq8_f4(wq0.w, ws0, wb0);
            const int x_off = g * 64 + (int)q * 16;
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const device uint4* xp = reinterpret_cast<const device uint4*>(normed + (size_t)m * K + x_off);
                const uint4 r0 = xp[0];
                const uint4 r1 = xp[1];
                acc[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                        + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)))
                        + dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                        + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
            }
        }
        {
            const float4 w0 = hc_deq8_f4(wq1.x, ws1, wb1);
            const float4 w1 = hc_deq8_f4(wq1.y, ws1, wb1);
            const float4 w2 = hc_deq8_f4(wq1.z, ws1, wb1);
            const float4 w3 = hc_deq8_f4(wq1.w, ws1, wb1);
            const int x_off = g1 * 64 + (int)q * 16;
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const device uint4* xp = reinterpret_cast<const device uint4*>(normed + (size_t)m * K + x_off);
                const uint4 r0 = xp[0];
                const uint4 r1 = xp[1];
                acc[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                        + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)))
                        + dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                        + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
            }
        }
    }
#endif
    for (; g < NG; g += STEP_G) {
        const uint4 wq = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
        const T ws = ws_row[g];
        const T wb = wb_row[g];
        const float4 w0 = hc_deq8_f4(wq.x, ws, wb);
        const float4 w1 = hc_deq8_f4(wq.y, ws, wb);
        const float4 w2 = hc_deq8_f4(wq.z, ws, wb);
        const float4 w3 = hc_deq8_f4(wq.w, ws, wb);
        const int x_off = g * 64 + (int)q * 16;
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            const device uint4* xp = reinterpret_cast<const device uint4*>(normed + (size_t)m * K + x_off);
            const uint4 r0 = xp[0];
            const uint4 r1 = xp[1];
            acc[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                    + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)))
                    + dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                    + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
        }
    }

    threadgroup float tg_red[SG_PER_TG][ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) {
            tg_red[sg][m] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < (uint)ROWS) {
        const int m = (int)lane;
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < SG_PER_TG; ++s) {
            tot += tg_red[s][m];
        }
        const float v = tot * INV_HC;
#if HC_HAS_INJECT
        if (row < LOWRANK) {
            small_out[(size_t)m * LOWRANK + row] = static_cast<T>(v / (1.0f + metal::exp(-v)));
        } else {
            inject_out[(size_t)m * HC + (row - LOWRANK)] = static_cast<T>(2.0f / (1.0f + metal::exp(-v)));
        }
#else
        small_out[(size_t)m * LOWRANK + row] = static_cast<T>(v / (1.0f + metal::exp(-v)));
#endif
    }
