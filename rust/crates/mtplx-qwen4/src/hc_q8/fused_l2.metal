
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    constexpr int COLS_PER_TG = 32 / LANES_PER_COL;
    constexpr int G_STEP = LANES_PER_COL / 4;

    const int sub_col = (int)(lane / LANES_PER_COL);
    const uint sub_lane = lane & (LANES_PER_COL - 1u);
    const uint q = sub_lane & 3u;
    const int g_local = (int)(sub_lane >> 2);

    const int d0 = (int)threadgroup_position_in_grid.x * COLS_PER_TG;
    const int d = d0 + sub_col;
    const int h = (int)sg;

    float dot_m[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        dot_m[m] = 0.0f;
    }

    if (d < D) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        const device uint32_t* wq_row = w2_q + wrow * (LOWRANK / 4);
        const device T* ws_row = w2_s + wrow * NG;
        const device T* wb_row = w2_b + wrow * NG;

        for (int g = g_local; g < NG; g += G_STEP) {
            const T s = ws_row[g];
            const T b = wb_row[g];
            const uint4 wq = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
            const int x_off = g * 64 + (int)q * 16;
            {
                const float4 w0 = hc_deq8_f4(wq.x, s, b);
                const float4 w1 = hc_deq8_f4(wq.y, s, b);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const uint4 r0 = reinterpret_cast<const device uint4*>(small_in + (size_t)m * LOWRANK + x_off)[0];
                    dot_m[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                              + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)));
                }
            }
            {
                const float4 w2 = hc_deq8_f4(wq.z, s, b);
                const float4 w3 = hc_deq8_f4(wq.w, s, b);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const uint4 r1 = reinterpret_cast<const device uint4*>(small_in + (size_t)m * LOWRANK + x_off)[1];
                    dot_m[m] += dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                              + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        float v = dot_m[m];
#if LANES_PER_COL >= 16
        v += simd_shuffle_xor(v, 8);
#endif
#if LANES_PER_COL >= 8
        v += simd_shuffle_xor(v, 4);
#endif
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        dot_m[m] = v;
    }

    threadgroup float tg_mix[HC][ROWS][COLS_PER_TG];
    if (d < D && sub_lane < (uint)ROWS) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        const float gw = float(gamma[wrow]);
        #pragma unroll
        for (int m0 = 0; m0 < ROWS; m0 += LANES_PER_COL) {
            const int m = m0 + (int)sub_lane;
            if (m < ROWS) {
                float dm = 0.0f;
                #pragma unroll
                for (int k = 0; k < LANES_PER_COL; ++k) {
                    if (m0 + k < ROWS && sub_lane == (uint)k) {
                        dm = dot_m[m0 + k];
                    }
                }
                const float gate = 1.0f / (1.0f + metal::exp(-dm));
                const float inv = inv_rms_in[(size_t)m * HC + h];
                const float sv = float(stream_in[(size_t)m * HCD + wrow]);
                tg_mix[h][m][sub_col] = gate * (sv * inv * gw);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    const uint total_out = (uint)(COLS_PER_TG * ROWS);
    for (uint idx = tid; idx < total_out; idx += (uint)(HC * 32)) {
        const int m = (int)(idx / (uint)COLS_PER_TG);
        const int sc = (int)(idx & (uint)(COLS_PER_TG - 1));
        const int dc = d0 + sc;
        if (dc < D) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < HC; ++s) {
                sum += tg_mix[s][m][sc];
            }
            mixed[(size_t)m * D + dc] = static_cast<T>(sum * INV_HC);
        }
    }
