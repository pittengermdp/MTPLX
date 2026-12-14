
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = (int)threadgroup_position_in_grid.x;
    const int row0 = tg * NR;
    if (row0 >= N_TOTAL) return;

    constexpr int NG_STREAM = D / 64;
    constexpr int N_TGS = (N_TOTAL + NR - 1) / NR;
    const int h = (int)sg;

#if HC_PENDING
    // Pending stream write is deferred to the bottom of the kernel (after all
    // device reads of `x` and `block_out` complete) so memory-aliasing checks
    // never stall the hot GEMV loads behind unprovably-disjoint stores.
#endif

    const uint q = lane & 3u;
    const int g_in_sg = (int)(lane >> 2);
    const int g_stream_base = h * NG_STREAM;

    float acc[NR][ROWS];
    float ssq[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        ssq[m] = 0.0f;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r][m] = 0.0f;
        }
    }

    // Prefetch first group's quantized weights/scales/biases into registers
    // before entering the row loop to hide DRAM load latency.
    uint4 wq_cur[NR];
    float ws_cur[NR];
    float wb_cur[NR];
    if (g_in_sg < NG_STREAM) {
        const int g0_idx = g_stream_base + g_in_sg;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < N_TOTAL) {
                const device uint32_t* wq_row = w1_q + (size_t)row * (K / 4);
                wq_cur[r] = *reinterpret_cast<const device uint4*>(wq_row + g0_idx * 16 + q * 4);
                ws_cur[r] = float(w1_s[(size_t)row * NG + g0_idx]);
                wb_cur[r] = float(w1_b[(size_t)row * NG + g0_idx]);
            } else {
                wq_cur[r] = uint4(0u);
                ws_cur[r] = 0.0f;
                wb_cur[r] = 0.0f;
            }
        }
    }

    for (int gs = g_in_sg; gs < NG_STREAM; gs += 8) {
        const int d_off = gs * 64 + (int)q * 16;
        const int k_off = h * D + d_off;

        uint4 wq[NR];
        float ws[NR];
        float wb[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            wq[r] = wq_cur[r];
            ws[r] = ws_cur[r];
            wb[r] = wb_cur[r];
        }
        const int gs_next = gs + 8;
        if (gs_next < NG_STREAM) {
            const int g_next = g_stream_base + gs_next;
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int row = row0 + r;
                if (row < N_TOTAL) {
                    const device uint32_t* wq_row = w1_q + (size_t)row * (K / 4);
                    wq_cur[r] = *reinterpret_cast<const device uint4*>(wq_row + g_next * 16 + q * 4);
                    ws_cur[r] = float(w1_s[(size_t)row * NG + g_next]);
                    wb_cur[r] = float(w1_b[(size_t)row * NG + g_next]);
                }
            }
        }

        // Half 0 (elements 0..7): dequantize + fold gamma ONCE across all M rows
        {
            const uint4 gm0 = reinterpret_cast<const device uint4*>(gamma + k_off)[0];
            const float4 g0 = float4(as_type<vec<T, 4>>(gm0.xy));
            const float4 g1 = float4(as_type<vec<T, 4>>(gm0.zw));
            float4 wa[NR];
            float4 wb_h[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                wa[r]   = fma(float4(as_type<uchar4>(wq[r].x)), ws[r], wb[r]) * g0;
                wb_h[r] = fma(float4(as_type<uchar4>(wq[r].y)), ws[r], wb[r]) * g1;
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 r0 = reinterpret_cast<const device uint4*>(x + (size_t)m * K + k_off)[0];
                vec<T, 4> x0 = as_type<vec<T, 4>>(r0.xy);
                vec<T, 4> x1 = as_type<vec<T, 4>>(r0.zw);
#if HC_PENDING
                const uint4 b0 = reinterpret_cast<const device uint4*>(block_out + (size_t)m * D + d_off)[0];
                const T jt = inject_in[(size_t)m * HC + h];
                x0 = hc_pending_add4(x0, as_type<vec<T, 4>>(b0.xy), jt);
                x1 = hc_pending_add4(x1, as_type<vec<T, 4>>(b0.zw), jt);
#endif
                const float4 f0 = float4(x0);
                const float4 f1 = float4(x1);
                ssq[m] += dot(f0, f0) + dot(f1, f1);
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    acc[r][m] += dot(wa[r], f0) + dot(wb_h[r], f1);
                }
            }
        }

        // Half 1 (elements 8..15): reuses the exact same weight/activation registers
        {
            const uint4 gm1 = reinterpret_cast<const device uint4*>(gamma + k_off)[1];
            const float4 g2 = float4(as_type<vec<T, 4>>(gm1.xy));
            const float4 g3 = float4(as_type<vec<T, 4>>(gm1.zw));
            float4 wa[NR];
            float4 wb_h[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                wa[r]   = fma(float4(as_type<uchar4>(wq[r].z)), ws[r], wb[r]) * g2;
                wb_h[r] = fma(float4(as_type<uchar4>(wq[r].w)), ws[r], wb[r]) * g3;
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 r1 = reinterpret_cast<const device uint4*>(x + (size_t)m * K + k_off)[1];
                vec<T, 4> x2 = as_type<vec<T, 4>>(r1.xy);
                vec<T, 4> x3 = as_type<vec<T, 4>>(r1.zw);
#if HC_PENDING
                const uint4 b1 = reinterpret_cast<const device uint4*>(block_out + (size_t)m * D + d_off)[1];
                const T jt = inject_in[(size_t)m * HC + h];
                x2 = hc_pending_add4(x2, as_type<vec<T, 4>>(b1.xy), jt);
                x3 = hc_pending_add4(x3, as_type<vec<T, 4>>(b1.zw), jt);
#endif
                const float4 f2 = float4(x2);
                const float4 f3 = float4(x3);
                ssq[m] += dot(f2, f2) + dot(f3, f3);
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    acc[r][m] += dot(wa[r], f2) + dot(wb_h[r], f3);
                }
            }
        }
    }

    threadgroup float tg_red[NR][HC][ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const float ss = simd_sum(ssq[m]);
        const float inv = (lane == 0u)
            ? metal::precise::rsqrt(metal::precise::divide(ss, float(D)) + NORM_EPS)
            : 0.0f;
        if (lane == 0u && tg == 0) {
            inv_rms_out[(size_t)m * HC + h] = inv;
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float sa = simd_sum(acc[r][m]);
            if (lane == 0u) {
                tg_red[r][h][m] = sa * inv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < (uint)ROWS) {
        const int m = (int)lane;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < N_TOTAL) {
                float tot = 0.0f;
                #pragma unroll
                for (int s = 0; s < HC; ++s) {
                    tot += tg_red[r][s][m];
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
        }
    }

#if HC_PENDING
    // Deferred exact two-step 16-bit residual write:
    //   written[m, h, d] = T(x[m, h, d] + T(block_out[m, d] * inject_in[m, h]))
    // Placed after the GEMV loop so device stores never stall hot GEMV reads.
    for (int m_wr = tg; m_wr < ROWS; m_wr += N_TGS) {
        const T jt = inject_in[(size_t)m_wr * HC + h];
        const size_t x_base = (size_t)m_wr * K + (size_t)h * D;
        const size_t b_base = (size_t)m_wr * D;
        for (uint e = lane * 8u; e < (uint)D; e += 256u) {
            const uint4 xu = *reinterpret_cast<const device uint4*>(x + x_base + e);
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + e);
            const vec<T, 4> v0 = hc_pending_add4(
                as_type<vec<T, 4>>(xu.xy), as_type<vec<T, 4>>(bu.xy), jt);
            const vec<T, 4> v1 = hc_pending_add4(
                as_type<vec<T, 4>>(xu.zw), as_type<vec<T, 4>>(bu.zw), jt);
            uint4 outu;
            outu.xy = as_type<uint2>(v0);
            outu.zw = as_type<uint2>(v1);
            *reinterpret_cast<device uint4*>(written + x_base + e) = outu;
        }
    }
#endif
