
    constexpr uint NPAIRS = uint(HC) / 2u;
    constexpr uint TOTAL_SGS = NPAIRS * uint(K_SGS);
    static_assert(TOTAL_SGS * 32u <= 256u, "NAX up threadgroup must stay <= 256 threads");
#if K_SGS == 1
    static_assert(NPAIRS * uint(ROWS) * 64u <= 24576u, "NAX up TG SRAM must stay <= 24 KiB");
#else
    static_assert(uint(HC) * uint(K_SGS) * uint(ROWS) * 64u <= 24576u, "NAX up TG SRAM must stay <= 24 KiB");
#endif

    const uint tg_x = threadgroup_position_in_grid.x;
    const uint d0 = tg_x * 16u;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const uint tid = sg * 32u + uint(lane);
    const uint pair = sg / uint(K_SGS);
    const uint ksg = sg % uint(K_SGS);
    const short2 sc = hc_q8_nax_coord(lane);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
    auto ct_a = mm.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = mm.get_right_input_cooperative_tensor<T, T, float>();
    auto acc = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) {
        acc[e] = 0.0f;
    }

    const int r0 = int(sc.y);
    const int r1 = int(sc.y) + 8;
    const bool live0 = r0 < ROWS;
    const bool live1 = (ROWS > 8) && (r1 < ROWS);
    if (!live0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[c] = T(0);
            ct_a[8 + c] = T(0);
        }
    }
    if (!live1) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[4 + c] = T(0);
            ct_a[12 + c] = T(0);
        }
    }
    const device T* sp0 = small_in + (size_t)(live0 ? r0 : 0) * LOWRANK + (size_t)(2 * int(sc.x));
    const device T* sp1 = small_in + (size_t)(live1 ? r1 : 0) * LOWRANK + (size_t)(2 * int(sc.x));
    const device uint8_t* w_u8 = reinterpret_cast<const device uint8_t*>(w2_q);
    const uint s_base = pair * 2u;

    for (uint g = ksg; g < uint(NG); g += uint(K_SGS)) {
        const uint k0 = g * 64u;
        T scv[4];
        T biv[4];
        uint2 wl[4];
        uint2 wh[4];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            const uint wr = (s_base + uint(p >> 1)) * uint(D) + d0 + uint(int(sc.y) + (p & 1) * 8);
            scv[p] = w2_s[(size_t)wr * NG + g];
            biv[p] = w2_b[(size_t)wr * NG + g];
            const device uint8_t* wp = w_u8 + (size_t)wr * LOWRANK + k0 + uint(2 * int(sc.x));
            wl[p] = *reinterpret_cast<const device uint2*>(wp);
            wh[p] = *reinterpret_cast<const device uint2*>(wp + 32u);
        }
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(wl[p], scv[p], biv[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(sp0 + k0, ct_a, 0);
        if (live1) hc_q8_load_a_pair(sp1 + k0, ct_a, 4);
        mm.run(ct_a, ct_b, acc);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(wh[p], scv[p], biv[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(sp0 + k0 + 32u, ct_a, 0);
        if (live1) hc_q8_load_a_pair(sp1 + k0 + 32u, ct_a, 4);
        mm.run(ct_a, ct_b, acc);
    }

    const uint q4 = uint(sc.x) >> 2u;
#if K_SGS == 1
    threadgroup float4 tg_p[NPAIRS][ROWS][4];
    const uint dc = d0 + uint(sc.x);
    if (live0) {
        const size_t nb = (size_t)r0 * HCD + (size_t)s_base * D + dc;
        const float4 g0 = 1.0f / (1.0f + metal::exp(-float4(acc[0], acc[1], acc[2], acc[3])));
        const float4 g1 = 1.0f / (1.0f + metal::exp(-float4(acc[8], acc[9], acc[10], acc[11])));
        tg_p[pair][r0][q4] = g0 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb))
                           + g1 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb + D));
    }
    if (live1) {
        const size_t nb = (size_t)r1 * HCD + (size_t)s_base * D + dc;
        const float4 g0 = 1.0f / (1.0f + metal::exp(-float4(acc[4], acc[5], acc[6], acc[7])));
        const float4 g1 = 1.0f / (1.0f + metal::exp(-float4(acc[12], acc[13], acc[14], acc[15])));
        tg_p[pair][r1][q4] = g0 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb))
                           + g1 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb + D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(ROWS) * 4u; idx += TOTAL_SGS * 32u) {
        const uint gm = idx >> 2u;
        const uint gq = idx & 3u;
        float4 sum = tg_p[0][gm][gq];
        #pragma unroll
        for (uint pr = 1u; pr < NPAIRS; ++pr) {
            sum += tg_p[pr][gm][gq];
        }
        *reinterpret_cast<device vec<T, 4>*>(mixed + (size_t)gm * D + d0 + gq * 4u) = vec<T, 4>(sum * INV_HC);
    }
#else
    threadgroup float4 tg_k[HC][K_SGS][ROWS][4];
    if (live0) {
        tg_k[s_base + 0u][ksg][r0][q4] = float4(acc[0], acc[1], acc[2], acc[3]);
        tg_k[s_base + 1u][ksg][r0][q4] = float4(acc[8], acc[9], acc[10], acc[11]);
    }
    if (live1) {
        tg_k[s_base + 0u][ksg][r1][q4] = float4(acc[4], acc[5], acc[6], acc[7]);
        tg_k[s_base + 1u][ksg][r1][q4] = float4(acc[12], acc[13], acc[14], acc[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(ROWS) * 4u; idx += TOTAL_SGS * 32u) {
        const uint gm = idx >> 2u;
        const uint gq = idx & 3u;
        const uint dc = d0 + gq * 4u;
        float4 sum(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < uint(HC); ++s) {
            float4 dot4(0.0f);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < uint(K_SGS); ++k) {
                dot4 += tg_k[s][k][gm][gq];
            }
            const float4 g4 = 1.0f / (1.0f + metal::exp(-dot4));
            const float4 n4 = float4(*reinterpret_cast<const device vec<T, 4>*>(
                normed + (size_t)gm * HCD + (size_t)s * D + dc));
            sum = fma(g4, n4, sum);
        }
        *reinterpret_cast<device vec<T, 4>*>(mixed + (size_t)gm * D + dc) = vec<T, 4>(sum * INV_HC);
    }
#endif
