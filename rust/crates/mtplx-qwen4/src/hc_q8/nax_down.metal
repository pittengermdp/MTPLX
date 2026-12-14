
    static_assert(N_SGS * 32 <= 256, "NAX down threadgroup must stay <= 256 threads");
    static_assert(N_SGS * ROWS * 32 * 4 <= 24576, "NAX down TG SRAM must stay <= 24 KiB");

    const uint tg = threadgroup_position_in_grid.x;
    const uint n_tile = tg / uint(SK);
    const uint sk = tg % uint(SK);
    const uint n0 = n_tile * 32u;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const short2 sc = hc_q8_nax_coord(lane);
    const bool full_tile = (n0 + 32u <= uint(N_TOTAL));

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
    const device T* np0 = normed + (size_t)(live0 ? r0 : 0) * K + (size_t)(2 * int(sc.x));
    const device T* np1 = normed + (size_t)(live1 ? r1 : 0) * K + (size_t)(2 * int(sc.x));
    const device uint8_t* w_u8 = reinterpret_cast<const device uint8_t*>(w1_q);
    const device uint8_t* wp[4];
    const device T* wsp[4];
    const device T* wbp[4];
    bool clive[4];
    #pragma clang loop unroll(full)
    for (int p = 0; p < 4; ++p) {
        const uint cn = n0 + uint((p >> 1) * 16 + int(sc.y) + (p & 1) * 8);
        clive[p] = full_tile || (cn < uint(N_TOTAL));
        const uint safe_cn = clive[p] ? cn : 0u;
        wp[p] = w_u8 + (size_t)safe_cn * K + uint(2 * int(sc.x));
        wsp[p] = w1_s + (size_t)safe_cn * NG;
        wbp[p] = w1_b + (size_t)safe_cn * NG;
    }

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

    const uint gps = (uint(NG) + uint(SK) - 1u) / uint(SK);
    const uint g_begin = min(uint(NG), sk * gps);
    const uint g_end = min(uint(NG), (sk + 1u) * gps);
    for (uint g = g_begin + sg; g < g_end; g += uint(N_SGS)) {
        const uint k0 = g * 64u;
        T sc_v[4];
        T bi_v[4];
        uint2 w_lo[4];
        uint2 w_hi[4];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            if (full_tile || clive[p]) {
                sc_v[p] = wsp[p][g];
                bi_v[p] = wbp[p][g];
                w_lo[p] = *reinterpret_cast<const device uint2*>(wp[p] + k0);
                w_hi[p] = *reinterpret_cast<const device uint2*>(wp[p] + k0 + 32u);
            } else {
                sc_v[p] = T(0);
                bi_v[p] = T(0);
                w_lo[p] = uint2(0u);
                w_hi[p] = uint2(0u);
            }
        }
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(w_lo[p], sc_v[p], bi_v[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(np0 + k0, ct_a, 0);
        if (live1) hc_q8_load_a_pair(np1 + k0, ct_a, 4);
        mm.run(ct_a, ct_b, acc);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(w_hi[p], sc_v[p], bi_v[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(np0 + k0 + 32u, ct_a, 0);
        if (live1) hc_q8_load_a_pair(np1 + k0 + 32u, ct_a, 4);
        mm.run(ct_a, ct_b, acc);
    }

    threadgroup float tg_red[N_SGS][ROWS][32];
    if (live0) {
        #pragma clang loop unroll(full)
        for (int nh = 0; nh < 2; ++nh) {
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                tg_red[sg][r0][nh * 16 + int(sc.x) + c] = acc[nh * 8 + c];
            }
        }
    }
    if (live1) {
        #pragma clang loop unroll(full)
        for (int nh = 0; nh < 2; ++nh) {
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                tg_red[sg][r1][nh * 16 + int(sc.x) + c] = acc[nh * 8 + 4 + c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t out_base = ((size_t)sk * ROWS) * N_TOTAL + n0;
    const uint tid = sg * 32u + uint(lane);
    for (uint idx = tid; idx < uint(ROWS) * 32u; idx += uint(N_SGS) * 32u) {
        const uint gm = idx >> 5u;
        const uint dc = idx & 31u;
        if (full_tile || n0 + dc < uint(N_TOTAL)) {
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (int s = 0; s < N_SGS; ++s) {
                sum += tg_red[s][gm][dc];
            }
            down_partials[out_base + (size_t)gm * N_TOTAL + dc] = sum;
        }
    }
