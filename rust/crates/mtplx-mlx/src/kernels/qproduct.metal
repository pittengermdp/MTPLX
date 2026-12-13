    constexpr uint NSG = THREADS / 32;
    constexpr int WPR = K * BITS / 32;
    constexpr int GPR = K / G;
    constexpr bool ALIGNED_N = (N % (NSG * NR) == 0);

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;
    if constexpr (!ALIGNED_N) {
        if (row0 >= uint(N)) return;
    }

    const int lane_col = int(lane) * VPT;
    const int lane_w_off = lane_col * BITS / 32;
    const int lane_g_off = lane_col / G;

    metal::remove_const_t<decltype(codes)> w_row_base[NR];
    metal::remove_const_t<decltype(scales)> s_row_base[NR];
    metal::remove_const_t<decltype(biases)> b_row_base[NR];
    #pragma unroll
    for (int ro = 0; ro < NR; ++ro) {
        const size_t row = ALIGNED_N
            ? size_t(row0 + uint(ro))
            : size_t(min(row0 + uint(ro), uint(N - 1)));
        w_row_base[ro] = codes + row * WPR + lane_w_off;
        s_row_base[ro] = scales + row * GPR + lane_g_off;
        b_row_base[ro] = biases + row * GPR + lane_g_off;
    }

    constexpr uint N_FULL = uint(W) / uint(RCH);
    constexpr uint REM = uint(W) % uint(RCH);

    for (uint c = 0; c < N_FULL; ++c) {
        const uint rc = c * uint(RCH);
        mtplx_qwen4_qproduct::run_chunk<
            RCH, MODE, NR, K, N, BITS, G, VPT, WIDE, ALIGNED_N, T, O, S
        >(
            x + size_t(rc) * K + lane_col,
            w_row_base,
            s_row_base,
            b_row_base,
            out + size_t(rc) * N,
            row0,
            lane
        );
    }
    if constexpr (REM > 0) {
        constexpr uint rc = N_FULL * uint(RCH);
        mtplx_qwen4_qproduct::run_chunk<
            int(REM), MODE, NR, K, N, BITS, G, VPT, WIDE, ALIGNED_N, T, O, S
        >(
            x + size_t(rc) * K + lane_col,
            w_row_base,
            s_row_base,
            b_row_base,
            out + size_t(rc) * N,
            row0,
            lane
        );
    }
