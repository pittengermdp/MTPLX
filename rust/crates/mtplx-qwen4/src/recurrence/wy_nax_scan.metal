
    constexpr int C = 64;
    constexpr int VT = 32;
    constexpr int K_PER_SG = Dk / 4;
    constexpr int K_FRAGS = K_PER_SG / 16;  // 2 for Dk=128, 1 for Dk=64

    const int tid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);  // 0..3
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int dv_tile = int(threadgroup_position_in_grid.y);
    const int bhv = int(threadgroup_position_in_grid.z);
    const int b_idx = bhv / Hv;
    const int hv_idx = bhv % Hv;
    const int hk_idx = hv_idx / (Hv / Hk);
    const int bhk = b_idx * Hk + hk_idx;
    const int dv0 = dv_tile * VT;
    const int seq_len = int(T_len);
    const int num_chunks = (seq_len + C - 1) / C;

    // 16 KB float32 state + 4 KB half R/U scratch + 1.5 KB double-buffered scalars = 21.5 KB <= 32 KB.
    alignas(16) threadgroup float st_tile[Dk * VT];
    alignas(16) threadgroup half ru_tile[C * VT];
    threadgroup float ds_s[2][C];
    threadgroup float dt_s[2][C];
    threadgroup float b_s[2][C];
    threadgroup float red_s[8];

    const device BetaT* beta_head = beta + size_t(b_idx) * size_t(seq_len) * size_t(Hv) + size_t(hv_idx);
    const device float* ds_head = d_state + size_t(bhv) * size_t(seq_len);
    const device float* dt_head = d_tail + size_t(bhv) * size_t(seq_len);

    // Load initial float32 state slice [VT, Dk] transposed -> st_tile[Dk, VT],
    // find initial max, and prefetch chunk 0 scalars before the single prologue barrier.
    const size_t st_base = (size_t(bhv) * size_t(Dv) + size_t(dv0)) * size_t(Dk);
    const device float* st_in_ptr = state_in + st_base;
    float s_lmax = 0.0f;
    for (int idx = tid; idx < VT * (Dk / 4); idx += 128) {
        const int lv = idx / (Dk / 4);
        const int lk4 = (idx - lv * (Dk / 4)) * 4;
        const float4 sv = *reinterpret_cast<const device float4*>(st_in_ptr + lv * Dk + lk4);
        s_lmax = max(s_lmax, wy_max4(sv));
        st_tile[(lk4 + 0) * VT + lv] = sv.x;
        st_tile[(lk4 + 1) * VT + lv] = sv.y;
        st_tile[(lk4 + 2) * VT + lv] = sv.z;
        st_tile[(lk4 + 3) * VT + lv] = sv.w;
    }
    if (tid < C) {
        const int clen0 = min(C, seq_len);
        if (tid < clen0) {
            ds_s[0][tid] = ds_head[tid];
            dt_s[0][tid] = dt_head[tid];
            b_s[0][tid] = float(beta_head[size_t(tid) * size_t(Hv)]);
        } else {
            ds_s[0][tid] = 0.0f;
            dt_s[0][tid] = 0.0f;
            b_s[0][tid] = 0.0f;
        }
    }
    s_lmax = simd_max(s_lmax);
    if (lane == 0u) red_s[sg] = s_lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));

    const short2 sc = wy_nax_coord(lane);
    constexpr auto d_nn = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_tn = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, true, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<d_nn, execution_simdgroup> mm_nn;
    mpp::tensor_ops::matmul2d<d_tn, execution_simdgroup> mm_tn;

    auto fa0 = mm_nn.get_left_input_cooperative_tensor<half, half, float>();
    auto fa1 = mm_nn.get_left_input_cooperative_tensor<half, half, float>();
    auto fb  = mm_nn.get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = mm_nn.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(fa0)>,
        metal::remove_addrspace_t<decltype(fb)>, float>();
    auto acc1 = mm_nn.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(fa1)>,
        metal::remove_addrspace_t<decltype(fb)>, float>();
    auto fta0 = mm_tn.get_left_input_cooperative_tensor<half, half, float>();
    auto fta1 = mm_tn.get_left_input_cooperative_tensor<half, half, float>();

    auto tRU = tensor<threadgroup half, extents<int, VT, C>, tensor_inline>(
        ru_tile, extents<int, VT, C>());

    const size_t k_row_stride = size_t(Hk * Dk);
    const size_t v_row_stride = size_t(Hv * Dv);
    const device InT* k_head = k + (size_t(b_idx) * size_t(seq_len) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);
    const device InT* q_head = q + (size_t(b_idx) * size_t(seq_len) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);
    const device InT* v_head = v + (size_t(b_idx) * size_t(seq_len) * size_t(Hv) + size_t(hv_idx)) * size_t(Dv) + size_t(dv0);
    device InT* y_head = y + (size_t(b_idx) * size_t(seq_len) * size_t(Hv) + size_t(hv_idx)) * size_t(Dv) + size_t(dv0);
    const device float* dc_head = d_chunk + size_t(bhv) * size_t(num_chunks);
    const device float* mt_head = mt_scales + size_t(bhv) * size_t(num_chunks) * 2u;
    const device float* kq_head = kq_scales + size_t(bhk) * size_t(num_chunks) * 2u;
    const size_t head_mat_base = size_t(bhv) * size_t(num_chunks) * size_t(C * C);

    const int sg_row0 = sg * 16;
    const int sg_k0 = sg * K_PER_SG;
    const int r0 = sg_row0 + int(sc.y);
    const int r1 = r0 + 8;

    for (int chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        const int t0 = chunk_idx * C;
        const int clen = min(C, seq_len - t0);
        const bool full = (clen == C);
        const size_t mat_off = head_mat_base + size_t(chunk_idx) * size_t(C * C);
        const float k_sc = kq_head[chunk_idx * 2 + 0];
        const float q_sc = kq_head[chunk_idx * 2 + 1];
        const float k_inv = 1.0f / k_sc;
        const float q_inv = 1.0f / q_sc;
        const float m_sc = mt_head[chunk_idx * 2 + 0];
        const float t_sc = mt_head[chunk_idx * 2 + 1];
        const float2 st_p = wy_pow2_scale(s_max);
        const float s_sc = st_p.x;
        const float s_inv = st_p.y;

        const int cur = chunk_idx & 1;

        // Phase 1: ks = K @ S^T (acc0), qs = Q @ S^T (acc1) using power-of-two scaled half NAX.
        MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        const bool r0_ok = full || (r0 < clen);
        const bool r1_ok = full || (r1 < clen);
        if ((full || sg_row0 < clen) && s_max > 0.0f) {
            const device InT* kr0 = k_head + size_t(t0 + (r0_ok ? r0 : 0)) * k_row_stride + int(sc.x);
            const device InT* kr1 = k_head + size_t(t0 + (r1_ok ? r1 : 0)) * k_row_stride + int(sc.x);
            const device InT* qr0 = q_head + size_t(t0 + (r0_ok ? r0 : 0)) * k_row_stride + int(sc.x);
            const device InT* qr1 = q_head + size_t(t0 + (r1_ok ? r1 : 0)) * k_row_stride + int(sc.x);
            for (int k0 = 0; k0 < Dk; k0 += 32) {
                MTPLX_WY_UNROLL for (int kh = 0; kh < 2; ++kh) {
                    const int ko = k0 + kh * 16;
                    const half4 kv0 = r0_ok ? half4(wy_ld4_dev(kr0 + ko) * k_inv) : half4(0.0h);
                    const half4 kv1 = r1_ok ? half4(wy_ld4_dev(kr1 + ko) * k_inv) : half4(0.0h);
                    const half4 qv0 = r0_ok ? half4(wy_ld4_dev(qr0 + ko) * q_inv) : half4(0.0h);
                    const half4 qv1 = r1_ok ? half4(wy_ld4_dev(qr1 + ko) * q_inv) : half4(0.0h);
                    fa0[kh*8+0]=kv0.x; fa0[kh*8+1]=kv0.y; fa0[kh*8+2]=kv0.z; fa0[kh*8+3]=kv0.w;
                    fa0[kh*8+4]=kv1.x; fa0[kh*8+5]=kv1.y; fa0[kh*8+6]=kv1.z; fa0[kh*8+7]=kv1.w;
                    fa1[kh*8+0]=qv0.x; fa1[kh*8+1]=qv0.y; fa1[kh*8+2]=qv0.z; fa1[kh*8+3]=qv0.w;
                    fa1[kh*8+4]=qv1.x; fa1[kh*8+5]=qv1.y; fa1[kh*8+6]=qv1.z; fa1[kh*8+7]=qv1.w;

                    const threadgroup float* sb = st_tile + (ko + int(sc.y)) * VT + int(sc.x);
                    const half4 s0 = half4(wy_ld4_tg_f(sb) * s_inv);
                    const half4 s1 = half4(wy_ld4_tg_f(sb + 8 * VT) * s_inv);
                    const half4 s2 = half4(wy_ld4_tg_f(sb + 16) * s_inv);
                    const half4 s3 = half4(wy_ld4_tg_f(sb + 8 * VT + 16) * s_inv);
                    fb[kh*16+0]=s0.x; fb[kh*16+1]=s0.y; fb[kh*16+2]=s0.z; fb[kh*16+3]=s0.w;
                    fb[kh*16+4]=s1.x; fb[kh*16+5]=s1.y; fb[kh*16+6]=s1.z; fb[kh*16+7]=s1.w;
                    fb[kh*16+8]=s2.x; fb[kh*16+9]=s2.y; fb[kh*16+10]=s2.z; fb[kh*16+11]=s2.w;
                    fb[kh*16+12]=s3.x; fb[kh*16+13]=s3.y; fb[kh*16+14]=s3.z; fb[kh*16+15]=s3.w;
                }
                mm_nn.run(fa0, fb, acc0);
                mm_nn.run(fa1, fb, acc1);
            }
        }
        const float ks_mul = k_sc * s_sc;
        const float qs_mul = q_sc * s_sc;
        const float ds0v = r0_ok ? ds_s[cur][r0] : 0.0f;
        const float ds1v = r1_ok ? ds_s[cur][r1] : 0.0f;
        const float b0v = r0_ok ? b_s[cur][r0] : 0.0f;
        const float b1v = r1_ok ? b_s[cur][r1] : 0.0f;

        float4 res0a(0.0f), res0b(0.0f), res1a(0.0f), res1b(0.0f);
        if (r0_ok) {
            const device InT* vr0 = v_head + size_t(t0 + r0) * v_row_stride + int(sc.x);
            const float dks0 = ds0v * ks_mul;
            const float dqs0 = ds0v * qs_mul;
            res0a = b0v * (wy_ld4_dev(vr0) - dks0 * float4(acc0[0], acc0[1], acc0[2], acc0[3]));
            res0b = b0v * (wy_ld4_dev(vr0 + 16) - dks0 * float4(acc0[8], acc0[9], acc0[10], acc0[11]));
            acc1[0]*=dqs0; acc1[1]*=dqs0; acc1[2]*=dqs0; acc1[3]*=dqs0;
            acc1[8]*=dqs0; acc1[9]*=dqs0; acc1[10]*=dqs0; acc1[11]*=dqs0;
        }
        if (r1_ok) {
            const device InT* vr1 = v_head + size_t(t0 + r1) * v_row_stride + int(sc.x);
            const float dks1 = ds1v * ks_mul;
            const float dqs1 = ds1v * qs_mul;
            res1a = b1v * (wy_ld4_dev(vr1) - dks1 * float4(acc0[4], acc0[5], acc0[6], acc0[7]));
            res1b = b1v * (wy_ld4_dev(vr1 + 16) - dks1 * float4(acc0[12], acc0[13], acc0[14], acc0[15]));
            acc1[4]*=dqs1; acc1[5]*=dqs1; acc1[6]*=dqs1; acc1[7]*=dqs1;
            acc1[12]*=dqs1; acc1[13]*=dqs1; acc1[14]*=dqs1; acc1[15]*=dqs1;
        }
        float r_lm = max(max(wy_max4(res0a), wy_max4(res0b)), max(wy_max4(res1a), wy_max4(res1b)));
        r_lm = simd_max(r_lm);
        if (lane == 0u) red_s[4 + sg] = r_lm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float r_max = max(max(red_s[4], red_s[5]), max(red_s[6], red_s[7]));
        const float2 r_p = wy_pow2_scale(r_max);
        const float r_sc = r_p.x;
        const float r_inv = r_p.y;

        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x), res0a * r_inv);
        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x) + 16, res0b * r_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x), res1a * r_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x) + 16, res1b * r_inv);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: U = T @ R (causal K=32 tiles via hardware tensor_inline DMA).
        MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) acc0[e] = 0.0f;
        if ((full || sg_row0 < clen) && r_max > 0.0f) {
            auto tT = tensor<device half, extents<int, C, C>, tensor_inline>(
                const_cast<device half*>(t_in + mat_off), extents<int, C, C>());
            for (int m0 = 0; m0 <= sg_row0; m0 += 32) {
                auto sl_t = tT.slice<32, 16>(m0, sg_row0);
                auto sl_r = tRU.slice<VT, 32>(0, m0);
                mm_nn.run(sl_t, sl_r, acc0);
            }
        }
        const float tr_mul = t_sc * r_sc;
        const float4 u0a = r0_ok ? (tr_mul * float4(acc0[0], acc0[1], acc0[2], acc0[3])) : float4(0.0f);
        const float4 u0b = r0_ok ? (tr_mul * float4(acc0[8], acc0[9], acc0[10], acc0[11])) : float4(0.0f);
        const float4 u1a = r1_ok ? (tr_mul * float4(acc0[4], acc0[5], acc0[6], acc0[7])) : float4(0.0f);
        const float4 u1b = r1_ok ? (tr_mul * float4(acc0[12], acc0[13], acc0[14], acc0[15])) : float4(0.0f);
        float u_lm = max(max(wy_max4(u0a), wy_max4(u0b)), max(wy_max4(u1a), wy_max4(u1b)));
        u_lm = simd_max(u_lm);
        if (lane == 0u) red_s[sg] = u_lm;
        // Single barrier serves both R-read completion and red_s publication!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float u_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
        const float2 u_p = wy_pow2_scale(u_max);
        const float u_sc = u_p.x;
        const float u_inv = u_p.y;

        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x), u0a * u_inv);
        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x) + 16, u0b * u_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x), u1a * u_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x) + 16, u1b * u_inv);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Y = acc1 + M @ U (causal K=32 tiles).
        if (full || sg_row0 < clen) {
            MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) acc0[e] = 0.0f;
            if (u_max > 0.0f) {
                auto tM = tensor<device half, extents<int, C, C>, tensor_inline>(
                    const_cast<device half*>(m_in + mat_off), extents<int, C, C>());
                for (int m0 = 0; m0 <= sg_row0; m0 += 32) {
                    auto sl_m = tM.slice<32, 16>(m0, sg_row0);
                    auto sl_u = tRU.slice<VT, 32>(0, m0);
                    mm_nn.run(sl_m, sl_u, acc0);
                }
            }
            const float mu_mul = m_sc * u_sc;
            if (r0_ok) {
                device InT* yr0 = y_head + size_t(t0 + r0) * v_row_stride + int(sc.x);
                wy_st4_dev(yr0, fma(float4(acc0[0], acc0[1], acc0[2], acc0[3]), mu_mul, float4(acc1[0], acc1[1], acc1[2], acc1[3])));
                wy_st4_dev(yr0 + 16, fma(float4(acc0[8], acc0[9], acc0[10], acc0[11]), mu_mul, float4(acc1[8], acc1[9], acc1[10], acc1[11])));
            }
            if (r1_ok) {
                device InT* yr1 = y_head + size_t(t0 + r1) * v_row_stride + int(sc.x);
                wy_st4_dev(yr1, fma(float4(acc0[4], acc0[5], acc0[6], acc0[7]), mu_mul, float4(acc1[4], acc1[5], acc1[6], acc1[7])));
                wy_st4_dev(yr1 + 16, fma(float4(acc0[12], acc0[13], acc0[14], acc0[15]), mu_mul, float4(acc1[12], acc1[13], acc1[14], acc1[15])));
            }
        }

        // Phase 4: S^T <- d_chunk * S^T + (d_tail * K)^T @ U (hardware transpose_a=true).
        MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        if (u_max > 0.0f) {
            const int m_limit = full ? C : ((clen + 31) & ~31);
            for (int m0 = 0; m0 < m_limit; m0 += 32) {
                MTPLX_WY_UNROLL for (int kh = 0; kh < 2; ++kh) {
                    const int mr0 = m0 + kh * 16 + int(sc.y);
                    const int mr1 = mr0 + 8;
                    const bool mv0_ok = full || (mr0 < clen);
                    const bool mv1_ok = full || (mr1 < clen);
                    const float w0 = mv0_ok ? (dt_s[cur][mr0] * k_inv) : 0.0f;
                    const float w1 = mv1_ok ? (dt_s[cur][mr1] * k_inv) : 0.0f;
                    const device InT* kp0 = k_head + size_t(t0 + (mv0_ok ? mr0 : 0)) * k_row_stride + sg_k0 + int(sc.x);
                    const device InT* kp1 = k_head + size_t(t0 + (mv1_ok ? mr1 : 0)) * k_row_stride + sg_k0 + int(sc.x);
                    const half4 k0a = mv0_ok ? half4(wy_ld4_dev(kp0) * w0) : half4(0.0h);
                    const half4 k1a = mv1_ok ? half4(wy_ld4_dev(kp1) * w1) : half4(0.0h);
                    fta0[kh*8+0]=k0a.x; fta0[kh*8+1]=k0a.y; fta0[kh*8+2]=k0a.z; fta0[kh*8+3]=k0a.w;
                    fta0[kh*8+4]=k1a.x; fta0[kh*8+5]=k1a.y; fta0[kh*8+6]=k1a.z; fta0[kh*8+7]=k1a.w;
                    if constexpr (K_FRAGS == 2) {
                        const half4 k0b = mv0_ok ? half4(wy_ld4_dev(kp0 + 16) * w0) : half4(0.0h);
                        const half4 k1b = mv1_ok ? half4(wy_ld4_dev(kp1 + 16) * w1) : half4(0.0h);
                        fta1[kh*8+0]=k0b.x; fta1[kh*8+1]=k0b.y; fta1[kh*8+2]=k0b.z; fta1[kh*8+3]=k0b.w;
                        fta1[kh*8+4]=k1b.x; fta1[kh*8+5]=k1b.y; fta1[kh*8+6]=k1b.z; fta1[kh*8+7]=k1b.w;
                    }
                }
                auto sl_u = tRU.slice<VT, 32>(0, m0);
                mm_tn.run(fta0, sl_u, acc0);
                if constexpr (K_FRAGS == 2) {
                    mm_tn.run(fta1, sl_u, acc1);
                }
            }
        }

        const float cd = dc_head[chunk_idx];
        const float ku_mul = k_sc * u_sc;
        threadgroup float* sw = st_tile + (sg_k0 + int(sc.y)) * VT + int(sc.x);
        const float4 ns0 = fma(float4(acc0[0], acc0[1], acc0[2], acc0[3]), ku_mul, cd * wy_ld4_tg_f(sw));
        const float4 ns1 = fma(float4(acc0[4], acc0[5], acc0[6], acc0[7]), ku_mul, cd * wy_ld4_tg_f(sw + 8 * VT));
        const float4 ns2 = fma(float4(acc0[8], acc0[9], acc0[10], acc0[11]), ku_mul, cd * wy_ld4_tg_f(sw + 16));
        const float4 ns3 = fma(float4(acc0[12], acc0[13], acc0[14], acc0[15]), ku_mul, cd * wy_ld4_tg_f(sw + 8 * VT + 16));
        wy_st4_tg_f(sw, ns0);
        wy_st4_tg_f(sw + 8 * VT, ns1);
        wy_st4_tg_f(sw + 16, ns2);
        wy_st4_tg_f(sw + 8 * VT + 16, ns3);
        float nlmax = max(max(wy_max4(ns0), wy_max4(ns1)), max(wy_max4(ns2), wy_max4(ns3)));
        if constexpr (K_FRAGS == 2) {
            threadgroup float* sw2 = sw + 16 * VT;
            const float4 nt0 = fma(float4(acc1[0], acc1[1], acc1[2], acc1[3]), ku_mul, cd * wy_ld4_tg_f(sw2));
            const float4 nt1 = fma(float4(acc1[4], acc1[5], acc1[6], acc1[7]), ku_mul, cd * wy_ld4_tg_f(sw2 + 8 * VT));
            const float4 nt2 = fma(float4(acc1[8], acc1[9], acc1[10], acc1[11]), ku_mul, cd * wy_ld4_tg_f(sw2 + 16));
            const float4 nt3 = fma(float4(acc1[12], acc1[13], acc1[14], acc1[15]), ku_mul, cd * wy_ld4_tg_f(sw2 + 8 * VT + 16));
            wy_st4_tg_f(sw2, nt0);
            wy_st4_tg_f(sw2 + 8 * VT, nt1);
            wy_st4_tg_f(sw2 + 16, nt2);
            wy_st4_tg_f(sw2 + 8 * VT + 16, nt3);
            nlmax = max(nlmax, max(max(wy_max4(nt0), wy_max4(nt1)), max(wy_max4(nt2), wy_max4(nt3))));
        }
        // Prefetch next chunk's scalars into the alternate buffer before the single epilogue barrier.
        if (chunk_idx + 1 < num_chunks && tid < C) {
            const int nxt = cur ^ 1;
            const int nt0 = (chunk_idx + 1) * C;
            const int nclen = min(C, seq_len - nt0);
            if (tid < nclen) {
                ds_s[nxt][tid] = ds_head[nt0 + tid];
                dt_s[nxt][tid] = dt_head[nt0 + tid];
                b_s[nxt][tid] = float(beta_head[size_t(nt0 + tid) * size_t(Hv)]);
            } else {
                ds_s[nxt][tid] = 0.0f;
                dt_s[nxt][tid] = 0.0f;
                b_s[nxt][tid] = 0.0f;
            }
        }
        nlmax = simd_max(nlmax);
        if (lane == 0u) red_s[sg] = nlmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
    }

    device float* st_out_ptr = state_out + st_base;
    for (int idx = tid; idx < VT * (Dk / 4); idx += 128) {
        const int lv = idx / (Dk / 4);
        const int lk4 = (idx - lv * (Dk / 4)) * 4;
        *reinterpret_cast<device float4*>(st_out_ptr + lv * Dk + lk4) = float4(
            st_tile[(lk4 + 0) * VT + lv],
            st_tile[(lk4 + 1) * VT + lv],
            st_tile[(lk4 + 2) * VT + lv],
            st_tile[(lk4 + 3) * VT + lv]);
    }
