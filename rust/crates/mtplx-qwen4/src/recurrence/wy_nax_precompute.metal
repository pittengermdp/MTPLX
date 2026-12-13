
    constexpr int C = 64;
    constexpr int BLOCK = 16;
    constexpr int K_TILE = 32;
    constexpr int A_STRIDE = 64;
    constexpr int GROUPS = Hv / Hk;
    constexpr float LOG_RESET_FLOOR = -80.0f;
    constexpr float LIN_RESET_FLOOR = 1.8048513878e-35f;

    const int tid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);  // 0..3
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int chunk_idx = int(threadgroup_position_in_grid.y);
    const int bhk = int(threadgroup_position_in_grid.z);
    const int b_idx = bhk / Hk;
    const int hk_idx = bhk % Hk;
    const int seq_len = int(T_len);
    const int num_chunks = (seq_len + C - 1) / C;
    const int t0 = chunk_idx * C;
    const int clen = min(C, seq_len - t0);
    const int row_base = sg * BLOCK;
    const int n_col_tiles = (sg >> 1) + 1;

    // Shared scratch: 16 KB union (K/Q [64, 32] half = 8 KB total, A [64, 64] float = 16 KB).
    union PreScratch {
        struct {
            alignas(16) half k_s[C * K_TILE];
            alignas(16) half q_s[C * K_TILE];
        } kq;
        alignas(16) float a_s[C * A_STRIDE];
    };
    threadgroup PreScratch scratch;
    alignas(16) threadgroup float d_inv[4 * BLOCK * BLOCK];
    alignas(16) threadgroup float t_tmp[4 * BLOCK * BLOCK];
    threadgroup float gamma_s[C];
    threadgroup uint seg_s[C];
    threadgroup float beta_s[C];
    threadgroup float red_s[8];

    const short2 sc = wy_nax_coord(lane);

    const size_t k_row_stride = size_t(Hk * Dk);
    const device InT* k_base = k + ((size_t(b_idx) * size_t(seq_len) + size_t(t0)) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);
    const device InT* q_base = q + ((size_t(b_idx) * size_t(seq_len) + size_t(t0)) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);

    // Phase A: compute K K^T and Q K^T lower block tiles via half NAX matmul2d(16, 32, 32)
    // with per-K-slab exact power-of-two scaling (handles arbitrary K/Q magnitudes safely).
    constexpr auto desc_gram = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_gram, metal::execution_simdgroup> mm_gram;
    auto tK = tensor<threadgroup half, extents<int, K_TILE, C>, tensor_inline>(
        scratch.kq.k_s, extents<int, K_TILE, C>());
    auto tQ = tensor<threadgroup half, extents<int, K_TILE, C>, tensor_inline>(
        scratch.kq.q_s, extents<int, K_TILE, C>());
    auto sA_dummy = tK.slice<K_TILE, 16>(0, 0);
    auto sB_dummy = tK.slice<K_TILE, 32>(0, 0);
    auto tmp_c = mm_gram.get_destination_cooperative_tensor<
        decltype(sA_dummy), decltype(sB_dummy), float>();

    float kk0[16], kk1[16], qk0[16], qk1[16];
    MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) {
        kk0[e] = 0.0f; kk1[e] = 0.0f; qk0[e] = 0.0f; qk1[e] = 0.0f;
    }

    // Track global chunk max of K and Q for scan's power-of-two half casts.
    float chunk_kmax = 0.0f;
    float chunk_qmax = 0.0f;

    // 128 threads load 64 x 32 = 2048 values (16 elements = 4x float4 per thread).
    const int ld_r = tid >> 1;          // 0..63
    const int ld_c = (tid & 1) * 16;    // 0 or 16
    const bool ld_valid = ld_r < clen;
    for (int k0 = 0; k0 < Dk; k0 += K_TILE) {
        float4 kv[4], qv[4];
        float lk = 0.0f, lq = 0.0f;
        if (ld_valid) {
            const device InT* ks = k_base + size_t(ld_r) * k_row_stride + k0 + ld_c;
            const device InT* qs = q_base + size_t(ld_r) * k_row_stride + k0 + ld_c;
            MTPLX_WY_UNROLL for (int i = 0; i < 4; ++i) {
                kv[i] = wy_ld4_dev(ks + i * 4);
                qv[i] = wy_ld4_dev(qs + i * 4);
                lk = max(lk, wy_max4(kv[i]));
                lq = max(lq, wy_max4(qv[i]));
            }
        } else {
            MTPLX_WY_UNROLL for (int i = 0; i < 4; ++i) {
                kv[i] = float4(0.0f);
                qv[i] = float4(0.0f);
            }
        }
        lk = simd_max(lk);
        lq = simd_max(lq);
        if (lane == 0u) {
            red_s[sg] = lk;
            red_s[4 + sg] = lq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float slab_km = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
        const float slab_qm = max(max(red_s[4], red_s[5]), max(red_s[6], red_s[7]));
        chunk_kmax = max(chunk_kmax, slab_km);
        chunk_qmax = max(chunk_qmax, slab_qm);
        const float2 k_sc = wy_pow2_scale(slab_km);
        const float2 q_sc = wy_pow2_scale(slab_qm);
        const float k_inv = k_sc.y;
        const float q_inv = q_sc.y;

        threadgroup half* kd = scratch.kq.k_s + ld_r * K_TILE + ld_c;
        threadgroup half* qd = scratch.kq.q_s + ld_r * K_TILE + ld_c;
        MTPLX_WY_UNROLL for (int i = 0; i < 4; ++i) {
            wy_st4_tg_h(kd + i * 4, kv[i] * k_inv);
            wy_st4_tg_h(qd + i * 4, qv[i] * q_inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_base < clen) {
            const float kk_mul = k_sc.x * k_sc.x;
            const float qk_mul = q_sc.x * k_sc.x;
            auto sl_ka = tK.slice<K_TILE, 16>(0, row_base);
            auto sl_qa = tQ.slice<K_TILE, 16>(0, row_base);
            auto sl_b0 = tK.slice<K_TILE, 32>(0, 0);
            mm_gram.run(sl_ka, sl_b0, tmp_c);
            MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) kk0[e] = fma(tmp_c[e], kk_mul, kk0[e]);
            mm_gram.run(sl_qa, sl_b0, tmp_c);
            MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) qk0[e] = fma(tmp_c[e], qk_mul, qk0[e]);

            if (n_col_tiles > 1 && clen > 32) {
                auto sl_b1 = tK.slice<K_TILE, 32>(0, 32);
                mm_gram.run(sl_ka, sl_b1, tmp_c);
                MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) kk1[e] = fma(tmp_c[e], kk_mul, kk1[e]);
                mm_gram.run(sl_qa, sl_b1, tmp_c);
                MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) qk1[e] = fma(tmp_c[e], qk_mul, qk1[e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float2 ks_c = wy_pow2_scale(chunk_kmax);
    const float2 qs_c = wy_pow2_scale(chunk_qmax);
    const float m_sc_val = qs_c.x * ks_c.x;
    const float m_inv = qs_c.y * ks_c.y;
    if (tid == 0) {
        const size_t kq_off = (size_t(bhk) * size_t(num_chunks) + size_t(chunk_idx)) * 2u;
        kq_scales[kq_off + 0u] = ks_c.x;
        kq_scales[kq_off + 1u] = qs_c.x;
    }

    // Phase B: per grouped value head, build segmented decays, scaled M (half),
    // strictly lower A (float), invert (I + A) -> T in exact float32, store scaled T (half).
    const size_t head_mat_elems = size_t(C * C);
    for (int grp = 0; grp < GROUPS; ++grp) {
        const int hv_idx = hk_idx * GROUPS + grp;
        const size_t bhv = size_t(b_idx) * size_t(Hv) + size_t(hv_idx);
        const size_t ch_idx = bhv * size_t(num_chunks) + size_t(chunk_idx);
        const size_t mat_base = ch_idx * head_mat_elems;
        device half* m_dst = m_out + mat_base;
        device half* t_dst = t_out + mat_base;

        if (sg < 2) {
            const int local_t = sg * 32 + int(lane);
            float lg = 0.0f;
            uint rst = 0u;
            float bv = 0.0f;
            if (local_t < clen) {
                const size_t g_off = (size_t(b_idx) * size_t(seq_len) + size_t(t0 + local_t)) * size_t(Hv) + size_t(hv_idx);
                bv = float(beta[g_off]);
                const float raw_g = float(g_in[g_off]);
                if constexpr (IS_LOG_G) {
                    if (raw_g <= LOG_RESET_FLOOR) { rst = 1u; lg = 0.0f; }
                    else { lg = raw_g; }
                } else {
                    if (raw_g <= LIN_RESET_FLOOR) { rst = 1u; lg = 0.0f; }
                    else { lg = metal::log(raw_g); }
                }
            }
            uint s_id = simd_prefix_inclusive_sum(rst);
            float p_val = lg;
            MTPLX_WY_UNROLL for (ushort step = 1u; step < 32u; step <<= 1u) {
                const uint prev_s = simd_shuffle_up(s_id, step);
                const float prev_v = simd_shuffle_up(p_val, step);
                if (lane >= step && prev_s == s_id) p_val += prev_v;
            }
            gamma_s[local_t] = p_val;
            seg_s[local_t] = s_id;
            beta_s[local_t] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 1) {
            const int local_t = 32 + int(lane);
            const uint seg31 = seg_s[31];
            const float gam31 = gamma_s[31];
            const uint cur_s = seg_s[local_t];
            if (cur_s == 0u) gamma_s[local_t] += gam31;
            seg_s[local_t] = cur_s + seg31;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < C) {
            const uint last_seg = seg_s[clen - 1];
            const float last_gam = gamma_s[clen - 1];
            const size_t d_off = bhv * size_t(seq_len) + size_t(t0 + tid);
            if (tid < clen) {
                const uint my_seg = seg_s[tid];
                const float my_gam = gamma_s[tid];
                d_state[d_off] = (my_seg == 0u) ? fast::exp(my_gam) : 0.0f;
                d_tail[d_off] = (my_seg == last_seg) ? fast::exp(last_gam - my_gam) : 0.0f;
            }
            if (tid == 0) {
                d_chunk[ch_idx] = (last_seg == 0u) ? fast::exp(last_gam) : 0.0f;
            }
        }

        // Stream causal M directly to device in half scaled by m_sc_val = q_sc * k_sc
        // (zero extra live register array, zero extra barrier), and write strictly-lower A to TG.
        // Full 32-col causal tiles are written (including upper 16x16 zeros in tiles (0,1) and (2,3))
        // because scan steps in K=32 wide tiles.
        MTPLX_WY_UNROLL for (short r = 0; r < 2; ++r) {
            const int rr = row_base + int(sc.y) + int(r) * 8;
            const bool r_ok = rr < clen;
            const float gr = r_ok ? gamma_s[rr] : 0.0f;
            const uint sr = r_ok ? seg_s[rr] : 0u;
            const float br = r_ok ? beta_s[rr] : 0.0f;
            MTPLX_WY_UNROLL for (short nh = 0; nh < 2; ++nh) {
                const int c0 = int(nh) * 16 + int(sc.x);
                float4 mv, av;
                MTPLX_WY_UNROLL for (short c = 0; c < 4; ++c) {
                    const int cc = c0 + int(c);
                    const short e = nh * 8 + r * 4 + c;
                    float dec = 0.0f;
                    if (r_ok && cc <= rr && seg_s[cc] == sr) {
                        dec = (cc == rr) ? 1.0f : fast::exp(gr - gamma_s[cc]);
                    }
                    mv[c] = (r_ok && cc <= rr) ? (qk0[e] * dec * m_inv) : 0.0f;
                    av[c] = (r_ok && cc < rr) ? (br * dec * kk0[e]) : 0.0f;
                }
                wy_st4_dev_h(m_dst + rr * C + c0, mv);
                wy_st4_tg_f(scratch.a_s + rr * A_STRIDE + c0, av);
            }
            if (n_col_tiles > 1) {
                MTPLX_WY_UNROLL for (short nh = 0; nh < 2; ++nh) {
                    const int c0 = 32 + int(nh) * 16 + int(sc.x);
                    float4 mv, av;
                    MTPLX_WY_UNROLL for (short c = 0; c < 4; ++c) {
                        const int cc = c0 + int(c);
                        const short e = nh * 8 + r * 4 + c;
                        float dec = 0.0f;
                        if (r_ok && cc <= rr && seg_s[cc] == sr) {
                            dec = (cc == rr) ? 1.0f : fast::exp(gr - gamma_s[cc]);
                        }
                        mv[c] = (r_ok && cc <= rr) ? (qk1[e] * dec * m_inv) : 0.0f;
                        av[c] = (r_ok && cc < rr) ? (br * dec * kk1[e]) : 0.0f;
                    }
                    wy_st4_dev_h(m_dst + rr * C + c0, mv);
                    wy_st4_tg_f(scratch.a_s + rr * A_STRIDE + c0, av);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Invert diagonal 16x16 blocks (I + A_{sg, sg})^{-1} in exact float32.
        float lt = 1.0f;
        if (lane < 16u) {
            const int c_col = int(lane);
            const threadgroup float* a_diag = scratch.a_s + row_base * A_STRIDE + row_base;
            threadgroup float* d_blk = d_inv + sg * (BLOCK * BLOCK);
            float col_v[BLOCK];
            MTPLX_WY_UNROLL for (int r = 0; r < BLOCK; ++r) {
                col_v[r] = (r == c_col) ? 1.0f : 0.0f;
            }
            for (int r = 1; r < BLOCK; ++r) {
                float acc = 0.0f;
                for (int m = 0; m < r; ++m) {
                    acc = fma(a_diag[r * A_STRIDE + m], col_v[m], acc);
                }
                if (c_col < r) col_v[r] = -acc;
            }
            MTPLX_WY_UNROLL for (int r = 0; r < BLOCK; ++r) {
                d_blk[r * BLOCK + c_col] = col_v[r];
                lt = max(lt, fabs(col_v[r]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reuse upper triangle of scratch.a_s (5 free 16x16 slots) to hold off-diagonal T blocks.
        threadgroup float* t10_s = scratch.a_s + 0 * BLOCK * A_STRIDE + 2 * BLOCK;
        threadgroup float* t21_s = scratch.a_s + 0 * BLOCK * A_STRIDE + 3 * BLOCK;
        threadgroup float* t32_s = scratch.a_s + 1 * BLOCK * A_STRIDE + 2 * BLOCK;
        threadgroup float* t20_s = scratch.a_s + 1 * BLOCK * A_STRIDE + 3 * BLOCK;
        threadgroup float* t31_s = scratch.a_s + 2 * BLOCK * A_STRIDE + 3 * BLOCK;
        threadgroup float* my_tmp = t_tmp + sg * (BLOCK * BLOCK);
        threadgroup float* t30_s = t_tmp + 1 * (BLOCK * BLOCK);

        // Wave 1 (sg 0,1,2): T_{1,0}, T_{2,1}, T_{3,2}
        if (sg < 3) {
            const int b = sg + 1;
            const int c = sg;
            threadgroup float* slot = (sg == 0) ? t10_s : ((sg == 1) ? t21_s : t32_s);
            wy_sg_mm16<false, false>(
                scratch.a_s + b * BLOCK * A_STRIDE + c * BLOCK, A_STRIDE,
                d_inv + c * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<false, true>(
                d_inv + b * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK,
                slot, A_STRIDE);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int lr = int(lane) >> 2;
            const int lc = (int(lane) & 3) * 4;
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + lr * A_STRIDE + lc)));
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + (lr + 8) * A_STRIDE + lc)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Wave 2 (sg 0,1): T_{2,0}, T_{3,1}
        if (sg < 2) {
            const int b = sg + 2;
            const int c = sg;
            const threadgroup float* t_mid = (sg == 0) ? t10_s : t21_s;
            threadgroup float* slot = (sg == 0) ? t20_s : t31_s;
            wy_sg_mm16<false, false>(
                scratch.a_s + b * BLOCK * A_STRIDE + c * BLOCK, A_STRIDE,
                d_inv + c * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<true, false>(
                scratch.a_s + b * BLOCK * A_STRIDE + (c + 1) * BLOCK, A_STRIDE,
                t_mid, A_STRIDE,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<false, true>(
                d_inv + b * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK,
                slot, A_STRIDE);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int lr = int(lane) >> 2;
            const int lc = (int(lane) & 3) * 4;
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + lr * A_STRIDE + lc)));
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + (lr + 8) * A_STRIDE + lc)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Wave 3 (sg 0): T_{3,0}
        if (sg == 0) {
            wy_sg_mm16<false, false>(
                scratch.a_s + 3 * BLOCK * A_STRIDE + 0 * BLOCK, A_STRIDE,
                d_inv + 0 * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<true, false>(
                scratch.a_s + 3 * BLOCK * A_STRIDE + 1 * BLOCK, A_STRIDE,
                t10_s, A_STRIDE,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<true, false>(
                scratch.a_s + 3 * BLOCK * A_STRIDE + 2 * BLOCK, A_STRIDE,
                t20_s, A_STRIDE,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<false, true>(
                d_inv + 3 * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK,
                t30_s, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int lr = int(lane) >> 2;
            const int lc = (int(lane) & 3) * 4;
            lt = max(lt, wy_max4(wy_ld4_tg_f(t30_s + lr * BLOCK + lc)));
            lt = max(lt, wy_max4(wy_ld4_tg_f(t30_s + (lr + 8) * BLOCK + lc)));
        }
        lt = simd_max(lt);
        if (lane == 0u) red_s[sg] = lt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float t_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
        const float2 t_sc = wy_pow2_scale(t_max);
        const float t_inv = t_sc.y;
        if (tid == 0) {
            mt_scales[ch_idx * 2u + 0u] = m_sc_val;
            mt_scales[ch_idx * 2u + 1u] = t_sc.x;
        }

        // Write all causal 32-col tiles of T in parallel (scaled half, with blocks (0,1) and (2,3) zeroed).
        const int lr = int(lane) >> 2;       // 0..7
        const int lc = (int(lane) & 3) * 4;  // 0,4,8,12
        // Diagonal block (sg, sg):
        const threadgroup float* db = d_inv + sg * (BLOCK * BLOCK);
        wy_st4_dev_h(t_dst + (row_base + lr) * C + (row_base + lc), wy_ld4_tg_f(db + lr * BLOCK + lc) * t_inv);
        wy_st4_dev_h(t_dst + (row_base + lr + 8) * C + (row_base + lc), wy_ld4_tg_f(db + (lr + 8) * BLOCK + lc) * t_inv);
        // Zero upper-half blocks (0,1) and (2,3) inside K=32 tiles:
        if (sg == 0 || sg == 2) {
            wy_st4_dev_h(t_dst + (row_base + lr) * C + (row_base + BLOCK + lc), float4(0.0f));
            wy_st4_dev_h(t_dst + (row_base + lr + 8) * C + (row_base + BLOCK + lc), float4(0.0f));
        }
        // Off-diagonal 6 blocks spread across 4 simdgroups (2 blocks max per sg):
        if (sg == 0) {
            wy_st4_dev_h(t_dst + (1 * BLOCK + lr) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t10_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (1 * BLOCK + lr + 8) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t10_s + (lr + 8) * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t30_s + lr * BLOCK + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr + 8) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t30_s + (lr + 8) * BLOCK + lc) * t_inv);
        } else if (sg == 1) {
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t21_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr + 8) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t21_s + (lr + 8) * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t20_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr + 8) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t20_s + (lr + 8) * A_STRIDE + lc) * t_inv);
        } else if (sg == 2) {
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr) * C + (2 * BLOCK + lc), wy_ld4_tg_f(t32_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr + 8) * C + (2 * BLOCK + lc), wy_ld4_tg_f(t32_s + (lr + 8) * A_STRIDE + lc) * t_inv);
        } else {
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t31_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr + 8) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t31_s + (lr + 8) * A_STRIDE + lc) * t_inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
