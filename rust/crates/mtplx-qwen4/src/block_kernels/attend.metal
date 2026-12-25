    // Grid: (ROW_TILES * @THREADS@, NUM_KV_HEADS, NSPLIT), TG: (@THREADS@, 1, 1).
    // Fused (q_row, gqa_head) Split-KV FlashAttention over circular ring + block KV.
    constexpr uint32_t FUSED_M = uint32_t(BLOCK_SIZE) * uint32_t(GQA_RATIO);
    const uint32_t m_tile = threadgroup_position_in_grid.x * @TILE@u;
    const uint32_t kv_head = threadgroup_position_in_grid.y;
    const uint32_t split_idx = threadgroup_position_in_grid.z;
    if (m_tile >= FUSED_M || kv_head >= uint32_t(NUM_KV_HEADS) || split_idx >= uint32_t(NSPLIT)) {
        return;
    }

    const uint32_t tid = thread_position_in_threadgroup.x;
    const uint32_t sg = simdgroup_index_in_threadgroup;
    const uint32_t lane = thread_index_in_simdgroup;
    const uint32_t m_valid = min(@TILE@u, FUSED_M - m_tile);

    const int r_start = ring_start[0];
    const int r_end = ring_end[0];
    int p_val = 0;
    if (WINDOW > 0) {
        p_val = pos[0];
    } else {
        (void)pos;
    }

    const uint32_t tile_q_min = m_tile / uint32_t(GQA_RATIO);
    int tile_win_start = r_start;
    if (WINDOW > 0) {
        const int w_min = (p_val + int(tile_q_min)) - int(WINDOW) + 1;
        if (w_min > tile_win_start) tile_win_start = w_min;
    }
    const uint32_t n_ring = (r_end > tile_win_start) ? uint32_t(r_end - tile_win_start) : 0u;
    const uint32_t total_keys = n_ring + uint32_t(BLOCK_SIZE);
    const uint32_t total_tiles = (total_keys + 31u) >> 5u;

    const uint32_t tile_lo = (split_idx * total_tiles) / uint32_t(NSPLIT);
    const uint32_t tile_hi = ((split_idx + 1u) * total_tiles) / uint32_t(NSPLIT);
    if (tile_lo >= tile_hi) {
        
        if (tid < m_valid) {
            const uint32_t gr = m_tile + tid;
            const size_t ml_off =
                (size_t(kv_head) * size_t(FUSED_M) + size_t(gr)) * size_t(NSPLIT) + size_t(split_idx);
            part_m[ml_off] = -1.0e38f;
            part_l[ml_off] = 0.0f;
        }
        return;
    }

    const size_t ring_head_off = size_t(kv_head) * size_t(ring_k_shape[2]) * 128u;
    const device T* ring_k_head = ring_k + ring_head_off;
    const device T* ring_v_head = ring_v + ring_head_off;
    const float scale_log2e = float(1.275174308e-01f);

    const uint32_t ld_tok0 = tid >> 4u;
    const uint32_t ld_col8 = (tid & 15u) << 3u;
    const uint32_t sg_m_base = sg * 8u;
    const bool sg_active = (sg_m_base < m_valid);

    struct alignas(16) RingGqaKvPair {
        T k_stage[4096];
        T v_stage[4096];
    };
    union alignas(16) RingGqaSgScoreProb {
        float scores[256];
        T probs[256];
    };
    struct alignas(16) RingGqaTgMem {
        union {
            RingGqaKvPair kv;
            T q_stage[@STAGED@];
        } buf;
        RingGqaSgScoreProb sp[@SIMDGROUPS@];
        float row_alpha[@TILE@];
        float row_m[@TILE@];
        float row_l[@TILE@];
        uint32_t row_nan[@TILE@];
    };
    static_assert(sizeof(RingGqaTgMem) == @BYTES@u, "RingGqaTgMem MPP byte budget drift");
    static_assert(sizeof(RingGqaTgMem) <= 28672u, "RingGqaTgMem exceeded 28 KiB ceiling");
    threadgroup RingGqaTgMem tg;

    // Stage fused Q tile [BM, 128] once into buf.q_stage (reused by kv after prologue).
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t r_loc = ld_tok0 + p * @STRIDE@u;
        uint4 qv = uint4(0u);
        if (r_loc < m_valid) {
            const uint32_t gr = m_tile + r_loc;
            const uint32_t qr = gr / uint32_t(GQA_RATIO);
            const uint32_t gh = gr - qr * uint32_t(GQA_RATIO);
            const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
            const size_t qoff = (size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u + size_t(ld_col8);
            qv = *reinterpret_cast<const device uint4*>(q + qoff);
        }
        *reinterpret_cast<threadgroup uint4*>(&tg.buf.q_stage[r_loc * 128u + ld_col8]) = qv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 32, 32,
        false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> mm_qk;
    auto tQ = tensor<threadgroup T, extents<int, 128, 8>, tensor_inline>(
        &tg.buf.q_stage[sg_m_base * 128u],
        extents<int, 128, 8>()
    );
    auto qc0 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    auto qc1 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    auto qc2 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    auto qc3 = mm_qk.template get_left_input_cooperative_tensor<T, T, float>();
    if (sg_active) {
        auto sq0 = tQ.template slice<32, 8>(0, 0);
        auto sq1 = tQ.template slice<32, 8>(32, 0);
        auto sq2 = tQ.template slice<32, 8>(64, 0);
        auto sq3 = tQ.template slice<32, 8>(96, 0);
        qc0.load(sq0);
        qc1.load(sq1);
        qc2.load(sq2);
        qc3.load(sq3);
    }

    // Overlap first K tile DRAM fetch with Q fragment load.
    uint4 k0_reg[@PASSES@];
    mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, @STRIDE@u, @PASSES@u>(
        k0_reg, ring_k_head, block_k, kv_head, tile_win_start, n_ring, total_keys,
        tile_lo << 5u, ld_tok0, ld_col8
    );

    // Wait for all SGs to finish reading q_stage before overwriting with k_stage.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mtplx_rgqa_store_tile<T, @STRIDE@u, @PASSES@u>(tg.buf.kv.k_stage, k0_reg, ld_tok0, ld_col8);

    auto tK = tensor<threadgroup T, extents<int, 128, 32>, tensor_inline>(
        &tg.buf.kv.k_stage[0],
        extents<int, 128, 32>()
    );
    auto sK0 = tK.template slice<32, 32>(0, 0);
    auto sK1 = tK.template slice<32, 32>(32, 0);
    auto sK2 = tK.template slice<32, 32>(64, 0);
    auto sK3 = tK.template slice<32, 32>(96, 0);
    auto ct_qk = mm_qk.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(qc0)>, decltype(sK0), float>();

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 32, 32,
        false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> mm_pv;
    auto tP = tensor<threadgroup T, extents<int, 32, 8>, tensor_inline>(
        &tg.sp[sg].probs[0],
        extents<int, 32, 8>()
    );
    auto pc = mm_pv.template get_left_input_cooperative_tensor<T, T, float>();
    auto tV = tensor<threadgroup T, extents<int, 128, 32>, tensor_inline>(
        &tg.buf.kv.v_stage[0],
        extents<int, 128, 32>()
    );
    auto sV0 = tV.template slice<32, 32>(0, 0);
    auto sV1 = tV.template slice<32, 32>(32, 0);
    auto sV2 = tV.template slice<32, 32>(64, 0);
    auto sV3 = tV.template slice<32, 32>(96, 0);
    auto ct_o0 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    auto ct_o1 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    auto ct_o2 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    auto ct_o3 = mm_pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pc)>, decltype(sV0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
        if (ct_o0.is_valid_element(i)) {
            ct_o0[i] = 0.0f;
            ct_o1[i] = 0.0f;
            ct_o2[i] = 0.0f;
            ct_o3[i] = 0.0f;
        }
    }

    // Per-lane softmax mapping inside each 32-lane SG: 8 rows x 4 lanes (8 keys/lane).
    const uint32_t sm_r_loc = lane >> 2u;
    const uint32_t sm_sub = lane & 3u;
    const uint32_t sm_t_base = sm_sub << 3u;
    const uint32_t my_r = sg_m_base + sm_r_loc;
    const bool my_r_live = (my_r < m_valid);
    const uint32_t my_gr = m_tile + my_r;
    const uint32_t my_q_row = my_r_live ? (my_gr / uint32_t(GQA_RATIO)) : 0u;

    uint32_t my_win_off = 0u;
    uint32_t tile_win_max_off = 0u;
    if (WINDOW > 0) {
        if (n_ring > 0u) {
            const int my_w = (p_val + int(my_q_row)) - int(WINDOW) + 1;
            const int my_ws = (my_w > r_start) ? my_w : r_start;
            const int my_wc = (my_ws > r_end) ? r_end : my_ws;
            my_win_off = (my_wc > tile_win_start) ? uint32_t(my_wc - tile_win_start) : 0u;

            const uint32_t tile_q_max = (m_tile + m_valid - 1u) / uint32_t(GQA_RATIO);
            const int max_w = (p_val + int(tile_q_max)) - int(WINDOW) + 1;
            const int max_ws = (max_w > r_start) ? max_w : r_start;
            const int max_wc = (max_ws > r_end) ? r_end : max_ws;
            tile_win_max_off = (max_wc > tile_win_start) ? uint32_t(max_wc - tile_win_start) : 0u;
        }
    }
    const uint32_t my_c_hi = n_ring + ((CAUSAL != 0) ? (my_q_row + 1u) : uint32_t(BLOCK_SIZE));

    float my_m = -3.402823466e+38f;
    float my_l = 0.0f;
    uint32_t my_nan = 0u;

    for (uint32_t ti = tile_lo; ti < tile_hi; ++ti) {
        const uint32_t t0 = ti << 5u;

        // Barrier 1 of 2: publish K[ti] and wait for PV[ti-1] reads of v_stage.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Software-pipeline V[ti] DRAM load while computing QK[ti].
        uint4 v_reg[@PASSES@];
        mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, @STRIDE@u, @PASSES@u>(
            v_reg, ring_v_head, block_v, kv_head, tile_win_start, n_ring, total_keys,
            t0, ld_tok0, ld_col8
        );

        bool do_pv = false;
        bool any_rescale = false;
        if (sg_active) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {
                if (ct_qk.is_valid_element(i)) {
                    ct_qk[i] = 0.0f;
                }
            }
            mm_qk.run(qc0, sK0, ct_qk);
            mm_qk.run(qc1, sK1, ct_qk);
            mm_qk.run(qc2, sK2, ct_qk);
            mm_qk.run(qc3, sK3, ct_qk);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {
                if (ct_qk.is_valid_element(i)) {
                    const auto coord = ct_qk.get_multidimensional_index(i);
                    tg.sp[sg].scores[uint32_t(coord[1]) * 32u + uint32_t(coord[0])] =
                        ct_qk[i] * scale_log2e;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const bool is_interior = (t0 >= tile_win_max_off) && (t0 + 32u <= n_ring);
            float sv[8];
            bool vis[8];
            float tmax = -3.402823466e+38f;
            uint32_t tile_vis = 0u;
            uint32_t tile_nan = my_nan;
            #pragma clang loop unroll(full)
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = sm_t_base + e;
                const uint32_t c = t0 + t;
                const bool v_ok = my_r_live && (is_interior || ((c >= my_win_off) && (c < my_c_hi)));
                vis[e] = v_ok;
                const float s_val = tg.sp[sg].scores[sm_r_loc * 32u + t];
                sv[e] = s_val;
                if (v_ok) {
                    tile_vis = 1u;
                    if (mtplx_rgqa_is_nan_f32(s_val)) {
                        tile_nan = 1u;
                    } else {
                        tmax = max(tmax, s_val);
                    }
                }
            }

            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
            tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));
            tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));
            tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));
            tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));
            if (tile_vis != 0u && tile_nan == 0u && !mtplx_rgqa_is_finite_f32(tmax)) {
                tile_nan = 1u;
            }

            float alpha = 1.0f;
            T p_q[8];
            if (tile_nan != 0u) {
                my_nan = 1u;
                #pragma clang loop unroll(full)
                for (uint32_t e = 0u; e < 8u; ++e) p_q[e] = T(0.0f);
            } else if (tile_vis != 0u) {
                if (my_l == 0.0f) {
                    my_m = tmax;
                } else {
                    const float delta = tmax - my_m;
                    if (delta > 8.0f) {
                        const float m_diff = my_m - tmax;
                        alpha = (m_diff > -126.0f) ? metal::exp2(m_diff) : 0.0f;
                        my_m = tmax;
                    }
                }
                float tsum = 0.0f;
                #pragma clang loop unroll(full)
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float diff = sv[e] - my_m;
                    const float p_raw = (vis[e] && (diff > -126.0f)) ? metal::exp2(diff) : 0.0f;
                    const T pq = T(p_raw);
                    p_q[e] = pq;
                    tsum += float(pq);
                }
                tsum += simd_shuffle_xor(tsum, ushort(1));
                tsum += simd_shuffle_xor(tsum, ushort(2));
                my_l = fma(alpha, my_l, tsum);
            } else {
                #pragma clang loop unroll(full)
                for (uint32_t e = 0u; e < 8u; ++e) p_q[e] = T(0.0f);
            }

            // Wait for all lanes in this SG to finish reading scores before overwriting with probs.
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint32_t e = 0u; e < 8u; ++e) {
                tg.sp[sg].probs[sm_r_loc * 32u + sm_t_base + e] = p_q[e];
            }
            if (sm_sub == 0u) {
                tg.row_alpha[my_r] = alpha;
            }
            do_pv = (simd_or((tile_vis != 0u && tile_nan == 0u) ? 1u : 0u) != 0u);
            any_rescale = (simd_or((alpha != 1.0f) ? 1u : 0u) != 0u);
        }

        mtplx_rgqa_store_tile<T, @STRIDE@u, @PASSES@u>(tg.buf.kv.v_stage, v_reg, ld_tok0, ld_col8);

        // Barrier 2 of 2: publish V[ti], probs[ti], row_alpha[ti] and wait for QK[ti] reads of k_stage.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool has_next = (ti + 1u) < tile_hi;
        uint4 kn_reg[@PASSES@];
        if (has_next) {
            mtplx_rgqa_load_tile<T, NUM_KV_HEADS, RING_CAP, @STRIDE@u, @PASSES@u>(
                kn_reg, ring_k_head, block_k, kv_head, tile_win_start, n_ring, total_keys,
                t0 + 32u, ld_tok0, ld_col8
            );
        }

        if (sg_active && do_pv) {
            if (any_rescale) {
                #pragma clang loop unroll(full)
                for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
                    if (ct_o0.is_valid_element(i)) {
                        const auto coord = ct_o0.get_multidimensional_index(i);
                        const float a = tg.row_alpha[sg_m_base + uint32_t(coord[1])];
                        ct_o0[i] *= a;
                        ct_o1[i] *= a;
                        ct_o2[i] *= a;
                        ct_o3[i] *= a;
                    }
                }
            }
            pc.load(tP);
            mm_pv.run(pc, sV0, ct_o0);
            mm_pv.run(pc, sV1, ct_o1);
            mm_pv.run(pc, sV2, ct_o2);
            mm_pv.run(pc, sV3, ct_o3);
        }

        if (has_next) {
            mtplx_rgqa_store_tile<T, @STRIDE@u, @PASSES@u>(tg.buf.kv.k_stage, kn_reg, ld_tok0, ld_col8);
        }
    }

    if (sg_active) {
        if (sm_sub == 0u) {
            tg.row_m[my_r] = my_m;
            tg.row_l[my_r] = my_l;
            tg.row_nan[my_r] = my_nan;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        
        if (sm_sub == 0u && my_r_live) {
            const size_t ml_off =
                (size_t(kv_head) * size_t(FUSED_M) + size_t(my_gr)) * size_t(NSPLIT) + size_t(split_idx);
            if (my_nan != 0u) {
                part_m[ml_off] = mtplx_rgqa_quiet_nan_f32();
                part_l[ml_off] = mtplx_rgqa_quiet_nan_f32();
            } else if (my_l > 0.0f) {
                part_m[ml_off] = my_m;
                part_l[ml_off] = my_l;
            } else {
                part_m[ml_off] = -1.0e38f;
                part_l[ml_off] = 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
            if (ct_o0.is_valid_element(i)) {
                const auto coord = ct_o0.get_multidimensional_index(i);
                const uint32_t r = sg_m_base + uint32_t(coord[1]);
                if (r < m_valid && tg.row_nan[r] == 0u && tg.row_l[r] > 0.0f) {
                    const uint32_t col = uint32_t(coord[0]);
                    const uint32_t gr = m_tile + r;
                    const size_t p_row_off =
                        ((size_t(kv_head) * size_t(FUSED_M) + size_t(gr)) * size_t(NSPLIT) + size_t(split_idx)) * 128u;
                    part_o[p_row_off + col] = ct_o0[i];
                    part_o[p_row_off + 32u + col] = ct_o1[i];
                    part_o[p_row_off + 64u + col] = ct_o2[i];
                    part_o[p_row_off + 96u + col] = ct_o3[i];
                }
            }
        }
    }
