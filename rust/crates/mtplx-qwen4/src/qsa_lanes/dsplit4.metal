
    constexpr int HEAD_DIM = 256;
    constexpr int DH = 64;
    constexpr int EXCHANGE = 32 * 16;

    const uint tid = thread_position_in_threadgroup.x;
    const int sg_d = int(tid >> 5); // 0..3
    const ushort lane = ushort(tid & 31u);
    const int dh_base = sg_d * DH;

    const int work = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);
    const int q_heads = int(q_shape[1]);
    const int kv_heads = int(k_shape[1]);
    const int cap = int(k_shape[2]);
    const int rows = int(q_shape[2]);
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const short2 sc = qsa_dsplit4_coord(lane);
    const int lane_dim = dh_base + 2 * int(sc.x);

#if QSA_DSPLIT4_PAIR
    const int max_u = int(u_entries_shape[2]);
    const int h_tiles = (GQA + 7) / 8;
    const int h_tile = work % h_tiles;
    const int w2 = work / h_tiles;
    const int kv_head = w2 % kv_heads;
    const int g = w2 / kv_heads;
    const int r_base = g * 2;
    const size_t u_row_base = (size_t(batch) * size_t(u_entries_shape[1]) + size_t(g)) * size_t(max_u);
    const int u_cnt = metal::min(u_counts[size_t(batch) * size_t(u_counts_shape[1]) + size_t(g)], max_u);
    const int n_blk_tiles = (u_cnt + 7) / 8;
    const int base_tail = ((pos_start + r_base) / 4) * 4;
    const int n_tiles = n_blk_tiles;
#else
    const int k_len = int(u_entries_shape[2]);
    const int h_tiles = (GQA + 15) / 16;
    const int h_tile = work % h_tiles;
    const int w2 = work / h_tiles;
    const int kv_head = w2 % kv_heads;
    const int row = w2 / kv_heads;
    const int q_pos = pos_start + row;
    const int comp_blk = (q_pos + 1) / 4;
    const int tail_start = comp_blk * 4;
    const int tail_cnt = metal::max(0, metal::min(q_pos + 1, total_tokens) - tail_start);
    const int n_sel_tiles = (k_len + 7) / 8;
    const size_t id_rb = size_t(batch) * size_t(u_entries_strides[0]) + size_t(row) * size_t(u_entries_strides[1]);
    const size_t ok_rb = size_t(batch) * size_t(u_counts_strides[0]) + size_t(row) * size_t(u_counts_strides[1]);
    const size_t id_ks = size_t(u_entries_strides[2]);
    const size_t ok_ks = size_t(u_counts_strides[2]);
    const int n_tiles = n_sel_tiles;
#endif

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<half, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<half, T, float>();
    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) {
        out_0[e] = 0.0f;
        out_1[e] = 0.0f;
    }

    const uint q_step = uint(q_strides[3]);
    const uint k_step = uint(k_strides[3]);
    const uint v_step = uint(v_strides[3]);
    const size_t k_row = size_t(k_strides[2]);
    const size_t v_row = size_t(v_strides[2]);
    const bool q_vec = (q_step == 1u) && ((uint(q_strides[0]) & 3u) == 0u) && ((uint(q_strides[1]) & 3u) == 0u) && ((uint(q_strides[2]) & 3u) == 0u);
    const bool k_vec = (k_step == 1u) && ((uint(k_strides[0]) & 3u) == 0u) && ((uint(k_strides[1]) & 3u) == 0u) && ((uint(k_strides[2]) & 3u) == 0u);
    const bool v_vec = (v_step == 1u) && ((uint(v_strides[0]) & 3u) == 0u) && ((uint(v_strides[1]) & 3u) == 0u) && ((uint(v_strides[2]) & 3u) == 0u);

    int my_qh[2], my_qr[2];
    bool my_live[2];
    QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
#if QSA_DSPLIT4_PAIR
        const int hl = h_tile * 8 + int(sc.y);
        my_qr[rp] = r_base + int(rp);
        my_qh[rp] = kv_head * GQA + hl;
        my_live[rp] = (hl < GQA) && (my_qr[rp] < rows);
#else
        const int hl = h_tile * 16 + int(sc.y) + int(rp) * 8;
        my_qr[rp] = row;
        my_qh[rp] = kv_head * GQA + hl;
        my_live[rp] = (hl < GQA);
#endif
    }

    T q_frag[2][16];
    QSA_DSPLIT4_UNROLL for (int step = 0; step < 2; ++step) {
        QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
            QSADsplit4Wide8<T> ld;
            if (my_live[rp]) {
                const device T* q_lane = q + (size_t(batch) * size_t(q_strides[0])
                    + size_t(my_qh[rp]) * size_t(q_strides[1])
                    + size_t(my_qr[rp]) * size_t(q_strides[2])
                    + size_t(lane_dim) * size_t(q_step));
                ld = qsa_dsplit4_load8<T>(q_lane, size_t(uint(step * 32) * q_step), q_step, q_vec);
            } else {
                QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) ld.e[e] = T(0);
            }
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {
                q_frag[step][(e >> 2) * 8 + rp * 4 + (e & 3)] = ld.e[e];
            }
        }
    }

    const device T* k_lane = k + (size_t(batch) * size_t(k_strides[0])
        + size_t(kv_head) * size_t(k_strides[1])
        + size_t(lane_dim) * size_t(k_step));
    const device T* v_lane = v + (size_t(batch) * size_t(v_strides[0])
        + size_t(kv_head) * size_t(v_strides[1])
        + size_t(lane_dim) * size_t(v_step));

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    const float score_scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));

    // Double-buffered ping-pong score exchange (16 KB): 1 barrier per 32-token tile.
    threadgroup float exchange[2 * 4 * EXCHANGE];
    int ping = 0;

    for (int tile = 0; tile <= n_tiles; ++tile) {
#if QSA_DSPLIT4_PAIR
        int tok = 0;
        uint rmask = 0u;
        if (tile < n_blk_tiles) {
            const int u_i = tile * 8 + int(lane >> 2);
            const int wi = int(lane & 3u);
            if (u_i < u_cnt) {
                const uint entry = u_entries[u_row_base + size_t(u_i)];
                const int t = int(entry >> 8u) * 4 + wi;
                if (t >= 0 && t < cap) {
                    tok = t;
                    rmask = entry & 3u;
                }
            }
        } else {
            const int t = base_tail + int(lane);
            if (int(lane) < 8 && t >= 0 && t < total_tokens && t < cap) {
                uint m = 0u;
                for (int qi = 0; qi < 2; ++qi) {
                    const int qr = r_base + qi;
                    if (qr < rows) {
                        const int qp = pos_start + qr;
                        const int ts = ((qp + 1) / 4) * 4;
                        if (t >= ts && t <= qp) m |= (1u << uint(qi));
                    }
                }
                if (m != 0u) {
                    tok = t;
                    rmask = m;
                }
            }
        }
        const uint any_m = uint(simd_vote::vote_t(simd_ballot(rmask != 0u)));
        if (any_m == 0u) continue;
        const int first_t = simd_shuffle(tok, ushort(metal::ctz(any_m)));
        const int safe_tok = (rmask != 0u) ? tok : first_t;
        const uint qm0 = uint(simd_vote::vote_t(simd_ballot((rmask & 1u) != 0u)));
        const uint qm1 = uint(simd_vote::vote_t(simd_ballot((rmask & 2u) != 0u)));
#else
        bool ok = false;
        int tok = 0;
        if (tile < n_sel_tiles) {
            const int bs = tile * 8 + int(lane >> 2);
            if (bs < k_len && bool(u_counts[ok_rb + size_t(bs) * ok_ks])) {
                const int bid = int(u_entries[id_rb + size_t(bs) * id_ks]);
                if (bid >= 0 && bid < comp_blk) {
                    const int t = bid * 4 + int(lane & 3u);
                    if (t < cap) {
                        ok = true;
                        tok = t;
                    }
                }
            }
        } else {
            const int t = tail_start + int(lane);
            if (int(lane) < tail_cnt && t >= 0 && t < total_tokens && t < cap) {
                ok = true;
                tok = t;
            }
        }
        const uint any_m = uint(simd_vote::vote_t(simd_ballot(ok)));
        if (any_m == 0u) continue;
        const int first_t = simd_shuffle(tok, ushort(metal::ctz(any_m)));
        const int safe_tok = ok ? tok : first_t;
        const uint qm0 = any_m;
        const uint qm1 = any_m;
#endif
        const uint tok0 = uint(simd_shuffle(safe_tok, ushort(sc.y)));
        const uint tok1 = uint(simd_shuffle(safe_tok, ushort(sc.y + 8)));
        const uint tok2 = uint(simd_shuffle(safe_tok, ushort(16 + sc.y)));
        const uint tok3 = uint(simd_shuffle(safe_tok, ushort(24 + sc.y)));
        const size_t k_at0 = size_t(tok0) * k_row;
        const size_t k_at1 = size_t(tok1) * k_row;
        const size_t k_at2 = size_t(tok2) * k_row;
        const size_t k_at3 = size_t(tok3) * k_row;
        const size_t v_at0 = size_t(tok0) * v_row;
        const size_t v_at1 = size_t(tok1) * v_row;
        const size_t v_at2 = size_t(tok2) * v_row;
        const size_t v_at3 = size_t(tok3) * v_row;

        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) qk_c[e] = 0.0f;
        QSA_DSPLIT4_UNROLL for (int step = 0; step < 2; ++step) {
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) qk_a[e] = q_frag[step][e];
            const size_t d_off = size_t(uint(step * 32) * k_step);
            const QSADsplit4Wide8<T> l0 = qsa_dsplit4_load8<T>(k_lane, k_at0 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l1 = qsa_dsplit4_load8<T>(k_lane, k_at1 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l2 = qsa_dsplit4_load8<T>(k_lane, k_at2 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l3 = qsa_dsplit4_load8<T>(k_lane, k_at3 + d_off, k_step, k_vec);
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {
                const short db = (e >> 2) * 16 + (e & 3);
                qk_b[db] = l0.e[e];
                qk_b[db + 4] = l1.e[e];
                qk_b[db + 8] = l2.e[e];
                qk_b[db + 12] = l3.e[e];
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        const int ex_base = ping * 4 * EXCHANGE;
        threadgroup float* mine = exchange + (ex_base + sg_d * EXCHANGE + int(lane) * 16);
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) mine[e] = qk_c[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float* p0 = exchange + (ex_base + 0 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p1 = exchange + (ex_base + 1 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p2 = exchange + (ex_base + 2 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p3 = exchange + (ex_base + 3 * EXCHANGE + int(lane) * 16);
        float scores[16];
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) {
            scores[e] = (p0[e] + p1[e]) + (p2[e] + p3[e]);
        }
        ping ^= 1;

        float probs[16];
        float corr[2];
        QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const uint rtm = (rp == 0) ? qm0 : qm1;
            float tmax = -1.0e38f;
            QSA_DSPLIT4_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_DSPLIT4_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = nh * 8 + rp * 4 + col;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(col);
                    const bool ok_t = my_live[rp] && (((rtm >> bit) & 1u) != 0u);
                    const float sc_v = ok_t ? (scores[at] * score_scale_log2) : -1.0e38f;
                    probs[at] = sc_v;
                    tmax = metal::max(tmax, sc_v);
                }
            }
            tmax = metal::max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = metal::max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            const float nmax = metal::max(row_max[rp], tmax);
            const float c_v = (row_max[rp] > -1.0e37f) ? metal::exp2(row_max[rp] - nmax) : 0.0f;
            corr[rp] = (nmax == row_max[rp]) ? 1.0f : c_v;
            float tsum = 0.0f;
            QSA_DSPLIT4_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_DSPLIT4_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = nh * 8 + rp * 4 + col;
                    const float p = (probs[at] > -1.0e37f) ? metal::exp2(probs[at] - nmax) : 0.0f;
                    probs[at] = p;
                    tsum += p;
                }
            }
            tsum += simd_shuffle_xor(tsum, ushort(1));
            tsum += simd_shuffle_xor(tsum, ushort(8));
            row_max[rp] = nmax;
            row_sum[rp] = metal::fma(row_sum[rp], corr[rp], tsum);
        }

        if (simd_any(corr[0] != 1.0f || corr[1] != 1.0f)) {
            QSA_DSPLIT4_RESCALE(out_0)
            QSA_DSPLIT4_RESCALE(out_1)
        }
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) pv_a[e] = half(probs[e]);
        QSA_DSPLIT4_PV_GROUP(0, out_0)
        QSA_DSPLIT4_PV_GROUP(1, out_1)
    }

    QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
        if (!my_live[rp]) continue;
        const float inv_s = (row_sum[rp] > 0.0f) ? (1.0f / row_sum[rp]) : 0.0f;
        const size_t ob =
            (((size_t(batch) * size_t(q_heads) + size_t(my_qh[rp])) * size_t(rows) + size_t(my_qr[rp]))
                * size_t(HEAD_DIM))
            + size_t(dh_base);
        {
            vec<OUT_T, 4> lo_v, hi_v;
            QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {
                lo_v[c] = OUT_T(out_0[rp * 4 + c] * inv_s);
                hi_v[c] = OUT_T(out_0[8 + rp * 4 + c] * inv_s);
            }
            device OUT_T* dst = out + ob + size_t(2 * int(sc.x));
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst) = lo_v;
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst + 4) = hi_v;
        }
        {
            vec<OUT_T, 4> lo_v, hi_v;
            QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {
                lo_v[c] = OUT_T(out_1[rp * 4 + c] * inv_s);
                hi_v[c] = OUT_T(out_1[8 + rp * 4 + c] * inv_s);
            }
            device OUT_T* dst = out + ob + size_t(32 + 2 * int(sc.x));
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst) = lo_v;
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst + 4) = hi_v;
        }
    }
