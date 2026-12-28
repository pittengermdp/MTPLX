
        const uint unit = threadgroup_position_in_grid.x;
        const uint b = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint m = unit / HQ;
        const uint q_head = unit - m * HQ;
        const uint kv_head = q_head / GQA;
        const uint d0 = lane * ELEMS;

        const int N = kv_len[PER_BATCH_KV ? b : 0u];
        const int q_max_t = N - int(ROWS) + int(m);
        const int valid_end = (q_max_t < 0) ? 0 : ((q_max_t + 1 < N) ? (q_max_t + 1) : N);
        const float scale_log2 = scale_arr[0] * MTPLX_LOG2E;

        // Load log2(e)-prescaled query slice into registers.
        float q_reg[ELEMS];
        const size_t q_base = (size_t)b * (size_t)q_strides[0]
                            + (size_t)q_head * (size_t)q_strides[1]
                            + (size_t)m * (size_t)q_strides[2];
        if (q_strides[3] == 1) {
            device const T* qp = q + q_base + d0;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {
                q_reg[i] = float(qp[i]) * scale_log2;
            }
        } else {
            const size_t qs = (size_t)q_strides[3];
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {
                q_reg[i] = float(q[q_base + (size_t)(d0 + i) * qs]) * scale_log2;
            }
        }

        float o_reg[ELEMS];
        #pragma unroll
        for (uint i = 0u; i < ELEMS; ++i) {
            o_reg[i] = 0.0f;
        }
        float m_run = -INFINITY;
        float l_run = 0.0f;

        const size_t k_head_off = (size_t)b * (size_t)k_strides[0]
                                + (size_t)kv_head * (size_t)k_strides[1];
        const size_t k_seq_st = (size_t)k_strides[2];
        const size_t k_d_st = (size_t)k_strides[3];
        const size_t v_head_off = (size_t)b * (size_t)v_strides[0]
                                + (size_t)kv_head * (size_t)v_strides[1];
        const size_t v_seq_st = (size_t)v_strides[2];
        const size_t v_d_st = (size_t)v_strides[3];
        const bool kv_unit = (k_d_st == 1u && v_d_st == 1u);

        int t = 0;
        if (kv_unit) {
            // 4-token tiled online flash softmax with fast::exp2 (amortizes rescaling 4x, zero barriers).
            for (; t + 4 <= valid_end; t += 4) {
                device const T* k0 = k + k_head_off + (size_t)t * k_seq_st + d0;
                device const T* k1 = k0 + k_seq_st;
                device const T* k2 = k1 + k_seq_st;
                device const T* k3 = k2 + k_seq_st;

                float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    const float qv = q_reg[i];
                    dot0 = metal::fma(qv, float(k0[i]), dot0);
                    dot1 = metal::fma(qv, float(k1[i]), dot1);
                    dot2 = metal::fma(qv, float(k2[i]), dot2);
                    dot3 = metal::fma(qv, float(k3[i]), dot3);
                }
                const float s0 = simd_sum(dot0);
                const float s1 = simd_sum(dot1);
                const float s2 = simd_sum(dot2);
                const float s3 = simd_sum(dot3);

                const float tile_max = metal::max(metal::max(s0, s1), metal::max(s2, s3));
                const float new_max = (l_run > 0.0f) ? metal::max(m_run, tile_max) : tile_max;
                const float rescale = (l_run > 0.0f) ? fast::exp2(m_run - new_max) : 0.0f;

                const float w0 = fast::exp2(s0 - new_max);
                const float w1 = fast::exp2(s1 - new_max);
                const float w2 = fast::exp2(s2 - new_max);
                const float w3 = fast::exp2(s3 - new_max);
                l_run = l_run * rescale + ((w0 + w1) + (w2 + w3));
                m_run = new_max;

                device const T* v0 = v + v_head_off + (size_t)t * v_seq_st + d0;
                device const T* v1 = v0 + v_seq_st;
                device const T* v2 = v1 + v_seq_st;
                device const T* v3 = v2 + v_seq_st;

                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    float acc = o_reg[i] * rescale;
                    acc = metal::fma(w0, float(v0[i]), acc);
                    acc = metal::fma(w1, float(v1[i]), acc);
                    acc = metal::fma(w2, float(v2[i]), acc);
                    acc = metal::fma(w3, float(v3[i]), acc);
                    o_reg[i] = acc;
                }
            }
            for (; t < valid_end; ++t) {
                device const T* kt = k + k_head_off + (size_t)t * k_seq_st + d0;
                float dot = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    dot = metal::fma(q_reg[i], float(kt[i]), dot);
                }
                const float sc = simd_sum(dot);
                const float new_max = (l_run > 0.0f) ? metal::max(m_run, sc) : sc;
                const float rescale = (l_run > 0.0f) ? fast::exp2(m_run - new_max) : 0.0f;
                const float w = fast::exp2(sc - new_max);
                l_run = l_run * rescale + w;
                m_run = new_max;
                device const T* vt = v + v_head_off + (size_t)t * v_seq_st + d0;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    o_reg[i] = metal::fma(w, float(vt[i]), o_reg[i] * rescale);
                }
            }
        } else {
            for (; t < valid_end; ++t) {
                const size_t k_row = k_head_off + (size_t)t * k_seq_st;
                float dot = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    dot = metal::fma(q_reg[i], float(k[k_row + (size_t)(d0 + i) * k_d_st]), dot);
                }
                const float sc = simd_sum(dot);
                const float new_max = (l_run > 0.0f) ? metal::max(m_run, sc) : sc;
                const float rescale = (l_run > 0.0f) ? fast::exp2(m_run - new_max) : 0.0f;
                const float w = fast::exp2(sc - new_max);
                l_run = l_run * rescale + w;
                m_run = new_max;
                const size_t v_row = v_head_off + (size_t)t * v_seq_st;
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    o_reg[i] = metal::fma(w, float(v[v_row + (size_t)(d0 + i) * v_d_st]), o_reg[i] * rescale);
                }
            }
        }

        // Fused in-register normalize + sigmoid(gate) + [B, M, HQ * HEAD_DIM] store.
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        const size_t g_base = (size_t)b * (size_t)gate_strides[0]
                            + (size_t)m * (size_t)gate_strides[1]
                            + (size_t)q_head * (size_t)gate_strides[2];
        const size_t g_d_st = (size_t)gate_strides[3];
        const size_t out_base = (((size_t)b * ROWS + m) * HQ + q_head) * HEAD_DIM + d0;
        if (g_d_st == 1u) {
            device const T* gp = gate + g_base + d0;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {
                const T attn_val = static_cast<T>(o_reg[i] * inv_l);
                const T gv = gp[i];
                const T sig = mtplx_exact_sigmoid(gv);
                out[out_base + i] = static_cast<T>(float(attn_val) * float(sig));
            }
        } else {
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {
                const T attn_val = static_cast<T>(o_reg[i] * inv_l);
                const T gv = gate[g_base + (size_t)(d0 + i) * g_d_st];
                const T sig = mtplx_exact_sigmoid(gv);
                out[out_base + i] = static_cast<T>(float(attn_val) * float(sig));
            }
        }
    