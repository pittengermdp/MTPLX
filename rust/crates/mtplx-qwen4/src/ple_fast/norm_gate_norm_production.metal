
        const uint unit = threadgroup_position_in_grid.x;
        const uint batch = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint S_ROWS = hidden_in_shape[1];
        const uint s = unit / HC;
        const uint g = unit - s * HC;
        const size_t seq_idx = (size_t)batch * S_ROWS + s;
        const size_t group_off = (seq_idx * HC + g) * H;
        const size_t val_off = seq_idx * H;
        const size_t w_off = (size_t)g * H;

        threadgroup float tg_k[32];
        threadgroup float tg_q[32];
        threadgroup float tg_scalars[4];

        // Pass 1: exact rms_single_row statistics (N_READS=4 contiguous/logical lane)
        // for key & hidden, preserving the 512-lane reduction tree at 256 threads.
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
            tg_q[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * NUM_SG < LOGICAL_SG; ++pass) {
            const uint lsg = pass * NUM_SG + sg;
            float sum_k = 0.0f;
            float sum_q = 0.0f;
            if (lsg < LOGICAL_SG) {
                const uint lt = lsg * 32u + lane;
                for (uint r = 0u; r < H; r += LOGICAL_TG * N_READS) {
                    const uint base = r + lt * N_READS;
                    #pragma unroll
                    for (uint i = 0u; i < N_READS; ++i) {
                        const uint d = base + i;
                        if (d < H) {
                            const float kv = float(key_in[group_off + d]);
                            const float qv = float(hidden_in[group_off + d]);
                            sum_k += kv * kv;
                            sum_q += qv * qv;
                        }
                    }
                }
            }
            sum_k = simd_sum(sum_k);
            sum_q = simd_sum(sum_q);
            if (lane == 0u && lsg < LOGICAL_SG) {
                tg_k[lsg] = sum_k;
                tg_q[lsg] = sum_q;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float rk = simd_sum(tg_k[lane]);
            const float rq = simd_sum(tg_q[lane]);
            if (lane == 0u) {
                tg_scalars[0] = metal::precise::rsqrt(rk / float(H) + RMS_EPS);
                tg_scalars[1] = metal::precise::rsqrt(rq / float(H) + RMS_EPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_k = tg_scalars[0];
        const float inv_q = tg_scalars[1];

        // Pass 2: GroupedRMSNorm(key) * GroupedRMSNorm(hidden) dot product,
        // preserving the logical 512-lane reduction tree.
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * NUM_SG < LOGICAL_SG; ++pass) {
            const uint lsg = pass * NUM_SG + sg;
            float dot = 0.0f;
            if (lsg < LOGICAL_SG) {
                const uint lt = lsg * 32u + lane;
                for (uint r = 0u; r < H; r += LOGICAL_TG * N_READS) {
                    const uint base = r + lt * N_READS;
                    #pragma unroll
                    for (uint i = 0u; i < N_READS; ++i) {
                        const uint d = base + i;
                        if (d < H) {
                            const T nk = static_cast<T>(float(key_in[group_off + d]) * inv_k) * norm_key_w[w_off + d];
                            const T nq = static_cast<T>(float(hidden_in[group_off + d]) * inv_q) * norm_query_w[w_off + d];
                            const T prod = nk * nq;
                            dot += float(prod);
                        }
                    }
                }
            }
            dot = simd_sum(dot);
            if (lane == 0u && lsg < LOGICAL_SG) {
                tg_k[lsg] = dot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float rd = simd_sum(tg_k[lane]);
            if (lane == 0u) {
                const T dot_t = static_cast<T>(rd);
                const T g0 = static_cast<T>(float(dot_t) * INV_SQRT_H);
                const float gf = float(g0);
                const T mag_t = static_cast<T>(metal::sqrt(metal::max(metal::abs(gf), 1e-6f)));
                const T sgn_t = (gf > 0.0f) ? static_cast<T>(1.0f) : ((gf < 0.0f) ? static_cast<T>(-1.0f) : static_cast<T>(0.0f));
                const T g_shaped = mag_t * sgn_t;
                const T sig = mtplx_exact_sigmoid(g_shaped);
                tg_scalars[2] = float(sig);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const T sig_t = static_cast<T>(tg_scalars[2]);
        if (tid == 0u) {
            gate_sig_out[seq_idx * HC + g] = sig_t;
        }

        // Pass 3: exact rms_single_row sum for norm_conv(value * sig_t),
        // preserving the logical 512-lane reduction tree without DRAM spill.
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * NUM_SG < LOGICAL_SG; ++pass) {
            const uint lsg = pass * NUM_SG + sg;
            float sum_c = 0.0f;
            if (lsg < LOGICAL_SG) {
                const uint lt = lsg * 32u + lane;
                for (uint r = 0u; r < H; r += LOGICAL_TG * N_READS) {
                    const uint base = r + lt * N_READS;
                    #pragma unroll
                    for (uint i = 0u; i < N_READS; ++i) {
                        const uint d = base + i;
                        if (d < H) {
                            const T gv = value_in[val_off + d] * sig_t;
                            const float gf = float(gv);
                            sum_c += gf * gf;
                        }
                    }
                }
            }
            sum_c = simd_sum(sum_c);
            if (lane == 0u && lsg < LOGICAL_SG) {
                tg_k[lsg] = sum_c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float rc = simd_sum(tg_k[lane]);
            if (lane == 0u) {
                tg_scalars[3] = metal::precise::rsqrt(rc / float(H) + RMS_EPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_c = tg_scalars[3];

        // Pass 4: normed_gated = GroupedRMSNorm(value * sig_t) * norm_conv_w
        // (recomputes value_in * sig_t identically in registers; zero [B,S,C] read/write).
        for (uint r = 0u; r < H; r += TG_THREADS * N_READS) {
            const uint base = r + tid * N_READS;
            #pragma unroll
            for (uint i = 0u; i < N_READS; ++i) {
                const uint d = base + i;
                if (d < H) {
                    const T gv = value_in[val_off + d] * sig_t;
                    normed_out[group_off + d] =
                        static_cast<T>(float(gv) * inv_c) * norm_conv_w[w_off + d];
                }
            }
        }
    