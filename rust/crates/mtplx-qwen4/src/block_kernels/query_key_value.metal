    // Grid: ((NUM_HEADS + 2 * NUM_KV_HEADS) * 32, rows, 1), TG: (32, 1, 1).
    const uint h_idx = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint Q_DIM = uint(NUM_HEADS) * uint(HEAD_DIM);
    constexpr uint KV_DIM = uint(NUM_KV_HEADS) * uint(HEAD_DIM);
    constexpr uint TOTAL_DIM = Q_DIM + 2u * KV_DIM;
    constexpr uint HALF_D = uint(HEAD_DIM) / 2u;
    constexpr uint V = (uint(HEAD_DIM) + 31u) / 32u;

    if (row >= uint(qkv_shape[1])) return;

    if (h_idx >= uint(NUM_HEADS) + uint(NUM_KV_HEADS)) {
        const uint vh = h_idx - uint(NUM_HEADS) - uint(NUM_KV_HEADS);
        if (vh >= uint(NUM_KV_HEADS)) return;
        const uint in_base = row * TOTAL_DIM + Q_DIM + KV_DIM + vh * uint(HEAD_DIM);
        const uint out_base = (row * uint(NUM_KV_HEADS) + vh) * uint(HEAD_DIM);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < V; ++i) {
            const uint d = lane + i * 32u;
            if (d < uint(HEAD_DIM)) {
                v_out[out_base + d] = qkv[in_base + d];
            }
        }
        return;
    }

    const bool is_q = (h_idx < uint(NUM_HEADS));
    const uint local_h = is_q ? h_idx : (h_idx - uint(NUM_HEADS));
    const uint in_base = row * TOTAL_DIM + (is_q ? 0u : Q_DIM) + local_h * uint(HEAD_DIM);

    constexpr uint VP = (HALF_D + 31u) / 32u;
    float x0[VP];
    float x1[VP];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float a = float(qkv[in_base + p_idx]);
            const float b = float(qkv[in_base + p_idx + HALF_D]);
            x0[i] = a;
            x1[i] = b;
            ss += a * a + b * b;
        } else {
            x0[i] = 0.0f;
            x1[i] = 0.0f;
        }
    }
    const float inv_rms = metal::rsqrt(simd_sum(ss) / float(HEAD_DIM) + float(RMS_EPS_LIT));
    const float position = float(pos[0] + int(row));
    const float neg_log_base = -2.0f * metal::log(float(ROPE_BASE_LIT)) / float(HEAD_DIM);

    const uint out_base = is_q
        ? ((row * uint(NUM_HEADS) + local_h) * uint(HEAD_DIM))
        : ((row * uint(NUM_KV_HEADS) + local_h) * uint(HEAD_DIM));

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float w0 = is_q ? float(q_norm_w[p_idx]) : float(k_norm_w[p_idx]);
            const float w1 = is_q ? float(q_norm_w[p_idx + HALF_D]) : float(k_norm_w[p_idx + HALF_D]);
            const float n0 = float(T(x0[i] * inv_rms * w0));
            const float n1 = float(T(x1[i] * inv_rms * w1));
            const float theta = position * metal::exp(float(p_idx) * neg_log_base);
            float c_val;
            const float s_val = metal::sincos(theta, c_val);
            const T r0 = T(n0 * c_val - n1 * s_val);
            const T r1 = T(n1 * c_val + n0 * s_val);
            if (is_q) {
                q_out[out_base + p_idx] = r0;
                q_out[out_base + p_idx + HALF_D] = r1;
            } else {
                k_out[out_base + p_idx] = r0;
                k_out[out_base + p_idx + HALF_D] = r1;
            }
        }
    }
