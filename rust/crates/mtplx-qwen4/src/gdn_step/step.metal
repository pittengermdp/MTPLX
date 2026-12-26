    // One threadgroup per value head.
    constexpr int NSG = THREADS / 32;
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)HV_PER_HK;
    const bool owner = (hv % (uint)HV_PER_HK) == 0u;  // the head that writes the shared q and k channels
    const size_t XS = (size_t)xnew_strides[0];
    const size_t ZS = (size_t)zrow_strides[0];
    const size_t AS = (size_t)arow_strides[0];
    const size_t BS = (size_t)brow_strides[0];
    const size_t SS = (size_t)state_strides[0];
    const size_t DS = (size_t)dstate_strides[0];

    threadgroup T qn[S * HD];
    threadgroup T kn[S * HD];
    threadgroup T vn[S * HD];
    threadgroup T outv[S * HD];
    threadgroup float decay[S];
    threadgroup float beta[S];

    #define GDN_STREAM(t, g) ((t) < 3 ? (float)state[(size_t)((t) * C + (g)) * SS] : (float)xnew[(size_t)((t) - 3) * XS + (g)])

    // The depthwise conv of this head's q, k and v channels, rounded to T, and silu.
    for (uint i = tid; i < 3u * (uint)HD; i += (uint)THREADS) {
        uint g;
        if (i < (uint)HD) {
            g = hk * (uint)HD + i;
        } else if (i < 2u * (uint)HD) {
            g = (uint)QK + hk * (uint)HD + (i - (uint)HD);
        } else {
            g = 2u * (uint)QK + hv * (uint)HD + (i - 2u * (uint)HD);
        }
        const float w0 = (float)cw[g * 4 + 0];
        const float w1 = (float)cw[g * 4 + 1];
        const float w2 = (float)cw[g * 4 + 2];
        const float w3 = (float)cw[g * 4 + 3];
        for (int s = 0; s < S; ++s) {
            float acc = 0.0f;
            acc = metal::fma(GDN_STREAM(s + 0, g), w0, acc);
            acc = metal::fma(GDN_STREAM(s + 1, g), w1, acc);
            acc = metal::fma(GDN_STREAM(s + 2, g), w2, acc);
            acc = metal::fma(GDN_STREAM(s + 3, g), w3, acc);
            const T conv = (T)acc;
            const T sv = silu_table[as_type<ushort>(conv)];
            if (i < (uint)HD) {
                qn[s * HD + i] = sv;
            } else if (i < 2u * (uint)HD) {
                kn[s * HD + (i - (uint)HD)] = sv;
            } else {
                vn[s * HD + (i - 2u * (uint)HD)] = sv;
            }
        }
        if (i >= 2u * (uint)HD || owner) {
            state_out[0 * C + g] = (T)GDN_STREAM(S + 0, g);
            state_out[1 * C + g] = (T)GDN_STREAM(S + 1, g);
            state_out[2 * C + g] = (T)GDN_STREAM(S + 2, g);
        }
    }
    #undef GDN_STREAM

    if (tid < (uint)S) {
        const T a = arow[(size_t)tid * AS + hv];
        const T b = brow[(size_t)tid * BS + hv];
        decay[tid] = gdn_decay(static_cast<float>(A_log[hv]), a, dt_bias[hv]);
        beta[tid] = (float)beta_table[as_type<ushort>(b)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The l2 norm of each row's q and k, one simdgroup each, summed as MLX's row reduce sums 128 values.
    const T q_scale = (T)inv_scale;
    for (uint vec = sg; vec < 2u * (uint)S; vec += (uint)NSG) {
        const bool is_q = (vec < (uint)S);
        const uint s = is_q ? vec : (vec - (uint)S);
        threadgroup T* buf = is_q ? (qn + s * (uint)HD) : (kn + s * (uint)HD);
        float vals[4];
        float part = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            const float v = float(buf[4u * lane + j]);
            vals[j] = v;
            const float sq = v * v;
            part = sq + part;
        }
        const float total = simd_sum(part);
        const float inv = metal::precise::rsqrt(total + 1e-6f);
        if (is_q) {
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = 4u * lane + j;
                const T value = q_scale * (T)(vals[j] * inv);
                buf[e] = value;
            }
        } else {
            for (uint j = 0u; j < 4u; ++j) {
                const uint e = 4u * lane + j;
                const T value = (T)(vals[j] * inv);
                buf[e] = value;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The recurrence: a simdgroup owns state rows sg, sg + NSG, .., a lane four key columns of each.
    GdnDeltaRecurrence<T, StT, S, HD, NSG, (S <= 8)>::run(
        hv, sg, lane, DS, dstate, dstate_out, qn, kn, vn, outv, decay, beta);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The RMS norm of each row's outputs and the sigmoid output gate.
    for (uint row = sg; row < (uint)S; row += (uint)NSG) {
        T values[4];
        float total = 0.0f;
        for (uint i = 0; i < 4u; ++i) {
            const T value = outv[row * (uint)HD + 4u * lane + i];
            values[i] = value;
            const float f = float(value);
            total += f * f;
        }
        const float sum = simd_sum(total);
        const float inv = metal::precise::rsqrt(
            metal::precise::divide(sum, float(HD)) + NORM_EPS);
        for (uint i = 0; i < 4u; ++i) {
            const uint e = 4u * lane + i;
            const T unit = static_cast<T>(float(values[i]) * inv);
            const T normed = norm_w[e] * unit;
            const T z = zrow[(size_t)row * ZS + hv * (uint)HD + e];
            const float gate = gate_table[as_type<ushort>(z)];
            y[(size_t)row * (HV * HD) + hv * (uint)HD + e] = (T)(gate * float(normed));
        }
    }
