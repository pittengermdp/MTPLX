    // One threadgroup per (row, stream): the pending write, MLX's single-row RMS norm and the norm weight.
    // MLX sums four consecutive values a lane, 32 lanes a simdgroup, then the simdgroups' sums; 256 threads
    // stand in for its lanes `ROUNDS` times over.
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / HC;
    const uint stream = slot % HC;
    const size_t base = (size_t)row * HCD + (size_t)stream * D;
    threadgroup float partial[32];
    threadgroup float scale[1];

    T values[ROUNDS][4];
    float sums[ROUNDS];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        float total = 0.0f;
        if (v < VL) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = v * 4u + i;
                T value = x[base + e];
#if PENDING
                const T product = block_out[(size_t)row * D + e] * inject_in[(size_t)row * HC + stream];
                value = value + product;
                written[base + e] = value;
#endif
                values[k][i] = value;
                const float f = float(value);
                total += f * f;
            }
        }
        sums[k] = total;
    }
    if (sg == 0) {
        partial[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < ROUNDS; ++k) {
        const float s = simd_sum(sums[k]);
        const uint vs = sg + 8u * k;
        if (lane == 0 && vs < VS) {
            partial[vs] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(partial[lane]);
        if (lane == 0) {
            scale[0] = metal::precise::rsqrt(metal::precise::divide(total, float(D)) + NORM_EPS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = scale[0];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        if (v < VL) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = v * 4u + i;
                const T unit = static_cast<T>(float(values[k][i]) * inv);
                normed[base + e] = unit * gamma[(size_t)stream * D + e];
            }
        }
    }
