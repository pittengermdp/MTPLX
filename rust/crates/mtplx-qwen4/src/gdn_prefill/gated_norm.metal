    // One simdgroup per (row, head): the RMS norm of the head's outputs, times the sigmoid of its gate.
    const uint lane = thread_position_in_threadgroup.x;
    const uint head = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const size_t base = (size_t(row) * size_t(HV) + head) * size_t(HD) + lane * 4u;
    const size_t gate_base = size_t(row) * size_t(gate_strides[0]) + head * uint(HD) + lane * 4u;

    float fx[4];
    float ss = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const float v = float(x[base + k]);
        fx[k] = v;
        ss += v * v;
    }
    const float inv_rms = metal::precise::rsqrt(simd_sum(ss) / float(HD) + NORM_EPS);
    for (uint k = 0u; k < 4u; ++k) {
        const float g = gate_table[as_type<ushort>(gate[gate_base + k])];
        const float normed = float(T(fx[k] * inv_rms) * T(norm_w[lane * 4u + k]));
        out[base + k] = T(g * normed);
    }
