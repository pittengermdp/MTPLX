    // One simdgroup per (row, head): the depthwise conv of the head's channels, silu, and for a q or k head the l2
    // norm. A lane owns four consecutive channels, as MLX's row reduce of 128 values splits them.
    const uint head = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_position_in_threadgroup.x;
    const uint first = head * uint(HD) + lane * 4u;
    const size_t row_stride = size_t(qkv_strides[0]);
    const uint key_heads = uint(QK) / uint(HD);

    float vals[4];
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = first + j;
        float acc = 0.0f;
        for (int t = 0; t < 4; ++t) {
            const int src = int(row) + t - 3;
            const float x = (src < 0) ? float(conv_state[size_t(src + 3) * size_t(C) + c])
                                      : float(qkv[size_t(src) * row_stride + c]);
            acc += x * float(taps[size_t(c) * 4u + uint(t)]);
        }
        vals[j] = float(silu_table[as_type<ushort>(T(acc))]);
    }

    if (head >= 2u * key_heads) {
        device T* dst = v_out + size_t(row) * size_t(C - 2 * QK) + (first - uint(2 * QK));
        for (uint j = 0u; j < 4u; ++j) dst[j] = T(vals[j]);
        return;
    }
    float part = 0.0f;
    for (uint j = 0u; j < 4u; ++j) {
        const float sq = vals[j] * vals[j];
        part = sq + part;
    }
    const float inv = metal::precise::rsqrt(simd_sum(part) + 1e-6f);
    if (head < key_heads) {
        const T scale = T(metal::precise::rsqrt(float(HD)));
        device T* dst = q_out + size_t(row) * size_t(QK) + first;
        for (uint j = 0u; j < 4u; ++j) dst[j] = scale * T(vals[j] * inv);
    } else {
        device T* dst = k_out + size_t(row) * size_t(QK) + (first - uint(QK));
        for (uint j = 0u; j < 4u; ++j) dst[j] = T(vals[j] * inv);
    }
