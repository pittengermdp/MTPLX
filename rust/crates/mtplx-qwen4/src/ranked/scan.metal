    const uint chunk = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const uint vocab = meta[0];
    const uint num_chunks = meta[1];
    const float inv_t = params[0];
    const size_t row_base = (size_t)row * (size_t)vocab;
    const uint base_idx = chunk * CHUNK_SIZE + tid;

    float vals[S1_ELEMS];
    uint keys[S1_ELEMS];
    uint local_max_key = 0u;
    uint local_nan = 0u;

    #pragma unroll
    for (uint e = 0u; e < S1_ELEMS; ++e) {
        const uint idx = base_idx + e * S1_TG;
        const bool valid = (idx < vocab);
        const float v = valid ? (float(logits[row_base + idx]) * inv_t) : -INFINITY;
        vals[e] = v;
        const uint k = valid ? mtplx_float_key(v) : 0u;
        keys[e] = k;
        local_max_key = max(local_max_key, k);
        if (valid && mtplx_is_nan(v)) {
            local_nan = 1u;
        }
    }

    const uint sg_max = simd_max(local_max_key);
    const uint sg_nan = simd_or(local_nan);

    threadgroup uint tg_max[S1_SGS];
    threadgroup uint tg_nan[S1_SGS];
    if (lane == 0u) {
        tg_max[sg] = sg_max;
        tg_nan[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cmax_key = tg_max[0];
    uint any_nan = tg_nan[0];
    #pragma unroll
    for (uint s = 1u; s < S1_SGS; ++s) {
        cmax_key = max(cmax_key, tg_max[s]);
        any_nan |= tg_nan[s];
    }

    const size_t out_idx = (size_t)row * (size_t)num_chunks + (size_t)chunk;
    if (any_nan != 0u) {
        if (tid == 0u) {
            chunk_key[out_idx] = cmax_key;
            chunk_sum[out_idx] = NAN;
        }
        return;
    }
    if (cmax_key <= 0x007FFFFFu) {
        if (tid == 0u) {
            chunk_key[out_idx] = cmax_key;
            chunk_sum[out_idx] = 0.0f;
        }
        return;
    }
    if (cmax_key == 0xFF800000u) {
        if (tid == 0u) {
            chunk_key[out_idx] = cmax_key;
            chunk_sum[out_idx] = INFINITY;
        }
        return;
    }

    const float cmax = mtplx_key_to_float(cmax_key);
    float local_sum = 0.0f;
    #pragma unroll
    for (uint e = 0u; e < S1_ELEMS; ++e) {
        if (keys[e] > 0x007FFFFFu) {
            local_sum += precise::exp(vals[e] - cmax);
        }
    }

    const float sg_sum = simd_sum(local_sum);
    threadgroup float tg_sum[S1_SGS];
    if (lane == 0u) {
        tg_sum[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = tg_sum[0];
        #pragma unroll
        for (uint s = 1u; s < S1_SGS; ++s) {
            tot += tg_sum[s];
        }
        chunk_key[out_idx] = cmax_key;
        chunk_sum[out_idx] = tot;
    }
