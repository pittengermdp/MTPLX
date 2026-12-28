    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint pair = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint kvh = pair / ROWS;
    const uint row = pair % ROWS;
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)keys_shape[2];
    const size_t token = (size_t)token_idx[(size_t)row * SELECTED + first];
    const device T* mat = keys + ((size_t)kvh * capacity + token) * DIM;
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const size_t slot = (size_t)(kvh * REP + group * SCORE_HEADS + j) * ROWS + row;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat, q + slot * DIM, no_bias, scores + slot * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }
