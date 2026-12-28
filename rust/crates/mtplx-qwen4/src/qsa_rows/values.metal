    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint head = slot / ROWS;
    const uint row = slot % ROWS;
    const uint kvh = head / REP;
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)values_shape[2];
    GEMVTKernel<T, 1, VALUE_BN, 8, 4, 4, VALUE_TN, false>::run(
        values + (size_t)kvh * capacity * DIM,
        probs + (size_t)slot * SELECTED,
        token_idx + (size_t)row * SELECTED,
        no_bias,
        out + (size_t)slot * DIM,
        SELECTED, DIM, DIM, 1.0f, 0.0f, 0, no_memory,
        uint3(tile, 0, 0), uint3(lane, sg, 0), sg, lane);
