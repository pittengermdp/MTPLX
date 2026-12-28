    // One threadgroup per four outputs of the joined [down; inject] weight, over every row together: each
    // weight element is read from memory once and multiplied against each row, and a row's sums are the
    // library's one-row product.
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const int rows = (int)normed_shape[0];
    threadgroup float partial[ROWS * BN * 8];
    const int first = (int)block * 4;
    GEMVRowsKernel<T, 1, BN, 1, 32, 4, 4, ROWS>::run_rows(
        heads, normed, raw, HCD, OUTPUTS, HCD, HCD, OUTPUTS, partial,
        uint3(block, 0, 0), thread_position_in_threadgroup, sg, lane);
    if (sg == 0 && lane == 0) {
        for (int r = 0; r < rows; ++r) {
            device T* sums = raw + (size_t)r * OUTPUTS;
            for (int i = first; i < first + 4; ++i) {
                const T scaled = sums[i] / T(HC);
                if (i < LOWRANK) {
                    mix[(size_t)r * LOWRANK + i] = scaled * sigmoid[as_type<ushort>(scaled)];
                } else {
#if INJECT
                    inject[(size_t)r * HC + i - LOWRANK] = T(2) * sigmoid[65536 + as_type<ushort>(scaled)];
#endif
                }
            }
        }
    }
