    // One threadgroup per four outputs of the joined [down; inject] weight, over every row in turn: a row's
    // sums are the library's one-row product, and the weight is read from memory once for all of them.
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const int rows = (int)normed_shape[0];
    const device T* no_bias = nullptr;
    threadgroup float partial[BN * 8];
    const int first = (int)block * 4;
    for (int r = 0; r < rows; ++r) {
        device T* sums = raw + (size_t)r * OUTPUTS;
        GEMVKernel<T, 1, BN, 1, 32, 4, 4, false>::run(
            heads, normed + (size_t)r * HCD, no_bias, sums, HCD, OUTPUTS, HCD, ONE, ZERO, STRIDE,
            partial, uint3(block, 0, 0), thread_position_in_threadgroup, sg, lane);
        if (sg == 0 && lane == 0) {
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
        // The next row reuses `partial`.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
