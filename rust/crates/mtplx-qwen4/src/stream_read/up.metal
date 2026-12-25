    // One simdgroup per output column: its HC rows of the up weight, the gate, the product with the normed
    // value and the mean over the streams, for every row in turn.
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.y;
    const int rows = (int)normed_shape[0];
    const device T* no_bias = nullptr;
    threadgroup float unused[1];
    for (int r = 0; r < rows; ++r) {
        device T* sums = raw + ((size_t)c * rows + r) * HC;
        for (int b = 0; b < HC / 4; ++b) {
            GEMVKernel<T, 1, 1, 1, 32, 4, 4, false>::run(
                up + (size_t)c * LOWRANK, mix + (size_t)r * LOWRANK, no_bias, sums, LOWRANK, HC, COLUMN, ONE, ZERO,
                STRIDE, unused, uint3(b, 0, 0), thread_position_in_threadgroup, sg, lane);
        }
        if (lane == 0) {
            // MLX's small column reduce starts each stream from +0 and adds them in order.
            T total = T(0);
            for (int s = 0; s < HC; ++s) {
                const T gate = sigmoid[65536 + as_type<ushort>(sums[s])];
                const T product = gate * normed[(size_t)r * HCD + (size_t)s * D + c];
                const T stream = product + T(0);
                total = (s == 0) ? stream : T(stream + total);
            }
            mixed[(size_t)r * D + c] = total * T(INV_HC);
        }
    }
