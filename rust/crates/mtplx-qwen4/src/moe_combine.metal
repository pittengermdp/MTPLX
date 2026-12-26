    // One value of one token's row: its K experts' outputs, read where the sorted product left them, each weighted
    // and rounded, summed as MLX's col_reduce_small does (up to eight partial sums, joined in order), and the shared
    // expert's value added.
    const uint idx = thread_position_in_grid.x;
    const uint row = idx / uint(HIDDEN);
    const uint c = idx - row * uint(HIDDEN);

    T totals[TY];
    for (int y = 0; y < TY; ++y) totals[y] = T(0);
    for (int r = 0; r < TOP_K; ++r) {
        const size_t src = size_t(inv_order[size_t(row) * TOP_K + r]);
        const T prod = y_sorted[src * size_t(HIDDEN) + c] * scores[size_t(row) * TOP_K + r];
        totals[r % TY] = prod + totals[r % TY];
    }
    T total = totals[0];
    for (int y = 1; y < TY; ++y) total = totals[y] + total;
    out[idx] = total + shared[idx];
