
    const uint j = thread_position_in_grid.x;
    const uint slot = thread_position_in_grid.y;
    const size_t base = (size_t)slot * BLOCK;
    const uint local_index = local[base + (BLOCK - 1u - j)];
    keys[(size_t)slot * TOP + j] = mtplx_sort_key(scores[base + local_index]);
