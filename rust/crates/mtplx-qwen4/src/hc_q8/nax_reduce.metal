
    const uint idx = thread_position_in_grid.x;
    const uint total = uint(ROWS) * uint(N_TOTAL);
    if (idx >= total) return;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < SK; ++s) {
        acc += down_partials[(size_t)s * total + idx];
    }
    const uint m = idx / uint(N_TOTAL);
    const uint col = idx - m * uint(N_TOTAL);
    const float v = acc * INV_HC;
#if HC_HAS_INJECT
    if (col < uint(LOWRANK)) {
        small_out[(size_t)m * LOWRANK + col] = static_cast<T>(v / (1.0f + metal::exp(-v)));
    } else {
        inject_out[(size_t)m * HC + (col - uint(LOWRANK))] = static_cast<T>(2.0f / (1.0f + metal::exp(-v)));
    }
#else
    small_out[(size_t)m * LOWRANK + col] = static_cast<T>(v / (1.0f + metal::exp(-v)));
#endif
