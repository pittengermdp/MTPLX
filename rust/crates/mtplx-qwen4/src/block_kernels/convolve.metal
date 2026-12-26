    // Grid: (WIDTH, rows, 1)
    const uint w = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (w >= uint(WIDTH) || r >= uint(x_shape[1])) return;

    constexpr uint GROUPS = uint(WIDTH) / uint(GROUP);
    const uint g = w / uint(GROUP);
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint o = 0u; o < uint(KERNEL); ++o) {
        if (r >= o) {
            const float b_val = float(base[(uint(SIDE) * uint(KERNEL) + o) * uint(WIDTH) + w]);
            const float d_val = float(
                kernels[((r * 2u + uint(SIDE)) * uint(KERNEL) + o) * GROUPS + g]
            );
            const float xv = float(x[(r - o) * uint(WIDTH) + w]);
            acc += (b_val + d_val) * xv;
        }
    }
    const T conv_out = T(acc);
    if (ADDS) {
        out[r * uint(WIDTH) + w] = T(float(residual[r * uint(WIDTH) + w]) + float(conv_out));
    } else {
        out[r * uint(WIDTH) + w] = conv_out;
    }
