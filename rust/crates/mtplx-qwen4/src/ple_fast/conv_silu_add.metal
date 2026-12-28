
        const uint c = thread_position_in_grid.x;
        const uint batch = thread_position_in_grid.y;
        if (c >= C) return;

        const uint g = c / H;
        const uint h_col = c - g * H;
        const size_t state_base = (size_t)batch * STATE_LEN * C;
        const size_t seq_base = (size_t)batch * S * C;
        const size_t val_base = (size_t)batch * S * H + h_col;
        const size_t sig_base = (size_t)batch * S * HC + g;

        float w[K];
        for (uint k = 0u; k < K; ++k) {
            w[k] = float(conv_weight[(size_t)c * K + k]);
        }

        // Compute dilated depthwise conv1d + silu + bit-exact inline (value * gate_sig) add.
        for (uint s = 0u; s < S; ++s) {
            const uint win_pos = STATE_LEN + s;
            float acc = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const uint tap = win_pos - (K - 1u - k) * DILATION;
                const T xval = (tap < STATE_LEN)
                    ? conv_state[state_base + (size_t)tap * C + c]
                    : normed_in[seq_base + (size_t)(tap - STATE_LEN) * C + c];
                acc += float(xval) * w[k];
            }
            const T conv_t = static_cast<T>(acc);
            const T silu_t = conv_t * mtplx_exact_sigmoid(conv_t);
            const T gv = value_in[val_base + (size_t)s * H] * gate_sig_in[sig_base + (size_t)s * HC];
            out[seq_base + (size_t)s * C + c] = gv + silu_t;
        }

        // Write updated trailing conv state [B, STATE_LEN, C].
        for (uint j = 0u; j < STATE_LEN; ++j) {
            const uint src = S + j;
            new_state[state_base + (size_t)j * C + c] = (src < STATE_LEN)
                ? conv_state[state_base + (size_t)src * C + c]
                : normed_in[seq_base + (size_t)(src - STATE_LEN) * C + c];
        }
    