namespace mtplx_row_stable_qmv {

constant float kInvPlace[4] = {1.0f, 0.0625f, 0.00390625f, 0.000244140625f};

template <typename P>
inline auto meet_half(P v, thread float* out) {
    out[0] = static_cast<float>(v[0]);
    out[1] = static_cast<float>(v[1]) * kInvPlace[1];
    out[2] = static_cast<float>(v[2]) * kInvPlace[2];
    out[3] = static_cast<float>(v[3]) * kInvPlace[3];
    return v[0] + v[1] + v[2] + v[3];
}

template <int SPAN, int BITS, typename P>
inline float take(P v, thread float* out) {
    float total = 0.0f;
    if (BITS == 4) {
        for (int h = 0; h < SPAN; h += 4) total = total + meet_half(v + h, out + h);
    } else {
        for (int j = 0; j < SPAN; ++j) {
            out[j] = static_cast<float>(v[j]);
            total = total + v[j];
        }
    }
    return total;
}

template <int SPAN, int BITS, typename P>
inline void scaled(P v, thread float* out) {
    (void)take<SPAN, BITS>(v, out);
}

template <int SPAN, int BITS, typename P>
inline float total(P v) {
    float unused[SPAN];
    return take<SPAN, BITS>(v, unused);
}

template <int J>
inline float in_place(uint quad) {
    return static_cast<float>(int(quad & (0xFu << (4 * J))));
}

template <int SPAN, int BITS>
inline void unpack(const device uint32_t* words, thread float* out) {
    if (BITS == 4) {
        for (int h = 0; h < SPAN / 4; ++h) {
            const uint quad = (words[h >> 1] >> (16 * (h & 1))) & 0xFFFFu;
            out[4 * h] = in_place<0>(quad);
            out[4 * h + 1] = in_place<1>(quad);
            out[4 * h + 2] = in_place<2>(quad);
            out[4 * h + 3] = in_place<3>(quad);
        }
    } else {
        for (int j = 0; j < SPAN; ++j) {
            out[j] = static_cast<float>(uchar(words[j >> 2] >> (8 * (j & 3))));
        }
    }
}

template <int SPAN, int BITS>
inline float term(
    const thread float* in,
    const thread float* code,
    float scale,
    float bias,
    float tot
) {
    float dot = 0.0f;
    if (BITS == 4) {
        for (int h = 0; h < SPAN; h += 4) {
            dot = dot + (
                in[h] * code[h]
                + in[h + 1] * code[h + 1]
                + in[h + 2] * code[h + 2]
                + in[h + 3] * code[h + 3]
            );
        }
    } else {
        for (int j = 0; j < SPAN; ++j) {
            dot = dot + in[j] * code[j];
        }
    }
    return scale * dot + tot * bias;
}

}  // namespace mtplx_row_stable_qmv
