// Bit-level IEEE-754 predicates that cannot be folded away under fast-math.
inline bool mtplx_is_nan(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Total-order key for float32 values:
//   0x00000000u : empty / out-of-bounds / consumed sentinel
//   0x00000001u : NaN (sorts below -inf, above empty sentinel)
//   0x007FFFFFu : -inf
//   0x00800000u..0xFF7FFFFFu : finite floats (-0.0f and +0.0f share 0x80000000u)
//   0xFF800000u : +inf
inline uint mtplx_float_key(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 1u;
    }
    if ((bits << 1) == 0u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

inline float mtplx_key_to_float(uint key) {
    if (key <= 1u) {
        return (key == 1u) ? NAN : -INFINITY;
    }
    uint bits = (key & 0x80000000u) != 0u ? (key & 0x7FFFFFFFu) : ~key;
    return as_type<float>(bits);
}
