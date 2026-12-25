inline bool mtplx_rgqa_comb_is_nan_f32(float x) {
    const uint32_t bits = as_type<uint32_t>(x);
    return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

inline float mtplx_rgqa_comb_quiet_nan_f32() {
    return as_type<float>(0x7FC00000u);
}
