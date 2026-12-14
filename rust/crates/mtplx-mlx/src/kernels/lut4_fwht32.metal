
    // 4 consecutive lanes cooperatively transform one 32-element Sylvester FWHT block:
    // each lane holds 2 x vec4 (elements sub*4..+3 and 16 + sub*4..+3), executing
    // strides 1, 2, and 16 in registers and strides 4 (lane^1) and 8 (lane^2) via shuffle.
    // Threadgroup size 256 (8 simdgroups, <= 704 Apple7 ceiling), works on M1-M5.
    const uint64_t tid_g = uint64_t(thread_position_in_grid.x);
    const uint64_t blk_g = tid_g >> 2u;
    const uint64_t blks_per_row = uint64_t(x_shape[1]) >> 5u;
    const uint64_t total_blks = uint64_t(x_shape[0]) * blks_per_row;
    if (blk_g >= total_blks) {
        return;
    }
    const uint sub = uint(tid_g) & 3u;
    const uint64_t base = blk_g * 32u + uint64_t(sub) * 4u;
    float4 v0 = float4(*reinterpret_cast<const device vec<T, 4>*>(x + base));
    float4 v1 = float4(*reinterpret_cast<const device vec<T, 4>*>(x + base + 16u));
    if constexpr (HAS_SIGNS) {
        const uint blk_in_row = uint(blk_g % blks_per_row);
        const uint s_off = blk_in_row * 32u + sub * 4u;
        v0 *= float4(*reinterpret_cast<const device vec<ST, 4>*>(signs + s_off));
        v1 *= float4(*reinterpret_cast<const device vec<ST, 4>*>(signs + s_off + 16u));
    }
    const float4 a0(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    const float4 a1(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    const float4 b0(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    const float4 b1(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    const float4 p4_0 = simd_shuffle_xor(b0, ushort(1));
    const float4 p4_1 = simd_shuffle_xor(b1, ushort(1));
    const bool s4 = (sub & 1u) != 0u;
    const float4 c0 = s4 ? (p4_0 - b0) : (b0 + p4_0);
    const float4 c1 = s4 ? (p4_1 - b1) : (b1 + p4_1);
    const float4 p8_0 = simd_shuffle_xor(c0, ushort(2));
    const float4 p8_1 = simd_shuffle_xor(c1, ushort(2));
    const bool s8 = (sub & 2u) != 0u;
    const float4 d0 = s8 ? (p8_0 - c0) : (c0 + p8_0);
    const float4 d1 = s8 ? (p8_1 - c1) : (c1 + p8_1);
    constexpr float INV_SQRT32 = 0.17677669529663689f;
    *reinterpret_cast<device vec<T, 4>*>(y + base) = vec<T, 4>((d0 + d1) * INV_SQRT32);
    *reinterpret_cast<device vec<T, 4>*>(y + base + 16u) = vec<T, 4>((d0 - d1) * INV_SQRT32);
