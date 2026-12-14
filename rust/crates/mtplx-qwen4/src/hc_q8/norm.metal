
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / uint(HC);
    const uint stream = slot % uint(HC);
    const size_t base = (size_t)row * HCD + (size_t)stream * D;

    threadgroup float partial[4];

    float sum_sq = 0.0f;
#if HC_NORM_PENDING
    const T inj = inject_in[(size_t)row * HC + stream];
    const size_t b_base = (size_t)row * D;
#endif

#if HC_NORM_REG_CACHE
    constexpr uint CHUNKS = (D + 1023u) / 1024u;
    uint4 vals[CHUNKS];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CHUNKS; ++c) {
        const uint e = (tid + c * 128u) * 8u;
        if (e < (uint)D) {
            uint4 vu = *reinterpret_cast<const device uint4*>(x + base + e);
            vec<T, 4> v0 = as_type<vec<T, 4>>(vu.xy);
            vec<T, 4> v1 = as_type<vec<T, 4>>(vu.zw);
#if HC_NORM_PENDING
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + e);
            v0 = hc_pending_add4(v0, as_type<vec<T, 4>>(bu.xy), inj);
            v1 = hc_pending_add4(v1, as_type<vec<T, 4>>(bu.zw), inj);
            vu = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
            *reinterpret_cast<device uint4*>(written + base + e) = vu;
#endif
            vals[c] = vu;
            sum_sq += dot(float4(v0), float4(v0)) + dot(float4(v1), float4(v1));
        }
    }
#else
    for (uint e = tid * 8u; e < (uint)D; e += 1024u) {
        uint4 vu = *reinterpret_cast<const device uint4*>(x + base + e);
        vec<T, 4> v0 = as_type<vec<T, 4>>(vu.xy);
        vec<T, 4> v1 = as_type<vec<T, 4>>(vu.zw);
#if HC_NORM_PENDING
        const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + e);
        v0 = hc_pending_add4(v0, as_type<vec<T, 4>>(bu.xy), inj);
        v1 = hc_pending_add4(v1, as_type<vec<T, 4>>(bu.zw), inj);
        vu = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
        *reinterpret_cast<device uint4*>(written + base + e) = vu;
#endif
        sum_sq += dot(float4(v0), float4(v0)) + dot(float4(v1), float4(v1));
    }
#endif

    const float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) {
        partial[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum(lane < 4u ? partial[lane] : 0.0f);
    const float inv = metal::precise::rsqrt(
        metal::precise::divide(tot, float(D)) + NORM_EPS);

    const size_t g_base = (size_t)stream * D;
#if HC_NORM_REG_CACHE
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CHUNKS; ++c) {
        const uint e = (tid + c * 128u) * 8u;
        if (e < (uint)D) {
            const uint4 gu = *reinterpret_cast<const device uint4*>(gamma + g_base + e);
            const vec<T, 4> o0 = vec<T, 4>(float4(as_type<vec<T, 4>>(vals[c].xy)) * inv) * as_type<vec<T, 4>>(gu.xy);
            const vec<T, 4> o1 = vec<T, 4>(float4(as_type<vec<T, 4>>(vals[c].zw)) * inv) * as_type<vec<T, 4>>(gu.zw);
            *reinterpret_cast<device uint4*>(normed + base + e) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
        }
    }
#else
    for (uint e = tid * 8u; e < (uint)D; e += 1024u) {
#if HC_NORM_PENDING
        const uint4 vu = *reinterpret_cast<const device uint4*>(written + base + e);
#else
        const uint4 vu = *reinterpret_cast<const device uint4*>(x + base + e);
#endif
        const uint4 gu = *reinterpret_cast<const device uint4*>(gamma + g_base + e);
        const vec<T, 4> o0 = vec<T, 4>(float4(as_type<vec<T, 4>>(vu.xy)) * inv) * as_type<vec<T, 4>>(gu.xy);
        const vec<T, 4> o1 = vec<T, 4>(float4(as_type<vec<T, 4>>(vu.zw)) * inv) * as_type<vec<T, 4>>(gu.zw);
        *reinterpret_cast<device uint4*>(normed + base + e) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    }
#endif
