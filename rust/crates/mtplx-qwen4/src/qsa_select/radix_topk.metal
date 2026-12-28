
    // Direct 1-launch 4-pass MSB-first radix top-k over precomputed FP32 scores [M, NB].
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint nb = masked_shape[1];
    const uint k_eff = metal::min(uint(TOPK), nb);
    const device float* row_ptr = masked + size_t(row) * size_t(nb);

    uint keys[PER];
    for (uint j = 0u; j < PER; ++j) {
        const uint blk = j * TG_SIZE + tid;
        keys[j] = (blk < nb) ? qvs_f32_order_key(row_ptr[blk]) : 0u;
    }

    threadgroup atomic_uint hist[256];
    threadgroup ushort sg_buf[PER * NUM_SG];
    threadgroup uint tg_prefix;
    threadgroup uint tg_rem;
    threadgroup uint tg_eq_total;

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_rem = k_eff;
        tg_eq_total = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shift = 24u - pass * 8u;
        const uint prefix = tg_prefix;
        for (uint j = 0u; j < PER; ++j) {
            const uint blk = j * TG_SIZE + tid;
            if (blk < nb) {
                const uint k = keys[j];
                if (pass == 0u || (k >> (shift + 8u)) == prefix) {
                    atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint base_b = lane * 8u;
            uint local_c[8];
            uint s = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint c = atomic_load_explicit(&hist[base_b + i], memory_order_relaxed);
                local_c[i] = c;
                s += c;
            }
            const uint tot = simd_sum(s);
            const uint inc = simd_prefix_inclusive_sum(s);
            const uint above_lane = tot - inc;
            const uint rem = tg_rem;
            if (above_lane < rem && rem <= above_lane + s) {
                uint acc_b = above_lane;
                for (int i = 7; i >= 0; --i) {
                    const uint c = local_c[i];
                    if (acc_b + c >= rem) {
                        tg_prefix = (prefix << 8u) | (base_b + uint(i));
                        tg_rem = rem - acc_b;
                        break;
                    }
                    acc_b += c;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = tg_prefix;
    const uint eq_needed = tg_rem;
    constexpr uint N_SLOTS = PER * NUM_SG;

    for (uint j = 0u; j < PER; ++j) {
        const uint blk = j * TG_SIZE + tid;
        const bool is_eq = (blk < nb) && (keys[j] == threshold);
        const uint cnt = simd_sum(is_eq ? 1u : 0u);
        if (lane == 0u) {
            sg_buf[j * NUM_SG + sg] = ushort(cnt);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint running = 0u;
        for (uint base = 0u; base < N_SLOTS; base += 32u) {
            const uint idx = base + lane;
            const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            if (idx < N_SLOTS) {
                sg_buf[idx] = ushort(running + ex);
            }
            running += simd_sum(v);
        }
        if (lane == 0u) {
            tg_eq_total = running;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint eq_total = tg_eq_total;
    const uint eq_skip = (eq_total > eq_needed) ? (eq_total - eq_needed) : 0u;
    ulong keep_mask = 0ul;
    for (uint j = 0u; j < PER; ++j) {
        const uint blk = j * TG_SIZE + tid;
        const bool is_valid = (blk < nb);
        const bool is_gt = is_valid && (keys[j] > threshold);
        const bool is_eq = is_valid && (keys[j] == threshold);
        const uint l_eq = simd_prefix_exclusive_sum(is_eq ? 1u : 0u);
        const uint g_eq = uint(sg_buf[j * NUM_SG + sg]) + l_eq;
        if (is_gt || (is_eq && g_eq >= eq_skip)) {
            keep_mask |= (1ul << j);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < PER; ++j) {
        const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
        const uint cnt = simd_sum(kp ? 1u : 0u);
        if (lane == 0u) {
            sg_buf[j * NUM_SG + sg] = ushort(cnt);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint running = 0u;
        for (uint base = 0u; base < N_SLOTS; base += 32u) {
            const uint idx = base + lane;
            const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            if (idx < N_SLOTS) {
                sg_buf[idx] = ushort(running + ex);
            }
            running += simd_sum(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* out_row = out_idx + size_t(row) * size_t(k_eff);
    for (uint j = 0u; j < PER; ++j) {
        const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
        const uint l_pos = simd_prefix_exclusive_sum(kp ? 1u : 0u);
        if (kp) {
            const uint dst = uint(sg_buf[j * NUM_SG + sg]) + l_pos;
            if (dst < k_eff) {
                out_row[dst] = j * TG_SIZE + tid;
            }
        }
    }
