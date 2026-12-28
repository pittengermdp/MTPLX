
    // part: [S, NB] uint32 (argpartition), pos: [1] int32.
    // mask: [1, 1, S, NB * RATIO] bool.
    threadgroup atomic_uint chosen[MASK_WORDS];
    const uint s = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint nb = part_shape[1];
    const uint k = nb < TOPK ? nb : TOPK;
    const uint words = (nb + 31) / 32;
    for (uint w = tid; w < words; w += lanes) {
        atomic_store_explicit(&chosen[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const device uint32_t* top = part + size_t(s) * nb + (nb - k);
    for (uint j = tid; j < k; j += lanes) {
        uint block = top[j];
        if (int(block) < visible) {
            atomic_fetch_or_explicit(
                &chosen[block / 32], 1u << (block % 32), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tail_start = visible * RATIO;
    const size_t width = size_t(nb) * size_t(RATIO);
    device bool* row = mask + size_t(s) * width;
    for (size_t t = tid; t < width; t += lanes) {
        uint block = uint(t / size_t(RATIO));
        uint word = atomic_load_explicit(&chosen[block / 32], memory_order_relaxed);
        bool selected = ((word >> (block % 32)) & 1u) != 0u;
        bool tail = int64_t(t) >= int64_t(tail_start);
        bool causal = int64_t(t) <= int64_t(qpos);
        row[t] = (selected || tail) && causal;
    }
