
    // part: [S, NB] uint32 (argpartition or compact top-k), pos: [1] int32,
    // meta: [1] uint32 (total_blocks).
    // mask: [1, 1, S, total_blocks * RATIO] bool; grid-stride loop over 1024-token chunks
    // so arbitrarily long contexts (including 1M+ tokens) never exceed 65,535 threadgroups.
    threadgroup atomic_uint chosen[CHUNK_WORDS];
    const uint s = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint cols = part_shape[1];
    const uint total_blocks = meta[0];
    const uint k = cols < TOPK ? cols : TOPK;
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const int64_t tail_start = int64_t(visible) * int64_t(RATIO);
    const size_t width = size_t(total_blocks) * size_t(RATIO);
    const uint n_chunks = uint((width + size_t(CHUNK) - 1u) / size_t(CHUNK));
    const uint stride_tgs = threadgroups_per_grid.x;
    const device uint32_t* top = part + size_t(s) * cols + (cols - k);
    device bool* row = mask + size_t(s) * width;

    for (uint chunk_idx = threadgroup_position_in_grid.x; chunk_idx < n_chunks; chunk_idx += stride_tgs) {
        const size_t first_token = size_t(chunk_idx) * size_t(CHUNK);
        const uint first_block = uint(first_token / size_t(RATIO));
        for (uint w = tid; w < CHUNK_WORDS; w += lanes) {
            atomic_store_explicit(&chosen[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < k; j += lanes) {
            uint block = top[j];
            if (block >= first_block && block < first_block + CHUNK_BLOCKS && int(block) < visible) {
                uint local = block - first_block;
                atomic_fetch_or_explicit(&chosen[local / 32], 1u << (local % 32), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t last_token = (first_token + size_t(CHUNK) < width) ? (first_token + size_t(CHUNK)) : width;
        for (size_t t = first_token + tid; t < last_token; t += lanes) {
            uint local = uint(t / size_t(RATIO)) - first_block;
            uint word = atomic_load_explicit(&chosen[local / 32], memory_order_relaxed);
            bool selected = ((word >> (local % 32)) & 1u) != 0u;
            bool tail = int64_t(t) >= tail_start;
            bool causal = int64_t(t) <= int64_t(qpos);
            row[t] = (selected || tail) && causal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
