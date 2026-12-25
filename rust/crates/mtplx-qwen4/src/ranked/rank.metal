    // One threadgroup per row. A thread owns a run of the row's entries and keeps the best one it has not given
    // away; the threadgroup takes the best of those, RANKS times. Ties go to the lower entry.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint row = threadgroup_position_in_grid.y;
    const size_t start = (size_t)row * WIDTH;
    const float temperature = law[0];
    const float top_p = law[1];
    const uint share = ((uint)WIDTH + THREADS - 1u) / THREADS;
    const uint from = metal::min(tid * share, (uint)WIDTH);
    const uint to = metal::min(from + share, (uint)WIDTH);

    threadgroup float tops[GROUPS];
    threadgroup uint places[GROUPS];
    threadgroup float ranked[RANKS];
    threadgroup uint named[RANKS];

    float best = -INFINITY;
    uint place = UINT_MAX;
    for (uint i = from; i < to; ++i) {
        const float value = (float)logits[start + i] / temperature;
        if (value > best || (value == best && i < place)) {
            best = value;
            place = i;
        }
    }
    float first = 0.0f;
    for (int rank = 0; rank < RANKS; ++rank) {
        const float top = simd_max(best);
        const uint at = simd_min(best == top ? place : UINT_MAX);
        if (lane == 0u) {
            tops[sg] = top;
            places[sg] = at;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float won = tops[0];
        uint winner = places[0];
        for (uint g = 1u; g < GROUPS; ++g) {
            if (tops[g] > won || (tops[g] == won && places[g] < winner)) {
                won = tops[g];
                winner = places[g];
            }
        }
        if (tid == 0u) {
            ranked[rank] = won;
            named[rank] = winner;
        }
        if (rank == 0) {
            first = won;
        }
        if (place == winner) {
            best = -INFINITY;
            place = UINT_MAX;
            for (uint i = from; i < to; ++i) {
                const float value = (float)logits[start + i] / temperature;
                const bool after = value < won || (value == won && i > winner);
                if (after && (value > best || (value == best && i < place))) {
                    best = value;
                    place = i;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The log of the whole row's mass, against its largest value.
    float part = 0.0f;
    for (uint i = from; i < to; ++i) {
        part += metal::exp((float)logits[start + i] / temperature - first);
    }
    const float mass = simd_sum(part);
    if (lane == 0u) {
        tops[sg] = mass;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) {
        return;
    }
    float whole = 0.0f;
    for (uint g = 0u; g < GROUPS; ++g) {
        whole += tops[g];
    }
    totals[row] = metal::log(whole) + first;

    // The nucleus, measured on the whole row's mass, then the draw: `ranked.rs` says why the host repeats it.
    const bool cut = top_p > 0.0f && top_p < 1.0f;
    float before = 0.0f;
    int kept = 0;
    for (int rank = 0; rank < RANKS; ++rank) {
        ids[(size_t)row * RANKS + rank] = NAMED ? tokens[named[rank]] : named[rank];
        scaled[(size_t)row * RANKS + rank] = ranked[rank];
        if (!cut || before < top_p) {
            before += metal::exp(ranked[rank] - first) / whole;
            kept = rank + 1;
        }
    }
    const float aim = uniforms[row] * before;
    float reached = 0.0f;
    int drawn = kept - 1;
    for (int rank = 0; rank < kept; ++rank) {
        reached += metal::exp(ranked[rank] - first) / whole;
        if (aim < reached) {
            drawn = rank;
            break;
        }
    }
    picks[row] = NAMED ? tokens[named[drawn]] : named[drawn];
