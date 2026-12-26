    const uint row = threadgroup_position_in_grid.x;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const uint vocab = meta[0];
    const uint num_chunks = meta[1];
    const uint top_k = meta[2];
    const float inv_t = params[0];

    const size_t c_base = (size_t)row * (size_t)num_chunks;
    const size_t row_base = (size_t)row * (size_t)vocab;
    const size_t out_base = (size_t)row * (size_t)top_k;

    threadgroup uint tg_u32[8];
    threadgroup uint tg_nan_arr[8];
    threadgroup float tg_f32[8];
    threadgroup uint tg_keys[2][8];
    threadgroup uint tg_idxs[2][8];
    threadgroup uint chosen_chunks[64];

    // Phase A1: load chunk keys into registers & reduce global_max_key + any_nan.
    uint reg_ckey[CHUNK_CAP];
    uint local_max_key = 0u;
    uint local_nan = 0u;
    uint my_key = 0u;
    uint my_c = 0xFFFFFFFFu;
    uint my_slot = 0u;

    #pragma unroll
    for (uint j = 0u; j < CHUNK_CAP; ++j) {
        const uint c = j * 256u + tid;
        uint kc = 0u;
        if (c < num_chunks) {
            kc = chunk_key[c_base + c];
            const float sc = chunk_sum[c_base + c];
            if (mtplx_is_nan(sc) || kc == 1u) {
                local_nan = 1u;
            }
            // c increases strictly with j, so strict '>' breaks ties by lowest c.
            if (kc > my_key) {
                my_key = kc;
                my_c = c;
                my_slot = j;
            }
            local_max_key = max(local_max_key, kc);
        }
        reg_ckey[j] = kc;
    }

    const uint sg_max = simd_max(local_max_key);
    const uint sg_nan = simd_or(local_nan);
    if (lane == 0u) {
        tg_u32[sg] = sg_max;
        tg_nan_arr[sg] = sg_nan;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint global_max_key = tg_u32[0];
    uint any_nan = tg_nan_arr[0];
    #pragma unroll
    for (uint s = 1u; s < 8u; ++s) {
        global_max_key = max(global_max_key, tg_u32[s]);
        any_nan |= tg_nan_arr[s];
    }

    // Phase A2: exact global logsumexp = global_max + log_total_sum.
    // Keeping global_max and log_total_sum separate avoids catastrophic
    // cancellation in (val - global_max) - log_total_sum at extreme ranges.
    const float global_max = mtplx_key_to_float(global_max_key);
    float log_total_sum = 0.0f;
    if (any_nan == 0u && global_max_key > 0x007FFFFFu && global_max_key < 0xFF800000u) {
        float local_sum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < CHUNK_CAP; ++j) {
            const uint c = j * 256u + tid;
            const uint kc = reg_ckey[j];
            if (kc > 0x007FFFFFu) {
                const float sc = chunk_sum[c_base + c];
                if (sc > 0.0f) {
                    local_sum += sc * precise::exp(mtplx_key_to_float(kc) - global_max);
                }
            }
        }
        const float sg_sum = simd_sum(local_sum);
        if (lane == 0u) {
            tg_f32[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_sum = ((tg_f32[0] + tg_f32[1]) + (tg_f32[2] + tg_f32[3]))
                              + ((tg_f32[4] + tg_f32[5]) + (tg_f32[6] + tg_f32[7]));
        log_total_sum = precise::log(total_sum);
    }

    // Phase B: select the M = min(top_k, num_chunks) highest-max chunks.
    // Double-buffered tg_keys[r & 1] / tg_idxs[r & 1] with a barrier every round
    // guarantees all 8 simdgroups finish reading slot (r - 1) & 1 before slot r & 1
    // is reused two rounds later.
    const uint num_chosen = min(top_k, num_chunks);
    if (num_chunks <= top_k) {
        if (tid < num_chunks) {
            chosen_chunks[tid] = tid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint r = 0u; r < num_chosen; ++r) {
            const uint buf = r & 1u;
            const uint sg_k = simd_max(my_key);
            const uint sg_c = simd_min(my_key == sg_k ? my_c : 0xFFFFFFFFu);
            if (lane == 0u) {
                tg_keys[buf][sg] = sg_k;
                tg_idxs[buf][sg] = sg_c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint win_key = tg_keys[buf][0];
            uint win_c = tg_idxs[buf][0];
            #pragma unroll
            for (uint s = 1u; s < 8u; ++s) {
                const uint ks = tg_keys[buf][s];
                const uint cs = tg_idxs[buf][s];
                if (ks > win_key || (ks == win_key && cs < win_c)) {
                    win_key = ks;
                    win_c = cs;
                }
            }
            if (tid == 0u) {
                chosen_chunks[r] = win_c;
            }
            if (r + 1u < num_chosen && my_key != 0u && my_c == win_c) {
                uint next_k = 0u;
                uint next_c = 0xFFFFFFFFu;
                uint next_s = 0u;
                #pragma unroll
                for (uint j = 0u; j < CHUNK_CAP; ++j) {
                    if (j == my_slot) {
                        reg_ckey[j] = 0u;
                    }
                    const uint kj = reg_ckey[j];
                    if (kj > next_k) {
                        next_k = kj;
                        next_c = j * 256u + tid;
                        next_s = j;
                    }
                }
                my_key = next_k;
                my_c = next_c;
                my_slot = next_s;
            }
        }
        // Ensure tid==0's writes to chosen_chunks and all reads of tg_keys/tg_idxs
        // complete before Phase C reads chosen_chunks and reuses tg_keys/tg_idxs.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase C: scan only the num_chosen winning chunks directly from logits.
    const uint total_cands = num_chosen * CHUNK_SIZE;
    uint reg_ekey[ELEM_CAP];
    my_key = 0u;
    uint my_tok = 0xFFFFFFFFu;
    my_slot = 0u;

    #pragma unroll
    for (uint j = 0u; j < ELEM_CAP; ++j) {
        const uint flat = j * 256u + tid;
        uint ke = 0u;
        if (flat < total_cands) {
            const uint tok = (chosen_chunks[flat >> CHUNK_SHIFT] << CHUNK_SHIFT) | (flat & CHUNK_MASK);
            if (tok < vocab) {
                const float v = float(logits[row_base + tok]) * inv_t;
                ke = mtplx_float_key(v);
                if (ke > my_key || (ke == my_key && tok < my_tok)) {
                    my_key = ke;
                    my_tok = tok;
                    my_slot = j;
                }
            }
        }
        reg_ekey[j] = ke;
    }

    // Phase D: the best entries in order, ties to the lower entry.
    threadgroup float ranked[64];
    threadgroup uint named[64];
    for (uint r = 0u; r < top_k; ++r) {
        const uint buf = r & 1u;
        const uint sg_k = simd_max(my_key);
        const uint sg_t = simd_min(my_key == sg_k ? my_tok : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_keys[buf][sg] = sg_k;
            tg_idxs[buf][sg] = sg_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint win_key = tg_keys[buf][0];
        uint win_tok = tg_idxs[buf][0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            const uint ks = tg_keys[buf][s];
            const uint ts = tg_idxs[buf][s];
            if (ks > win_key || (ks == win_key && ts < win_tok)) {
                win_key = ks;
                win_tok = ts;
            }
        }

        if (tid == 0u) {
            const float win_val = mtplx_key_to_float(win_key);
            ranked[r] = win_val;
            named[r] = win_tok;
        }

        if (r + 1u < top_k && my_key != 0u && my_tok == win_tok) {
            uint next_k = 0u;
            uint next_t = 0xFFFFFFFFu;
            uint next_s = 0u;
            #pragma unroll
            for (uint j = 0u; j < ELEM_CAP; ++j) {
                if (j == my_slot) {
                    reg_ekey[j] = 0u;
                }
                const uint kj = reg_ekey[j];
                if (kj != 0u) {
                    const uint flat = j * 256u + tid;
                    const uint tok = (chosen_chunks[flat >> CHUNK_SHIFT] << CHUNK_SHIFT) | (flat & CHUNK_MASK);
                    if (kj > next_k || (kj == next_k && tok < next_t)) {
                        next_k = kj;
                        next_t = tok;
                        next_s = j;
                    }
                }
            }
            my_key = next_k;
            my_tok = next_t;
            my_slot = next_s;
        }
    }

    if (tid != 0u) {
        return;
    }
    totals[row] = (any_nan != 0u) ? NAN : (global_max + log_total_sum);

    // The nucleus, measured on the whole row's mass, then the draw: `ranked.rs` says why the host repeats it.
    const float top_p = params[1];
    const bool cut = top_p > 0.0f && top_p < 1.0f;
    float before = 0.0f;
    uint kept = 0u;
    for (uint r = 0u; r < top_k; ++r) {
        ids[out_base + r] = NAMED ? tokens[named[r]] : named[r];
        scaled[out_base + r] = ranked[r];
        if (!cut || before < top_p) {
            before += precise::exp((ranked[r] - global_max) - log_total_sum);
            kept = r + 1u;
        }
    }
    const float aim = uniforms[row] * before;
    float reached = 0.0f;
    uint drawn = kept - 1u;
    for (uint r = 0u; r < kept; ++r) {
        reached += precise::exp((ranked[r] - global_max) - log_total_sum);
        if (aim < reached) {
            drawn = r;
            break;
        }
    }
    picks[row] = NAMED ? tokens[named[drawn]] : named[drawn];
