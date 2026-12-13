
        const uint BACKING_BLOCKS = uint(scores_shape[1]);

        const uint lane = uint(thread_index_in_simdgroup);
        const uint row = threadgroup_position_in_grid.x;
        const int qpos = pos_start[0] + int(row);
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS)
            : 0u;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);
        const size_t score_base = (size_t)row * BACKING_BLOCKS;
        const size_t out_base = (size_t)row * TOP_K;

        const uint seg_len = (valid_count + LANES - 1u) / LANES;
        const uint seg_start = metal::min(lane * seg_len, valid_count);
        const uint seg_end = metal::min(seg_start + seg_len, valid_count);

        // The keys that still share the threshold's resolved bits, once at
        // most CANDIDATES of the row do.
        threadgroup uint candidates[CANDIDATES];

        uint threshold = 0u;
        uint first_winning_tie = 0u;
        uint ties_before = 0u;
        uint slot = seg_start;
        const bool selective = k_eff > 0u && k_eff < valid_count;
        // Of this lane's keys: how many are above the threshold's resolved
        // bits, and how many share them.  Once all 32 bits are resolved these
        // are the lane's keys greater than, and equal to, the K-th largest.
        uint local_greater = 0u;
        uint local_ties = 0u;
        uint rank = 0u;               // rank 0 = the largest key that shares
        uint resolved = 0u;           // high bits fixed so far
        uint shared = 0u;             // keys of the whole row that share them
        if (selective) {
            rank = k_eff - 1u;
            for (uint pass = 0u; pass < DIGIT_PASSES; ++pass) {
                const uint bits_left = 32u - resolved;
                const uint bits = metal::min(DIGIT_BITS, bits_left);
                const uint shift = bits_left - bits;
                const uint digit_mask = (1u << bits) - 1u;
                uint4 counts[DIGIT_VECS];
                for (uint v = 0u; v < DIGIT_VECS; ++v) {
                    counts[v] = uint4(0u);
                }
                for (uint block = seg_start; block < seg_end; ++block) {
                    const float adjusted =
                        scores[score_base + block] - float(block) * 1.0e-12f;
                    const uint key = qsa_float_order_key(adjusted);
                    const bool match = resolved == 0u
                        || (key >> bits_left) == (threshold >> bits_left);
                    const uint4 digit = uint4(match
                        ? ((key >> shift) & digit_mask) : 0xffffu);
                    counts[0] += uint4(digit == uint4(0u, 1u, 2u, 3u));
                    counts[1] += uint4(digit == uint4(4u, 5u, 6u, 7u));
                    counts[2] += uint4(digit == uint4(8u, 9u, 10u, 11u));
                    counts[3] += uint4(digit == uint4(12u, 13u, 14u, 15u));
                }
                uint chosen = 0u;
                bool found = false;
                for (int v = int(DIGIT_VECS) - 1; v >= 0; --v) {
                    const uint4 total = simd_sum(counts[v]);
                    for (int e = 3; e >= 0; --e) {
                        const uint count = total[e];
                        if (!found) {
                            if (rank < count) {
                                chosen = uint(v) * 4u + uint(e);
                                shared = count;
                                found = true;
                            } else {
                                rank -= count;
                            }
                        }
                    }
                }
                uint above = 0u;
                uint same = 0u;
                for (uint v = 0u; v < DIGIT_VECS; ++v) {
                    for (uint e = 0u; e < 4u; ++e) {
                        const uint digit = v * 4u + e;
                        above += digit > chosen ? counts[v][e] : 0u;
                        same = digit == chosen ? counts[v][e] : same;
                    }
                }
                local_greater += above;
                local_ties = same;
                threshold |= chosen << shift;
                resolved += bits;
                if (shared <= CANDIDATES) {
                    break;
                }
            }
        }
        // Few enough keys share the resolved bits: gather them, and find the
        // K-th largest among them instead of reading the row once per digit
        // that is left.  The lanes hand their keys over in threadgroup
        // memory; `shared` is the same in every lane, so they all take this
        // path together.
        const bool gather = selective && resolved < 32u;
        uint gather_base = 0u;
        if (gather) {
            gather_base = simd_prefix_exclusive_sum(local_ties);
            const uint bits_left = 32u - resolved;
            uint held = 0u;
            for (uint block = seg_start; block < seg_end; ++block) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                const uint key = qsa_float_order_key(adjusted);
                // The lanes' counts add up to `shared`, so the bound on the
                // slot never bites; it keeps a write inside the array.
                if ((key >> bits_left) == (threshold >> bits_left)
                    && gather_base + held < CANDIDATES) {
                    candidates[gather_base + held] = key;
                    held += 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gather) {
            // The K-th largest key is the candidate that exactly `rank` of
            // the candidates exceed, equal keys counted with it.
            const uint mine = lane < shared ? candidates[lane] : 0u;
            uint above = 0u;
            uint same = 0u;
            for (uint other = 0u; other < shared; ++other) {
                const uint key = candidates[other];
                above += key > mine ? 1u : 0u;
                same += key == mine ? 1u : 0u;
            }
            const bool kth = lane < shared && above <= rank && rank < above + same;
            threshold = simd_or(kth ? mine : 0u);
            uint mine_greater = 0u;
            uint mine_ties = 0u;
            for (uint index = 0u; index < local_ties; ++index) {
                const uint key = candidates[gather_base + index];
                mine_greater += key > threshold ? 1u : 0u;
                mine_ties += key == threshold ? 1u : 0u;
            }
            local_greater += mine_greater;
            local_ties = mine_ties;
        }
        if (selective) {
            // threshold is the K-th largest 32-bit key.  Ties at it are
            // broken by block id (the larger id ranks higher): the winners
            // among them are the LAST `need` in ascending block order.
            const uint greater = simd_sum(local_greater);
            const uint ties = simd_sum(local_ties);
            const uint need = k_eff - greater;
            first_winning_tie = ties - need;
            ties_before = simd_prefix_exclusive_sum(local_ties);
            const uint my_ties_end = ties_before + local_ties;
            const uint my_first = metal::max(first_winning_tie, ties_before);
            const uint my_tie_winners = my_ties_end > my_first ? my_ties_end - my_first : 0u;
            slot = simd_prefix_exclusive_sum(local_greater + my_tie_winners);
        }
        if (k_eff > 0u) {
            uint tie_index = ties_before;
            for (uint block = seg_start; block < seg_end; ++block) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                bool wins = true;
                if (selective) {
                    const uint key = qsa_float_order_key(adjusted);
                    wins = key > threshold;
                    if (key == threshold) {
                        wins = tie_index >= first_winning_tie;
                        tie_index += 1u;
                    }
                }
                if (wins && slot < TOP_K) {
                    block_ids[out_base + slot] = int(block);
                    block_valid[out_base + slot] = true;
                    adjusted_scores[out_base + slot] = adjusted;
                    slot += 1u;
                }
            }
        }
        for (uint empty = k_eff + lane; empty < TOP_K; empty += LANES) {
            block_ids[out_base + empty] = 0;
            block_valid[out_base + empty] = false;
            adjusted_scores[out_base + empty] = -INFINITY;
        }
