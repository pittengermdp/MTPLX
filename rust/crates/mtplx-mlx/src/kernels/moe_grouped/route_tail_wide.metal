
        constexpr uint ROWS = @ROWS@u;
        constexpr uint EXPERTS = 256u;
        constexpr uint TOP_K = 8u;
        constexpr uint P = @PAIRS@u;
        constexpr uint EPT = 8u;
        constexpr uint TOTAL_SIMDS = @ROWS@u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        

        threadgroup uint winners[P];
        threadgroup uint sg_tmp[TOTAL_SIMDS];
        threadgroup uint grp_cnt[P];
        threadgroup uint grp_off[P + 1];

        if (sg < ROWS) {
            const uint row = sg;
            const device bfloat* in = logits + (size_t)row * EXPERTS;
            float ld[EPT];
            float maxval = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {
                const float v = float(in[i * 32u + lane]);
                ld[i] = v;
                maxval = (maxval < v) ? v : maxval;
            }
            maxval = simd_max(maxval);
            float normalizer = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {
                const float ev = fast::exp(ld[i] - maxval);
                ld[i] = ev;
                normalizer += ev;
            }
            normalizer = simd_sum(normalizer);
            const float inv_norm = 1.0f / normalizer;
            uint candidates[EPT];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {
                const bfloat g = bfloat(ld[i] * inv_norm);
                candidates[i] = route_sort_key(g, i * 32u + lane);
            }
            bfloat kept_reg[TOP_K];
            for (uint s = 0u; s < TOP_K; ++s) {
                uint best = 0u;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) best = max(best, candidates[i]);
                const uint winner = simd_max(best);
                const uint kslot = TOP_K - 1u - s;
                if (lane == 0u) {
                    const uint slot = row * TOP_K + kslot;
                    const uint idx = winner & 0xFFFFu;
                    winners[slot] = idx;
                    expert_ids[slot] = idx;
                    kept_reg[kslot] = decode_sort_key(winner);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {
                    if (candidates[i] == winner) candidates[i] = 0u;
                }
            }
            if (lane == 0u) {
                
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept_reg[j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j] / total;
        
                shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_first = false;
        uint my_e = 0u;
        if (tid < P) {
            my_e = winners[tid];
            is_first = true;
            for (uint i = 0u; i < tid; ++i) {
                if (winners[i] == my_e) {
                    is_first = false;
                    break;
                }
            }
        }

        uint rank = simd_prefix_exclusive_sum(uint(is_first));
        const uint local_cnt = simd_sum(uint(is_first));
        if (lane == 0u) sg_tmp[sg] = local_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u;
        uint total_unique = 0u;
        for (uint s = 0u; s < TOTAL_SIMDS; ++s) {
            if (s < sg) sg_base += sg_tmp[s];
            total_unique += sg_tmp[s];
        }
        rank += sg_base;

        if (tid == 0u) {
            num_unique[0] = total_unique;
        }
        if (is_first) {
            uint cnt = 0u;
            for (uint i = tid; i < P; ++i) cnt += uint(winners[i] == my_e);
            unique_experts[rank] = my_e;
            grp_cnt[rank] = cnt;
        }
        if (tid < P && tid >= total_unique) {
            unique_experts[tid] = 0u;
            grp_cnt[tid] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_val = (tid < total_unique) ? grp_cnt[tid] : 0u;
        const uint c_pre = simd_prefix_exclusive_sum(c_val);
        const uint c_sum = simd_sum(c_val);
        if (lane == 0u) sg_tmp[sg] = c_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c_base = 0u;
        for (uint s = 0u; s < sg; ++s) c_base += sg_tmp[s];
        if (tid < P) {
            const uint off = c_pre + c_base;
            grp_off[tid] = off;
            pair_offsets[tid] = off;
        }
        if (tid == 0u) {
            pair_offsets[P] = P;
            grp_off[P] = P;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_first) {
            uint pos = grp_off[rank];
            for (uint i = tid; i < P; ++i) {
                if (winners[i] == my_e) pair_indices[pos++] = i;
            }
        }
        