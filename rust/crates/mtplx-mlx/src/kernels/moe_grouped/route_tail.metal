
        constexpr uint ROWS = @ROWS@u;
        constexpr uint EXPERTS = 256u;
        constexpr uint TOP_K = 8u;
        constexpr uint P = @PAIRS@u;
        constexpr uint EPT = 8u;
        constexpr uint TOTAL_SIMDS = 8u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        

        threadgroup atomic_uint mask_lo[EXPERTS];
        threadgroup atomic_uint mask_hi[EXPERTS];
        threadgroup uint sg_u[TOTAL_SIMDS];
        threadgroup uint sg_c[TOTAL_SIMDS];

        if (tid < EXPERTS) {
            atomic_store_explicit(&mask_lo[tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&mask_hi[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
                    expert_ids[slot] = idx;
                    kept_reg[kslot] = decode_sort_key(winner);
                    if (slot < 32u) {
                        atomic_fetch_or_explicit(&mask_lo[idx], 1u << slot, memory_order_relaxed);
                    } else {
                        atomic_fetch_or_explicit(&mask_hi[idx], 1u << (slot - 32u), memory_order_relaxed);
                    }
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

        const uint mlo = (tid < EXPERTS) ? atomic_load_explicit(&mask_lo[tid], memory_order_relaxed) : 0u;
        const uint mhi = (tid < EXPERTS) ? atomic_load_explicit(&mask_hi[tid], memory_order_relaxed) : 0u;
        const uint cnt = popcount(mlo) + popcount(mhi);
        const uint active = uint(cnt > 0u);

        const uint u_pre = simd_prefix_exclusive_sum(active);
        const uint u_sum = simd_sum(active);
        const uint c_pre = simd_prefix_exclusive_sum(cnt);
        const uint c_sum = simd_sum(cnt);
        if (lane == 0u) {
            sg_u[sg] = u_sum;
            sg_c[sg] = c_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_base = 0u, c_base = 0u, u_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < TOTAL_SIMDS; ++s) {
            if (s < sg) { u_base += sg_u[s]; c_base += sg_c[s]; }
            u_tot += sg_u[s];
        }

        if (tid == 0u) {
            num_unique[0] = u_tot;
            pair_offsets[P] = P;
        }
        if (active) {
            const uint rank = u_base + u_pre;
            uint pos = c_base + c_pre;
            unique_experts[rank] = tid;
            pair_offsets[rank] = pos;
            uint b = mlo;
            while (b != 0u) {
                const uint bit = ctz(b);
                pair_indices[pos++] = bit;
                b &= (b - 1u);
            }
            b = mhi;
            while (b != 0u) {
                const uint bit = ctz(b);
                pair_indices[pos++] = 32u + bit;
                b &= (b - 1u);
            }
        }
        if (tid < P && tid >= u_tot) {
            unique_experts[tid] = 0u;
            pair_offsets[tid] = P;
        }
        