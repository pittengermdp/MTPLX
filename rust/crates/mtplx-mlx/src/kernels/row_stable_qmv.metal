    constexpr uint NSG = THREADS / 32;
    constexpr int BLOCK = VPT * 32;
    constexpr int NB = K / BLOCK;
    constexpr int WPR = K * BITS / 32;
    constexpr int GPR = K / G;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;

    threadgroup float lsum[SUMS ? W * NB * 32 : 1];
    if (SUMS) {
        for (uint idx = thread_index_in_threadgroup; idx < uint(W) * NB * 32; idx += THREADS) {
            const uint r = idx / (NB * 32);
            const uint b = (idx / 32) % NB;
            const uint l = idx % 32;
            const device T* xv = x + size_t(r) * K + b * BLOCK + l * VPT;
            lsum[idx] = mtplx_row_stable_qmv::total<VPT, BITS>(xv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 >= uint(N)) return;

    for (uint rc = 0; rc < uint(W); rc += RCH) {
        float acc[NR][RCH];
        for (uint ro = 0; ro < NR; ++ro) {
            for (uint r = 0; r < RCH; ++r) {
                acc[ro][r] = 0.0f;
            }
        }
        for (int b = 0; b < NB; ++b) {
            const int col = b * BLOCK + int(lane) * VPT;
            float wf[NR][VPT], sc[NR], bi[NR];
            for (uint ro = 0; ro < NR; ++ro) {
                const size_t row = min(row0 + ro, uint(N - 1));
                sc[ro] = static_cast<float>(scales[row * GPR + col / G]);
                bi[ro] = static_cast<float>(biases[row * GPR + col / G]);
                mtplx_row_stable_qmv::unpack<VPT, BITS>(
                    codes + row * WPR + col * BITS / 32, wf[ro]
                );
            }
            for (uint r = 0; r < RCH; ++r) {
                if (rc + r >= uint(W)) break;
                const device T* xs = x + size_t(rc + r) * K + col;
                float xt[VPT];
                float tot;
                if (SUMS) {
                    mtplx_row_stable_qmv::scaled<VPT, BITS>(xs, xt);
                    tot = lsum[((rc + r) * NB + b) * 32 + lane];
                } else {
                    tot = mtplx_row_stable_qmv::take<VPT, BITS>(xs, xt);
                }
                for (uint ro = 0; ro < NR; ++ro) {
                    acc[ro][r] += mtplx_row_stable_qmv::term<VPT, BITS>(
                        xt, wf[ro], sc[ro], bi[ro], tot
                    );
                }
            }
        }
        for (uint ro = 0; ro < NR; ++ro) {
            for (uint r = 0; r < RCH; ++r) {
                acc[ro][r] = simd_sum(acc[ro][r]);
            }
        }
        if (lane == 0) {
            for (uint r = 0; r < RCH && rc + r < uint(W); ++r) {
                for (uint ro = 0; ro < NR; ++ro) {
                    if (row0 + ro < uint(N)) {
                        out[size_t(rc + r) * N + row0 + ro] = static_cast<T>(acc[ro][r]);
                    }
                }
            }
        }
    }
