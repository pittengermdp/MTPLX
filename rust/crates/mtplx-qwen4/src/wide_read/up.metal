    constexpr int BM = 64;
    constexpr int BN_H = 32;
    const int L = int(small_shape[0]);
    const int h_tile = int(threadgroup_position_in_grid.x);
    const int h0 = h_tile * BN_H;
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    if (h0 >= H || row0 >= L) {
        return;
    }

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;

    const int live_m = metal::min(BM, L - row0);
    const int live_n = metal::min(BN_H, H - h0);
    dtensor tA(
        const_cast<device T*>(small + size_t(row0) * size_t(R)),
        ext2{R, live_m},
        str2{1, R});
    dtensor tB0(
        const_cast<device T*>(up_w + size_t(h0) * size_t(R)),
        ext2{R, live_n},
        str2{1, R});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN_H, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto norm_ct = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), T>();
    auto mix_ct = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB0), T>();

    #pragma clang loop unroll(full)
    for (int s = 0; s < HC; ++s) {
        dtensor tBs(
            const_cast<device T*>(up_w + (size_t(s) * size_t(H) + size_t(h0)) * size_t(R)),
            ext2{R, live_n},
            str2{1, R});
        op.run(tA, tBs, acc);
        dtensor tNs(
            const_cast<device T*>(normed + (size_t(row0) * size_t(HC) + size_t(s)) * size_t(H) + size_t(h0)),
            ext2{live_n, live_m},
            str2{1, HC * H});
        norm_ct.load(tNs);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            const T gate = mtplx_hc_exact_sigmoid(static_cast<T>(acc[i]));
            const T prod = T(float(gate) * float(norm_ct[i]));
            const T term = T(float(prod) + 0.0f);
            mix_ct[i] = (s == 0) ? term : T(float(term) + float(mix_ct[i]));
        }
    }

    const T inv_hc = T(1.0f / float(HC));
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < mix_ct.get_capacity(); ++i) {
        mix_ct[i] = T(float(mix_ct[i]) * float(inv_hc));
    }
    dtensor tOut(mixed_out + size_t(row0) * size_t(H) + size_t(h0), ext2{live_n, live_m}, str2{1, H});
    mix_ct.store(tOut);

    if constexpr (HAS_INJECT) {
        if (h_tile == 0) {
            const int lid = int(thread_position_in_threadgroup.x);
            if (lid < live_m) {
                const size_t gr = size_t(row0 + lid);
                #pragma clang loop unroll(full)
                for (int oc = 0; oc < HC; ++oc) {
                    float sum = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < HC; ++s) {
                        sum += inj_partials[(gr * size_t(HC) + size_t(s)) * size_t(HC) + size_t(oc)];
                    }
                    const T logit = static_cast<T>(sum);
                    const T scaled = T(float(logit) * float(inv_hc));
                    inject_out[gr * size_t(HC) + size_t(oc)] =
                        T(2.0f * float(mtplx_hc_exact_sigmoid(scaled)));
                }
            }
        }
    }
