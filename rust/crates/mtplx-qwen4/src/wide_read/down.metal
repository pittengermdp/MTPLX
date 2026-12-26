    constexpr int K_DIM = HC * H;
    const int L = int(normed_shape[0]);
    const int col0 = int(threadgroup_position_in_grid.x) * BN;
    const int row0 = int(threadgroup_position_in_grid.y) * BM;
    if (col0 >= R || row0 >= L) {
        return;
    }

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;

    const int live_m = metal::min(BM, L - row0);
    const int live_n = metal::min(BN, R - col0);
    dtensor tA(
        const_cast<device T*>(normed + size_t(row0) * size_t(K_DIM)),
        ext2{K_DIM, live_m},
        str2{1, K_DIM});
    dtensor tB(
        const_cast<device T*>(down_w + size_t(col0) * size_t(K_DIM)),
        ext2{K_DIM, live_n},
        str2{1, K_DIM});

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, dynamic_length_v<int>, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, acc);

    auto out_ct = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), T>();
    const T inv_hc = T(1.0f / float(HC));
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        const T scaled = T(float(static_cast<T>(acc[i])) * float(inv_hc));
        out_ct[i] = mtplx_hc_silu(scaled);
    }
    dtensor tC(small_out + size_t(row0) * size_t(R) + size_t(col0), ext2{live_n, live_m}, str2{1, R});
    out_ct.store(tC);
