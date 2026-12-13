
    constexpr uint QSA_SCORE_HEADS = uint(HEADS);
    constexpr uint QSA_SCORE_HEAD_DIM = uint(HEAD_DIM);
    constexpr uint QSA_SCORE_K_FRAGMENTS = QSA_SCORE_HEAD_DIM / 16u;
    const float QSA_SCORE_SQRT_HEAD_DIM = metal::sqrt(float(QSA_SCORE_HEAD_DIM));

    const uint tid = thread_position_in_threadgroup.x;
    const uint simdgroup = tid >> 5;
    const ushort lane = ushort(tid & 31u);
    const uint rows = q_shape[1];
    const uint blocks = pooled_shape[1];
    constexpr uint QUERY_ROWS_PER_GROUP = QSA_REUSE_SIMDGROUPS * QSA_REUSE_QUERIES;
    const uint query_tiles = (rows + QUERY_ROWS_PER_GROUP - 1u) /
        QUERY_ROWS_PER_GROUP;
    const uint key_tiles = (blocks + QSA_SCORE_KEY_TILE - 1u) /
        QSA_SCORE_KEY_TILE;
    const uint key_groups = (key_tiles + QSA_REUSE_KEY_TILES - 1u) /
        QSA_REUSE_KEY_TILES;
    const uint key_group_stride = threadgroups_per_grid.x;
    const uint query_tile_stride = threadgroups_per_grid.y;

#if QSA_REUSE_DB
    // Double-buffered key tile (2 * 32 * 128 * 2 = 16 KiB) cuts barriers 2 -> 1 per step.
    threadgroup InT pooled_tile[2][QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
    uint tile_par = 0u;
#else
    threadgroup InT pooled_tile[QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
#endif
    const bool q_unit_aligned = (q_strides[3] == 1) && ((q_strides[1] & 3) == 0)
        && ((q_strides[2] & 3) == 0) && ((reinterpret_cast<size_t>(q) & 7u) == 0u);
    const bool p_unit_aligned = (pooled_strides[2] == 1) && ((pooled_strides[1] & 3) == 0)
        && ((reinterpret_cast<size_t>(pooled) & 7u) == 0u);

    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> matmul;
    auto left = matmul.get_left_input_cooperative_tensor<InT, InT, float>();
    auto right = matmul.get_right_input_cooperative_tensor<InT, InT, float>();
    // macOS 27 MPP SDK rejects address-space-qualified template operands
    // (issue #404); strip them like mlx's steel/gemm/nax.h does.
    auto accumulator = matmul.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>, float>();

    constexpr short ELEMENTS_PER_FRAGMENT = 8;
    constexpr short ELEMENT_COLUMNS = 4;
    constexpr short ELEMENT_ROW_JUMP = 8;
    constexpr uint VECTORS_PER_KEY = QSA_SCORE_HEAD_DIM / 4u;
    constexpr uint TILE_VECTORS = QSA_SCORE_KEY_TILE * VECTORS_PER_KEY;
    constexpr uint THREADS = QSA_REUSE_SIMDGROUPS * 32u;
    const short2 coordinate = qsa_score_nax_coord(lane);

    for (uint query_tile = threadgroup_position_in_grid.y;
         query_tile < query_tiles;
         query_tile += query_tile_stride) {
        const uint query0 =
            query_tile * QUERY_ROWS_PER_GROUP +
            simdgroup * QSA_REUSE_QUERIES;

        // This lane's share of the simdgroup's 16 queries for each head and K
        // step, read once per query_tile: the values the tile kernel loads for
        // the same (query, head, dims) into its left fragment.
        InT q_regs[QSA_SCORE_HEADS][QSA_SCORE_K_FRAGMENTS][2 * ELEMENT_COLUMNS];
        for (uint head = 0u; head < QSA_SCORE_HEADS; ++head) {
            for (uint k_frag = 0u; k_frag < QSA_SCORE_K_FRAGMENTS; ++k_frag) {
                for (short row_part = 0; row_part < 2; ++row_part) {
                    const uint query = query0 +
                        uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                    vec<InT, 4> values = vec<InT, 4>(InT(0));
                    if (query < rows) {
                        const int64_t source =
                            int64_t(query) * q_strides[1] +
                            int64_t(head) * q_strides[2] +
                            int64_t(k_frag * 16u + uint(coordinate.x)) *
                                q_strides[3];
                        if (q_unit_aligned) {
                            values = *reinterpret_cast<const device vec<InT, 4>*>(q + source);
                        } else {
                            for (uint elem = 0u; elem < 4u; ++elem) {
                                values[elem] = q[
                                    source + int64_t(elem) * q_strides[3]];
                            }
                        }
                    }
                    for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                        q_regs[head][k_frag][row_part * ELEMENT_COLUMNS + elem] =
                            values[elem];
                    }
                }
            }
        }

        for (uint key_group = threadgroup_position_in_grid.x;
             key_group < key_groups;
             key_group += key_group_stride) {
            for (uint step = 0u; step < QSA_REUSE_KEY_TILES; ++step) {
                const uint key_tile = key_group * QSA_REUSE_KEY_TILES + step;
                if (key_tile >= key_tiles) {
                    break;  // the same for every thread of the threadgroup
                }
                const uint block0 = key_tile * QSA_SCORE_KEY_TILE;
#if QSA_REUSE_DB
                threadgroup InT* cur_tile = pooled_tile[tile_par];
#else
                threadgroup InT* cur_tile = pooled_tile;
#endif
                for (uint item = tid; item < TILE_VECTORS; item += THREADS) {
                    const uint key_local = item / VECTORS_PER_KEY;
                    const uint dim4 = item - key_local * VECTORS_PER_KEY;
                    const uint block = block0 + key_local;
                    vec<InT, 4> values = vec<InT, 4>(InT(0));
                    if (block < blocks) {
                        const int64_t source =
                            int64_t(block) * pooled_strides[1] +
                            int64_t(dim4 * 4u) * pooled_strides[2];
                        values = qsa_reuse_load4(pooled, source, pooled_strides[2], p_unit_aligned);
                    }
                    const uint destination =
                        key_local * QSA_SCORE_HEAD_DIM + dim4 * 4u;
                    *reinterpret_cast<threadgroup vec<InT, 4>*>(cur_tile + destination) = values;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // ReLU of each head's product, added h0, h1, h2, h3 in that order:
                // the tile kernel's epilogue sum, element for element.
                float head_sum[2 * ELEMENTS_PER_FRAGMENT];
                for (uint head = 0u; head < QSA_SCORE_HEADS; ++head) {
                    for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                        accumulator[item] = 0.0f;
                    }
                    for (uint k_frag = 0u;
                         k_frag < QSA_SCORE_K_FRAGMENTS;
                         ++k_frag) {
                        for (short item = 0; item < 2 * ELEMENT_COLUMNS; ++item) {
                            left[item] = q_regs[head][k_frag][item];
                        }
                        for (short key_half = 0; key_half < 2; ++key_half) {
                            for (short row_part = 0; row_part < 2; ++row_part) {
                                const uint key_local = uint(
                                    key_half * 16 + coordinate.y +
                                    row_part * ELEMENT_ROW_JUMP);
                                const uint source =
                                    key_local * QSA_SCORE_HEAD_DIM +
                                    k_frag * 16u + uint(coordinate.x);
                                const threadgroup vec<InT, 4>* source4 =
                                    reinterpret_cast<const threadgroup vec<InT, 4>*>(
                                        cur_tile + source);
                                const vec<InT, 4> values = source4[0];
                                for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                                    right[
                                        key_half * ELEMENTS_PER_FRAGMENT +
                                        row_part * ELEMENT_COLUMNS + elem] = values[elem];
                                }
                            }
                        }
                        matmul.run(left, right, accumulator);
                    }
                    for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                        const float relu = metal::max(accumulator[item], 0.0f);
                        head_sum[item] = head == 0u ? relu : head_sum[item] + relu;
                    }
                }
                for (short key_half = 0; key_half < 2; ++key_half) {
                    for (short row_part = 0; row_part < 2; ++row_part) {
                        const uint query = query0 +
                            uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                        for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                            const uint block =
                                block0 + uint(key_half * 16 + coordinate.x + elem);
                            if (query < rows && block < blocks) {
                                scores[size_t(query) * size_t(blocks) + size_t(block)] = head_sum[
                                    key_half * ELEMENTS_PER_FRAGMENT +
                                    row_part * ELEMENT_COLUMNS + elem] /
                                    QSA_SCORE_SQRT_HEAD_DIM;
                            }
                        }
                    }
                }
#if QSA_REUSE_DB
                tile_par ^= 1u;
#else
                threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
            }
        }
    }
