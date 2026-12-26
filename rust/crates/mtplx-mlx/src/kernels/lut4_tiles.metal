
    constexpr int BN = BNW;
    constexpr int BK = 64;
    constexpr short SK = 32;
    constexpr short TK = SK / 16;
    constexpr int WN = (BN / 16) / TNF;    // column groups over the staged 64 weight rows
    constexpr int SMR = 16 * TMF;  // rows a simdgroup holds
    constexpr int BM = SMR * RG;
    constexpr int PACK = get_pack_factor<BITS, 8>();
    constexpr int PACK_BYTES = get_bytes_per_pack<BITS>();
    constexpr int BK_PAD = BK + 16 / sizeof(T);
    constexpr int TILE = BN * BK_PAD;
    constexpr int ROW_BYTES = KD * PACK_BYTES / PACK;
    constexpr int ROW_GROUPS = KD / GS;
    constexpr int K_IT = KD / BK;
    // The weight tile of one K block is BN rows of BKB packed bytes.  Each
    // loading thread owns PER of them, in NCH chunks of CH bytes; a chunk
    // lies in one row and one quantization group.
    constexpr int BKB = BK * PACK_BYTES / PACK;
    constexpr int PER = BN * BKB / LT;
    constexpr int GB = GS * PACK_BYTES / PACK;
    constexpr int CH0 = PER < GB ? PER : GB;
    constexpr int CH = CH0 < BKB ? CH0 : BKB;
    constexpr int NCH = PER / CH;
    constexpr int CH_VALUES = CH * PACK / PACK_BYTES;
    // A threadgroup's 64 weight rows are 64 output columns, or (PAIR) 32 gate
    // rows and the 32 matching up rows: 32 output columns.
    constexpr int OUT_STEP = PAIR ? BN / 2 : BN;
    constexpr int COLS = OUTC / OUT_STEP;
    constexpr int THREADS = RG * WN * 32;

    alignas(16) threadgroup T w_tile[(DB ? 2 : 1) * TILE];
    threadgroup half2 lut2[LUT4 ? 256 : 1];

    int tile;
    int ct;
    if (TX > 0) {
        ct = int(threadgroup_position_in_grid.y) % COLS;
        tile = (int(threadgroup_position_in_grid.y) / COLS) * TX
            + int(threadgroup_position_in_grid.x);
    } else {
        ct = int(threadgroup_position_in_grid.x);
        tile = int(threadgroup_position_in_grid.y);
    }
    int expert;
    int row0;
    int tile_rows;
    if constexpr (DIRECT_TILES) {
        if (tile >= int(row_start[0])) {
            return;
        }
        // MLX binds short tables in constant memory. Preserve the address
        // space even when this branch is compiled out for prefix tables.
        row0 = int(tile_start[4 * tile]);
        expert = int(tile_start[4 * tile + 1]);
        tile_rows = int(tile_start[4 * tile + 2]);
        if (tile_rows <= 0) {
            return;
        }
    } else {
        if (tile >= int(tile_start[ED])) {
            return;
        }
        // The one expert whose rows this tile holds: the last expert whose first
        // tile is at or before it.
        int lo = 0;
        int hi = ED - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_start[mid]) <= tile) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        expert = lo;
        row0 = int(row_start[expert]) + (tile - int(tile_start[expert])) * BM;
        tile_rows = min(int(BM), int(row_start[expert + 1]) - row0);
    }

    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const short rg = short(sg / WN);  // this simdgroup's rows of the tile
    const short cg = short(sg % WN);  // and its share of the 64 weight rows
    const short rows = short(clamp(tile_rows - int(rg) * SMR, 0, SMR));
    const short frags = short((rows + 15) / 16);

    // What this thread dequantizes in every K block (MLX's dequantize, one
    // scale and bias per chunk, or LUT4 TG-256 scale-only decode).
    const int slot = int(sg) * 32 + int(lane);
    if constexpr (LUT4) {
        for (int li = slot; li < 256; li += THREADS) {
            const uint lo_q = uint(li) & 0xFu;
            const uint hi_q = (uint(li) >> 4u) & 0xFu;
            const ushort lo_m = as_type<ushort>(kMtplxLm4Mag[lo_q & 7u]) | ushort((lo_q & 8u) << 12u);
            const ushort hi_m = as_type<ushort>(kMtplxLm4Mag[hi_q & 7u]) | ushort((hi_q & 8u) << 12u);
            lut2[li] = half2(as_type<half>(lo_m), as_type<half>(hi_m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool loads = slot < LT;
    const device uint8_t* ld_src[NCH];
    const device ST* ld_scale[NCH];
    const device T* ld_bias[NCH];
    int ld_value[NCH];
    int ld_dst[NCH];
    for (short c = 0; c < NCH; c++) {
        const int f = (loads ? slot : 0) * PER + int(c) * CH;
        const int r = f / BKB;
        const int b = f % BKB;
        const device uint8_t* w_src = (const device uint8_t*)w;
        const device ST* s_src = scales;
        const device T* b_src = nullptr;
        if constexpr (!LUT4) {
            b_src = biases;
        }
        size_t w_row = size_t(expert) * ND + size_t(ct) * BN + size_t(r);
        if (PAIR) {
            const size_t col = size_t(ct) * (BN / 2) + size_t(r % (BN / 2));
            if (r >= BN / 2) {
                w_src = (const device uint8_t*)wu;
                s_src = scales_u;
                if constexpr (!LUT4) {
                    b_src = biases_u;
                }
                w_row = size_t(expert) * UD + size_t(UOFF) + col;
            } else {
                w_row = size_t(expert) * ND + col;
            }
        }
        ld_src[c] = w_src + w_row * ROW_BYTES + b;
        ld_scale[c] = s_src + w_row * ROW_GROUPS;
        if constexpr (!LUT4) {
            ld_bias[c] = b_src + w_row * ROW_GROUPS;
        } else {
            ld_bias[c] = nullptr;
        }
        ld_value[c] = b * PACK / PACK_BYTES;
        ld_dst[c] = r * BK_PAD + ld_value[c];
    }
    const auto load_block = [&](const int k, threadgroup T* dst) {
        for (short c = 0; c < NCH; c++) {
            const int group = (k * BK + ld_value[c]) / GS;
            if constexpr (LUT4) {
                mtplx_dequantize_lut4_tg256<T, ST, CH>(
                    ld_src[c] + size_t(k) * BKB,
                    ld_scale[c][group],
                    lut2,
                    dst + ld_dst[c]);
            } else {
                dequantize<T, CH_VALUES, BITS>(
                    ld_src[c] + size_t(k) * BKB,
                    static_cast<T>(ld_scale[c][group]),
                    ld_bias[c][group],
                    dst + ld_dst[c]);
            }
        }
    };

    // The 16 staged weight rows behind each of this simdgroup's output
    // fragments.  PAIR: even fragments are gate rows, the next odd fragment the
    // matching up rows.
    short b_row[TNF];
    for (short n = 0; n < TNF; n++) {
        if (PAIR) {
            b_row[n] = short((n & 1) * (BN / 2) + int(cg) * 8 * TNF + (n / 2) * 16);
        } else {
            b_row[n] = short(int(cg) * 16 * TNF + n * 16);
        }
    }

    NAXTile<float, TMF, TNF> acc;
    acc.clear();

    // A lane holds rows (y, y + 8) and four consecutive columns from x of every
    // 16x16 fragment (MLX's fragment coordinates).  Its rows are fixed for the
    // whole K loop; rows past the tile read as zero.
    const short2 coord = BaseNAXFrag::get_coord();
    const device T* lane_rows[TMF][2];
    bool lane_live[TMF][2];
    for (short i = 0; i < TMF; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            lane_live[i][r] = local < rows;
            const int sorted_row = row0 + int(rg) * SMR + int(local);
            int source = 0;
            if (lane_live[i][r]) {
                if constexpr (MAPPED) {
                    source = int(row_map[sorted_row]);
                } else {
                    source = sorted_row;
                }
            }
            lane_rows[i][r] = x + size_t(source) * KD + coord.x;
        }
    }

    if constexpr (DB) {
        if (loads) {
            load_block(0, w_tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The K loop, compiled twice: for a simdgroup whose rows are all live (no
    // bounds) and for a partial or empty one.
    dispatch_bool(rows == SMR, [&](auto full) {
        for (int k = 0; k < K_IT; k++) {
            const threadgroup T* wb = w_tile;
            if constexpr (DB) {
                // Block k + 1 goes into the other buffer while block k is
                // multiplied; the barrier below closes both.
                if (loads && k + 1 < K_IT) {
                    load_block(k + 1, w_tile + ((k + 1) & 1) * TILE);
                }
                wb = w_tile + (k & 1) * TILE;
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (loads) {
                    load_block(k, w_tile);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            STEEL_PRAGMA_NO_UNROLL
            for (short kk = 0; kk < BK; kk += SK) {
                if (decltype(full)::value || frags > 0) {
                    NAXTile<T, TNF, TK> b;
                    volatile int keep_order;
                    const int col = k * BK + kk;
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TNF; n++) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < TK; j++) {
                            BaseNAXFrag::load(
                                b.frag_at(n, j),
                                wb + int(b_row[n]) * BK_PAD + kk,
                                int(BK_PAD),
                                Int<1>{},
                                short(0),
                                short(j * 16));
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < TMF; i++) {
                        if (decltype(full)::value || i < frags) {
                            NAXTile<T, 1, TK> a;
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < TK; j++) {
                                thread auto& frag = a.frag_at(0, j);
                                STEEL_PRAGMA_UNROLL
                                for (short r = 0; r < 2; r++) {
                                    const device T* src = lane_rows[i][r] + col + j * 16;
                                    if constexpr (decltype(full)::value) {
                                        const vec<T, 4> tv = *reinterpret_cast<const device vec<T, 4>*>(src);
                                        frag[r * 4 + 0] = tv.x;
                                        frag[r * 4 + 1] = tv.y;
                                        frag[r * 4 + 2] = tv.z;
                                        frag[r * 4 + 3] = tv.w;
                                    } else if (lane_live[i][r]) {
                                        const vec<T, 4> tv = *reinterpret_cast<const device vec<T, 4>*>(src);
                                        frag[r * 4 + 0] = tv.x;
                                        frag[r * 4 + 1] = tv.y;
                                        frag[r * 4 + 2] = tv.z;
                                        frag[r * 4 + 3] = tv.w;
                                    } else {
                                        frag[r * 4 + 0] = T(0);
                                        frag[r * 4 + 1] = T(0);
                                        frag[r * 4 + 2] = T(0);
                                        frag[r * 4 + 3] = T(0);
                                    }
                                }
                            }
                            // Per output fragment: ascending 16-wide K fragments
                            // into float32, the order MLX's own tile product uses.
                            STEEL_PRAGMA_UNROLL
                            for (short n = 0; n < TNF; n += 2) {
                                STEEL_PRAGMA_UNROLL
                                for (short j = 0; j < TK; j++) {
                                    BaseNAXFrag::mma(
                                        acc.frag_at(i, n),
                                        acc.frag_at(i, n + 1),
                                        a.frag_at(0, j),
                                        metal::bool_constant<false>{},
                                        b.frag_at(n, j),
                                        b.frag_at(n + 1, j),
                                        metal::bool_constant<true>{});
                                }
                            }
                        }
                    }
                    (void)keep_order;
                }
            }

            if constexpr (DB) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    });

    if constexpr (PAIR && OUT_H32) {
        // Fuse block-32 Sylvester FWHT (with optional pre-rotation signs) directly into
        // the SwiGLU epilogue so downstream lut4_lm down_proj skips a standalone DRAM pass.
        // Every threadgroup covers OUT_STEP == BN / 2 == 32 contiguous output columns.
        // Bit-identical to storing T SwiGLU output then running mtplx_prefill_fwht32_vec.
        constexpr float INV_SQRT32 = 0.17677669529663689f;
        const int col_base = ct * (BN / 2);
        device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC + size_t(col_base);
        if constexpr (TNF == 4) {
            // WN == 1: one simdgroup holds all 32 columns (n=0: 0..15, n=2: 16..31).
            // Zero threadgroup memory and zero barriers required.
            if (rows > 0) {
                float4 s0(1.0f);
                float4 s1(1.0f);
                if constexpr (HAS_OUT_SIGNS) {
                    s0 = mtplx_ld_sign4(out_signs + col_base + coord.x);
                    s1 = mtplx_ld_sign4(out_signs + col_base + 16 + coord.x);
                }
                for (short i = 0; i < TMF; i++) {
                    for (short r = 0; r < 2; r++) {
                        const short row = i * 16 + coord.y + r * 8;
                        vec<T, 4> ov0, ov1;
                        for (short c = 0; c < 4; c++) {
                            const short e = r * 4 + c;
                            const T g0 = static_cast<T>(acc.frag_at(i, 0)[e]);
                            const T u0 = static_cast<T>(acc.frag_at(i, 1)[e]);
                            ov0[c] = Multiply()(Multiply()(g0, Sigmoid()(g0)), u0);
                            const T g1 = static_cast<T>(acc.frag_at(i, 2)[e]);
                            const T u1 = static_cast<T>(acc.frag_at(i, 3)[e]);
                            ov1[c] = Multiply()(Multiply()(g1, Sigmoid()(g1)), u1);
                        }
                        float4 v0 = float4(ov0);
                        float4 v1 = float4(ov1);
                        if constexpr (HAS_OUT_SIGNS) {
                            v0 *= s0;
                            v1 *= s1;
                        }
                        const float4 d0 = mtplx_fwht16_nax(v0, coord.x);
                        const float4 d1 = mtplx_fwht16_nax(v1, coord.x);
                        if (row < rows) {
                            *reinterpret_cast<device vec<T, 4>*>(out + size_t(row) * OUTC + coord.x) =
                                vec<T, 4>((d0 + d1) * INV_SQRT32);
                            *reinterpret_cast<device vec<T, 4>*>(out + size_t(row) * OUTC + 16 + coord.x) =
                                vec<T, 4>((d0 - d1) * INV_SQRT32);
                        }
                    }
                }
            }
        } else {
            // WN == 2 (TNF == 2): cg=0 holds cols 0..15, cg=1 holds cols 16..31.
            // Reuse dead w_tile to exchange only the final stride-16 half-block.
            // Barriers run unconditionally across all row groups (including rows == 0).
            if constexpr (!DB) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup float* h_s = reinterpret_cast<threadgroup float*>(w_tile);
            constexpr int W_TILE_FLOATS = ((DB ? 2 : 1) * TILE * int(sizeof(T))) / 4;
            const int half_off = int(cg) * 16;
            const int peer_off = (1 - int(cg)) * 16;
            float4 s_half(1.0f);
            if constexpr (HAS_OUT_SIGNS) {
                s_half = mtplx_ld_sign4(out_signs + col_base + half_off + coord.x);
            }
            if constexpr (RG * SMR * 36 <= W_TILE_FLOATS) {
                // Fast path (covers all default plans): single barrier for the whole tile.
                constexpr int H_STRIDE = 36;
                float4 d_loc[TMF][2];
                if (rows > 0) {
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            vec<T, 4> ov;
                            for (short c = 0; c < 4; c++) {
                                const short e = r * 4 + c;
                                const T gate = static_cast<T>(acc.frag_at(i, 0)[e]);
                                const T up = static_cast<T>(acc.frag_at(i, 1)[e]);
                                ov[c] = Multiply()(Multiply()(gate, Sigmoid()(gate)), up);
                            }
                            float4 v = float4(ov);
                            if constexpr (HAS_OUT_SIGNS) {
                                v *= s_half;
                            }
                            const float4 d = mtplx_fwht16_nax(v, coord.x);
                            d_loc[i][r] = d;
                            if (row < rows) {
                                *reinterpret_cast<threadgroup float4*>(
                                    h_s + (int(rg) * SMR + int(row)) * H_STRIDE + half_off + coord.x
                                ) = d;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rows > 0) {
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            if (row < rows) {
                                const float4 peer = *reinterpret_cast<const threadgroup float4*>(
                                    h_s + (int(rg) * SMR + int(row)) * H_STRIDE + peer_off + coord.x
                                );
                                const float4 comb = (cg == 0) ? (d_loc[i][r] + peer) : (peer - d_loc[i][r]);
                                *reinterpret_cast<device vec<T, 4>*>(
                                    out + size_t(row) * OUTC + half_off + coord.x
                                ) = vec<T, 4>(comb * INV_SQRT32);
                            }
                        }
                    }
                }
            } else {
                // Slabbed fallback for oversized forced plans (RG batched if needed).
                constexpr int MAX_RG_BATCH = W_TILE_FLOATS / 256;
                for (int rg0 = 0; rg0 < RG; rg0 += MAX_RG_BATCH) {
                    const bool in_batch = int(rg) >= rg0 && int(rg) < rg0 + MAX_RG_BATCH;
                    const int rg_loc = int(rg) - rg0;
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            float4 d(0.0f);
                            if (in_batch && rows > 0) {
                                vec<T, 4> ov;
                                for (short c = 0; c < 4; c++) {
                                    const short e = r * 4 + c;
                                    const T gate = static_cast<T>(acc.frag_at(i, 0)[e]);
                                    const T up = static_cast<T>(acc.frag_at(i, 1)[e]);
                                    ov[c] = Multiply()(Multiply()(gate, Sigmoid()(gate)), up);
                                }
                                float4 v = float4(ov);
                                if constexpr (HAS_OUT_SIGNS) {
                                    v *= s_half;
                                }
                                d = mtplx_fwht16_nax(v, coord.x);
                                if (row < rows) {
                                    *reinterpret_cast<threadgroup float4*>(
                                        h_s + (rg_loc * 8 + int(coord.y)) * 32 + half_off + coord.x
                                    ) = d;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (in_batch && rows > 0 && row < rows) {
                                const float4 peer = *reinterpret_cast<const threadgroup float4*>(
                                    h_s + (rg_loc * 8 + int(coord.y)) * 32 + peer_off + coord.x
                                );
                                const float4 comb = (cg == 0) ? (d + peer) : (peer - d);
                                *reinterpret_cast<device vec<T, 4>*>(
                                    out + size_t(row) * OUTC + half_off + coord.x
                                ) = vec<T, 4>(comb * INV_SQRT32);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
            }
        }
    } else if (rows > 0) {
        if constexpr (PAIR) {
            // An even fragment holds gate values and the next one the up values
            // of the same outputs.  Each is rounded to T as the stock gather's
            // output is, then silu(gate) * up with MLX's own functors, rounding
            // to T after each op as the stock chain does.
            device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC
                + size_t(ct * (BN / 2) + int(cg) * 8 * TNF);
            for (short i = 0; i < TMF; i++) {
                for (short r = 0; r < 2; r++) {
                    const short row = i * 16 + coord.y + r * 8;
                    if (row >= rows) {
                        continue;
                    }
                    for (short n = 0; n < TNF; n += 2) {
                        vec<T, 4> ov;
                        for (short c = 0; c < 4; c++) {
                            const short e = r * 4 + c;
                            const T gate = static_cast<T>(acc.frag_at(i, n)[e]);
                            const T up = static_cast<T>(acc.frag_at(i, n + 1)[e]);
                            const T act = Multiply()(gate, Sigmoid()(gate));
                            ov[c] = Multiply()(act, up);
                        }
                        *reinterpret_cast<device vec<T, 4>*>(
                            out + size_t(row) * OUTC + (n / 2) * 16 + coord.x
                        ) = ov;
                    }
                }
            }
        } else {
            device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC
                + size_t(ct * BN + int(cg) * 16 * TNF);
            if (rows == SMR) {
                acc.store(out, OUTC);
            } else {
                acc.store_safe(out, OUTC, short2(16 * TNF, rows));
            }
        }
    }
