
    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint g = threadgroup_position_in_grid.x;
    const uint batch = threadgroup_position_in_grid.y;

    const int rows = int(idx_buf_shape[1]);
    const int k_len = int(idx_buf_shape[2]);
    const int pos_start = int(params[0]);
    const int cap = int(params[2]);
    const int max_out = int(params[3]);

    const int r0 = int(g) * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < rows);
    const int comp0 = (pos_start + r0 + 1) / 4;
    const int comp1 = has_r1 ? ((pos_start + r1 + 1) / 4) : 0;

    threadgroup uint tg_a[514];
    threadgroup uint tg_b[514];
    threadgroup ushort tg_dpre[514];
    threadgroup uint tg_sg_tot[4];

    const size_t id_b = size_t(batch) * size_t(idx_buf_strides[0]);
    const size_t ok_b = size_t(batch) * size_t(idx_valid_strides[0]);
    const size_t id_s1 = size_t(idx_buf_strides[1]);
    const size_t id_s2 = size_t(idx_buf_strides[2]);
    const size_t ok_s1 = size_t(idx_valid_strides[1]);
    const size_t ok_s2 = size_t(idx_valid_strides[2]);
    const size_t id0 = id_b + size_t(r0) * id_s1;
    const size_t ok0 = ok_b + size_t(r0) * ok_s1;
    const size_t id1 = id_b + size_t(has_r1 ? r1 : r0) * id_s1;
    const size_t ok1 = ok_b + size_t(has_r1 ? r1 : r0) * ok_s1;

    const uint run_k = uint((k_len + 127) / 128);
    const uint ks0 = tid * run_k;
    const uint ks1 = metal::min(uint(k_len), ks0 + run_k);

    uint av[5];
    uint ac = 0u;
    for (uint s = ks0; s < ks1; ++s) {
        if (bool(idx_valid[ok0 + size_t(s) * ok_s2])) {
            const int v = int(idx_buf[id0 + size_t(s) * id_s2]);
            if (v >= 0 && v < comp0 && v * 4 < cap) {
                av[ac++] = (uint(v) << 8u) | 1u;
            }
        }
    }
    const uint aex = simd_prefix_exclusive_sum(ac);
    const uint ass = simd_sum(ac);
    if (lane == 0u) tg_sg_tot[sg] = ass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint aoff = aex;
    uint LA = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) aoff += tg_sg_tot[s];
        LA += tg_sg_tot[s];
    }
    for (uint i = 0u; i < ac; ++i) tg_a[aoff + i] = av[i];

    uint bv[5];
    uint bc = 0u;
    if (has_r1) {
        for (uint s = ks0; s < ks1; ++s) {
            if (bool(idx_valid[ok1 + size_t(s) * ok_s2])) {
                const int v = int(idx_buf[id1 + size_t(s) * id_s2]);
                if (v >= 0 && v < comp1 && v * 4 < cap) {
                    bv[bc++] = (uint(v) << 8u) | 2u;
                }
            }
        }
    }
    const uint bex = simd_prefix_exclusive_sum(bc);
    const uint bss = simd_sum(bc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) tg_sg_tot[sg] = bss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint boff = bex;
    uint LB = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) boff += tg_sg_tot[s];
        LB += tg_sg_tot[s];
    }
    for (uint i = 0u; i < bc; ++i) tg_b[boff + i] = bv[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint run_b = (LB + 127u) / 128u;
    const uint jb0 = tid * run_b;
    const uint jb1 = metal::min(LB, jb0 + run_b);
    ushort saved_lo[5];
    uint dmask = 0u;
    uint ldups = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint bid_b = tg_b[j] >> 8u;
        uint lo = 0u;
        uint hi = LA;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if ((tg_a[mid] >> 8u) < bid_b) lo = mid + 1u; else hi = mid;
        }
        saved_lo[j - jb0] = ushort(lo);
        if (lo < LA && (tg_a[lo] >> 8u) == bid_b) {
            dmask |= (1u << (j - jb0));
            ldups += 1u;
        }
    }
    const uint dex = simd_prefix_exclusive_sum(ldups);
    const uint dss = simd_sum(ldups);
    if (lane == 0u) tg_sg_tot[sg] = dss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dbase = dex;
    uint tot_dups = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) dbase += tg_sg_tot[s];
        tot_dups += tg_sg_tot[s];
    }
    uint drun = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint oj = j - jb0;
        tg_dpre[j] = ushort(dbase + drun);
        if (((dmask >> oj) & 1u) != 0u) {
            tg_a[saved_lo[oj]] |= 2u;
            drun += 1u;
        }
    }
    const size_t n_groups = size_t((rows + 1) / 2);
    const size_t g_flat = size_t(batch) * n_groups + size_t(g);
    if (tid == 0u) {
        tg_dpre[LB] = ushort(tot_dups);
        out_counts[g_flat] = metal::min(int(LA + LB - tot_dups), max_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t ob = g_flat * size_t(max_out);
    for (uint i = tid; i < LA; i += 128u) {
        const uint ai = tg_a[i];
        const uint bid_a = ai >> 8u;
        uint lo = 0u;
        uint hi = LB;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if ((tg_b[mid] >> 8u) < bid_a) lo = mid + 1u; else hi = mid;
        }
        const uint dst = i + lo - uint(tg_dpre[lo]);
        if (int(dst) < max_out) out_entries[ob + size_t(dst)] = ai;
    }
    for (uint j = jb0; j < jb1; ++j) {
        if (((dmask >> (j - jb0)) & 1u) == 0u) {
            const uint dst = j - uint(tg_dpre[j]) + uint(saved_lo[j - jb0]);
            if (int(dst) < max_out) out_entries[ob + size_t(dst)] = tg_b[j];
        }
    }
