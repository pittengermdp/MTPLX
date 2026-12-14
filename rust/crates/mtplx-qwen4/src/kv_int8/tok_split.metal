
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];
  const uint32_t q_len = params[2];
  const uint32_t fused_m = params[3];
  const uint32_t t_cap = params[6];
  const uint32_t kv_len = min(params[5], t_cap);
  const uint32_t num_splits = params[7];
  const float scale_log2 = as_type<float>(params[11]);
  const uint32_t k_sel = params[12];

  const uint32_t q_row = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  if (q_row >= q_len || kv_head >= Hkv || split_idx >= num_splits) {
    return;
  }

  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t m_tile = q_row * gqa;
  const uint64_t kv_sc_base = uint64_t(kv_head) * uint64_t(t_cap);
  auto k_head_ptr = k_i8 + kv_sc_base * 256u;
  auto v_head_ptr = v_i8 + kv_sc_base * 256u;
  const size_t idx_s1 = size_t(tok_idx_strides[1]);
  const size_t ok_s1 = size_t(tok_ok_strides[1]);
  auto tok_idx_row = tok_idx + size_t(q_row) * size_t(tok_idx_strides[0]);
  auto tok_ok_row = tok_ok + size_t(q_row) * size_t(tok_ok_strides[0]);

  uint32_t chunk_tokens = params[8];
  if (chunk_tokens == 0u) {
    const uint32_t total_kv_tiles = (k_sel > 0u) ? (((k_sel - 1u) >> 5u) + 1u) : 0u;
    const uint32_t dyn_tps = (total_kv_tiles > 0u) ? ((total_kv_tiles + num_splits - 1u) / num_splits) : 1u;
    chunk_tokens = dyn_tps << 5u;
  }
  const uint32_t split_start = split_idx * chunk_tokens;
  const uint32_t eff_end = (kv_len == 0u) ? 0u : min(split_start + chunk_tokens, k_sel);
  const uint32_t num_tiles = (eff_end > split_start) ? ((eff_end - split_start + 31u) >> 5u) : 0u;
  if (num_tiles == 0u) {
    
    const uint32_t e_sg = simdgroup_index_in_threadgroup;
    const uint32_t e_lane = thread_index_in_simdgroup;
    for (uint32_t g = e_sg; g < gqa; g += 4u) {
      const uint32_t qh = kv_head * gqa + g;
      const size_t qb = size_t(qh) * size_t(q_in_strides[1]) + size_t(q_row) * size_t(q_in_strides[2]);
      const size_t qds = size_t(q_in_strides[3]);
      uint32_t lnan = 0u;
      #pragma unroll
      for (uint32_t ch = 0u; ch < 2u; ++ch) {
        const vec<mtplx_io_t, 4> qv =
            mtplx_load_vec_strided<mtplx_io_t, 4>(q_in, qb, e_lane * 8u + ch * 4u, qds);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
          if (!mtplx::is_finite_f32(float(qv[i]))) { lnan = 1u; }
        }
      }
      const bool bad = (simd_or(lnan) != 0u);
      if (e_lane == 0u) {
        const uint32_t gr = m_tile + g;
        const uint64_t ml_off =
            (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
        if (bad) {
          part_m[ml_off] = mtplx::quiet_nan_f32();
          part_l[ml_off] = mtplx::quiet_nan_f32();
        } else {
          part_m[ml_off] = -3.402823466e+38f;
          part_l[ml_off] = 0.0f;
        }
      }
    }
    return;
  }

  struct alignas(16) TokAttendTgMem {
    int8_t q_stage[4096];
    int8_t k_stage[8192];
    int8_t v_stage[8192];
    union {
      float scores[512];
      half probs_padded[1024];
    } sp;
    float q_sc_scaled[16];
    float k_sc[32];
    float v_sc[32];
    float row_m[16];
    float row_l[16];
    float row_alpha[16];
    int32_t key_pos[32];
    uint8_t row_nan[16];
  };
  static_assert(sizeof(TokAttendTgMem) == 23184u, "TokAttendTgMem byte budget drift");
  static_assert(sizeof(TokAttendTgMem) <= 28672u, "TokAttendTgMem exceeded 28 KiB ceiling");
  threadgroup TokAttendTgMem tg;

  const uint32_t sm_row = tid >> 3u;
  const uint32_t sm_sub = tid & 7u;
  const bool row_active = (sm_row < gqa);

  float my_m = -3.402823466e+38f;
  float my_l = 0.0f;
  uint32_t my_nan = 0u;
  {
    const uint32_t q_sg = simdgroup_index_in_threadgroup;
    const uint32_t q_lane = thread_index_in_simdgroup;
    const uint32_t d0 = q_lane * 8u;
    for (uint32_t qr_h = q_sg; qr_h < 16u; qr_h += 4u) {
      if (qr_h < gqa) {
        const uint32_t qh = kv_head * gqa + qr_h;
        const size_t qb = size_t(qh) * size_t(q_in_strides[1]) + size_t(q_row) * size_t(q_in_strides[2]);
        const size_t qds = size_t(q_in_strides[3]);
        float vals[8];
        float lmax = 0.0f;
        uint32_t lnan = 0u;
        #pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
          const vec<mtplx_io_t, 4> raw =
              mtplx_load_vec_strided<mtplx_io_t, 4>(q_in, qb, d0 + ch * 4u, qds);
          #pragma unroll
          for (uint32_t i = 0u; i < 4u; ++i) {
            const float fv = float(raw[i]);
            vals[ch * 4u + i] = fv;
            if (!mtplx::is_finite_f32(fv)) {
              lnan = 1u;
            } else {
              lmax = max(lmax, fabs(fv));
            }
          }
        }
        const float amax = simd_max(lmax);
        const uint32_t any_nan = simd_or(lnan);
        const bool bad = (any_nan != 0u) || !mtplx::is_finite_f32(amax);
        const bool nonzero = (!bad) && (amax > 0.0f);
        const float sc = bad ? mtplx::quiet_nan_f32() : (nonzero ? (amax * (1.0f / 127.0f)) : 0.0f);
        const float inv = nonzero ? (127.0f / amax) : 0.0f;
        const bool use_div = nonzero && !mtplx::is_finite_f32(inv);
        #pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
          vec<int8_t, 4> qvec = vec<int8_t, 4>(int8_t(0));
          if (nonzero) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
              const float ev = vals[ch * 4u + i];
              const float scaled = use_div ? (ev / sc) : (ev * inv);
              qvec[i] = int8_t(clamp(int32_t(rint(scaled)), -127, 127));
            }
          }
          *reinterpret_cast<threadgroup vec<int8_t, 4>*>(&tg.q_stage[qr_h * 256u + d0 + ch * 4u]) = qvec;
        }
        if (q_lane == 0u) {
          tg.q_sc_scaled[qr_h] = bad ? 0.0f : (sc * scale_log2);
          tg.row_nan[qr_h] = bad ? uint8_t(1u) : uint8_t(0u);
        }
      } else {
        #pragma unroll
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
          *reinterpret_cast<threadgroup vec<int8_t, 4>*>(&tg.q_stage[qr_h * 256u + d0 + ch * 4u]) =
              vec<int8_t, 4>(int8_t(0));
        }
        if (q_lane == 0u) {
          tg.q_sc_scaled[qr_h] = 0.0f;
          tg.row_nan[qr_h] = uint8_t(0u);
        }
      }
    }
  }

  const uint32_t ld_tok0 = tid >> 4u;
  const uint32_t ld_col16 = (tid & 15u) << 4u;

#if MTPLX_HAS_METAL4_MPP
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t qk_sg_m = sg >> 1u;
  const uint32_t qk_sg_n = sg & 1u;
  const uint32_t qk_m_base = qk_sg_m * 8u;
  const uint32_t qk_n_base = qk_sg_n * 16u;

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      8, 16, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> mm_qk;
  auto tQ = tensor<threadgroup int8_t, extents<int, 256, 8>, tensor_inline>(
      &tg.q_stage[qk_m_base * 256u],
      extents<int, 256, 8>());
  auto tK = tensor<threadgroup int8_t, extents<int, 256, 16>, tensor_inline>(
      &tg.k_stage[qk_n_base * 256u],
      extents<int, 256, 16>());
  auto sQ_proto = tQ.slice<32, 8>(0, 0);
  auto sK_proto = tK.slice<32, 16>(0, 0);
  auto ct_qk = mm_qk.get_destination_cooperative_tensor<
      decltype(sQ_proto), decltype(sK_proto), int32_t>();

  const uint32_t pv_d_base = sg * 64u;
  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, false, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> mm_pv;
  auto tP_full = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(
      &tg.sp.probs_padded[0],
      extents<int, 64, 16>());
  auto tP = tP_full.slice<32, 16>(0, 0);
  auto tV_full = tensor<threadgroup int8_t, extents<int, 256, 32>, tensor_inline>(
      &tg.v_stage[0],
      extents<int, 256, 32>());
  auto sV0 = tV_full.slice<32, 32>(int(pv_d_base + 0u), 0);
  auto sV1 = tV_full.slice<32, 32>(int(pv_d_base + 32u), 0);
  auto ct_o0 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
  auto ct_o1 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
    if (ct_o0.is_valid_element(i)) {
      ct_o0[i] = 0.0f; ct_o1[i] = 0.0f;
    }
  }
#else
  float o_fb[32];
  #pragma unroll
  for (uint32_t i = 0u; i < 32u; ++i) {
    o_fb[i] = 0.0f;
  }
#endif

  // Prologue load: tile 0 keys + k_sc into tg.k_stage.
  {
    uint4 k0_reg[4];
    { const uint32_t c_idx = split_start + ld_tok0;
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      k0_reg[0] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = split_start + (ld_tok0 + 8u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      k0_reg[1] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = split_start + (ld_tok0 + 16u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      k0_reg[2] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = split_start + (ld_tok0 + 24u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      k0_reg[3] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[ld_tok0 * 256u + ld_col16]) = k0_reg[0];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 8u) * 256u + ld_col16]) = k0_reg[1];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 16u) * 256u + ld_col16]) = k0_reg[2];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 24u) * 256u + ld_col16]) = k0_reg[3];
    if (tid < 32u) {
      const uint32_t c0 = split_start + tid;
      const int32_t ph0 = mtplx_resolve_row_tok_strided(c0, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      tg.k_sc[tid] = (ph0 >= 0) ? k_sc[kv_sc_base + uint64_t(ph0)] : 0.0f;
    }
  }

  for (uint32_t ti = 0u; ti < num_tiles; ++ti) {
    const uint32_t t0 = split_start + (ti << 5u);

    // Barrier 1 of 3: publish K[ti] & k_sc[ti] (and wait for PV[ti-1] reads).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: prefetch V[ti] into registers while computing QK[ti].
    uint4 v_reg[4];
    { const uint32_t c_idx = t0 + ld_tok0;
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      v_reg[0] = (ph >= 0) ? mtplx_load_u4_kv(v_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t0 + (ld_tok0 + 8u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      v_reg[1] = (ph >= 0) ? mtplx_load_u4_kv(v_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t0 + (ld_tok0 + 16u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      v_reg[2] = (ph >= 0) ? mtplx_load_u4_kv(v_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t0 + (ld_tok0 + 24u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      v_reg[3] = (ph >= 0) ? mtplx_load_u4_kv(v_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    int32_t ph_cur = -1;
    float vs_cur = 0.0f;
    if (tid < 32u) {
      const uint32_t cc = t0 + tid;
      ph_cur = mtplx_resolve_row_tok_strided(cc, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      vs_cur = (ph_cur >= 0) ? v_sc[kv_sc_base + uint64_t(ph_cur)] : 0.0f;
    }

#if MTPLX_HAS_METAL4_MPP
    if (qk_m_base < gqa) {
      #pragma unroll
      for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {
        if (ct_qk.is_valid_element(i)) {
          ct_qk[i] = 0;
        }
      }
      #pragma unroll
      for (int d0 = 0; d0 < 256; d0 += 32) {
        auto sQ = tQ.slice<32, 8>(d0, 0);
        auto sK = tK.slice<32, 16>(d0, 0);
        mm_qk.run(sQ, sK, ct_qk);
      }
      #pragma unroll
      for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {
        if (ct_qk.is_valid_element(i)) {
          const auto coord = ct_qk.get_multidimensional_index(i);
          const uint32_t r = qk_m_base + uint32_t(coord[1]);
          const uint32_t t = qk_n_base + uint32_t(coord[0]);
          const float ks = tg.k_sc[t];
          tg.sp.scores[r * 32u + t] = mtplx::is_nan_f32(ks)
              ? mtplx::quiet_nan_f32()
              : (float(ct_qk[i]) * (tg.q_sc_scaled[r] * ks));
        }
      }
    }
#else
    for (uint32_t idx = tid; idx < 512u; idx += 128u) {
      const uint32_t r = idx >> 5u;
      const uint32_t t = idx & 31u;
      if (r < gqa) {
        const float ks = tg.k_sc[t];
        if (mtplx::is_nan_f32(ks)) {
          tg.sp.scores[idx] = mtplx::quiet_nan_f32();
        } else {
          const threadgroup vec<int8_t, 4>* qp =
              reinterpret_cast<const threadgroup vec<int8_t, 4>*>(&tg.q_stage[r * 256u]);
          const threadgroup vec<int8_t, 4>* kp =
              reinterpret_cast<const threadgroup vec<int8_t, 4>*>(&tg.k_stage[t * 256u]);
          int32_t acc_i32 = 0;
          for (uint32_t dd = 0u; dd < 64u; ++dd) {
            const vec<int8_t, 4> qv = qp[dd];
            const vec<int8_t, 4> kv = kp[dd];
            acc_i32 += int32_t(qv.x) * int32_t(kv.x)
                     + int32_t(qv.y) * int32_t(kv.y)
                     + int32_t(qv.z) * int32_t(kv.z)
                     + int32_t(qv.w) * int32_t(kv.w);
          }
          tg.sp.scores[idx] = float(acc_i32) * (tg.q_sc_scaled[r] * ks);
        }
      } else {
        tg.sp.scores[idx] = 0.0f;
      }
    }
#endif

    *reinterpret_cast<threadgroup uint4*>(&tg.v_stage[ld_tok0 * 256u + ld_col16]) = v_reg[0];
    *reinterpret_cast<threadgroup uint4*>(&tg.v_stage[(ld_tok0 + 8u) * 256u + ld_col16]) = v_reg[1];
    *reinterpret_cast<threadgroup uint4*>(&tg.v_stage[(ld_tok0 + 16u) * 256u + ld_col16]) = v_reg[2];
    *reinterpret_cast<threadgroup uint4*>(&tg.v_stage[(ld_tok0 + 24u) * 256u + ld_col16]) = v_reg[3];
    if (tid < 32u) {
      tg.v_sc[tid] = vs_cur;
      tg.key_pos[tid] = ph_cur;
    }

    // Barrier 2 of 3: publish scores[ti], V[ti], v_sc[ti], key_pos[ti].
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 1:1 online base-2 softmax with lazy rescale + V-scale fusion.
    float sv[4];
    float vsv[4];
    bool vis[4];
    float tmax = -3.402823466e+38f;
    float tvmax = 0.0f;
    uint32_t tile_vis = 0u;
    if (ti == 0u && row_active) { my_nan = uint32_t(tg.row_nan[sm_row]); }
    uint32_t tile_nan = my_nan;
    const uint32_t sm_t_base = sm_sub * 4u;

    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
      const uint32_t t = sm_t_base + e;
      const bool v_ok = row_active && (tg.key_pos[t] >= 0);
      vis[e] = v_ok;
      const float s_val = row_active ? tg.sp.scores[sm_row * 32u + t] : 0.0f;
      const float vs_val = row_active ? tg.v_sc[t] : 0.0f;
      sv[e] = s_val;
      vsv[e] = vs_val;
      if (v_ok) {
        tile_vis = 1u;
        if (mtplx::is_nan_f32(s_val) || mtplx::is_nan_f32(vs_val)) {
          tile_nan = 1u;
        } else {
          tmax = max(tmax, s_val);
          tvmax = max(tvmax, fabs(vs_val));
        }
      }
    }

    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(1)));
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(2)));
    tmax = max(tmax, simd_shuffle_xor(tmax, ushort(4)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(1)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(2)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(4)));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(4));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(4));

    float alpha = 1.0f;
    float pv_out[4];
    if (tile_nan != 0u) {
      my_nan = 1u;
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {
        pv_out[e] = 0.0f;
      }
    } else if (tile_vis != 0u) {
      if (my_l == 0.0f) {
        my_m = tmax;
        alpha = 1.0f;
      } else {
        const float delta = tmax - my_m;
        const bool pv_risk = (delta > 0.0f) && (tvmax > 64.0f) &&
            (fast::exp2(min(delta, 30.0f)) * tvmax > 16384.0f);
        if ((delta > 8.0f) || pv_risk) {
          const float m_diff = my_m - tmax;
          alpha = (m_diff > -126.0f) ? fast::exp2(m_diff) : 0.0f;
          my_m = tmax;
        }
      }
      float tsum = 0.0f;
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {
        const float diff = sv[e] - my_m;
        const float p = (vis[e] && (diff > -126.0f)) ? fast::exp2(diff) : 0.0f;
        tsum += p;
        pv_out[e] = (p != 0.0f) ? (p * vsv[e]) : 0.0f;
      }
      tsum += simd_shuffle_xor(tsum, ushort(1));
      tsum += simd_shuffle_xor(tsum, ushort(2));
      tsum += simd_shuffle_xor(tsum, ushort(4));
      my_l = fma(alpha, my_l, tsum);
    } else {
      #pragma unroll
      for (uint32_t e = 0u; e < 4u; ++e) {
        pv_out[e] = 0.0f;
      }
    }

    // Disjoint 128 B row slots allow safe intra-simdgroup scores -> probs reuse.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
      tg.sp.probs_padded[sm_row * 64u + sm_t_base + e] = half(pv_out[e]);
    }
    if (sm_sub == 0u) {
      tg.row_alpha[sm_row] = alpha;
    }

    // Barrier 3 of 3: publish probs[ti] & row_alpha[ti].
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: prefetch K[ti+1] into registers while accumulating PV[ti].
    const bool has_next = (ti + 1u) < num_tiles;
    const uint32_t t_next = t0 + 32u;
    uint4 kn_reg[4];
    float ks_next = 0.0f;
    if (has_next) {
      uint4 kn_tmp[4];
    { const uint32_t c_idx = t_next + ld_tok0;
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      kn_tmp[0] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t_next + (ld_tok0 + 8u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      kn_tmp[1] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t_next + (ld_tok0 + 16u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      kn_tmp[2] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t_next + (ld_tok0 + 24u);
      const int32_t ph = mtplx_resolve_row_tok_strided(c_idx, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
      kn_tmp[3] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
      #pragma unroll
      for (uint32_t p = 0u; p < 4u; ++p) {
        kn_reg[p] = kn_tmp[p];
      }
      if (tid < 32u) {
        const uint32_t cn = t_next + tid;
        const int32_t phn = mtplx_resolve_row_tok_strided(cn, eff_end, tok_idx_row, idx_s1, tok_ok_row, ok_s1, kv_len);
        ks_next = (phn >= 0) ? k_sc[kv_sc_base + uint64_t(phn)] : 0.0f;
      }
    }

#if MTPLX_HAS_METAL4_MPP
    bool any_rescale = false;
    #pragma unroll
    for (uint32_t rr = 0u; rr < 16u; ++rr) {
      if (tg.row_alpha[rr] != 1.0f) {
        any_rescale = true;
      }
    }
    if (any_rescale) {
      #pragma unroll
      for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
        if (ct_o0.is_valid_element(i)) {
          const auto coord = ct_o0.get_multidimensional_index(i);
          const float a = tg.row_alpha[uint32_t(coord[1])];
          ct_o0[i] *= a; ct_o1[i] *= a;
        }
      }
    }
    mm_pv.run(tP, sV0, ct_o0);
    mm_pv.run(tP, sV1, ct_o1);
#else
    for (uint32_t ri = 0u; ri < gqa; ++ri) {
      const float a = tg.row_alpha[ri];
      const threadgroup half* pr = &tg.sp.probs_padded[ri * 64u];
      #pragma unroll
      for (uint32_t dp = 0u; dp < 2u; ++dp) {
        float acc_v = (a != 1.0f) ? (o_fb[ri * 2u + dp] * a) : o_fb[ri * 2u + dp];
        const uint32_t col = tid + dp * 128u;
        for (uint32_t t = 0u; t < 32u; ++t) {
          acc_v = fma(float(pr[t]), float(tg.v_stage[t * 256u + col]), acc_v);
        }
        o_fb[ri * 2u + dp] = acc_v;
      }
    }
#endif

    if (has_next) {
      *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[ld_tok0 * 256u + ld_col16]) = kn_reg[0];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 8u) * 256u + ld_col16]) = kn_reg[1];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 16u) * 256u + ld_col16]) = kn_reg[2];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 24u) * 256u + ld_col16]) = kn_reg[3];
      if (tid < 32u) {
        tg.k_sc[tid] = ks_next;
      }
    }
  }

  if (sm_sub == 0u) {
    tg.row_m[sm_row] = my_m;
    tg.row_l[sm_row] = my_l;
    tg.row_nan[sm_row] = uint8_t(my_nan);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
  
  if (tid < gqa) {
    const uint32_t gr = m_tile + tid;
    const uint64_t ml_off =
        (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
    if (tg.row_nan[tid] != 0u) {
      part_m[ml_off] = mtplx::quiet_nan_f32();
      part_l[ml_off] = mtplx::quiet_nan_f32();
    } else if (tg.row_l[tid] > 0.0f) {
      part_m[ml_off] = tg.row_m[tid];
      part_l[ml_off] = tg.row_l[tid];
    } else {
      part_m[ml_off] = -3.402823466e+38f;
      part_l[ml_off] = 0.0f;
    }
  }
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
    if (ct_o0.is_valid_element(i)) {
      const auto coord = ct_o0.get_multidimensional_index(i);
      const uint32_t r = uint32_t(coord[1]);
      if (r < gqa && tg.row_nan[r] == 0u && tg.row_l[r] > 0.0f) {
        const uint32_t col = uint32_t(coord[0]);
        const uint32_t gr = m_tile + r;
        const uint64_t p_row_off =
            ((uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx)) * 256u;
        part_o[p_row_off + pv_d_base + 0u + col] = ct_o0[i];
        part_o[p_row_off + pv_d_base + 32u + col] = ct_o1[i];
      }
    }
  }
#else
  
  if (tid < gqa) {
    const uint32_t gr = m_tile + tid;
    const uint64_t ml_off =
        (uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx);
    if (tg.row_nan[tid] != 0u) {
      part_m[ml_off] = mtplx::quiet_nan_f32();
      part_l[ml_off] = mtplx::quiet_nan_f32();
    } else if (tg.row_l[tid] > 0.0f) {
      part_m[ml_off] = tg.row_m[tid];
      part_l[ml_off] = tg.row_l[tid];
    } else {
      part_m[ml_off] = -3.402823466e+38f;
      part_l[ml_off] = 0.0f;
    }
  }
  for (uint32_t ri = 0u; ri < gqa; ++ri) {
    if (tg.row_nan[ri] == 0u && tg.row_l[ri] > 0.0f) {
      const uint32_t gr = m_tile + ri;
      const uint64_t p_row_off =
          ((uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(gr)) * uint64_t(num_splits) + uint64_t(split_idx)) * 256u;
      #pragma unroll
      for (uint32_t dp = 0u; dp < 2u; ++dp) {
        part_o[p_row_off + tid + dp * 128u] = o_fb[ri * 2u + dp];
      }
    }
  }
#endif
