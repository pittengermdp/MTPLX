
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];
  const uint32_t fused_m = params[3];
  const uint32_t padded_m = params[4];
  const uint32_t t_cap = params[6];
  const uint32_t kv_len = min(params[5], t_cap);
  const uint32_t num_splits = params[7];
  const uint32_t causal = params[9];
  const int32_t anchor_pos = int32_t(params[10]);
  const float scale_log2 = as_type<float>(params[11]);

  const uint32_t m_tile = threadgroup_position_in_grid.x * 64u;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t split_idx = threadgroup_position_in_grid.z;
  if (m_tile >= fused_m || kv_head >= Hkv || split_idx >= num_splits) {
    return;
  }

  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t m_valid = min(64u, fused_m - m_tile);
  const uint64_t q_sc_base = uint64_t(kv_head) * uint64_t(padded_m);
  const uint64_t kv_sc_base = uint64_t(kv_head) * uint64_t(t_cap);
  const device int8_t* q_tile_ptr = q_i8 + (q_sc_base + uint64_t(m_tile)) * 256u;
  auto k_head_ptr = k_i8 + kv_sc_base * 256u;
  auto v_head_ptr = v_i8 + kv_sc_base * 256u;

  uint32_t active_end = kv_len;
  if (causal != 0u) {
    const uint32_t last_q_row = (m_tile + m_valid - 1u) / gqa;
    const int64_t tile_end = int64_t(anchor_pos) + int64_t(last_q_row) + 1;
    active_end = (tile_end <= 0) ? 0u : uint32_t(min(int64_t(kv_len), tile_end));
  }
  uint32_t chunk_tokens = params[8];
  if (chunk_tokens == 0u) {
    const uint32_t total_kv_tiles = (active_end > 0u) ? (((active_end - 1u) >> 5u) + 1u) : 0u;
    const uint32_t dyn_tps = (total_kv_tiles > 0u) ? ((total_kv_tiles + num_splits - 1u) / num_splits) : 1u;
    chunk_tokens = dyn_tps << 5u;
  }
  const uint32_t split_start = split_idx * chunk_tokens;
  const uint32_t eff_end = min(split_start + chunk_tokens, active_end);
  const uint32_t num_tiles = (eff_end > split_start) ? ((eff_end - split_start + 31u) >> 5u) : 0u;
  if (num_tiles == 0u) {
    
    for (uint32_t idx = tid; idx < m_valid * 256u; idx += 256u) {
      const uint32_t r = idx / 256u;
      const uint32_t col = idx - r * 256u;
      const uint32_t gr = m_tile + r;
      const uint32_t qr = gr / gqa;
      const uint32_t g = gr - qr * gqa;
      const uint32_t qh = kv_head * gqa + g;
      const float qs_check = q_sc[q_sc_base + gr];
      const float oval = mtplx::is_nan_f32(qs_check) ? mtplx::quiet_nan_f32() : 0.0f;
      const uint32_t hq_tot = Hkv * gqa;
      const mtplx_io_t aval = mtplx_io_t(oval);
      const size_t goff = size_t(qr) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]) + size_t(col) * size_t(gate_strides[3]);
      const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]);
      out[(uint64_t(qr) * uint64_t(hq_tot) + uint64_t(qh)) * 256u + col] = mtplx_io_t(float(aval) * float(sig));
    }
    return;
  }

  struct alignas(16) AttendTgMem {
    int8_t k_stage[8192];
    int8_t v_stage[8192];
    union {
      float scores[2048];
      half probs_padded[4096];
    } sp;
    float q_sc_scaled[64];
    float k_sc[32];
    float v_sc[32];
    float row_m[64];
    float row_l[64];
    float row_alpha[64];
    int32_t key_pos[32];
    uint8_t row_nan[64];
  };
  static_assert(sizeof(AttendTgMem) == 26048u, "AttendTgMem byte budget drift");
  static_assert(sizeof(AttendTgMem) <= 28672u, "AttendTgMem exceeded 28 KiB ceiling");
  threadgroup AttendTgMem tg;

  const uint32_t sm_row = tid >> 2u;
  const uint32_t sm_sub = tid & 3u;
  const uint32_t sm_q_row = (sm_row < m_valid) ? ((m_tile + sm_row) / gqa) : 0u;
  const int32_t my_max_k = anchor_pos + int32_t(sm_q_row);

  float my_m = -3.402823466e+38f;
  float my_l = 0.0f;
  uint32_t my_nan = 0u;
  if (sm_row < m_valid) {
    const float qs_raw = q_sc[q_sc_base + uint64_t(m_tile + sm_row)];
    if (mtplx::is_nan_f32(qs_raw)) {
      my_nan = 1u;
    }
    if (sm_sub == 0u) {
      tg.q_sc_scaled[sm_row] = (my_nan == 0u) ? (qs_raw * scale_log2) : 0.0f;
    }
  } else if (sm_sub == 0u) {
    tg.q_sc_scaled[sm_row] = 0.0f;
  }

  const uint32_t ld_tok0 = tid >> 4u;
  const uint32_t ld_col16 = (tid & 15u) << 4u;

#if MTPLX_HAS_METAL4_MPP
  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t qk_sg_m = sg >> 1u;
  const uint32_t qk_sg_n = sg & 1u;
  const uint32_t qk_m_base = qk_sg_m * 16u;
  const uint32_t qk_n_base = qk_sg_n * 16u;

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32,
      false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> mm_qk;
  auto tQ = tensor<device int8_t, extents<int, 256, 16>, tensor_inline>(
      const_cast<device int8_t*>(q_tile_ptr + uint64_t(qk_m_base) * 256u),
      extents<int, 256, 16>());
  auto tK = tensor<threadgroup int8_t, extents<int, 256, 16>, tensor_inline>(
      &tg.k_stage[qk_n_base * 256u],
      extents<int, 256, 16>());
  auto sQ_proto = tQ.slice<32, 16>(0, 0);
  auto sK_proto = tK.slice<32, 16>(0, 0);
  auto ct_qk = mm_qk.get_destination_cooperative_tensor<
      decltype(sQ_proto), decltype(sK_proto), int32_t>();

  const uint32_t pv_sg_m = sg >> 1u;
  const uint32_t pv_sg_d = sg & 1u;
  const uint32_t pv_m_base = pv_sg_m * 16u;
  const uint32_t pv_d_base = pv_sg_d * 128u;

  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false, false, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> mm_pv;
  auto tP_full = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(
      &tg.sp.probs_padded[pv_m_base * 64u],
      extents<int, 64, 16>());
  auto tP = tP_full.slice<32, 16>(0, 0);
  auto tV_full = tensor<threadgroup int8_t, extents<int, 256, 32>, tensor_inline>(
      &tg.v_stage[0],
      extents<int, 256, 32>());
  auto sV0 = tV_full.slice<32, 32>(int(pv_d_base + 0u), 0);
  auto sV1 = tV_full.slice<32, 32>(int(pv_d_base + 32u), 0);
  auto sV2 = tV_full.slice<32, 32>(int(pv_d_base + 64u), 0);
  auto sV3 = tV_full.slice<32, 32>(int(pv_d_base + 96u), 0);
  auto ct_o0 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
  auto ct_o1 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
  auto ct_o2 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
  auto ct_o3 = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(sV0), float>();
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
    if (ct_o0.is_valid_element(i)) {
      ct_o0[i] = 0.0f; ct_o1[i] = 0.0f; ct_o2[i] = 0.0f; ct_o3[i] = 0.0f;
    }
  }
#else
  const uint32_t fb_d = tid;
  const uint32_t fb_row_base = 0u;
  float o_fb[64];
  #pragma unroll
  for (uint32_t ri = 0u; ri < 64u; ++ri) {
    o_fb[ri] = 0.0f;
  }
#endif

  // Prologue load: tile 0 keys + k_sc into tg.k_stage.
  {
    uint4 k0_reg[2];
    { const uint32_t c_idx = split_start + ld_tok0;
      const int32_t ph = (c_idx < eff_end) ? int32_t(c_idx) : -1;
      k0_reg[0] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = split_start + (ld_tok0 + 16u);
      const int32_t ph = (c_idx < eff_end) ? int32_t(c_idx) : -1;
      k0_reg[1] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[ld_tok0 * 256u + ld_col16]) = k0_reg[0];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 16u) * 256u + ld_col16]) = k0_reg[1];
    if (tid < 32u) {
      const uint32_t c0 = split_start + tid;
      const int32_t ph0 = (c0 < eff_end) ? int32_t(c0) : -1;
      tg.k_sc[tid] = (ph0 >= 0) ? k_sc[kv_sc_base + uint64_t(ph0)] : 0.0f;
    }
  }

  for (uint32_t ti = 0u; ti < num_tiles; ++ti) {
    const uint32_t t0 = split_start + (ti << 5u);

    // Barrier 1 of 3: publish K[ti] & k_sc[ti] (and wait for PV[ti-1] reads).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: prefetch V[ti] into registers while computing QK[ti].
    uint4 v_reg[2];
    { const uint32_t c_idx = t0 + ld_tok0;
      const int32_t ph = (c_idx < eff_end) ? int32_t(c_idx) : -1;
      v_reg[0] = (ph >= 0) ? mtplx_load_u4_kv(v_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t0 + (ld_tok0 + 16u);
      const int32_t ph = (c_idx < eff_end) ? int32_t(c_idx) : -1;
      v_reg[1] = (ph >= 0) ? mtplx_load_u4_kv(v_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    int32_t ph_cur = -1;
    float vs_cur = 0.0f;
    if (tid < 32u) {
      const uint32_t cc = t0 + tid;
      ph_cur = (cc < eff_end) ? int32_t(cc) : -1;
      vs_cur = (ph_cur >= 0) ? v_sc[kv_sc_base + uint64_t(ph_cur)] : 0.0f;
    }

#if MTPLX_HAS_METAL4_MPP
    #pragma unroll
    for (uint16_t i = 0u; i < ct_qk.get_capacity(); ++i) {
      if (ct_qk.is_valid_element(i)) {
        ct_qk[i] = 0;
      }
    }
    #pragma unroll
    for (int d0 = 0; d0 < 256; d0 += 32) {
      auto sQ = tQ.slice<32, 16>(d0, 0);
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
#else
    for (uint32_t idx = tid; idx < 2048u; idx += 256u) {
      const uint32_t r = idx >> 5u;
      const uint32_t t = idx & 31u;
      if (r < m_valid) {
        const float ks = tg.k_sc[t];
        if (mtplx::is_nan_f32(ks)) {
          tg.sp.scores[idx] = mtplx::quiet_nan_f32();
        } else {
          const device vec<int8_t, 4>* qp =
              reinterpret_cast<const device vec<int8_t, 4>*>(q_tile_ptr + uint64_t(r) * 256u);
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
    *reinterpret_cast<threadgroup uint4*>(&tg.v_stage[(ld_tok0 + 16u) * 256u + ld_col16]) = v_reg[1];
    if (tid < 32u) {
      tg.v_sc[tid] = vs_cur;
      tg.key_pos[tid] = ph_cur;
    }

    // Barrier 2 of 3: publish scores[ti], V[ti], v_sc[ti], key_pos[ti].
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: 1:1 online base-2 softmax with lazy rescale + V-scale fusion.
    float sv[8];
    float vsv[8];
    bool vis[8];
    float tmax = -3.402823466e+38f;
    float tvmax = 0.0f;
    uint32_t tile_vis = 0u;
    uint32_t tile_nan = my_nan;
    const uint32_t sm_t_base = sm_sub * 8u;

    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
      const uint32_t t = sm_t_base + e;
      const int32_t kp = tg.key_pos[t];
      const bool v_ok = (sm_row < m_valid) && (kp >= 0) && (uint32_t(kp) < kv_len) && ((causal == 0u) || (kp <= my_max_k));
      vis[e] = v_ok;
      const float s_val = tg.sp.scores[sm_row * 32u + t];
      const float vs_val = tg.v_sc[t];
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
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(1)));
    tvmax = max(tvmax, simd_shuffle_xor(tvmax, ushort(2)));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(1));
    tile_vis |= simd_shuffle_xor(tile_vis, ushort(2));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(1));
    tile_nan |= simd_shuffle_xor(tile_nan, ushort(2));

    float alpha = 1.0f;
    float pv_out[8];
    if (tile_nan != 0u) {
      my_nan = 1u;
      #pragma unroll
      for (uint32_t e = 0u; e < 8u; ++e) {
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
      for (uint32_t e = 0u; e < 8u; ++e) {
        const float diff = sv[e] - my_m;
        const float p = (vis[e] && (diff > -126.0f)) ? fast::exp2(diff) : 0.0f;
        tsum += p;
        pv_out[e] = (p != 0.0f) ? (p * vsv[e]) : 0.0f;
      }
      tsum += simd_shuffle_xor(tsum, ushort(1));
    tsum += simd_shuffle_xor(tsum, ushort(2));
      my_l = fma(alpha, my_l, tsum);
    } else {
      #pragma unroll
      for (uint32_t e = 0u; e < 8u; ++e) {
        pv_out[e] = 0.0f;
      }
    }

    // Disjoint 128 B row slots allow safe intra-simdgroup scores -> probs reuse.
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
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
    uint4 kn_reg[2];
    float ks_next = 0.0f;
    if (has_next) {
      uint4 kn_tmp[2];
    { const uint32_t c_idx = t_next + ld_tok0;
      const int32_t ph = (c_idx < eff_end) ? int32_t(c_idx) : -1;
      kn_tmp[0] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
    { const uint32_t c_idx = t_next + (ld_tok0 + 16u);
      const int32_t ph = (c_idx < eff_end) ? int32_t(c_idx) : -1;
      kn_tmp[1] = (ph >= 0) ? mtplx_load_u4_kv(k_head_ptr, uint64_t(ph) * 256u + ld_col16) : uint4(0u); }
      #pragma unroll
      for (uint32_t p = 0u; p < 2u; ++p) {
        kn_reg[p] = kn_tmp[p];
      }
      if (tid < 32u) {
        const uint32_t cn = t_next + tid;
        const int32_t phn = (cn < eff_end) ? int32_t(cn) : -1;
        ks_next = (phn >= 0) ? k_sc[kv_sc_base + uint64_t(phn)] : 0.0f;
      }
    }

#if MTPLX_HAS_METAL4_MPP
    bool any_rescale = false;
    #pragma unroll
    for (uint32_t rr = 0u; rr < 16u; ++rr) {
      if (tg.row_alpha[pv_m_base + rr] != 1.0f) {
        any_rescale = true;
      }
    }
    if (any_rescale) {
      #pragma unroll
      for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
        if (ct_o0.is_valid_element(i)) {
          const auto coord = ct_o0.get_multidimensional_index(i);
          const float a = tg.row_alpha[pv_m_base + uint32_t(coord[1])];
          ct_o0[i] *= a; ct_o1[i] *= a; ct_o2[i] *= a; ct_o3[i] *= a;
        }
      }
    }
    mm_pv.run(tP, sV0, ct_o0);
    mm_pv.run(tP, sV1, ct_o1);
    mm_pv.run(tP, sV2, ct_o2);
    mm_pv.run(tP, sV3, ct_o3);
#else
    for (uint32_t ri = 0u; ri < 64u; ++ri) {
      const uint32_t r = fb_row_base + ri;
      const float a = tg.row_alpha[r];
      if (a != 1.0f) {
        o_fb[ri] *= a;
      }
      if (r < m_valid) {
        float acc_v = o_fb[ri];
        const threadgroup half* pr = &tg.sp.probs_padded[r * 64u];
        for (uint32_t t = 0u; t < 32u; ++t) {
          acc_v = fma(float(pr[t]), float(tg.v_stage[t * 256u + fb_d]), acc_v);
        }
        o_fb[ri] = acc_v;
      }
    }
#endif

    if (has_next) {
      *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[ld_tok0 * 256u + ld_col16]) = kn_reg[0];
    *reinterpret_cast<threadgroup uint4*>(&tg.k_stage[(ld_tok0 + 16u) * 256u + ld_col16]) = kn_reg[1];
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
  
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
    if (ct_o0.is_valid_element(i)) {
      const auto coord = ct_o0.get_multidimensional_index(i);
      const uint32_t r = pv_m_base + uint32_t(coord[1]);
      if (r < m_valid) {
        const uint32_t col = uint32_t(coord[0]);
        const uint32_t gr = m_tile + r;
        const uint32_t qr = gr / gqa;
        const uint32_t g = gr - qr * gqa;
        const uint32_t qh = kv_head * gqa + g;
        const uint64_t out_row_off = (uint64_t(qr) * uint64_t(Hkv * gqa) + uint64_t(qh)) * 256u;
        const size_t g_row_off = size_t(qr) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]);
        const bool r_nan = (tg.row_nan[r] != 0u);
        const float r_l = tg.row_l[r];
        const float inv_l = (r_l > 0.0f) ? (1.0f / r_l) : 0.0f;
        { const uint32_t dc = pv_d_base + 0u + col;
          const mtplx_io_t aval = mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o0[i] * inv_l) : 0.0f));
          const mtplx_io_t sig = mtplx_exact_sigmoid(gate[g_row_off + size_t(dc) * size_t(gate_strides[3])]);
          out[out_row_off + dc] = mtplx_io_t(float(aval) * float(sig)); }
        { const uint32_t dc = pv_d_base + 32u + col;
          const mtplx_io_t aval = mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o1[i] * inv_l) : 0.0f));
          const mtplx_io_t sig = mtplx_exact_sigmoid(gate[g_row_off + size_t(dc) * size_t(gate_strides[3])]);
          out[out_row_off + dc] = mtplx_io_t(float(aval) * float(sig)); }
        { const uint32_t dc = pv_d_base + 64u + col;
          const mtplx_io_t aval = mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o2[i] * inv_l) : 0.0f));
          const mtplx_io_t sig = mtplx_exact_sigmoid(gate[g_row_off + size_t(dc) * size_t(gate_strides[3])]);
          out[out_row_off + dc] = mtplx_io_t(float(aval) * float(sig)); }
        { const uint32_t dc = pv_d_base + 96u + col;
          const mtplx_io_t aval = mtplx_io_t(r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (ct_o3[i] * inv_l) : 0.0f));
          const mtplx_io_t sig = mtplx_exact_sigmoid(gate[g_row_off + size_t(dc) * size_t(gate_strides[3])]);
          out[out_row_off + dc] = mtplx_io_t(float(aval) * float(sig)); }
      }
    }
  }
#else
  
  for (uint32_t ri = 0u; ri < 64u; ++ri) {
    const uint32_t r = fb_row_base + ri;
    if (r < m_valid) {
      const uint32_t gr = m_tile + r;
      const uint32_t qr = gr / gqa;
      const uint32_t g = gr - qr * gqa;
      const uint32_t qh = kv_head * gqa + g;
      const bool r_nan = (tg.row_nan[r] != 0u);
      const float r_l = tg.row_l[r];
      const float oval = r_nan ? mtplx::quiet_nan_f32() : ((r_l > 0.0f) ? (o_fb[ri] / r_l) : 0.0f);
      const mtplx_io_t aval = mtplx_io_t(oval);
      const size_t goff = size_t(qr) * size_t(gate_strides[1]) + size_t(qh) * size_t(gate_strides[2]) + size_t(fb_d) * size_t(gate_strides[3]);
      const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]);
      out[(uint64_t(qr) * uint64_t(Hkv * gqa) + uint64_t(qh)) * 256u + fb_d] = mtplx_io_t(float(aval) * float(sig));
    }
  }
#endif
