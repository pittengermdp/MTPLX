
    const MtplxSmodeW4A8Desc desc = *reinterpret_cast<const device MtplxSmodeW4A8Desc*>(desc_u32);
    const uint3 tgid = threadgroup_position_in_grid;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    
  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m_tile = tgid.y * kW4A8BM;
  const uint32_t n_tile = tgid.x * kW4A8BN;
  if (m_tile >= desc.M || n_tile >= desc.N || k_split >= split_k || desc.group_size == 0u) {
    return;
  }

  const uint32_t m_valid = min(kW4A8BM, desc.M - m_tile);
  const uint32_t n_valid = min(kW4A8BN, desc.N - n_tile);
  const uint32_t num_groups = desc.K / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * desc.group_size;
  const uint32_t k_end = g_end * desc.group_size;

  const uint32_t packed_k = (desc.K * desc.w_bits) >> 5;
  const bool xor_rec = (desc.xor_recentered != 0u);
  
  const float z_w = float(1u << (desc.w_bits - 1u));

  threadgroup W4A8TgStorage tg;

  const uint32_t sg_m = sg >> 1;  
  const uint32_t sg_n = sg & 1u;  

#if MTPLX_HAS_METAL4_MPP
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      false,
      true,
      false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup int8_t, extents<int, 32, 16>, tensor_inline>(
      &tg.a[sg_m * 16u * kW4A8BK], extents<int, 32, 16>());
  auto tW_sg = tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.w[sg_n * 32u * kW4A8BK], extents<int, 32, 32>());

  
  
  auto ct_dot = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tW_sg), int32_t>();
  constexpr uint16_t kMaxAccSlots = 32u;
  float acc_vals[kMaxAccSlots];
  #pragma unroll
  for (uint16_t i = 0u; i < kMaxAccSlots; ++i) {
    acc_vals[i] = 0.0f;
  }
#else
  float acc_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      acc_reg[tm][tn][0] = 0.0f;
      acc_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  
  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kW4A8BK) {
    const uint32_t g = k0 / desc.group_size;

    
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      int8_t av = int8_t(0);
      const uint32_t gk = k0 + lane;
      if (local_m < m_valid && gk < k_end) {
        av = act_q[uint64_t(m_tile + local_m) * uint64_t(desc.K) + uint64_t(gk)];
      }
#if MTPLX_HAS_METAL4_MPP
      tg.a[local_m * kW4A8BK + lane] = av;
#else
      tg.a[local_m * kW4A8BK + lane] = float(int32_t(av));
#endif
      const int32_t row_sum = simd_sum(int32_t(av));
      if (lane == 0u) {
        tg.a_sum[local_m] = row_sum;
      }
    }

    
    
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      int8_t wv = int8_t(0);
      if (local_n < n_valid) {
        const uint32_t gn = n_tile + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = w_packed + uint64_t(gn) * uint64_t(packed_k);
          wv = unpack_recentered_w_i8(w_row, gk, desc.w_bits, xor_rec);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          const float sw = float(w_scales[sb_idx]);
          const float bw = float(w_biases[sb_idx]);
          tg.s_w[local_n] = sw;
          
          tg.b_eff[local_n] = fma(z_w, sw, bw);
        }
      } else if (lane == 0u) {
        tg.s_w[local_n] = 0.0f;
        tg.b_eff[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.w[local_n * kW4A8BK + lane] = wv;
#else
      tg.w[local_n * kW4A8BK + lane] = float(int32_t(wv));
#endif
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    
    
#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tW_sg, ct_dot);

    #pragma unroll
    for (uint16_t i = 0; i < ct_dot.get_capacity(); ++i) {
      if (ct_dot.is_valid_element(i)) {
        const auto coord = ct_dot.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        const float bias_comp = tg.b_eff[local_n] * float(tg.a_sum[local_m]);
        acc_vals[i] = fma(tg.s_w[local_n], float(ct_dot[i]), acc_vals[i] + bias_comp);
      }
    }
#else
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
      const uint32_t m_off = sg_m * 16u + tm * 8u;
      #pragma unroll
      for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t n_off = sg_n * 32u + tn * 8u;
        simdgroup_float8x8 c_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < kW4A8BK; kk += 8u) {
          simdgroup_float8x8 a_blk;
          simdgroup_float8x8 b_blk;
          simdgroup_load(a_blk, &tg.a[m_off * kW4A8BK + kk], kW4A8BK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.w[n_off * kW4A8BK + kk], kW4A8BK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t local_m = m_off + (flat >> 3);
          const uint32_t local_n = n_off + (flat & 7u);
          const float dot_val = tg.c8x8[sg * 64u + flat];
          const float bias_comp = tg.b_eff[local_n] * float(tg.a_sum[local_m]);
          acc_reg[tm][tn][e] = fma(tg.s_w[local_n], dot_val, acc_reg[tm][tn][e] + bias_comp);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  
  
  const uint64_t split_stride = uint64_t(desc.M) * uint64_t(desc.N);
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_dot.get_capacity(); ++i) {
    if (ct_dot.is_valid_element(i)) {
      const auto coord = ct_dot.get_multidimensional_index(i);
      const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
      if (local_m < m_valid && local_n < n_valid) {
        const uint32_t gm = m_tile + local_m;
        const uint32_t gn = n_tile + local_n;
        const uint64_t out_off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);
        if (split_k == 1u) {
          const float s_a = act_scales[gm];
          const float val = is_nan_f32(s_a) ? quiet_nan_f32() : (s_a * acc_vals[i]);
          store_io_elem(out_f32, out_16, out_off, val, desc.io_dtype);
        } else {
          out_partials[uint64_t(k_split) * split_stride + out_off] = acc_vals[i];
        }
      }
    }
  }
#else
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    const uint32_t m_off = sg_m * 16u + tm * 8u;
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      const uint32_t n_off = sg_n * 32u + tn * 8u;
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t local_m = m_off + (flat >> 3);
        const uint32_t local_n = n_off + (flat & 7u);
        if (local_m < m_valid && local_n < n_valid) {
          const uint32_t gm = m_tile + local_m;
          const uint32_t gn = n_tile + local_n;
          const uint64_t out_off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);
          if (split_k == 1u) {
            const float s_a = act_scales[gm];
            const float val = is_nan_f32(s_a) ? quiet_nan_f32() : (s_a * acc_reg[tm][tn][e]);
            store_io_elem(out_f32, out_16, out_off, val, desc.io_dtype);
          } else {
            out_partials[uint64_t(k_split) * split_stride + out_off] = acc_reg[tm][tn][e];
          }
        }
      }
    }
  }
#endif
  (void)lid;
