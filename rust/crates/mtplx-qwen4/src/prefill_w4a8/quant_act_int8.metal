
    const MtplxSmodeW4A8Desc desc = *reinterpret_cast<const device MtplxSmodeW4A8Desc*>(desc_u32);
    const uint tgid = threadgroup_position_in_grid.x;
    const uint lid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    
  const uint32_t m = tgid;
  if (m >= desc.M || desc.K == 0u) {
    return;
  }

  const uint64_t row_off = uint64_t(m) * uint64_t(desc.K);

  threadgroup float tg_sg_amax[kQuantNumSGs];
  threadgroup uint32_t tg_sg_nan[kQuantNumSGs];

  
  float local_amax = 0.0f;
  uint32_t local_nan = 0u;
  for (uint32_t k = lid; k < desc.K; k += kQuantThreads) {
    const float v = load_io_elem(x_f32, x_16, row_off + uint64_t(k), desc.io_dtype);
    if (is_nan_f32(v)) {
      local_nan = 1u;
    } else {
      local_amax = max(local_amax, abs(v));
    }
  }

  const float sg_amax = simd_max(local_amax);
  const uint32_t sg_nan = simd_or(local_nan);
  if (lane == 0u) {
    tg_sg_amax[sg] = sg_amax;
    tg_sg_nan[sg] = sg_nan;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float av = (lane < kQuantNumSGs) ? tg_sg_amax[lane] : 0.0f;
    const uint32_t nv = (lane < kQuantNumSGs) ? tg_sg_nan[lane] : 0u;
    const float row_amax = simd_max(av);
    const uint32_t row_nan = simd_or(nv);
    if (lane == 0u) {
      tg_sg_nan[0] = row_nan;
      if (row_nan != 0u) {
        
        act_scales[m] = quiet_nan_f32();
        tg_sg_amax[0] = 0.0f;
      } else {
        act_scales[m] = (row_amax > 0.0f) ? (row_amax / 127.0f) : 0.0f;
        tg_sg_amax[0] = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t row_has_nan = tg_sg_nan[0];
  const float inv_scale = tg_sg_amax[0];

  
  for (uint32_t k = lid; k < desc.K; k += kQuantThreads) {
    if (row_has_nan != 0u) {
      act_q[row_off + uint64_t(k)] = int8_t(0);
    } else {
      const float v = load_io_elem(x_f32, x_16, row_off + uint64_t(k), desc.io_dtype);
      const int32_t qi = clamp(int32_t(rint(v * inv_scale)), -127, 127);
      act_q[row_off + uint64_t(k)] = int8_t(qi);
    }
  }
