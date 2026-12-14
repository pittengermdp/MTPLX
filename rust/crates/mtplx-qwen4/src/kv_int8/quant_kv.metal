
  const uint32_t Hkv = params[0];
  const uint32_t T = params[1];
  const uint32_t tok = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  if (tok >= T || kv_head >= Hkv) {
    return;
  }

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t is_v = sg >> 1u;
  const uint32_t local_sg = sg & 1u;
  const uint32_t local_t = (local_sg << 5u) + lane;
  const uint32_t d0 = local_t * 4u;

  const uint64_t sc_off = uint64_t(kv_head) * uint64_t(T) + uint64_t(tok);
  const uint64_t row_off = sc_off * 256u;

  struct alignas(16) QuantKvTg {
    float max_val[2][2];
    uint32_t nan_flag[2][2];
  };
  static_assert(sizeof(QuantKvTg) == 32u, "QuantKvTg size mismatch");
  threadgroup QuantKvTg tg;

  const vec<mtplx_q_in_t, 4> raw = (is_v == 0u)
      ? mtplx_load_vec_strided<mtplx_q_in_t, 4>(
            k_in,
            size_t(kv_head) * size_t(k_in_strides[1]) + size_t(tok) * size_t(k_in_strides[2]),
            d0,
            size_t(k_in_strides[3]))
      : mtplx_load_vec_strided<mtplx_q_in_t, 4>(
            v_in,
            size_t(kv_head) * size_t(v_in_strides[1]) + size_t(tok) * size_t(v_in_strides[2]),
            d0,
            size_t(v_in_strides[3]));

  float vals[4];
  float lmax = 0.0f;
  uint32_t lnan = 0u;
  #pragma unroll
  for (uint32_t e = 0u; e < 4u; ++e) {
    const float fv = float(raw[e]);
    vals[e] = fv;
    if (!mtplx::is_finite_f32(fv)) {
      lnan = 1u;
    } else {
      lmax = max(lmax, fabs(fv));
    }
  }

  const float sg_max = simd_max(lmax);
  const uint32_t sg_nan = simd_or(lnan);
  if (lane == 0u) {
    tg.max_val[is_v][local_sg] = sg_max;
    tg.nan_flag[is_v][local_sg] = sg_nan;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float amax = max(tg.max_val[is_v][0], tg.max_val[is_v][1]);
  const bool bad = ((tg.nan_flag[is_v][0] | tg.nan_flag[is_v][1]) != 0u) || !mtplx::is_finite_f32(amax);
  const bool nonzero = (!bad) && (amax > 0.0f);
  const float sc = bad ? mtplx::quiet_nan_f32() : (nonzero ? (amax * (1.0f / 127.0f)) : 0.0f);
  const float inv = nonzero ? (127.0f / amax) : 0.0f;
  const bool use_div = nonzero && !mtplx::is_finite_f32(inv);

  vec<int8_t, 4> qvec = vec<int8_t, 4>(int8_t(0));
  if (nonzero) {
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
      const float scaled = use_div ? (vals[e] / sc) : (vals[e] * inv);
      qvec[e] = int8_t(clamp(int32_t(rint(scaled)), -127, 127));
    }
  }

  device int8_t* dst_i8 = (is_v == 0u) ? k_i8 : v_i8;
  *reinterpret_cast<device vec<int8_t, 4>*>(dst_i8 + row_off + d0) = qvec;
  if (local_t == 0u) {
    device float* dst_sc = (is_v == 0u) ? k_sc : v_sc;
    dst_sc[sc_off] = sc;
  }
