
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];
  const uint32_t q_len = params[2];
  const uint32_t fused_m = params[3];
  const uint32_t padded_m = params[4];

  const uint32_t r = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t tid = thread_position_in_threadgroup.x;
  if (r >= padded_m || kv_head >= Hkv) {
    return;
  }

  const uint64_t dst_sc_off = uint64_t(kv_head) * uint64_t(padded_m) + uint64_t(r);
  const uint64_t dst_row_off = dst_sc_off * 256u;

  if (r >= fused_m) {
    *reinterpret_cast<device vec<int8_t, 2>*>(q_i8 + dst_row_off + tid * 2u) = vec<int8_t, 2>(int8_t(0));
    if (tid == 0u) {
      q_sc[dst_sc_off] = 0.0f;
    }
    return;
  }

  const uint32_t q_row = r / gqa;
  const uint32_t g = r - q_row * gqa;
  const uint32_t qh = kv_head * gqa + g;
  const uint64_t src_row_off =
      (uint64_t(qh) * uint64_t(q_len) + uint64_t(q_row)) * 256u;

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;

  struct alignas(16) QuantQTg {
    float max_val[4];
    uint32_t nan_flag[4];
  };
  static_assert(sizeof(QuantQTg) == 32u, "QuantQTg size mismatch");
  threadgroup QuantQTg tg;

  const vec<mtplx_q_in_t, 2> raw = *reinterpret_cast<const device vec<mtplx_q_in_t, 2>*>(q_in + src_row_off + tid * 2u);
  float vals[2];
  #pragma unroll
  for (uint32_t e = 0u; e < 2u; ++e) { vals[e] = float(raw[e]); }

  float lmax = 0.0f;
  uint32_t lnan = 0u;
  #pragma unroll
  for (uint32_t e = 0u; e < 2u; ++e) {
    if (!mtplx::is_finite_f32(vals[e])) {
      lnan = 1u;
    } else {
      lmax = max(lmax, fabs(vals[e]));
    }
  }

  const float sg_max = simd_max(lmax);
  const uint32_t sg_nan = simd_or(lnan);
  if (lane == 0u) {
    tg.max_val[sg] = sg_max;
    tg.nan_flag[sg] = sg_nan;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float amax = max(max(tg.max_val[0], tg.max_val[1]), max(tg.max_val[2], tg.max_val[3]));
  const uint32_t any_nan = tg.nan_flag[0] | tg.nan_flag[1] | tg.nan_flag[2] | tg.nan_flag[3];
  const bool bad = (any_nan != 0u) || !mtplx::is_finite_f32(amax);
  const bool nonzero = (!bad) && (amax > 0.0f);
  const float sc = bad ? mtplx::quiet_nan_f32() : (nonzero ? (amax * (1.0f / 127.0f)) : 0.0f);
  const float inv = nonzero ? (127.0f / amax) : 0.0f;
  const bool use_div = nonzero && !mtplx::is_finite_f32(inv);

  
  vec<int8_t, 2> qvec = vec<int8_t, 2>(int8_t(0));
  if (nonzero) {
    #pragma unroll
    for (uint32_t e = 0u; e < 2u; ++e) {
      const float scaled = use_div ? (vals[e] / sc) : (vals[e] * inv);
      qvec[e] = int8_t(clamp(int32_t(rint(scaled)), -127, 127));
    }
  }
  *reinterpret_cast<device vec<int8_t, 2>*>(q_i8 + dst_row_off + tid * 2u) = qvec;
  if (tid == 0u) {
    q_sc[dst_sc_off] = sc;
  }
