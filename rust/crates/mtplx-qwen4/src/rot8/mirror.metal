
  const uint32_t N = meta_u32[0];
  const uint32_t D = meta_u32[1];
  const uint32_t in_dtype = meta_u32[2];  // 0=f32, 1=bf16, 2=f16
  const uint32_t grid_stride = (meta_u32[3] > 0u) ? meta_u32[3] : N;

  const uint32_t key_idx =
      threadgroup_position_in_grid.y * grid_stride + threadgroup_position_in_grid.x;
  const ushort lane = ushort(thread_index_in_simdgroup);
  if (key_idx >= N || (D != 128u && D != 256u)) {
    return;
  }

  const uint32_t epl = D >> 5;
  const uint32_t num_groups = D >> 5;
  const uint32_t lanes_per_grp = 32u / num_groups;
  const uint32_t grp_id = uint32_t(lane) / lanes_per_grp;
  const uint32_t lane_in_grp = uint32_t(lane) & (lanes_per_grp - 1u);

  const uint64_t row_off = uint64_t(key_idx) * uint64_t(D);
  const uint64_t sc_off = uint64_t(key_idx) * uint64_t(num_groups);

  float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  uint32_t lane_nan = 0u;

  for (uint32_t e = 0u; e < epl; ++e) {
    const uint32_t d = uint32_t(lane) * epl + e;
    float val = 0.0f;
    if (in_dtype == 0u) {
      val = pooled_f32[row_off + uint64_t(d)];
    } else {
      val = mtplx::load_f16_or_bf16(pooled_u16, row_off + uint64_t(d), in_dtype == 1u);
    }
    if (mtplx::is_nan_f32(val)) {
      lane_nan = 1u;
    }
    v[e] = val;
  }

  const uint32_t any_nan = simd_or(lane_nan);
  if (any_nan != 0u) {
    if (lane_in_grp == 0u) {
      k_scales_f16[sc_off + uint64_t(grp_id)] = half(mtplx::quiet_nan_f32());
    }
    for (uint32_t e = 0u; e < epl; ++e) {
      k_rot_i8[row_off + uint64_t(uint32_t(lane) * epl + e)] = int8_t(0);
    }
    return;
  }

  if (D == 128u) {
    float v4[4] = {v[0], v[1], v[2], v[3]};
    mtplx::wht_d128_inplace(v4, lane);
    v[0] = v4[0]; v[1] = v4[1]; v[2] = v4[2]; v[3] = v4[3];
  } else {
    mtplx::wht_d256_inplace(v, lane);
  }

  float gmax = 0.0f;
  for (uint32_t e = 0u; e < epl; ++e) {
    gmax = max(gmax, abs(v[e]));
  }
  gmax = max(gmax, simd_shuffle_xor(gmax, ushort(1)));
  gmax = max(gmax, simd_shuffle_xor(gmax, ushort(2)));
  if (lanes_per_grp == 8u) {
    gmax = max(gmax, simd_shuffle_xor(gmax, ushort(4)));
  }

  const half scale_h = half((gmax > 0.0f) ? (gmax / 127.0f) : 0.0f);
  const float scale_f = float(scale_h);
  const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

  if (lane_in_grp == 0u) {
    k_scales_f16[sc_off + uint64_t(grp_id)] = scale_h;
  }

  for (uint32_t e = 0u; e < epl; ++e) {
    const int32_t qi = clamp(int32_t(rint(v[e] * inv_s)), -127, 127);
    k_rot_i8[row_off + uint64_t(uint32_t(lane) * epl + e)] = int8_t(qi);
  }
