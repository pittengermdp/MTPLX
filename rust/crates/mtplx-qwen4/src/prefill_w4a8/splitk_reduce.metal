
    const MtplxSmodeW4A8Desc desc = *reinterpret_cast<const device MtplxSmodeW4A8Desc*>(desc_u32);
    const uint2 gid = thread_position_in_grid.xy;
    
  const uint32_t gn = gid.x;
  const uint32_t gm = gid.y;
  if (gn >= desc.N || gm >= desc.M) {
    return;
  }

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint64_t split_stride = uint64_t(desc.M) * uint64_t(desc.N);
  const uint64_t elem_off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);

  const float s_a = act_scales[gm];
  if (is_nan_f32(s_a)) {
    store_io_elem(out_f32, out_16, elem_off, quiet_nan_f32(), desc.io_dtype);
    return;
  }

  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += out_partials[uint64_t(s) * split_stride + elem_off];
  }
  store_io_elem(out_f32, out_16, elem_off, s_a * sum, desc.io_dtype);
