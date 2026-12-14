
  const uint32_t Hkv = params[0];
  const uint32_t gqa = params[1];
  const uint32_t fused_m = params[3];
  const uint32_t num_splits = params[4];

  const uint32_t r = threadgroup_position_in_grid.x;
  const uint32_t kv_head = threadgroup_position_in_grid.y;
  const uint32_t d = thread_position_in_threadgroup.x;
  if (r >= fused_m || kv_head >= Hkv || d >= 256u) {
    return;
  }

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint64_t row_flat = uint64_t(kv_head) * uint64_t(fused_m) + uint64_t(r);
  const uint64_t ml_base = row_flat * uint64_t(num_splits);

  struct alignas(16) CombineTg {
    float w[64];
    float m2[2];
    float l2[2];
    uint32_t nan2[2];
    uint32_t any2[2];
  };
  static_assert(sizeof(CombineTg) == 288u, "CombineTg size mismatch");
  threadgroup CombineTg tg;

  if (sg < 2u) {
    const bool active_s = (d < num_splits);
    const float ms = active_s ? part_m[ml_base + uint64_t(d)] : -3.402823466e+38f;
    const float ls = active_s ? part_l[ml_base + uint64_t(d)] : 0.0f;
    const uint32_t snan = (active_s && (mtplx::is_nan_f32(ms) || mtplx::is_nan_f32(ls))) ? 1u : 0u;
    const bool has_data = active_s && (snan == 0u) && (ls > 0.0f);

    const float sg_m = simd_max(has_data ? ms : -3.402823466e+38f);
    const uint32_t sg_nan = simd_or(snan);
    const uint32_t sg_any = simd_or(has_data ? 1u : 0u);
    if (lane == 0u) {
      tg.m2[sg] = sg_m;
      tg.nan2[sg] = sg_nan;
      tg.any2[sg] = sg_any;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t any_nan = tg.nan2[0] | tg.nan2[1];
  const uint32_t any_data = tg.any2[0] | tg.any2[1];
  const float gmax = (tg.any2[0] != 0u && tg.any2[1] != 0u)
      ? max(tg.m2[0], tg.m2[1])
      : ((tg.any2[0] != 0u) ? tg.m2[0] : tg.m2[1]);

  if (sg < 2u) {
    const bool active_s = (d < num_splits);
    float ws = 0.0f;
    float wl = 0.0f;
    if (active_s && any_nan == 0u && any_data != 0u) {
      const float ms = part_m[ml_base + uint64_t(d)];
      const float ls = part_l[ml_base + uint64_t(d)];
      if (ls > 0.0f) {
        const float diff = ms - gmax;
        ws = (diff > -126.0f) ? fast::exp2(diff) : 0.0f;
        wl = ws * ls;
      }
    }
    if (active_s) {
      tg.w[d] = ws;
    }
    const float sg_l = simd_sum(wl);
    if (lane == 0u) {
      tg.l2[sg] = sg_l;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float out_val = 0.0f;
  if (any_nan != 0u) {
    out_val = mtplx::quiet_nan_f32();
  } else if (any_data != 0u) {
    const float total_l = tg.l2[0] + tg.l2[1];
    if (total_l > 0.0f) {
      float acc = 0.0f;
      const uint64_t po_base = ml_base * 256u + uint64_t(d);
      for (uint32_t s = 0u; s < num_splits; ++s) {
        const float w = tg.w[s];
        if (w != 0.0f) {
          acc = fma(w, part_o[po_base + uint64_t(s) * 256u], acc);
        }
      }
      out_val = acc / total_l;
    }
  }

  const uint32_t qr = r / gqa;
  const uint32_t g = r - qr * gqa;
  const uint32_t qh = kv_head * gqa + g;
  const mtplx_io_t aval = mtplx_io_t(out_val);
  const size_t goff = size_t(qr) * size_t(gate_strides[1])
      + size_t(qh) * size_t(gate_strides[2])
      + size_t(d) * size_t(gate_strides[3]);
  const mtplx_io_t sig = mtplx_exact_sigmoid(gate[goff]);
  out[(uint64_t(qr) * uint64_t(Hkv * gqa) + uint64_t(qh)) * 256u + uint64_t(d)] =
      mtplx_io_t(float(aval) * float(sig));
