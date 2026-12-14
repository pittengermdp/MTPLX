  // MLX 0.32.2's `sdpa_vector` (sdpa_vector.h) for every verify row in one
  // launch: threadgroup (head, row), 32 simdgroups striding the keys by 32,
  // each query vector computed exactly as a one-row decode computes it. Row
  // `row` sees the keys below `params[0] + row + 1`, as its one-row decode
  // over exactly those keys does; with HAS_MASK, also only the keys its row
  // of `mask` (row stride `params[1]`) keeps, as that decode's bool mask.
  // `params[2]` holds the scale's bits. The output is `[1, rows, heads, D]`.
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = D / BD;

  typedef float U;

  thread U q_[qk_per_thread];
  thread U k_[qk_per_thread];
  thread U o[v_per_thread];

  threadgroup U outputs[BN * BD];
  threadgroup U max_scores[BN];
  threadgroup U sum_exp_scores[BN];

  const int simd_gid = simdgroup_index_in_threadgroup;
  const int simd_lid = thread_index_in_simdgroup;
  const int head = threadgroup_position_in_grid.x;
  const int row = threadgroup_position_in_grid.y;
  const int heads = threadgroups_per_grid.x;
  const float scale = as_type<float>(params[2]);
  const int kv_head = head / GQA;
  const int N = params[0] + row + 1;
  const int64_t k_seq_stride = k_strides[2];
  const int64_t v_seq_stride = v_strides[2];
  int inner_k_stride = BN * int(k_seq_stride);
  int inner_v_stride = BN * int(v_seq_stride);

  const device T* queries =
      q + head * q_strides[1] + row * q_strides[2] + simd_lid * qk_per_thread;
  const device T* keys = k + kv_head * k_strides[1] + simd_gid * k_seq_stride +
      simd_lid * qk_per_thread;
  const device T* values = v + kv_head * v_strides[1] +
      simd_gid * v_seq_stride + simd_lid * v_per_thread;
  auto bmask = mask + row * params[1] + simd_gid;
  device T* out_ = out + (row * heads + head) * D + simd_gid * v_per_thread;

  // Read the query and 0 the output accumulator
  for (int i = 0; i < qk_per_thread; i++) {
    q_[i] = static_cast<U>(scale) * queries[i];
  }
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = 0;
  }

  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;

  // For each key
  for (int i = simd_gid; i < N; i += BN) {
    bool use_key = true;
    if (HAS_MASK) {
      use_key = bmask[0];
    }
    if (use_key) {
      // Read the key
      for (int j = 0; j < qk_per_thread; j++) {
        k_[j] = keys[j];
      }

      // Compute the i-th score
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += q_[j] * k_[j];
      }
      score = simd_sum(score);

      // Update the accumulators
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      // Update the output accumulator
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * values[j];
      }
    }

    // Move the pointers to the next kv
    keys += inner_k_stride;
    values += inner_v_stride;
    if (HAS_MASK) {
      bmask += BN;
    }
  }

  // Each thread has a partial part of the output so we need to combine them.

  // First let's communicate the max and sum_exp
  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

  // Now we need to aggregate all the outputs
  for (int i = 0; i < v_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // And write the output
  if (simd_lid == 0) {
    for (int i = 0; i < v_per_thread; i++) {
      out_[i] = static_cast<T>(o[i]);
    }
  }
