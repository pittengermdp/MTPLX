  // MLX 0.32.2's `sdpa_vector_2pass_1` (sdpa_vector.h) for every verify row in
  // one launch, with each threadgroup serving SG * VPS of the GQA * R query
  // vectors of its KV head: threadgroup (KV head and chunk, block), SG
  // simdgroups of VPS vectors each, CHUNKS threadgroups per KV head and
  // block. A simdgroup reads each of its keys and values once into registers
  // for its VPS vectors, and the threadgroup's simdgroups read the same key
  // together, so a K/V block is loaded once per chunk (once per KV group at
  // one chunk). Each vector's arithmetic is MLX's for a one-row decode over
  // the keys below `params[0] + row + 1` (and, with HAS_MASK, its row of
  // `mask`, row stride `params[1]`), and the partials, sums and maxs land in
  // MLX's layout for `sdpa_vector_2pass_2` at BLOCKS blocks. `params[2]`
  // holds the scale's bits. As in MLX, a key no vector of the simdgroup uses
  // is not loaded.
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = D / BD;
  constexpr int NV = GQA * R;

  typedef float U;

  const int sg = simdgroup_index_in_threadgroup;
  const int simd_lid = thread_index_in_simdgroup;
  const int kv_head = threadgroup_position_in_grid.y / CHUNKS;
  const int base = ((threadgroup_position_in_grid.y % CHUNKS) * SG + sg) * VPS;
  const int block_idx = threadgroup_position_in_grid.z;
  const int first = params[0];
  const float scale = as_type<float>(params[2]);
  const int64_t k_seq_stride = k_strides[2];
  const int64_t v_seq_stride = v_strides[2];

  thread U q_[VPS][qk_per_thread];
  thread U o[VPS][v_per_thread];
  thread U max_score[VPS];
  thread U sum_exp_score[VPS];
  thread int n_keys[VPS];
  thread int rows_[VPS];
  thread int heads_[VPS];

  int n_max = 0;
  for (int j = 0; j < VPS; j++) {
    const int vec = base + j;
    const int r = min(vec / GQA, R - 1);
    rows_[j] = r;
    heads_[j] = kv_head * GQA + vec % GQA;
    n_keys[j] = vec < NV ? first + r + 1 : 0;
    n_max = max(n_max, n_keys[j]);

    // Read the query
    const device T* queries = q + heads_[j] * q_strides[1] +
        r * q_strides[2] + simd_lid * qk_per_thread;
    for (int i = 0; i < qk_per_thread; i++) {
      q_[j][i] = static_cast<U>(scale) * queries[i];
    }
    for (int i = 0; i < v_per_thread; i++) {
      o[j][i] = 0;
    }
    max_score[j] = Limits<U>::finite_min;
    sum_exp_score[j] = 0;
  }

  const device T* keys = k + kv_head * k_strides[1] +
      block_idx * k_seq_stride + simd_lid * qk_per_thread;
  const device T* values = v + kv_head * v_strides[1] +
      block_idx * v_seq_stride + simd_lid * v_per_thread;

  // For each key
  for (int i = block_idx; i < n_max; i += BLOCKS) {
    bool use_key[VPS];
    bool any_key = false;
    for (int j = 0; j < VPS; j++) {
      use_key[j] = i < n_keys[j];
      if (HAS_MASK && use_key[j]) {
        use_key[j] = mask[rows_[j] * params[1] + i];
      }
      any_key = any_key || use_key[j];
    }
    U kr[qk_per_thread];
    U vr[v_per_thread];
    if (any_key) {
      for (int t = 0; t < qk_per_thread; t++) {
        kr[t] = keys[t];
      }
      for (int t = 0; t < v_per_thread; t++) {
        vr[t] = values[t];
      }
    }
    for (int j = 0; j < VPS; j++) {
      if (use_key[j]) {
        // Compute the i-th score
        U score = 0;
        for (int t = 0; t < qk_per_thread; t++) {
          score += q_[j][t] * kr[t];
        }
        score = simd_sum(score);

        // Update the accumulators
        U new_max = max(max_score[j], score);
        U factor = fast::exp(max_score[j] - new_max);
        U exp_score = fast::exp(score - new_max);

        max_score[j] = new_max;
        sum_exp_score[j] = sum_exp_score[j] * factor + exp_score;

        // Update the output accumulator
        for (int t = 0; t < v_per_thread; t++) {
          o[j][t] = o[j][t] * factor + exp_score * vr[t];
        }
      }
    }

    // Move the pointers to the next kv
    keys += BLOCKS * int(k_seq_stride);
    values += BLOCKS * int(v_seq_stride);
  }

  // Write the sum and max and outputs
  for (int j = 0; j < VPS; j++) {
    if (base + j < NV) {
      const int o_offset = heads_[j] * R + rows_[j];
      if (simd_lid == 0) {
        sums[o_offset * BLOCKS + block_idx] = sum_exp_score[j];
        maxs[o_offset * BLOCKS + block_idx] = max_score[j];
      }
      device T* op = partials + o_offset * BLOCKS * D + block_idx * D +
          simd_lid * v_per_thread;
      for (int t = 0; t < v_per_thread; t++) {
        op[t] = static_cast<T>(o[j][t]);
      }
    }
  }
