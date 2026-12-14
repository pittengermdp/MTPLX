  // MLX 0.32.2's `sdpa_vector_2pass_2` (sdpa_vector.h) as it stands, for
  // every row of every head: threadgroup (head, row), `blocks` blocks (read
  // at run time, as MLX reads it: a constant count lets the compiler unroll
  // the block loops into more registers than a 1,024-thread group has on
  // some GPUs), the partials in the first kernel's
  // `[1, heads, rows, blocks]` layout, the output `[1, rows, heads, D]`.
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;

  typedef float U;

  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];

  // Adjust positions
  const int simd_gid = simdgroup_index_in_threadgroup;
  const int simd_lid = thread_index_in_simdgroup;
  const int head_idx = threadgroup_position_in_grid.x;
  const int q_seq_idx = threadgroup_position_in_grid.y;
  const int heads = threadgroups_per_grid.x;
  const int rows = threadgroups_per_grid.y;
  const int q_offset = head_idx * rows + q_seq_idx;
  const device T* partials_ = partials + q_offset * blocks * D + simd_gid * D +
      simd_lid * elem_per_thread;
  const device float* sums_ = sums + q_offset * blocks;
  const device float* maxs_ = maxs + q_offset * blocks;
  device T* out_ = out + (q_seq_idx * heads + head_idx) * D + simd_gid * elem_per_thread;

  // Set defaults
  U sum_exp_score = 0.0;
  U max_score = Limits<U>::finite_min;

  // Reduce the max
  for (int b = 0; b < blocks / BN; ++b) {
    max_score = max(max_score, maxs_[simd_lid + BN * b]);
  }
  max_score = simd_max(max_score);

  // Reduce the d
  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs_[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sums_[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  // Reduce the sum exp and partials
  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs_[simd_gid] - max_score);

    // Update the output accumulator
    for (int i = 0; i < elem_per_thread; i++) {
      o[i] += factor * static_cast<U>(partials_[i]);
    }
    maxs_ += BN;
    sums_ += BN;
    partials_ += BN * D;
  }

  // Use shared memory to transpose and reduce the final block
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // And write the output
  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      out_[i] = static_cast<T>(o[i]);
    }
  }
