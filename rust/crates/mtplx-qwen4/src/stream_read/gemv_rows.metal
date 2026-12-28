// The one-vector product of gemv.metal with several input rows at once. Each
// weight element is loaded once and multiplied against every row; a row's
// sums are accumulated in the same order as the one-row product, so every
// row keeps the one-row bits while the weights are read from memory once.
template <
    typename T,
    const int BM, /* Threadgroup rows (in simdgroups) */
    const int BN, /* Threadgroup cols (in simdgroups) */
    const int SM, /* Simdgroup rows (in threads) */
    const int SN, /* Simdgroup cols (in threads) */
    const int TM, /* Thread rows (in elements) */
    const int TN, /* Thread cols (in elements) */
    const int R,  /* Input rows computed together */
    typename AccT = typename DefaultAccT<T>::type>
struct GEMVRowsKernel {
  using acc_type = AccT;

  MLX_MTL_CONST int threadsM = BM * SM;
  MLX_MTL_CONST int threadsN = BN * SN;

  MLX_MTL_CONST int blockM = threadsM * TM;
  MLX_MTL_CONST int blockN = threadsN * TN;

  static_assert(SM * SN == 32, "simdgroup can only have 32 threads");

  static_assert(
      SN == 4 || SN == 8 || SN == 16 || SN == 32,
      "gemv block must have a width of 4, 8, 16, or 32");

  MLX_MTL_CONST short tgp_mem_size = BN > 1 ? BN * (blockM + TM) : 0;
  MLX_MTL_CONST bool needs_tgp_reduction = BN > 1;

  template <typename U = T>
  static METAL_FUNC void
  load_unsafe(const device T* src, thread U dst[TN], const int src_offset = 0) {
    MLX_MTL_PRAGMA_UNROLL
    for (int tn = 0; tn < TN; tn++) {
      dst[tn] = static_cast<U>(src[src_offset + tn]);
    }
  }

  template <typename U = T>
  static METAL_FUNC void load_safe(
      const device T* src,
      thread U dst[TN],
      const int src_offset = 0,
      const int src_size = TN) {
    if (src_offset + TN <= src_size) {
      MLX_MTL_PRAGMA_UNROLL
      for (int tn = 0; tn < TN; tn++) {
        dst[tn] = static_cast<U>(src[src_offset + tn]);
      }
    } else {
      MLX_MTL_PRAGMA_UNROLL
      for (int tn = 0; tn < TN; tn++) {
        dst[tn] = src_offset + tn < src_size
            ? static_cast<U>(src[src_offset + tn])
            : U(0);
      }
    }
  }

  static METAL_FUNC void run_rows(
      const device T* mat,
      const device T* in_vec,
      device T* out_vec,
      const int in_vec_size,
      const int out_vec_size,
      const int matrix_ld,
      const int in_stride,
      const int out_stride,
      threadgroup AccT* tgp_memory,
      uint3 tid,
      uint3 lid,
      uint simd_gid,
      uint simd_lid) {
    (void)lid;

    thread AccT result[R][TM];
    thread T inter[TN];
    MLX_MTL_PRAGMA_UNROLL
    for (int r = 0; r < R; ++r) {
      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; ++tm) {
        result[r][tm] = AccT(0);
      }
    }
    thread AccT v_coeff[R][TN];

    const int thrM = SN != 32 ? simd_lid / SN : 0;
    const int thrN = SN != 32 ? simd_lid % SN : int(simd_lid);

    const int sgN = BN != 1 ? (simd_gid % BN) : 0;

    const int simdM = BN != 1 ? SM * (simd_gid / BN) : int(SM * simd_gid);
    const int simdN = BN != 1 ? SN * (simd_gid % BN) : 0;

    int bm = (simdM + thrM) * TM;
    int bn = (simdN + thrN) * TN;

    int out_row = tid.x * blockM + bm;

    if (out_row >= out_vec_size)
      return;

    out_row = out_row + TM <= out_vec_size ? out_row : out_vec_size - TM;

    mat += size_t(out_row) * matrix_ld;

    constexpr const uniform<int> loop_stride = make_uniform(blockN);
    const uniform<int> in_size = make_uniform(in_vec_size);
    const uniform<int> n_iter = in_size / loop_stride;
    const uniform<int> last_iter = loop_stride * n_iter;
    const uniform<int> leftover = in_size - last_iter;

    for (int i = 0; i < n_iter; ++i) {
      MLX_MTL_PRAGMA_UNROLL
      for (int r = 0; r < R; ++r) {
        load_unsafe<AccT>(in_vec + size_t(r) * in_stride, v_coeff[r], bn);
      }

      int mat_offset = 0;
      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        load_unsafe(mat, inter, mat_offset + bn);

        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; ++r) {
          MLX_MTL_PRAGMA_UNROLL
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }

        mat_offset += matrix_ld;
      }

      bn += blockN;
    }

    if (leftover > 0) {
      MLX_MTL_PRAGMA_UNROLL
      for (int r = 0; r < R; ++r) {
        load_safe<AccT>(in_vec + size_t(r) * in_stride, v_coeff[r], bn, in_size);
      }

      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; tm++) {
        load_safe(&mat[tm * matrix_ld], inter, bn, in_size);

        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; ++r) {
          MLX_MTL_PRAGMA_UNROLL
          for (int tn = 0; tn < TN; tn++) {
            result[r][tm] += inter[tn] * v_coeff[r][tn];
          }
        }
      }
    }

    MLX_MTL_PRAGMA_UNROLL
    for (int r = 0; r < R; ++r) {
      MLX_MTL_PRAGMA_UNROLL
      for (int tm = 0; tm < TM; ++tm) {
        MLX_MTL_PRAGMA_UNROLL
        for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
          result[r][tm] += simd_shuffle_down(result[r][tm], sn);
        }
      }
    }

    if (needs_tgp_reduction) {
      threadgroup AccT* tgp_results =
          tgp_memory + sgN * (blockM + TM) + bm;
      if (thrN == 0) {
        MLX_MTL_PRAGMA_UNROLL
        for (int r = 0; r < R; ++r) {
          MLX_MTL_PRAGMA_UNROLL
          for (int tm = 0; tm < TM; ++tm) {
            tgp_results[r * tgp_mem_size + tm] = result[r][tm];
          }
        }

        threadgroup_barrier(mem_flags::mem_none);

        if (sgN == 0) {
          MLX_MTL_PRAGMA_UNROLL
          for (int sgn = 1; sgn < BN; sgn++) {
            MLX_MTL_PRAGMA_UNROLL
            for (int r = 0; r < R; ++r) {
              MLX_MTL_PRAGMA_UNROLL
              for (int tm = 0; tm < TM; ++tm) {
                result[r][tm] +=
                    tgp_results[r * tgp_mem_size + sgn * (blockM + TM) + tm];
              }
            }
          }
        }
      }
    }

    if (simdN == 0 && thrN == 0) {
      MLX_MTL_PRAGMA_UNROLL
      for (int r = 0; r < R; ++r) {
        MLX_MTL_PRAGMA_UNROLL
        for (int tm = 0; tm < TM; ++tm) {
          out_vec[size_t(r) * out_stride + out_row + tm] =
              static_cast<T>(result[r][tm]);
        }
      }
    }
  }
};
