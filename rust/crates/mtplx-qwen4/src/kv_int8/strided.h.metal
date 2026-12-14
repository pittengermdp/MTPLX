
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define MTPLX_KV_I8_HAS_NT 1
#endif
#endif

inline uint4 mtplx_load_u4_kv(const device int8_t* base, uint64_t byte_off) {
#if defined(MTPLX_KV_I8_NT) && (MTPLX_KV_I8_NT == 1) && defined(MTPLX_KV_I8_HAS_NT)
  return __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(base + byte_off));
#else
  return *reinterpret_cast<const device uint4*>(base + byte_off);
#endif
}

inline uint4 mtplx_load_u4_kv(const constant int8_t* base, uint64_t byte_off) {
  return *reinterpret_cast<const constant uint4*>(base + byte_off);
}

template <typename T>
inline T mtplx_exact_sigmoid(T v) {
  const T one = static_cast<T>(1.0f);
  const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
  return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}

template <typename T, int N>
inline vec<T, N> mtplx_load_vec_strided(const device T* ptr, size_t base, uint32_t d0, size_t ds) {
  if (ds == 1u && ((base & (uint32_t(N) - 1u)) == 0u) &&
      ((reinterpret_cast<size_t>(ptr) & (sizeof(vec<T, N>) - 1u)) == 0u)) {
    return *reinterpret_cast<const device vec<T, N>*>(ptr + base + size_t(d0));
  }
  vec<T, N> out;
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    out[e] = ptr[base + size_t(d0 + uint32_t(e)) * ds];
  }
  return out;
}

template <typename T, int N>
inline vec<T, N> mtplx_load_vec_strided(const constant T* ptr, size_t base, uint32_t d0, size_t ds) {
  if (ds == 1u && ((base & (uint32_t(N) - 1u)) == 0u) &&
      ((reinterpret_cast<size_t>(ptr) & (sizeof(vec<T, N>) - 1u)) == 0u)) {
    return *reinterpret_cast<const constant vec<T, N>*>(ptr + base + size_t(d0));
  }
  vec<T, N> out;
  #pragma unroll
  for (int e = 0; e < N; ++e) {
    out[e] = ptr[base + size_t(d0 + uint32_t(e)) * ds];
  }
  return out;
}
