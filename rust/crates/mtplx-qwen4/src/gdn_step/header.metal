// MLX 0.32.2's real-valued `Exp` and `LogAddExp` (mlx/backend/metal/kernels/unary_ops.h and binary_ops.h).
// Copyright © 2023-2024 Apple Inc.
struct LibraryExp {
  template <typename T>
  T operator()(T x) thread {
    return metal::precise::exp(x);
  };
};
struct LibraryLogAddExp {
  template <typename T>
  T operator()(T x, T y) thread {
    if (metal::isnan(x) || metal::isnan(y)) {
      return metal::numeric_limits<T>::quiet_NaN();
    }
    constexpr T inf = metal::numeric_limits<T>::infinity();
    T maxval = metal::max(x, y);
    T minval = metal::min(x, y);
    return (minval == -inf || maxval == inf)
        ? maxval
        : (maxval + log1p(metal::exp(minval - maxval)));
  };
};

// The decay of one row and head as the compiled chain computes it: `A_log` widened, `exp`, negated, times the
// widened `logaddexp(a + dt_bias, 0)`, `exp`.
template <typename T>
inline float gdn_decay(float a_log, T a, T dt_bias) {
    const float rate = LibraryExp()(a_log);
    const float negative = -rate;
    const T shifted = a + dt_bias;
    const T soft = LibraryLogAddExp()(shifted, T(0));
    const float scaled = negative * static_cast<float>(soft);
    return LibraryExp()(scaled);
}

// The recurrence over a head's rows: up to 8 rows keep their k and q in registers, more read them from
// threadgroup memory a step at a time. The arithmetic and its order are the same.
template <typename T, typename StT, int S, int HD, int NSG, bool CacheKQ>
struct GdnDeltaRecurrence {
    static inline void run(
        uint hv,
        uint sg,
        uint lane,
        size_t DS,
        const device StT* dstate,
        device StT* dstate_out,
        const threadgroup T* qn,
        const threadgroup T* kn,
        const threadgroup T* vn,
        threadgroup T* outv,
        const threadgroup float* decay,
        const threadgroup float* beta) {
        for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
            const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
            float st[4];
            const auto drow = dstate + srow * DS;
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(drow[(size_t)i * DS]);
            }
            for (int t = 0; t < S; ++t) {
                const float g_t = decay[t];
                float k_cur[4];
                float q_cur[4];
                for (int i = 0; i < 4; ++i) {
                    k_cur[i] = (float)kn[t * HD + 4 * (int)lane + i];
                    q_cur[i] = (float)qn[t * HD + 4 * (int)lane + i];
                }
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] * g_t;
                    kv_mem += st[i] * k_cur[i];
                }
                kv_mem = simd_sum(kv_mem);

                const float delta = ((float)vn[t * HD + dv] - kv_mem) * beta[t];

                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] + k_cur[i] * delta;
                    out += st[i] * q_cur[i];
                }
                out = simd_sum(out);
                if (lane == 0u) {
                    outv[t * HD + dv] = static_cast<T>(out);
                }
            }
            for (int i = 0; i < 4; ++i) {
                dstate_out[srow + i] = static_cast<StT>(st[i]);
            }
        }
    }
};

template <typename T, typename StT, int S, int HD, int NSG>
struct GdnDeltaRecurrence<T, StT, S, HD, NSG, true> {
    static inline void run(
        uint hv,
        uint sg,
        uint lane,
        size_t DS,
        const device StT* dstate,
        device StT* dstate_out,
        const threadgroup T* qn,
        const threadgroup T* kn,
        const threadgroup T* vn,
        threadgroup T* outv,
        const threadgroup float* decay,
        const threadgroup float* beta) {
        float kr[S][4];
        float qr[S][4];
        for (int t = 0; t < S; ++t) {
            for (int i = 0; i < 4; ++i) {
                kr[t][i] = (float)kn[t * HD + 4 * (int)lane + i];
                qr[t][i] = (float)qn[t * HD + 4 * (int)lane + i];
            }
        }
        for (uint dv = sg; dv < (uint)HD; dv += (uint)NSG) {
            const size_t srow = ((size_t)hv * HD + dv) * HD + 4u * lane;
            float st[4];
            const auto drow = dstate + srow * DS;
            for (int i = 0; i < 4; ++i) {
                st[i] = static_cast<float>(drow[(size_t)i * DS]);
            }
            for (int t = 0; t < S; ++t) {
                const float g_t = decay[t];
                float kv_mem = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] * g_t;
                    kv_mem += st[i] * kr[t][i];
                }
                kv_mem = simd_sum(kv_mem);

                const float delta = ((float)vn[t * HD + dv] - kv_mem) * beta[t];

                float out = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    st[i] = st[i] + kr[t][i] * delta;
                    out += st[i] * qr[t][i];
                }
                out = simd_sum(out);
                if (lane == 0u) {
                    outv[t * HD + dv] = static_cast<T>(out);
                }
            }
            for (int i = 0; i < 4; ++i) {
                dstate_out[srow + i] = static_cast<StT>(st[i]);
            }
        }
    }
};
