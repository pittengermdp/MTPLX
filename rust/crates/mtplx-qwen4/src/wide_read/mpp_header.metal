// Copyright 2026 MTPLX Contributors. SPDX-License-Identifier: Apache-2.0
// The text of mtplx/kernels/hc_prefill_nax.py's dense launches.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

template <typename T>
inline T mtplx_hc_exact_sigmoid(T v) {
    const T one = static_cast<T>(1.0f);
    const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
    return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}

template <typename T>
inline T mtplx_hc_silu(T v) {
    return v * mtplx_hc_exact_sigmoid(v);
}
