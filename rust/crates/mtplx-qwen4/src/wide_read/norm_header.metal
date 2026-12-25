// Copyright 2026 MTPLX Contributors. SPDX-License-Identifier: Apache-2.0
// The text of mtplx/kernels/hc_prefill_nax.py's dense launches.
#include <metal_stdlib>
using namespace metal;
#define HC_L1_UNROLL _Pragma("clang loop unroll(full)")
