// QSA indexer query preparation: RMSNorm and partial RoPE, storing the
// element-type value as float32 for the score product. Ported from
// mtplx/kernels/qsa_indexer_prepare.py's _prepare_queries_kernel.
// Portions of this file are adapted from MLX.
// Copyright (c) 2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

        const uint lane = thread_index_in_simdgroup;
        const uint total_rows = uint(raw_q_shape[1]);
        const uint row_stride = threadgroups_per_grid.x;
        const uint head_stride = threadgroups_per_grid.y;
        for (uint head = threadgroup_position_in_grid.y; head < HEADS; head += head_stride) {
            for (uint row = threadgroup_position_in_grid.x; row < total_rows; row += row_stride) {
                const size_t src_base =
                    (size_t)row * raw_q_strides[1] +
                    (size_t)head * raw_q_strides[2];
                const size_t out_base =
                    ((size_t)row * (size_t)HEADS + (size_t)head) * (size_t)HEAD_DIM;

                // MLX rms_single_row uses 32 lanes and four contiguous values per
                // lane for every axis up through 128; looping by 128-dim chunks
                // preserves that exact reduction for D<=128 while supporting D=256..512.
                float square_sum = 0.0f;
                for (uint chunk_base = 0u; chunk_base < HEAD_DIM; chunk_base += 128u) {
                    const uint lane_base = chunk_base + lane * 4u;
                    for (uint i = 0; i < 4u; ++i) {
                        const uint dim = lane_base + i;
                        if (dim < HEAD_DIM) {
                            const float value = float(raw_q[
                                src_base + (size_t)dim * raw_q_strides[3]]);
                            square_sum += value * value;
                        }
                    }
                }
                square_sum = simd_sum(square_sum);
                const float inverse_rms = metal::precise::rsqrt(
                    square_sum / float(HEAD_DIM) + RMS_EPS);
                const float position = float(int64_t(pos_start[0]) + int64_t(row));

                // Non-interleaved/rotate-half partial RoPE, matching
                // _rope_cos_sin + _apply_partial_rope.  mx.cos/mx.sin use the Metal
                // precise variants (unlike mx.fast.rope, which intentionally uses
                // fast trig), so this kernel does too.
                for (uint pair = lane; pair < HALF_ROTARY; pair += 32u) {
                    const size_t first_at =
                        src_base + (size_t)pair * raw_q_strides[3];
                    const size_t second_at = src_base +
                        (size_t)(pair + HALF_ROTARY) * raw_q_strides[3];
                    const T first_norm = norm_weight[
                        (size_t)pair * norm_weight_strides[0]] *
                        static_cast<T>(float(raw_q[first_at]) * inverse_rms);
                    const T second_norm = norm_weight[
                        (size_t)(pair + HALF_ROTARY) * norm_weight_strides[0]] *
                        static_cast<T>(float(raw_q[second_at]) * inverse_rms);
                    const float theta = position * float(inv_freq[
                        (size_t)pair * inv_freq_strides[0]]);
                    const float cosine =
                        metal::precise::cos(theta) * ROPE_ATTENTION_SCALE;
                    const float sine =
                        metal::precise::sin(theta) * ROPE_ATTENTION_SCALE;
                    const float first = float(first_norm);
                    const float second = float(second_norm);
                    // Keep the products as distinct fp32 operations.  The stock
                    // _apply_partial_rope graph rounds both multiplies before its
                    // add/subtract; allowing Metal to contract this expression into
                    // an FMA changes a handful of bf16 cutoff values at large
                    // positions (and can therefore perturb an exact top-k set).
                    const float first_cosine = first * cosine;
                    const float second_sine = second * sine;
                    const float second_cosine = second * cosine;
                    const float first_sine = first * sine;
                    prepared_q[out_base + pair] =
                        float(static_cast<T>(first_cosine - second_sine));
                    prepared_q[out_base + pair + HALF_ROTARY] =
                        float(static_cast<T>(second_cosine + first_sine));
                }

                for (uint dim = ROTARY_DIM + lane; dim < HEAD_DIM; dim += 32u) {
                    const T normalized = norm_weight[
                        (size_t)dim * norm_weight_strides[0]] *
                        static_cast<T>(float(raw_q[
                            src_base + (size_t)dim * raw_q_strides[3]]) * inverse_rms);
                    prepared_q[out_base + dim] = float(normalized);
                }
            }
        }
    