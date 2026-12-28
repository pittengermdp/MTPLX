// QSA indexer pooled-key row: fp32 block mean, RMSNorm and partial
// RoPE in one Metal launch. Ported from
// mtplx/kernels/qsa_indexer_prepare.py's _pool_keys_kernel.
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
        const uint total_blocks = uint(raw_keys_shape[1]) / RATIO;
        const uint block_stride = threadgroups_per_grid.x;
        threadgroup float rounded_means[HEAD_DIM];

        for (uint block = threadgroup_position_in_grid.x; block < total_blocks; block += block_stride) {
            // The stock path reduces raw keys in float32, divides by the block
            // width, then casts back to the raw-key dtype before RMSNorm.
            float square_sum = 0.0f;
            for (uint chunk_base = 0u; chunk_base < HEAD_DIM; chunk_base += 128u) {
                const uint lane_base = chunk_base + lane * 4u;
                for (uint i = 0; i < 4u; ++i) {
                    const uint dim = lane_base + i;
                    if (dim < HEAD_DIM) {
                        float sum = 0.0f;
                        for (uint within = 0; within < RATIO; ++within) {
                            const size_t token = (size_t)block * (size_t)RATIO + (size_t)within;
                            sum += float(raw_keys[
                                token * raw_keys_strides[1] +
                                (size_t)dim * raw_keys_strides[2]]);
                        }
                        const T rounded = static_cast<T>(sum / float(RATIO));
                        const float mean_value = float(rounded);
                        rounded_means[dim] = mean_value;
                        square_sum += mean_value * mean_value;
                    }
                }
            }
            square_sum = simd_sum(square_sum);
            const float inverse_rms = metal::precise::rsqrt(
                square_sum / float(HEAD_DIM) + RMS_EPS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const size_t out_base = (size_t)block * (size_t)HEAD_DIM;
            const float position = float(
                (int64_t(block_start[0]) + int64_t(block)) * int64_t(RATIO));
            for (uint pair = lane; pair < HALF_ROTARY; pair += 32u) {
                const T first_norm = norm_weight[
                    (size_t)pair * norm_weight_strides[0]] *
                    static_cast<T>(rounded_means[pair] * inverse_rms);
                const T second_norm = norm_weight[
                    (size_t)(pair + HALF_ROTARY) * norm_weight_strides[0]] *
                    static_cast<T>(
                        rounded_means[pair + HALF_ROTARY] * inverse_rms);
                const float theta = position * float(inv_freq[
                    (size_t)pair * inv_freq_strides[0]]);
                const float cosine =
                    metal::precise::cos(theta) * ROPE_ATTENTION_SCALE;
                const float sine =
                    metal::precise::sin(theta) * ROPE_ATTENTION_SCALE;
                const float first = float(first_norm);
                const float second = float(second_norm);
                const float first_cosine = first * cosine;
                const float second_sine = second * sine;
                const float second_cosine = second * cosine;
                const float first_sine = first * sine;
                pooled[out_base + pair] =
                    static_cast<T>(first_cosine - second_sine);
                pooled[out_base + pair + HALF_ROTARY] =
                    static_cast<T>(second_cosine + first_sine);
            }
            for (uint dim = ROTARY_DIM + lane; dim < HEAD_DIM; dim += 32u) {
                pooled[out_base + dim] = norm_weight[
                    (size_t)dim * norm_weight_strides[0]] *
                    static_cast<T>(rounded_means[dim] * inverse_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    