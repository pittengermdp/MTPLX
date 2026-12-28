
        const uint slot = threadgroup_position_in_grid.x;
        const uint row0 = threadgroup_position_in_grid.y;
        const uint row_stride = threadgroups_per_grid.y;
        const uint b = threadgroup_position_in_grid.z;
        const uint lane = thread_index_in_simdgroup;

        for (uint row = row0; row < ROWS; row += row_stride) {
            device const T* src;
            device const T* nw;
            device T* dst;
            size_t d_stride;
            size_t nw_stride;

            if (slot < HQ) {
                src = q + (size_t)b * (size_t)q_strides[0]
                        + (size_t)row * (size_t)q_strides[1]
                        + (size_t)slot * (size_t)q_strides[2];
                d_stride = (size_t)q_strides[3];
                nw = q_nw;
                nw_stride = (size_t)q_nw_strides[0];
                if (HEAD_MAJOR) {
                    dst = q_out + (((size_t)b * HQ + slot) * ROWS + row) * HEAD_DIM;
                } else {
                    dst = q_out + (((size_t)b * ROWS + row) * HQ + slot) * HEAD_DIM;
                }
            } else {
                const uint kh = slot - HQ;
                src = k + (size_t)b * (size_t)k_strides[0]
                        + (size_t)row * (size_t)k_strides[1]
                        + (size_t)kh * (size_t)k_strides[2];
                d_stride = (size_t)k_strides[3];
                nw = k_nw;
                nw_stride = (size_t)k_nw_strides[0];
                if (HEAD_MAJOR) {
                    dst = k_out + (((size_t)b * HK + kh) * ROWS + row) * HEAD_DIM;
                } else {
                    dst = k_out + (((size_t)b * ROWS + row) * HK + kh) * HEAD_DIM;
                }
            }

            // Reproduce MLX rms_single_row's exact 128-wide simdgroup reduction tree:
            // each 128-element chunk reduces 4 contiguous elements per lane via its
            // own simd_sum, and chunks sum in ascending order. For D=256 this matches
            // MLX's 2-simdgroup (64-thread) RMSNorm bit-for-bit with zero barriers.
            float square_sum = 0.0f;
            for (uint chunk = 0u; chunk < HEAD_DIM; chunk += 128u) {
                float acc = 0.0f;
                const uint lane_base = chunk + lane * 4u;
                if (d_stride == 1u) {
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint dim = lane_base + i;
                        if (dim < HEAD_DIM) {
                            const float v = float(src[dim]);
                            acc += v * v;
                        }
                    }
                } else {
                    for (uint i = 0u; i < 4u; ++i) {
                        const uint dim = lane_base + i;
                        if (dim < HEAD_DIM) {
                            const float v = float(src[(size_t)dim * d_stride]);
                            acc += v * v;
                        }
                    }
                }
                square_sum += simd_sum(acc);
            }
            const float inv_rms = metal::precise::rsqrt(square_sum / float(HEAD_DIM) + RMS_EPS);

            // Partial non-interleaved (rotate-half) RoPE / M-RoPE on [0, ROTARY_DIM).
            for (uint pair = lane; pair < HALF_ROTARY; pair += 32u) {
                const T first_norm =
                    nw[(size_t)pair * nw_stride] *
                    static_cast<T>(float(src[(size_t)pair * d_stride]) * inv_rms);
                const T second_norm =
                    nw[(size_t)(pair + HALF_ROTARY) * nw_stride] *
                    static_cast<T>(float(src[(size_t)(pair + HALF_ROTARY) * d_stride]) * inv_rms);

                
            const float position = float(pos_start[PER_BATCH_POS ? b : 0u] + int(row));
        

                const float theta =
                    position * float(inv_freq[(size_t)pair * inv_freq_strides[0]]);
                const float cosine = metal::precise::cos(theta) * ROPE_ATTENTION_SCALE;
                const float sine = metal::precise::sin(theta) * ROPE_ATTENTION_SCALE;

                // Keep distinct fp32 products to avoid FMA contraction drift on bf16 cutoffs.
                const float first = float(first_norm);
                const float second = float(second_norm);
                const float fc = first * cosine;
                const float ss = second * sine;
                const float sc = second * cosine;
                const float fs = first * sine;
                dst[pair] = static_cast<T>(fc - ss);
                dst[pair + HALF_ROTARY] = static_cast<T>(sc + fs);
            }

            // Normalized pass-through dimensions [ROTARY_DIM, HEAD_DIM).
            for (uint dim = ROTARY_DIM + lane; dim < HEAD_DIM; dim += 32u) {
                dst[dim] =
                    nw[(size_t)dim * nw_stride] *
                    static_cast<T>(float(src[(size_t)dim * d_stride]) * inv_rms);
            }
        }
    