
    constexpr uint RROWS = @ROWS@u;
    constexpr uint RK = 2048u;
    constexpr uint RNEXP = 256u;
    constexpr uint RNTOT = 257u;
    constexpr uint RV = @VECS@u;
    constexpr uint RPR = @LANES@u;
    constexpr uint RPS = @PER_SG@u;

    const uint blk = threadgroup_position_in_grid.x;
    const uint slid = thread_index_in_simdgroup;
    
    const uint out_row = blk * RPS + slid / RPR;
    const uint rem = slid % RPR;
    const uint v_lane = rem / 8u;
    const uint k_lane = rem % 8u;
    const uint row = out_row < RNTOT ? out_row : (RNTOT - 1u);
    
        const bool is_shared = (row == RNEXP);
        const device uchar* wrow = is_shared
            ? ((const device uchar*)gate_weights)
            : ((const device uchar*)router_weights + (size_t)row * 2048u);

    float result[RV];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RV; ++j) result[j] = 0.0f;
    if (v_lane * RV < RROWS) {
        
        for (uint g = k_lane; g < 32u; g += 8u) {
            const float scale = (is_shared ? float(gate_scales[g]) : float(router_scales[(size_t)row * 32u + g]));
            const float bias = (is_shared ? float(gate_biases[g]) : float(router_biases[(size_t)row * 32u + g]));
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < 8u; ++sc) {
                const uint k0 = g * 64u + sc * 8u;
                const uint2 ww = *(const device uint2*)(wrow + k0);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {
                    const uint v = v_lane * RV + j;
                    if (v < RROWS) {
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        {
            float _a = 0.0f;
            _a += float(xc[0]) * float(scale * uchar(ww.x & 0xffu) + bias);
            _a += float(xc[1]) * float(scale * uchar((ww.x >> 8) & 0xffu) + bias);
            _a += float(xc[2]) * float(scale * uchar((ww.x >> 16) & 0xffu) + bias);
            _a += float(xc[3]) * float(scale * uchar((ww.x >> 24) & 0xffu) + bias);
            _a += float(xc[4]) * float(scale * uchar(ww.y & 0xffu) + bias);
            _a += float(xc[5]) * float(scale * uchar((ww.y >> 8) & 0xffu) + bias);
            _a += float(xc[6]) * float(scale * uchar((ww.y >> 16) & 0xffu) + bias);
            _a += float(xc[7]) * float(scale * uchar((ww.y >> 24) & 0xffu) + bias);
            result[j] += _a;
        }
                    }
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RV; ++j) {
        result[j] += simd_shuffle_down(result[j], 4);
        result[j] += simd_shuffle_down(result[j], 2);
        result[j] += simd_shuffle_down(result[j], 1);
    }
    if (k_lane == 0u && out_row < RNTOT) {
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {
            const uint v = v_lane * RV + j;
            if (v < RROWS) {
                
                if (is_shared) {
                    shared_logits[v] = bfloat(result[j]);
                } else {
                    logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);
                }
            }
        }
    }
    