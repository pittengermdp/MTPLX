
    
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    inline uint route_sort_key(bfloat v, uint idx) {
        const ushort u = as_type<ushort>(v);
        const ushort k = (u & 0x8000u) ? ushort(~u) : ushort(u | 0x8000u);
        return (uint(k) << 16) | idx;
    }
    inline bfloat decode_sort_key(uint key) {
        const ushort k = ushort(key >> 16);
        const ushort u = (k & 0x8000u) ? ushort(k & 0x7FFFu) : ushort(~k);
        return as_type<bfloat>(u);
    }

    
    #if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
    #if __has_builtin(__builtin_nontemporal_load)
    #define MTPLX_STREAM_LOAD_ACTIVE 1
    #endif
    #endif
    template <typename T>
    inline T mtplx_stream_load(const device T* ptr) {
    #if defined(MTPLX_STREAM_LOAD_ACTIVE)
        return __builtin_nontemporal_load(ptr);
    #else
        return *ptr;
    #endif
    }

    constant constexpr uint ROWS = @ROWS@u;
    constant constexpr uint EXPERTS = 256u;
    constant constexpr uint ROW_WARPS = 2u;
    constant constexpr uint HIDDEN = 2048u;
    constant constexpr uint INTER = 512u;
    constant constexpr uint FUSED_OUT = 1024u;
    constant constexpr uint TOP_K = 8u;
    constant constexpr uint SPLITS = 2u;
    constant constexpr uint SLOTS_PER_TG = 4u;
    constant constexpr uint GROUP_SIZE = 32u;
    constant constexpr uint VPT = 16u;
    constant constexpr uint BLK = 512u;
    constant constexpr uint WBYTES = 1024u;
    constant constexpr uint GPROW = 64u;
    constant constexpr uint BPT = 8u;
    
    #ifndef MTPLX_LM4_MAG_DEFINED
    #define MTPLX_LM4_MAG_DEFINED
    constant half kLm4Mag[8] = {
        0.12841796875h, 0.387939453125h, 0.65673828125h, 0.9423828125h,
        1.255859375h,   1.6181640625h,   2.068359375h,   2.732421875h
    };
    constant half kLm4Lut16[16] = {
        0.12841796875h,  0.387939453125h,  0.65673828125h,  0.9423828125h,
        1.255859375h,    1.6181640625h,    2.068359375h,    2.732421875h,
       -0.12841796875h, -0.387939453125h, -0.65673828125h, -0.9423828125h,
       -1.255859375h,   -1.6181640625h,   -2.068359375h,   -2.732421875h
    };
    constant constexpr float kInvSqrt32 = 0.17677669529663687f;
    #endif

    inline half r_lm4_decode_nibble(ushort my_mag, uint q) {
        (void)my_mag;
        return kLm4Lut16[q & 15u];
    }

    inline float r_lm4_dot8(uint word, const thread float* xv, ushort my_mag) {
        float acc = 0.0f;
        acc = fma(xv[0], float(r_lm4_decode_nibble(my_mag, word)), acc);
        acc = fma(xv[1], float(r_lm4_decode_nibble(my_mag, word >> 4u)), acc);
        acc = fma(xv[2], float(r_lm4_decode_nibble(my_mag, word >> 8u)), acc);
        acc = fma(xv[3], float(r_lm4_decode_nibble(my_mag, word >> 12u)), acc);
        acc = fma(xv[4], float(r_lm4_decode_nibble(my_mag, word >> 16u)), acc);
        acc = fma(xv[5], float(r_lm4_decode_nibble(my_mag, word >> 20u)), acc);
        acc = fma(xv[6], float(r_lm4_decode_nibble(my_mag, word >> 24u)), acc);
        acc = fma(xv[7], float(r_lm4_decode_nibble(my_mag, word >> 28u)), acc);
        return acc;
    }
    
    inline void r_load_x(
        const device bfloat* x,
        const device int8_t* sg,
        uint lane,
        thread float* xt
    ) {
        (void)lane;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {
            xt[i] = float(x[i]) * float(sg[i]);
        }
        
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; i += 2u) {
            const float a = xt[i], b = xt[i + 1u];
            xt[i] = a + b; xt[i + 1u] = a - b;
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 16u; base += 4u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 2u];
                xt[base + j] = a + b; xt[base + j + 2u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 16u; base += 8u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 4u];
                xt[base + j] = a + b; xt[base + j + 4u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float a = xt[j], b = xt[j + 8u];
            xt[j] = a + b; xt[j + 8u] = a - b;
        }
        const bool is_hi = (lane & 1u) != 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const float v = xt[j];
            const float peer = simd_shuffle_xor(v, ushort(1u));
            xt[j] = (is_hi ? (peer - v) : (v + peer)) * kInvSqrt32;
        }
    }

    inline float r_lm4_dot16(uint2 w, const thread float* xt, ushort my_mag) {
        return r_lm4_dot8(w.x, xt, my_mag) + r_lm4_dot8(w.y, xt + 8, my_mag);
    }

    inline void r_qdot_pair(
        const device bfloat* x,
        const device int8_t* sg,
        uint lane, ushort my_mag,
        uint2 wa, float sca, thread float& ra,
        uint2 wb, float scb, thread float& rb
    ) {
        float xt[16];
        r_load_x(x, sg, lane, xt);
        ra = fma(sca, r_lm4_dot16(wa, xt, my_mag), ra);
        rb = fma(scb, r_lm4_dot16(wb, xt, my_mag), rb);
    }

    inline void r_qdot_quad(
        const device bfloat* x,
        const device int8_t* sg,
        uint lane, ushort my_mag,
        uint2 wa, float sca, thread float& ra,
        uint2 wb, float scb, thread float& rb,
        uint2 wc, float scc, thread float& rc,
        uint2 wd, float scd, thread float& rd
    ) {
        float xt[16];
        r_load_x(x, sg, lane, xt);
        ra = fma(sca, r_lm4_dot16(wa, xt, my_mag), ra);
        rb = fma(scb, r_lm4_dot16(wb, xt, my_mag), rb);
        rc = fma(scc, r_lm4_dot16(wc, xt, my_mag), rc);
        rd = fma(scd, r_lm4_dot16(wd, xt, my_mag), rd);
    }
    
    