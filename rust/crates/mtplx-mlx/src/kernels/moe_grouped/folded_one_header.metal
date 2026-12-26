
    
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

    constant constexpr uint ROWS = 1u;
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
    
    
    inline void s_qdot_pair(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb
    ) {
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        sum += x[4]; sum += x[5]; sum += x[6]; sum += x[7];
        aa += x0 * uchar(wa.x & 0xffu); aa += x1 * uchar((wa.x >> 8) & 0xffu);
        aa += x2 * uchar((wa.x >> 16) & 0xffu); aa += x3 * uchar((wa.x >> 24) & 0xffu);
        aa += x4 * uchar(wa.y & 0xffu); aa += x5 * uchar((wa.y >> 8) & 0xffu);
        aa += x6 * uchar((wa.y >> 16) & 0xffu); aa += x7 * uchar((wa.y >> 24) & 0xffu);
        ab += x0 * uchar(wb.x & 0xffu); ab += x1 * uchar((wb.x >> 8) & 0xffu);
        ab += x2 * uchar((wb.x >> 16) & 0xffu); ab += x3 * uchar((wb.x >> 24) & 0xffu);
        ab += x4 * uchar(wb.y & 0xffu); ab += x5 * uchar((wb.y >> 8) & 0xffu);
        ab += x6 * uchar((wb.y >> 16) & 0xffu); ab += x7 * uchar((wb.y >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void s_qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        sum += x[4]; sum += x[5]; sum += x[6]; sum += x[7];
        aa += x0 * uchar(wa.x & 0xffu); aa += x1 * uchar((wa.x >> 8) & 0xffu);
        aa += x2 * uchar((wa.x >> 16) & 0xffu); aa += x3 * uchar((wa.x >> 24) & 0xffu);
        aa += x4 * uchar(wa.y & 0xffu); aa += x5 * uchar((wa.y >> 8) & 0xffu);
        aa += x6 * uchar((wa.y >> 16) & 0xffu); aa += x7 * uchar((wa.y >> 24) & 0xffu);
        ab += x0 * uchar(wb.x & 0xffu); ab += x1 * uchar((wb.x >> 8) & 0xffu);
        ab += x2 * uchar((wb.x >> 16) & 0xffu); ab += x3 * uchar((wb.x >> 24) & 0xffu);
        ab += x4 * uchar(wb.y & 0xffu); ab += x5 * uchar((wb.y >> 8) & 0xffu);
        ab += x6 * uchar((wb.y >> 16) & 0xffu); ab += x7 * uchar((wb.y >> 24) & 0xffu);
        ac += x0 * uchar(wc.x & 0xffu); ac += x1 * uchar((wc.x >> 8) & 0xffu);
        ac += x2 * uchar((wc.x >> 16) & 0xffu); ac += x3 * uchar((wc.x >> 24) & 0xffu);
        ac += x4 * uchar(wc.y & 0xffu); ac += x5 * uchar((wc.y >> 8) & 0xffu);
        ac += x6 * uchar((wc.y >> 16) & 0xffu); ac += x7 * uchar((wc.y >> 24) & 0xffu);
        ad += x0 * uchar(wd.x & 0xffu); ad += x1 * uchar((wd.x >> 8) & 0xffu);
        ad += x2 * uchar((wd.x >> 16) & 0xffu); ad += x3 * uchar((wd.x >> 24) & 0xffu);
        ad += x4 * uchar(wd.y & 0xffu); ad += x5 * uchar((wd.y >> 8) & 0xffu);
        ad += x6 * uchar((wd.y >> 16) & 0xffu); ad += x7 * uchar((wd.y >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }
    