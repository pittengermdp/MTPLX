
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    inline void rt_qdot_pair(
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

    inline void rt_qdot_quad(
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
    
    inline void sg_qdot_one(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra
    ) {
        float sum = 0.0f, aa = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
    }

    inline void sg_qdot_one_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra
    ) {
        if (count >= 4) {
            sg_qdot_one(x, wa, sca, bia, ra);
            return;
        }
        float sum = 0.0f, aa = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
        }
        ra += sca * aa + sum * bia;
    }

    inline void sg_qdot_pair(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void sg_qdot_pair_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {
        if (count >= 4) {
            sg_qdot_pair(x, wa, sca, bia, ra, wb, scb, bib, rb);
            return;
        }
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }

    inline void sg_qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ac += x0 * uchar(wc & 0xffu); ac += x1 * uchar((wc >> 8) & 0xffu);
        ac += x2 * uchar((wc >> 16) & 0xffu); ac += x3 * uchar((wc >> 24) & 0xffu);
        ad += x0 * uchar(wd & 0xffu); ad += x1 * uchar((wd >> 8) & 0xffu);
        ad += x2 * uchar((wd >> 16) & 0xffu); ad += x3 * uchar((wd >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }

    inline void sg_qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {
        if (count >= 4) {
            sg_qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        for (int i = 0; i < count; ++i) {
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
            ac += xv * uchar((wc >> (8 * i)) & 0xffu);
            ad += xv * uchar((wd >> (8 * i)) & 0xffu);
        }
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }
    