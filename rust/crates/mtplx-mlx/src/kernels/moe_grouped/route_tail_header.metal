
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
