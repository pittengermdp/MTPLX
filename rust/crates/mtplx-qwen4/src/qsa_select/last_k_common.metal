
#include <metal_stdlib>
using namespace metal;

// An integer that orders float32 values as the library's sort does: larger
// value, larger key; -0 and +0 one key; every NaN the highest key.
inline uint mtplx_sort_key(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0xFFFFFFFFu;
    }
    if ((bits << 1) == 0u) {
        bits = 0u;
    }
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}
