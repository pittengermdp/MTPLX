
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Total order for the block/dense output network: selected blocks by
// ascending id, followed by invalid/padded lanes.
inline bool qsa_index_before(
    uint a_index, bool a_valid, uint b_index, bool b_valid) {
    if (a_valid != b_valid) {
        return a_valid;
    }
    return a_index < b_index;
}

// MLX's Metal ArgPartition currently delegates to its stable ascending merge
// sort.  The v2.10 rows-gather lane consumes the final K indices directly, so
// its selected valid blocks appear in ascending adjusted-score order.  Equal
// values preserve input order, which is ascending block id.  Keep invalid
// lanes after valid lanes inside the network; the epilogue places the exact
// number of selected masked fillers before the winners.
inline bool qsa_row_score_before(
    float a_score,
    uint a_index,
    bool a_valid,
    float b_score,
    uint b_index,
    bool b_valid) {
    if (a_valid != b_valid) {
        return a_valid;
    }
    if (!a_valid) {
        return a_index < b_index;
    }
    bool a_nan = metal::isnan(a_score);
    bool b_nan = metal::isnan(b_score);
    if (a_nan || b_nan) {
        if (a_nan != b_nan) {
            return !a_nan;
        }
        return a_index < b_index;
    }
    if (a_score < b_score) {
        return true;
    }
    if (b_score < a_score) {
        return false;
    }
    return a_index < b_index;
}

// Monotonic IEEE-754 mapping: numerically larger finite floats produce larger
// unsigned keys. Appending the block id makes the 64-bit key unique and mirrors
// v2.10's stable ascending GPU sort followed by a final-K slice: if the
// 1e-12 adjustment itself rounds away, the later/higher id wins the cutoff.
inline uint qsa_float_order_key(float value) {
    if (metal::isnan(value)) {
        return 0xffffffffu;
    }
    const uint bits = (value == 0.0f) ? 0u : as_type<uint>(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

inline float qsa_order_key_to_float(uint key) {
    if (key == 0xffffffffu) {
        return NAN;
    }
    const uint bits = (key & 0x80000000u) != 0 ? (key ^ 0x80000000u) : ~key;
    return as_type<float>(bits);
}

inline ulong qsa_composite_key(float adjusted_score, uint block_id) {
    return (ulong(qsa_float_order_key(adjusted_score)) << 32) |
           ulong(block_id);
}

// MLX's NAX float32 GEMM path truncates each operand to a 10-bit mantissa
// before fp32 accumulation, but the legacy GEMV route remains full fp32.
// A uniform runtime mask mirrors that eager-matmul contract without adding a
// query-row or logical-history specialization to the Python kernel cache.
inline float qsa_mlx_gemm_operand(float value, uint operand_mask) {
    return as_type<float>(as_type<uint>(value) & operand_mask);
}

// BACKING_BLOCKS is read from scores_shape at run time.
constant constexpr uint TOP_K = 512;
constant constexpr uint RATIO = 4;
constant constexpr uint LANES = 32;
constant constexpr uint DIGIT_BITS = 4;
constant constexpr uint DIGIT_PASSES = 8;
constant constexpr uint DIGIT_VECS = 4;
constant constexpr uint CANDIDATES = 32;
