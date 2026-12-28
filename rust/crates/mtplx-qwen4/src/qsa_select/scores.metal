// The QSA indexer's block scores in one launch. Ported from
// mtplx/kernels/qsa_verify_select.py's _SCORES_SOURCE: relu of each head's
// product, the heads added in order, division by the head-dimension sqrt,
// the visible-block mask and the block tie-break.
//
// raw: [1, rows, heads, blocks] float32 score product.
// pos_start: [1] int32, divisor: [1] float32.
// scores: [rows, blocks] float32.

const uint row = thread_position_in_grid.y;
const uint stride = threads_per_grid.x;
const uint heads = raw_shape[2];
const uint blocks = raw_shape[3];
const int qpos = int(pos_start[0]) + int(row);
const int visible = (qpos + 1) / int(RATIO);
const float divisor_value = divisor[0];
const size_t base = size_t(row) * size_t(heads) * size_t(blocks);

for (uint block = thread_position_in_grid.x; block < blocks; block += stride) {
    float total = 0.0f;
    for (uint head = 0; head < heads; ++head) {
        const float value = raw[base + size_t(head) * size_t(blocks) + block];
        const float relu = metal::isnan(value) ? value : (value > 0.0f ? value : 0.0f);
        total = relu + total;
    }
    const float score = metal::precise::divide(total, divisor_value);
    const float kept = int(block) < visible ? score : -INFINITY;
    const float tie = float(block) * 1.0e-12f;
    scores[size_t(row) * size_t(blocks) + block] = kept - tie;
}
