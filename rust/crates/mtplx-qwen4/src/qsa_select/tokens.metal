// The QSA indexer's rows-gather token lists in one launch. Ported from
// mtplx/kernels/qsa_verify_select.py's _TOKENS_SOURCE.
//
// top: [rows, k] int32 chosen block ids (argpartition's last k, no order).
// pos_start: [1] int32.
// token_idx/token_ok: [rows, k * RATIO + RATIO].

const uint row = thread_position_in_grid.y;
const uint stride = threads_per_grid.x;
const uint k = top_shape[1];
const uint width = k * uint(RATIO) + uint(RATIO);
const int qpos = int(pos_start[0]) + int(row);
const int visible = (qpos + 1) / int(RATIO);
const size_t base = size_t(row) * size_t(width);

for (uint c = thread_position_in_grid.x; c < width; c += stride) {
    int token;
    bool ok;
    if (c < k * uint(RATIO)) {
        const int block = top[size_t(row) * size_t(k) + c / uint(RATIO)];
        ok = block < visible;
        token = block * int(RATIO) + int(c % uint(RATIO));
    } else {
        token = visible * int(RATIO) + int(c - k * uint(RATIO));
        ok = token <= qpos;
    }
    token_idx[base + c] = ok ? token : 0;
    token_ok[base + c] = ok;
}
