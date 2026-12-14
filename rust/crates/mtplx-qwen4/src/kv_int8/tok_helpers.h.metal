
template <typename IdxPtr, typename OkPtr>
inline int32_t mtplx_resolve_row_tok(
    uint32_t slot,
    uint32_t eff_end,
    IdxPtr tok_idx_row,
    OkPtr tok_ok_row,
    uint32_t kv_len) {
  if (slot >= eff_end) {
    return -1;
  }
  if (!tok_ok_row[slot]) {
    return -1;
  }
  const int32_t tok = tok_idx_row[slot];
  if (tok < 0 || uint32_t(tok) >= kv_len) {
    return -1;
  }
  return tok;
}

template <typename IdxPtr, typename OkPtr>
inline int32_t mtplx_resolve_row_tok_strided(
    uint32_t slot,
    uint32_t eff_end,
    IdxPtr tok_idx_base,
    size_t idx_s1,
    OkPtr tok_ok_base,
    size_t ok_s1,
    uint32_t kv_len) {
  if (slot >= eff_end) {
    return -1;
  }
  if (!tok_ok_base[size_t(slot) * ok_s1]) {
    return -1;
  }
  const int32_t tok = tok_idx_base[size_t(slot) * idx_s1];
  if (tok < 0 || uint32_t(tok) >= kv_len) {
    return -1;
  }
  return tok;
}
