
























using namespace metal;
using namespace mtplx;

namespace {

constant constexpr uint32_t kW4A8BM = 32u;
constant constexpr uint32_t kW4A8BN = 64u;
constant constexpr uint32_t kW4A8BK = 32u;
#if !MTPLX_HAS_METAL4_MPP
constant constexpr uint32_t kW4A8NumSGs = 4u;
#endif
constant constexpr uint32_t kQuantThreads = 256u;
constant constexpr uint32_t kQuantNumSGs = 8u;

inline int8_t unpack_recentered_w_i8(
    const device uint32_t* w_row,
    uint32_t k,
    uint32_t w_bits,
    bool xor_recentered) {
  const uint32_t raw = unpack_affine_q(w_row, k, w_bits);
  if (w_bits == 8u) {
    if (xor_recentered) {
      
      return int8_t(raw & 0xFFu);
    }
    return int8_t(int32_t(raw) - 128);
  }
  
  if (xor_recentered) {
    
    const int32_t s4 = ((raw & 0x8u) != 0u) ? (int32_t(raw) - 16) : int32_t(raw);
    return int8_t(s4);
  }
  return int8_t(int32_t(raw) - 8);
}

inline float load_io_elem(
    const device float* f32_ptr,
    const device uint16_t* u16_ptr,
    uint64_t idx,
    uint32_t io_dtype) {
  if (io_dtype == 2u) {
    return f32_ptr[idx];
  }
  return load_f16_or_bf16(u16_ptr, idx, io_dtype == 1u);
}

inline void store_io_elem(
    device float* f32_ptr,
    device uint16_t* u16_ptr,
    uint64_t idx,
    float val,
    uint32_t io_dtype) {
  if (io_dtype == 2u) {
    f32_ptr[idx] = val;
  } else {
    store_f16_or_bf16(u16_ptr, idx, val, io_dtype == 1u);
  }
}

#if MTPLX_HAS_METAL4_MPP
struct W4A8TgStorage {
  int8_t a[kW4A8BM * kW4A8BK];      
  int8_t w[kW4A8BN * kW4A8BK];      
  int32_t a_sum[kW4A8BM];           
  float s_w[kW4A8BN];               
  float b_eff[kW4A8BN];             
};                                  
#else
struct W4A8TgStorage {
  float a[kW4A8BM * kW4A8BK];       
  float w[kW4A8BN * kW4A8BK];       
  float c8x8[kW4A8NumSGs * 64u];    
  int32_t a_sum[kW4A8BM];           
  float s_w[kW4A8BN];               
  float b_eff[kW4A8BN];             
};                                  
#endif

static_assert(sizeof(W4A8TgStorage) <= kMoePanelMaxTgBytes,
              "mtplx_smode_w4a8_prefill exceeded 18 KiB threadgroup memory ceiling");

}  








