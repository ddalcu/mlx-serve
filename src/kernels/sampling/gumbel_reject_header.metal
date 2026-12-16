static inline uint msv_float_key(float x) {
  const uint u = as_type<uint>(x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
static inline float msv_draw_unkey(uint k) {
  return as_type<float>((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}
static inline float msv_draw_val(float raw, float inv_t) {
  if (!(raw == raw)) return -INFINITY;
  if (raw == INFINITY) return FLT_MAX;
  const float x = raw * inv_t;
  if (x == 0.0f) return 0.0f;
  return metal::min(x, as_type<float>(0x7f7ffffeu));
}
static inline uint msv_draw_mix(uint h) {
  h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
  return h;
}
static inline float msv_draw_gumbel(uint id, uint k0, uint k1) {
  const uint h = msv_draw_mix(msv_draw_mix(id * 0x9E3779B1u + k0) + k1);
  const float u = (float(h >> 9) + 0.5f) * 1.1920928955078125e-7f;
  return -metal::precise::log(-metal::precise::log(u));
}
static inline float msv_draw_unif(uint k0, uint k1) {
  const uint h = msv_draw_mix(msv_draw_mix(k0) + k1);
  return (float(h >> 9) + 0.5f) * 1.1920928955078125e-7f;
}
static inline float msv_filter_prob(float raw_logit, uint id, float inv_t, float m, float inv_z, uint last_k, uint last_i) {
  if (!(m > -INFINITY)) return (id == 0u) ? 1.0f : 0.0f;
  const float v = msv_draw_val(raw_logit, inv_t);
  if (!(v > -INFINITY)) return 0.0f;
  const uint k = msv_float_key(v);
  if (k > last_k || (k == last_k && id <= last_i)) {
    return metal::precise::exp(v - m) * inv_z;
  }
  return 0.0f;
}
static inline uint msv_draw_bin(float m, float v) { return uint(metal::min(m - v, 31.0f)); }
#define SD_CAP uint(TG)
#define SD_VAL(j) msv_draw_val(float(use_d ? d_logits[base + (j)] : v_logits[base + (j)]), inv_t)
#define SD_INK ((!do_k) || k > kth || (k == kth && (base_k + ko++) < tk))
#define SD_BARRIER threadgroup_barrier(metal::mem_flags::mem_threadgroup)
#define SD_SHIFT(r) ((r) < 6u ? 27u - 5u * (r) : 0u)
#define SD_BINS(r) ((r) < 6u ? 32u : 4u)
#define SD_UP(r) ((r) < 6u ? 32u - 5u * (r) : 2u)
#define SD_BASE(out_v, expr, with_ink) { uint c_ = 0u; uint ko = 0u; for (uint j = 0u; j < n; ++j) { const uint k = msv_float_key(SD_VAL(j)); const bool ink = with_ink && SD_INK; (void)ink; c_ += (expr) ? 1u : 0u; } \
  const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[0][sg] = tot_; SD_BARRIER; \
  uint b_ = pre_; for (uint g = 0u; g < sg; ++g) b_ += pu[0][g]; out_v = b_; SD_BARRIER; }
