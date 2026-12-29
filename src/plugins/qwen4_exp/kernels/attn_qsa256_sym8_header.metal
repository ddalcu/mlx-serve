// Adapted from Sushi, MIT. Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu.
#ifndef MSV_QSA_SYM8_UNPACK_HEADER
#define MSV_QSA_SYM8_UNPACK_HEADER
// Reject sentinels and incomplete/future blocks before multiplying a block ID.
inline int msv_sym8_pos(const device int* blk, int vi, int sel_len, int tail_start, int ratio) {
  if (vi >= sel_len) return tail_start + (vi - sel_len);
  const int b = blk[vi / ratio];
  return (b >= 0 && b < tail_start / ratio) ? (b * ratio + vi % ratio) : -1;
}
template <typename T>
inline uint4 msv_qsa_unpack8_sym8(const device uint32_t* wq, const device half* sc, int c8, int gs) {
  const int g = (gs == 32) ? (c8 >> 2) : ((gs == 16) ? (c8 >> 1) : ((c8 * 8) / gs));
  const float raw_s = float(sc[g]);
  const float sj = metal::isfinite(raw_s) ? raw_s : 0.0f;
  const packed_uint2 w = *((const device packed_uint2*)(wq + c8 * 2));
  const char4 b0 = as_type<char4>(w[0]);
  const char4 b1 = as_type<char4>(w[1]);
  const vec<T, 2> p0(T(float(b0.x) * sj), T(float(b0.y) * sj));
  const vec<T, 2> p1(T(float(b0.z) * sj), T(float(b0.w) * sj));
  const vec<T, 2> p2(T(float(b1.x) * sj), T(float(b1.y) * sj));
  const vec<T, 2> p3(T(float(b1.z) * sj), T(float(b1.w) * sj));
  return uint4(as_type<uint>(p0), as_type<uint>(p1), as_type<uint>(p2), as_type<uint>(p3));
}
#endif
