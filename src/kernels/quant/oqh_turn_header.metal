/// 128 values, `v[p]` at `32 p + lane`, through the unscaled Walsh-Hadamard: strides ascending, as MLX's.
inline float4 oqh_h128(float4 v, uint lane) {
  for (ushort m = 1; m < 32; m <<= 1) v = fma(lane & m ? -1.0f : 1.0f, v, simd_shuffle_xor(v, m));
  v = float4(v.xz + v.yw, v.xz - v.yw).xzyw;
  return float4(v.xy + v.zw, v.xy - v.zw);
}

/// 1 / sqrt(n) of a power of two, correctly rounded.
constexpr float oqh_norm(int n) {
  float s = n & 0x2AAAAAAA ? M_SQRT1_2_F : 1.0f;
  for (; n > 3; n >>= 2) s *= 0.5f;
  return s;
}

template <typename P>
inline float4 oqh_load(const device P* p) {
  return float4(p[0], p[32], p[64], p[96]);
}

/// Four of a product's values out of the rotated basis: an f16 product is 1/256 and unscaled (`oqh.metal`'s EXPAND).
template <typename P>
inline float4 oqh_out(const device P* y, const device float* scale, const device int8_t* sign, uint lane) {
  float4 v = oqh_load(y);
  if (sizeof(P) == 2) v *= oqh_load(scale) * 256.0f;
  return oqh_h128(v, lane) * oqh_norm(128) * oqh_load(sign);
}
