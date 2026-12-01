// PF_INT8 >= 1: w8a8's activation rotate and quantize (`kernels/dit/w8a8_rq.metal`), the same operations in the same
// order, for a producer that holds its rows. A SIMD group takes a block of 256 of a row, each lane 8 contiguous values
// already times w8a8's +-1 vector: `msv_rq_rotate` applies the block's Hadamard transform and the 1/16 scale and returns
// the block's amax; `msv_rq_scale` is a row's scale from its amax, `msv_rq_store` a lane's 8 codes under it. The test
// `inkling2 pf_int8: the producers' twins write w8a8's codes and scales of main's rows` holds these to its bytes.
inline float msv_rq_rotate(thread float (&v)[8], uint lane) {
  for (int h = 1; h < 8; h <<= 1)
    for (int p = 0; p < 8; p++) if ((p & h) == 0) { float a = v[p], b = v[p + h]; v[p] = a + b; v[p + h] = a - b; }
  for (uint m = 1; m < 32; m <<= 1) {
    const float sgn = (lane & m) ? -1.0f : 1.0f;
    for (int p = 0; p < 8; p++) v[p] = fma(sgn, v[p], simd_shuffle_xor(v[p], m));
  }
  float amax = 0.0f;
  for (int p = 0; p < 8; p++) { v[p] *= 0.0625f; amax = max(amax, abs(v[p])); }
  return simd_max(amax);
}
inline float msv_rq_scale(float amax) { return max(amax / 127.0f, 1.0e-20f); }
inline void msv_rq_store(thread const float (&v)[8], float sc, device int8_t* q) {
  const float inv = 1.0f / sc;
  char4 lo, hi;
  for (int p = 0; p < 4; p++) {
    lo[p] = char(clamp(rint(v[p] * inv), -127.0f, 127.0f));
    hi[p] = char(clamp(rint(v[p + 4] * inv), -127.0f, 127.0f));
  }
  *(device char4*)(q) = lo;
  *(device char4*)(q + 4) = hi;
}
