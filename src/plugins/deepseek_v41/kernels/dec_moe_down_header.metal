// One lane's affine contribution. Each 32-value unit lies in one scale group.
template <int ROWS, int K, int BITS, int GS, typename T>
inline float dec_down_routed(const device uint* w, const device T* scales, const device T* biases,
                             size_t row, const device T* a, uint first, uint step) {
  w += row * (K / 32) * BITS;
  scales += row * (K / GS);
  biases += row * (K / GS);
  float acc = 0.0f;
  for (uint u = first; u < uint(K / 32); u += step) {
    const device uint* wp = w + u * BITS;
    const uint g = u / (GS / 32);
    uint q[BITS];
    dec_affine_words<BITS>(wp, q);
    float xs = 0.0f, dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const device T* v = a + 32 * u + j * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float val = ROWS == 1 ? float(v[i]) : dec_up_bf(((const device uint*)v)[i / 2], i);
        const uint code = dec_up_field<BITS>(q, 8 * j + i);
        // Adjacent floats from 2^23 are exactly one apart.
        constexpr float base = 0x1p23f;
        const float weight = BITS < 4 ? as_type<float>(as_type<uint>(base) | code) - base : float(code);
        dot = fma(val, weight, dot);
        xs += val;
      }
    }
    acc = fma(float(scales[g]), dot, fma(float(biases[g]), xs, acc));
  }
  return acc;
}
