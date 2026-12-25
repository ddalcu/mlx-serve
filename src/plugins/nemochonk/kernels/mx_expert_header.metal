// MLX's qmv_fast_k_alignment assigns 16 inputs per lane at multiples of 512, otherwise 8.
// Keep its four-term dots and explicit fma order for every run length.
template <int M, int K>
inline void nc_expert_sums(const device bfloat* x, const thread uint* rows, const device uint* w,
                           const device uint8_t* s, thread float sums[M][4], uint lane) {
  constexpr uint words = K % 512 == 0 ? 2 : 1;
  for (uint m = 0; m < M; ++m)
    for (uint r = 0; r < 4; ++r) sums[m][r] = 0.0f;
  for (uint stripe = 0; stripe < K / (256 * words); ++stripe) {
    const uint start = (stripe * 32 + lane) * words;
    float dots[M][4] = {};
    for (uint i = start; i < start + words; ++i) {
      float v[M][8];
      for (uint m = 0; m < M; ++m)
        for (uint j = 0; j < 8; ++j) v[m][j] = float(x[rows[m] * K + i * 8 + j]);
      for (uint r = 0; r < 4; ++r) {
        const uint bits = w[r * (K / 8) + i];
        float d[8];
        for (uint j = 0; j < 8; ++j) d[j] = mlxserve_fp4_e2m1_value(bits >> (4 * j));
        for (uint m = 0; m < M; ++m) {
          const float lo = fma(v[m][3], d[3], fma(v[m][2], d[2], fma(v[m][1], d[1], v[m][0] * d[0])));
          const float hi = fma(v[m][7], d[7], fma(v[m][6], d[6], fma(v[m][5], d[5], v[m][4] * d[4])));
          dots[m][r] = (dots[m][r] + lo) + hi;
        }
      }
    }
    for (uint r = 0; r < 4; ++r) {
      const float scale = mlxserve_fp4_e8m0(s[r * (K / 32) + start / 4]);
      for (uint m = 0; m < M; ++m) sums[m][r] = fma(scale, dots[m][r], sums[m][r]);
    }
  }
}

template <int M, int N, int K>
inline void nc_expert(const device bfloat* x, const thread uint* rows, const device uint* w,
                      const device uint8_t* s, device bfloat* out, uint lane) {
  float sums[M][4];
  nc_expert_sums<M, K>(x, rows, w, s, sums, lane);
  for (uint m = 0; m < M; ++m)
    for (uint r = 0; r < 4; ++r) {
      const float value = simd_sum(sums[m][r]);
      if (lane == 0) out[m * N + r] = bfloat(value);
    }
}

template <int M, int K>
inline float nc_expert_lane_sum(const device bfloat* x, const thread uint* rows, const device uint* w,
                                const device uint8_t* s, uint lane) {
  float sums[M][4];
  nc_expert_sums<M, K>(x, rows, w, s, sums, lane);
  float mine = 0.0f;
  for (uint m = 0; m < M; ++m)
    for (uint r = 0; r < 4; ++r) {
      const float value = simd_sum(sums[m][r]);
      if (lane == m * 4 + r) mine = value;
    }
  return mine;
}
