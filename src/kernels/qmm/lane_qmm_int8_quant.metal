  // MLX's `affine_quantize_rows` (quantized_nax.h, MIT) for bf16 rows in groups
  // of 64: int8 codes in its K order (4-bit weights: each 8 values even ones
  // first), then per row the f32 group scales [KG] and the f32 sums of the
  // dequantized values [KG] (MLX keeps those as T hi and lo parts). Rows past
  // X's, up to the prefill's 64-row padding, quantize as zeros.
  constexpr short lanes = 8;
  constexpr int KG = K / 64;
  const uint simd_lid = thread_index_in_simdgroup;
  const int k = thread_position_in_grid.x * 8;
  const int row = thread_position_in_grid.y;
  const bool valid = k < K;
  const int64_t offset = int64_t(row) * K + k;
  const vec<bfloat, 8> v = valid && row < int(X_shape[0]) ? *(const device vec<bfloat, 8>*)(X + offset) : vec<bfloat, 8>(0);
  float amax = 0;
  for (short j = 0; j < 8; j++) {
    amax = max(amax, abs(float(v[j])));
  }
  for (short o = 1; o < lanes; o *= 2) {
    amax = max(amax, simd_shuffle_xor(amax, ushort(o)));
  }
  const float inv = amax > 0 ? 127.0f / amax : 0.0f;
  char4 lo, hi;
  int qsum = 0;
  for (short j = 0; j < 4; j++) {
    const short l = BITS == 4 ? 2 * j : j;
    const short h = BITS == 4 ? 2 * j + 1 : 4 + j;
    lo[j] = static_cast<char>(rint(float(v[l]) * inv));
    hi[j] = static_cast<char>(rint(float(v[h]) * inv));
    qsum += lo[j] + hi[j];
  }
  for (short o = 1; o < lanes; o *= 2) {
    qsum += simd_shuffle_xor(qsum, ushort(o));
  }
  if (!valid) {
    return;
  }
  ((device uint2*)XQ)[offset / 8] = uint2(as_type<uint>(lo), as_type<uint>(hi));
  if (simd_lid % lanes == 0) {
    const float scale = amax / 127.0f;
    const int g = k / 64;
    device float* xs = XS + int64_t(row) * 2 * KG;
    xs[g] = scale;
    xs[KG + g] = scale * qsum;
  }
