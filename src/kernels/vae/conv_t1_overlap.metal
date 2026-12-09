const int L_in = poly_shape[0];
const int C = bias_shape[0];
const int PAD = (STRIDE + 1) >> 1;
const int L_out = L_in * STRIDE + STRIDE - 2 * PAD;
const int c = int(thread_position_in_grid.x) * 4;
const int o = int(thread_position_in_grid.y);
if (c >= C || o >= L_out) return;

const int u = o + PAD;
const int q = u / STRIDE;
const int m = u - q * STRIDE;
const size_t stride_b = (size_t)(2 * STRIDE) * (size_t)C;
float4 acc = HAS_BIAS ? float4(float(bias[c]), float(bias[c + 1]), float(bias[c + 2]), float(bias[c + 3])) : float4(0.0f);
if (q < L_in) {
  const size_t off0 = (size_t)q * stride_b + (size_t)m * (size_t)C + (size_t)c;
  acc += float4(float(poly[off0]), float(poly[off0 + 1]), float(poly[off0 + 2]), float(poly[off0 + 3]));
}
if (q > 0) {
  const size_t off1 = (size_t)(q - 1) * stride_b + (size_t)(m + STRIDE) * (size_t)C + (size_t)c;
  acc += float4(float(poly[off1]), float(poly[off1 + 1]), float(poly[off1 + 2]), float(poly[off1 + 3]));
}
*(device vec<T, 4>*)(out + (size_t)o * (size_t)C + (size_t)c) = vec<T, 4>(acc);
