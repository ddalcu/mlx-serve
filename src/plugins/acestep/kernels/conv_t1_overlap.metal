const int L_in = poly_shape[0];
const int C = bias_shape[0];
const int L_out = L_in * STRIDE;
const int c = int(thread_position_in_grid.x) * 4;
const int o = int(thread_position_in_grid.y);
if (c >= C || o >= L_out) return;

const int b = o / STRIDE;
const int r = o - b * STRIDE;
const int half_s = STRIDE >> 1;
const size_t stride_b = (size_t)(2 * STRIDE) * (size_t)C;

const size_t off0 = (size_t)b * stride_b + (size_t)(r + half_s) * (size_t)C + (size_t)c;
const float4 t0 = float4(float(poly[off0]), float(poly[off0 + 1]), float(poly[off0 + 2]), float(poly[off0 + 3]));
float4 t1 = float4(0.0f);
if (r < half_s) {
  if (b > 0) {
    const size_t off1 = (size_t)(b - 1) * stride_b + (size_t)(r + STRIDE + half_s) * (size_t)C + (size_t)c;
    t1 = float4(float(poly[off1]), float(poly[off1 + 1]), float(poly[off1 + 2]), float(poly[off1 + 3]));
  }
} else {
  if (b + 1 < L_in) {
    const size_t off1 = (size_t)(b + 1) * stride_b + (size_t)(r - half_s) * (size_t)C + (size_t)c;
    t1 = float4(float(poly[off1]), float(poly[off1 + 1]), float(poly[off1 + 2]), float(poly[off1 + 3]));
  }
}
const float4 bv = HAS_BIAS ? float4(float(bias[c]), float(bias[c + 1]), float(bias[c + 2]), float(bias[c + 3])) : float4(0.0f);
*(device vec<T, 4>*)(out + (size_t)o * (size_t)C + (size_t)c) = vec<T, 4>(t0 + t1 + bv);
