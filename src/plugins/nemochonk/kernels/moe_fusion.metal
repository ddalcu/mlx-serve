// Shared clamped-ReLU² activation and MLX col_reduce_small summation order.
template <typename OutT>
inline OutT nc_clamped_relu2(float v, float C, float inv_C) {
  float y = 0.0f;
  if (v > 0.0f) {
    float c = C * metal::precise::tanh(v * inv_C);
    if constexpr (metal::is_same_v<OutT, bfloat>) c = float(bfloat(c));
    y = c * c;
  } else if (v != v) {
    y = v;
  }
  return OutT(y);
}

// Match MLX col_reduce_small reduction order (threadgroup_y = min(8, PICKS));
// PICKS == 1 takes MLX's identity path (preserving -0.0f), while PICKS >= 2 seeds at +0.0f.
template <uint PICKS, uint STRIDE = 1, typename Ptr>
inline float nc_col_reduce_picks(Ptr part) {
  if constexpr (PICKS == 1) return part[0];
  constexpr uint ty = (PICKS < 8) ? PICKS : 8;
  float total = 0.0f;
  for (uint r = 0; r < PICKS; r += ty) total = part[r * STRIDE] + total;
  for (uint j = 1; j < ty; ++j) {
    float pj = 0.0f;
    for (uint r = j; r < PICKS; r += ty) pj = part[r * STRIDE] + pj;
    total = pj + total;
  }
  return total;
}
