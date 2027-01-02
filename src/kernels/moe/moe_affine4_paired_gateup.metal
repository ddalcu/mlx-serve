const uint lane = thread_index_in_simdgroup;
const uint combo = thread_position_in_grid.z;
const uint expert = inds[combo];
const uint mate = mlxserve_a4_mate(combo, lane, expert, inds[lane], inds[lane + 32]);
if (mate == 65) return;
constexpr uint K = 2048, N = 512;
const uint col = thread_position_in_grid.y * ROWS;
const uint row = expert * N + col;

// Keep the solo kernel's two eight-term accumulators and its final rounding.
auto dot16 = [](uint2 w, thread const float* x) {
  half2 lo[4], hi[4];
  for (int j = 0; j < 4; ++j) {
    lo[j] = mlxserve_a4_codes(w.x, j);
    hi[j] = mlxserve_a4_codes(w.y, j);
  }
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float(lo[j % 4][j / 4]);
    b += x[8 + j] * float(hi[j % 4][j / 4]);
  }
  return a + b;
};
float gate[2][ROWS] = {}, up[2][ROWS] = {};
auto project = [&](auto count) {
  constexpr int M = decltype(count)::value;
  for (uint k = lane * 16; k < K; k += 512) {
    float xr[M][16], sum[M] = {};
    for (int i = 0; i < M; ++i) {
      const uint pos = ((i == 0 ? combo : mate) / 8) * K + k;
      for (int j = 0; j < 16; ++j) {
        xr[i][j] = float(x[pos + j]);
        sum[i] += xr[i][j];
      }
    }
    for (int r = 0; r < ROWS; ++r) {
      const uint sg = ((row + r) * K + k) / 64;
      const uint c = ((row + r) * K + k) / 16;
      const uint2 gw = ((const device packed_uint2*)wg_q)[c];
      const uint2 uw = ((const device packed_uint2*)wu_q)[c];
      for (int i = 0; i < M; ++i) {
        gate[i][r] += float(g_scales[sg]) * dot16(gw, xr[i]) + float(g_biases[sg]) * sum[i];
        up[i][r] += float(u_scales[sg]) * dot16(uw, xr[i]) + float(u_biases[sg]) * sum[i];
      }
    }
  }
  for (int i = 0; i < M; ++i) {
    for (int r = 0; r < ROWS; ++r) {
      const T g = T(simd_sum(gate[i][r]));
      const T u = T(simd_sum(up[i][r]));
      if (lane == 0) y[(i == 0 ? combo : mate) * N + col + r] = (g * sigtab[as_type<ushort>(g)]) * u;
    }
  }
};
if (mate < 64) project(metal::integral_constant<int, 2>{});
else project(metal::integral_constant<int, 1>{});
