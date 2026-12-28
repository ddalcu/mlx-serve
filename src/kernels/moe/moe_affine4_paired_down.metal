const uint lane = thread_index_in_simdgroup;
const uint combo = thread_position_in_grid.z;
const uint n = (thread_position_in_grid.y * 4 + lane / 8) * ROWS;
const uint sub = lane % 8;
const uint eid = inds[combo];
const uint mate = mlxserve_a4_mate(combo, lane, eid, inds[lane], inds[lane + 32]);
if (mate == 65) return;
const uint wbase = (eid * 2048 + n) * 64;
const uint gbase = (eid * 2048 + n) * 8;
// Keep down_reduce's four accumulators and eight-lane reduction order.
float v[ROWS][4] = {}, v2[ROWS][4] = {};
auto project = [&](bool dual) {
  for (int i = 0; i < 8; ++i) {
    const uint k = i * 64 + sub * 8;
    for (int r = 0; r < ROWS; ++r) {
      const uint packed = w_q[wbase + r * 64 + i * 8 + sub];
      const float sj = float(scales[gbase + r * 8 + i]);
      const float bj = float(biases[gbase + r * 8 + i]);
      for (int j = 0; j < 4; ++j) {
        const float2 w = float2(mlxserve_a4_codes(packed, j)) * sj + bj;
        v[r][j] += float(x[combo * 512 + k + j]) * w.x;
        v[r][j] += float(x[combo * 512 + k + j + 4]) * w.y;
        if (dual) {
          v2[r][j] += float(x[mate * 512 + k + j]) * w.x;
          v2[r][j] += float(x[mate * 512 + k + j + 4]) * w.y;
        }
      }
    }
  }
};
if (mate < 64) project(true); else project(false);
for (int r = 0; r < ROWS; ++r) {
  float acc = (v[r][0] + v[r][1]) + (v[r][2] + v[r][3]);
  float acc2 = (v2[r][0] + v2[r][1]) + (v2[r][2] + v2[r][3]);
  for (uint d = 4; d > 0; d >>= 1) {
    acc += simd_shuffle_xor(acc, ushort(d));
    acc2 += simd_shuffle_xor(acc2, ushort(d));
  }
  if (sub == 0) {
    y[combo * 2048 + n + r] = T(acc);
    if (mate < 64) y[mate * 2048 + n + r] = T(acc2);
  }
}
