const uint lane = thread_index_in_simdgroup;
const uint dim = thread_position_in_grid.y;
const uint row = thread_position_in_grid.z;
const uint splits = meta[4 + (row / 16) * 4];
const uint start = meta[3 + (row / 16) * 4] * 16 + (row % 16) * splits;
float peak = -metal::numeric_limits<float>::max();
for (uint d = lane; d < splits; d += 32) peak = max(peak, weight[(start + d) * 2]);
peak = simd_max(peak);
float sum = 0, y[8] = {};
for (uint d = lane; d < splits; d += 32) {
  const uint i = start + d;
  const float w = fast::exp(weight[i * 2] - peak);
  sum += w * weight[i * 2 + 1];
  for (int j = 0; j < 8; ++j) y[j] += float(part[i * 256 + dim * 8 + j]) * w;
}
sum = simd_sum(sum);
for (int j = 0; j < 8; ++j) {
  const float z = simd_sum(y[j]);
  if (lane == 0) out[row * 256 + dim * 8 + j] = bfloat(sum == 0 ? z : z / sum);
}
