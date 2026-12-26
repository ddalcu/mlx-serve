// Products [pairs, N] out of the rotated basis, an output row the sum of its TOP pairs by `weight` (`at`: their rows).
const uint lane = thread_position_in_grid.x;
const uint col = 128 * thread_position_in_grid.y + lane;
const uint row = thread_position_in_grid.z;
float4 sum = 0;
for (uint t = row * TOP; t < (row + 1) * TOP; ++t) {
  const size_t pair = SORTED ? uint(at[t]) : t;
  const size_t matrix = size_t(experts[pair]) * N + col;
  const float4 v = oqh_out(y + pair * N + col, rscale + matrix, osign + matrix, lane);
  // A statement of its own: contracted into the sum it would round once.
  const float4 part = WEIGHTED ? v * float(weight[t]) : v;
  sum += part;
}
device T* to = out + size_t(row) * N + col;
for (int p = 0; p < 4; ++p) to[32 * p] = T(sum[p]);
