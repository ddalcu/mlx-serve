const uint col = 4 * (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup);
const uint run = threadgroup_position_in_grid.z;
if (run >= tile_count[0]) return;
const uint at = tiles[4 * run], base = tiles[4 * run + 1] * N + col, count = tiles[4 * run + 2];
uint rows[4];
for (uint m = 0; m < 4; ++m) {
  const uint i = at + min(m, count - 1);
  rows[m] = MAPPED ? lhs[i] : i;
}
const device uint* weights = w + base * (K / 8);
const device uint8_t* scales = s + base * (K / 32);
device bfloat* y = out + at * N + col;
switch (count) {
  case 1: nc_expert<1, N, K>(x, rows, weights, scales, y, thread_index_in_simdgroup); break;
  case 2: nc_expert<2, N, K>(x, rows, weights, scales, y, thread_index_in_simdgroup); break;
  case 3: nc_expert<3, N, K>(x, rows, weights, scales, y, thread_index_in_simdgroup); break;
  case 4: nc_expert<4, N, K>(x, rows, weights, scales, y, thread_index_in_simdgroup); break;
}
