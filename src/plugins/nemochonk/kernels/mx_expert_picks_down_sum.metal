const uint col = 4 * threadgroup_position_in_grid.y;
const uint row = threadgroup_position_in_grid.z;
const uint p = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint at = row * PICKS + p;
const uint base = ids[at] * N + col;
float sums[1][4];
nc_expert_sums<1, K>(act, &at, w + size_t(base) * (K / 8), s + size_t(base) * (K / 32), sums, lane);
threadgroup float tg_part[PICKS][4];
float vals[4];
for (uint r = 0; r < 4; ++r) vals[r] = simd_sum(sums[0][r]);
if (lane == 0) {
  const float wt = wts[at];
  for (uint r = 0; r < 4; ++r) tg_part[p][r] = float(bfloat(vals[r])) * wt;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (p == 0 && lane < 4) {
  out[size_t(row) * size_t(N) + size_t(col + lane)] = nc_col_reduce_picks<PICKS, 4>(&tg_part[0][lane]);
}
