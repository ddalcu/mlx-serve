const uint col = 4 * (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup);
const uint at = threadgroup_position_in_grid.z, base = ids[at] * N + col, row = at / PICKS;
const uint lane = thread_index_in_simdgroup;
const float my_val = nc_expert_lane_sum<1, K>(x, &row, w + size_t(base) * (K / 8), s + size_t(base) * (K / 32), lane);
if (lane < 4) {
  out[size_t(at) * size_t(N) + col + lane] = nc_clamped_relu2<bfloat>(float(bfloat(my_val)), params[0], params[1]);
}
