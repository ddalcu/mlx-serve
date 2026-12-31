const uint col = 4 * (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup);
const uint at = threadgroup_position_in_grid.z, base = ids[at] * N + col, row = at / PICKS;
nc_expert<1, N, K>(x, &row, w + base * (K / 8), s + base * (K / 32), out + at * N + col, thread_index_in_simdgroup);
