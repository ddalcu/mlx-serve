const uint row = threadgroup_position_in_grid.z;
const uint row0 = threadgroup_position_in_grid.y * 4;
const uint pick = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint p = row * PICKS + pick;
const uint e = ids[p];
const int base = off[e];
const uint words = uint(off[e + 1] - base) >> 3;
auto wb = w + size_t(base) * (N / 8) + size_t(row0) * words;
auto sb = s + (size_t(e) * N + row0) * (K / 32) + lane / 2;
auto spans = seg + size_t(e) * (K / 16);
auto hr = hc + size_t(p) * CAP;
float sums[4];
nc_compact_down_sums<K>(hr, wb, sb, spans, words, lane, sums);
threadgroup float tg_part[PICKS][4];
float vals[4];
for (uint r = 0; r < 4; ++r) vals[r] = simd_sum(sums[r]);
if (lane == 0) {
    const float wt = wts[p];
    for (uint r = 0; r < 4; ++r) tg_part[pick][r] = float(bfloat(vals[r])) * wt;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (pick == 0 && lane < 4) {
    out[size_t(row) * size_t(N) + size_t(row0 + lane)] = nc_col_reduce_picks<PICKS, 4>(&tg_part[0][lane]);
}
