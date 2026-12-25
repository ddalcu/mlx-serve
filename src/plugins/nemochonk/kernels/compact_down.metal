const uint p = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
const uint row0 = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
const uint e = ids[p];
const int base = off[e];
const uint words = uint(off[e + 1] - base) >> 3;
auto wb = w + size_t(base) * (N / 8) + size_t(row0) * words;
auto sb = s + (size_t(e) * N + row0) * (K / 32) + lane / 2;
auto spans = seg + size_t(e) * (K / 16);
auto hr = hc + size_t(p) * CAP;
float sums[4];
nc_compact_down_sums<K>(hr, wb, sb, spans, words, lane, sums);
for (uint r = 0; r < 4; ++r) {
    const float u = simd_sum(sums[r]);
    if (lane == 0) out[size_t(p) * N + row0 + r] = bfloat(u);
}
