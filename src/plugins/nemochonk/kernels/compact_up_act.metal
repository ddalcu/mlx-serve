const uint p = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
const uint row0 = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
const uint e = ids[p];
const int base = off[e];
const size_t orow = size_t(p) * CAP + row0;
if (row0 >= uint(off[e + 1] - base)) {
    if (lane < 4) out[orow + lane] = bfloat(0.0f);
    return;
}
auto wp = w + size_t(base + row0) * (K / 8) + 2 * lane;
auto sp = s + size_t(base + row0) * (K / 32) + lane / 2;
auto xp = x + size_t(p / TOPK) * K + 16 * lane;
float sums[4];
nc_compact_up_sums<K>(xp, wp, sp, sums);
float my_val = 0.0f;
for (uint r = 0; r < 4; ++r) {
    const float u = simd_sum(sums[r]);
    if (lane == r) my_val = u;
}
if (lane < 4) {
    out[orow + lane] = nc_clamped_relu2<bfloat>(float(bfloat(my_val)), params[0], params[1]);
}
