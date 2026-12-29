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
float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (uint k = 0; k < K / 512; ++k) {
    float v[16];
    for (uint j = 0; j < 16; ++j) v[j] = float(xp[512 * k + j]);
    for (uint r = 0; r < 4; ++r) {
        const uint w0 = wp[r * (K / 8) + 64 * k], w1 = wp[r * (K / 8) + 64 * k + 1];
        float accum = 0.0f;
        accum += (v[0] * dq4(w0) + v[1] * dq4(w0 >> 4) + v[2] * dq4(w0 >> 8) + v[3] * dq4(w0 >> 12));
        accum += (v[4] * dq4(w0 >> 16) + v[5] * dq4(w0 >> 20) + v[6] * dq4(w0 >> 24) + v[7] * dq4(w0 >> 28));
        accum += (v[8] * dq4(w1) + v[9] * dq4(w1 >> 4) + v[10] * dq4(w1 >> 8) + v[11] * dq4(w1 >> 12));
        accum += (v[12] * dq4(w1 >> 16) + v[13] * dq4(w1 >> 20) + v[14] * dq4(w1 >> 24) + v[15] * dq4(w1 >> 28));
        sums[r] += e8m0f(sp[r * (K / 32) + 16 * k]) * accum;
    }
}
for (uint r = 0; r < 4; ++r) {
    const float u = simd_sum(sums[r]);
    if (lane == 0) out[orow + r] = bfloat(u);
}
