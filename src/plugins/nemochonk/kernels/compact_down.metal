const uint p = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
const uint row0 = threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4;
const uint e = ids[p];
const int base = off[e];
const uint words = uint(off[e + 1] - base) >> 3;
auto wb = w + size_t(base) * (N / 8) + size_t(row0) * words;
auto sb = s + (size_t(e) * N + row0) * (K / 32) + lane / 2;
auto spans = seg + size_t(e) * (K / 16);
auto hr = hc + size_t(p) * CAP;
float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
for (uint k = 0; k < K / 512; ++k) {
    const uint span = spans[32 * k + lane];
    const uint mask = span >> 16, beg = span & 0xffffu;
    if (mask == 0u) continue;
    float a[16];
    uint t[16];
    uint n = 0u;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
        const bool live = ((mask >> j) & 1u) != 0u;
        t[j] = n;
        a[j] = live ? float(hr[beg + n]) : 0.0f;
        n += live ? 1u : 0u;
    }
    const uint sh = (beg & 7u) * 4u;
    for (uint r = 0; r < 4; ++r) {
        auto wp = wb + size_t(r) * words + (beg >> 3);
        const uint w0 = wp[0], w1 = wp[1], w2 = wp[2];
        const uint lo = (w0 >> sh) | ((w1 << 1) << (31u - sh));
        const uint hi = (w1 >> sh) | ((w2 << 1) << (31u - sh));
        float d[16];
        #pragma unroll
        for (uint j = 0; j < 16; ++j) {
            const uint nib = t[j] < 8u ? (lo >> (4u * t[j])) : (hi >> (4u * (t[j] - 8u)));
            d[j] = ((mask >> j) & 1u) != 0u ? dq4(nib) : 0.0f;
        }
        float accum = 0.0f;
        accum += (a[0] * d[0] + a[1] * d[1] + a[2] * d[2] + a[3] * d[3]);
        accum += (a[4] * d[4] + a[5] * d[5] + a[6] * d[6] + a[7] * d[7]);
        accum += (a[8] * d[8] + a[9] * d[9] + a[10] * d[10] + a[11] * d[11]);
        accum += (a[12] * d[12] + a[13] * d[13] + a[14] * d[14] + a[15] * d[15]);
        sums[r] += e8m0f(sb[r * (K / 32) + 16 * k]) * accum;
    }
}
for (uint r = 0; r < 4; ++r) {
    const float u = simd_sum(sums[r]);
    if (lane == 0) out[size_t(p) * N + row0 + r] = bfloat(u);
}
