inline float dq4(uint x) {
    return float(as_type<half>(ushort(((x & 7u) << 9) | ((x & 8u) << 12))) * 16384.0h);
}
inline float e8m0f(uint b) {
    return as_type<float>(b == 0u ? 0x400000u : b == 255u ? 0x7fc00000u : b << 23);
}

template <int K>
inline void nc_compact_up_sums(const device bfloat* xp, const device uint* wp,
                               const device uint8_t* sp, thread float sums[4]) {
    for (uint r = 0; r < 4; ++r) sums[r] = 0.0f;
    for (uint k = 0; k < uint(K / 512); ++k) {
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
}

template <int K>
inline void nc_compact_down_sums(const device bfloat* hr, const device uint* wb,
                                 const device uint8_t* sb, const device uint* spans,
                                 uint words, uint lane, thread float sums[4]) {
    for (uint r = 0; r < 4; ++r) sums[r] = 0.0f;
    for (uint k = 0; k < uint(K / 512); ++k) {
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
}
