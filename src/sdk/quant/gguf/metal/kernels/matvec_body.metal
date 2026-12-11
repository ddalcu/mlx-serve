const uint lid = thread_index_in_simdgroup;
const uint r0 = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPT;
const uint nu = K / UNIT;
const uint z = threadgroup_position_in_grid.z;
if (M == 1 && UNIT == 64 && nu == 32 && sizeof(T) <= 2) {
    const device vec<T, 4> *xp = (const device vec<T, 4> *)(GG_X + lid * 64);
    GgDotT<T, 16> o;
    for (uint i = 0; i < 16; i++) o.x[i] = xp[i];
    const uint blk = lid / UPB;
    const uint sub = lid % UPB;
    for (uint r = 0; r < RPT; r++) {
        if (r0 + r >= N) break;
        o.acc = 0.0f;
        DEQ_AT(GG_W, r0 + r, blk, sub, o);
        const float total = simd_sum(o.acc.x + o.acc.y + o.acc.z + o.acc.w);
        if (lid == 0) out[size_t(z) * N + r0 + r] = T(total);
    }
} else if (M == 1 && nu == 32) {
    const uint blk = lid / UPB;
    const uint sub = lid % UPB;
    for (uint r = 0; r < RPT; r++) {
        if (r0 + r >= N) break;
        GgDot<T, 1, K> o = {GG_X + lid * UNIT, {0}};
        DEQ_AT(GG_W, r0 + r, blk, sub, o);
        const float total = simd_sum(o.acc[0].x + o.acc[0].y + o.acc[0].z + o.acc[0].w);
        if (lid == 0) out[size_t(z) * N + r0 + r] = T(total);
    }
} else if (M == 1 && nu == 16 && (RPT % 2) == 0) {
    const uint g = lid >> 4;
    const uint u = lid & 15;
    const uint blk = u / UPB;
    const uint sub = u % UPB;
    for (uint rr = 0; rr < RPT / 2; rr++) {
        const uint row = r0 + g + 2 * rr;
        if (row >= N) break;
        GgDot<T, 1, K> o = {GG_X + u * UNIT, {0}};
        DEQ_AT(GG_W, row, blk, sub, o);
        float s = o.acc[0].x + o.acc[0].y + o.acc[0].z + o.acc[0].w;
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        if (u == 0) out[size_t(z) * N + row] = T(s);
    }
} else if (M == 1 && nu == 8 && (RPT % 4) == 0) {
    const uint g = lid >> 3;
    const uint u = lid & 7;
    const uint blk = u / UPB;
    const uint sub = u % UPB;
    for (uint rr = 0; rr < RPT / 4; rr++) {
        const uint row = r0 + g + 4 * rr;
        if (row >= N) break;
        GgDot<T, 1, K> o = {GG_X + u * UNIT, {0}};
        DEQ_AT(GG_W, row, blk, sub, o);
        float s = o.acc[0].x + o.acc[0].y + o.acc[0].z + o.acc[0].w;
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        if (u == 0) out[size_t(z) * N + row] = T(s);
    }
} else {
    float acc[RPT][M] = {{0}};
    for (uint i = lid; i < RPT * nu; i += threads_per_simdgroup) {
        const uint r = i / nu;
        const uint u = i % nu;
        if (r0 + r >= N) break;
        GgDot<T, M, K> o = {GG_X + u * UNIT, {0}};
        DEQ_AT(GG_W, r0 + r, u / UPB, u % UPB, o);
        for (uint m = 0; m < M; m++) acc[r][m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
    }
    for (uint r = 0; r < RPT; r++) {
        for (uint m = 0; m < M; m++) {
            const float total = simd_sum(acc[r][m]);
            if (lid == 0 && r0 + r < N) out[size_t(z * M + m) * N + r0 + r] = T(total);
        }
    }
}