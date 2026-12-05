// Half-simdgroup gather for 16-unit rows (K=512, UNIT=32): two 16-lane halves each hold their activation unit in
// registers once and decode RPT/2 distinct rows, reducing across 16 lanes instead of leaving half the simdgroup zero.
const uint lid = thread_index_in_simdgroup;
const uint r0 = (threadgroup_position_in_grid.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPT;
const uint z = threadgroup_position_in_grid.z;
const uint g = lid >> 4;
const uint u = lid & 15;
const device T *xz = GG_X;
GgDotR o;
for (uint i = 0; i < 8; i++) o.x[i] = float4(*(const device vec<T, 4> *)(xz + u * 32 + 4 * i));
for (uint r = g; r < RPT; r += 2) {
    if (r0 + r >= N) break;
    o.acc = 0.0f;
    DEQ_AT(GG_W, r0 + r, u / UPB, u % UPB, o);
    float s = o.acc.x + o.acc.y + o.acc.z + o.acc.w;
    s += simd_shuffle_xor(s, 8);
    s += simd_shuffle_xor(s, 4);
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    if (u == 0) out[size_t(z) * N + r0 + r] = T(s);
}
