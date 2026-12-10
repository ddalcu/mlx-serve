// Narrow pure-SIMD QSA block score sheet (1 <= S <= 4, 4 heads, D = 128):
// 16 lanes cover one pooled block (8 dims/lane via two vec<bfloat,4> loads), two blocks per
// simdgroup, Q resident in bfloat4 registers across BPS blocks; 4-step butterfly reduction.
const uint lane = thread_index_in_simdgroup;
const uint sub = lane >> 4;
const uint sl = lane & 15u;
const uint sg = simdgroup_index_in_threadgroup;
const int nb = POOL_shape[1];
const int b0 = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * (2 * BPS) + int(sub);
const device vec<bfloat, 4>* Q4 = (const device vec<bfloat, 4>*)Q;
const device vec<bfloat, 4>* P4 = (const device vec<bfloat, 4>*)POOL;

vec<bfloat, 4> q0[4][SVAL];
vec<bfloat, 4> q1[4][SVAL];
for (int h = 0; h < 4; ++h) {
  for (int r = 0; r < SVAL; ++r) {
    const long qoff = ((long)h * SVAL + r) * 32 + sl * 2;
    q0[h][r] = Q4[qoff];
    q1[h][r] = Q4[qoff + 1];
  }
}

for (int bi = 0; bi < BPS; ++bi) {
  const int blk = b0 + bi * 2;
  if (blk >= nb) break;
  const long poff = (long)blk * 32 + sl * 2;
  const float4 p0 = float4(P4[poff]);
  const float4 p1 = float4(P4[poff + 1]);
  for (int r = 0; r < SVAL; ++r) {
    float d0 = dot(float4(q0[0][r]), p0) + dot(float4(q1[0][r]), p1);
    float d1 = dot(float4(q0[1][r]), p0) + dot(float4(q1[1][r]), p1);
    float d2 = dot(float4(q0[2][r]), p0) + dot(float4(q1[2][r]), p1);
    float d3 = dot(float4(q0[3][r]), p0) + dot(float4(q1[3][r]), p1);
    d0 += simd_shuffle_xor(d0, 1); d1 += simd_shuffle_xor(d1, 1); d2 += simd_shuffle_xor(d2, 1); d3 += simd_shuffle_xor(d3, 1);
    d0 += simd_shuffle_xor(d0, 2); d1 += simd_shuffle_xor(d1, 2); d2 += simd_shuffle_xor(d2, 2); d3 += simd_shuffle_xor(d3, 2);
    d0 += simd_shuffle_xor(d0, 4); d1 += simd_shuffle_xor(d1, 4); d2 += simd_shuffle_xor(d2, 4); d3 += simd_shuffle_xor(d3, 4);
    d0 += simd_shuffle_xor(d0, 8); d1 += simd_shuffle_xor(d1, 8); d2 += simd_shuffle_xor(d2, 8); d3 += simd_shuffle_xor(d3, 8);
    if (sl == 0u) {
      const float r0 = (d0 > 0.0f || isnan(d0)) ? d0 : 0.0f;
      const float r1 = (d1 > 0.0f || isnan(d1)) ? d1 : 0.0f;
      const float r2 = (d2 > 0.0f || isnan(d2)) ? d2 : 0.0f;
      const float r3 = (d3 > 0.0f || isnan(d3)) ? d3 : 0.0f;
      OUT[(long)r * nb + blk] = (r0 + r1) + (r2 + r3);
    }
  }
}
