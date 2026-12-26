const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint tid = sg * 32 + lane;
const int q_pos = dims[0];
const int P = dims[1];
const int p0 = int(threadgroup_position_in_grid.y) * (SGS * PPS);
if constexpr ((SGS == 8) && (PPS == 4) && (DH % 8 == 0)) {
  const int max_vis_p = (q_pos + 1 - KPOOL) >= 0 ? (q_pos + 1 - KPOOL) / KPOOL : -1;
  if (p0 > max_vis_p) {
    if (tid < 32u) {
      const int p = p0 + int(tid);
      if (p < P) out[p] = -FLT_MAX;
    }
    return;
  }
  constexpr int D4 = DH / 4;
  threadgroup T kt[4][8 * DH];
  threadgroup float red[8][128];
  threadgroup float part[4][2][8];
  threadgroup float wt[32];
  if (tid < 32u) wt[tid] = w[tid];
  const uint blk = sg >> 1;
  const uint half_h = sg & 1u;
  const uint sub_tid = half_h * 32u + lane;
  const int bp0 = p0 + int(blk) * 8;
  using T4 = vec<T, 4>;
  for (uint i = sub_tid; i < uint(8 * D4); i += 64u) {
    const int k = int(i / uint(D4));
    const int d4 = int(i % uint(D4));
    const int p = bp0 + k;
    ((threadgroup T4*)&kt[blk][k * DH])[d4] = p < P
        ? ((const device T4*)(cache + (size_t(p) * KPOOL + KPOOL - 1) * (2 * DH) + DH))[d4]
        : T4(0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int h0 = int(half_h) * 16;
  metal::simdgroup_matrix<float, 8, 8> acc0 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  metal::simdgroup_matrix<float, 8, 8> acc1 = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  for (int d = 0; d < DH; d += 8) {
    metal::simdgroup_matrix<T, 8, 8> a0, a1, b;
    metal::simdgroup_load(a0, q + h0 * DH + d, DH);
    metal::simdgroup_load(a1, q + (h0 + 8) * DH + d, DH);
    metal::simdgroup_load(b, &kt[blk][0] + d, DH, metal::ulong2(0, 0), true);
    metal::simdgroup_multiply_accumulate(acc0, a0, b, acc0);
    metal::simdgroup_multiply_accumulate(acc1, a1, b, acc1);
  }
  metal::simdgroup_store(acc0, &red[sg][0], 8);
  metal::simdgroup_store(acc1, &red[sg][64], 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int col = int(lane & 7u), row = int(lane >> 3) * 2;
  float s = metal::max(red[sg][row * 8 + col], 0.0f) * wt[h0 + row]
          + metal::max(red[sg][(row + 1) * 8 + col], 0.0f) * wt[h0 + row + 1]
          + metal::max(red[sg][64 + row * 8 + col], 0.0f) * wt[h0 + 8 + row]
          + metal::max(red[sg][64 + (row + 1) * 8 + col], 0.0f) * wt[h0 + 8 + row + 1];
  s += metal::simd_shuffle_xor(s, 8);
  s += metal::simd_shuffle_xor(s, 16);
  if (lane < 8u) part[blk][half_h][col] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (half_h == 0u && lane < 8u) {
    const int p = bp0 + col;
    if (p < P) out[p] = (p * KPOOL + KPOOL - 1 <= q_pos) ? (part[blk][0][col] + part[blk][1][col]) : -FLT_MAX;
  }
} else {
  threadgroup float qT[DH * 32];
  threadgroup float kp[SGS][DH];
  for (uint i = tid; i < uint(32 * DH); i += SGS * 32) qT[(i % DH) * 32 + i / DH] = float(q[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int pp = 0; pp < PPS; ++pp) {
    const int p = (int(threadgroup_position_in_grid.y) * SGS + int(sg)) * PPS + pp;
    if (p >= P) return;
    const device vec<T, 4>* pooled = (const device vec<T, 4>*)(cache + (size_t(p) * KPOOL + KPOOL - 1) * (2 * DH) + DH);
    ((threadgroup float4*)kp[sg])[lane] = float4(pooled[lane]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float dot = 0.0f;
    for (int d = 0; d < DH; ++d) dot = fma(qT[d * 32 + lane], kp[sg][d], dot);
    const float sc = simd_sum(w[lane] * metal::max(dot, 0.0f));
    if (lane == 0) out[p] = (p * KPOOL + KPOOL - 1 <= q_pos) ? sc : -FLT_MAX;
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}
