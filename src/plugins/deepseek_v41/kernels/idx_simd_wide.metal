// Multi-row wide prefill indexer scorer (`IH=32, IHD=128`, bf16 keys) on 8x8 `simdgroup_matrix` (M3+):
// 8 simdgroups (`RB=24` query rows per threadgroup) share each staged 32-key tile across all 24 query rows.
constexpr int KN = 32, KSTR = 128, R_PER_SG = 3, RB = 8 * R_PER_SG;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int L = q_shape[0], nb = keys_shape[0];
const int l0 = int(threadgroup_position_in_grid.y) * RB;
const int l_max = metal::min(l0 + RB - 1, L - 1);
const int it_n = meta[2];
const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
const int max_seen = (meta[0] + l_max + 1) / meta[1];
if (tile0 >= max_seen) {
  const int end = metal::min(nb, tile0 + it_n * KN);
  for (int rr = l0; rr <= l_max; ++rr)
    for (int n = tile0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
  return;
}

const int col = int(lane & 7u);
const int hrow = int(lane >> 3) * 2;
const float sc = wsc[0];
int lr[R_PER_SG], seen[R_PER_SG];
float2 wv[R_PER_SG][4];
#pragma clang loop unroll(full)
for (int rr = 0; rr < R_PER_SG; ++rr) {
  lr[rr] = l0 + int(sg) + rr * 8;
  if (lr[rr] < L) {
    seen[rr] = (meta[0] + lr[rr] + 1) / meta[1];
    const size_t wb = size_t(lr[rr]) * 32;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) {
      wv[rr][r] = float2(float(w[wb + r * 8 + hrow]) * sc, float(w[wb + r * 8 + hrow + 1]) * sc);
    }
  } else {
    seen[rr] = 0;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) wv[rr][r] = float2(0.0f);
  }
}

using B4 = metal::vec<bfloat, 4>;
threadgroup bfloat kt[KN * KSTR];
threadgroup float red[8][64];

for (int it = 0; it < it_n; ++it) {
  const int n0 = tile0 + it * KN;
  if (n0 >= nb) break;
  if (n0 >= max_seen) {
    const int end = metal::min(nb, tile0 + it_n * KN);
    for (int rr = l0; rr <= l_max; ++rr)
      for (int n = n0 + int(tid); n < end; n += 256) scores[size_t(rr) * nb + n] = -INFINITY;
    break;
  }
  for (uint i = tid; i < uint(KN * 32); i += 256u) {
    const int kn = n0 + int(i >> 5);
    ((threadgroup B4*)kt)[i] = kn < nb ? ((const device B4*)keys)[size_t(kn) * 32 + (i & 31u)] : B4(bfloat(0.0f));
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  #pragma clang loop unroll(full)
  for (int rr = 0; rr < R_PER_SG; ++rr) {
    const int l = lr[rr];
    if (l < L) {
      if (n0 >= seen[rr]) {
        const int n = n0 + int(lane);
        if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
      } else {
        const device bfloat* qr = q + size_t(l) * (32 * KSTR);
        metal::simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r)
          #pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) acc[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int d = 0; d < KSTR; d += 8) {
          metal::simdgroup_matrix<bfloat, 8, 8> a[4], b[4];
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r) metal::simdgroup_load(a[r], qr + r * 8 * KSTR + d, KSTR);
          #pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) metal::simdgroup_load(b[c], kt + c * 8 * KSTR + d, KSTR, metal::ulong2(0, 0), true);
          #pragma clang loop unroll(full)
          for (int r = 0; r < 4; ++r)
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) metal::simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
        }
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
          const float we = wv[rr][r].x, wo = wv[rr][r].y;
          #pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            metal::simdgroup_store(acc[r][c], red[sg], 8);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
            const float d0 = red[sg][hrow * 8 + col], d1 = red[sg][(hrow + 1) * 8 + col];
            float p = ((d0 < 0.0f) ? 0.0f : d0) * we + ((d1 < 0.0f) ? 0.0f : d1) * wo;
            p += metal::simd_shuffle_xor(p, 8);
            p += metal::simd_shuffle_xor(p, 16);
            s[c] += p;
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
          }
        }
        if (lane < 8u) {
          #pragma clang loop unroll(full)
          for (int c = 0; c < 4; ++c) {
            const int n = n0 + c * 8 + col;
            if (n < nb) scores[size_t(l) * nb + n] = n < seen[rr] ? s[c] : -INFINITY;
          }
        }
      }
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
