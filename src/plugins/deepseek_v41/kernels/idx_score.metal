const int l = threadgroup_position_in_grid.y;
const int n0 = threadgroup_position_in_grid.x * 256;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int nb = keys_shape[0];
const int seen = (meta[0] + l + 1) / meta[1];
if (n0 >= seen) {
  const int n = n0 + int(tid);
  if (n < nb) scores[size_t(l) * nb + n] = -INFINITY;
  return;
}
if constexpr ((IH % 8 == 0) && (IHD % 16 == 0)) {
  constexpr int HBLK = (IH >= 32 && (IH % 32 == 0)) ? 32 : ((IH >= 16 && (IH % 16 == 0)) ? 16 : 8);
  constexpr int RT = HBLK / 8;
  // 16 keys x 16 dims per simdgroup (padded stride 20 eliminates bank conflicts on transpose load).
  constexpr int KS = 20;
  threadgroup float kt[8][16 * KS];
  threadgroup float wt[IH];
  for (uint h = tid; h < uint(IH); h += 256u) wt[h] = float(w[size_t(l) * IH + h]) * wsc[0];
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const device float* qr = q + size_t(l) * IH * IHD;
  const int sg_n0 = n0 + int(sg) * 32;
  const int col = int(lane & 7u), row = int(lane >> 3) * 2;
  const int lk = int(lane >> 2);
  const int ld4 = int(lane & 3u);
  using KT4 = metal::vec<KT, 4>;
  for (int kchunk = 0; kchunk < 2; ++kchunk) {
    const int kn0 = sg_n0 + kchunk * 16;
    float s0 = 0.0f, s1 = 0.0f;
    for (int h0 = 0; h0 < IH; h0 += HBLK) {
      metal::simdgroup_matrix<float, 8, 8> acc[RT][2];
      #pragma clang loop unroll(full)
      for (int r = 0; r < RT; ++r) {
        acc[r][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[r][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      for (int d = 0; d < IHD; d += 16) {
        // Coalesced vec<KT, 4> loads: 4 lanes/key x 8 keys = 32 lanes, 2 steps for 16 keys.
        #pragma clang loop unroll(full)
        for (int ki = 0; ki < 16; ki += 8) {
          const int k = ki + lk;
          const int kn = kn0 + k;
          const float4 kv = kn < nb
              ? float4(((const device KT4*)(keys + size_t(kn) * IHD + d))[ld4])
              : float4(0.0f);
          threadgroup float* dst = &kt[sg][k * KS + ld4 * 4];
          dst[0] = kv.x; dst[1] = kv.y; dst[2] = kv.z; dst[3] = kv.w;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int ds = 0; ds < 16; ds += 8) {
          metal::simdgroup_matrix<float, 8, 8> b0, b1;
          metal::simdgroup_load(b0, &kt[sg][ds], KS, metal::ulong2(0, 0), true);
          metal::simdgroup_load(b1, &kt[sg][8 * KS + ds], KS, metal::ulong2(0, 0), true);
          #pragma clang loop unroll(full)
          for (int r = 0; r < RT; ++r) {
            metal::simdgroup_matrix<float, 8, 8> a;
            metal::simdgroup_load(a, qr + (h0 + r * 8) * IHD + d + ds, IHD);
            metal::simdgroup_multiply_accumulate(acc[r][0], a, b0, acc[r][0]);
            metal::simdgroup_multiply_accumulate(acc[r][1], a, b1, acc[r][1]);
          }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
      // Batch 2 head tiles (4 8x8 blocks = 256 floats) per barrier inside kt[sg][0..319].
      for (int r = 0; r < RT; r += 2) {
        metal::simdgroup_store(acc[r][0], &kt[sg][0], 8);
        metal::simdgroup_store(acc[r][1], &kt[sg][64], 8);
        if (r + 1 < RT) {
          metal::simdgroup_store(acc[r + 1][0], &kt[sg][128], 8);
          metal::simdgroup_store(acc[r + 1][1], &kt[sg][192], 8);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        float p0 = metal::max(kt[sg][row * 8 + col], 0.0f) * wt[h0 + r * 8 + row]
                 + metal::max(kt[sg][(row + 1) * 8 + col], 0.0f) * wt[h0 + r * 8 + row + 1];
        float p1 = metal::max(kt[sg][64 + row * 8 + col], 0.0f) * wt[h0 + r * 8 + row]
                 + metal::max(kt[sg][64 + (row + 1) * 8 + col], 0.0f) * wt[h0 + r * 8 + row + 1];
        if (r + 1 < RT) {
          p0 += metal::max(kt[sg][128 + row * 8 + col], 0.0f) * wt[h0 + (r + 1) * 8 + row]
              + metal::max(kt[sg][128 + (row + 1) * 8 + col], 0.0f) * wt[h0 + (r + 1) * 8 + row + 1];
          p1 += metal::max(kt[sg][192 + row * 8 + col], 0.0f) * wt[h0 + (r + 1) * 8 + row]
              + metal::max(kt[sg][192 + (row + 1) * 8 + col], 0.0f) * wt[h0 + (r + 1) * 8 + row + 1];
        }
        p0 += metal::simd_shuffle_xor(p0, 8);
        p0 += metal::simd_shuffle_xor(p0, 16);
        p1 += metal::simd_shuffle_xor(p1, 8);
        p1 += metal::simd_shuffle_xor(p1, 16);
        s0 += p0;
        s1 += p1;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
    }
    if (lane < 8u) {
      const int idx0 = kn0 + col;
      const int idx1 = kn0 + 8 + col;
      if (idx0 < nb) scores[size_t(l) * nb + idx0] = idx0 < seen ? s0 : -INFINITY;
      if (idx1 < nb) scores[size_t(l) * nb + idx1] = idx1 < seen ? s1 : -INFINITY;
    }
  }
} else {
  const int n = n0 + int(tid);
  threadgroup float qs[IH * IHD];
  for (uint k = tid; k < uint(IH * IHD); k += 256u) qs[k] = float(q[size_t(l) * IH * IHD + k]);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (n >= nb) return;
  float dots[IH];
  for (int h = 0; h < IH; ++h) dots[h] = 0.0f;
  const device KT* kr = keys + size_t(n) * IHD;
  for (int j = 0; j < IHD; ++j) {
    const float kv = float(kr[j]);
    for (int h = 0; h < IH; ++h) dots[h] += qs[h * IHD + j] * kv;
  }
  float s = 0.0f;
  for (int h = 0; h < IH; ++h) s += (float(w[size_t(l) * IH + h]) * wsc[0]) * metal::max(dots[h], 0.0f);
  scores[size_t(l) * nb + n] = n < seen ? s : -INFINITY;
}
