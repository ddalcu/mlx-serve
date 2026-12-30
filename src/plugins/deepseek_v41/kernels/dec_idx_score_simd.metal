// Non-NAX decode indexer scorer (`sum_h w_h relu(q_h . key_n)`) on 8x8 `simdgroup_matrix` (M3+ `bfloat`).
// Four simdgroups score one row over a range of 16-key tiles, staging `q[row]` `[32, 128]` in threadgroup memory
// and loading contiguous 8-key blocks from device memory into transposed `simdgroup_matrix` tiles.
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int R = w_shape[0];
const int nkeys = keys_shape[0];
const int ratio = meta[1];
const int row = int(threadgroup_position_in_grid.x) % R;
const int nranges = int(threadgroups_per_grid.x) / R;
const int nstreams = int(threads_per_threadgroup.x / 32);
#if GATHER
const int nblk = int(cand_shape[1]);
const int ncols = nblk * 8;
#else
const int ncols = nkeys;
#endif

alignas(16) threadgroup bfloat qt[32 * 128];
threadgroup float red[4][2 * 64];
threadgroup bfloat ktail[4][64];

const device QT* qr = q + size_t(row) * (32 * 128);
for (uint i = tid; i < 32u * 32u; i += 128u) {
  const metal::vec<float, 4> v = metal::vec<float, 4>(((const device metal::vec<QT, 4>*)qr)[i]);
  ((threadgroup metal::vec<bfloat, 4>*)qt)[i] = metal::vec<bfloat, 4>(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

const int col = int(lane & 7u);
const int hrow = int(lane >> 3) * 2;
const float sc_w = wsc[0];
float2 wv[4];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  wv[r] = float2(float(w[row * 32 + r * 8 + hrow]) * sc_w, float(w[row * 32 + r * 8 + hrow + 1]) * sc_w);
}

const int seen = metal::min((meta[0] + row + 1) / ratio, nkeys);
device float* out_row = scores + size_t(row) * ncols;
const int ntiles = (ncols + 15) / 16;
const int stride = nranges * nstreams;

for (int tile = (int(threadgroup_position_in_grid.x) / R) * nstreams + int(sg); tile < ntiles; tile += stride) {
#if GATHER
  const int cb0 = cand[row * nblk + tile * 2];
  const int cb1 = cand[row * nblk + tile * 2 + 1];
  const int64_t nb0 = int64_t(cb0) * 8;
  const int64_t nb1 = int64_t(cb1) * 8;
  const bool act0 = cb0 >= 0 && nb0 < seen;
  const bool act1 = cb1 >= 0 && nb1 < seen;
#else
  const int64_t nb0 = int64_t(tile) * 16;
  const int64_t nb1 = nb0 + 8;
  const bool act0 = nb0 < seen;
  const bool act1 = nb1 < seen;
#endif
  if (!act0 && !act1) {
    if (lane < 8u) {
      const int m0 = tile * 16 + col, m1 = m0 + 8;
      if (m0 < ncols) out_row[m0] = -INFINITY;
      if (m1 < ncols) out_row[m1] = -INFINITY;
    }
    continue;
  }
  const bool full0 = act0 && (nb0 + 8 <= nkeys);
  const bool full1 = act1 && (nb1 + 8 <= nkeys);
  metal::simdgroup_matrix<float, 8, 8> acc0[4], acc1[4];
  #pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    acc0[r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  for (int d = 0; d < 128; d += 8) {
    metal::simdgroup_matrix<bfloat, 8, 8> a[4], b0, b1;
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) metal::simdgroup_load(a[r], qt + r * 8 * 128 + d, 128);
    if (full0) {
      metal::simdgroup_load(b0, keys + size_t(nb0) * 128 + d, 128, metal::ulong2(0, 0), true);
    } else if (act0) {
      for (uint idx = lane; idx < 64u; idx += 32u) {
        const int64_t kn = nb0 + int64_t(idx >> 3);
        ktail[sg][idx] = (kn < seen && kn < nkeys) ? keys[size_t(kn) * 128 + d + int(idx & 7u)] : bfloat(0.0f);
      }
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      metal::simdgroup_load(b0, ktail[sg], 8, metal::ulong2(0, 0), true);
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (full1) {
      metal::simdgroup_load(b1, keys + size_t(nb1) * 128 + d, 128, metal::ulong2(0, 0), true);
    } else if (act1) {
      for (uint idx = lane; idx < 64u; idx += 32u) {
        const int64_t kn = nb1 + int64_t(idx >> 3);
        ktail[sg][idx] = (kn < seen && kn < nkeys) ? keys[size_t(kn) * 128 + d + int(idx & 7u)] : bfloat(0.0f);
      }
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      metal::simdgroup_load(b1, ktail[sg], 8, metal::ulong2(0, 0), true);
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (act0) {
      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) metal::simdgroup_multiply_accumulate(acc0[r], a[r], b0, acc0[r]);
    }
    if (act1) {
      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) metal::simdgroup_multiply_accumulate(acc1[r], a[r], b1, acc1[r]);
    }
  }
  float s0 = 0.0f, s1 = 0.0f;
  if (act0) {
    #pragma clang loop unroll(full)
    for (int g = 0; g < 2; ++g) {
      metal::simdgroup_store(acc0[2 * g], red[sg], 8);
      metal::simdgroup_store(acc0[2 * g + 1], red[sg] + 64, 8);
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      const float d0 = red[sg][hrow * 8 + col], d1 = red[sg][(hrow + 1) * 8 + col];
      const float d2 = red[sg][64 + hrow * 8 + col], d3 = red[sg][64 + (hrow + 1) * 8 + col];
      s0 += ((d0 < 0.0f) ? 0.0f : d0) * wv[2 * g].x
          + ((d1 < 0.0f) ? 0.0f : d1) * wv[2 * g].y
          + ((d2 < 0.0f) ? 0.0f : d2) * wv[2 * g + 1].x
          + ((d3 < 0.0f) ? 0.0f : d3) * wv[2 * g + 1].y;
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    s0 += metal::simd_shuffle_xor(s0, 8);
    s0 += metal::simd_shuffle_xor(s0, 16);
  }
  if (act1) {
    #pragma clang loop unroll(full)
    for (int g = 0; g < 2; ++g) {
      metal::simdgroup_store(acc1[2 * g], red[sg], 8);
      metal::simdgroup_store(acc1[2 * g + 1], red[sg] + 64, 8);
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      const float d0 = red[sg][hrow * 8 + col], d1 = red[sg][(hrow + 1) * 8 + col];
      const float d2 = red[sg][64 + hrow * 8 + col], d3 = red[sg][64 + (hrow + 1) * 8 + col];
      s1 += ((d0 < 0.0f) ? 0.0f : d0) * wv[2 * g].x
          + ((d1 < 0.0f) ? 0.0f : d1) * wv[2 * g].y
          + ((d2 < 0.0f) ? 0.0f : d2) * wv[2 * g + 1].x
          + ((d3 < 0.0f) ? 0.0f : d3) * wv[2 * g + 1].y;
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    s1 += metal::simd_shuffle_xor(s1, 8);
    s1 += metal::simd_shuffle_xor(s1, 16);
  }
  if (lane < 8u) {
    const int m0 = tile * 16 + col, m1 = m0 + 8;
    if (m0 < ncols) out_row[m0] = (act0 && nb0 + col < seen) ? s0 : -INFINITY;
    if (m1 < ncols) out_row[m1] = (act1 && nb1 + col < seen) ? s1 : -INFINITY;
  }
}
