// dec_idx_score_sg: M3 Ultra (non-NAX) indexer scores sum_h w_h relu(q_h . key_n) on 8x8 simdgroup_matrix.
// A threadgroup (4 simdgroups, 128 threads) handles one query row over a strided range of 16-key tiles:
// Q [32, 128] and scaled head weights wt[32] are staged once in threadgroup memory per TG, then each
// simdgroup independently scores 16 keys (two 8-key blocks) per tile using per-simdgroup scratch
// (zero cross-simdgroup barriers inside the tile loop).
// GATHER=0: tile t covers keys [16t, 16t+15].
// GATHER=1: tile t covers candidate blocks cand[row, 2t] and cand[row, 2t+1] (16 keys total).
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;

const int R = w_shape[0];
const int nkeys = keys_shape[0];
const int ratio = meta[1];
const int row = int(threadgroup_position_in_grid.x) % R;
const int nranges = int(threadgroups_per_grid.x) / R;
const int range_id = int(threadgroup_position_in_grid.x) / R;
#if GATHER
const int n_cand = int(cand_shape[1]);
const int ncols = n_cand * 8;
#else
const int ncols = nkeys;
#endif
const int seen = metal::min((meta[0] + row + 1) / ratio, nkeys);

// Stage Q [32, 128] bf16 (8 KB) and wt[32] f32 (128 B) once for all tiles in this TG.
alignas(16) threadgroup bfloat Qs[32 * 128];
alignas(16) threadgroup float wt[32];
// Per-simdgroup K half-tile [4][16 * 64] bf16 (8 KB) and reduction scratch [4][32 * 8] f32 (4 KB).
alignas(16) threadgroup bfloat Ks[4][16 * 64];
alignas(16) threadgroup float red[4][32 * 8];

{
  const device QT* q_row = q + size_t(row) * 32u * 128u;
  // 128 threads x 32 elems = 4096 elems (32 x 128).
  const uint base = tid * 32u;
#pragma clang loop unroll(full)
  for (uint i = 0; i < 32u; i += 4u) {
    const metal::vec<float, 4> v = metal::vec<float, 4>(*(const device metal::vec<QT, 4>*)(q_row + base + i));
    Qs[base + i + 0] = bfloat(v.x);
    Qs[base + i + 1] = bfloat(v.y);
    Qs[base + i + 2] = bfloat(v.z);
    Qs[base + i + 3] = bfloat(v.w);
  }
  if (tid < 32u) wt[tid] = float(w[size_t(row) * 32u + tid]) * wsc[0];
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

device float* out_row = scores + size_t(row) * ncols;
const int ntiles = (ncols + 15) / 16;
const int stride = nranges * 4;
const int col = int(lane & 7u);
const int rbase = int(lane >> 3) * 2;
const int kl = int(lane >> 1);      // 0..15 (key in 16-key tile)
const int kp = int(lane & 1u);      // 0..1  (32 bf16 = 4 uint4 half of 64 dims)

for (int tile = range_id * 4 + int(sg); tile < ntiles; tile += stride) {
#if GATHER
  const int b0 = cand[size_t(row) * n_cand + tile * 2];
  const int b1 = (tile * 2 + 1 < n_cand) ? cand[size_t(row) * n_cand + tile * 2 + 1] : -1;
  const int k_id = (kl < 8) ? (b0 >= 0 ? b0 * 8 + kl : -1) : (b1 >= 0 ? b1 * 8 + (kl - 8) : -1);
  const bool klive = (k_id >= 0 && k_id < nkeys);
#else
  const int k_id = tile * 16 + kl;
  const bool klive = (k_id < nkeys);
#endif
  const device bfloat* kptr = keys + size_t(klive ? k_id : 0) * 128u;

  metal::simdgroup_matrix<float, 8, 8> acc0[4], acc1[4];
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    acc0[r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[r] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  // Two 64-dim halves of IHD=128
#pragma clang loop unroll(full)
  for (int dh = 0; dh < 2; ++dh) {
    const device uint4* ksrc = (const device uint4*)(kptr + dh * 64 + kp * 32);
    threadgroup uint4* kdst = (threadgroup uint4*)(&Ks[sg][0] + kl * 64 + kp * 32);
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) kdst[i] = klive ? ksrc[i] : uint4(0);
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
    for (int d8 = 0; d8 < 64; d8 += 8) {
      metal::simdgroup_matrix<bfloat, 8, 8> b0m, b1m, am;
      metal::simdgroup_load(b0m, &Ks[sg][0] + 0 * 64 + d8, 64, metal::ulong2(0, 0), true);
      metal::simdgroup_load(b1m, &Ks[sg][0] + 8 * 64 + d8, 64, metal::ulong2(0, 0), true);
#pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        metal::simdgroup_load(am, Qs + r * 8 * 128 + dh * 64 + d8, 128);
        metal::simdgroup_multiply_accumulate(acc0[r], am, b0m, acc0[r]);
        metal::simdgroup_multiply_accumulate(acc1[r], am, b1m, acc1[r]);
      }
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  // Reduce first 8 keys (acc0[0..3])
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r)
    metal::simdgroup_store(acc0[r], &red[sg][r * 64], 8);
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  float s0 = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const int h0 = r * 8 + rbase;
    s0 += metal::max(red[sg][r * 64 + rbase * 8 + col], 0.0f) * wt[h0];
    s0 += metal::max(red[sg][r * 64 + (rbase + 1) * 8 + col], 0.0f) * wt[h0 + 1];
  }
  s0 += metal::simd_shuffle_xor(s0, ushort(8));
  s0 += metal::simd_shuffle_xor(s0, ushort(16));
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

  // Reduce second 8 keys (acc1[0..3])
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r)
    metal::simdgroup_store(acc1[r], &red[sg][r * 64], 8);
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  float s1 = 0.0f;
#pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r) {
    const int h0 = r * 8 + rbase;
    s1 += metal::max(red[sg][r * 64 + rbase * 8 + col], 0.0f) * wt[h0];
    s1 += metal::max(red[sg][r * 64 + (rbase + 1) * 8 + col], 0.0f) * wt[h0 + 1];
  }
  s1 += metal::simd_shuffle_xor(s1, ushort(8));
  s1 += metal::simd_shuffle_xor(s1, ushort(16));
  metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (lane < 8u) {
    const int m0 = tile * 16 + col;
    const int m1 = m0 + 8;
#if GATHER
    const int n0 = b0 >= 0 ? b0 * 8 + col : -1;
    const int n1 = b1 >= 0 ? b1 * 8 + col : -1;
    if (m0 < ncols) out_row[m0] = (b0 >= 0 && n0 < seen) ? s0 : -INFINITY;
    if (m1 < ncols) out_row[m1] = (b1 >= 0 && n1 < seen) ? s1 : -INFINITY;
#else
    if (m0 < ncols) out_row[m0] = (m0 < seen) ? s0 : -INFINITY;
    if (m1 < ncols) out_row[m1] = (m1 < seen) ? s1 : -INFINITY;
#endif
  }
}
