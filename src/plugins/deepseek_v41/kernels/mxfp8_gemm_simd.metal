// M3+ simdgroup_matrix MXFP8 (e4m3 + e8m0 group-32) GEMM and grouped-transpose GEMM (BM=64, BN=64, BK=32, 128 threads).
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BKP = 40;
threadgroup bfloat Xs[BM * BKP];
threadgroup bfloat Ws[BN * BKP];

const int M = params[0];
const int N = params[1];
const int K = params[2];
const int G = params[3];

const int tiles_n = (N + BN - 1) / BN;
const int tiles_m = (M + BM - 1) / BM;
const int linear_tg = int(threadgroup_position_in_grid.y) * tiles_n + int(threadgroup_position_in_grid.x);
constexpr int GROUP_N = 8;
const int group_tiles = tiles_m * GROUP_N;
const int group_id = linear_tg / group_tiles;
const int first_n = group_id * GROUP_N;
const int group_n = metal::min(tiles_n - first_n, GROUP_N);
const int in_group = linear_tg % group_tiles;
const int n0 = (first_n + (in_group % group_n)) * BN;
const int m0 = (in_group / group_n) * BM;
const int g_idx = int(threadgroup_position_in_grid.z);
if (n0 >= N || m0 >= M || g_idx >= G) return;

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;

const int xr = int(tid >> 1);
const int xc = int(tid & 1u) * 16;
const bool x_live = (m0 + xr) < M;
const device bfloat* x_base = x + size_t(g_idx) * size_t(M) * size_t(K);
const device bfloat* x_row = x_base + size_t(x_live ? (m0 + xr) : 0) * size_t(K) + xc;

const int wr = int(tid >> 1);
const int wsub = int(tid & 1u);
const int wc = wsub * 16;
const bool w_live = (n0 + wr) < N;
const size_t w_row_idx = size_t(g_idx) * size_t(N) + size_t(w_live ? (n0 + wr) : 0);
const device uint32_t* w_row = w + w_row_idx * size_t(K / 4) + (wsub * 4);
const device uint8_t* s_row = scales + w_row_idx * size_t(K / 32);

const int sg_m = int(sg >> 1);
const int sg_n = int(sg & 1u);
const int sg_row0 = sg_m * 32;
const int sg_col0 = sg_n * 32;
const bool sg_active = (m0 + sg_row0) < M && (n0 + sg_col0) < N;

metal::simdgroup_matrix<float, 8, 8> acc[4][4];
#pragma clang loop unroll(full)
for (int m = 0; m < 4; ++m)
#pragma clang loop unroll(full)
  for (int n = 0; n < 4; ++n)
    acc[m][n] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

const int n_groups = K / 32;
for (int g = 0; g < n_groups; ++g) {
  const int k0 = g * 32;
  *(threadgroup uint4*)(Xs + xr * BKP + xc) = x_live ? *(const device uint4*)(x_row + k0) : uint4(0);
  *(threadgroup uint4*)(Xs + xr * BKP + xc + 8) = x_live ? *(const device uint4*)(x_row + k0 + 8) : uint4(0);

  metal::vec<bfloat, 8> v0 = metal::vec<bfloat, 8>(bfloat(0));
  metal::vec<bfloat, 8> v1 = metal::vec<bfloat, 8>(bfloat(0));
  if (w_live) {
    const uint4 q = *(const device uint4*)(w_row + g * 8);
    const float sc = mlxserve_fp4_e8m0(uint(s_row[g]));
    const uint words0[2] = {q.x, q.y};
    const uint words1[2] = {q.z, q.w};
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
      const float2 lo0 = float2(mlxserve_e4m3x2_h(words0[i]) * half2(256.0h)) * sc;
      const float2 hi0 = float2(mlxserve_e4m3x2_h(words0[i] >> 8) * half2(256.0h)) * sc;
      v0[4 * i + 0] = bfloat(lo0.x);
      v0[4 * i + 1] = bfloat(hi0.x);
      v0[4 * i + 2] = bfloat(lo0.y);
      v0[4 * i + 3] = bfloat(hi0.y);

      const float2 lo1 = float2(mlxserve_e4m3x2_h(words1[i]) * half2(256.0h)) * sc;
      const float2 hi1 = float2(mlxserve_e4m3x2_h(words1[i] >> 8) * half2(256.0h)) * sc;
      v1[4 * i + 0] = bfloat(lo1.x);
      v1[4 * i + 1] = bfloat(hi1.x);
      v1[4 * i + 2] = bfloat(lo1.y);
      v1[4 * i + 3] = bfloat(hi1.y);
    }
  }
  *(threadgroup metal::vec<bfloat, 8>*)(Ws + wr * BKP + wc) = v0;
  *(threadgroup metal::vec<bfloat, 8>*)(Ws + wr * BKP + wc + 8) = v1;

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  if (sg_active) {
#pragma clang loop unroll(full)
    for (int kk = 0; kk < 32; kk += 8) {
      metal::simdgroup_matrix<bfloat, 8, 8> af[4];
      metal::simdgroup_matrix<bfloat, 8, 8> bf[4];
#pragma clang loop unroll(full)
      for (int m = 0; m < 4; ++m)
        metal::simdgroup_load(af[m], Xs + (sg_row0 + m * 8) * BKP + kk, ulong(BKP));
#pragma clang loop unroll(full)
      for (int n = 0; n < 4; ++n)
        metal::simdgroup_load(bf[n], Ws + (sg_col0 + n * 8) * BKP + kk, ulong(BKP), ulong2(0, 0), true);
#pragma clang loop unroll(full)
      for (int m = 0; m < 4; ++m)
#pragma clang loop unroll(full)
        for (int n = 0; n < 4; ++n)
          metal::simdgroup_multiply_accumulate(acc[m][n], af[m], bf[n], acc[m][n]);
    }
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

if (!sg_active) return;

const short qid = short(lane >> 2);
const short fm = (qid & 4) | short((lane >> 1) & 3);
const short fn8 = short(((qid & 2) | (lane & 1)) * 2);
const size_t out_cols = size_t(G) * size_t(N);
const int col_base = g_idx * N + n0 + sg_col0;

#pragma clang loop unroll(full)
for (int m = 0; m < 4; ++m) {
  const int r = m0 + sg_row0 + m * 8 + int(fm);
  if (r < M) {
    device bfloat* y_row = y + size_t(r) * out_cols + size_t(col_base);
#pragma clang loop unroll(full)
    for (int n = 0; n < 4; ++n) {
      const int col = n * 8 + int(fn8);
      if (n0 + sg_col0 + col < N) {
        metal::vec<bfloat, 2> out_pair(
            bfloat(acc[m][n].thread_elements()[0]),
            bfloat(acc[m][n].thread_elements()[1]));
        *(device metal::vec<bfloat, 2>*)(y_row + col) = out_pair;
      }
    }
  }
}
