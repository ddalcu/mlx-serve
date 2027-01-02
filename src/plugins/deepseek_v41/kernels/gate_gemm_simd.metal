// M3+ 8x8 f32 simdgroup_matrix widening router GEMM: y [M, N] f32 = a [M, K] (TA) @ b [N, K]^T (TB).
// Accumulates in ascending 8-wide K order matching MLX's regular steel_gemm without materializing f32 cast buffers.
const int M = a_shape[0], K = a_shape[1], N = b_shape[0];
constexpr int LD = BK + 4;
constexpr int TM = (BM / WM) / 8;
constexpr int TN = (BN / WN) / 8;
constexpr int NTHR = WM * WN * 32;

const int swz = 1 << SWZ;
const int gx = int(threadgroup_position_in_grid.x);
const int gy = int(threadgroup_position_in_grid.y);
const int tile_n = gx >> SWZ;
const int tile_m = (gy << SWZ) + (gx & (swz - 1));
const int m0 = tile_m * BM;
const int n0 = tile_n * BN;
if (m0 >= M || n0 >= N) return;

const uint lane = thread_index_in_simdgroup;
const uint wm_idx = thread_position_in_threadgroup.z;
const uint wn_idx = thread_position_in_threadgroup.y;
const uint tid = (wm_idx * WN + wn_idx) * 32u + lane;

alignas(16) threadgroup float As[BM * LD];
alignas(16) threadgroup float Bs[BN * LD];

metal::simdgroup_matrix<float, 8, 8> acc[TM][TN];
#pragma clang loop unroll(full)
for (int tm = 0; tm < TM; ++tm)
  #pragma clang loop unroll(full)
  for (int tn = 0; tn < TN; ++tn)
    acc[tm][tn] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

for (int k0 = 0; k0 < K; k0 += BK) {
  const bool full_k = (AK != 0) || (k0 + BK <= K);
  if (AM != 0 && full_k) {
    for (int idx = int(tid) * 4; idx < BM * BK; idx += NTHR * 4) {
      const int r = idx / BK, kk = idx % BK;
      const device TA* ap = a + size_t(m0 + r) * K + (k0 + kk);
      *(threadgroup float4*)(As + r * LD + kk) = float4(float(ap[0]), float(ap[1]), float(ap[2]), float(ap[3]));
    }
  } else {
    for (int idx = int(tid); idx < BM * BK; idx += NTHR) {
      const int r = idx / BK, kk = idx % BK;
      As[r * LD + kk] = (m0 + r < M && k0 + kk < K) ? static_cast<float>(a[size_t(m0 + r) * K + (k0 + kk)]) : 0.0f;
    }
  }

  if (AN != 0 && full_k) {
    for (int idx = int(tid) * 4; idx < BN * BK; idx += NTHR * 4) {
      const int r = idx / BK, kk = idx % BK;
      const device TB* bp = b + size_t(n0 + r) * K + (k0 + kk);
      *(threadgroup float4*)(Bs + r * LD + kk) = float4(float(bp[0]), float(bp[1]), float(bp[2]), float(bp[3]));
    }
  } else {
    for (int idx = int(tid); idx < BN * BK; idx += NTHR) {
      const int r = idx / BK, kk = idx % BK;
      Bs[r * LD + kk] = (n0 + r < N && k0 + kk < K) ? static_cast<float>(b[size_t(n0 + r) * K + (k0 + kk)]) : 0.0f;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  const int sg_m0 = int(wm_idx) * (BM / WM);
  const int sg_n0 = int(wn_idx) * (BN / WN);
  const int k_lim = full_k ? BK : (K - k0);
  for (int kb = 0; kb < k_lim; kb += 8) {
    metal::simdgroup_matrix<float, 8, 8> af[TM];
    metal::simdgroup_matrix<float, 8, 8> bf[TN];
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm)
      metal::simdgroup_load(af[tm], As + (sg_m0 + tm * 8) * LD + kb, LD);
    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn)
      metal::simdgroup_load(bf[tn], Bs + (sg_n0 + tn * 8) * LD + kb, LD, metal::ulong2(0, 0), true);
    #pragma clang loop unroll(full)
    for (int tm = 0; tm < TM; ++tm)
      #pragma clang loop unroll(full)
      for (int tn = 0; tn < TN; ++tn)
        metal::simdgroup_multiply_accumulate(acc[tm][tn], af[tm], bf[tn], acc[tm][tn]);
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}

const int fm = ((int(lane) >> 2) & 4) | ((int(lane) >> 1) & 3);
const int fn_c = 2 * (((int(lane) >> 2) & 2) | (int(lane) & 1));
const int sg_m0 = int(wm_idx) * (BM / WM);
const int sg_n0 = int(wn_idx) * (BN / WN);
#pragma clang loop unroll(full)
for (int tm = 0; tm < TM; ++tm) {
  const int mr = m0 + sg_m0 + tm * 8 + fm;
  if (AM != 0 || mr < M) {
    #pragma clang loop unroll(full)
    for (int tn = 0; tn < TN; ++tn) {
      const int nc = n0 + sg_n0 + tn * 8 + fn_c;
      const float v0 = float(OUT_R(acc[tm][tn].thread_elements()[0]));
      const float v1 = float(OUT_R(acc[tm][tn].thread_elements()[1]));
      if (AN != 0 || nc < N) y[size_t(mr) * N + nc] = v0;
      if (AN != 0 || nc + 1 < N) y[size_t(mr) * N + nc + 1] = v1;
    }
  }
}
