// M3+ 32-row wide HC mix on 8x8 f32 simdgroup_matrix (4 row-slices x 4 K-stripes = 16 simdgroups, 512 threads).
// Shares fn [24, 20480] across all 32 rows in the threadgroup while accumulating true IEEE-754 fp32 dots and squares.
constexpr int K = 20480, M = 24, WM = 4, WK = 4, BM = WM * 8, BK = 16, LD = 20, STRIPE = K / WK;
const int L = x_shape[0], first = int(threadgroup_position_in_grid.x) * BM;
const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const ushort ks = sg / WM, rm = sg % WM, sub_tid = rm * 32 + lane;
const int fm = ((lane >> 2) & 4) | ((lane >> 1) & 3);
const int col = 4 * (((lane >> 2) & 2) | (lane & 1));
const int r_abs = first + int(rm) * 8 + fm;
const bool r_valid = r_abs < L;

union TgScratch {
  struct {
    float Fs[WK][M * LD];
    float As[WM * WK][8 * LD];
  } stage;
  struct {
    float dots[WK][BM][M];
    float squares[WK][BM];
  } red;
};
alignas(16) threadgroup TgScratch tg;

float2 tot_acc[3] = {float2(0.0f), float2(0.0f), float2(0.0f)};
float ss = 0.0f;

for (int blk = 0; blk < STRIPE; blk += 16 * BK) {
  metal::simdgroup_matrix<float, 8, 8> acc[3];
  #pragma clang loop unroll(full)
  for (int n8 = 0; n8 < 3; ++n8) acc[n8] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  float blk_ss = 0.0f;

  for (int sub = 0; sub < 16 * BK; sub += BK) {
    const int k0 = int(ks) * STRIPE + blk + sub;
    const float4 uf = r_valid ? float4(*(const device bfloat4*)(x + size_t(r_abs) * K + k0 + col)) : float4(0.0f);
    *(threadgroup float4*)(tg.stage.As[sg] + fm * LD + col) = uf;
    blk_ss = metal::fma(uf.x, uf.x, metal::fma(uf.y, uf.y, metal::fma(uf.z, uf.z, metal::fma(uf.w, uf.w, blk_ss))));

    if (sub_tid < 96) {
      const int mr = int(sub_tid) >> 2, kc = (int(sub_tid) & 3) * 4;
      *(threadgroup float4*)(tg.stage.Fs[ks] + mr * LD + kc) = *(const device float4*)(fn + size_t(mr) * K + k0 + kc);
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (int kb = 0; kb < BK; kb += 8) {
      metal::simdgroup_matrix<float, 8, 8> af;
      metal::simdgroup_load(af, tg.stage.As[sg] + kb, LD);
      #pragma clang loop unroll(full)
      for (int n8 = 0; n8 < 3; ++n8) {
        metal::simdgroup_matrix<float, 8, 8> bf;
        metal::simdgroup_load(bf, tg.stage.Fs[ks] + n8 * 8 * LD + kb, LD, metal::ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(acc[n8], af, bf, acc[n8]);
      }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (int n8 = 0; n8 < 3; ++n8) {
    tot_acc[n8] += float2(acc[n8].thread_elements()[0], acc[n8].thread_elements()[1]);
  }
  ss += blk_ss;
}

ss += metal::simd_shuffle_xor(ss, ushort(1));
ss += metal::simd_shuffle_xor(ss, ushort(8));
const int fn_c = 2 * (((lane >> 2) & 2) | (lane & 1));
#pragma clang loop unroll(full)
for (int n8 = 0; n8 < 3; ++n8) {
  tg.red.dots[ks][int(rm) * 8 + fm][n8 * 8 + fn_c + 0] = tot_acc[n8].x;
  tg.red.dots[ks][int(rm) * 8 + fm][n8 * 8 + fn_c + 1] = tot_acc[n8].y;
}
if (col == 0) tg.red.squares[ks][int(rm) * 8 + fm] = ss;
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

for (int i = int(thread_index_in_threadgroup); i < BM * M; i += 32 * WM * WK) {
  const int r = i / M, j = i % M;
  if (first + r < L) {
    const float2 s01 = float2(tg.red.dots[0][r][j], tg.red.squares[0][r]) + float2(tg.red.dots[1][r][j], tg.red.squares[1][r]);
    const float2 s23 = float2(tg.red.dots[2][r][j], tg.red.squares[2][r]) + float2(tg.red.dots[3][r][j], tg.red.squares[3][r]);
    const float2 tot = s01 + s23;
    z[size_t(first + r) * M + j] = tot.x * metal::precise::rsqrt(tot.y / float(K) + eps[0]) * scale[j] + base[j];
  }
}
