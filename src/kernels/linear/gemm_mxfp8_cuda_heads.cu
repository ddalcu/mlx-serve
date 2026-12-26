// x [M, K] @ w [128 HEADS + 2F, K]^T in FP8. Every 128 columns are an attention head, heads-major in y [HEADS, M, 128]:
// the first QN_ with RMS norm qn and RoPE, the next KN_ with kn. F gates and F ups leave as silu(gate) * up in FP8.
extern __shared__ __align__(128) unsigned char g_smem[];
const int M = x_shape[0];
fp8g::gemm<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_>({x, xs}, {w, ws}, sigtab, q, qs, M, HEADS_ * 128, F_, K_, K_, blockIdx.x, g_smem, [&](int m0, int n0) {
  constexpr int PER = BN_ / 128;
#pragma unroll 1
  for (int c = threadIdx.x >> 5; c < BM_ * PER; c += WARPS_M_ * WARPS_N_) {
    const int row = c / PER, l = m0 + row, head = n0 / 128 + c % PER;
    if (l >= M) break;
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(g_smem + row * fp8g::ROW<BN_>) + c % PER * 128;
    auto* dst = y + ((size_t)head * M + l) * 128;
    if (head < QN_ + KN_) {
      constexpr int ANGLES = HALF_ ? HALF_ : 64;
      norm_rope<HALF_>(dst, src, head < QN_ ? qn : kn, cs + l * ANGLES, sn + l * ANGLES, eps[0]);
    } else {
      reinterpret_cast<uint2*>(dst)[threadIdx.x & 31] = reinterpret_cast<const uint2*>(src)[threadIdx.x & 31];
    }
  }
});
