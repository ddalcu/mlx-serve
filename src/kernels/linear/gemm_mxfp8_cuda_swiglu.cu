// x [M, K] @ w [2F, K]^T in FP8, F gates then F ups: silu(gate) * up, back in FP8. With SITU_ F ups then F gates:
// (4 tanh(gate / 4) sigmoid(gate)) * (25 tanh(up / 25)).
extern __shared__ __align__(128) unsigned char g_smem[];
fp8g::gemm<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_, SITU_>({x, xs}, {w, ws}, sigtab, q, qs, x_shape[0], 0, F_, K_, K_, blockIdx.x, g_smem, [](int, int) {});
