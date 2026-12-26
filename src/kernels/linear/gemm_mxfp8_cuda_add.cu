// res + gate * (x [M, K] @ w [N, K]^T) in res's dtype, f32 or bf16, the product in FP8. x comes in two pieces when K0_ < K_.
// With MODS_ row r takes row mod[r] of gate [MODS, N].
extern __shared__ __align__(128) unsigned char g_smem[];
const int M = x_shape[0];
fp8g::gemm<BM_, BN_, WARPS_M_, WARPS_N_, STAGES_, GROUP_N_>({x, xs, x2, xs2}, {w, ws}, nullptr, nullptr, nullptr, M, N_, 0, K_, K0_, blockIdx.x, g_smem, [&](int m0, int n0) {
#pragma unroll 4
  for (int c = threadIdx.x; c < BM_ * BN_ / 4; c += WARPS_M_ * WARPS_N_ * 32) {
    const int row = c / (BN_ / 4), at = c % (BN_ / 4) * 4;
    if (m0 + row >= M) break;
    const auto* v = reinterpret_cast<const __nv_bfloat16*>(g_smem + row * fp8g::ROW<BN_>) + at;
    const auto* t = gate + (MODS_ ? (size_t)mod[m0 + row] * N_ : 0) + n0 + at;
    const size_t o = (size_t)(m0 + row) * N_ + n0 + at;
    const float4 r = fp8g::load4(res + o);
    fp8g::store4(y + o, make_float4(r.x + (float)(v[0] * t[0]), r.y + (float)(v[1] * t[1]), r.z + (float)(v[2] * t[2]), r.w + (float)(v[3] * t[3])));
  }
});
