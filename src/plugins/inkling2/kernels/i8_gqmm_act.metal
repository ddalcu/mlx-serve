// Inkling 2's gate_up epilogue after w8a8_gqmm.metal: each pair's soft-capped SwiGLU of its gate (even) and up (odd)
// columns times its expert's scale (AUX f32 { 1 / cap_g, cap_g, 1 / cap_u, cap_u, scale[E] }; act.metal's math, in
// f32), as the down GEMM reads it: YQ [pairs, N / 2] int8 and YS [pairs, N / 128] f32, the amax over 127 of the 64
// outputs of a row this threadgroup makes. The 64 x 64 f32 tile goes through threadgroup memory over the drained weight
// buffers.
constexpr int ATP = 68;
static_assert(BN == 128 && 64 * ATP * 4 <= 2 * BN * BKP, "one 64-wide output group a threadgroup");
threadgroup float* at = (threadgroup float*)Ws;
const float esc = AUX[4 + ex];
#pragma clang loop unroll(full)
for (short n = 0; n < 4; n++) {
#pragma clang loop unroll(full)
  for (short r = 0; r < 2; r++) {
#pragma clang loop unroll(full)
    for (short p = 0; p < 2; p++) {
      const float gt = acc[8 * n + 4 * r + 2 * p] * esc;
      const float up = acc[8 * n + 4 * r + 2 * p + 1] * esc;
      const float capped = (metal::precise::tanh(gt * AUX[0]) * AUX[1]) * (metal::precise::tanh(up * AUX[2]) * AUX[3]);
      at[(rs + int(fm) + 8 * r) * ATP + (cs + 16 * n + int(fn)) / 2 + p] = capped / (1.0f + metal::precise::exp(-gt));
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
// 4 threads a row (adjacent lanes), 16 outputs each.
const int lr = int(tid / 4);
const int q0 = 16 * int(tid % 4);
float v[16];
float am = 0.0f;
#pragma clang loop unroll(full)
for (short j = 0; j < 16; j++) {
  v[j] = at[lr * ATP + q0 + j];
  am = max(am, metal::abs(v[j]));
}
am = max(am, simd_shuffle_xor(am, ushort(1)));
am = max(am, simd_shuffle_xor(am, ushort(2)));
if (lr < tile_rows) {
  const float inv = am > 0.0f ? 127.0f / am : 0.0f;
  char4 qv[4];
#pragma clang loop unroll(full)
  for (short j = 0; j < 16; j++) qv[j / 4][j % 4] = char(clamp(rint(v[j] * inv), -127.0f, 127.0f));
  *(device uint4*)(YQ + size_t(row_start + lr) * (N / 2) + n0 / 2 + q0) = uint4(as_type<uint>(qv[0]), as_type<uint>(qv[1]), as_type<uint>(qv[2]), as_type<uint>(qv[3]));
  if (q0 == 0) YS[size_t(row_start + lr) * (N / 128) + n0 / 128] = am / 127.0f;
}
