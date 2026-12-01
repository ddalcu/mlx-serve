// i8_gqmm_act.metal after w8a8_gqmm_coop.metal: the same soft-capped SwiGLU of each pair's gate (even) and up (odd)
// columns times its expert's scale (AUX f32 { 1 / cap_g, cap_g, 1 / cap_u, cap_u, scale[E] }; act.metal's math, in
// f32), YQ [pairs, N / 2] int8 and YS [pairs, N / 128] f32, the amax over 127 of a row's 64 outputs of this tile. The
// tile goes through threadgroup memory in two halves of 32 rows: 8 threads a row (adjacent lanes), 8 outputs each.
static_assert(BN == 128, "one 64-wide output group a threadgroup");
threadgroup float* ot = (threadgroup float*)smem;
const float esc = AUX[4 + ex];
for (int h = 0; h < 2; h++) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; i++) {
    const int r = int(xo[i]) / KG - 32 * h;
    if (r >= 0 && r < 32) ot[r * OTP + int(wo[i]) / KG] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int lr = int(tid) / 8;
  const int c0 = 16 * (int(tid) % 8);
  float v[8];
  float am = 0.0f;
#pragma clang loop unroll(full)
  for (short p = 0; p < 8; p++) {
    const float gt = ot[lr * OTP + c0 + 2 * p] * esc;
    const float up = ot[lr * OTP + c0 + 2 * p + 1] * esc;
    const float capped = (metal::precise::tanh(gt * AUX[0]) * AUX[1]) * (metal::precise::tanh(up * AUX[2]) * AUX[3]);
    v[p] = capped / (1.0f + metal::precise::exp(-gt));
    am = max(am, metal::abs(v[p]));
  }
  am = max(am, simd_shuffle_xor(am, ushort(1)));
  am = max(am, simd_shuffle_xor(am, ushort(2)));
  am = max(am, simd_shuffle_xor(am, ushort(4)));
  const int row = 32 * h + lr;
  if (row < tile_rows) {
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    char4 qv[2];
#pragma clang loop unroll(full)
    for (short p = 0; p < 8; p++) qv[p / 4][p % 4] = char(clamp(rint(v[p] * inv), -127.0f, 127.0f));
    *(device uint2*)(YQ + size_t(row_start + row) * (N / 2) + n0 / 2 + c0 / 2) = uint2(as_type<uint>(qv[0]), as_type<uint>(qv[1]));
    if (c0 == 0) YS[size_t(row_start + row) * (N / 128) + n0 / 128] = am / 127.0f;
  }
}
