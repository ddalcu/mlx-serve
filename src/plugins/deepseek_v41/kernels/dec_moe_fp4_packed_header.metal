// dec_moe_fp4_packed_header: 2-mode (direct-4 / raw) E8M0 scale reader for dec_moe_fp4_{up,down}_packed.
// Arithmetic matches dec_moe_fp4_header.metal bit for bit through dec_fp4_scale and dec_fp4_dot.

// The gate (acc[0]) and up (acc[1]) sums of expert `expert` at column `n_col` (and `n_col + N`) with packed scales.
template <int K, int N, int EXPERT_CODE_BYTES, typename T, typename CodesPtr, typename RawPtr, typename MetaPtr>
inline void dec_fp4_up_routed_packed(
    const device uint32_t* w,
    CodesPtr codes,
    RawPtr raw,
    MetaPtr meta,
    uint expert,
    uint n_col,
    const device T* x,
    uint lane,
    thread float (&acc)[2]
) {
  constexpr uint KW = K / 8, KG = K / 32, UPL = K / 1024;
  const size_t row = size_t(expert) * (2 * N) + n_col;
  const device uint4* w0 = (const device uint4*)(w + row * KW) + lane;
  const device uint4* w1 = (const device uint4*)(w + (row + N) * KW) + lane;
  const uint mv = meta[expert];
  const uint p0_base = n_col * KG + lane;
  acc[0] = acc[1] = 0.0f;
  if (__builtin_expect((mv & 0x80000000u) == 0u, 1)) {
    const uint b14 = (mv & 0xFFu) + 14u;
    auto codes_e = codes + size_t(mv >> 8) * uint(EXPERT_CODE_BYTES);
    const uint sh = (lane & 3u) * 2u;
    auto c0 = codes_e + (p0_base >> 2);
    auto c1 = c0 + uint(N) * (KG / 4);
#pragma unroll
    for (uint k = 0; k < UPL; ++k) {
      const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
      const uint code0 = (uint(c0[8 * k]) >> sh) & 3u;
      const uint code1 = (uint(c1[8 * k]) >> sh) & 3u;
      const float f0 = as_type<float>((b14 + code0) << 23);
      const float f1 = as_type<float>((b14 + code1) << 23);
      const device uint4* xu = (const device uint4*)x + (32 * k + lane) * 4;
      acc[0] = fma(f0, dec_fp4_dot(q0, xu), acc[0]);
      acc[1] = fma(f1, dec_fp4_dot(q1, xu), acc[1]);
    }
  } else {
    auto raw_e = raw + size_t(mv & 0x7FFFFFFFu) * (size_t(2u * uint(N)) * KG);
    const uint p1_base = p0_base + uint(N) * KG;
    for (uint k = 0; k < UPL; ++k) {
      const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
      const uint e0 = uint(raw_e[p0_base + 32 * k]);
      const uint e1 = uint(raw_e[p1_base + 32 * k]);
      const device uint4* xu = (const device uint4*)x + (32 * k + lane) * 4;
      acc[0] = fma(dec_fp4_scale(e0), dec_fp4_dot(q0, xu), acc[0]);
      acc[1] = fma(dec_fp4_scale(e1), dec_fp4_dot(q1, xu), acc[1]);
    }
  }
  acc[0] = simd_sum(acc[0]);
  acc[1] = simd_sum(acc[1]);
}

// A lane's part of expert `expert` column `col` of the fused-down bank (mxfp4, K inputs) with packed scales.
template <int K, int N, int EXPERT_CODE_BYTES, typename T, typename CodesPtr, typename RawPtr, typename MetaPtr>
inline float dec_fp4_down_routed_packed(
    const device uint32_t* w,
    CodesPtr codes,
    RawPtr raw,
    MetaPtr meta,
    uint expert,
    uint col,
    const device T* x,
    uint first,
    uint step
) {
  constexpr uint NU = K / 32;
  const size_t row = size_t(expert) * N + col;
  const device uint4* wp = (const device uint4*)(w + row * (K / 8));
  const uint mv = meta[expert];
  const uint p_base = col * NU;
  float acc = 0.0f;
  if (__builtin_expect((mv & 0x80000000u) == 0u, 1)) {
    const uint b14 = (mv & 0xFFu) + 14u;
    auto codes_e = codes + size_t(mv >> 8) * uint(EXPERT_CODE_BYTES);
    const uint sh = ((p_base + first) & 3u) * 2u;
    const uint c_step = step >> 2;
    uint ci = (p_base + first) >> 2;
    for (uint u = first; u < NU; u += step, ci += c_step) {
      const uint code = (uint(codes_e[ci]) >> sh) & 3u;
      acc = fma(as_type<float>((b14 + code) << 23), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
    }
  } else {
    auto raw_e = raw + size_t(mv & 0x7FFFFFFFu) * (size_t(N) * NU);
    for (uint u = first; u < NU; u += step) {
      const uint e = uint(raw_e[p_base + u]);
      acc = fma(dec_fp4_scale(e), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
    }
  }
  return acc;
}
