// dec_moe_fp4_packed_header: 2-bit+escape E8M0 scale reader for dec_moe_fp4_{up,down}_packed.
// Arithmetic matches dec_moe_fp4_header.metal bit for bit through dec_fp4_scale and dec_fp4_dot.

template <typename OffPtr, typename EscPtr>
inline uint dec_fp4_lookup_escape(uint p, uint blk_base, OffPtr offsets, EscPtr escapes) {
  const uint blk = blk_base + (p >> 12);
  uint lo = offsets[blk];
  uint hi = offsets[blk + 1];
  const uint want = p & 4095u;
  while (lo < hi) {
    const uint mid = lo + ((hi - lo) >> 1);
    const uint entry = escapes[mid];
    const uint pos = entry >> 8;
    if (pos == want) return entry & 0xFFu;
    if (pos < want) lo = mid + 1;
    else hi = mid;
  }
  return 0u;
}

// The gate (acc[0]) and up (acc[1]) sums of expert `expert` at column `n_col` (and `n_col + N`) with packed scales.
template <int K, int N, int EXPERT_CODE_BYTES, int BLOCKS_PER_EXPERT, typename T, typename CodesPtr, typename LutPtr, typename OffPtr, typename EscPtr>
inline void dec_fp4_up_routed_packed(
    const device uint32_t* w,
    CodesPtr codes,
    LutPtr lut,
    OffPtr offsets,
    EscPtr escapes,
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
  const uint lut_val = lut[expert];
  const uint blk_base = expert * uint(BLOCKS_PER_EXPERT);
  const uint p0_base = n_col * KG + lane;
  const uint p1_base = (n_col + uint(N)) * KG + lane;
  acc[0] = acc[1] = 0.0f;
  if (__builtin_expect((lut_val & 0x01000000u) != 0u, 0)) {
    const uint raw_base = offsets[blk_base];
    for (uint k = 0; k < UPL; ++k) {
      const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
      const uint p0 = p0_base + 32 * k, p1 = p1_base + 32 * k;
      const uint e0 = (escapes[raw_base + (p0 >> 2)] >> ((p0 & 3u) * 8u)) & 0xFFu;
      const uint e1 = (escapes[raw_base + (p1 >> 2)] >> ((p1 & 3u) * 8u)) & 0xFFu;
      const device uint4* xu = (const device uint4*)x + (32 * k + lane) * 4;
      acc[0] = fma(dec_fp4_scale(e0), dec_fp4_dot(q0, xu), acc[0]);
      acc[1] = fma(dec_fp4_scale(e1), dec_fp4_dot(q1, xu), acc[1]);
    }
  } else {
    auto codes_e = codes + size_t(expert) * uint(EXPERT_CODE_BYTES);
    const uint sh0 = (p0_base & 3u) * 2u;
    const uint sh1 = (p1_base & 3u) * 2u;
    auto c0 = codes_e + (p0_base >> 2);
    auto c1 = codes_e + (p1_base >> 2);
#pragma unroll
    for (uint k = 0; k < UPL; ++k) {
      const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
      const uint code0 = (uint(c0[8 * k]) >> sh0) & 3u;
      const uint code1 = (uint(c1[8 * k]) >> sh1) & 3u;
      uint e0 = (lut_val >> (code0 * 8u)) & 0xFFu;
      uint e1 = (lut_val >> (code1 * 8u)) & 0xFFu;
      if (__builtin_expect(code0 == 3u || code1 == 3u, 0)) {
        if (code0 == 3u) e0 = dec_fp4_lookup_escape(p0_base + 32 * k, blk_base, offsets, escapes);
        if (code1 == 3u) e1 = dec_fp4_lookup_escape(p1_base + 32 * k, blk_base, offsets, escapes);
      }
      const float f0 = dec_fp4_scale(e0), f1 = dec_fp4_scale(e1);
      const device uint4* xu = (const device uint4*)x + (32 * k + lane) * 4;
      acc[0] = fma(f0, dec_fp4_dot(q0, xu), acc[0]);
      acc[1] = fma(f1, dec_fp4_dot(q1, xu), acc[1]);
    }
  }
  acc[0] = simd_sum(acc[0]);
  acc[1] = simd_sum(acc[1]);
}

// A lane's part of expert `expert` column `col` of the fused-down bank (mxfp4, K inputs) with packed scales.
template <int K, int N, int EXPERT_CODE_BYTES, int BLOCKS_PER_EXPERT, typename T, typename CodesPtr, typename LutPtr, typename OffPtr, typename EscPtr>
inline float dec_fp4_down_routed_packed(
    const device uint32_t* w,
    CodesPtr codes,
    LutPtr lut,
    OffPtr offsets,
    EscPtr escapes,
    uint expert,
    uint col,
    const device T* x,
    uint first,
    uint step
) {
  constexpr uint NU = K / 32;
  const size_t row = size_t(expert) * N + col;
  const device uint4* wp = (const device uint4*)(w + row * (K / 8));
  const uint lut_val = lut[expert];
  const uint blk_base = expert * uint(BLOCKS_PER_EXPERT);
  const uint p_base = col * NU;
  float acc = 0.0f;
  if (__builtin_expect((lut_val & 0x01000000u) != 0u, 0)) {
    const uint raw_base = offsets[blk_base];
    for (uint u = first; u < NU; u += step) {
      const uint p = p_base + u;
      const uint e = (escapes[raw_base + (p >> 2)] >> ((p & 3u) * 8u)) & 0xFFu;
      acc = fma(dec_fp4_scale(e), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
    }
  } else {
    auto codes_e = codes + size_t(expert) * uint(EXPERT_CODE_BYTES);
    if ((step & 3u) == 0u) {
      const uint sh = ((p_base + first) & 3u) * 2u;
      const uint c_step = step >> 2;
      uint ci = (p_base + first) >> 2;
      for (uint u = first; u < NU; u += step, ci += c_step) {
        const uint code = (uint(codes_e[ci]) >> sh) & 3u;
        uint e = (lut_val >> (code * 8u)) & 0xFFu;
        if (__builtin_expect(code == 3u, 0)) e = dec_fp4_lookup_escape(p_base + u, blk_base, offsets, escapes);
        acc = fma(dec_fp4_scale(e), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
      }
    } else {
      for (uint u = first; u < NU; u += step) {
        const uint p = p_base + u;
        const uint code = (uint(codes_e[p >> 2]) >> ((p & 3u) * 2u)) & 3u;
        uint e = (lut_val >> (code * 8u)) & 0xFFu;
        if (__builtin_expect(code == 3u, 0)) e = dec_fp4_lookup_escape(p, blk_base, offsets, escapes);
        acc = fma(dec_fp4_scale(e), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
      }
    }
  }
  return acc;
}
