// dec_moe_fp4: the decode MoE over mxfp4 routed experts (and the mxfp8 shared expert, whose gate/up reader is
// `dec_up_shared` of dec_moe_up_header.metal). A lane owns the units of 32 inputs u = 32 k + lane, so one load covers 32
// adjacent units: 16 bytes of codes and one e8m0 scale byte a unit.

// The two e2m1 codes of byte `b` (low nibble first) as floats, each 2^-14 of its value: sign, then the other three bits
// placed as an fp16's top exponent and mantissa bits (a zero exponent field is the 0.5 subnormal).
inline float2 dec_fp4_pair(uint b) {
  const uint v = ((b & 0x07u) << 9) | ((b & 0x08u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
  return float2(as_type<half2>(v));
}

// e8m0 `e` as 2^(e - 127), times the 2^14 `dec_fp4_pair` leaves out.
inline float dec_fp4_scale(uint e) {
  return as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 16384.0f;
}

// One unit's dot: the 32 codes in `q` against the 32 activations at `x` (bf16).
inline float dec_fp4_dot(uint4 q, const device uint4* x) {
  float d = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint4 xq = x[c];
    const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
    const uint a = c == 0 ? q.x : c == 1 ? q.y : c == 2 ? q.z : q.w;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 wv = dec_fp4_pair((a >> (8 * p)) & 0xFFu);
      d = fma(xf[2 * p], wv.x, d);
      d = fma(xf[2 * p + 1], wv.y, d);
    }
  }
  return d;
}

// The gate (acc[0]) and up (acc[1]) sums of expert `expert` column `n_col` (and `n_col + N`) of the fused gate+up bank
// against `x`. `PACKED == 0`: raw uint8 `scales`; `PACKED == 1`: 2-mode (direct-4 `scales` / raw fallback `sraw` + `smeta`).
template <int PACKED, int EXPERT_CODE_BYTES, int K, int N, typename T, typename ScPtr, typename RawPtr, typename MetaPtr>
inline void dec_fp4_up_routed(
    const device uint32_t* w,
    ScPtr scales,
    RawPtr sraw,
    MetaPtr smeta,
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
  acc[0] = acc[1] = 0.0f;
  if (PACKED == 0) {
    auto s0 = scales + row * KG + lane;
    auto s1 = scales + (row + N) * KG + lane;
#pragma unroll
    for (uint k = 0; k < UPL; ++k) {
      const uint4 q0 = w0[32 * k], q1 = w1[32 * k];
      const float f0 = dec_fp4_scale(uint(s0[32 * k])), f1 = dec_fp4_scale(uint(s1[32 * k]));
      const device uint4* xu = (const device uint4*)x + (32 * k + lane) * 4;
      acc[0] = fma(f0, dec_fp4_dot(q0, xu), acc[0]);
      acc[1] = fma(f1, dec_fp4_dot(q1, xu), acc[1]);
    }
  } else {
    const uint mv = smeta[expert];
    const uint p0_base = n_col * KG + lane;
    if (__builtin_expect((mv & 0x80000000u) == 0u, 1)) {
      const uint b14 = (mv & 0xFFu) + 14u;
      auto codes_e = scales + size_t(mv >> 8) * uint(EXPERT_CODE_BYTES);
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
      auto raw_e = sraw + size_t(mv & 0x7FFFFFFFu) * (size_t(2u * uint(N)) * KG);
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
  }
  acc[0] = simd_sum(acc[0]);
  acc[1] = simd_sum(acc[1]);
}

// A lane's part of expert `expert` column `col` of the fused-down bank (mxfp4, K inputs) against `x`: units first,
// first + step... `PACKED == 0`: raw uint8 `scales`; `PACKED == 1`: 2-mode packed scales.
template <int PACKED, int EXPERT_CODE_BYTES, int K, int N, typename T, typename ScPtr, typename RawPtr, typename MetaPtr>
inline float dec_fp4_down_routed(
    const device uint32_t* w,
    ScPtr scales,
    RawPtr sraw,
    MetaPtr smeta,
    uint expert,
    uint col,
    const device T* x,
    uint first,
    uint step
) {
  constexpr uint NU = K / 32;
  const size_t row = size_t(expert) * N + col;
  const device uint4* wp = (const device uint4*)(w + row * (K / 8));
  float acc = 0.0f;
  if (PACKED == 0) {
    auto sp = scales + row * NU;
    for (uint u = first; u < NU; u += step) acc = fma(dec_fp4_scale(uint(sp[u])), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
  } else {
    const uint mv = smeta[expert];
    const uint p_base = col * NU;
    if (__builtin_expect((mv & 0x80000000u) == 0u, 1)) {
      const uint b14 = (mv & 0xFFu) + 14u;
      auto codes_e = scales + size_t(mv >> 8) * uint(EXPERT_CODE_BYTES);
      const uint sh = ((p_base + first) & 3u) * 2u;
      const uint c_step = step >> 2;
      uint ci = (p_base + first) >> 2;
      for (uint u = first; u < NU; u += step, ci += c_step) {
        const uint code = (uint(codes_e[ci]) >> sh) & 3u;
        acc = fma(as_type<float>((b14 + code) << 23), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
      }
    } else {
      auto raw_e = sraw + size_t(mv & 0x7FFFFFFFu) * (size_t(N) * NU);
      for (uint u = first; u < NU; u += step) {
        const uint e = uint(raw_e[p_base + u]);
        acc = fma(dec_fp4_scale(e), dec_fp4_dot(wp[u], (const device uint4*)x + u * 4), acc);
      }
    }
  }
  return acc;
}

// A lane's part of the shared expert's down row `row` (mxfp8, K inputs: a unit is 32 bytes) against `x`, as above.
template <int K, typename T>
inline float dec_fp4_down_shared(const device uint32_t* sw, const device uint8_t* ss, size_t row, const device T* x, uint first, uint step) {
  constexpr uint NU = K / 32;
  const device uint4* wp = (const device uint4*)(sw + row * (K / 4));
  const device uint8_t* sp = ss + row * (K / 32);
  float acc = 0.0f;
  for (uint u = first; u < NU; u += step) {
    const uint4 q0 = wp[2 * u], q1 = wp[2 * u + 1];
    const uint qs[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float d = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 xq = ((const device uint4*)x)[u * 4 + c];
      const float xf[8] = {dec_up_bf(xq.x, 0), dec_up_bf(xq.x, 1), dec_up_bf(xq.y, 0), dec_up_bf(xq.y, 1), dec_up_bf(xq.z, 0), dec_up_bf(xq.z, 1), dec_up_bf(xq.w, 0), dec_up_bf(xq.w, 1)};
      const float4 a = dec_up_e4m3x4(qs[2 * c]), b = dec_up_e4m3x4(qs[2 * c + 1]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        d = fma(xf[i], a[i], d);
        d = fma(xf[4 + i], b[i], d);
      }
    }
    const uint e = uint(sp[u]);
    acc = fma(as_type<float>(e == 0u ? 0x400000u : (e << 23)) * 256.0f, d, acc);
  }
  return acc;
}
