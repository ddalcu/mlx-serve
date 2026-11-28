// Eight weights span N/2 whole bits, so weight j of an eight-weight group
// ends exl3_end(N, j) bits past the group's first bit.
static inline constexpr uint exl3_end(uint N, uint j) { return ((j + 1u) * N) >> 4u; }
// The 64 stream bits ending at bit `end` of a tile of `nwords` words (the tile
// wraps). Two words carry only the last 32 + end % 32 of them; `full` reads a third.
__attribute__((always_inline)) static inline ulong exl3_window(const device uint *words, uint end, uint nwords, bool full) {
  const uint last = (end - 1u) >> 5u;
  const uint prev = last == 0u ? nwords - 1u : last - 1u;
  const uint s = (0u - end) & 31u;
  ulong bits = (((ulong)words[prev] << 32u) | (ulong)words[last]) >> s;
  if (full) bits |= ((ulong)words[prev == 0u ? nwords - 1u : prev - 1u] << 32u) << (32u - s);
  return bits;
}
// Lane l reads weights 8l..8l+7 from the bits ending at its group's last bit; weight
// j's codeword ends exl3_lane_sh(N, j) bits before that. The least nonzero end % 32 is
// W's lowest set bit, so a longer first codeword takes the third word.
static inline constexpr uint exl3_lane_sh(uint N, uint j) { return N / 2u - exl3_end(N, j); }
// The first codeword a codebook decodes: a pair codec that reads only odd weights skips weight 0's.
#ifndef EXL3_LANE_FIRST
#define EXL3_LANE_FIRST 0u
#endif
template<bool Wide, bool Funnel = false, uint PairKind = 0u> struct exl3_lane_type {
  using type = ulong;
  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool full) {
    return exl3_window(words, end, W, full);
  }
};
// exl3_window's bits with a third word, built as two 32-bit funnels of adjacent words
// (s < 32): OR-ing the third word into a 64-bit shift costs the ALU-bound decode GEMV far more.
template<> struct exl3_lane_type<false, true, 0u> {
  using type = ulong;
  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    const uint last = (end - 1u) >> 5u;
    const uint prev = last == 0u ? W - 1u : last - 1u;
    const uint third = prev == 0u ? W - 1u : prev - 1u;
    const uint s = (0u - end) & 31u;
    const uint a = words[last];
    const uint b = words[prev];
    const uint c = words[third];
    return as_type<ulong>(uint2(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s)));
  }
};
// PAIR1 narrow (N <= 42, EXL3_LANE_FIRST == 1u): all 4 odd codewords lie in bits 0..31 -> single 32-bit uint.
template<> struct exl3_lane_type<false, false, 1u> {
  using type = uint;
  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    const uint last = (end - 1u) >> 5u;
    const uint prev = last == 0u ? W - 1u : last - 1u;
    const uint s = (0u - end) & 31u;
    return uint((((ulong)words[prev] << 32u) | (ulong)words[last]) >> s);
  }
};
// PAIR1 medium (42 < N <= 108, EXL3_LANE_FIRST == 1u): uint2 keeps sh <= 16u as 32-bit shifts and sh > 16u as 32-bit funnels.
template<> struct exl3_lane_type<false, false, 2u> {
  using type = uint2;
  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    const uint last = (end - 1u) >> 5u;
    const uint prev = last == 0u ? W - 1u : last - 1u;
    const uint s = (0u - end) & 31u;
    const uint a = words[last];
    const uint b = words[prev];
    return uint2(uint((((ulong)b << 32u) | (ulong)a) >> s), b >> s);
  }
};
template<> struct exl3_lane_type<false, true, 2u> {
  using type = uint2;
  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    const uint last = (end - 1u) >> 5u;
    const uint prev = last == 0u ? W - 1u : last - 1u;
    const uint third = prev == 0u ? W - 1u : prev - 1u;
    const uint s = (0u - end) & 31u;
    const uint a = words[last];
    const uint b = words[prev];
    const uint c = words[third];
    return uint2(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s));
  }
};
// Wide lane read (N > 108, up to 72 bits spanning 3 words when 64 + low >= sh0 + 16, else 4 words):
// uint3 holds bits [0..95] with 3-4 loads and 2-3 hardware funnels instead of double 64-bit exl3_window.
template<> struct exl3_lane_type<true, false, 0u> {
  using type = uint3;
  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    const uint last = (end - 1u) >> 5u;
    const uint prev = last == 0u ? W - 1u : last - 1u;
    const uint third = prev == 0u ? W - 1u : prev - 1u;
    const uint s = (0u - end) & 31u;
    const uint a = words[last];
    const uint b = words[prev];
    const uint c = words[third];
    return uint3(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s), c >> s);
  }
};
template<> struct exl3_lane_type<true, true, 0u> {
  using type = uint3;
  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    const uint last = (end - 1u) >> 5u;
    const uint prev = last == 0u ? W - 1u : last - 1u;
    const uint third = prev == 0u ? W - 1u : prev - 1u;
    const uint fourth = third == 0u ? W - 1u : third - 1u;
    const uint s = (0u - end) & 31u;
    const uint a = words[last];
    const uint b = words[prev];
    const uint c = words[third];
    const uint d = words[fourth];
    return uint3(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s), uint((((ulong)d << 32u) | (ulong)c) >> s));
  }
};
static inline constexpr uint exl3_pair_kind(uint N) {
  return (EXL3_LANE_FIRST == 1u && exl3_lane_sh(N, 0u) + 16u <= 64u)
    ? (exl3_lane_sh(N, 1u) + 16u <= 32u ? 1u : 2u)
    : (exl3_lane_sh(N, 0u) + 16u <= 32u ? 1u : 0u);
}
template<uint N> using exl3_lane_bits = typename exl3_lane_type<(exl3_lane_sh(N, 0u) + 16u > 64u), false, exl3_pair_kind(N)>::type;
__attribute__((always_inline)) static inline uint exl3_lane_word(uint bits, uint sh) { return bits >> sh; }
__attribute__((always_inline)) static inline uint exl3_lane_word(uint2 bits, uint sh) {
  return sh <= 16u ? (bits.x >> sh) : uint(as_type<ulong>(bits) >> sh);
}
__attribute__((always_inline)) static inline uint exl3_lane_word(ulong bits, uint sh) { return uint(bits >> sh); }
__attribute__((always_inline)) static inline uint exl3_lane_word(uint3 bits, uint sh) {
  return sh <= 48u ? uint(as_type<ulong>(uint2(bits.x, bits.y)) >> sh) : uint(as_type<ulong>(uint2(bits.y, bits.z)) >> (sh - 32u));
}
template<uint N>
__attribute__((always_inline)) static inline exl3_lane_bits<N> exl3_lane(const device uint *words, uint lane) {
  constexpr uint W = N / 2u;
  constexpr uint low = W & (0u - W);
  constexpr bool wide = exl3_lane_sh(N, 0u) + 16u > 64u;
  constexpr uint pk = exl3_pair_kind(N);
  constexpr bool full = wide
    ? (exl3_lane_sh(N, EXL3_LANE_FIRST) + 16u > 64u + (low < 32u ? low : 32u))
    : (exl3_lane_sh(N, EXL3_LANE_FIRST) + 16u > 32u + (low < 32u ? low : 32u));
  const uint end = W * lane + W;
  // Whenever a PAIR1 lane needs a third word and W < 32, the W bits under its 32-bit window are
  // the high W bits of the preceding lane's window, so a shuffle stands in for the third load and
  // second funnel (n = 46, 50, 52, 54, 56, 58, 60, 62). Every caller runs the simdgroup in step.
  if constexpr (EXL3_LANE_FIRST == 1u && full && W < 32u && exl3_lane_sh(N, 1u) + 16u <= W + 32u) {
    const uint low_bits = uint(exl3_window(words, end, W, false));
    const uint prior = simd_shuffle(low_bits, ushort((lane + 31u) & 31u));
    return uint2(low_bits, prior >> (32u - W));
  }
  return exl3_lane_type<wide, full, pk>::read(words, end, W, full);
}
// Weight t's 16-bit codeword is the window ending at floor((t+1)*K), with
// K = N/16; the pair (t0, t0+1) shares one 32-bit funnel read.
struct exl3_win { uint i0; uint i1; uint sh; uint fresh; };
__attribute__((always_inline)) static inline exl3_win exl3_pair_window(uint t0, uint N) {
  const uint e0 = ((t0 + 1u) * N) >> 4u;
  const uint e1 = ((t0 + 2u) * N) >> 4u;
  const uint b0 = e0 + 16u * N - 16u;
  const uint b2 = e1 + 16u * N;
  const uint j0 = b0 >> 5u;
  const uint j1 = (b2 - 1u) >> 5u;
  exl3_win w;
  w.i0 = j0 % (N >> 1u);
  w.i1 = j1 % (N >> 1u);
  w.sh = (j1 + 1u) * 32u - b2;
  w.fresh = e1 - e0;
  return w;
}

