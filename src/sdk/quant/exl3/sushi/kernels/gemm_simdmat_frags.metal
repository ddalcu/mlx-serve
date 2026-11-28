#define SMAT_UNROLL _Pragma("clang loop unroll(full)")
__attribute__((always_inline)) static inline uint smat_funnel(uint late, uint early, uint s) {
  return uint(((ulong(early) << 32u) | ulong(late)) >> s);
}
template<uint N, bool Scaled = false>
__attribute__((always_inline)) static inline half2 smat_pairh(uint2 cw) {
  if constexpr (Scaled) return exl3_pairh(cw & uint2(0xffffu));
  else return exl3_mma_pairh(cw & uint2(0xffffu));
}
template<uint N, bool Scaled = false>
__attribute__((always_inline)) static inline half2 smat_pair(uint f, uint s0, uint s1) {
  return smat_pairh<N, Scaled>(uint2(f >> s0, f >> s1));
}
// The group's weights 0..L come from one 32-bit funnel ending at weight L, the rest from
// one ending at weight 7: L is the widest split whose first codeword still fits.
static inline constexpr uint smat_split(uint N) {
  return exl3_end(N, 7u) - exl3_end(N, 0u) <= 16u ? 7u : exl3_end(N, 5u) - exl3_end(N, 0u) <= 16u ? 5u : 3u;
}
template<uint N, bool Scaled = false>
__attribute__((always_inline)) static inline void smat_group(const device uint *words, uint g, thread half2 *p) {
  if constexpr (EXL3_LANE_FIRST == 1u) {
    if constexpr (N == 64u) {
      const uint curr = words[g];
      const uint prev = words[(g + 31u) & 31u];
      p[0] = smat_pairh<N, Scaled>(uint2(0u, (prev << 8u) | (curr >> 24u)));
      p[1] = smat_pairh<N, Scaled>(uint2(0u, curr >> 16u));
      p[2] = smat_pairh<N, Scaled>(uint2(0u, curr >> 8u));
      p[3] = smat_pairh<N, Scaled>(uint2(0u, curr));
    } else if constexpr (N <= 42u) {
      constexpr uint W = N / 2u;
      const uint lo = uint(exl3_window(words, W * g + W, W, false));
      p[0] = smat_pair<N, Scaled>(lo, 0u, W - exl3_end(N, 1u));
      p[1] = smat_pair<N, Scaled>(lo, 0u, W - exl3_end(N, 3u));
      p[2] = smat_pair<N, Scaled>(lo, 0u, W - exl3_end(N, 5u));
      p[3] = smat_pair<N, Scaled>(lo, 0u, 0u);
    } else {
      constexpr uint W = N / 2u;
      constexpr uint E = exl3_end(N, 5u);
      const uint lo = uint(exl3_window(words, W * g + E, W, false));
      const uint hi = uint(exl3_window(words, W * g + W, W, false));
      p[0] = smat_pair<N, Scaled>(lo, 0u, E - exl3_end(N, 1u));
      p[1] = smat_pair<N, Scaled>(lo, 0u, E - exl3_end(N, 3u));
      p[2] = smat_pair<N, Scaled>(lo, 0u, 0u);
      p[3] = smat_pair<N, Scaled>(hi, 0u, 0u);
    }
    return;
  }
  if constexpr (N == 64u) {
    const uint cur = words[g];
    const uint prev = words[(g + 31u) & 31u];
    const uint hi = (cur >> 16u) | (prev << 16u);
    p[0] = smat_pair<N, Scaled>(hi, 12u, 8u);
    p[1] = smat_pair<N, Scaled>(hi, 4u, 0u);
    p[2] = smat_pair<N, Scaled>(cur, 12u, 8u);
    p[3] = smat_pair<N, Scaled>(cur, 4u, 0u);
  } else if constexpr (exl3_end(N, 3u) - exl3_end(N, 0u) > 16u || N / 2u - exl3_end(N, 4u) > 16u) {
    constexpr uint W = N / 2u;
    const uint end = W * g + W;
    const uint last = (end - 1u) >> 5u;
    const uint prev = last == 0u ? W - 1u : last - 1u;
    const uint third = prev == 0u ? W - 1u : prev - 1u;
    const uint s = (0u - end) & 31u;
    const uint a = words[last], b = words[prev], c = words[third];
    const uint w0 = smat_funnel(a, b, s);
    const uint w1 = smat_funnel(b, c, s);
    if constexpr (exl3_lane_sh(N, 0u) + 16u <= 64u) {
      const ulong bits = as_type<ulong>(uint2(w0, w1));
      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
        p[j] = smat_pairh<N, Scaled>(uint2(uint(bits >> exl3_lane_sh(N, 2u * j)), uint(bits >> exl3_lane_sh(N, 2u * j + 1u))));
      }
    } else {
      constexpr uint low = W & (0u - W);
      constexpr bool need4 = exl3_lane_sh(N, 0u) + 16u > 64u + (low < 32u ? low : 32u);
      const uint w2 = need4 ? smat_funnel(c, words[third == 0u ? W - 1u : third - 1u], s) : (c >> s);
      const ulong b0 = as_type<ulong>(uint2(w0, w1));
      const ulong b1 = as_type<ulong>(uint2(w1, w2));
      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
        const uint sh0 = exl3_lane_sh(N, 2u * j);
        const uint sh1 = exl3_lane_sh(N, 2u * j + 1u);
        const uint c0 = sh0 <= 48u ? uint(b0 >> sh0) : uint(b1 >> (sh0 - 32u));
        const uint c1 = sh1 <= 48u ? uint(b0 >> sh1) : uint(b1 >> (sh1 - 32u));
        p[j] = smat_pairh<N, Scaled>(uint2(c0, c1));
      }
    }
  } else {
    constexpr uint W = N / 2u;
    constexpr uint L = smat_split(N);
    const uint lo = uint(exl3_window(words, W * g + exl3_end(N, L), W, false));
    const uint hi = (L < 7u) ? uint(exl3_window(words, W * g + W, W, false)) : 0u;
    constexpr uint E = exl3_end(N, L);
    p[0] = smat_pair<N, Scaled>(lo, E - exl3_end(N, 0u), E - exl3_end(N, 1u));
    p[1] = smat_pair<N, Scaled>(lo, E - exl3_end(N, 2u), E - exl3_end(N, 3u));
    p[2] = L >= 5u ? smat_pair<N, Scaled>(lo, E - exl3_end(N, 4u), E - exl3_end(N, 5u)) : smat_pair<N, Scaled>(hi, W - exl3_end(N, 4u), W - exl3_end(N, 5u));
    p[3] = L == 7u ? smat_pair<N, Scaled>(lo, E - exl3_end(N, 6u), 0u) : smat_pair<N, Scaled>(hi, W - exl3_end(N, 6u), 0u);
  }
}
