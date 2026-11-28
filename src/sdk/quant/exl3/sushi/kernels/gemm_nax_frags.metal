using nfrag = vec<half, 8>;
template<uint N, bool Scaled = false>
__attribute__((always_inline)) static inline half2 nax_pairh(uint2 cw) {
  if constexpr (Scaled) return exl3_pairh(cw & uint2(0xffffu));
  else return exl3_mma_pairh(cw & uint2(0xffffu));
}
__attribute__((always_inline)) static inline uint nax_funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
template<bool Scaled = false>
__attribute__((always_inline)) static inline nfrag nax_wfrag(const device uint *words, uint lane) {
  constexpr uint N = 64u;
  const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
  const uint2 current = *(const device uint2 *)(words + source0);
  const uint previous = words[(source0 + 31u) & 31u];
  const uint slot = ((lane >> 3u) & 1u) * 2u;
  const uint hi0 = (current.x >> 16u) | (previous << 16u);
  const uint hi1 = (current.y >> 16u) | (current.x << 16u);
  const uint sh = 12u - slot * 4u;
  const half2 p00 = nax_pairh<N, Scaled>(uint2(hi0 >> sh, hi0 >> (sh - 4u)));
  const half2 p01 = nax_pairh<N, Scaled>(uint2(hi1 >> sh, hi1 >> (sh - 4u)));
  const half2 p10 = nax_pairh<N, Scaled>(uint2(current.x >> sh, current.x >> (sh - 4u)));
  const half2 p11 = nax_pairh<N, Scaled>(uint2(current.y >> sh, current.y >> (sh - 4u)));
  return nfrag(p00.x, p00.y, p01.x, p01.y, p10.x, p10.y, p11.x, p11.y);
}
// A lane's weights are 16m + 2b + {0, 1, 4, 5} and the same + 8: one funnel per quad, ending at
// its last weight. 16 weights span N whole bits, so the shifts depend on b alone.
static inline constexpr uint nax_end(uint N, uint b, uint j) { return ((2u * b + j + 1u) * N) >> 4u; }
__attribute__((always_inline)) static inline uint nax_sh(uint N, uint b, uint j) {
  const uint s0 = nax_end(N, 0u, 5u) - nax_end(N, 0u, j);
  return s0 + b * (nax_end(N, 1u, 5u) - nax_end(N, 1u, j) - s0);
}
template<uint N, bool Scaled = false, typename F>
__attribute__((always_inline)) static inline nfrag nax_quads(F lo, F hi, uint s0, uint s1, uint s4) {
  const half2 p0 = nax_pairh<N, Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)));
  const half2 p1 = nax_pairh<N, Scaled>(uint2(uint(lo >> s4), uint(lo)));
  const half2 p2 = nax_pairh<N, Scaled>(uint2(uint(hi >> s0), uint(hi >> s1)));
  const half2 p3 = nax_pairh<N, Scaled>(uint2(uint(hi >> s4), uint(hi)));
  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
}
template<uint N, bool Scaled = false>
__attribute__((always_inline)) static inline half2 nax_k5_pair(uint bits) {
  return nax_pairh<N, Scaled>(uint2(bits >> 5u, bits));
}
// A K5 lane's four codeword pairs lie in four adjacent words, funneled once at the lane's offset;
// word 0's predecessor is the tile's last word, as the trellis wraps.
template<uint N, bool Scaled = false>
__attribute__((always_inline)) static inline nfrag nax_k5_frag(const device uint *words, uint lane) {
  const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
  const uint word = (5u * group) >> 1u;
  const uint shift = 26u - 16u * (group & 1u) - 10u * ((lane >> 3u) & 1u);
  const uint prev = words[word == 0u ? N / 2u - 1u : word - 1u];
  const uint x = words[word], y = words[word + 1u], z = words[word + 2u];
  const uint a = nax_funnel(x, prev, shift);
  const uint b = nax_funnel(y, x, shift);
  const uint c = nax_funnel(z, y, shift);
  const half2 p0 = nax_k5_pair<N, Scaled>(nax_funnel(b, a, 28u));
  const half2 p1 = nax_k5_pair<N, Scaled>(b >> 8u);
  const half2 p2 = nax_k5_pair<N, Scaled>(nax_funnel(c, b, 20u));
  const half2 p3 = nax_k5_pair<N, Scaled>(c);
  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
}
template<uint N, bool Scaled = false>
__attribute__((always_inline)) static inline nfrag nax_wfrag_k(const device uint *words, uint lane) {
  // Every PAIR1 rate (n = 24..64): a lane's four odd codewords lie in 2 words at K1.5/K2, 3 words
  // at n = 26..62, or one aligned uint2 + previous word with pure 32-bit funnels at K4.
  if constexpr (EXL3_LANE_FIRST == 1u && N >= 24u && N <= 64u) {
    if constexpr (N == 64u) {
      const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
      const uint2 current = *(const device uint2 *)(words + source0);
      const uint previous = words[(source0 + 31u) & 31u];
      const uint s = 8u - (((lane >> 3u) & 1u) << 3u);
      return nax_quads<64u, Scaled>(nax_funnel(current.x, previous, s), nax_funnel(current.y, current.x, s), 0u, 16u, 0u);
    } else if constexpr (N == 32u) {
      const uint b = (lane >> 3u) & 1u;
      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
      const uint a = words[group];
      const uint pw = words[(group + 15u) & 15u];
      const uint s = 4u - (b << 2u);
      return nax_quads<32u, Scaled>(nax_funnel(a, pw, s + 16u), nax_funnel(a, pw, s), 0u, 8u, 0u);
    } else {
      constexpr uint W = N / 2u;
      const uint b = (lane >> 3u) & 1u;
      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
      const uint end = group * N + W + nax_end(N, 0u, 5u) + b * (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u));
      const uint last = (end - 1u) >> 5u;
      const uint s = (0u - end) & 31u;
      const uint d = nax_sh(N, b, 1u);
      if constexpr (N == 24u) {
        const uint pw = words[last == 0u ? W - 1u : last - 1u];
        const uint lo = nax_funnel(words[last], pw, s);
        return nax_quads<N, Scaled>(nax_funnel(lo, pw >> s, W), lo, 0u, d, 0u);
      } else if constexpr (N >= 38u) {
        const uint pw = words[last - 1u];
        const uint lo = nax_funnel(words[last], pw, s);
        const uint hi = nax_funnel(pw, words[last == 1u ? W - 1u : last - 2u], s);
        return nax_quads<N, Scaled>(nax_funnel(lo, hi, W), lo, 0u, d, 0u);
      } else {
        const uint prev_i = last == 0u ? W - 1u : last - 1u;
        const uint pw = words[prev_i];
        const uint lo = nax_funnel(words[last], pw, s);
        const uint hi = nax_funnel(pw, words[prev_i == 0u ? W - 1u : prev_i - 1u], s);
        return nax_quads<N, Scaled>(nax_funnel(lo, hi, W), lo, 0u, d, 0u);
      }
    }
  }
  if constexpr (N == 32u) {
    const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    const uint cur = words[group];
    const uint prev = words[(group + 15u) & 15u];
    const uint s = ((lane >> 3u) & 1u) ? 0u : 4u;
    const uint lo = cur >> s;
    const uint hi = ((cur >> 16u) | (prev << 16u)) >> s;
    const half2 p0 = nax_pairh<N, Scaled>(uint2(hi >> 10u, hi >> 8u));
    const half2 p1 = nax_pairh<N, Scaled>(uint2(hi >> 2u, hi));
    const half2 p2 = nax_pairh<N, Scaled>(uint2(lo >> 10u, lo >> 8u));
    const half2 p3 = nax_pairh<N, Scaled>(uint2(lo >> 2u, lo));
    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
  }
  if constexpr (N == 64u) return nax_wfrag<Scaled>(words, lane);
  if constexpr (N == 80u) return nax_k5_frag<N, Scaled>(words, lane);
  if constexpr (N == 96u) {
    constexpr uint W = 48u;
    const uint b = (lane >> 3u) & 1u;
    const uint end = 8u * N * (lane >> 4u) + N * (lane & 7u) + (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u)) * b + nax_end(N, 0u, 5u);
    const uint l = (end - 1u) >> 5u;
    const uint s = (0u - end) & 31u;
    const uint sp = (s + 16u) & 31u;
    const uint wm = words[l == 1u ? W - 1u : l - 2u];
    const uint w0 = words[l - 1u];
    const uint w1 = words[l];
    const uint w2 = words[l + 1u];
    const uint2 lo = uint2(nax_funnel(w1, w0, s), nax_funnel(w0, wm, sp));
    const uint2 hi = uint2(nax_funnel(w2, w1, sp), nax_funnel(w2, w1, s));
    const half2 p0 = nax_pairh<N, Scaled>(uint2(lo.y >> 14u, lo.y >> 8u));
    const half2 p1 = nax_pairh<N, Scaled>(uint2(lo.x >> 6u, lo.x));
    const half2 p2 = nax_pairh<N, Scaled>(uint2(hi.y >> 14u, hi.y >> 8u));
    const half2 p3 = nax_pairh<N, Scaled>(uint2(hi.x >> 6u, hi.x));
    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
  }
  if constexpr (N == 128u) {
    const uint wbase = (((lane & 16u) >> 1u) + (lane & 7u)) << 2u;
    const uint4 v = *(const device uint4 *)(words + wbase);
    const uint prev = words[(wbase + 63u) & 63u];
    const uint s = ((lane >> 3u) & 1u) ? 0u : 16u;
    const uint u0 = nax_funnel(v.x, prev, s);
    const uint u1 = nax_funnel(v.y, v.x, s);
    const uint u2 = nax_funnel(v.z, v.y, s);
    const uint u3 = nax_funnel(v.w, v.z, s);
    const half2 p0 = nax_pairh<N, Scaled>(uint2(u0 >> 8u, u0));
    const half2 p1 = nax_pairh<N, Scaled>(uint2(u1 >> 8u, u1));
    const half2 p2 = nax_pairh<N, Scaled>(uint2(u2 >> 8u, u2));
    const half2 p3 = nax_pairh<N, Scaled>(uint2(u3 >> 8u, u3));
    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
  }
  constexpr uint W = N / 2u;
  const uint b = (lane >> 3u) & 1u;
  const uint end_lo = 8u * N * (lane >> 4u) + N * (lane & 7u) + (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u)) * b + nax_end(N, 0u, 5u);
  const uint end_hi = end_lo + W;
  const uint l = (end_hi - 1u) >> 5u;
  const uint s = (0u - end_hi) & 31u;
  const uint s0 = nax_sh(N, b, 0u);
  const uint s1 = nax_sh(N, b, 1u);
  const uint s4 = nax_sh(N, b, 4u);
  if constexpr (N <= 58u) {
    // 3 adjacent words + 2 hardware funnels hold all 64 bits (W + s0 + 16 <= 64 for N <= 58).
    const uint p1 = l == 0u ? W - 1u : l - 1u;
    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    const uint w2 = words[l], w1 = words[p1], w0 = words[p0];
    const ulong bits = as_type<ulong>(uint2(nax_funnel(w2, w1, s), nax_funnel(w1, w0, s)));
    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(bits >> (W + s0)), uint(bits >> (W + s1))));
    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(bits >> (W + s4)), uint(bits >> W)));
    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(bits >> s0), uint(bits >> s1)));
    const half2 hp3 = nax_pairh<N, Scaled>(uint2(uint(bits >> s4), uint(bits)));
    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
  } else if constexpr (N <= 98u) {
    // 4 adjacent words + 3 hardware funnels hold 96 bits (W + s0 + 16 <= 96 for N = 60..98).
    const uint p2 = l == 0u ? W - 1u : l - 1u;
    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    const uint w3 = words[l], w2 = words[p2], w1 = words[p1], w0 = words[p0];
    const uint c = nax_funnel(w3, w2, s);
    const uint m = nax_funnel(w2, w1, s);
    const uint a = nax_funnel(w1, w0, s);
    const ulong lo = as_type<ulong>(uint2(c, m));
    const ulong hi = as_type<ulong>(uint2(m, a));
    uint cw5;
    if constexpr (N <= 62u) cw5 = uint(lo >> W);
    else cw5 = uint(hi >> (W - 32u));
    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(hi >> (W + s0 - 32u)), uint(hi >> (W + s1 - 32u))));
    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(hi >> (W + s4 - 32u)), cw5));
    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)));
    const half2 hp3 = nax_pairh<N, Scaled>(uint2(c >> s4, c));
    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
  } else {
    // 5 adjacent words + 4 hardware funnels hold 128 bits (W + s0 + 16 <= 119 for N = 100..126).
    const uint p3 = l == 0u ? W - 1u : l - 1u;
    const uint p2 = p3 == 0u ? W - 1u : p3 - 1u;
    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    const uint w4 = words[l], w3 = words[p3], w2 = words[p2], w1 = words[p1], w0 = words[p0];
    const uint d0 = nax_funnel(w4, w3, s);
    const uint d1 = nax_funnel(w3, w2, s);
    const uint d2 = nax_funnel(w2, w1, s);
    const uint d3 = nax_funnel(w1, w0, s);
    const ulong q0 = as_type<ulong>(uint2(d0, d1));
    const ulong q1 = as_type<ulong>(uint2(d1, d2));
    const ulong q2 = as_type<ulong>(uint2(d2, d3));
    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(q2 >> (W + s0 - 64u)), uint(q2 >> (W + s1 - 64u))));
    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(q1 >> (W + s4 - 32u)), uint(q1 >> (W - 32u))));
    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(q0 >> s0), uint(q0 >> s1)));
    const half2 hp3 = nax_pairh<N, Scaled>(uint2(d0 >> s4, d0));
    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
  }
}
__attribute__((always_inline)) static inline short2 nax_origin(uint lane) {
  const short qid = short(lane >> 2u);
  return short2(short(((qid & 2) | short(lane & 1u)) * 4), short((qid & 4) | short((lane >> 1u) & 3u)));
}
template <typename D>
__attribute__((always_inline)) static inline void nax_zero(thread D &dst) {
  for (uint s = 0u; s < dst.get_capacity(); s++) dst[s] = 0.0f;
}
// `rem` is the block's live row count: the 16-row tile is padded with zeros
// so a short run still runs the full mma. The half4 read is 8-byte aligned
// because IDIM is a multiple of 16 and origin.x a multiple of 4.
template <typename L, typename X>
static inline void nax_left(thread L &left, const device X *x, uint row, uint idim, uint kbase, short2 origin, uint rem) {
  using x4 = vec<X, 4>;
  const size_t r0 = (size_t)(row + uint(origin.y)) * (size_t)idim + kbase + uint(origin.x);
  const size_t r1 = r0 + 8u * (size_t)idim;
  const x4 v0 = (uint(origin.y) < rem) ? *(const device x4 *)(x + r0) : x4(0);
  const x4 v1 = (uint(origin.y) + 8u < rem) ? *(const device x4 *)(x + r1) : x4(0);
  for (uint c = 0u; c < 4u; c++) {
    left[c] = v0[c];
    left[4 + c] = v1[c];
  }
}
// Element offset of row `row`, clamped to the last input row, at the lane's column.
static inline size_t nax_row(uint row, uint last, uint idim, short2 origin) {
  return (size_t)min(row, last) * (size_t)idim + uint(origin.x);
}
template <typename L, typename X>
static inline void nax_left_rows(thread L &left, const device X *p0, const device X *p1) {
  using x4 = vec<X, 4>;
  const x4 v0 = *(const device x4 *)p0;
  const x4 v1 = *(const device x4 *)p1;
  for (uint c = 0u; c < 4u; c++) {
    left[c] = v0[c];
    left[4 + c] = v1[c];
  }
}
template <typename D, typename Y>
static inline void nax_store(const thread D &dst, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem) {
  const size_t o0 = (size_t)(row + uint(origin.y)) * (size_t)odim;
  const size_t o1 = o0 + 8u * (size_t)odim;
  const bool l0 = uint(origin.y) < rem;
  const bool l1 = uint(origin.y) + 8u < rem;
  for (uint ct = 0u; ct < 2u; ct++) {
    for (uint c = 0u; c < 4u; c++) {
      const uint col = obase + ct * 16u + uint(origin.x) + c;
      if (col >= odim) continue;
      if (l0) y[o0 + col] = Y(exl3_out(float(dst[ct * 8u + c])));
      if (l1) y[o1 + col] = Y(exl3_out(float(dst[ct * 8u + 4u + c])));
    }
  }
}
