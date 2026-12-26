/// Word `i` of quarter `g` of a tile whose words lie `stride` tiles apart in fours, each quarter's first four in front.
inline uint oqh_word(const device uint* tile, int stride, int words, int g, int i) {
  int j = i < 4 ? 4 * g + i : 16 + (words - 4) * g + i - 4;
  return tile[(j >> 2) * stride * 4 + (j & 3)];
}

/// The `F`-bit fine fields of step `t`, one a byte.
template <int F>
inline uint oqh_fine(const thread uint* w, int t) {
  if (F == 2) return (w[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  if (F == 4) return (w[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
  const thread uint* a = w + 3 * (t >> 3);
  int s = t & 7;
  if (s < 6) return (a[s >> 1] >> (3 * (s & 1))) & 0x07070707u;
  if (s == 6) return ((a[0] >> 6) & 0x03030303u) | ((a[1] >> 4) & 0x04040404u);
  return ((a[1] >> 7) & 0x01010101u) | ((a[2] >> 5) & 0x06060606u);
}

/// Step `t`'s four values from its trellis window `x`.
template <int F, int MULS, int SCALE, int DELTA>
inline uint oqh_values(uint x, int t, const thread uint* fine) {
  constexpr uint one[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
  constexpr uint k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  constexpr uint k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  if (F == 0) {
    uint a = x * one[t & 3];
    return (a & 0x87878787u) * 0x11u + a;
  }
  uint a = x * k0[t & 3];
  uint c = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
  if (MULS == 3) c += (x * k1[t & 3]) & 0x0F0F0F0Fu;
  return SCALE * c + DELTA * oqh_fine<F>(fine, t);
}
