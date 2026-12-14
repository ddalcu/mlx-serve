// Interleave short output stripes across routes so neighboring threadgroups share cached weights.
template <uint Width, uint Stripe>
inline uint2 aff_tile(uint3 pos, uint depth) {
  if constexpr (Stripe > 1 && Width % Stripe == 0) {
    const uint i = pos.z * Width + pos.y;
    const uint section = (i / Stripe) / depth;
    return uint2(section * Stripe + i % Stripe, i / Stripe - section * depth);
  }
  return pos.yz;
}

inline float mlxserve_a4_dot16(uint2 w, thread const float* x) {
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((w.x >> (4 * j)) & 0xFu);
    b += x[8 + j] * float((w.y >> (4 * j)) & 0xFu);
  }
  return a + b;
}

inline float mlxserve_a3_dot16(const device ushort* wp, thread const float* x) {
  const uint u0 = wp[0], u1 = wp[1], u2 = wp[2];
  const uint w0 = u0 | (u1 << 16);
  const uint w1 = (u1 >> 8) | (u2 << 8);
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((w0 >> (3 * j)) & 0x7u);
    b += x[8 + j] * float((w1 >> (3 * j)) & 0x7u);
  }
  return a + b;
}

// Two halves of eight codes each (`lo` holds codes 0-7, `hi` codes 8-15), summed as the 3/4-bit dots sum them.
template <int BITS>
inline float mlxserve_aff_dot8x2(ulong lo, ulong hi, thread const float* x) {
  constexpr ulong M = (1ul << BITS) - 1ul;
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((lo >> (BITS * j)) & M);
    b += x[8 + j] * float((hi >> (BITS * j)) & M);
  }
  return a + b;
}

// One lane's 16 consecutive codes of an affine row, `chunk` 16-value chunks into the row at `p` (2 * BITS bytes each).
template <int BITS>
inline float mlxserve_aff_dot16(const device uint32_t* p, size_t chunk, thread const float* x) {
  if constexpr (BITS == 4) {
    return mlxserve_a4_dot16(((const device uint2*)p)[chunk], x);
  } else if constexpr (BITS == 3) {
    return mlxserve_a3_dot16((const device ushort*)p + chunk * 3, x);
  } else if constexpr (BITS == 8) {
    const uint4 w = ((const device uint4*)p)[chunk];
    return mlxserve_aff_dot8x2<8>(ulong(w.x) | (ulong(w.y) << 32), ulong(w.z) | (ulong(w.w) << 32), x);
  } else if constexpr (BITS == 2) {
    const uint w = p[chunk];
    return mlxserve_aff_dot8x2<2>(ulong(w & 0xFFFFu), ulong(w >> 16), x);
  } else {
    // 5/6-bit: BITS ushorts a chunk, eight codes in BITS bytes.
    const device ushort* u = (const device ushort*)p + chunk * BITS;
    ulong lo = 0, hi = 0;
    for (int i = 0; i < BITS; ++i) {
      const ulong v = ulong(u[i]);
      const int bit = 16 * i;
      constexpr int H = 8 * BITS;
      if (bit < H) lo |= v << bit;
      if (bit + 16 > H) hi |= (bit >= H) ? (v << (bit - H)) : (v >> (H - bit));
    }
    return mlxserve_aff_dot8x2<BITS>(lo, hi, x);
  }
}
