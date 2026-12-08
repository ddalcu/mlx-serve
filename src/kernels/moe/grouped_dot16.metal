struct mlxserve_q16 {
  ulong lo;
  ulong hi;
};

// Two halves of eight codes each (`lo` holds codes 0-7, `hi` codes 8-15).
template <int BITS>
inline float mlxserve_aff_dot8x2(ulong lo, ulong hi, thread const float* x) {
  if constexpr (BITS == 8) {
    const uchar4 a0 = as_type<uchar4>(uint(lo)), a1 = as_type<uchar4>(uint(lo >> 32));
    const uchar4 b0 = as_type<uchar4>(uint(hi)), b1 = as_type<uchar4>(uint(hi >> 32));
    return ((float(a0.x) * x[0] + float(a0.y) * x[1]) + (float(a0.z) * x[2] + float(a0.w) * x[3])) +
           ((float(a1.x) * x[4] + float(a1.y) * x[5]) + (float(a1.z) * x[6] + float(a1.w) * x[7])) +
           ((float(b0.x) * x[8] + float(b0.y) * x[9]) + (float(b0.z) * x[10] + float(b0.w) * x[11])) +
           ((float(b1.x) * x[12] + float(b1.y) * x[13]) + (float(b1.z) * x[14] + float(b1.w) * x[15]));
  }
  constexpr ulong M = (1ul << BITS) - 1ul;
  float a = 0.0f, b = 0.0f;
  for (int j = 0; j < 8; ++j) {
    a += x[j] * float((lo >> (BITS * j)) & M);
    b += x[8 + j] * float((hi >> (BITS * j)) & M);
  }
  return a + b;
}

// One lane's 16 consecutive codes loaded once into (lo, hi) for reuse across grouped token slots.
template <int BITS>
inline mlxserve_q16 mlxserve_aff_load16(const device uint32_t* p, size_t chunk) {
  if constexpr (BITS == 4) {
    const uint2 w = ((const device uint2*)p)[chunk];
    return { ulong(w.x), ulong(w.y) };
  } else if constexpr (BITS == 3) {
    const device ushort* wp = (const device ushort*)p + chunk * 3;
    const uint u0 = wp[0], u1 = wp[1], u2 = wp[2];
    return { ulong(u0 | (u1 << 16)), ulong((u1 >> 8) | (u2 << 8)) };
  } else if constexpr (BITS == 8) {
    const uint4 w = ((const device uint4*)p)[chunk];
    return { ulong(w.x) | (ulong(w.y) << 32), ulong(w.z) | (ulong(w.w) << 32) };
  } else if constexpr (BITS == 2) {
    const uint w = p[chunk];
    return { ulong(w & 0xFFFFu), ulong(w >> 16) };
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
    return { lo, hi };
  }
}
