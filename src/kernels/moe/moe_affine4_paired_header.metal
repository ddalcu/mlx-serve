// Codes j and j+4 occupy the same nibble in adjacent halfwords. Both fit exactly in half.
inline half2 mlxserve_a4_codes(uint w, int j) {
  return half2(as_type<ushort2>((w >> (4 * j)) & 0x000f000fu));
}

// Within the 8 x 8 routes, pair adjacent occurrences of an expert.
// Return 64 for a singleton, 65 for a route handled by its earlier mate.
inline uint mlxserve_a4_mate(uint combo, uint lane, uint expert, uint lo, uint hi) {
  const uint a = lane, b = lane + 32;
  const bool ma = lo == expert, mb = hi == expert;
  const uint rank = simd_sum(uint(ma && a < combo) + uint(mb && b < combo));
  if (rank & 1u) return 65;
  return simd_min(min(ma && a > combo ? a : 64u, mb && b > combo ? b : 64u));
}
