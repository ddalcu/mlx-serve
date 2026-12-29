inline float dq4(uint x) {
    return float(as_type<half>(ushort(((x & 7u) << 9) | ((x & 8u) << 12))) * 16384.0h);
}
inline float e8m0f(uint b) {
    return as_type<float>(b == 0u ? 0x400000u : b == 255u ? 0x7fc00000u : b << 23);
}
