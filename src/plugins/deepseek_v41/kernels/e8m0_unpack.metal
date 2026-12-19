// e8m0_unpack: materialize packed 2-bit+escape E8M0 scales into uint8 [E, ROWS, GROUPS].
// Grid (ceil_256(EXPERT_CODE_BYTES), E, 1): one thread unpacks four scales (one code byte) of expert e.
const uint byte_idx = thread_position_in_grid.x;
const uint e = thread_position_in_grid.y;
if (byte_idx >= uint(EXPERT_CODE_BYTES) || e >= uint(E)) return;
const uint p0 = byte_idx << 2;
const uint lv = lut[e];
const uint blk_base = e * uint(BLOCKS_PER_EXPERT);
device uint8_t* dst = out + size_t(e) * uint(EXPERT_SCALES);

uint word = 0u;
if ((lv & 0x01000000u) != 0u) {
  word = escapes[offsets[blk_base] + byte_idx];
} else {
  const uint packed_byte = uint(codes[size_t(e) * uint(EXPERT_CODE_BYTES) + byte_idx]);
#pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    const uint p = p0 + j;
    if (p >= uint(EXPERT_SCALES)) break;
    const uint code = (packed_byte >> (j * 2u)) & 3u;
    uint v = (lv >> (code * 8u)) & 0xFFu;
    if (code == 3u) {
      const uint blk = blk_base + (p >> 12);
      uint lo = offsets[blk];
      uint hi = offsets[blk + 1];
      const uint want = p & 4095u;
      v = 0u;
      while (lo < hi) {
        const uint mid = lo + ((hi - lo) >> 1);
        const uint entry = escapes[mid];
        const uint pos = entry >> 8;
        if (pos == want) {
          v = entry & 0xFFu;
          break;
        }
        if (pos < want) lo = mid + 1;
        else hi = mid;
      }
    }
    word |= (v << (j * 8u));
  }
}

if ((uint(EXPERT_SCALES) & 3u) == 0u) {
  ((device uint32_t*)dst)[byte_idx] = word;
} else {
#pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    const uint p = p0 + j;
    if (p >= uint(EXPERT_SCALES)) break;
    dst[p] = uint8_t((word >> (j * 8u)) & 0xFFu);
  }
}
