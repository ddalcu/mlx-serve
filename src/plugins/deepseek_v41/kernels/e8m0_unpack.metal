// e8m0_unpack: materialize 2-mode packed E8M0 scales into uint8 [E, ROWS, GROUPS].
// Grid (ceil_256(EXPERT_CODE_BYTES), E, 1): one thread unpacks four scales of expert e.
const uint byte_idx = thread_position_in_grid.x;
const uint e = thread_position_in_grid.y;
if (byte_idx >= uint(EXPERT_CODE_BYTES) || e >= uint(E)) return;
const uint p0 = byte_idx << 2;
const uint mv = meta[e];
device uint8_t* dst = out + size_t(e) * uint(EXPERT_SCALES);

uint word = 0u;
if ((mv & 0x80000000u) == 0u) {
  const uint base = mv & 0xFFu;
  const uint packed_byte = uint(codes[size_t(mv >> 8) * uint(EXPERT_CODE_BYTES) + byte_idx]);
#pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    if (p0 + j >= uint(EXPERT_SCALES)) break;
    word |= (base + ((packed_byte >> (j * 2u)) & 3u)) << (j * 8u);
  }
} else {
  auto raw_e = raw + size_t(mv & 0x7FFFFFFFu) * uint(EXPERT_SCALES);
#pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    const uint p = p0 + j;
    if (p >= uint(EXPERT_SCALES)) break;
    word |= uint(raw_e[p]) << (j * 8u);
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
