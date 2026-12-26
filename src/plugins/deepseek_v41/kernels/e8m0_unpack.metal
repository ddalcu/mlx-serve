// e8m0_unpack: materialize 2-mode packed E8M0 scales into uint8 [E, ROWS, GROUPS].
// When EXPERT_SCALES is 16-byte aligned, each thread unpacks 16 scales (4 code bytes -> uint4 store).
const uint tid = thread_position_in_grid.x;
const uint e = thread_position_in_grid.y;
if (e >= uint(E)) return;
const uint mv = meta[e];
device uint8_t* dst = out + size_t(e) * uint(EXPERT_SCALES);

if ((uint(EXPERT_SCALES) & 15u) == 0u) {
  const uint n_vec = uint(EXPERT_CODE_BYTES) >> 2;
  if (tid >= n_vec) return;
  uint4 w;
  if ((mv & 0x80000000u) == 0u) {
    const uint base = mv & 0xFFu;
    auto src = codes + size_t(mv >> 8) * uint(EXPERT_CODE_BYTES) + (tid << 2);
#pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint pb = uint(src[k]);
      w[k] = (base + (pb & 3u))
           | ((base + ((pb >> 2u) & 3u)) << 8u)
           | ((base + ((pb >> 4u) & 3u)) << 16u)
           | ((base + ((pb >> 6u) & 3u)) << 24u);
    }
  } else {
    auto src = raw + size_t(mv & 0x7FFFFFFFu) * uint(EXPERT_SCALES) + (tid << 4);
#pragma unroll
    for (uint k = 0; k < 4u; ++k) {
      const uint o = k << 2;
      w[k] = uint(src[o]) | (uint(src[o + 1u]) << 8u) | (uint(src[o + 2u]) << 16u) | (uint(src[o + 3u]) << 24u);
    }
  }
  ((device uint4*)dst)[tid] = w;
  return;
}

if (tid >= uint(EXPERT_CODE_BYTES)) return;
const uint p0 = tid << 2;
if ((mv & 0x80000000u) == 0u) {
  const uint base = mv & 0xFFu;
  const uint packed_byte = uint(codes[size_t(mv >> 8) * uint(EXPERT_CODE_BYTES) + tid]);
#pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    if (p0 + j >= uint(EXPERT_SCALES)) break;
    dst[p0 + j] = uint8_t(base + ((packed_byte >> (j * 2u)) & 3u));
  }
} else {
  auto raw_e = raw + size_t(mv & 0x7FFFFFFFu) * uint(EXPERT_SCALES);
#pragma unroll
  for (uint j = 0; j < 4u; ++j) {
    if (p0 + j >= uint(EXPERT_SCALES)) break;
    dst[p0 + j] = raw_e[p0 + j];
  }
}
