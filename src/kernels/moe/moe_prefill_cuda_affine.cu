// The sorted expert GEMM over an affine bank: y [R, N] = x rows of expert e against its N weight rows of BITS-bit
// codes (w [E, N, K * BITS / 32] u32, one little-endian bit stream a row), scales s and biases z [E, N, K / GS].
// Grid (256 * N / 128, E, splits) as the fp bank's kernel; the tile is `msv_expert_tile`'s affine arm.
extern __shared__ __align__(128) uint8_t smem[];
__shared__ int range[2];
const uint32_t e = blockIdx.y;
msv_expert_range(inds, inds_shape[0], e, range);
const int begin = range[0], end = range[1];
const long n0 = (long)e * N + blockIdx.x * 128;
const uint8_t* wb = reinterpret_cast<const uint8_t*>(w) + n0 * (K * BITS / 8);
for (int r0 = begin + (int)blockIdx.z * 64; r0 < end; r0 += (int)gridDim.z * 64) {
  const int mv = end - r0 < 64 ? end - r0 : 64;
  float acc[2][4][4];
  msv_expert_tile<4, K, BDEP, STG, T, BITS, GS>(smem, nullptr, mv,
      [&](int row) { return x + (long)(r0 + row) * K; },
      [&](int r) { return wb + (long)r * (K * BITS / 8); },
      [&](int r) { return msv_affine_row<S>{s + (n0 + r) * (K / GS), z + (n0 + r) * (K / GS)}; }, acc);
  msv_tile_store(y, acc, r0, mv, N, blockIdx.x * 128);
}
