constexpr int BITS = FMT == 1 ? 8 : 4;
constexpr int GROUP = FMT == 3 ? 16 : 32;
extern __shared__ __align__(128) uint8_t smem[];
const uint32_t* lut = msv_lut<FMT, STG>(smem);
__shared__ int range[2];
const uint32_t e = blockIdx.y;
msv_expert_range(inds, inds_shape[0], e, range);
const int begin = range[0], end = range[1];
const uint8_t* wb = reinterpret_cast<const uint8_t*>(w) + ((long)e * N + blockIdx.x * 128) * (K * BITS / 8);
const uint8_t* sb = s + ((long)e * N + blockIdx.x * 128) * (K / GROUP);
for (int r0 = begin + (int)blockIdx.z * 64; r0 < end; r0 += (int)gridDim.z * 64) {
  const int mv = end - r0 < 64 ? end - r0 : 64;
  float acc[2][4][4];
  msv_expert_tile<FMT, K, BDEP, STG, T>(smem, lut, mv,
      [&](int row) { return x + (long)(r0 + row) * K; },
      [&](int r) { return wb + (long)r * (K * BITS / 8); },
      [&](int r) { return sb + (long)r * (K / GROUP); }, acc);
  msv_tile_store(y, acc, r0, mv, N, blockIdx.x * 128);
}
