// A warp shares each unpacked weight across several rows. Match MLX's lane
// accumulators before the warp reduction, including BF16 rounding on every FMA.
using Pair = __nv_bfloat162;
constexpr int columns = BITS == 4 ? 2 : 1;
constexpr int pack = BITS == 4 ? 16 : 8;
const int lane = threadIdx.x & 31;
const int base = (4 * blockIdx.x + threadIdx.x / 32) * columns;
const int count = BITS == 4 ? ids_shape[0] : x_shape[0] * x_shape[1];
const int n = BITS == 4 ? EXPERT_WIDTH : w_shape[w_ndim - 2];
__shared__ int bounds[2];
if constexpr (BY_EXPERT) msv_expert_range(ids, count, blockIdx.y, bounds);
int row = BY_EXPERT ? bounds[0] : blockIdx.y * TILE;
const int limit = BY_EXPERT ? bounds[1] : min(count, row + TILE);
while (row < limit) {
  const int expert = BY_EXPERT ? blockIdx.y : (BITS == 4 ? ids[row] : 0);
  int active = min(TILE, limit - row);
  if constexpr (BITS == 4 && !BY_EXPERT) {
    while (ids[row + active - 1] != expert) --active;
  }
  Pair partial[columns][TILE][pack / 2] = {};
  float2 fp[TILE][4] = {};
  float sums[TILE] = {};
  #pragma unroll 1
  for (int offset = lane * pack; offset < K; offset += pack * 32) {
    uint4 tile[TILE][pack / 8];
    #pragma unroll
    for (int r = 0; r < TILE; r++) {
      const auto* src = x + (row + min(r, active - 1)) * K + offset;
      #pragma unroll
      for (int v = 0; v < pack / 8; v++) tile[r][v] = reinterpret_cast<const uint4*>(src)[v];
    }
    #pragma unroll
    for (int c = 0; c < columns; c++) {
      const auto i = (static_cast<unsigned long long>(expert) * n + base + c) * K + offset;
      const Pair scale = __bfloat162bfloat162(s[i / GS]), bias = __bfloat162bfloat162(z[i / GS]);
      unsigned long long codes;
      if constexpr (BITS == 6) {
        const auto* u = reinterpret_cast<const unsigned short*>(w) + 3 * (i / 8);
        codes = u[0] + (u[1] * 65536ull) + (u[2] * 4294967296ull);
      } else {
        codes = reinterpret_cast<const unsigned long long*>(w)[i / pack];
      }
      float dot[TILE] = {};
      #pragma unroll
      for (int j = 0; j < pack / 2; j++) {
        const unsigned int pair = codes >> (2 * BITS * j);
        Pair q;
        if constexpr (BITS == 4) {
          const unsigned int digits = 0x43004300u + (pair & 15) + ((pair & 240) << 12);
          q = __hsub2(*reinterpret_cast<const Pair*>(&digits), __float2bfloat162_rn(128.f));
        } else {
          constexpr int mask = (1 << BITS) - 1;
          q = __floats2bfloat162_rn(pair & mask, (pair >> BITS) & mask);
        }
        const Pair weight = __hfma2(q, scale, bias);
        #pragma unroll
        for (int r = 0; r < TILE; r++) {
          const Pair a = reinterpret_cast<const Pair*>(tile[r])[j];
          if constexpr (CHUNK || BITS == 8) {
            const float2 v = __bfloat1622float2(a), b = __bfloat1622float2(weight);
            if constexpr (CHUNK) dot[r] = fmaf(v.y, b.y, fmaf(v.x, b.x, dot[r]));
            else {
              fp[r][j].x = fmaf(v.x, b.x, fp[r][j].x);
              fp[r][j].y = fmaf(v.y, b.y, fp[r][j].y);
            }
          } else partial[c][r][j] = __hfma2(a, weight, partial[c][r][j]);
        }
      }
      #pragma unroll
      for (int r = 0; r < TILE; r++) sums[r] += dot[r];
    }
  }
  #pragma unroll
  for (int c = 0; c < columns; c++) {
    #pragma unroll
    for (int r = 0; r < TILE; r++) {
      float val = sums[r];
      #pragma unroll
      for (int j = 0; j < (CHUNK ? 0 : pack / 2); j++) {
        const float2 f = BITS == 8 ? fp[r][j] : __bfloat1622float2(partial[c][r][j]);
        val = (val + f.x) + f.y;
      }
      #pragma unroll
      for (int step = 16; step > 0; step /= 2) val += __shfl_xor_sync(0xffffffff, val, step);
      if (lane == 0 && r < active) y[(row + r) * n + base + c] = __float2bfloat16_rn(val);
    }
  }
  row += active;
}
