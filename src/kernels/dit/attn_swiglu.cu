// One row of a parallel block's output projection: the heads-major attention [1, H, L, 128], merged, beside
// silu(gate) * up of y's columns OFF.. (F gates, then F ups). The sigmoid table keeps the op chain's rounding.
const int L = at_shape[2];
const int l = blockIdx.y;
const int col = (blockIdx.x * 256 + threadIdx.x) * 8;
if (col >= H * 128 + F) return;
auto* dst = o + (size_t)l * (H * 128 + F) + col;
if (col < H * 128) {
  const auto* src = at + ((size_t)(col / 128) * L + l) * 128 + col % 128;
#pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = src[i];
} else {
  const auto* gate = y + (size_t)l * y_shape[1] + OFF + (col - H * 128);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const auto g = gate[i];
    dst[i] = g * sigtab[*reinterpret_cast<const unsigned short*>(&g)];
    dst[i] = dst[i] * gate[F + i];
  }
}
