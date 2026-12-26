// One simdgroup owns four weight rows (a quarter of 16x16 tiles); its lanes take the tiles of a 512-column group.
constexpr int WORDS = 2 * F + KS / 2;
constexpr int TILES = K / 16;
constexpr float CENTER = float(CENTER256) / 256.0f;
const int lane = thread_position_in_grid.x;
const int quarter = thread_position_in_grid.y;
const uint pair = thread_position_in_grid.z;
const int g = quarter & 3;
const uint matrix = EXPAND ? pair : uint(experts[pair]);
const device uint* band = words + (size_t(matrix) * (N / 16) + quarter / 4) * (TILES * 4 * WORDS);
const device float* scale = rscale + size_t(matrix) * N + 4 * quarter;
const device float* xrow = x + size_t(pair / TOP) * K;
float4 acc = 0;
for (int first = 0; first < TILES; first += 32) {
  const int stride = min(32, TILES - first);
  if (lane >= stride) break;
  const device uint* tile = band + first * 4 * WORDS + lane * 4;
  uint fine[2 * F + 1];
  for (int i = 0; i < 2 * F; ++i) fine[i] = oqh_word(tile, stride, WORDS, g, i);
  // The ring's coarse bits before the quarter's own are the previous quarter's last word.
  uint coarse[KS / 2 + 2];
  coarse[0] = oqh_word(tile, stride, WORDS, (g + 3) & 3, WORDS - 1);
  for (int i = 0; i < KS / 2; ++i) coarse[i + 1] = oqh_word(tile, stride, WORDS, g, 2 * F + i);
  coarse[KS / 2 + 1] = 0;
  const int col = 16 * (first + lane);
  for (int c = 0; c < 4; ++c) {
    const float4 xv = EXPAND ? float4(0) : float4(*(const device packed_float4*)(xrow + col + 4 * c));
    for (int r = 0; r < 4; ++r) {
      const int t = 4 * r + c;
      const int end = KS * (t + 1);
      const int bit = end & 31;
      uint window = coarse[end >> 5];
      if (bit) window = (window << bit) | (coarse[(end >> 5) + 1] >> (32 - bit));
      if (F == 2 && MULS == 2) window &= 0xFFFFFFu;
      const float4 w = float4(as_type<uchar4>(oqh_values<F, MULS, SCALE, DELTA>(window, t, fine))) - CENTER;
      if (EXPAND) {
        device T* to = y + (size_t(pair) * N + 4 * quarter + r) * K + col + 4 * c;
        for (int v = 0; v < 4; ++v) to[v] = T(w[v] / 256.0f);
      } else {
        acc[r] += dot(w, xv);
      }
    }
  }
}
if (!EXPAND) {
  acc = simd_sum(acc);
  if (lane == 0) for (int r = 0; r < 4; ++r) y[size_t(pair) * N + 4 * quarter + r] = T(acc[r] * scale[r]);
}
