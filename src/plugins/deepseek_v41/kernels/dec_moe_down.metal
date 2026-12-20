// Stream adjacent channels of one row at a time. Shorter runs at two rows
// let the next row reuse more of the same experts from cache.
constexpr uint STEP = 32 / NC;
const uint lane = thread_index_in_simdgroup;
const uint slot = simdgroup_index_in_threadgroup;
constexpr uint PASSES = ROWS == 2 ? 4 : 2;
constexpr uint TILE = N % (PASSES * NC) == 0 ? N / (PASSES * NC) : 1;
const uint tg = threadgroup_position_in_grid.x;
const uint r = (tg / TILE) % ROWS;
const uint d0 = (tg / (TILE * ROWS) * TILE + tg % TILE) * NC;
const uint d = d0 + lane % NC;
const device T* a = x + (r * (TOPK + 1) + slot) * K;
threadgroup float sums[NC][TOPK + 1];
float acc = 0.0f;
if (slot == TOPK) {
  if constexpr (SBITS == 0) {
    acc = dec_fp4_down_shared<K, T>(sw, (const device uint8_t*)sscales, d, a, lane / NC, STEP);
  } else {
    acc = dec_down_routed<ROWS, K, SBITS, SGS, T>(sw, (const device T*)sscales, sbiases, d, a, lane / NC, STEP);
  }
} else {
  const size_t row = size_t(inds[r * TOPK + slot]) * N + d;
  acc = dec_down_routed<ROWS, K, BITS, GS, T>(w, scales, biases, row, a, lane / NC, STEP);
}
#pragma unroll
for (uint offset = 16; offset >= NC; offset >>= 1) acc += simd_shuffle_xor(acc, offset);
if (lane < NC) sums[lane][slot] = acc;
threadgroup_barrier(mem_flags::mem_threadgroup);
if (slot == 0 && lane < NC * HC) {
  const uint col = lane / HC, h = lane % HC;
  float sum = 0.0f;
  for (int j = 0; j <= TOPK; ++j) sum += sums[col][j];
  float mix = 0.0f;
  for (int j = 0; j < HC; ++j)
    mix = fma(comb[(r * HC + j) * HC + h], float(res[(r * HC + j) * N + d0 + col]), mix);
  out[(r * HC + h) * N + d0 + col] = T(fma(post[r * HC + h], float(T(sum)), mix));
}
