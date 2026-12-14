const uint lane = thread_index_in_simdgroup;
const uint g = simdgroup_index_in_threadgroup;
const int e = int(threadgroup_position_in_grid.y);
const int R = rows;
// Single-token reduction order of the native 32-lane GEMV.
if constexpr (SG == 1) {
  const device bfloat4* ww = (const device bfloat4*)(w + e * D);
  const device bfloat4* xx = (const device bfloat4*)(x + threadgroup_position_in_grid.z * D);
  float sum = 0.0f;
  for (int j = lane; j < D / 4; j += 32) {
    float4 wv = float4(ww[j]), xv = float4(xx[j]);
    for (int i = 0; i < 4; ++i) sum += wv[i] * xv[i];
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += simd_shuffle_down(sum, off);
  if (lane == 0) y[e + threadgroup_position_in_grid.z * E] = bfloat(sum);
  return;
}
constexpr int PART = D / SG;
threadgroup float part[MAX_ROWS][SG];
float acc[MAX_ROWS];
for (int r = 0; r < MAX_ROWS; r++) acc[r] = 0.0f;
const int begin = int(g) * PART;
for (int c = begin + 4 * int(lane); c < begin + PART; c += 128) {
  const float w0 = float(w[size_t(e) * D + c]), w1 = float(w[size_t(e) * D + c + 1]);
  const float w2 = float(w[size_t(e) * D + c + 2]), w3 = float(w[size_t(e) * D + c + 3]);
  for (int r = 0; r < MAX_ROWS; r++) {
    if (r >= R) break;
    const device bfloat* xr = x + r * D + c;
    acc[r] = fma(float(xr[3]), w3, fma(float(xr[2]), w2, fma(float(xr[1]), w1, fma(float(xr[0]), w0, acc[r]))));
  }
}
for (int r = 0; r < MAX_ROWS; r++) {
  if (r >= R) break;
  const float total = simd_sum(acc[r]);
  if (lane == 0) part[r][g] = total;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (g == 0 && int(lane) < R) {
  float total = 0.0f;
  for (int k = 0; k < SG; k++) total += part[lane][k];
  y[int(lane) * E + e] = bfloat(total);
}
