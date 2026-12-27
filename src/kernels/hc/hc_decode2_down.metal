// One SIMD group owns a stream's slice of a down row. Reuse each packed weight across
// four tokens, keeping the 16-value dots and reduction order of hc_decode2_nd.
const uint lane = thread_index_in_simdgroup;
const uint idx = thread_position_in_grid.x / 32;
const uint s = idx % HC;
const uint n = idx / HC;
constexpr int K = H * HC;
constexpr int TILE = 4;
const uint start = threadgroup_position_in_grid.z * TILE;
float acc[TILE] = {};
for (int i = 0; i < H / (16 * 32); ++i) {
  const uint slot = s * (H / 16) + i * 32 + lane;
  const uint group = (n * K + slot * 16) / GS;
  const uint4 w = ((const device packed_uint4*)dw_q)[n * (K / 16) + slot];
  const float scale = float(dw_s[group]);
  const float bias = float(dw_b[group]);
  float dot[TILE] = {}, sum[TILE] = {};
  for (int e = 0; e < 16; ++e) {
    const float f = float((w[e / 4] >> ((e % 4) * 8)) & 255);
    for (int r = 0; r < TILE; ++r) {
      const float x = float(xn[(start + r) * K + slot * 16 + e]);
      sum[r] += x;
      dot[r] += f * x;
    }
  }
  for (int r = 0; r < TILE; ++r) acc[r] += scale * dot[r] + bias * sum[r];
}
for (int r = 0; r < TILE; ++r) {
  const uint stream = (start + r) * HC + s;
  const uint offset = stream * (R + HC);
  const float v = simd_sum(acc[r]);
  if (lane == 0) parts_out[offset + n] = v;
  if (n == 0 && lane < HC) parts_out[offset + R + lane] = inj_in[stream * HC + lane];
}
