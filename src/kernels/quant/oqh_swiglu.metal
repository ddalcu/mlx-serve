// Gate and up products [pairs, 2 N] to the down projection's rotated input [pairs, N], BLOCK / 128 simdgroups a block.
const uint lane = thread_position_in_grid.x;
const uint col = 128 * thread_position_in_grid.y + lane;
const size_t pair = thread_position_in_grid.z;
const size_t matrix = size_t(experts[pair]) * N;
const device T* gate = y + 2 * pair * N + col;
const size_t from = 2 * matrix + col;
const float4 g = oqh_out(gate, rscale + from, osign + from, lane);
const float4 u = oqh_out(gate + N, rscale + from + N, osign + from + N, lane);
const float4 e = 1 / (1 + precise::exp(abs(g)));
float4 v = oqh_h128(g * select(1 - e, e, g < 0) * u * oqh_load(isign + matrix + col), lane);
threadgroup float4 swap[BLOCK / 4];
const uint sg = thread_position_in_threadgroup.y;
for (uint m = 1; m < BLOCK / 128; m <<= 1) {
  swap[32 * sg + lane] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v = fma(sg & m ? -1.0f : 1.0f, v, swap[32 * (sg ^ m) + lane]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
v *= oqh_norm(BLOCK);
device T* to = out + pair * N + col;
for (int p = 0; p < 4; ++p) to[32 * p] = T(v[p]);
