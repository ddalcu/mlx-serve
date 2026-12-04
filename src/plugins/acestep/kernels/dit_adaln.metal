const int D = x_shape[2];
const int row = int(threadgroup_position_in_grid.y);
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const size_t row_off = (size_t)row * (size_t)D;

float4 vals[MAX_IT];
float ss = 0.0f;
for (int it = 0; it < MAX_IT; ++it) {
  const int c = (int(tid) + it * TG) * 4;
  if (c < D) {
    const size_t o = row_off + (size_t)c;
    const float4 v = float4(float(x[o]), float(x[o + 1]), float(x[o + 2]), float(x[o + 3]));
    vals[it] = v;
    ss += dot(v, v);
  }
}

ss = simd_sum(ss);
threadgroup float red[8];
if (lane == 0) red[sg] = ss;
threadgroup_barrier(mem_flags::mem_threadgroup);
float total = 0.0f;
for (int i = 0; i < (TG >> 5); ++i) total += red[i];
const float inv = rsqrt(total / float(D) + eps);

const size_t sh_off = (size_t)SHIFT_SLOT * (size_t)D;
const size_t sc_off = (size_t)SCALE_SLOT * (size_t)D;
for (int it = 0; it < MAX_IT; ++it) {
  const int c = (int(tid) + it * TG) * 4;
  if (c < D) {
    const float4 nw = float4(float(norm_w[c]), float(norm_w[c + 1]), float(norm_w[c + 2]), float(norm_w[c + 3]));
    float4 n = float4(vec<T, 4>(vals[it] * inv * nw));
    if (HAS_MOD) {
      const size_t sho = sh_off + (size_t)c;
      const size_t sco = sc_off + (size_t)c;
      const float4 shift = float4(vec<T, 4>(
          float4(float(tbl[sho]), float(tbl[sho + 1]), float(tbl[sho + 2]), float(tbl[sho + 3])) +
          float4(float(proj[sho]), float(proj[sho + 1]), float(proj[sho + 2]), float(proj[sho + 3]))));
      const float4 scale = float4(vec<T, 4>(
          float4(float(tbl[sco]), float(tbl[sco + 1]), float(tbl[sco + 2]), float(tbl[sco + 3])) +
          float4(float(proj[sco]), float(proj[sco + 1]), float(proj[sco + 2]), float(proj[sco + 3]))));
      n = n * (1.0f + scale) + shift;
    }
    *(device vec<T, 4>*)(y + row_off + c) = vec<T, 4>(n);
  }
}
