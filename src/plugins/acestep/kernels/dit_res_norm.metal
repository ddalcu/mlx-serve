const int D = x_shape[2];
const int row = int(threadgroup_position_in_grid.y);
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const size_t row_off = (size_t)row * (size_t)D;

const size_t gt_off = (size_t)GATE_SLOT * (size_t)D;
float4 vals[MAX_IT];
float ss = 0.0f;
for (int it = 0; it < MAX_IT; ++it) {
  const int c = (int(tid) + it * TG) * 4;
  if (c < D) {
    const size_t o = row_off + (size_t)c;
    const float4 hv = float4(float(h[o]), float(h[o + 1]), float(h[o + 2]), float(h[o + 3]));
    float4 xv = float4(float(x[o]), float(x[o + 1]), float(x[o + 2]), float(x[o + 3]));
    if (HAS_GATE) {
      const size_t go = gt_off + (size_t)c;
      const float4 gate = float4(vec<T, 4>(
          float4(float(gate_tbl[go]), float(gate_tbl[go + 1]), float(gate_tbl[go + 2]), float(gate_tbl[go + 3])) +
          float4(float(proj[go]), float(proj[go + 1]), float(proj[go + 2]), float(proj[go + 3]))));
      xv = float4(vec<T, 4>(xv * gate));
    }
    const vec<T, 4> sv = vec<T, 4>(hv + xv);
    *(device vec<T, 4>*)(h_out + o) = sv;
    const float4 vf = float4(sv);
    vals[it] = vf;
    ss += dot(vf, vf);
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
          float4(float(mod_tbl[sho]), float(mod_tbl[sho + 1]), float(mod_tbl[sho + 2]), float(mod_tbl[sho + 3])) +
          float4(float(proj[sho]), float(proj[sho + 1]), float(proj[sho + 2]), float(proj[sho + 3]))));
      const float4 scale = float4(vec<T, 4>(
          float4(float(mod_tbl[sco]), float(mod_tbl[sco + 1]), float(mod_tbl[sco + 2]), float(mod_tbl[sco + 3])) +
          float4(float(proj[sco]), float(proj[sco + 1]), float(proj[sco + 2]), float(proj[sco + 3]))));
      n = n * (1.0f + scale) + shift;
    }
    *(device vec<T, 4>*)(y + row_off + c) = vec<T, 4>(n);
  }
}
