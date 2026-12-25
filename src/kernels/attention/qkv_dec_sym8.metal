constexpr int NT = 128;
constexpr int G_WORDS = GS / 4;

const uint tid = thread_position_in_threadgroup.x;
const uint hkv = threadgroup_position_in_grid.y;
const uint blk = threadgroup_position_in_grid.z;
const uint nblk = threadgroups_per_grid.z;

const int Tk = tk[0];
const float scale = scl[0];
const int t0 = int(blk) * BLOCK;
const int rows = min(BLOCK, Tk - t0);

threadgroup float q_tg[GQA * DK];
threadgroup float p_tg[GQA * BLOCK];
threadgroup float red[NT];
threadgroup float ml_tg[2 * GQA];

// Stage the GQA query rows for this KV head in f32, scaled once.
for (int i = int(tid); i < GQA * DK; i += NT) {
  const int gi = i / DK;
  const int e = i % DK;
  const size_t hq = (size_t)hkv * (size_t)GQA + (size_t)gi;
  q_tg[i] = float(q[hq * (size_t)q_strides[1] + (size_t)e]) * scale;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const size_t kq_base = (size_t)hkv * (size_t)kq_strides[1];
const size_t ks_base = (size_t)hkv * (size_t)ksc_strides[1];

// Phase A: strided over block keys, dequantize each sym_i8 row once across all GQA heads.
for (int t = int(tid); t < rows; t += NT) {
  const size_t row = kq_base + (size_t)(t0 + t) * (size_t)kq_strides[2];
  const size_t grow = ks_base + (size_t)(t0 + t) * (size_t)ksc_strides[2];
  float sc[GQA];
  for (int gi = 0; gi < GQA; ++gi) sc[gi] = 0.0f;
  for (int g = 0; g < DK / GS; ++g) {
    const float sj_raw = float(ksc[grow + (size_t)g]);
    const float sj = metal::isfinite(sj_raw) ? sj_raw : 0.0f;
    const size_t wbase = row + (size_t)(g * G_WORDS);
    for (int wi = 0; wi < G_WORDS; ++wi) {
      const char4 q4 = as_type<char4>(uint(kq[wbase + (size_t)wi]));
      const int e0 = g * GS + wi * 4;
      const float k0 = float(q4.x) * sj;
      const float k1 = float(q4.y) * sj;
      const float k2 = float(q4.z) * sj;
      const float k3 = float(q4.w) * sj;
      for (int gi = 0; gi < GQA; ++gi) {
        const int qb = gi * DK + e0;
        sc[gi] += q_tg[qb + 0] * k0;
        sc[gi] += q_tg[qb + 1] * k1;
        sc[gi] += q_tg[qb + 2] * k2;
        sc[gi] += q_tg[qb + 3] * k3;
      }
    }
  }
  // HAS_MASK: 1=shared add, 2=per-head add, 3=shared bool, 4=per-head bool.
  for (int gi = 0; gi < GQA; ++gi) {
    float val = sc[gi];
    if constexpr (HAS_MASK == 1) {
      val += float(msk[(size_t)(t0 + t)]);
    } else if constexpr (HAS_MASK == 2) {
      val += float(msk[((size_t)hkv * (size_t)GQA + (size_t)gi) * (size_t)Tk + (size_t)(t0 + t)]);
    } else if constexpr (HAS_MASK == 3) {
      if (!bool(msk[(size_t)(t0 + t)])) val = -INFINITY;
    } else if constexpr (HAS_MASK == 4) {
      if (!bool(msk[((size_t)hkv * (size_t)GQA + (size_t)gi) * (size_t)Tk + (size_t)(t0 + t)])) val = -INFINITY;
    }
    p_tg[gi * BLOCK + t] = val;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Phase M: per sub-head block max, exp, and weight sum.
for (int gi = 0; gi < GQA; ++gi) {
  float pm = -INFINITY;
  for (int t = int(tid); t < rows; t += NT) pm = max(pm, p_tg[gi * BLOCK + t]);
  red[tid] = pm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = NT / 2; off > 0; off >>= 1) {
    if (int(tid) < off) red[tid] = max(red[tid], red[tid + off]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float M = max(red[0], -1e30f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ls = 0.0f;
  for (int t = int(tid); t < rows; t += NT) {
    const float p = metal::exp(p_tg[gi * BLOCK + t] - M);
    p_tg[gi * BLOCK + t] = p;
    ls += p;
  }
  red[tid] = ls;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = NT / 2; off > 0; off >>= 1) {
    if (int(tid) < off) red[tid] += red[tid + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) { ml_tg[gi] = M; ml_tg[GQA + gi] = red[0]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid < uint(GQA)) {
  const size_t hq = (size_t)hkv * (size_t)GQA + (size_t)tid;
  m_out[hq * (size_t)nblk + (size_t)blk] = ml_tg[tid];
  l_out[hq * (size_t)nblk + (size_t)blk] = ml_tg[GQA + tid];
}

const size_t vq_base = (size_t)hkv * (size_t)vq_strides[1];
const size_t vs_base = (size_t)hkv * (size_t)vsc_strides[1];

// Phase B: one thread per output element, dequantizing each V element once across all GQA heads.
for (int e = int(tid); e < DV; e += NT) {
  float accg[GQA];
  for (int gi = 0; gi < GQA; ++gi) accg[gi] = 0.0f;
  const int wi = e >> 2;
  const int bi = e & 3;
  const int g_idx = e / GS;
  for (int t = 0; t < rows; ++t) {
    const size_t row = vq_base + (size_t)(t0 + t) * (size_t)vq_strides[2];
    const char4 v4 = as_type<char4>(uint(vq[row + (size_t)wi]));
    const float sv_raw = float(vsc[vs_base + (size_t)(t0 + t) * (size_t)vsc_strides[2] + (size_t)g_idx]);
    const float sv = metal::isfinite(sv_raw) ? sv_raw : 0.0f;
    const float vv = float(v4[bi]) * sv;
    for (int gi = 0; gi < GQA; ++gi) accg[gi] += p_tg[gi * BLOCK + t] * vv;
  }
  for (int gi = 0; gi < GQA; ++gi) {
    const size_t hq = (size_t)hkv * (size_t)GQA + (size_t)gi;
    o_out[(hq * (size_t)nblk + (size_t)blk) * (size_t)DV + (size_t)e] = accg[gi];
  }
}
