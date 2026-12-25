constexpr int NT = 128;
constexpr int LQ = GQA * TQ;
constexpr int G_WORDS = GS / 4;

const uint tid = thread_position_in_threadgroup.x;
const uint hkv = threadgroup_position_in_grid.y;
const uint blk = threadgroup_position_in_grid.z;
const uint nblk = threadgroups_per_grid.z;

const int Tk = tk[0];
const float scale = scl[0];
const int t0 = int(blk) * BLOCK;
const int rows = min(BLOCK, Tk - t0);

threadgroup float p_tg[LQ * BLOCK];
threadgroup float red[NT];
threadgroup float ml_tg[2 * LQ];

const size_t kq_base = (size_t)hkv * (size_t)kq_strides[1];
const size_t ks_base = (size_t)hkv * (size_t)ksc_strides[1];

// Phase A: strided over block keys, dequantize each sym_i8 row once across all LQ query rows.
for (int t = int(tid); t < rows; t += NT) {
  const size_t row = kq_base + (size_t)(t0 + t) * (size_t)kq_strides[2];
  const size_t grow = ks_base + (size_t)(t0 + t) * (size_t)ksc_strides[2];
  float sc[LQ];
  for (int r = 0; r < LQ; ++r) sc[r] = 0.0f;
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
        const size_t qh = ((size_t)hkv * (size_t)GQA + (size_t)gi) * (size_t)q_strides[1];
        for (int tq = 0; tq < TQ; ++tq) {
          const size_t qr = qh + (size_t)tq * (size_t)q_strides[2] + (size_t)e0;
          const int r_idx = gi * TQ + tq;
          sc[r_idx] += float(q[qr + 0]) * k0;
          sc[r_idx] += float(q[qr + 1]) * k1;
          sc[r_idx] += float(q[qr + 2]) * k2;
          sc[r_idx] += float(q[qr + 3]) * k3;
        }
      }
    }
  }
  const int gpos = t0 + t;
  for (int gi = 0; gi < GQA; ++gi)
    for (int tq = 0; tq < TQ; ++tq)
      p_tg[(gi * TQ + tq) * BLOCK + t] =
        (gpos < Tk - TQ + 1 + tq) ? sc[gi * TQ + tq] * scale : -INFINITY;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Phase M: per query row block max, exp, and weight sum.
for (int r = 0; r < LQ; ++r) {
  float pm = -INFINITY;
  for (int t = int(tid); t < rows; t += NT) pm = max(pm, p_tg[r * BLOCK + t]);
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
    const float p = metal::exp(p_tg[r * BLOCK + t] - M);
    p_tg[r * BLOCK + t] = p;
    ls += p;
  }
  red[tid] = ls;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int off = NT / 2; off > 0; off >>= 1) {
    if (int(tid) < off) red[tid] += red[tid + off];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) { ml_tg[r] = M; ml_tg[LQ + r] = red[0]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (tid < uint(LQ)) {
  const size_t r = (size_t)hkv * (size_t)LQ + (size_t)tid;
  m_out[r * (size_t)nblk + (size_t)blk] = ml_tg[tid];
  l_out[r * (size_t)nblk + (size_t)blk] = ml_tg[LQ + tid];
}

const size_t vq_base = (size_t)hkv * (size_t)vq_strides[1];
const size_t vs_base = (size_t)hkv * (size_t)vsc_strides[1];

// Phase B: one thread per output element, dequantizing each V element once across all LQ rows.
for (int e = int(tid); e < DV; e += NT) {
  float accg[LQ];
  for (int r = 0; r < LQ; ++r) accg[r] = 0.0f;
  const int wi = e >> 2;
  const int bi = e & 3;
  const int g_idx = e / GS;
  for (int t = 0; t < rows; ++t) {
    const size_t row = vq_base + (size_t)(t0 + t) * (size_t)vq_strides[2];
    const char4 v4 = as_type<char4>(uint(vq[row + (size_t)wi]));
    const float sv_raw = float(vsc[vs_base + (size_t)(t0 + t) * (size_t)vsc_strides[2] + (size_t)g_idx]);
    const float sv = metal::isfinite(sv_raw) ? sv_raw : 0.0f;
    const float vv = float(v4[bi]) * sv;
    for (int r = 0; r < LQ; ++r) accg[r] += p_tg[r * BLOCK + t] * vv;
  }
  for (int r = 0; r < LQ; ++r) {
    const size_t orow = (size_t)hkv * (size_t)LQ + (size_t)r;
    o_out[(orow * (size_t)nblk + (size_t)blk) * (size_t)DV + (size_t)e] = accg[r];
  }
}
