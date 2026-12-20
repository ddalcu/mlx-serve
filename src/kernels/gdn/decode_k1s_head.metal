constexpr int NSG = NT / 32;
constexpr int RB = DV / SPLIT;
constexpr int R = RB / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x / SPLIT;
uint part = threadgroup_position_in_grid.x % SPLIT;
uint b = threadgroup_position_in_grid.y;
uint B = threadgroups_per_grid.y;
#ifdef MSV_GDN_ROWMAP
uint sr = (uint)row_map[b];
uint SB = (uint)state_in_shape[0];
#else
uint sr = b;
uint SB = B;
#endif
uint hk = hv / GRP;
#ifdef MSV_GDN_JOINED
size_t qkv_b = (size_t)b * TL * QSTRIDE;
constexpr int QSTEP = QSTRIDE;
size_t a_b = (size_t)b * TL * ASTRIDE + AOFF;
constexpr int ASTEP = ASTRIDE;
size_t b_b = (size_t)b * TL * BSTRIDE + BOFF;
constexpr int BSTEP = BSTRIDE;
#else
size_t qkv_b = (size_t)b * TL * C;
constexpr int QSTEP = C;
size_t a_b = (size_t)b * TL * HV;
constexpr int ASTEP = HV;
size_t b_b = (size_t)b * TL * HV;
constexpr int BSTEP = HV;
#endif
size_t cs_b = (size_t)sr * 3 * C;
size_t st_b = (size_t)sr * HV * DV * DK;
threadgroup float qs[TL][DK], ks[TL][DK], vs[TL][DV];
threadgroup float gb[TL][2];
uint row0 = part * RB + sg * R;
float st[R][4];
#ifdef MSV_GDN_ROLLBACK
int ridx = rollback_idx[sr];
const device StT* st_src = ridx >= 0
    ? (prev_state_seq + ((size_t)ridx * SB + sr) * (size_t)(HV * DV * DK))
    : (state_in + st_b);
#else
const device StT* st_src = state_in + st_b;
#endif
for (int j = 0; j < R; ++j) {
  size_t base = ((size_t)hv * DV + row0 + j) * DK + lane * 4;
  vec<StT, 4> sv = *(const device vec<StT, 4>*)(st_src + base);
  for (int i = 0; i < 4; ++i) st[j][i] = float(sv[i]);
}
// one (q | k | v, token) pair per simdgroup at a time: a pair's arithmetic does not depend on which one runs it
for (int pw = int(sg); pw < 3 * TL; pw += NSG) {
  const int comp = pw % 3, t = pw / 3;
  uint cb = comp == 0 ? hk * DK : (comp == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  {
    T act[4];
    float sumsq = 0.0f;
    for (int i = 0; i < 4; ++i) {
      uint ch = cb + lane * 4 + i;
      float acc = 0.0f;
      for (int tap = 0; tap < 4; ++tap) {
        const int w = t + tap;
        const T xv = w < 3 ? conv_state[cs_b + w * C + ch] : qkv[qkv_b + (w - 3) * QSTEP + ch];
        acc += float(xv) * float(conv_w[ch * 4 + tap]);
      }
      const T conv = T(acc);
      T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); T sig = conv < T(0) ? sy : T(1) - sy;
      act[i] = conv * sig;
      float v = float(act[i]);
      sumsq += v * v;
    }
    if (comp < 2) {
      sumsq = simd_sum(sumsq);
      float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
      const T scale = comp == 0 ? q_scale : k_scale;
      threadgroup float* dst = comp == 0 ? qs[t] : ks[t];
      for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(1) * T(float(act[i]) * inv));
    } else {
      for (int i = 0; i < 4; ++i) vs[t][lane * 4 + i] = float(act[i]);
    }
  }
}
// The last four simdgroups can copy the conv window and compute all gates alongside Q/K/V.
if (sg >= NSG - 3) {
  const uint component = NSG - 1 - sg;
  uint cb = component == 0 ? hk * DK : (component == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  if (part == 0 && (component == 2 || hv % GRP == 0)) {
    for (int i = 0; i < 4; ++i) {
      uint ch = cb + lane * 4 + i;
      for (int w = tape ? 0 : TL; w < 3 + TL; ++w) {
        const T x = w < 3 ? conv_state[cs_b + w * C + ch] : qkv[qkv_b + (w - 3) * QSTEP + ch];
        if (tape) tape[(size_t)sr * (3 + TL) * C + w * C + ch] = x;
        if (w >= TL) conv_out[cs_b + (w - TL) * C + ch] = x;
      }
    }
  }
}
if (sg == NSG - 4 && lane < TL) {
  float ea = metal::precise::exp(float(A_log[hv]));
  const int t = lane;
  const T bv = b_in[b_b + t * BSTEP + hv];
  T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); T bsig = bv < T(0) ? by : T(1) - by;
  gb[t][1] = float(bsig);
  const GT apd = GT(float(a_in[a_b + t * ASTEP + hv]) + float(dt_bias[hv]));
  float sp = msv_log1p(metal::precise::exp(float(apd)));
  gb[t][0] = float(GT(metal::precise::exp(-(ea * sp))));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int t = 0; t < TL; ++t) {
  float kk[4], qq[4];
  for (int i = 0; i < 4; ++i) { kk[i] = ks[t][lane * 4 + i]; qq[i] = qs[t][lane * 4 + i]; }
  const float g = gb[t][0], beta = gb[t][1];
  for (int j = 0; j < R; ++j) {
    uint dv = row0 + j;
    float kv_mem = 0.0f;
    for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
    kv_mem = simd_sum(kv_mem);
    float delta = (vs[t][dv] - kv_mem) * beta;
    float out = 0.0f;
    for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
    out = simd_sum(out);
