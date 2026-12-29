constexpr int NSG = NT / 32;
constexpr int R = DV / NSG;
constexpr int GRP = HV / HK;
uint lane = thread_index_in_simdgroup;
uint sg = simdgroup_index_in_threadgroup;
uint hv = threadgroup_position_in_grid.x;
uint hk = hv / GRP;
uint batch_idx = threadgroup_position_in_grid.y;
#ifdef MSV_GDN_ROWMAP
uint sr = (uint)row_map[batch_idx];
uint SB = (uint)state_in_shape[0];
#else
uint sr = batch_idx;
uint SB = threadgroups_per_grid.y;
#endif
const device T* qkv_b = qkv + (size_t)batch_idx * QSTRIDE;
const device T* z_b = z + (size_t)batch_idx * ZSTRIDE + ZOFF;
const device T* a_b = a_in + (size_t)batch_idx * ASTRIDE + AOFF;
const device T* b_b = b_in + (size_t)batch_idx * BSTRIDE + BOFF;
const device T* cs_b = conv_state + (size_t)sr * 3 * C;
device T* co_b = conv_out + (size_t)sr * 3 * C;
#ifdef MSV_GDN_ROLLBACK
int ridx = rollback_idx[sr];
const device StT* si_b = ridx >= 0
    ? (prev_state_seq + ((size_t)ridx * SB + sr) * (size_t)(HV * DV * DK))
    : (state_in + (size_t)sr * (size_t)(HV * DV * DK));
#else
const device StT* si_b = state_in + (size_t)sr * (size_t)(HV * DV * DK);
#endif
device StT* so_b = state_out + (size_t)sr * HV * DV * DK;
device T* gated_b = gated + (size_t)batch_idx * HV * DV;
threadgroup float qs[DK], ks[DK], vs[DV], ys[DV];
threadgroup float gb[2];
uint row0 = sg * R;
float st[R][4];
for (int j = 0; j < R; ++j) {
  size_t base = ((size_t)hv * DV + row0 + j) * DK + lane * 4;
  vec<StT, 4> sv = *(const device vec<StT, 4>*)(si_b + base);
  for (int i = 0; i < 4; ++i) st[j][i] = float(sv[i]);
}
if (sg < 3) {
  uint cb = sg == 0 ? hk * DK : (sg == 1 ? HK * DK + hk * DK : 2 * HK * DK + hv * DV);
  T act[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) {
    uint ch = cb + lane * 4 + i;
    float acc = 0.0f;
    for (int tap = 0; tap < 3; ++tap) acc += float(cs_b[tap * C + ch]) * float(conv_w[ch * 4 + tap]);
    acc += float(qkv_b[ch]) * float(conv_w[ch * 4 + 3]);
    const T conv = T(acc);
    T sy = T(1) / (T(1) + metal::exp(metal::abs(conv))); T sig = conv < T(0) ? sy : T(1) - sy;
    act[i] = conv * sig;
    float v = float(act[i]);
    sumsq += v * v;
  }
  if (sg < 2) {
    sumsq = simd_sum(sumsq);
    float inv = metal::precise::rsqrt(sumsq / float(DK) + 1e-6f);
    const T scale = sg == 0 ? q_scale : k_scale;
    threadgroup float* dst = sg == 0 ? qs : ks;
    for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = float(scale * T(1) * T(float(act[i]) * inv));
  } else {
    for (int i = 0; i < 4; ++i) vs[lane * 4 + i] = float(act[i]);
  }
  if (sg == 2 || hv % GRP == 0) {
    for (int i = 0; i < 4; ++i) {
      uint ch = cb + lane * 4 + i;
      co_b[ch] = cs_b[C + ch];
      co_b[C + ch] = cs_b[2 * C + ch];
      co_b[2 * C + ch] = qkv_b[ch];
    }
  }
}
if (sg == (NSG > 3 ? 3 : 0) && lane == 31) {
  const T bv = b_b[hv];
  T by = T(1) / (T(1) + metal::exp(metal::abs(bv))); T bsig = bv < T(0) ? by : T(1) - by;
  gb[1] = float(bsig);
  const GT apd = GT(float(a_b[hv]) + float(dt_bias[hv]));
  float sp = msv_log1p(metal::precise::exp(float(apd)));
  float ea = metal::precise::exp(float(A_log[hv]));
  gb[0] = float(GT(metal::precise::exp(-(ea * sp))));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float kk[4], qq[4];
for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; }
const float g = gb[0], beta = gb[1];
for (int j = 0; j < R; ++j) {
  uint dv = row0 + j;
  float kv_mem = 0.0f;
  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] * g; kv_mem += st[j][i] * kk[i]; }
  kv_mem = simd_sum(kv_mem);
  float delta = (vs[dv] - kv_mem) * beta;
  float out = 0.0f;
  for (int i = 0; i < 4; ++i) { st[j][i] = st[j][i] + kk[i] * delta; out += st[j][i] * qq[i]; }
  out = simd_sum(out);
  size_t base = ((size_t)hv * DV + dv) * DK + lane * 4;
  *(device vec<StT, 4>*)(so_b + base) = vec<StT, 4>(static_cast<StT>(st[j][0]), static_cast<StT>(st[j][1]), static_cast<StT>(st[j][2]), static_cast<StT>(st[j][3]));
  if (lane == 0) ys[dv] = float(static_cast<T>(out));
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sg == 0) {
  float xs[4];
  float sumsq = 0.0f;
  for (int i = 0; i < 4; ++i) { xs[i] = ys[lane * 4 + i]; sumsq += xs[i] * xs[i]; }
  sumsq = simd_sum(sumsq);
  float inv = metal::precise::rsqrt(sumsq / float(DV) + eps);
  for (int i = 0; i < 4; ++i) {
    const T normed = norm_w[lane * 4 + i] * T(xs[i] * inv);
    const T zv = z_b[hv * DV + lane * 4 + i];
    T sy = T(1) / (T(1) + metal::exp(metal::abs(zv))); T sig = zv < T(0) ? sy : T(1) - sy;
    gated_b[hv * DV + lane * 4 + i] = SWISH ? (zv * sig) * normed : normed * sig;
  }
}
