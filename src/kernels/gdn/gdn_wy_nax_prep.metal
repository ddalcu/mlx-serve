// Chunked WY-form Gated DeltaNet prep (C = 64, D = 128, VPH = Hv/Hk = 2, NAX):
// computes Q@K^T and K@K^T once per key head, emits intra-chunk P and unit lower-triangular
// M = (I + A)^{-1} via parallel 4-simdgroup 32x32 inversion plus NAX off-diagonal blocks.
constexpr int C = 64;
constexpr int H = 32;
constexpr int D = 128;
constexpr int NSG = 4;
static_assert(Hv == Hk * 2);

const int tid  = (int)thread_position_in_threadgroup.x;
const int lane = (int)thread_index_in_simdgroup;
const int sg   = (int)simdgroup_index_in_threadgroup;
const int c    = (int)threadgroup_position_in_grid.x;
const int hk   = (int)threadgroup_position_in_grid.y;
const int b    = (int)threadgroup_position_in_grid.z;
const int T    = T_arr[0];
const int NC   = (T + C - 1) / C;
const int t0   = c * C;
const int tt   = min(C, T - t0);
const bool full_c = (t0 + C <= T);

threadgroup float  G_s[2][C];
threadgroup float  beta_s[2][C];
threadgroup float  A_s[C * C];
threadgroup bfloat M_s[C * C];

{
  const int v = sg >> 1;
  const int hf = sg & 1;
  const int hv = hk * 2 + v;
  const int row = hf * H + lane;
  float lv = 0.0f;
  float bv = 0.0f;
  if (row < tt) {
    const size_t idx = ((size_t)b * T + t0 + row) * Hv + hv;
    const float gv = (float)g[idx];
    // Preserve NaN rather than letting metal::max swallow it.
    lv = metal::isnan(gv) ? gv : metal::log(metal::max(gv, 1e-30f));
    bv = (float)beta[idx];
  }
  const float psum = simd_prefix_inclusive_sum(lv);
  G_s[v][row] = psum;
  beta_s[v][row] = bv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hf == 1) G_s[v][row] = psum + G_s[v][H - 1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  G_out[(((size_t)b * Hv + hv) * NC + c) * C + row] = G_s[v][row];
}

auto tKall = metal::tensor((device bfloat*)k + ((size_t)b * T * Hk) * D, metal::dextents<int, 2>(Hk * D, T));
auto tQall = metal::tensor((device bfloat*)q + ((size_t)b * T * Hk) * D, metal::dextents<int, 2>(Hk * D, T));
constexpr auto desc_cc = mpp::tensor_ops::matmul2d_descriptor(
    C, C, D, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_cc, metal::execution_simdgroups<NSG>> op_cc;
auto tA = metal::tensor(A_s, metal::dextents<int, 2>(C, C));
auto tDummy = tKall.template slice<D, C>(0, 0);
auto ct_cc = op_cc.template get_destination_cooperative_tensor<decltype(tDummy), decltype(tDummy), float>();

if (full_c) {
  auto sQ = tQall.template slice<D, C>(hk * D, t0);
  auto sK = tKall.template slice<D, C>(hk * D, t0);
  op_cc.run(sQ, sK, ct_cc);
} else {
  auto sQ = tQall.slice(hk * D, t0);
  auto sK = tKall.slice(hk * D, t0);
  op_cc.run(sQ, sK, ct_cc);
}
ct_cc.store(tA);
threadgroup_barrier(mem_flags::mem_threadgroup);

for (int v = 0; v < 2; ++v) {
  const int hv = hk * 2 + v;
  device bfloat* p_out = (device bfloat*)P + (((size_t)b * Hv + hv) * NC + c) * (C * C);
  for (int p = tid; p < C * C; p += 128) {
    const int i = p >> 6;
    const int j = p & 63;
    p_out[p] = (bfloat)((i >= j && i < tt) ? (metal::exp(G_s[v][i] - G_s[v][j]) * A_s[p]) : 0.0f);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (full_c) {
  auto sK = tKall.template slice<D, C>(hk * D, t0);
  op_cc.run(sK, sK, ct_cc);
} else {
  auto sK = tKall.slice(hk * D, t0);
  op_cc.run(sK, sK, ct_cc);
}
ct_cc.store(tA);
threadgroup_barrier(mem_flags::mem_threadgroup);

// Stage all four diagonal 32x32 weighted A blocks into the four quadrants of M_s so all
// four simdgroups run forward substitution in parallel with zero exp() in the inner loop.
for (int p = tid; p < H * H; p += 128) {
  const int i = p >> 5;
  const int j = p & 31;
  const float kk0 = A_s[i * C + j];
  const float kk1 = A_s[(H + i) * C + (H + j)];
  const bool lo0 = (i > j) && (i < tt);
  const bool lo1 = (i > j) && (H + i < tt);
  M_s[i * C + j]             = (bfloat)(lo0 ? (beta_s[0][i]     * metal::exp(G_s[0][i]     - G_s[0][j])     * kk0) : 0.0f);
  M_s[(H + i) * C + (H + j)] = (bfloat)(lo1 ? (beta_s[0][H + i] * metal::exp(G_s[0][H + i] - G_s[0][H + j]) * kk1) : 0.0f);
  M_s[i * C + (H + j)]       = (bfloat)(lo0 ? (beta_s[1][i]     * metal::exp(G_s[1][i]     - G_s[1][j])     * kk0) : 0.0f);
  M_s[(H + i) * C + j]       = (bfloat)(lo1 ? (beta_s[1][H + i] * metal::exp(G_s[1][H + i] - G_s[1][H + j]) * kk1) : 0.0f);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

{
  const int v = sg >> 1;
  const int hf = sg & 1;
  const int hv = hk * 2 + v;
  const int base = hf * H;
  const int qr = hf * H;
  const int qc = (v == 0) ? (hf * H) : ((1 - hf) * H);
  device bfloat* m_out = (device bfloat*)M + (((size_t)b * Hv + hv) * NC + c) * (C * C);
  float mcol[H];
  const int j = lane;
  for (int i = 0; i < H; ++i) {
    if (i < j) {
      mcol[i] = 0.0f;
    } else if (i == j) {
      mcol[i] = 1.0f;
    } else {
      float acc = 0.0f;
      for (int r = j; r < i; ++r) acc += (float)M_s[(qr + i) * C + (qc + r)] * mcol[r];
      mcol[i] = -acc;
    }
    m_out[(base + i) * C + (base + j)] = (bfloat)mcol[i];
    if (hf == 0) m_out[i * C + (H + j)] = (bfloat)0.0f;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

constexpr auto desc_hh = mpp::tensor_ops::matmul2d_descriptor(
    H, H, H, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_hh, metal::execution_simdgroups<NSG>> op_hh;

for (int v = 0; v < 2; ++v) {
  const int hv = hk * 2 + v;
  device bfloat* m_out = (device bfloat*)M + (((size_t)b * Hv + hv) * NC + c) * (C * C);
  for (int p = tid; p < H * H; p += 128) {
    const int i = H + (p >> 5);
    const int j = p & 31;
    M_s[i * C + j] = (bfloat)((i < tt) ? (beta_s[v][i] * metal::exp(G_s[v][i] - G_s[v][j]) * A_s[i * C + j]) : 0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto tMout = metal::tensor(m_out, metal::dextents<int, 2>(C, C));
  auto tMs   = metal::tensor(M_s,   metal::dextents<int, 2>(C, C));
  auto tM11  = tMout.template slice<H, H>(H, H);
  auto tM00  = tMout.template slice<H, H>(0, 0);
  auto tA10  = tMs.template slice<H, H>(0, H);
  auto tTmp  = tMs.template slice<H, H>(H, 0);
  auto tM10  = tMout.template slice<H, H>(0, H);
  auto ct_h   = op_hh.template get_destination_cooperative_tensor<decltype(tM11), decltype(tA10), float>();
  auto ct_hbf = op_hh.template get_destination_cooperative_tensor<decltype(tM11), decltype(tA10), bfloat>();
  op_hh.run(tM11, tA10, ct_h);
  #pragma unroll
  for (ushort e = 0; e < ct_h.get_capacity(); ++e) ct_hbf[e] = (bfloat)(-ct_h[e]);
  ct_hbf.store(tTmp);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  op_hh.run(tTmp, tM00, ct_h);
  #pragma unroll
  for (ushort e = 0; e < ct_h.get_capacity(); ++e) ct_hbf[e] = (bfloat)ct_h[e];
  ct_hbf.store(tM10);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
