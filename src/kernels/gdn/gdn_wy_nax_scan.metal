// Chunked WY-form Gated DeltaNet scan (C = 64, D = 128, BV = 32, NSG = 8, NAX):
// holds each value-column slice's FP32 recurrent state in cooperative-tensor registers
// across all chunks and computes D = M@(beta*(V - exp(G)*K@S^T)), Y = exp(G)*Q@S^T + P@D,
// and S = exp(G_last)*S + (exp(G_last-G)*D)^T @ K on NAX tensor units.
constexpr int C = 64;
constexpr int D = 128;
constexpr int BV = 32;
constexpr int NSG = 8;
constexpr int NT = NSG * 32;

const int tid = (int)thread_position_in_threadgroup.x;
const int sp  = (int)threadgroup_position_in_grid.x;
const int hv  = (int)threadgroup_position_in_grid.y;
const int b   = (int)threadgroup_position_in_grid.z;
const int hk  = hv / (Hv / Hk);
const int dv0 = sp * BV;
const int T   = T_arr[0];
const int NC  = (T + C - 1) / C;

threadgroup bfloat S_bf[BV * D];
threadgroup float  Tmp_f[C * BV];
threadgroup bfloat D_bf[C * BV];
threadgroup float  eG_s[C];
threadgroup float  ed_s[C];
threadgroup float  beta_s[C];

constexpr auto desc_ks = mpp::tensor_ops::matmul2d_descriptor(
    C, BV, D, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_ks, metal::execution_simdgroups<NSG>> op_ks;
constexpr auto desc_md = mpp::tensor_ops::matmul2d_descriptor(
    C, BV, C, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
mpp::tensor_ops::matmul2d<desc_md, metal::execution_simdgroups<NSG>> op_md;
constexpr auto desc_pd = mpp::tensor_ops::matmul2d_descriptor(
    C, BV, C, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_pd, metal::execution_simdgroups<NSG>> op_pd;
constexpr auto desc_su = mpp::tensor_ops::matmul2d_descriptor(
    BV, D, C, true, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc_su, metal::execution_simdgroups<NSG>> op_su;

auto tSbf = metal::tensor(S_bf, metal::dextents<int, 2>(D, BV));
auto tDbf = metal::tensor(D_bf, metal::dextents<int, 2>(BV, C));
auto tTmp = metal::tensor(Tmp_f, metal::dextents<int, 2>(BV, C));
const size_t st_off = (((size_t)b * Hv + hv) * D + dv0) * D;
auto tSin = metal::tensor((device float*)state_in + st_off, metal::dextents<int, 2>(D, BV));
auto ct_S    = op_su.template get_destination_cooperative_tensor<decltype(tDbf), decltype(tSbf), float>();
auto ct_S_bf = op_su.template get_destination_cooperative_tensor<decltype(tDbf), decltype(tSbf), bfloat>();
ct_S.load(tSin);

auto tKall = metal::tensor((device bfloat*)k + ((size_t)b * T * Hk) * D, metal::dextents<int, 2>(Hk * D, T));
auto tQall = metal::tensor((device bfloat*)q + ((size_t)b * T * Hk) * D, metal::dextents<int, 2>(Hk * D, T));
auto tKdum = tKall.template slice<D, C>(0, 0);
const size_t vstride = (size_t)Hv * D;
const device bfloat* v_base = (const device bfloat*)v + ((size_t)b * T * Hv + hv) * D + dv0;
device bfloat* y_base       = (device bfloat*)y       + ((size_t)b * T * Hv + hv) * D + dv0;
const size_t head_ch0 = ((size_t)b * Hv + hv) * NC;

for (int c = 0; c < NC; ++c) {
  const size_t ch = head_ch0 + c;
  const int t0 = c * C;
  const int tt = min(C, T - t0);
  const bool full_c = (t0 + C <= T);
  const float g_last = G_in[ch * C + tt - 1];
  if (tid < C) {
    const float gv = G_in[ch * C + tid];
    eG_s[tid] = (tid < tt) ? metal::exp(gv) : 0.0f;
    ed_s[tid] = (tid < tt) ? metal::exp(g_last - gv) : 0.0f;
    beta_s[tid] = (tid < tt) ? (float)beta[((size_t)b * T + t0 + tid) * Hv + hv] : 0.0f;
  }
  #pragma unroll
  for (ushort e = 0; e < ct_S.get_capacity(); ++e) ct_S_bf[e] = (bfloat)ct_S[e];
  ct_S_bf.store(tSbf);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto ct_ks = op_ks.template get_destination_cooperative_tensor<decltype(tKdum), decltype(tSbf), float>();
  if (full_c) {
    auto sK = tKall.template slice<D, C>(hk * D, t0);
    op_ks.run(sK, tSbf, ct_ks);
  } else {
    auto sK = tKall.slice(hk * D, t0);
    op_ks.run(sK, tSbf, ct_ks);
  }
  ct_ks.store(tTmp);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int p = tid; p < C * BV; p += NT) {
    const int r = p >> 5;
    const int col = p & 31;
    const float vv = (r < tt) ? (float)v_base[(size_t)(t0 + r) * vstride + col] : 0.0f;
    D_bf[p] = (bfloat)(beta_s[r] * (vv - eG_s[r] * Tmp_f[p]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto tM = metal::tensor((device bfloat*)M + ch * (C * C), metal::dextents<int, 2>(C, C));
  auto ct_d   = op_md.template get_destination_cooperative_tensor<decltype(tM), decltype(tDbf), float>();
  auto ct_dbf = op_md.template get_destination_cooperative_tensor<decltype(tM), decltype(tDbf), bfloat>();
  op_md.run(tM, tDbf, ct_d);
  #pragma unroll
  for (ushort e = 0; e < ct_d.get_capacity(); ++e) ct_dbf[e] = (bfloat)ct_d[e];

  auto ct_y = op_ks.template get_destination_cooperative_tensor<decltype(tKdum), decltype(tSbf), float>();
  if (full_c) {
    auto sQ = tQall.template slice<D, C>(hk * D, t0);
    op_ks.run(sQ, tSbf, ct_y);
  } else {
    auto sQ = tQall.slice(hk * D, t0);
    op_ks.run(sQ, tSbf, ct_y);
  }
  ct_y.store(tTmp);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  ct_dbf.store(tDbf);
  for (int p = tid; p < C * BV; p += NT) Tmp_f[p] *= eG_s[p >> 5];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto tP = metal::tensor((device bfloat*)P + ch * (C * C), metal::dextents<int, 2>(C, C));
  auto ct_y2 = op_pd.template get_destination_cooperative_tensor<decltype(tP), decltype(tDbf), float>();
  ct_y2.load(tTmp);
  op_pd.run(tP, tDbf, ct_y2);
  ct_y2.store(tTmp);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int p = tid; p < tt * (BV / 4); p += NT) {
    const int r = p >> 3;
    const int c4 = p & 7;
    const float4 yv = *(threadgroup float4*)(Tmp_f + r * BV + c4 * 4);
    *(device vec<bfloat, 4>*)(y_base + (size_t)(t0 + r) * vstride + c4 * 4) = vec<bfloat, 4>(yv);
  }
  for (int p = tid; p < C * BV; p += NT) D_bf[p] = (bfloat)((float)D_bf[p] * ed_s[p >> 5]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float gl = metal::exp(g_last);
  #pragma unroll
  for (ushort e = 0; e < ct_S.get_capacity(); ++e) ct_S[e] *= gl;
  if (full_c) {
    auto sK = tKall.template slice<D, C>(hk * D, t0);
    op_su.run(tDbf, sK, ct_S);
  } else {
    auto sK = tKall.slice(hk * D, t0);
    op_su.run(tDbf, sK, ct_S);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

auto tSout = metal::tensor((device float*)state_out + st_off, metal::dextents<int, 2>(D, BV));
ct_S.store(tSout);
