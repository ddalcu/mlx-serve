// attn_qk.metal with the query heads read in two parts: `q` [L, H, D] unroped
// (wq_b's output as it is) for every 64-deep step but the last, and `qt` [L, H, 64] (the roped last 64 channels,
// rope_tail_only.metal) for the last: the same bf16 operands in the same steps on the same tensor op, so the same scores.
// One threadgroup: query row l against 64 of its keys (tile x): the window's (key c < W is keys_w row wp + l - W + 1 + c,
// absent below 0) or the selected compressed rows (`picks`, absent below 0), all H = 4 HS / NP heads. Four simdgroups,
// each HS heads against KT / NP of the tile's keys, contract D in 64-deep steps on the tensor units, the keys staged in
// threadgroup memory a step ahead. Scores [L, H, NK] leave in f32, unscaled; absent keys score 0 here and are masked by
// the softmax.
constexpr int KT = 64;
constexpr int DK = 64;
constexpr int KN = KT / NP;
threadgroup T Ks[2][KT * DK];
const int l = int(threadgroup_position_in_grid.y);
const int kt = int(threadgroup_position_in_grid.x);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
constexpr int H = 4 * HS / NP;
const int D = q_shape[2];
const int NK = W + K;
const uint lid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
// The simdgroup's first head and first key of the tile: NP simdgroups share a head group.
const int h0 = (NP > 1 ? int(sg) % (4 / NP) : int(sg)) * HS;
const int n0 = NP > 1 ? int(sg) / (4 / NP) * KN : 0;
const int kk = int(lid >> 1);
const int part = int(lid & 1);
const int c = kt * KT + kk;
const device T* krow;
bool live;
if (c < W) {
  const int r = wp + l - (W - 1) + c;
  live = r >= 0 && r < Wk;
  krow = kw + size_t(max(r, 0)) * D;
} else {
  const int r = picks[size_t(l) * K + (c - W)];
  live = r >= 0;
  krow = comp + size_t(max(r, 0)) * D;
}
uint4 reg[4];
auto fetch = [&](int ds) {
  const device uint4* src = (const device uint4*)(krow + ds * DK + part * 32);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) reg[i] = live ? src[i] : uint4(0);
};
auto store = [&](int buf) {
  threadgroup uint4* dst = (threadgroup uint4*)(Ks[buf] + kk * DK + part * 32);
#pragma clang loop unroll(full)
  for (int i = 0; i < 4; i++) dst[i] = reg[i];
};
constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
    HS, KN, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
tensor<device T, dextents<int, 2>, tensor_inline> Q((device T*)(q + size_t(l) * H * D), dextents<int, 2>(D, H));
tensor<device T, dextents<int, 2>, tensor_inline> Qt((device T*)(qt + size_t(l) * H * DK), dextents<int, 2>(DK, H));
auto q0 = Q.template slice<DK, HS>(0, h0);
tensor<threadgroup T, dextents<int, 2>, tensor_inline> B0(Ks[0] + n0 * DK, dextents<int, 2>(DK, KN));
auto cT = op.template get_destination_cooperative_tensor<decltype(q0), decltype(B0), float>();
#pragma clang loop unroll(full)
for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;
const int steps = D / DK;
fetch(0);
store(0);
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int ds = 0; ds + 1 < steps; ds++) {
  const int buf = ds & 1;
  fetch(ds + 1);
  tensor<threadgroup T, dextents<int, 2>, tensor_inline> Bt(Ks[buf] + n0 * DK, dextents<int, 2>(DK, KN));
  auto qa = Q.template slice<DK, HS>(ds * DK, h0);
  op.run(qa, Bt, cT);
  store(buf ^ 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
tensor<threadgroup T, dextents<int, 2>, tensor_inline> last(Ks[(steps - 1) & 1] + n0 * DK, dextents<int, 2>(DK, KN));
auto tail = Qt.template slice<DK, HS>(0, h0);
op.run(tail, last, cT);
tensor<device float, dextents<int, 2>, tensor_inline> S((device float*)(s + size_t(l) * H * NK), dextents<int, 2>(NK, H));
auto so = S.template slice<KN, HS>(kt * KT + n0, h0);
cT.store(so);
