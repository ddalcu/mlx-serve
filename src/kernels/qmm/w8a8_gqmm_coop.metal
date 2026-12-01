// w8a8_gqmm.metal's grouped expert GEMM on one cooperative matrix op a tile (`execution_simdgroups<8>`, 64 rows x 128
// columns), the same sums in the same order:
//   y[r, n] = sum over g of XS[a(r), g] * WS[e, n, g] * sum over k in group g of XQ[a(r), k] * W[e, n, k],
// K / FG groups in order, acc = fma(float(C_g), XS * WS, acc) from 0, C_g the group's exact int32 sum (one run of the
// op in multiply mode over the group's K). The inputs, TILES, MAP and the grid are w8a8_gqmm.metal's.
// The weights are a device tensor (no staging, no barrier a K step). MAP 1 (a gate_up reading the tokens' rows through
// RMAP, FG 128): each thread copies 32 bytes of the tile's 64 gathered rows a group into threadgroup memory,
// double-buffered, the next group's loads in flight over this group's op. MAP 0 (a down reading the sorted rows):
// the rows are a device tensor too. The tile's scales, every group's, are staged once. An epilogue follows
// (`w8a8_gqmm_coop_store.metal`, or a caller's) over each thread's CAPE f32 sums `acc` whose bit of `hm` is set
// (TNX_FOR_HELD_IN_V), element i at row xo[i] / KG and column wo[i] / KG, with `smem` (at least 32 x OTP floats) free.
// The destination's elements are read only through the header's held-element rule (tnx_mpp.metal).
// W8A8_COOP_PLANT (tests only, 0 when served): 1 gives each thread one element past CAP that MPP does not hold, at
// element 0's coordinates with a sum of 1e30, as an unused element's index and value can be; 2 also sets its bit, as a
// reader that checks no element would.
#ifndef W8A8_COOP_PLANT
#define W8A8_COOP_PLANT 0
#endif
using namespace mpp::tensor_ops;
constexpr int BM = 64, BN = 128, KG = K / FG, CAP = BM * BN / 256, OTP = BN + 4;
constexpr int CAPE = CAP + (W8A8_COOP_PLANT ? 1 : 0);
static_assert(K % FG == 0 && FG % 64 == 0 && N % BN == 0, "the bank's shapes");
static_assert(!MAP || FG == 128, "a gathered tile's group is one 32-byte copy a thread");
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32 + lane;
const uint tile = threadgroup_position_in_grid.y;
constexpr int A_BYTES = MAP ? 2 * BM * FG : 0;
constexpr int SC_BYTES = (BM + BN) * KG * 4;
constexpr int OT_BYTES = 32 * OTP * 4;
constexpr int SMEM = A_BYTES + SC_BYTES > OT_BYTES ? A_BYTES + SC_BYTES : OT_BYTES;
threadgroup uchar smem[SMEM] __attribute__((aligned(16)));
if (tile >= TCOUNT[0]) return;
const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int n0 = int(threadgroup_position_in_grid.x) * BN;
threadgroup float* xs_t = (threadgroup float*)(smem + A_BYTES);  // [BM][KG], a row past the tile's reads its last
threadgroup float* ws_t = xs_t + BM * KG;                         // [BN][KG]
for (uint i = tid; i < uint(BM * KG); i += 256) {
  const int r = min(int(i) / KG, tile_rows - 1);
  const uint xr = MAP ? RMAP[row_start + r] : uint(row_start + r);
  xs_t[i] = XS[size_t(xr) * KG + i % KG];
}
for (uint i = tid; i < uint(BN * KG); i += 256) ws_t[i] = WS[(size_t(ex) * N + n0) * KG + i];
tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tW((device int8_t*)W + (size_t(ex) * N + n0) * K, dextents<int32_t, 2>(K, BN), array<int32_t, 2>({1, K}));
constexpr auto desc = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
matmul2d<desc, execution_simdgroups<8>> op;
float acc[CAPE];
#pragma clang loop unroll(full)
for (short i = 0; i < CAPE; i++) acc[i] = 0.0f;
// The element offsets into the staged scales: row x KG, column x KG, set for the held elements only.
ushort xo[CAPE], wo[CAPE];
#pragma clang loop unroll(full)
for (short i = 0; i < CAPE; i++) xo[i] = wo[i] = 0;
// hm: the elements of this thread's destination that are outputs, asked once (tnx_held_mask); hover: a capacity past
// CAP, which poisons the outputs below. Every launched shape holds all CAP elements (hfull): its fold then reads them
// with no per-element test, the same arithmetic.
bool hover = false;
ulong hm = 0;
bool hfull = false;
#define W8A8_COOP_FOLD(i) acc[i] = fma(float(cT[i]), xs_t[xo[i] + g] * ws_t[wo[i] + g], acc[i])
if constexpr (MAP) {
  using a_tensor = tensor<threadgroup int8_t, extents<int, FG, BM>, tensor_inline>;
  threadgroup int8_t* abuf = (threadgroup int8_t*)smem;
  const int ar = min(int(tid) / 4, tile_rows - 1);
  const device uint4* asrc = (const device uint4*)(XQ + size_t(RMAP[row_start + ar]) * K + (tid % 4) * 32);
  threadgroup uint4* adst = (threadgroup uint4*)(abuf + (tid / 4) * FG + (tid % 4) * 32);
  uint4 r0 = asrc[0], r1 = asrc[1];
  adst[0] = r0;
  adst[1] = r1;
  auto cT = op.template get_destination_cooperative_tensor<a_tensor, decltype(tW.template slice<FG, BN>(0, 0)), int>();
  hm = tnx_held_mask<CAP>(cT, hover);
  hfull = hm == (~0ul >> (64 - CAP));
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, i, row, col) {
    xo[i] = ushort(row * KG);
    wo[i] = ushort(col * KG);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int g = 0; g < KG; g++) {
    const bool more = g + 1 < KG;
    if (more) {
      r0 = asrc[((g + 1) * FG) / 16];
      r1 = asrc[((g + 1) * FG) / 16 + 1];
    }
    a_tensor tA(abuf + (g & 1) * (BM * FG), extents<int, FG, BM>(), array<int, 2>({1, FG}));
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op.run(tA, sb, cT);
    if (hfull) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; i++) W8A8_COOP_FOLD(i);
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) W8A8_COOP_FOLD(i);
    }
    if (more) {
      threadgroup uint4* nd = (threadgroup uint4*)((threadgroup int8_t*)adst + ((g + 1) & 1) * (BM * FG));
      nd[0] = r0;
      nd[1] = r1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
} else {
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tX((device int8_t*)XQ + size_t(row_start) * K, dextents<int32_t, 2>(K, tile_rows), array<int32_t, 2>({1, K}));
  auto cT = op.template get_destination_cooperative_tensor<decltype(tX.template slice<FG, BM>(0, 0)), decltype(tW.template slice<FG, BN>(0, 0)), int>();
  hm = tnx_held_mask<CAP>(cT, hover);
  hfull = hm == (~0ul >> (64 - CAP));
#pragma clang loop unroll(full)
  TNX_FOR_HELD_IN(hm, CAP, cT, i, row, col) {
    xo[i] = ushort(row * KG);
    wo[i] = ushort(col * KG);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int g = 0; g < KG; g++) {
    auto sa = tX.template slice<FG, BM>(g * FG, 0);
    auto sb = tW.template slice<FG, BN>(g * FG, 0);
    op.run(sa, sb, cT);
    if (hfull) {
#pragma clang loop unroll(full)
      for (short i = 0; i < CAP; i++) W8A8_COOP_FOLD(i);
    } else {
#pragma clang loop unroll(full)
      TNX_FOR_HELD_IN_V(hm, CAP, i) W8A8_COOP_FOLD(i);
    }
  }
}
#undef W8A8_COOP_FOLD
#if W8A8_COOP_PLANT
xo[CAP] = xo[0];
wo[CAP] = wo[0];
acc[CAP] = 1e30f;
#if W8A8_COOP_PLANT == 2
hm |= 1ul << CAP;
#endif
#endif
// A capacity past CAP: every output NaN, never a silent drop (the header's rule 2).
if (hover) {
#pragma clang loop unroll(full)
  for (short i = 0; i < CAPE; i++) acc[i] = TNX_NAN;
}
