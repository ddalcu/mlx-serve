// w8a8's grouped expert GEMM (`sdk/blocks/dit/w8a8_grouped.zig`, inexact): one expert GEMM of sorted (token, expert)
// pairs on the int8 matrix units,
//   y[r, n] = sum over g of XS[a(r), g] * WS[e, n, g] * sum over k in group g of XQ[a(r), k] * W[e, n, k],
// K / FG groups in order, each an exact int32 sum. a(r) is pair r's row of XQ (MAP 1: RMAP[r], a gate_up reading the
// tokens' rows; MAP 0: r, a down reading the gate_up's sorted output); e is its tile's expert (TILES: the tile scan's
// { row_start, expert, rows, 0 }, at most 64 rows). K, N, FG: the bank's shapes and its scales' group. An epilogue
// follows (`w8a8_gqmm_store.metal`, or a caller's) over each lane's f32 sums `acc`.
// Threadgroup (32, 8): 8 SIMD groups, 4 x 16 rows by 2 x 64 columns of a 64 x 128 tile. Each 64-deep K step stages the
// tile's int8 weights (at a group's last step also its 128 scales) in threadgroup memory, double-buffered; a SIMD
// group reads its rows from device memory into the MMA's left operand. The MMA is lane_qmm_int8.metal's (16 x 64 x 32,
// int8 in, int32 out); lane (fm, fn) holds rows fm and fm + 8, columns k + fn .. + 3 and k + 16 + fn .. + 3 of a step.
constexpr int BN = 128, BK = 64, BKP = BK + 16, KG = K / FG, KS = K / BK;
static_assert(K % FG == 0 && FG % BK == 0 && N % BN == 0, "the bank's shapes");
const uint sgid = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sgid * 32 + lane;
const uint tile = threadgroup_position_in_grid.y;
threadgroup int8_t Ws[2 * BN * BKP] __attribute__((aligned(16)));
threadgroup float Ss[2 * BN] __attribute__((aligned(16)));
if (tile >= TCOUNT[0]) return;
const uint4 td = ((const device uint4*)TILES)[tile];
const int row_start = int(td.x);
const uint ex = td.y;
const int tile_rows = int(td.z);
const int n0 = int(threadgroup_position_in_grid.x) * BN;
const int rs = 16 * int(sgid / 2);
const int cs = 64 * int(sgid % 2);
const bool live = rs < tile_rows;
const short qid = short(lane >> 2);
const short fm = short((qid & 4) | ((lane >> 1) & 3));
const short fn = short(((qid & 2) | (lane & 1)) * 4);
const int ra = min(rs + int(fm), tile_rows - 1);
const int rb = min(rs + int(fm) + 8, tile_rows - 1);
const uint xa = MAP ? RMAP[row_start + ra] : uint(row_start + ra);
const uint xb = MAP ? RMAP[row_start + rb] : uint(row_start + rb);
const device int8_t* pa = XQ + size_t(xa) * K + fn;
const device int8_t* pb = XQ + size_t(xb) * K + fn;
const device float* sa = XS + size_t(xa) * KG;
const device float* sb = XS + size_t(xb) * KG;
// Thread tid copies 32 bytes of the tile's weight row tid / 2 each step; threads below BN fetch that row's scales.
const device int8_t* wsrc = W + (size_t(ex) * N + n0 + tid / 2) * K + (tid % 2) * 32;
threadgroup int8_t* wdst = Ws + (tid / 2) * BKP + (tid % 2) * 32;
const device float* wsc = WS + (size_t(ex) * N + n0 + min(tid, uint(BN - 1))) * KG;
uint4 wr0 = uint4(0), wr1 = uint4(0);
float wsv = 0.0f;
auto fetch = [&](const int kb) {
  const device uint4* src = (const device uint4*)(wsrc + kb * BK);
  wr0 = src[0];
  wr1 = src[1];
  if (tid < uint(BN) && ((kb + 1) * BK) % FG == 0) wsv = wsc[((kb + 1) * BK) / FG - 1];
};
auto stash = [&](const int kb) {
  threadgroup uint4* dst = (threadgroup uint4*)(wdst + (kb & 1) * (BN * BKP));
  dst[0] = wr0;
  dst[1] = wr1;
  if (tid < uint(BN) && ((kb + 1) * BK) % FG == 0) Ss[(kb & 1) * BN + tid] = wsv;
};

constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
mpp::tensor_ops::matmul2d<mm_desc, metal::execution_simdgroup> mm;
using b_extents = extents<int, 32, 64>;
using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
auto ct_c = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
#pragma clang loop unroll(full)
for (short i = 0; i < 32; i++) ct_c[i] = 0;
float acc[32];
#pragma clang loop unroll(full)
for (short i = 0; i < 32; i++) acc[i] = 0.0f;
// Rows fm, fm + 8 at the current 32-deep step: k + fn .. + 3 (lo) and k + 16 + fn .. + 3 (hi).
uint a_lo[2] = {0u, 0u}, a_hi[2] = {0u, 0u};

fetch(0);
stash(0);
if (live) {
  a_lo[0] = *(const device uint*)(pa);
  a_hi[0] = *(const device uint*)(pa + 16);
  a_lo[1] = *(const device uint*)(pb);
  a_hi[1] = *(const device uint*)(pb + 16);
}
threadgroup_barrier(mem_flags::mem_threadgroup);
for (int kb = 0; kb < KS; kb++) {
  const bool more = kb + 1 < KS;
  if (more) fetch(kb + 1);
  if (live) {
    threadgroup int8_t* ws = Ws + (kb & 1) * (BN * BKP) + cs * BKP;
#pragma clang loop unroll(full)
    for (short st = 0; st < BK / 32; st++) {
      const int k = kb * BK + 32 * st;
      const int kn = k + 32 < K ? k + 32 : k;
      const uint n_lo[2] = {*(const device uint*)(pa + kn), *(const device uint*)(pb + kn)};
      const uint n_hi[2] = {*(const device uint*)(pa + kn + 16), *(const device uint*)(pb + kn + 16)};
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; r++) {
        const char4 lo = as_type<char4>(a_lo[r]);
        const char4 hi = as_type<char4>(a_hi[r]);
#pragma clang loop unroll(full)
        for (short c = 0; c < 4; c++) {
          ct_a[4 * r + c] = lo[c];
          ct_a[8 + 4 * r + c] = hi[c];
        }
      }
      b_tensor tB(ws + 32 * st, b_extents(), array<int, 2>{1, BKP});
      mm.run(ct_a, tB, ct_c);
#pragma clang loop unroll(full)
      for (short r = 0; r < 2; r++) {
        a_lo[r] = n_lo[r];
        a_hi[r] = n_hi[r];
      }
    }
    if (((kb + 1) * BK) % FG == 0) {
      // The group ends: acc += xs[row] * ws[col] * C over the lane's rows fm, fm + 8 and columns 16 n + fn .. + 3.
      const int gi = ((kb + 1) * BK) / FG - 1;
      const float xg[2] = {sa[gi], sb[gi]};
      const threadgroup float* sw = Ss + (kb & 1) * BN + cs;
#pragma clang loop unroll(full)
      for (short n = 0; n < 4; n++) {
        const float4 w4 = *(const threadgroup float4*)(sw + 16 * n + fn);
#pragma clang loop unroll(full)
        for (short e = 0; e < 8; e++) {
          acc[8 * n + e] = fma(float(ct_c[8 * n + e]), xg[e / 4] * w4[e % 4], acc[8 * n + e]);
          ct_c[8 * n + e] = 0;
        }
      }
    }
  }
  if (more) stash(kb + 1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
