// Inkling 2 NAX prefill gate_up: reads expert inputs directly via rmap and fuses interleaved soft-capped SwiGLU.
using Q = metal::conditional_t<MX == 1, omlx_gqmm::Fp4Q<T, GS>, omlx_gqmm::AffineQ<T, GS, BITS>>;
using G = omlx_gqmm::Geo<BM, BK>;
using WT = typename Q::WT;
constexpr int BKP = BK + 16 / sizeof(WT);
threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP + PAD / sizeof(WT)];
uint4 desc;
int y_col;
if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, params[0], desc, y_col)) return;
const float4 c4 = float4(caps[0], caps[1], caps[2], caps[3]);
Q q{scales, biases};
Q uq{scales, biases};
if constexpr (SCHED == 1) {
  omlx_gqmm::gather_mapped_db<T, Q, G, -1, true, 0, SCALED != 0>(
      x, rmap, (const device uint8_t*)w, (const device uint8_t*)w, q, uq, desc, y_col, y, params[0], params[1],
      Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, biases, 0, nullptr, nullptr, esc, c4);
} else {
  omlx_gqmm::gather_mapped_seg<T, Q, G, ALIGN_N != 0, ALIGN_K != 0, -1, true, 0, SCALED != 0>(
      x, rmap, (const device uint8_t*)w, (const device uint8_t*)w, q, uq, desc, y_col, y, params[0], params[1],
      Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, biases, 0, nullptr, nullptr, esc, c4);
}
