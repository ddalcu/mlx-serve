// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/m5_gather_qmm_nax.py @ d6b2b92.
using Q = typename omlx_gqmm::QSel<T, GS, BITS, MX>::type;
using G = omlx_gqmm::Geo<BM, BK>;
using WT = typename Q::WT;
constexpr int BKP = BK + 16 / sizeof(WT);
constexpr bool sparse = SCHED == 1 && omlx_gqmm::TileLoader<Q, G>::kSparse;
threadgroup WT Ws[sparse ? 1 : (SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP + PAD / sizeof(WT)];
uint4 desc;
int y_col;
if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, params[0], desc, y_col)) return;
Q q = omlx_gqmm::make_q<MX, T, GS, BITS>(scales, biases, raw_scales, scale_meta);
Q uq = omlx_gqmm::make_q<MX, T, GS, BITS>(up_scales, up_biases, raw_scales, scale_meta);
if constexpr (SCHED == 1) {
  omlx_gqmm::gather_mapped_db<T, Q, G, EPI, true, ESC, WEIGHTED>(x, rmap, (const device uint8_t*)w,
      (const device uint8_t*)up_w, q, uq, desc, y_col, y, params[0], params[1],
      Ws, simdgroup_index_in_threadgroup, thread_index_in_simdgroup, sigtab, params[2],
      gsc, usc, row_wt);
} else {
  omlx_gqmm::gather_mapped_seg<T, Q, G, ALIGN_N, ALIGN_K, EPI, true, ESC, WEIGHTED>(x, rmap,
      (const device uint8_t*)w, (const device uint8_t*)up_w, q, uq, desc, y_col,
      y, params[0], params[1], Ws, simdgroup_index_in_threadgroup,
      thread_index_in_simdgroup, sigtab, params[2], gsc, usc, row_wt);
}
