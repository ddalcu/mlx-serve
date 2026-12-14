// SPDX-License-Identifier: Apache-2.0
// Ported from oMLX (jundot/omlx) omlx/patches/m5_gather_qmm_nax.py @ d6b2b92.
using Q = metal::conditional_t<MX == 1, omlx_gqmm::Fp4Q<T, GS>, omlx_gqmm::AffineQ<T, GS, BITS>>;
using G = omlx_gqmm::Geo<BM, BK>;
using WT = typename Q::WT;
constexpr int BKP = BK + 16 / sizeof(WT);
threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP + PAD / sizeof(WT)];
uint4 desc;
int y_col;
if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], threadgroup_position_in_grid, params[0], desc, y_col)) return;
Q q{scales, biases};
Q uq{up_scales, up_biases};
if constexpr (SCHED == 1 && BM == 64 && BK == 64 && GX == 0 && MX == 0 && BITS == 8 && GS == 64 && EPI >= 0) {
  // Sparse tiles usually need just one row group. Each live SIMD group
  // decodes its own 32 columns directly in NAX fragment order.
  const int m = 32 * (simdgroup_index_in_threadgroup / 2);
  const int rows = min(32, int(desc.z) - m);
  if (rows <= 0) return;
  const int col = 32 * (simdgroup_index_in_threadgroup % 2);
  const int K = params[1];
  constexpr bool pair = EPI > 0;
  const int ld = pair ? params[0] / 2 : params[0];
  const int up = pair ? params[2] : 0;
  const size_t base = size_t(desc.y) * (ld + up) + (pair ? y_col / 2 : y_col);
  uq.advance((base + up) * (K / 64));
  q.advance(base * (K / 64));
  const short2 sc = BaseNAXFrag::get_coord();
  dispatch_bool(rows <= 16, [&](auto small) {
    constexpr short R = small.value ? 1 : 2;
    NAXTile<float, R, 2> D;
    D.clear();
    uint off[omlx_gqmm::kTM][2];
    omlx_gqmm::map_rows(off, rmap, desc.x, desc.z, m, K);
    for (int k = 0; k < K; k += 64) {
      NAXTile<T, 2, 4> B;
      omlx_gqmm::load_b_direct_u8_g64<T, Q, pair>(
          B, (const device uint8_t*)w + base * K, (const device uint8_t*)up_w + (base + up) * K,
          K, q, uq, col, k, sc);
      NAXTile<T, R, 4> A;
      omlx_gqmm::load_a_map<T, R>(A, x + k, off, 0);
      tile_matmad_nax(D, A, metal::false_type{}, B, metal::true_type{});
    }
    device T* out = y + size_t(desc.x + m) * ld;
    if constexpr (pair) {
      omlx_gqmm::store_act<T, EPI, ESC, WEIGHTED>(D, out + (y_col + col) / 2, ld,
          rows, sigtab, gsc, usc, desc.y, WEIGHTED ? row_wt + desc.x + m : row_wt);
    } else {
      D.store_safe(out + y_col + col, ld, short2(32, rows));
    }
  });
} else if constexpr (SCHED == 1) {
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
