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
if constexpr (SCHED == 1 && BM == 64 && BK == 64 && GX == 0 && MX == 0 && BITS == 8 && GS == 64) {
  // Sparse tiles usually need just one row group. Each live SIMD group
  // decodes its own 32 columns directly in NAX fragment order.
  const int m = 32 * (simdgroup_index_in_threadgroup / 2);
  const int rows = min(32, int(desc.z) - m);
  if (rows <= 0) return;
  const int col = 32 * (simdgroup_index_in_threadgroup % 2);
  const int K = params[1];
  const int ld = params[0];
  const size_t base = size_t(desc.y) * ld + y_col;
  q.advance(base * (K / 64));
  const short2 sc = BaseNAXFrag::get_coord();
  dispatch_bool(rows <= 16, [&](auto small) {
    constexpr short R = small.value ? 1 : 2;
    NAXTile<float, R, 2> D;
    D.clear();
    uint off[R][2];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < R; ++i) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; ++h) {
        const uint r = min(rows - 1, int(i * 16 + h * 8 + sc.y));
        off[i][h] = r * uint(K) + sc.x;
      }
    }
    for (int k = 0; k < K; k += 64) {
      NAXTile<T, 2, 4> B;
      omlx_gqmm::load_b_direct_u8_g64<T, Q, false>(
          B, (const device uint8_t*)w + base * K, (const device uint8_t*)w + base * K,
          K, q, q, col, k, sc);
      NAXTile<T, R, 4> A;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < R; ++i) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) {
          const device T* xp = x + size_t(desc.x + m) * K + off[i][h] + k;
          STEEL_PRAGMA_UNROLL
          for (short t = 0; t < 4; ++t) {
            const vec<T, 4> v = *(const device vec<T, 4>*)(xp + t * 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) A.frag_at(i, t)[h * 4 + c] = v[c];
          }
        }
      }
      tile_matmad_nax(D, A, metal::false_type{}, B, metal::true_type{});
    }
    device T* out = y + size_t(desc.x + m) * ld;
    D.store_safe(out + y_col + col, ld, short2(32, rows));
  });
} else if constexpr (SCHED == 1) {
  omlx_gqmm::gather_db<T,Q,G>(x,(const device uint8_t*)w,q,desc,y_col,y,params[0],params[1],Ws,simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
} else {
  omlx_gqmm::gather_seg<T,Q,G,ALIGN_N,ALIGN_K>(x,(const device uint8_t*)w,q,desc,y_col,y,params[0],params[1],Ws,simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
}
