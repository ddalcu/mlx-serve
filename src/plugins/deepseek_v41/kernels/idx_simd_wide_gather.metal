// Wide prefill candidate-block gather indexer (`IH=32, IHD=128`, bf16 keys) on 8x8 `simdgroup_matrix` (M3+):
// 8 simdgroups (1 query row each) score `blocks` (`KB * BS` candidate keys), loading contiguous 8-key tiles from device memory.
constexpr int KN = 32, KSTR = 128;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const int L = q_shape[0], nb = keys_shape[0], KB = blocks_shape[1], NC = KB * BS;
const int l = int(threadgroup_position_in_grid.y) * 8 + int(sg);

threadgroup bfloat ktail[8][64];
threadgroup float red[8][64];

if (l >= L) return;

const int seen = (meta[0] + l + 1) / meta[1];
const int it_n = meta[2];
const int tile0 = int(threadgroup_position_in_grid.x) * (it_n * KN);
const int col = int(lane & 7u);
const int hrow = int(lane >> 3) * 2;
const float sc_w = wsc[0];
const size_t wb = size_t(l) * 32;
float2 wv[4];
#pragma clang loop unroll(full)
for (int r = 0; r < 4; ++r) {
  wv[r] = float2(float(w[wb + r * 8 + hrow]) * sc_w, float(w[wb + r * 8 + hrow + 1]) * sc_w);
}
const device bfloat* qr = q + size_t(l) * (32 * KSTR);

for (int it = 0; it < it_n; ++it) {
  const int n0 = tile0 + it * KN;
  if (n0 >= NC) break;
  const int n_lane = n0 + int(lane);
  int mykey = 0;
  bool vis = false;
  if (n_lane < NC) {
    const int blk = blocks[size_t(l) * KB + n_lane / BS];
    const int64_t raw_k = blk >= 0 ? int64_t(blk) * BS + (n_lane % BS) : -1;
    vis = raw_k >= 0 && raw_k < seen && raw_k < nb;
    mykey = vis ? int(raw_k) : 0;
  }
  const uint vis_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(vis)));
  if (vis_mask == 0u) {
    if (n_lane < NC) scores[size_t(l) * NC + n_lane] = -INFINITY;
    continue;
  }

  metal::simdgroup_matrix<float, 8, 8> acc[4][4];
  #pragma clang loop unroll(full)
  for (int r = 0; r < 4; ++r)
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) acc[r][c] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int k_base[4] = {
    metal::simd_shuffle(mykey, ushort(0)),
    metal::simd_shuffle(mykey, ushort(8)),
    metal::simd_shuffle(mykey, ushort(16)),
    metal::simd_shuffle(mykey, ushort(24)),
  };
  const uint sub_vis[4] = {
    vis_mask & 0xFFu,
    (vis_mask >> 8) & 0xFFu,
    (vis_mask >> 16) & 0xFFu,
    (vis_mask >> 24) & 0xFFu,
  };

  for (int d = 0; d < KSTR; d += 8) {
    metal::simdgroup_matrix<bfloat, 8, 8> a[4];
    #pragma clang loop unroll(full)
    for (int r = 0; r < 4; ++r) metal::simdgroup_load(a[r], qr + r * 8 * KSTR + d, KSTR);
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
      if (sub_vis[c] != 0u) {
        metal::simdgroup_matrix<bfloat, 8, 8> b;
        if (BS == 8 && sub_vis[c] == 0xFFu) {
          metal::simdgroup_load(b, keys + size_t(k_base[c]) * KSTR + d, KSTR, metal::ulong2(0, 0), true);
        } else {
          const uint s0 = lane >> 3;
          const uint s1 = 4u + s0;
          const uint ch = lane & 7u;
          const int kn0 = metal::simd_shuffle(mykey, ushort(c * 8 + int(s0)));
          const int kn1 = metal::simd_shuffle(mykey, ushort(c * 8 + int(s1)));
          ktail[sg][lane] = ((sub_vis[c] >> s0) & 1u) ? keys[size_t(kn0) * KSTR + d + int(ch)] : bfloat(0.0f);
          ktail[sg][lane + 32u] = ((sub_vis[c] >> s1) & 1u) ? keys[size_t(kn1) * KSTR + d + int(ch)] : bfloat(0.0f);
          metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
          metal::simdgroup_load(b, ktail[sg], 8, metal::ulong2(0, 0), true);
          metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) metal::simdgroup_multiply_accumulate(acc[r][c], a[r], b, acc[r][c]);
      }
    }
  }

  float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  #pragma clang loop unroll(full)
  for (int c = 0; c < 4; ++c) {
    if (sub_vis[c] != 0u) {
      #pragma clang loop unroll(full)
      for (int r = 0; r < 4; ++r) {
        metal::simdgroup_store(acc[r][c], red[sg], 8);
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        const float d0 = red[sg][hrow * 8 + col], d1 = red[sg][(hrow + 1) * 8 + col];
        float p = ((d0 < 0.0f) ? 0.0f : d0) * wv[r].x + ((d1 < 0.0f) ? 0.0f : d1) * wv[r].y;
        p += metal::simd_shuffle_xor(p, 8);
        p += metal::simd_shuffle_xor(p, 16);
        s[c] += p;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
    }
  }

  if (lane < 8u) {
    #pragma clang loop unroll(full)
    for (int c = 0; c < 4; ++c) {
      const int n = n0 + c * 8 + col;
      if (n < NC) scores[size_t(l) * NC + n] = ((sub_vis[c] >> col) & 1u) ? s[c] : -INFINITY;
    }
  }
}
