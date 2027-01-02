// dec_attn_simd: M3+ 8x8 simdgroup_matrix MLA decode attention partials.
// One threadgroup (4 simdgroups) owns one query row, one split (<= 128 keys), and 16 query heads,
// sharing each gathered KV row across all 16 heads and splitting f32 softmax weights into (p_hi + p_lo) halves.
constexpr int D = 512;
constexpr int BK = 128;
constexpr int RING = 1 << 24;

const int p0 = meta[0], nc = meta[1], window = meta[2], cap = meta[3];
const int qi = int(threadgroup_position_in_grid.y);
const int sp = int(threadgroup_position_in_grid.z);
const int head0 = int(threadgroup_position_in_grid.x) * 16;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32 + lane;

if (qi == 0 && head0 == 0)
  for (uint i = sp * 128 + tid; i < 1024; i += S * 128) counter[i] = 0u;

const int pos = DRAFT ? p0 - 1 : p0 + qi;
const int lo = metal::max(0, pos - window + 1);
const int nw = pos - lo + 1;
const int total = nw + K;
const int chunk = (total + S - 1) / S;
const int t_lo = sp * chunk;
const int tile_keys = metal::max(0, metal::min(total, t_lo + chunk) - t_lo);

if (tile_keys == 0) {
  for (int idx = int(tid); idx < 16 * D; idx += 128)
    pacc[((size_t(qi) * H + head0 + idx / D) * S + sp) * D + idx % D] = 0.0f;
  if (tid < 16) {
    const size_t at = (size_t(qi) * H + head0 + int(tid)) * S + sp;
    pm[at] = -INFINITY;
    pl[at] = 0.0f;
  }
  return;
}

threadgroup int sel[BK];
alignas(16) threadgroup float raw_tg[1024];
threadgroup half p_hi[16 * BK];
threadgroup half p_lo[16 * BK];

for (int j = int(tid); j < BK; j += 128) {
  int s = -1;
  if (j < tile_keys) {
    const int t = t_lo + j;
    if (t < nw) s = RING | ((lo + t) % cap);
    else if (DRAFT) s = t - nw;
    else {
      const int c = topk[qi * K + t - nw];
      if (c >= 0 && c < nc) s = c;
    }
  }
  sel[j] = s;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

auto krow = [&](int s) -> const device T* {
  return s >= RING ? ring + size_t(s - RING) * D : comp + size_t(metal::max(s, 0)) * D;
};

// ---- Phase 1: S = Q @ K^T for key quarter sg (16 heads x 32 keys)
metal::simdgroup_matrix<float, 8, 8> sc_acc[2][4];
#pragma clang loop unroll(full)
for (int i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
  for (int tn = 0; tn < 4; ++tn)
    sc_acc[i][tn] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

if (int(sg) * 32 < tile_keys) {
  threadgroup T* ks_sg = ((threadgroup T*)raw_tg) + sg * (32 * 16);
  const int s_id = sel[sg * 32 + int(lane)];
  const device T* k_ptr = s_id >= 0 ? krow(s_id) : nullptr;
  const device T* q_ptr0 = q + (size_t(qi) * H + head0) * size_t(D);
  const device T* q_ptr1 = q_ptr0 + 8 * size_t(D);
  _Pragma("clang loop unroll_count(4)")
  for (int kk = 0; kk < D; kk += 16) {
    uint4 kv0 = uint4(0), kv1 = uint4(0);
    if (s_id >= 0) {
      const device uint4* src = (const device uint4*)(k_ptr + kk);
      kv0 = src[0];
      kv1 = src[1];
    }
    threadgroup uint4* dst = (threadgroup uint4*)(ks_sg + lane * 16);
    dst[0] = kv0;
    dst[1] = kv1;
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int s8 = 0; s8 < 2; ++s8) {
      metal::simdgroup_matrix<T, 8, 8> qa0, qa1;
      metal::simdgroup_load(qa0, q_ptr0 + kk + s8 * 8, ulong(D));
      metal::simdgroup_load(qa1, q_ptr1 + kk + s8 * 8, ulong(D));
#pragma clang loop unroll(full)
      for (int tn = 0; tn < 4; ++tn) {
        metal::simdgroup_matrix<T, 8, 8> kb;
        metal::simdgroup_load(kb, ks_sg + (tn * 8) * 16 + s8 * 8, 16, ulong2(0, 0), true);
        metal::simdgroup_multiply_accumulate(sc_acc[0][tn], qa0, kb, sc_acc[0][tn]);
        metal::simdgroup_multiply_accumulate(sc_acc[1][tn], qa1, kb, sc_acc[1][tn]);
      }
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
}

// ---- Online Softmax across all 128 keys (8 heads per pass)
const float scale = scal[0];
const int rh = int(sg) * 2 + int(lane >> 4);
const int sub = int(lane & 15u);
for (int hb = 0; hb < 2; ++hb) {
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
  for (int tn = 0; tn < 4; ++tn)
    metal::simdgroup_store(sc_acc[hb][tn], raw_tg + sg * 32 + tn * 8, ulong(BK));
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  const int h_local = hb * 8 + rh;
  float mx = -FLT_MAX;
#pragma clang loop unroll(full)
  for (int m = 0; m < 8; ++m) {
    const int k = sub + 16 * m;
    if (sel[k] >= 0) mx = metal::max(mx, raw_tg[rh * BK + k]);
  }
  mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(1)));
  mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(2)));
  mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(4)));
  mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(8)));
  const float mn = (mx == -FLT_MAX) ? -FLT_MAX : mx * scale;
  float rs = 0.0f;
#pragma clang loop unroll(full)
  for (int m = 0; m < 8; ++m) {
    const int k = sub + 16 * m;
    const float e = (sel[k] >= 0) ? metal::fast::exp(raw_tg[rh * BK + k] * scale - mn) : 0.0f;
    const half hi = half(e);
    p_hi[h_local * BK + k] = hi;
    p_lo[h_local * BK + k] = half(e - float(hi));
    rs += e;
  }
  rs += metal::simd_shuffle_xor(rs, ushort(1));
  rs += metal::simd_shuffle_xor(rs, ushort(2));
  rs += metal::simd_shuffle_xor(rs, ushort(4));
  rs += metal::simd_shuffle_xor(rs, ushort(8));
  if (sub == 0) {
    const size_t at = (size_t(qi) * H + head0 + h_local) * S + sp;
    pm[at] = (rs > 0.0f) ? mn : -INFINITY;
    pl[at] = rs;
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

// ---- Phase 2: O = P @ V for dim quarter sg (2 passes of 64 cols -> 32 acc regs/lane)
const int n_ks = (tile_keys + 7) / 8;
threadgroup half* vs_sg = ((threadgroup half*)raw_tg) + sg * (8 * 64);
const int vk = int(lane >> 2);
const int vc = int(lane & 3u) * 16;
for (int pass = 0; pass < 2; ++pass) {
  const int d_base = int(sg) * 128 + pass * 64;
  metal::simdgroup_matrix<float, 8, 8> o_acc[2][8];
#pragma clang loop unroll(full)
  for (int i = 0; i < 2; ++i)
#pragma clang loop unroll(full)
    for (int d8 = 0; d8 < 8; ++d8)
      o_acc[i][d8] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int ks = 0; ks < n_ks; ++ks) {
    const int s_id = sel[ks * 8 + vk];
    threadgroup half* vd = vs_sg + vk * 64 + vc;
    if (s_id >= 0) {
      const device T* vs = krow(s_id) + d_base + vc;
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) vd[j] = half(float(vs[j]));
    } else {
#pragma clang loop unroll(full)
      for (int j = 0; j < 16; ++j) vd[j] = half(0.0f);
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

    metal::simdgroup_matrix<half, 8, 8> pa_hi0, pa_lo0, pa_hi1, pa_lo1;
    metal::simdgroup_load(pa_hi0, p_hi + ks * 8, ulong(BK));
    metal::simdgroup_load(pa_lo0, p_lo + ks * 8, ulong(BK));
    metal::simdgroup_load(pa_hi1, p_hi + 8 * BK + ks * 8, ulong(BK));
    metal::simdgroup_load(pa_lo1, p_lo + 8 * BK + ks * 8, ulong(BK));
#pragma clang loop unroll(full)
    for (int d8 = 0; d8 < 8; ++d8) {
      metal::simdgroup_matrix<half, 8, 8> vb;
      metal::simdgroup_load(vb, vs_sg + d8 * 8, 64);
      metal::simdgroup_multiply_accumulate(o_acc[0][d8], pa_hi0, vb, o_acc[0][d8]);
      metal::simdgroup_multiply_accumulate(o_acc[0][d8], pa_lo0, vb, o_acc[0][d8]);
      metal::simdgroup_multiply_accumulate(o_acc[1][d8], pa_hi1, vb, o_acc[1][d8]);
      metal::simdgroup_multiply_accumulate(o_acc[1][d8], pa_lo1, vb, o_acc[1][d8]);
    }
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }

#pragma clang loop unroll(full)
  for (int i = 0; i < 2; ++i) {
    device float* out_ptr = pacc + ((size_t(qi) * H + head0 + i * 8) * S + sp) * D + d_base;
#pragma clang loop unroll(full)
    for (int d8 = 0; d8 < 8; ++d8)
      metal::simdgroup_store(o_acc[i][d8], out_ptr + d8 * 8, ulong(S * D));
  }
}
