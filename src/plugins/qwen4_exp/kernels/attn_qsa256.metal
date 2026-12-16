constexpr int BD = 256;
constexpr int LDV = BD + 8;
constexpr int NT = 32 * NSG;
constexpr int KT = BK / 8;
constexpr int TOPK = 512;
// PAIR: one threadgroup holds two adjacent queries, simdgroup w the gqa heads of query s0 + w; the pair walks the
// ascending union of both block lists (merged in threadgroup memory), each simdgroup masking the keys it did not select.
static_assert(!PAIR || NSG == 2, "a paired threadgroup is one simdgroup a query");
static_assert(!PAIR || BK % RATIO == 0, "a paired tile holds whole blocks");

const int qL = q_shape[2];
#ifdef QSA_QUANT
const int kL = kq_shape[2];
const int Hk = kq_shape[1];
#elif defined(QSA_TWO_SEG)
const int pL = pk_shape[2];
const int kL = pL + k_shape[2];
const int Hk = k_shape[1];
#else
const int kL = k_shape[2];
const int Hk = k_shape[1];
#endif
const int Hq = q_shape[1];
const int gqa = Hq / Hk;
const int KB = blocks_shape[2];

const int hk = int(threadgroup_position_in_grid.y);
const int bb = int(threadgroup_position_in_grid.z);
const ushort lane = ushort(thread_index_in_simdgroup);
const ushort warp = ushort(simdgroup_index_in_threadgroup);
const int tix = int(thread_index_in_threadgroup);

const int s0 = PAIR ? 2 * int(threadgroup_position_in_grid.x) : int(threadgroup_position_in_grid.x);
const bool has1 = PAIR && s0 + 1 < qL;
const int s = PAIR ? s0 + int(warp) : s0;
const bool q_ok = !PAIR || warp == 0 || has1;

const float scale_log2e = scl[0] * 1.44269504088896340736f;
// Query s sits at absolute key position p (bottom-right aligned). Its
// visible keys: `count` complete blocks, then the tail [tail_start, p].
const int p = (kL - qL) + s;
const int complete = (p + 1) / RATIO;
const int count = metal::min(complete, KB);
const int sel_len = count * RATIO;
const int tail_start = complete * RATIO;
int L = sel_len + (p + 1 - tail_start);

const device int* blk = blocks + (long)bb * blocks_strides[0] + (long)s * blocks_strides[1];
#ifdef QSA_QUANT
const long kq_base = (long)bb * kq_strides[0] + (long)hk * kq_strides[1];
const long ksc_base = (long)bb * ksc_strides[0] + (long)hk * ksc_strides[1];
const long kbi_base = (long)bb * kbi_strides[0] + (long)hk * kbi_strides[1];
const long vq_base = (long)bb * vq_strides[0] + (long)hk * vq_strides[1];
const long vsc_base = (long)bb * vsc_strides[0] + (long)hk * vsc_strides[1];
const long vbi_base = (long)bb * vbi_strides[0] + (long)hk * vbi_strides[1];
#else
#ifdef QSA_TWO_SEG
const device T* PKp = pk + bb * pk_strides[0] + hk * pk_strides[1];
const device T* PVp = pv + bb * pv_strides[0] + hk * pv_strides[1];
#endif
const device T* Kp = k + bb * k_strides[0] + hk * k_strides[1];
const device T* Vp = v + bb * v_strides[0] + hk * v_strides[1];
#endif

// K and V tiles both sit key-major ([BK][LDV], one 16-byte store a gathered row); the K read transposes.
threadgroup T KVs[BK * LDV];
threadgroup T* Ks = KVs;
threadgroup T* Vs = KVs;
// The union: an entry is the block | query s0's visible tokens of it << 24 | query s0 + 1's << 27.
threadgroup uint uni[PAIR ? 2 * TOPK + 2 : 1];
threadgroup ushort dpre[PAIR ? TOPK + 2 : 1];
threadgroup int sg_tot[2];
int U = 0;
if (PAIR) {
  const int p0 = (kL - qL) + s0;
  const int c0 = (p0 + 1) / RATIO;
  const int nsel0 = metal::min(c0, KB);
  const int ntail0 = p0 + 1 - c0 * RATIO;
  const int c1 = (p0 + 2) / RATIO;
  const int nsel1 = has1 ? metal::min(c1, KB) : 0;
  const int ntail1 = has1 ? p0 + 2 - c1 * RATIO : 0;
  const device int* blk0 = blocks + (long)bb * blocks_strides[0] + (long)s0 * blocks_strides[1];
  const device int* blk1 = blk0 + blocks_strides[1];
  const int LA = nsel0 + (ntail0 > 0 ? 1 : 0);
  const int LB = nsel1 + (ntail1 > 0 ? 1 : 0);
  auto ea = [&](int i) -> int { return i < nsel0 ? blk0[i] : c0; };
  auto eb = [&](int j) -> int { return j < nsel1 ? blk1[j] : c1; };
  auto lowA = [&](int x) -> int {
    int lo = 0, hi = LA;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (ea(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };
  auto lowB = [&](int x) -> int {
    int lo = 0, hi = LB;
    while (lo < hi) {
      const int m = (lo + hi) >> 1;
      if (eb(m) < x) lo = m + 1; else hi = m;
    }
    return lo;
  };
  // dpre[j]: list B's entries before j that list A also holds (a run of RUN entries a thread).
  constexpr int RUN = (TOPK + 1 + NT - 1) / NT;
  const int j0 = tix * RUN;
  uint dup = 0;
  int c = 0;
  for (int r = 0; r < RUN && j0 + r < LB; ++r) {
    const int x = eb(j0 + r);
    const int l = lowA(x);
    if (l < LA && ea(l) == x) {
      dup |= 1u << r;
      ++c;
    }
  }
  int pre = metal::simd_prefix_exclusive_sum(c);
  const int tot = metal::simd_sum(c);
  if (lane == 0) sg_tot[warp] = tot;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  if (warp == 1) pre += sg_tot[0];
  const int dups = sg_tot[0] + sg_tot[1];
  for (int r = 0; r < RUN && j0 + r < LB; ++r) {
    dpre[j0 + r] = ushort(pre);
    pre += (dup >> r) & 1;
  }
  if (tix == 0) dpre[LB] = ushort(dups);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < LA; i += NT) {
    const int x = ea(i);
    const int l = lowB(x);
    const bool both = l < LB && eb(l) == x;
    const uint n0 = i < nsel0 ? RATIO : ntail0;
    const uint n1 = both ? (l < nsel1 ? RATIO : ntail1) : 0;
    uni[i + l - dpre[l]] = uint(x) | n0 << 24 | n1 << 27;
  }
  for (int j = tix; j < LB; j += NT) {
    const int x = eb(j);
    const int l = lowA(x);
    if (l < LA && ea(l) == x) continue;
    uni[j - dpre[j] + l] = uint(x) | uint(j < nsel1 ? RATIO : ntail1) << 27;
  }
  U = LA + LB - dups;
  L = U * RATIO;
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
}
// Cache position of virtual key vi, and the tokens of its block either query sees (a key no query sees is zero-filled).
auto key_pos = [&](int vi) -> int {
  if (PAIR) return int(uni[vi / RATIO] & 0xFFFFFFu) * RATIO + (vi % RATIO);
  return msv_qsa_pos(blk, vi, sel_len, tail_start, RATIO);
};
auto key_seen = [&](int vi) -> bool {
  if (PAIR) {
    const uint e = uni[vi / RATIO];
    return uint(vi % RATIO) < metal::max((e >> 24) & 7u, (e >> 27) & 7u);
  }
  return true;
};
// Whether virtual key vi is one this simdgroup's query selected (PAIR) or inside its range (stock).
auto key_vis = [&](int vi) -> bool {
  if (PAIR) return vi < L && (vi % RATIO) < int((uni[vi / RATIO] >> (24 + 3 * warp)) & 7u);
  return vi < L;
};

const short2 sc = msv_coord(lane);
const short sn = sc.x;
const short sm = sc.y;
const short tm = PAIR ? 0 : 8 * short(warp);
const int Vs_off = sm * LDV + sn;
const int row = tm + sm;
const bool row_ok = row < gqa && q_ok;

float2 Qfrag[BD / 8];
if (row_ok) {
  const device T* Qrow = q + bb * q_strides[0] + (long)(hk * gqa + row) * q_strides[1] + (long)s * q_strides[2];
  for (int dd = 0; dd < BD / 8; ++dd) {
    const vec<T, 2> pr = *((const device vec<T, 2>*)(Qrow + dd * 8 + sn));
    Qfrag[dd] = float2(float(pr.x), float(pr.y));
  }
} else {
  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = float2(0.0f);
}
float2 Ofrag[BD / 8];
for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
float max_score = -3.0e38f;
float sum_score = 0.0f;

for (int t0 = 0; t0 < L; t0 += BK) {
  const int rows_k = metal::min(BK, L - t0);

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r = i >> 5;
    const int c8 = i & 31;
#ifdef QSA_QUANT
    const int cb = c8 * 8;
    T ev[8];
    if (r < rows_k && key_seen(t0 + r)) {
      const int pos = key_pos(t0 + r);
      const long wrow = kq_base + (long)pos * kq_strides[2];
      const int g = cb / GS;
      const float sj = float(ksc[ksc_base + (long)pos * ksc_strides[2] + (long)g]);
      const float bj = float(kbi[kbi_base + (long)pos * kbi_strides[2] + (long)g]);
      if (BITS == 8) {
        const uint w0 = uint(kq[wrow + (long)(cb >> 2)]);
        const uint w1 = uint(kq[wrow + (long)(cb >> 2) + 1]);
        for (int u = 0; u < 4; ++u) {
          ev[u] = T(float((w0 >> (u * 8)) & 0xFFu) * sj + bj);
          ev[4 + u] = T(float((w1 >> (u * 8)) & 0xFFu) * sj + bj);
        }
      } else if (BITS == 4) {
        const uint w0 = uint(kq[wrow + (long)(cb >> 3)]);
        for (int u = 0; u < 8; ++u) ev[u] = T(float((w0 >> (u * 4)) & 0xFu) * sj + bj);
      } else {
        const uint w0 = uint(kq[wrow + (long)(cb >> 4)]) >> ((cb & 15) * 2);
        for (int u = 0; u < 8; ++u) ev[u] = T(float((w0 >> (u * 2)) & 0x3u) * sj + bj);
      }
    } else {
      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
    }
    for (int j = 0; j < 8; ++j) Ks[r * LDV + cb + j] = ev[j];
#else
    uint4 w = uint4(0);
    if (r < rows_k && key_seen(t0 + r)) {
      const int pos = key_pos(t0 + r);
#ifdef QSA_TWO_SEG
      w = (pos < pL)
          ? *((const device uint4*)(PKp + (long)pos * pk_strides[2]) + c8)
          : *((const device uint4*)(Kp + (long)(pos - pL) * k_strides[2]) + c8);
#else
      w = *((const device uint4*)(Kp + (long)pos * k_strides[2]) + c8);
#endif
    }
    *((threadgroup uint4*)(Ks + r * LDV) + c8) = w;
#endif
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  float2 Sfrag[KT];
  for (int i = 0; i < KT; ++i) Sfrag[i] = float2(0.0f);
  for (int dd = 0; dd < BD / 8; ++dd) {
    const float2 qf = Qfrag[dd];
    const int kbase = sn * LDV + dd * 8 + sm;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 kf = float2(float(Ks[kbase + kt * 8 * LDV]), float(Ks[kbase + (kt * 8 + 1) * LDV]));
      msv_mma(Sfrag[kt], qf, kf);
    }
  }
  for (int kt = 0; kt < KT; ++kt) Sfrag[kt] *= scale_log2e;
  if (PAIR || rows_k < BK) {
    for (int kt = 0; kt < KT; ++kt) {
      if (!key_vis(t0 + kt * 8 + sn)) Sfrag[kt].x = -INFINITY;
      if (!key_vis(t0 + kt * 8 + sn + 1)) Sfrag[kt].y = -INFINITY;
    }
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r = i >> 5;
    const int c8 = i & 31;
#ifdef QSA_QUANT
    const int cb = c8 * 8;
    T ev[8];
    if (r < rows_k && key_seen(t0 + r)) {
      const int pos = key_pos(t0 + r);
      const long wrow = vq_base + (long)pos * vq_strides[2];
      const int g = cb / GS;
      const float sj = float(vsc[vsc_base + (long)pos * vsc_strides[2] + (long)g]);
      const float bj = float(vbi[vbi_base + (long)pos * vbi_strides[2] + (long)g]);
      if (BITS == 8) {
        const uint w0 = uint(vq[wrow + (long)(cb >> 2)]);
        const uint w1 = uint(vq[wrow + (long)(cb >> 2) + 1]);
        for (int u = 0; u < 4; ++u) {
          ev[u] = T(float((w0 >> (u * 8)) & 0xFFu) * sj + bj);
          ev[4 + u] = T(float((w1 >> (u * 8)) & 0xFFu) * sj + bj);
        }
      } else if (BITS == 4) {
        const uint w0 = uint(vq[wrow + (long)(cb >> 3)]);
        for (int u = 0; u < 8; ++u) ev[u] = T(float((w0 >> (u * 4)) & 0xFu) * sj + bj);
      } else {
        const uint w0 = uint(vq[wrow + (long)(cb >> 4)]) >> ((cb & 15) * 2);
        for (int u = 0; u < 8; ++u) ev[u] = T(float((w0 >> (u * 2)) & 0x3u) * sj + bj);
      }
    } else {
      for (int j = 0; j < 8; ++j) ev[j] = T(0.0f);
    }
    for (int j = 0; j < 8; ++j) Vs[r * LDV + cb + j] = ev[j];
#else
    uint4 w = uint4(0);
    if (r < rows_k && key_seen(t0 + r)) {
      const int pos = key_pos(t0 + r);
#ifdef QSA_TWO_SEG
      w = (pos < pL)
          ? *((const device uint4*)(PVp + (long)pos * pv_strides[2]) + c8)
          : *((const device uint4*)(Vp + (long)(pos - pL) * v_strides[2]) + c8);
#else
      w = *((const device uint4*)(Vp + (long)pos * v_strides[2]) + c8);
#endif
    }
    *((threadgroup uint4*)(Vs + r * LDV) + c8) = w;
#endif
  }

  float new_max = max_score;
  for (int kt = 0; kt < KT; ++kt) new_max = metal::max(new_max, msv_row_max(Sfrag[kt]));
  float rowsum = 0.0f;
  for (int kt = 0; kt < KT; ++kt) {
    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    rowsum += msv_row_sum(Sfrag[kt]);
  }
  const float factor = metal::exp2(max_score - new_max);
  max_score = new_max;
  sum_score = sum_score * factor + rowsum;
  for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;

  // Paired, a key this simdgroup's query did not select adds exactly nothing, even where its value row (staged for
  // the other query) is not finite: zero times infinity would be NaN.
  bool vrow[KT];
  for (int kt = 0; kt < KT; ++kt) vrow[kt] = !PAIR || key_vis(t0 + kt * 8 + sm);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int id = 0; id < BD / 8; ++id) {
    const int vbase = Vs_off + id * 8;
    for (int kt = 0; kt < KT; ++kt) {
      float2 vf = float2(float(Vs[vbase + kt * 8 * LDV]), float(Vs[vbase + kt * 8 * LDV + 1]));
      if (!vrow[kt]) vf = float2(0.0f);
      msv_mma(Ofrag[id], Sfrag[kt], vf);
    }
  }
}

if (row_ok) {
  const float inv = 1.0f / sum_score;
  device T* Optr = out + (((long)bb * Hq + (hk * gqa + row)) * (long)qL + (long)s) * BD + sn;
  for (int id = 0; id < BD / 8; ++id) {
    Optr[id * 8] = T(Ofrag[id].x * inv);
    Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
  }
}