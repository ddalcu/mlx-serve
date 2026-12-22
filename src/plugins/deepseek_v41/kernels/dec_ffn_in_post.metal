// Each mix group streams the four residual channels, each router group four experts.
// The last group of each kind reduces its own partials. Use device atomics for
// cross-core reads since plain loads can see stale L1 data.
constexpr int MIX = (2 + HC) * HC;
constexpr int PL = MIX + 1;
constexpr int NCH = D / 8;
constexpr int W = D / P;
constexpr int NRT = G * ((R + RG - 1) / RG);
constexpr int T1 = (NAX ? 1 : P + 1) * R * PL;
constexpr int TGM = T1 > RG * 40 ? T1 : RG * 40;
const int tg = int(threadgroup_position_in_grid.x);
const int tid = int(thread_index_in_threadgroup);
const uint lane = thread_index_in_simdgroup;
const int sg = int(simdgroup_index_in_threadgroup);
threadgroup float tgm[TGM];
threadgroup bool last;
device atomic_float* partsa = (device atomic_float*)parts;
device atomic_float* scorea = (device atomic_float*)logits;
const bool is_mix = tg < P;

if (is_mix) {
  const int d = tg * W + 4 * int(lane);
  const int m0 = sg * (MIX / 8);
  float dd[R][3] = {}, ss[R] = {};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < HC; ++i) {
    float4 f[3];
    for (int a = 0; a < 3; ++a) f[a] = *(const device float4*)(fn + (size_t)(m0 + a) * (HC * D) + i * D + d);
    for (int r = 0; r < R; ++r) {
      const uint2 xv = *(const device uint2*)(x1 + (r * HC + i) * D + d);
      const float4 v = float4(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xffff0000u), as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xffff0000u));
      for (int k = 0; k < 4; ++k) {
        ss[r] = metal::fma(v[k], v[k], ss[r]);
        for (int a = 0; a < 3; ++a) dd[r][a] = metal::fma(v[k], f[a][k], dd[r][a]);
      }
    }
  }
  for (int r = 0; r < R; ++r) {
    const int off = (r * P + tg) * PL;
    for (int a = 0; a < 3; ++a) {
      const float v = metal::simd_sum(dd[r][a]);
      if (lane == 0) atomic_store_explicit(partsa + off + m0 + a, v, metal::memory_order_relaxed);
    }
    const float v = metal::simd_sum(ss[r]);
    if (sg == 0 && lane == 0) atomic_store_explicit(partsa + off + MIX, v, metal::memory_order_relaxed);
  }
} else {
  threadgroup float* red = tgm;
  const int rt = tg - P;
  const int gi = rt % G;
  const int r0 = (rt / G) * RG;
  const int e0 = gi * 4;
  // Stream a single chunk of four gate rows after the RMS reduction.
  float acc[RG][4] = {};
  float ss[RG] = {};
  #pragma clang loop unroll(disable)
  for (int j = 0; j < 3; ++j) {
    const int q = tid + 256 * j;
    if (q < NCH) for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
      const uint4 h = ((const device uint4*)(hv + (size_t)(r0 + rr) * D))[q];
      const uint wd[4] = {h.x, h.y, h.z, h.w};
      for (int i = 0; i < 4; ++i) {
        const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
        ss[rr] = metal::fma(a, a, ss[rr]);
        ss[rr] = metal::fma(b, b, ss[rr]);
      }
    }
  }
  for (int rr = 0; rr < RG; ++rr) {
    const float t = metal::simd_sum(ss[rr]);
    if (lane == 0) red[sg * RG + rr] = t;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float inv[RG];
  for (int rr = 0; rr < RG; ++rr) {
    float tot = 0.0f;
    for (int g = 0; g < 8; ++g) tot += red[g * RG + rr];
    inv[rr] = metal::precise::rsqrt(tot / float(D) + eps[0]);
  }
  #pragma clang loop unroll(disable)
  for (int j = 0; j < 3; ++j) {
    const int q = tid + 256 * j;
    if (q < NCH) {
      const uint4 wq = ((const device uint4*)w)[q];
      const uint wn[4] = {wq.x, wq.y, wq.z, wq.w};
      uint4 gw[4];
      for (int jx = 0; jx < 4; ++jx) gw[jx] = e0 + jx < E ? ((const device uint4*)(gate_w + (size_t)(e0 + jx) * D))[q] : uint4(0u);
      for (int rr = 0; rr < RG; ++rr) if (r0 + rr < R) {
        const uint4 h = ((const device uint4*)(hv + (size_t)(r0 + rr) * D))[q];
        const uint wd[4] = {h.x, h.y, h.z, h.w};
        uint o[4];
        for (int i = 0; i < 4; ++i) {
          const float a = as_type<float>(wd[i] << 16), b = as_type<float>(wd[i] & 0xffff0000u);
          const float wa = as_type<float>(wn[i] << 16), wb = as_type<float>(wn[i] & 0xffff0000u);
          const T ha = T(wa * float(T(a * inv[rr]))), hb = T(wb * float(T(b * inv[rr])));
          o[i] = (uint(as_type<ushort>(hb)) << 16) | uint(as_type<ushort>(ha));
        }
        const uint4 ov = uint4(o[0], o[1], o[2], o[3]);
        for (int jx = 0; jx < 4; ++jx) {
          const uint4 gv = gw[jx];
          for (int i = 0; i < 4; ++i) {
            acc[rr][jx] = metal::fma(as_type<float>(o[i] << 16), as_type<float>(gv[i] << 16), acc[rr][jx]);
            acc[rr][jx] = metal::fma(as_type<float>(o[i] & 0xffff0000u), as_type<float>(gv[i] & 0xffff0000u), acc[rr][jx]);
          }
        }
        if (q % G == gi) ((device uint4*)(h2 + (size_t)(r0 + rr) * D))[q] = ov;
      }
    }
  }
  // Leave the first eight rows untouched until all simdgroups have read the norm.
  for (int rr = 0; rr < RG; ++rr) for (int j = 0; j < 4; ++j) {
    const float t = metal::simd_sum(acc[rr][j]);
    if (lane == 0) red[(sg + 2) * RG * 4 + rr * 4 + j] = t;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const int rr = tid / 4, e = e0 + tid % 4;
  if (tid < RG * 4 && r0 + rr < R && e < E) {
    float z = 0.0f;
    for (int i = 0; i < 8; ++i) z += red[(i + 2) * RG * 4 + tid];
    const float y = metal::exp(-metal::abs(z));
    const float lp = y < 1e-4f ? y * (1.0f - y * (0.5f - y / 3.0f)) : metal::log(1.0f + y);
    atomic_store_explicit(scorea + (size_t)(r0 + rr) * E + e, metal::sqrt(metal::max(z, 0.0f) + lp), metal::memory_order_relaxed);
  }
}
atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);
threadgroup_barrier(metal::mem_flags::mem_device);
if (tid == 0) {
  const uint nt = is_mix ? uint(P) : uint(NRT);
  const uint old = atomic_fetch_add_explicit((device atomic_uint*)ctr + (is_mix ? 0 : 1), 1u, metal::memory_order_relaxed);
  last = ((old + 1u) % nt) == 0u;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (!last) return;
atomic_thread_fence(metal::mem_flags::mem_device, metal::memory_order_seq_cst, metal::thread_scope_device);

if (is_mix) {
  threadgroup float* zr = tgm + (NAX ? 0 : R * P * PL);
  if constexpr (NAX) {
    // All (row, mix) pairs fit one group. Read the slices in parallel without staging them first.
    if (tid < R * PL) {
      const int r = tid / PL, m = tid % PL;
      float sum = 0.0f;
      #pragma unroll
      for (int p = 0; p < P; ++p) sum += atomic_load_explicit(partsa + (r * P + p) * PL + m, metal::memory_order_relaxed);
      zr[tid] = sum;
    }
  } else {
    for (int i = tid; i < R * P * PL; i += 256) tgm[i] = atomic_load_explicit(partsa + i, metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    // A simdgroup reduces whole (row, mix) columns over the slices: lanes stride them, then a tree.
    #pragma clang loop unroll(disable)
    for (int pair = sg; pair < R * PL; pair += 8) {
      const int r = pair / PL, m = pair % PL;
      float v = 0.0f;
      for (int p = int(lane); p < P; p += 32) v += tgm[(r * P + p) * PL + m];
      v = metal::simd_sum(v);
      if (lane == 0) zr[pair] = v;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  // The Sinkhorn split, a quad a row: lane i holds row i of the 4x4, so a row sum is in-lane and a column sum a quad_sum.
  if (sg == 0 && lane < 4 * R) {
    const int r = int(lane) / 4, i = int(lane) % 4;
    const threadgroup float* zz = zr + r * PL;
    const float inv = metal::precise::rsqrt(zz[MIX] / float(HC * D) + eps[0]);
    const float e1 = eps[1];
    pre[r * HC + i] = 1.0f / (1.0f + metal::exp(-(zz[i] * inv * scale[i] + base[i]))) + e1;
    post[r * HC + i] = 2.0f / (1.0f + metal::exp(-(zz[HC + i] * inv * scale[HC + i] + base[HC + i])));
    float v[HC];
    float mx = -INFINITY;
    for (int j = 0; j < HC; ++j) {
      const int m = 2 * HC + i * HC + j;
      v[j] = zz[m] * inv * scale[m] + base[m];
      mx = metal::max(mx, v[j]);
    }
    float sm = 0.0f;
    for (int j = 0; j < HC; ++j) {
      v[j] = metal::exp(v[j] - mx);
      sm += v[j];
    }
    for (int j = 0; j < HC; ++j) v[j] = v[j] / sm + e1;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < 2 * ITERS - 1; ++t) {
      if (t % 2 == 0) {
        for (int j = 0; j < HC; ++j) v[j] = v[j] / (metal::quad_sum(v[j]) + e1);
      } else {
        const float rs = v[0] + v[1] + v[2] + v[3];
        for (int j = 0; j < HC; ++j) v[j] = v[j] / (rs + e1);
      }
    }
    *(device float4*)(comb + (r * HC + i) * HC) = float4(v[0], v[1], v[2], v[3]);
  }
} else {
  // Keep one row's candidates local to the lanes that own them.
  if (sg < R) {
    constexpr int N = (E + 31) / 32;
    const int r = sg;
    float scores[N], keys[N];
    for (int i = 0; i < N; ++i) {
      const int ex = int(lane) + i * 32;
      const float s = ex < E ? atomic_load_explicit(scorea + r * E + ex, metal::memory_order_relaxed) : 0.0f;
      const float b = ex < E ? s + bias[ex] : -INFINITY;
      scores[i] = s;
      keys[i] = b == b ? b : -3.4e38f;
    }
    float sum = 0.0f, mine_s = 0.0f;
    int mine_e = 0;
    #pragma clang loop unroll(disable)
    for (int t = 0; t < TOPK; ++t) {
      float bv = -INFINITY, bs = 0.0f;
      int be = 0x7fffffff;
      for (int i = 0; i < N; ++i) {
        if (keys[i] > bv) {
          bv = keys[i];
          bs = scores[i];
          be = int(lane) + i * 32;
        }
      }
      const float gv = metal::simd_max(bv);
      const int pick = metal::min(metal::simd_min(bv == gv ? be : 0x7fffffff), E - 1);
      const float s = metal::simd_shuffle(bs, ushort(pick & 31));
      if (int(lane) == t) { mine_s = s; mine_e = pick; }
      for (int i = 0; i < N; ++i) if (pick == int(lane) + i * 32) keys[i] = -INFINITY;
      sum += s;
    }
    if (lane < TOPK) {
      const float div = NORM ? sum + 1e-20f : 1.0f;
      idx[r * TOPK + lane] = uint(mine_e);
      wts[r * TOPK + lane] = mine_s / div * scal[0];
    }
  }
}
