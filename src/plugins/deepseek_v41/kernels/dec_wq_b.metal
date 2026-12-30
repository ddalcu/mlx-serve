constexpr int K = 1280, D = 512, IHD = 128, NT = SGS * 32, PI = 16 / SGS, RQ = SGS * 2, UI = NI / 32, UQ = NQ / RQ;
const uint tg = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
const uint h = lane >> 4, j = lane & 15;
threadgroup ushort4 xs[R * 320]; // bf16 bits: half the bytes, so two threadgroups fit a core at R = 6
threadgroup float ps[R * SGS];
threadgroup float t_s[16];

// Each thread copies a pair of unchanged channels. The KV groups below
// overwrite the new slots directly, even when the update wraps.
if constexpr (CAP > 0) {
  for (uint i = tg; i < CAP - R; i += G) {
    const uint slot = (uint(pos[0]) + R + i) % uint(metal::max(1, int(CAP)));
    const uint offset = slot * (D / 2) + tid;
    ((device uint*)kv_row)[offset] = ((const device uint*)prev_kv)[offset];
  }
}

// The last threadgroup takes the hc split, the ones before it the window rows; then each walks its units.
const int kv_l = int(G) - 2 - int(tg);
if (int(tg) == G - 1) {
  // One simdgroup a row, lane a * HC + b holding comb[a][b].
  constexpr int MIX = (2 + HC) * HC;
  const float e = eps[1];
  for (int l = int(sg); l < R; l += SGS) {
    const device float* zr = z + l * MIX;
    if (lane < HC) {
      pre[l * HC + lane] = 1.0f / (1.0f + metal::exp(-zr[lane])) + e;
      post[l * HC + lane] = 2.0f / (1.0f + metal::exp(-zr[HC + lane]));
    }
    const bool act = lane < HC * HC;
    const ushort a = act ? lane / HC : 0, b = act ? lane % HC : 0;
    float v = zr[2 * HC + a * HC + b];
    float mx = metal::simd_shuffle(v, a * HC);
    for (ushort k = 1; k < HC; ++k) mx = metal::max(mx, metal::simd_shuffle(v, a * HC + k));
    v = metal::exp(v - mx);
    float sm = 0.0f;
    for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, a * HC + k);
    v = v / sm + e;
    for (int t = 0; t < 2 * ITERS - 1; ++t) {
      const bool rows = t % 2 == 1;
      sm = 0.0f;
      for (ushort k = 0; k < HC; ++k) sm += metal::simd_shuffle(v, rows ? a * HC + k : k * HC + b);
      v = v / (sm + e);
    }
    if (act) comb[l * HC * HC + lane] = v;
  }
} else if (kv_l >= 0 && kv_l < R) {
  // Rms norm, tail rope, fp8 round trip; block b of 32 elements to simdgroup b % SGS.
  constexpr int NB = 16 / SGS;
  const device T* xr = kv + kv_l * D;
  float xv[NB];
  for (int i = 0; i < NB; ++i) {
    const int b = int(sg) + i * SGS;
    xv[i] = float(xr[32 * b + lane]);
    const float ss = metal::simd_sum(xv[i] * xv[i]);
    if (lane == 0) t_s[b] = ss;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (int g = 0; g < 16; ++g) tot += t_s[g];
  const float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
  for (int i = 0; i < NB; ++i) {
    const int d = 32 * (int(sg) + i * SGS) + int(lane);
    float r = float(kvn[d] * T(xv[i] * inv));
    if (d >= D - RD) {
      const float o = metal::simd_shuffle_xor(r, 1);
      const bool even = (d & 1) == 0;
      const float x1 = even ? r : o, x2 = even ? o : r;
      const float theta = float(pos[kv_l]) * (1.0f / periods[(d - (D - RD)) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      r = float(T(even ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    }
    const float scale = dsv41_pow2ceil(metal::max(metal::simd_max(metal::abs(r)), 1e-4f) * (1.0f / 448.0f));
    r = dsv41_fp8_roundtrip(metal::clamp(r / scale, -448.0f, 448.0f)) * scale;
    const int slot = CAP > 0 ? pos[kv_l] % metal::max(1, int(CAP)) : kv_l;
    kv_row[slot * D + d] = T(r);
  }
}

// qr = rms(qa, q_norm) of the R rows into xs (each value a bf16 already): a thread takes 8 consecutive k of each row.
float inv[R];
for (int r = 0; r < R; ++r) {
  float ss = 0.0f;
  for (int v = int(tid); v < K / 8; v += NT) {
    const uint4 b = ((const device uint4*)(qa + r * K))[v];
    const uint bw[4] = {b.x, b.y, b.z, b.w};
    for (int i = 0; i < 4; ++i) {
      const float lo = as_type<float>(bw[i] << 16), hi = as_type<float>(bw[i] & 0xFFFF0000u);
      ss += lo * lo;
      ss += hi * hi;
    }
  }
  ss = metal::simd_sum(ss);
  if (lane == 0) ps[r * SGS + sg] = ss;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
for (int r = 0; r < R; ++r) {
  float tot = 0.0f;
  for (int g = 0; g < SGS; ++g) tot += ps[r * SGS + g];
  inv[r] = metal::precise::rsqrt(tot / float(K) + eps[0]);
}
for (int v = int(tid); v < K / 8; v += NT) {
  const uint4 nb = ((const device uint4*)qn)[v];
  const uint nw[4] = {nb.x, nb.y, nb.z, nb.w};
  const int s = v / 32, u = v & 1, jj = (v & 31) >> 1;
  for (int r = 0; r < R; ++r) {
    const uint4 b = ((const device uint4*)(qa + r * K))[v];
    const uint bw[4] = {b.x, b.y, b.z, b.w};
    float y[8];
    for (int i = 0; i < 4; ++i) {
      y[2 * i] = float(T(as_type<float>(nw[i] << 16) * float(T(as_type<float>(bw[i] << 16) * inv[r]))));
      y[2 * i + 1] = float(T(as_type<float>(nw[i] & 0xFFFF0000u) * float(T(as_type<float>(bw[i] & 0xFFFF0000u) * inv[r]))));
    }
    threadgroup ushort4* xd = xs + (NAX ? r * (K / 4) + 2 * v : ((r * 5 + s) * 4 + 2 * u) * 16 + jj);
    xd[0] = ushort4(dsv41_wqb_bf(y[0]), dsv41_wqb_bf(y[1]), dsv41_wqb_bf(y[2]), dsv41_wqb_bf(y[3]));
    xd[NAX ? 1 : 16] = ushort4(dsv41_wqb_bf(y[4]), dsv41_wqb_bf(y[5]), dsv41_wqb_bf(y[6]), dsv41_wqb_bf(y[7]));
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

if constexpr (NAX) {
  threadgroup float partial[SGS / 2 * R * 32];
  // A pair of simdgroups owns one 32-channel block, including the indexer's full fp4 scale group.
  const short fm = short(((lane >> 2) & 4) | ((lane >> 1) & 3));
  const short f4 = short(((lane >> 2) & 2) | (lane & 1));
  const bool live = fm < R;
  // Adjacent simdgroups alternate 64-wide K chunks of the same 32 outputs.
  constexpr int SPLIT = 2, WIDTH = SGS / SPLIT;
  for (uint start = tg * WIDTH; start < (NI + NQ) / 32; start += G * WIDTH) {
    const uint tile = start + sg / SPLIT;
    const uint chunk = sg % SPLIT;
    const bool idx = tile < UI;
    const uint col = (idx ? tile : tile - UI) * 32;
    float acc[16] = {};
    const threadgroup bfloat* xr = (const threadgroup bfloat*)xs + (live ? fm : 0) * K;
    const uint k0 = f4 * 16 + chunk * 64;
    if (idx && IBITS != 0) {
      dsv41_nax_affine<IBITS, IGS, K, SPLIT, R>(acc, w_i, (const device bfloat*)s_i, b_i, xr, col + fm, k0, live, ushort(lane));
    } else if (!idx && BITS != 0) {
      dsv41_nax_affine<BITS, GS, K, SPLIT, R>(acc, w_q, (const device bfloat*)s_q, b_q, xr, col + fm, k0, live, ushort(lane));
    } else {
      dsv41_nax_rows rows;
      for (int i = 0; i < 4; ++i) {
        const uint row = col + fm + i * 8;
        rows.w[i] = (const device uint4*)(idx ? w_i : w_q) + row * (K / 16) + f4 + chunk * 4;
        rows.s[i] = (idx ? (const device uchar*)s_i : (const device uchar*)s_q) + row * (K / 32) + (f4 >> 1) + chunk * 2;
      }
      dsv41_nax_mxfp8<K / (64 * SPLIT), 4 * SPLIT, 2 * SPLIT, 8 * SPLIT, false>(acc, rows, dsv41_nax_head(rows),
          (const threadgroup uint4*)xs + (live ? fm : 0) * (K / 8) + f4 * 2 + 8 * chunk, live, ushort(lane));
    }
    if (live && chunk == 1) {
      for (int i = 0; i < 8; ++i)
        partial[(sg / SPLIT * R + fm) * 32 + f4 * 4 + (i / 4) * 16 + i % 4] = acc[i + (i / 4) * 4];
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (chunk == 0 && live)
      for (int i = 0; i < 8; ++i) acc[i + (i / 4) * 4] += partial[(sg / SPLIT * R + fm) * 32 + f4 * 4 + (i / 4) * 16 + i % 4];
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (!live || chunk != 0) continue;
    const uint hd = idx ? IHD : D;
    float vals[8];
    float amax = 0.0f;
    for (int i = 0; i < 8; i += 2) {
      const uint c = col + f4 * 4 + (i / 4) * 16 + i % 4;
      const int k = i + (i / 4) * 4;
      float a = float(T(acc[k])), b = float(T(acc[k + 1]));
      if (c % hd >= hd - RD) {
        const float theta = float(pos[fm]) * (1.0f / (idx ? periods_i : periods)[(c % hd - (hd - RD)) / 2]);
        const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
        const float u = a * cs - b * sn;
        b = float(T(a * sn + b * cs));
        a = float(T(u));
      }
      if (idx) {
        vals[i] = a;
        vals[i + 1] = b;
        amax = metal::max(amax, metal::max(metal::abs(a), metal::abs(b)));
      } else {
        q[fm * NQ + c] = T(a);
        q[fm * NQ + c + 1] = T(b);
      }
    }
    if (idx) {
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, 1));
      amax = metal::max(amax, metal::simd_shuffle_xor(amax, 8));
      const float scale = dsv41_pow2ceil(metal::max(amax, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f));
      for (int i = 0; i < 8; ++i) {
        const uint c = col + f4 * 4 + (i / 4) * 16 + i % 4;
        q_idx[fm * NI + c] = float(T(dsv41_e2m1(metal::clamp(vals[i] / scale, -6.0f, 6.0f)) * scale));
      }
    }
  }
  return;
}

// The units, indexer rows first: unit i of this threadgroup is i = tg, tg + G, ...
if constexpr (UI > 0) {
  for (int i = int(tg); i < UI; i += G) {
    // The indexer's q: rope the last RD of each head, then the fp4 / 32 / ue8m0 round trip over the unit's 32 rows.
    const int n_base = i * 32 + int(sg) * 2 * PI;
    float acc[PI][R];
    if constexpr (IBITS != 0) {
      dsv41_wqb_affine<IBITS, IGS, R, PI>(w_i, (const device bfloat*)s_i, b_i, xs, lane, n_base, acc);
#if DSV41_SIMD_MAT
    } else if constexpr (R <= 2) {
      dsv41_wqb_stream_dots<R, PI>((const device uint4*)w_i + n_base * 80, (const device uchar*)s_i + n_base * 40, xs, lane, acc);
#endif
    } else {
      dsv41_wqb_w<PI> wi;
      dsv41_wqb_load<PI>(wi, (const device uint4*)w_i + n_base * 80, (const device uchar*)s_i + n_base * 40, lane);
      dsv41_wqb_dots<R, PI>(wi, xs, lane, acc);
    }
    float vals[PI];
    float amax = 0.0f;
    for (int p = 0; p < PI; ++p) {
      float vr = 0.0f;
      for (int r = 0; r < R; ++r) {
        const float t = float(T(dsv41_wqb_sum16(acc[p][r])));
        if (int(j) == r) vr = t;
      }
      const int c = (n_base + 2 * p) % IHD;
      if (c >= IHD - RD) {
        const float o = metal::simd_shuffle_xor(vr, 16);
        const float theta = float(pos[metal::min(int(j), R - 1)]) * (1.0f / periods_i[(c - (IHD - RD)) / 2]);
        const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
        const float x1 = h == 0 ? vr : o, x2 = h == 0 ? o : vr;
        vr = float(T(h == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
      }
      vals[p] = vr;
      amax = metal::max(amax, metal::abs(vr));
    }
    amax = metal::max(amax, metal::simd_shuffle_xor(amax, 16));
    if (lane < R) ps[lane * SGS + sg] = amax;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    float blk = 0.0f;
    for (int g = 0; g < SGS; ++g) blk = metal::max(blk, ps[metal::min(int(j), R - 1) * SGS + g]);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float scale = dsv41_pow2ceil(metal::max(blk, 6.0f * 1.17549435e-38f) * (1.0f / 6.0f));
    for (int p = 0; p < PI; ++p) {
      const float qv = dsv41_e2m1(metal::clamp(vals[p] / scale, -6.0f, 6.0f)) * scale;
      if (int(j) < R) q_idx[int(j) * NI + n_base + 2 * p + int(h)] = float(T(qv));
    }
  }
}

// wq_b: rope the last RD of each head; non-NAX drops double-buffered prefetch to halve live registers.
const int i_q = int(tg) >= UI ? int(tg) : int(tg) + ((UI - int(tg) + int(G) - 1) / int(G)) * int(G);
if (i_q < UI + UQ) {
#if DSV41_SIMD_MAT
  for (int i = i_q; i < UI + UQ; i += G) {
    const int n_base = (i - UI) * RQ + int(sg) * 2;
    float acc[1][R];
    if constexpr (BITS != 0) {
      dsv41_wqb_affine<BITS, GS, R, 1>(w_q, (const device bfloat*)s_q, b_q, xs, lane, n_base, acc);
    } else if constexpr (R <= 2) {
      dsv41_wqb_stream_dots<R, 1>((const device uint4*)w_q + n_base * 80, (const device uchar*)s_q + n_base * 40, xs, lane, acc);
    } else {
      dsv41_wqb_w<1> wq;
      dsv41_wqb_load<1>(wq, (const device uint4*)w_q + n_base * 80, (const device uchar*)s_q + n_base * 40, lane);
      dsv41_wqb_dots<R, 1>(wq, xs, lane, acc);
    }
    float vr = 0.0f;
    for (int r = 0; r < R; ++r) {
      const float t = float(T(dsv41_wqb_sum16(acc[0][r])));
      if (int(j) == r) vr = t;
    }
    const int c = n_base % D;
    if (c >= D - RD) {
      const float o = metal::simd_shuffle_xor(vr, 16);
      const float theta = float(pos[metal::min(int(j), R - 1)]) * (1.0f / periods[(c - (D - RD)) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      const float x1 = h == 0 ? vr : o, x2 = h == 0 ? o : vr;
      vr = float(T(h == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    }
    if (int(j) < R) q[int(j) * NQ + n_base + int(h)] = T(vr);
  }
#else
  dsv41_wqb_w<1> wq;
  const int n_first = (i_q - UI) * RQ + int(sg) * 2;
  if constexpr (BITS == 0) dsv41_wqb_load<1>(wq, (const device uint4*)w_q + n_first * 80, (const device uchar*)s_q + n_first * 40, lane);
  for (int i = i_q; i < UI + UQ; i += G) {
    const int n_base = (i - UI) * RQ + int(sg) * 2;
    dsv41_wqb_w<1> nx;
    const bool more = i + int(G) < UI + UQ;
    if (BITS == 0 && more) {
      const int n_next = n_base + int(G) * RQ;
      dsv41_wqb_load<1>(nx, (const device uint4*)w_q + n_next * 80, (const device uchar*)s_q + n_next * 40, lane);
    }
    float acc[1][R];
    if constexpr (BITS != 0) {
      dsv41_wqb_affine<BITS, GS, R, 1>(w_q, (const device bfloat*)s_q, b_q, xs, lane, n_base, acc);
    } else {
      dsv41_wqb_dots<R, 1>(wq, xs, lane, acc);
    }
    float vr = 0.0f;
    for (int r = 0; r < R; ++r) {
      const float t = float(T(dsv41_wqb_sum16(acc[0][r])));
      if (int(j) == r) vr = t;
    }
    const int c = n_base % D;
    if (c >= D - RD) {
      const float o = metal::simd_shuffle_xor(vr, 16);
      const float theta = float(pos[metal::min(int(j), R - 1)]) * (1.0f / periods[(c - (D - RD)) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      const float x1 = h == 0 ? vr : o, x2 = h == 0 ? o : vr;
      vr = float(T(h == 0 ? x1 * cs - x2 * sn : x1 * sn + x2 * cs));
    }
    if (int(j) < R) q[int(j) * NQ + n_base + int(h)] = T(vr);
    if (BITS == 0 && more) wq = nx;
  }
#endif
}
