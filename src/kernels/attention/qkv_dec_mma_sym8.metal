#define UNR _Pragma("clang loop unroll(full)")
constexpr int NHT = (GQA + 7) / 8;
constexpr int NDK = DK / 8;
constexpr int NDV = DV / 8;
constexpr int NSG = 4;
constexpr int QTG = NHT * 8 * DK;
constexpr int TGF = QTG > 8 * DV ? QTG : 8 * DV;
const uint tid = thread_position_in_threadgroup.x;
const ushort lane = ushort(tid % 32);
const uint sg = tid / 32;
const uint hkv = threadgroup_position_in_grid.y;
const uint split = threadgroup_position_in_grid.z;
const uint nsplit = threadgroups_per_grid.z;
const int Tk = tk[0];
const float scale = scl[0];

// Each simdgroup owns one contiguous span of whole 8-row tiles; a threadgroup's four spans are contiguous.
const int per = ((Tk + int(nsplit * NSG) - 1) / int(nsplit * NSG) + 7) / 8 * 8;
const int s0 = int(split * NSG + sg) * per;
const int s1 = min(Tk, s0 + per);

// Simdgroup-matrix lane layout: this lane holds (row fm, cols fn and fn + 1) of each 8x8 tile.
const ushort qid = lane / 4;
const ushort fm = (qid & 4) + ((lane / 2) % 4);
const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;

threadgroup float tg[TGF];
threadgroup float ml_tg[2 * NSG * NHT * 8];
for (int i = int(tid); i < QTG; i += NSG * 32) {
  const int head = i / DK, e = i % DK;
  tg[i] = head < GQA ? float(q[((size_t)hkv * (size_t)GQA + (size_t)head) * (size_t)q_strides[1] + (size_t)e]) * scale : 0.0f;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

simdgroup_float8x8 O[NHT][NDV];
float m[NHT], mt[NHT], l[NHT];
UNR for (int h = 0; h < NHT; ++h) {
  m[h] = -1e30f; mt[h] = -1e30f; l[h] = 0.0f;
  UNR for (int j = 0; j < NDV; ++j) O[h][j] = simdgroup_float8x8(0.0f);
}

const device uint* kqh = kq + (size_t)hkv * (size_t)kq_strides[1];
const device half* ksh = ksc + (size_t)hkv * (size_t)ksc_strides[1];
const device uint* vqh = vq + (size_t)hkv * (size_t)vq_strides[1];
const device half* vsh = vsc + (size_t)hkv * (size_t)vsc_strides[1];
const size_t kqs = (size_t)kq_strides[2], kss = (size_t)ksc_strides[2];
const size_t vqs = (size_t)vq_strides[2], vss = (size_t)vsc_strides[2];

for (int t0 = s0; t0 < s1; t0 += 8) {
  // S^T = Q . K^T: K^T's lane elements are (dim fm, rows fn and fn + 1).
  const int ra = t0 + fn, rb = ra + 1;
  const bool a_ok = ra < s1, b_ok = rb < s1;
  const size_t rka = (size_t)min(ra, Tk - 1), rkb = (size_t)min(rb, Tk - 1);
  simdgroup_float8x8 S[NHT];
  UNR for (int h = 0; h < NHT; ++h) S[h] = simdgroup_float8x8(0.0f);
  {
    const device uint* ka = kqh + rka * kqs;
    const device uint* kb = kqh + rkb * kqs;
    float ksa[DK / GS], ksb[DK / GS];
    UNR for (int g = 0; g < DK / GS; ++g) {
      const float sa = float(ksh[rka * kss + (size_t)g]);
      const float sb = float(ksh[rkb * kss + (size_t)g]);
      ksa[g] = metal::isfinite(sa) ? sa : 0.0f;
      ksb[g] = metal::isfinite(sb) ? sb : 0.0f;
    }
    const int bi = fm & 3;
    UNR for (int j = 0; j < NDK; ++j) {
      const int widx = 2 * j + (fm >> 2);
      const int g = (8 * j) / GS;
      const char4 qa4 = as_type<char4>(ka[widx]);
      const char4 qb4 = as_type<char4>(kb[widx]);
      simdgroup_float8x8 kt;
      kt.thread_elements()[0] = float(qa4[bi]) * ksa[g];
      kt.thread_elements()[1] = float(qb4[bi]) * ksb[g];
      UNR for (int h = 0; h < NHT; ++h) {
        simdgroup_float8x8 qa;
        simdgroup_load(qa, tg + 8 * h * DK + 8 * j, DK);
        simdgroup_multiply_accumulate(S[h], qa, kt, S[h]);
      }
    }
  }
  simdgroup_float8x8 P[NHT];
  UNR for (int h = 0; h < NHT; ++h) {
    float x0 = S[h].thread_elements()[0], x1 = S[h].thread_elements()[1];
    if constexpr (HAS_MASK != 0) {
      const int head = fm + 8 * h;
      const bool hv = (HAS_MASK != 2 && HAS_MASK != 4) || head < GQA;
      const size_t mr = (HAS_MASK == 2 || HAS_MASK == 4) ? ((size_t)hkv * (size_t)GQA + (size_t)head) * (size_t)Tk : 0;
      if constexpr (HAS_MASK == 1 || HAS_MASK == 2) {
        x0 += (a_ok && hv) ? float(msk[mr + (size_t)ra]) : 0.0f;
        x1 += (b_ok && hv) ? float(msk[mr + (size_t)rb]) : 0.0f;
      } else {
        if (a_ok && hv && !bool(msk[mr + (size_t)ra])) x0 = -INFINITY;
        if (b_ok && hv && !bool(msk[mr + (size_t)rb])) x1 = -INFINITY;
      }
    }
    x0 = a_ok ? x0 : -INFINITY; x1 = b_ok ? x1 : -INFINITY;
    float mx = max(x0, x1);
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 8));
    mt[h] = max(mt[h], mx);
    if (simd_any(mx > m[h] + 8.0f)) {
      const float mn = max(m[h], mx);
      const float c = metal::exp(m[h] - mn);
      l[h] *= c; m[h] = mn;
      UNR for (int j = 0; j < NDV; ++j) { O[h][j].thread_elements()[0] *= c; O[h][j].thread_elements()[1] *= c; }
    }
    const float p0 = metal::exp(x0 - m[h]), p1 = metal::exp(x1 - m[h]);
    float ps = p0 + p1;
    ps += simd_shuffle_xor(ps, 1);
    ps += simd_shuffle_xor(ps, 8);
    l[h] += ps;
    P[h].thread_elements()[0] = p0; P[h].thread_elements()[1] = p1;
  }
  {
    // O += P . V: V's lane elements are (row fm, dims fn and fn + 1).
    const int rv = t0 + fm;
    const size_t rvc = (size_t)min(rv, Tk - 1);
    const bool rv_ok = rv < s1;
    const device uint* vp = vqh + rvc * vqs;
    float svs[DV / GS];
    UNR for (int g = 0; g < DV / GS; ++g) {
      const float sv = rv_ok ? float(vsh[rvc * vss + (size_t)g]) : 0.0f;
      svs[g] = metal::isfinite(sv) ? sv : 0.0f;
    }
    const int bi = fn & 3;
    UNR for (int j = 0; j < NDV; ++j) {
      const int widx = 2 * j + (fn >> 2);
      const int g = (8 * j) / GS;
      const char4 v4 = as_type<char4>(vp[widx]);
      simdgroup_float8x8 vt;
      vt.thread_elements()[0] = float(v4[bi]) * svs[g];
      vt.thread_elements()[1] = float(v4[bi + 1]) * svs[g];
      UNR for (int h = 0; h < NHT; ++h) simdgroup_multiply_accumulate(O[h][j], P[h], vt, O[h][j]);
    }
  }
}

// Combine the four simdgroup spans at the threadgroup's true max.
if (fn == 0 && (lane & 8) == 0) {
  UNR for (int h = 0; h < NHT; ++h) { ml_tg[(sg * NHT + h) * 8 + fm] = mt[h]; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
float M[NHT], L[NHT];
UNR for (int h = 0; h < NHT; ++h) {
  float mm = -1e30f;
  UNR for (int k = 0; k < NSG; ++k) mm = max(mm, ml_tg[(k * NHT + h) * 8 + fm]);
  M[h] = mm;
  const float c = metal::exp(m[h] - mm);
  l[h] *= c;
  UNR for (int j = 0; j < NDV; ++j) { O[h][j].thread_elements()[0] *= c; O[h][j].thread_elements()[1] *= c; }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (fn == 0 && (lane & 8) == 0) {
  UNR for (int h = 0; h < NHT; ++h) ml_tg[((NSG + sg) * NHT + h) * 8 + fm] = l[h];
}
threadgroup_barrier(mem_flags::mem_threadgroup);
UNR for (int h = 0; h < NHT; ++h) {
  float ll = 0.0f;
  UNR for (int k = 0; k < NSG; ++k) ll += ml_tg[((NSG + k) * NHT + h) * 8 + fm];
  L[h] = ll;
  for (uint k = 1; k < NSG; ++k) {
    if (sg == k) { UNR for (int j = 0; j < NDV; ++j) simdgroup_store(O[h][j], tg + 8 * j, DV); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      UNR for (int j = 0; j < NDV; ++j) {
        simdgroup_float8x8 t;
        simdgroup_load(t, tg + 8 * j, DV);
        O[h][j].thread_elements()[0] += t.thread_elements()[0];
        O[h][j].thread_elements()[1] += t.thread_elements()[1];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
if (sg == 0) {
  UNR for (int h = 0; h < NHT; ++h) {
    const int head = fm + 8 * h;
    if (head < GQA) {
      const size_t slot = ((size_t)hkv * (size_t)GQA + (size_t)head) * (size_t)nsplit + (size_t)split;
      if (fn == 0) { m_out[slot] = M[h]; l_out[slot] = L[h]; }
      UNR for (int j = 0; j < NDV; ++j) {
        o_out[slot * (size_t)DV + (size_t)(8 * j + fn)] = O[h][j].thread_elements()[0];
        o_out[slot * (size_t)DV + (size_t)(8 * j + fn + 1)] = O[h][j].thread_elements()[1];
      }
    }
  }
}
