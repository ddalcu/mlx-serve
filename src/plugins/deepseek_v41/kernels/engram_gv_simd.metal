#pragma clang fp contract(off)
const uint t = thread_position_in_threadgroup.x;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const int TG = int(threads_per_threadgroup.x);
const int j = int(threadgroup_position_in_grid.y);
const int l = int(threadgroup_position_in_grid.z);
const int HC = params[0];
const int D = params[1];
const size_t g_stride = size_t(2 * HC + D);
const size_t xo = (size_t(l) * size_t(HC) + size_t(j)) * size_t(D);
const size_t ko = size_t(l) * size_t(HC + 1) * size_t(D) + size_t(j) * size_t(D);
const size_t vo = size_t(l) * size_t(HC + 1) * size_t(D) + size_t(HC) * size_t(D);

threadgroup float part[3][32];
float sh = 0.0f, sk = 0.0f, sd = 0.0f;
const int blocks = D / (TG * 4);
const int extra = D - blocks * TG * 4;
const bool vec_ok = ((D & 3) == 0);
for (int b = 0; b <= blocks; ++b) {
  const int c0 = b * TG * 4 + int(t) * 4;
  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
  if (vec_ok && n == 4) {
    const metal::vec<bfloat, 4> xv = *(const device metal::vec<bfloat, 4>*)(x + xo + c0);
    const metal::vec<bfloat, 4> kv4 = *(const device metal::vec<bfloat, 4>*)(kv + ko + c0);
    const float4 qv = *(const device float4*)(qk + size_t(j) * size_t(D) + c0);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const float hv = float(xv[i]), kk = float(kv4[i]);
      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qv[i];
      const float p = hq * kk;
      sh = h2 + sh;
      sk = k2 + sk;
      sd = p + sd;
    }
  } else {
    for (int i = 0; i < n; ++i) {
      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * size_t(D) + c0 + i];
      const float p = hq * kk;
      sh = h2 + sh;
      sk = k2 + sk;
      sd = p + sd;
    }
  }
}
if (TG > 1) {
  sh = metal::simd_sum(sh);
  sk = metal::simd_sum(sk);
  sd = metal::simd_sum(sd);
}
if (TG > 32) {
  if (lane == 0) { part[0][sg] = sh; part[1][sg] = sk; part[2][sg] = sd; }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  const bool own = int(t) < TG / 32;
  sh = metal::simd_sum(own ? part[0][t] : 0.0f);
  sk = metal::simd_sum(own ? part[1][t] : 0.0f);
  sd = metal::simd_sum(own ? part[2][t] : 0.0f);
}
if (t == 0) {
  const float mh = sh * cst[0], mk = sk * cst[0];
  const float eh = mh + cst[1], ek = mk + cst[1];
  const float rh = metal::precise::rsqrt(eh), rk = metal::precise::rsqrt(ek);
  const float rr = rh * rk;
  const float d1 = sd * rr;
  const float dot = d1 * cst[2];
  const float ad = metal::abs(dot);
  const float mg = metal::precise::sqrt(metal::isnan(ad) || ad > 1e-6f ? ad : 1e-6f);
  const float s = dot < 0.0f ? -mg : mg;
  const float y_sig = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
  const float g_val = s < 0.0f ? y_sig : 1.0f - y_sig;
  ((device float*)(gv + size_t(l) * g_stride))[j] = g_val;
}
if (j == 0) {
  device bfloat* v_dst = gv + size_t(l) * g_stride + size_t(2 * HC);
  const device bfloat* v_src = kv + vo;
  if (vec_ok) {
    const int d4 = D >> 2;
    for (int idx4 = int(t); idx4 < d4; idx4 += TG) {
      const int c0 = idx4 << 2;
      *(device metal::vec<bfloat, 4>*)(v_dst + c0) = *(const device metal::vec<bfloat, 4>*)(v_src + c0);
    }
  } else {
    for (int c = int(t); c < D; c += TG) v_dst[c] = v_src[c];
  }
}
