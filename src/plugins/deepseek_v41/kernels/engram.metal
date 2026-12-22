#pragma clang fp contract(off)
const uint t = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
const int TG = threads_per_threadgroup.x, j = threadgroup_position_in_grid.y, l = threadgroup_position_in_grid.z;
const int HC = qk_shape[0], D = qk_shape[1];
const size_t xo = (size_t(l) * HC + j) * D, ko = size_t(l) * (HC + 1) * D + size_t(j) * D, vo = size_t(l) * (HC + 1) * D + size_t(HC) * D;
using KElem = metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(kv[0])>>>;
threadgroup float part[3][32];
threadgroup float gate_s;
float sh = 0.0f, sk = 0.0f, sd = 0.0f;
const int blocks = D / (TG * 4), extra = D - blocks * TG * 4;
const bool cached = (D <= TG * 8), vec_ok = ((D & 3) == 0);
float h_buf[8];
for (int b = 0; b <= blocks; ++b) {
  const int c0 = b * TG * 4 + int(t) * 4;
  const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
  if (vec_ok && n == 4) {
    const metal::vec<OT, 4> xv = *(const device metal::vec<OT, 4>*)(x + xo + c0);
    const metal::vec<KElem, 4> kv4 = *(const device metal::vec<KElem, 4>*)(kv + ko + c0);
    const float4 qv = *(const device float4*)(qk + size_t(j) * D + c0);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
      const float hv = float(xv[i]), kk = float(kv4[i]);
      if (cached) h_buf[b * 4 + i] = hv;
      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qv[i];
      const float p = hq * kk;
      sh = h2 + sh;
      sk = k2 + sk;
      sd = p + sd;
    }
  } else {
    for (int i = 0; i < n; ++i) {
      const float hv = float(x[xo + c0 + i]), kk = float(kv[ko + c0 + i]);
      if (cached) h_buf[b * 4 + i] = hv;
      const float h2 = hv * hv, k2 = kk * kk, hq = hv * qk[size_t(j) * D + c0 + i];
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
  const float mg = metal::precise::sqrt((as_type<uint>(ad) & 0x7fffffffu) > 0x7f800000u || ad > 1e-6f ? ad : 1e-6f);
  const float s = dot < 0.0f ? -mg : mg;
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(s)));
  gate_s = s < 0.0f ? y : 1.0f - y;
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);
const float g = gate_s;
if (cached) {
  for (int b = 0; b <= blocks; ++b) {
    const int c0 = b * TG * 4 + int(t) * 4;
    const int n = b < blocks ? 4 : metal::clamp(extra - int(t) * 4, 0, 4);
    if (vec_ok && n == 4) {
      const metal::vec<KElem, 4> vv = *(const device metal::vec<KElem, 4>*)(kv + vo + c0);
      metal::vec<OT, 4> ov;
      #pragma clang loop unroll(full)
      for (int i = 0; i < 4; ++i) ov[i] = OT(h_buf[b * 4 + i] + g * float(vv[i]));
      *(device metal::vec<OT, 4>*)(out + xo + c0) = ov;
    } else {
      for (int i = 0; i < n; ++i) {
        const float gv = g * float(kv[vo + c0 + i]);
        out[xo + c0 + i] = OT(h_buf[b * 4 + i] + gv);
      }
    }
  }
} else {
  for (int c = t; c < D; c += TG) {
    const float gv = g * float(kv[vo + c]);
    out[xo + c] = OT(float(x[xo + c]) + gv);
  }
}