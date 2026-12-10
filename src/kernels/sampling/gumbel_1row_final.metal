// Pass 4 (1 TG) of 64-TG 1-row Gumbel-Max draw: reduces 64 TG pairs when unfiltered, ranks the <= 1024 shortlist
// for route 1, or runs exact route-2 radix descents fallback when route == 2.
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint NSG = uint(TG) / 32u;
const float inv_t = fparams[0];
const float top_p = fparams[1];
const float lmp = fparams[2];
const uint top_k = uparams[0];
const bool do_m = uparams[1] != 0u;
const bool do_k = top_k > 0u && top_k < uint(V);
const bool do_p = top_p < 1.0f;
const uint key0 = keys[0], key1 = keys[1];
if (!do_k && !do_p) {
  if (sg == 0u) {
    float v0 = tg_best_v[lane];
    uint i0_ = tg_best_i[lane];
    const float v1 = tg_best_v[lane + 32u];
    const uint i1_ = tg_best_i[lane + 32u];
    if (i1_ != 0xFFFFFFFFu && (i0_ == 0xFFFFFFFFu || v1 > v0 || (v1 == v0 && i1_ < i0_))) { v0 = v1; i0_ = i1_; }
    const float sb = metal::simd_max(i0_ != 0xFFFFFFFFu ? v0 : -INFINITY);
    const uint fi = metal::simd_min((i0_ != 0xFFFFFFFFu && v0 == sb) ? i0_ : 0xFFFFFFFFu);
    if (lane == 0u) tok[0] = (fi == 0xFFFFFFFFu) ? 0u : fi;
  }
  return;
}
const float m = row_m[0];
if (!(m > -INFINITY)) {
  if (sg == 0u && lane == 0u) tok[0] = 0u;
  return;
}
threadgroup uint pu[32][32];
threadgroup float pf[32][32];
threadgroup uint su[4];
threadgroup float sf[2];
threadgroup uint pi[32];
threadgroup uint ck[SD_CAP];
threadgroup float ce[SD_CAP];
threadgroup uint ci[SD_CAP];
const uint route = meta[0];
float best = -INFINITY;
uint bi = 0xFFFFFFFFu;
if (route == 1u) {
  const uint total = meta[2];
  const uint t = sg * 32u + lane;
  const bool have = t < total;
  if (have) {
    ck[t] = cand_k[t];
    ce[t] = cand_e[t];
    ci[t] = cand_i[t];
  }
  SD_BARRIER;
  const uint kt = have ? ck[t] : 0u;
  uint rank = 0u;
  float above = 0.0f;
  if (have) for (uint q = 0u; q < total; ++q) {
    const uint kq = ck[q];
    const bool before = kq > kt || (kq == kt && q < t);
    rank += before ? 1u : 0u;
    above += before ? ce[q] : 0.0f;
  }
  const bool ink = have && (!do_k || rank < top_k);
  float zs = 0.0f;
  if (do_p) {
    const float s = metal::simd_sum(ink ? ce[t] : 0.0f);
    if (lane == 0u) pf[2][sg] = s;
    SD_BARRIER;
    for (uint g = 0u; g < NSG; ++g) zs += pf[2][g];
    if (!do_k) for (uint g = 0u; g < 64u; ++g) zs += tg_rest[g];
  }
  if (ink && (rank == 0u || ((!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || msv_draw_unkey(kt) - m >= lmp)))) {
    best = (msv_draw_unkey(kt) - m) + msv_draw_gumbel(ci[t], key0, key1);
    bi = ci[t];
  }
} else {
  const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
  const uint i0 = (sg * 32u + lane) * STRIPE;
  const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
  const uint max_k = msv_float_key(m);
  uint max_i = 0xFFFFFFFFu;
  {
    uint li = 0xFFFFFFFFu;
    for (uint j = 0u; j < n; ++j) {
      if (msv_float_key(msv_draw_val(float(logits[i0 + j]) * inv_t)) == max_k) { li = i0 + j; break; }
    }
    const uint si = metal::simd_min(li);
    if (lane == 0u) pi[sg] = si;
    SD_BARRIER;
    for (uint g = 0u; g < NSG; ++g) max_i = metal::min(max_i, pi[g]);
    SD_BARRIER;
  }
  uint kth = 0u, tk = 0u, base_k = 0u;
  if (do_k) {
    uint above = 0u;
    for (uint r = 0u; r < 7u; ++r) {
      const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
      uint bins[32];
      for (uint d = 0u; d < nb; ++d) bins[d] = 0u;
      for (uint j = 0u; j < n; ++j) {
        const uint k = msv_float_key(msv_draw_val(float(logits[i0 + j]) * inv_t));
        if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
      }
      for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[d][sg] = c; }
      SD_BARRIER;
      if (sg == 0u) {
        uint t = 0u;
        if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[nb - 1u - lane][g];
        const uint exc = above + metal::simd_prefix_exclusive_sum(t);
        const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
        above = metal::simd_sum(lane == sel ? exc : 0u);
        const uint eq = metal::simd_sum(lane == sel ? t : 0u);
        if (lane == 0u) { su[0] = nb - 1u - sel; su[1] = above; su[2] = eq; }
      }
      SD_BARRIER;
      kth |= su[0] << shift;
    }
    tk = top_k - su[1];
    if (tk < su[2]) {
      uint c_ = 0u;
      for (uint j = 0u; j < n; ++j) if (msv_float_key(msv_draw_val(float(logits[i0 + j]) * inv_t)) == kth) c_ += 1u;
      const uint pre_ = metal::simd_prefix_exclusive_sum(c_);
      const uint tot_ = metal::simd_sum(c_);
      if (lane == 0u) pu[0][sg] = tot_;
      SD_BARRIER;
      uint b_ = pre_;
      for (uint g = 0u; g < sg; ++g) b_ += pu[0][g];
      base_k = b_;
      SD_BARRIER;
    }
  }
  const bool nuc = do_p && m > -INFINITY;
  uint tau = 0u, base_p = 0u;
  float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
  if (nuc) {
    float above = 0.0f, lim = 0.0f;
    for (uint r = 0u; r < 7u; ++r) {
      const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
      float bins[32];
      for (uint d = 0u; d < nb; ++d) bins[d] = 0.0f;
      {
        uint ko = 0u;
        for (uint j = 0u; j < n; ++j) {
          const float v = msv_draw_val(float(logits[i0 + j]) * inv_t);
          const uint k = msv_float_key(v);
          const bool ink = SD_INK;
          if (ink && v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) bins[(k >> shift) & (nb - 1u)] += metal::precise::exp(v - m);
        }
      }
      for (uint d = 0u; d < nb; ++d) { const float c = metal::simd_sum(bins[d]); if (lane == 0u) pf[d][sg] = c; }
      SD_BARRIER;
      if (sg == 0u) {
        float t = 0.0f;
        if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pf[nb - 1u - lane][g];
        if (r == 0u) lim = metal::max(top_p, 1.17549435e-38f) * metal::simd_sum(t);
        const float exc = above + metal::simd_prefix_exclusive_sum(t);
        const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= lim) ? lane : 0xFFu), nb - 1u);
        above = metal::simd_sum(lane == sel ? exc : 0u);
        if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above; sf[1] = lim; }
      }
      SD_BARRIER;
      tau |= su[0] << shift;
    }
    s_gt = sf[0];
    pz = sf[1];
    e_tau = metal::precise::exp(msv_draw_unkey(tau) - m);
    {
      uint c_ = 0u, ko = 0u;
      for (uint j = 0u; j < n; ++j) {
        const uint k = msv_float_key(msv_draw_val(float(logits[i0 + j]) * inv_t));
        const bool ink = SD_INK;
        if (ink && k == tau) c_ += 1u;
      }
      const uint pre_ = metal::simd_prefix_exclusive_sum(c_);
      const uint tot_ = metal::simd_sum(c_);
      if (lane == 0u) pu[0][sg] = tot_;
      SD_BARRIER;
      uint b_ = pre_;
      for (uint g = 0u; g < sg; ++g) b_ += pu[0][g];
      base_p = b_;
      SD_BARRIER;
    }
  }
  uint ko = 0u, po = 0u;
  for (uint j = 0u; j < n; ++j) {
    const float v = msv_draw_val(float(logits[i0 + j]) * inv_t);
    const uint k = msv_float_key(v);
    const bool ink = SD_INK;
    const uint id = i0 + j;
    const bool is_top = (k == max_k && id == max_i);
    const uint p_idx = (nuc && ink && k == tau) ? (base_p + po++) : 0u;
    const bool keep = is_top || (ink && (!nuc || k > tau || (k == tau && s_gt + float(p_idx) * e_tau < pz)) && (!do_m || v - m >= lmp));
    if (keep && v > -INFINITY) {
      const float s = (v - m) + msv_draw_gumbel(id, key0, key1);
      if (s > best || (s == best && id < bi)) { best = s; bi = id; }
    }
  }
}
const float sb = metal::simd_max(best);
const uint cand = metal::simd_min(best == sb ? bi : 0xFFFFFFFFu);
if (lane == 0u) { pf[0][sg] = sb; pi[sg] = cand; }
SD_BARRIER;
if (sg == 0u && lane == 0u) {
  float fb = -INFINITY;
  uint fi = 0xFFFFFFFFu;
  for (uint g = 0u; g < NSG; ++g) {
    const float s = pf[0][g];
    const uint c = pi[g];
    if (c != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || s > fb || (s == fb && c < fi))) { fb = s; fi = c; }
  }
  tok[0] = (fi == 0xFFFFFFFFu) ? 0u : fi;
}
