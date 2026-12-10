const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.x;
const uint NSG = uint(TG) / 32u;
const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
const uint i0 = (sg * 32u + lane) * STRIPE;
const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
const float inv_t = fparams[0];
const float top_p = fparams[1];
const float lmp = fparams[2];
const uint top_k = uparams[0];
const bool do_m = uparams[1] != 0u;
const uint draft_q_rows = uparams[2];
const uint total_rows = uparams[3];
const bool do_k = top_k > 0u && top_k < uint(V);
const bool do_p = top_p < 1.0f;
const bool is_stoch = row < draft_q_rows;
const device T* vx = v_logits + size_t(row) * V + i0;
const device T* dx = is_stoch ? (d_logits + size_t(row) * V + i0) : vx;
const uint d_id = draft_ids[row];
const uint ak0 = keys[row * 6u + 0u], ak1 = keys[row * 6u + 1u];
const uint rk0 = keys[row * 6u + 2u], rk1 = keys[row * 6u + 3u];
const uint bk0 = keys[row * 6u + 4u], bk1 = keys[row * 6u + 5u];
threadgroup uint pu[32][32];
threadgroup float pf[32][32];
threadgroup uint su[4];
threadgroup float sf[2];
threadgroup uint pi[32];
threadgroup uint ck[SD_CAP];
threadgroup float ce[SD_CAP];
threadgroup uint ci[SD_CAP];

float m_p = -INFINITY, inv_z_p = 0.0f;
uint last_k_p = 0u, last_i_p = 0u, max_i_p = 0u;
float m_q = -INFINITY, inv_z_q = 0.0f;
uint last_k_q = 0u, last_i_q = 0u;

const uint n_sides = is_stoch ? 2u : 1u;
for (uint side = 0u; side < n_sides; ++side) {
  const device T* x = (side == 0u) ? vx : dx;
  float m = -INFINITY;
  uint max_i = 0u;
  {
    float s = -INFINITY;
    uint si = 0xFFFFFFFFu;
    for (uint j = 0u; j < n; ++j) {
      const float v = SD_VAL(j);
      const uint id = i0 + j;
      if (v > s || (v == s && id < si)) { s = v; si = id; }
    }
    const float sm = metal::simd_max(s);
    const uint cand = metal::simd_min(s == sm ? si : 0xFFFFFFFFu);
    if (lane == 0u) { pf[0][sg] = sm; pi[sg] = cand; }
    SD_BARRIER;
    uint bi = 0xFFFFFFFFu;
    for (uint g = 0u; g < NSG; ++g) {
      const float gm = pf[0][g];
      const uint gi = pi[g];
      if (gi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || gm > m || (gm == m && gi < bi))) { m = gm; bi = gi; }
    }
    max_i = (bi == 0xFFFFFFFFu) ? 0u : bi;
    SD_BARRIER;
  }
  const uint max_k = msv_float_key(m);
  float f_m = -INFINITY, f_inv_z = 0.0f;
  uint f_last_k = 0u, f_last_i = 0u;
  if (m > -INFINITY) {
    if (!do_k && !do_p && !do_m) {
      float lz = 0.0f;
      for (uint j = 0u; j < n; ++j) {
        const float v = SD_VAL(j);
        if (v > -INFINITY) lz += metal::precise::exp(v - m);
      }
      lz = metal::simd_sum(lz);
      if (lane == 0u) pf[0][sg] = lz;
      SD_BARRIER;
      float z_tot = 0.0f;
      for (uint g = 0u; g < NSG; ++g) z_tot += pf[0][g];
      SD_BARRIER;
      f_m = m;
      f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 0.0f;
      f_last_k = 0u;
      f_last_i = 0xFFFFFFFFu;
    } else {
      uint route = 2u;
      if (do_k || do_p) {
        uint lc[32];
        for (uint d = 0u; d < 32u; ++d) lc[d] = 0u;
        for (uint j = 0u; j < n; ++j) {
          const float v = SD_VAL(j);
          if (v > -INFINITY) lc[msv_draw_bin(m, v)] += 1u;
        }
        for (uint d = 0u; d < 32u; ++d) { const uint c = metal::simd_sum(lc[d]); if (lane == 0u) pu[d][sg] = c; }
        SD_BARRIER;
        if (sg == 0u) {
          uint c = 0u;
          for (uint g = 0u; g < NSG; ++g) c += pu[lane][g];
          const uint cc = metal::simd_prefix_exclusive_sum(c) + c;
          const float lo = lane < 31u ? float(c) * metal::precise::exp(-float(lane + 1u)) : 0.0f;
          const float up = float(c) * metal::precise::exp(-float(lane));
          const float head = metal::simd_prefix_exclusive_sum(lo) + lo;
          const float all = metal::simd_sum(up);
          const float tail = all - (metal::simd_prefix_exclusive_sum(up) + up);
          const float p = metal::max(top_p, 1.17549435e-38f);
          const bool enough = do_k ? cc >= top_k : head * (1.0f - p) >= p * (tail * 1.001f + all * 1e-6f);
          const uint cut = metal::simd_min(enough ? lane : 0xFFu);
          const uint total = metal::simd_sum(lane == cut ? cc : 0u);
          if (lane == 0u) { su[0] = cut; su[1] = total; }
        }
        SD_BARRIER;
        const uint cut = su[0];
        const uint total = su[1];
        route = (cut < 31u && total > 0u && total <= SD_CAP) ? 1u : 2u;
        if (route == 1u) {
          uint mine = 0u;
          for (uint d = 0u; d <= cut; ++d) mine += lc[d];
          const uint pre = metal::simd_prefix_exclusive_sum(mine);
          const uint tot = metal::simd_sum(mine);
          if (lane == 0u) pu[0][sg] = tot;
          SD_BARRIER;
          uint at = pre;
          for (uint g = 0u; g < sg; ++g) at += pu[0][g];
          SD_BARRIER;
          float rest = 0.0f;
          for (uint j = 0u; j < n; ++j) {
            const float v = SD_VAL(j);
            if (v > -INFINITY) {
              if (msv_draw_bin(m, v) <= cut) { ck[at] = msv_float_key(v); ce[at] = metal::precise::exp(v - m); ci[at] = i0 + j; ++at; }
              else if (!do_k) rest += metal::precise::exp(v - m);
            }
          }
          rest = metal::simd_sum(rest);
          if (lane == 0u) pf[1][sg] = rest;
          SD_BARRIER;
          const uint t = sg * 32u + lane;
          const bool have = t < total;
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
            if (!do_k) for (uint g = 0u; g < NSG; ++g) zs += pf[1][g];
            SD_BARRIER;
          }
          const bool keep = ink && (rank == 0u || ((!do_p || above < metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || msv_draw_unkey(kt) - m >= lmp)));
          const float kz = metal::simd_sum(keep ? ce[t] : 0.0f);
          const uint mr1 = metal::simd_max(keep ? (rank + 1u) : 0u);
          if (lane == 0u) { pf[0][sg] = kz; pu[0][sg] = mr1; }
          SD_BARRIER;
          float z_tot = 0.0f;
          uint max_r1 = 0u;
          for (uint g = 0u; g < NSG; ++g) {
            z_tot += pf[0][g];
            max_r1 = metal::max(max_r1, pu[0][g]);
          }
          if (sg == 0u && lane == 0u) { su[0] = max_k; su[1] = max_i; }
          SD_BARRIER;
          if (keep && (rank + 1u) == max_r1) { su[0] = kt; su[1] = ci[t]; }
          SD_BARRIER;
          f_m = m;
          f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 1.0f;
          f_last_k = su[0];
          f_last_i = su[1];
        }
      }
      if (route != 1u) {
        uint kth = 0u, tk = 0u, base_k = 0u;
        if (do_k) {
          uint above = 0u;
          for (uint r = 0u; r < 7u; ++r) {
            const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
            uint bins[32];
            for (uint d = 0u; d < nb; ++d) bins[d] = 0u;
            for (uint j = 0u; j < n; ++j) {
              const uint k = msv_float_key(SD_VAL(j));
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
          if (tk < su[2]) SD_BASE(base_k, k == kth, false);
        }
        const bool nuc = do_p;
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
                const float v = SD_VAL(j);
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
              above = metal::simd_sum(lane == sel ? exc : 0.0f);
              if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above; sf[1] = lim; }
            }
            SD_BARRIER;
            tau |= su[0] << shift;
          }
          s_gt = sf[0];
          pz = sf[1];
          e_tau = metal::precise::exp(msv_draw_unkey(tau) - m);
          SD_BASE(base_p, ink && k == tau, true);
        }
        uint ko = 0u, po = 0u;
        float lz = 0.0f;
        uint lk = 0xFFFFFFFFu;
        uint li = 0u;
        for (uint j = 0u; j < n; ++j) {
          const float v = SD_VAL(j);
          const uint k = msv_float_key(v);
          const bool ink = SD_INK;
          const uint id = i0 + j;
          const bool is_top = (k == max_k && id == max_i);
          const uint p_idx = (nuc && ink && k == tau) ? (base_p + po++) : 0u;
          const bool keep = is_top || (ink && (!nuc || k > tau || (k == tau && s_gt + float(p_idx) * e_tau < pz)) && (!do_m || v - m >= lmp));
          if (keep && v > -INFINITY) {
            lz += metal::precise::exp(v - m);
            if (k < lk || (k == lk && id > li)) { lk = k; li = id; }
          }
        }
        const float sz = metal::simd_sum(lz);
        const uint sk = metal::simd_min(lk);
        const uint si = metal::simd_max(lk == sk ? li : 0u);
        if (lane == 0u) { pf[0][sg] = sz; pu[0][sg] = sk; pi[sg] = si; }
        SD_BARRIER;
        float z_tot = 0.0f;
        uint bk = 0xFFFFFFFFu;
        uint bi_l = 0u;
        for (uint g = 0u; g < NSG; ++g) {
          z_tot += pf[0][g];
          const uint gk = pu[0][g];
          const uint gi = pi[g];
          if (gk < bk || (gk == bk && gi > bi_l)) { bk = gk; bi_l = gi; }
        }
        SD_BARRIER;
        f_m = m;
        if (bk == 0xFFFFFFFFu) {
          f_inv_z = 1.0f;
          f_last_k = max_k;
          f_last_i = max_i;
        } else {
          f_inv_z = (z_tot > 0.0f) ? (1.0f / z_tot) : 1.0f;
          f_last_k = bk;
          f_last_i = bi_l;
        }
      }
    }
  }
  if (side == 0u) {
    m_p = f_m; inv_z_p = f_inv_z; last_k_p = f_last_k; last_i_p = f_last_i; max_i_p = max_i;
  } else {
    m_q = f_m; inv_z_q = f_inv_z; last_k_q = f_last_k; last_i_q = f_last_i;
  }
  SD_BARRIER;
}

if (!is_stoch) {
  float best_p = -INFINITY;
  uint bi_p = 0xFFFFFFFFu;
  if (m_p > -INFINITY) {
    for (uint j = 0u; j < n; ++j) {
      const uint id = i0 + j;
      const float v = msv_draw_val(float(vx[j]) * inv_t);
      if (v > -INFINITY) {
        const uint k = msv_float_key(v);
        if (k > last_k_p || (k == last_k_p && id <= last_i_p)) {
          const float sp = (v - m_p) + msv_draw_gumbel(id, bk0, bk1);
          if (sp > best_p || (sp == best_p && id < bi_p)) { best_p = sp; bi_p = id; }
        }
      }
    }
  }
  const float sb = metal::simd_max(best_p);
  const uint cand = metal::simd_min(best_p == sb ? bi_p : 0xFFFFFFFFu);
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
    const uint tok = (fi == 0xFFFFFFFFu) ? max_i_p : fi;
    const bool is_pm = (row >= draft_q_rows) && (row + 1u < total_rows);
    out[row * 2u + 0u] = (is_pm && tok == d_id) ? 1u : 0u;
    out[row * 2u + 1u] = tok;
  }
  return;
}

if (sg == 0u && lane == 0u) {
  const float p_d = (d_id < uint(V)) ? msv_filter_prob(float(v_logits[size_t(row) * V + d_id]), d_id, inv_t, m_p, inv_z_p, last_k_p, last_i_p) : 0.0f;
  const float q_d = (d_id < uint(V)) ? msv_filter_prob(float(d_logits[size_t(row) * V + d_id]), d_id, inv_t, m_q, inv_z_q, last_k_q, last_i_q) : 0.0f;
  const float u_acc = msv_draw_unif(ak0, ak1);
  const bool acc = (p_d > 0.0f) && (q_d <= 0.0f || u_acc * q_d <= p_d);
  su[0] = acc ? 1u : 0u;
}
SD_BARRIER;
if (su[0] != 0u) {
  if (sg == 0u && lane == 0u) {
    out[row * 2u + 0u] = 1u;
    out[row * 2u + 1u] = d_id;
  }
  return;
}

float best_r = -INFINITY;
uint bi_r = 0xFFFFFFFFu;
float best_p = -INFINITY;
uint bi_p = 0xFFFFFFFFu;
for (uint j = 0u; j < n; ++j) {
  const uint id = i0 + j;
  const float vp_raw = float(vx[j]);
  const float p_i = msv_filter_prob(vp_raw, id, inv_t, m_p, inv_z_p, last_k_p, last_i_p);
  if (p_i > 0.0f) {
    const float q_i = msv_filter_prob(float(dx[j]), id, inv_t, m_q, inv_z_q, last_k_q, last_i_q);
    const float w = p_i - q_i;
    if (w > 0.0f) {
      const float sr = metal::precise::log(w) + msv_draw_gumbel(id, rk0, rk1);
      if (sr > best_r || (sr == best_r && id < bi_r)) { best_r = sr; bi_r = id; }
    }
    const float sp = metal::precise::log(p_i) + msv_draw_gumbel(id, bk0, bk1);
    if (sp > best_p || (sp == best_p && id < bi_p)) { best_p = sp; bi_p = id; }
  }
}
{
  const float sbr = metal::simd_max(best_r);
  const uint cand_r = metal::simd_min(best_r == sbr ? bi_r : 0xFFFFFFFFu);
  const float sbp = metal::simd_max(best_p);
  const uint cand_p = metal::simd_min(best_p == sbp ? bi_p : 0xFFFFFFFFu);
  if (lane == 0u) { pf[0][sg] = sbr; pu[0][sg] = cand_r; pf[1][sg] = sbp; pi[sg] = cand_p; }
  SD_BARRIER;
  if (sg == 0u && lane == 0u) {
    float fbr = -INFINITY;
    uint fir = 0xFFFFFFFFu;
    float fbp = -INFINITY;
    uint fip = 0xFFFFFFFFu;
    for (uint g = 0u; g < NSG; ++g) {
      const float sr = pf[0][g];
      const uint cr = pu[0][g];
      if (cr != 0xFFFFFFFFu && (fir == 0xFFFFFFFFu || sr > fbr || (sr == fbr && cr < fir))) { fbr = sr; fir = cr; }
      const float sp = pf[1][g];
      const uint cp = pi[g];
      if (cp != 0xFFFFFFFFu && (fip == 0xFFFFFFFFu || sp > fbp || (sp == fbp && cp < fip))) { fbp = sp; fip = cp; }
    }
    out[row * 2u + 0u] = 0u;
    out[row * 2u + 1u] = (fir != 0xFFFFFFFFu) ? fir : ((fip != 0xFFFFFFFFu) ? fip : max_i_p);
  }
}
