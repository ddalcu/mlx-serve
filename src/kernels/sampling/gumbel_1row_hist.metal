// Pass 2 of 64-TG 1-row Gumbel-Max draw: reduces block_max to m, then either runs 64-TG Gumbel-max directly
// (unfiltered / min_p-only) or builds the 64x32 nat histogram tg_hist.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint g = threadgroup_position_in_grid.x;
const float inv_t = fparams[0];
const float top_p = fparams[1];
const float lmp = fparams[2];
const uint top_k = uparams[0];
const bool do_m = uparams[1] != 0u;
const bool do_k = top_k > 0u && top_k < uint(V);
const bool do_p = top_p < 1.0f;
const uint chunk = (uint(V) + 63u) / 64u;
const uint g_start = g * chunk;
const uint g_end = (g_start < uint(V)) ? metal::min(g_start + chunk, uint(V)) : g_start;
threadgroup float pf[8];
threadgroup uint pi[8];
threadgroup float sm_val[1];
float m = -INFINITY;
{
  const uint n_bm = uint(block_max_shape[0]);
  float rm = -INFINITY;
  for (uint i = tid; i < n_bm; i += 256u) {
    const float bm = block_max[i];
    if (bm == bm) rm = metal::max(rm, bm);
  }
  rm = metal::simd_max(rm);
  if (lane == 0u) pf[sg] = rm;
  SD_BARRIER;
  if (sg == 0u) {
    const float lv = (lane < 8u) ? pf[lane] : -INFINITY;
    const float grm = metal::simd_max(lv);
    if (lane == 0u) sm_val[0] = msv_draw_val(grm * inv_t);
  }
  SD_BARRIER;
  m = sm_val[0];
}
if (g == 0u && tid == 0u) row_m[0] = m;
if (!do_k && !do_p) {
  const uint key0 = keys[0], key1 = keys[1];
  float best = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  if (m > -INFINITY) {
    for (uint idx = g_start + tid; idx < g_end; idx += 256u) {
      const float v = msv_draw_val(float(logits[idx]) * inv_t);
      if (v > -INFINITY && (!do_m || v - m >= lmp)) {
        const float s = (v - m) + msv_draw_gumbel(idx, key0, key1);
        if (s > best || (s == best && idx < bi)) { best = s; bi = idx; }
      }
    }
  }
  const float sb = metal::simd_max(best);
  const uint cand = metal::simd_min(best == sb ? bi : 0xFFFFFFFFu);
  if (lane == 0u) { pf[sg] = sb; pi[sg] = cand; }
  SD_BARRIER;
  if (sg == 0u && lane == 0u) {
    float fb = -INFINITY;
    uint fi = 0xFFFFFFFFu;
    for (uint s = 0u; s < 8u; ++s) {
      const float sv = pf[s];
      const uint ci_ = pi[s];
      if (ci_ != 0xFFFFFFFFu && (fi == 0xFFFFFFFFu || sv > fb || (sv == fb && ci_ < fi))) { fb = sv; fi = ci_; }
    }
    tg_best_v[g] = fb;
    tg_best_i[g] = fi;
  }
  return;
}
if (!(m > -INFINITY)) {
  if (tid < 32u) tg_hist[g * 32u + tid] = 0u;
  return;
}
uint lc[32];
for (uint d = 0u; d < 32u; ++d) lc[d] = 0u;
for (uint idx = g_start + tid; idx < g_end; idx += 256u) {
  const float v = msv_draw_val(float(logits[idx]) * inv_t);
  if (v > -INFINITY) lc[msv_draw_bin(m, v)] += 1u;
}
threadgroup uint pu[32][8];
for (uint d = 0u; d < 32u; ++d) {
  const uint c = metal::simd_sum(lc[d]);
  if (lane == 0u) pu[d][sg] = c;
}
SD_BARRIER;
if (sg == 0u) {
  uint c = 0u;
  for (uint s = 0u; s < 8u; ++s) c += pu[lane][s];
  tg_hist[g * 32u + lane] = c;
}
