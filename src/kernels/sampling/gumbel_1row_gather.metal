// Pass 3 of 64-TG 1-row Gumbel-Max draw: reduces tg_hist to (cut, total, tg_off); when cut < 31 && total <= CAP,
// gathers all bin <= cut candidates in strict ascending id order plus tg_rest tail mass.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint g = threadgroup_position_in_grid.x;
const float inv_t = fparams[0];
const float top_p = fparams[1];
const uint top_k = uparams[0];
const bool do_k = top_k > 0u && top_k < uint(V);
const bool do_p = top_p < 1.0f;
if (!do_k && !do_p) {
  if (g == 0u && tid == 0u) { meta[0] = 0u; meta[1] = 31u; meta[2] = 0u; }
  return;
}
const float m = row_m[0];
if (!(m > -INFINITY)) {
  if (g == 0u && tid == 0u) { meta[0] = 0u; meta[1] = 31u; meta[2] = 0u; }
  return;
}
threadgroup uint su[3];
if (sg == 0u) {
  uint c_pre = 0u;
  uint c_all = 0u;
  for (uint h = 0u; h < 64u; ++h) {
    const uint v = tg_hist[h * 32u + lane];
    if (h < g) c_pre += v;
    c_all += v;
  }
  const uint cc = metal::simd_prefix_exclusive_sum(c_all) + c_all;
  const float lo = lane < 31u ? float(c_all) * metal::precise::exp(-float(lane + 1u)) : 0.0f;
  const float up = float(c_all) * metal::precise::exp(-float(lane));
  const float head = metal::simd_prefix_exclusive_sum(lo) + lo;
  const float all = metal::simd_sum(up);
  const float tail = all - (metal::simd_prefix_exclusive_sum(up) + up);
  const float p = metal::max(top_p, 1.17549435e-38f);
  const bool enough = do_k ? cc >= top_k : head * (1.0f - p) >= p * (tail * 1.001f + all * 1e-6f);
  const uint cut = metal::simd_min(enough ? lane : 0xFFu);
  const uint total = metal::simd_sum(lane == cut ? cc : 0u);
  const uint tg_off = metal::simd_sum(lane <= cut ? c_pre : 0u);
  if (lane == 0u) { su[0] = cut; su[1] = total; su[2] = tg_off; }
}
SD_BARRIER;
const uint cut = su[0];
const uint total = su[1];
const uint route = (cut < 31u && total > 0u && total <= uint(CAP)) ? 1u : 2u;
if (g == 0u && tid == 0u) { meta[0] = route; meta[1] = cut; meta[2] = total; }
if (route != 1u) return;
const uint chunk = (uint(V) + 63u) / 64u;
const uint g_start = g * chunk;
const uint g_end = (g_start < uint(V)) ? metal::min(g_start + chunk, uint(V)) : g_start;
uint cursor = su[2];
float rest = 0.0f;
threadgroup uint pu[8];
threadgroup float pf[8];
for (uint base = g_start; base < g_end; base += 256u) {
  const uint idx = base + tid;
  const bool in_b = idx < g_end;
  const float v = in_b ? msv_draw_val(float(logits[idx]) * inv_t) : -INFINITY;
  const bool hit = in_b && (v > -INFINITY) && (msv_draw_bin(m, v) <= cut);
  if (in_b && !hit && !do_k && do_p && v > -INFINITY) {
    rest += metal::precise::exp(v - m);
  }
  const uint h = hit ? 1u : 0u;
  const uint pre = metal::simd_prefix_exclusive_sum(h);
  const uint sgt = metal::simd_sum(h);
  if (lane == 0u) pu[sg] = sgt;
  SD_BARRIER;
  uint off = cursor + pre;
  for (uint s = 0u; s < sg; ++s) off += pu[s];
  if (hit) {
    cand_k[off] = msv_float_key(v);
    cand_e[off] = metal::precise::exp(v - m);
    cand_i[off] = idx;
  }
  for (uint s = 0u; s < 8u; ++s) cursor += pu[s];
  SD_BARRIER;
}
rest = metal::simd_sum(rest);
if (lane == 0u) pf[sg] = rest;
SD_BARRIER;
if (sg == 0u) {
  const float lv = (lane < 8u) ? pf[lane] : 0.0f;
  const float rs = metal::simd_sum(lv);
  if (lane == 0u) tg_rest[g] = rs;
}
