// Pass 1 of 64-TG 1-row Gumbel-Max draw: per-TG raw logit maxima (`block_max[64]`), skipped when unfiltered.
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint g = threadgroup_position_in_grid.x;
const uint chunk = (uint(V) + 63u) / 64u;
const uint g_start = g * chunk;
const uint g_end = (g_start < uint(V)) ? metal::min(g_start + chunk, uint(V)) : g_start;
float s = -INFINITY;
for (uint idx = g_start + tid; idx < g_end; idx += 256u) {
  const float raw = float(logits[idx]);
  if (raw == raw) s = metal::max(s, raw);
}
s = metal::simd_max(s);
threadgroup float pf[8];
if (lane == 0u) pf[sg] = s;
SD_BARRIER;
if (sg == 0u) {
  const float v = (lane < 8u) ? pf[lane] : -INFINITY;
  const float mx = metal::simd_max(v);
  if (lane == 0u) block_max[g] = mx;
}
