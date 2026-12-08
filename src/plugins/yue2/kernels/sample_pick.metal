// Stage 2 of YuE2 GPU sampler: single 256-thread TG sorts 512 chunk candidates,
// applies softmax + exclusive-cumsum nucleus (top_p, top_p_floor) + CDF draw, updates hist.
constexpr uint TG = 256;
constexpr uint MAX_CAND = 512;

const int W = hist_shape[0];
const uint tid = thread_index_in_threadgroup;

const float inv_temp = fparams[0];
const float top_p = fparams[2];
const float u_draw = fparams[3];

const int top_k = iparams[0];
const int top_p_floor = iparams[1];
const int slot = iparams[2];
const int base_id = iparams[7];

threadgroup float sv[MAX_CAND];
threadgroup int sid[MAX_CAND];

if (int(tid) < W) next_hist[tid] = hist[tid];
sv[tid] = cand_v[tid];
sid[tid] = cand_id[tid];
sv[tid + TG] = cand_v[tid + TG];
sid[tid + TG] = cand_id[tid + TG];
threadgroup_barrier(mem_flags::mem_threadgroup);

// Bitonic sort 512 candidates descending by (v, -id).
for (uint k_step = 2; k_step <= MAX_CAND; k_step <<= 1) {
  for (uint j = k_step >> 1; j > 0; j >>= 1) {
    const uint low = tid & (j - 1);
    const uint i0 = ((tid - low) << 1) | low;
    const uint i1 = i0 | j;
    const bool asc = ((i0 & k_step) != 0);
    const float v0 = sv[i0];
    const float v1 = sv[i1];
    const int id0 = sid[i0];
    const int id1 = sid[i1];
    const bool b0_before_b1 = (v0 > v1) || (v0 == v1 && id0 < id1);
    const bool swap_pair = asc ? b0_before_b1 : !b0_before_b1;
    if (swap_pair) {
      sv[i0] = v1;
      sid[i0] = id1;
      sv[i1] = v0;
      sid[i1] = id0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

if (tid == 0) {
  int picked = (sid[0] != 0x7fffffff) ? sid[0] : 0;
  if (inv_temp > 0.0f && sid[0] != 0x7fffffff && isfinite(sv[0])) {
    uint valid = 0;
    while (valid < MAX_CAND && sid[valid] != 0x7fffffff) valid++;
    uint eff_k = min(uint(top_k), valid);
    if (eff_k > 0) {
      const float kth_v = sv[eff_k - 1];
      while (eff_k < valid && sv[eff_k] == kth_v) eff_k++;
    }
    if (eff_k > 0) {
      const float best = sv[0];
      float total = 0.0f;
      for (uint j = 0; j < eff_k; j++) {
        const float w = isfinite(sv[j]) ? exp(sv[j] - best) : 0.0f;
        sv[j] = w;
        total += w;
      }
      if (total > 0.0f) {
        const float inv_tot = 1.0f / total;
        float cum = 0.0f;
        float kept = 0.0f;
        for (uint j = 0; j < eff_k; j++) {
          const float p = sv[j] * inv_tot;
          const bool removed = (top_p < 1.0f && int(j) >= top_p_floor && cum > top_p);
          cum += p;
          if (removed) {
            sv[j] = 0.0f;
          } else {
            kept += sv[j];
          }
        }
        float r = u_draw * kept;
        picked = sid[0];
        for (uint j = 0; j < eff_k; j++) {
          if (sv[j] == 0.0f) continue;
          r -= sv[j];
          if (r < 0.0f) {
            picked = sid[j];
            break;
          }
        }
      }
    }
  }
  global_tok[0] = picked + base_id;
  next_hist[slot] = picked;
}
