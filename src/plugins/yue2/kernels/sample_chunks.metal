// Stage 1 of YuE2 GPU sampler: 32 threadgroups (8,192 threads) scan logits strided by 32
// with zero atomics in the logit loop, extracting each chunk's exact top-16 (512 total).
constexpr uint TG = 256;
constexpr uint G = 32;
constexpr uint M = 16;
constexpr uint MAX_W = 128;

const int V = logits_shape[0];
const int W = hist_shape[0];
const uint tg = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;

const float inv_temp = fparams[0];
const float rep_pen = fparams[1];
const int end_local = iparams[3];
const int mask_end = iparams[4];
const int abc_lo = iparams[5];
const int abc_hi = iparams[6];

threadgroup int tg_hist[MAX_W];
threadgroup float tg_alpha[MAX_W];
threadgroup atomic_uint tg_bloom[32];
threadgroup float sg_val[8];
threadgroup int sg_idx[8];
threadgroup int tg_win_id;

if (tid < 32) atomic_store_explicit(&tg_bloom[tid], 0u, memory_order_relaxed);
if (int(tid) < W) tg_hist[tid] = hist[tid];
threadgroup_barrier(mem_flags::mem_threadgroup);

const bool has_rep = (rep_pen != 1.0f);
if (has_rep && int(tid) < W) {
  const int h = tg_hist[tid];
  if (h >= 0 && h < V) {
    int cnt = 0;
    for (int j = 0; j < W; j++) {
      if (tg_hist[j] == h) cnt++;
    }
    tg_alpha[tid] = pow(rep_pen, float(cnt));
    atomic_fetch_or_explicit(&tg_bloom[(uint(h) >> 5) & 31u], 1u << (uint(h) & 31u), memory_order_relaxed);
  } else {
    tg_alpha[tid] = 1.0f;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float tv0 = -INFINITY, tv1 = -INFINITY, tv2 = -INFINITY, tv3 = -INFINITY;
int ti0 = 0x7fffffff, ti1 = 0x7fffffff, ti2 = 0x7fffffff, ti3 = 0x7fffffff;

for (int i = int(tg) + int(tid) * int(G); i < V; i += int(G * TG)) {
  float v;
  if ((i >= abc_lo && i < abc_hi) || (mask_end != 0 && i == end_local)) {
    v = -INFINITY;
  } else {
    v = float(logits[i]);
    if (isnan(v)) {
      v = -INFINITY;
    } else {
      if (has_rep) {
        const uint bm = atomic_load_explicit(&tg_bloom[(uint(i) >> 5) & 31u], memory_order_relaxed);
        if ((bm & (1u << (uint(i) & 31u))) != 0u) {
          for (int j = 0; j < W; j++) {
            if (tg_hist[j] == i) {
              const float a = tg_alpha[j];
              v = (v < 0.0f) ? (v * a) : (v / a);
              break;
            }
          }
        }
      }
      if (inv_temp > 0.0f) v *= inv_temp;
    }
  }
  if (v > tv3 || (v == tv3 && i < ti3)) {
    if (v > tv0 || (v == tv0 && i < ti0)) {
      tv3 = tv2; ti3 = ti2;
      tv2 = tv1; ti2 = ti1;
      tv1 = tv0; ti1 = ti0;
      tv0 = v; ti0 = i;
    } else if (v > tv1 || (v == tv1 && i < ti1)) {
      tv3 = tv2; ti3 = ti2;
      tv2 = tv1; ti2 = ti1;
      tv1 = v; ti1 = i;
    } else if (v > tv2 || (v == tv2 && i < ti2)) {
      tv3 = tv2; ti3 = ti2;
      tv2 = v; ti2 = i;
    } else {
      tv3 = v; ti3 = i;
    }
  }
}

const uint rounds = (inv_temp == 0.0f) ? 1u : M;
int ptr = 0;
for (uint r = 0; r < rounds; r++) {
  float bv = (ptr == 0) ? tv0 : ((ptr == 1) ? tv1 : ((ptr == 2) ? tv2 : ((ptr == 3) ? tv3 : -INFINITY)));
  int bi = (ptr == 0) ? ti0 : ((ptr == 1) ? ti1 : ((ptr == 2) ? ti2 : ((ptr == 3) ? ti3 : 0x7fffffff)));
  const int my_id = bi;
  for (uint off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const int oi = simd_shuffle_down(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    sg_val[sg] = bv;
    sg_idx[sg] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float mv = sg_val[0];
    int mi = sg_idx[0];
    for (int s = 1; s < 8; s++) {
      if (sg_val[s] > mv || (sg_val[s] == mv && sg_idx[s] < mi)) {
        mv = sg_val[s];
        mi = sg_idx[s];
      }
    }
    tg_win_id = mi;
    cand_v[tg * M + r] = mv;
    cand_id[tg * M + r] = mi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (my_id != 0x7fffffff && my_id == tg_win_id) ptr++;
}
if (rounds == 1u && tid >= 1u && tid < M) {
  cand_v[tg * M + tid] = -INFINITY;
  cand_id[tg * M + tid] = 0x7fffffff;
}
