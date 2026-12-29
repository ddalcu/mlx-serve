// Adapted from Sushi, MIT. Copyright (c) 2026 Theinruj Toranavikrai and David Dalcu.
// Non-NAX simdgroup_matrix BK=32 QSA prefill gather for sym_i8 KV (also the NAX probe reference).
constexpr int BD = 256;
constexpr int LDV = BD + 8;
constexpr int NT = 32 * NSG;
constexpr int KT = BK / 8;

const int qL = q_shape[2];
const int kL = k_shape[2];
const int Hq = q_shape[1];
const int Hk = k_shape[1];
const int gqa = Hq / Hk;
const int KB = blocks_shape[2];

const int s = int(threadgroup_position_in_grid.x);
const int hk = int(threadgroup_position_in_grid.y);
const int bb = int(threadgroup_position_in_grid.z);
const ushort lane = ushort(thread_index_in_simdgroup);
const ushort warp = ushort(simdgroup_index_in_threadgroup);
const int tix = int(thread_index_in_threadgroup);

const float scale_log2e = scl[0] * 1.44269504088896340736f;
const int p = (kL - qL) + s;
const int complete = (p + 1) / RATIO;
const int count = metal::min(complete, KB);
const int sel_len = count * RATIO;
const int tail_start = complete * RATIO;
const int L = sel_len + (p + 1 - tail_start);

const device int* blk = blocks + (size_t)bb * (size_t)blocks_strides[0] + (size_t)s * (size_t)blocks_strides[1];
const device uint32_t* Kp = k + (size_t)bb * (size_t)k_strides[0] + (size_t)hk * (size_t)k_strides[1];
const device uint32_t* Vp = v + (size_t)bb * (size_t)v_strides[0] + (size_t)hk * (size_t)v_strides[1];
const device half* Kscp = ksc + (size_t)bb * (size_t)ksc_strides[0] + (size_t)hk * (size_t)ksc_strides[1];
const device half* Vscp = vsc + (size_t)bb * (size_t)vsc_strides[0] + (size_t)hk * (size_t)vsc_strides[1];

threadgroup T KVs[BK * LDV];
threadgroup T* Ks = KVs;
threadgroup T* Vs = KVs;

const short2 sc = msv_coord(lane);
const short sn = sc.x;
const short sm = sc.y;
const short tm = 8 * short(warp);
const int Vs_off = sm * LDV + sn;
const int row = tm + sm;
const bool row_ok = row < gqa;

float2 Qfrag[BD / 8];
if (row_ok) {
  const device T* Qrow = q + (size_t)bb * (size_t)q_strides[0] + (size_t)(hk * gqa + row) * (size_t)q_strides[1] + (size_t)s * (size_t)q_strides[2];
  for (int dd = 0; dd < BD / 8; ++dd) {
    const vec<T, 2> pr = *((const device vec<T, 2>*)(Qrow + dd * 8 + sn));
    Qfrag[dd] = float2(float(pr.x), float(pr.y));
  }
} else {
  for (int dd = 0; dd < BD / 8; ++dd) Qfrag[dd] = float2(0.0f);
}
float2 Ofrag[BD / 8];
for (int i = 0; i < BD / 8; ++i) Ofrag[i] = float2(0.0f);
float max_score = -3.0e38f;
float sum_score = 0.0f;

for (int t0 = 0; t0 < L; t0 += BK) {
  const int rows_k = metal::min(BK, L - t0);

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r = i >> 5;
    const int c8 = i & 31;
    uint4 w = uint4(0);
    if (r < rows_k) {
      const int pos = msv_sym8_pos(blk, t0 + r, sel_len, tail_start, RATIO);
      if (pos >= 0 && pos <= p) {
        w = msv_qsa_unpack8_sym8<T>(Kp + (size_t)pos * (size_t)k_strides[2], Kscp + (size_t)pos * (size_t)ksc_strides[2], c8, GS);
      }
    }
    *((threadgroup uint4*)(Ks + r * LDV) + c8) = w;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  float2 Sfrag[KT];
  for (int i = 0; i < KT; ++i) Sfrag[i] = float2(0.0f);
  for (int dd = 0; dd < BD / 8; ++dd) {
    const float2 qf = Qfrag[dd];
    const int kbase = sn * LDV + dd * 8 + sm;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 kf = float2(float(Ks[kbase + kt * 8 * LDV]), float(Ks[kbase + (kt * 8 + 1) * LDV]));
      msv_mma(Sfrag[kt], qf, kf);
    }
  }
  for (int kt = 0; kt < KT; ++kt) Sfrag[kt] *= scale_log2e;
  for (int kt = 0; kt < KT; ++kt) {
    for (int j = 0; j < 2; ++j) {
      const int col = kt * 8 + sn + j;
      if (col >= rows_k || msv_sym8_pos(blk, t0 + col, sel_len, tail_start, RATIO) < 0) Sfrag[kt][j] = -INFINITY;
    }
  }

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int i = tix; i < BK * (BD / 8); i += NT) {
    const int r = i >> 5;
    const int c8 = i & 31;
    uint4 w = uint4(0);
    if (r < rows_k) {
      const int pos = msv_sym8_pos(blk, t0 + r, sel_len, tail_start, RATIO);
      if (pos >= 0 && pos <= p) {
        w = msv_qsa_unpack8_sym8<T>(Vp + (size_t)pos * (size_t)v_strides[2], Vscp + (size_t)pos * (size_t)vsc_strides[2], c8, GS);
      }
    }
    *((threadgroup uint4*)(Vs + r * LDV) + c8) = w;
  }

  float new_max = max_score;
  for (int kt = 0; kt < KT; ++kt) new_max = metal::max(new_max, msv_row_max(Sfrag[kt]));
  float rowsum = 0.0f;
  for (int kt = 0; kt < KT; ++kt) {
    Sfrag[kt] = metal::exp2(Sfrag[kt] - new_max);
    rowsum += msv_row_sum(Sfrag[kt]);
  }
  const float factor = metal::exp2(max_score - new_max);
  max_score = new_max;
  sum_score = sum_score * factor + rowsum;
  for (int i = 0; i < BD / 8; ++i) Ofrag[i] *= factor;

  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (int id = 0; id < BD / 8; ++id) {
    const int vbase = Vs_off + id * 8;
    for (int kt = 0; kt < KT; ++kt) {
      const float2 vf = float2(float(Vs[vbase + kt * 8 * LDV]), float(Vs[vbase + kt * 8 * LDV + 1]));
      msv_mma(Ofrag[id], Sfrag[kt], vf);
    }
  }
}

if (row_ok) {
  const float inv = 1.0f / sum_score;
  device T* Optr = out + (((size_t)bb * (size_t)Hq + (size_t)(hk * gqa + row)) * (size_t)qL + (size_t)s) * BD + sn;
  for (int id = 0; id < BD / 8; ++id) {
    Optr[id * 8] = T(Ofrag[id].x * inv);
    Optr[id * 8 + 1] = T(Ofrag[id].y * inv);
  }
}
