// One new row: decay and beta gates, conv + SiLU + L2 norm, Householder recurrence, gated RMS norm.
// A threadgroup is one head of one slot. Lanes read in the same order as the separate kernels, so each sum keeps its bits.
// No `fp contract` pragma: those kernels have none, and the same text under other compiler settings may round apart.
constexpr int DK = 128, DV = 64, KHH = 3;
constexpr int CONV = H * (DK + KHH * (DK + DV));
constexpr int GATE = CONV, DECAY = GATE + H * DV, BETA = DECAY + H, WIDTH = BETA + H * KHH;
constexpr int ROWS = DV / 8;
const int lane = int(thread_position_in_threadgroup.x);
const int part = int(thread_position_in_threadgroup.y);
const int slot = int(threadgroup_position_in_grid.z) / H;
const int h = int(threadgroup_position_in_grid.z) % H;
const device bfloat16_t* row = projected + slot * WIDTH;

threadgroup float q_s[DK], k_s[KHH][DK], v_s[KHH][DV], y_s[DV], decay_s[1], beta_s[KHH];

const int state_row = (h * DV + part * ROWS) * DK;
const device float* state_in = PICK(state_in);
float st[ROWS][4];
for (int r = 0; r < ROWS; ++r) {
  for (int i = 0; i < 4; ++i) st[r][i] = state_in[state_row + r * DK + i * 32 + lane];
}

if (part == 7) {
  if (lane == 0) decay_s[0] = nc_decay(float(row[DECAY + h]), dt_bias[h], exp_a[h], as_type<float>(FLOOR));
  if (lane < KHH) beta_s[lane] = nc_beta(float(row[BETA + h * KHH + lane]));
} else {
  const bool is_v = part > KHH;
  const int n = is_v ? DV / 32 : DK / 32;
  const int first = part == 0 ? h * DK
    : (is_v ? H * (1 + KHH) * DK + (h * KHH + part - 1 - KHH) * DV : H * DK + (h * KHH + part - 1) * DK);
  const device bfloat16_t* past = PICK(conv_in);
  device bfloat16_t* tail = PICK(conv_out);
  float act[4];
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) {
    const int c = first + lane * n + i;
    const float w0 = float(past[c]), w1 = float(past[CONV + c]), w2 = float(past[2 * CONV + c]), x = float(row[c]);
    float acc = fma(w0, conv_w[c * 4], 0.0f);
    acc = fma(w1, conv_w[c * 4 + 1], acc);
    acc = fma(w2, conv_w[c * 4 + 2], acc);
    acc = fma(x, conv_w[c * 4 + 3], acc);
    const float e = metal::exp(-metal::abs(acc));
    const float sig = (acc >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    act[i] = acc * sig;
    ss = fma(act[i], act[i], ss);
    tail[c] = bfloat16_t(w1);
    tail[CONV + c] = bfloat16_t(w2);
    tail[2 * CONV + c] = bfloat16_t(x);
  }
  if (is_v) {
    for (int i = 0; i < n; ++i) v_s[part - 1 - KHH][lane * n + i] = act[i];
  } else {
    float inv = metal::precise::rsqrt(simd_sum(ss) + 1e-6f);
    if (part == 0) {
      inv = inv * metal::precise::rsqrt(float(DK));
      for (int i = 0; i < n; ++i) q_s[lane * n + i] = act[i] * inv;
    } else {
      for (int i = 0; i < n; ++i) k_s[part - 1][lane * n + i] = act[i] * inv;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const float gd = decay_s[0];
for (int r = 0; r < ROWS; ++r) {
  for (int i = 0; i < 4; ++i) st[r][i] *= gd;
}
for (int j = 0; j < KHH; ++j) {
  float kv[4];
  for (int i = 0; i < 4; ++i) kv[i] = k_s[j][i * 32 + lane];
  const float b = beta_s[j];
  for (int r = 0; r < ROWS; ++r) {
    float mem = 0.0f;
    for (int i = 0; i < 4; ++i) mem = fma(st[r][i], kv[i], mem);
    const float delta = (v_s[j][part * ROWS + r] - simd_sum(mem)) * b;
    for (int i = 0; i < 4; ++i) st[r][i] = fma(kv[i], delta, st[r][i]);
  }
}
device float* state_out = PICK(state_out);
for (int r = 0; r < ROWS; ++r) {
  float y = 0.0f;
  for (int i = 0; i < 4; ++i) {
    y = fma(st[r][i], q_s[i * 32 + lane], y);
    state_out[state_row + r * DK + i * 32 + lane] = st[r][i];
  }
  y = simd_sum(y);
  if (lane == 0) y_s[part * ROWS + r] = y;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (part == 0) {
  float z[2];
  float ss = 0.0f;
  for (int i = 0; i < 2; ++i) {
    const int d = lane + i * 32;
    const float g = float(row[GATE + h * DV + d]);
    const float e = metal::exp(-metal::abs(g));
    const float sig = (g >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    z[i] = y_s[d] * (g * sig);
    ss = fma(z[i], z[i], ss);
  }
  const float inv = metal::precise::rsqrt(simd_sum(ss) / float(DV) + as_type<float>(EPS));
  for (int i = 0; i < 2; ++i) {
    const int d = h * DV + lane + i * 32;
    out[slot * H * DV + d] = bfloat16_t(z[i] * inv * o_norm[d]);
  }
}
