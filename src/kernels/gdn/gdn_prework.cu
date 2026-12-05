// CUDA twin of gdn_prework.metal: conv + SiLU, q/k L2 norm and the g/beta gates for one (row, head) per warp, four
// channels a lane. Grid y = batch*seq rows, z = logical head (q heads, k heads, then v heads).
const unsigned lane = threadIdx.x;
const unsigned row = blockIdx.y;
const unsigned seq_n = (unsigned)seq[0];
const unsigned b = row / seq_n;
const unsigned r = row - b * seq_n;
const unsigned logical_head = blockIdx.z;
constexpr unsigned q_heads = HK;
constexpr unsigned k_head_base = HK;
constexpr unsigned v_head_base = 2 * HK;
const bool is_q = logical_head < q_heads;
const bool is_k = logical_head >= k_head_base && logical_head < v_head_base;
const unsigned head = is_q ? logical_head : (is_k ? logical_head - k_head_base : logical_head - v_head_base);
const unsigned channel_base = is_q ? head * DK : (is_k ? HK * DK + head * DK : 2 * HK * DK + head * DV);
T activated[4];
float sumsq = 0.0f;
#pragma unroll
for (unsigned i = 0; i < 4; ++i) {
    const unsigned channel = channel_base + lane * 4 + i;
    float acc = 0.0f;
#pragma unroll
    for (unsigned tap = 0; tap < 4; ++tap) {
        const unsigned input_row = r + tap;
        const T xv = input_row < NKEEP
            ? conv_state[(b * NKEEP + input_row) * C + channel]
            : qkv[(size_t)(row + tap - NKEEP) * QSTRIDE + QOFF + channel];
        acc += (float)xv * (float)conv_w[channel * 4 + tap];
    }
    const float conv = gdn_r<T>(acc);
    const float act = gdn_r<T>(conv * gdn_sigmoid<T>(conv));
    activated[i] = (T)act;
    sumsq += act * act;
}
if (is_q || is_k) {
    sumsq = gdn_warp_sum(sumsq);
    const float inv = rsqrtf(sumsq / (float)DK + qk_eps[0]);
    const float scale = is_q ? (float)q_scale[0] : (float)k_scale[0];
    const size_t out_base = ((size_t)row * HK + head) * DK + lane * 4;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const float rms = gdn_r<T>((float)activated[i] * inv);
        const T value = (T)(scale * rms);
        if (is_q) q_out[out_base + i] = value; else k_out[out_base + i] = value;
    }
} else {
    const size_t out_base = ((size_t)row * HV + head) * DV + lane * 4;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) v_out[out_base + i] = activated[i];
    if (lane == 0) {
        const float bv = (float)b_in[(size_t)row * BSTRIDE + BOFF + head];
        beta_out[(size_t)row * HV + head] = (T)gdn_sigmoid<T>(bv);
        if (GATE) {
            const float apd = (float)(GT)((float)a_in[(size_t)row * ASTRIDE + AOFF + head] + (float)dt_bias[head]);
            const float sp = gdn_log1p(expf(apd));
            const float ea = expf((float)A_log[head]);
            g_out[(size_t)row * HV + head] = (GT)expf(-(ea * sp));
        }
    }
}
// Next conv state = rows [S, S+NKEEP) of concat(conv_state, qkv).
if (r + NKEEP >= seq_n) {
    const unsigned state_row = r + NKEEP - seq_n;
    const size_t raw_base = (size_t)row * QSTRIDE + QOFF + channel_base + lane * 4;
    const size_t state_base = ((size_t)b * NKEEP + state_row) * C + channel_base + lane * 4;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) conv_out[state_base + i] = qkv[raw_base + i];
}
if (r == 0) {
    for (unsigned rr = 0; rr + seq_n < NKEEP; ++rr) {
        const size_t src_base = ((size_t)b * NKEEP + rr + seq_n) * C + channel_base + lane * 4;
        const size_t dst_base = ((size_t)b * NKEEP + rr) * C + channel_base + lane * 4;
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) conv_out[dst_base + i] = conv_state[src_base + i];
    }
}
