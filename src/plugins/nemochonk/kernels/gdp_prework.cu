#ifndef GDP_FUSED
const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int t = blockIdx.x, head = blockIdx.y, part = blockIdx.z;
const int tokens = projected_shape[1], heads = exp_a_shape[0], channels = conv_shape[0];
const size_t slot = size_t(t) * heads + head;
#endif
// Parts are one query, all keys, then all values. Keys, values and
// beta use [head, term] order within their packed projection slice.
const bool query = part == 0, value = part > TERMS;
const int term = part - (value ? TERMS + 1 : 1);
const int offset = query ? head * DK :
    value ? heads * (1 + TERMS) * DK + (head * TERMS + term) * DV :
            heads * DK + (head * TERMS + term) * DK;
const int col = 4 * threadIdx.x;
const size_t stride = projected_shape[2];
const size_t gates = t * stride + channels + heads * DV;
if (query && col == 0) {
    const float x = float(projected[gates + head]) + bias[head];
    const float sp = x <= 20.f ? Log1p{}(Exp{}(x)) : x;
    const float log_g = -exp_a[head] * sp;
    decay[slot] = Exp{}(floor_log[0] == -INFINITY ? log_g : Maximum{}(log_g, floor_log[0]));
}
if (value && col == 0) {
    const size_t b = gates + heads + head * TERMS + term;
    beta[slot * TERMS + term] = Sigmoid{}(float(projected[b]));
}

constexpr int past = TAPS - 1;
auto raw = [&](int row, int c) {
    return row < past ? history[row * channels + c] : projected[(row - past) * stride + c];
};
float x[4], ss = 0.f;
if (col < (value ? DV : DK)) {
    for (int j = 0; j < 4; ++j) {
        const int c = offset + col + j;
        if (t == 0) {
            // Limit live history loads when the filter spans many taps.
            #pragma unroll 4
            for (int r = 0; r < past; ++r)
                history_out[r * channels + c] = raw((SAVE_HISTORY ? 0 : tokens) + r, c);
        }
        if (SAVE_HISTORY)
            history_out[(size_t(t) + past) * channels + c] = projected[t * stride + c];
        float z = float(raw(t, c)) * conv[c * TAPS];
        for (int r = 1; r < TAPS; ++r)
            z = fmaf(float(raw(t + r, c)), conv[c * TAPS + r], z);
        x[j] = z * Sigmoid{}(z);
        if (value) v[(slot * TERMS + term) * DV + col + j] = x[j];
        else ss = __fadd_rn(ss, x[j] * x[j]);
    }
}
if (!value) {
    const float inv = Rsqrt{}(cg::reduce(warp, ss, Add{}) + 1.e-6f);
    if (col < DK) {
        for (int j = 0; j < 4; ++j) {
            const float normed = x[j] * inv;
            if (query) q[slot * DK + col + j] = normed * __int_as_float(Q_SCALE);
            else k[(slot * TERMS + term) * DK + col + j] = normed;
        }
    }
}
