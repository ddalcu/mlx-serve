// MLX sums four consecutive floats per lane, with idle lanes contributing zero on short rows.
// Keep the two rounded multiplies separate from the add in each state update.
namespace cg = cooperative_groups;
constexpr int per_lane = 4;
constexpr int heads_per_group = HEADS / GROUPS;
auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
const int lane = warp.thread_rank();
const int head = col / HEAD_DIM;
const int offset = col * STATE + lane * per_lane;
const bool active = lane * per_lane < STATE;
const int rows = dt_shape[1];
float state[per_lane];
if (active) {
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) state[i] = initial[offset + i];
}

for (int t = 0; t < rows; ++t) {
    const long long base = 1LL * t * INNER;
    float sum = 0.0f;
    if (active) {
        const auto* x = conv + 1LL * t * CONV_DIM;
        const auto* b = x + INNER + (head / heads_per_group) * STATE + lane * per_lane;
        const auto* c = b + GROUPS * STATE;
        const float dtx = __fmul_rn(float(x[col]), dt[t * HEADS + head]);
        const float da = decay[t * HEADS + head];
        #pragma unroll
        for (int i = 0; i < per_lane; ++i) {
            state[i] = __fadd_rn(__fmul_rn(da, state[i]), __fmul_rn(dtx, float(b[i])));
            sum = __fadd_rn(sum, __fmul_rn(state[i], float(c[i])));
            if (SAVE || t == rows - 1) states[(SAVE ? base * STATE : 0) + offset + i] = state[i];
        }
    }
    const float y = cg::reduce(warp, sum, cg::plus<float>());
    if (lane == 0) out[base + col] = y;
}
