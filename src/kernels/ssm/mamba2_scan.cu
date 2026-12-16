// Match MLX's row sum with consecutive products per lane, then a warp reduce.
// Keep the two rounded multiplies separate from the add in each state update.
namespace cg = cooperative_groups;
constexpr int per_lane = STATE / 32;
auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
const int lane = warp.thread_rank();
const int head = col / HEAD_DIM;
const int offset = col * STATE + lane * per_lane;
const int rows = dt_shape[1];
float state[per_lane];
#pragma unroll
for (int i = 0; i < per_lane; ++i) state[i] = initial[offset + i];

for (int t = 0; t < rows; ++t) {
    const long long base = 1LL * t * INNER;
    const auto* x = conv + 1LL * t * CONV_DIM;
    const auto* b = x + INNER + (head / HEADS_PER_GROUP) * STATE + lane * per_lane;
    const auto* c = b + BC_DIM;
    const float dtx = __fmul_rn(float(x[col]), dt[t * HEADS + head]);
    const float da = decay[t * HEADS + head];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < per_lane; ++i) {
        state[i] = __fadd_rn(__fmul_rn(da, state[i]), __fmul_rn(dtx, float(b[i])));
        sum = __fadd_rn(sum, __fmul_rn(state[i], float(c[i])));
        if (SAVE || t == rows - 1) states[(SAVE ? base * STATE : 0) + offset + i] = state[i];
    }
    const float y = cg::reduce(warp, sum, cg::plus<float>());
    if (lane == 0) out[base + col] = y;
}
