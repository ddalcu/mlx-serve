// Match MLX's 128-wide row sum: four consecutive products per lane, then a warp reduce.
// Keep the two rounded multiplies separate from the add in each state update.
namespace cg = cooperative_groups;
auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
const int lane = warp.thread_rank();
const int head = col / 64;
const int offset = col * 128 + lane * 4;
const int rows = dt_shape[1];
float state[4];
#pragma unroll
for (int i = 0; i < 4; ++i) state[i] = initial[offset + i];

for (int t = 0; t < rows; ++t) {
    const auto* x = conv + t * 6144LL;
    const auto* b = x + 4096 + (head / 8) * 128 + lane * 4;
    const auto* c = b + 1024;
    const float dtx = __fmul_rn(float(x[col]), dt[t * 64 + head]);
    const float da = decay[t * 64 + head];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        state[i] = __fadd_rn(__fmul_rn(da, state[i]), __fmul_rn(dtx, float(b[i])));
        sum = __fadd_rn(sum, __fmul_rn(state[i], float(c[i])));
        if (SAVE || t == rows - 1) states[(SAVE ? t * 4096LL * 128 : 0) + offset + i] = state[i];
    }
    const float y = cg::reduce(warp, sum, cg::plus<float>());
    if (lane == 0) out[t * 4096LL + col] = y;
}
