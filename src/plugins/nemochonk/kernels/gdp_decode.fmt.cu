// One block owns a head. The three stage bodies share this head's rows
// in SRAM, while the history and state outputs keep their full strides.
__shared__ float q[4 * DK], k[4 * TERMS * DK], v[4 * TERMS * DV];
__shared__ float decay[4], beta[4 * TERMS], y[4 * DV];
const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int head = blockIdx.z, tokens = projected_shape[1], heads = exp_a_shape[0];
const int channels = conv_shape[0];
constexpr int groups = 1 + 2 * TERMS;
for (int job = threadIdx.y; job < tokens * groups; job += blockDim.y) {{
    const int t = job / groups, part = job % groups;
    const size_t slot = t;
{s}
}}
__syncthreads();
{{
{s}
}}
__syncthreads();
if (threadIdx.y < tokens) {{
    const int t = threadIdx.y;
    const size_t slot = t;
{s}
}}
