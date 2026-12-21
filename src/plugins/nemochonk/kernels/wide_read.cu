// Match rms_norm_small: 16 bytes per lane, then a warp sum and a sum of warp totals.
using T = cuda::std::remove_pointer_t<decltype(out)>;
constexpr int V = 16 / sizeof(T);
const unsigned h = r_shape[3];
const size_t row = size_t(blockIdx.x) * h;
T mixed[CHUNKS][V];
float sum = 0;
#pragma unroll
for (int c = 0; c < CHUNKS; ++c) {
    const unsigned col = (blockDim.x * c + threadIdx.x) * V;
    if (col >= h) continue;
    #pragma unroll
    for (int j = 0; j < V; j += 4) {
        float acc[4] = {};
        #pragma unroll
        for (int s = 0; s < STREAMS; ++s) {
            const auto v = load_vector<4>(r + row * STREAMS + s * h, (col + j) / 4);
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                acc[k] = __fadd_rn(acc[k], __fmul_rn(float(v[k]), weight[s]));
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const T t = T(acc[k]);
            mixed[c][j + k] = t;
            sum += float(t) * float(t);
        }
    }
}

auto block = cg::this_thread_block();
auto warp = cg::tiled_partition<32>(block);
__shared__ float partial[4];
sum = cg::reduce(warp, sum, cg::plus<float>{});
if (warp.thread_rank() == 0) partial[warp.meta_group_rank()] = sum;
block.sync();
sum = warp.thread_rank() < warp.meta_group_size() ? partial[warp.thread_rank()] : 0.f;
sum = cg::reduce(warp, sum, cg::plus<float>{});
const float inv = rsqrt(sum / h + __int_as_float(EPS));

#pragma unroll
for (int c = 0; c < CHUNKS; ++c) {
    const unsigned col = (blockDim.x * c + threadIdx.x) * V;
    if (col >= h) continue;
    auto values = load_vector<V>(norm, col / V);
    #pragma unroll
    for (int j = 0; j < V; ++j)
        values[j] = values[j] * T(float(mixed[c][j]) * inv);
    store_vector(out + row, col / V, values);
}
