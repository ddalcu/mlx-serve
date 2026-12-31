auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
if (row >= weight_shape[0]) return;

const auto* w = weight + size_t(row) * D;
auto dot = [&](auto columns) {
    constexpr int n = decltype(columns)::value;
    float sum = 0.0f;
    #pragma unroll 1
    for (int group = warp.thread_rank(); group < D / n; group += 32) {
        const auto weights = load_vector<n>(w, group);
        const auto values = load_vector<n>(hidden, group);
        #pragma unroll
        for (int i = 0; i < n; ++i)
            sum += float(weights[i]) * float(values[i]);
    }
    return sum;
};

// MLX widens BF16 and copies padded rows into aligned buffers. Only a dense F32 view
// can reach GEMV unaligned, in which case it uses two or one columns per lane.
const bool view = sizeof(*hidden) == sizeof(float) &&
                  (hidden_strides[0] == D || hidden_strides[0] == 1);
float sum;
if (!view || is_aligned<4>(hidden)) sum = dot(cuda::std::integral_constant<int, 4>{});
else if (is_aligned<2>(hidden)) sum = dot(cuda::std::integral_constant<int, 2>{});
else sum = dot(cuda::std::integral_constant<int, 1>{});
const float logit = cg::reduce(warp, sum, cg::plus<float>{});
if (warp.thread_rank() == 0) logits[row] = logit;
