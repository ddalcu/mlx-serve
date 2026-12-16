auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
if (row >= x_shape[0] * x_shape[1] * x_shape[2]) return;
const int col = warp.thread_rank() * 8;

// Instantiate both widths in one NVRTC module. The whole grid takes the same branch.
auto rotate = [&](auto width) {
    constexpr int D = decltype(width)::value;
    const int64_t offset = (int64_t)row * D + col;
    const float t = float((row / x_shape[2]) % x_shape[1]);
    EgVec z[D / 256];
    eg_norm<D>(warp, x + offset, w + col, eps[0], z);

    // A 256-wide head pairs lanes half a warp apart. At 512 the two values share a lane.
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = float(z[0].v[j]);
        const float b = D == 256 ? __shfl_xor_sync(0xffffffff, a, 16) : float(z[1].v[j]);
        const float d = float((col + j) % (D / 2)) / (D / 2);
        const float theta = t * exp2(-d * freq[0]);
        const float c = cos(theta), s = sin(theta);
        // Both MLX rotations fuse the first half's product into the rounded second.
        z[0].v[j] = EgT(col < D / 2 ? __fmaf_rn(a, c, -__fmul_rn(b, s)) : __fmaf_rn(b, s, __fmul_rn(a, c)));
        if constexpr (D == 512) z[1].v[j] = EgT(__fmaf_rn(a, s, __fmul_rn(b, c)));
    }
#pragma unroll
    for (int i = 0; i < D / 256; ++i)
        *reinterpret_cast<EgVec*>(y + offset + 256 * i) = z[i];
};
if (x_shape[3] == 256) rotate(::cuda::std::integral_constant<int, 256>{});
else rotate(::cuda::std::integral_constant<int, 512>{});
