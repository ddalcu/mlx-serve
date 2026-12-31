#ifndef GDP_FUSED
const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int t = blockIdx.x, head = blockIdx.y, heads = y_shape[2];
const int channels = projected_shape[2] - heads * (DV + 1 + TERMS);
const size_t slot = size_t(t) * heads + head;
#endif
// MLX reduces four adjacent FP32 squares per lane, with zero padding.
const int col = threadIdx.x * 4;
const int channel = head * DV + col;
const size_t gate = size_t(t) * projected_shape[2] + channels + channel;
float z[4], ss = 0.f;
if (col < DV) {
    for (int j = 0; j < 4; ++j) {
        const float u = float(projected[gate + j]);
        z[j] = y[slot * DV + col + j] * (u * Sigmoid{}(u));
        ss = __fadd_rn(ss, z[j] * z[j]);
    }
}
const float mean = cg::reduce(warp, ss, Add{}) * (1.f / DV);
const float inv = Rsqrt{}(__fadd_rn(mean, eps[0]));
if (col < DV) {
    const size_t dst = size_t(t) * heads * DV + channel;
    for (int j = 0; j < 4; ++j)
        out[dst + j] = __float2bfloat16((z[j] * inv) * norm[channel + j]);
}
