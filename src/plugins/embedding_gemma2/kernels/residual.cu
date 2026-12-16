auto warp = cg::tiled_partition<32>(cg::this_thread_block());
const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
if (row >= x_shape[0] * x_shape[1]) return;
const int col = warp.thread_rank() * 8;
const int64_t offset = (int64_t)row * 512 + col;
EgVec z[2];
eg_norm<512>(warp, x + offset, w + col, eps[0], z);
#pragma unroll
for (int i = 0; i < 2; ++i) {
    const int64_t pos = offset + 256 * i;
    const EgVec skip = eg_read(h + pos);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        EgT sum = EgT(float(skip.v[j]) + float(z[i].v[j]));
        z[i].v[j] = has_scale ? sum * scale[0] : sum;
    }
    *reinterpret_cast<EgVec*>(y + pos) = z[i];
}
