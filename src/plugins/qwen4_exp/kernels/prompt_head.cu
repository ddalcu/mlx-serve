// Feed the last states of eight prompts to the BF16 matrix instruction.
// Grouping by sixteen adjacent K values keeps the prompt GEMM's addition order.
const int lane = threadIdx.x % 32, gid = lane / 4, pair = lane % 4;
const int n = weight_shape[0], k = x_shape[2], m = x_shape[1];
const int col = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16;
if (col >= n) return;
const int first = blockIdx.y * 8;
const int slot = first + gid;
float c[4] = {};
#pragma unroll 1
for (int p = pair * 2; p < k; p += 16) {
    uint32_t a[4], b[2] = {};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int offset = p + j * 8;
        if (slot < m) b[j] = *reinterpret_cast<const uint32_t*>(x + slot * k + offset);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const size_t i = size_t(col + gid + 8 * r) * k + offset;
            const auto* src = reinterpret_cast<const unsigned char*>(weight) + i * 6 / 8;
            const unsigned codes = (src[0] | (src[1] << 8)) >> ((i * 6) % 8);
            const auto q = __floats2bfloat162_rn(codes & 63, (codes >> 6) & 63);
            const auto v = __hfma2(q, __bfloat162bfloat162(scales[i / GROUP]), __bfloat162bfloat162(bias[i / GROUP]));
            a[2 * j + r] = *reinterpret_cast<const uint32_t*>(&v);
        }
    }
    msv_mma(c, a, b, static_cast<__nv_bfloat16*>(nullptr));
}
#pragma unroll
for (int j = 0; j < 4; ++j) {
    const int row = first + 2 * pair + j % 2;
    if (row < m) out[row * n + col + gid + 8 * (j / 2)] = c[j];
}
