// One output per block. A second request never changes a lane's K stride.
using namespace mlx::core::cu;
const int tid = threadIdx.x;
const int col = blockIdx.x % weight_shape[0];
const int row = blockIdx.x / weight_shape[0];
const int k = weight_shape[1];
float sum = 0.f;
row_dot_lane<kRowDotDense, 1>(
    reinterpret_cast<const uint4*>(weight + size_t(col) * k), nullptr,
    x + size_t(row) * k, k, 1, k / 8, tid, blockDim.x, &sum);
#pragma unroll
for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);

__shared__ float partial[8];
if (tid % 32 == 0) partial[tid / 32] = sum;
__syncthreads();
if (tid == 0) {
    float dot = 0.f;
    for (int w = 0; w < blockDim.x / 32; ++w) dot += partial[w];
    out[blockIdx.x] = dot;
}
