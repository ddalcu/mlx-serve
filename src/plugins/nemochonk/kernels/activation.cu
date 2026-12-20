// MLX rounds the clamp to the output type before maximum and multiplication.
const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
if (blockIdx.x == gridDim.x - 1) {
    unsigned n = 1;
    for (int d = 0; d < z_ndim; ++d) n *= z_shape[d];
    if (i >= n) return;
}
using T = cuda::std::remove_pointer_t<decltype(out)>;
const float scaled = float(z[i]) * __int_as_float(INV_SCALE);
const T rounded = T(Tanh{}(scaled) * __int_as_float(SCALE));
const T pos = Maximum{}(rounded, T(0));
out[i] = Multiply{}(pos, pos);
